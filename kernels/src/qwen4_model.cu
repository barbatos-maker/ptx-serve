#include "qwen4.cuh"
#include <future>
#include <vector>
#include <cstring>
#include <memory>
#include "qwen4_reader.cuh"

namespace q4 {
constexpr int Begin = 32;
namespace {
constexpr size_t Chunk = 4 << 20;
// Row-parallel weights share a scale across TP. Quantize only this rank's
// columns, but reduce over both halves of the original BF16 checkpoint row.
__global__ void quant_row(const BF *x, Byte *out, float *scales, int k, int rank) {
    int t = threadIdx.x;
    x += blockIdx.x * (2 * k);
    float a = 0;
    for (int i = t; i < 2 * k; i += 256)
        a = fmaxf(a, fabsf(float(x[i])));
    float s = fmaxf(block_reduce<true>(a) / 448.f, 1.f / (448 * 512));
    if (!t)
        scales[blockIdx.x] = s;
    for (int i = t; i < k; i += 256)
        out[blockIdx.x * k + i] = e4(float(x[i + rank * k]) / s);
}
struct Reader {
    Byte *slab{}, *device{};
    Stream stream{};
    int rank{-1};
    ~Reader() {
        if (rank >= 0)
            cudaSetDevice(rank);
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (device)
            cudaFree(device);
        if (slab)
            cudaFreeHost(slab);
    }
    bs_status_t copy(Rank &r, const Q4Tensor *ts, size_t size) {
        CUDA(cudaSetDevice(r.rank));
        if (!stream) {
            rank = r.rank;
            CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            CUDA(cudaHostAlloc(&slab, Chunk, cudaHostAllocDefault));
            CUDA(cudaMalloc(&device, Chunk));
        }
        for (size_t i = 0; i < size; i++) {
            auto &t = ts[i];
            auto src = (const Byte *)t.src + (t.split == 1 ? r.rank * t.bytes : 0);
            size_t stride = t.bytes / t.rows;
            bool quant = t.scale != SIZE_MAX;
            size_t step = stride * (t.split == 2 && quant ? 2 : 1);
            for (size_t j = 0; j < size_t(t.rows);) {
                size_t rows = std::min(size_t(t.rows) - j, Chunk / step);
                REQUIRE(rows);
                auto begin = src + j * stride * (t.split == 2 ? 2 : 1);
                if (t.split == 2 && !quant) {
                    for (size_t k = 0; k < rows; k++)
                        memcpy(slab + k * stride, begin + (2 * k + r.rank) * stride, stride);
                } else
                    memcpy(slab, begin, rows * step);
                auto dst = r.weights + t.offset + j * stride / (quant ? 2 : 1);
                CUDA(cudaMemcpyAsync(quant ? device : dst, slab, rows * step,
                                     cudaMemcpyHostToDevice, stream));
                if (quant) {
                    auto scales = (float *)(r.weights + t.scale) + j;
                    if (t.split == 2)
                        quant_row<<<rows, 256, 0, stream>>>((BF *)device, dst, scales, stride / 2,
                                                            r.rank);
                    else
                        TRY(bs_quantize(BS_DTYPE_FP8_E4M3, device, dst, nullptr, scales, nullptr, 1,
                                        rows, stride / 2, stream));
                }
                CUDA(cudaStreamSynchronize(stream));
                j += rows;
            }
        }
        return BS_OK;
    }
};
__global__ void embedding(Step p, const BF *local, const BF *remote, BF *out, int rank,
                          bool expand) {
    int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y, id = p.in->ids[t];
    auto src = (id / Vocab == rank ? local : remote) + (id % Vocab) * H;
    BF y = src[i];
    if (expand) {
#pragma unroll
        for (int j = 0; j < 4; j++)
            out[(4 * t + j) * H + i] = y;
    } else
        out[t * H + i] = y;
}
__device__ bs_candidate_t best(bs_candidate_t v) {
    float high = warp_max(v.score);
    int id = __reduce_min_sync(0xffffffff, v.score == high ? v.id : INT_MAX);
    return {high, id};
}
template <bool Final>
__global__ void argmax(const float *logits, bs_candidate_t *partials, Q4Output *out, int start) {
    int t = blockIdx.y, j = threadIdx.x;
    bs_candidate_t v{-CUDART_INF_F, INT_MAX};
    if constexpr (Final) {
        if (j < 128)
            v = partials[t * 128 + j];
    } else {
        for (int i = blockIdx.x * 256 + j; i < Vocab; i += 128 * 256) {
            float a = logits[t * Vocab + i];
            if (a > v.score)
                v = {a, start + i};
        }
    }
    __shared__ bs_candidate_t a[8];
    v = best(v);
    if (j % 32 == 0)
        a[j / 32] = v;
    __syncthreads();
    if (j < 32) {
        v = best(a[j % 8]);
        if (!j) {
            if constexpr (Final)
                out->best[t] = v;
            else
                partials[t * 128 + blockIdx.x] = v;
        }
    }
}
} // namespace
bs_status_t Rank::allocate() {
    void *stream, *a;
    TRY(bs_stream_create(rt, rank, &stream));
    s = Stream(stream);
    TRY(bs_vmm_reserve(rt, rank, weight_bytes, &model));
    TRY(bs_vmm_address(model, &a));
    weights = (Byte *)a;
    Arena plan{};
    w.layout(plan, cache.cap);
    cache.layout(plan);
    state_bytes = plan.used;
    TRY(bs_vmm_reserve(rt, rank, state_bytes, &state));
    TRY(bs_vmm_address(state, &a));
    buffer = (Byte *)a;
    Arena arena{buffer};
    w.layout(arena, cache.cap);
    cache.layout(arena);
    return BS_OK;
}
bs_status_t Rank::embed(Step p, bool draft) {
    embedding<<<dim3(8, p.rows()), 256, 0, s>>>(p, param("embed"), peer->param("embed"),
                                                draft ? w.x : w.res, rank, !draft);
    return status(cudaGetLastError());
}
bs_status_t Rank::head(const BF *x, int rows, bool draft) {
    linear(at("head"), x, (BF *)w.logits, rows, Vocab, H, true);
    if (draft)
        return shard_top16(rows, w.logits, Vocab, rank * Vocab, Vocab, w.top, s);
    argmax<false><<<dim3(128, rows), 256, 0, s>>>(w.logits, w.partial, w.out, rank * Vocab);
    argmax<true><<<dim3(1, rows), 256, 0, s>>>(w.logits, w.partial, w.out, rank * Vocab);
    return status(cudaGetLastError());
}
bs_status_t Rank::forward(Step p) {
    if (p.flags & Q4_PROPOSE)
        return propose(p);
    bool first = p.flags & Begin;
    if (first)
        TRY(embed(p, false));
    for (int l = first ? 0 : 1; l < (first ? 1 : 40); l++) {
        std::string key = std::to_string(l) + ".";
        if (l == 1)
            TRY(engram(p));
        int tap = (p.flags & Q4_CONTEXT) && l >= 20 && l % 4 == 0 ? (l - 20) / 4 : -1;
        hc(p, key + "attn", l > 1, false, tap);
        if (l % 4 == 3)
            qsa(p, l, key, p.flags & Long);
        else
            gdn(p, l, key);
        TRY(reduce(p.rows()));
        hc(p, key + "mlp", true);
        moe(p, key);
        TRY(reduce(p.rows()));
    }
    if (first)
        return status(cudaGetLastError());
    if (!(p.flags & Q4_NO_HEAD)) {
        hc(p, "final", true, true);
        int first = p.prefill() ? p.rows() - 1 : 0;
        TRY(head(w.x + first * H, p.rows() - first, false));
    }
    if (p.flags & Q4_CONTEXT)
        TRY(context(p));
    return status(cudaGetLastError());
}
bs_status_t Rank::run(int batch, int width, int flags, bool capture, bool warm) {
    CUDA(cudaSetDevice(rank));
    Step p{w.in, batch, width, flags};
    if (!capture)
        return forward(p);
    int key = (flags << 12) | (batch << 7) | width;
    auto &graph = graphs[key];
    if (!graph) {
        TRY(bs_graph_begin(rt, s));
        auto rc = forward(p);
        TRY(bs_graph_end(rt, s, &graph));
        TRY(rc);
    }
    return warm ? BS_OK : bs_graph_launch(graph, s);
}
void Rank::clear_graphs() {
    for (auto &g : graphs)
        if (g.second)
            bs_graph_destroy(g.second);
    graphs.clear();
}
Rank::~Rank() {
    if (!rt)
        return;
    cudaSetDevice(rank);
    if (s)
        cudaStreamSynchronize(s);
    clear_graphs();
    if (state)
        bs_vmm_release(state);
    if (model)
        bs_vmm_release(model);
    if (s)
        bs_stream_destroy(s);
}
} // namespace q4
using namespace q4;
struct bs_qwen4 {
    struct Runtime {
        bs_runtime *value{};
        ~Runtime() {
            if (value)
                bs_runtime_destroy(value);
        }
    } runtime;
    Rank ranks[2];
    bool graphs{}, awake{};
    Q4Input *input{};
    Q4Output *output{};
    BF *ple{};
    float *logits{};
    ~bs_qwen4() {
        for (auto &r : ranks)
            if (r.s) {
                cudaSetDevice(r.rank);
                cudaStreamSynchronize(r.s);
            }
        if (input)
            cudaFreeHost(input);
        if (output)
            cudaFreeHost(output);
        if (ple)
            cudaFreeHost(ple);
        if (logits)
            cudaFreeHost(logits);
    }
    bs_status_t init(size_t bytes, int cap, int batch, bool draft, const bs_kv_config_t &kv) {
        int devices[] = {0, 1};
        TRY(bs_runtime_create(devices, 2, &runtime.value));
        for (int i = 0; i < 2; i++) {
            auto &r = ranks[i];
            r.rank = i;
            r.rt = runtime.value;
            r.peer = &ranks[1 - i];
            r.weight_bytes = bytes;
            r.cache.cap = cap;
            r.cache.batch = batch;
            r.cache.slots = draft ? 8 : 1;
            REQUIRE(r.cache.kv.init(kv, 2));
            TRY(r.allocate());
        }
        CUDA(cudaMallocHost(&input, sizeof(Q4Input)));
        CUDA(cudaMallocHost(&output, 2 * sizeof(Q4Output)));
        CUDA(cudaMallocHost(&ple, Rows * H * sizeof(BF)));
        memset(ple, 0, Rows * H * sizeof(BF));
        CUDA(cudaMallocHost(&logits, 2 * Rows * Vocab * sizeof(float)));
        return BS_OK;
    }
    bs_status_t stream_blocks(bs_q4_reader &reader, const Q4Tensor *ts, size_t n) {
        REQUIRE(reader.partition(ts, n));
        std::vector<std::future<bs_status_t>> workers;
        for (int i = 0; i < 4; i++)
            workers.push_back(std::async(std::launch::async, [&, i]() -> bs_status_t {
                Reader uploaders[2];
                if (!i) {
                    for (int r = 0; r < 2; r++) {
                        const auto &host = reader.mapped.rank[r];
                        TRY(uploaders[r].copy(ranks[r], host.data(), host.size()));
                    }
                }
                while (auto slot = reader.acquire()) {
                    for (int r = 0; r < 2; r++) {
                        auto &parts = reader.batches[slot->job].rank[r];
                        if (slot->valid)
                            for (auto &part : parts)
                                part.src = slot->bytes + part.file_offset;
                        TRY(uploaders[r].copy(ranks[r], parts.data(), parts.size()));
                    }
                    reader.release(slot);
                }
                return BS_OK;
            }));
        for (auto &job : workers)
            TRY(job.get());
        return BS_OK;
    }
    bs_status_t upload(const Q4Tensor *ts, size_t n, bool wake, bs_q4_reader *direct) {
        REQUIRE(!awake && ts && n);
        for (auto &r : ranks) {
            if (wake) {
                TRY(bs_vmm_restore(r.model, nullptr, r.weight_bytes));
                TRY(bs_vmm_restore(r.state, nullptr, r.state_bytes));
            }
            r.matrices.clear();
            for (size_t i = 0; i < n; i++) {
                auto &t = ts[i];
                REQUIRE(t.src && t.rows > 0 && t.bytes && !(t.bytes % t.rows) && t.split >= 0 &&
                        t.split <= 2);
                bool quant = t.scale != SIZE_MAX;
                REQUIRE(t.offset <= r.weight_bytes &&
                        t.bytes / (quant ? 2 : 1) <= r.weight_bytes - t.offset);
                REQUIRE(!quant || (t.scale <= r.weight_bytes &&
                                   size_t(t.rows) * 4 <= r.weight_bytes - t.scale));
                if (t.name)
                    REQUIRE(r.matrices
                                .emplace(t.name,
                                         Matrix{r.weights + t.offset,
                                                quant ? (float *)(r.weights + t.scale) : nullptr})
                                .second);
            }
        }
        std::vector<std::future<bs_status_t>> tasks;
        if (direct) {
            TRY(stream_blocks(*direct, ts, n));
        } else {
            // Walk disjoint contiguous file ranges in parallel. Match both
            // ranks' ranges so row splits share the same page faults. Avoid
            // populating a second mapping or reading discarded MTP tensors.
            constexpr int Readers = 5;
            size_t total = 0, done = 0, last = 0;
            for (size_t j = 0; j < n; j++)
                total += ts[j].bytes;
            for (int k = 1; k <= Readers; k++) {
                size_t first = last;
                while (last < n && done < total * k / Readers)
                    done += ts[last++].bytes;
                for (int i = 0; i < 2; i++)
                    tasks.push_back(std::async(std::launch::async, [&, i, first, last] {
                        Reader reader;
                        return reader.copy(ranks[i], ts + first, last - first);
                    }));
            }
            for (auto &t : tasks)
                TRY(t.get());
        }
        for (auto &r : ranks)
            tasks.push_back(std::async(std::launch::async, [&r]() -> bs_status_t {
                CUDA(cudaSetDevice(r.rank));
                return r.pack();
            }));
        for (auto &t : tasks)
            if (t.valid())
                TRY(t.get());
        awake = true;
        return BS_OK;
    }
    bs_status_t execute(int b, int width, int flags, bool warm, float *read = nullptr) {
        // Repeated chunk widths share a graph. Bound prefill variants so
        // adversarial prompt lengths cannot grow the graph cache forever.
        int key = (flags << 12) | (b << 7) | width;
        bool graph = graphs && (!(flags & Q4_PREFILL) || ranks[0].graphs.size() < 48 ||
                                ranks[0].graphs.count(key));
        auto submit = [&](int i) -> bs_status_t {
            auto &r = ranks[i];
            CUDA(cudaSetDevice(i));
            auto s = r.s;
            if (!warm) {
                if (flags & (Begin | Q4_PROPOSE))
                    CUDA(cudaMemcpyAsync(r.w.in, input, sizeof(*input), cudaMemcpyHostToDevice, s));
                else
                    CUDA(cudaMemcpyAsync(r.w.ple, ple, b * width * H * sizeof(BF),
                                         cudaMemcpyHostToDevice, s));
            }
            struct ArenaScope {
                ~ArenaScope() { model_scratch = nullptr; }
            } scope;
            model_scratch = &r.w.scratch;
            TRY(r.run(b, width, flags, graph, warm));
            if (!warm && !(flags & (Q4_NO_HEAD | Begin))) {
                CUDA(cudaMemcpyAsync(output + i, r.w.out, sizeof(*output), cudaMemcpyDeviceToHost,
                                     s));
                if (read) {
                    int rows = flags & Q4_PREFILL ? 1 : b * width;
                    CUDA(cudaMemcpyAsync(logits + i * Rows * Vocab, r.w.logits,
                                         rows * Vocab * sizeof(float), cudaMemcpyDeviceToHost, s));
                }
            }
            return BS_OK;
        };
        // Captured graphs enqueue independently. Eager prefill uses concurrent
        // host submitters so neither device blocks submission of its peer.
        if (!graph || warm || !ranks[0].graphs.count(key)) {
            auto a = std::async(std::launch::async, submit, 0);
            auto rc = submit(1);
            TRY(a.get());
            TRY(rc);
        } else {
            TRY(submit(0));
            TRY(submit(1));
        }
        if (!warm && !(flags & Begin))
            for (auto &r : ranks)
                TRY(bs_stream_sync(r.s));
        return BS_OK;
    }
};

extern "C" bs_status_t bs_qwen4_create(size_t bytes, int cap, int batch, int draft, int graphs,
                                       const bs_kv_config_t *kv, bs_qwen4 **out) try {
    REQUIRE(kv && out && bytes && batch > 0 && batch <= 8 && cap > 0 && cap <= 500096 &&
            !(cap % 128));
    *out = nullptr;
    auto e = std::make_unique<bs_qwen4>();
    e->graphs = graphs;
    TRY(e->init(bytes, cap, batch, draft, *kv));
    *out = e.release();
    return BS_OK;
} catch (...) {
    return BS_OUT_OF_MEMORY;
}

extern "C" bs_q4_reader *bs_q4_reader_start(const Q4File *files, size_t n) try {
    auto reader = std::make_unique<bs_q4_reader>();
    return files && reader->start(files, n) ? reader.release() : nullptr;
} catch (...) {
    return nullptr;
}
extern "C" void bs_q4_reader_destroy(bs_q4_reader *reader) { delete reader; }
extern "C" bs_status_t bs_qwen4_upload(bs_qwen4 *e, const Q4Tensor *t, size_t n, int wake,
                                       bs_q4_reader *reader) try {
    REQUIRE(e);
    return e->upload(t, n, wake, reader);
} catch (const std::exception &err) {
    fprintf(stderr, "Qwen4 upload: %s\n", err.what());
    return BS_CUDA_ERROR;
}

extern "C" bs_status_t bs_qwen4_capture(bs_qwen4 *e, int batch) try {
    REQUIRE(e && e->awake && batch > 0 && batch <= e->ranks[0].cache.batch);
    if (!e->graphs)
        return BS_OK;
    TRY(e->execute(batch, 1, Begin, true));
    TRY(e->execute(batch, 1, 0, true));
    if (e->ranks[0].cache.slots > 1) {
        TRY(e->execute(batch, 8, Q4_PROPOSE, true));
        TRY(e->execute(batch, 8, Begin | Q4_CONTEXT, true));
        TRY(e->execute(batch, 8, Q4_CONTEXT, true));
    }
    return BS_OK;
} catch (...) {
    return BS_CUDA_ERROR;
}

extern "C" bs_status_t bs_qwen4_run(bs_qwen4 *e, const Q4Input *in, Q4Lookup lookup, void *context,
                                    int b, int width, int flags, Q4Output *out, float *read) try {
    REQUIRE(e && e->awake && in && out && b > 0 && b <= e->ranks[0].cache.batch && width > 0 &&
            width <= Rows / b);
    auto &c = e->ranks[0].cache;
    REQUIRE(!(flags & ~15) && (!(flags & (Q4_PROPOSE | Q4_CONTEXT)) || c.slots == 8));
    REQUIRE(flags & Q4_PREFILL ? b == 1 : (width == 1 || (width == 8 && c.slots == 8)));
    REQUIRE(!(flags & Q4_PROPOSE) || (width == 8 && !read && flags == Q4_PROPOSE));
    for (int j = 0; j < b; j++) {
        REQUIRE(in->seq[j] >= 0 && in->seq[j] < c.batch && in->pos[j] >= 0 &&
                in->pos[j] <= c.cap - width);
        for (int k = 0; k < j; k++)
            REQUIRE(in->seq[j] != in->seq[k]);
        if (in->pos[j] + width >= 2052)
            flags |= Long;
    }
    for (int t = 0; t < b * width; t++)
        REQUIRE(unsigned(in->ids[t]) < 2 * Vocab);
    *e->input = *in;
    if (!(flags & Q4_PROPOSE)) {
        REQUIRE(lookup && context);
        // Split the graphs at the only host dependency. Both ranks run
        // layer zero while the owner resolves Engram rows into pinned RAM.
        TRY(e->execute(b, width, flags | Begin, false));
        if (lookup(context, reinterpret_cast<uint16_t *>(e->ple))) {
            for (auto &r : e->ranks)
                TRY(bs_stream_sync(r.s));
            return BS_INVALID_ARGUMENT;
        }
    }
    TRY(e->execute(b, width, flags, false, read));
    if (flags & Q4_NO_HEAD)
        return BS_OK;
    *out = e->output[0];
    if (flags & Q4_PROPOSE)
        return BS_OK;
    int rows = flags & Q4_PREFILL ? 1 : b * width;
    for (int j = 0; j < rows; j++) {
        auto right = e->output[1].best[j];
        if (right.score > out->best[j].score)
            out->best[j] = right;
        if (read)
            for (int i = 0; i < 2; i++)
                memcpy(read + (2 * j + i) * Vocab, e->logits + (i * Rows + j) * Vocab,
                       Vocab * sizeof(float));
    }
    return BS_OK;
} catch (const std::exception &err) {
    fprintf(stderr, "Qwen4 step: %s\n", err.what());
    return BS_CUDA_ERROR;
}

extern "C" bs_status_t bs_qwen4_sleep(bs_qwen4 *e) {
    REQUIRE(e && e->awake);
    e->awake = false;
    for (auto &r : e->ranks) {
        TRY(bs_stream_sync(r.s));
        r.clear_graphs();
    }
    for (auto &r : e->ranks) {
        TRY(bs_vmm_sleep(r.state, nullptr, r.state_bytes));
        TRY(bs_vmm_sleep(r.model, nullptr, r.weight_bytes));
    }
    return BS_OK;
}
extern "C" void bs_qwen4_destroy(bs_qwen4 *e) { delete e; }
