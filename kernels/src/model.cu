#include "engine.cuh"
#include <sched.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <linux/futex.h>
#include <sys/mman.h>
#include <cstring>
#include <cerrno>
#include <chrono>
#include <future>

namespace ink {
namespace {
// One file cursor, two portable pinned slabs, and independent streams.
// Only reuse a slab after every rank that read from it has completed.
struct Transfer {
    size_t chunk() const { return (owner < 0 ? 32 : 8) * MiB; }
    Rank *ranks;
    int owner = -1;
    Byte *p{};
    cudaEvent_t done[2][2]{};
    unsigned turn = 0;
    // Only split the file cursor when every payload page is in RAM.
    // mincore inspects residency without faulting checkpoint data in.
    static bool resident(const std::vector<InkTensor> &ts) {
        size_t page = sysconf(_SC_PAGESIZE);
        std::vector<unsigned char> pages;
        for (auto &t : ts) {
            size_t start = t.file_offset / page * page;
            size_t len = t.file_offset - start + t.bytes * (t.split ? 2 : 1);
            pages.resize((len + page - 1) / page);
            void *addr = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, t.fd, start);
            if (addr == MAP_FAILED) return false;
            int rc = mincore(addr, len, pages.data());
            munmap(addr, len);
            if (rc || std::any_of(pages.begin(), pages.end(), [](Byte b) { return !(b & 1); }))
                return false;
        }
        return true;
    }
    bs_status_t init() {
        CUDA(cudaHostAlloc(&p, 3 * chunk(), cudaHostAllocPortable));
        for (int i = 0; i < 2; i++) {
            if (owner >= 0 && owner != i) continue;
            CUDA(cudaSetDevice(i));
            for (auto &e : done[i])
                CUDA(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        }
        return BS_OK;
    }
    bs_status_t copy(const InkTensor &t, size_t stage) {
        size_t bytes = t.bytes * (t.split ? 2 : 1), stride = t.bytes / t.rows;
        size_t begin = 0;
        if (owner >= 0 && t.split == 1) {
            begin = t.bytes * owner;
            bytes = begin + t.bytes;
        }
        for (size_t off = begin; off < bytes;) {
            size_t n = std::min(chunk(), bytes - off);
            if (t.split == 2) {
                n = std::min(n, chunk() / 2);
                n -= n % (2 * stride);
            }
            REQUIRE(n);
            int slab = turn++ % 2;
            for (auto &pair : done)
                if (pair[slab]) CUDA(cudaEventSynchronize(pair[slab]));
            auto b = p + slab * chunk();
            size_t filled = 0;
            while (filled < n) {
                ssize_t got = pread(t.fd, b + filled, n - filled, t.file_offset + off + filled);
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) {
                    fprintf(stderr, "short checkpoint read at %s + %zu\n", t.name, off + filled);
                    return BS_INVALID_ARGUMENT;
                }
                filled += got;
            }
            if (strstr(t.name, "_weight_scale") &&
                t.bytes == 64 * 2304 * size_t(strstr(t.name, "w13") ? 72 : 36))
                REQUIRE(!memchr(b, 255, n));
            if (strstr(t.name, "_denominator"))
                REQUIRE(n == 4 && *reinterpret_cast<float *>(b) == 2688.f);
            if (strstr(t.name, "_amax"))
                for (size_t j = 0; j < n / 4; j++) {
                    float x = reinterpret_cast<float *>(b)[j];
                    REQUIRE(x > 0 && std::isfinite(x));
                }
            for (int i = 0; i < 2; i++) {
                if (owner >= 0 && owner != i) continue;
                auto &r = ranks[i];
                auto dst = t.scale == SIZE_MAX ? r.weights + t.offset : r.staged + stage;
                size_t length = n, at = off;
                auto src = b;
                if (t.split == 1) {
                    size_t lo = i * t.bytes, begin = std::max(off, lo),
                           end = std::min(off + n, lo + t.bytes);
                    if (begin >= end) continue;
                    length = end - begin;
                    at = begin - lo;
                    src = b + (begin - off);
                } else if (t.split == 2) {
                    length = n / 2;
                    at = off / 2;
                    // Each rank gets the rows of one column interval.
                    // The extra slab holds both halves of this transfer.
                    src = p + 2 * chunk() + slab * chunk() / 2 + i * chunk() / 4;
                    REQUIRE(length <= chunk() / 4);
                    for (size_t j = 0; j < length; j += stride)
                        memcpy(src + j, b + 2 * j + i * stride, stride);
                }
                CUDA(cudaSetDevice(i));
                CUDA(cudaMemcpyAsync(dst + at, src, length, cudaMemcpyHostToDevice, r.s));
                CUDA(cudaEventRecord(done[i][slab], r.s));
            }
            off += n;
        }
        return BS_OK;
    }
    bs_status_t stream(const std::vector<InkTensor> &ts) {
        TRY(init());
        size_t pos = 0;
        for (const auto &t : ts) {
            TRY(copy(t, pos));
            if (t.scale != SIZE_MAX) pos += t.bytes;
        }
        for (auto &pair : done)
            for (auto e : pair)
                if (e) CUDA(cudaEventSynchronize(e));
        return BS_OK;
    }
    ~Transfer() {
        for (int i = 0; i < 2; i++) {
            if (owner >= 0 && owner != i) continue;
            cudaSetDevice(i);
            cudaStreamSynchronize(ranks[i].s);
            for (auto e : done[i])
                if (e) cudaEventDestroy(e);
        }
        if (p) cudaFreeHost(p);
    }
};
__global__ void row_max(const BF *x, float *out, int k) {
    float peak = 0;
    for (int i = threadIdx.x; i < k; i += 256)
        peak = fmaxf(peak, fabsf(float(x[blockIdx.x * k + i])));
    float v = block_reduce<true>(peak);
    if (!threadIdx.x) out[blockIdx.x] = v;
}
__global__ void peer_max(const float *x, const float *y, float *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    out[i] = fmaxf(x[i], y[i]);
}
} // namespace
bs_status_t Rank::allocate(size_t bytes, size_t cap, int batch) {
    void *stream, *addr;
    TRY(bs_stream_create(rt, rank, &stream));
    s = Stream(stream);
    weight_bytes = bytes;
    TRY(bs_vmm_reserve(rt, rank, bytes, &model));
    TRY(bs_vmm_address(model, &addr));
    weights = (Byte *)addr;
    Arena plan{nullptr};
    kv.layout(plan, cap, batch);
    w.layout(plan);
    state_bytes = plan.size;
    TRY(bs_vmm_reserve(rt, rank, state_bytes, &state));
    TRY(bs_vmm_address(state, &addr));
    buffer = (Byte *)addr;
    Arena a{buffer};
    kv.layout(a, cap, batch);
    w.layout(a);
    return BS_OK;
}

bs_status_t Rank::upload(const std::vector<InkTensor> &tensors_in) {

    size_t size = 0;
    for (auto &t : tensors_in)
        if (t.scale != SIZE_MAX) size += t.bytes;
    CUDA(cudaMalloc(&staged, size));
    CUDA(cudaMalloc(&maxima, 10 * H * sizeof(float)));
    for (auto &t : tensors_in) {
        Weight v{weights + t.offset, t.scale == SIZE_MAX ? nullptr : (float *)(weights + t.scale)};
        REQUIRE(this->tensors.emplace(t.name, v).second);
    }
    return BS_OK;
}
bs_status_t Rank::measure(const std::vector<InkTensor> &ts) {
    size_t pos = 0;
    int row = 0;
    for (auto &t : ts)
        if (t.scale != SIZE_MAX) {
            if (t.split == 2) {
                REQUIRE(t.rows == H && row < 10 * H);
                row_max<<<H, 256, 0, s>>>((BF *)(staged + pos), maxima + row, t.bytes / 2 / H);
                row += H;
            }
            pos += t.bytes;
        }
    REQUIRE(row == 10 * H);
    return status(cudaStreamSynchronize(s));
}
#include "repack.cuh"
bs_status_t Rank::quant(const std::vector<InkTensor> &ts) {
    // Local maxima stay immutable until both ranks have read them.
    auto reduced = (float *)w.scratch.base;
    peer_max<<<10 * H / 256, 256, 0, s>>>(maxima, other->maxima, reduced);
    size_t pos = 0;
    int row = 0;
    for (auto &t : ts)
        if (t.scale != SIZE_MAX) {
            auto v = tensors.at(t.name);
            TRY(bs_quantize(BS_DTYPE_FP8_E4M3, staged + pos, v.ptr, nullptr, v.scale,
                            t.split == 2 ? reduced + row : nullptr, 1, t.rows,
                            t.bytes / (2 * t.rows), s));
            if (t.split == 2) row += t.rows;
            pos += t.bytes;
        }
    TRY(pack_weights(*this, ts));
    return status(cudaStreamSynchronize(s));
}
bs_status_t Rank::suspend(bool wake) {
    CUDA(cudaSetDevice(rank));
    if (!wake) {
        REQUIRE(!backup);
        CUDA(cudaStreamSynchronize(s));
        TRY(bs_vmm_sleep(state, nullptr, state_bytes));
        CUDA(cudaDeviceGraphMemTrim(rank));
        backup = malloc(weight_bytes);
        if (!backup) return BS_OUT_OF_MEMORY;
        return bs_vmm_sleep(model, backup, weight_bytes);
    }
    REQUIRE(backup);
    TRY(bs_vmm_restore(model, backup, weight_bytes));
    free(backup);
    backup = nullptr;
    TRY(bs_vmm_restore(state, nullptr, state_bytes));
    void *a, *b;
    TRY(bs_vmm_address(model, &a));
    TRY(bs_vmm_address(state, &b));
    REQUIRE(a == weights && b == buffer);
    TRY(pack_decode(*this));
    CUDA(cudaStreamSynchronize(s));
    return BS_OK;
}
void Rank::destroy() {
    cudaSetDevice(rank);
    if (s) cudaStreamSynchronize(s);
    for (auto &entry : graphs)
        bs_graph_destroy(entry.second);
    profile.report();
    if (staged) cudaFree(staged);
    if (maxima) cudaFree(maxima);
    if (model) bs_vmm_release(model);
    if (state) bs_vmm_release(state);
    if (s) bs_stream_destroy(s);
    free(backup);
}
bs_status_t Rank::execute(int batch, int width, int flags, bool warm) {
    bool graph = (width == 1 && (flags & ~Short) == 0) ||
                 (width == 8 && (flags & ~Short) == (Spec | Context));
    int key = 2 * batch + (flags & Spec) + ((flags & Short) ? 32 : 0);
    auto &g = graphs[key];
    model_scratch = &w.scratch;
    if (graph && !g) {
        TRY(bs_graph_begin(rt, s));
        if (getenv("BS_PROFILE") && !rank) profile.recording = key;
        profile.mark(s, "start");
        auto ret = forward(batch, width, flags);
        profile.mark(s, "head");
        profile.recording = 0;
        TRY(bs_graph_end(rt, s, &g));
        TRY(ret);
    }
    if (!warm) {
        if (graph)
            TRY(bs_graph_launch(g, s));
        else
            TRY(forward(batch, width, flags));
    }
    model_scratch = nullptr;
    return BS_OK;
}
} // namespace ink

using namespace ink;
struct bs_inkling {
    static_assert(std::atomic<unsigned>::is_always_lock_free);
    static void notify(std::atomic<unsigned> &v) {
        syscall(SYS_futex, &v, FUTEX_WAKE_PRIVATE, 2, nullptr, nullptr, 0);
    }
    static void park(std::atomic<unsigned> &v, unsigned old) {
        syscall(SYS_futex, &v, FUTEX_WAIT_PRIVATE, old, nullptr, nullptr, 0);
    }
    bs_runtime *rt{};
    Rank ranks[2]{};
    std::thread workers[2];
    struct alignas(128) Signal {
        std::atomic<unsigned> done{0};
        int result = BS_OK;
    } signals[2];
    std::atomic<unsigned> epoch{0};
    enum Job { Stop, Upload, Cached, Measure, Quant, FreeStage, Warm, Run, Suspend, Resume } job;
    std::vector<InkTensor> sources;
    int batch, width, flags;
    InkInput *input{};
    InkOutput *output{};
    float *logits[2]{};
    bool read_logits;
    bs_status_t submit(Rank &r) {
        int i = r.rank;
        CUDA(cudaSetDevice(i));
        switch (job) {
        case Upload:
            return r.upload(sources);
        case Cached: {
            Transfer reader{ranks, i};
            return reader.stream(sources);
        }
        case Measure:
            return r.measure(sources);
        case Quant:
            return r.quant(sources);
        case FreeStage:
            CUDA(cudaFree(r.staged));
            r.staged = nullptr;
            CUDA(cudaFree(r.maxima));
            r.maxima = nullptr;
            return BS_OK;
        case Suspend:
            return r.suspend(false);
        case Resume:
            return r.suspend(true);
        case Warm:
            TRY(r.execute(batch, 1, Short, true));
            TRY(r.execute(batch, 8, Spec | Context | Short, true));
            TRY(r.execute(batch, 1, 0, true));
            return r.execute(batch, 8, Spec | Context, true);
        case Run:
            CUDA(cudaMemcpyAsync(r.w.in, input, sizeof(InkInput), cudaMemcpyHostToDevice, r.s));
            TRY(r.execute(batch, width, flags, false));
            if (!(flags & NoHead)) {
                CUDA(cudaMemcpyAsync(output + i, r.w.out,
                                     (flags & Spec) ? sizeof(InkOutput) : sizeof(output->best),
                                     cudaMemcpyDeviceToHost, r.s));
                if (read_logits) {
                    auto n = (flags & Last) ? heads(flags) : batch * width;
                    CUDA(cudaMemcpyAsync(logits[i], r.w.logits, n * Vocab * sizeof(float),
                                         cudaMemcpyDeviceToHost, r.s));
                }
            }
            return status(cudaStreamSynchronize(r.s));
        default:
            return BS_INVALID_ARGUMENT;
        }
    }
    void worker(int i) {
        cpu_set_t allowed;
        if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
            int count = 0;
            for (int c = 0; c < CPU_SETSIZE; c++)
                if (CPU_ISSET(c, &allowed) && count++ == i) {
                    cpu_set_t a;
                    CPU_ZERO(&a);
                    CPU_SET(c, &a);
                    pthread_setaffinity_np(pthread_self(), sizeof(a), &a);
                    break;
                }
        }
        unsigned last = 0;
        for (;;) {
            unsigned n;
            while ((n = epoch.load(std::memory_order_acquire)) == last) {
                // Park idle ranks without spins during sleep or between requests.
                park(epoch, last);
            }
            if (job == Stop) return;
            last = n;
            try {
                signals[i].result = submit(ranks[i]);
            } catch (const std::exception &e) {
                fprintf(stderr, "rank %d: %s\n", i, e.what());
                signals[i].result = BS_CUDA_ERROR;
            }
            signals[i].done.store(n, std::memory_order_release);
            notify(signals[i].done);
        }
    }
    bs_status_t dispatch(Job next) {
        job = next;
        unsigned e = epoch.fetch_add(1, std::memory_order_release) + 1;
        notify(epoch);
        int rc = BS_OK;
        for (auto &sig : signals) {
            while (sig.done.load(std::memory_order_acquire) != e)
                park(sig.done, e - 1);
            if (sig.result) rc = sig.result;
        }
        return rc;
    }
    bs_status_t init(size_t weight_bytes, size_t capacity, int max_batch) {
        auto start = std::chrono::steady_clock::now();
        auto tick = [&](const char *what) {
            if (getenv("BS_LOAD_PROFILE"))
                fprintf(stderr, "load %s %.6f\n", what,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                            .count());
        };
        // Overlap the read-only page-table probe with CUDA setup.
        auto resident =
            std::async(std::launch::async, [this] { return Transfer::resident(sources); });
        int devices[] = {0, 1};
        TRY(bs_runtime_create(devices, 2, &rt));
        CUDA(cudaMallocHost(&input, sizeof(InkInput)));
        CUDA(cudaMallocHost(&output, 2 * sizeof(InkOutput)));
        for (int i = 0; i < 2; i++) {
            auto &r = ranks[i];
            r.rt = rt;
            r.rank = i;
            r.other = &ranks[1 - i];
            TRY(r.allocate(weight_bytes, capacity, max_batch));
            CUDA(cudaMallocHost(&logits[i], MaxRows * Vocab * sizeof(float)));
            workers[i] = std::thread([this, i] { worker(i); });
        }
        tick("allocate");
        TRY(dispatch(Upload));
        tick("upload");
        if (resident.get()) {
            tick("resident");
            TRY(dispatch(Cached));
        } else {
            Transfer reader{ranks};
            TRY(reader.stream(sources));
        }
        tick("copied");
        TRY(dispatch(Measure));
        TRY(dispatch(Quant));
        tick("repacked");
        sources.clear();
        return dispatch(FreeStage);
    }
    ~bs_inkling() {
        job = Stop;
        epoch.fetch_add(1, std::memory_order_release);
        notify(epoch);
        for (auto &t : workers)
            if (t.joinable()) t.join();
        for (auto &r : ranks)
            if (r.rt) r.destroy();
        if (input) cudaFreeHost(input);
        if (output) cudaFreeHost(output);
        for (auto l : logits)
            if (l) cudaFreeHost(l);
        if (rt) bs_runtime_destroy(rt);
    }
};

bs_status_t bs_inkling_create(const InkTensor *src, size_t count, size_t bytes, size_t capacity,
                              size_t batch, const bs_kv_config_t *config, bs_inkling **out) {
    REQUIRE(src && count == 903 && out && capacity && capacity <= 500000 &&
            !(capacity % 16) && batch && batch <= 8 && config);
    *out = nullptr;
    auto e = new (std::nothrow) bs_inkling{};
    if (!e) return BS_OUT_OF_MEMORY;
    for (auto &r : e->ranks) {
        if (!r.kv.configure(*config)) {
            delete e;
            return BS_INVALID_ARGUMENT;
        }
    }
    bs_status_t ret;
    try {
        e->sources.assign(src, src + count);
        ret = e->init(bytes, capacity, batch);
    } catch (...) {
        ret = BS_OUT_OF_MEMORY;
    }
    if (ret)
        delete e;
    else
        *out = e;
    return ret;
}
bs_status_t bs_inkling_run(bs_inkling *e, const InkInput *in, int b, int width, int flags,
                           InkOutput *out, float *logits) {
    REQUIRE(e && in && out && b > 0 && b <= e->ranks[0].kv.batch && width > 0 &&
            width <= MaxRows / b && (!(flags & Spec) || width == 8));
    REQUIRE(!(flags & Last) || heads(flags) <= b * width);
    *e->input = *in;
    e->batch = b;
    e->width = width;
    e->flags =
        flags | (*std::max_element(in->positions, in->positions + b * width) < 128 ? Short : 0);
    e->read_logits = logits != nullptr;
    TRY(e->dispatch(bs_inkling::Run));
    if (flags & NoHead) return BS_OK;
    *out = e->output[0];
    int rows = (flags & Last) ? heads(flags) : b * width;
    for (int i = 0; i < rows; i++) {
        auto right = e->output[1].best[i];
        if (right.score > out->best[i].score) out->best[i] = right;
        if (logits) {
            memcpy(logits + i * Valid, e->logits[0] + i * Vocab, Vocab * sizeof(float));
            memcpy(logits + i * Valid + Vocab, e->logits[1] + i * Vocab,
                   (Valid - Vocab) * sizeof(float));
        }
    }
    return BS_OK;
}
bs_status_t bs_inkling_warm(bs_inkling *e, int b) {
    REQUIRE(e && b > 0 && b <= e->ranks[0].kv.batch);
    e->batch = b;
    return e->dispatch(bs_inkling::Warm);
}
bs_status_t bs_inkling_suspend(bs_inkling *e, int wake) {
    REQUIRE(e);
    return e->dispatch(wake ? bs_inkling::Resume : bs_inkling::Suspend);
}
size_t bs_inkling_kv_bytes(const bs_inkling *e) {
    return e ? e->ranks[0].kv.bytes() : 0;
}
void bs_inkling_destroy(bs_inkling *e) { delete e; }

// A host prefix stores only visible data, never unpublished ring tails.
// Pack and unpack use the same traversal, independent of the request slot.
bs_status_t bs_inkling_prefix(bs_inkling *e, int length, int seq, int base, void *data,
                              size_t *bytes, int restore) {
    REQUIRE(e && bytes && length > 0 && base >= 0 && seq >= 0 && seq < e->ranks[0].kv.batch &&
            size_t(base) + length <= e->ranks[0].kv.slots);
    size_t pos = 0;
    for (auto &r : e->ranks) {
        auto &k = r.kv;
        CUDA(cudaSetDevice(r.rank));
        auto span = [&](Byte *device, size_t n) -> bs_status_t {
            if (data && n) {
                REQUIRE(pos + n <= *bytes);
                auto host = (Byte *)data + pos;
                if (restore)
                    CUDA(cudaMemcpy(device, host, n, cudaMemcpyHostToDevice));
                else
                    CUDA(cudaMemcpy(host, device, n, cudaMemcpyDeviceToHost));
            }
            pos += n;
            return BS_OK;
        };
        auto ring = [&](Byte *device, int window, int cap, size_t stride) -> bs_status_t {
            int n = std::min(window, length), start = (length - n) % cap,
                first = std::min(n, cap - start);
            TRY(span(device + start * stride, first * stride));
            return span(device, (n - first) * stride);
        };
        if (k.full.interleaved_fp8()) {
            for (int i = 0; i < 8; i++)
                TRY(span(k.global + (i * k.slots + base) * 1024, length * 1024));
            for (int i = 0; i < 40; i++)
                TRY(ring(k.local + (i * k.batch + seq) * Swa * 1024, 1024, Swa, 1024));
        } else {
            // L2 prefixes are page-aligned, but a restore into a packed batch
            // may straddle physical pages. Preserve logical K-then-V order.
            REQUIRE(!(length % 16));
            if (!(base % 16)) {
                TRY(span(k.global + base * k.full.token_bytes, length * k.full.token_bytes));
            } else {
                for (int t = base; t < base + length; t += 16)
                    for (bool value : {false, true}) {
                        size_t stride = k.full.heads * (value ? k.full.v : k.full.k).head_bytes;
                        int n = 16 - t % 16;
                        TRY(span(k.global + k.full.offset(t, 0, value), n * stride));
                        TRY(span(k.global + k.full.offset(t + n, 0, value), (16 - n) * stride));
                    }
            }
            TRY(ring(k.local + seq * Swa * k.window.token_bytes, 1024, Swa, k.window.token_bytes));
        }
        for (int i = 0; i < 5; i++)
            TRY(ring((Byte *)(k.draft + (i * k.batch + seq) * DraftRing * 1024), 2048, DraftRing,
                     2048));
        for (int i = 0; i < 48; i++)
            TRY(ring((Byte *)(k.conv + (seq * 48 + i) * ConvRing * Streams), 3, ConvRing,
                     Streams * 2));
        if (data) CUDA(cudaStreamSynchronize(nullptr));
    }
    *bytes = pos;
    return BS_OK;
}
