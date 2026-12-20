#include "muse_glimmer.cuh"
#include <cstring>
#include <future>
#include <memory>

namespace muse {
void Rank::clear() {
    for (auto &g : graphs)
        if (g) {
            bs_graph_destroy(g);
            g = nullptr;
        }
}
Rank::~Rank() {
    if (!rt)
        return;
    cudaSetDevice(id);
    if (s)
        cudaStreamSynchronize(s);
    clear();
    if (state)
        bs_vmm_release(state);
    if (model)
        bs_vmm_release(model);
    if (s)
        bs_stream_destroy(s);
}
} // namespace muse

using namespace muse;
struct bs_muse {
    struct Runtime {
        bs_runtime *p{};
        ~Runtime() {
            if (p)
                bs_runtime_destroy(p);
        }
    } runtime;
    Rank r[2]{};
    int batch{};
    bool awake{}, graphs{};
    int score_rows{};
    MuseInput *input{};
    MuseOutput *output{};
    float *logits{};
    int *error{};
    ~bs_muse() {
        for (auto &a : r)
            if (a.s)
                bs_stream_sync(a.s);
        if (input)
            cudaFreeHost(input);
        if (output)
            cudaFreeHost(output);
        if (logits)
            cudaFreeHost(logits);
        if (error)
            cudaFreeHost(error);
    }
    bs_status_t init(int cap, bs_kv_config_t kv, bs_kv_config_t swa, bool qat, bool draft) {
        int devices[] = {0, 1};
        TRY(bs_runtime_create(devices, 2, &runtime.p));
        for (int i = 0; i < 2; i++) {
            r[i].id = i;
            r[i].rt = runtime.p;
            r[i].peer = &r[1 - i];
            r[i].qat = qat;
            r[i].draft = draft;
            TRY(r[i].allocate(cap, batch, kv, swa));
        }
        CUDA(cudaMallocHost(&input, sizeof(MuseInput)));
        CUDA(cudaMallocHost(&output, 2 * sizeof(MuseOutput)));
        CUDA(cudaMallocHost(&logits, 2 * batch * (qat ? Block : 1) * V * sizeof(float)));
        CUDA(cudaMallocHost(&error, 2 * sizeof(int)));
        return BS_OK;
    }
    // One graph per batch on each device. Changing the attention leading
    // dimension replaces the old graph instead of growing an unbounded cache.
    bs_status_t capture(int b, int pitch, bool draft = false) {
        int slot = b + (draft ? Batch + 1 : 0);
        auto build = [&](int i) -> bs_status_t {
            auto &a = r[i];
            auto &g = a.graphs[slot];
            if (g && a.pitches[slot] == pitch)
                return BS_OK;
            if (g) {
                TRY(bs_graph_destroy(g));
                g = nullptr;
            }
            a.pitches[slot] = pitch;
            TRY(bs_graph_begin(a.rt, a.s));
            auto rc = a.forward({a.w.in, b, draft ? Block : 1, pitch, draft ? 2 : 0}, true);
            TRY(bs_graph_end(a.rt, a.s, &g));
            return rc;
        };
        auto job = std::async(std::launch::async, build, 0);
        auto rc = build(1);
        TRY(job.get());
        return rc;
    }
    bs_status_t execute(int b, int width, int mode, MuseOutput *out, float *read) {
        int pitch = input->pitch;
        bool graph = graphs && ((width == 1 && !mode) || mode == 2) && out;
        int slot = b + (mode == 2 ? Batch + 1 : 0);
        int rows = mode >= 2 ? b * width : b;
        if (graph && (!r[0].graphs[slot] || r[0].pitches[slot] != pitch))
            TRY(capture(b, pitch, mode == 2));
        auto submit = [&](int i) -> bs_status_t {
            auto &a = r[i];
            CUDA(cudaSetDevice(i));
            auto s = a.s;
            CUDA(cudaMemcpyAsync(a.w.in, input, sizeof(*input), cudaMemcpyHostToDevice, s));
            if (graph)
                TRY(bs_graph_launch(a.graphs[slot], s));
            else
                TRY(a.forward({a.w.in, b, width, pitch, mode}, out != nullptr));
            if (out) {
                size_t bytes = mode == 2 && !i
                                   ? (read ? sizeof(*out) : offsetof(MuseOutput, conditional))
                                   : rows * sizeof(bs_candidate_t);
                CUDA(cudaMemcpyAsync(output + i, a.w.out, bytes, cudaMemcpyDeviceToHost, s));
            }
            if (read)
                CUDA(cudaMemcpyAsync(logits + i * rows * V, a.w.logits, rows * V * sizeof(float),
                                     cudaMemcpyDeviceToHost, s));
            CUDA(cudaMemcpyAsync(error + i, a.w.error, sizeof(int), cudaMemcpyDeviceToHost, s));
            return BS_OK;
        };
        if (graph) {
            TRY(submit(0));
            TRY(submit(1));
        } else {
            // Eager enqueue can backpressure the CPU before a peer barrier.
            auto job = std::async(std::launch::async, submit, 0);
            auto rc = submit(1);
            TRY(job.get());
            TRY(rc);
        }
        for (auto &a : r)
            TRY(bs_stream_sync(a.s));
        for (int i = 0; i < 2; i++)
            if (error[i])
                return error[i];
        if (mode == 2)
            *out = output[0];
        if (out)
            for (int j = 0; j < rows; j++) {
                auto a = output[0].best[j], z = output[1].best[j];
                out->best[j] = z.score > a.score ? z : a;
                if (read)
                    for (int i = 0; i < 2; i++)
                        memcpy(read + (2 * j + i) * V, logits + (i * rows + j) * V,
                               V * sizeof(float));
            }
        return BS_OK;
    }
};

extern "C" bs_status_t bs_muse_create(int cap, int batch, int graphs, const bs_kv_config_t *kv,
                                      const bs_kv_config_t *swa, int qat, int draft,
                                      bs_muse **out) try {
    REQUIRE(out);
    *out = nullptr;
    REQUIRE(kv && swa && (!draft || qat) && kv->block_tokens == swa->block_tokens &&
            kv->block_tokens <= 128 && cap > 0 && cap <= (qat ? 1048576 : 131072) &&
            cap % 128 == 0 && batch > 0 && batch <= Batch);
    auto e = std::make_unique<bs_muse>();
    e->batch = batch;
    e->graphs = graphs;
    TRY(e->init(cap, *kv, *swa, qat, draft));
    *out = e.release();
    return BS_OK;
} catch (...) {
    return BS_OUT_OF_MEMORY;
}

extern "C" bs_status_t bs_muse_upload(bs_muse *e, const MuseTensor *ts, size_t n, int wake) try {
    REQUIRE(e && !e->awake && ts);
    TRY(upload_pair(e->r, ts, n, wake));
    e->awake = true;
    return BS_OK;
} catch (...) {
    return BS_CUDA_ERROR;
}

extern "C" bs_status_t bs_muse_memory(bs_muse *e, MuseMemory *out) {
    REQUIRE(e && out);
    for (int i = 0; i < 2; i++) {
        auto &r = e->r[i];
        void *a;
        TRY(bs_vmm_address(r.model, &a));
        out->model[i] = uintptr_t(a);
        TRY(bs_vmm_address(r.state, &a));
        out->state[i] = uintptr_t(a);
        out->kv_bytes = r.kv_bytes;
        out->state_bytes = r.state_bytes;
        out->weight_bytes = r.weight_bytes;
    }
    return BS_OK;
}

extern "C" bs_status_t bs_muse_capture(bs_muse *e, int b) try {
    REQUIRE(e && e->awake && b > 0 && b <= e->batch);
    if (!e->graphs)
        return BS_OK;
    int pitch = std::min(e->r[0].qat ? 384 : 512, e->r[0].cache.cap);
    TRY(e->capture(b, pitch));
    return e->r[0].draft ? e->capture(b, pitch, true) : BS_OK;
} catch (...) {
    return BS_CUDA_ERROR;
}

extern "C" bs_status_t bs_muse_run(bs_muse *e, const MuseInput *in, int b, int width, int mode,
                                   MuseOutput *out, float *read) try {
    REQUIRE(e && e->awake && in && b > 0 && b <= e->batch && width > 0 &&
            width <= (e->r[0].qat ? Rows : 128) && mode >= 0 && mode <= 3 &&
            (mode == 0 || (mode == 3 ? e->r[0].qat : e->r[0].draft)) &&
            (mode < 2 ? (b == 1 || width == 1) : (out && width == Block)) && (!read || out) &&
            in->pitch > 0 && in->pitch <= e->r[0].cache.cap);
    for (int i = 0; i < b; i++) {
        REQUIRE(in->pos[i] >= 0 && in->pos[i] <= in->pitch - width && in->seq[i] >= 0 &&
                in->seq[i] < e->batch);
        for (int j = 0; j < i; j++)
            REQUIRE(in->seq[i] != in->seq[j]);
    }
    for (int j = 0; j < b * width; j++)
        REQUIRE(in->ids[j] < MUSE_VOCAB);
    *e->input = *in;
    e->input->write_logits = read != nullptr;
    e->score_rows = 0;
    TRY(e->execute(b, width, mode, out, read));
    e->score_rows = out && b == 1 ? (mode >= 2 ? width : 1) : 0;
    return BS_OK;
} catch (...) {
    return BS_CUDA_ERROR;
}

// The page table initialized in init_cache is identity and each layer
// begins on a page boundary. Copy both planes, including the partial page.
extern "C" bs_status_t bs_muse_fork(bs_muse *e, int src, int dst, int length, int draft) {
    REQUIRE(e && e->awake && src >= 0 && src < dst && dst < e->batch && length > 0 &&
            length <= e->r[0].cache.cap && (!draft || e->r[0].draft));
    for (auto &r : e->r) {
        CUDA(cudaSetDevice(r.id));
        for (auto kv : {r.cache, r.swa}) {
            int layers = kv.ring ? 39 : 13, cap = kv.ring ? kv.ring : kv.cap;
            int page = 1 << kv.layout.page_shift;
            size_t pitch = kv.layout.token_bytes * cap, stride = pitch * layers;
            size_t width = kv.layout.token_bytes * std::min(cap, div_up(length, page) * page);
            CUDA(cudaMemcpy2DAsync(kv.data + dst * stride, pitch, kv.data + src * stride, pitch,
                                   width, layers, cudaMemcpyDeviceToDevice, r.s));
        }
        if (draft) {
            constexpr int ring = Window + Block;
            constexpr int stride = ring * 2 * DraftKV;
            size_t pitch = e->batch * stride * sizeof(BF);
            CUDA(cudaMemcpy2DAsync(r.a.cache + dst * stride, pitch, r.a.cache + src * stride, pitch,
                                   std::min(length, ring) * 2 * DraftKV * sizeof(BF), 5,
                                   cudaMemcpyDeviceToDevice, r.s));
        }
        TRY(bs_stream_sync(r.s));
    }
    return BS_OK;
}

extern "C" bs_status_t bs_muse_sleep(bs_muse *e) {
    REQUIRE(e && e->awake);
    e->awake = false;
    e->score_rows = 0;
    for (auto &r : e->r) {
        TRY(bs_stream_sync(r.s));
        r.clear();
    }
    for (auto &r : e->r) {
        TRY(bs_vmm_sleep(r.state, nullptr, r.state_bytes));
        TRY(bs_vmm_sleep(r.model, nullptr, r.weight_bytes));
    }
    return BS_OK;
}
extern "C" void bs_muse_destroy(bs_muse *e) { delete e; }
extern "C" bs_status_t bs_muse_top20(bs_muse *e, int row, bs_candidate_t *out, float *sums) {
    REQUIRE(e && e->awake && row >= 0 && row < e->score_rows && out && sums);
    for (int i = 0; i < 2; i++)
        TRY(rank_top20(e->r[i], row, out + 20 * i, sums + i));
    return BS_OK;
}
