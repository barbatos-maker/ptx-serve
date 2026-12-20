#pragma once
#include "kv_compress.cuh"
#include "inkling2.h"
#include <atomic>
#include <map>
#include <thread>
#include <string>
#include <vector>
#include <algorithm>

// Fill otherwise idle SMs during a one-row attention, residual mix or
// peer exchange. The hint never changes the ordered MMA accumulation.
// A packed BF16 tile has 16 output channels. Touch its first 8 KiB.
struct WeightPrefetch {
    static constexpr int elements = 128 / sizeof(BF), linesPerTile = 64;
    const BF *base{};
    int lines{}, stride = linesPerTile;
    static WeightPrefetch tiles(const BF *p, int n, int k) {
        return {p, (n / 16) * linesPerTile, 16 * k / elements};
    }
    static WeightPrefetch dense(const BF *p, int n, int k) { return {p, n * k / elements}; }
    int blocks() const { return lines ? 36 : 0; }
    __device__ void run(int start) const {
        for (int i = (blockIdx.x - start) * blockDim.x + threadIdx.x; i < lines;
             i += (gridDim.x - start) * blockDim.x) {
            int line = (i / linesPerTile) * stride + i % linesPerTile;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(base + elements * line));
        }
    }
};
bs_status_t ink_expert_row(const bs_tensor_t *, const BF *, BF *, const float *, const float *,
                           int *, float *, int, Stream);
void mix_controller(const BF *, const float *, const float *, float *, int, const BF *,
                    const float *, const float *, float *, BF *, int, Stream, WeightPrefetch);
void bank_mix(const BF *, const float *, const float *, float *, int, Stream);
void norm_mix(const BF *, const float *, const float *, BF *, int, int, int, const BF *, const BF *,
              const BF *, Stream);
bs_status_t ink_top16(int, const float *, int, int, int, bs_candidate_t *, void *);
bs_status_t ink_reduce(bs_runtime *, int, BF *, BF *, BF *, int, Stream);
bs_status_t ink_select(bs_selector_t, const bs_candidate_t *, const bs_candidate_t *, InkInput *,
                       int, Stream);
namespace ink {
constexpr int H = 2304, Vocab = 100512, Valid = 200058, MaxRows = 64;
constexpr int Swa = 1024 + MaxRows, DraftRing = 2048 + MaxRows, ConvRing = 3 + MaxRows;
constexpr int Streams = 2 * 512 + 2 * H;
constexpr int Spec = 1, Context = 2, Last = 4, NoHead = 8, Short = 16;
inline int heads(int flags) { return 1 + ((flags >> 5) & 7); }
constexpr size_t MiB = 1048576;
struct Weight {
    Byte *ptr;
    float *scale;
    BF *packed{};
    int rows{}, words{};
};
struct Arena {
    Byte *ptr;
    size_t size = 0;
    template <class T> T *get(size_t n) {
        size_t off = size;
        size += (sizeof(T) * n + 255) & ~size_t(255);
        return ptr ? reinterpret_cast<T *>(ptr + off) : nullptr;
    }
};
struct Cache {
    Byte *global, *local;
    BF *draft, *conv;
    size_t slots;
    int batch;
    // Split pages store all logical visits in token-major order. The
    // original E4M3/E4M3 path keeps visit-major interleaved storage.
    split_kv::Layout full, window;
    bool configure(bs_kv_config_t c) {
        return c.block_tokens == 16 && full.init(c, 8 * 4) && window.init(c, 40 * 4);
    }
    size_t bytes() const {
        return slots * full.token_bytes + size_t(batch) * Swa * window.token_bytes;
    }
    void layout(Arena &a, size_t capacity, int b) {
        slots = capacity;
        batch = b;
        global = a.get<Byte>(slots * full.token_bytes);
        local = a.get<Byte>(size_t(b) * Swa * window.token_bytes);
        draft = a.get<BF>(size_t(b) * 5 * DraftRing * 1024);
        conv = a.get<BF>(size_t(b) * 48 * ConvRing * Streams);
    }
};
struct Work {
    int pref = 0;
    bool single = false, merged = false;
    BF *inbox;
    InkInput *in;
    InkOutput *out;
    bs_candidate_t *list;
    BF *exchange, *stack, *bank, *x, *qkv, *attn, *tmp, *aux, *res, *hidden, *wide, *delta, *pair,
        *low;
    float *dst, *msg, *r0, *up, *route, *gamma, *logits, *edges, *unary;
    int *ids;
    static constexpr size_t TileBytes = 720 * MiB;
    Byte *packed;
    ScratchArena scratch;
    void layout(Arena &a) {
        constexpr int R = MaxRows, N = R * H;
        in = a.get<InkInput>(1);
        out = a.get<InkOutput>(1);
        list = a.get<bs_candidate_t>(R * 16);
        exchange = a.get<BF>(N);
        inbox = a.get<BF>(2 * N);
        stack = a.get<BF>(N * 5);
        bank = a.get<BF>(N * 2);
        x = a.get<BF>(N * 3);
        qkv = a.get<BF>(R * 4352);
        attn = a.get<BF>(N);
        tmp = a.get<BF>(N);
        aux = a.get<BF>(N * 4);
        res = a.get<BF>(N);
        hidden = a.get<BF>(N);
        wide = a.get<BF>(N * 3);
        delta = a.get<BF>(R * 576);
        pair = a.get<BF>(N * 6);
        low = a.get<BF>(R * 3 * 64);
        dst = a.get<float>(N * 3);
        msg = a.get<float>(N * 4);
        r0 = a.get<float>(N);
        up = a.get<float>(N * 3);
        route = a.get<float>(R * 128);
        gamma = a.get<float>(R * 8);
        ids = a.get<int>(R * 8);
        logits = a.get<float>(R * Vocab);
        unary = a.get<float>(R * 16);
        edges = a.get<float>(R * 256);
        packed = a.get<Byte>(TileBytes);
        scratch = {a.get<Byte>(16 * MiB), 0, 16 * MiB};
    }
};
struct Profile {
    using Item = std::pair<std::string, cudaEvent_t>;
    std::map<int, std::vector<Item>> items;
    int recording = 0;
    void mark(Stream s, const std::string &label) {
        if (!recording) return;
        cudaEvent_t ev;
        cudaEventCreate(&ev);
        cudaEventRecordWithFlags(ev, s, cudaEventRecordExternal);
        items[recording].emplace_back(label, ev);
    }
    void report() {
        for (auto &[key, v] : items) {
            std::map<std::string, float> times;
            for (size_t j = 1; j < v.size(); j++) {
                float t = 0;
                cudaEventElapsedTime(&t, v[j - 1].second, v[j].second);
                times[v[j].first] += t;
            }
            fprintf(stderr, "profile %d", key);
            for (auto &[op, ms] : times)
                fprintf(stderr, " %s=%.3f", op.c_str(), ms);
            fprintf(stderr, "\n");
            for (auto &item : v)
                cudaEventDestroy(item.second);
        }
    }
};
struct Rank {
    Profile profile;
    int rank;
    Stream s{};
    bs_runtime *rt;
    bs_vmm_t *model{}, *state{};
    Byte *weights{}, *buffer{};
    Byte *staged{};
    float *maxima{};
    size_t weight_bytes{}, state_bytes{};
    void *backup{};
    std::map<std::string, Weight> tensors;
    Work w;
    Cache kv;
    Rank *other;
    std::map<int, bs_graph_t *> graphs;
    bs_status_t allocate(size_t, size_t, int);
    bs_status_t upload(std::vector<InkTensor> const &);
    bs_status_t measure(std::vector<InkTensor> const &);
    bs_status_t quant(std::vector<InkTensor> const &);
    bs_status_t execute(int batch, int width, int flags, bool warm);
    bs_status_t forward(int batch, int width, int flags);
    bs_status_t draft(int batch);
    bs_status_t context(int rows);
    bs_status_t suspend(bool wake);
    void destroy();
    bs_status_t reduce(int m) {
        return ink_reduce(rt, rank, w.exchange, w.inbox, other->w.inbox, m * H, s);
    }
    const BF *bf16(const std::string &name) const {
        auto &t = tensors.at(name);
        return t.packed ? t.packed : (const BF *)t.ptr;
    }
    const BF *raw(const std::string &name) const { return (const BF *)tensors.at(name).ptr; }
    bs_status_t matmul(const void *, const void *, void *, int, int, int, bool = false,
                       bool = false, int = 0);
    bs_status_t qkv_projection(const std::string &, int, bool);
    const float *fp32(const std::string &name) const { return (const float *)tensors.at(name).ptr; }
    bs_status_t linear(const std::string &, const BF *, BF *, int, int, int);
    bs_status_t head(const BF *, int, bool);
    void finish_row(const BF *, BF *, BF *, int, bool, bool, bool, WeightPrefetch);
    bs_status_t moe(const std::string &, bool, int);
    bs_status_t controllers(const std::string &, int, bool, bool);
    bs_status_t attention(const std::string &, int, int, bool, bool);
};
void project_taps(const BF *, const BF *, const BF *, BF *, int, Stream);
void project_low(const BF *, const BF *, void *, int, int, Stream);
void append(Work &, Cache &, int, int, Stream);
void draft_attention(Work &, Cache &, int, int, Stream);
} // namespace ink
