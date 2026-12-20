#pragma once
#include "kv_compress.cuh"
#include "qwen4.h"
#include <map>
#include <string>
#include <algorithm>

// The common two-inbox exchange supports up to 64x2304 BF16 values.
bs_status_t ink_reduce(bs_runtime *, int, BF *, BF *, BF *, int, Stream);
bs_status_t shard_top16(int, const float *, int, int, int, bs_candidate_t *, void *);

namespace q4 {
constexpr int H = 2048, Vocab = 124160, Rows = 64, Ring = 128, Window = 2048 + Rows;
constexpr int State = 16 * 128 * 128;
struct Matrix {
    Byte *data;
    float *scale;
    const BF *bf16() const { return (const BF *)data; }
};
struct Arena {
    Byte *base;
    size_t used = 0;
    template <class T> T *get(size_t count) {
        auto p = base ? reinterpret_cast<T *>(base + used) : nullptr;
        used += (count * sizeof(T) + 255) & ~size_t(255);
        return p;
    }
};
// Absolute positions, never offsets into a packed verification batch.
// The committed length is the sole publication point for all five caches.
struct Step {
    const Q4Input *in;
    int batch, width, flags;
    __host__ __device__ int rows() const { return batch * width; }
    __device__ int seq(int t) const { return in->seq[t / width]; }
    __device__ int pos(int t) const { return in->pos[t / width] + t % width; }
    __host__ __device__ bool prefill() const { return flags & Q4_PREFILL; }
    __host__ __device__ int physical() const {
        return prefill() ? (rows() <= 8 ? 8 : rows() <= 32 ? 32 : 64) : rows();
    }
};
struct Cache {
    split_kv::Layout kv;
    int cap, batch, slots;
    Byte *main, *index;
    BF *raw, *p, *z, *draft;
    float *state;
    void layout(Arena &a) {
        size_t b = batch, total = cap * b;
        main = a.get<Byte>(10 * total * kv.token_bytes);
        index = a.get<Byte>(10 * total / 4 * 128);
        raw = a.get<BF>(10 * b * Ring * 128);
        p = a.get<BF>(30 * b * Ring * 4096);
        z = a.get<BF>(b * Ring * 8192);
        state = a.get<float>(b * 30 * slots * State);
        draft = a.get<BF>(slots > 1 ? b * 5 * Window * 256 : 0);
    }
};
struct Work {
    Q4Input *in;
    Q4Output *out;
    BF *ple, *res, *norm, *mix, *inj, *x, *y, *inbox, *proj, *mid, *aux, *small, *conv, *gu, *down,
        *shared, *taps;
    float *router, *pi, *sx, *logits, *scores;
    int *ids, *groups;
    Byte *qx, *sf;
    bs_candidate_t *top, *partial;
    ScratchArena scratch;
    void layout(Arena &a, int cap) {
        in = a.get<Q4Input>(1);
        out = a.get<Q4Output>(1);
        ple = a.get<BF>(Rows * H);
        res = a.get<BF>(Rows * 8192);
        norm = a.get<BF>(Rows * 8192);
        mix = a.get<BF>(Rows * 256);
        inj = a.get<BF>(Rows * 4);
        x = a.get<BF>(Rows * H);
        y = a.get<BF>(Rows * H);
        inbox = a.get<BF>(2 * Rows * 2304);
        proj = a.get<BF>(Rows * 10240);
        mid = a.get<BF>(Rows * 8192);
        aux = a.get<BF>(Rows * 8192);
        small = a.get<BF>(Rows * 512);
        conv = a.get<BF>(Rows * 4096);
        gu = a.get<BF>(Rows * 8 * 512);
        down = a.get<BF>(Rows * 8 * H);
        shared = a.get<BF>(Rows * H);
        taps = a.get<BF>(Rows * 10240);
        router = a.get<float>(Rows * 256);
        pi = a.get<float>(Rows * 8);
        sx = a.get<float>(Rows);
        qx = a.get<Byte>(Rows * 10240);
        sf = a.get<Byte>(Rows * 128);
        ids = a.get<int>(Rows * 8);
        groups = a.get<int>(Rows * 512);
        logits = a.get<float>(Rows * Vocab);
        scores = a.get<float>(size_t(Rows) * cap / 4);
        top = a.get<bs_candidate_t>(Rows * 16);
        partial = a.get<bs_candidate_t>(Rows * 128);
        scratch = {a.get<Byte>(2 << 20), 0, 2 << 20};
    }
};
struct Rank {
    int rank{};
    bs_runtime *rt{};
    Rank *peer{};
    Stream s{};
    bs_vmm *model{}, *state{};
    Byte *weights{}, *buffer{};
    size_t weight_bytes{}, state_bytes{};
    std::map<std::string, Matrix> matrices;
    std::map<int, bs_graph_t *> graphs;
    Cache cache{};
    Work w{};
    Matrix at(const std::string &key) const { return matrices.at(key); }
    const BF *param(const std::string &key) const { return at(key).bf16(); }
    bs_status_t reduce(int rows) {
        return ink_reduce(rt, rank, w.y, w.inbox, peer->w.inbox, rows * H, s);
    }
    bs_status_t allocate();
    bs_status_t pack();
    bs_status_t embed(Step p, bool draft);
    bs_status_t forward(Step p);
    bs_status_t context(Step p);
    bs_status_t propose(Step p);
    bs_status_t head(const BF *x, int rows, bool draft);
    bs_status_t run(int batch, int width, int flags, bool capture, bool warm);
    void clear_graphs();
    ~Rank();
    void linear(Matrix weight, const BF *x, BF *y, int m, int n, int k, bool fp32 = false,
                bool prefill = false);
    void hc(Step p, const std::string &key, bool pending, bool final = false, int tap = -1);
    bs_status_t engram(Step p);
    void gdn(Step p, int layer, const std::string &key);
    void qsa(Step p, int layer, const std::string &key, bool sparse);
    void moe(Step p, const std::string &key);
};
constexpr int Long = 16;
__device__ inline float logistic(float x) { return __frcp_rn(1.f + __expf(-x)); }
__device__ inline float silu(float x) { return x * logistic(x); }
__device__ inline float gemma(float v, float rrms, float w) {
    float a = v * rrms;
    return bf(fmaf(a, w, a));
}
__device__ inline float rotate(float a, float b, int j, int pos, int half) {
    float angle = pos * powf(1.e7f, -float(j % half) / half);
    return bf(a * bf(cosf(angle)) + (j < half ? -b : b) * bf(sinf(angle)));
}
} // namespace q4
