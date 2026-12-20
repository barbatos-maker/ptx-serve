#pragma once
#include "muse_glimmer.h"
#include "kv_compress.cuh"
#include <algorithm>
#include <array>

namespace muse {
constexpr int H = 6656, D = 128, Q = 2048, I = 9984, V = MUSE_VOCAB / 2;
constexpr int Layers = 52, Rows = MUSE_ROWS, Batch = MUSE_BATCH, Window = 2048;
constexpr int Proj = Q + D + Q, QatProj = Proj + D, Block = 16, DraftKV = 512;
constexpr int DenseLimit = 8192;

// CT211 has 36 SMs per rank. While a small grid is waiting for a
// peer or reducing a row, use the remaining CTAs for coalesced L2 fills.
// The byte limits below are tuned for each projection's overlap window.
// Volatile keeps the complete 16-byte transaction even with no consumer
// in this kernel. Only immutable packed weights are read.
constexpr int Sms = 36, KiB = 1024;
constexpr int DraftNormBytes = 1280 * KiB;
__device__ __forceinline__ void prefetch_weights(const Byte *base, int start, int bytes) {
    int j = (blockIdx.x - start) * blockDim.x + threadIdx.x;
    for (; j < bytes / 16; j += (gridDim.x - start) * blockDim.x) {
        asm volatile("{ .reg .b32 a,b,c,d; ld.volatile.global.v4.u32 {a,b,c,d}, [%0]; }" ::"l"(
            base + j * 16));
    }
}
// Keep both reciprocal roundings from scaled_fp4_quant at E2M1 ties.
__device__ inline float quant_multiplier(Byte scale, float inverse) {
    if (!scale)
        return 0.f;
    auto rcp = [](float x) {
        float y;
        asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
        return y;
    };
    return inverse == 1.f ? __frcp_rn(from_e4(scale)) : rcp(from_e4(scale) * rcp(inverse));
}

// The two projections alternate dedicated inboxes. A rank cannot recycle
// an inbox until its peer has entered the intervening normalization.
inline int posted_offset(bool down) { return int(down) * Rows * H; }

// Merge the two K16 output fragments into four aligned 128-byte PCIe
// transactions, one per four query rows. Maintain identical BF16 rounding.
__device__ inline void post_tile(BF *remote, int col, float4 a, float4 b, float scale) {
    __shared__ __align__(16) BF scratch[4][Block * 16];
    int t = threadIdx.x % 32;
    auto row = scratch[threadIdx.x / 32];
    auto write = [&](float4 x, int r) {
        BF *dst = row + (r + t % 4 * 2) * 16 + t / 4;
        dst[0] = __float2bfloat16_rn(x.x * scale);
        dst[16] = __float2bfloat16_rn(x.y * scale);
        dst[8] = __float2bfloat16_rn(x.z * scale);
        dst[24] = __float2bfloat16_rn(x.w * scale);
    };
    write(a, 0);
    write(b, 8);
    __syncwarp();
    *(uint4 *)(remote + t / 8 * 4 * H + 4 * col + (t % 8) * 8) = ((uint4 *)row)[t];
}

struct Matrix {
    Byte *w, *sf;
    float a, b, c, d, input, up_input;
    uint2 *bias{};
};
struct Layer {
    Matrix qkg, o, gu, down;
    BF *v, *pre_attn, *post_attn, *pre_ff, *post_ff;
};
struct DraftLayer {
    Matrix qkv, o, gu, down;
    Matrix kv() const {
        Matrix p = qkv;
        p.w += Q * H / 2;
        p.sf += Q * H / 16;
        return p;
    }
    BF *pre[2], *base[2], *projection[2], *qn, *kn;
};
struct Draft {
    Matrix fc;
    BF *hidden, *last, *projection, *pred, *succ, *cache, *features, *delta, *tmp;
    bs_candidate_t *top;
    DraftLayer layers[5];
};
struct Step {
    MuseInput *in;
    int batch, width, pitch, mode;
    __host__ __device__ int rows() const { return batch * width; }
    __device__ int seq(int row) const { return in->seq[row / width]; }
    __device__ int pos(int row) const { return in->pos[row / width] + row % width; }
};
struct Cache {
    split_kv::Layout layout;
    Byte *data;
    int *table;
    int cap, ring, pages;
    __device__ size_t slot(int seq, int layer, int pos) const {
        int group = layer / 4, sub = layer % 4;
        int idx = sub == 3 ? (seq * 13 + group) * cap + pos
                           : ((seq * 13 + group) * 3 + sub) * ring + pos % ring;
        return layout.physical(table, idx);
    }
};
struct Work {
    MuseInput *in;
    BF *res, *x, *qkg, *qkg_aux, *v, *act, *partial, *inbox;
    Byte *qx, *sx;
    BF *tiles, *keys, *values, *prob, *queries;
    void *workspace;
    float *logits;
    bs_candidate_t *candidates;
    MuseOutput *out;
    float2 *trig;
    int *error;
    Signals *signal;
};
constexpr int Slots = 7 + Layers * 31 + 153;
enum class Encoding { Packed, E4M3, UE8M0, BFloat, Alpha, Input };
struct Span {
    Byte *dst;
    float *alpha;
    int rows, bytes, split;
    Encoding type;
};
struct Rank {
    bs_runtime *rt{};
    Rank *peer{};
    int id{};
    Stream s{};
    bs_vmm *model{}, *state{};
    size_t state_bytes{}, kv_bytes{}, weight_bytes{};
    Byte *weights{}, *arena{};
    std::array<Span, Slots> spans{};
    unsigned long long checksum{};
    unsigned long long *digest{};
    bs_status_t validate(bool wake);
    Cache cache{}, swa{};
    bool qat{}, draft{};
    int slot_count{}, batch_size{};
    Draft a{};
    Work w{};
    Matrix embed{}, head{};
    BF *last{};
    Layer layers[Layers]{};
    int pitches[2 * (Batch + 1)]{};
    bs_graph_t *graphs[2 * (Batch + 1)]{};
    ~Rank();
    void clear();
    bs_status_t allocate(int cap, int batch, bs_kv_config_t kv, bs_kv_config_t local);
    bs_status_t pack();
    bs_status_t forward(Step p, bool output);
    bs_status_t project(const Layer &l, int m);
    bs_status_t attention(Step p, int layer);
    void output_projection(const Layer &l, int m);
    void mlp(const Layer &l, int m);
    void lm_head(int m);
    bool verifying{}, tiled_attention{};
    void w4a16(Matrix, const BF *, BF *, int m, int n, int k, Stream, BF *remote = nullptr);
    void lookup(Step p);
    void join(BF *src, BF *dst, int m, int width, const Byte *future = nullptr);
    bs_status_t context(Step p);
    bs_status_t propose(Step p);
    void draft_gqa(bool pv, int batch, int length);
};
bs_status_t bf_gemm(cublasLtHandle_t, Stream, void *, const BF *, const BF *, BF *, int, int, int,
                    bool, int);
void init_cache(Rank &r);
bs_status_t pack_a16(Matrix, int n, int k, void *scratch, Stream);
bs_status_t rank_top20(Rank &, int, bs_candidate_t *, float *);
bs_status_t upload_pair(Rank *, const MuseTensor *, size_t, bool);
} // namespace muse
