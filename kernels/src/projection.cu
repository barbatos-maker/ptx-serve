#include "engine.cuh"
namespace ink {
#include "matmul.cuh"
namespace {
__device__ __forceinline__ unsigned pair(const BF *x) {
    return *reinterpret_cast<const unsigned *>(x);
}
__device__ __forceinline__ void dot16(float4 &d, unsigned a, unsigned b, unsigned c, unsigned e,
                                      unsigned x, unsigned y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a), "r"(b), "r"(c), "r"(e), "r"(x), "r"(y));
}
#include "narrow.cuh"
// The wide low-M products have a single ordered K chain. Rounding a
// sum of independent partials changes expert choices on decode.
template <int K, bool Multi = false, int Warps = 4>
__global__ void projection(const BF *weight, const BF *input, BF *output, int m,
                           bool shared = false) {
    int lane = threadIdx.x % 32, tile = blockIdx.x * Warps + threadIdx.x / 32;
    int base = tile * 16, start = blockIdx.y * 8, stride = H;
    if constexpr (Multi) {
        if (base >= 4304) return;
        int seg = base < 1536   ? 0
                  : base < 1728 ? 1536
                  : base < 3264 ? 1728
                  : base < 3280 ? 3264
                  : base < 3792 ? 3276
                                : 3788;
        stride = seg == 0 || seg == 1728 ? 1536 : seg == 1536 ? 192 : seg == 3264 ? 12 : 512;
        if (seg >= 3276 && !shared) input += (seg == 3276 ? 1 : 2) * m * H;
        output += seg * m;
        base -= seg + (seg >= 3276 ? 4 : 0);
    }
    auto a = (const uint4 *)(weight + tile * 16 * K) + lane;
    auto b = input + min(start + lane / 4, m - 1) * K + 2 * (lane % 4);
    float4 d{};
#pragma unroll 48
    for (int j = 0; j < K; j += 16) {
        auto f = __ldcs(a + 2 * j);
        dot16(d, f.x, f.y, f.z, f.w, pair(b + j), pair(b + j + 8));
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        int t = start + 2 * (lane % 4) + j;
        if (t >= m) continue;
        int col = base + lane / 4;
        output[t * stride + col] = __float2bfloat16_rn(j ? d.y : d.x);
        if (col + 8 < stride) output[t * stride + col + 8] = __float2bfloat16_rn(j ? d.w : d.z);
    }
}
template <int Slices = 1>
__global__ void best_shard(float *logits, bs_candidate_t *best, int offset, int valid) {
    int row = blockIdx.x / Slices, t = threadIdx.x;
    logits += row * Vocab;
    float score = -CUDART_INF_F;
    int id = INT_MAX;
    for (int j = (blockIdx.x % Slices) * blockDim.x + t; j < valid; j += blockDim.x * Slices) {
        float l = 30.f * tanhf(logits[j] / 30.f);
        logits[j] = l;
        if (l > score) {
            score = l;
            id = j + offset;
        }
    }
    float peak = block_reduce<true>(score);
    __shared__ int winner;
    if (!t) winner = INT_MAX;
    __syncthreads();
    if (score == peak) atomicMin(&winner, id);
    __syncthreads();
    if (!t) best[blockIdx.x] = {peak, winner};
}
// Ties are resolved after the BF16 model's FP32 logit softcap, even
// when the caller only needs the ID. Distinct logits can saturate to 30.
__global__ void best_slice(const bs_candidate_t *part, bs_candidate_t *out) {
    auto x = part[threadIdx.x];
    float peak = warp_max(x.score);
    int id = __reduce_min_sync(0xffffffff, x.score == peak ? x.id : INT_MAX);
    if (!threadIdx.x) out[0] = {peak, id};
}
__global__ void prep_pair(const float *dst, const float *msg, BF *pair, int m, bool broadcast) {
    int j = blockIdx.x / 2, r = blockIdx.x % 2;
    auto v = r ? msg + j * H : dst + (broadcast ? j % m : j) * H;
    float sum[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
        float partial[4];
#pragma unroll
        for (int g = 0; g < 4; g++) {
            int i = threadIdx.x * 8 + k + 4 * (g % 2) + 2048 * (g / 2);
            float a = i < H ? v[i] : 0.f, b = i < H ? v[i + 2] : 0.f;
            partial[g] = fmaf(a, a, __fmul_rn(b, b));
        }
        sum[k] = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    }
    float ss = sum[0] + sum[1];
    float norm = approx_rsqrt(__fdiv_rn(block_reduce(ss), float(H)) + 1e-6f);
    for (int i = threadIdx.x; i < H; i += 256)
        pair[blockIdx.x * H + i] = __float2bfloat16_rn(v[i] * norm);
}
// Three attention streams share a launch. One warp computes both
// gates and writes only the blended values used by the RMS reduction.
__global__ void blend_up(const BF *gain, const BF *low, const float *dst, const float *msg,
                         float *up, int m, bool broadcast) {
    int lane = threadIdx.x % 32, stream = blockIdx.z, tile = blockIdx.x * 4 + threadIdx.x / 32;
    auto b = low + (stream * m + min(int(blockIdx.y * 8 + lane / 4), m - 1)) * 64 + 2 * (lane % 4);
    auto a = (const uint4 *)(gain + (stream * 4 * H + tile * 16) * 64) + lane;
    float4 g{}, f{};
#pragma unroll
    for (int k = 0; k < 64; k += 16) {
        auto x = a[2 * k], y = a[H * 8 + 2 * k];
        dot16(g, x.x, x.y, x.z, x.w, pair(b + k), pair(b + k + 8));
        dot16(f, y.x, y.y, y.z, y.w, pair(b + k), pair(b + k + 8));
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int t = blockIdx.y * 8 + 2 * (lane % 4) + j % 2;
        if (t >= m) continue;
        int c = tile * 16 + lane / 4 + j / 2 * 8, i = (stream * m + t) * H + c;
        float r = j == 0 ? f.x : j == 1 ? f.y : j == 2 ? f.z : f.w;
        float p = j == 0 ? g.x : j == 1 ? g.y : j == 2 ? g.z : g.w;
        up[i] =
            __fmul_rn(1.f - tanhf(r), dst[broadcast ? t * H + c : i]) + __fmul_rn(tanhf(p), msg[i]);
    }
}
__device__ __forceinline__ void normalize_blend(const float *up, BF *x, const BF *w) {
    // Only the first 512 lanes participate in the original RMS tree.
    // The two extra warps in the clustered kernel contribute zero.
    float sq[5], y[5];
#pragma unroll
    for (int j = 0; j < 5; j++) {
        int i = j == 4 ? 2048 + threadIdx.x : threadIdx.x < 512 ? threadIdx.x * 4 + j : H;
        float v = i < H ? up[i] : 0.f;
        y[j] = v;
        sq[j] = __fmul_rn(v, v);
    }
    float ss = block_reduce((sq[0] + sq[2]) + (sq[1] + sq[3]));
    ss += block_reduce(sq[4]);
    float norm = approx_rsqrt(__fdiv_rn(ss, float(H)) + 1e-6f);
#pragma unroll
    for (int j = 0; j < 5; j++) {
        int i = j == 4 ? 2048 + threadIdx.x : threadIdx.x < 512 ? threadIdx.x * 4 + j : H;
        if (i < H) x[i] = __float2bfloat16_rn(y[j] * norm * float(w[i]));
    }
}
__global__ void blend_norm(const float *up, BF *x, int m, const BF *w0, const BF *w1,
                           const BF *w2) {
    int row = blockIdx.x, stream = row / m;
    normalize_blend(up + row * H, x + row * H, stream == 0 ? w0 : stream == 1 ? w1 : w2);
}
// Cluster rank zero owns the shared FP32 row. Eighteen warps on
// each of eight SMs cover 144 tiles without serializing the two gates
// on one SM. Arrive before the weight loads, wait before remote writes.
__global__ void __cluster_dims__(8, 1, 1)
    blend_row(const BF *gain, const BF *low, const float *dst, const float *msg, BF *x,
              bool broadcast, const BF *w0, const BF *w1, const BF *w2) {
    int stream = blockIdx.x / 8, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int rank = blockIdx.x % 8;
    __shared__ float values[H];
    __cluster_barrier_arrive();
    auto up = (float *)__cluster_map_shared_rank(values, 0);
    auto b = low + stream * 64 + 2 * (lane % 4);
    auto a = (const uint4 *)(gain + stream * 4 * H * 64) + lane;
    dst += (broadcast ? 0 : stream * H);
    msg += stream * H;
    int tile = 18 * rank + warp;
    float4 g{}, f{};
#pragma unroll
    for (int k = 0; k < 64; k += 16) {
        auto u = a[128 * tile + 2 * k], v = a[128 * tile + H * 8 + 2 * k];
        dot16(g, u.x, u.y, u.z, u.w, pair(b + k), pair(b + k + 8));
        dot16(f, v.x, v.y, v.z, v.w, pair(b + k), pair(b + k + 8));
    }
    __cluster_barrier_wait();
    if (lane % 4 == 0) {
        int c = tile * 16 + lane / 4;
        up[c] = __fmul_rn(1.f - tanhf(f.x), dst[c]) + __fmul_rn(tanhf(g.x), msg[c]);
        up[c + 8] = __fmul_rn(1.f - tanhf(f.z), dst[c + 8]) + __fmul_rn(tanhf(g.z), msg[c + 8]);
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();
    if (!rank) normalize_blend(values, x + stream * H, stream == 0 ? w0 : stream == 1 ? w1 : w2);
}
} // namespace
void project_taps(const BF *k, const BF *v, const BF *x, BF *delta, int m, Stream s) {
    narrow<2304, 16, 128, 2, false>
        <<<dim3(1, div_up(m, 8), 2), 576, 0, s>>>(k, v, nullptr, x, delta, m);
}
void project_low(const BF *a, const BF *b, void *y, int m, int n, Stream s) {
    dim3 grid(div_up(n, 64), div_up(m, 8));
    if (n == 128) {
        narrow<2304, 128, 1024, 1, true>
            <<<dim3(8, grid.y), 96, 0, s>>>(a, nullptr, nullptr, b, y, m);
        return;
    }
    projection<1536><<<grid, 128, 0, s>>>(a, b, (BF *)y, m);
}
bs_status_t Rank::head(const BF *x, int m, bool target) {
    TRY(matmul(raw("unembed.weight"), x, w.logits, m, Vocab, H, true));
    if (target && m == 1) {
        best_shard<32>
            <<<32, 256, 0, s>>>(w.logits, w.list, rank * Vocab, rank ? Valid - Vocab : Vocab);
        best_slice<<<1, 32, 0, s>>>(w.list, w.out->best);
    } else if (target)
        best_shard<1>
            <<<m, 1024, 0, s>>>(w.logits, w.out->best, rank * Vocab, rank ? Valid - Vocab : Vocab);
    return status(cudaGetLastError());
}
bs_status_t Rank::controllers(const std::string &p, int m, bool global, bool mlp) {
    const BF *w0 = bf16(p + (mlp      ? "mlp_norm.weight"
                             : global ? "q_input_norm.weight"
                                      : "attn_norm.weight"));
    const BF *w1 = global && !mlp ? bf16(p + "k_input_norm.weight") : w0;
    const BF *w2 = global && !mlp ? bf16(p + "v_input_norm.weight") : w0;
    int n = m * H;
    int count = mlp ? 1 : 3;
    auto msg = w.msg + (mlp ? 3 * n : 0);
    auto pair = m == 1 && mlp ? w.pair + 6 * H : w.pair;
    if (m != 1) prep_pair<<<2 * m * count, 256, 0, s>>>(w.dst, msg, pair, m, !global);

    if (w.pref) {
        for (int i = 0; i < count; i++) {
            auto key = p + "controllers." +
                       (mlp      ? "mlp"
                        : i == 0 ? "attn"
                        : i == 1 ? "k"
                                 : "v") +
                       ".";
            TRY(matmul(raw(key + "down_weight"), pair + i * 2 * n, w.low + i * m * 64,
                       mlp ? max(w.pref, m) : m, 64, 4608, false, false, mlp ? 43 : 0));
        }
    } else if (mlp)
        narrow<4608, 64, 512, 1, false><<<dim3(4, div_up(m, 8)), 288, 0, s>>>(
            bf16(p + "controllers.mlp.down_weight"), nullptr, nullptr, pair, w.low, m);
    else
        narrow<4608, 64, 1536, 3, false><<<dim3(4, div_up(m, 8), 3), 96, 0, s>>>(
            bf16(p + "controllers.attn.down_weight"), bf16(p + "controllers.k.down_weight"),
            bf16(p + "controllers.v.down_weight"), pair, w.low, m);
    auto gain = bf16(p + (mlp ? "controllers.mlp.gain_weight" : "controllers.attn.gain_weight"));
    if (m == 1) {
        blend_row<<<8 * count, 576, 0, s>>>(gain, w.low, w.dst, msg, w.x, !global, w0, w1, w2);
        return status(cudaGetLastError());
    }
    blend_up<<<dim3(H / 64, div_up(m, 8), count), 128, 0, s>>>(gain, w.low, w.dst, msg, w.up, m,
                                                               !global);
    blend_norm<<<m * count, 512, 0, s>>>(w.up, w.x, m, w0, w1, w2);
    return status(cudaGetLastError());
}
__global__ void unpack_qkv(const BF *in, BF *out, int m, int rows, bool same) {
    int row = blockIdx.x;
    for (int c = threadIdx.x; c < 4300; c += blockDim.x) {
        int offset = c < 1536   ? 0
                     : c < 1728 ? 1536
                     : c < 3264 ? 1728
                     : c < 3276 ? 3264
                     : c < 3788 ? 3276
                                : 3788;
        int stride = c < 1536 ? 1536 : c < 1728 ? 192 : c < 3264 ? 1536 : c < 3276 ? 12 : 512;
        int src = same       ? row * 4304 + c + (c >= 3276 ? 4 : 0)
                  : c < 3276 ? row * 3280 + c
                             : (offset + 4) * rows + row * 512 + c - offset;
        out[offset * m + row * stride + c - offset] = in[src];
    }
}
bs_status_t Rank::qkv_projection(const std::string &key, int m, bool same) {
    if (m > 16 || w.pref) {
        auto weight = raw(key);
        int rows = max(w.pref, m);
        if (same)
            TRY(matmul(weight, w.x, w.wide, rows, 4304, H, false, false, w.pref == 24 ? 3 : 0));
        else {
            TRY(matmul(weight, w.x, w.wide, rows, 3280, H));
            for (int i = 0; i < 2; i++) {
                int off = 3280 + i * 512;
                TRY(matmul(weight + off * H, w.x + (i + 1) * m * H, w.wide + off * rows, rows, 512,
                           H, false, false, w.pref ? (w.pref <= 32 ? 8 : 4) : 0));
            }
        }
        unpack_qkv<<<m, 256, 0, s>>>(w.wide, w.qkv, m, rows, same);
    } else
        projection<2304, true>
            <<<dim3(div_up(4304, 64), div_up(m, 8)), 128, 0, s>>>(bf16(key), w.x, w.qkv, m, same);
    return status(cudaGetLastError());
}
} // namespace ink
