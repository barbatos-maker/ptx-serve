#include "qwen4.cuh"
#include "mma.cuh"

namespace sparse_indexer {
// Four consecutive raw keys form a group. Keep the raw ring separate
// from the compressed cache so rejecting the final member reopens a group.
__global__ void score(const q4::Step p, const Byte *queries, const Byte *keys, float *scores,
                      int cap) {
    int t = blockIdx.y, g = blockIdx.x * 8 + threadIdx.x / 32, j = threadIdx.x % 32;
    if (g > p.pos(t) / 4 || g >= (p.pos(t) + 1) / 4)
        return;
    float total = 0;
#pragma unroll
    for (int h = 0; h < 4; h++) {
        float dot = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int col = j + 32 * i;
            dot += from_e4(queries[t * 512 + h * 128 + col]) *
                   from_e4(keys[(p.seq(t) * (cap / 4) + g) * 128 + col]);
        }
        total += fmaxf(0.f, warp_sum(dot));
    }
    if (!j)
        scores[t * (cap / 4) + g] = total;
}
// Positive FP32 bit patterns have the same order as their values. Find
// the 512th order statistic and break boundary ties by logical position.
__global__ void select(q4::Step p, const float *scores, int *groups, int cap) {
    int t = blockIdx.x, n = (p.pos(t) + 1) / 4;
    if (n <= 512)
        return;
    scores += t * (cap / 4);
    groups += t * 512;
    unsigned cut = 0;
    for (unsigned bit = 1u << 30; bit; bit >>= 1) {
        unsigned next = cut | bit;
        int cnt = 0;
        for (int j = threadIdx.x; j < n; j += 256)
            cnt += __float_as_uint(scores[j]) >= next;
        if (block_reduce(float(cnt)) >= 512)
            cut = next;
    }
    __shared__ int counts[8];
    int base = 0, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int pass = 0; pass < 2; pass++) {
        for (int j = threadIdx.x; j - int(threadIdx.x) < n && base < 512; j += 256) {
            unsigned v = j < n ? __float_as_uint(scores[j]) : 0;
            bool take = j < n && (pass ? v == cut : v > cut);
            unsigned mask = __ballot_sync(0xffffffff, take);
            if (!lane)
                counts[warp] = __popc(mask);
            __syncthreads();
            int k = base + __popc(mask & ((1u << lane) - 1));
#pragma unroll
            for (int w = 0; w < 8; w++) {
                int a = counts[w];
                if (w < warp)
                    k += a;
                base += a;
            }
            if (take && k < 512)
                groups[k] = j;
            __syncthreads();
        }
    }
}
__device__ inline int position(const int *groups, int n, int j) {
    if (n < 2052)
        return j;
    return j < 2048 ? groups[j / 4] * 4 + j % 4 : n / 4 * 4 + j - 2048;
}
} // namespace sparse_indexer
namespace q4 {
namespace {
constexpr int Pitch = 5248;
__device__ inline float exp2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ inline float gated(float y, float gate) {
    return bf(y) * __fdividef(1.f, 1.f + __expf(-gate));
}
__global__ void index_prepare(Step p, const BF *proj, const BF *qw, const BF *kw, BF *raw,
                              Byte *queries, Byte *keys, int cap) {
    int t = blockIdx.y, j = threadIdx.x, pos = p.pos(t), h = blockIdx.x;
    auto src = proj + t * Pitch + 4608 + h * 128;
    float val = src[j];
    bool pooled = h == 4;
    if (pooled) {
        auto ring = raw + p.seq(t) * Ring * 128;
        ring[pos % Ring * 128 + j] = src[j];
        if (pos % 4 != 3)
            return;
        val = 0;
        for (int lag = 3; lag >= 0; lag--)
            val += t % p.width >= lag ? float(src[j - lag * Pitch])
                                      : float(ring[(pos - lag) % Ring * 128 + j]);
        val = bf(val * .25f);
        pos -= 3;
    }
    __shared__ float norm[128];
    norm[j] =
        gemma(val, approx_rsqrt(block_reduce(val * val) / 128 + 1.e-6f), (pooled ? kw : qw)[j]);
    __syncthreads();
    float y = j < 64 ? rotate(norm[j], norm[j ^ 32], j, pos, 32) : norm[j];
    if (pooled)
        keys[(p.seq(t) * (cap / 4) + pos / 4) * 128 + j] = e4(y);
    else
        queries[(t * 4 + h) * 128 + j] = e4(y);
}
__global__ void prepare(Step p, const BF *proj, const BF *qw, const BF *kw, BF *q, Byte *kv,
                        split_kv::Layout layout, int cap) {
    int t = blockIdx.y, j = threadIdx.x, h = blockIdx.x, pos = p.pos(t);
    const BF *row = proj + t * Pitch;
    float v = row[h * 512 + j];
    __shared__ float norm[256];
    __shared__ float inv;
    norm[j] = v * v;
    __syncthreads();
    if (j < 32) {
        float sq[8];
#pragma unroll
        for (int k = 0; k < 8; k++)
            sq[k] = norm[j * 8 + k];
        float ss = warp_sum(sum8(sq));
        if (!j)
            inv = approx_rsqrt(ss / 256 + 1.e-6f);
    }
    __syncthreads();
    norm[j] = bf(v * inv * (1.f + float((h == 8 ? kw : qw)[j])));
    __syncthreads();
    float y = j < 64 ? rotate(norm[j], norm[j ^ 32], j, pos, 32) : norm[j];
    if (h < 8) {
        if (layout.k.dtype == BS_KV_FP8_E4M3)
            y = from_e4(e4(y));
        q[(t * 8 + h) * 256 + j] = __float2bfloat16_rn(y);
    } else {
        __syncthreads();
        norm[j] = y;
        __syncthreads();
        if (j < 128) {
            bool value = j >= 64;
            int col = (j % 64) * 4;
            float x[4];
#pragma unroll
            for (int i = 0; i < 4; i++)
                x[i] = value ? float(row[4352 + col + i]) : norm[col + i];
            auto side = value ? layout.v : layout.k;
            split_kv::encode(side, kv + layout.offset(p.seq(t) * cap + pos, (j / 32) % 2, value),
                             x);
        }
    }
}
// With unit FP8 scales a warp can score 16 keys against all eight GQA
// heads. A split owns 64 keys, so even the 2048 + 3 tail fits in 33
// independent blocks. Convert probabilities and V to F16 only for WV.
constexpr int Splits = 33;
__device__ inline unsigned half_pair(float a, float b) {
    return __half_as_ushort(__float2half_rn(a)) |
           (unsigned(__half_as_ushort(__float2half_rn(b))) << 16);
}
__device__ inline float field(float4 d, int i) {
    return i == 0 ? d.x : i == 1 ? d.y : i == 2 ? d.z : d.w;
}
__global__ void fp8_partial(Step p, const BF *q, const BF *proj, const Byte *kv,
                            split_kv::Layout layout, const int *groups, int cap, float *partial,
                            float *lse, BF *out) {
    int t = blockIdx.y, split = blockIdx.x, n = p.pos(t) + 1;
    int count = min(n / 4, 512) * 4 + n % 4;
    int length = min(64, count - split * 64);
    if (length <= 0)
        return;
    int j = threadIdx.x, warp = j / 32, lane = j % 32;
    __shared__ int at[64];
    __shared__ unsigned keys[64][65], query[8][65];
    __shared__ float score[8][64], inv[8];
    __shared__ unsigned prob[8][32];
    if (j < 64)
        at[j] = j < length
                    ? p.seq(t) * cap + sparse_indexer::position(groups + t * 512, n, split * 64 + j)
                    : 0;
    __syncthreads();
    // The two consecutive 128-channel halves share a page, K and V
    // occupy independent regions of that page.
    for (int i = j; i < 4096; i += 256) {
        int k = i / 64, d = i % 64;
        keys[k][d] = k < length ? ((const unsigned *)(kv + layout.offset(at[k], 0, false)))[d] : 0;
    }
    for (int i = j; i < 512; i += 256) {
        auto x = q + t * 2048 + 4 * i;
        query[i / 64][i % 64] = unsigned(e4(x[0])) | (unsigned(e4(x[1])) << 8) |
                                (unsigned(e4(x[2])) << 16) | (unsigned(e4(x[3])) << 24);
    }
    __syncthreads();
    if (warp < 4) {
        int row = warp * 16 + lane / 4;
        float4 dot{};
#pragma unroll
        for (int k = lane % 4; k < 64; k += 8) {
            uint4 a =
                make_uint4(keys[row][k], keys[row + 8][k], keys[row][k + 4], keys[row + 8][k + 4]);
            uint2 b = make_uint2(query[lane / 4][k], query[lane / 4][k + 4]);
            mma<BS_DTYPE_FP8_E4M3>(dot, a, b, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int token = row + i / 2 * 8, head = lane % 4 * 2 + i % 2;
            score[head][token] =
                token < length ? field(dot, i) * (1.44269504089f / 16) : -CUDART_INF_F;
        }
    }
    __syncthreads();
    // Reuse the same bank-padded tile for values after the final K read.
    for (int i = j; i < 4096; i += 256) {
        int k = i / 64, d = i % 64;
        keys[k][d] = k < length ? ((const unsigned *)(kv + layout.offset(at[k], 0, true)))[d] : 0;
    }
    float a = score[warp][2 * lane], b = score[warp][2 * lane + 1];
    float top = warp_max(fmaxf(a, b));
    float wa = exp2_fast(a - top), wb = exp2_fast(b - top);
    // Match the SM120 MMA softmax reduction across token pairs and
    // four-lane groups. A 4-warp prefill combines columns 32 apart first.
    bool four = p.prefill() && p.physical() > 24;
    float z = wa + wb;
    if (four) {
        float a32 = __shfl_xor_sync(0xffffffff, wa, 16);
        float b32 = __shfl_xor_sync(0xffffffff, wb, 16);
        z = (wa + a32) + (wb + b32);
    }
    z += __shfl_xor_sync(0xffffffff, z, 2);
    z += __shfl_xor_sync(0xffffffff, z, 1);
    if (!four)
        z += __shfl_xor_sync(0xffffffff, z, 16);
    z += __shfl_xor_sync(0xffffffff, z, 8);
    z += __shfl_xor_sync(0xffffffff, z, 4);
    prob[warp][lane] = half_pair(wa, wb);
    int idx = (t * Splits + split) * 8;
    if (!lane) {
        inv[warp] = __fdividef(1.f, z);
        if (count > 64)
            lse[idx + warp] = top + log2f(z);
    }
    __syncthreads();
    int d = warp * 32 + lane / 4;
    auto value = [&](int col, int k) {
        int shift = col % 4 * 8;
        return half_pair(from_e4(Byte(keys[k][col / 4] >> shift)),
                         from_e4(Byte(keys[k + 1][col / 4] >> shift)));
    };
#pragma unroll
    for (int u = 0; u < 2; u++) {
        int col = d + u * 16;
        float4 sum{};
#pragma unroll
        for (int m = 0; m < 4; m++) {
            // Adjacent FP16 pairs belong to successive MMA instructions.
            // Match the swizzled PV tile before rounding the gated output.
            bool standard = four || length > 32;
            int k = standard ? (16 * m + 2 * (lane % 4))
                             : (32 * (m / 2) + 2 * (m % 2) + 4 * (lane % 4));
            int other = k + (standard ? 8 : 16);
            uint4 va = make_uint4(value(col, k), value(col + 8, k), value(col, other),
                                  value(col + 8, other));
            uint2 pb = make_uint2(prob[lane / 4][k / 2], prob[lane / 4][other / 2]);
            mma<BS_DTYPE_F16>(sum, va, pb, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int h = lane % 4 * 2 + i % 2, c = col + i / 2 * 8;
            float y = field(sum, i) * inv[h];
            if (count > 64)
                partial[(idx + h) * 256 + c] = y;
            else
                out[(t * 8 + h) * 256 + c] =
                    __float2bfloat16_rn(gated(y, proj[t * Pitch + h * 512 + 256 + c]));
        }
    }
}
__global__ void merge_splits(Step p, const BF *proj, const float *partial, const float *lse,
                             BF *out) {
    int t = blockIdx.y, h = blockIdx.x, c = threadIdx.x, n = p.pos(t) + 1;
    int chunks = (min(n / 4, 512) * 4 + n % 4 + 63) / 64;
    if (chunks <= 1)
        return;
    int i = t * Splits * 8 + h;
    __shared__ float weight[Splits];
    float a = c < chunks ? lse[i + c * 8] : -CUDART_INF_F;
    float maximum = block_reduce<true>(a);
    float w = exp2f(a - maximum);
    if (c < chunks)
        weight[c] = w;
    float norm = block_reduce(w), sum = 0.f;
    for (int s = 0; s < chunks; s++)
        sum += weight[s] * partial[(i + s * 8) * 256 + c];
    out[(t * 8 + h) * 256 + c] =
        __float2bfloat16_rn(gated(sum / norm, proj[t * Pitch + h * 512 + 256 + c]));
}

__global__ void attention(Step p, const BF *query, const BF *proj, Byte *kv,
                          split_kv::Layout layout, const int *groups, int cap, BF *out) {
    int t = blockIdx.y, h = blockIdx.x, j = threadIdx.x, n = p.pos(t) + 1;
    int size = min(n / 4, 512) * 4 + n % 4;
    auto q = query + (t * 8 + h) * 256;
    groups += t * 512;
    __shared__ float scores[2052];
    float peak = -CUDART_INF_F;
    for (int i = j / 32; i < size; i += 8) {
        int at = p.seq(t) * cap + sparse_indexer::position(groups, n, i);
        float sum = 0;
#pragma unroll
        for (int a = 0; a < 8; a++) {
            int c = a * 32 + j % 32;
            auto ptr = kv + layout.offset(at, c / 128, false);
            sum += layout.k.get(ptr, c % 128) * float(q[c]);
        }
        float score = warp_sum(sum) * (1.44269504089f / 16);
        if (!(j % 32))
            scores[i] = score;
        peak = fmaxf(peak, score);
    }
    float maximum = block_reduce<true>(peak), den = 0;
    for (int i = j; i < size; i += 256) {
        float w = exp2f(scores[i] - maximum);
        den += w;
        scores[i] = __half2float(__float2half_rn(w));
    }
    den = block_reduce(den);
    float sum = 0;
    for (int i = 0; i < size; i++) {
        int at = p.seq(t) * cap + sparse_indexer::position(groups, n, i);
        auto ptr = kv + layout.offset(at, j / 128, true);
        sum += scores[i] * layout.v.get(ptr, j % 128);
    }
    out[(t * 8 + h) * 256 + j] =
        __float2bfloat16_rn(gated(sum / den, proj[t * Pitch + h * 512 + 256 + j]));
}
} // namespace
void Rank::qsa(Step p, int layer, const std::string &key, bool sparse) {
    int l = layer / 4, n = p.rows(), cap = cache.cap;
    size_t first = size_t(l) * cache.batch;
    auto kv = cache.main + first * cap * cache.kv.token_bytes,
         idx = cache.index + first * (cap / 4) * 128;
    auto iq = (Byte *)w.conv;
    linear(at(key + "in"), w.x, w.proj, n, Pitch, H);
    index_prepare<<<dim3(5, n), 128, 0, s>>>(p, w.proj, param(key + "iq"), param(key + "ik"),
                                             cache.raw + first * Ring * 128, iq, idx, cap);
    prepare<<<dim3(9, n), 256, 0, s>>>(p, w.proj, param(key + "qn"), param(key + "kn"), w.aux, kv,
                                       cache.kv, cap);
    if (sparse) {
        sparse_indexer::score<<<dim3(div_up(cap / 4, 8), n), 256, 0, s>>>(p, iq, idx, w.scores,
                                                                          cap);
        sparse_indexer::select<<<n, 256, 0, s>>>(p, w.scores, w.groups, cap);
    }
    if (cache.kv.interleaved_fp8()) {
        static_assert(Splits * 8 * 257 < Vocab);
        float *lse = w.logits + Rows * Splits * 8 * 256;
        fp8_partial<<<dim3(Splits, n), 256, 0, s>>>(p, w.aux, w.proj, kv, cache.kv, w.groups, cap,
                                                    w.logits, lse, w.mid);
        merge_splits<<<dim3(8, n), 256, 0, s>>>(p, w.proj, w.logits, lse, w.mid);
    } else
        attention<<<dim3(8, n), 256, 0, s>>>(p, w.aux, w.proj, kv, cache.kv, w.groups, cap, w.mid);
    linear(at(key + "out"), w.mid, w.y, n, H, H);
}
} // namespace q4
