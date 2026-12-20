#include "mma.cuh"
#include "linear.cuh"
#include <cfloat>

namespace {
constexpr int Dense = BS_DTYPE_BF16, Half = BS_DTYPE_F16;
constexpr int NV = BS_DTYPE_NVFP4, MX = BS_DTYPE_MXFP4, F8 = BS_DTYPE_FP8_E4M3,
              MX8 = BS_DTYPE_MXFP8;

__device__ inline float power(Byte b) {
    if (!b) return __uint_as_float(0x00400000u);
    return b == 255 ? 0.f : __uint_as_float(unsigned(b) << 23);
}
__device__ inline Byte encode_exp(float r) {
    if (r <= 0x1p-127f) return 0;
    return min(254u, (__float_as_uint(r) + 0x7fffffu) >> 23);
}
__device__ inline float2 unpack4(Byte pair) {
    unsigned bits;
    asm("{ .reg .b8 a,b; mov.b16 {a,b},%1; cvt.rn.f16x2.e2m1x2 %0,a; }"
        : "=r"(bits)
        : "h"((unsigned short)pair));
    __half2 h;
    memcpy(&h, &bits, sizeof(bits));
    return __half22float2(h);
}

struct Candidate {
    Byte scale, pair;
    float error;
};
// Each lane holds an adjacent pair from a 16-element block. Sum the
// reconstruction errors pairwise, then across octets of lanes.
__device__ inline Candidate candidate(float lo, float hi, float maximum, float enc, float dec,
                                      float global, float reciprocal) {
    Byte scale = e4(fminf(maximum * (enc * reciprocal), 448.f));
    float s = from_e4(scale);
    float mul = fminf(__frcp_rn(s * dec), FLT_MAX);
    Byte pair = fp4_pair(lo * mul, hi * mul);
    float2 z = unpack4(pair);
    float err = fabsf(__fmul_rn(z.x * s, global) - lo) + fabsf(__fmul_rn(z.y * s, global) - hi);
#pragma unroll
    for (int d = 1; d < 8; d *= 2)
        err += __shfl_xor_sync(0xffffffff, err, d);
    return {scale, pair, err};
}
__device__ inline Candidate nv_pair(float lo, float hi, float maximum, float peak) {
    float enc = fminf(__fdiv_rn(1536.f, peak), FLT_MAX);
    float dec = __frcp_rn(enc), global = peak * (1.f / 1536);
    auto a = candidate(lo, hi, maximum, enc, dec, global, 1.f / 6);
    auto b = candidate(lo, hi, maximum, enc, dec, global, 1.f / 4);
    if (b.error < a.error) a = b;
    return a;
}
template <int F, bool Act = false>
__device__ inline void
quantize_row(const BF *x, Byte *codes, Byte *blocks, float *outer, const float *maxima, bool weight,
             int k, const int *ids = nullptr, int first = 0, const float *gamma = nullptr) {
    int row = blockIdx.x, t = threadIdx.x;
    if constexpr (Act) {
        if (unsigned(ids[row] - first) >= 64) return;
        __shared__ BF a[1152];
        for (int i = t; i < 1152; i += 256) {
            int j = (row * 1152 + i) * 2;
            a[i] = situ_value(x[j], x[j + 1], gamma[row]);
        }
        __syncthreads();
        x = a;
    } else
        x += row * k;
    float peak = 0;
    if constexpr (F == NV || F == F8) {
        if (maxima)
            peak = maxima[row];
        else {
            for (int i = t; i < k; i += blockDim.x)
                peak = fmaxf(peak, fabsf(float(x[i])));
            peak = block_reduce<true>(peak);
        }
    }
    if constexpr (F == F8) {
        float scale = fmaxf(__fdiv_rn(peak, 448.f), 1.f / (448 * 512));
        if (!t) outer[row] = scale;
        for (int i = t; i < k; i += blockDim.x) {
            float value = weight ? __fdiv_rn(float(x[i]), scale) : float(x[i]) * __frcp_rn(scale);
            codes[row * k + i] = e4(value);
        }
    } else {
        constexpr int lanes = F == NV ? 8 : 16;
        if constexpr (F == NV)
            if (!t) outer[row] = peak;
        // Complete warps participate even in a partial final iteration.
        for (int base = 0; base < k / 2; base += blockDim.x) {
            int i = base + t, offset = row * (k / 2) + i;
            float lo = i < k / 2 ? float(x[2 * i]) : 0, hi = i < k / 2 ? float(x[2 * i + 1]) : 0;
            float maximum = fmaxf(fabsf(lo), fabsf(hi));
#pragma unroll
            for (int d = 1; d < lanes; d *= 2)
                maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));
            if constexpr (F == NV) {
                auto a = nv_pair(lo, hi, maximum, peak);
                if (i < k / 2) {
                    codes[offset] = a.pair;
                    if (!(t % lanes)) blocks[offset / lanes] = a.scale;
                }
            } else if (i < k / 2) {
                Byte b = encode_exp(maximum * (F == MX8 ? 1.f / 448 : 1.f / 6));
                if (!(t % lanes)) blocks[offset / lanes] = b;
                float inv = power(254 - b);
                if constexpr (F == MX8) {
                    codes[2 * offset] = e4(lo * inv);
                    codes[2 * offset + 1] = e4(hi * inv);
                } else
                    codes[offset] = fp4_pair(lo * inv, hi * inv);
            }
        }
    }
}

template <int F, bool Act = false>
__global__ void quantize(const BF *x, Byte *codes, Byte *blocks, float *outer, const float *maxima,
                         bool weight, int k, const int *ids = nullptr, int first = 0,
                         const float *gamma = nullptr) {
    quantize_row<F, Act>(x, codes, blocks, outer, maxima, weight, k, ids, first, gamma);
}
// One pair per lane for W2, two for W13. Interleave consecutive pairs
// within each group of eight so candidate() uses the same reduction tree.
template <bool Act>
__device__ __forceinline__ void encode_row(const BF *x, Byte *codes, Byte *scales, float *outer,
                                           const float *gamma) {
    constexpr int Pack = Act ? 1 : 2;
    int row = blockIdx.x, t = threadIdx.x;
    float lo[Pack], hi[Pack], peak = 0;
#pragma unroll
    for (int j = 0; j < Pack; j++) {
        int i = (row * Pack + j) * 576 + t;
        if constexpr (Act) {
            lo[j] = situ_value(x[4 * i], x[4 * i + 1], gamma[row]);
            hi[j] = situ_value(x[4 * i + 2], x[4 * i + 3], gamma[row]);
        } else {
            lo[j] = x[2 * i];
            hi[j] = x[2 * i + 1];
        }
        peak = fmaxf(peak, fmaxf(fabsf(lo[j]), fabsf(hi[j])));
    }
    peak = block_reduce<true>(peak);
    if (!t) outer[row] = peak;
#pragma unroll
    for (int j = 0; j < Pack; j++) {
        int i = (row * Pack + j) * 576 + t;
        float maximum = fmaxf(fabsf(lo[j]), fabsf(hi[j]));
#pragma unroll
        for (int d = 1; d < 8; d *= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));
        auto a = nv_pair(lo[j], hi[j], maximum, peak);
        codes[i] = a.pair;
        if (!(t % 8)) scales[i / 8] = a.scale;
    }
}
__global__ void encode_situ(const BF *x, Byte *codes, Byte *scales, float *outer, const int *ids,
                            int first, const float *gamma) {
    if (unsigned(ids[blockIdx.x] - first) < 64) encode_row<true>(x, codes, scales, outer, gamma);
}
__global__ void route_quant(const float *logits, const float *bias, int *ids, float *gamma,
                            const BF *x, Byte *codes, Byte *scales, float *outer) {
    if (blockIdx.y) {
        if (threadIdx.x < 32) route_row(logits, bias, ids, gamma);
    } else
        encode_row<false>(x, codes, scales, outer, nullptr);
}
__device__ inline void store(void *out, int i, float x, bool fp32) {
    if (fp32)
        ((float *)out)[i] = x;
    else
        ((BF *)out)[i] = __float2bfloat16_rn(x);
}

__global__ void bf16_gemv(const BF *w, const BF *x, void *out, bool fp32, int m, int n, int k) {
    int i = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (i >= n * m) return;
    w += size_t(i % n) * k;
    x += size_t(i / n) * k;
    float sum = 0;
    // In particular the router projection has 1024,1024,256 partials.
    for (int base = 0; base < k; base += 1024) {
        float acc = 0;
        for (int j = base + lane; j < min(k, base + 1024); j += 32)
            acc = fmaf(float(w[j]), float(x[j]), acc);
        sum += warp_sum(acc);
    }
    if (!lane) store(out, i, sum, fp32);
}

struct Problem {
    const Byte *w, *ws, *x, *xs;
    const float *channel, *outer;
    void *y;
    float reciprocal;
    int m, n, k;
    bool fp32;
    bool bf_input = false;
};

template <int F>
__device__ inline float finish(const Problem &p, float acc, int m, int n, int expert = 0) {
    if constexpr (F == NV) return acc * ((p.outer[m] * p.channel[expert]) * p.reciprocal);
    if constexpr (F == F8) return (acc * p.outer[m]) * p.channel[n];
    return acc;
}

// Generic tail path and sparse expert GEMV. One warp owns a single
// (slot, channel). Expert rows remain in global top-k order for combine.
template <int F>
__global__ void warp_linear(Problem p, const int *indices, int first, int experts, int fan) {
    int id = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (id >= p.m * p.n) return;
    int slot = id / p.n, n = id % p.n, m = slot / fan;
    int e = indices ? int(unsigned(indices[slot]) - unsigned(first)) : 0;
    if (unsigned(e) >= unsigned(experts)) {
        if (!lane) store(p.y, id, 0, p.fp32);
        return;
    }
    size_t w = (size_t(e) * p.n + n) * p.k, x = size_t(m) * p.k;
    float sum = 0;
    if constexpr (F == F8) {
        for (int j = lane; j < p.k; j += 32)
            sum = fmaf(from_e4(p.w[w + j]), from_e4(p.x[x + j]), sum);
    } else {
        for (int j = 2 * lane; j < p.k; j += 64) {
            if constexpr (F == MX8) {
                float sw = power(p.ws[(w + j) / 32]), sx = power(p.xs[(x + j) / 32]);
#pragma unroll
                for (int z = 0; z < 2; z++)
                    sum = fmaf(bf(from_e4(p.w[w + j + z]) * sw), bf(from_e4(p.x[x + j + z]) * sx),
                               sum);
            } else {
                float2 a = unpack4(p.w[(w + j) / 2]), b = unpack4(p.x[(x + j) / 2]);
                float sw = F == NV ? from_e4(p.ws[(w + j) / 16]) : power(p.ws[(w + j) / 32]);
                float sx = F == NV ? from_e4(p.xs[(x + j) / 16]) : power(p.xs[(x + j) / 32]);
                sum = fmaf(a.x * sw, b.x * sx, sum);
                sum = fmaf(a.y * sw, b.y * sx, sum);
            }
        }
    }
    sum = warp_sum(sum);
    if (!lane) store(p.y, id, finish<F>(p, sum, m, n, e), p.fp32);
}

__device__ inline unsigned bf_pair(const Byte *p, const Byte *s, int i) {
    float scale = power(s[i / 32]);
    __nv_bfloat162 z = __floats2bfloat162_rn(from_e4(p[i]) * scale, from_e4(p[i + 1]) * scale);
    unsigned bits;
    memcpy(&bits, &z, sizeof(bits));
    return bits;
}
__device__ inline unsigned mx_pair(unsigned short data, float scale) {
    __half2 halves = __nv_cvt_fp8x2_to_halfraw2(data, __NV_E4M3);
    auto f = __half22float2(halves);
    __nv_bfloat162 z = __floats2bfloat162_rn(f.x * scale, f.y * scale);
    unsigned bits;
    memcpy(&bits, &z, sizeof(bits));
    return bits;
}
__device__ inline unsigned word(const Byte *p, int i) {
    return reinterpret_cast<const unsigned *>(p)[i];
}
__device__ inline unsigned mx_scales(const Byte *s, int i) {
    // 0 is a finite 2^-127 in native E8M0. 255 is reserved. Mask the
    // corresponding data words too, so no NaN reaches the accumulator.
    return (s[i] == 255 ? 127 : s[i]) | ((s[i + 1] == 255 ? 127 : s[i + 1]) << 8);
}

// Wave 1B fragment mapping. A=W[16,K], B=X[8,K]. Each quad supplies A
// scales from lanes 0 and 1 and B scales from lane 0. Clamp inactive B
// rows before reading either data or scale storage.
template <int F, bool Split, bool Grouped = false>
__global__ void tiled_linear(Problem p, const ExpertTile *tiles_in = nullptr, int fan = 1) {
    constexpr int warps = Split ? 8 : 4;
    constexpr int width = (F == MX8 || F == Dense || F == Half) ? 16 : F == F8 ? 32 : 64;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int tile_n = Grouped && !Split ? blockIdx.x * warps + warp : blockIdx.x;
    int n = tile_n * 16 + lane / 4;
    if (n >= p.n) return;
    int m = Split ? blockIdx.y * 8 : (blockIdx.y * warps + warp) * 8;
    if (!Grouped && !Split && m >= p.m) return;
    int row = min(m + lane / 4, p.m - 1), tiles = p.k / width;
    int expert = 0;
    if constexpr (Grouped) {
        if constexpr (Grouped && !Split) {
            if (blockIdx.y >= tiles_in->expert) return;
            tiles_in++;
        }
        auto &tile = tiles_in[blockIdx.y];
        expert = tile.expert;
        if (expert < 0) {
            // -1 is a remote slot. -2 is written by another tile.
            if (expert == -1 && (Split ? threadIdx.x : lane) < 16)
                ((BF *)p.y)[blockIdx.y * p.n + tile_n * 16 + lane] = __float2bfloat16_rn(0.f);
            return;
        }
        size_t offset = size_t(expert) * p.n * p.k;
        p.w += offset / (F == NV ? 2 : 1);
        p.ws += offset / (F == NV ? 16 : 32);
        row = max(tile.slots[lane / 4], 0) / fan;
    }
    float4 acc{};
#pragma unroll 4
    for (int t = Split ? warp : 0; t < tiles; t += Split ? warps : 1) {
        uint4 a;
        uint2 b;
        unsigned sa = 0, sb = 0;
        if constexpr (F == Dense || F == Half) {
            int i = (n * p.k + t * 16) / 2 + lane % 4, j = (row * p.k + t * 16) / 2 + lane % 4;
            a = make_uint4(word(p.w, i), word(p.w, i + 4 * p.k), word(p.w, i + 4),
                           word(p.w, i + 4 * p.k + 4));
            b = make_uint2(word(p.x, j), word(p.x, j + 4));
            if constexpr (F == Half) {
                if (p.bf_input) {
                    auto halves = [](unsigned v) {
                        __nv_bfloat162 pair;
                        memcpy(&pair, &v, sizeof(v));
                        auto h = __float22half2_rn(__bfloat1622float2(pair));
                        memcpy(&v, &h, sizeof(h));
                        return v;
                    };
                    b = make_uint2(halves(b.x), halves(b.y));
                }
            }
        } else if constexpr (F == MX8) {
            int i = n * p.k + t * 16 + (lane % 4) * 2, j = row * p.k + t * 16 + (lane % 4) * 2;
            if constexpr (Grouped && !Split) {
                j = row * p.k + t / 2 * 32 + (lane % 4) * 4 + (t % 2) * 2;
                int tile = tile_n * tiles + t;
                auto z = ((const ushort4 *)p.w)[tile * 32 + lane];
                auto s = p.ws + (tile / 2) * 16 + lane / 4;
                float l = power(s[0]), h = power(s[8]), u = power(p.xs[j / 32]);
                a = make_uint4(mx_pair(z.x, l), mx_pair(z.y, h), mx_pair(z.z, l), mx_pair(z.w, h));
                b = make_uint2(mx_pair(*(const unsigned short *)(p.x + j), u),
                               mx_pair(*(const unsigned short *)(p.x + j + 16), u));
            } else {
                a = make_uint4(bf_pair(p.w, p.ws, i), bf_pair(p.w, p.ws, i + 8 * p.k),
                               bf_pair(p.w, p.ws, i + 8), bf_pair(p.w, p.ws, i + 8 * p.k + 8));
                b = make_uint2(bf_pair(p.x, p.xs, j), bf_pair(p.x, p.xs, j + 8));
            }
        } else {
            int ia = (n * tiles + t) * 8 + lane % 4, ib = (row * tiles + t) * 8 + lane % 4,
                off = 8 * tiles * 8;
            a = make_uint4(word(p.w, ia), word(p.w, ia + off), word(p.w, ia + 4),
                           word(p.w, ia + off + 4));
            b = make_uint2(word(p.x, ib), word(p.x, ib + 4));
            int wa = (n + (lane % 2) * 8) * tiles + t, xb = row * tiles + t;
            if constexpr (F == NV) {
                if constexpr (Grouped && !Split) {
                    a = ((const uint4 *)p.w)[(tile_n * tiles + t) * 32 + lane];
                    sa = word(p.ws, (tile_n * tiles + t) * 16 + lane / 4 + (lane % 2) * 8);
                } else
                    sa = word(p.ws, wa);
                sb = word(p.xs, xb);
            } else if constexpr (F == MX) {
                sa = mx_scales(p.ws, 2 * wa);
                sb = mx_scales(p.xs, 2 * xb);
                int k = 2 * (n * tiles + t);
                if (p.ws[k] == 255) a.x = 0;
                if (p.ws[k + 1] == 255) a.z = 0;
                if (p.ws[k + 16 * tiles] == 255) a.y = 0;
                if (p.ws[k + 16 * tiles + 1] == 255) a.w = 0;
            }
        }
        mma<F>(acc, a, b, sa, sb);
    }
    if constexpr (Split) {
        __shared__ float4 partial[warps][32];
        partial[warp][lane] = acc;
        __syncthreads();
        if (warp) return;
#pragma unroll
        for (int i = 1; i < warps; i++) {
            float4 v = partial[i][lane];
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        int col = (lane % 4) * 2 + j;
        int token = Grouped ? tiles_in[blockIdx.y].slots[col] : m + col;
        if (unsigned(token) < unsigned(p.m)) {
            int src = Grouped ? token / fan : token;
            float lo = finish<F>(p, j ? acc.y : acc.x, src, n, expert);
            float hi = finish<F>(p, j ? acc.w : acc.z, src, n + 8, expert);
            store(p.y, token * p.n + n, lo, p.fp32);
            store(p.y, token * p.n + n + 8, hi, p.fp32);
        }
    }
}

// One token routes to distinct experts. Eliminate the gather map and
// specialize K, the input broadcast and the BF16 epilogue.
template <int K> __global__ void routed_row(Problem p, const int *ids, int first) {
    int slot = blockIdx.y, e = ids[slot] - first;
    if (unsigned(e) >= 64) return;
    constexpr int Tiles = K / 64;
    int lane = threadIdx.x % 32, tile = blockIdx.x * 4 + threadIdx.x / 32;
    int row = K == 2304 ? 0 : slot;
    int index = (e * 144 + tile) * Tiles;
    auto weights = (const uint4 *)p.w + index * 32 + lane;
    auto scales = (const unsigned *)p.ws + index * 16 + lane / 4 + lane % 2 * 8;
    auto x = (const unsigned *)p.x + row * Tiles * 8 + lane % 4;
    auto xs = (const unsigned *)p.xs + row * Tiles;
    float4 d{};
#pragma unroll 9
    for (int i = 0; i < Tiles; i++) {
        auto f = __ldcs(weights + i * 32);
        mma<NV>(d, f, make_uint2(x[8 * i], x[8 * i + 4]), __ldcs(scales + 16 * i), xs[i]);
    }
    if (lane % 4 == 0) {
        auto y = (BF *)p.y + slot * 2304 + tile * 16 + lane / 4;
        float scale = p.outer[row] * p.channel[e] * p.reciprocal;
        y[0] = __float2bfloat16_rn(d.x * scale);
        y[8] = __float2bfloat16_rn(d.z * scale);
    }
}
template <int F>
void launch(Problem p, const int *indices, int first, int experts, int fan, Stream s,
            const ExpertTile *tiles) {
    constexpr int width = F == F8 || F == MX8 ? 32 : 64;
    if ((indices && p.m > 65535) || p.n % 16 || p.k % width || !dims(p.n, p.k) ||
        p.m > 32 * 65535 || (uintptr_t(p.w) % 4) || (F == NV && uintptr_t(p.ws) % 4))
        warp_linear<F><<<div_up(p.m * p.n, 4), 128, 0, s>>>(p, indices, first, experts, fan);
    else if (indices) {
        if constexpr (F == NV || F == MX8)
            if (model_scratch)
                tiled_linear<F, false, true>
                    <<<dim3(div_up(p.n, 64), min(p.m, 64 + (p.m - 64) / 8)), 128, 0, s>>>(p, tiles,
                                                                                          fan);
            else
                tiled_linear<F, true, true><<<dim3(p.n / 16, p.m), 256, 0, s>>>(p, tiles, fan);
    } else if (p.m <= 16)
        tiled_linear<F, true><<<dim3(p.n / 16, div_up(p.m, 8)), 256, 0, s>>>(p);
    else
        tiled_linear<F, false><<<dim3(p.n / 16, div_up(p.m, 32)), 128, 0, s>>>(p);
}

bs_status_t quant_linear(const bs_tensor_t &w, const BF *x, void *y, bool fp32, int m, int n, int k,
                         const int *indices, int first, int experts, int fan, Stream s,
                         const ExpertTile *tiles = nullptr, const float *gamma = nullptr) {
    REQUIRE(w.scales && dims(m, n) && dims(m, k));
    Problem p{(const Byte *)w.data,
              (const Byte *)w.scales,
              nullptr,
              nullptr,
              nullptr,
              nullptr,
              y,
              0.f,
              m,
              n,
              k,
              fp32};
    if (w.dtype == NV) {
        auto scale = static_cast<const bs_nvfp4_scales_t *>(w.scales);
        REQUIRE(scale->amax && scale->blocks && scale->denominator > 0);
        p.ws = scale->blocks;
        p.channel = scale->amax;
        p.reciprocal = 1.f / (1536.f * scale->denominator);
    } else if (w.dtype == F8)
        p.channel = (const float *)w.scales;
    int rows = m / fan;
    size_t elements = size_t(k) * rows;
    size_t codes = elements / (w.dtype == NV || w.dtype == MX ? 2 : 1);
    Scratch scratch(s);
    TRY(scratch.alloc(rows * sizeof(float) + codes + elements / 16));
    auto outer = (float *)scratch.p;
    auto data = (Byte *)(outer + rows);
    if (gamma) {
        REQUIRE(k == 1152 && indices && fan == 1);
        if (w.dtype == NV)
            quantize<NV, true><<<rows, 256, 0, s>>>(x, data, data + codes, outer, nullptr, false, k,
                                                    indices, first, gamma);
        else
            quantize<MX8, true><<<rows, 256, 0, s>>>(x, data, data + codes, outer, nullptr, false,
                                                     k, indices, first, gamma);
    } else
        TRY(bs_quantize(w.dtype, x, data, data + codes, outer, nullptr, 0, rows, k, s));
    p.x = data;
    p.xs = data + codes;
    p.outer = outer;
    switch (w.dtype) {
    case NV:
        launch<NV>(p, indices, first, experts, fan, s, tiles);
        break;
    case MX:
        launch<MX>(p, indices, first, experts, fan, s, tiles);
        break;
    case MX8:
        launch<MX8>(p, indices, first, experts, fan, s, tiles);
        break;
    case F8:
        launch<F8>(p, indices, first, experts, fan, s, tiles);
        break;
    default:
        return BS_UNSUPPORTED;
    }
    return status(cudaGetLastError());
}

struct Layouts {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t a{}, b{}, d{};
    ~Layouts() {
        if (op) cublasLtMatmulDescDestroy(op);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (d) cublasLtMatrixLayoutDestroy(d);
    }
};
bs_status_t dense_prefill(cublasLtHandle_t lt, const void *w, const void *x, void *y, bool fp32,
                          int m, int n, int k, Stream s) {
    Layouts l;
    auto trans = CUBLAS_OP_T;
    float one = 1, zero = 0;
    if (cublasLtMatmulDescCreate(&l.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) ||
        cublasLtMatmulDescSetAttribute(l.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) ||
        cublasLtMatrixLayoutCreate(&l.a, CUDA_R_16BF, k, n, k) ||
        cublasLtMatrixLayoutCreate(&l.b, CUDA_R_16BF, k, m, k) ||
        cublasLtMatrixLayoutCreate(&l.d, fp32 ? CUDA_R_32F : CUDA_R_16BF, n, m, n) ||
        cublasLtMatmul(lt, l.op, &one, w, l.a, x, l.b, &zero, y, l.d, y, l.d, nullptr, nullptr, 0,
                       s))
        return BS_CUDA_ERROR;
    return BS_OK;
}
} // namespace

// A single token has no repeated expert. Route and quantize concurrently
// in one grid. The second GEMM can overwrite the pairs once SiTU has
// quantized all local slots. sum_local and W2 share the same ownership.
bs_status_t ink_expert_row(const bs_tensor_t *w, const BF *x, BF *proj, const float *logits,
                           const float *bias, int *ids, float *gamma, int first, Stream s) {
    auto codes = model_scratch->base;
    auto scales = codes + 8 * 1152 / 2;
    auto outer = (float *)(scales + 8 * 1152 / 16);
    route_quant<<<dim3(1, 2), 576, 0, s>>>(logits, bias, ids, gamma, x, codes, scales, outer);
    for (int j = 0; j < 2; j++) {
        auto t = (const bs_nvfp4_scales_t *)w[j].scales;
        Problem p{(const Byte *)w[j].data, t->blocks, codes, scales,          t->amax, outer, proj,
                  1.f / (1536.f * 2688.f), 8,         2304,  j ? 1152 : 2304, false};
        if (!j)
            routed_row<2304><<<dim3(36, 8), 128, 0, s>>>(p, ids, first);
        else {
            encode_situ<<<8, 576, 0, s>>>(proj, codes, scales, outer, ids, first, gamma);
            routed_row<1152><<<dim3(36, 8), 128, 0, s>>>(p, ids, first);
        }
    }
    return status(cudaGetLastError());
}

bs_status_t bs_quantize(bs_dtype_t format, const void *x, Byte *codes, Byte *blocks, float *outer,
                        const float *maxima, int weight, int rows, int k, void *s) {
    REQUIRE(x && codes && dims(rows, k) && (!weight || format == F8) && (!maxima || weight));
    REQUIRE(format == F8 || (blocks && !(k % (format == NV ? 16 : 32))));
    REQUIRE((format != NV && format != F8) || outer);
    TRY(select_stream(s));
#define QUANT(F)                                                                                   \
    case F:                                                                                        \
        quantize<F>                                                                                \
            <<<rows, 256, 0, Stream(s)>>>((const BF *)x, codes, blocks, outer, maxima, weight, k); \
        break
    switch (format) {
        QUANT(NV);
        QUANT(F8);
        QUANT(MX8);
        QUANT(MX);
    default:
        return BS_UNSUPPORTED;
    }
#undef QUANT
    return status(cudaGetLastError());
}

void dense_decode(const BF *w, const BF *x, void *y, bool fp32, int m, int n, int k, Stream s) {
    // Keep the router's 1024-wide partial order. For other aligned
    // projections reuse each weight fragment across up to eight tokens.
    if (m >= 4 && m <= 16 && n != 128 && n % 16 == 0 && k % 16 == 0 && dims(n, k) && dims(m, k) &&
        uintptr_t(x) % 4 == 0 && uintptr_t(w) % 4 == 0) {
        Problem p{(const Byte *)w,
                  nullptr,
                  (const Byte *)x,
                  nullptr,
                  nullptr,
                  nullptr,
                  y,
                  0,
                  m,
                  n,
                  k,
                  fp32};
        tiled_linear<Dense, true><<<dim3(n / 16, div_up(m, 8)), 256, 0, s>>>(p);
        return;
    }
    bf16_gemv<<<div_up(m * n, 4), 128, 0, s>>>(w, x, y, fp32, m, n, k);
}

bs_status_t grouped_linear(const bs_tensor_t &w, const BF *x, BF *y, const int *indices, int first,
                           int slots, int fan, Stream s, const ExpertTile *tiles,
                           const float *gamma) {
    return quant_linear(w, x, y, false, slots, w.shape[1], w.shape[2], indices, first, w.shape[0],
                        fan, s, tiles, gamma);
}

bs_status_t bs_linear_dispatch(bs_runtime_t *r, const bs_tensor_t *w, const bs_tensor_t *x,
                               bs_tensor_t *y, void *s) {
    REQUIRE(r && w && x && y && tensor(x, 2, x->dtype) && tensor(w, 2, w->dtype) &&
            tensor(y, 2, y->dtype));
    bool extended = w->dtype >= BS_DTYPE_Q8_0;
    REQUIRE(x->dtype == Dense || (extended && x->dtype == Half) ||
            (w->dtype == BS_DTYPE_F32 && x->dtype == BS_DTYPE_F32));
    REQUIRE(y->dtype == Dense || y->dtype == BS_DTYPE_F32 || (extended && y->dtype == Half));
    int rank = r->rank(x->device), m = x->shape[0], n = w->shape[0], k = x->shape[1];
    REQUIRE(rank >= 0 && x->device == w->device && x->device == y->device && dims(m, n) &&
            w->shape[1] == x->shape[1] && y->shape[0] == x->shape[0] && y->shape[1] == w->shape[0]);
    TRY(select_stream(s, x->device));
    bool fp32 = y->dtype == BS_DTYPE_F32;
    if (w->dtype == Half && y->dtype != Half && n % 16 == 0 && k % 16 == 0 &&
        dims(n, k) && dims(m, k) && m <= 32 * 65535 &&
        !(uintptr_t(w->data) % 4) && !(uintptr_t(x->data) % 4)) {
        Problem p{(const Byte *)w->data, nullptr, (const Byte *)x->data, nullptr, nullptr,
                  nullptr, y->data, 0.f, m, n, k, fp32, x->dtype == Dense};
        if (m <= 16)
            tiled_linear<Half, true><<<dim3(n / 16, div_up(m, 8)), 256, 0, Stream(s)>>>(p);
        else
            tiled_linear<Half, false><<<dim3(n / 16, div_up(m, 32)), 128, 0, Stream(s)>>>(p);
        return status(cudaGetLastError());
    }
    if (extended) return linear_int(*w, *x, *y, Stream(s));
    if (w->dtype != BS_DTYPE_BF16) {
        REQUIRE(w->dtype == F8 || !(k % (w->dtype == NV ? 16 : 32)));
        return quant_linear(*w, (const BF *)x->data, y->data, fp32, m, n, k, nullptr, 0, 1, 1,
                            Stream(s));
    }
    if (m > 16 && n != 128)
        return dense_prefill(r->lt[rank], w->data, x->data, y->data, fp32, m, n, k, Stream(s));
    dense_decode((const BF *)w->data, (const BF *)x->data, y->data, fp32, m, n, k, Stream(s));
    return status(cudaGetLastError());
}
bs_status_t bs_gemm(bs_runtime_t *r, const bs_tensor_t *w, const bs_tensor_t *x, bs_tensor_t *y,
                    void *s) {
    return bs_linear_dispatch(r, w, x, y, s);
}
bs_status_t bs_gemv(bs_runtime_t *r, const bs_tensor_t *w, const bs_tensor_t *x, bs_tensor_t *y,
                    void *s) {
    return bs_gemm(r, w, x, y, s);
}
