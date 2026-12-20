#include "muse_glimmer.cuh"
#include "mma.cuh"

namespace muse {
namespace {
// One warp streams a tile of 16 output channels. Each thread loads a
// single uint4 in the A register order for OMMA.SF and QMMA.SF.
__global__ void interleave(const unsigned *src, uint4 *dst, int words, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int lane = i % 32, t = i / 32, tiles = words / 8;
    int j = (t / tiles * 16 + lane / 4) * words + (t % tiles) * 8 + lane % 4;
    dst[i] = make_uint4(src[j], src[j + 8 * words], src[j + 4], src[j + 8 * words + 4]);
}
__global__ void transpose_scales(const unsigned *src, unsigned *dst, int words, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count)
        dst[i] = src[(i / 16 / words * 16 + i % 16) * words + i / 16 % words];
}

// Lossless delta coding for a group of eight K64 scale tiles.
// Tile 0..4 keep their own low five bits. Their three high bits
// carry the codes of tile 5..7 in order. Keep a directly addressable
// copy of 5..7 for prefill. An all-ones mask with zero bias selects
// the original bytes on outliers and at the short K tail.
template <int K> __global__ void pack_scales(unsigned *sf, uint2 *bias, int count) {
    int lane = threadIdx.x % 32;
    int g = blockIdx.x * 4 + threadIdx.x / 32;
    if (g >= count)
        return;
    constexpr int groups = (K + 511) / 512, tiles = K / 64;
    if (g % groups == K / 512) {
        if (!lane)
            bias[g] = {0, ~0u};
        return;
    }
    unsigned v[8], low = 255, high = 0;
    auto p = sf + (g / groups * tiles + g % groups * 8) * 16 + lane;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        unsigned x = lane < 16 ? p[i * 16] : 0;
        v[i] = x;
        if (lane < 16) {
#pragma unroll
            for (int b = 0; b < 32; b += 8) {
                low = min(low, (x >> b) & 255);
                high = max(high, (x >> b) & 255);
            }
        }
    }
    low = __reduce_min_sync(0xffffffff, low);
    high = __reduce_max_sync(0xffffffff, high);
    if (!lane)
        bias[g] = high - low < 32 ? make_uint2(low * 0x01010101u, 0x1f1f1f1fu) : make_uint2(0, ~0u);
    if (high - low >= 32 || lane >= 16)
        return;
#pragma unroll
    for (int i = 0; i < 8; i++)
        v[i] -= low * 0x01010101u;
    v[0] |= (v[5] & 0x07070707) << 5;
    v[1] |= (v[5] & 0x18181818) << 2 | (v[6] & 0x01010101) << 7;
    v[2] |= (v[6] & 0x0e0e0e0e) << 4;
    v[3] |= (v[6] & 0x10101010) << 1 | (v[7] & 0x03030303) << 6;
    v[4] |= (v[7] & 0x1c1c1c1c) << 3;
#pragma unroll
    for (int i = 0; i < 8; i++)
        p[i * 16] = v[i];
}
__device__ unsigned restore(Matrix p, int tile, int k, int t, unsigned code) {
    auto b = p.bias[tile * ((k + 511) / 512) + t / 8];
    return (code & b.y) + b.x;
}

// 1.0 uses a=1. 1.5 uses per-projection calibrated static a.
// Quantize all 16 channels with one rounded E4M3 scale. No amax rescaling.
__global__ void nv_quant(const BF *x, Byte *out, Byte *sf, int groups, float inverse = 1.f,
                         int stride = 0) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= groups)
        return;
    float v[16], peak = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        v[j] = float(x[16 * i + j]);
        peak = fmaxf(peak, fabsf(v[j]));
    }
    Byte scale = e4(inverse * (peak * (1.f / 6)));
    float mul = quant_multiplier(scale, inverse);
    unsigned long long bits = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        bits |= (unsigned long long)fp4_pair(v[2 * j] * mul, v[2 * j + 1] * mul) << (8 * j);
    if (stride) {
        int row = i / stride, col = i % stride;
        int tile = (row / 8 * (stride / 4) + col / 4) * 8 + row % 8;
        auto p = (unsigned *)out + tile * 8 + (col % 2) * 4 + (col % 4) / 2;
        p[0] = unsigned(bits);
        p[2] = unsigned(bits >> 32);
        sf[tile * 4 + col % 4] = scale;
    } else {
        ((unsigned long long *)out)[i] = bits;
        sf[i] = scale;
    }
}

// Quantize SwiGLU directly into the down projection's MMA layout.
// A four-lane group owns one E4M3 scale. Keep both BF16 boundaries.
__global__ void swiglu_quant(const BF *x, Byte *out, Byte *scales, int rows, float inverse) {
    int i = blockIdx.x * 128 + threadIdx.x, lane = i % 4;
    if (i >= rows * (I / 4))
        return;
    int row = i / (I / 4), col = i % (I / 4) / 4;
    int offset = row * 2 * I + col * 16 + lane * 4;
    float v[4], peak = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = x[offset + j];
        v[j] = bf(bf(a / (1.f + expf(-a))) * float(x[offset + I + j]));
        peak = fmaxf(peak, fabsf(v[j]));
    }
#pragma unroll
    for (int d = 1; d <= 2; d *= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d, 4));
    Byte scale = e4(inverse * (peak * (1.f / 6)));
    float mul = quant_multiplier(scale, inverse);
    unsigned val = fp4_pair(v[0] * mul, v[1] * mul) | unsigned(fp4_pair(v[2] * mul, v[3] * mul))
                                                          << 8;
    val |= __shfl_xor_sync(0xffffffff, val, 1) << 16;
    int tile = (row / 8 * (I / 64) + col / 4) * 8 + row % 8;
    bool packed = rows >= 16;
    if (lane == 0)
        scales[packed ? tile * 4 + col % 4 : i / 4] = scale;
    if (!(lane & 1)) {
        int dest = packed ? tile * 8 + (col % 2) * 4 + col % 4 / 2 + lane : i / 2;
        ((unsigned *)out)[dest] = val;
    }
}
// Encode the BF16 SwiGLU result (or the final RMSNorm) into MXFP8.
// With BF16 inputs, ceil(log2(amax / 448)) can be computed exactly by
// comparing the significand against 1.75, including the power-of-two tie.
template <bool Swi> __global__ void mx_quant(const BF *x, Byte *out, Byte *sf, int k, int groups) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= groups * 8)
        return;
    int j = i * 4;
    if constexpr (Swi)
        j += j / k * k;
    float v[4], peak = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        float a = float(x[j + t]);
        if constexpr (Swi)
            a = bf(bf(a / (1.f + expf(-a))) * float(x[j + k + t]));
        v[t] = a;
        peak = fmaxf(peak, fabsf(a));
    }
#pragma unroll
    for (int d = 1; d < 8; d *= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d, 8));
    unsigned bits = __float_as_uint(peak);
    int exp = max(0, int(bits >> 23) - 8 + ((bits & 0x7fffff) > 0x600000));
    float inv = __uint_as_float(unsigned(254 - exp) << 23);
    if (i % 8 == 0)
        sf[i / 8] = exp;
    unsigned z = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t)
        z |= unsigned(e4(v[t] * inv)) << (8 * t);
    ((unsigned *)out)[i] = z;
}

template <int Index>
__device__ inline void mx_mma(float4 &d, uint4 a, uint2 b, unsigned sa, unsigned sb) {
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col."
        "f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%12,0}, %11, {%12,0};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(sa), "r"(sb), "n"(Index));
}
enum Format { NV, MX };
template <Format F, int K, int Groups, bool Packed = false, bool Compact = false, int WarpCount = 4>
__global__ void projection(Matrix p, const unsigned *x, const unsigned *xs, BF *y, int m, int n,
                           BF *remote = nullptr) {
    constexpr int tiles = K / (F == NV ? 64 : 32);
    constexpr int steps = F == MX ? 4 : 1;
    int lane = threadIdx.x % 32, tile = blockIdx.x * WarpCount + threadIdx.x / 32;
    int base = blockIdx.y * (Groups * 8);
    if (tile * 16 >= n)
        return;
    const uint4 *w = (const uint4 *)p.w + tile * tiles * 32 + lane;
    const unsigned *sf =
        (const unsigned *)p.sf + tile * (tiles / steps) * 16 + lane / 4 + (lane % 2) * 8;
    float4 accum[Groups]{};
    if constexpr (Compact) {
#pragma unroll 1
        for (int t = 0; t < tiles / 8 * 8; t += 8) {
            auto info = __ldlu(p.bias + tile * ((tiles + 7) / 8) + t / 8);
            unsigned q[8];
#pragma unroll
            for (int j = 0; j < 5; j++)
                q[j] = __ldlu(sf + (t + j) * 16);
            q[5] = ((q[0] >> 5) & 0x07070707) | ((q[1] >> 2) & 0x18181818);
            q[6] = ((q[1] >> 7) & 0x01010101) | ((q[2] >> 4) & 0x0e0e0e0e) |
                   ((q[3] >> 1) & 0x10101010);
            q[7] = ((q[3] >> 6) & 0x03030303) | ((q[4] >> 3) & 0x1c1c1c1c);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                unsigned sa = (q[j] & info.y) + info.x;
                if (j >= 5 && info.y == ~0u)
                    sa = sf[(t + j) * 16];
                uint4 a = __ldlu(w + (t + j) * 32);
#pragma unroll
                for (int g = 0; g < Groups; g++) {
                    int index = (g * tiles + t + j) * 8 + lane / 4;
                    auto b = ((const uint2 *)x)[index * 4 + lane % 4];
                    mma<BS_DTYPE_NVFP4>(accum[g], a, b, sa, xs[index]);
                }
            }
        }
    }
#pragma unroll 8
    for (int t = Compact ? tiles / 8 * 8 : 0; t < tiles; t += steps) {
        unsigned sa = sf[t / steps * 16];
        if constexpr (!Compact && F == NV && (K == H || K == I))
            if (Groups == 8 || p.bias)
                sa = restore(p, tile, K, t, sa);
#pragma unroll
        for (int u = 0; u < steps; ++u) {
            uint4 a = __ldcs(w + (t + u) * 32);
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                uint2 b;
                unsigned sb;
                if constexpr (Groups == 8 || Packed) {
                    int index = ((base / 8 + g) * tiles + t) * 8 + lane / 4;
                    b = ((const uint2 *)x)[index * 4 + lane % 4];
                    sb = xs[index];
                } else {
                    int row = min(base + 8 * g + lane / 4, m - 1);
                    const unsigned *z = x + (row * tiles + t + u) * 8 + lane % 4;
                    b = make_uint2(z[0], z[4]);
                    sb = xs[(row * tiles + t) / steps];
                }
                if constexpr (F == NV)
                    mma<BS_DTYPE_NVFP4>(accum[g], a, b, sa, sb);
                else if constexpr (F == MX) {
                    if (u == 0)
                        mx_mma<0>(accum[g], a, b, sa, sb);
                    if (u == 1)
                        mx_mma<1>(accum[g], a, b, sa, sb);
                    if (u == 2)
                        mx_mma<2>(accum[g], a, b, sa, sb);
                    if (u == 3)
                        mx_mma<3>(accum[g], a, b, sa, sb);
                }
            }
        }
    }
    float alpha = 1.f;
    if constexpr (F == NV) {
        int col = tile * 16;
        alpha = n == Proj ? (col < Q       ? p.a
                             : col < Q + D ? p.b
                                           : p.c)
                          : (n == 2 * I && col >= I ? p.b : p.a);
    }
    if constexpr (F == NV && K == I && Groups == 2)
        if (remote)
            post_tile(remote, tile * 16, accum[0], accum[1], alpha);
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        float4 d = accum[g];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int row = base + 8 * g + lane % 4 * 2 + i % 2, col = tile * 16 + lane / 4 + 8 * (i / 2);
            float v = i == 0 ? d.x : i == 1 ? d.y : i == 2 ? d.z : d.w;
            if (row < m)
                y[row * n + col] = __float2bfloat16_rn(v * alpha);
        }
    }
}
// At 128 rows each warp holds 32 output columns, reusing each
// activation fragment twice and streaming the weights only once.
template <int N, int M, bool Tail = false>
__global__ void wide_projection(Matrix p, const uint2 *x, const unsigned *sf, BF *dst, int n, int k,
                                int rows = 0, BF *remote = nullptr) {
    int a = ((Tail ? blockIdx.y : blockIdx.x) * 4 + threadIdx.x / 32) * N;
    int b = (Tail ? blockIdx.x : blockIdx.y) * M;
    int kt = k / 64, l = threadIdx.x % 32;
    float4 c[N][M]{};
#pragma unroll 2
    for (int j = 0; j < kt; j++) {
        uint4 w[N];
        unsigned sa[N];
#pragma unroll
        for (int t = 0; t < N; t++) {
            int h = (a + t) * kt + j;
            w[t] = ((uint4 *)p.w)[h * 32 + l];
            unsigned code = ((unsigned *)p.sf)[h * 16 + l / 4 + (l % 2) * 8];
            sa[t] = restore(p, a + t, k, j, code);
        }
#pragma unroll
        for (int t = 0; t < M; t++) {
            int h = (b + t) * kt + j;
            auto v = x[h * 32 + l];
            auto sb = sf[h * 8 + l / 4];
#pragma unroll
            for (int i = 0; i < N; i++)
                mma<BS_DTYPE_NVFP4>(c[i][t], w[i], v, sa[i], sb);
        }
    }
    if constexpr (Tail && N == 4) {
#pragma unroll
        for (int i = 0; i < N; i++) {
#pragma unroll
            for (int t = 0; t < M; t += 2) {
                post_tile(remote + (b + t) * 8 * H, (a + i) * 16, c[i][t], c[i][t + 1], p.a);
                __syncwarp();
            }
        }
    }
#pragma unroll
    for (int i = 0; i < N; i++) {
#pragma unroll
        for (int t = 0; t < M; t++) {
            auto d = c[i][t];
            auto y = dst + ((b + t) * 8 + (l % 4) * 2) * n + (a + i) * 16 + l / 4;
            int row = (b + t) * 8 + (l % 4) * 2;
            if (!Tail || row < rows) {
                y[0] = __float2bfloat16_rn(d.x * p.a);
                y[8] = __float2bfloat16_rn(d.z * p.a);
            }
            if (!Tail || row + 1 < rows) {
                y[n] = __float2bfloat16_rn(d.y * p.a);
                y[8 + n] = __float2bfloat16_rn(d.w * p.a);
            }
        }
    }
}
template <Format F, int K>
void gemm(Matrix p, const Byte *x, const Byte *xs, BF *y, int m, int n, Stream s,
          bool packed = false, BF *remote = nullptr) {
    if constexpr (F == NV && (K == H || K == I)) {
        if (packed) {
            if (m == Block) {
                constexpr int warps = K == H ? 8 : 4;
                projection<F, K, 2, true, true, warps><<<n / (16 * warps), 32 * warps, 0, s>>>(
                    p, (const unsigned *)x, (const unsigned *)xs, y, m, n, remote);
                return;
            }
            // Balance the 19968-column gate/up and 6656-column down
            // matrices independently. Both consume the same 8x64 layout.
            if (m == 96) {
                if constexpr (K == H)
                    wide_projection<3, 12><<<n / 192, 128, 0, s>>>(p, (const uint2 *)x,
                                                                   (const unsigned *)xs, y, n, K);
                else
                    wide_projection<4, 6><<<dim3(n / 256, 2), 128, 0, s>>>(
                        p, (const uint2 *)x, (const unsigned *)xs, y, n, K);
                return;
            }
            if (m > 128) {
                // Schedule all row tiles for the same weights consecutively.
                // The final tile fits the 256-row arena, even for a short tail.
                if constexpr (K == H)
                    wide_projection<3, 8, true><<<dim3(div_up(m, 64), n / 192), 128, 0, s>>>(
                        p, (const uint2 *)x, (const unsigned *)xs, y, n, K, m);
                else if (m <= 240)
                    wide_projection<4, 6, true><<<dim3(div_up(m, 48), n / 256), 128, 0, s>>>(
                        p, (const uint2 *)x, (const unsigned *)xs, y, n, K, m, remote);
                else
                    wide_projection<4, 8, true><<<dim3(div_up(m, 64), n / 256), 128, 0, s>>>(
                        p, (const uint2 *)x, (const unsigned *)xs, y, n, K, m, remote);
                return;
            }
            if (m == 128) {
                if constexpr (K == H)
                    wide_projection<2, 16><<<n / 128, 128, 0, s>>>(p, (const uint2 *)x,
                                                                   (const unsigned *)xs, y, n, K);
                else
                    wide_projection<4, 8><<<dim3(n / 256, 2), 128, 0, s>>>(
                        p, (const uint2 *)x, (const unsigned *)xs, y, n, K);
                return;
            }
            projection<F, K, 8><<<dim3(div_up(n, 64), div_up(m, 64)), 128, 0, s>>>(
                p, (const unsigned *)x, (const unsigned *)xs, y, m, n);
            return;
        }
    }
    dim3 grid(div_up(n, 64), div_up(m, m <= 8 ? 8 : m <= 16 ? 16 : 32));
    if (m <= 8)
        projection<F, K, 1>
            <<<grid, 128, 0, s>>>(p, (const unsigned *)x, (const unsigned *)xs, y, m, n);
    else if (m <= 16)
        projection<F, K, 2>
            <<<grid, 128, 0, s>>>(p, (const unsigned *)x, (const unsigned *)xs, y, m, n, remote);
    else
        projection<F, K, 4>
            <<<grid, 128, 0, s>>>(p, (const unsigned *)x, (const unsigned *)xs, y, m, n);
}
} // namespace

bs_status_t Rank::pack() {
    // Chunk on a complete tile boundary and reuse work memory before inference.
    auto transform = [&](Byte *base, int n, int bytes, bool scale) -> bs_status_t {
        int step = (4 << 20) / bytes / 16 * 16;
        for (int row = 0; row < n; row += step) {
            auto p = base + size_t(row) * bytes;
            int size = std::min(step, n - row) * bytes;
            if (scale)
                transpose_scales<<<div_up(size / 4, 256), 256, 0, s>>>(
                    (unsigned *)p, (unsigned *)w.act, bytes / 4, size / 4);
            else
                interleave<<<div_up(size / 16, 256), 256, 0, s>>>((unsigned *)p, (uint4 *)w.act,
                                                                  bytes / 4, size / 16);
            CUDA(cudaMemcpyAsync(p, w.act, size, cudaMemcpyDeviceToDevice, s));
        }
        return BS_OK;
    };
    auto pack = [&](Matrix p, int n, int k, bool mx = false) -> bs_status_t {
        TRY(transform(p.w, n, mx ? k : k / 2, false));
        return transform(p.sf, n, mx ? k / 32 : k / 16, true);
    };
    if (qat) {
        auto narrow = [&](Matrix p, int n, int k) { return pack_a16(p, n, k, w.act, s); };
        for (auto &l : layers) {
            TRY(narrow(l.qkg, QatProj, H));
            TRY(narrow(l.o, H, Q));
            TRY(pack(l.gu, 2 * I, H));
            TRY(pack(l.down, H, I));
        }
        for (auto &l : layers) {
            constexpr int gu = 2 * I / 16 * (H / 512), down = H / 16 * ((I + 511) / 512);
            pack_scales<H><<<div_up(gu, 4), 128, 0, s>>>((unsigned *)l.gu.sf, l.gu.bias, gu);
            pack_scales<I>
                <<<div_up(down, 4), 128, 0, s>>>((unsigned *)l.down.sf, l.down.bias, down);
        }
        TRY(narrow(head, V, H));
        if (draft) {
            TRY(narrow(a.fc, H / 2, H * 5));
            for (auto &l : a.layers) {
                TRY(narrow(l.qkv, Q + 2 * DraftKV, H));
                TRY(narrow(l.o, H / 2, 2 * Q));
                TRY(narrow(l.gu, 2 * I, H));
                TRY(narrow(l.down, H / 2, 2 * I));
            }
        }
        return status(cudaGetLastError());
    }
    for (auto &l : layers) {
        TRY(pack(l.qkg, Proj, H));
        TRY(pack(l.o, H, Q));
        TRY(pack(l.gu, 2 * I, H));
        TRY(pack(l.down, H, I, true));
    }
    TRY(pack(head, V, H, true));
    return status(cudaGetLastError());
}

bs_status_t Rank::project(const Layer &l, int m) {
    if (qat) {
        w4a16(l.qkg, m == Block ? w.tiles : w.x, w.qkg, m, QatProj, H, s);
        return status(cudaGetLastError());
    }
    nv_quant<<<div_up(m * H / 16, 128), 128, 0, s>>>(w.x, w.qx, w.sx, m * H / 16);
    gemm<NV, H>(l.qkg, w.qx, w.sx, w.qkg, m, Proj, s);
    return bf_gemm(rt->lt[id], s, w.workspace, l.v, w.x, w.v, D, m, H, true, 1);
}
void Rank::output_projection(const Layer &l, int m) {
    if (qat)
        return w4a16(l.o, tiled_attention ? w.tiles : w.act, w.partial, m, H, Q, s,
                     (m == Block || m > 128) ? peer->w.inbox + posted_offset(false) : nullptr);
    nv_quant<<<div_up(m * Q / 16, 128), 128, 0, s>>>(w.act, w.qx, w.sx, m * Q / 16);
    gemm<NV, Q>(l.o, w.qx, w.sx, w.partial, m, H, s);
}
void Rank::mlp(const Layer &l, int m) {
    if (qat) {
        Matrix gu = l.gu, down = l.down;
        gu.a *= gu.input;
        gu.b *= gu.input;
        down.a *= down.input;
        if (m != Block)
            nv_quant<<<div_up(m * H / 16, 128), 128, 0, s>>>(w.x, w.qx, w.sx, m * H / 16,
                                                             1.f / gu.input, m > 16 ? H / 16 : 0);
        gemm<NV, H>(gu, w.qx, w.sx, w.act, m, 2 * I, s, m >= 16);
        swiglu_quant<<<div_up(m * I / 4, 128), 128, 0, s>>>(w.act, w.qx, w.sx, m, 1.f / down.input);
        gemm<NV, I>(down, w.qx, w.sx, w.partial, m, H, s, m >= 16,
                    (m == Block || m > 128) ? peer->w.inbox + posted_offset(true) : nullptr);
        return;
    }
    nv_quant<<<div_up(m * H / 16, 128), 128, 0, s>>>(w.x, w.qx, w.sx, m * H / 16);
    gemm<NV, H>(l.gu, w.qx, w.sx, w.act, m, 2 * I, s);
    mx_quant<true><<<div_up(m * I / 4, 128), 128, 0, s>>>(w.act, w.qx, w.sx, I, m * I / 32);
    gemm<MX, I>(l.down, w.qx, w.sx, w.partial, m, H, s);
}
void Rank::lm_head(int m) {
    if (qat)
        return w4a16(head, w.x, w.act, m, V, H, s);
    mx_quant<false><<<div_up(m * H / 4, 128), 128, 0, s>>>(w.x, w.qx, w.sx, H, m * H / 32);
    gemm<MX, H>(head, w.qx, w.sx, w.act, m, V, s);
}
} // namespace muse
