#include "qwen4.cuh"
#include "mma.cuh"
#include "hyperconnection.cuh"
#include <stdexcept>

namespace hyperconnection {
struct alignas(16) Vec {
    BF v[8];
};
// Standalone normalization (embedding and PLE) reduces two eight-value
// vectors per lane. Combined residual updates reduce one.
__global__ void normalize(const BF *res, const BF *weight, BF *norm, int streams) {
    int base = blockIdx.x * 2048 + threadIdx.x * 8;
    int idx = (blockIdx.x % streams) * 2048 + threadIdx.x * 8;
    Vec a = *(const Vec *)(res + base), b = *(const Vec *)(res + base + 1024);
    float sq[8];
#pragma unroll
    for (int j = 0; j < 8; j++)
        sq[j] = float(a.v[j]) * float(a.v[j]) + float(b.v[j]) * float(b.v[j]);
    float r = approx_rsqrt(block_reduce(sum8(sq)) * (1.f / 2048) + 1.e-6f);
    Vec w = *(const Vec *)(weight + idx), v = *(const Vec *)(weight + idx + 1024);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        a.v[j] = __float2bfloat16_rn(q4::gemma(a.v[j], r, w.v[j]));
        b.v[j] = __float2bfloat16_rn(q4::gemma(b.v[j], r, v.v[j]));
    }
    *(Vec *)(norm + base) = a;
    *(Vec *)(norm + base + 1024) = b;
}
// Rows are [token,stream,2048]. Injection belongs to the previous read.
// A null weight materializes only the residual (the boundary before PLE).
__global__ void write_norm(BF *res, const BF *y, const BF *inj, const BF *weight, BF *norm,
                           int n_streams) {
    int stream = blockIdx.x % n_streams, t = blockIdx.x / n_streams;
    int base = blockIdx.x * 2048 + threadIdx.x * 8;
    float a = y ? 2 * __fdividef(1.f, 1.f + __expf(-float(inj[blockIdx.x]) / n_streams)) : 0.f;
    // Keep the packed even and odd FP32 sums separate until the final
    // lane-local addition. A strided load changes normalization ties.

    Vec x = *reinterpret_cast<const Vec *>(res + base), add;
    if (y)
        add = *reinterpret_cast<const Vec *>(y + t * 2048 + threadIdx.x * 8);
    float squares[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        if (y)
            x.v[j] = __float2bfloat16_rn(fmaf(a, float(add.v[j]), float(x.v[j])));
        squares[j] = float(x.v[j]) * float(x.v[j]);
    }
    if (y)
        *reinterpret_cast<Vec *>(res + base) = x;
    if (!weight)
        return;
    float r = approx_rsqrt(block_reduce(sum8(squares)) * (1.f / 2048) + 1.e-6f);
    Vec w = *reinterpret_cast<const Vec *>(weight + stream * 2048 + threadIdx.x * 8);
#pragma unroll
    for (int j = 0; j < 8; j++)
        x.v[j] = __float2bfloat16_rn(q4::gemma(x.v[j], r, w.v[j]));
    *reinterpret_cast<Vec *>(norm + base) = x;
}
__device__ inline float gate_value(float x) {
    float y;
    asm("rcp.approx.f32 %0,%1;" : "=f"(y) : "f"(1.f + expf(-x)));
    return y;
}
// Two interleaved 256-column splits with four MMA warps per split.
template <bool Split, int Partition = 0>
__global__ void down(const uint4 *weight, const unsigned *x, BF *mix, BF *inj, int m, int streams) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int tiles = streams * 128;
    weight += blockIdx.x * tiles * 32 + lane;
    x += min(m - 1, int(blockIdx.y * 8 + lane / 4)) * tiles * 8 + lane % 4;
    float4 acc{}, sum{};
#pragma unroll 4
    for (int j = 0; j < tiles / (Split ? 8 : 1); j++) {
        int t = Split ? (j / 4) * 32 + (warp / 4) * 16 + (j % 4) * 4 + warp % 4 : j;
        mma<BS_DTYPE_BF16>(acc, __ldcs(weight + t * 32), make_uint2(x[t * 8], x[t * 8 + 4]), 0, 0);
        if constexpr (Partition > 0) {
            if (j % Partition == Partition - 1 || j + 1 == tiles) {
                sum.x += bf(acc.x);
                sum.y += bf(acc.y);
                sum.z += bf(acc.z);
                sum.w += bf(acc.w);
                acc = {};
            }
        }
    }
    if constexpr (Partition > 0)
        acc = sum;
    if constexpr (Split) {
        __shared__ float4 tmp[8][32];
        tmp[warp][lane] = acc;
        __syncthreads();
        if (warp)
            return;
#define TOTAL(c)                                                                                   \
    (((tmp[0][lane].c + tmp[1][lane].c) + tmp[2][lane].c) + tmp[3][lane].c) +                      \
        (((tmp[4][lane].c + tmp[5][lane].c) + tmp[6][lane].c) + tmp[7][lane].c)
        acc = make_float4(TOTAL(x), TOTAL(y), TOTAL(z), TOTAL(w));
#undef TOTAL
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int row = blockIdx.y * 8 + lane % 4 * 2 + i % 2,
            col = blockIdx.x * 16 + lane / 4 + i / 2 * 8;
        float v = bf(i == 0 ? acc.x : i == 1 ? acc.y : i == 2 ? acc.z : acc.w);
        if (row < m) {
            if (col < 256)
                mix[row * 256 + col] = __float2bfloat16_rn(
                    (v / streams) * (Split ? gate_value(v / streams)
                                           : __fdividef(1.f, 1.f + __expf(-v / streams))));
            else if (col < 256 + streams)
                inj[row * streams + col - 256] = __float2bfloat16_rn(v);
        }
    }
}
template <bool Large>
__global__ void up(const unsigned *weight, const unsigned *x, const BF *norm, BF *out, BF *tap,
                   int m, int streams, int tap_stride) {
    __shared__ float gate[4][128];
    int c = threadIdx.x / 32, lane = threadIdx.x % 32, base = blockIdx.y * 8;
    weight += ((c * 128 + blockIdx.x) * 16 + lane / 4) * 128;
    x += min(m - 1, base + lane / 4) * 128;
    float4 acc{};
    // Small-M uses two sets of four consecutive BF16s from a 32-wide
    // tile per lane. Larger GEMMs walk two ordinary 16-wide MMA tiles.
#pragma unroll
    for (int j = 0; j < 8; j++) {
        if constexpr (Large) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                int k = j * 16 + h * 8 + lane % 4;
                auto w = weight + k;
                uint4 a = make_uint4(w[0], w[1024], w[4], w[1028]);
                mma<BS_DTYPE_BF16>(acc, a, make_uint2(x[k], x[k + 4]), 0, 0);
            }
        } else {
            int k = j * 16 + lane % 4 * 4;
            auto u = __ldcs((const uint4 *)(weight + k)),
                 v = __ldcs((const uint4 *)(weight + k + 1024));
            auto z = *(const uint4 *)(x + k);
            mma<BS_DTYPE_BF16>(acc, make_uint4(u.x, v.x, u.y, v.y), make_uint2(z.x, z.y), 0, 0);
            mma<BS_DTYPE_BF16>(acc, make_uint4(u.z, v.z, u.w, v.w), make_uint2(z.z, z.w), 0, 0);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int t = lane % 4 * 2 + i % 2, d = lane / 4 + i / 2 * 8;
        float v = i == 0 ? acc.x : i == 1 ? acc.y : i == 2 ? acc.z : acc.w;
        if (base + t < m)
            gate[c][t * 16 + d] =
                Large ? __fdividef(1.f, 1.f + __expf(-bf(v)))
                      : gate_value(v) *
                            float(norm[((base + t) * streams + c) * 2048 + blockIdx.x * 16 + d]);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        int t = base + i / 16, d = blockIdx.x * 16 + i % 16;
        if (t >= m)
            continue;
        float z = 0.f;
#pragma unroll
        for (int h = 0; h < 4; h++)
            if (h < streams) {
                if constexpr (Large)
                    z = fmaf(gate[h][i], float(norm[(t * streams + h) * 2048 + d]), z);
                else
                    z += gate[h][i];
            }
        BF v = __float2bfloat16_rn(z / streams);
        out[t * 2048 + d] = v;
        if (tap)
            tap[t * tap_stride + d] = v;
    }
}
void read(const BF *norm, const BF *wd, const BF *wu, BF *mix, BF *inj, BF *x, BF *tap, int m,
          int physical, int n_streams, Stream s, int tap_stride) {
    if ((n_streams != 3 && n_streams != 4) || physical < m || m < 1 || (tap && tap_stride < 2048))
        throw std::invalid_argument("invalid HyperConnection shape");
    dim3 grid(inj ? 17 : 16, div_up(m, 8));
    if (physical <= 48 && inj)
        down<true><<<grid, 256, 0, s>>>((const uint4 *)wd, (const unsigned *)norm, mix, inj, m,
                                        n_streams);
    else if (physical > 48 && inj)
        down<false, 40>
            <<<grid, 32, 0, s>>>((const uint4 *)wd, (const unsigned *)norm, mix, inj, m, n_streams);
    else if (physical > 48)
        down<false, 48>
            <<<grid, 32, 0, s>>>((const uint4 *)wd, (const unsigned *)norm, mix, inj, m, n_streams);
    else
        down<false>
            <<<grid, 32, 0, s>>>((const uint4 *)wd, (const unsigned *)norm, mix, inj, m, n_streams);
    if (physical >= 33)
        up<true><<<dim3(128, grid.y), 32 * n_streams, 0, s>>>(
            (const unsigned *)wu, (const unsigned *)mix, norm, x, tap, m, n_streams, tap_stride);
    else
        up<false><<<dim3(128, grid.y), 32 * n_streams, 0, s>>>(
            (const unsigned *)wu, (const unsigned *)mix, norm, x, tap, m, n_streams, tap_stride);
}
} // namespace hyperconnection
namespace q4 {
void Rank::hc(Step p, const std::string &key, bool pending, bool final, int tap) {
    if (pending)
        hyperconnection::write_norm<<<p.rows() * 4, 256, 0, s>>>(w.res, w.y, w.inj,
                                                                 param(key + ".n"), w.norm, 4);
    else
        hyperconnection::normalize<<<p.rows() * 4, 128, 0, s>>>(w.res, param(key + ".n"), w.norm,
                                                                4);
    // Partition speculative verification into <=32-row groups. A target
    // token then takes the same gate rounding path as its one-step decode.
    int group = p.prefill() ? 64 : 32;
    for (int t = 0; t < p.rows(); t += group) {
        int m = std::min(group, p.rows() - t);
        hyperconnection::read(w.norm + t * 8192, param(key + ".d"), param(key + ".u"),
                              w.mix + t * 256, final ? nullptr : w.inj + t * 4, w.x + t * H,
                              tap < 0 ? nullptr : w.taps + tap * H + t * 10240, m,
                              p.prefill() ? p.physical() : m, 4, s, 10240);
    }
}
namespace {
__global__ void ple_gate(Step p, const BF *res, const BF *proj, const BF *wk, const BF *wq,
                         const BF *wc, BF *u, BF *history) {
    int t = blockIdx.x / 4, c = blockIdx.x % 4, i = threadIdx.x;
    auto q = res + blockIdx.x * H;
    auto k = proj + t * 10240 + c * H;
    auto v = proj + t * 10240 + 8192;
    // Each lane owns two 128-bit loads separated by half the head.
    // Fold the two halves together before summing the eight channels.
    using hyperconnection::Vec;
    int col = i * 8;
    Vec key[2], query[2];
    float kk[8]{}, qq[8]{}, dot[8]{}, uu[8]{};
#pragma unroll
    for (int b = 0; b < 2; b++) {
        key[b] = *(const Vec *)(k + col + 1024 * b);
        query[b] = *(const Vec *)(q + col + 1024 * b);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            kk[j] += float(key[b].v[j]) * float(key[b].v[j]);
            qq[j] += float(query[b].v[j]) * float(query[b].v[j]);
        }
    }
    float kr = approx_rsqrt(block_reduce(sum8(kk)) / H + 1.e-6f);
    float qr = approx_rsqrt(block_reduce(sum8(qq)) / H + 1.e-6f);
#pragma unroll
    for (int b = 0; b < 2; b++) {
        auto a = *(const Vec *)(wk + c * H + col + 1024 * b),
             d = *(const Vec *)(wq + c * H + col + 1024 * b);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float kn = bf(float(key[b].v[j]) * kr * (1.f + float(a.v[j])));
            float qn = bf(float(query[b].v[j]) * qr * (1.f + float(d.v[j])));
            dot[j] += bf(kn * qn);
        }
    }
    float d = bf(__fdividef(bf(block_reduce(sum8(dot))), sqrtf(float(H))));
    float l = d == 0 ? 0 : copysignf(bf(sqrtf(fmaxf(fabsf(d), 1.e-6f))), d);
    float g = bf(__fdividef(1.f, 1.f + __expf(-l)));
    u += blockIdx.x * H + col;
    Vec val[2];
#pragma unroll
    for (int b = 0; b < 2; b++) {
        val[b] = *(const Vec *)(v + col + 1024 * b);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float a = bf(g * float(val[b].v[j]));
            val[b].v[j] = __float2bfloat16_rn(a);
            uu[j] += a * a;
        }
        *(Vec *)(u + b * 1024) = val[b];
    }
    float r = approx_rsqrt(block_reduce(sum8(uu)) / H + 1.e-6f);
    history += ((p.seq(t) * Ring + p.pos(t) % Ring) * 4 + c) * H + col;
#pragma unroll
    for (int b = 0; b < 2; b++) {
        auto w = *(const Vec *)(wc + c * H + col + 1024 * b);
#pragma unroll
        for (int j = 0; j < 8; j++)
            val[b].v[j] = __float2bfloat16_rn(float(val[b].v[j]) * r * (1.f + float(w.v[j])));
        *(Vec *)(history + 1024 * b) = val[b];
    }
}
__global__ void ple_conv(Step p, BF *res, const BF *u, const BF *z, const BF *weight) {
    int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, pos = p.pos(t);
    float a = 0;
#pragma unroll
    for (int r = 0; r < 4; r++) {
        int at = pos - 9 + 3 * r;
        if (at >= 0)
            a = fmaf(float(z[(p.seq(t) * Ring + at % Ring) * 8192 + j]), float(weight[j * 4 + r]),
                     a);
    }
    int i = t * 8192 + j;
    res[i] = __float2bfloat16_rn(
        float(res[i]) + bf(float(u[i]) + bf(bf(a) * __fdividef(1.f, 1.f + __expf(-bf(a))))));
}
} // namespace
bs_status_t Rank::engram(Step p) {
    hyperconnection::write_norm<<<p.rows() * 4, 256, 0, s>>>(w.res, w.y, w.inj, nullptr, nullptr,
                                                             4);
    linear(at("ple"), w.ple, w.proj, p.rows(), 10240, H, false, p.prefill());
    ple_gate<<<4 * p.rows(), 128, 0, s>>>(p, w.res, w.proj, param("norm_key"), param("norm_query"),
                                          param("norm_conv"), w.mid, cache.z);
    ple_conv<<<dim3(32, p.rows()), 256, 0, s>>>(p, w.res, w.mid, cache.z, param("pconv"));
    return status(cudaGetLastError());
}
} // namespace q4
