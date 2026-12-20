#include "qwen4.cuh"
#include "mma.cuh"
#include <stdexcept>

namespace q4 {
namespace {
// Register order for one warp computing W[16,K] @ X[8,K]^T.
// The same 512-byte tile holds 16 BF16, 32 E4M3 or 64 E2M1 columns.
__global__ void pack_words(const unsigned *src, uint4 *dst, int words, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int tile = i / 32, lane = i % 32;
    int row = tile / (words / 8) * 16 + lane / 4;
    int j = row * words + tile % (words / 8) * 8 + lane % 4;
    dst[i] = make_uint4(src[j], src[j + 8 * words], src[j + 4], src[j + 8 * words + 4]);
}
__global__ void pack_sf(const unsigned *src, unsigned *dst, int tiles, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count)
        dst[i] = src[(i / 16 / tiles * 16 + i % 16) * tiles + i / 16 % tiles];
}
template <bool F8, int Split = 0>
__global__ void dense(const uint4 *w, const unsigned *x, BF *y, int m, int n, int tiles,
                      const float *sx, const float *sw, float *out) {
    int lane = threadIdx.x % 32, tile = blockIdx.x * 4 + threadIdx.x / 32;
    if (tile * 16 >= n)
        return;
    int base = blockIdx.y * 8;
    int j = min(base + lane / 4, m - 1);
    x += j * tiles * 8 + lane % 4;
    w += tile * tiles * 32 + lane;
    float4 acc{}, sum{};
#pragma unroll 8
    for (int t = 0; t < tiles; t++) {
        uint2 a = make_uint2(x[t * 8], x[t * 8 + 4]);
        mma<F8 ? BS_DTYPE_FP8_E4M3 : BS_DTYPE_BF16>(acc, __ldcs(w + 32 * t), a, 0, 0);
        if constexpr (Split == 16) {
            // BF16 prefill GEMM uses eight 256-column partial products.
            // Rounding only the final sum changes top-k routing decisions.
            if (t % 16 == 15) {
                sum.x += bf(acc.x);
                sum.y += bf(acc.y);
                sum.z += bf(acc.z);
                sum.w += bf(acc.w);
                acc = {};
            }
        } else if constexpr (Split > 16) {
            // PLE prefill uses serial split-K. Its running output, not
            // each separate operand, is rounded at the partition boundary.
            if (t % Split == Split - 1 || t + 1 == tiles) {
                sum.x = bf(sum.x + acc.x);
                sum.y = bf(sum.y + acc.y);
                sum.z = bf(sum.z + acc.z);
                sum.w = bf(sum.w + acc.w);
                acc = {};
            }
        }
    }
    if constexpr (Split != 0)
        acc = sum;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int row = base + lane % 4 * 2 + i % 2, col = tile * 16 + lane / 4 + 8 * (i / 2);
        if (row < m) {
            float v = i == 0 ? acc.x : i == 1 ? acc.y : i == 2 ? acc.z : acc.w;
            if constexpr (F8)
                v = (v * sw[col]) * sx[row];
            if (out)
                out[row * n + col] = F8 ? bf(v) : v;
            else
                y[row * n + col] = __float2bfloat16_rn(v);
        }
    }
}
// The eight-row router reduces FP32 subtiles before rounding each
// logit. An uninterrupted 2048-column tensor-core accumulation changes
// the top-eight weights near BF16 ties. Parallelize K over eight warps.
__global__ void small_router(const uint4 *w, const unsigned *x, float *out, int m) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int base = blockIdx.y * 8;
    x += min(m - 1, base + lane / 4) * 1024 + lane % 4;
    w += blockIdx.x * 128 * 32 + lane;
    float4 sum{};
#pragma unroll
    for (int j = 0; j < 16; j++) {
        int t = j * 8 + warp;
        float4 v{};
        mma<BS_DTYPE_BF16>(v, __ldcs(w + t * 32), make_uint2(x[t * 8], x[t * 8 + 4]), 0, 0);
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    __shared__ float4 partial[8][32];
    partial[warp][lane] = sum;
    __syncthreads();
    if (warp)
        return;
    float4 z{};
#pragma unroll
    for (int j = 0; j < 8; j++) {
        float4 u = partial[j][lane];
        z.x += u.x;
        z.y += u.y;
        z.z += u.z;
        z.w += u.w;
    }
    int row = base + lane % 4 * 2, col = blockIdx.x * 16 + lane / 4;
    if (row < m) {
        out[row * 256 + col] = z.x;
        out[row * 256 + col + 8] = z.z;
    }
    if (row + 1 < m) {
        out[(row + 1) * 256 + col] = z.y;
        out[(row + 1) * 256 + col + 8] = z.w;
    }
}
// Keep independent accumulators for four groups of eight verification
// rows. The warp streams each weight fragment once, preserving the K
// accumulation order used in the single-token and eight-row paths.
template <int Groups>
__global__ void batched(const uint4 *w, const unsigned *x, BF *y, int m, int n, int tiles,
                        const float *sx, const float *sw, float *out) {
    int lane = threadIdx.x % 32, tile = blockIdx.x * 4 + threadIdx.x / 32;
    if (tile * 16 >= n)
        return;
    int base = blockIdx.y * 8 * Groups;
    w += tile * tiles * 32 + lane;
    float4 acc[Groups]{};
#pragma unroll 2
    for (int t = 0; t < tiles; t++) {
        uint4 weight = __ldcs(w + 32 * t);
#pragma unroll
        for (int g = 0; g < Groups; g++) {
            int j = min(base + 8 * g + lane / 4, m - 1);
            auto src = x + (j * tiles + t) * 8 + lane % 4;
            mma<BS_DTYPE_FP8_E4M3>(acc[g], weight, make_uint2(src[0], src[4]), 0, 0);
        }
    }
#pragma unroll
    for (int g = 0; g < Groups; g++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int row = base + 8 * g + lane % 4 * 2 + i % 2, col = tile * 16 + lane / 4 + 8 * (i / 2);
            if (row < m) {
                auto d = acc[g];
                float v = i == 0 ? d.x : i == 1 ? d.y : i == 2 ? d.z : d.w;
                BF value = __float2bfloat16_rn((v * sw[col]) * sx[row]);
                if (out)
                    out[row * n + col] = float(value);
                else
                    y[row * n + col] = value;
            }
        }
    }
}
} // namespace
bs_status_t Rank::pack() {
    // Reuse the logits buffer until the first forward. Never make another
    // device-sized copy of the expert bank.
    auto pack = [&](std::string key, int n, int row_bytes, bool scale = false) -> bs_status_t {
        auto ptr = at(key).data;
        int chunk = (16 << 20) / row_bytes / 16 * 16;
        for (int j = 0; j < n; j += chunk) {
            int bytes = std::min(chunk, n - j) * row_bytes;
            auto p = ptr + size_t(j) * row_bytes;
            if (scale)
                pack_sf<<<div_up(bytes / 4, 256), 256, 0, s>>>((unsigned *)p, (unsigned *)w.logits,
                                                               row_bytes / 4, bytes / 4);
            else
                pack_words<<<div_up(bytes / 16, 256), 256, 0, s>>>((unsigned *)p, (uint4 *)w.logits,
                                                                   row_bytes / 4, bytes / 16);
            CUDA(cudaMemcpyAsync(p, w.logits, bytes, cudaMemcpyDeviceToDevice, s));
        }
        return BS_OK;
    };
    TRY(pack("head", Vocab, H));
    TRY(pack("ple", 10240, 4096));

    for (int l = 0; l <= 40; l++) {
        std::string k = std::to_string(l) + ".";
        for (auto h : {"attn", "mlp"}) {
            std::string hc = l == 40 ? "final" : k + h;
            TRY(pack(hc + ".d", l == 40 ? 256 : 272, 16384));
            if (l == 40)
                break;
        }
        if (l == 40)
            break;
        TRY(pack(k + "in", l % 4 == 3 ? 5248 : 6176, H));
        TRY(pack(k + "out", H, H));
        TRY(pack(k + "router", 256, H * 2));
        TRY(pack(k + "shared", 512, H));
        TRY(pack(k + "sd", H, 256));
        for (bool down : {false, true}) {
            auto p = k + (down ? "down." : "gu.");
            int n = 256 * (down ? 2048 : 512), cols = down ? 256 : 2048;
            TRY(pack(p + "weight", n, cols / 2));
            TRY(pack(p + "weight_scale", n, cols / 16, true));
        }
    }
    if (cache.slots > 1) {
        TRY(pack("fc", 2048, 10240));
        TRY(pack("sel", 256, 4096));
        for (int i = 0; i < 5; i++) {
            std::string d = "d" + std::to_string(i) + ".";
            TRY(pack(d + "qkv", 1280, H));
            TRY(pack(d + "o", 2048, 1024));
            TRY(pack(d + "gu", 6144, H));
            TRY(pack(d + "down", 2048, 3072));
            TRY(pack(d + "attention_conv", 512, H));
            TRY(pack(d + "mlp_conv", 512, H));
        }
    }
    CUDA(cudaGetLastError());
    return status(cudaStreamSynchronize(s));
}

void Rank::linear(Matrix weight, const BF *x, BF *y, int m, int n, int k, bool fp32, bool prefill) {
    dim3 grid(div_up(n, 64), div_up(m, 8));
    auto out = fp32 ? (float *)y : nullptr;
    if (weight.scale) {
        // CT211 dynamic per-token E4M3 rounds x/scale in FP32.
        // For the SM120 epilogue apply the channel scale first. Reversing
        // the two multiplications changes BF16 rounding on exact ties.
        if (bs_quantize(BS_DTYPE_FP8_E4M3, x, w.qx, nullptr, w.sx, nullptr, 1, m, k, s) != BS_OK)
            throw std::runtime_error("Qwen4 FP8 activation quantization failed");
        if (m >= 24 && n >= 1024) {
            grid.y = div_up(m, 32);
            batched<4><<<grid, 128, 0, s>>>((uint4 *)weight.data, (unsigned *)w.qx, y, m, n, k / 32,
                                            w.sx, weight.scale, out);
        } else if (m > 8 && n >= 1024) {
            grid.y = div_up(m, 16);
            batched<2><<<grid, 128, 0, s>>>((uint4 *)weight.data, (unsigned *)w.qx, y, m, n, k / 32,
                                            w.sx, weight.scale, out);
        } else
            dense<true><<<grid, 128, 0, s>>>((uint4 *)weight.data, (unsigned *)w.qx, y, m, n,
                                             k / 32, w.sx, weight.scale, out);
    } else if (n == 256 && fp32 && (!prefill || m <= 8)) {
        small_router<<<dim3(16, grid.y), 256, 0, s>>>((uint4 *)weight.data, (unsigned *)x, out, m);
    } else if (prefill && n == 10240 && m > 8) {
        if (m <= 32)
            dense<false, 44><<<grid, 128, 0, s>>>((uint4 *)weight.data, (unsigned *)x, y, m, n,
                                                  k / 16, nullptr, nullptr, out);
        else
            dense<false, 64><<<grid, 128, 0, s>>>((uint4 *)weight.data, (unsigned *)x, y, m, n,
                                                  k / 16, nullptr, nullptr, out);
    } else if (n == 256 && fp32 && prefill && m > 8) {
        dense<false, 16><<<grid, 128, 0, s>>>((uint4 *)weight.data, (unsigned *)x, y, m, n, k / 16,
                                              nullptr, nullptr, out);
    } else {
        dense<false><<<grid, 128, 0, s>>>((uint4 *)weight.data, (unsigned *)x, y, m, n, k / 16,
                                          nullptr, nullptr, out);
    }
}
} // namespace q4
