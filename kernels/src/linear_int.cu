#include "linear.cuh"

namespace {
struct Projection {
    const Byte *w;
    const void *x;
    void *y;
    int m, n, k;
    unsigned input, output;
    int group;
    const float *channel;
    bs_int4_scales_t affine{};
    float *scale{};
    int *codes{};

    __device__ float activation(size_t i) const {
        if (input == BS_DTYPE_F16) return float(((const __half *)x)[i]);
        if (input == BS_DTYPE_F32) return ((const float *)x)[i];
        return float(((const BF *)x)[i]);
    }
    __device__ void store(int i, float value) const {
        if (output == BS_DTYPE_F32)
            ((float *)y)[i] = value;
        else if (output == BS_DTYPE_F16)
            ((__half *)y)[i] = __float2half_rn(value);
        else
            ((BF *)y)[i] = __float2bfloat16_rn(value);
    }
};

__device__ inline int nibble(const Byte *p, size_t i) {
    return (p[i / 2] >> (4 * (i & 1))) & 15;
}
__device__ inline float half_at(const Byte *p) {
    return __half2float(__ushort_as_half(unsigned(p[0]) | unsigned(p[1]) << 8));
}
template <int F> __device__ inline float weight(const Projection &p, size_t i) {
    if constexpr (F == BS_DTYPE_F32) return ((const float *)p.w)[i];
    if constexpr (F == BS_DTYPE_F16) return float(((const __half *)p.w)[i]);
    if constexpr (F == BS_DTYPE_INT8_W8A16) return float(((const int8_t *)p.w)[i]);
    if constexpr (F == BS_DTYPE_INT4_AWQ || F == BS_DTYPE_INT4_GPTQ) {
        size_t g = i / p.group, z = g;
        if (p.affine.packing != BS_INT4_ROW) {
            size_t n = i / p.k, k = i % p.k;
            g = (k / p.group) * p.n + n;
            if constexpr (F == BS_DTYPE_INT4_AWQ) {
                size_t packed = (n & ~size_t(7)) + (n % 8) / 2 + (n % 2) * 4;
                i = k * p.n + packed;
                z = (k / p.group) * p.n + packed;
            } else {
                i = (k / 8 * p.n + n) * 8 + k % 8;
                z = g;
            }
        }
        float scale = __half2float(__ushort_as_half(p.affine.scales[g]));
        float zero = 8;
        if (p.affine.zero_bits == 4)
            zero = nibble((const Byte *)p.affine.zeros, z) + (p.affine.packing == BS_INT4_GPTQ_V1);
        if (p.affine.zero_bits == 16) zero = float(((const __half *)p.affine.zeros)[g]);
        return (nibble(p.w, i) - zero) * scale;
    }
    if constexpr (F == BS_DTYPE_Q8_0) {
        auto b = p.w + i / 32 * 34;
        return half_at(b) * float(int8_t(b[2 + i % 32]));
    }
    if constexpr (F == BS_DTYPE_Q4_0) {
        auto b = p.w + i / 32 * 18;
        int code = (b[2 + i % 16] >> (i & 16 ? 4 : 0)) & 15;
        return half_at(b) * (code - 8);
    }
    // GGML Q4_K packs eight 6-bit multipliers and eight 6-bit minima
    // into 12 bytes. Each payload byte straddles two 32-element groups.
    auto b = p.w + i / 256 * 144;
    auto s = b + 4;
    int g = i / 32 % 8;
    int mul = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
    int sub = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
    int code = (b[16 + g / 2 * 32 + i % 32] >> (4 * (g & 1))) & 15;
    return half_at(b) * (mul * code) - half_at(b + 2) * sub;
}

// One reduction per input token, shared by all output channels. Pad only
// the final dp4a word. Weights remain dense even on unaligned rows.
__global__ void dynamic_int8(Projection p) {
    int row = blockIdx.x, t = threadIdx.x;
    size_t base = size_t(row) * p.k;
    float peak = 0;
    for (int j = t; j < p.k; j += 256)
        peak = fmaxf(peak, fabsf(p.activation(base + j)));
    float scale = __fdiv_rn(block_reduce<true>(peak), 127.f);
    if (!t) p.scale[row] = scale;
    int words = (p.k + 3) / 4;
    for (int j = t; j < words; j += 256) {
        unsigned word = 0;
#pragma unroll
        for (int a = 0; a < 4; a++) {
            int i = j * 4 + a;
            if (i < p.k && scale > 0) {
                int v = __float2int_rn(__fdiv_rn(p.activation(base + i), scale));
                word |= unsigned(Byte(max(-127, min(127, v)))) << (8 * a);
            }
        }
        p.codes[size_t(row) * words + j] = word;
    }
}
__device__ inline int packed_weight(const Byte *w, int j, int k) {
    if (!((uintptr_t(w) | k) & 3)) return ((const int *)w)[j];
    unsigned word = 0;
#pragma unroll
    for (int a = 0; a < 4; a++)
        if (j * 4 + a < k) word |= unsigned(w[j * 4 + a]) << (8 * a);
    return int(word);
}

// Register tile across tokens. A warp dequantizes a stripe of W once,
// then reuses it across up to eight independent FP32 dot products.
template <int F, int Rows> __global__ void project(Projection p) {
    int tile = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int col = tile % p.n, first = tile / p.n * Rows;
    if (first >= p.m) return;
    size_t base = size_t(col) * p.k;
    float acc[Rows] = {};
    if constexpr (F == BS_DTYPE_INT8_W8A8) {
        int words = (p.k + 3) / 4;
        int dot[Rows] = {};
        for (int j = lane; j < words; j += 32) {
            int w = packed_weight(p.w + base, j, p.k);
#pragma unroll
            for (int r = 0; r < Rows; r++) {
                int row = min(first + r, p.m - 1);
                dot[r] = __dp4a(w, p.codes[size_t(row) * words + j], dot[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; r++)
            acc[r] = float(dot[r]);
    } else {
        for (int j = lane; j < p.k; j += 32) {
            float w = weight<F>(p, base + j);
#pragma unroll
            for (int r = 0; r < Rows; r++) {
                int row = min(first + r, p.m - 1);
                acc[r] = fmaf(w, p.activation(size_t(row) * p.k + j), acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; r++) {
        float v = warp_sum(acc[r]);
        if (!lane && first + r < p.m) {
            if constexpr (F == BS_DTYPE_INT8_W8A8) v *= p.scale[first + r];
            if constexpr (F == BS_DTYPE_INT8_W8A8 || F == BS_DTYPE_INT8_W8A16) v *= p.channel[col];
            p.store((first + r) * p.n + col, v);
        }
    }
}

template <int F, int Rows> void tile(Projection p, Stream s) {
    int warps = div_up(p.m, Rows) * p.n;
    project<F, Rows><<<div_up(warps, 4), 128, 0, s>>>(p);
}
template <int F> void launch(Projection p, Stream s) {
    if (p.m == 1)
        tile<F, 1>(p, s);
    else if (p.m <= 16)
        tile<F, 4>(p, s);
    else
        tile<F, 8>(p, s);
}
} // namespace

bs_status_t linear_int(const bs_tensor_t &w, const bs_tensor_t &x, const bs_tensor_t &y, Stream s) {
    Projection p{(const Byte *)w.data, x.data, y.data, int(x.shape[0]), int(w.shape[0]),
                 int(w.shape[1]), x.dtype, y.dtype, int(w.block_elements), (const float *)w.scales};
    REQUIRE(p.k <= INT_MAX - 256);
    Scratch scratch(s);
    switch (w.dtype) {
    case BS_DTYPE_INT8_W8A8:
        // At most 32768 dp4a instructions per lane before reduction.
        REQUIRE(p.channel && p.k <= 4194304);
        TRY(scratch.alloc(size_t(p.m) * (sizeof(float) + div_up(p.k, 4) * sizeof(int))));
        p.scale = (float *)scratch.p;
        p.codes = (int *)(p.scale + p.m);
        dynamic_int8<<<p.m, 256, 0, s>>>(p);
        launch<BS_DTYPE_INT8_W8A8>(p, s);
        break;
    case BS_DTYPE_INT8_W8A16:
        REQUIRE(p.channel);
        launch<BS_DTYPE_INT8_W8A16>(p, s);
        break;
    case BS_DTYPE_INT4_AWQ:
    case BS_DTYPE_INT4_GPTQ:
        REQUIRE(w.scales);
        p.affine = *(const bs_int4_scales_t *)w.scales;
        REQUIRE(p.affine.scales && (!p.affine.zero_bits ||
                (p.affine.zeros && (p.affine.zero_bits == 4 || p.affine.zero_bits == 16))));
        if (p.affine.packing != BS_INT4_ROW) {
            REQUIRE(p.affine.packing == BS_INT4_NATIVE ||
                    (p.affine.packing == BS_INT4_GPTQ_V1 && w.dtype == BS_DTYPE_INT4_GPTQ &&
                     p.affine.zero_bits == 4));
            REQUIRE(!(p.n % 8) && !(p.k % 8));
        }
        if (w.dtype == BS_DTYPE_INT4_GPTQ)
            launch<BS_DTYPE_INT4_GPTQ>(p, s);
        else
            launch<BS_DTYPE_INT4_AWQ>(p, s);
        break;
    case BS_DTYPE_Q8_0: launch<BS_DTYPE_Q8_0>(p, s); break;
    case BS_DTYPE_Q4_0: launch<BS_DTYPE_Q4_0>(p, s); break;
    case BS_DTYPE_Q4_K: launch<BS_DTYPE_Q4_K>(p, s); break;
    case BS_DTYPE_F16: launch<BS_DTYPE_F16>(p, s); break;
    case BS_DTYPE_F32: launch<BS_DTYPE_F32>(p, s); break;
    default: return BS_UNSUPPORTED;
    }
    return status(cudaGetLastError());
}
