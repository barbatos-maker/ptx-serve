#pragma once
#include "mma.cuh"

namespace split_kv {
constexpr int Dim = 128;

struct Side {
    unsigned dtype, shift, stride, head_bytes;

    bool init(unsigned type, unsigned group) {
        if (type < BS_KV_BF16 || type > BS_KV_NVFP4 || (type == BS_KV_NVFP4 && group != 16) ||
            !group || group > Dim || (group & (group - 1)) || (type == BS_KV_INT4 && group < 2))
            return false;
        shift = __builtin_ctz(group);
        dtype = type;
        stride = type <= BS_KV_FP16       ? 2 * group
                 : type <= BS_KV_FP8_E5M2 ? group
                 : type == BS_KV_NVFP4    ? 9
                                          : 3 + (type == BS_KV_INT4 ? group / 2 : group);
        head_bytes = (Dim >> shift) * stride;
        return true;
    }

    // INT4/8 headers can start on odd addresses. Neither side has padding.
    __device__ float get(const Byte *p, unsigned c) const {
        if (dtype == BS_KV_FP8_E4M3)
            return from_e4(p[c]);
        if (dtype == BS_KV_FP8_E5M2) {
            __nv_fp8_e5m2 x;
            x.__x = p[c];
            return float(x);
        }
        if (dtype <= BS_KV_FP16) {
            unsigned word = unsigned(p[2 * c]) | unsigned(p[2 * c + 1]) << 8;
            return dtype == BS_KV_BF16 ? __uint_as_float(word << 16)
                                       : __half2float(__ushort_as_half(word));
        }
        p += (c >> shift) * stride;
        unsigned j = c & ((1u << shift) - 1);
        if (dtype == BS_KV_NVFP4) {
            unsigned nibble = (p[1 + j / 2] >> (4 * (j & 1))) & 15;
            unsigned value;
            asm("{ .reg .b8 x,y; mov.b16 {x,y},%1; cvt.rn.f16x2.e2m1x2 %0,x; }"
                : "=r"(value)
                : "h"((unsigned short)nibble));
            return __half2float(__ushort_as_half(value)) * from_e4(p[0]);
        }
        int code = dtype == BS_KV_INT8 ? p[j + 3] : (p[3 + j / 2] >> (4 * (j & 1))) & 15;
        return (code - int(p[2])) * __half2float(__ushort_as_half(p[0] | unsigned(p[1]) << 8));
    }
};

struct Layout {
    Side k, v;
    unsigned heads, page_shift;
    size_t token_bytes;

    bool init(bs_kv_config_t c, int total_heads) {
        if (total_heads <= 0 || !c.block_tokens || (c.block_tokens & (c.block_tokens - 1)) ||
            !k.init(c.k_dtype, c.k_group_size) || !v.init(c.v_dtype, c.v_group_size))
            return false;
        heads = total_heads;
        page_shift = __builtin_ctz(c.block_tokens);
        token_bytes = size_t(heads) * (k.head_bytes + v.head_bytes);
        return token_bytes <= (SIZE_MAX >> page_shift);
    }
    bool interleaved_fp8() const { return k.dtype == BS_KV_FP8_E4M3 && v.dtype == BS_KV_FP8_E4M3; }
    __host__ __device__ size_t offset(size_t token, unsigned head, bool value) const {
        size_t mask = (size_t(1) << page_shift) - 1;
        size_t page = (token & ~mask) * token_bytes;
        size_t start = value ? (size_t(heads) * k.head_bytes << page_shift) : 0;
        size_t index = (token & mask) * heads + head;
        return page + start + index * (value ? v.head_bytes : k.head_bytes);
    }
    __device__ size_t physical(const int *table, unsigned pos) const {
        return (size_t(table[pos >> page_shift]) << page_shift) + (pos & ((1u << page_shift) - 1));
    }
};

inline bool valid(const bs_runtime_t *rt, const bs_kv_cache_t *c, Layout &layout, size_t end) {
    return rt && c && c->data && c->table && rt->rank(c->device) >= 0 && c->first_head >= 0 &&
           c->kv_heads > 0 && c->kv_heads <= c->total_heads &&
           c->first_head <= c->total_heads - c->kv_heads &&
           layout.init(c->config, c->total_heads) &&
           end <= (size_t(c->pages) << layout.page_shift) &&
           c->pages <= c->bytes / (layout.token_bytes << layout.page_shift);
}

__device__ inline void put16(Byte *p, unsigned value) {
    p[0] = Byte(value);
    p[1] = Byte(value >> 8);
}

// A lane owns four consecutive channels. Groups smaller than four are
// independent within a lane. For larger groups exchange extrema by XOR.
template <int Count>
__device__ inline void integer_group(Side side, Byte *dst, const float *x, unsigned c, int *error) {
    unsigned group = 1u << side.shift;
    float lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < Count; i++) {
        lo = fminf(lo, x[i]);
        hi = fmaxf(hi, x[i]);
    }
    if constexpr (Count == 4) {
        for (unsigned d = 1; d < group / 4; d *= 2) {
            lo = fminf(lo, __shfl_xor_sync(0xffffffff, lo, d));
            hi = fmaxf(hi, __shfl_xor_sync(0xffffffff, hi, d));
        }
    }
    int limit = side.dtype == BS_KV_INT8 ? 255 : 15;
    auto scale16 = __float2half_rn(fmaxf(__fdiv_rn(hi - lo, float(limit)), 0x1p-24f));
    float scale = __half2float(scale16);
    if (!isfinite(scale)) {
        if (error)
            atomicExch(error, BS_INVALID_ARGUMENT);
        return;
    }
    int zero = min(limit, __float2int_rn(__fdiv_rn(-lo, scale)));
    Byte *p = dst + (c >> side.shift) * side.stride;
    unsigned j = c & (group - 1);
    if (!j) {
        put16(p, __half_as_ushort(scale16));
        p[2] = Byte(zero);
    }
    unsigned codes = 0;
#pragma unroll
    for (int i = 0; i < Count; i++) {
        int v = __float2int_rn(__fadd_rn(__fdiv_rn(x[i], scale), float(zero)));
        codes |= unsigned(max(0, min(limit, v))) << ((limit == 15 ? 4 : 8) * i);
    }
    p += 3 + (limit == 15 ? j / 2 : j);
    p[0] = Byte(codes);
    if constexpr (Count >= 2)
        if (Count == 4 || limit == 255)
            p[1] = Byte(codes >> 8);
    if constexpr (Count == 4)
        if (limit == 255)
            put16(p + 2, codes >> 16);
}

__device__ inline void encode(Side side, Byte *dst, const float *x, int *error = nullptr) {
    unsigned c = threadIdx.x % 32 * 4;
    if (side.dtype == BS_KV_NVFP4) {
        float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
        // fmaxf ignores a single NaN. Propagate any invalid lane before
        // the group maximum so all four lanes reject the same block.
        if (!isfinite(x[0]) || !isfinite(x[1]) || !isfinite(x[2]) || !isfinite(x[3]))
            m = CUDART_INF_F;
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
        if (!isfinite(m)) {
            if (error)
                atomicExch(error, BS_INVALID_ARGUMENT);
            return;
        }
        Byte scale = e4(m * (1.f / 6.f));
        float inv = scale ? __frcp_rn(from_e4(scale)) : 0.f;
        Byte *block = dst + (c / 16) * 9;
        if (!(c % 16))
            block[0] = scale;
        block[1 + c % 16 / 2] = scale ? fp4_pair(x[0] * inv, x[1] * inv) : 0;
        block[2 + c % 16 / 2] = scale ? fp4_pair(x[2] * inv, x[3] * inv) : 0;
        return;
    }
    if (side.dtype >= BS_KV_INT8) {
        if (side.shift >= 2)
            integer_group<4>(side, dst, x, c, error);
        else if (side.shift == 1) {
            integer_group<2>(side, dst, x, c, error);
            integer_group<2>(side, dst, x + 2, c + 2, error);
        } else {
#pragma unroll
            for (int i = 0; i < 4; i++)
                integer_group<1>(side, dst, x + i, c + i, error);
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float v = x[i];
        if (side.dtype == BS_KV_BF16) {
            v = fmaxf(-0x1.fep127f, fminf(0x1.fep127f, v));
            put16(dst + (c + i) * 2, __bfloat16_as_ushort(__float2bfloat16_rn(v)));
        } else if (side.dtype == BS_KV_FP16) {
            v = fmaxf(-65504.f, fminf(65504.f, v));
            put16(dst + (c + i) * 2, __half_as_ushort(__float2half_rn(v)));
        } else {
            dst[c + i] = __nv_cvt_float_to_fp8(
                v, __NV_SATFINITE, side.dtype == BS_KV_FP8_E4M3 ? __NV_E4M3 : __NV_E5M2);
        }
    }
}
} // namespace split_kv
