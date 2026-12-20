#pragma once
#include "ptx_kernels.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <limits.h>
#include <new>
#include <cstdio>
#include <cstdlib>

using BF = __nv_bfloat16;
using Byte = uint8_t;
using Stream = cudaStream_t;
struct Signals {
    alignas(128) unsigned ready;
    alignas(128) unsigned complete;
    alignas(128) unsigned sequence;
};
struct bs_runtime {
    int count, device[2];
    Signals *signal[2];
    cublasLtHandle_t lt[2];
    int rank(int d) const {
        for (int i = 0; i < count; ++i)
            if (device[i] == d) return i;
        return -1;
    }
};
inline bs_status_t status(cudaError_t e) {
    if (e == cudaSuccess) return BS_OK;
    if (getenv("BS_CUDA_DIAGNOSTICS"))
        fprintf(stderr, "CUDA %s: %s\n", cudaGetErrorName(e), cudaGetErrorString(e));
    if (e == cudaErrorMemoryAllocation) return BS_OUT_OF_MEMORY;
    if (e == cudaErrorInvalidValue || e == cudaErrorInvalidDevice) return BS_INVALID_ARGUMENT;
    if (e == cudaErrorNotSupported || e == cudaErrorPeerAccessUnsupported) return BS_UNSUPPORTED;
    return BS_CUDA_ERROR;
}
#define REQUIRE(c)                                                                                 \
    do {                                                                                           \
        if (!(c)) return BS_INVALID_ARGUMENT;                                                      \
    } while (0)
#define TRY(call)                                                                                  \
    do {                                                                                           \
        bs_status_t rc_ = (call);                                                                  \
        if (rc_) return rc_;                                                                       \
    } while (0)
#define CUDA(call) TRY(status(call))
inline bs_status_t select_stream(void *s, int expected = -1) {
    REQUIRE(s);
    int d;
    CUDA(cudaStreamGetDevice(Stream(s), &d));
    REQUIRE(expected < 0 || d == expected);
    return status(cudaSetDevice(d));
}
inline bool dims(int m, int n) { return m > 0 && n > 0 && m <= INT_MAX / n; }
inline int div_up(int n, int d) { return 1 + (n - 1) / d; }
inline bool tensor(const bs_tensor_t *t, unsigned rank, unsigned dtype) {
    if (bs_validate_tensor(t) || t->rank != rank || t->dtype != dtype) return false;
    uint64_t n = 1;
    for (unsigned i = 0; i < rank; ++i) {
        if (t->shape[i] > INT_MAX) return false;
        n *= t->shape[i];
    }
    uint64_t k = t->shape[rank - 1];
    if (dtype == BS_DTYPE_Q4_K) return !(k % 256) && n / 256 <= t->bytes / 144;
    if (dtype == BS_DTYPE_Q4_0 || dtype == BS_DTYPE_Q8_0)
        return !(k % 32) && n / 32 <= t->bytes / (dtype == BS_DTYPE_Q4_0 ? 18 : 34);
    if (dtype == BS_DTYPE_NVFP4 || dtype == BS_DTYPE_MXFP4 ||
        dtype == BS_DTYPE_INT4_AWQ || dtype == BS_DTYPE_INT4_GPTQ)
        return !(k % 2) && t->bytes >= n / 2;
    if (dtype == BS_DTYPE_F16) return n <= t->bytes / 2;
    return n <= t->bytes / (dtype == BS_DTYPE_BF16 ? 2 : dtype == BS_DTYPE_F32 ? 4 : 1);
}
// During model graph capture, temporaries use the fixed VMM arena.
// The standalone ABI retains stream-ordered allocation.
struct ScratchArena {
    Byte *base;
    size_t used, size;
};
inline thread_local ScratchArena *model_scratch = nullptr;
struct Scratch {
    Stream stream;
    void *p = nullptr;
    explicit Scratch(void *s) : stream(Stream(s)) {}
    Scratch(const Scratch &) = delete;
    size_t mark = 0;
    bs_status_t alloc(size_t bytes) {
        if (!model_scratch) return status(cudaMallocAsync(&p, bytes, stream));
        auto &a = *model_scratch;
        mark = a.used;
        if (bytes > a.size - mark) return BS_OUT_OF_MEMORY;
        p = a.base + mark;
        a.used += (bytes + 255) & ~size_t(255);
        return BS_OK;
    }
    ~Scratch() {
        if (p && model_scratch)
            model_scratch->used = mark;
        else if (p)
            cudaFreeAsync(p, stream);
    }
};
__device__ inline float bf(float x) { return float(__float2bfloat16_rn(x)); }
__device__ inline Byte e4(float x) { return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }
__device__ inline float from_e4(Byte x) {
    __nv_fp8_e4m3 v;
    v.__x = x;
    return float(v);
}
__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float warp_sum(float x) {
#pragma unroll
    for (int d = 16; d; d /= 2)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}
__device__ inline float warp_max(float x) {
#pragma unroll
    for (int d = 16; d; d /= 2)
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}
template <bool Max = false> __device__ inline float block_reduce(float x) {
    __shared__ float temp[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x = Max ? warp_max(x) : warp_sum(x);
    __syncthreads();
    if (!lane) temp[warp] = x;
    __syncthreads();
    x = lane < blockDim.x / 32 ? temp[lane] : (Max ? -CUDART_INF_F : 0.f);
    return Max ? warp_max(x) : warp_sum(x);
}

// Eight consecutive values per lane. SM120 reduces packed FP32 pairs
// first, then folds the odd component into the even component.
__device__ inline float sum8(const float *v) {
    return ((v[0] + v[2]) + (v[4] + v[6])) + ((v[1] + v[3]) + (v[5] + v[7]));
}
__device__ inline float approx_rsqrt(float x) {
    float y;
    asm("rsqrt.approx.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}

// RMSNorm reduces the two packed FP32 components independently over
// the head and its zero-padded tail, then sums the two components.
__device__ inline float sum16(const float *a, const float *b) {
    float even = ((a[0] + a[2]) + (a[4] + a[6])) + ((b[0] + b[2]) + (b[4] + b[6]));
    float odd = ((a[1] + a[3]) + (a[5] + a[7])) + ((b[1] + b[3]) + (b[5] + b[7]));
    return even + odd;
}
