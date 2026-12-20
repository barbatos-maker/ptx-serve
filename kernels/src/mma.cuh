#pragma once
#include "common.cuh"
__device__ inline Byte fp4_pair(float lo, float hi) {
    unsigned v;
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p,%2,%1; "
        "mov.b32 %0,{p,p,p,p}; }"
        : "=r"(v)
        : "f"(lo), "f"(hi));
    return Byte(v);
}
template <int F> __device__ inline void mma(float4 &d, uint4 a, uint2 b, unsigned sa, unsigned sb) {
#define FRAGS "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}"
#define ARGS                                                                                       \
    "+f"(d.x), "+f"(d.y), "+f"(d.z),                                                               \
        "+f"(d.w) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y)
    if constexpr (F == BS_DTYPE_NVFP4) {
        asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
            ".f32.e2m1.e2m1.f32.ue4m3 " FRAGS ", %10, {0,0}, %11, {0,0};"
            : ARGS, "r"(sa), "r"(sb));
    } else if constexpr (F == BS_DTYPE_MXFP4) {
        asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X"
            ".f32.e2m1.e2m1.f32.ue8m0 " FRAGS ", %10, {0,0}, %11, {0,0};"
            : ARGS, "r"(sa), "r"(sb));
    } else if constexpr (F == BS_DTYPE_F16) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 " FRAGS ";" : ARGS);
    } else if constexpr (F == BS_DTYPE_MXFP8 || F == BS_DTYPE_BF16) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 " FRAGS ";" : ARGS);
    } else {
        asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 " FRAGS ";" : ARGS);
    }
#undef ARGS
#undef FRAGS
}
