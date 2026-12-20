#pragma once
#include <cfloat>
#include "common.cuh"

struct ExpertTile {
    int expert;
    int slots[8];
};

// indices selects a weight matrix per output slot. fan=8 broadcasts
// a token input across its expert slots, fan=1 consumes per-slot SiTU.
bs_status_t grouped_linear(const bs_tensor_t &w, const BF *x, BF *y, const int *indices, int first,
                           int slots, int fan, Stream s, const ExpertTile *tiles,
                           const float *gamma = nullptr);
void dense_decode(const BF *w, const BF *x, void *y, bool fp32, int m, int n, int k, Stream s);

__device__ inline BF situ_value(float g, float u, float gamma) {
    float a, b, s;
    asm("tanh.approx.f32 %0,%1;" : "=f"(a) : "f"(g * 0.25f));
    asm("tanh.approx.f32 %0,%1;" : "=f"(b) : "f"(__fdiv_rn(u, 25.f)));
    asm("{.reg .f32 t; ex2.approx.ftz.f32 t,%1; add.rn.f32 t,t,0f3F800000; rcp.approx.ftz.f32 "
        "%0,t;}"
        : "=f"(s)
        : "f"(g * -1.4426950408889634f));
    return __float2bfloat16_rn(4.f * a * s * (25.f * b) * gamma);
}

__device__ inline void route_row(const float *logits, const float *bias, int *ids, float *gamma) {
    // Each lane owns four logits. Remove winners in registers, then
    // evaluate the eight log-sigmoids in parallel in the winning order.
    __shared__ float b[8];
    int row = blockIdx.x, lane = threadIdx.x;
    logits += row * 128;
    float scores[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        int e = lane + 32 * k;
        scores[k] = fmaxf(-FLT_MAX, sigmoid(logits[e]) + bias[e]);
    }
    int selected = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        float best = fmaxf(fmaxf(scores[0], scores[1]), fmaxf(scores[2], scores[3]));
        float peak = warp_max(best);
        int local = 128;
#pragma unroll
        for (int k = 3; k >= 0; k--)
            if (scores[k] == peak) local = lane + 32 * k;
        int id = __reduce_min_sync(0xffffffff, local);
        if (lane == j) selected = id;
#pragma unroll
        for (int k = 0; k < 4; k++)
            if (lane + 32 * k == id) scores[k] = -CUDART_INF_F;
    }
    float a = -CUDART_INF_F;
    if (lane < 8) {
        ids[row * 8 + lane] = selected;
        float r = logits[selected];
        a = fminf(r, 0.f) - log1pf(expf(-fabsf(r)));
    }
    float peak = warp_max(a);
    if (lane < 8) b[lane] = expf(a - peak);
    __syncwarp();
    if (lane < 8) {
        float z = ((b[0] + b[2]) + (b[1] + b[3])) + ((b[4] + b[6]) + (b[5] + b[7]));
        gamma[row * 8 + lane] = 8.f * expf(a - (peak + logf(z)));
    }
}

// F32, weight-only and dynamic activation projections, including F16 tails.
bs_status_t linear_int(const bs_tensor_t &w, const bs_tensor_t &x, const bs_tensor_t &y, Stream s);
