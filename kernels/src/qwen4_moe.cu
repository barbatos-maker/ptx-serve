#include "qwen4.cuh"
#include "mma.cuh"
#include <type_traits>

namespace q4 {
namespace {
__global__ void route(const float *logits, int *ids, float *weights, const BF *x, const BF *gate,
                      BF *sg) {
    int t = blockIdx.x, lane = threadIdx.x;
    float g = 0;
    for (int j = lane; j < H; j += 32)
        g = fmaf(float(x[t * H + j]), float(gate[j]), g);
    g = warp_sum(g);
    if (!lane)
        sg[t] = __float2bfloat16_rn(g);
    float a[8];
#pragma unroll
    for (int j = 0; j < 8; j++)
        a[j] = bf(logits[t * 256 + j * 32 + lane]);
    float score = -CUDART_INF_F;
    int choice = 0;
#pragma unroll
    for (int r = 0; r < 8; r++) {
        float v = -CUDART_INF_F;
        int e = INT_MAX;
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (a[j] > v) {
                v = a[j];
                e = j * 32 + lane;
            }
        float best = warp_max(v);
        int id = __reduce_min_sync(0xffffffff, v == best ? e : INT_MAX);
        if (r == lane) {
            score = best;
            choice = id;
        }
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (j * 32 + lane == id)
                a[j] = -CUDART_INF_F;
    }
    float ex = __expf(score - warp_max(score)), z = warp_sum(ex);
    if (lane < 8) {
        ids[t * 8 + lane] = choice;
        weights[t * 8 + lane] = bf(ex / z);
    }
}
__device__ float reciprocal(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}
template <bool Act> __global__ void quant4(const BF *x, const float *alpha, Byte *q, Byte *sf) {
    int i = blockIdx.x * 128 + threadIdx.x;
    int j = Act ? i / 128 * 512 + i % 128 * 2 : 2 * i;
    float a = x[j], b = x[j + 1];
    if constexpr (Act) {
        a = bf((a * reciprocal(1.f + __expf(-a))) * float(x[j + 256]));
        b = bf((b * reciprocal(1.f + __expf(-b))) * float(x[j + 257]));
    }
    float peak = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int d = 1; d < 8; d *= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float global = alpha[512 + int(Act)];
    Byte code = e4(global * (peak * (1.f / 6)));
    float s = from_e4(code);
    if (i % 8 == 0)
        sf[i / 8] = code;
    float inv = s == 0 ? 0 : reciprocal(s * reciprocal(global));
    q[i] = fp4_pair(a * inv, b * inv);
}
// Each NVFP4 MMA consumes eight activation columns. Group routes to the
// same expert once and use the same column map for both projections. The
// scatter preserves the original top-8 order for the final weighted sum.
struct RouteTile {
    int expert, columns, slot[8];
};
struct RoutePlan {
    int count;
    RouteTile tiles[Rows * 8];
};
__global__ void group_routes(const int *ids, int routes, RoutePlan *plan) {
    __shared__ int count[256], start[256], total;
    int i = threadIdx.x;
    if (i < 256)
        count[i] = 0;
    if (!i)
        total = 0;
    __syncthreads();
    int expert = i < routes ? ids[i] : 0;
    int rank = i < routes ? atomicAdd(count + expert, 1) : 0;
    __syncthreads();
    if (i < 256 && count[i])
        start[i] = atomicAdd(&total, (count[i] + 7) / 8);
    __syncthreads();
    if (!i)
        plan->count = total;
    if (i < routes) {
        RouteTile &tile = plan->tiles[start[expert] + rank / 8];
        if (rank % 8 == 0) {
            tile.expert = expert;
            tile.columns = min(count[expert] - rank, 8);
        }
        tile.slot[rank % 8] = i;
    }
}
// Every rank owns half of every expert. A warp computes 16 output
// channels. Single-token decode skips the grouping pass.
template <bool Down, bool Grouped>
__global__ void routed(const uint4 *w, const unsigned *ws, const unsigned *x, const unsigned *xs,
                       const int *ids, const RoutePlan *plan, const float *alpha, BF *out) {
    constexpr int N = Down ? 2048 : 512, Tiles = Down ? 4 : 32;
    int tile = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int slot = blockIdx.y, e, columns = 1;
    if constexpr (Grouped) {
        if (slot >= plan->count)
            return;
        const auto &group = plan->tiles[slot];
        e = group.expert;
        columns = group.columns;
        slot = group.slot[min(lane / 4, columns - 1)];
    } else {
        e = ids[slot];
    }
    int t = Down ? slot : slot / 8;
    int start = (e * (N / 16) + tile) * Tiles;
    w += start * 32 + lane;
    ws += start * 16 + lane / 4 + lane % 2 * 8;
    x += t * Tiles * 8 + lane % 4;
    xs += t * Tiles;
    float4 acc{};
#pragma unroll 4
    for (int j = 0; j < Tiles; j++)
        mma<BS_DTYPE_NVFP4>(acc, __ldcs(w + 32 * j), make_uint2(x[j * 8], x[j * 8 + 4]),
                            __ldcs(ws + j * 16), xs[j]);
    float scale = alpha[(Down ? 256 : 0) + e];
#pragma unroll
    for (int i = 0; i < (Grouped ? 2 : 1); i++) {
        int col = lane % 4 * 2 + i;
        int target = Grouped ? __shfl_sync(0xffffffff, slot, col * 4) : slot;
        if (col < columns) {
            BF *dst = out + target * N + tile * 16 + lane / 4;
            dst[0] = __float2bfloat16_rn((i ? acc.y : acc.x) * scale);
            dst[8] = __float2bfloat16_rn((i ? acc.w : acc.z) * scale);
        }
    }
}
__global__ void shared_act(const BF *gu, BF *mid) {
    int i = blockIdx.x * 256 + threadIdx.x;
    gu += blockIdx.x * 512 + threadIdx.x;
    mid[i] = __float2bfloat16_rn(bf(silu(gu[0])) * float(gu[256]));
}
__global__ void finish_moe(const BF *routed, const BF *shared, const BF *gate, const float *pi,
                           BF *out) {
    int i = blockIdx.x * 256 + threadIdx.x, t = i / H;
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 8; j++)
        sum += bf(float(routed[(8 * t + j) * H + i % H]) * pi[8 * t + j]);
    out[i] = __float2bfloat16_rn(bf(sum) + bf(bf(logistic(gate[t])) * float(shared[i])));
}
} // namespace
void Rank::moe(Step p, const std::string &key) {
    int n = p.rows();
    auto alpha = (float *)at(key + "alpha").data;
    linear(at(key + "router"), w.x, (BF *)w.router, n, 256, H, true, p.prefill());
    route<<<n, 32, 0, s>>>(w.router, w.ids, w.pi, w.x, param(key + "sg"), w.small);
    // Sparse-index selection has finished for this layer. Reuse its scratch.
    static_assert(sizeof(RoutePlan) <= Rows * 512 * sizeof(int));
    auto plan = reinterpret_cast<RoutePlan *>(w.groups);
    auto run = [&](auto grouped) {
        constexpr bool Grouped = decltype(grouped)::value;
        int tiles = n * 8;
        if constexpr (Grouped) {
            group_routes<<<1, Rows * 8, 0, s>>>(w.ids, n * 8, plan);
            // After the first tile for each expert, each additional tile
            // needs eight more routes. This bound keeps graph grids static.
            if (tiles > 256)
                tiles = 256 + (tiles - 256) / 8;
        }
        quant4<false><<<n * 8, 128, 0, s>>>(w.x, alpha, w.qx, w.sf);
        routed<false, Grouped><<<dim3(8, tiles), 128, 0, s>>>(
            (uint4 *)at(key + "gu.weight").data, (unsigned *)at(key + "gu.weight_scale").data,
            (unsigned *)w.qx, (unsigned *)w.sf, w.ids, plan, alpha, w.gu);
        quant4<true><<<n * 8, 128, 0, s>>>(w.gu, alpha, w.qx, w.sf);
        routed<true, Grouped><<<dim3(32, tiles), 128, 0, s>>>(
            (uint4 *)at(key + "down.weight").data, (unsigned *)at(key + "down.weight_scale").data,
            (unsigned *)w.qx, (unsigned *)w.sf, w.ids, plan, alpha, w.down);
    };
    if (n >= 16)
        run(std::true_type{});
    else
        run(std::false_type{});
    linear(at(key + "shared"), w.x, w.proj, n, 512, H);
    shared_act<<<n, 256, 0, s>>>(w.proj, w.mid);
    linear(at(key + "sd"), w.mid, w.shared, n, H, 256);
    finish_moe<<<n * 8, 256, 0, s>>>(w.down, w.shared, w.small, w.pi, w.y);
}
} // namespace q4
