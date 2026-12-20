#include "muse_glimmer.cuh"

namespace muse {
namespace {
// A warp owns sixteen output rows and two successive K16 fragments.
// Each word carries the four BF16x2 weight registers of one HMMA.
template <bool Scale> __global__ void reorder(const Byte *src, unsigned *dst, int k, int words) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= words)
        return;
    if constexpr (Scale) {
        int row = i / (k / 4); // 16 rows x K/16 bytes per tile
        int j = i % 8, col = i / 8 % (k / 32);
        auto p = src + (16 * row + j) * (k / 16) + col * 2;
        dst[i] = p[0] | (unsigned(p[1]) << 8) | (unsigned(p[k / 2]) << 16) |
                 (unsigned(p[k / 2 + 1]) << 24);
    } else {
        int lane = i / 2 % 32, tile = i / 64;
        int row = tile / (k / 32) * 16 + lane / 4;
        auto p = src + row * (k / 2) + (tile % (k / 32)) * 16 + (i % 2) * 8 + lane % 4;
        unsigned v = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned x = p[(j % 2) * (4 * k) + (j / 2) * 4];
            v |= ((x & 15) | ((x >> 4) << 16)) << (4 * j);
        }
        dst[i] = v;
    }
}

// Move the sign and magnitude into BF16 fields. The exponent offset of
// the E2M1 conversion (-126) is compensated by +8 on the scale and
// +118 in the final FP32 multiplier. No rounding of g into the weights.
template <int J> __device__ unsigned unpack(unsigned v, unsigned scale) {
    unsigned x = (v << (12 - 4 * J)) & 0x80008000u;
    x |= ((v >> (4 * J)) << 6) & 0x01c001c0u;
    unsigned result;
    asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(result) : "r"(x), "r"(scale));
    return result;
}
// Transpose an 8x32 BF16 tile once for all output warps. The two
// successive HMMA operands then fit in one coalesced LDG.128.
__global__ void fragments(const unsigned *x, uint4 *dst, int m, int k) {
    int lane = threadIdx.x % 32;
    int j = blockIdx.x * 8 + threadIdx.x / 32;
    if (j >= k / 32)
        return;
    auto src = x + min(m - 1, int(blockIdx.y) * 8 + lane / 4) * k / 2 + j * 16 + lane % 4;
    dst[(blockIdx.y * (k / 32) + j) * 32 + lane] = {src[0], src[4], src[8], src[12]};
}
template <int Groups, int Warps, int N>
__global__ void linear(const uint2 *__restrict__ w, const unsigned *__restrict__ sf,
                       const unsigned *__restrict__ x, BF *y, int m, int n, int k, int tile_width,
                       int full, int stripe, float alpha, bool verify, int rank, int columns,
                       BF *remote) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int tile_x = m > 128 ? blockIdx.y : blockIdx.x;
    int tile_y = m > 128 ? blockIdx.x : blockIdx.y;
    int col = tile_x * N * 16, base = tile_y * Groups / N * 8;
    int kt = k / 32;
    w += tile_x * N * kt * 32 + lane;
    sf += tile_x * N * kt * 8 + lane / 4;
    // For a short final wave Marlin partitions the K tiles across all
    // 36 SMs. Keep the same FP32 accumulation order in decode and verify.
    // The target reference partitions its matrices before packing.
    // The assistant packs the whole QKV, gate/up and output matrices.
    // Preserve their logical column numbers in the final wave.
    int logical = col;
    if (n == H / 2)
        logical += rank * n;
    if (n == Q + 2 * DraftKV)
        logical += col < Q ? rank * Q : Q + rank * DraftKV + (col >= Q + DraftKV ? DraftKV : 0);
    if (n == 2 * DraftKV)
        logical += 2 * Q + rank * DraftKV + (col >= DraftKV ? DraftKV : 0);
    if (n == 2 * I)
        logical += rank * I + (col >= I ? I : 0);
    int tile = logical / tile_width + (verify ? 0 : base / 64 % 2) * columns - full;
    if (base >= 128 && m > 128 && m <= 192) {
        int tiles = columns;
        tile = logical / tile_width - tiles / 36 * 36;
        stripe = (tiles % 36 * (kt / Warps) + 35) / 36;
    }
    constexpr int G = Groups / N;
    float4 sum[Groups]{};
    for (int end = kt; end > 0;) {
        int start = 0;
        if (tile >= 0 && stripe > 0) {
            int off = tile * (kt / Warps);
            start = max(0, ((off + end / Warps - 1) / stripe * stripe - off) * Warps);
        }
        float4 z[Groups]{};
#pragma unroll 2
        for (int j = start + warp; j < end; j += Warps) {
            uint4 frag[G];
#pragma unroll
            for (int u = 0; u < G; u++) {
                if constexpr (Groups == 1) {
                    auto src = x + min(m - 1, lane / 4) * k / 2 + j * 16 + lane % 4;
                    frag[u] = {src[0], src[4], src[8], src[12]};
                } else
                    frag[u] = ((const uint4 *)x)[((base / 8 + u) * kt + j) * 32 + lane];
            }
#pragma unroll
            for (int block = 0; block < N; block++) {
                uint2 v;
                unsigned scales;
                int pos = j + block * kt;
                // Single-pass verification reuses the activation tile.
                // Let weights leave L1 first. Prefill reuses both operands.
                if constexpr (Groups == 2 || N == 4) {
                    v = __ldlu(w + pos * 32);
                    scales = __ldlu(sf + pos * 8);
                } else {
                    v = w[pos * 32];
                    scales = sf[pos * 8];
                }
#pragma unroll
                for (int t = 0; t < 2; t++) {
                    unsigned bits = t ? v.y : v.x;
                    unsigned s = (((scales >> (t * 8)) & 0x007f007fu) << 4) | 0x40004000u;
                    unsigned s0 = __byte_perm(s, s, 0x1010), s1 = __byte_perm(s, s, 0x3232);
                    uint4 a = {unpack<0>(bits, s0), unpack<1>(bits, s1), unpack<2>(bits, s0),
                               unpack<3>(bits, s1)};
#pragma unroll
                    for (int u = 0; u < G; u++) {
                        auto b = frag[u];
                        mma<BS_DTYPE_BF16>(z[block * G + u], a, {t ? b.z : b.x, t ? b.w : b.y}, 0,
                                           0);
                    }
                }
            }
        }
        __shared__ float4 temp[Warps - 1][Groups][32];
#pragma unroll
        for (int u = 0; u < Groups; u++)
            if (warp)
                temp[warp - 1][u][lane] = z[u];
        __syncthreads();
        if (!warp) {
#pragma unroll
            for (int u = 0; u < Groups; u++) {
                float4 a = temp[Warps - 2][u][lane];
#pragma unroll
                for (int i = Warps - 3; i >= -1; --i) {
                    float4 b = i < 0 ? z[u] : temp[i][u][lane];
                    a.x += b.x;
                    a.y += b.y;
                    a.z += b.z;
                    a.w += b.w;
                }
                sum[u].x += a.x;
                sum[u].y += a.y;
                sum[u].z += a.z;
                sum[u].w += a.w;
            }
        }
        __syncthreads();
        end = start;
    }
    if (warp)
        return;
    if constexpr (Groups == 2 || (Groups == 8 && Warps == 2)) {
        if (remote) {
#pragma unroll
            for (int i = 0; i < Groups; i += 2) {
                post_tile(remote + (base + i % G * 8) * H, col + (i / G) * 16, sum[i], sum[i + 1],
                          alpha);
                __syncwarp();
            }
        }
    }
#pragma unroll
    for (int u = 0; u < Groups; u++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = base + 8 * (u % G) + lane % 4 * 2 + i % 2,
                c = col + 16 * (u / G) + lane / 4 + i / 2 * 8;
            float4 a = sum[u];
            float f = i == 0 ? a.x : i == 1 ? a.y : i == 2 ? a.z : a.w;
            if (r < m)
                y[r * n + c] = __float2bfloat16_rn(f * alpha);
        }
    }
}
} // namespace

bs_status_t pack_a16(Matrix w, int n, int k, void *scratch, Stream s) {
    for (int j = 0; j < 2; ++j) {
        int bytes = j ? k / 16 : k / 2;
        Byte *p = j ? w.sf : w.w;
        int step = (4 << 20) / bytes / 16 * 16;
        for (int row = 0; row < n; row += step) {
            int size = std::min(step, n - row) * bytes;
            auto src = p + row * bytes;
            if (j)
                reorder<true>
                    <<<div_up(size / 4, 256), 256, 0, s>>>(src, (unsigned *)scratch, k, size / 4);
            else
                reorder<false>
                    <<<div_up(size / 4, 256), 256, 0, s>>>(src, (unsigned *)scratch, k, size / 4);
            CUDA(cudaMemcpyAsync(src, scratch, size, cudaMemcpyDeviceToDevice, s));
        }
    }
    return status(cudaGetLastError());
}

void Rank::w4a16(Matrix p, const BF *x, BF *y, int m, int n, int k, Stream s, BF *remote) {
    if (m > 8 && x != w.tiles) {
        int groups = m <= 16 ? 2 : 4;
        fragments<<<dim3(div_up(k, 256), div_up(m, 8 * groups) * groups), 256, 0, s>>>(
            (const unsigned *)x, (uint4 *)w.tiles, m, k);
        x = w.tiles;
    }
    int tw = n == V ? 64 : m <= 16 || verifying ? 128 : 256;
    int global = n == Q + 2 * DraftKV || n == 2 * DraftKV ? 2 * Q + 4 * DraftKV
                 : n == H / 2                             ? H
                 : n == 2 * I                             ? 4 * I
                                                          : n;
    int columns = div_up(global, tw);
    int tiles = columns * (m > 64 && !verifying ? 2 : 1);
    // On CT211 the 6144-channel draft QKV has 48 tiles for one
    // verification block or a pair of 64-row prefill slabs. Marlin
    // distributes all 48 across the 36 SMs in one split-K wave.
    int full = tiles == 48 ? 0 : tiles / 36 * 36;
    auto run = [&](auto groups, auto warps, auto cols) {
        constexpr int G = decltype(groups)::value, W = decltype(warps)::value;
        int stripe = ((tiles - full) * (k / (32 * W)) + 35) / 36;
        constexpr int N = decltype(cols)::value;
        dim3 grid(n / (16 * N), div_up(m, 8 * G / N));
        if (m > 128)
            std::swap(grid.x, grid.y);
        // Limit concurrent output CTAs during verification. Spreading
        // their peer stores over multiple waves avoids a final PCIe burst.
        int reserve = m == Block && n == H ? 8 * KiB : 0;
        linear<G, W, N><<<grid, 32 * W, reserve, s>>>(
            (const uint2 *)p.w, (const unsigned *)p.sf, (const unsigned *)x, y, m, n, k, tw, full,
            stripe, p.a * 0x1p118f, verifying, id, columns, remote);
    };
    using One = std::integral_constant<int, 1>;
    using Two = std::integral_constant<int, 2>;
    using Four = std::integral_constant<int, 4>;
    if (m <= 8)
        run(One{}, Four{}, One{});
    else if (m == Block && n == QatProj)
        run(std::integral_constant<int, 8>{}, Four{}, Four{});
    else if (m <= 16)
        run(Two{}, Four{}, One{});
    // After request compaction, 3- and 6-slot batches have 48 or
    // 96 verify rows and 45 or 90 masked draft rows. Avoid executing
    // a final half-empty 32-row tile on the shared vocabulary head.
    else if (verifying && n == V && ((m >= 45 && m <= 48) || (m >= 90 && m <= 96)))
        run(std::integral_constant<int, 12>{}, Four{}, Two{});
    else if (verifying && m == 48)
        run(std::integral_constant<int, 6>{}, Four{}, Two{});
    else if (n == V || verifying)
        run(std::integral_constant<int, 8>{}, Four{}, Two{});
    else
        run(std::integral_constant<int, 8>{}, Two{}, Two{});
}
} // namespace muse
