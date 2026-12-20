#include "muse_glimmer.cuh"
#include "selector_rng.cuh"

void shard_top16(int, const BF *, int, int, bs_candidate_t *, bs_candidate_t *, int *, Stream);

namespace muse {
namespace {
constexpr int KV = DraftKV, Ring = Window + Block;
constexpr int Proposals = Block - 1, Groups = H / 16;

__global__ void norm(const BF *x, BF *res, const BF *scale, BF *dst, bool first, bool final,
                     const Byte *future) {
    int t = blockIdx.x;
    if (t >= Block && future) {
        prefetch_weights(future, Block, DraftNormBytes);
        return;
    }
    if (final && t % Block == 0)
        return;
    int row = final ? t - t / Block - 1 : t;
    struct alignas(16) Vector {
        BF f[8];
    };
    __shared__ Vector scratch[H / 8];
    BF *data = (BF *)scratch;
#pragma unroll
    for (int i = threadIdx.x; i < H / 8; i += 256) {
        int j = t * (H / 8) + i;
        auto v = ((const Vector *)x)[j];
        if (!first) {
            auto r = ((Vector *)res)[j];
#pragma unroll
            for (int c = 0; c < 8; c++)
                v.f[c] = __hadd(r.f[c], v.f[c]);
        }
        if (res)
            ((Vector *)res)[j] = v;
        scratch[i] = v;
    }
    __syncthreads();
    // Match the four independent squared-magnitude accumulators of
    // the reference hidden-state RMS, including its BF16 add boundary.
    __shared__ float scale_rms, sums[128];
    int lane = threadIdx.x % 32;
    if (threadIdx.x < 128) {
        float part = 0.f;
#pragma unroll 8
        for (int i = lane * 4; i < H; i += 128) {
            float z = data[i + threadIdx.x / 32];
            part += z * z;
        }
        sums[threadIdx.x] = part;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float sum = warp_sum(sums[lane] + sums[lane + 32] + sums[lane + 64] + sums[lane + 96]);
        if (!lane)
            scale_rms = rsqrtf(__fadd_rn(sum * (1.f / H), 1.e-5f));
    }
    __syncthreads();
    float inv = scale_rms;
#pragma unroll
    for (int i = threadIdx.x; i < H / 8; i += 256) {
        auto v = scratch[i];
        auto sc = ((const Vector *)scale)[i];
#pragma unroll
        for (int c = 0; c < 8; c++)
            v.f[c] = __float2bfloat16_rn((float(v.f[c]) * inv) * float(sc.f[c]));
        ((Vector *)dst)[row * (H / 8) + i] = v;
    }
}

// Both filters use the current row's coefficients. Only Y is delayed,
// with an independent left zero boundary at the anchor of every block.
__global__ void conv(const BF *x, const BF *base, const BF *delta, BF *y, int side) {
    int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    delta += (4 * t + side * 2) * Groups + i / 16;
    base += side * 2 * H + i;
    float v = (float(base[0]) + float(delta[0])) * float(x[t * H + i]);
    if (t % Block)
        v = fmaf(float(base[H]) + float(delta[Groups]), float(x[(t - 1) * H + i]), v);
    y[t * H + i] = __float2bfloat16_rn(v);
}

// Context and temporary query K/V have different lifetimes. Never install
// query K/V as context, even for an accepted proposal.
__global__ void prepare(Step p, const BF *kv, const BF *q, const BF *kn, const BF *qn,
                        const float2 *trig, BF *dst, BF *query) {
    int t = blockIdx.y, h = blockIdx.x, j = threadIdx.x, pos = p.pos(t);
    bool key = h < 4;
    kv += t * (2 * KV + (q ? Q : 0));
    float x = key ? float(kv[h * D + j]) : float(q[t * (2 * KV + Q) + (h - 4) * D + j]);
    __shared__ float z[D];
    z[j] = x * x;
    __syncthreads();
    int c = (j % 32) * 4;
    float inv = rsqrtf(warp_sum(z[c] + z[c + 1] + z[c + 2] + z[c + 3]) / D + 1.e-5f);
    __syncthreads();
    z[j] = bf((x * inv) * float((key ? kn : qn)[j]));
    __syncthreads();
    auto cs = trig[pos * 64 + j % 64];
    BF v = __float2bfloat16_rn(bf(z[j] * cs.x) + bf((j < 64 ? -z[j + 64] : z[j - 64]) * cs.y));
    if (key) {
        auto out = dst + (query ? t : p.seq(t) * Ring + pos % Ring) * 2 * KV + h * D + j;
        out[0] = v;
        out[KV] = kv[KV + h * D + j];
    } else {
        int head = h - 4;
        query[((t / Block * 4 + head / 4) * 64 + (t % Block) * 4 + head % 4) * D + j] = v;
    }
}

// Reuse the projection scratch for contiguous [request, KV head, t, d]
// operands. Context stops at the anchor. All sixteen query keys remain
// visible to each other, independent of the target's triangular mask.
__global__ void gather_draft(Step p, const BF *context, const BF *tmp, BF *keys, BF *values,
                             int length) {
    int i = blockIdx.x * 128 + threadIdx.x, group = blockIdx.y, b = group / 4;
    int t = i / 16, j = (group % 4) * D + (i % 16) * 8;
    if (t >= length)
        return;
    int base = p.in->pos[b], pos = max(0, base - Window) + t;
    int q = t - (length - Block);
    bool valid = q >= 0 || pos < base;
    auto src = q >= 0 ? tmp + (b * Block + q) * 2 * KV + j
                      : context + (p.in->seq[b] * Ring + pos % Ring) * 2 * KV + j;
    int dst = group * (length * 16) + i;
    ((uint4 *)keys)[dst] = valid ? *(const uint4 *)src : uint4{};
    ((uint4 *)values)[dst] = valid ? *(const uint4 *)(src + KV) : uint4{};
}
__global__ void draft_prob(Step p, BF *scores, int length) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, tid = threadIdx.x % 32;
    int count = min(Window, p.in->pos[row / 256]);
    int first = max(0, count + (row % 64) / 4 - Window + 1);
    auto r = scores + row * length;
    float high = -CUDART_INF_F;
    for (int j = tid; j < length; j += 32) {
        float z = j >= length - Block || (j >= first && j < count)
                      ? bf(float(r[j]) * 0.08838834764831845f)
                      : -CUDART_INF_F;
        high = fmaxf(high, z);
        r[j] = __float2bfloat16_rn(z);
    }
    high = warp_max(high);
    float sum = 0.f;
    for (int j = tid; j < length; j += 32)
        sum += expf(float(r[j]) - high);
    sum = warp_sum(sum);
    for (int j = tid; j < length; j += 32)
        r[j] = __float2bfloat16_rn(expf(float(r[j]) - high) / sum);
}
__global__ void unpack_draft(const uint4 *src, uint4 *dst) {
    int j = threadIdx.x / 16, t = blockIdx.x;
    dst[t * 256 + threadIdx.x] =
        src[((t / Block * 4 + j / 4) * 64 + t % Block * 4 + j % 4) * 16 + threadIdx.x % 16];
}
__global__ void activate(const BF *gu, BF *x) {
    int i = blockIdx.x * 256 + threadIdx.x;
    gu += i / I * 2 * I + i % I;
    float g = gu[0];
    x[i] = __float2bfloat16_rn(bf(g / (1.f + expf(-g))) * float(gu[I]));
}
// Select from the merged global top-16 with the previously selected token
// as predecessor. Save the visited row, including the unscaled edge scores,
// so standard rejection sampling can reconstruct the actual conditional q.
__global__ void walk(Step p, const bs_candidate_t *left, const bs_candidate_t *right, const BF *z,
                     const BF *pred, const BF *succ, MuseOutput *out) {
    int b = blockIdx.x, lane = threadIdx.x % 32, col = threadIdx.x / 32;
    __shared__ bs_candidate_t top[Proposals * 16];
    __shared__ bs_candidate_t shard[2][Proposals * 16];
    if (threadIdx.x < Proposals * 16) {
        int idx = b * Proposals * 16 + threadIdx.x;
        shard[0][threadIdx.x] = left[idx];
        shard[1][threadIdx.x] = right[idx];
    }
    __syncthreads();
    if (threadIdx.x < Proposals) {
        int row = threadIdx.x * 16, l = 0, r = 0;
        for (int i = 0; i < 16; i++) {
            auto a = shard[0][row + l], c = shard[1][row + r];
            bool first = a.score >= c.score;
            top[threadIdx.x * 16 + i] = first ? a : c;
            l += first;
            r += !first;
        }
    }
    __shared__ float scores[16];
    __syncthreads();
    int prev = p.in->ids[b * Block];
    for (int i = 0; i < Proposals; i++) {
        auto c = top[i * 16 + col];
        int row = b * Proposals + i;
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 256; j += 32) {
            int k = j + lane;
            dot += bf(float(pred[prev * 256 + k]) * float(z[row * 256 + k])) *
                   float(succ[c.id * 256 + k]);
        }
        float score = c.score + warp_sum(dot);
        if (!lane) {
            out->conditional[row * 16 + col] = {score, c.id};
            if (p.in->temperature > 0)
                score = score / p.in->temperature +
                        selector_rng::gumbel((p.in->seed + p.in->seq[b]) ^ (uint64_t(i) << 32),
                                             p.in->pos[b] + i + (1u << 30), c.id);
            scores[col] = score;
        }
        __syncthreads();
        float v = lane < 16 ? scores[lane] : -CUDART_INF_F;
        float high = warp_max(v);
        int pick = __reduce_min_sync(0xffffffff, v == high ? lane : INT_MAX);
        prev = top[i * 16 + pick].id;
        if (!threadIdx.x) {
            p.in->ids[b * Block + 1 + i] = prev;
            out->proposals[row] = prev;
        }
        __syncthreads();
    }
}
} // namespace

bs_status_t Rank::context(Step p) {
    int m = p.rows();
    // Preserve final target hidden rows for lm_head. Reproject the target
    // taps into a private suffix. Only positions below the next base count.
    w4a16(a.fc, a.features, w.partial, m, H / 2, 5 * H, s);
    join(w.partial, w.qkg_aux, m, H / 2);
    norm<<<m, 256, 0, s>>>(w.qkg_aux, nullptr, a.hidden, w.res, true, false, nullptr);
    for (int i = 0; i < 5; i++) {
        auto &l = a.layers[i];
        w4a16(l.kv(), w.res, w.qkg, m, 2 * KV, H, s);
        prepare<<<dim3(4, m), D, 0, s>>>(p, w.qkg, nullptr, l.kn, nullptr, w.trig,
                                         a.cache + i * batch_size * Ring * 2 * KV, nullptr);
    }
    return status(cudaGetLastError());
}

bs_status_t Rank::propose(Step p) {
    int m = p.rows();
    lookup(p);
    for (int i = 0; i < 5; i++) {
        auto &l = a.layers[i];
        for (int j = 0; j < 2; j++) {
            norm<<<m == Block ? Sms : m, 256, 0, s>>>(
                i || j ? w.x : w.partial, w.res, l.pre[j], w.qkg_aux, !i && !j, false,
                m == Block ? (const Byte *)l.projection[j] : nullptr);
            TRY(bf_gemm(rt->lt[id], s, w.workspace, l.projection[j], w.qkg_aux, w.partial, H / 8, m,
                        H, true, 1));
            join(w.partial, a.delta, m * 4, H / 32, m == Block ? (j ? l.gu.w : l.qkv.w) : nullptr);
            conv<<<dim3(H / 256, m), 256, 0, s>>>(w.qkg_aux, l.base[j], a.delta, w.x, 0);
            if (!j) {
                w4a16(l.qkv, w.x, w.qkg, m, Q + 2 * KV, H, s);
                prepare<<<dim3(20, m), D, 0, s>>>(p, w.qkg + Q, w.qkg, l.kn, l.qn, w.trig, a.tmp,
                                                  w.x);
                // The reference appends the query after a multiple of 32
                // context slots. Keep the same lanes in the FP32 softmax.
                int len = std::min(Ring, div_up(p.pitch, 32) * 32 + Block);
                gather_draft<<<dim3(div_up(len, 8), 4 * p.batch), 128, 0, s>>>(
                    p, a.cache + i * batch_size * Ring * 2 * KV, a.tmp, w.tiles, w.act, len);
                draft_gqa(false, p.batch, len);
                draft_prob<<<m * 4, 128, 0, s>>>(p, w.prob, len);
                draft_gqa(true, p.batch, len);
                unpack_draft<<<m, 256, 0, s>>>((uint4 *)w.queries, (uint4 *)w.partial);
                join(w.partial, w.qkg_aux, m, Q, m == Block ? l.o.w : nullptr);
                w4a16(l.o, w.qkg_aux, w.partial, m, H / 2, 2 * Q, s);
            } else {
                w4a16(l.gu, w.x, w.act, m, 2 * I, H, s);
                activate<<<m * I / 256, 256, 0, s>>>(w.act, w.qkg_aux);
                join(w.qkg_aux, w.act, m, I, m == Block ? l.down.w : nullptr);
                w4a16(l.down, w.act, w.partial, m, H / 2, 2 * I, s);
            }
            // Keep full K on each output channel. A TP sum changes the
            // Marlin rounding tree and the draft's acceptance distribution.
            const Byte *future = nullptr;
            if (m == Block) {
                const Byte *weights = head.w;
                if (!j)
                    weights = (const Byte *)l.projection[1];
                else if (i + 1 < 5)
                    weights = (const Byte *)a.layers[i + 1].projection[0];
                // The following norm fills the beginning of the same matrix.
                future = weights + DraftNormBytes;
            }
            join(w.partial, w.qkg_aux, m, H / 2, future);
            conv<<<dim3(H / 256, m), 256, 0, s>>>(w.qkg_aux, l.base[j], a.delta, w.x, 1);
        }
    }
    norm<<<m == Block ? Sms : m, 256, 0, s>>>(w.x, w.res, a.last, w.qkg_aux, false, true,
                                              m == Block ? head.w : nullptr);
    int rows = p.batch * Proposals;
    w4a16(head, w.qkg_aux, w.act, rows, V, H, s);
    shard_top16(rows, w.act, V, id * V, a.top, (bs_candidate_t *)w.workspace, w.error, s);
    TRY(bf_gemm(rt->lt[id], s, w.workspace, a.projection, w.qkg_aux, w.act, 256, rows, H, true, 1));
    join(w.partial, nullptr, 0, 0);
    walk<<<p.batch, 512, 0, s>>>(p, id ? peer->a.top : a.top, id ? a.top : peer->a.top, w.act,
                                 a.pred, a.succ, w.out);
    return status(cudaGetLastError());
}
} // namespace muse
