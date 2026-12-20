#include "muse_glimmer.cuh"
#include "engine.cuh"

namespace muse {
namespace {
__global__ void embedding(Step p, Matrix local, Matrix remote, int rank, BF *out) {
    int row = blockIdx.y, id = p.in->ids[row];
    // The anchor and the first mask own the two shared embedding reads.
    // During verification keep any row whose actual token is different.
    if (p.mode == 2 && row % Block > 1 && id == p.in->ids[row / Block * Block + 1])
        return;
    Matrix a = id / V == rank ? local : remote;
    int j = blockIdx.x * 256 + threadIdx.x;
    int i = (id % V) * (H / 2) + j;
    Byte code = a.w[i];
    float scale = from_e4(a.sf[i / 8]) * a.a;
    unsigned pair;
    asm("{ .reg .b8 x,y; mov.b16 {x,y},%1; cvt.rn.f16x2.e2m1x2 %0,x; }"
        : "=r"(pair)
        : "h"((unsigned short)code));
    __half2 h;
    memcpy(&h, &pair, 4);
    auto x = __floats2bfloat162_rn(__low2float(h) * scale, __high2float(h) * scale);
    ((__nv_bfloat162 *)out)[row * (H / 2) + j] = x;
    if (p.mode == 2 && row % Block == 1) {
        for (int i = row + 1; i < row + Block - 1; i++)
            if (p.in->ids[i] == id)
                ((__nv_bfloat162 *)out)[i * (H / 2) + j] = x;
    }
}

struct alignas(8) Quad {
    BF x[4];
};
// Mirror the vectorized mean(square) tree. For short batches the X dimension
// of the reduction grows to 512 threads. Each lane sums four independent
// partials before the inter-warp and descending butterfly reductions.
template <int Width> __device__ float inverse_rms(const Quad *a, float eps) {
    float sums[4]{};
#pragma unroll 4
    for (int j = threadIdx.x; j < H / 4; j += Width) {
        Quad v = a[j];
#pragma unroll
        for (int d = 0; d < 4; ++d)
            sums[d] += float(v.x[d]) * float(v.x[d]);
    }
    float sum = ((sums[0] + sums[1]) + sums[2]) + sums[3];
    if constexpr (Width > 32) {
        __shared__ float reduce[Width];
        reduce[threadIdx.x] = sum;
#pragma unroll
        for (int d = Width / 2; d >= 32; d /= 2) {
            __syncthreads();
            if (threadIdx.x < d) {
                sum += reduce[threadIdx.x + d];
                reduce[threadIdx.x] = sum;
            }
        }
    }
    sum = warp_sum(sum);
    if constexpr (Width > 32) {
        __shared__ float broadcast;
        if (!threadIdx.x)
            broadcast = sum;
        __syncthreads();
        sum = broadcast;
        __syncthreads();
    }
    return rsqrtf(__fadd_rn(__fmul_rn(sum, 1.f / H), eps));
}
__device__ void publish(unsigned *mine, unsigned *peer, unsigned epoch) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(peer), "r"(epoch) : "memory");
    unsigned long long start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        unsigned value;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(mine) : "memory");
        if (value == epoch)
            return;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now - start < 5000000000ULL);
    asm volatile("trap;");
}
struct Exchange {
    BF *local, *remote;
    Signals *own, *other;
    WeightPrefetch prefetch;
    BF *posted{};
    Byte *quant{}, *scale{};
    float inverse{};
    BF *tiles{};

    // Alternate inboxes. Receiving the next epoch guarantees completion
    // of all peer reads of the previous one, even on graph replays.
    __device__ BF *push(const BF *src, int n, int row) const {
        __shared__ unsigned ticket;
        if (!threadIdx.x)
            ticket = ++own[row].sequence;
        __syncthreads();
        unsigned epoch = ticket;
        int slot = (epoch & 1) * Rows * H + row * H;
        for (int i = threadIdx.x; i < n / 8; i += blockDim.x)
            ((uint4 *)(remote + slot))[i] = ((const uint4 *)src)[i];
        __syncthreads();
        if (!threadIdx.x) {
            if (epoch & 1)
                publish(&own[row].ready, &other[row].ready, epoch);
            else
                publish(&own[row].complete, &other[row].complete, epoch);
        }
        __syncthreads();
        return local + slot;
    }
};
// Prefill and speculative stripes use distinct inboxes from single-token decode.
__global__ void exchange_chunk(Exchange e, BF *src, int n, BF *dst = nullptr, int width = 0,
                               int rank = 0) {
    // At most sixteen CTAs rendezvous across ranks, below the 36 SMs
    // on either device. Keep independent ping-pong inboxes per stripe.
    int lane = blockIdx.x;
    if (lane >= 16) {
        if (dst) {
            prefetch_weights((const Byte *)e.prefetch.base, 16, 2048 * KiB);
        } else
            e.prefetch.run(16);
        return;
    }
    int first = lane * n / 16;
    int last = (lane + 1) * n / 16;
    src += first;
    n = last - first;
    e.local += lane * (Rows / 16 - 1) * H;
    e.remote += lane * (Rows / 16 - 1) * H;
    BF *b = e.push(src, n, lane);
    if (dst) {
        for (int j = threadIdx.x; j < n / 8; j += blockDim.x) {
            int off = first + 8 * j;
            int base = off + (off / width) * width;
            *(uint4 *)(dst + base + rank * width) = ((uint4 *)src)[j];
            *(uint4 *)(dst + base + (1 - rank) * width) = ((uint4 *)b)[j];
        }
        return;
    }
    for (int j = threadIdx.x; j < n / 2; j += blockDim.x) {
        auto a = (__nv_bfloat162 *)src;
        a[j] = __hadd2(a[j], ((__nv_bfloat162 *)b)[j]);
    }
}

template <int Width, bool First, bool Push>
__global__ void sandwich(BF *src, BF *res, BF *out, const BF *post, const BF *next, bool last,
                         Exchange e, int m) {
    int row = blockIdx.x;
    if (row >= m) {
        if (e.posted) {
            prefetch_weights((const Byte *)e.prefetch.base, m, (e.quant ? 2560 : 2048) * KiB);
        } else
            e.prefetch.run(m);
        return;
    }
    int offset = row * H;
    __shared__ Quad temp[H / 4];
    BF *other = nullptr;
    if constexpr (Push) {
        // One epoch per stripe. A posted tile uses a separate inbox
        // for each of the attention and MLP outputs.
        if (e.posted) {
            // The preceding kernel on this stream issued the peer stores.
            // Publish their completion before consuming the other rank's tile.
            if (m == Block && !threadIdx.x) {
                unsigned epoch = ++e.own[row].sequence;
                if (epoch & 1)
                    publish(&e.own[row].ready, &e.other[row].ready, epoch);
                else
                    publish(&e.own[row].complete, &e.other[row].complete, epoch);
            }
            __syncthreads();
            other = e.posted + row / 4 * 4 * H + row % 4 * 16;
        } else {
            other = e.push(src + offset, H, row);
        }
    }
    for (int i = threadIdx.x; i < H / 4; i += blockDim.x) {
        Quad z = ((const Quad *)(src + offset))[i];
        if constexpr (Push) {
            Quad r = ((const Quad *)other)[e.posted ? (i / 4) * 16 + i % 4 : i];
#pragma unroll
            for (int d = 0; d < 4; d++)
                z.x[d] = __hadd(z.x[d], r.x[d]);
        }
        temp[i] = z;
    }
    __syncthreads();
    // The QAT checkpoint uses a 32-lane RMS tree, independent of
    // row count. Cooperate on transport and elementwise operations.
    __shared__ float scale_rms;
    auto rms = [&](float eps) {
        if constexpr (Width > 32)
            return inverse_rms<Width>(temp, eps);
        // The QAT tree has four independent FMA chains per lane.
        // Distribute those chains over four warps without reassociation.
        __shared__ float sums[128];
        int lane = threadIdx.x % 32;
        if (threadIdx.x < 128) {
            float sum = 0.f;
#pragma unroll 8
            for (int i = lane; i < H / 4; i += 32) {
                float a = ((const BF *)temp)[4 * i + threadIdx.x / 32];
                sum += a * a;
            }
            sums[threadIdx.x] = sum;
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            float sum =
                warp_sum(((sums[lane] + sums[lane + 32]) + sums[lane + 64]) + sums[lane + 96]);
            if (!lane)
                scale_rms = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.f / H), eps));
        }
        __syncthreads();
        float inv = scale_rms;
        __syncthreads();
        return inv;
    };
    float inv = rms(First ? 1e-5f : 1e-8f);
    for (int i = threadIdx.x; i < H / 4; i += blockDim.x) {
        Quad z = temp[i], prev{}, weight{};
        if constexpr (!First) {
            prev = ((const Quad *)(res + offset))[i];
            weight = ((const Quad *)post)[i];
        }
#pragma unroll
        for (int d = 0; d < 4; d++) {
            float y = float(z.x[d]) * inv;
            if constexpr (!First) {
                float scale = 1.f + float(weight.x[d]);
                y = bf(y * scale) + float(prev.x[d]);
            }
            z.x[d] = __float2bfloat16_rn(y);
        }
        temp[i] = z;
        ((Quad *)(res + offset))[i] = z;
    }
    __syncthreads();
    inv = rms(1e-5f);
    for (int i = threadIdx.x; i < H / 4; i += blockDim.x) {
        Quad z = temp[i], weight = ((const Quad *)next)[i];
#pragma unroll
        for (int d = 0; d < 4; d++) {
            float scale = float(weight.x[d]) + (last ? 0.f : 1.f);
            z.x[d] = __float2bfloat16_rn((float(z.x[d]) * inv) * scale);
        }
        if constexpr (Width == 32) {
            if (e.quant) {
                float peak = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    peak = fmaxf(peak, fabsf(float(z.x[j])));
#pragma unroll
                for (int d = 1; d <= 2; d *= 2)
                    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d, 4));
                Byte scale = e4(e.inverse * (peak * (1.f / 6)));
                float mul = quant_multiplier(scale, e.inverse);
                unsigned v = fp4_pair(float(z.x[0]) * mul, float(z.x[1]) * mul) |
                             (unsigned(fp4_pair(float(z.x[2]) * mul, float(z.x[3]) * mul)) << 8);
                v |= __shfl_xor_sync(0xffffffff, v, 1) << 16;
                int col = i / 4;
                int tile = (row / 8 * (H / 64) + col / 4) * 8 + row % 8;
                if (!(i % 4))
                    e.scale[tile * 4 + col % 4] = scale;
                if (!(i % 2))
                    ((unsigned *)e.quant)[tile * 8 + (col % 2) * 4 + col % 4 / 2 + i % 4] = v;
                continue;
            }
            if (e.tiles) {
                // Two pairs per thread, each selecting an HMMA input word.
                int j = ((row / 8) * (H / 32) + i / 8) * 32 + (row % 8) * 4 + i % 2 * 2;
                auto out_words = ((unsigned *)e.tiles) + 4 * j + (i % 8) / 2;
                out_words[0] = ((unsigned *)&z)[0];
                out_words[4] = ((unsigned *)&z)[1];
                continue;
            }
        }
        ((Quad *)(out + offset))[i] = z;
    }
}

template <bool First>
void normalize(Rank &r, int m, const BF *post, const BF *next, bool last, Matrix future,
               bool to_mlp = false) {
    auto &w = r.w;
    Exchange e{w.inbox, r.peer->w.inbox, w.signal, r.peer->w.signal, {}};
    const bool fused = r.qat && m == Block;
    if (fused) {
        if (to_mlp) {
            e.quant = w.qx;
            e.scale = w.sx;
            e.inverse = 1.f / future.input;
        } else if (!last) {
            e.tiles = w.tiles;
        }
    }
    if (!First && fused)
        e.prefetch.base = (const BF *)future.w;
    else if (!First && m <= Batch)
        e.prefetch = WeightPrefetch::dense((const BF *)future.w, 128, H / 4);
    if (!First && m > Batch) {
        e.local += 2 * Rows * H;
        e.remote += 2 * Rows * H;
        e.own += Batch;
        e.other += Batch;
        if (fused || (r.qat && m > 128)) {
            e.posted = w.inbox + posted_offset(!to_mlp);
            if (!fused)
                exchange_chunk<<<1, 1, 0, r.s>>>(e, w.partial, 0);
        } else {
            Exchange chunk = e;
            if (r.qat)
                chunk.prefetch =
                    WeightPrefetch::dense((const BF *)future.w, std::min(4096, m * 32), H / 4);
            exchange_chunk<<<16 + chunk.prefetch.blocks(), 256, 0, r.s>>>(chunk, w.partial, m * H);
        }
    }
    int blocks = fused && !First ? Sms : m + e.prefetch.blocks();
#define NORM(W, P)                                                                                 \
    sandwich<W, First, P>                                                                          \
        <<<blocks, W == 32 ? 256 : W, 0, r.s>>>(w.partial, w.res, w.x, post, next, last, e, m)
    if (r.qat && (m <= Batch || fused || m > 128))
        NORM(32, !First);
    else if (m == 1)
        NORM(512, !First);
    else if (m < 4)
        NORM(256, !First);
    else if (m < 8)
        NORM(128, !First);
    else if (m == 8)
        NORM(64, !First);
    else if (m < 16)
        NORM(64, false);
    else
        NORM(32, false);
#undef NORM
}

__device__ bs_candidate_t warp_best(bs_candidate_t c) {
    float high = warp_max(c.score);
    return {high, __reduce_min_sync(0xffffffff, c.score == high ? c.id : INT_MAX)};
}
__device__ float capped(BF raw) {
    float scaled = bf(float(raw) * 0.19611613513818404f);
    return bf(20.f * bf(tanhf(bf(scaled / 20.f))));
}

template <bool Final>
__global__ void select(const MuseInput *in, const BF *raw, float *logits, bs_candidate_t *scratch,
                       MuseOutput *out, int rank, int *error) {
    int t = threadIdx.x, row = blockIdx.y;
    bs_candidate_t c{-CUDART_INF_F, INT_MAX};
    if constexpr (Final) {
        if (t < 128)
            c = scratch[row * 128 + t];
    } else {
        for (int j = blockIdx.x * 256 + t; j < V; j += 128 * 256) {
            float value = raw[row * V + j];
            if (!isfinite(value))
                atomicExch(error, BS_CUDA_ERROR);
            float l = capped(raw[row * V + j]);
            if (in->write_logits)
                logits[row * V + j] = l;
            if (l > c.score)
                c = {l, rank * V + j};
        }
    }
    __shared__ bs_candidate_t partial[8];
    c = warp_best(c);
    if (t % 32 == 0)
        partial[t / 32] = c;
    __syncthreads();
    if (t < 32) {
        c = warp_best(t < 8 ? partial[t] : bs_candidate_t{-CUDART_INF_F, INT_MAX});
        if (!t) {
            if constexpr (Final)
                out->best[row] = c;
            else
                scratch[row * 128 + blockIdx.x] = c;
        }
    }
}
// Optional logprob path. Only a rank's best 20 candidates and its
// contribution to the global softmax denominator cross the PCIe link.
struct Top {
    bs_candidate_t candidates[20];
    float sum;
};
template <bool Final>
__global__ void top20(const BF *logits, const bs_candidate_t *best, Top *scratch, int rank) {
    constexpr int Count = Final ? 10 : 4;
    const bs_candidate_t empty{-CUDART_INF_F, INT_MAX};
    bs_candidate_t v[Count];
    int lane = threadIdx.x;
    float sum = 0;
#pragma unroll
    for (int i = 0; i < Count; i++) {
        if constexpr (Final) {
            int j = lane + 256 * i;
            v[i] = scratch[j / 20].candidates[j % 20];
        } else {
            int j = blockIdx.x * 256 + lane + 128 * 256 * i;
            v[i] = j < V ? bs_candidate_t{capped(logits[j]), rank * V + j} : empty;
            sum += expf(v[i].score - best->score);
        }
    }
    if constexpr (Final)
        sum = lane < 128 ? scratch[lane].sum : 0.f;
    float total = block_reduce(sum);
    Top *out = scratch + (Final ? 128 : blockIdx.x);
    if (!lane)
        out->sum = total;
    __shared__ bs_candidate_t partial[8], winner;
#pragma unroll 1
    for (int k = 0; k < 20; k++) {
        bs_candidate_t local = empty;
#pragma unroll
        for (int i = 0; i < Count; i++)
            if (v[i].score > local.score || (v[i].score == local.score && v[i].id < local.id))
                local = v[i];
        local = warp_best(local);
        if (lane % 32 == 0)
            partial[lane / 32] = local;
        __syncthreads();
        if (lane < 32) {
            local = warp_best(lane < 8 ? partial[lane] : empty);
            if (!lane)
                out->candidates[k] = winner = local;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < Count; i++)
            if (v[i].id == winner.id)
                v[i] = empty;
        __syncthreads();
    }
}
} // namespace
bs_status_t rank_top20(Rank &r, int row, bs_candidate_t *out, float *sum) {
    CUDA(cudaSetDevice(r.id));
    Top *scratch = (Top *)r.w.workspace;
    top20<false><<<128, 256, 0, r.s>>>(r.w.act + row * V, r.w.out->best + row, scratch, r.id);
    top20<true><<<1, 256, 0, r.s>>>(r.w.act + row * V, r.w.out->best + row, scratch, r.id);
    Top result;
    CUDA(cudaMemcpyAsync(&result, scratch + 128, sizeof(result), cudaMemcpyDeviceToHost, r.s));
    CUDA(cudaStreamSynchronize(r.s));
    memcpy(out, result.candidates, sizeof(result.candidates));
    *sum = result.sum;
    return BS_OK;
}
void Rank::lookup(Step p) {
    embedding<<<dim3(H / 512, p.rows()), 256, 0, s>>>(p, embed, peer->embed, id, w.partial);
}
void Rank::join(BF *src, BF *dst, int m, int width, const Byte *future) {
    Exchange e{w.inbox + 2 * Rows * H,
               peer->w.inbox + 2 * Rows * H,
               w.signal + Batch,
               peer->w.signal + Batch,
               {}};
    e.prefetch.base = (const BF *)future;
    if (!m)
        exchange_chunk<<<1, 1, 0, s>>>(e, src, 0);
    else
        exchange_chunk<<<future ? Sms : 16, 256, 0, s>>>(e, src, m * width, dst, width, id);
}
bs_status_t Rank::forward(Step p, bool output) {
    int m = p.rows();
    verifying = p.mode >= 2;
    if (p.mode == 2)
        TRY(propose(p));
    lookup(p);
    normalize<true>(*this, m, nullptr, layers[0].pre_attn, false, {});
    for (int i = 0; i < Layers; i++) {
        auto &l = layers[i];
        TRY(project(l, m));
        TRY(attention(p, i));
        output_projection(l, m);
        normalize<false>(*this, m, l.post_attn, l.pre_ff, false, l.gu, true);
        mlp(l, m);
        bool final = i == Layers - 1;
        normalize<false>(*this, m, l.post_ff, final ? last : layers[i + 1].pre_attn, final,
                         final ? head : layers[i + 1].qkg);
        if ((p.mode == 1 || p.mode == 2) && i % 12 == 1)
            CUDA(cudaMemcpy2DAsync(a.features + (i / 12) * H, 5 * H * sizeof(BF), w.res,
                                   H * sizeof(BF), H * sizeof(BF), m, cudaMemcpyDeviceToDevice, s));
    }
    if (p.mode == 1 || p.mode == 2)
        TRY(context(p));
    if (output) {
        int rows = p.mode >= 2 ? m : p.batch;
        if (p.width > 1 && rows == 1)
            CUDA(cudaMemcpyAsync(w.x, w.x + (m - 1) * H, H * sizeof(BF), cudaMemcpyDeviceToDevice,
                                 s));
        lm_head(rows);
        select<false><<<dim3(128, rows), 256, 0, s>>>(w.in, w.act, w.logits, w.candidates, w.out,
                                                      id, w.error);
        select<true>
            <<<dim3(1, rows), 256, 0, s>>>(w.in, w.act, w.logits, w.candidates, w.out, id, w.error);
    }
    return status(cudaGetLastError());
}
} // namespace muse
