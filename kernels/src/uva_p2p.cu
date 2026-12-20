#include "engine.cuh"

// Peer enablement belongs to the primary context, shared with other runtimes.
// Never revoke a process-wide mapping on destruction of a single client.
bs_status_t bs_uva_enable_peer_access(bs_runtime_t *r, int src, int dst) {
    REQUIRE(r && src != dst && r->rank(src) >= 0 && r->rank(dst) >= 0);
    int uva, access;
    CUDA(cudaDeviceGetAttribute(&uva, cudaDevAttrUnifiedAddressing, src));
    CUDA(cudaDeviceCanAccessPeer(&access, src, dst));
    if (!uva || !access) return BS_UNSUPPORTED;
    CUDA(cudaSetDevice(src));
    auto rc = cudaDeviceEnablePeerAccess(dst, 0);
    if (rc == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
        return BS_OK;
    }
    return status(rc);
}

using Tick = unsigned long long;
__device__ inline Tick now_ns() {
    Tick t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ inline void rendezvous(unsigned *mine, unsigned *peer, unsigned epoch) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(peer), "r"(epoch) : "memory");
    Tick start = now_ns();
    do {
        unsigned value;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(mine) : "memory");
        if (value == epoch) return;
    } while (now_ns() - start < 5000000000ULL);
    // Surface a missing peer as a failed synchronization, never a partial sum.
    asm volatile("trap;");
}
__device__ inline unsigned add2(unsigned a, unsigned b) {
    unsigned sum;
    asm("add.rn.bf16x2 %0,%1,%2;" : "=r"(sum) : "r"(a), "r"(b));
    return sum;
}

// One CTA on each rank. Ready and complete alternate so neither signal
// can overtake an unread epoch (including uint32 wrap and graph replay).
// One-shot defers both in-place writes until both readers have finished.
// Two-shot assigns disjoint ranges and publishes each sum to both ranks.
template <bool TwoShot>
__global__ void all_reduce(BF *x, BF *peer, Signals *local, Signals *other, int n, int rank) {
    extern __shared__ uint4 tmp[];
    unsigned epoch = 0;
    if (!threadIdx.x) {
        epoch = ++local->sequence;
        rendezvous(&local->ready, &other->ready, epoch);
    }
    __syncthreads();
    int vectors = n / 8, begin = TwoShot && rank ? vectors / 2 : 0;
    int end = TwoShot && !rank ? vectors / 2 : vectors;
    auto a = reinterpret_cast<uint4 *>(x), b = reinterpret_cast<uint4 *>(peer);
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        uint4 p = b[i], q = a[i];
        uint4 sum = make_uint4(add2(p.x, q.x), add2(p.y, q.y), add2(p.z, q.z), add2(p.w, q.w));
        if constexpr (TwoShot)
            a[i] = b[i] = sum;
        else
            tmp[i] = sum;
    }
    int tail = vectors * 8 + threadIdx.x;
    BF last{};
    if (tail < n && (!TwoShot || rank)) {
        last = __hadd(x[tail], peer[tail]);
        if constexpr (TwoShot) x[tail] = peer[tail] = last;
    }
    __syncthreads();
    if (!threadIdx.x) rendezvous(&local->complete, &other->complete, epoch);
    if constexpr (!TwoShot) {
        __syncthreads();
        for (int i = threadIdx.x; i < vectors; i += blockDim.x)
            a[i] = tmp[i];
        if (tail < n) x[tail] = last;
    }
}

bs_status_t bs_all_reduce_sum(bs_runtime_t *r, bs_tensor_t *peers, uint32_t count,
                              void *const *streams) {
    REQUIRE(r && peers && streams && count == unsigned(r->count));
    int n = 1;
    cudaStreamCaptureStatus state[2];
    for (int i = 0; i < r->count; i++) {
        auto &p = peers[i];
        REQUIRE(tensor(&p, peers->rank, BS_DTYPE_BF16) && p.device == r->device[i] &&
                !(uintptr_t(p.data) % 16));
        for (unsigned j = 0; j < p.rank; j++) {
            REQUIRE(p.shape[j] == peers->shape[j]);
            if (!i) {
                REQUIRE(dims(n, p.shape[j]));
                n *= p.shape[j];
            }
        }
        TRY(select_stream(streams[i], p.device));
        CUDA(cudaStreamIsCapturing(Stream(streams[i]), &state[i]));
        REQUIRE(state[i] == state[0] && state[i] != cudaStreamCaptureStatusInvalidated);
    }
    if (count == 1) return BS_OK;
    for (int i = 0; i < 2; i++) {
        CUDA(cudaSetDevice(r->device[i]));
        Stream s = Stream(streams[i]);
        BF *a = (BF *)peers[i].data, *b = (BF *)peers[1 - i].data;
        if (n <= 12288)
            all_reduce<false>
                <<<1, 512, n / 8 * sizeof(uint4), s>>>(a, b, r->signal[i], r->signal[1 - i], n, i);
        else
            all_reduce<true><<<1, 512, 0, s>>>(a, b, r->signal[i], r->signal[1 - i], n, i);
        CUDA(cudaGetLastError());
    }
    return BS_OK;
}

// Model ranks have two inboxes. Write directly to the peer, publish the
// completed writes with a system-scope release and sum from local memory.
// To reuse slot i, both sides must have completed the handshake for i+1,
// by which time the peer has finished reading slot i. This also holds
// across replays with an odd number of reductions and uint32 wrap.
__global__ void push_reduce(uint4 *x, uint4 *inbox, uint4 *remote, Signals *local, Signals *peer,
                            int vectors) {
    __shared__ unsigned ticket;
    if (!threadIdx.x) ticket = ++local->sequence;
    __syncthreads();
    unsigned epoch = ticket;
    constexpr int stride = 64 * 2304 / 8;
    int offset = (epoch & 1) * stride;
    for (int i = threadIdx.x; i < vectors; i += blockDim.x)
        remote[offset + i] = x[i];
    __syncthreads();
    if (!threadIdx.x) {
        if (epoch & 1)
            rendezvous(&local->ready, &peer->ready, epoch);
        else
            rendezvous(&local->complete, &peer->complete, epoch);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < vectors; i += blockDim.x) {
        uint4 a = x[i], b = inbox[offset + i];
        x[i] = make_uint4(add2(a.x, b.x), add2(a.y, b.y), add2(a.z, b.z), add2(a.w, b.w));
    }
}
// A zero-length exchange publishes the completed DFlash candidate lists.
bs_status_t ink_reduce(bs_runtime *rt, int rank, BF *x, BF *inbox, BF *remote, int n, Stream s) {
    REQUIRE(n >= 0 && n <= 64 * 2304 && n % 8 == 0);
    push_reduce<<<1, 512, 0, s>>>((uint4 *)x, (uint4 *)inbox, (uint4 *)remote, rt->signal[rank],
                                  rt->signal[1 - rank], n / 8);
    return status(cudaGetLastError());
}

namespace ink {
namespace {
// A four-channel vector per lane covers one row with eighteen warps.
// Keep the local partial in registers across the system-scope handshake.
struct alignas(8) Quad {
    BF x[4];
};
template <bool Mlp, bool Slots>
__global__ void push_update(const Quad *src, const int *ids, int firstExpert, const uint2 *inbox,
                            uint2 *remote, Signals *local, Signals *peer, const InkInput *input,
                            BF *history, const BF *weights, float *r0, BF *partial, BF *aux,
                            int visit, bool first, WeightPrefetch pre) {
    if (blockIdx.x) {
        pre.run(1);
        return;
    }
    int lane = threadIdx.x, col = lane * 4;
    __shared__ unsigned ticket;
    if (!lane) ticket = ++local->sequence;
    Quad value;
    if constexpr (Slots) {
        // Preserve local expert order. Remote slots carry no defined value.
        float sum[4]{};
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (unsigned(ids[j] - firstExpert) < 64) {
                Quad a = src[j * (H / 4) + lane];
#pragma unroll
                for (int k = 0; k < 4; k++)
                    sum[k] += float(a.x[k]);
            }
        }
#pragma unroll
        for (int k = 0; k < 4; k++)
            value.x[k] = __float2bfloat16_rn(sum[k]);
    } else
        value = src[lane];
    uint2 mine;
    memcpy(&mine, &value, sizeof(mine));
    __syncthreads();
    unsigned epoch = ticket;
    int slot = (epoch & 1) * (MaxRows * H / 4) + lane;
    remote[slot] = mine;
    __syncthreads();
    if (!lane) {
        if (epoch & 1)
            rendezvous(&local->ready, &peer->ready, epoch);
        else
            rendezvous(&local->complete, &peer->complete, epoch);
    }

    // Start the three previous taps while warp zero waits for the other rank.
    int t = input->positions[0], seq = input->sequence[0];
    auto ring = history + ((seq * 48 + visit) * ConvRing) * Streams + (Mlp ? 3328 : 1024) + col;
    Quad taps[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
        taps[i] = ((const Quad *)weights)[col + i];
    float y[4]{};
#pragma unroll
    for (int j = 0; j < 3; j++) {
        int lag = 3 - j;
        Quad h{};
        if (t >= lag) h = *(const Quad *)(ring + ((t - lag) % ConvRing) * Streams);
#pragma unroll
        for (int i = 0; i < 4; i++)
            y[i] = fmaf(float(taps[i].x[j]), t >= lag ? float(h.x[i]) : 0.f, y[i]);
    }
    __syncthreads();
    uint2 other = inbox[slot];
    uint2 total = make_uint2(add2(mine.x, other.x), add2(mine.y, other.y));
    Quad raw;
    memcpy(&raw, &total, sizeof(raw));
    *(Quad *)(ring + (t % ConvRing) * Streams) = raw;
    float4 residual{};
    Quad old{}, next;
    if constexpr (Mlp)
        residual = ((const float4 *)r0)[lane];
    else if (!first)
        old = ((const Quad *)partial)[lane];
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float cur = raw.x[i];
        float a = fmaf(float(taps[i].x[3]), cur, y[i]);
        v[i] = bf((a + cur) * 0.44721359549995794f);
    }
    if constexpr (Mlp) {
        next.x[0] = __float2bfloat16_rn(residual.x + v[0]);
        next.x[1] = __float2bfloat16_rn(residual.y + v[1]);
        next.x[2] = __float2bfloat16_rn(residual.z + v[2]);
        next.x[3] = __float2bfloat16_rn(residual.w + v[3]);
        ((Quad *)partial)[lane] = next;
        if (aux) ((Quad *)aux)[lane] = next;
    } else {
        if (!first) {
#pragma unroll
            for (int i = 0; i < 4; i++)
                v[i] = float(old.x[i]) + v[i];
        }
        ((float4 *)r0)[lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
}
} // namespace
void Rank::finish_row(const BF *kernel, BF *partial, BF *aux, int visit, bool first, bool mlp,
                      bool slots, WeightPrefetch pre) {
#define FINISH(M, S)                                                                               \
    push_update<M, S><<<1 + pre.blocks(), H / 4, 0, s>>>(                                          \
        (const Quad *)(S ? w.wide : w.exchange), w.ids, 64 * rank, (const uint2 *)w.inbox,         \
        (uint2 *)other->w.inbox, rt->signal[rank], rt->signal[1 - rank], w.in, kv.conv, kernel,    \
        w.r0, partial, aux, visit, first, pre)
    if (!mlp)
        FINISH(false, false);
    else if (slots)
        FINISH(true, true);
    else
        FINISH(true, false);
#undef FINISH
}
} // namespace ink
