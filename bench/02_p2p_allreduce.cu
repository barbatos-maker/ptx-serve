#include "common.cuh"
#include <cuda_bf16.h>
#include <cstring>
#include <random>

constexpr int warm = 128, reps = 1024, total = warm + reps;
using Tick = unsigned long long;
using BF = __nv_bfloat16;
struct Signals {
    alignas(128) unsigned ready;
    alignas(128) unsigned complete;
    alignas(128) unsigned sequence, failed;
};

__device__ __forceinline__ Tick now_ns() {
    Tick t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ bool rendezvous(unsigned* mine, unsigned* peer, unsigned epoch) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(peer), "r"(epoch) : "memory");
    Tick start = now_ns();
    do {
        unsigned v;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(mine) : "memory");
        if (v == epoch) return true;
    } while (now_ns() - start < 1000000000ULL);
    return false;
}
__device__ __forceinline__ uint4 read8(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void write8(uint4* p, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" ::
                 "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ unsigned add2(unsigned a, unsigned b) {
    unsigned s;
    asm("add.rn.bf16x2 %0,%1,%2;" : "=r"(s) : "r"(a), "r"(b));
    return s;
}

// One resident CTA per device. The same stream orders every use of the local sequence.
// A rank cannot reach the next ready (complete) until both ranks sent this complete (ready).
template<bool TwoShot>
__global__ void reduce(const uint4* x, const uint4* px, uint4* y, uint4* py,
                       Signals* local, Signals* other, int nvec, int rank, Tick* stamp) {
    __shared__ unsigned epoch;
    if (threadIdx.x == 0) {
        epoch = local->failed ? 0 : ++local->sequence;
        if (epoch && !rendezvous(&local->ready, &other->ready, epoch)) {
            local->failed = 1;
            epoch = 0;
        }
    }
    __syncthreads();
    if (!epoch) return;
    int len = TwoShot ? nvec / 2 : nvec;
    int base = TwoShot ? rank * len : 0;
    for (int i = threadIdx.x; i < len; i += blockDim.x) {
        int j = base + i;
        uint4 a = read8(px + j), b = read8(x + j);
        uint4 c = make_uint4(add2(a.x,b.x), add2(a.y,b.y), add2(a.z,b.z), add2(a.w,b.w));
        write8(y + j, c);
        if (TwoShot) write8(py + j, c);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (!rendezvous(&local->complete, &other->complete, epoch)) local->failed = 1;
        *stamp = now_ns();
    }
}

struct Rank {
    Device<BF> x, y;
    Device<Signals> sig;
    Device<Tick> stamps;
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    explicit Rank(size_t count) : x(count), y(count), sig(1), stamps(total) {
        CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA(cudaMemset(sig.p, 0, sizeof(Signals)));
        CUDA(cudaMemset(y.p, 0xff, count * sizeof(BF)));
    }
    ~Rank() {
        CUDA(cudaGraphExecDestroy(exec));
        CUDA(cudaGraphDestroy(graph));
        CUDA(cudaStreamDestroy(stream));
    }
};

template<bool TwoShot>
void test(int n) {
    CHECK(n % 16 == 0, "need aligned halves");
    const size_t count = size_t(total) * n;
    Rank* r[2];
    std::mt19937 rng(n);
    std::vector<BF> in(count), expected(count);
    for (int d : {0, 1}) {
        CUDA(cudaSetDevice(d));
        r[d] = new Rank(count);
        for (size_t i = 0; i < count; ++i) {
            in[i] = __float2bfloat16_rn((int(rng() % 65535) - 32767) / 8192.f);
            expected[i] = d == 0 ? in[i] : __float2bfloat16_rn(float(expected[i]) + float(in[i]));
        }
        r[d]->x.upload(in);
        CUDA(cudaDeviceSynchronize());
    }
    for (int d : {0, 1}) {
        CUDA(cudaSetDevice(d));
        auto& a = *r[d];
        auto& b = *r[1 - d];
        CUDA(cudaStreamBeginCapture(a.stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < total; ++i) {
            int off = i * n;
            reduce<TwoShot><<<1, 512, 0, a.stream>>>(
                (uint4*)(a.x.p + off), (uint4*)(b.x.p + off),
                (uint4*)(a.y.p + off), (uint4*)(b.y.p + off),
                a.sig.p, b.sig.p, n / 8, d, a.stamps.p + i);
        }
        CUDA(cudaStreamEndCapture(a.stream, &a.graph));
        CUDA(cudaGraphInstantiate(&a.exec, a.graph, 0));
        CUDA(cudaGraphUpload(a.exec, a.stream));
        CUDA(cudaStreamSynchronize(a.stream));
    }
    // Replay without resetting the signal epochs. Poison both outputs before
    // the next launch so stale data cannot pass validation.
    for (int replay = 1; replay <= 2; ++replay) {
        for (int d : {0, 1}) {
            CUDA(cudaSetDevice(d));
            CUDA(cudaGraphLaunch(r[d]->exec, r[d]->stream));
        }
        for (int d : {0, 1}) {
            CUDA(cudaSetDevice(d));
            CUDA(cudaStreamSynchronize(r[d]->stream));
            auto s = r[d]->sig.get()[0];
            CHECK(!s.failed && s.sequence == total * replay, "peer timeout rank=%d seq=%u", d, s.sequence);
        }
        if (replay == 2) break;
        for (int d : {0, 1}) {
            CUDA(cudaSetDevice(d));
            CHECK(!memcmp(r[d]->y.get().data(), expected.data(), count * sizeof(BF)), "first graph replay");
            CUDA(cudaMemset(r[d]->y.p, 0xff, count * sizeof(BF)));
            CUDA(cudaDeviceSynchronize());
        }
    }
    for (int d : {0, 1}) {
        CUDA(cudaSetDevice(d));
        auto stamps = r[d]->stamps.get();
        std::vector<double> us;
        for (int i = warm; i < total; ++i) {
            CHECK(stamps[i] > stamps[i-1], "timer");
            us.push_back((stamps[i] - stamps[i-1]) * 1e-3);
        }
        auto out = r[d]->y.get();
        size_t bad = 0;
        float maxerr = 0;
        for (size_t i = 0; i < count; ++i) {
            bad += memcmp(&out[i], &expected[i], sizeof(BF)) != 0;
            maxerr = std::max(maxerr, fabsf(float(out[i]) - float(expected[i])));
        }
        printf("AR %d %d %d %.3f %.3f %zu %.7g\n", n, TwoShot ? 2 : 1, d,
               percentile(us), percentile(us, 99), bad, maxerr);
        CHECK(!bad && !maxerr, "rank %d bad=%zu", d, bad);
        delete r[d];
    }
}

void peer_copy(int from) {
    constexpr size_t big = 128 << 20;
    int to = 1 - from;
    CUDA(cudaSetDevice(to));
    Device<unsigned char> dst(big);
    CUDA(cudaSetDevice(from));
    {
        Device<unsigned char> src(big);
        cudaStream_t stream;
        CUDA(cudaStreamCreate(&stream));
        auto copy = [&](size_t bytes) {
            CUDA(cudaMemcpyPeerAsync(dst.p, to, src.p, from, bytes, stream));
        };
        for (size_t bytes : {big, size_t(16), size_t(4096)}) {
            unsigned char pattern = (bytes == big ? 0x61 : bytes == 16 ? 0x72 : 0x83) + from;
            CUDA(cudaMemsetAsync(src.p, pattern, bytes, stream));
            std::vector<cudaEvent_t> e(total + 1);
            for (auto& ev : e) CUDA(cudaEventCreate(&ev));
            CUDA(cudaEventRecord(e[0], stream));
            for (int i = 1; i <= total; ++i) {
                copy(bytes);
                CUDA(cudaEventRecord(e[i], stream));
            }
            CUDA(cudaStreamSynchronize(stream));
            CUDA(cudaSetDevice(to));
            std::vector<unsigned char> out(bytes);
            CUDA(cudaMemcpy(out.data(), dst.p, bytes, cudaMemcpyDeviceToHost));
            for (auto x : out) CHECK(x == pattern, "P2P copy mismatch");
            CUDA(cudaSetDevice(from));
            std::vector<double> times;
            for (int i = warm + 1; i <= total; ++i) {
                float ms;
                CUDA(cudaEventElapsedTime(&ms, e[i-1], e[i]));
                CHECK(ms > 0, "invalid P2P time");
                times.push_back(ms * 1000.);
            }
            printf("P2P %d %d %zu %.3f %.3f %.3f\n", from, to, bytes, percentile(times),
                   percentile(times, 99), bytes / percentile(times) / 1000.);
            for (auto ev : e) CUDA(cudaEventDestroy(ev));
        }
        CUDA(cudaStreamDestroy(stream));
    }
    CUDA(cudaSetDevice(to));
}

int main() {
    setbuf(stdout, nullptr);
    for (int d : {0, 1}) {
        CUDA(cudaSetDevice(d));
        int access, uva;
        CUDA(cudaDeviceCanAccessPeer(&access, d, 1 - d));
        CUDA(cudaDeviceGetAttribute(&uva, cudaDevAttrUnifiedAddressing, d));
        CHECK(access && uva, "P2P unavailable");
        CUDA(cudaDeviceEnablePeerAccess(1 - d, 0)); // peer ordinal, flags
        printf("PEER %d %d UVA=%d access=%d enabled\n", d, 1-d, uva, access);
    }
    for (int d : {0, 1}) peer_copy(d);
    for (int n : {2304, 9216, 18432, 2048, 3072}) {
        test<false>(n);
        test<true>(n);
    }
    for (int d : {0, 1}) {
        CUDA(cudaSetDevice(d));
        CUDA(cudaDeviceDisablePeerAccess(1 - d));
    }
    printf("P2P + AR PASS samples=%d warmup=%d graph_replays=2\n", reps, warm);
}
