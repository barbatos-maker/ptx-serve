#include "common.cuh"
#include <barrier>
#include <thread>

constexpr int vectors = 1 << 25, threads = 256, passes = 4, samples = 25;
constexpr size_t bytes = size_t(vectors) * sizeof(float4);
__global__ void init(float4* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = make_float4(i & 255, (i >> 8) & 255, (i >> 16) & 255, i >> 24);
}
__global__ void stream_read(const float4* __restrict__ x, float4* sums) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    float4 s = {};
    for (int i = t; i < vectors; i += blockDim.x * gridDim.x) {
        float4 v = x[i];
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    sums[t] = s;
}
__global__ void stream_copy(const float4* __restrict__ x, float4* __restrict__ y) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vectors; i += blockDim.x * gridDim.x)
        y[i] = x[i];
}
__global__ void verify_copy(const float4* x, int* bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 v = x[i];
    if (v.x != (i & 255) || v.y != ((i >> 8) & 255) || v.z != ((i >> 16) & 255) || v.w != (i >> 24))
        atomicAdd(bad, 1);
}

void measure(int mask, bool copy) {
    int devices = mask == 3 ? 2 : 1;
    std::barrier sync(devices);
    std::vector<double> rates[2], wall[2];
    Clock::time_point starts[2], ends[2];
    auto worker = [&](int id) {
        CUDA(cudaSetDevice(id));
        cudaDeviceProp prop;
        CUDA(cudaGetDeviceProperties(&prop, id));
        int blocks = prop.multiProcessorCount * 16;
        Device<float4> x(vectors), y(copy ? vectors : blocks * threads);
        Events timer;
        init<<<vectors / threads, threads>>>(x.p);
        auto run = [&] {
            if (copy) stream_copy<<<blocks, threads>>>(x.p, y.p);
            else stream_read<<<blocks, threads>>>(x.p, y.p);
        };
        for (int i = 0; i < 80; ++i) run();
        CUDA(cudaGetLastError());
        CUDA(cudaDeviceSynchronize());
        double moved = bytes * double(passes) * (copy ? 2 : 1);
        for (int i = 0; i < samples; ++i) {
            sync.arrive_and_wait();
            starts[id] = Clock::now();
            timer.start();
            for (int p = 0; p < passes; ++p) run();
            double us = timer.stop();
            ends[id] = Clock::now();
            sync.arrive_and_wait();
            rates[id].push_back(moved / us / 1e3);
            auto start = devices == 2 ? std::min(starts[0], starts[1]) : starts[id];
            auto end = devices == 2 ? std::max(ends[0], ends[1]) : ends[id];
            wall[id].push_back(devices * moved / std::chrono::duration<double, std::nano>(end - start).count());
        }
        if (copy) {
            Device<int> bad(1);
            CUDA(cudaMemset(bad.p, 0, sizeof(int)));
            verify_copy<<<vectors / threads, threads>>>(y.p, bad.p);
            CHECK(bad.get()[0] == 0, "copy mismatch on GPU %d", id);
        } else {
            auto sums = y.get();
            for (int t = 0; t < blocks * threads; ++t) {
                float4 ref{};
                for (int i = t; i < vectors; i += blocks * threads) {
                    ref.x += i & 255;
                    ref.y += (i >> 8) & 255;
                    ref.z += (i >> 16) & 255;
                    ref.w += i >> 24;
                }
                auto s = sums[t];
                CHECK(s.x == ref.x && s.y == ref.y && s.z == ref.z && s.w == ref.w,
                      "sum mismatch GPU=%d thread=%d", id, t);
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < 2; ++i) if (mask & (1 << i)) pool.emplace_back(worker, i);
    for (auto& t : pool) t.join();
    printf("MEM %d %s", mask, copy ? "copy" : "read");
    for (auto& r : rates) printf(" %.3f", r.empty() ? 0. : percentile(r));
    printf(" %.3f PASS\n", percentile(wall[mask == 2 ? 1 : 0]));
}
int main() {
    setbuf(stdout, nullptr);
    for (int mask : {1, 2, 3}) for (bool copy : {false, true}) measure(mask, copy);
}
