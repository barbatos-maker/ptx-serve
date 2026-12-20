#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define CHECK(ok, ...) do { if (!(ok)) { \
    fprintf(stderr, "%s:%d ", __FILE__, __LINE__); \
    fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); std::exit(1); \
} } while (0)
#define CUDA(call) do { auto result_ = (call); \
    CHECK(result_ == cudaSuccess, "%s: %s", #call, cudaGetErrorString(result_)); \
} while (0)

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
inline double percentile(std::vector<double> v, int pct = 50) {
    CHECK(!v.empty() && pct >= 1 && pct <= 100, "invalid percentile");
    std::sort(v.begin(), v.end());
    return v.at((pct * v.size() + 99) / 100 - 1);
}
struct Events {
    cudaEvent_t a, b;
    Events(const Events&) = delete;
    Events& operator=(const Events&) = delete;
    Events() { CUDA(cudaEventCreate(&a)); CUDA(cudaEventCreate(&b)); }
    ~Events() { CUDA(cudaEventDestroy(a)); CUDA(cudaEventDestroy(b)); }
    void start(cudaStream_t s = nullptr) { CUDA(cudaEventRecord(a, s)); }
    double stop(cudaStream_t s = nullptr) {
        CUDA(cudaEventRecord(b, s));
        CUDA(cudaEventSynchronize(b));
        float ms;
        CUDA(cudaEventElapsedTime(&ms, a, b));
        CHECK(ms > 0, "invalid CUDA timing");
        return ms * 1000.;
    }
};
template<class T>
struct Device {
    T* p = nullptr;
    size_t count = 0;
    explicit Device(size_t n = 0) { if (n) alloc(n); }
    ~Device() { if (p) CUDA(cudaFree(p)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void alloc(size_t n) {
        CHECK(!p, "double allocation");
        count = n;
        CUDA(cudaMalloc(&p, n * sizeof(T)));
    }
    void upload(const std::vector<T>& v) {
        CHECK(v.size() == count, "upload size");
        CUDA(cudaMemcpy(p, v.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> v(count);
        CUDA(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};
