#include "common.cuh"
#include <cuda.h>
#include <atomic>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <thread>

static void driver(CUresult rc, const char* call) {
    if (rc == CUDA_SUCCESS) return;
    const char* msg = "unknown";
    cuGetErrorString(rc, &msg);
    CHECK(false, "%s: %s", call, msg);
}
#define DRV(call) driver((call), #call)
using U64 = unsigned long long;
constexpr size_t MiB = 1ull << 20, GiB = 1024 * MiB;
constexpr size_t weights = 10 * GiB, kv = 2 * GiB;
constexpr size_t words = weights / sizeof(U64);

// The virtual addresses survive both cycles. Only the backing stores disappear.
struct Region {
    CUdeviceptr va{};
    CUmemGenericAllocationHandle handle{};
    CUmemAllocationProp prop{};
    size_t bytes{};
    void reserve(int dev, size_t size) {
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, dev};
        size_t granularity;
        DRV(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        CHECK(size % granularity == 0, "misaligned VMM region");
        bytes = size;
        DRV(cuMemAddressReserve(&va, bytes, 0, 0, 0));
    }
    void map() {
        DRV(cuMemCreate(&handle, bytes, &prop, 0));
        DRV(cuMemMap(va, bytes, 0, handle, 0));
        CUmemAccessDesc access{prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        DRV(cuMemSetAccess(va, bytes, &access, 1));
    }
    void drop() {
        DRV(cuMemUnmap(va, bytes));
        DRV(cuMemRelease(handle));
    }
    void destroy() {
        drop();
        DRV(cuMemAddressFree(va, bytes));
    }
};

__device__ U64 mix(U64 x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
__device__ U64 pattern(size_t i, int d) { return mix(i + (U64(d + 1) << 40)); }
__global__ void fill(U64* w, int d) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x)
        w[i] = pattern(i, d);
}
struct Digest { U64 hash, bad; };
__global__ void verify(const U64* w, int d, Digest* out) {
    U64 hash = 0, bad = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) {
        U64 v = w[i];
        bad += v != pattern(i, d);
        hash += mix(v ^ i);
    }
    for (int n = 16; n; n /= 2) {
        hash += __shfl_down_sync(0xffffffff, hash, n);
        bad += __shfl_down_sync(0xffffffff, bad, n);
    }
    if (threadIdx.x % 32 == 0) {
        atomicAdd(&out->hash, hash);
        atomicAdd(&out->bad, bad);
    }
}

struct GPU {
    CUdevice device;
    CUcontext context;
    Region w, cache;
    void* host;
    U64 reference;
    U64 digest(int d) {
        Device<Digest> result(1);
        CUDA(cudaMemset(result.p, 0, sizeof(Digest)));
        verify<<<4096, 256>>>((U64*)w.va, d, result.p);
        CUDA(cudaGetLastError());
        auto v = result.get()[0];
        CHECK(!v.bad, "GPU %d word mismatches %llu", d, v.bad);
        return v.hash;
    }
    void init(int d) {
        DRV(cuDeviceGet(&device, d));
        int vmm;
        DRV(cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED, device));
        CHECK(vmm, "VMM unavailable");
        DRV(cuDevicePrimaryCtxRetain(&context, device));
        DRV(cuCtxSetCurrent(context));
        size_t free, total;
        DRV(cuMemGetInfo(&free, &total));
        CHECK(free > weights + kv + GiB, "GPU %d insufficient free VRAM", d);
        w.reserve(d, weights);
        cache.reserve(d, kv);
        w.map();
        cache.map();
        DRV(cuMemsetD8(cache.va, 0xa5, kv));
        fill<<<4096, 256>>>((U64*)w.va, d);
        CUDA(cudaGetLastError());
        reference = digest(d);
        printf("INIT %d 0x%llx 0x%llx %016llx\n", d, w.va, cache.va, reference);
    }
    void evacuate() {
        cache.drop();
        host = mmap(nullptr, weights, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(host != MAP_FAILED, "mmap failed");
        DRV(cuMemcpyDtoH(host, w.va, weights));
        DRV(cuCtxSynchronize());
        w.drop();
    }
    void restore() {
        w.map();
        cache.map();
        DRV(cuMemcpyHtoD(w.va, host, weights));
        DRV(cuMemsetD8(cache.va, 0, kv));
        DRV(cuCtxSynchronize());
        CHECK(!munmap(host, weights), "munmap failed");
    }
    void destroy() {
        DRV(cuCtxSetCurrent(context));
        cache.destroy();
        w.destroy();
        DRV(cuDevicePrimaryCtxRelease(device));
    }
};

size_t current_ram() {
    size_t bytes;
    CHECK(std::ifstream("/sys/fs/cgroup/memory.current") >> bytes, "cgroup memory.current");
    return bytes;
}
double max_rss() {
    rusage ru{};
    CHECK(!getrusage(RUSAGE_SELF, &ru), "getrusage");
    return ru.ru_maxrss / 1024.;
}
// memory.peak can predate this run. Sample CT211's current charge and anon
// separately from the process high-water RSS supplied by the kernel.
struct RamMonitor {
    std::atomic<bool> done{false};
    size_t max_total = 0, max_anon = 0;
    void run() {
        do {
            max_total = std::max(max_total, current_ram());
            std::ifstream stat("/sys/fs/cgroup/memory.stat");
            std::string field;
            size_t bytes;
            while (stat >> field >> bytes) {
                if (field == "anon") {
                    max_anon = std::max(max_anon, bytes);
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        } while (!done);
    }
};
void inspect(int cycle, const char* state, bool asleep) {
    FILE* f = popen("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits", "r");
    CHECK(f, "nvidia-smi");
    int d, used, mem[2] = {-1, -1};
    while (fscanf(f, "%d, %d", &d, &used) == 2) if (d >= 0 && d < 2) mem[d] = used;
    CHECK(!pclose(f), "nvidia-smi failed");
    auto current = current_ram();
    printf("VRAM %d %s %d %d peak_RSS_MiB=%.2f cgroup_MiB=%.2f\n", cycle, state, mem[0], mem[1],
           max_rss(), double(current) / MiB);
    for (int m : mem) CHECK(asleep ? m >= 0 && m < 300 : m >= 12 * 1024, "VRAM check %d MiB", m);
    if (asleep) CHECK(current <= 28 * GiB, "sleep RAM exceeds 28 GiB");
}

int main() {
    setbuf(stdout, nullptr);
    DRV(cuInit(0));
    GPU gpu[2];
    for (int d : {0, 1}) gpu[d].init(d);
    inspect(0, "loaded", false);
    RamMonitor ram;
    std::thread monitor([&] { ram.run(); });
    auto both = [&](auto op) {
        auto start = Clock::now();
        double elapsed[2];
        auto run = [&](int d) {
            DRV(cuCtxSetCurrent(gpu[d].context));
            auto begin = Clock::now();
            (gpu[d].*op)();
            elapsed[d] = ms_since(begin);
        };
        std::thread t0(run, 0), t1(run, 1);
        t0.join();
        t1.join();
        double wall = ms_since(start);
        printf("TIME %s %.3f %.3f %.3f\n", op == &GPU::evacuate ? "sleep" : "wake",
               elapsed[0], elapsed[1], wall);
    };
    for (int cycle : {1, 2}) {
        CHECK(current_ram() + 2 * weights + GiB <= 28 * GiB, "not enough RAM for evacuation");
        both(&GPU::evacuate);
        inspect(cycle, "sleep", true);
        both(&GPU::restore);
        inspect(cycle, "awake", false);
        for (int d : {0, 1}) {
            DRV(cuCtxSetCurrent(gpu[d].context));
            U64 h = gpu[d].digest(d);
            CHECK(h == gpu[d].reference, "hash mismatch");
            printf("RESTORED %d %d %016llx bad_words=0 PASS\n", cycle, d, h);
        }
    }
    ram.done = true;
    monitor.join();
    for (auto& g : gpu) g.destroy();
    CHECK(ram.max_anon > 0 && ram.max_total <= 28 * GiB, "CT211 RAM peak");
    printf("PEAK_RSS_MiB %.2f cgroup_MiB=%.2f anon_MiB=%.2f PASS\n",
           max_rss(), double(ram.max_total) / MiB, double(ram.max_anon) / MiB);
}
