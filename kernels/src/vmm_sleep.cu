#include "common.cuh"
#include <cuda.h>

static bs_status_t driver(CUresult rc) {
    if (rc == CUDA_SUCCESS) return BS_OK;
    if (rc == CUDA_ERROR_OUT_OF_MEMORY) return BS_OUT_OF_MEMORY;
    if (rc == CUDA_ERROR_NOT_SUPPORTED) return BS_UNSUPPORTED;
    return BS_CUDA_ERROR;
}

struct bs_vmm {
    CUdeviceptr va{};
    CUmemAllocationProp prop{};
    CUmemAccessDesc access[2]{};
    int ranks{};
    size_t bytes{}, rounded{};
    bool mapped{};

    bs_status_t map() {
        CUmemGenericAllocationHandle physical;
        TRY(driver(cuMemCreate(&physical, rounded, &prop, 0)));
        auto rc = driver(cuMemMap(va, rounded, 0, physical, 0));
        // The mapping holds its own reference until cuMemUnmap.
        auto release = driver(cuMemRelease(physical));
        if (rc) return rc;
        mapped = true;
        rc = release ? release : driver(cuMemSetAccess(va, rounded, access, ranks));
        if (rc) unmap();
        return rc;
    }
    bs_status_t unmap() {
        TRY(driver(cuMemUnmap(va, rounded)));
        mapped = false;
        return BS_OK;
    }
    bs_status_t drain() {
        for (int i = 0; i < ranks; i++) {
            CUDA(cudaSetDevice(access[i].location.id));
            CUDA(cudaDeviceSynchronize());
        }
        return status(cudaSetDevice(prop.location.id));
    }
};

bs_status_t bs_vmm_reserve(bs_runtime_t *r, int d, uint64_t bytes, bs_vmm_t **out) {
    REQUIRE(out);
    *out = nullptr;
    REQUIRE(r && r->rank(d) >= 0 && bytes);
    CUDA(cudaSetDevice(d));
    bs_vmm v;
    v.prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    v.prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, d};
    v.ranks = r->count;
    for (int i = 0; i < v.ranks; i++)
        v.access[i] = {{CU_MEM_LOCATION_TYPE_DEVICE, r->device[i]},
                       CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    size_t gran;
    TRY(driver(cuMemGetAllocationGranularity(&gran, &v.prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)));
    REQUIRE(bytes <= SIZE_MAX - gran + 1);
    v.bytes = bytes;
    v.rounded = ((bytes + gran - 1) / gran) * gran;
    TRY(driver(cuMemAddressReserve(&v.va, v.rounded, 0, 0, 0)));
    auto rc = v.map();
    if (!rc) {
        *out = new (std::nothrow) bs_vmm(v);
        if (*out) return BS_OK;
        rc = BS_OUT_OF_MEMORY;
    }
    if (v.mapped) v.unmap();
    cuMemAddressFree(v.va, v.rounded);
    return rc;
}
bs_status_t bs_vmm_address(bs_vmm_t *v, void **out) {
    REQUIRE(out);
    *out = v ? reinterpret_cast<void *>(v->va) : nullptr;
    return v ? BS_OK : BS_INVALID_ARGUMENT;
}
bs_status_t bs_vmm_sleep(bs_vmm_t *v, void *host, uint64_t bytes) {
    REQUIRE(v && v->mapped && bytes == v->bytes);
    TRY(v->drain());
    if (host) TRY(driver(cuMemcpyDtoH(host, v->va, bytes)));
    return v->unmap();
}
bs_status_t bs_vmm_restore(bs_vmm_t *v, const void *host, uint64_t bytes) {
    REQUIRE(v && !v->mapped && bytes == v->bytes);
    CUDA(cudaSetDevice(v->prop.location.id));
    TRY(v->map());
    auto rc = driver(host ? cuMemcpyHtoD(v->va, host, bytes) : cuMemsetD8(v->va, 0, bytes));
    if (!rc) rc = driver(cuCtxSynchronize());
    if (rc) v->unmap();
    return rc;
}
bs_status_t bs_vmm_release(bs_vmm_t *v) {
    REQUIRE(v);
    auto rc = v->drain();
    if (v->mapped) {
        auto unmap = v->unmap();
        if (!rc) rc = unmap;
    }
    auto release = driver(cuMemAddressFree(v->va, v->rounded));
    delete v;
    return rc ? rc : release;
}
