#include "common.cuh"
#include <stddef.h>

static_assert(sizeof(bs_target_attn_t) == 120 && sizeof(bs_selector_t) == 112 &&
                  sizeof(bs_nvfp4_scales_t) == 24 && sizeof(bs_candidate_t) == 8,
              "parameter ABI");
static_assert(sizeof(bs_int4_scales_t) == 24 && sizeof(bs_kv_config_t) == 20 &&
              sizeof(bs_kv_cache_t) == 72, "precision ABI");
static_assert(sizeof(bs_tensor_t) == 72 && alignof(bs_tensor_t) == 8, "tensor ABI");
static_assert(offsetof(bs_tensor_t, shape) == 16 && offsetof(bs_tensor_t, bytes) == 48 &&
                  offsetof(bs_tensor_t, dtype) == 60 && offsetof(bs_tensor_t, block_elements) == 68,
              "tensor fields");

extern "C" {
uint32_t bs_abi_version(void) { return BS_ABI_VERSION; }
uint64_t bs_tensor_size(void) { return sizeof(bs_tensor_t); }

const char *bs_status_name(bs_status_t status) {
    switch (status) {
    case BS_OK:
        return "BS_OK";
    case BS_INVALID_ARGUMENT:
        return "BS_INVALID_ARGUMENT";
    case BS_UNSUPPORTED:
        return "BS_UNSUPPORTED";
    case BS_OUT_OF_MEMORY:
        return "BS_OUT_OF_MEMORY";
    case BS_CUDA_ERROR:
        return "BS_CUDA_ERROR";
    default:
        return "BS_UNKNOWN";
    }
}

bs_status_t bs_validate_tensor(const bs_tensor_t *tensor) {
    if (!tensor || !tensor->data || !tensor->bytes || tensor->device < 0 || !tensor->rank ||
        tensor->rank > 4 || !tensor->block_elements || tensor->dtype < BS_DTYPE_BF16 ||
        tensor->dtype > BS_DTYPE_Q4_K)
        return BS_INVALID_ARGUMENT;
    uint64_t elements = 1;
    for (uint32_t i = 0; i < tensor->rank; ++i) {
        const uint64_t dim = tensor->shape[i];
        if (!dim || elements > UINT64_MAX / dim) return BS_INVALID_ARGUMENT;
        elements *= dim;
    }
    if (tensor->shape[tensor->rank - 1] % tensor->block_elements) return BS_INVALID_ARGUMENT;
    return BS_OK;
}
}

bs_status_t bs_runtime_destroy(bs_runtime_t *r) {
    REQUIRE(r);
    bs_status_t result = BS_OK;
    for (int i = 0; i < r->count; i++) {
        if (cudaSetDevice(r->device[i]) != cudaSuccess) {
            result = BS_CUDA_ERROR;
            continue;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) result = BS_CUDA_ERROR;
        if (r->signal[i] && cudaFree(r->signal[i]) != cudaSuccess) result = BS_CUDA_ERROR;
        if (r->lt[i] && cublasLtDestroy(r->lt[i]) != CUBLAS_STATUS_SUCCESS) result = BS_CUDA_ERROR;
    }
    delete r;
    return result;
}

static bs_status_t init(bs_runtime_t *r) {
    for (int i = 0; i < r->count; i++) {
        int d = r->device[i];
        CUDA(cudaSetDevice(d));
        if (cublasLtCreate(&r->lt[i]) != CUBLAS_STATUS_SUCCESS) return BS_CUDA_ERROR;
        if (r->count == 2) {
            TRY(bs_uva_enable_peer_access(r, d, r->device[1 - i]));
            CUDA(cudaMalloc(&r->signal[i], sizeof(Signals)));
            CUDA(cudaMemset(r->signal[i], 0, sizeof(Signals)));
            CUDA(cudaDeviceSynchronize());
        }
    }
    return BS_OK;
}

bs_status_t bs_runtime_create(const int32_t *devices, uint32_t count, bs_runtime_t **out) {
    REQUIRE(out);
    *out = nullptr;
    REQUIRE(devices && count && count <= 2 && devices[0] >= 0 &&
            (count == 1 || (devices[1] >= 0 && devices[1] != devices[0])));
    auto r = new (std::nothrow) bs_runtime{};
    if (!r) return BS_OUT_OF_MEMORY;
    r->count = count;
    for (unsigned i = 0; i < count; i++)
        r->device[i] = devices[i];
    auto rc = init(r);
    if (rc) {
        bs_runtime_destroy(r);
        return rc;
    }
    *out = r;
    return BS_OK;
}

bs_status_t bs_stream_create(bs_runtime_t *r, int32_t d, void **out) {
    REQUIRE(out);
    *out = nullptr;
    REQUIRE(r && r->rank(d) >= 0);
    CUDA(cudaSetDevice(d));
    Stream s;
    CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    *out = s;
    return BS_OK;
}
bs_status_t bs_stream_sync(void *s) {
    TRY(select_stream(s));
    return status(cudaStreamSynchronize(Stream(s)));
}
bs_status_t bs_stream_destroy(void *s) {
    TRY(select_stream(s));
    return status(cudaStreamDestroy(Stream(s)));
}
bs_status_t bs_alloc(bs_runtime_t *r, int32_t d, uint64_t bytes, void **out) {
    REQUIRE(out);
    *out = nullptr;
    REQUIRE(r && r->rank(d) >= 0 && bytes);
    CUDA(cudaSetDevice(d));
    return status(cudaMalloc(out, bytes));
}
bs_status_t bs_free(int32_t d, void *p) {
    REQUIRE(p);
    CUDA(cudaSetDevice(d));
    return status(cudaFree(p));
}
bs_status_t bs_memcpy(int32_t d, void *dst, const void *src, uint64_t bytes) {
    REQUIRE(dst && src && bytes);
    CUDA(cudaSetDevice(d));
    CUDA(cudaMemcpy(dst, src, bytes, cudaMemcpyDefault));
    return status(cudaStreamSynchronize(nullptr));
}

struct bs_graph {
    cudaGraphExec_t exec;
    int device;
};
static bs_status_t graph_stream(bs_runtime_t *r, void *s, int *d) {
    REQUIRE(r && s);
    CUDA(cudaStreamGetDevice(Stream(s), d));
    REQUIRE(r->rank(*d) >= 0);
    return status(cudaSetDevice(*d));
}
bs_status_t bs_graph_begin(bs_runtime_t *r, void *s) {
    int device;
    TRY(graph_stream(r, s, &device));
    // Instantiating rank 1 while rank 0 is still recording invalidates
    // thread-local capture. Relaxed mode permits these independent captures.
    return status(cudaStreamBeginCapture(Stream(s), cudaStreamCaptureModeRelaxed));
}
bs_status_t bs_graph_end(bs_runtime_t *r, void *s, bs_graph_t **out) {
    REQUIRE(out);
    *out = nullptr;
    int device;
    TRY(graph_stream(r, s, &device));
    cudaGraph_t graph;
    CUDA(cudaStreamEndCapture(Stream(s), &graph));
    auto g = new (std::nothrow) bs_graph{nullptr, device};
    auto rc = g ? status(cudaGraphInstantiate(&g->exec, graph, 0)) : BS_OUT_OF_MEMORY;
    cudaGraphDestroy(graph);
    if (rc) {
        delete g;
        return rc;
    }
    *out = g;
    return BS_OK;
}
bs_status_t bs_graph_launch(bs_graph_t *g, void *s) {
    REQUIRE(g);
    TRY(select_stream(s, g->device));
    return status(cudaGraphLaunch(g->exec, Stream(s)));
}
bs_status_t bs_graph_destroy(bs_graph_t *g) {
    REQUIRE(g);
    auto rc = status(cudaSetDevice(g->device));
    if (!rc) rc = status(cudaGraphExecDestroy(g->exec));
    delete g;
    return rc;
}
