#include "kv_compress.cuh"

namespace {
using namespace split_kv;

template <class T>
__global__ void append_kv(Layout layout, const int *table, Byte *cache, const T *keys,
                          const T *values, int first, int heads, unsigned start, int *error) {
    unsigned row = blockIdx.x / heads, head = first + blockIdx.x % heads;
    size_t token = layout.physical(table, start + row);
    bool value = blockIdx.y != 0;
    auto src = (value ? values : keys) + size_t(blockIdx.x) * Dim + threadIdx.x * 4;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        x[i] = float(src[i]);
        if (!isfinite(x[i]) && error) atomicExch(error, BS_INVALID_ARGUMENT);
    }
    encode(value ? layout.v : layout.k, cache + layout.offset(token, head, value), x, error);
}
} // namespace

bs_status_t bs_kv_append(bs_runtime_t *rt, const bs_kv_cache_t *c, const bs_tensor_t *k,
                         const bs_tensor_t *v, uint32_t start, void *stream) {
    split_kv::Layout layout;
    REQUIRE((tensor(k, 3, BS_DTYPE_F32) || tensor(k, 3, BS_DTYPE_BF16)) &&
            tensor(v, 3, k->dtype) && start <= INT_MAX - k->shape[0] &&
            split_kv::valid(rt, c, layout, start + k->shape[0]) &&
            c->device == k->device && c->device == v->device &&
            k->shape[1] == c->kv_heads && k->shape[2] == split_kv::Dim &&
            dims(k->shape[0], c->kv_heads));
    for (int i = 0; i < 3; i++) REQUIRE(k->shape[i] == v->shape[i]);
    TRY(select_stream(stream, c->device));
    dim3 grid(k->shape[0] * c->kv_heads, 2);
    auto launch = [&](auto *keys) {
        append_kv<<<grid, 32, 0, Stream(stream)>>>(layout, c->table, c->data, keys,
            static_cast<decltype(keys)>(v->data), c->first_head, c->kv_heads, start, c->error);
    };
    if (k->dtype == BS_DTYPE_BF16) launch((const BF *)k->data);
    else launch((const float *)k->data);
    return status(cudaGetLastError());
}
