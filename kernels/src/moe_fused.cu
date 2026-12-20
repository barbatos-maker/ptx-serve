#include "linear.cuh"
#include <cfloat>

namespace {
#include "expert_tiles.cuh"
__global__ void route(const float *logits, const float *bias, int *ids, float *gamma) {
    route_row(logits, bias, ids, gamma);
}
__global__ void situ(const BF *pairs, const float *gamma, BF *out, int n, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = pairs[2 * i], u = pairs[2 * i + 1];
        out[i] = situ_value(g, u, gamma[i / width]);
    }
}
// Build the gather/scatter map once per group of eight tokens. Keep
// one leader per eight occurrences of an expert, including repeated IDs.
// Each leader owns every output channel of the slots it lists.
__global__ void group_experts(const int *ids, int first, int experts, int slots,
                              ExpertTile *tiles) {
    __shared__ int index[64];
    int t = threadIdx.x, base = blockIdx.x * 64, i = base + t;
    int id = i < slots ? ids[i] : -1;
    index[t] = id;
    __syncthreads();
    if (i >= slots) return;
    auto &tile = tiles[i];
    if (id < first || id >= first + experts) {
        tile.expert = -1;
        return;
    }
    int before = 0;
    for (int j = 0; j < t; j++)
        before += index[j] == id;
    if (before % 8) {
        tile.expert = -2;
        return;
    }
    tile.expert = id - first;
    int count = 0;
    for (int j = t; j < 64 && count < 8; j++)
        if (index[j] == id) tile.slots[count++] = base + j;
    while (count < 8)
        tile.slots[count++] = -1;
}
__global__ void combine(const BF *slots, BF *out, int n, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float y = 0;
#pragma unroll
    for (int j = 0; j < 8; j++)
        y += float(slots[(i / width * 8 + j) * width + i % width]);
    out[i] = __float2bfloat16_rn(y);
}
} // namespace

bs_status_t bs_route(const float *logits, const float *bias, int *indices, float *gamma, int rows,
                     void *s) {
    REQUIRE(logits && bias && indices && gamma && dims(rows, 128));
    TRY(select_stream(s));
    route<<<rows, 32, 0, Stream(s)>>>(logits, bias, indices, gamma);
    return status(cudaGetLastError());
}
bs_status_t bs_situ(const void *pairs, const float *gamma, void *out, int slots, int width,
                    void *s) {
    REQUIRE(pairs && gamma && out && dims(slots, width) && dims(slots * width, 2));
    TRY(select_stream(s));
    int n = slots * width;
    situ<<<div_up(n, 256), 256, 0, Stream(s)>>>((const BF *)pairs, gamma, (BF *)out, n, width);
    return status(cudaGetLastError());
}

bs_status_t bs_moe(bs_runtime_t *r, const bs_tensor_t *x, const bs_tensor_t *w, const int *indices,
                   const float *gamma, uint32_t top_k, bs_tensor_t *out, void *s) {
    REQUIRE(r && w && top_k == 8 && indices && gamma && tensor(x, 2, BS_DTYPE_BF16) &&
            tensor(out, 2, BS_DTYPE_BF16) &&
            (w->dtype == BS_DTYPE_NVFP4 || w->dtype == BS_DTYPE_MXFP8) && tensor(w, 3, w->dtype) &&
            tensor(w + 1, 3, w->dtype));
    int rank = r->rank(x->device), m = x->shape[0], k = x->shape[1], hidden = w[1].shape[2],
        experts = w->shape[0];
    REQUIRE(rank >= 0 && x->device == w->device && x->device == w[1].device &&
            x->device == out->device && out->shape[0] == x->shape[0] &&
            out->shape[1] == x->shape[1] && w[0].shape[0] == w[1].shape[0] &&
            w[0].shape[1] == 2 * w[1].shape[2] && w[0].shape[2] == x->shape[1] &&
            w[1].shape[1] == x->shape[1] && dims(m, 8) && dims(m * 8, k) &&
            dims(m * 8, w[0].shape[1]) && experts <= 128);
    TRY(select_stream(s, x->device));
    int slots = m * 8, first = rank * experts;
    Scratch scratch(s);
    int stride = max(k, 2 * hidden);
    TRY(scratch.alloc(
        sizeof(ExpertTile) +
        size_t(slots) *
            ((size_t(stride) + (model_scratch ? 0 : hidden)) * sizeof(BF) + sizeof(ExpertTile))));
    auto tiles = (ExpertTile *)scratch.p;
    if (model_scratch && m == 1)
        single_experts<<<1, 32, 0, Stream(s)>>>(indices, first, tiles);
    else if (model_scratch)
        compact_experts<<<1, 512, 0, Stream(s)>>>(indices, first, slots, tiles);
    else
        group_experts<<<div_up(slots, 64), 64, 0, Stream(s)>>>(indices, first, experts, slots,
                                                               tiles);
    auto proj = (BF *)(tiles + slots + 1);
    auto activated = proj + slots * stride;
    TRY(grouped_linear(w[0], (const BF *)x->data, proj, indices, first, slots, 8, Stream(s),
                       tiles));
    // In the engine only local slots are read. Quantization finishes
    // before w2 overwrites the w13 pairs in the same storage.
    if (model_scratch) {
        TRY(grouped_linear(w[1], proj, proj, indices, first, slots, 1, Stream(s), tiles, gamma));
    } else {
        TRY(bs_situ(proj, gamma, activated, slots, hidden, s));
        TRY(grouped_linear(w[1], activated, proj, indices, first, slots, 1, Stream(s), tiles));
    }
    if (model_scratch)
        sum_local<<<dim3(k / 256, m), 256, 0, Stream(s)>>>(proj, indices, first, (BF *)out->data,
                                                           k);
    else
        combine<<<div_up(m * k, 256), 256, 0, Stream(s)>>>(proj, (BF *)out->data, m * k, k);
    return status(cudaGetLastError());
}
