// The router always returns eight distinct indices for a single row.
__global__ void single_experts(const int *ids, int first, ExpertTile *tiles) {
    int lane = threadIdx.x;
    int e = lane < 8 ? ids[lane] - first : -1;
    unsigned local = __ballot_sync(0xffffffff, unsigned(e) < 64);
    if (!lane) tiles->expert = __popc(local);
    if (unsigned(e) < 64) {
        auto &t = tiles[1 + __popc(local & ((1u << lane) - 1))];
        t.expert = e;
        t.slots[0] = lane;
#pragma unroll
        for (int j = 1; j < 8; j++)
            t.slots[j] = -1;
    }
}
// Compact up to 64 * 8 routes, across the complete batch. A warp scans
// the routed expert IDs for two local experts, preserving the original
// slot numbers. Only the order of independent tiles may vary.
__global__ void compact_experts(const int *ids, int first, int slots, ExpertTile *tiles) {
    __shared__ int index[512], hits[64][64];
    __shared__ int count[64];
    int t = threadIdx.x;
    if (t < 64) count[t] = 0;
    if (t < slots) index[t] = ids[t] - first;
    __syncthreads();
    if (t < slots && unsigned(index[t]) < 64) {
        int e = index[t];
        hits[e][atomicAdd(&count[e], 1)] = t;
    }
    __syncthreads();
    if (!t) tiles->expert = 0;
    __syncthreads();
    int e = t / 8, lane = t % 8;
    __shared__ int base[64];
    int n = count[e];
    if (!lane && n) base[e] = atomicAdd(&tiles->expert, (n + 7) / 8);
    __syncthreads();
    for (int j = 0; j < n; j += 8) {
        auto &tile = tiles[1 + base[e] + j / 8];
        if (!lane) tile.expert = e;
        tile.slots[lane] = j + lane < n ? hits[e][j + lane] : -1;
    }
}
__global__ void sum_local(const BF *slots, const int *ids, int first, BF *out, int width) {
    int row = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int s = row * 8 + j;
        if (unsigned(ids[s] - first) < 64) sum += float(slots[s * width + i]);
    }
    out[row * width + i] = __float2bfloat16_rn(sum);
}
