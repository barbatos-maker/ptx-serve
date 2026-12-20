// Deterministic split-K for router, tap projections and controller down.
// Independent streams are submitted together. A warp accumulates each
// contiguous K slice, then warp zero folds slices in increasing order.
template <int K, int N, int Group, int Count, bool Fp32>
__global__ void narrow(const BF *a0, const BF *a1, const BF *a2, const BF *input, void *out,
                       int m) {
    constexpr int Splits = (K + Group - 1) / Group;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, stream = blockIdx.z, lo = warp * Group;
    auto weight = stream == 0 ? a0 : stream == 1 ? a1 : a2;
    auto a = (const uint4 *)(weight + blockIdx.x * 16 * K) + lane;
    int start = blockIdx.y * 8;
    auto b = input + (stream * m + min(start + lane / 4, m - 1)) * K + (lane % 4) * 2;
    float4 d{};
#pragma unroll 8
    for (int j = lo; j < min(K, lo + Group); j += 16) {
        uint4 f = a[j * 2];
        dot16(d, f.x, f.y, f.z, f.w, pair(b + j), pair(b + j + 8));
    }
    __shared__ float4 all[Splits][32];
    all[warp][lane] = d;
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int j = 1; j < Splits; j++) {
        auto f = all[j][lane];
        d.x += f.x;
        d.y += f.y;
        d.z += f.z;
        d.w += f.w;
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        int row = start + (lane % 4) * 2 + j;
        if (row < m) {
            int i = (stream * m + row) * N + blockIdx.x * 16 + lane / 4;
            if constexpr (Fp32) {
                ((float *)out)[i] = j ? d.y : d.x;
                ((float *)out)[i + 8] = j ? d.w : d.z;
            } else {
                ((BF *)out)[i] = __float2bfloat16_rn(j ? d.y : d.x);
                ((BF *)out)[i + 8] = __float2bfloat16_rn(j ? d.w : d.z);
            }
        }
    }
}
