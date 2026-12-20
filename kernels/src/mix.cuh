// Small-row Inkling reduction layout, 2048 channels followed by a
// separate 256-channel tail. One query and token per CTA.
template <int Depth, bool Apply, bool Pair = false>
__device__ __forceinline__ void
mix_impl(const BF *stack, const float *last, const float *query, float *out, int m,
         const float *kv = nullptr, BF *normed = nullptr, const BF *w0 = nullptr,
         const BF *w1 = nullptr, const BF *w2 = nullptr, int block = 0, BF *pair = nullptr,
         bool broadcast = false) {
    const int t = threadIdx.x, row = block % m;
    int stream = block / m;
    if (kv)
        query = stream == 0 ? query : stream == 3 ? query + H : kv + (stream - 1) * H;
    else
        query += stream * H;
    stack += row * H;
    if (last) last += row * H;
    float q[9], acc[9]{};
#pragma unroll
    for (int k = 0; k < 9; k++)
        q[k] = query[k == 8 ? 2048 + t : 8 * t + k] * (1.f / 48.f);
    __shared__ float4 partial[Depth][8];
    float a[Depth], z[Depth], peak = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < Depth; j++) {
        float ss[9], dot[9];
#pragma unroll
        for (int k = 0; k < 9; k++) {
            float v = source(stack, last, Depth, j, m, k == 8 ? 2048 + t : 8 * t + k);
            ss[k] = __fmul_rn(v, v);
            dot[k] = __fmul_rn(v, q[k]);
        }
        float4 r =
            make_float4(warp_sum(sum8(ss)), warp_sum(ss[8]), warp_sum(sum8(dot)), warp_sum(dot[8]));
        if (t % 32 == 0) partial[j][t / 32] = r;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Depth; j++) {
        float4 r = partial[j][t % 8];
#pragma unroll
        for (int d = 4; d; d >>= 1) {
            r.x += __shfl_xor_sync(0xffffffff, r.x, d);
            r.y += __shfl_xor_sync(0xffffffff, r.y, d);
            r.z += __shfl_xor_sync(0xffffffff, r.z, d);
            r.w += __shfl_xor_sync(0xffffffff, r.w, d);
        }
        float sum = r.x + r.y, d = r.z + r.w;
        a[j] = approx_rsqrt(fmaf(sum, 1.f / H, 1e-6f));
        z[j] = d * a[j];
        peak = fmaxf(peak, z[j]);
    }
    float e[8]{};
#pragma unroll
    for (int j = 0; j < Depth; j++)
        e[j] = expf(z[j] - peak);
    float inv = 1.f / (((e[0] + e[4]) + (e[2] + e[6])) + ((e[1] + e[5]) + (e[3] + e[7])));
#pragma unroll
    for (int j = 0; j < Depth; j++) {
        float factor = e[j] * a[j];
#pragma unroll
        for (int k = 0; k < 9; k++)
            acc[k] = fmaf(factor, source(stack, last, Depth, j, m, k == 8 ? 2048 + t : 8 * t + k),
                          acc[k]);
    }
    if constexpr (Apply) {
        float sq[9];
#pragma unroll
        for (int k = 0; k < 9; k++) {
            acc[k] *= inv;
            sq[k] = __fmul_rn(acc[k], acc[k]);
        }
        float ss = block_reduce(sum8(sq));
        ss += block_reduce(sq[8]);
        float a = approx_rsqrt(__fdiv_rn(ss, float(H)) + 1e-6f);
        auto weight = stream == 0 ? w0 : stream == 1 ? w1 : w2;
#pragma unroll
        for (int k = 0; k < 9; k++) {
            int i = k == 8 ? 2048 + t : t * 8 + k;
            normed[block * H + i] = __float2bfloat16_rn((acc[k] * a) * float(weight[i]));
        }
        return;
    }
#pragma unroll
    for (int k = 0; k < 9; k++) {
        acc[k] *= inv;
        out[block * H + (k == 8 ? 2048 + t : 8 * t + k)] = acc[k];
    }
    if constexpr (Pair) {
        // Recreate the controller's adjacent pairs in the tail, preserving
        // its contracted first square and the order of the two lane sums.
        __shared__ float tail[256];
        tail[t] = acc[8];
        __syncthreads();
        float ss[2];
#pragma unroll
        for (int k = 0; k < 2; k++) {
            float v[4];
#pragma unroll
            for (int g = 0; g < 4; g++) {
                int i = k + 4 * (g % 2);
                float x = g < 2 ? acc[i] : (t < 32 ? tail[8 * t + i] : 0.f);
                float y = g < 2 ? acc[i + 2] : (t < 32 ? tail[8 * t + i + 2] : 0.f);
                v[g] = fmaf(x, x, __fmul_rn(y, y));
            }
            ss[k] = (v[0] + v[1]) + (v[2] + v[3]);
        }
        float scale = approx_rsqrt(__fdiv_rn(block_reduce(ss[0] + ss[1]), float(H)) + 1e-6f);
#pragma unroll
        for (int k = 0; k < 9; k++) {
            int i = k == 8 ? 2048 + t : 8 * t + k;
            BF y = __float2bfloat16_rn(acc[k] * scale);
            pair[i] = y;
            if (broadcast) {
                pair[2 * H + i] = y;
                pair[4 * H + i] = y;
            }
        }
    }
}
template <int Depth, bool Apply = false>
__global__ void mix_row(const BF *stack, const float *last, const float *query, float *out, int m,
                        const float *kv = nullptr, BF *normed = nullptr, const BF *w0 = nullptr,
                        const BF *w1 = nullptr, const BF *w2 = nullptr) {
    mix_impl<Depth, Apply>(stack, last, query, out, m, kv, normed, w0, w1, w2, blockIdx.x);
}
// For a single row all four cross-pass queries and the current stack
// queries are independent. Slot 3's message stays live until MLP mixing.
template <int Depth>
__global__ void controller_mix(const BF *stack, const float *last, const float *q, float *dst,
                               const BF *bank, const float *u, const float *kv, float *msg,
                               BF *pair, int count, WeightPrefetch next) {
    int b = blockIdx.x;
    if (b >= count) {
        next.run(count);
        return;
    }
    if (!last && b < 4)
        mix_impl<2, false, true>(bank, nullptr, u, msg, 1, kv, nullptr, nullptr, nullptr, nullptr,
                                 b, pair + (2 * b + 1) * H);
    else {
        int stream = last ? 0 : b - 4;
        mix_impl<Depth, false, true>(stack, last, q, dst, 1, nullptr, nullptr, nullptr, nullptr,
                                     nullptr, stream, pair + (last ? 6 : stream * 2) * H,
                                     count == 5);
    }
}
template <class T> __global__ void target_norm(const T *x, const BF *w, BF *out) {
    int t = threadIdx.x;
    x += blockIdx.x * H;
    out += blockIdx.x * H;
    float squares[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        float v = x[8 * t + k];
        squares[k] = __fmul_rn(v, v);
    }
    float sum;
    if constexpr (sizeof(T) == 4) {
        sum = block_reduce(sum8(squares));
        float tail = x[2048 + t];
        sum += block_reduce(tail * tail);
    } else {
        float tail[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            float v = t < 32 ? float(x[2048 + t * 8 + k]) : 0.f;
            tail[k] = v * v;
        }
        sum = block_reduce(sum16(squares, tail));
    }
    float inv = approx_rsqrt(__fdiv_rn(sum, float(H)) + 1e-6f);
#pragma unroll
    for (int k = 0; k < 9; k++) {
        int i = k == 8 ? 2048 + t : t * 8 + k;
        out[i] = __float2bfloat16_rn((float(x[i]) * inv) * float(w[i]));
    }
}
