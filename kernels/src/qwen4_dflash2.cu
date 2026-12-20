#include "qwen4.cuh"

namespace q4 {
namespace {
__global__ void add_norm(const BF *x, BF *res, BF *out, const BF *w, bool first, bool select) {
    int row = blockIdx.x;
    if (select && row % 8 == 0)
        return;
    int t = select ? row - row / 8 - 1 : row;
    float a[8], sq = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int i = row * H + j * 256 + threadIdx.x;
        float val = float(x[i]) + (first ? 0.f : float(res[i]));
        a[j] = val;
        sq += val * val;
        if (res)
            res[i] = __float2bfloat16_rn(val);
    }
    float r = approx_rsqrt(block_reduce(sq) / H + 1.e-6f);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int col = j * 256 + threadIdx.x;
        out[t * H + col] = __float2bfloat16_rn(bf(a[j] * r) * float(w[col]));
    }
}
// Both sides consume the coefficients of the same normalized block input.
// Time tap 1 never crosses an eight-token request boundary.
__global__ void grouped_conv(const BF *x, const BF *base, const BF *delta, BF *out, int side) {
    int t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    float y = 0;
#pragma unroll
    for (int r = 0; r < 2; r++)
        if (t % 8 >= r) {
            float a = float(base[(side * 2 + r) * H + c]) +
                      float(delta[t * 512 + (side * 2 + r) * 128 + c / 16]);
            y = fmaf(a, float(x[(t - r) * H + c]), y);
        }
    out[t * H + c] = __float2bfloat16_rn(y);
}
// Write context only from captured target rows. The ring has enough slack
// for a whole uncommitted block. Rejected rows are invisible at the new
// position and are overwritten before use. Query KV never aliases this ring.
__global__ void prepare(Step p, const BF *src, const BF *qw, const BF *kw, BF *dst, BF *q) {
    int t = blockIdx.y, h = blockIdx.x, j = threadIdx.x, pos = p.pos(t);
    bool context = q == nullptr;
    auto x = src + t * (context ? 256 : 1280) + h * 128;
    bool key = context || h == 8;
    float a = x[j];
    __shared__ float norm[128];
    norm[j] =
        bf(bf(a * approx_rsqrt(block_reduce(a * a) / 128 + 1.e-6f)) * float((key ? kw : qw)[j]));
    __syncthreads();
    BF v = __float2bfloat16_rn(rotate(norm[j], norm[j ^ 64], j, pos, 64));
    if (key) {
        auto out = dst + (context ? (p.seq(t) * Window + pos % Window) : t) * 256;
        out[j] = v;
        out[128 + j] = x[j + 128];
    } else
        q[t * 1024 + h * 128 + j] = v;
}
__global__ void swa(Step p, const BF *q, const BF *context, const BF *tmp, BF *out) {
    int t = blockIdx.y, h = blockIdx.x, j = threadIdx.x;
    int end = p.pos(t), start = max(0, end - 2047), base = end - t % 8;
    context += p.seq(t) * Window * 256;
    tmp += t / 8 * 8 * 256;
    q += t * 1024 + h * 128;
    __shared__ float scores[2048];
    float peak = -CUDART_INF_F;
    for (int k = start + j / 32; k <= end; k += 4) {
        auto ptr = k < base ? context + k % Window * 256 : tmp + (k - base) * 256;
        float sum = 0;
#pragma unroll
        for (int d = 0; d < 128; d += 32)
            sum += float(q[j % 32 + d]) * float(ptr[j % 32 + d]);
        float a = warp_sum(sum) * 0.08838834764831845f;
        if (j % 32 == 0)
            scores[k - start] = a;
        peak = fmaxf(peak, a);
    }
    peak = block_reduce<true>(peak);
    float z = 0;
    for (int k = start + j; k <= end; k += 128) {
        float a = __expf(scores[k - start] - peak);
        scores[k - start] = a;
        z += a;
    }
    z = block_reduce(z);
    float y = 0;
    for (int k = start; k <= end; k++) {
        auto ptr = k < base ? context + k % Window * 256 : tmp + (k - base) * 256;
        y += scores[k - start] * float(ptr[128 + j]);
    }
    out[t * 1024 + h * 128 + j] = __float2bfloat16_rn(y / z);
}
__global__ void activate(const BF *gu, BF *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    gu += i / 3072 * 6144 + i % 3072;
    out[i] = __float2bfloat16_rn(silu(*gu) * float(gu[3072]));
}
__global__ void selector(const Q4Input *in, const bs_candidate_t *left, const bs_candidate_t *right,
                         const BF *z, const BF *pred, const BF *succ, Q4Output *out) {
    int b = blockIdx.x, lane = threadIdx.x % 32, col = threadIdx.x / 32;
    __shared__ bs_candidate_t candidates[7 * 16];
    if (threadIdx.x < 7) {
        int row = b * 7 + threadIdx.x, l = 0, r = 0;
        for (int j = 0; j < 16; j++) {
            auto a = left[row * 16 + l], c = right[row * 16 + r];
            bool first = a.score >= c.score;
            candidates[threadIdx.x * 16 + j] = first ? a : c;
            l += first;
            r += !first;
        }
    }
    __shared__ float scores[16];
    __syncthreads();
    int prev = in->ids[b * 8];
    for (int step = 0; step < 7; step++) {
        auto c = candidates[step * 16 + col];
        float edge = 0;
#pragma unroll
        for (int j = 0; j < 256; j += 32) {
            int k = j + lane;
            edge += bf(float(pred[prev * 256 + k]) * float(z[(b * 7 + step) * 256 + k])) *
                    float(succ[c.id * 256 + k]);
        }
        float score = c.score + warp_sum(edge);
        if (!lane)
            scores[col] = score;
        __syncthreads();
        float v = lane < 16 ? scores[lane] : -CUDART_INF_F;
        float best = warp_max(v);
        int picked = __reduce_min_sync(0xffffffff, v == best ? lane : INT_MAX);
        prev = candidates[step * 16 + picked].id;
        if (threadIdx.x == 0)
            out->proposals[b * 7 + step] = prev;
        __syncthreads();
    }
}
} // namespace
bs_status_t Rank::context(Step p) {
    int m = p.rows();
    linear(at("fc"), w.taps, w.proj, m, H, 10240);
    add_norm<<<m, 256, 0, s>>>(w.proj, nullptr, w.x, param("cn"), true, false);
    for (int l = 0; l < 5; l++) {
        auto key = "d" + std::to_string(l) + ".";
        linear(at(key + "kv"), w.x, w.proj, m, 256, H);
        prepare<<<dim3(1, m), 128, 0, s>>>(p, w.proj, nullptr, param(key + "kn"),
                                           cache.draft + l * cache.batch * Window * 256, nullptr);
    }
    return status(cudaGetLastError());
}
bs_status_t Rank::propose(Step p) {
    TRY(embed(p, true));
    int n = p.rows();
    for (int l = 0; l < 5; l++) {
        auto k = "d" + std::to_string(l) + ".";
        for (int side = 0; side < 2; side++) {
            auto prefix = k + (side ? "mlp_conv" : "attention_conv");
            auto base = param(prefix + "_base");
            add_norm<<<n, 256, 0, s>>>(w.x, w.res, w.norm, param(k + (side ? "mn" : "an")),
                                       !l && !side, false);
            linear(at(prefix), w.norm, w.small, n, 512, H);
            grouped_conv<<<dim3(8, n), 256, 0, s>>>(w.norm, base, w.small, w.mid, 0);
            if (!side) {
                linear(at(k + "qkv"), w.mid, w.proj, n, 1280, H);
                prepare<<<dim3(9, n), 128, 0, s>>>(p, w.proj, param(k + "qn"), param(k + "kn"),
                                                   w.conv, w.aux);
                swa<<<dim3(8, n), 128, 0, s>>>(
                    p, w.aux, cache.draft + l * cache.batch * Window * 256, w.conv, w.mid);
                linear(at(k + "o"), w.mid, w.y, n, H, 1024);
            } else {
                linear(at(k + "gu"), w.mid, w.proj, n, 6144, H);
                activate<<<n * 12, 256, 0, s>>>(w.proj, w.aux);
                linear(at(k + "down"), w.aux, w.y, n, H, 3072);
            }
            TRY(reduce(n));
            grouped_conv<<<dim3(8, n), 256, 0, s>>>(w.y, base, w.small, w.x, 1);
        }
    }
    add_norm<<<n, 256, 0, s>>>(w.x, w.res, w.norm, param("dn"), false, true);
    TRY(head(w.norm, 7 * p.batch, true));
    linear(at("sel"), w.norm, w.mid, p.batch * 7, 256, H);
    TRY(reduce(0));
    if (!rank)
        selector<<<p.batch, 512, 0, s>>>(w.in, w.top, peer->w.top, w.mid, param("predecessor"),
                                         param("successor"), w.out);
    return status(cudaGetLastError());
}
} // namespace q4
