#include "engine.cuh"
#include "linear.cuh"

namespace {
constexpr int H = 2304;
__device__ inline float rms(float sum, int width) { return rsqrtf(fmaf(sum, 1.f / width, 1.e-6f)); }
template <class T>
__global__ void norm(const T *x, const BF *gamma, BF *res, BF *out, int width, bool draft) {
    int base = blockIdx.x * width;
    float ss = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = float(x[base + i]) + (res ? float(res[base + i]) : 0.f);
        ss = fmaf(v, v, ss);
    }
    float a = rms(block_reduce(ss), width);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = float(x[base + i]) + (res ? float(res[base + i]) : 0.f);
        if (res) res[base + i] = __float2bfloat16_rn(v);
        float z = v * a;
        out[base + i] = __float2bfloat16_rn((draft ? bf(z) : z) * (gamma ? float(gamma[i]) : 1.f));
    }
}
__global__ void softcap(float *logits, int n, int stride, int valid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) logits[i] = (i % stride < valid) ? 30.f * tanhf(logits[i] / 30.f) : -CUDART_INF_F;
}
__global__ void rope(BF *x, const int *positions, int heads) {
    int j = threadIdx.x;
    x += blockIdx.x * 128;
    float theta = positions[blockIdx.x / heads] * float(pow(10000., -double(j) / 64.));
    // Reduce the FP32 angle to [-pi/4,pi/4] in registers. The general
    // libdevice trig slow path needs a local-memory Payne-Hanek table.
    int quadrant = __double2int_rn(double(theta) * 0.63661977236758134308);
    float angle = float(fma(double(quadrant), -1.57079632679489661923, double(theta)));
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    float s = bf((quadrant & 2 ? -1.f : 1.f) * (quadrant & 1 ? cs : sn));
    float c = bf(((quadrant + 1) & 2 ? -1.f : 1.f) * (quadrant & 1 ? sn : cs));
    float l = x[j], h = x[j + 64];
    x[j] = __float2bfloat16_rn(l * c - h * s);
    x[j + 64] = __float2bfloat16_rn(h * c + l * s);
}
__global__ void swiglu(const BF *x, BF *out, int n, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int j = i + i / width * width;
        float g = x[j];
        out[i] = __float2bfloat16_rn(g * sigmoid(g) * float(x[j + width]));
    }
}

__device__ inline float source(const BF *stack, const float *last, int depth, int j, int rows,
                               int i) {
    return last && j == depth - 1 ? last[i] : float(stack[j * rows * H + i]);
}
#include "mix.cuh"
__global__ void attn_res(const BF *stack, const float *last, const float *q, float *out, int rows,
                         int depth) {
    __shared__ float a[5], logit[5], factor[5], inv;
    int t = threadIdx.x, base = blockIdx.x % rows * H;
    q += blockIdx.x / rows * H;
    for (int j = 0; j < depth; j++) {
        float ss = 0, dot = 0;
        for (int i = t; i < 2048; i += 1024) {
            float x = source(stack, last, depth, j, rows, base + i);
            ss = fmaf(x, x, ss);
            dot = fmaf(x, q[i] * (1.f / 48), dot);
        }
        // Small batches reduce the 256-channel tail separately.
        if (gridDim.x <= 256) {
            ss = block_reduce(ss);
            dot = block_reduce(dot);
            float x = t < 256 ? source(stack, last, depth, j, rows, base + 2048 + t) : 0.f;
            float y = t < 256 ? q[2048 + t] * (1.f / 48) : 0.f;
            ss += block_reduce(x * x);
            dot += block_reduce(x * y);
        } else {
            if (t < 256) {
                float x = source(stack, last, depth, j, rows, base + 2048 + t);
                ss = fmaf(x, x, ss);
                dot = fmaf(x, q[2048 + t] * (1.f / 48), dot);
            }
            ss = block_reduce(ss);
            dot = block_reduce(dot);
        }
        if (!t) {
            a[j] = rms(ss, H);
            logit[j] = a[j] * dot;
        }
    }
    if (!t) {
        float peak = logit[0], sum = 0;
        for (int j = 1; j < depth; j++)
            peak = fmaxf(peak, logit[j]);
        for (int j = 0; j < depth; j++) {
            float e = expf(logit[j] - peak);
            sum += e;
            factor[j] = e * a[j];
        }
        inv = 1.f / sum;
    }
    __syncthreads();
    for (int i = t; i < H; i += 1024) {
        float y = 0;
        for (int j = 0; j < depth; j++)
            y = fmaf(factor[j], source(stack, last, depth, j, rows, base + i), y);
        out[blockIdx.x * H + i] = y * inv;
    }
}

__global__ void controller_input(const float *dst, const float *message, BF *pair) {
    int row = blockIdx.x / 2;
    auto x = ((blockIdx.x % 2) ? message : dst) + row * H;
    float ss = 0;
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        ss = fmaf(x[i], x[i], ss);
    float a = rms(block_reduce(ss), H);
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        pair[blockIdx.x * H + i] = __float2bfloat16_rn(x[i] * a);
}

__global__ void controller_blend(const float *dst, const float *message, const BF *h,
                                 const BF *gain, const BF *forget, const BF *gamma, BF *out) {
    __shared__ float y[H];
    int row = blockIdx.x;
    float ss = 0;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float g = 0, f = 0;
#pragma unroll 4
        for (int j = 0; j < 64; j++) {
            float v = h[row * 64 + j];
            g = fmaf(v, float(gain[i * 64 + j]), g);
            f = fmaf(v, float(forget[i * 64 + j]), f);
        }
        int k = row * H + i;
        float z = (1.f - tanhf(f)) * dst[k] + tanhf(g) * message[k];
        y[i] = z;
        ss = fmaf(z, z, ss);
    }
    float a = rms(block_reduce(ss), H);
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        out[row * H + i] = __float2bfloat16_rn(y[i] * a * float(gamma[i]));
}

template <bool Dynamic>
__global__ void short_conv(const BF *x, const BF *history, const BF *weights, const BF *delta,
                           BF *out, int n, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i % width;
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int k = i - (Dynamic ? j : 3 - j) * width;
        float v = k < 0 ? float(history[k + 3 * width]) : float(x[k]);
        float w = Dynamic ? float(weights[j * width + c]) + float(delta[(i / 128) * 4 + j])
                          : float(weights[c * 4 + j]);
        sum = fmaf(w, v, sum);
    }
    out[i] = __float2bfloat16_rn((sum + float(x[i])) / (Dynamic ? 3.f : sqrtf(5.f)));
}

__global__ void commit(BF *history, const BF *x, int committed, int width) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    // Old sources are strictly later rows, so forward copy is overlap safe.
    for (int j = 0; j < 3; j++) {
        int k = committed + j - 3;
        history[j * width + c] = k < 0 ? history[(k + 3) * width + c] : x[k * width + c];
    }
}

__global__ void draft_conv(const BF *x, const BF *base, const BF *delta, BF *out, int n, int width,
                           int side) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i % width, r = i / width;
    float y = 0;
    for (int j = 0; j <= int((r % 8) != 0); j++) {
        int tap = 2 * side + j;
        float w =
            float(base[tap * width + c]) + float(delta[(r * 4 + tap) * (width / 16) + c / 16]);
        y = fmaf(w, float(x[i - j * width]), y);
    }
    out[i] = __float2bfloat16_rn(y);
}
} // namespace

bs_status_t bs_rms_norm(const void *x, bs_dtype_t dtype, const void *gamma, void *res, void *out,
                        int rows, int width, int draft, void *s) {
    REQUIRE(x && out && dims(rows, width) && (!res || (draft && res != out)));
    TRY(select_stream(s));
    if (model_scratch && !draft && width == H && gamma) {
        if (dtype == BS_DTYPE_BF16)
            target_norm<<<rows, 256, 0, Stream(s)>>>((const BF *)x, (const BF *)gamma, (BF *)out);
        else
            target_norm<<<rows, 256, 0, Stream(s)>>>((const float *)x, (const BF *)gamma,
                                                     (BF *)out);
        return status(cudaGetLastError());
    }
    if (dtype == BS_DTYPE_BF16)
        norm<<<rows, 256, 0, Stream(s)>>>((const BF *)x, (const BF *)gamma, (BF *)res, (BF *)out,
                                          width, draft);
    else if (dtype == BS_DTYPE_F32)
        norm<<<rows, 256, 0, Stream(s)>>>((const float *)x, (const BF *)gamma, (BF *)res, (BF *)out,
                                          width, draft);
    else
        return BS_INVALID_ARGUMENT;
    return status(cudaGetLastError());
}
bs_status_t bs_softcap(float *logits, int rows, int stride, int valid, void *s) {
    REQUIRE(logits && dims(rows, stride) && valid > 0 && valid <= stride);
    TRY(select_stream(s));
    softcap<<<div_up(rows * stride, 256), 256, 0, Stream(s)>>>(logits, rows * stride, stride,
                                                               valid);
    return status(cudaGetLastError());
}
bs_status_t bs_rope(void *x, const int *positions, int rows, int heads, void *s) {
    REQUIRE(x && positions && dims(rows, heads) && dims(rows * heads, 128));
    TRY(select_stream(s));
    rope<<<rows * heads, 64, 0, Stream(s)>>>((BF *)x, positions, heads);
    return status(cudaGetLastError());
}
bs_status_t bs_swiglu(const void *x, void *out, int rows, int width, void *s) {
    REQUIRE(x && out && dims(rows, width) && dims(rows * width, 2));
    TRY(select_stream(s));
    swiglu<<<div_up(rows * width, 256), 256, 0, Stream(s)>>>((const BF *)x, (BF *)out, rows * width,
                                                             width);
    return status(cudaGetLastError());
}
bs_status_t bs_attn_res(const void *sources, const float *last, const float *q, float *out,
                        int rows, int depth, int count, void *s) {
    REQUIRE(sources && q && out && depth > 0 && depth <= 5 && dims(rows, H) &&
            dims(rows * H, depth) && dims(rows * H, count));
    TRY(select_stream(s));
    if (model_scratch && depth >= 2 && rows * count <= 256) {
#define RUN(D)                                                                                     \
    case D:                                                                                        \
        mix_row<D><<<rows * count, 256, 0, Stream(s)>>>((const BF *)sources, last, q, out, rows);  \
        break
        switch (depth) {
            RUN(2);
            RUN(3);
            RUN(4);
            RUN(5);
        }
#undef RUN
        return status(cudaGetLastError());
    }
    attn_res<<<rows * count, 1024, 0, Stream(s)>>>((const BF *)sources, last, q, out, rows, depth);
    return status(cudaGetLastError());
}
bs_status_t bs_loop_controller(const float *dst, const float *message, const void *down,
                               const void *gain, const void *forget, const void *gamma, void *out,
                               int rows, int pass, void *s) {
    REQUIRE(dst && gamma && out && dims(rows, 2 * H) && pass >= 0 && pass <= 2);
    if (!pass) return bs_rms_norm(dst, BS_DTYPE_F32, gamma, nullptr, out, rows, H, 0, s);
    REQUIRE(message && down && gain && forget);
    TRY(select_stream(s));
    Scratch scratch(s);
    TRY(scratch.alloc(size_t(rows) * (2 * H + 64) * sizeof(BF)));
    BF *pair = (BF *)scratch.p, *h = pair + rows * 2 * H;
    controller_input<<<rows * 2, 256, 0, Stream(s)>>>(dst, message, pair);
    dense_decode((const BF *)down, pair, h, false, rows, 64, 2 * H, Stream(s));
    controller_blend<<<rows, 256, 0, Stream(s)>>>(dst, message, h, (const BF *)gain,
                                                  (const BF *)forget, (const BF *)gamma, (BF *)out);
    return status(cudaGetLastError());
}
bs_status_t bs_short_conv(const void *x, const void *history, const void *weights,
                          const void *delta, void *out, int rows, int width, void *s) {
    REQUIRE(x && history && weights && out && out != x && out != history && dims(rows, width) &&
            dims(width, 4) && (!delta || width % 128 == 0));
    TRY(select_stream(s));
    int n = rows * width;
    if (delta)
        short_conv<true><<<div_up(n, 256), 256, 0, Stream(s)>>>(
            (const BF *)x, (const BF *)history, (const BF *)weights, (const BF *)delta, (BF *)out,
            n, width);
    else
        short_conv<false><<<div_up(n, 256), 256, 0, Stream(s)>>>(
            (const BF *)x, (const BF *)history, (const BF *)weights, nullptr, (BF *)out, n, width);
    return status(cudaGetLastError());
}
bs_status_t bs_history_commit(void *history, const void *x, int committed, int width, void *s) {
    REQUIRE(x && history && committed >= 0 && dims(width, 3) &&
            (!committed || dims(committed, width)));
    TRY(select_stream(s));
    if (committed)
        commit<<<div_up(width, 256), 256, 0, Stream(s)>>>((BF *)history, (const BF *)x, committed,
                                                          width);
    return status(cudaGetLastError());
}
bs_status_t bs_draft_conv(const void *x, const void *base, const void *delta, void *out, int rows,
                          int width, int side, void *s) {
    REQUIRE(x && base && delta && out && x != out && dims(rows, width) && width % 16 == 0 &&
            dims(width, 4) && (side == 0 || side == 1));
    TRY(select_stream(s));
    draft_conv<<<div_up(rows * width, 256), 256, 0, Stream(s)>>>(
        (const BF *)x, (const BF *)base, (const BF *)delta, (BF *)out, rows * width, width, side);
    return status(cudaGetLastError());
}

namespace {
__global__ void embedding(const int *ids, const BF *weights, int first, int count, BF *out) {
    unsigned id = unsigned(ids[blockIdx.x]) - unsigned(first);
    for (int j = threadIdx.x; j < H; j += blockDim.x)
        out[blockIdx.x * H + j] =
            id < unsigned(count) ? weights[id * H + j] : __float2bfloat16_rn(0.f);
}
__global__ void residual_start(const BF *partial, const BF *a, float *r0) {
    int i = blockIdx.x * 256 + threadIdx.x;
    r0[i] = (partial ? float(partial[i]) : 0.f) + float(a[i]);
}
__global__ void residual_finish(const float *r0, const BF *m, BF *partial) {
    int i = blockIdx.x * 256 + threadIdx.x;
    partial[i] = __float2bfloat16_rn(r0[i] + float(m[i]));
}
} // namespace

bs_status_t bs_embedding(const int *ids, const void *weights, int first, int count, void *out,
                         int rows, void *s) {
    REQUIRE(ids && weights && out && first >= 0 && dims(count, H) && dims(rows, H));
    TRY(select_stream(s));
    embedding<<<rows, 256, 0, Stream(s)>>>(ids, (const BF *)weights, first, count, (BF *)out);
    return status(cudaGetLastError());
}
bs_status_t bs_residual_start(const void *partial, const void *attention, float *r0, int rows,
                              void *s) {
    REQUIRE(attention && r0 && dims(rows, H));
    TRY(select_stream(s));
    residual_start<<<rows *(H / 256), 256, 0, Stream(s)>>>((const BF *)partial,
                                                           (const BF *)attention, r0);
    return status(cudaGetLastError());
}
bs_status_t bs_residual_finish(const float *r0, const void *mlp, void *partial, int rows, void *s) {
    REQUIRE(r0 && mlp && partial && dims(rows, H));
    TRY(select_stream(s));
    residual_finish<<<rows *(H / 256), 256, 0, Stream(s)>>>(r0, (const BF *)mlp, (BF *)partial);
    return status(cudaGetLastError());
}

void bank_mix(const BF *stack, const float *q, const float *kv, float *out, int rows, Stream s) {
    mix_row<2><<<4 * rows, 256, 0, s>>>(stack, nullptr, q, out, rows, kv);
}
void norm_mix(const BF *stack, const float *last, const float *q, BF *out, int m, int depth,
              int streams, const BF *w0, const BF *w1, const BF *w2, Stream s) {
#define MIX(D)                                                                                     \
    case D:                                                                                        \
        mix_row<D, true>                                                                           \
            <<<streams * m, 256, 0, s>>>(stack, last, q, nullptr, m, nullptr, out, w0, w1, w2);    \
        break
    switch (depth) {
        MIX(2);
        MIX(3);
        MIX(4);
        MIX(5);
    }
#undef MIX
}

void mix_controller(const BF *stack, const float *last, const float *q, float *dst, int depth,
                    const BF *bank, const float *u, const float *kv, float *msg, BF *pair,
                    int count, Stream s, WeightPrefetch next) {
    int work = last ? 1 : 4 + count;
#define MIX(D)                                                                                     \
    case D:                                                                                        \
        controller_mix<D><<<work + next.blocks(), 256, 0, s>>>(stack, last, q, dst, bank, u, kv,   \
                                                               msg, pair, work, next);             \
        break
    switch (depth) {
        MIX(2);
        MIX(3);
        MIX(4);
    }
#undef MIX
}
