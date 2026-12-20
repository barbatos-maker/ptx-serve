#include "muse_glimmer.cuh"
namespace muse {
// BF16 projection and eager attention have observable BF16 rounding
// boundaries. In particular V uses FP32 split-K reduction.
bs_status_t bf_gemm(cublasLtHandle_t lt, Stream s, void *scratch, const BF *a, const BF *b, BF *y,
                    int n, int m, int k, bool trans, int batch) {
    struct Desc {
        cublasLtMatmulDesc_t op{};
        cublasLtMatmulPreference_t pref{};
        cublasLtMatrixLayout_t a{}, b{}, d{};
        ~Desc() {
            if (op)
                cublasLtMatmulDescDestroy(op);
            if (pref)
                cublasLtMatmulPreferenceDestroy(pref);
            if (a)
                cublasLtMatrixLayoutDestroy(a);
            if (b)
                cublasLtMatrixLayoutDestroy(b);
            if (d)
                cublasLtMatrixLayoutDestroy(d);
        }
    } l;
    constexpr size_t bytes = 8 << 20;
    auto ta = trans ? CUBLAS_OP_T : CUBLAS_OP_N;
    // Sharding the draft tap projection halves N. Preserve the original
    // K order even when a split-K heuristic is faster for the new width.
    uint32_t red = trans && k == H && n == H / 8 ? CUBLASLT_REDUCTION_SCHEME_NONE
                                                 : CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    if (cublasLtMatmulDescCreate(&l.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) ||
        cublasLtMatmulDescSetAttribute(l.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) ||
        cublasLtMatrixLayoutCreate(&l.a, CUDA_R_16BF, trans ? k : n, trans ? n : k,
                                   trans ? k : n) ||
        cublasLtMatrixLayoutCreate(&l.b, CUDA_R_16BF, k, m, k) ||
        cublasLtMatrixLayoutCreate(&l.d, CUDA_R_16BF, n, m, n) ||
        cublasLtMatmulPreferenceCreate(&l.pref) ||
        cublasLtMatmulPreferenceSetAttribute(l.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &bytes, sizeof(bytes)) ||
        cublasLtMatmulPreferenceSetAttribute(l.pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                             &red, sizeof(red)))
        return BS_CUDA_ERROR;
    if (batch > 1) {
        auto set = [&](cublasLtMatrixLayout_t x, int64_t stride) {
            return cublasLtMatrixLayoutSetAttribute(x, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch,
                                                    sizeof(batch)) ||
                   cublasLtMatrixLayoutSetAttribute(x, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                    &stride, sizeof(stride));
        };
        if (set(l.a, n * k) || set(l.b, k * m) || set(l.d, n * m))
            return BS_CUDA_ERROR;
    }
    float one = 1, zero = 0;
    cublasLtMatmulAlgo_t algo;
    // Preserve the CUDA 13.3 SM120 split-K reduction order for V. If a
    // future cuBLASLt retires either ID, use the normal FP32 heuristic.
    const bool pinned = k == H && n == D && trans && m != 2;
    if (pinned && cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF,
                                         CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, m == 1 ? 13 : 21,
                                         &algo) == CUBLAS_STATUS_SUCCESS) {
        auto set = [&](cublasLtMatmulAlgoConfigAttributes_t key, int value) {
            return cublasLtMatmulAlgoConfigSetAttribute(&algo, key, &value, sizeof(value));
        };
        if (m == 1) {
            if (set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, 75))
                return BS_UNSUPPORTED;
        } else {
            if (set(CUBLASLT_ALGO_CONFIG_TILE_ID,
                    m <= 16 ? CUBLASLT_MATMUL_TILE_16x16 : CUBLASLT_MATMUL_TILE_64x64) ||
                set(CUBLASLT_ALGO_CONFIG_STAGES_ID,
                    m <= 16 ? CUBLASLT_MATMUL_STAGES_128x2 : CUBLASLT_MATMUL_STAGES_32x6))
                return BS_UNSUPPORTED;
        }
        int splits = m == 1 ? 8 : m <= 16 || m > 96 ? 9 : 18;
        if (set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, splits) ||
            set(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, red))
            return BS_UNSUPPORTED;
    } else {
        cublasLtMatmulHeuristicResult_t h;
        int count = 0;
        if (cublasLtMatmulAlgoGetHeuristic(lt, l.op, l.a, l.b, l.d, l.d, l.pref, 1, &h, &count) ||
            !count || h.state != CUBLAS_STATUS_SUCCESS)
            return BS_CUDA_ERROR;
        algo = h.algo;
    }
    if (cublasLtMatmul(lt, l.op, &one, a, l.a, b, l.b, &zero, y, l.d, y, l.d, &algo, scratch, bytes,
                       s))
        return BS_CUDA_ERROR;
    return BS_OK;
}
} // namespace muse
namespace muse {
namespace {
__global__ void initialize(float2 *trig, int *table, int pages, int cap) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < pages)
        table[i] = i;
    if (i < cap * 64) {
        // Same phase construction as the FP32 outer product in the reference.
        float f = __frcp_rn(powf(500000.f, float(i % 64) / 64));
        float phase = float(i / 64) * f;
        // Position is bounded by 1048575. Reduce to the nearest quadrant
        // before evaluating sin/cos to avoid libdevice's
        // large-argument reduction (and its local-memory scratch).
        int q = __float2int_rn(phase * 0.63661977236758134f);
        double t = double(phase) - double(q) * 1.57079632679489661923;
        // The next terms are bounded by (pi/4)^14/14! < 4e-13.
        double z = -t * t, a0 = 1., b0 = 1.;
#pragma unroll
        for (int j = 6; j > 0; --j) {
            a0 = 1. + z * (1. / ((2 * j) * (2 * j + 1))) * a0;
            b0 = 1. + z * (1. / ((2 * j) * (2 * j - 1))) * b0;
        }
        float a = float(t * a0), b = float(b0);
        float c = (q & 1) ? -a : b;
        float s = (q & 1) ? b : a;
        trig[i] = {bf((q & 2) ? -c : c), bf((q & 2) ? -s : s)};
    }
}

__global__ void rotate_store(Step p, Cache cache, int layer, const BF *in, const BF *v,
                             const float2 *trig, BF *q, int *error) {
    int row = blockIdx.y, head = blockIdx.x, lane = threadIdx.x;
    int pos = p.pos(row);
    int stride = v ? Proj : QatProj;
    float x[4];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        x[j] = in[row * stride + head * D + 4 * lane + j];
        sum += x[j] * x[j];
    }
    float inv = rsqrtf(__fadd_rn(warp_sum(sum) * (1.f / D), 1e-5f));
#pragma unroll
    for (int j = 0; j < 4; j++) {
        x[j] = bf(x[j] * inv);
        if (head < 16)
            x[j] = bf(x[j] * 3.87f);
    }
    if (layer % 4 != 3) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 cs = trig[pos * 64 + (lane % 16) * 4 + j];
            float other = __shfl_xor_sync(0xffffffff, x[j], 16);
            x[j] = bf(bf(x[j] * cs.x) + bf((lane < 16 ? -other : other) * cs.y));
        }
    }
    if (head == 16) {
        float y[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
            y[j] = v ? v[row * D + lane * 4 + j] : in[row * stride + Q + D + lane * 4 + j];
        auto t = cache.slot(p.seq(row), layer, pos);
        split_kv::encode(cache.layout.k, cache.data + cache.layout.offset(t, 0, false), x, error);
        split_kv::encode(cache.layout.v, cache.data + cache.layout.offset(t, 0, true), y, error);
    } else {
#pragma unroll
        for (int j = 0; j < 4; j++)
            q[row * Q + head * D + lane * 4 + j] = __float2bfloat16_rn(x[j]);
    }
}

__device__ inline int start(Step p, int b, int layer) {
    return layer % 4 == 3 ? 0 : max(0, p.in->pos[b] - Window + 1);
}
// Gather the live pages once for all 16 heads. Zero the padded suffix so
// masked PV products never read unused memory (including stale NaNs).
template <bool Plain>
__global__ void gather(Step p, Cache cache, int layer, BF *keys, BF *values, int length) {
    int b = blockIdx.y;
    int i = blockIdx.x * 128 + threadIdx.x;
    constexpr int count = Plain ? 16 : 32;
    if (i >= length * count)
        return;
    int pos = start(p, b, layer) + i / count, c = (i % count) * (D / count);
    int j = (b * length + i / count) * D + c;
    bool valid = pos < p.in->pos[b] + p.width;
    auto t = valid ? cache.slot(p.in->seq[b], layer, pos) : 0;
    auto k = cache.data + cache.layout.offset(t, 0, false);
    auto v = cache.data + cache.layout.offset(t, 0, true);
    if constexpr (Plain) {
        *(uint4 *)(keys + j) = valid ? ((const uint4 *)k)[c / 8] : uint4{};
        *(uint4 *)(values + j) = valid ? ((const uint4 *)v)[c / 8] : uint4{};
    } else {
#pragma unroll
        for (int d = 0; d < 4; d++) {
            keys[j + d] = __float2bfloat16_rn(valid ? cache.layout.k.get(k, c + d) : 0.f);
            values[j + d] = __float2bfloat16_rn(valid ? cache.layout.v.get(v, c + d) : 0.f);
        }
    }
}

template <bool Short> __global__ void softmax(Step p, BF *scores, int layer, int length) {
    int head = Short ? blockIdx.x * 4 + threadIdx.x / 32 : blockIdx.x;
    int row = head / 16, b = row / p.width;
    int i = Short ? threadIdx.x % 32 : threadIdx.x;
    int stride = Short ? 32 : blockDim.x;
    int end = p.pos(row) + 1 - start(p, b, layer);
    int begin = layer % 4 == 3 ? 0 : max(0, end - Window);
    scores += head * length;
    float peak = -CUDART_INF_F;
    for (int j = begin + i; j < end; j += stride)
        peak = fmaxf(peak, bf(float(scores[j]) * 0.08838834764831845f));
    peak = Short ? warp_max(peak) : block_reduce<true>(peak);
    float sum = 0.f;
    for (int j = begin + i; j < end; j += stride)
        sum += expf(bf(float(scores[j]) * 0.08838834764831845f) - peak);
    sum = Short ? warp_sum(sum) : block_reduce(sum);
    for (int j = i; j < length; j += stride) {
        float y = (j >= begin && j < end)
                      ? expf(bf(float(scores[j]) * 0.08838834764831845f) - peak) / sum
                      : 0.f;
        scores[j] = __float2bfloat16_rn(y);
    }
}
// Global NoPE can outgrow the dense workspace. Process the live pages
// in order and rescale the old numerator and denominator at each tile.
// A query never visits speculative positions beyond its causal frontier.
__global__ void paged_attention(Step p, Cache cache, int layer, const BF *q, BF *out) {
    int head = blockIdx.x, row = head / 16, tid = threadIdx.x, lane = tid % 32;
    int end = p.pos(row) + 1, seq = p.seq(row);
    q += head * D;
    __shared__ float scores[256], partial[D];
    float peak = -CUDART_INF_F, den = 0.f, value = 0.f;
    for (int first = 0; first < end; first += 256) {
        int count = min(256, end - first);
        float high = peak;
        for (int i = tid / 32; i < count; i += 8) {
            auto t = cache.slot(seq, layer, first + i);
            auto k = cache.data + cache.layout.offset(t, 0, false);
            float dot = 0;
#pragma unroll
            for (int c = lane; c < D; c += 32)
                dot += float(q[c]) * bf(cache.layout.k.get(k, c));
            float score = bf(bf(warp_sum(dot)) * 0.08838834764831845f);
            if (!lane)
                scores[i] = score;
            high = fmaxf(high, score);
        }
        high = block_reduce<true>(high);
        float scale = expf(peak - high);
        float w = tid < count ? expf(scores[tid] - high) : 0.f;
        scores[tid] = w;
        peak = high;
        den = den * scale + block_reduce(w);
        value *= scale;
        for (int i = tid / D; i < count; i += 2) {
            auto t = cache.slot(seq, layer, first + i);
            auto v = cache.data + cache.layout.offset(t, 0, true);
            value += scores[i] * bf(cache.layout.v.get(v, tid % D));
        }
        __syncthreads();
    }
    if (tid >= D)
        partial[tid - D] = value;
    __syncthreads();
    if (tid < D)
        out[head * D + tid] = __float2bfloat16_rn((value + partial[tid]) / den);
}

// Tensor-core QK with the same fragments at every decode batch size.
__global__ void scores(Step p, const BF *keys, const BF *q, BF *prob, int length) {
    int row = blockIdx.y, lane = threadIdx.x % 32, col = blockIdx.x * 32 + threadIdx.x / 32 * 8;
    if (col >= length)
        return;
    auto x = (const unsigned *)(q + (row * 16 + lane / 4) * D + lane % 4 * 2);
    auto y =
        (const unsigned *)(keys + (row / p.width * length + col + lane / 4) * D + lane % 4 * 2);
    float4 z{};
#pragma unroll
    for (int t = 0; t < D / 2; t += 8)
        mma<BS_DTYPE_BF16>(z, {x[t], x[t + 4 * D], x[t + 4], x[t + 4 * D + 4]}, {y[t], y[t + 4]}, 0,
                           0);
    auto dst = (__nv_bfloat162 *)(prob + (row * 16 + lane / 4) * length + col + lane % 4 * 2);
    dst[0] = __floats2bfloat162_rn(z.x, z.y);
    dst[4 * length] = __floats2bfloat162_rn(z.z, z.w);
}

// Both single-token decode and speculative verification must apply PV
// in the same ascending K16 order. cuBLASLt may switch split-K with M.
__global__ void weighted(Step p, const BF *values, const BF *prob, BF *out, int length) {
    int row = blockIdx.y, lane = threadIdx.x, col = blockIdx.x * 8;
    auto v = values + row / p.width * length * D + col + lane / 4;
    auto a = prob + (row * 16 + lane / 4) * length + lane % 4 * 2;
    float4 z{};
#pragma unroll 4
    for (int j = 0; j < length; j += 16) {
        auto x = (const unsigned *)(a + j);
        auto b = v + (j + lane % 4 * 2) * D;
        unsigned lo = __bfloat16_as_ushort(b[0]) | (unsigned(__bfloat16_as_ushort(b[D])) << 16);
        unsigned hi =
            __bfloat16_as_ushort(b[8 * D]) | (unsigned(__bfloat16_as_ushort(b[9 * D])) << 16);
        mma<BS_DTYPE_BF16>(z, {x[0], x[4 * length], x[4], x[4 * length + 4]}, {lo, hi}, 0, 0);
    }
    auto dst = (__nv_bfloat162 *)(out + (row * 16 + lane / 4) * D + col + lane % 4 * 2);
    dst[0] = __floats2bfloat162_rn(z.x, z.y);
    dst[4 * D] = __floats2bfloat162_rn(z.z, z.w);
}
// For a short causal block, a CTA keeps the complete probability tile
// for sixteen Q heads on chip. Full softmax before BF16 rounding preserves
// the oracle's accumulation tree and the ascending K16 order of PV.
template <bool Plain>
__global__ void causal_tile(Step p, Cache cache, int layer, const BF *q, const BF *in, BF *out,
                            const Byte *future) {
    if (blockIdx.x >= p.rows()) {
        prefetch_weights(future, p.rows(), 2304 * KiB);
        return;
    }
    constexpr int Len = 384;
    // Skew each row by four words so a warp can read eight rows
    // of K16 fragments without shared-memory bank conflicts.
    constexpr int Pitch = Len + 8;
    __shared__ __align__(16) BF prob[16][Pitch];
    int row = blockIdx.x, tid = threadIdx.x;
    int lane = tid % 32, warp = tid / 32;
    int end = p.pos(row) + 1;
    int seq = p.seq(row);
    auto x = (const unsigned *)(q + (row * 16 + lane / 4) * D + lane % 4 * 2);
    // The identity page map stores 16 K rows followed by 16 V rows.
    auto kv = cache.data + cache.layout.offset(cache.slot(seq, layer, 0), 0, false);
    auto ptr_at = [&](int t, bool value) {
        return kv + (t + (t & ~15) + (value ? 16 : 0)) * (Plain ? 256 : 72);
    };
    auto read = [&](int t, int c, bool value) {
        const Byte *ptr = ptr_at(t, value);
        if constexpr (Plain)
            return ((const BF *)ptr)[c];
        auto side = value ? cache.layout.v : cache.layout.k;
        return __float2bfloat16_rn(side.get(ptr, c));
    };
#pragma unroll
    for (int tile = 0; tile < Len; tile += 128) {
        int col = tile + warp * 8;
        if (col >= end)
            break;
        float4 z{};
        int pos = col + lane / 4;
        auto y = ptr_at(min(pos, end - 1), false);
        auto load = [&](int c) {
            if constexpr (Plain)
                return ((const unsigned *)y)[c / 2];
            auto h = __floats2bfloat162_rn(cache.layout.k.get(y, c), cache.layout.k.get(y, c + 1));
            return __bfloat16_as_ushort(h.x) | (unsigned(__bfloat16_as_ushort(h.y)) << 16);
        };
#pragma unroll
        for (int i = 0; i < D / 2; i += 8) {
            int c = 2 * (i + lane % 4);
            mma<BS_DTYPE_BF16>(z, {x[i], x[i + 4 * D], x[i + 4], x[i + 4 * D + 4]},
                               {load(c), load(c + 8)}, 0, 0);
        }
        auto dst = (__nv_bfloat162 *)&prob[lane / 4][col + lane % 4 * 2];
        dst[0] = __floats2bfloat162_rn(z.x, z.y);
        dst[4 * Pitch] = __floats2bfloat162_rn(z.z, z.w);
    }
    __syncthreads();
    float values[Len / 32], high = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < Len / 32; i++) {
        int index = lane + i * 32;
        float val =
            index < end ? bf(float(prob[warp][index]) * 0.08838834764831845f) : -CUDART_INF_F;
        values[i] = val;
        high = fmaxf(high, val);
    }
    high = warp_max(high);
    float sum = 0;
#pragma unroll
    for (int i = 0; i < Len / 32; i++) {
        values[i] = expf(values[i] - high);
        sum += values[i];
    }
    sum = warp_sum(sum);
#pragma unroll
    for (int i = 0; i < Len / 32; i++)
        prob[warp][lane + i * 32] = __float2bfloat16_rn(values[i] / sum);
    __syncthreads();
    float4 z{};
    int col = warp * 8;
    auto vpair = [&](int t) {
        int c = col + lane / 4;
        return __bfloat16_as_ushort(read(t, c, true)) |
               (unsigned(__bfloat16_as_ushort(read(t + 1, c, true))) << 16);
    };
#pragma unroll 4
    for (int i = 0; i < end; i += 16) {
        auto a = (const unsigned *)&prob[lane / 4][i + lane % 4 * 2];
        int t = i + lane % 4 * 2;
        unsigned lo = vpair(t), hi = vpair(t + 8);
        if (i + 16 > end) {
            if (t >= end)
                lo = 0;
            if (t + 1 >= end)
                lo &= 0xffff;
            if (t + 8 >= end)
                hi = 0;
            if (t + 9 >= end)
                hi &= 0xffff;
        }
        mma<BS_DTYPE_BF16>(z, {a[0], a[4 * Pitch], a[4], a[4 * Pitch + 4]}, {lo, hi}, 0, 0);
    }
    auto gated = [&](int head, float u, float v) {
        int i = head * D + col + lane % 4 * 2;
        auto g = in + row * QatProj + QatProj - Q + i;
        int at = row * Q / 2 + i / 2;
        if (p.width == Block) {
            int j = (row / 8 * (Q / 32) + i / 32) * 32 + row % 8 * 4 + i % 8 / 2;
            at = 4 * j + i % 32 / 8;
        }
        ((__nv_bfloat162 *)out)[at] =
            __floats2bfloat162_rn(bf(u) * bf(sigmoid(g[0])), bf(v) * bf(sigmoid(g[1])));
    };
    gated(lane / 4, z.x, z.y);
    gated(lane / 4 + 8, z.z, z.w);
}

__global__ void output_gate(BF *x, const BF *in, int stride) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float gate = in[i / Q * stride + stride - Q + i % Q];
    x[i] = __float2bfloat16_rn(float(x[i]) * bf(sigmoid(gate)));
}
} // namespace
void init_cache(Rank &r) {
    auto c = r.cache;
    int pages = c.pages;
    initialize<<<div_up(r.swa.pages, 256), 256, 0, r.s>>>(nullptr, r.swa.table, r.swa.pages, 0);
    initialize<<<div_up(std::max(pages, c.cap * 64), 256), 256, 0, r.s>>>(r.w.trig, c.table, pages,
                                                                          c.cap);
}
// Draft tensors are [batch, four local KV heads, 16 tokens, four
// query heads, D]. Map each group of 64 queries onto four dense
// 16-row fragments. Preserve the reference HMMA order at TP=2.
void Rank::draft_gqa(bool pv, int batch, int length) {
    Step group{nullptr, batch * 4, 4, length, 0};
    if (pv)
        weighted<<<dim3(16, group.rows()), 32, 0, s>>>(group, w.act, w.prob, w.queries, length);
    else
        scores<<<dim3(div_up(length, 32), group.rows()), 128, 0, s>>>(group, w.tiles, w.x, w.prob,
                                                                      length);
}
bs_status_t Rank::attention(Step p, int layer) {
    tiled_attention = false;
    auto &store = layer % 4 == 3 ? cache : swa;
    int length = layer % 4 == 3 ? p.pitch : std::min(p.pitch, Window + p.width - 1);
    rotate_store<<<dim3(17, p.rows()), 32, 0, s>>>(p, store, layer, w.qkg, qat ? nullptr : w.v,
                                                   w.trig, w.queries, w.error);
    if (length > DenseLimit) {
        paged_attention<<<p.rows() * 16, 256, 0, s>>>(p, store, layer, w.queries, w.act);
        output_gate<<<p.rows() * Q / 256, 256, 0, s>>>(w.act, w.qkg, qat ? QatProj : Proj);
        return status(cudaGetLastError());
    }
    bool fixed = qat && (p.width == 1 || p.mode >= 2);
    if (fixed)
        length = div_up(length, 16) * 16;
    auto kv = store.layout;
    if (fixed && kv.page_shift == 4 && length <= 384 && p.batch == 1 && kv.k.dtype == kv.v.dtype &&
        (kv.k.dtype == BS_KV_BF16 || kv.k.dtype == BS_KV_NVFP4)) {
        tiled_attention = p.width == Block;
        BF *dest = tiled_attention ? w.tiles : w.act;
        if (kv.k.dtype == BS_KV_BF16)
            causal_tile<true>
                <<<Sms, 512, 0, s>>>(p, store, layer, w.queries, w.qkg, dest, layers[layer].o.w);
        else
            causal_tile<false>
                <<<Sms, 512, 0, s>>>(p, store, layer, w.queries, w.qkg, dest, layers[layer].o.w);
        return status(cudaGetLastError());
    }
    if (kv.k.dtype == BS_KV_BF16 && kv.v.dtype == BS_KV_BF16)
        gather<true><<<dim3(div_up(length, 8), p.batch), 128, 0, s>>>(p, store, layer, w.keys,
                                                                      w.values, length);
    else
        gather<false><<<dim3(div_up(length, 4), p.batch), 128, 0, s>>>(p, store, layer, w.keys,
                                                                       w.values, length);
    if (fixed)
        scores<<<dim3(div_up(length, 32), p.rows()), 128, 0, s>>>(p, w.keys, w.queries, w.prob,
                                                                  length);
    else
        TRY(bf_gemm(rt->lt[id], s, w.workspace, w.keys, w.queries, w.prob, length, p.width * 16, D,
                    true, p.batch));
    if (length <= 1024)
        softmax<true><<<p.rows() * 4, 128, 0, s>>>(p, w.prob, layer, length);
    else
        softmax<false><<<p.rows() * 16, 256, 0, s>>>(p, w.prob, layer, length);
    if (fixed)
        weighted<<<dim3(16, p.rows()), 32, 0, s>>>(p, w.values, w.prob, w.act, length);
    else
        TRY(bf_gemm(rt->lt[id], s, w.workspace, w.values, w.prob, w.act, D, p.width * 16, length,
                    false, p.batch));
    output_gate<<<p.rows() * Q / 256, 256, 0, s>>>(w.act, w.qkg, qat ? QatProj : Proj);
    return status(cudaGetLastError());
}
} // namespace muse
