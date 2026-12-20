#include "kv_compress.cuh"
#include "engine.cuh"

namespace {
constexpr int D = 128, Warps = 8;
constexpr float Clip = 22.627416997969522f;
enum Mode { Target, Draft, PlainFP8, PlainBF16, PlainSplit };

__device__ inline size_t slot(const int *table, int j) {
    return size_t(table[j / 16]) * 16 + j % 16;
}
__device__ inline float clip_factor(float ss, float cap) {
    float len = ss > 0 ? ss * rsqrtf(ss) : 0.f;
    return fminf(1.f, cap / (len + 1.e-6f));
}
__global__ void target_store(bs_target_attn_t p) {
    int t = p.position ? *p.position : p.start;
    int row = blockIdx.x / 4, head = blockIdx.x % 4, c = threadIdx.x;
    int i = blockIdx.x * D + c;
    float k = ((const BF *)p.k)[i], v = ((const BF *)p.v)[i];
    float a = clip_factor(block_reduce(k * k), Clip);
    float b = rsqrtf(block_reduce(v * v) * (1.f / D) + 1.e-6f);
    Byte *dst = p.cache + (slot(p.table, t + row) * 4 + head) * 256;
    dst[c] = e4(k * a);
    dst[c + D] = e4(v * b);
}
__global__ void draft_store(const BF *k, const BF *v, BF *cache, const int *slots) {
    int pos = slots[blockIdx.x / 4];
    if (pos < 0) return;
    int i = blockIdx.x * D + threadIdx.x;
    BF *dst = cache + (size_t(pos) * 4 + blockIdx.x % 4) * 256 + threadIdx.x;
    dst[0] = k[i];
    dst[D] = v[i];
}

struct Attention {
    const BF *q;
    const void *keys, *values;
    const BF *tk, *tv;
    const int *table;
    BF *out;
    int start, rows, heads, kv, window;
    const int *position;
    const BF *rel, *gate, *sink, *qscale, *rscale, *proj;
    const int *batch_positions = nullptr, *sequences = nullptr;
    split_kv::Layout layout{};
    int first_head = 0;
};
struct Partial {
    float acc[D], max, sum;
};

template <Mode M>
__device__ inline void write_result(Attention a, int h, int c, float value, float lse) {
    int i = h * D + c;
    if constexpr (M == Target)
        value = (value * sigmoid(float(a.gate[i]))) * sigmoid(lse - float(a.sink[h]));
    a.out[i] = __float2bfloat16_rn(value);
}

// Each warp streams a disjoint subsequence of keys. Maintain a running
// max, denominator and four output coordinates per lane. Only the short
// distance projection is rounded to BF16 before the score addition.
template <Mode M, bool Split> __global__ void paged_attention(Attention a, Partial *partials) {
    int h = blockIdx.x, row = h / a.heads, head = h % a.heads, kv = head / (a.heads / a.kv);
    int start = a.position ? *a.position : a.start, t = start + row;
    if constexpr (M == Draft)
        if (a.batch_positions) {
            t = a.batch_positions[row];
            start = t - row % 8;
        }
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float q[4], acc[4] = {}, ss = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        int c = k * 32 + lane;
        q[k] = a.q[h * D + c];
        if constexpr (M == Target) {
            q[k] *= float(a.qscale[head * D + c]);
            ss = fmaf(q[k], q[k], ss);
        }
    }
    __shared__ float r[16];
    if constexpr (M == Target) {
        float tau = a.window ? 1.f : 1.f + .1f * logf(fmaxf((t + 1) / 8192.f, 1.f));
        float scale = clip_factor(warp_sum(ss), Clip);
#pragma unroll
        for (int k = 0; k < 4; k++)
            q[k] = bf(bf(q[k] * scale) * tau);
        if (!warp) {
            float v =
                lane < 16 ? float(a.rel[h * 16 + lane]) * float(a.rscale[head * 16 + lane]) : 0.f;
            float b = clip_factor(warp_sum(v * v), 8.f);
            if (lane < 16) r[lane] = bf(bf(v * b) * tau);
        }
        __syncthreads();
    }
    int left = M == Draft ? max(0, t - 2047) : a.window ? max(0, t + 1 - a.window) : 0;
    int end = M == Draft ? start + a.rows : t + 1;
    float peak = -CUDART_INF_F, sum = 0;
    for (int j = left + blockIdx.y * Warps + warp; j < end; j += Warps * gridDim.y) {
        const BF *kb = nullptr, *vb = nullptr;
        const Byte *ke = nullptr, *ve = nullptr;
        if constexpr (M == Draft) {
            if (j >= start) {
                size_t base = (((a.batch_positions ? row / 8 * 8 : 0) + j - start) * a.kv + kv) * D;
                kb = a.tk + base;
                vb = a.tv + base;
            } else {
                size_t token = a.sequences ? a.sequences[row] * ink::DraftRing + j % ink::DraftRing
                                           : slot(a.table, j);
                kb = (const BF *)a.keys + (token * a.kv + kv) * 256;
                vb = kb + D;
            }
        } else if constexpr (M == Target) {
            ke = (const Byte *)a.keys + (slot(a.table, j) * a.kv + kv) * 256;
            ve = ke + D;
        } else if constexpr (M == PlainSplit) {
            size_t token = a.layout.physical(a.table, j);
            ke = (const Byte *)a.keys + a.layout.offset(token, a.first_head + kv, false);
            ve = (const Byte *)a.keys + a.layout.offset(token, a.first_head + kv, true);
        } else {
            size_t base = (slot(a.table, j) * a.kv + kv) * D;
            if constexpr (M == PlainBF16) {
                kb = (const BF *)a.keys + base;
                vb = (const BF *)a.values + base;
            } else {
                ke = (const Byte *)a.keys + base;
                ve = (const Byte *)a.values + base;
            }
        }
        float dot = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int c = k * 32 + lane;
            float v;
            if constexpr (M == PlainSplit)
                v = a.layout.k.get(ke, c);
            else
                v = (M == Target || M == PlainFP8) ? from_e4(ke[c]) : float(kb[c]);
            dot = fmaf(q[k], v, dot);
        }
        float score = warp_sum(dot) * .08838834764831844f;
        if constexpr (M == Target) {
            int d = t - j;
            if (d < 1024) {
                float z = lane < 16 ? r[lane] * float(a.proj[lane * 1024 + d]) : 0.f;
                score += bf(warp_sum(z));
            }
        }
        float next = fmaxf(peak, score);
        float alpha = expf(peak - next), beta = expf(score - next);
        sum = fmaf(sum, alpha, beta);
        peak = next;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int c = k * 32 + lane;
            float v;
            if constexpr (M == PlainSplit)
                v = a.layout.v.get(ve, c);
            else
                v = (M == Target || M == PlainFP8) ? from_e4(ve[c]) : float(vb[c]);
            acc[k] = fmaf(v, beta, acc[k] * alpha);
        }
    }
    __shared__ Partial part[Warps];
#pragma unroll
    for (int k = 0; k < 4; k++)
        part[warp].acc[k * 32 + lane] = acc[k];
    if (!lane) {
        part[warp].max = peak;
        part[warp].sum = sum;
    }
    __syncthreads();
    int c = threadIdx.x;
    if (c >= D) return;
    peak = part[0].max;
    for (int i = 1; i < Warps; i++)
        peak = fmaxf(peak, part[i].max);
    float total = 0, value = 0;
#pragma unroll
    for (int i = 0; i < Warps; i++) {
        float factor = part[i].sum ? expf(part[i].max - peak) : 0.f;
        total += factor * part[i].sum;
        value += factor * part[i].acc[c];
    }
    if constexpr (Split) {
        auto &p = partials[h * gridDim.y + blockIdx.y];
        p.acc[c] = value;
        if (!c) {
            p.sum = total;
            p.max = peak;
        }
    } else
        write_result<M>(a, h, c, value / total, peak + logf(total));
}

template <Mode M> __global__ void merge_attention(Attention a, const Partial *parts, int splits) {
    int h = blockIdx.x, c = threadIdx.x;
    parts += h * splits;
    float peak = parts[0].max, total = 0, value = 0;
    for (int i = 1; i < splits; i++)
        peak = fmaxf(peak, parts[i].max);
    for (int i = 0; i < splits; i++) {
        float factor = parts[i].sum ? expf(parts[i].max - peak) : 0.f;
        total = fmaf(factor, parts[i].sum, total);
        value = fmaf(factor, parts[i].acc[c], value);
    }
    write_result<M>(a, h, c, value / total, peak + logf(total));
}
} // namespace

bs_status_t bs_target_attention(const bs_target_attn_t *p, void *s) {
    REQUIRE(p && p->q && p->r && p->gate && p->sink && p->k && p->v && p->q_scale && p->r_scale &&
            p->projection && p->cache && p->table && p->out && dims(p->rows, 12 * D) &&
            p->start >= 0 && p->start <= INT_MAX - p->rows &&
            (p->window == 0 || p->window == 1024));
    TRY(select_stream(s));
    Attention a{(const BF *)p->q,
                p->cache,
                nullptr,
                nullptr,
                nullptr,
                p->table,
                (BF *)p->out,
                p->start,
                p->rows,
                12,
                4,
                p->window,
                p->position,
                (const BF *)p->r,
                (const BF *)p->gate,
                (const BF *)p->sink,
                (const BF *)p->q_scale,
                (const BF *)p->r_scale,
                (const BF *)p->projection};
    int heads = p->rows * 12;
    // Striped decode splits keep long global contexts parallel. Launch
    // geometry stays fixed when replay advances the device-side position.
    int splits = p->window ? 9 : 32;
    Scratch scratch(s);
    if (p->rows <= 8) TRY(scratch.alloc(size_t(heads) * splits * sizeof(Partial)));
    target_store<<<p->rows * 4, D, 0, Stream(s)>>>(*p);
    if (p->rows <= 8) {
        paged_attention<Target, true>
            <<<dim3(heads, splits), Warps * 32, 0, Stream(s)>>>(a, (Partial *)scratch.p);
        merge_attention<Target><<<heads, D, 0, Stream(s)>>>(a, (Partial *)scratch.p, splits);
    } else
        paged_attention<Target, false><<<heads, Warps * 32, 0, Stream(s)>>>(a, nullptr);
    return status(cudaGetLastError());
}

bs_status_t bs_draft_store(const void *k, const void *v, void *cache, const int *slots, int rows,
                           void *s) {
    REQUIRE(k && v && cache && slots && dims(rows, 4 * D));
    TRY(select_stream(s));
    draft_store<<<rows * 4, D, 0, Stream(s)>>>((const BF *)k, (const BF *)v, (BF *)cache, slots);
    return status(cudaGetLastError());
}
bs_status_t bs_draft_attention(const void *q, const void *cache, const int *table, const void *tk,
                               const void *tv, void *out, int start, int rows, void *s) {
    REQUIRE(q && (!start || (cache && table)) && tk && tv && out && start >= 0 && rows > 0 &&
            rows <= 8 && start <= INT_MAX - rows);
    TRY(select_stream(s));
    Attention a{(const BF *)q,  cache, nullptr,   (const BF *)tk,
                (const BF *)tv, table, (BF *)out, start,
                rows,           16,    4,         2047};
    paged_attention<Draft, false><<<16 * rows, Warps * 32, 0, Stream(s)>>>(a, nullptr);
    return status(cudaGetLastError());
}

bs_status_t bs_paged_attention(bs_runtime_t *rt, const bs_kv_cache_t *c, const bs_tensor_t *q,
                               uint32_t seq_len, uint32_t window, bs_tensor_t *o, void *s) {
    split_kv::Layout layout;
    REQUIRE(split_kv::valid(rt, c, layout, seq_len) && tensor(q, 3, BS_DTYPE_BF16) &&
            tensor(o, 3, BS_DTYPE_BF16) && q->device == c->device && o->device == c->device &&
            q->shape[2] == D && !(q->shape[1] % c->kv_heads) &&
            q->shape[0] * q->shape[1] <= INT_MAX / D && seq_len >= q->shape[0] &&
            seq_len <= INT_MAX - 256 && window <= INT_MAX);
    for (int i = 0; i < 3; i++) REQUIRE(q->shape[i] == o->shape[i]);
    TRY(select_stream(s, c->device));
    int rows = q->shape[0], heads = q->shape[1], count = rows * heads;
    Attention a{(const BF *)q->data, c->data, nullptr, nullptr, nullptr, c->table, (BF *)o->data,
                int(seq_len) - rows, rows, heads, c->kv_heads, int(window)};
    a.layout = layout;
    a.first_head = c->first_head;
    Scratch scratch(s);
    if (rows <= 8) {
        int splits = min(32, div_up(int(window ? min(window, seq_len) : seq_len), 128));
        TRY(scratch.alloc(size_t(count) * splits * sizeof(Partial)));
        paged_attention<PlainSplit, true>
            <<<dim3(count, splits), Warps * 32, 0, Stream(s)>>>(a, (Partial *)scratch.p);
        merge_attention<PlainSplit><<<count, D, 0, Stream(s)>>>(a, (Partial *)scratch.p, splits);
    } else
        paged_attention<PlainSplit, false><<<count, Warps * 32, 0, Stream(s)>>>(a, nullptr);
    return status(cudaGetLastError());
}

bs_status_t bs_attention(bs_runtime_t *rt, const bs_tensor_t *q, const bs_tensor_t *k,
                         const bs_tensor_t *v, const int *table, uint32_t seq_len, uint32_t window,
                         bs_tensor_t *o, void *s) {
    REQUIRE(rt && table && tensor(q, 3, BS_DTYPE_BF16) && tensor(o, 3, BS_DTYPE_BF16) &&
            (tensor(k, 4, BS_DTYPE_BF16) || tensor(k, 4, BS_DTYPE_FP8_E4M3)) &&
            tensor(v, 4, k->dtype));
    REQUIRE(rt->rank(q->device) >= 0 && k->device == q->device && v->device == q->device &&
            o->device == q->device && k->shape[1] == 16 && k->shape[3] == D && q->shape[2] == D &&
            q->shape[1] % k->shape[2] == 0 && seq_len >= q->shape[0] && seq_len <= INT_MAX &&
            window <= INT_MAX && q->shape[0] * q->shape[1] <= INT_MAX / D);
    for (int i = 0; i < 3; i++)
        REQUIRE(q->shape[i] == o->shape[i]);
    for (int i = 0; i < 4; i++)
        REQUIRE(k->shape[i] == v->shape[i]);
    TRY(select_stream(s, q->device));
    int rows = q->shape[0], heads = q->shape[1];
    Attention a{
        (const BF *)q->data, k->data, v->data, nullptr,          nullptr,    table, (BF *)o->data,
        int(seq_len) - rows, rows,    heads,   int(k->shape[2]), int(window)};
    if (k->dtype == BS_DTYPE_BF16)
        paged_attention<PlainBF16, false><<<rows * heads, Warps * 32, 0, Stream(s)>>>(a, nullptr);
    else
        paged_attention<PlainFP8, false><<<rows * heads, Warps * 32, 0, Stream(s)>>>(a, nullptr);
    return status(cudaGetLastError());
}

#include "engine.cuh"
namespace ink {
namespace {
// The context ring keeps the window plus a whole unpublished block.
// The eight query keys live separately and never replace committed keys.
__global__ void append_context(InkInput *input, BF *cache, const BF *k, const BF *v) {
    int row = blockIdx.x / 4, h = blockIdx.x % 4, i = blockIdx.x * 128 + threadIdx.x;
    int pos = input->sequence[row] * DraftRing + input->positions[row] % DraftRing;
    BF *dst = cache + (pos * 4 + h) * 256 + threadIdx.x;
    dst[0] = k[i];
    dst[128] = v[i];
}
} // namespace
void draft_attention(Work &w, Cache &kv, int l, int m, Stream s) {
    auto cache = kv.draft + size_t(l) * kv.batch * DraftRing * 1024;
    Attention a{w.qkv, cache, nullptr, w.qkv + 2048 * m, w.qkv + 2560 * m, nullptr, w.attn, 0, 8,
                16,    4,     2047};
    a.batch_positions = w.in->positions;
    a.sequences = w.in->sequence;
    paged_attention<Draft, false><<<16 * m, Warps * 32, 0, s>>>(a, nullptr);
}
void append(Work &w, Cache &kv, int l, int m, Stream s) {
    auto cache = kv.draft + size_t(l) * kv.batch * DraftRing * 1024;
    append_context<<<4 * m, 128, 0, s>>>(w.in, cache, w.qkv, w.qkv + 512 * m);
}
} // namespace ink
