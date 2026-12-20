#include "linear.cuh"
#include "inkling2.h"

#include "selector_rng.cuh"
namespace {
using Choice = bs_candidate_t;
__device__ inline Choice better(Choice x, Choice y) {
    return y.score > x.score || (y.score == x.score && y.id < x.id) ? y : x;
}
__device__ inline Choice warp_best(Choice x) {
#pragma unroll
    for (int d = 16; d; d /= 2) {
        Choice y{__shfl_xor_sync(0xffffffff, x.score, d), __shfl_xor_sync(0xffffffff, x.id, d)};
        x = better(x, y);
    }
    return x;
}

// First take top-16 in each disjoint interval, then merge. Padding never
// enters the candidate set, even when its raw unary exceeds every valid one.
template <bool Merge>
__global__ void top16(bs_selector_t p, Choice *partial, int chunks, Choice *shard = nullptr,
                      int offset = 0) {
    __shared__ Choice winners[8];
    int row = blockIdx.y, chunk = blockIdx.x, t = threadIdx.x;
    int first = Merge ? 0 : chunk * 2048, end = Merge ? chunks * 16 : min(first + 2048, p.valid);
    Choice previous{CUDART_INF_F, -1};
    for (int k = 0; k < 16; k++) {
        Choice best{-CUDART_INF_F, INT_MAX};
        for (int i = first + t; i < end; i += 256) {
            Choice v = Merge ? partial[row * chunks * 16 + i]
                             : Choice{p.logits[row * p.stride + i], i + offset};
            if constexpr (Merge)
                if (!shard && unsigned(v.id) >= unsigned(p.valid)) continue;
            if (v.score < previous.score || (v.score == previous.score && v.id > previous.id))
                best = better(best, v);
        }
        best = warp_best(best);
        __syncthreads();
        if (!(t % 32)) winners[t / 32] = best;
        __syncthreads();
        previous = warp_best(winners[t % 8]);
        if (!t) {
            if constexpr (Merge) {
                if (shard)
                    shard[row * 16 + k] = previous;
                else {
                    p.ids[row * 16 + k] = previous.id == INT_MAX ? 0 : previous.id;
                    p.unary[row * 16 + k] = previous.score;
                }
            } else
                partial[(row * chunks + chunk) * 16 + k] = previous;
        }
    }
}

// Raw shared Muse head. Keep the eight unary scores per thread in
// registers across all sixteen rounds rather than staging full FP32 logits.
__global__ void raw_top16(const BF *raw, int width, int offset, Choice *partial, int *error) {
    __shared__ Choice winners[8];
    int t = threadIdx.x, first = blockIdx.x * 2048 + t;
    float scores[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int id = first + j * 256;
        float v = id < width ? float(raw[blockIdx.y * width + id]) : -CUDART_INF_F;
        if (id < width && !isfinite(v)) {
            atomicExch(error, BS_CUDA_ERROR);
            v = 0;
        }
        scores[j] = v;
    }
    partial += (blockIdx.y * gridDim.x + blockIdx.x) * 16;
    auto reduce = [](Choice v) {
        float high = warp_max(v.score);
        return Choice{high, __reduce_min_sync(0xffffffff, v.score == high ? v.id : INT_MAX)};
    };
#pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        Choice best{-CUDART_INF_F, INT_MAX};
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (scores[j] > best.score)
                best = {scores[j], first + j * 256 + offset};
        best = reduce(best);
        __syncthreads();
        if (!(t % 32))
            winners[t / 32] = best;
        __syncthreads();
        best = reduce(winners[t % 8]);
        if (!t)
            partial[k] = best;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (best.id == first + j * 256 + offset)
                scores[j] = -CUDART_INF_F;
    }
}

__global__ void correct(bs_selector_t p, const BF *z, const InkInput *input = nullptr) {
    if (input) {
        int batch = blockIdx.y;
        p.anchor = input->ids[batch * 8];
        p.ids += batch * 112;
        p.unary += batch * 112;
        p.scores += batch * 7 * 256;
        z += batch * 7 * 256;
    }
    int i = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int step = i / 256, prev = i / 16 % 16, c = i % 16;
    int pred = step ? p.ids[(step - 1) * 16 + prev] : min(max(p.anchor, 0), 201023);
    int succ = p.ids[step * 16 + c];
    const BF *a = (const BF *)p.predecessor + pred * 256;
    const BF *b = (const BF *)p.successor + succ * 256;
    float dot = 0;
#pragma unroll
    for (int j = lane; j < 256; j += 32)
        dot = fmaf(bf(float(a[j]) * float(z[step * 256 + j])), float(b[j]), dot);
    dot = warp_sum(dot);
    if (!lane) p.scores[i] = 30.f * tanhf((p.unary[step * 16 + c] + dot) / 30.f);
}

using selector_rng::gumbel;
__global__ void walk(bs_selector_t p, InkInput *input = nullptr) {
    if (input) {
        int row = blockIdx.x * 8;
        p.ids += blockIdx.x * 112;
        p.used += blockIdx.x * 112;
        p.scores += blockIdx.x * 7 * 256;
        p.proposals += blockIdx.x * 7;
        p.start = input->positions[row];
        p.temperature = input->temperature;
        p.seed = input->seed + row / 8;
    }
    int c = threadIdx.x, prev = 0;
    for (int step = 0; step < 7; step++) {
        int i = step * 16 + c;
        float score = -CUDART_INF_F;
        if (c < 16) {
            score = p.scores[(step * 16 + prev) * 16 + c];
            p.used[i] = score;
            if (p.temperature > 0)
                score =
                    score / p.temperature + gumbel(p.seed ^ (uint64_t(step) << 32),
                                                   unsigned(p.start) + step + (1u << 30), p.ids[i]);
        }
        prev = warp_best({score, c}).id;
        if (!c) {
            p.proposals[step] = p.ids[step * 16 + prev];
            if (input) input->ids[blockIdx.x * 8 + 1 + step] = p.proposals[step];
        }
    }
}

__global__ void gather(const Choice *left, const Choice *right, Choice *out) {
    int i = threadIdx.x;
    out[blockIdx.x * 32 + i] = (i < 16 ? left : right)[blockIdx.x * 16 + i % 16];
}

bs_status_t select_impl(const bs_selector_t *p, const Choice *left, const Choice *right, void *s) {
    REQUIRE(p && p->hidden && p->projection && p->predecessor && p->successor && p->ids &&
            p->unary && p->scores && p->used && p->proposals && p->valid >= 16 &&
            p->valid <= 200058 && p->temperature >= 0 && isfinite(p->temperature) && p->start >= 0);
    REQUIRE(left || (p->logits && p->stride >= p->valid && dims(7, p->stride)));
    TRY(select_stream(s));
    int chunks = left ? 2 : div_up(p->valid, 2048);
    Scratch scratch(s);
    TRY(scratch.alloc(7 * 256 * sizeof(BF) + 7 * chunks * 16 * sizeof(Choice)));
    auto z = (BF *)scratch.p;
    auto partial = (Choice *)(z + 7 * 256);
    if (left)
        gather<<<7, 32, 0, Stream(s)>>>(left, right, partial);
    else
        top16<false><<<dim3(chunks, 7), 256, 0, Stream(s)>>>(*p, partial, chunks);
    top16<true><<<dim3(1, 7), 256, 0, Stream(s)>>>(*p, partial, chunks);
    dense_decode((const BF *)p->projection, (const BF *)p->hidden, z, false, 7, 256, 2304,
                 Stream(s));
    correct<<<7 * 256 / 4, 128, 0, Stream(s)>>>(*p, z);
    walk<<<1, 32, 0, Stream(s)>>>(*p);
    return status(cudaGetLastError());
}
} // namespace

bs_status_t bs_select(const bs_selector_t *p, void *s) {
    return select_impl(p, nullptr, nullptr, s);
}
bs_status_t bs_select_tp(const bs_selector_t *p, const bs_candidate_t *left,
                         const bs_candidate_t *right, void *s) {
    REQUIRE(left && right);
    return select_impl(p, left, right, s);
}
bs_status_t shard_top16(int rows, const float *logits, int stride, int first, int valid,
                      bs_candidate_t *out, void *s) {
    REQUIRE(logits && out && first >= 0 && valid >= 16 && first <= INT_MAX - valid &&
            stride >= valid && dims(7, stride));
    TRY(select_stream(s));
    bs_selector_t p{};
    p.logits = logits;
    p.stride = stride;
    p.valid = valid;
    int chunks = div_up(valid, 2048);
    Scratch scratch(s);
    TRY(scratch.alloc(rows * chunks * 16 * sizeof(Choice)));
    auto partial = (Choice *)scratch.p;
    top16<false><<<dim3(chunks, rows), 256, 0, Stream(s)>>>(p, partial, chunks, nullptr, first);
    top16<true><<<dim3(1, rows), 256, 0, Stream(s)>>>(p, partial, chunks, out);
    return status(cudaGetLastError());
}

void shard_top16(int rows, const BF *raw, int width, int first, bs_candidate_t *out,
                 bs_candidate_t *scratch, int *error, Stream s) {
    int chunks = div_up(width, 2048);
    raw_top16<<<dim3(chunks, rows), 256, 0, s>>>(raw, width, first, scratch, error);
    top16<true><<<dim3(1, rows), 256, 0, s>>>({}, scratch, chunks, out);
}

bs_status_t ink_top16(int rows, const float *logits, int stride, int first, int valid,
                       bs_candidate_t *out, void *s) {
    REQUIRE(valid >= 16 && first <= 200058 - valid);
    return shard_top16(rows, logits, stride, first, valid, out, s);
}

bs_status_t bs_top16_shard(const float *logits, int stride, int first, int valid,
                           bs_candidate_t *out, void *s) {
    return ink_top16(7, logits, stride, first, valid, out, s);
}
bs_status_t ink_select(bs_selector_t p, const Choice *left, const Choice *right, InkInput *input,
                       int batch, Stream s) {
    int rows = 7 * batch;
    Scratch scratch(s);
    TRY(scratch.alloc(rows * 256 * sizeof(BF) + rows * 32 * sizeof(Choice)));
    auto z = (BF *)scratch.p;
    auto partial = (Choice *)(z + rows * 256);
    gather<<<rows, 32, 0, s>>>(left, right, partial);
    top16<true><<<dim3(1, rows), 256, 0, s>>>(p, partial, 2);
    dense_decode((const BF *)p.projection, (const BF *)p.hidden, z, false, rows, 256, 2304, s);
    correct<<<dim3(7 * 256 / 4, batch), 128, 0, s>>>(p, z, input);
    walk<<<batch, 32, 0, s>>>(p, input);
    return status(cudaGetLastError());
}
