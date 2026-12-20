#include "qwen4.cuh"
#include "mma.cuh"

namespace q4 {
namespace {
constexpr int Pitch = 6176;
// Each CTA owns one head. Read same-step taps from the immutable GEMM
// output, never from another CTA's in-flight store to the history ring.
__global__ void causal_conv(Step p, const BF *input, const BF *kernel, BF *history, BF *out,
                            float *qk, const BF *A, const BF *dt, float2 *ab) {
    int t = blockIdx.y, h = blockIdx.x, j = h * 128 + threadIdx.x * 4, pos = p.pos(t);
    auto ring = history + p.seq(t) * Ring * 4096;
    float c[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float x = 0;
#pragma unroll
        for (int tap_idx = 0; tap_idx < 4; tap_idx++) {
            // The fused prefill convolution accumulates newest first.
            // Decode walks the causal state from oldest to newest.
            int r = p.prefill() ? 3 - tap_idx : tap_idx;
            int d = 3 - r;
            float tap = 0;
            if (t % p.width >= d)
                tap = input[(t - d) * Pitch + j + i];
            else if (pos >= d)
                tap = ring[(pos - d) % Ring * 4096 + j + i];
            float w = kernel[4 * (j + i) + r];
            // Triton decode materializes each BF16 product before the
            // FP32 sum. Prefill uses fused FP32 multiply-adds.
            x = p.prefill() ? fmaf(tap, w, x) : x + bf(tap * w);
        }
        ring[pos % Ring * 4096 + j + i] = input[t * Pitch + j + i];
        if (p.prefill()) {
            // Fused prefill retains all four SiLU values in FP32 through
            // L2 normalization. Decode rounds at the causal-conv boundary.
            float a = .5f * x, b;
            asm("tanh.approx.f32 %0,%1;" : "=f"(b) : "f"(a));
            c[i] = fmaf(a, b, a);
        } else
            c[i] = bf(__fdividef(x, 1.f + __expf(-x)));
    }
    if (h < 16) {
        float ss;
        if (p.prefill()) {
            ss = fmaf(c[0], c[0], c[1] * c[1]);
            ss = fmaf(c[2], c[2], ss);
            ss = fmaf(c[3], c[3], ss);
            ss = warp_sum(ss);
        } else {
            // Match four 32-channel reductions followed by the reduction
            // of their partial sums, without a second global memory pass.
            float x[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                x[i] = c[i] * c[i];
                for (int d = 4; d; d >>= 1)
                    x[i] += __shfl_xor_sync(0xffffffff, x[i], d);
            }
            ss = (x[0] + x[2]) + (x[1] + x[3]);
            ss += __shfl_xor_sync(0xffffffff, ss, 16);
            ss += __shfl_xor_sync(0xffffffff, ss, 8);
        }
        float inv = approx_rsqrt(ss + 1.e-6f);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float v = c[i] * inv;
            qk[t * 2048 + j + i] = p.prefill() ? bf(v) : (h < 8 ? v * 0.08838834764831845f : v);
        }
        if (threadIdx.x == 0) {
            auto a = input + t * Pitch + 6144;
            float s = float(a[h + 16]) + float(dt[h]);
            float soft = s > 20        ? s
                         : p.prefill() ? fmaxf(s, 0.f) + __logf(1 + __expf(-fabsf(s)))
                                       : logf(1.f + __expf(s));
            float g = __expf(-__expf(float(A[h])) * soft);
            ab[t * 16 + h] = make_float2(
                g, p.prefill() ? logistic(a[h]) : __fdividef(1.f, 1.f + __expf(-float(a[h]))));
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; i++)
            out[t * 2048 + j + i - 2048] = __float2bfloat16_rn(c[i]);
    }
}

// Warp owns one V row of a [V,K] state. Each call enters through the
// immediately preceding committed slot. The last write may reuse that
// slot because every input element was already read by its owning lane.
__global__ void delta(Step p, const float *qk, const BF *v, const float2 *ab, float *state,
                      int slots, BF *out) {
    int b = blockIdx.y, h = blockIdx.x / 16, lane = threadIdx.x % 32;
    int i = (blockIdx.x % 16) * 8 + threadIdx.x / 32;
    int pos = p.in->pos[b];
    state += size_t(p.in->seq[b]) * slots * State + (h * 128 + i) * 128 + lane * 4;
    float4 s{};
    if (pos)
        s = *(float4 *)(state + ((pos - 1) % slots) * State);
    for (int j = 0; j < p.width; j++) {
        int t = b * p.width + j;
        auto q = (const float4 *)(qk + t * 2048 + (h / 2) * 128) + lane;
        float4 k = q[256], a = *q;
        float2 gate = ab[t * 16 + h];
        s.x *= gate.x;
        s.y *= gate.x;
        s.z *= gate.x;
        s.w *= gate.x;
        float pred = warp_sum((s.x * k.x + s.z * k.z) + (s.y * k.y + s.w * k.w));
        float d = (float(v[t * 2048 + h * 128 + i]) - pred) * gate.y;
        s.x += d * k.x;
        s.y += d * k.y;
        s.z += d * k.z;
        s.w += d * k.w;
        float y = warp_sum((s.x * a.x + s.z * a.z) + (s.y * a.y + s.w * a.w));
        if (!lane)
            out[t * 2048 + h * 128 + i] = __float2bfloat16_rn(y);
        if (!p.prefill() || j == p.width - 1)
            *(float4 *)(state + ((pos + j) % slots) * State) = s;
    }
}
// 64-token prefill. Invert I + tril(diag(beta) * decay * K K^T,-1)
// in FP16, with FP32 diagonal solves. Decode keeps its sequential FP32
// recurrence: rounding every speculative state through this solve would
// make a token depend on whether later proposals were rejected.
constexpr float Scale = 0.08838834764831845f;
template <int F> __device__ unsigned pair(float a, float b) {
    if constexpr (F == BS_DTYPE_F16)
        return __half_as_ushort(__float2half_rn(a)) |
               (unsigned(__half_as_ushort(__float2half_rn(b))) << 16);
    return __bfloat16_as_ushort(__float2bfloat16_rn(a)) |
           (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
}
// One warp computes A(16,K) B(8,K)^T. The reader callbacks implement
// implicit zero padding, transposes, and selection of grouped K heads.
template <int K, int F = BS_DTYPE_BF16, class A, class B>
__device__ __forceinline__ float4 tile(A a, B b, float4 d = {}) {
    int row = threadIdx.x % 32 / 4, col = threadIdx.x % 4 * 2;
#pragma unroll 2
    for (int i = 0; i < K; i += 16) {
        int k = i + col;
        auto load = [](auto read, int r, int s) { return pair<F>(read(r, s), read(r, s + 1)); };
        uint4 x = make_uint4(load(a, row, k), load(a, row + 8, k), load(a, row, k + 8),
                             load(a, row + 8, k + 8));
        uint2 y = make_uint2(load(b, row, k), load(b, row, k + 8));
        mma<F>(d, x, y, 0, 0);
    }
    return d;
}
__device__ inline float elem(float4 d, int i) {
    return i == 0 ? d.x : i == 1 ? d.y : i == 2 ? d.z : d.w;
}
__device__ inline float fp16(float x) { return __half2float(__float2half_rn(x)); }
// [A 0; C D]^-1 has lower-left block -inv(D) C inv(A).
template <int S> __device__ void merge(float *a, float *tmp) {
    constexpr int Across = S / 8, Tiles = Across * ((S + 15) / 16), Blocks = 32 / S;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int phase = 0; phase < 2; phase++) {
        if (warp < Blocks * Tiles) {
            int base = warp / Tiles * 2 * S;
            int r = base + S + (warp % Tiles / Across) * 16, c = base + warp % Across * 8;
            auto left = [&](int i, int k) {
                if (i >= S || k >= S)
                    return 0.f;
                return phase ? tmp[(r + i) * 64 + base + k] : a[(r + i) * 64 + base + S + k];
            };
            auto right = [&](int j, int k) {
                if (k >= S)
                    return 0.f;
                return a[(base + (phase ? 0 : S) + k) * 64 + c + j];
            };
            float4 x{};
            if constexpr (S == 32) {
                if (phase) {
                    auto lo = tile<16, BS_DTYPE_F16>(left, right);
                    auto hi =
                        tile<16, BS_DTYPE_F16>([&](int i, int k) { return left(i, k + 16); },
                                               [&](int j, int k) { return right(j, k + 16); });
                    x = make_float4(fp16(lo.x) + fp16(hi.x), fp16(lo.y) + fp16(hi.y),
                                    fp16(lo.z) + fp16(hi.z), fp16(lo.w) + fp16(hi.w));
                } else
                    x = tile<32, BS_DTYPE_F16>(left, right);
            } else
                x = tile<16, BS_DTYPE_F16>(left, right);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int rr = r + lane / 4 + 8 * (i / 2), cc = c + lane % 4 * 2 + i % 2;
                if (rr < base + 2 * S)
                    (phase ? a : tmp)[rr * 64 + cc] = fp16(phase ? elem(x, i) : -elem(x, i));
            }
        }
        __syncthreads();
    }
}
__global__ void solve(int n, const float *qk, const float2 *ab, BF *matrix, float *prefix) {
    __shared__ float inv[4096], tmp[4096], logs[64], beta[64];
    int h = blockIdx.x, t = threadIdx.x, warp = t / 32, lane = t % 32;
    matrix += h * 8192;
    qk += h / 2 * 128;
    if (t < 32) {
        float carry = 0;
#pragma unroll
        for (int i = t; i < 64; i += 32) {
            float2 v = i < n ? ab[i * 16 + h] : make_float2(1, 0);
            float a = __log2f(v.x + 1e-10f);
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                float b = __shfl_up_sync(0xffffffff, a, d);
                if (lane >= d)
                    a += b;
            }
            a += carry;
            carry = __shfl_sync(0xffffffff, a, 31);
            prefix[64 * h + i] = logs[i] = a;
            beta[i] = v.y;
        }
    }
    __syncthreads();
    for (int r = 0; r < 64; r += 16) {
        int c = warp * 8;
        auto k = [&](int i, int j) { return i < n ? qk[i * 2048 + 1024 + j] : 0.f; };
        auto b = [&](int i, int j) { return k(c + i, j); };
        float4 kk = tile<128>([&](int i, int j) { return k(r + i, j); }, b);
        float4 q =
            tile<128>([&](int i, int j) { return r + i < n ? qk[(r + i) * 2048 + j] : 0.f; }, b);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int u = r + lane / 4 + i / 2 * 8, v = c + lane % 4 * 2 + i % 2;
            float d = u >= v && u < n ? exp2f(logs[u] - logs[v]) : 0.f;
            inv[u * 64 + v] = u == v ? 1.f : fp16(elem(kk, i) * d * beta[u]);
            matrix[4096 + u * 64 + v] = __float2bfloat16_rn(elem(q, i) * d * Scale);
        }
    }
    __syncthreads();
    if (t < 64) {
        float row[8];
#pragma unroll
        for (int i = 0; i < 8; i++)
            row[i] = inv[64 * t + t / 8 * 8 + i];
#pragma unroll
        for (int j = 0; j < 7; j++) {
            float f = -row[j];
#pragma unroll
            for (int i = 0; i < j; i++) {
                float a = __shfl_sync(0xffffffff, row[i], j, 8);
                if (t % 8 > j)
                    row[i] = fmaf(f, a, row[i]);
            }
            if (t % 8 > j)
                row[j] = f;
        }
#pragma unroll
        for (int i = 0; i < 8; i++)
            inv[64 * t + t / 8 * 8 + i] = fp16(row[i]);
    }
    __syncthreads();
    merge<8>(inv, tmp);
    merge<16>(inv, tmp);
    merge<32>(inv, tmp);
    for (int i = t; i < 4096; i += 256)
        matrix[i] = __float2bfloat16_rn(inv[i] * beta[i % 64]);
}
template <int Op>
__global__ void apply_chunk(Step p, const float *qk, const float *prefix, const BF *matrix,
                            float *state, int slots, const BF *src, BF *dst) {
    int h = blockIdx.y, r = blockIdx.x * 16, c = threadIdx.x / 32 * 8, lane = threadIdx.x % 32;
    int pos = p.in->pos[0], n = p.width;
    if constexpr (Op == 3)
        c += blockIdx.z * 64;
    else if (c >= n)
        return;
    prefix += h * 64;
    matrix += h * 8192;
    qk += h / 2 * 128;
    src += h * 128;
    state += size_t(p.in->seq[0]) * slots * State + h * 128 * 128;
    const float *old = state + (pos ? ((pos - 1) % slots) * State : 0);
    float4 acc{};
    if constexpr (Op == 0 || Op == 2) {
        if (pos) {
            acc = tile<128>([&](int i, int k) { return old[(r + i) * 128 + k]; },
                            [&](int j, int k) {
                                return c + j < n ? qk[(c + j) * 2048 + (Op == 0 ? 1024 : 0) + k]
                                                 : 0.f;
                            });
            int j = c + lane % 4 * 2;
            float a = exp2f(prefix[j]) * (Op == 2 ? Scale : 1.f),
                  b = exp2f(prefix[j + 1]) * (Op == 2 ? Scale : 1.f);
            acc.x *= a;
            acc.y *= b;
            acc.z *= a;
            acc.w *= b;
        } else if constexpr (Op == 0)
            return;
    }
    if constexpr (Op == 1 || Op == 2) {
        acc = tile<64>(
            [&](int i, int k) { return k < n ? float(src[k * 2048 + r + i]) : 0.f; },
            [&](int j, int k) { return float(matrix[(Op == 1 ? 0 : 4096) + (c + j) * 64 + k]); },
            acc);
    }
    if constexpr (Op == 3) {
        int off = (r + lane / 4) * 128 + c + lane % 4 * 2;
        if (pos) {
            float a = exp2f(prefix[n - 1]);
            acc = make_float4(old[off] * a, old[off + 1] * a, old[off + 1024] * a,
                              old[off + 1025] * a);
        }
        acc = tile<64>(
            [&](int i, int k) {
                return k < n ? float(src[k * 2048 + r + i]) * exp2f(prefix[n - 1] - prefix[k])
                             : 0.f;
            },
            [&](int j, int k) { return k < n ? qk[k * 2048 + 1024 + c + j] : 0.f; }, acc);
        state += ((pos + n - 1) % slots) * State;
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int u = r + lane / 4 + i / 2 * 8, v = c + lane % 4 * 2 + i % 2;
        float x = elem(acc, i);
        if constexpr (Op == 3)
            state[u * 128 + v] = x;
        else if (v < n) {
            if constexpr (Op == 0)
                x = float(src[v * 2048 + u]) - bf(x);
            dst[v * 2048 + h * 128 + u] = __float2bfloat16_rn(x);
        }
    }
}

__global__ void gated_norm(const BF *z, BF *out, const BF *weight) {
    // One warp normalizes two 128-channel heads, using the same
    // eight-element lane reduction in decode and prefill.
    int j = blockIdx.x * 256 + threadIdx.x * 8;
    struct alignas(16) Vec {
        BF v[8];
    };
    Vec x = *reinterpret_cast<const Vec *>(out + j);
    Vec gate = *reinterpret_cast<const Vec *>(z + j / 2048 * Pitch + 4096 + j % 2048);
    Vec w = *reinterpret_cast<const Vec *>(weight + j % 128);
    float sq[8];
#pragma unroll
    for (int i = 0; i < 8; i++)
        sq[i] = float(x.v[i]) * float(x.v[i]);
    float ss = sum8(sq);
#pragma unroll
    for (int d = 8; d; d /= 2)
        ss += __shfl_xor_sync(0xffffffff, ss, d);
    float r = approx_rsqrt(ss / 128 + 1.e-6f);
#pragma unroll
    for (int i = 0; i < 8; i++)
        x.v[i] = __float2bfloat16_rn(float(x.v[i]) * r * float(w.v[i]) *
                                     __fdividef(1.f, 1.f + __expf(-float(gate.v[i]))));
    *reinterpret_cast<Vec *>(out + j) = x;
}
} // namespace
void Rank::gdn(Step p, int layer, const std::string &key) {
    int n = p.rows(), l = layer - layer / 4;
    auto qk = (float *)w.aux;
    auto ab = (float2 *)w.small;
    linear(at(key + "in"), w.x, w.proj, n, Pitch, H);
    causal_conv<<<dim3(32, n), 32, 0, s>>>(p, w.proj, param(key + "conv"),
                                           cache.p + size_t(l) * cache.batch * Ring * 4096, w.conv,
                                           qk, param(key + "A"), param(key + "dt"), ab);
    auto state = cache.state + size_t(l) * cache.batch * cache.slots * State;
    if (p.prefill()) {
        auto prefix = (float *)(ab + 1024);
        solve<<<16, 256, 0, s>>>(n, qk, ab, w.gu, prefix);
        apply_chunk<0>
            <<<dim3(8, 16), 256, 0, s>>>(p, qk, prefix, w.gu, state, cache.slots, w.conv, w.conv);
        apply_chunk<1>
            <<<dim3(8, 16), 256, 0, s>>>(p, qk, prefix, w.gu, state, cache.slots, w.conv, w.down);
        apply_chunk<2>
            <<<dim3(8, 16), 256, 0, s>>>(p, qk, prefix, w.gu, state, cache.slots, w.down, w.mid);
        apply_chunk<3><<<dim3(8, 16, 2), 256, 0, s>>>(p, qk, prefix, w.gu, state, cache.slots,
                                                      w.down, nullptr);
    } else
        delta<<<dim3(256, p.batch), 256, 0, s>>>(p, qk, w.conv, ab, state, cache.slots, w.mid);
    gated_norm<<<8 * n, 32, 0, s>>>(w.proj, w.mid, param(key + "norm"));
    linear(at(key + "out"), w.mid, w.y, n, H, H);
}
} // namespace q4
