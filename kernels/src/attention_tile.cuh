__device__ inline unsigned packed(float a, float b) {
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    unsigned r;
    memcpy(&r, &p, sizeof(p));
    return r;
}
__device__ inline void multiply(float4 &acc, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(acc.x), "+f"(acc.y), "+f"(acc.z), "+f"(acc.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ inline unsigned unpack(const Byte *x) { return packed(from_e4(x[0]), from_e4(x[1])); }
__device__ inline unsigned unpack(const Split &cache, const Byte *x, int c) {
    return packed(cache.read_key(x, c), cache.read_key(x, c + 1));
}
__device__ inline unsigned rel_pair(const BF *x, int d, int offset) {
    if (unsigned(d) >= 1024) return 0;
    return packed(x[d + offset * 1024], x[d + (offset + 1) * 1024]);
}
__device__ inline float fast_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}
// Independent query heads, with 16 keys and 16 output channels per warp.
// Both dot products retain the order of SM120 BF16 HMMA. The probability
// tile is rounded once before its multiplication with V.
template <class Storage>
__global__ void attend(const InkInput *input, const BF *x, const BF *qs, const BF *rs,
                       const BF *proj, Storage cache, BF *out, int m, bool global,
                       Tile *partial, bool merged, WeightPrefetch next) {
    if (blockIdx.x >= m * 12) {
        next.run(m * 12);
        return;
    }
    int h = blockIdx.x, row = h / 12, head = h % 12, t = input->positions[row], c = threadIdx.x;
    int seq = input->sequence[row], base = input->base[row];
    int lo = global ? 0 : max(0, t - 1023);
    int first = lo / 128 + blockIdx.y;
    if (first > t / 128) {
        if (c == 0) partial[h * gridDim.y + blockIdx.y].lse = -CUDART_INF_F;
        return;
    }
    __shared__ float q[128], r[16], p[128], qscale, rscale;
    if (c < 128) q[c] = float(x[h * 128 + c]) * float(qs[head * 128 + c]);
    if (c < 16) r[c] = float(x[m * 1536 + h * 16 + c]) * float(rs[head * 16 + c]);
    __syncthreads();
    float tau = global ? 1.f + .1f * logf(fmaxf(1.f, (t + 1) / 8192.f)) : 1.f;
    if (c < 32) {
        float a[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float v = c < 16 ? q[c * 8 + j] : 0.f;
            a[j] = __fmul_rn(v, v);
        }
        float b =
            c < 8 ? __fmul_rn(r[c * 2], r[c * 2]) + __fmul_rn(r[c * 2 + 1], r[c * 2 + 1]) : 0.f;
        float ss = warp_sum(sum8(a)), rr = warp_sum(b);
        if (!c) {
            qscale = clip(ss, 22.627416998f);
            rscale = clip(rr, 8.f);
        }
    }
    __syncthreads();
    if (c < 128) q[c] = bf(bf(q[c] * qscale) * tau);
    if (c < 16) r[c] = bf(bf(r[c] * rscale) * tau);
    __syncthreads();
    int lane = c % 32, warp = c / 32, off = lane / 4, u = lane % 4 * 2;
    float sum = 0, peak = -CUDART_INF_F;
    float4 y{};
    if constexpr (std::is_pointer_v<Storage>) cache += head / 3 * 256;
    for (int tile = first; tile <= t / 128; tile += gridDim.y) {
        int begin = tile * 128, end = min(begin + 128, t + 1);
        int j = begin + warp * 16 + off;
        if (begin + warp * 16 < end && begin + warp * 16 + 16 > lo) {
            float4 dot{}, rel{};
            if constexpr (std::is_pointer_v<Storage>) {
                auto a = cache + address(seq, base, min(j, t), global) * 1024 + u;
                auto b = cache + address(seq, base, min(j + 8, t), global) * 1024 + u;
#pragma unroll
                for (int k = 0; k < 128; k += 16) {
                    multiply(dot, unpack(a + k), unpack(b + k), unpack(a + k + 8), unpack(b + k + 8),
                             packed(q[k + u], q[k + u + 1]), packed(q[k + u + 8], q[k + u + 9]));
                }
            } else {
                auto a = cache.key(address(seq, base, min(j, t), global), head / 3);
                auto b = cache.key(address(seq, base, min(j + 8, t), global), head / 3);
#pragma unroll
                for (int k = 0; k < 128; k += 16) {
                    multiply(dot, unpack(cache, a, k + u), unpack(cache, b, k + u),
                             unpack(cache, a, k + u + 8), unpack(cache, b, k + u + 8),
                             packed(q[k + u], q[k + u + 1]), packed(q[k + u + 8], q[k + u + 9]));
                }
            }
            multiply(rel, rel_pair(proj, t - j, u), rel_pair(proj, t - j - 8, u),
                     rel_pair(proj, t - j, u + 8), rel_pair(proj, t - j - 8, u + 8),
                     packed(r[u], r[u + 1]), packed(r[u + 8], r[u + 9]));
            if (!u) {
                constexpr float C = 1.4426950408889634f;
                p[warp * 16 + off] = fmaf(dot.x, .08838834764831844f * C, __fmul_rn(bf(rel.x), C));
                p[warp * 16 + off + 8] =
                    fmaf(dot.z, .08838834764831844f * C, __fmul_rn(bf(rel.z), C));
            }
        }
        __syncthreads();
        bool visible = c < 128 && begin + c >= lo && begin + c < end;
        float s = visible ? p[c] : -CUDART_INF_F;
        float next = fmaxf(peak, block_reduce<true>(s));
        float a = fast_ex2(peak - next), prob = fast_ex2(s - next);
        if (c < 128) p[c] = prob;
        __syncthreads();
        float sub = lane < 16 ? sum8(p + lane * 8) : 0.f;
        sum = fmaf(a, sum, warp_sum(sub));
        y.x *= a;
        y.y *= a;
        y.z *= a;
        y.w *= a;
        peak = next;
        __syncthreads();
        int d = warp * 16 + off;
#pragma unroll 2
        for (int k = begin; k < end; k += 16) {
            if constexpr (std::is_pointer_v<Storage>) {
                auto v = cache + address(seq, base, min(t, k + u), global) * 1024 + 128 + d;
                auto v1 = cache + address(seq, base, min(t, k + u + 1), global) * 1024 + 128 + d;
                auto z = cache + address(seq, base, min(t, k + u + 8), global) * 1024 + 128 + d;
                auto z1 = cache + address(seq, base, min(t, k + u + 9), global) * 1024 + 128 + d;
                auto b = p + k - begin + u;
                multiply(y, packed(from_e4(*v), from_e4(*v1)), packed(from_e4(v[8]), from_e4(v1[8])),
                         packed(from_e4(*z), from_e4(*z1)), packed(from_e4(z[8]), from_e4(z1[8])),
                         packed(b[0], b[1]), packed(b[8], b[9]));
            } else {
                auto v = cache.value(address(seq, base, min(t, k + u), global), head / 3);
                auto v1 = cache.value(address(seq, base, min(t, k + u + 1), global), head / 3);
                auto z = cache.value(address(seq, base, min(t, k + u + 8), global), head / 3);
                auto z1 = cache.value(address(seq, base, min(t, k + u + 9), global), head / 3);
                auto b = p + k - begin + u;
                multiply(y, packed(cache.read_value(v, d), cache.read_value(v1, d)),
                         packed(cache.read_value(v, d + 8), cache.read_value(v1, d + 8)),
                         packed(cache.read_value(z, d), cache.read_value(z1, d)),
                         packed(cache.read_value(z, d + 8), cache.read_value(z1, d + 8)),
                         packed(b[0], b[1]), packed(b[8], b[9]));
            }
        }
        __syncthreads();
    }
    if (u) return;
    float lse = peak + log2f(sum);
    int d = warp * 16 + off;
    if (gridDim.y == 1) {
        gate_output(x + m * 1728, x + m * 3264, out, h, d, __fdividef(y.x, sum), lse, merged);
        gate_output(x + m * 1728, x + m * 3264, out, h, d + 8, __fdividef(y.z, sum), lse, merged);
    } else {
        auto &a = partial[h * gridDim.y + blockIdx.y];
        a.o[d] = __fdividef(y.x, sum);
        a.o[d + 8] = __fdividef(y.z, sum);
        if (!c) a.lse = lse;
    }
}
