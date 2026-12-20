#include "engine.cuh"
#include <type_traits>
namespace ink {
namespace {
// The four independent input histories are indexed by logical visit, not
// physical layer. A sequence's committed end is the only publication point.
// The oldest still-visible sample and the final tentative row cannot alias.
template <int Width>
__device__ inline float conv(const BF *x, BF *history, const BF *weights, const BF *delta,
                             const InkInput *input, int row, int c, int visit, int offset) {
    int t = input->positions[row], seq = input->sequence[row];
    history += ((seq * 48 + visit) * ConvRing) * Streams + offset + c;
    float y = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int lag = delta ? j : 3 - j;
        float v = 0;
        if (t >= lag) {
            if (row >= lag && input->sequence[row - lag] == seq)
                v = x[(row - lag) * Width + c];
            else
                v = history[((t - lag) % ConvRing) * Streams];
        }
        float weight =
            delta ? float(weights[j * Width + c]) + float(delta[(row * 4 + c / 128) * 4 + j])
                  : float(weights[4 * c + j]);
        y = fmaf(weight, v, y);
    }
    BF cur = x[row * Width + c];
    history[(t % ConvRing) * Streams] = cur;
    return (y + float(cur)) * (delta ? 1.f / 3.f : 0.44721359549995794f);
}
__global__ void update(const InkInput *input, const BF *raw, BF *history, const BF *kernel,
                       float *r0, BF *partial, BF *aux, int visit, bool first, bool mlp) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float v =
        bf(conv<H>(raw, history, kernel, nullptr, input, i / H, i % H, visit, mlp ? 3328 : 1024));
    if (mlp) {
        BF y = __float2bfloat16_rn(r0[i] + v);
        partial[i] = y;
        if (aux) aux[(i / H) * 4 * H + i % H] = y;
    } else
        r0[i] = first ? v : float(partial[i]) + v;
}

__device__ inline float clip(float ss, float cap) {
    return fminf(1.f, cap / ((ss > 0 ? __fmul_rn(ss, approx_rsqrt(ss)) : 0.f) + 1e-6f));
}
__device__ inline int address(int seq, int base, int j, bool global) {
    return global ? base + j : seq * Swa + j % Swa;
}
// The layout is a kernel specialization. Graph replay has no per-element
// dtype selection or extra address arithmetic for the original FP8 path.
struct Split {
    Byte *data;
    split_kv::Layout layout;
    int first;
    __device__ Byte *key(int j, int h) const {
        return data + layout.offset(j, first + h, false);
    }
    __device__ Byte *value(int j, int h) const {
        return data + layout.offset(j, first + h, true);
    }
    __device__ float read_key(const Byte *p, int c) const { return layout.k.get(p, c); }
    __device__ float read_value(const Byte *p, int c) const { return layout.v.get(p, c); }
    __device__ void store(int j, int h, const float *k, const float *v) const {
        split_kv::encode(layout.k, key(j, h), k);
        split_kv::encode(layout.v, value(j, h), v);
    }
};
template <class Storage>
__global__ void store_kv(const InkInput *input, BF *history, const BF *k, const BF *v, const BF *kw,
                         const BF *vw, const BF *delta, Storage cache, int visit, int m) {
    int row = blockIdx.x / 4, h = blockIdx.x % 4, c = h * 128 + threadIdx.x * 4;
    float x[4], y[4], a[4], b[4];
#pragma unroll
    for (int u = 0; u < 4; u++) {
        x[u] = bf(conv<512>(k, history, kw, delta, input, row, c + u, visit, 0));
        y[u] = bf(conv<512>(v, history, vw, delta ? delta + m * 16 : nullptr, input, row, c + u,
                            visit, 512));
        a[u] = __fmul_rn(x[u], x[u]);
        b[u] = __fmul_rn(y[u], y[u]);
    }
    float ck = clip(warp_sum((a[0] + a[2]) + (a[1] + a[3])), 22.627416998f);
    float cv = approx_rsqrt(warp_sum((b[0] + b[2]) + (b[1] + b[3])) / 128.f + 1e-6f);
    int j = address(input->sequence[row], input->base[row], input->positions[row], delta);
    if constexpr (std::is_pointer_v<Storage>) {
        Byte *p = cache + j * 1024 + h * 256 + threadIdx.x * 4;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            p[u] = e4(x[u] * ck);
            p[128 + u] = e4(y[u] * cv);
        }
    } else {
#pragma unroll
        for (int u = 0; u < 4; u++) {
            x[u] *= ck;
            y[u] *= cv;
        }
        cache.store(j, h, x, y);
    }
}

struct Tile {
    float o[128], lse;
};
__device__ inline float fast_sigmoid(float x) {
    float v;
    asm("{.reg .f32 t; ex2.approx.f32 t,%1; add.rn.f32 t,t,0f3F800000; rcp.approx.f32 %0,t;}"
        : "=f"(v)
        : "f"(-x * 1.4426950408889634f));
    return v;
}
__device__ inline void gate_output(const BF *gate, const BF *sink, BF *out, int h, int c, float y,
                                   float lse, bool merged) {
    int i = h * 128 + c;
    out[i] = __float2bfloat16_rn(
        y * fast_sigmoid(float(gate[i])) *
        fast_sigmoid(merged ? fmaf(lse, 0.6931471805599453f, -float(sink[h]))
                            : __fmul_rn(lse, 0.6931471805599453f) - float(sink[h])));
}
#include "attention_tile.cuh"
__global__ void join_tiles(const Tile *part, const BF *x, BF *out, int m, int count, bool merged) {
    int h = blockIdx.x, c = threadIdx.x;
    auto a = part + h * count;
    float peak = a->lse;
    for (int i = 1; i < count; i++)
        peak = fmaxf(peak, a[i].lse);
    float sum = 0, y = 0;
    for (int i = 0; i < count; i++) {
        if (a[i].lse == -CUDART_INF_F) continue;
        float wt = exp2f(a[i].lse - peak);
        y = fmaf(wt, a[i].o[c], y);
        sum += wt;
    }
    gate_output(x + m * 1728, x + m * 3264, out, h, c, y / sum, peak + log2f(sum), merged);
}
__global__ void gather_last(const InkInput *input, const BF *hidden, BF *last, int m) {
    int row = blockIdx.x;
    if (row + 1 < m && input->sequence[row + 1] == input->sequence[row]) return;
    int dst = 0;
    for (int j = 0; j < row; j++)
        dst += input->sequence[j] != input->sequence[j + 1];
    for (int i = threadIdx.x; i < H; i += 256)
        last[dst * H + i] = hidden[row * H + i];
}
__global__ void aux_final(const BF *x, BF *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    out[i / H * 4 * H + 3 * H + i % H] = x[i];
}
} // namespace
bs_status_t Rank::attention(const std::string &p, int visit, int m, bool global, bool same) {
    TRY(qkv_projection(p + "wq_du.weight", m, same));
    profile.mark(s, "qkv");
    if (global && w.pref) {
        for (int j = 0; j < 2; j++)
            TRY(matmul(raw(p + (j ? "v_sconv.weight_proj" : "k_sconv.weight_proj")),
                       w.x + (j + 1) * m * H, w.delta + j * 16 * m, max(w.pref, m), 16, H, false,
                       false, 8));
    } else if (global) {
        project_taps(bf16(p + "k_sconv.weight_proj"), bf16(p + "v_sconv.weight_proj"), w.x + m * H,
                     w.delta, m, s);
    }
    int group = visit / 6;
    auto suffix = global ? ".static_w" : ".weight";
    int splits = global ? min(32, max(1, div_up(int(kv.slots), 128))) : 9;
    if (w.single)
        splits = 1;
    else if (m > 8)
        splits = min(splits, 4);
    auto part = (Tile *)w.scratch.base;
    WeightPrefetch next{};
    if (m == 1 && splits == 1) next = WeightPrefetch::tiles(bf16(p + "wo_ud.weight"), H, 1536);
    auto launch = [&](auto cache) {
        store_kv<<<m * 4, 32, 0, s>>>(w.in, kv.conv, w.qkv + 3276 * m, w.qkv + 3788 * m,
                                      bf16(p + "k_sconv" + suffix), bf16(p + "v_sconv" + suffix),
                                      global ? w.delta : nullptr, cache, visit, m);
        using Read = std::conditional_t<std::is_pointer_v<decltype(cache)>, const Byte *, Split>;
        attend<Read><<<dim3(m * 12 + next.blocks(), splits), 256, 0, s>>>(
            w.in, w.qkv, bf16(p + "q_l2_clip.scale"), bf16(p + "rel_l2_clip.scale"),
            bf16(p + "rel_logits_proj.proj"), cache, w.attn, m, global, part, w.merged, next);
    };
    int layer = global ? group : visit - group;
    auto data = global ? kv.global : kv.local;
    if (kv.full.interleaved_fp8())
        launch(data + layer * (global ? kv.slots : kv.batch * Swa) * 1024);
    else
        launch(Split{data, global ? kv.full : kv.window, 4 * layer});
    if (splits > 1) join_tiles<<<m * 12, 128, 0, s>>>(part, w.qkv, w.attn, m, splits, w.merged);
    profile.mark(s, "attend");
    if (m > 16)
        TRY(matmul(raw(p + "wo_ud.weight"), w.attn, w.exchange, m, H, 1536));
    else
        project_low(bf16(p + "wo_ud.weight"), w.attn, w.exchange, m, H, s);
    profile.mark(s, "out");
    return status(cudaGetLastError());
}
bs_status_t Rank::moe(const std::string &p, bool mx, int m) {
    project_low(bf16(p + "gate.weight"), w.x, w.route, m, 128, s);

    bs_tensor_t expert[2]{};
    bs_nvfp4_scales_t scales[2]{};
    for (int j = 0; j < 2; j++) {
        auto name = p + (j ? "experts.w2_weight" : "experts.w13_weight");
        uint64_t k = j ? 1152 : 2304;
        auto blocks = tensors.at(name + "_scale").ptr;
        if (!mx) scales[j] = {blocks, fp32(name + "_amax"), 2688.f};
        expert[j] = {tensors.at(name).ptr,
                     mx ? (const void *)blocks : &scales[j],
                     {64, H, k},
                     64 * H * k / (mx ? 1 : 2),
                     3,
                     unsigned(mx ? BS_DTYPE_MXFP8 : BS_DTYPE_NVFP4),
                     rank,
                     1};
    }
    auto bias = fp32(p + "gate.bias");
    if (!mx && m == 1) {
        TRY(ink_expert_row(expert, w.x, w.wide, w.route, bias, w.ids, w.gamma, 64 * rank, s));
        return status(cudaGetLastError());
    }
    TRY(bs_route(w.route, bias, w.ids, w.gamma, m, s));
    bs_tensor_t input{w.x,  nullptr, {uint64_t(m), H}, uint64_t(m) * H * 2, 2, BS_DTYPE_BF16,
                      rank, 1};
    auto out = input;
    out.data = w.exchange;
    return bs_moe(rt, &input, expert, w.ids, w.gamma, 8, &out, s);
}
bs_status_t Rank::forward(int batch, int width, int flags) {
    int m = batch * width, n = m * H;
    w.pref = (flags >> 8) & 127;
    w.single = flags & Short;
    w.merged = !(flags & (1 << 15));
    if (flags & Spec) TRY(draft(batch));
    profile.mark(s, "draft");
    TRY(bs_embedding(w.in->ids, bf16("embed.weight"), rank * Vocab, Vocab, w.exchange, m, s));
    TRY(reduce(m));
    TRY(bs_rms_norm(w.exchange, BS_DTYPE_BF16, bf16("embed_norm.weight"), nullptr, w.stack, m, H, 0,
                    s));
    const bool one = m == 1;
    int depth = 0;
    for (int v = 0; v < 48; v++) {
        int pass = v < 18 || v >= 42 ? 0 : (v - 6) / 12;
        int i = v < 42 ? v - 12 * pass : v - 24;
        bool first = i % 6 == 0, global = i % 6 == 5;
        auto key = std::to_string(i), p = "layers." + key + ".";
        // X and the prelude stay in slots 0 and 1. Snapshot only the
        // completed core slots before reusing them for the next pass.
        if (i == 6 && pass) {
            CUDA(cudaMemcpyAsync(w.bank, w.stack + 2 * n, 2 * n * sizeof(BF),
                                 cudaMemcpyDeviceToDevice, s));
            depth = 1;
        }
        if (pass) {
            int off = (i - 6) * 2 * H;
            auto u = fp32("middle_cycle_cross_pass_queries") + off;
            auto kvq = fp32("middle_cycle_cross_pass_kv_queries") + off;
            if (one)
                mix_controller(w.stack, nullptr,
                               fp32("attn_res.attn_queries." + std::to_string(i - 1)), w.dst,
                               depth + 1, w.bank, u, kvq, w.msg, w.pair, global ? 3 : 1, s, {});
            else
                bank_mix(w.bank, u, kvq, w.msg, m, s);
        }
        if (i == 0)
            TRY(bs_rms_norm(w.stack, BS_DTYPE_BF16, bf16(p + "attn_norm.weight"), nullptr, w.x, m,
                            H, 0, s));
        else if (!pass) {
            auto q = fp32("attn_res.attn_queries." + std::to_string(i - 1));
            auto w0 = bf16(p + (global ? "q_input_norm.weight" : "attn_norm.weight"));
            norm_mix(w.stack, nullptr, q, w.x, m, depth + 1, global ? 3 : 1, w0,
                     global ? bf16(p + "k_input_norm.weight") : nullptr,
                     global ? bf16(p + "v_input_norm.weight") : nullptr, s);
        } else {
            if (!one)
                TRY(bs_attn_res(w.stack, nullptr,
                                fp32("attn_res.attn_queries." + std::to_string(i - 1)), w.dst, m,
                                depth + 1, global ? 3 : 1, s));
            TRY(controllers(p, m, global, false));
        }
        profile.mark(s, "mix");
        TRY(attention(p + "attn.", v, m, global, !pass && !global));
        if (first) depth++;
        auto partial = w.stack + depth * n;
        if (one)
            finish_row(bf16(p + "attn_sconv.weight"), partial, nullptr, v, first, false, false,
                       WeightPrefetch::dense(bf16(p + "mlp.gate.weight"), 128, H));
        else {
            TRY(reduce(m));
            update<<<n / 256, 256, 0, s>>>(w.in, w.exchange, kv.conv, bf16(p + "attn_sconv.weight"),
                                           w.r0, partial, nullptr, v, first, false);
        }
        profile.mark(s, "reduce");
        auto query = fp32("attn_res.mlp_queries." + key);
        if (pass) {
            if (one)
                mix_controller(
                    w.stack, w.r0, query, w.dst, depth + 1, nullptr, nullptr, nullptr, nullptr,
                    w.pair, 1, s,
                    WeightPrefetch::dense(bf16(p + "controllers.mlp.down_weight"), 64, 2 * H));
            else
                TRY(bs_attn_res(w.stack, w.r0, query, w.dst, m, depth + 1, 1, s));
            TRY(controllers(p, m, global, true));
        } else
            norm_mix(w.stack, w.r0, query, w.x, m, depth + 1, 1, bf16(p + "mlp_norm.weight"),
                     nullptr, nullptr, s);
        profile.mark(s, "mix2");
        TRY(moe(p + "mlp.", i >= 20, m));
        profile.mark(s, i < 20 ? "nv" : "mx");
        BF *aux = nullptr;
        if ((flags & Context) && (v == 4 || v == 22 || v == 40)) aux = w.aux + (v - 4) / 18 * H;
        if (one) {
            int next = (v == 17 || v == 29) ? 6 : i + 1;
            WeightPrefetch pre{};
            if (v != 47)
                pre = WeightPrefetch::tiles(
                    bf16("layers." + std::to_string(next) + ".attn.wq_du.weight"), 4304, H);
            finish_row(bf16(p + "mlp_sconv.weight"), partial, aux, v, first, true, i < 20, pre);
        } else {
            TRY(reduce(m));
            update<<<n / 256, 256, 0, s>>>(w.in, w.exchange, kv.conv, bf16(p + "mlp_sconv.weight"),
                                           w.r0, partial, aux, v, first, true);
        }
        profile.mark(s, "reduce");
    }
    norm_mix(w.stack, nullptr, fp32("attn_res.output_query"), w.hidden, m, 5, 1,
             bf16("norm.weight"), nullptr, nullptr, s);
    if (flags & Context) {
        aux_final<<<n / 256, 256, 0, s>>>(w.hidden, w.aux);
        TRY(context(m));
    }
    if (flags & NoHead) return status(cudaGetLastError());
    if ((flags & Last) && heads(flags) > 1) {
        gather_last<<<m, 256, 0, s>>>(w.in, w.hidden, w.tmp, m);
        return head(w.tmp, heads(flags), true);
    }
    if (flags & Last) return head(w.hidden + (m - 1) * H, 1, true);
    return head(w.hidden, m, true);
}
} // namespace ink
