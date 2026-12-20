#include "engine.cuh"

namespace ink {
__global__ void ptpc_scale(const float *acc, const float *row, const float *col, BF *out, int n) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    int i = blockIdx.y * n + c;
    out[i] = __float2bfloat16_rn((acc[i] * row[i / n]) * col[i % n]);
}
bs_status_t Rank::linear(const std::string &key, const BF *x, BF *y, int m, int n, int k) {
    auto a = tensors.at("draft." + key + ".weight");
    if (m >= 32) {
        auto codes = (Byte *)w.logits;
        auto scale = (float *)(codes + MaxRows * 4 * H);
        auto accum = scale + MaxRows;
        TRY(bs_quantize(BS_DTYPE_FP8_E4M3, x, codes, nullptr, scale, nullptr, 0, m, k, s));
        TRY(matmul(a.ptr, codes, accum, m, n, k, true, true));
        ptpc_scale<<<dim3(div_up(n, 256), m), 256, 0, s>>>(accum, scale, a.scale, y, n);
        return status(cudaGetLastError());
    }
    bs_tensor_t weight{
        a.ptr, a.scale, {uint64_t(n), uint64_t(k)}, size_t(n) * k, 2, BS_DTYPE_FP8_E4M3, rank, 1};
    bs_tensor_t input{const_cast<BF *>(x),
                      nullptr,
                      {uint64_t(m), uint64_t(k)},
                      size_t(m) * k * 2,
                      2,
                      BS_DTYPE_BF16,
                      rank,
                      1};
    bs_tensor_t out{y,    nullptr, {uint64_t(m), uint64_t(n)}, size_t(m) * n * 2, 2, BS_DTYPE_BF16,
                    rank, 1};
    return bs_gemm(rt, &weight, &input, &out, s);
}
namespace {
__global__ void proposals_only(const BF *x, BF *y) {
    int row = blockIdx.x;
    auto src = (const uint4 *)(x + (row + 1 + row / 7) * H);
    for (int i = threadIdx.x; i < H / 8; i += blockDim.x)
        ((uint4 *)(y + row * H))[i] = src[i];
}
// Transform fused [Q|K|V] (or [K|V] for context) to dense per-projection
// views for per-head norms, RoPE and symmetric attention.
__global__ void unpack(const BF *packed, BF *x, int m, int q) {
    int row = blockIdx.x;
    for (int i = threadIdx.x; i < q + 1024; i += 256) {
        int base = i < q ? 0 : i < q + 512 ? q : q + 512;
        int width = i < q ? q : 512;
        x[m * base + row * width + i - base] = packed[row * (q + 1024) + i];
    }
}
} // namespace
bs_status_t Rank::context(int m) {
    TRY(linear("fc", w.aux, w.x, m, H, 4 * H));
    TRY(bs_rms_norm(w.x, BS_DTYPE_BF16, bf16("draft.hidden_norm.weight"), nullptr, w.x, m, H, 1,
                    s));
    for (int l = 0; l < 5; l++) {
        auto p = "layers." + std::to_string(l) + ".self_attn.";
        TRY(linear(p + "k_proj", w.x, w.wide, m, 1024, H));
        unpack<<<m, 256, 0, s>>>(w.wide, w.qkv, m, 0);
        TRY(bs_rms_norm(w.qkv, BS_DTYPE_BF16, bf16("draft." + p + "k_norm.weight"), nullptr, w.qkv,
                        m * 4, 128, 1, s));
        TRY(bs_rope(w.qkv, w.in->positions, m, 4, s));
        append(w, kv, l, m, s);
    }
    return status(cudaGetLastError());
}
bs_status_t Rank::draft(int batch) {
    int m = batch * 8;
    TRY(bs_embedding(w.in->ids, bf16("embed.weight"), rank * Vocab, Vocab, w.exchange, m, s));
    TRY(reduce(m));
    TRY(bs_rms_norm(w.exchange, BS_DTYPE_BF16, bf16("embed_norm.weight"), nullptr, w.res, m, H, 0,
                    s));
    for (int l = 0; l < 5; l++) {
        auto p = "layers." + std::to_string(l) + ".";
        auto a = p + "self_attn.";
        for (int part = 0; part < 2; part++) {
            bool first = !l && !part;
            auto norm = bf16("draft." + p +
                             (part ? "post_attention_layernorm.weight" : "input_layernorm.weight"));
            TRY(bs_rms_norm(first ? w.res : w.hidden, BS_DTYPE_BF16, norm, first ? nullptr : w.res,
                            w.x, m, H, 1, s));
            auto conv = p + (part ? "mlp_conv." : "attention_conv.");
            auto base = bf16("draft." + conv + "base_kernel");
            TRY(linear(conv + "kernel_projection", w.x, w.delta, m, 576, H));
            TRY(bs_draft_conv(w.x, base, w.delta, w.tmp, m, H, 0, s));
            if (!part) {
                TRY(linear(a + "q_proj", w.tmp, w.wide, m, 3072, H));
                unpack<<<m, 256, 0, s>>>(w.wide, w.qkv, m, 2048);
                for (int j = 0; j < 2; j++) {
                    auto x = w.qkv + (j ? m * 2048 : 0);
                    int heads = j ? 4 : 16;
                    TRY(bs_rms_norm(x, BS_DTYPE_BF16,
                                    bf16("draft." + a + (j ? "k_norm.weight" : "q_norm.weight")),
                                    nullptr, x, m * heads, 128, 1, s));
                    TRY(bs_rope(x, w.in->positions, m, heads, s));
                }
                draft_attention(w, kv, l, m, s);
                TRY(linear(a + "o_proj", w.attn, w.exchange, m, H, 2048));
            } else {
                TRY(linear(p + "mlp.gate_proj", w.tmp, w.wide, m, 6912, H));
                TRY(bs_swiglu(w.wide, w.qkv, m, 3456, s));
                TRY(linear(p + "mlp.down_proj", w.qkv, w.exchange, m, H, 3456));
            }
            TRY(reduce(m));
            TRY(bs_draft_conv(w.exchange, base, w.delta, w.hidden, m, H, 1, s));
        }
    }
    TRY(bs_rms_norm(w.hidden, BS_DTYPE_BF16, bf16("draft.norm.weight"), w.res, w.x, m, H, 1, s));
    proposals_only<<<7 * batch, 256, 0, s>>>(w.x, w.tmp);
    TRY(head(w.tmp, 7 * batch, false));
    TRY(ink_top16(7 * batch, w.logits, Vocab, rank * Vocab, rank ? Valid - Vocab : Vocab, w.list,
                  s));
    TRY(reduce(0));
    bs_selector_t p{};
    p.hidden = w.tmp;
    p.projection = bf16("draft.candidate_selector.hidden_projection.weight");
    p.predecessor = bf16("draft.candidate_selector.predecessor_codebook");
    p.successor = bf16("draft.candidate_selector.successor_codebook");
    p.ids = w.out->candidates;
    p.used = w.out->scores;
    p.proposals = w.out->proposals;
    p.unary = w.unary;
    p.scores = w.edges;
    p.valid = Valid;
    TRY(ink_select(p, (rank ? other->w.list : w.list), (rank ? w.list : other->w.list), w.in, batch,
                   s));
    return BS_OK;
}
} // namespace ink
