#ifndef PTX_KERNELS_H
#define PTX_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BS_ABI_VERSION 1u

typedef int32_t bs_status_t;
enum {
    BS_OK = 0,
    BS_INVALID_ARGUMENT = 1,
    BS_UNSUPPORTED = 2,
    BS_OUT_OF_MEMORY = 3,
    BS_CUDA_ERROR = 4,
};

typedef uint32_t bs_dtype_t;
enum {
    BS_DTYPE_BF16 = 1,
    BS_DTYPE_NVFP4 = 2,
    BS_DTYPE_MXFP4 = 3,
    BS_DTYPE_FP8_E4M3 = 4,
    BS_DTYPE_MXFP8 = 5,
    BS_DTYPE_Q8_0 = 6,
    BS_DTYPE_F16 = 7,
    BS_DTYPE_F32 = 8,
    BS_DTYPE_INT8_W8A8 = 9,
    BS_DTYPE_INT8_W8A16 = 10,
    BS_DTYPE_INT4_AWQ = 11,
    BS_DTYPE_INT4_GPTQ = 12,
    BS_DTYPE_Q4_0 = 13,
    BS_DTYPE_Q4_K = 14,
};

typedef struct bs_runtime bs_runtime_t;
typedef struct bs_vmm bs_vmm_t;
typedef struct bs_graph bs_graph_t;

// Borrowed device pointers. shape counts logical elements in row-major order.
// X[M,K] and W[N,K] produce Y[M,N]. X is BF16, Y is BF16 or F32.
// F16, F32 and integer weights also accept F16 X and Y, F32 accepts F32 X.
// Weight scales are dense device arrays in row order. MX formats use 1 byte
// per 32 values, PTPC uses a float per output channel. UE8M0 zero is
// 2^-127. Reject malformed UE8M0=255 when loading a checkpoint. Kernels
// mask such a block to zero on finite inputs to contain a bad scale.
// FP4 is repacked with
// adjacent values, low nibble first. NVFP4 scales point to this HOST descriptor
// with device arrays (one amax per expert, denominator normally 2688).
typedef struct {
    const uint8_t *blocks;
    const float *amax;
    float denominator;
} bs_nvfp4_scales_t;

// W8A8/W8A16 use signed bytes and device float scales[N]. W8A8 rounds
// each input row to signed bytes with dynamic scale max(abs(X))/127.
// GGUF Q8_0, Q4_0 and Q4_K store native 34/18/144-byte blocks in data.
// For AWQ/GPTQ, scales points to this HOST descriptor. Group size is
// block_elements. W = (code - zero) * scale, with zero_bits = 0 (implicit
// 8), 4 (low nibble first), or 16 (FP16). Packing options are as follows.
// ROW: W[N,K] adjacent K, scales and zeros [N,K/group] in row order.
// NATIVE: AWQ GEMM words [K,N/8] with nibble order 0,2,4,6,1,3,5,7 or
// GPTQ words [K/8,N] in ascending K. Group metadata [K/group,N], with
// packed zeros along N in AWQ or sequential order respectively.
// GPTQ_V1: as native GPTQ, add one to each stored 4-bit zero point.
enum { BS_INT4_ROW = 0, BS_INT4_NATIVE = 1, BS_INT4_GPTQ_V1 = 2 };
typedef struct {
    const uint16_t *scales;
    const void *zeros;
    uint32_t zero_bits, packing;
} bs_int4_scales_t;

typedef struct {
    void *data;
    const void *scales;
    uint64_t shape[4];
    uint64_t bytes;
    uint32_t rank;
    bs_dtype_t dtype;
    int32_t device;
    uint32_t block_elements;
} bs_tensor_t;

// Host-only ABI probes work even when a CUDA context cannot be created.
uint32_t bs_abi_version(void);
uint64_t bs_tensor_size(void);
// Returns a static, NUL-terminated name. The caller must not free it.
const char *bs_status_name(bs_status_t status);
// Checks descriptor structure only. Never reads the referenced device memory.
bs_status_t bs_validate_tensor(const bs_tensor_t *tensor);

// All device work is ordered on nonblocking streams. Pass devices in rank
// order and serialize collectives on one pair of streams per runtime. For
// graph capture begin BOTH streams before submitting a collective and launch
// both graphs before synchronizing either. Runtime outlives child handles.
// Operations return launch status. Use stream_sync to observe execution errors.
bs_status_t bs_stream_create(bs_runtime_t *runtime, int32_t device, void **out);
bs_status_t bs_stream_destroy(void *stream);
bs_status_t bs_stream_sync(void *stream);
bs_status_t bs_alloc(bs_runtime_t *runtime, int32_t device, uint64_t bytes, void **out);
bs_status_t bs_free(int32_t device, void *ptr);
// Blocking UVA copy. Drain outstanding compute before accessing the buffers.
bs_status_t bs_memcpy(int32_t device, void *dst, const void *src, uint64_t bytes);
bs_status_t bs_runtime_create(const int32_t *devices, uint32_t count, bs_runtime_t **out);
bs_status_t bs_runtime_destroy(bs_runtime_t *runtime);
bs_status_t bs_uva_enable_peer_access(bs_runtime_t *runtime, int32_t src, int32_t dst);
// VMM copies exactly the requested length. NULL host discards / zero-fills.
// Quiesce both ranks before unmapping. The reservation survives sleep.
bs_status_t bs_vmm_reserve(bs_runtime_t *runtime, int32_t device, uint64_t bytes, bs_vmm_t **out);
bs_status_t bs_vmm_address(bs_vmm_t *allocation, void **out);
bs_status_t bs_vmm_sleep(bs_vmm_t *allocation, void *host, uint64_t bytes);
bs_status_t bs_vmm_restore(bs_vmm_t *allocation, const void *host, uint64_t bytes);
bs_status_t bs_vmm_release(bs_vmm_t *allocation);
bs_status_t bs_linear_dispatch(bs_runtime_t *runtime, const bs_tensor_t *weights,
                               const bs_tensor_t *input, bs_tensor_t *output, void *stream);
bs_status_t bs_gemv(bs_runtime_t *runtime, const bs_tensor_t *weights, const bs_tensor_t *input,
                    bs_tensor_t *output, void *stream);
bs_status_t bs_gemm(bs_runtime_t *runtime, const bs_tensor_t *weights, const bs_tensor_t *input,
                    bs_tensor_t *output, void *stream);
bs_status_t bs_all_reduce_sum(bs_runtime_t *runtime, bs_tensor_t *peers, uint32_t count,
                              void *const *streams);
// Plain causal GQA. Q and O [rows,q_heads,128] BF16, separate K/V caches
// [pages,16,kv_heads,128] E4M3 or BF16. seq_len includes current rows.
bs_status_t bs_attention(bs_runtime_t *runtime, const bs_tensor_t *query, const bs_tensor_t *keys,
                         const bs_tensor_t *values, const int32_t *block_table, uint32_t seq_len,
                         uint32_t window, bs_tensor_t *output, void *stream);

// Split cache, byte-for-byte KvCompressionConfig::layout(total_heads,128).
// Each physical page holds all K followed by all V, each in token, visit,
// head, group order. Integer groups start with LE FP16 scale and u8 zero.
enum {
    BS_KV_BF16 = 1, BS_KV_FP16 = 2, BS_KV_FP8_E4M3 = 3, BS_KV_FP8_E5M2 = 4,
    BS_KV_INT8 = 5, BS_KV_INT4 = 6, BS_KV_NVFP4 = 7,
};
typedef struct {
    uint32_t k_dtype, v_dtype, k_group_size, v_group_size, block_tokens;
} bs_kv_config_t;
typedef struct {
    bs_kv_config_t config;
    int32_t device, total_heads, first_head, kv_heads;
    uint32_t pages;
    uint64_t bytes;
    uint8_t *data;
    const int32_t *table;
    int32_t *error;
} bs_kv_cache_t;
// The host descriptor selects a contiguous range of stored heads for one
// visit. All pointers in it are device pointers. Supply distinct, in-range
// physical pages for the visible logical pages. K,V [rows,kv_heads,128]
// are F32 or BF16. Optional zero-initialized error is set to BS_INVALID_ARGUMENT
// on non-finite inputs or scale overflow. Discard those writes after sync.
bs_status_t bs_kv_append(bs_runtime_t *runtime, const bs_kv_cache_t *cache,
                         const bs_tensor_t *keys, const bs_tensor_t *values, uint32_t start,
                         void *stream);
// Q and output [rows,q_heads,128] BF16. seq_len includes the appended
// rows. Causal, with window=0 for global attention.
bs_status_t bs_paged_attention(bs_runtime_t *runtime, const bs_kv_cache_t *cache,
                               const bs_tensor_t *query, uint32_t seq_len, uint32_t window,
                               bs_tensor_t *output, void *stream);
// experts points to two device tensor descriptions on the host, w13
// [E,2*hidden,K], w2 [E,K,hidden]. Rank r owns [r*E,(r+1)*E).
// indices and scores are [rows,8] global IDs and gamma. Output is local BF16.
bs_status_t bs_moe(bs_runtime_t *runtime, const bs_tensor_t *input, const bs_tensor_t *experts,
                   const int32_t *indices, const float *scores, uint32_t top_k, bs_tensor_t *output,
                   void *stream);
bs_status_t bs_graph_begin(bs_runtime_t *runtime, void *stream);
bs_status_t bs_graph_end(bs_runtime_t *runtime, void *stream, bs_graph_t **out);
bs_status_t bs_graph_launch(bs_graph_t *graph, void *stream);
bs_status_t bs_graph_destroy(bs_graph_t *graph);

// All following pointers except parameter records are device pointers. Untyped
// activation pointers are BF16. Consecutive rows are dense unless noted.
// Export the same input packing used by GEMV/M. row_scale is amax (NV),
// dequant scale (PTPC) or unused (MX). blocks is unused for PTPC.
// MXFP4 activations use ceil(log2(amax32/6)) and E2M1 RNE.
// For PTPC weight loads pass weight=1 and optional TP-reduced channel maxima.
bs_status_t bs_quantize(bs_dtype_t format, const void *x, uint8_t *codes, uint8_t *blocks,
                        float *row_scale, const float *channel_max, int32_t weight, int32_t rows,
                        int32_t width, void *stream);
// gamma[width] is optional. draft performs the intermediate BF16 round.
// Optional residual is updated with the rounded sum (draft AddNorm).
bs_status_t bs_rms_norm(const void *x, bs_dtype_t dtype, const void *gamma, void *residual,
                        void *out, int32_t rows, int32_t width, int32_t draft, void *stream);
bs_status_t bs_softcap(float *logits, int32_t rows, int32_t stride, int32_t valid, void *stream);
bs_status_t bs_rope(void *x, const int32_t *positions, int32_t rows, int32_t heads, void *stream);
bs_status_t bs_swiglu(const void *gate_up, void *out, int32_t rows, int32_t width, void *stream);
// Local vocabulary [count,2304] starts at global ID first. Nonlocal IDs
// contribute zero. AllReduce before applying embed_norm.
bs_status_t bs_embedding(const int32_t *ids, const void *weights, int32_t first, int32_t count,
                         void *out, int32_t rows, void *stream);
// R0 stays FP32 between the attention and MLP updates. Pass NULL partial
// at a six-layer block boundary. The second operation rounds once to BF16.
bs_status_t bs_residual_start(const void *partial, const void *attention, float *r0, int32_t rows,
                              void *stream);
bs_status_t bs_residual_finish(const float *r0, const void *mlp, void *partial, int32_t rows,
                               void *stream);
// sources [depth,rows,2304], last_f32 optionally replaces the last source.
// queries [count,2304] are unscaled. out [count,rows,2304] stays FP32.
bs_status_t bs_attn_res(const void *sources, const float *last_f32, const float *queries,
                        float *out, int32_t rows, int32_t depth, int32_t count, void *stream);
// One stream (Q/K/V/MLP) in a pass. Pass 0 bypasses the gate, passes 1 and
// 2 use the previous bank's mixed message. All weight pointers are BF16.
bs_status_t bs_loop_controller(const float *dst, const float *message, const void *down,
                               const void *gain, const void *forget, const void *gamma, void *out,
                               int32_t rows, int32_t pass, void *stream);
// History [3,width], oldest first, initially zero. Forward never mutates it.
// Static weights [width,4]. Dynamic weights [4,width] take projected delta
// [rows,width/128,4]. Commit only the anchor and accepted input prefix.
bs_status_t bs_short_conv(const void *x, const void *history, const void *weights,
                          const void *delta, void *out, int32_t rows, int32_t width, void *stream);
bs_status_t bs_history_commit(void *history, const void *x, int32_t committed, int32_t width,
                              void *stream);
// side 0 prepares, side 1 finishes. Reuse the same projected delta from
// prepare [rows,2,2,width/16] for both. base is [2,2,width].
bs_status_t bs_draft_conv(const void *x, const void *base, const void *delta, void *out,
                          int32_t rows, int32_t width, int32_t side, void *stream);

// Single request, one rank. Q/R/gate/sink are raw BF16 projection outputs
// [rows,12,128/16/128/1]. K/V are BF16 after convolution [rows,4,128].
// Learned clip scales [12,128/16], relative projection [16,1024].
// cache [pages,16,4,256] interleaves K,V by head. table maps logical
// pages, including staged speculative slots. Keep all visible pages distinct.
// Optional nonnegative device position overrides start on graph replay.
// The caller supplies valid indices and storage for [start,start+rows).
typedef struct {
    const void *q;
    const void *r;
    const void *gate;
    const void *sink;
    const void *k;
    const void *v;
    const void *q_scale;
    const void *r_scale;
    const void *projection;
    uint8_t *cache;
    const int32_t *table;
    const int32_t *position;
    void *out;
    int32_t start;
    int32_t rows;
    int32_t window;
} bs_target_attn_t;
bs_status_t bs_target_attention(const bs_target_attn_t *params, void *stream);
// Already normalized and rotated draft Q [rows,16,128]. Context cache as
// above in BF16. Temporary K,V [rows,4,128] stay outside the context cache.
// Context write skips negative slots. rows in draft attention is 1..8.
bs_status_t bs_draft_store(const void *k, const void *v, void *cache, const int32_t *slots,
                           int32_t rows, void *stream);
bs_status_t bs_draft_attention(const void *q, const void *cache, const int32_t *table,
                               const void *tmp_k, const void *tmp_v, void *out, int32_t start,
                               int32_t rows, void *stream);

// logits [rows,128], bias [128], indices and gamma [rows,8].
bs_status_t bs_route(const float *logits, const float *bias, int32_t *indices, float *gamma,
                     int32_t rows, void *stream);
bs_status_t bs_situ(const void *gate_up, const float *gamma, void *out, int32_t slots,
                    int32_t width, void *stream);

// One seven-step block. Gather raw vocabulary scores in rank order first.
// books [201024,256], projection [256,2304], hidden [7,2304] excludes anchor.
// ids/unary/used [7,16], scores [7,16,16], proposals [7]. used retains
// the conditional pre-temperature scores for sparse rejection sampling.
typedef struct {
    const float *logits;
    const void *hidden;
    const void *projection;
    const void *predecessor;
    const void *successor;
    int32_t *ids;
    float *unary;
    float *scores;
    float *used;
    int32_t *proposals;
    int32_t stride;
    int32_t valid;
    int32_t anchor;
    int32_t start;
    float temperature;
    uint64_t seed;
} bs_selector_t;
bs_status_t bs_select(const bs_selector_t *params, void *stream);
// TP alternative to gathering dense logits. Compute each shard on its own
// rank. After both streams complete, pass their [7,16] results directly by
// UVA to bs_select_tp. The dense logits and stride fields are then unused.
// valid in the selector is still the global vocabulary limit.
typedef struct {
    float score;
    int32_t id;
} bs_candidate_t;
bs_status_t bs_top16_shard(const float *logits, int32_t stride, int32_t first, int32_t valid,
                           bs_candidate_t *out, void *stream);
bs_status_t bs_select_tp(const bs_selector_t *params, const bs_candidate_t *left,
                         const bs_candidate_t *right, void *stream);
#ifdef __cplusplus
}
#endif
#endif
