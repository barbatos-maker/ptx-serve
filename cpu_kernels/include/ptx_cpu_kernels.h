#ifndef PTX_CPU_KERNELS_H
#define PTX_CPU_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Linux x86-64, ABI v1. Link with -lstdc++ -lm -pthread. Handles are owned
 * by the caller. Drain their users before destroy/free. No CUDA dependency. */
#define BS_CPU_ABI_VERSION 1u
#define BS_CPU_SKIP UINT32_MAX

enum {
    BS_CPU_OK = 0, BS_CPU_INVALID = 1, BS_CPU_UNSUPPORTED = 2, BS_CPU_NOMEM = 3,
    BS_CPU_IO = 5, BS_CPU_FORMAT = 6, BS_CPU_RANGE = 7, BS_CPU_AFFINITY = 8,
    BS_CPU_STALE = 9, BS_CPU_BUSY = 10
};
enum {
    BS_CPU_LATENT = 768, BS_CPU_FFN = 4096, BS_CPU_EXPERTS = 512,
    BS_CPU_TOP_K = 10, BS_CPU_BATCH = 8, BS_CPU_ROUTES = 80,
    BS_CPU_MATRIX_BYTES = 1671168, BS_CPU_PAIR_BYTES = 3342336,
    BS_CPU_RANK_BYTES = 1671168
};
/* AUTO selects VNNI on CT211. BF16 trades throughput for accuracy. */
enum { BS_CPU_AUTO = 0, BS_CPU_BF16 = 1, BS_CPU_VNNI = 2 };

typedef struct bs_cpu_pool bs_cpu_pool;
typedef struct bs_cpu_experts bs_cpu_experts;
typedef struct bs_expert_lru bs_expert_lru;

/* threads=0 selects up to 12 allowed hardware threads. A pool serializes
 * forward calls and owns reusable scratch. The caller keeps its affinity. */
int32_t bs_cpu_pool_create(uint32_t threads, bs_cpu_pool **out);
uint32_t bs_cpu_pool_threads(const bs_cpu_pool *pool);
/* Dispatch an empty job. Measures publish to last worker start in ns. */
int32_t bs_cpu_pool_probe(bs_cpu_pool *pool, uint64_t *ns);
void bs_cpu_pool_destroy(bs_cpu_pool *pool);

/* One TensorInfo per matrix from the GGUF v3 index. offset is absolute in
 * that shard, ne is in file order, type is the GGML type number (39).
 * The caller resolves blk.<layer>.ffn_{up,down}_exps.weight independently. */
typedef struct {
    const char *path;
    uint64_t offset;
    uint64_t ne[4];
    uint32_t type;
} bs_cpu_gguf_tensor;

typedef struct {
    uint64_t bytes, outside_sample;
    uint32_t min_exponent, max_exponent;
} bs_cpu_load_info;

/* Read-only preflight for multiple layers. All fields are bytes. The
 * cgroup value "max" is UINT64_MAX. A check reserves no memory. Each
 * load re-reads the counters while holding the loader lock. */
typedef struct {
    uint64_t memory_max, memory_current, mem_total, mem_available;
    uint64_t inactive_file, active_file, file_dirty, file_writeback;
} bs_cpu_ram_snapshot;
int32_t bs_cpu_ram_read(bs_cpu_ram_snapshot *out);
int32_t bs_cpu_ram_check(const bs_cpu_ram_snapshot *snapshot, uint64_t bytes);

/* Reads [first, first+count) of both matrices. budget_bytes limits new
 * anonymous payload bytes. Keep other runtime reserves out of this budget.
 * Only the selected experts are read. Failure leaves *out null. Immutable
 * handles may be shared by pools. Free whole handles after draining readers
 * to drop anonymous pages for level-1 sleep. Wake by loading them again. */
int32_t bs_cpu_experts_load(const bs_cpu_gguf_tensor *up, const bs_cpu_gguf_tensor *down,
                            uint32_t first, uint32_t count, uint64_t budget_bytes,
                            bs_cpu_experts **out, bs_cpu_load_info *info);
void bs_cpu_experts_free(bs_cpu_experts *experts);

/* Produce one TP half in caller-owned staging memory, in order
 * up codes, up scales, down codes, down scales (spec 4.1). */
int32_t bs_cpu_experts_pack_rank(const bs_cpu_experts *experts, uint32_t id,
                                 uint32_t gpu_rank, uint8_t *dst, uint64_t bytes);
/* Returns zero for the reserved code 255. Loading that code is an error. */
float bs_cpu_ue8m0(uint8_t exponent);

/* Optional router. logits[M][512], bias[512], output arrays [M][10].
 * Bias affects ranking only. alpha includes normalization and factor 3.16. */
int32_t bs_cpu_moe_top10(uint32_t batch, const float *logits, const float *bias,
                         uint32_t *ids, float *alpha);

typedef struct {
    uint32_t mode, threads, unique_experts, routes;
    /* fallback_rows counts each output row with any FP64 work once. */
    uint32_t fallback_rows, quant_range_errors, max_abs_q;
    float max_up;
} bs_cpu_forward_stats;

/* Synchronous cold partial before routed RMS. latent and out are contiguous
 * F32 [M][768], 1 <= M <= 8. ids and alpha are [M][10] in router order.
 * Pass BS_CPU_SKIP for hits. Selected ids must be distinct per token.
 * out = sum alpha * down(phi(up(latent))). No output is published on error.
 * stats is optional. VNNI uses 32-value Q8_1 blocks without saturation.
 * A scale below 2^-14 retains FP32 precision instead of FP16 subnormal
 * rounding. This can differ from a GPU that stores every scale in FP16.
 * Extreme weights or inputs use checked FP64 dots (fallback_rows). */
int32_t bs_cpu_moe_mxfp4_forward(bs_cpu_pool *pool, const bs_cpu_experts *experts,
                                 uint32_t mode, uint32_t batch, const float *latent,
                                 const uint32_t *ids, const float *alpha, float *out,
                                 bs_cpu_forward_stats *stats);

/* One cache per model/layout epoch. Every slot contains complementary
 * shards on both ranks. The controller never allocates or accesses VRAM. */
typedef struct { uint32_t layer_id, expert_id; } bs_expert_key;
typedef struct { uint32_t gpu_rank, slot_idx; } bs_expert_location;
typedef struct {
    bs_expert_key key;
    bs_expert_location rank[2];
    uint64_t generation;
} bs_expert_slot;
typedef struct {
    uint32_t request_index;
    bs_expert_slot slot;
} bs_expert_hit;
typedef struct {
    uint64_t lease;
    uint32_t hit_count, miss_count, promote_count;
    bs_expert_hit gpu_hits[BS_CPU_ROUTES];
    uint32_t cpu_misses[BS_CPU_ROUTES]; /* request indices, including Loading */
    bs_expert_slot async_promote_candidates[BS_CPU_BATCH];
} bs_expert_plan;
typedef struct {
    uint64_t hits, misses, reservations, promotions, cancellations, evictions;
    uint32_t capacity, ready, pinned, loading;
} bs_expert_lru_stats_t;

int32_t bs_expert_lru_create(uint64_t total_vram_bytes, bs_expert_lru **out);
void bs_expert_lru_destroy(bs_expert_lru *cache);

/* Thread-safe. Submit nondecreasing decode steps, up to 80 routes per
 * call. Repeated keys share a pin. max_promotions is a cumulative per-step
 * limit (normally M, 0 to disable). Promotions are also CPU misses this step.
 * Within a batch, prioritize distinct-step frequency over the last 64 steps,
 * then ascending (layer,expert). At most 128 concurrent hit leases. */
int32_t bs_expert_lru_lookup_and_plan(bs_expert_lru *cache, uint64_t step,
                                      const bs_expert_key *requests, uint32_t count,
                                      uint32_t max_promotions, bs_expert_plan *out);
/* For global priority across layers, use max_promotions=0 in all lookups
 * and call this once at the end of the step. Returns only reservations. */
int32_t bs_expert_lru_plan_promotions(bs_expert_lru *cache, uint64_t step,
                                      uint32_t max_promotions, bs_expert_plan *out);
/* Terminal upload completion. Call after BOTH writers have stopped. Mask 3
 * publishes both halves. Any other two-bit mask cancels the reservation.
 * An evicted slot can be overwritten as soon as the reservation is issued. */
int32_t bs_expert_lru_commit_evict(bs_expert_lru *cache, const bs_expert_slot *slot,
                                   uint32_t completed_rank_mask);
/* Release once after both ranks' read events complete. Lease 0 is a no-op.
 * A released slot rejoins the MRU end in first-touch order. */
int32_t bs_expert_lru_release(bs_expert_lru *cache, uint64_t lease);
int32_t bs_expert_lru_stats(bs_expert_lru *cache, bs_expert_lru_stats_t *out);
/* Drain device work first. Invalidates leases, generations and history. */
int32_t bs_expert_lru_reset(bs_expert_lru *cache);

#ifdef __cplusplus
}
#endif
#endif
