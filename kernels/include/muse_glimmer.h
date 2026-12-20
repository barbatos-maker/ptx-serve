#pragma once
#include "ptx_kernels.h"
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { MUSE_ROWS = 256, MUSE_BATCH = 8, MUSE_VOCAB = 202048 };
typedef struct bs_muse bs_muse_t;

// One range per source tensor, in increasing shard and file offset order.
// rows and row_bytes refer to the local (TP-sliced) tensor. All source
// descriptors are borrowed only during the synchronous upload.
typedef struct {
    const uint8_t *src;
    int32_t slot, rows, row_bytes, split;
} MuseTensor;

typedef struct {
    uint32_t ids[MUSE_ROWS];
    int32_t seq[MUSE_BATCH], pos[MUSE_BATCH], pitch;
    uint64_t seed;
    float temperature;
    int32_t write_logits;
} MuseInput;

typedef struct {
    bs_candidate_t best[MUSE_BATCH * 16];
    uint32_t proposals[MUSE_BATCH * 15];
    bs_candidate_t conditional[MUSE_BATCH * 15 * 16];
} MuseOutput;

typedef struct {
    uintptr_t model[2], state[2];
    size_t kv_bytes, state_bytes, weight_bytes;
} MuseMemory;

bs_status_t bs_muse_create(int capacity, int batch, int graphs, const bs_kv_config_t *kv,
                           const bs_kv_config_t *swa, int qat, int draft, bs_muse_t **out);
bs_status_t bs_muse_upload(bs_muse_t *, const MuseTensor *, size_t count, int wake);
bs_status_t bs_muse_memory(bs_muse_t *, MuseMemory *);
bs_status_t bs_muse_capture(bs_muse_t *, int batch);
// For prefill, batch=1 and width consecutive inputs in the same sequence.
// For decode, width=1 and a distinct sequence per input. Optional logits
// mode 1 captures prefill context. Mode 2 proposes and verifies width=16
// with batch*16 output rows. Mode 3 scores every supplied causal input.
// Optional logits must have space for output rows * MUSE_VOCAB floats.
bs_status_t bs_muse_run(bs_muse_t *, const MuseInput *, int batch, int width, int mode,
                        MuseOutput *, float *logits);
// After a successful batch-one head, return 20 candidates per rank and
// sum(exp(logit - rank_max)) for each of the two rank-local rows.
bs_status_t bs_muse_top20(bs_muse_t *, int row, bs_candidate_t *candidates, float *sums);
// Duplicate an already-prefilled sequence into an independent empty slot.
bs_status_t bs_muse_fork(bs_muse_t *, int src, int dst, int length, int draft);
bs_status_t bs_muse_sleep(bs_muse_t *);
void bs_muse_destroy(bs_muse_t *);

#ifdef __cplusplus
}
#endif
