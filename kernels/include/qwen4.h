#pragma once
#include <stddef.h>
#include "ptx_kernels.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct bs_qwen4 bs_qwen4;
typedef struct bs_q4_reader bs_q4_reader;
typedef struct {
    int32_t fd, shard;
    size_t bytes;
} Q4File;
// The open file descriptors are borrowed until bs_q4_reader_destroy.
bs_q4_reader *bs_q4_reader_start(const Q4File *files, size_t n);
void bs_q4_reader_destroy(bs_q4_reader *);
// Borrowed only during synchronous loading. Offsets address one TP rank.
typedef struct {
    const char *name;
    const void *src;
    size_t offset, scale, bytes;
    int32_t rows, split, shard;
    size_t file_offset;
} Q4Tensor;
typedef struct {
    int32_t seq[8], pos[8], ids[64];
} Q4Input;
typedef struct {
    bs_candidate_t best[64];
    int32_t proposals[56];
} Q4Output;
enum { Q4_PREFILL = 1, Q4_CONTEXT = 2, Q4_PROPOSE = 4, Q4_NO_HEAD = 8 };
bs_status_t bs_qwen4_create(size_t bytes, int capacity, int batch, int draft, int graphs,
                            const bs_kv_config_t *kv, bs_qwen4 **out);
bs_status_t bs_qwen4_upload(bs_qwen4 *, const Q4Tensor *, size_t count, int wake, bs_q4_reader *);
bs_status_t bs_qwen4_capture(bs_qwen4 *, int batch);
// Invoked synchronously on the calling CPU thread, while the first layer
// executes. Fill batch * width * 2048 BF16s in the supplied pinned array.
typedef int32_t (*Q4Lookup)(void *context, uint16_t *rows);
bs_status_t bs_qwen4_run(bs_qwen4 *, const Q4Input *, Q4Lookup lookup, void *context, int batch,
                         int width, int flags, Q4Output *, float *logits);
bs_status_t bs_qwen4_sleep(bs_qwen4 *);
void bs_qwen4_destroy(bs_qwen4 *);
#ifdef __cplusplus
}
#endif
