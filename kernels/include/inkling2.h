#pragma once
#include "ptx_kernels.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct bs_inkling bs_inkling;
typedef struct {
    const char *name;
    size_t file_offset;
    int fd;
    size_t offset, scale, bytes;
    int rows, split; // 0 replicated, 1 output/EP, 2 input
} InkTensor;
typedef struct {
    int positions[64], ids[64], sequence[64], base[64];
    float temperature;
    uint64_t seed;
} InkInput;
typedef struct {
    bs_candidate_t best[64];
    int proposals[56], candidates[896];
    float scores[896];
} InkOutput;

// Model-private API. Tensor descriptors and open file handles are borrowed only
// during creation. All requests are synchronous and externally serialized.
bs_status_t bs_inkling_create(const InkTensor *, size_t, size_t, size_t, size_t,
                              const bs_kv_config_t *, bs_inkling **);
// Allocated target global and window bytes on one GPU, excluding draft and convolution.
size_t bs_inkling_kv_bytes(const bs_inkling *);
bs_status_t bs_inkling_run(bs_inkling *, const InkInput *, int batch, int width, int flags,
                           InkOutput *, float *logits);
bs_status_t bs_inkling_warm(bs_inkling *, int batch);
bs_status_t bs_inkling_suspend(bs_inkling *, int wake);
bs_status_t bs_inkling_prefix(bs_inkling *, int length, int seq, int base, void *data,
                              size_t *bytes, int restore);
void bs_inkling_destroy(bs_inkling *);
#ifdef __cplusplus
}
#endif
