#pragma once
#include "common.cuh"

// 2048-channel streams with a 256-channel low-rank mixer. Residuals
// and normalized values are row-major [rows, n_streams, 2048].
namespace hyperconnection {
// Launch one block per stream per token. Standalone normalization uses
// 128 threads. The fused write uses 256 and accepts null weight/norm
// for a materialization boundary.
__global__ void normalize(const BF *res, const BF *weight, BF *norm, int n_streams);
__global__ void write_norm(BF *res, const BF *y, const BF *inj, const BF *weight, BF *norm,
                           int n_streams);

// Accepts three or four streams. wd contains the packed low-rank rows
// followed by a padded 16-row injection tile when inj is non-null.
// wu is row-major. physical includes dispatch padding. Only the first
// rows are read or written. A non-null tap also receives the mixed row.
void read(const BF *norm, const BF *wd, const BF *wu, BF *mix, BF *inj, BF *x, BF *tap, int rows,
          int physical, int n_streams, Stream stream, int tap_stride = 2048);
} // namespace hyperconnection
