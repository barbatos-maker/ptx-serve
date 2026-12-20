// CUDA 13 SM120 plans. Use the reduction schemes recorded from the
// reference, including the BF16 workspace for partial output reduction.
// CUDA Graph capture records the chosen device kernels, not the descriptors.
bs_status_t Rank::matmul(const void *a, const void *b, void *c, int m, int n, int k, bool fp32,
                         bool f8, int parts) {
    auto handle = rt->lt[rank];
    auto input = f8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
    auto out = fp32 ? CUDA_R_32F : CUDA_R_16BF;
    cublasLtMatmulDescOpaque_t op;
    cublasLtMatrixLayoutOpaque_t A, B, C;
    cublasOperation_t trans = CUBLAS_OP_T;
#define LT(call)                                                                                   \
    do {                                                                                           \
        auto code = (call);                                                                        \
        if (code != CUBLAS_STATUS_SUCCESS) {                                                       \
            if (getenv("BS_CUDA_DIAGNOSTICS"))                                                     \
                fprintf(stderr, "Lt line %d m=%d n=%d k=%d code=%d\n", __LINE__, m, n, k,          \
                        int(code));                                                                \
            return BS_CUDA_ERROR;                                                                  \
        }                                                                                          \
    } while (0)
    LT(cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    LT(cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    LT(cublasLtMatrixLayoutInit(&A, input, k, n, k));
    LT(cublasLtMatrixLayoutInit(&B, input, k, m, k));
    LT(cublasLtMatrixLayoutInit(&C, out, n, m, n));
    cublasLtMatmulAlgo_t plan{};
    bool fixed = !f8;
    if (fixed) {
        LT(cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, input, input, out, out,
                                  21, &plan));
        bool wide = n == 4304 || n == 3280;
        auto tile = wide ? CUBLASLT_MATMUL_TILE_64x64 : CUBLASLT_MATMUL_TILE_32x32;
        auto stages = wide                  ? CUBLASLT_MATMUL_STAGES_32x6
                      : (n == 16 || !parts) ? CUBLASLT_MATMUL_STAGES_128x2
                                            : CUBLASLT_MATMUL_STAGES_64x2;
        auto reduction = n == 4304 ? CUBLASLT_REDUCTION_SCHEME_INPLACE
                         : n == 16 ? CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE
                                   : CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE;
        LT(cublasLtMatmulAlgoConfigSetAttribute(&plan, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile,
                                                sizeof(tile)));
        LT(cublasLtMatmulAlgoConfigSetAttribute(&plan, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages,
                                                sizeof(stages)));
        if (parts)
            LT(cublasLtMatmulAlgoConfigSetAttribute(&plan, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &parts,
                                                    sizeof(parts)));
        if (parts)
            LT(cublasLtMatmulAlgoConfigSetAttribute(&plan, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                    &reduction, sizeof(reduction)));
    }
    float one = 1, zero = 0;
    LT(cublasLtMatmul(handle, &op, &one, a, &A, b, &B, &zero, c, &C, c, &C, fixed ? &plan : nullptr,
                      w.scratch.base, parts ? w.scratch.size : 0, s));
#undef LT
    return BS_OK;
}
