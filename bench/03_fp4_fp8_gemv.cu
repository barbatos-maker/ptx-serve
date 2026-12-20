#include "common.cuh"
#include "modules.cuh"
#include "mxfp4.h"
#include <cublasLt.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cstring>
#include <random>
#include <set>
#include <string>

enum Format { NV, MX, F8 };
constexpr const char* formats[] = {"NVFP4", "MXFP4", "FP8"};
using Byte = unsigned char;
struct Shape { Format f; int k, n; };
struct Input {
    const Byte *q, *s;
    const float* channel;
};
struct Problem {
    Input w, x;
    float* y;
    int k, n, m;
    float alpha;
};

template<bool FP8>
__device__ __forceinline__ float2 decode(unsigned short pair) {
    unsigned bits;
    if constexpr (FP8) {
        asm("cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(bits) : "h"(pair));
    } else {
        asm("{ .reg .b8 lo, hi; mov.b16 {lo,hi},%1; cvt.rn.f16x2.e2m1x2 %0,lo; }"
            : "=r"(bits) : "h"(pair));
    }
    __half2 h;
    memcpy(&h, &bits, sizeof(bits));
    return __half22float2(h);
}

template<Format F>
__device__ __forceinline__ float scale(const Byte* s, int i) {
    if constexpr (F == NV) return decode<true>(s[i / 16]).x;
    if constexpr (F == MX) return __uint_as_float(unsigned(s[i / 32]) << 23);
    return 1;
}

__device__ __forceinline__ unsigned word(const Byte* p, int i) {
    return reinterpret_cast<const unsigned*>(p)[i];
}

// One warp per output channel. Each lane consumes a 32-bit packet and
// reuses the decoded weights across M activation vectors.
template<Format F, int M>
__global__ void gemv(Problem p) {
    constexpr int pack = F == F8 ? 4 : 8, shift = 64 / pack;
    int n = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x % 32, stride = p.k / pack;
    float sums[M]{};
    for (int j = lane; j < stride; j += 32) {
        unsigned w = word(p.w.q, n*stride + j);
        float sw = scale<F>(p.w.s, n*p.k + j*pack);
        float2 a[pack/2];
        #pragma unroll
        for (int i = 0; i < pack/2; ++i) a[i] = decode<F == F8>(w >> (i*shift));
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            unsigned x = word(p.x.q, m*stride + j);
            float sx = scale<F>(p.x.s, m*p.k + j*pack);
            float sum = 0;
            #pragma unroll
            for (int i = 0; i < pack/2; ++i) {
                float2 b = decode<F == F8>(x >> (i*shift));
                sum += a[i].x * b.x + a[i].y * b.y;
            }
            sums[m] += sum * (sw * sx);
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        for (int delta = 16; delta; delta /= 2)
            sums[m] += __shfl_down_sync(0xffffffff, sums[m], delta);
        if (!lane) p.y[m*p.n+n] = sums[m] * (F == F8 ? p.w.channel[n] : p.alpha);
    }
}

// A = W (16 output channels), B = X^T (8 tokens). Each lane supplies
// 4 A words and 2 B words. Selectors {0,0} take A scales from lanes
// 0 and 1 of each quad, and B scales from lane 0.
template<Format F>
__device__ __forceinline__ void mma(float4& d, uint4 a, uint2 b, unsigned sa, unsigned sb) {
#define FRAGS "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}"
#define ARGS "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w) : \
             "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y)
    if constexpr (F == NV) {
        asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
            ".f32.e2m1.e2m1.f32.ue4m3 " FRAGS ", %10, {0,0}, %11, {0,0};"
            : ARGS, "r"(sa), "r"(sb));
    } else if constexpr (F == MX) {
        asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X"
            ".f32.e2m1.e2m1.f32.ue8m0 " FRAGS ", %10, {0,0}, %11, {0,0};"
            : ARGS, "r"(sa), "r"(sb));
    } else {
        asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 " FRAGS ";" : ARGS);
    }
#undef ARGS
#undef FRAGS
}
template<Format F>
__device__ __forceinline__ unsigned scales(const Byte* s, int tile) {
    if constexpr (F == NV) return word(s, tile);
    if constexpr (F == MX) return reinterpret_cast<const unsigned short*>(s)[tile];
    return 0;
}

// Decode uses K-split warps in a CTA. Prefill assigns separate token
// tiles to warps. K is always a multiple of 64 and N a multiple of 16.
template<Format F, bool Split>
__global__ void tensor(Problem p) {
    constexpr int warps = Split ? 8 : 4;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int n = blockIdx.x * 16 + lane / 4;
    int m = Split ? 0 : (blockIdx.y * warps + warp) * 8;
    int tiles = p.k / (F == F8 ? 32 : 64);
    float4 acc{};
    // For M < 8 the fixture has backing for the unused B rows.
    for (int t = Split ? warp : 0; t < tiles; t += Split ? warps : 1) {
        int ia = (n*tiles+t)*8 + lane%4;
        int ib = ((m+lane/4)*tiles+t)*8 + lane%4;
        int row8 = 8*tiles*8;
        uint4 a = make_uint4(word(p.w.q, ia), word(p.w.q, ia+row8),
                             word(p.w.q, ia+4), word(p.w.q, ia+row8+4));
        uint2 b = make_uint2(word(p.x.q, ib), word(p.x.q, ib+4));
        unsigned sa = scales<F>(p.w.s, (n+(lane%2)*8)*tiles+t);
        unsigned sb = scales<F>(p.x.s, (m+lane/4)*tiles+t);
        mma<F>(acc, a, b, sa, sb);
    }
    if constexpr (Split) {
        __shared__ float4 partial[warps][32];
        partial[warp][lane] = acc;
        __syncthreads();
        if (warp) return;
        #pragma unroll
        for (int i = 1; i < warps; ++i) {
            float4 v = partial[i][lane];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    int token = m + (lane%4)*2;
    float s0 = F == F8 ? p.w.channel[n] : p.alpha;
    float s1 = F == F8 ? p.w.channel[n+8] : p.alpha;
    if (token < p.m) {
        p.y[token*p.n+n] = acc.x * s0;
        p.y[token*p.n+n+8] = acc.z * s1;
    }
    if (token+1 < p.m) {
        p.y[(token+1)*p.n+n] = acc.y * s0;
        p.y[(token+1)*p.n+n+8] = acc.w * s1;
    }
}

__global__ void channel_scale(float* y, const float* s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] *= s[i % n];
}

static float e4m3(Byte v) {
    int exp = (v >> 3) & 15;
    float mag = std::ldexp(float((v & 7) + (exp ? 8 : 0)), (exp ? exp : 1) - 10);
    return (v & 128) ? -mag : mag;
}

// cuBLASLt groups four neighboring scales on the K axis in 128-row tiles.
std::vector<Byte> swizzle(const std::vector<Byte>& src, int rows, int cols) {
    CHECK(rows % 128 == 0 && cols % 4 == 0, "scale layout");
    std::vector<Byte> dst(src.size());
    for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) {
        int tile = (r/128)*(cols/4) + c/4;
        dst[tile*512 + (r%32)*16 + (r%128)/32*4 + c%4] = src[r*cols+c];
    }
    return dst;
}

template<class T>
void replicate(Device<T>& d, const std::vector<T>& src, int copies) {
    if (src.empty()) return;
    d.alloc(src.size() * copies);
    size_t bytes = src.size() * sizeof(T);
    CUDA(cudaMemcpy(d.p, src.data(), bytes, cudaMemcpyHostToDevice));
    for (int i = 1; i < copies; i *= 2)
        CUDA(cudaMemcpy(d.p + i*src.size(), d.p, std::min(i, copies-i)*bytes, cudaMemcpyDeviceToDevice));
}

struct Matrix {
    Device<Byte> q, s, tiled, converted;
    Device<float> channel;
    std::vector<float> fp32;
    int copies;
    float global = 1;

    Matrix(Format f, int rows, int k, bool weights, int copies, std::mt19937& rng)
            : fp32(rows*k), copies(copies) {
        std::vector<Byte> packed(rows*k/(f == F8 ? 1 : 2)), scales;
        if (f == F8) {
            std::vector<float> ch(rows, 1);
            if (weights) for (auto& v : ch) v = .375f + (rng()%161) / 256.f;
            for (int i = 0; i < rows*k; ++i) {
                packed[i] = ((rng() & 1) << 7) | (rng() % 68);
                fp32[i] = e4m3(packed[i]) * ch[i/k];
            }
            replicate(channel, ch, copies);
        } else if (f == NV) {
            global = weights ? .375f : .5f;
            scales.resize(rows*k/16);
            for (auto& b : scales) b = 32 + rng() % 24;
            for (auto& b : packed) b = rng() & 255;
            for (int i = 0; i < rows*k; ++i) {
                unsigned code = packed[i/2] >> (i%2 * 4) & 15;
                fp32[i] = e2m1(code) * e4m3(scales[i/16]) * global;
            }
        } else {
            scales.resize(rows*k/32);
            std::vector<Byte> as_nv(rows*k/16);
            for (int i = 0; i < rows*k/32; ++i) {
                MXBlock block;
                block.e = 123 + rng() % 4;
                for (auto& b : block.qs) b = rng() & 255;
                scales[i] = block.e;
                float sf = std::ldexp(1.f, int(block.e)-127);
                // Decode GGUF independently of the adjacent-nibble repack.
                for (int j = 0; j < 16; ++j) {
                    fp32[32*i+j] = e2m1(block.qs[j] & 15) * sf;
                    fp32[32*i+j+16] = e2m1(block.qs[j] >> 4) * sf;
                    packed[16*i+j] = block.code(2*j) | (block.code(2*j+1) << 4);
                }
                // Exact only for this fixture's representable scale range.
                as_nv[2*i] = as_nv[2*i+1] = (int(block.e)-127+7) << 3;
                CHECK(e4m3(as_nv[2*i]) == sf, "lossy MX scale conversion");
            }
            replicate(converted, swizzle(as_nv, rows, k/16), copies);
        }
        replicate(q, packed, copies);
        if (f != F8) {
            replicate(s, scales, copies);
            replicate(tiled, swizzle(scales, rows, f == NV ? k/16 : k/32), copies);
        }
    }
    Input at(int i, bool lt = false, bool convert = false) const {
        auto& sc = convert ? converted : lt ? tiled : s;
        return {q.p + q.count/copies*i, sc.p ? sc.p + sc.count/copies*i : nullptr,
                channel.p ? channel.p + channel.count/copies*i : nullptr};
    }
    size_t bytes(bool convert) const {
        return (q.count + (convert ? converted.count : s.count) + channel.count*sizeof(float)) / copies;
    }
};

std::vector<float> reference(const Matrix& w, const Matrix& x, int k, int n) {
    std::vector<float> result(512*n);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < 512*n; ++i) {
        const float* a = w.fp32.data() + i%n*k;
        const float* b = x.fp32.data() + i/n*k;
        float sum = 0;
        #pragma omp simd reduction(+:sum)
        for (int j = 0; j < k; ++j) sum += a[j]*b[j];
        result[i] = sum;
    }
    return result;
}

#define LT(call) do { auto rc_ = (call); \
    CHECK(rc_ == CUBLAS_STATUS_SUCCESS, "%s: %s", #call, cublasLtGetStatusName(rc_)); \
} while (0)
constexpr size_t work_bytes = 64 << 20;
struct Library {
    cublasLtHandle_t h;
    cublasLtMatmulPreference_t pref;
    Device<Byte> work{work_bytes};
    Library() {
        LT(cublasLtCreate(&h));
        LT(cublasLtMatmulPreferenceCreate(&pref));
        LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                               &work_bytes, sizeof(work_bytes)));
    }
    ~Library() {
        LT(cublasLtMatmulPreferenceDestroy(pref));
        LT(cublasLtDestroy(h));
    }
};

struct Plan {
    Library& lib;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t a, b, d;
    cublasLtMatmulHeuristicResult_t algo{};
    bool extra = false, convert = false;
    Format format;
    template<class T>
    void attr(cublasLtMatmulDescAttributes_t key, T value) {
        LT(cublasLtMatmulDescSetAttribute(op, key, &value, sizeof(value)));
    }
    void pointers(Input w, Input x) {
        if (extra) return;
        const void* ws = format == F8 ? (const void*)w.channel : w.s;
        const void* xs = format == F8 ? (const void*)x.channel : x.s;
        attr(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, ws);
        attr(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, xs);
    }
    Plan(Library& lib, Shape shape, int m, const Matrix& w, const Matrix& x)
        : lib(lib), format(shape.f) {
        auto [f, k, n] = shape;
        auto type = f == F8 ? CUDA_R_8F_E4M3 : CUDA_R_4F_E2M1;
        LT(cublasLtMatrixLayoutCreate(&a, type, k, n, k));
        LT(cublasLtMatrixLayoutCreate(&b, type, k, m, k));
        LT(cublasLtMatrixLayoutCreate(&d, CUDA_R_32F, n, m, n));
        for (int attempt = 0; attempt < 2; ++attempt) {
            LT(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
            attr(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
            if (!extra) {
                auto mode = f == F8 ? CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F :
                            f == MX && !convert ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 :
                            CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                attr(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, mode);
                attr(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, mode);
                pointers(w.at(0, true, convert), x.at(0, true, convert));
            }
            int found = 0;
            auto rc = cublasLtMatmulAlgoGetHeuristic(lib.h, op, a, b, d, d, lib.pref, 1, &algo, &found);
            printf("HEUR %s %d %d %d %d %s %d\n", formats[f], k, n, m, attempt,
                   cublasLtGetStatusName(rc), found);
            if (rc == CUBLAS_STATUS_SUCCESS && found && algo.state == CUBLAS_STATUS_SUCCESS) return;
            CHECK(!attempt && f != NV && (rc == CUBLAS_STATUS_NOT_SUPPORTED ||
                  rc == CUBLAS_STATUS_INVALID_VALUE || (rc == CUBLAS_STATUS_SUCCESS && !found)),
                  "no Lt algorithm");
            LT(cublasLtMatmulDescDestroy(op));
            extra = f == F8;
            convert = f == MX;
        }
    }
    void run(Problem p, cudaStream_t stream) {
        float beta = 0;
        pointers(p.w, p.x);
        LT(cublasLtMatmul(lib.h, op, &p.alpha, p.w.q, a, p.x.q, b, &beta, p.y, d, p.y, d,
                          &algo.algo, lib.work.p, work_bytes, stream));
        if (extra) channel_scale<<<p.n*p.m/256,256,0,stream>>>(p.y, p.w.channel, p.n);
    }
    ~Plan() {
        LT(cublasLtMatmulDescDestroy(op));
        LT(cublasLtMatrixLayoutDestroy(a));
        LT(cublasLtMatrixLayoutDestroy(b));
        LT(cublasLtMatrixLayoutDestroy(d));
    }
};

// Obtain the actual kernel names (including library kernels) for the SASS audit.
static void report_kernels(cudaGraph_t graph) {
    size_t count = 0;
    CUDA(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    CUDA(cudaGraphGetNodes(graph, nodes.data(), &count));
    std::set<std::string> seen;
    for (auto node : nodes) {
        cudaGraphNodeType type;
        CUDA(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) continue;
        CUDA_KERNEL_NODE_PARAMS params{};
        CHECK(cuGraphKernelNodeGetParams(node, &params) == CUDA_SUCCESS, "graph parameters");
        CUfunction func = params.func;
        if (!func) CHECK(cuKernelGetFunction(&func, params.kern) == CUDA_SUCCESS, "kernel function");
        const char* name;
        CHECK(cuFuncGetName(&name, func) == CUDA_SUCCESS, "function name");
        if (!seen.insert(name).second) continue;
        int local, regs;
        CHECK(cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, func) == CUDA_SUCCESS, "local");
        CHECK(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, func) == CUDA_SUCCESS, "regs");
        printf("KERNEL %d %d %s\n", regs, local, name);
    }
    CHECK(!seen.empty(), "empty graph");
}

template<Format F>
void run_shape(Library& lib, int k, int n, int l2) {
    std::mt19937 rng(211 + k*n);
    int weight_bytes = k*n/(F == F8 ? 1 : 2);
    int slots = std::max(8, (3*l2+weight_bytes-1)/weight_bytes);
    Matrix w(F, n, k, true, slots, rng), x(F, 512, k, false, 1, rng);
    auto ref = reference(w, x, k, n);
    float alpha = w.global * x.global;
    cudaStream_t stream;
    CUDA(cudaStreamCreate(&stream));
    for (int m : {1, 4, 8, 64, 512}) {
        Device<float> output(size_t(slots)*m*n);
        auto measure = [&](const char* mode, auto run, Plan* lt = nullptr) {
            bool convert = lt && lt->convert;
            auto launch = [&](int i) {
                run(Problem{w.at(i, lt, convert), x.at(0, lt, convert), output.p+i*m*n, k, n, m, alpha});
            };
            printf("CASE %s %d %d %d %s\n", formats[F], k, n, m, mode);
            launch(0); // Resolve lazy library initialization outside capture.
            CUDA(cudaStreamSynchronize(stream));
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < slots; ++i) launch(i);
            CUDA(cudaStreamEndCapture(stream, &graph));
            report_kernels(graph);
            CUDA(cudaGraphInstantiate(&exec, graph, 0));
            for (int i = 0; i < 5; ++i) CUDA(cudaGraphLaunch(exec, stream));
            CUDA(cudaStreamSynchronize(stream));
            Events timer;
            std::vector<double> us;
            for (int i = 0; i < 21; ++i) {
                timer.start(stream);
                CUDA(cudaGraphLaunch(exec, stream));
                us.push_back(timer.stop(stream) / slots);
            }
            CUDA(cudaMemsetAsync(output.p, 0xff, output.count*sizeof(float), stream));
            CUDA(cudaGraphLaunch(exec, stream));
            CUDA(cudaStreamSynchronize(stream));
            CUDA(cudaGraphExecDestroy(exec));
            CUDA(cudaGraphDestroy(graph));

            auto got = output.get();
            double err = 0, peak = 0, rr = 0, gg = 0, rg = 0;
            for (int slot = 0; slot < slots; ++slot) for (int i = 0; i < m*n; ++i) {
                double r = ref[i], g = got[slot*m*n+i];
                CHECK(std::isfinite(g), "non-finite result slot=%d element=%d", slot, i);
                err = std::max(err, std::abs(g-r));
                peak = std::max(peak, std::abs(r));
                rr += r*r; gg += g*g; rg += r*g;
            }
            double cosine = rg / sqrt(rr * gg);
            double median = percentile(us);
            double gb = w.bytes(convert) / median / 1000;
            printf("MAT %s %d %d %d %s %d %zu %.4f %.3f %.3f %.8g %.12f %.8g\n",
                   formats[F], k, n, m, mode, slots, w.bytes(convert), median, gb, gb/4.48, err, cosine, peak);
            CHECK(err <= peak * .001 && cosine >= .999999, "accuracy (ref[0]=%g got[0]=%g)", ref[0], got[0]);
        };
        if (m <= 8) {
            measure("warp", [&](Problem p) {
                if (m == 1) gemv<F,1><<<n/4,128,0,stream>>>(p);
                if (m == 4) gemv<F,4><<<n/4,128,0,stream>>>(p);
                if (m == 8) gemv<F,8><<<n/4,128,0,stream>>>(p);
            });
        }
        measure("mma", [&](Problem p) {
            if (m <= 8) tensor<F,true><<<n/16,256,0,stream>>>(p);
            else tensor<F,false><<<dim3(n/16,m/32),128,0,stream>>>(p);
        });
        Plan plan(lib, {F,k,n}, m, w, x);
        measure(plan.extra ? "Lt+scale" : plan.convert ? "Lt-repack" : "Lt",
                [&](Problem p) { plan.run(p, stream); }, &plan);
    }
    CUDA(cudaStreamDestroy(stream));
}

int main() {
    setbuf(stdout, nullptr);
    Modules modules;
    CUDA(cudaSetDevice(0));
    cudaDeviceProp prop;
    CUDA(cudaGetDeviceProperties(&prop, 0));
    Library lib;
    printf("GPU %s L2=%d cublasLt=%zu\n", prop.name, prop.l2CacheSize, cublasLtGetVersion());
    run_shape<NV>(lib, 2304, 1152, prop.l2CacheSize);
    run_shape<NV>(lib, 2304, 2304, prop.l2CacheSize);
    run_shape<NV>(lib, 2048, 512, prop.l2CacheSize);
    run_shape<MX>(lib, 768, 4096, prop.l2CacheSize);
    run_shape<MX>(lib, 4096, 768, prop.l2CacheSize);
    run_shape<F8>(lib, 2304, 6912, prop.l2CacheSize);
    run_shape<F8>(lib, 2048, 2048, prop.l2CacheSize);
    puts("MATMUL PASS");
}
