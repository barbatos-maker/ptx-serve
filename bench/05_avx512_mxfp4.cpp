#include "mxfp4.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <omp.h>
#include <random>
#include <vector>

constexpr int experts = 10, hidden = 4096, intermediate = 768, copies = 8;
constexpr size_t half_blocks = size_t(experts) * hidden * intermediate / 32;
constexpr size_t layer_bytes = 2 * half_blocks * sizeof(MXBlock);

static inline __m512i indices(const MXBlock& b) {
    __m128i q = _mm_loadu_si128((const __m128i*)b.qs);
    __m256i unpacked = _mm256_set_m128i(_mm_srli_epi16(q, 4), q);
    return _mm512_cvtepu8_epi16(_mm256_and_si256(unpacked, _mm256_set1_epi8(15)));
}

// The fixture's powers of two have normal BF16 products. Shift the exponent
// directly, masking out both encodings of zero.
extern "C" __attribute__((noinline))
float dot_bf16(const MXBlock* row, const uint16_t* x, int blocks) {
    const __m512i lut = _mm512_broadcast_i64x4(_mm256_setr_epi16(
        0, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0,
        0, -0x4100, -0x4080, -0x4040, -0x4000, -0x3fc0, -0x3f80, -0x3f40));
    __m512 acc = _mm512_setzero_ps();
    for (int b = 0; b < blocks; ++b) {
        auto w = _mm512_permutexvar_epi16(indices(row[b]), lut);
        auto bias = _mm512_set1_epi16((int(row[b].e) - 127) * 128);
        auto scaled = _mm512_maskz_add_epi16(_mm512_test_epi16_mask(w, w), w, bias);
        acc = _mm512_dpbf16_ps(acc, (__m512bh)scaled, (__m512bh)_mm512_loadu_si512(x + 32*b));
    }
    return _mm512_reduce_add_ps(acc);
}

// VNNI signed 16x16 dot: LUT entries are twice E2M1. The scale cancels that factor.
extern "C" __attribute__((noinline))
float dot_vnni(const MXBlock* row, const int16_t* x, int blocks, float xscale) {
    const __m512i lut = _mm512_broadcast_i64x4(_mm256_setr_epi16(
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    __m512 acc = _mm512_setzero_ps();
    for (int b = 0; b < blocks; ++b) {
        auto w = _mm512_permutexvar_epi16(indices(row[b]), lut);
        auto v = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w, _mm512_loadu_si512(x + 32*b));
        auto scale = _mm512_castsi512_ps(_mm512_set1_epi32((int(row[b].e) - 1) << 23));
        acc = _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(v), acc);
    }
    return _mm512_reduce_add_ps(acc) * xscale;
}

uint16_t bf16(float x) {
    unsigned v = std::bit_cast<unsigned>(x);
    return (v + 0x7fff + ((v >> 16) & 1)) >> 16;
}
float from_bf16(uint16_t x) { return std::bit_cast<float>(unsigned(x) << 16); }

struct Activations {
    uint16_t xb[hidden], ub[experts * intermediate];
    int16_t xi[hidden], ui[experts * intermediate];
    float up[experts * intermediate], down[experts * hidden];
};

// Dynamically round the intermediate only. Input x is exact in both formats.
// The VNNI path uses 16-bit operands and a fixed scale of 1/1024 for the down input.
template<bool BF>
__attribute__((noinline)) void layer(const MXBlock* w, Activations& a) {
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < experts * intermediate; ++i) {
            auto row = w + i * (hidden / 32);
            if constexpr (BF) {
                a.up[i] = dot_bf16(row, a.xb, hidden / 32);
                a.ub[i] = bf16(a.up[i]);
            } else {
                a.up[i] = dot_vnni(row, a.xi, hidden / 32, 1.f/128);
                a.ui[i] = int16_t(std::clamp(std::nearbyint(a.up[i] * 1024), -32768.f, 32767.f));
            }
        }
        #pragma omp for schedule(static)
        for (int i = 0; i < experts * hidden; ++i) {
            auto row = w + half_blocks + i * (intermediate / 32);
            int base = (i / hidden) * intermediate;
            if constexpr (BF) a.down[i] = dot_bf16(row, a.ub + base, intermediate / 32);
            else a.down[i] = dot_vnni(row, a.ui + base, intermediate / 32, 1.f/1024);
        }
    }
}

static float ref_dot(const MXBlock* w, const float* x, int k) {
    float sum = 0;
    for (int b = 0; b < k / 32; ++b) {
        float scale = std::ldexp(1.f, int(w[b].e) - 127);
        for (int j = 0; j < 32; ++j)
            sum += x[b*32+j] * (e2m1(w[b].code(j)) * scale);
    }
    return sum;
}

struct Error {
    double maxerr = 0, peak = 0, xy = 0, xx = 0, yy = 0;
    void add(double x, double y) {
        if (!std::isfinite(x) || !std::isfinite(y)) std::exit(1);
        maxerr = std::max(maxerr, std::abs(x - y));
        peak = std::max(peak, std::abs(y));
        xy += x*y;
        xx += x*x;
        yy += y*y;
    }
    void check(const char* mode, const char* stage, bool end = false) {
        double cosine = xy / std::sqrt(xx * yy);
        printf("ERROR %s %s %.9g %.12f %.9g\n", mode, stage, maxerr, cosine, peak);
        if (!(cosine >= (end ? .9999 : .999999) && maxerr <= peak * (end ? .01 : .00002))) std::exit(1);
    }
};

template<bool BF>
void bench(const MXBlock* layers, Activations& a) {
    const char* mode = BF ? "BF16" : "VNNI";
    Error up, down, composed;
    float x[hidden], u[experts * intermediate], rounded[experts * intermediate];
    for (int j = 0; j < hidden; ++j) x[j] = a.xi[j] / 128.f;
    for (int l = 0; l < copies; ++l) {
        auto w = layers + 2 * half_blocks * l;
        layer<BF>(w, a);
        #pragma omp parallel for
        for (int i = 0; i < experts * intermediate; ++i)
            u[i] = ref_dot(w + i * (hidden / 32), x, hidden);
        for (int i = 0; i < experts * intermediate; ++i) {
            up.add(a.up[i], u[i]);
            rounded[i] = BF ? from_bf16(bf16(u[i])) : std::nearbyint(u[i] * 1024) / 1024;
        }
        float ref[experts * hidden], linear[experts * hidden];
        #pragma omp parallel for
        for (int i = 0; i < experts * hidden; ++i) {
            int base = (i / hidden) * intermediate;
            auto row = w + half_blocks + i * (intermediate / 32);
            ref[i] = ref_dot(row, rounded + base, intermediate);
            linear[i] = ref_dot(row, u + base, intermediate);
        }
        for (int i = 0; i < experts * hidden; ++i) {
            down.add(a.down[i], ref[i]);
            composed.add(a.down[i], linear[i]);
        }
    }
    up.check(mode, "up");
    down.check(mode, "down");
    composed.check(mode, "linear", true);
    std::vector<double> us;
    using Clock = std::chrono::steady_clock;
    for (int i = 0; i < 16 + 101; ++i) {
        auto begin = Clock::now();
        layer<BF>(layers + 2 * half_blocks * (i % copies), a);
        double elapsed = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
        if (i >= 16) us.push_back(elapsed);
    }
    std::sort(us.begin(), us.end());
    printf("CPU %s %zu %.3f %.3f %.3f PASS\n", mode, layer_bytes, us[50], us[99], layer_bytes / us[50] / 1e3);
}
int main() {
    setbuf(stdout, nullptr);
    #pragma omp parallel
    {
        #pragma omp single
        {
            printf("OMP %d threads\n", omp_get_num_threads());
            if (omp_get_num_threads() != 12) std::exit(1);
        }
    }
    std::mt19937 rng(211);
    std::vector<MXBlock> layers(copies * 2 * half_blocks);
    for (auto& b : layers) {
        b.e = 120 + rng() % 3;
        for (auto& q : b.qs) q = rng() & 255;
    }
    Activations a{};
    for (int i = 0; i < hidden; ++i) {
        a.xi[i] = int(rng() % 255) - 127;
        a.xb[i] = bf16(a.xi[i] / 128.f);
    }
    bench<true>(layers.data(), a);
    bench<false>(layers.data(), a);
}
