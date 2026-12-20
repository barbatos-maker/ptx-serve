#include "ptx_cpu_kernels.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string_view>
#include <thread>

#include <cerrno>
#include <fcntl.h>
#include <immintrin.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

constexpr unsigned latent = BS_CPU_LATENT, ffn = BS_CPU_FFN, top = BS_CPU_TOP_K;
constexpr unsigned matrix_bytes = BS_CPU_MATRIX_BYTES;
constexpr unsigned groups = latent * ffn / 128;
constexpr unsigned max_threads = 12;
constexpr int lut[] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};

// In-place AoSoA. One 64-byte load fetches four GGUF code vectors. Keep
// the original (j,j+16) nibble pairing for the two VNNI instructions.
struct Group {
    uint8_t codes[4][16];
    uint8_t e[4];
};
static_assert(sizeof(Group) == 68 && sizeof(Group) * groups == matrix_bytes);

struct Matrix {
    Group *data;
    bool wide;
};

float weight_scale(uint8_t e) {
    // The integer LUT is twice E2M1. Handle both subnormal half-scales.
    return std::bit_cast<float>(e < 2 ? 0x00200000u << e : (unsigned(e) - 1) << 23);
}

int repack(Matrix &mat, bs_cpu_load_info &info) {
    for (unsigned i = 0; i < groups; ++i) {
        auto &g = mat.data[i];
        uint8_t raw[68];
        std::memcpy(raw, &g, sizeof(raw));
        for (unsigned b = 0; b < 4; ++b) {
            const unsigned e = raw[17*b];
            const auto *q = raw + 17*b + 1;
            if (e == 255) return BS_CPU_FORMAT;
            if (e >= 253) {
                // a=253 permits |E2M1| <= 3, a=254 permits <= 1.5.
                const unsigned limit = e == 253 ? 5 : 3;
                for (int j = 0; j < 16; ++j)
                    if ((q[j] & 7) > limit || ((q[j] >> 4) & 7) > limit)
                        return BS_CPU_RANGE;
            }
            info.min_exponent = std::min(info.min_exponent, e);
            info.max_exponent = std::max(info.max_exponent, e);
            info.outside_sample += e < 62 || e > 125;
            mat.wide |= e < 62 || e > 175;
            g.e[b] = e;
            std::memcpy(g.codes[b], q, 16);
        }
    }
    return BS_CPU_OK;
}

struct MemoryField {
    std::string_view prefix;
    uint64_t &bytes;
};

enum class CounterFormat { bytes, bytes_or_max, kib };

// Read each file once. Match counters by name in any order. Missing or
// malformed data must fail admission.
bool read_fields(const char *path, std::initializer_list<MemoryField> fields,
                 CounterFormat format = CounterFormat::bytes) {
    std::unique_ptr<FILE, int (*)(FILE *)> file(std::fopen(path, "re"), std::fclose);
    if (!file) return false;
    char buf[256];
    unsigned found = 0;
    while (std::fgets(buf, sizeof(buf), file.get())) {
        const std::string_view line(buf, std::strcspn(buf, "\n"));
        unsigned bit = 0;
        for (const auto &[prefix, bytes] : fields) {
            const unsigned mask = 1u << bit++;
            if ((found & mask) || !line.starts_with(prefix)) continue;
            auto value = line.substr(prefix.size());
            const auto start = value.find_first_not_of(" \t");
            if (start == value.npos) return false;
            value.remove_prefix(start);
            if (format == CounterFormat::bytes_or_max && value == "max") {
                bytes = UINT64_MAX;
            } else {
                if (format == CounterFormat::kib) {
                    if (!value.ends_with(" kB")) return false;
                    value.remove_suffix(3);
                }
                auto result = std::from_chars(value.begin(), value.end(), bytes);
                if (result.ec != std::errc{} || result.ptr != value.end()) return false;
                if (format == CounterFormat::kib && __builtin_mul_overflow(bytes, 1024u, &bytes))
                    return false;
            }
            found |= mask;
            if (found == (1u << fields.size()) - 1) return true;
            break;
        }
    }
    return false;
}

bool valid(const bs_cpu_gguf_tensor *t, unsigned k, unsigned n) {
    return t && t->path && t->type == 39 && t->ne[0] == k && t->ne[1] == n &&
           t->ne[2] == BS_CPU_EXPERTS && t->ne[3] == 1 && t->offset >= 32 && t->offset % 32 == 0;
}

int read_tensor(const bs_cpu_gguf_tensor &t, unsigned first, unsigned count, Group *dst) {
    const int fd = open(t.path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return BS_CPU_IO;
    struct Close { int fd; ~Close() { close(fd); } } closer{fd};
    struct stat st{};
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0) return BS_CPU_IO;
    // Check the *whole* declared tensor before arithmetic on its slice.
    if (t.offset > uint64_t(st.st_size) ||
        uint64_t(st.st_size) - t.offset < uint64_t(matrix_bytes) * BS_CPU_EXPERTS)
        return BS_CPU_FORMAT;
    const off_t offset = t.offset + uint64_t(first) * matrix_bytes;
    if (lseek(fd, offset, SEEK_SET) != offset) return BS_CPU_IO;
    size_t remaining = size_t(count) * matrix_bytes;
    auto *p = reinterpret_cast<uint8_t *>(dst);
    while (remaining) {
        const auto n = read(fd, p, std::min<size_t>(remaining, 8 << 20));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return BS_CPU_IO;
        remaining -= n;
        p += n;
    }
    return BS_CPU_OK;
}
} // namespace

struct bs_cpu_experts {
    Group *base = nullptr;
    size_t bytes = 0;
    unsigned first, count;
    Matrix up[BS_CPU_EXPERTS]{}, down[BS_CPU_EXPERTS]{};

    bool has(unsigned id) const { return id - first < count; }
    ~bs_cpu_experts() {
        if (base) {
            madvise(base, bytes, MADV_DONTNEED);
            munmap(base, bytes);
        }
    }
};

extern "C" float bs_cpu_ue8m0(uint8_t e) {
    return std::bit_cast<float>(e == 255 ? 0u : e == 0 ? 0x00400000u : unsigned(e) << 23);
}

extern "C" int32_t bs_cpu_ram_read(bs_cpu_ram_snapshot *out) {
    if (!out) return BS_CPU_INVALID;
    bs_cpu_ram_snapshot s{};
    if (!read_fields("/sys/fs/cgroup/memory.max", {{"", s.memory_max}}, CounterFormat::bytes_or_max) ||
        !read_fields("/sys/fs/cgroup/memory.stat", {
            {"inactive_file ", s.inactive_file}, {"active_file ", s.active_file},
            {"file_dirty ", s.file_dirty}, {"file_writeback ", s.file_writeback}}) ||
        !read_fields("/sys/fs/cgroup/memory.current", {{"", s.memory_current}}) ||
        !read_fields("/proc/meminfo", {{"MemTotal:", s.mem_total}, {"MemAvailable:", s.mem_available}},
                     CounterFormat::kib))
        return BS_CPU_IO;
    *out = s;
    return BS_CPU_OK;
}

extern "C" int32_t bs_cpu_ram_check(const bs_cpu_ram_snapshot *s, uint64_t bytes) {
    if (!s) return BS_CPU_INVALID;
    // Only credit clean file LRUs. "file" would also credit shmem. Dirty,
    // writeback, unevictable, anonymous and kernel pages stay charged.
    uint64_t lru, pending;
    if (__builtin_add_overflow(s->inactive_file, s->active_file, &lru) ||
        __builtin_add_overflow(s->file_dirty, s->file_writeback, &pending))
        return BS_CPU_INVALID;
    const uint64_t clean = lru - std::min(lru, pending);
    const uint64_t effective = s->memory_current - std::min(s->memory_current, clean);
    const uint64_t limit = std::min<uint64_t>({32ull << 30, s->memory_max, s->mem_total});
    // MemAvailable already includes the kernel's own reclaim estimate.
    return bytes <= s->mem_available && bytes <= limit && effective <= limit - bytes
               ? BS_CPU_OK : BS_CPU_NOMEM;
}

extern "C" int32_t bs_cpu_experts_load(const bs_cpu_gguf_tensor *up,
                                       const bs_cpu_gguf_tensor *down, uint32_t first,
                                       uint32_t count, uint64_t budget, bs_cpu_experts **out,
                                       bs_cpu_load_info *info) {
    if (!out) return BS_CPU_INVALID;
    *out = nullptr;
    if (!count || first >= BS_CPU_EXPERTS || count > BS_CPU_EXPERTS - first ||
        !valid(up, latent, ffn) || !valid(down, ffn, latent)) return BS_CPU_INVALID;
    if (!std::strcmp(up->path, down->path) &&
        std::max(up->offset, down->offset) - std::min(up->offset, down->offset) <
            uint64_t(matrix_bytes) * BS_CPU_EXPERTS) return BS_CPU_FORMAT;
    const size_t bytes = size_t(count) * BS_CPU_PAIR_BYTES;
    // Serialize admission and page faults so two loaders cannot both
    // consume the same cgroup headroom.
    static std::mutex admission;
    std::lock_guard guard(admission);
    if (bytes > budget) return BS_CPU_NOMEM;
    bs_cpu_ram_snapshot ram;
    if (const int status = bs_cpu_ram_read(&ram)) return status;
    if (const int status = bs_cpu_ram_check(&ram, bytes)) return status;
    std::unique_ptr<bs_cpu_experts> h(new (std::nothrow) bs_cpu_experts);
    if (!h) return BS_CPU_NOMEM;
    void *mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return BS_CPU_NOMEM;
    madvise(mem, bytes, MADV_DONTDUMP);
    h->base = static_cast<Group *>(mem);
    h->bytes = bytes;
    h->first = first;
    h->count = count;
    bs_cpu_load_info audit{bytes, 0, 255, 0};
    Group *ptr = h->base;
    for (const auto *tensor : {up, down}) {
        int status = read_tensor(*tensor, first, count, ptr);
        if (status) return status;
        for (unsigned id = first; id < first + count; ++id) {
            Matrix &m = tensor == up ? h->up[id] : h->down[id];
            m.data = ptr;
            status = repack(m, audit);
            if (status) return status;
            ptr += groups;
        }
    }
    if (info) *info = audit;
    *out = h.release();
    return BS_CPU_OK;
}

extern "C" void bs_cpu_experts_free(bs_cpu_experts *experts) { delete experts; }

extern "C" int32_t bs_cpu_experts_pack_rank(const bs_cpu_experts *experts, uint32_t id,
                                            uint32_t rank, uint8_t *dst, uint64_t bytes) {
    if (!experts || !experts->has(id) || rank > 1 || !dst || bytes < BS_CPU_RANK_BYTES)
        return BS_CPU_INVALID;
    constexpr unsigned half = groups * 2;
    for (unsigned side = 0; side < 2; ++side) {
        const auto *src = side ? experts->down[id].data : experts->up[id].data;
        auto *codes = dst + side * half * 17;
        auto *exps = codes + half * 16;
        for (unsigned i = 0; i < half; ++i) {
            // Split up by row, down at K=2048 within every row.
            unsigned b = side ? i / 64 * 128 + rank * 64 + i % 64 : rank * half + i;
            const auto *q = src[b/4].codes[b%4];
            exps[i] = src[b/4].e[b%4];
            for (unsigned j = 0; j < 8; ++j) {
                codes[16*i+j] = (q[2*j] & 15) | (q[2*j+1] << 4);
                codes[16*i+8+j] = (q[2*j] >> 4) | (q[2*j+1] & 240);
            }
        }
    }
    return BS_CPU_OK;
}

extern "C" int32_t bs_cpu_moe_top10(uint32_t batch, const float *logits, const float *bias,
                                    uint32_t *ids, float *alpha) {
    if (!batch || batch > BS_CPU_BATCH || !logits || !bias || !ids || !alpha)
        return BS_CPU_INVALID;
    for (unsigned t = 0; t < batch; ++t) {
        float scores[top];
        std::fill_n(ids, top, 0u);
        std::fill_n(alpha, top, 0.f);
        std::fill_n(scores, top, -std::numeric_limits<float>::infinity());
        for (unsigned i = 0; i < BS_CPU_EXPERTS; ++i) {
            if (!std::isfinite(logits[i]) || !std::isfinite(bias[i])) return BS_CPU_RANGE;
            const float a = std::exp(-std::abs(logits[i]));
            const float p = (logits[i] < 0 ? a : 1.f) / (1.f + a);
            const float s = p + bias[i];
            if (s <= scores[top-1]) continue;
            unsigned j = top-1;
            while (j && s > scores[j-1]) {
                scores[j] = scores[j-1];
                ids[j] = ids[j-1];
                alpha[j] = alpha[j-1];
                --j;
            }
            scores[j] = s;
            ids[j] = i;
            alpha[j] = p;
        }
        float sum = 0;
        for (unsigned i = 0; i < top; ++i) sum += alpha[i];
        for (unsigned i = 0; i < top; ++i) alpha[i] = alpha[i] / std::max(sum, 0x1p-14f) * 3.16f;
        logits += BS_CPU_EXPERTS;
        ids += top;
        alpha += top;
    }
    return BS_CPU_OK;
}

namespace {

// Same stride in both modes. For VNNI the four cache lines contain low
// nibble activations, high nibble activations, correction and scale bits.
struct alignas(64) Encoded { uint8_t line[4][64]; };

struct alignas(64) Counters {
    unsigned fallback = 0, range_errors = 0, peak_q = 0;
    float max_up = 0;
    bool failure = false;
};

inline __m512i round_q8(__m512 x, __m512 d) {
    // roundf(x/d), including ties away from zero.
    const auto v = _mm512_div_ps(x, d);
    const auto mag = _mm512_abs_ps(v);
    const auto lo = _mm512_floor_ps(mag);
    const auto up = _mm512_cmp_ps_mask(_mm512_sub_ps(mag, lo), _mm512_set1_ps(.5f), _CMP_GE_OQ);
    const auto r = _mm512_mask_add_ps(lo, up, lo, _mm512_set1_ps(1));
    const auto sign = _mm512_andnot_ps(_mm512_abs_ps(v), v);
    return _mm512_cvttps_epi32(_mm512_or_ps(sign, r));
}

template<bool BF>
bool encode(Encoded &dst, const float *x, Counters &stats) {
    // With matrix exponents [62,175], bound the peak for a full 4096-term
    // FP32 sum. Some real up rows produce tiny positives after squaring.
    // BF16 rounds these individually. Preserve an entirely tiny nonzero
    // block via the wide path instead of flushing its significant terms.
    alignas(16) int scale_bits[4];
    for (unsigned b = 0; b < 4; ++b) {
        auto lo = _mm512_loadu_ps(x + 32*b);
        auto hi = _mm512_loadu_ps(x + 32*b + 16);
        auto al = _mm512_abs_ps(lo), ah = _mm512_abs_ps(hi);
        auto m = _mm512_max_ps(al, ah);
        if constexpr (BF) {
            const auto zero = _mm512_setzero_ps();
            if (_mm512_cmp_ps_mask(m, _mm512_set1_ps(0x1p32f), _CMP_GT_OQ) ||
                (!_mm512_cmp_ps_mask(m, _mm512_set1_ps(0x1p-48f), _CMP_GE_OQ) &&
                 _mm512_cmp_ps_mask(m, zero, _CMP_GT_OQ))) return false;
            _mm512_store_si512(dst.line[b], (__m512i)_mm512_cvtne2ps_pbh(hi, lo));
        } else {
            const float peak = _mm512_reduce_max_ps(m);
            const float d = peak == 0 ? 1.f : peak / 127.f;
            // Adding (e-128) to the FP32 exponent must leave a normal
            // scale. For e in [62,175] these bounds give biased exponents
            // [127-60+62-128, 127+15+175-128] = [1,189].
            if (!(d >= 0x1p-60f && d <= 65504.f)) return false;
            // Preserve Q8_1 rounding for normal half scales. The scale
            // line already holds FP32 bits, so a tiny block can keep d
            // without losing mantissa bits or changing the dot loop.
            const float dx = d < 0x1p-14f ? d : _cvtsh_ss(_cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT));
            scale_bits[b] = int(std::bit_cast<unsigned>(dx) - (128u << 23));
            const auto q0 = round_q8(lo, _mm512_set1_ps(d));
            const auto q1 = round_q8(hi, _mm512_set1_ps(d));
            const auto peak_q = _mm512_max_epi32(_mm512_abs_epi32(q0), _mm512_abs_epi32(q1));
            if (_mm512_cmp_epu32_mask(peak_q, _mm512_set1_epi32(127), _MM_CMPINT_GT)) {
                ++stats.range_errors;
                return false;
            }
            stats.peak_q = std::max(stats.peak_q, unsigned(_mm512_reduce_max_epi32(peak_q)));
            _mm_store_si128((__m128i *)(dst.line[0] + 16*b), _mm512_cvtepi32_epi8(q0));
            _mm_store_si128((__m128i *)(dst.line[1] + 16*b), _mm512_cvtepi32_epi8(q1));
        }
    }
    if constexpr (!BF) {
        // dpbusd is unsigned x signed. Bias each LUT weight by 12, then
        // subtract 12*sum(q) once per group of eight products. No i16
        // partial sums. Even 8*24*127 + 8*12*127 = 36576 fits i32.
        const auto c = _mm512_set1_epi8(12);
        auto sum = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c, _mm512_load_si512(dst.line[0]));
        sum = _mm512_dpbusd_epi32(sum, c, _mm512_load_si512(dst.line[1]));
        _mm512_store_si512(dst.line[2], _mm512_sub_epi32(_mm512_setzero_si512(), sum));
        auto scales = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)scale_bits));
        _mm512_store_si512(dst.line[3], _mm512_permutexvar_epi32(
            _mm512_setr_epi32(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3), scales));
    }
    return true;
}

// Keep each tile width visible in objdump. All tokens in the tile share
// one weight decode. The caller supplies one complete K row per call.
template<int T>
__attribute__((noipa)) void dot_vnni(const Group *row, const Encoded *const *x,
                                      unsigned n, float *out) {
    const __m512i table = _mm512_broadcast_i32x4(_mm_setr_epi8(
        12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0));
    const auto mask = _mm512_set1_epi8(15);
    const auto replicate = _mm_setr_epi8(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3);
    __m512 acc[T]{};
    for (unsigned i = 0; i < n; ++i) {
        const auto codes = _mm512_loadu_si512(row[i].codes);
        const auto lo = _mm512_shuffle_epi8(table, _mm512_and_si512(codes, mask));
        const auto hi = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16(codes, 4), mask));
        const auto exp = _mm_shuffle_epi8(_mm_loadu_si32(row[i].e), replicate);
        const auto bits = _mm512_slli_epi32(_mm512_cvtepu8_epi32(exp), 23);
        #pragma GCC unroll 4
        for (int t = 0; t < T; ++t) {
            const auto &a = x[t][i].line;
            auto v = _mm512_dpbusd_epi32(_mm512_load_si512(a[2]), lo, _mm512_load_si512(a[0]));
            v = _mm512_dpbusd_epi32(v, hi, _mm512_load_si512(a[1]));
            auto d = _mm512_castsi512_ps(_mm512_add_epi32(bits, _mm512_load_si512(a[3])));
            acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(v), d, acc[t]);
        }
    }
    #pragma GCC unroll 4
    for (int t = 0; t < T; ++t) out[t] = _mm512_reduce_add_ps(acc[t]);
}

template<int T>
__attribute__((noipa)) void dot_bf16(const Group *row, const Encoded *const *x,
                                      unsigned n, float *out) {
    const auto table = _mm512_broadcast_i64x4(_mm256_setr_epi16(
        0,0x3f00,0x3f80,0x3fc0,0x4000,0x4040,0x4080,0x40c0,
        0,-0x4100,-0x4080,-0x4040,-0x4000,-0x3fc0,-0x3f80,-0x3f40));
    __m512 acc[T]{};
    for (unsigned i = 0; i < n; ++i) {
        #pragma GCC unroll 4
        for (int b = 0; b < 4; ++b) {
            const auto q = _mm_loadu_si128((const __m128i *)row[i].codes[b]);
            // vpermw ignores bits above bit 4. Both LUT halves are equal.
            auto idx = _mm512_cvtepu8_epi16(_mm256_set_m128i(_mm_srli_epi16(q, 4), q));
            auto val = _mm512_permutexvar_epi16(idx, table);
            auto bias = _mm512_set1_epi16((int(row[i].e[b]) - 127) * 128);
            auto w = _mm512_maskz_add_epi16(_mm512_test_epi16_mask(val, val), val, bias);
            #pragma GCC unroll 4
            for (int t = 0; t < T; ++t) {
                auto a = _mm512_load_si512(x[t][i].line[b]);
                acc[t] = _mm512_dpbf16_ps(acc[t], (__m512bh)w, (__m512bh)a);
            }
        }
    }
    #pragma GCC unroll 4
    for (int t = 0; t < T; ++t) out[t] = _mm512_reduce_add_ps(acc[t]);
}

// A set bit selects one 128-value group. An unsafe weight matrix uses all
// groups. An exceptional activation replaces only its own masked groups.
float wide_dot(const Group *row, const float *x, uint32_t mask, float partial, Counters &stats) {
    double sum = partial;
    while (mask) {
        const unsigned i = std::countr_zero(mask);
        mask &= mask-1;
        const auto *p = x + 128*i;
        for (unsigned b = 0; b < 4; ++b, p += 32) {
            double block = 0;
            for (unsigned j = 0; j < 16; ++j) {
                const auto q = row[i].codes[b][j];
                block += lut[q & 15] * double(p[j]) + lut[q >> 4] * double(p[j+16]);
            }
            sum += block * double(weight_scale(row[i].e[b]));
        }
    }
    ++stats.fallback;
    if (std::abs(sum) > std::numeric_limits<float>::max() || !std::isfinite(sum)) {
        stats.failure = true;
        return 0;
    }
    return float(sum);
}

// glibc vector math ABI on CT211. Clamp negatives before tanh (monotone,
// tanh(0)=0), preserving the exact positive branch and both powers of two.
extern "C" __m512 _ZGVeN16v_tanhf(__m512);

inline void activate(float *p, Counters &c) {
    auto peak = _mm512_setzero_ps();
    for (unsigned j = 0; j < 128; j += 16) {
        const auto z = _mm512_load_ps(p+j);
        peak = _mm512_max_ps(peak, z);
        const auto a = _mm512_max_ps(_mm512_setzero_ps(), z);
        const auto t = _ZGVeN16v_tanhf(_mm512_mul_ps(a, _mm512_set1_ps(1.f/16)));
        const auto u = _mm512_mul_ps(t, _mm512_set1_ps(16));
        _mm512_store_ps(p+j, _mm512_mul_ps(u, u));
    }
    c.max_up = std::max(c.max_up, _mm512_reduce_max_ps(peak));
}

struct alignas(64) Token {
    Encoded input[latent/128];
    uint32_t wide_groups;
};
struct alignas(64) Route {
    Encoded input[ffn/128];
    float hidden[ffn], result[latent];
    std::atomic<uint32_t> wide_groups;
};
static_assert(ffn/128 <= 32 && latent/128 <= 32);

struct BatchExpert {
    unsigned id, count, routes[BS_CPU_BATCH];
};

// Tiles never cross experts. Rows and encoded chunks have full line owners.
struct Tile {
    const Group *row;
    const Encoded *inputs[4];
    const float *raw[4];
    float *dst[4];
    Route *routes[4];
    uint32_t wide_groups[4];
    unsigned width;
    bool wide_weights;
};

template<bool BF, bool Up, int T>
void project(const Tile &tile, unsigned chunk, Counters &c) {
    constexpr unsigned k = Up ? latent : ffn;
    constexpr unsigned rows = Up ? 128 : 32;
    constexpr unsigned n = k/128;
    const unsigned start = chunk * rows;
    for (unsigned j = start; j < start + rows; ++j) {
        const auto *w = tile.row + n*j;
        float dot[T];
        if (__builtin_expect(tile.wide_weights, false)) {
            constexpr uint32_t all = UINT32_MAX >> (32-n);
            for (int t = 0; t < T; ++t) dot[t] = wide_dot(w, tile.raw[t], all, 0, c);
        } else if constexpr (BF) {
            dot_bf16<T>(w, tile.inputs, n, dot);
        } else {
            dot_vnni<T>(w, tile.inputs, n, dot);
        }
        for (int t = 0; t < T; ++t) tile.dst[t][j] = dot[t];
    }
    // Keep the shared SIMD reduction intact. One tiny group in one token
    // never changes the arithmetic of its neighbors in the tile.
    for (int t = 0; t < T; ++t) {
        const auto mask = tile.wide_groups[t];
        if (__builtin_expect(mask != 0, false)) {
            for (unsigned j = start; j < start + rows; ++j) {
                auto &v = tile.dst[t][j];
                v = wide_dot(tile.row + n*j, tile.raw[t], mask, v, c);
            }
        }
    }
    if constexpr (Up) {
        for (int t = 0; t < T; ++t) {
            float *z = tile.dst[t] + start;
            activate(z, c);
            Route *r = tile.routes[t];
            if (!encode<BF>(r->input[chunk], z, c)) {
                r->input[chunk] = {};
                r->wide_groups.fetch_or(1u << chunk, std::memory_order_relaxed);
            }
        }
    }
}

struct Work {
    Token tokens[BS_CPU_BATCH];
    Route routes[BS_CPU_ROUTES];
    Tile tiles[BS_CPU_ROUTES];
    unsigned tile_count;
    alignas(64) std::atomic<unsigned> next;

    template<bool BF, bool Up>
    void run(Counters &c) {
        constexpr unsigned chunks = Up ? ffn/128 : latent/32;
        for (;;) {
            const auto i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= chunks * tile_count) break;
            const Tile &tile = tiles[i/chunks];
            switch (tile.width) {
                case 4: project<BF, Up, 4>(tile, i%chunks, c); break;
                case 2: project<BF, Up, 2>(tile, i%chunks, c); break;
                default: project<BF, Up, 1>(tile, i%chunks, c); break;
            }
        }
    }

    void prepare(const bs_cpu_experts &experts, const BatchExpert *list,
                 unsigned count, const float *x, bool up) {
        tile_count = 0;
        for (unsigned i = 0; i < count; ++i) {
            const auto &e = list[i];
            const auto &m = up ? experts.up[e.id] : experts.down[e.id];
            for (unsigned base = 0; base < e.count;) {
                Tile &tile = tiles[tile_count++];
                tile.row = m.data;
                tile.wide_weights = m.wide;
                tile.width = std::bit_floor(std::min(4u, e.count-base));
                for (unsigned j = 0; j < tile.width; ++j) {
                    unsigned index = e.routes[base+j], t = index/top;
                    auto &r = routes[index];
                    tile.inputs[j] = up ? tokens[t].input : r.input;
                    tile.raw[j] = up ? x + t*latent : r.hidden;
                    tile.dst[j] = up ? r.hidden : r.result;
                    tile.routes[j] = &r;
                    const auto mask = up ? tokens[t].wide_groups
                                         : r.wide_groups.load(std::memory_order_relaxed);
                    tile.wide_groups[j] = m.wide ? 0 : mask;
                }
                base += tile.width;
            }
        }
    }
};

bool pin(unsigned cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
}

// The submitting thread is the last worker. Save its exact cpuset and
// MXCSR. Never oversubscribe the CCD with a thirteenth spinning thread.
struct Caller {
    cpu_set_t saved;
    unsigned csr = _mm_getcsr();
    bool changed = false;
    bool enter(unsigned cpu) {
        if (sched_getaffinity(0, sizeof(saved), &saved)) return false;
        if (!CPU_ISSET(cpu, &saved) || CPU_COUNT(&saved) != 1) {
            if (!pin(cpu)) return false;
            changed = true;
        }
        _mm_setcsr(0x1f80); // round to nearest, DAZ/FTZ off
        return true;
    }
    ~Caller() {
        _mm_setcsr(csr);
        if (changed) sched_setaffinity(0, sizeof(saved), &saved);
    }
};

using Clock = std::chrono::steady_clock;
struct alignas(64) Worker {
    std::thread thread;
    unsigned cpu;
    bool pinned;
    Clock::time_point started;
    Counters stats;
};
enum class Phase { up, down, probe, stop };
} // namespace

struct bs_cpu_pool {
    unsigned count = 0;
    Worker workers[max_threads];
    std::mutex submit;
    Work work;
    bool bf;
    Phase phase;
    alignas(64) std::atomic<unsigned> epoch{0};
    alignas(64) std::atomic<unsigned> finished{0};

    void run(Worker &w) {
        if (phase == Phase::probe) {
            w.started = Clock::now();
        } else if (phase == Phase::up) {
            if (bf) work.run<true, true>(w.stats);
            else work.run<false, true>(w.stats);
        } else {
            if (bf) work.run<true, false>(w.stats);
            else work.run<false, false>(w.stats);
        }
    }

    void completed() {
        if (finished.fetch_add(1, std::memory_order_acq_rel) + 1 == count-1)
            finished.notify_one();
    }

    void loop(Worker &w) {
        w.pinned = pin(w.cpu);
        _mm_setcsr(0x1f80);
        unsigned seen = 0;
        completed();
        for (;;) {
            // Short adaptive wait across phase boundaries. libstdc++ uses
            // FUTEX_WAIT_PRIVATE on the 32-bit epoch after this interval.
            for (unsigned spins = 0; spins < 4096; ++spins) {
                if (epoch.load(std::memory_order_relaxed) != seen) break;
                _mm_pause();
            }
            epoch.wait(seen, std::memory_order_acquire);
            seen = epoch.load(std::memory_order_acquire);
            if (phase == Phase::stop) return;
            run(w);
            completed();
        }
    }

    void barrier() {
        unsigned spins = 0;
        for (;;) {
            const auto n = finished.load(std::memory_order_acquire);
            if (n == count-1) return;
            if (spins++ < 4096) _mm_pause();
            else finished.wait(n, std::memory_order_acquire);
        }
    }

    void dispatch(Phase task) {
        phase = task;
        work.next.store(0, std::memory_order_relaxed);
        finished.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        epoch.notify_all();
        run(workers[count-1]);
        barrier();
    }

    ~bs_cpu_pool() {
        phase = Phase::stop;
        epoch.fetch_add(1, std::memory_order_release);
        epoch.notify_all();
        for (auto &w : workers) if (w.thread.joinable()) w.thread.join();
    }
};

extern "C" int32_t bs_cpu_pool_create(uint32_t threads, bs_cpu_pool **out) {
    if (!out) return BS_CPU_INVALID;
    *out = nullptr;
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") ||
        !__builtin_cpu_supports("avx512dq") || !__builtin_cpu_supports("avx512vl") ||
        !__builtin_cpu_supports("avx512bf16") || !__builtin_cpu_supports("avx512vnni") ||
        !__builtin_cpu_supports("f16c")) return BS_CPU_UNSUPPORTED;
    cpu_set_t available;
    if (sched_getaffinity(0, sizeof(available), &available)) return BS_CPU_AFFINITY;
    const unsigned limit = std::min(max_threads, unsigned(CPU_COUNT(&available)));
    if (!threads) threads = limit;
    if (threads > limit || !threads) return BS_CPU_INVALID;
    try {
        std::unique_ptr<bs_cpu_pool> pool(new bs_cpu_pool);
        pool->count = threads;
        for (unsigned i = 0, cpu = 0; i < threads; ++cpu) {
            if (!CPU_ISSET(cpu, &available)) continue;
            auto &w = pool->workers[i++];
            w.cpu = cpu;
            if (i < threads) w.thread = std::thread(&bs_cpu_pool::loop, pool.get(), std::ref(w));
        }
        pool->barrier();
        for (unsigned i = 0; i + 1 < threads; ++i)
            if (!pool->workers[i].pinned) return BS_CPU_AFFINITY;
        *out = pool.release();
        return BS_CPU_OK;
    } catch (...) { return BS_CPU_NOMEM; }
}

extern "C" uint32_t bs_cpu_pool_threads(const bs_cpu_pool *pool) {
    return pool ? pool->count : 0;
}

extern "C" void bs_cpu_pool_destroy(bs_cpu_pool *pool) { delete pool; }

extern "C" int32_t bs_cpu_pool_probe(bs_cpu_pool *pool, uint64_t *ns) {
    if (!pool || !ns) return BS_CPU_INVALID;
    std::lock_guard guard(pool->submit);
    Caller caller;
    if (!caller.enter(pool->workers[pool->count-1].cpu)) return BS_CPU_AFFINITY;
    const auto begin = Clock::now();
    pool->dispatch(Phase::probe);
    auto last = begin;
    for (unsigned i = 0; i < pool->count; ++i) last = std::max(last, pool->workers[i].started);
    *ns = std::chrono::duration_cast<std::chrono::nanoseconds>(last - begin).count();
    return BS_CPU_OK;
}

extern "C" int32_t bs_cpu_moe_mxfp4_forward(
        bs_cpu_pool *pool, const bs_cpu_experts *experts, uint32_t mode, uint32_t batch,
        const float *x, const uint32_t *ids, const float *alpha, float *out,
        bs_cpu_forward_stats *stats) {
    if (!pool || !experts || !batch || batch > BS_CPU_BATCH || mode > BS_CPU_VNNI ||
        !x || !ids || !alpha || !out) return BS_CPU_INVALID;
    std::lock_guard guard(pool->submit);
    Caller caller;
    if (!caller.enter(pool->workers[pool->count-1].cpu)) return BS_CPU_AFFINITY;
    if (mode == BS_CPU_AUTO) mode = BS_CPU_VNNI;
    pool->bf = mode == BS_CPU_BF16;
    auto &work = pool->work;
    bs_cpu_forward_stats audit{};
    audit.threads = pool->count;
    audit.mode = mode;
    for (unsigned i = 0; i < pool->count; ++i) pool->workers[i].stats = {};
    auto &prep = pool->workers[pool->count-1].stats;
    BatchExpert list[BS_CPU_ROUTES];
    unsigned char mapping[BS_CPU_EXPERTS]{};
    for (unsigned t = 0; t < batch; ++t) {
        for (unsigned j = 0; j < latent; ++j)
            if (!std::isfinite(x[t*latent+j])) return BS_CPU_RANGE;
        auto &tok = work.tokens[t];
        tok.wide_groups = 0;
        for (unsigned j = 0; j < latent/128; ++j) {
            auto &dest = tok.input[j];
            const auto *src = x + t*latent + j*128;
            if (!(pool->bf ? encode<true>(dest, src, prep) : encode<false>(dest, src, prep))) {
                dest = {};
                tok.wide_groups |= 1u << j;
            }
        }
        for (unsigned j = t*top; j < (t+1)*top; ++j) {
            const unsigned id = ids[j];
            if (id == BS_CPU_SKIP) continue;
            if (!experts->has(id)) return BS_CPU_INVALID;
            if (!std::isfinite(alpha[j])) return BS_CPU_RANGE;
            if (!mapping[id]) {
                list[audit.unique_experts] = {id, 0, {}};
                mapping[id] = ++audit.unique_experts;
            }
            auto &e = list[mapping[id]-1];
            if (e.count && e.routes[e.count-1]/top == t) return BS_CPU_INVALID;
            e.routes[e.count++] = j;
            work.routes[j].wide_groups.store(0, std::memory_order_relaxed);
            ++audit.routes;
        }
    }
    if (audit.routes) {
        work.prepare(*experts, list, audit.unique_experts, x, true);
        pool->dispatch(Phase::up);
        work.prepare(*experts, list, audit.unique_experts, x, false);
        pool->dispatch(Phase::down);
    }
    bool failed = false;
    for (unsigned i = 0; i < pool->count; ++i) {
        const auto &c = pool->workers[i].stats;
        audit.max_up = std::max(audit.max_up, c.max_up);
        audit.max_abs_q = std::max(audit.max_abs_q, c.peak_q);
        audit.quant_range_errors += c.range_errors;
        audit.fallback_rows += c.fallback;
        failed |= c.failure;
    }
    if (stats) *stats = audit;
    if (failed) return BS_CPU_RANGE;

    alignas(64) float partial[BS_CPU_BATCH * latent];
    for (unsigned t = 0; t < batch; ++t) {
        for (unsigned k = 0; k < latent; k += 16) {
            auto sum = _mm512_setzero_ps();
            for (unsigned j = t*top; j < (t+1)*top; ++j) {
                if (ids[j] == BS_CPU_SKIP) continue;
                const auto val = _mm512_load_ps(work.routes[j].result + k);
                sum = _mm512_fmadd_ps(_mm512_set1_ps(alpha[j]), val, sum);
            }
            if (_mm512_fpclass_ps_mask(sum, 0x99)) return BS_CPU_RANGE;
            _mm512_store_ps(partial + t*latent + k, sum);
        }
    }
    std::memcpy(out, partial, batch * latent * sizeof(float));
    return BS_CPU_OK;
}
