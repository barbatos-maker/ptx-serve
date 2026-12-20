#include "ptx_cpu_kernels.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <immintrin.h>
#include <sched.h>
#include <unistd.h>

namespace {

constexpr unsigned K = 768, H = 4096, A = 10, M = 8;
constexpr size_t bytes = 1671168, tensor_bytes = 512*bytes;
using Raw = std::vector<uint8_t>;
using Handle = std::unique_ptr<bs_cpu_experts, decltype(&bs_cpu_experts_free)>;
using Clock = std::chrono::steady_clock;

void ok(int32_t status) {
    if (status != BS_CPU_OK) {
        std::fprintf(stderr, "unexpected CPU status %d\n", status);
        std::abort();
    }
}

// A standalone GGUF reader for the test. Resolve by name across both
// shards, check each span and compute absolute offsets from the real header.
struct Reader {
    std::ifstream f;
    explicit Reader(const char *path) : f(path, std::ios::binary) {
        if (!f) std::fprintf(stderr, "cannot open %s\n", path);
        assert(f);
        f.exceptions(std::ios::failbit | std::ios::badbit);
    }
    template<class T> T get() {
        T v;
        f.read(reinterpret_cast<char *>(&v), sizeof(T));
        return v;
    }
    std::string str() {
        auto n = get<uint64_t>();
        assert(n <= 1048576);
        std::string s(n, ' ');
        f.read(s.data(), n);
        return s;
    }
    void skip(unsigned type, uint64_t n) {
        constexpr unsigned widths[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        assert(type < std::size(widths) && n < 10000000);
        if (type == 8) {
            while (n--) f.ignore(get<uint64_t>());
        } else if (type == 9) {
            assert(n == 1);
            auto element = get<uint32_t>();
            skip(element, get<uint64_t>());
        } else f.ignore(n * widths[type]);
    }
};

struct Index {
    std::map<std::string, bs_cpu_gguf_tensor> by_name;
    std::string paths[2];
    Index() {
        const std::string stem = "/hdd/model/NemoChonk-Nano-95B-A7B-Preview-GGUF-unsloth/"
            "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-0000";
        for (int i = 0; i < 2; ++i) {
            paths[i] = stem + std::to_string(i+1) + "-of-00002.gguf";
            parse(paths[i].c_str());
        }
        assert(by_name.size() == 1048);
        assert(get(3, true).offset == 2997107840);
        assert(get(17, true).offset == 23055268512);
        assert(get(37, true).offset == 2697048992);
        assert(get(36, false).path == paths[1].c_str());
    }
    void parse(const char *path) {
        Reader r(path);
        assert(r.get<uint32_t>() == 0x46554747 && r.get<uint32_t>() == 3);
        const auto nt = r.get<uint64_t>(), nk = r.get<uint64_t>();
        assert(nt <= 1048 && nk <= 67);
        for (uint64_t i = 0; i < nk; ++i) {
            r.str();
            r.skip(r.get<uint32_t>(), 1);
        }
        uint64_t next = 0;
        for (uint64_t i = 0; i < nt; ++i) {
            const auto name = r.str();
            assert(r.get<uint32_t>() == 4);
            bs_cpu_gguf_tensor t{};
            t.path = path;
            uint64_t elems = 1;
            for (auto &d : t.ne) {
                d = r.get<uint64_t>();
                assert(d && d <= 262144 && elems <= UINT64_MAX / d);
                elems *= d;
            }
            t.type = r.get<uint32_t>();
            t.offset = r.get<uint64_t>();
            assert(t.offset == next && (t.type == 0 || t.type == 8 || t.type == 39));
            const auto size = t.type == 0 ? elems*4 : elems/32*(t.type == 8 ? 34 : 17);
            next += (size+31) & ~31ull;
            assert(by_name.emplace(name, t).second);
        }
        const auto base = (uint64_t(r.f.tellg()) + 31) & ~31ull;
        r.f.seekg(0, std::ios::end);
        assert(base + next == uint64_t(r.f.tellg()));
        for (auto &[name, t] : by_name)
            if (t.path == path) t.offset += base;
    }
    const bs_cpu_gguf_tensor &get(int layer, bool up) const {
        return by_name.at("blk." + std::to_string(layer) +
                          (up ? ".ffn_up_exps.weight" : ".ffn_down_exps.weight"));
    }
};

Handle load(const bs_cpu_gguf_tensor &up, const bs_cpu_gguf_tensor &down,
            unsigned first, unsigned count, bs_cpu_load_info *info = nullptr) {
    bs_cpu_experts *h = nullptr;
    ok(bs_cpu_experts_load(&up, &down, first, count, 2*bytes*count, &h, info));
    return Handle(h, bs_cpu_experts_free);
}

Raw original(const bs_cpu_gguf_tensor &t, unsigned id, unsigned count = 1) {
    Reader r(t.path);
    Raw data(bytes*count);
    r.f.seekg(t.offset + bytes*id);
    r.f.read(reinterpret_cast<char *>(data.data()), data.size());
    return data;
}

unsigned nibble(const uint8_t *block, unsigned j) {
    return (block[1+(j%16)] >> (j < 16 ? 0 : 4)) & 15;
}
double e2m1(unsigned code) {
    constexpr double magnitudes[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    return (code & 8 ? -1 : 1) * magnitudes[code & 7];
}

// Independent scalar FP64 reference, no activation quantization or
// production repacker, and no vector reduction even at -O3.
template<class X>
__attribute__((optimize("no-tree-vectorize","fp-contract=off")))
double reference_dot(const uint8_t *row, const X *x, unsigned k) {
    double dot = 0;
    for (unsigned i = 0; i < k; i += 32, row += 17) {
        assert(row[0] != 255);
        const double scale = std::ldexp(1., int(row[0]) - 127);
        for (unsigned j = 0; j < 32; ++j)
            dot += double(x[i+j]) * (scale * e2m1(nibble(row, j)));
    }
    return dot;
}

void check_pack(bs_cpu_experts *h, unsigned id, const uint8_t *up, const uint8_t *down) {
    Raw dst(bytes);
    for (unsigned rank : {0u,1u}) {
        ok(bs_cpu_experts_pack_rank(h, id, rank, dst.data(), bytes));
        for (unsigned side : {0u,1u}) {
            const auto *p = dst.data() + side*835584;
            for (unsigned b = 0; b < 49152; ++b) {
                const auto *raw = side ? down + 17*((b/64)*128 + 64*rank + b%64)
                                       : up + 17*(49152*rank + b);
                assert(p[786432+b] == raw[0]);
                for (unsigned j = 0; j < 32; ++j)
                    assert(((p[b*16+j/2] >> (4*(j%2))) & 15) == int(nibble(raw, j)));
            }
        }
    }
}

struct Input {
    float x[M*K]{};
    unsigned ids[M*A];
    float alpha[M*A]{};
    Input() { std::fill_n(ids, M*A, BS_CPU_SKIP); }

    void randomize(unsigned n, unsigned start, unsigned seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> dist;
        for (auto &v : x) v = dist(rng);
        for (unsigned t = 0; t < M; ++t) {
            for (unsigned j = 0; j < n; ++j) {
                ids[t*A+j] = start + (j + t*3)%n;
                alpha[t*A+j] = float(j+1) * (3.16f / (n*(n+1)/2));
            }
        }
    }
    bs_cpu_forward_stats run(bs_cpu_pool *pool, bs_cpu_experts *h, unsigned mode,
                             unsigned m, float *out) const {
        bs_cpu_forward_stats s{};
        ok(bs_cpu_moe_mxfp4_forward(pool, h, mode, m, x, ids, alpha, out, &s));
        assert(!s.quant_range_errors && s.max_abs_q <= 127);
        for (unsigned i = 0; i < m*K; ++i) assert(std::isfinite(out[i]));
        return s;
    }

    void reference(const Raw &up, const Raw &down, unsigned first, unsigned m, double *y) const {
        std::fill_n(y, m*K, 0.);
        for (unsigned t = 0; t < m; ++t) {
            for (unsigned j = t*A; j < (t+1)*A; ++j) {
                if (ids[j] == BS_CPU_SKIP) continue;
                const size_t base = bytes*(ids[j]-first);
                assert(base + bytes <= up.size() && base + bytes <= down.size());
                double u[H];
                for (unsigned i = 0; i < H; ++i) {
                    double z = reference_dot(up.data()+base+408*i, x+t*K, K);
                    double p = std::max(0., 16*std::tanh(z/16));
                    u[i] = p*p;
                }
                for (unsigned i = 0; i < K; ++i)
                    y[t*K+i] += alpha[j]*reference_dot(down.data()+base+2176*i, u, H);
            }
        }
    }
};

const char *label(unsigned mode) { return mode == BS_CPU_BF16 ? "BF16" : "VNNI"; }

struct Metrics {
    double cosine = 1, l2 = 0, max_abs = 0;
    void check(const float *x, const double *ref, unsigned mode) {
        double xy = 0, xx = 0, yy = 0, err = 0;
        for (unsigned i = 0; i < K; ++i) {
            const double a = x[i], b = ref[i];
            assert(std::isfinite(a) && std::isfinite(b));
            xy += a*b;
            xx += a*a;
            yy += b*b;
            err += (a-b)*(a-b);
            max_abs = std::max(max_abs, std::abs(a-b));
        }
        assert(xx > 0 && yy > 0);
        cosine = std::min(cosine, xy / (std::sqrt(xx)*std::sqrt(yy)));
        l2 = std::max(l2, std::sqrt(err/yy));
        if (!(cosine >= .9995 && l2 <= (mode == BS_CPU_BF16 ? .005 : .015))) {
            std::fprintf(stderr, "%s cosine=%.12f relL2=%.9g\n", label(mode), cosine, l2);
            std::abort();
        }
    }
};

double sign_input(const uint8_t *up, float *x, unsigned &hazards) {
    double peak = 0;
    for (unsigned row = 0; row < 256; ++row) {
        const auto *w = up + row*408;
        float candidate[K];
        for (unsigned j = 0; j < K; ++j)
            candidate[j] = nibble(w + j/32*17, j%32) & 8 ? -1.f : 1.f;
        const auto z = reference_dot(w, candidate, K);
        hazards += z >= 5.91193423;
        if (z > peak) {
            peak = z;
            std::copy_n(candidate, K, x);
        }
    }
    return peak;
}

void compare(bs_cpu_pool *pool, bs_cpu_experts *h, const Input &a, unsigned m,
             const double *y, const char *kind, bool high) {
    for (unsigned mode : {BS_CPU_BF16, BS_CPU_VNNI}) {
        float out[M*K];
        const auto s = a.run(pool, h, mode, m, out);
        if (high) assert(s.max_up >= 10);
        assert(!s.fallback_rows);
        Metrics err;
        for (unsigned t = 0; t < m; ++t) err.check(out+t*K, y+t*K, mode);
        std::printf("  %s %-12s M=%u routes=%u peak_z=%.6f peak_q=%u range_errors=%u "
                    "fallback=%u min_cos=%.10f max_relL2=%.8f max_abs=%.7g\n",
                    label(mode), kind, m, s.routes, s.max_up, s.max_abs_q, s.quant_range_errors,
                    s.fallback_rows, err.cosine, err.l2, err.max_abs);
    }
}

void small_inputs(bs_cpu_pool *pool, bs_cpu_experts *h, const Raw &up, const Raw &down) {
    Input unit;
    unit.randomize(A, 0, 211);
    for (float sigma : {0.005f, 1.e-5f}) {
        Input a = unit;
        for (unsigned j = 0; j < K; ++j) a.x[j] *= sigma;
        double ref[K];
        a.reference(up, down, 0, 1, ref);
        compare(pool, h, a, 1, ref, sigma == .005f ? "sigma=0.005" : "sigma=1e-5", false);

        // One small token shares all ten experts with three normal tokens.
        float single[K], batch[4*K];
        auto s = a.run(pool, h, BS_CPU_VNNI, 4, batch);
        assert(s.routes == 40 && s.fallback_rows == 0);
        for (unsigned t = 0; t < 4; ++t) {
            Input one;
            std::copy_n(a.x+t*K, K, one.x);
            std::copy_n(a.ids+t*A, A, one.ids);
            std::copy_n(a.alpha+t*A, A, one.alpha);
            assert(!one.run(pool, h, BS_CPU_VNNI, 1, single).fallback_rows);
            assert(!std::memcmp(single, batch+t*K, sizeof(single)));
        }
        std::printf("  VNNI sigma=%g M=4 fallback=%u matches 4 single calls\n",
                    sigma, s.fallback_rows);
    }
}

void real(bs_cpu_pool *pool, const Index &index, int layer, unsigned hazards_expected) {
    const auto &u = index.get(layer, true), &d = index.get(layer, false);
    bs_cpu_load_info info{};
    auto h = load(u, d, 0, A, &info);
    const auto up = original(u, 0, A), down = original(d, 0, A);
    check_pack(h.get(), 0, up.data(), down.data());
    Input a;
    a.randomize(A, 0, layer);
    unsigned hazards = 0;
    const auto peak = sign_input(up.data(), a.x+K, hazards);
    std::printf("GGUF layer=%d E=0..9 e=[%u,%u] outside=%lu high_L1=%u/256 max=%.9f\n",
                layer, info.min_exponent, info.max_exponent, info.outside_sample, hazards, peak);
    assert(hazards == hazards_expected && peak >= 10.);
    for (unsigned j = 0; j < K; ++j) a.x[2*K+j] = 4*a.x[K+j];
    double y[M*K];
    a.reference(up, down, 0, 4, y);
    compare(pool, h.get(), a, 4, y, "mixed-top10", true);
    if (layer == 3) {
        small_inputs(pool, h.get(), up, down);
        Input mixed = a;
        mixed.reference(up, down, 0, M, y);
        compare(pool, h.get(), mixed, M, y, "full-top10", true);
        // Leave 0..7 misses by token. Preserve router order and weights,
        // including an entirely hot first token.
        for (unsigned t = 0; t < M; ++t)
            for (unsigned j = t; j < A; ++j) mixed.ids[t*A+j] = BS_CPU_SKIP;
        mixed.reference(up, down, 0, M, y);
        assert(std::all_of(y, y+K, [](double v) { return v == 0.; }));
        for (unsigned mode : {BS_CPU_BF16, BS_CPU_VNNI}) {
            float out[M*K];
            auto s = mixed.run(pool, h.get(), mode, M, out);
            assert(s.routes == 28 && !s.fallback_rows);
            assert(std::all_of(out, out+K, [](float v) { return v == 0; }));
            Metrics metric;
            for (unsigned t = 1; t < M; ++t) metric.check(out+t*K, y+t*K, mode);
            std::printf("  %s partial-top10 M=8 routes=28 min_cos=%.10f max_relL2=%.8f\n",
                        label(mode), metric.cosine, metric.l2);
        }
    }
    // Isolate the single hazardous expert, then exercise all widths and
    // inactive slots while comparing each token against its FP64 result.
    for (unsigned j = 0; j < M*A; ++j)
        if (a.ids[j] != 0) a.ids[j] = BS_CPU_SKIP;
    a.reference(up, down, 0, M, y);
    for (unsigned m = 1; m <= M; ++m)
        compare(pool, h.get(), a, m, y, "expert0", m > 1);

    // Re-entrant callers share a single pool. No one sees another job's scratch.
    float expected[K];
    a.run(pool, h.get(), BS_CPU_AUTO, 1, expected);
    std::thread clients[3];
    for (auto &client : clients) client = std::thread([&] {
        float result[K];
        for (int i = 0; i < 8; ++i) {
            a.run(pool, h.get(), BS_CPU_AUTO, 1, result);
            assert(!std::memcmp(expected, result, sizeof(result)));
        }
    });
    for (auto &client : clients) client.join();
}

void rare_exponents(bs_cpu_pool *pool, const Index &index) {
    for (unsigned layer : {15, 19, 20}) {
        const auto &u = index.get(layer, true), &d = index.get(layer, false);
        bool found = false;
        for (unsigned id = 0; id < 512; id += 73) {
            const auto up = original(u, id);
            bool rare = false;
            for (unsigned b = 0; b < bytes; b += 17) rare |= up[b] == 62;
            if (!rare) continue;
            auto h = load(u, d, id, 1);
            std::printf("GGUF layer=%u expert=%u e=62\n", layer, id);
            Input a;
            a.randomize(1, id, 100+id);
            double y[K];
            a.reference(up, original(d, id), id, 1, y);
            compare(pool, h.get(), a, 1, y, "Gaussian", false);
            found = true;
            break;
        }
        assert(found);
    }
}

void router() {
    float logits[1024]{}, bias[512]{}, alpha[20];
    unsigned ids[20];
    bias[511] = 1;
    logits[511] = std::log(3.f);
    std::fill_n(logits+512, 512, -20.f);
    ok(bs_cpu_moe_top10(2, logits, bias, ids, alpha));
    for (unsigned j = 0; j < 10; ++j) {
        assert(ids[j] == (j ? j-1 : 511) && ids[j+10] == ids[j]);
        const double unbiased = j ? .5 : .75;
        assert(std::abs(alpha[j] - 3.16*unbiased/5.25) < 1.e-6);
        assert(std::abs(alpha[j+10] - 3.16*16384/(1+std::exp(20.))) < 1.e-9);
    }
    logits[0] = NAN;
    assert(bs_cpu_moe_top10(1, logits, bias, ids, alpha) == BS_CPU_RANGE);
}

// A sparse pair of GGUF payloads. Only one expert per tensor is written.
struct Fixture {
    char path[128] = "/data/barbatos-serve/target-wave4a/edge.XXXXXX";
    int fd = mkstemp(path);
    bs_cpu_gguf_tensor u{path, 32, {K,H,512,1}, 39};
    bs_cpu_gguf_tensor d{path, 32+tensor_bytes, {H,K,512,1}, 39};
    Raw up = Raw(bytes), down = Raw(bytes);

    Fixture() {
        assert(fd >= 0 && !ftruncate(fd, 32+2*tensor_bytes));
        for (unsigned j = 0; j < bytes; j += 17) up[j] = down[j] = 120;
    }
    void write() {
        assert(pwrite(fd, up.data(), bytes, u.offset) == ssize_t(bytes));
        assert(pwrite(fd, down.data(), bytes, d.offset) == ssize_t(bytes));
    }
    void reject(int status, uint64_t budget = 2*bytes) {
        bs_cpu_experts *h = nullptr;
        assert(bs_cpu_experts_load(&u, &d, 0, 1, budget, &h, nullptr) == status && !h);
    }
    ~Fixture() { close(fd); unlink(path); }
};

void fast_exponents(bs_cpu_pool *pool) {
    Fixture f;
    f.up[0] = f.down[0] = 175;
    f.up[1] = f.down[1] = 2; // E2M1 = 1
    f.write();
    auto h = load(f.u, f.d, 0, 1);
    Input a;
    a.ids[0] = 0;
    a.alpha[0] = 1;
    a.x[0] = 127.f * 65504; // largest normal half scale, combined exponent = 189
    float out[K];
    double ref[K];
    a.reference(f.up, f.down, 0, 1, ref);
    assert(ref[0] == 0x1p56);
    for (unsigned mode : {BS_CPU_BF16, BS_CPU_VNNI}) {
        const auto s = a.run(pool, h.get(), mode, 1, out);
        // Check the pre-activation too, since tanh saturates here.
        const float peak = 127.f * (mode == BS_CPU_BF16 ? 65536.f : 65504.f);
        assert(s.max_up == std::ldexp(peak, 48) && !s.fallback_rows);
        Metrics error;
        error.check(out, ref, mode);
        assert(error.l2 < 1.e-4);
        std::printf("%s synthetic e=175 z=%a relL2=%.9g fallback=%u\n",
                    label(mode), s.max_up, error.l2, s.fallback_rows);
    }
    f.up[0] = 62;
    f.write();
    h = load(f.u, f.d, 0, 1);
    a.x[0] = 127.f * 0x1p-60f; // smallest combined normal scale, biased exponent = 1
    auto s = a.run(pool, h.get(), BS_CPU_VNNI, 1, out);
    assert(s.max_up == 127.f * 0x1p-125f && !s.fallback_rows);
    std::printf("VNNI synthetic e=62 d=2^-60 z=%a fallback=%u\n", s.max_up, s.fallback_rows);
}

void isolated_groups(bs_cpu_pool *pool) {
    Fixture f;
    f.up[0] = f.down[0] = 127;
    f.up[1] = f.down[1] = 2;
    // Two independent up workers can mark hidden groups 1 and 31 of
    // the same route. Scaling by 2^48 twice makes each correction visible.
    for (unsigned offset : {128*408u + 4*17u, (H-128)*408 + 20*17}) {
        f.up[offset] = 175;
        f.up[offset+1] = 2;
    }
    for (unsigned offset : {2176+4*17, 2*2176+124*17}) {
        f.down[offset] = 175;
        f.down[offset+1] = 2;
    }
    f.write();
    auto h = load(f.u, f.d, 0, 1);
    Input normal;
    for (unsigned t = 0; t < 4; ++t) {
        normal.ids[t*A] = 0;
        normal.alpha[t*A] = 1;
        normal.x[t*K] = .93f + t*.17f;
    }
    Input mixed = normal;
    mixed.x[128] = 0x1p-80f;
    mixed.x[640] = 0x1p-81f;
    for (unsigned mode : {BS_CPU_BF16, BS_CPU_VNNI}) {
        float expected[4*K], actual[4*K];
        assert(!normal.run(pool, h.get(), mode, 4, expected).fallback_rows);
        expected[1] = 0x1p-16f;
        expected[2] = 0x1p-18f;
        const auto s = mixed.run(pool, h.get(), mode, 4, actual);
        assert(s.fallback_rows == H+K && !std::memcmp(expected, actual, sizeof(expected)));
        std::printf("%s M=4 extreme groups corrected on one route, 3 peers bit-exact\n", label(mode));
    }
}

void edges(bs_cpu_pool *pool) {
    for (int e = 0; e < 255; ++e) assert(bs_cpu_ue8m0(e) == std::ldexp(1.f, e-127));
    assert(bs_cpu_ue8m0(255) == 0);
    Fixture f;
    f.reject(BS_CPU_NOMEM, 2*bytes-1);
    f.u.ne[0] = H;
    f.reject(BS_CPU_INVALID);
    f.u.ne[0] = K;
    f.u.offset = UINT64_MAX-31;
    f.reject(BS_CPU_FORMAT);
    f.u.offset = f.d.offset;
    f.reject(BS_CPU_FORMAT);
    f.u.offset = 32;
    f.up[0] = 127;
    f.up[1] = 2; // z = x[0]
    constexpr unsigned exps[] = {0,1,62,125,253,254};
    for (unsigned i = 0; i < std::size(exps); ++i) {
        f.down[i*2176] = exps[i];
        f.down[i*2176+1] = 2;
    }
    f.write();
    Input a;
    a.ids[0] = 0;
    a.alpha[0] = 1;
    a.x[0] = 127.f/128; // exactly representable in both activation formats
    float out[K];
    double ref[K];
    a.reference(f.up, f.down, 0, 1, ref);
    for (unsigned mode : {BS_CPU_BF16, BS_CPU_VNNI}) {
        bs_cpu_load_info info{};
        auto h = load(f.u, f.d, 0, 1, &info);
        assert(info.bytes == 2*bytes && info.min_exponent == 0 && info.max_exponent == 254);
        const auto saved = _mm_getcsr();
        _mm_setcsr(saved | 0x8040); // host with FTZ and DAZ
        auto stats = a.run(pool, h.get(), mode, 1, out);
        assert(_mm_getcsr() == (saved | 0x8040));
        _mm_setcsr(saved);
        assert(stats.fallback_rows == K);
        Metrics error;
        error.check(out, ref, mode);
        for (unsigned i = 0; i < std::size(exps); ++i)
            assert(out[i] > 0 && std::abs(out[i]/ref[i]-1.) < 1.e-6);
        a.x[0] = 3;
        std::fill_n(out, K, -13.f);
        assert(bs_cpu_moe_mxfp4_forward(pool, h.get(), mode, 1, a.x, a.ids, a.alpha, out, nullptr)
               == BS_CPU_RANGE);
        assert(std::all_of(out, out+K, [](float v) { return v == -13.f; }));
        a.x[0] = 127.f/128;
        std::printf("%s synthetic e=0,1,62,125,253,254 cos=%.10f relL2=%.9g overflow rejected\n",
                    label(mode), error.cosine, error.l2);
    }
    f.down[0] = 255;
    f.write();
    f.reject(BS_CPU_FORMAT);
    f.down[0] = 254;
    f.down[1] = 4; // 2 * 2^127 cannot be stored as f32
    f.write();
    f.reject(BS_CPU_RANGE);
    f.down[0] = 253;
    f.down[1] = 6;
    f.write();
    f.reject(BS_CPU_RANGE);
    std::puts("UE8M0 0..254 exact, 255 rejected, out-of-range weights rejected");

    // Make every down row provably finite. Exercise the old clipping
    // boundary, the full phi range and the two signed activation extremes.
    for (unsigned i = 0; i < std::size(exps); ++i) {
        f.down[i*2176] = 127;
        f.down[i*2176+1] = 2;
    }
    f.write();
    auto h = load(f.u, f.d, 0, 1);
    for (unsigned mode : {BS_CPU_BF16, BS_CPU_VNNI}) {
        for (float z : {0.f, -10.f, 5.91f, 5.92f, 10.f, 1024.f}) {
            a.x[0] = z;
            auto s = a.run(pool, h.get(), mode, 1, out);
            const auto expected = std::pow(std::max(0., 16*std::tanh(z/16.)), 2);
            assert(std::abs(expected - out[0]) <= .01*expected && s.fallback_rows == 0);
            if (z >= 10 || (z >= 5.92f && mode == BS_CPU_VNNI)) assert(out[0] > 32);
        }
    }
    a.x[0] = NAN;
    assert(bs_cpu_moe_mxfp4_forward(pool, h.get(), 0, 1, a.x, a.ids, a.alpha, out, nullptr)
           == BS_CPU_RANGE);
    a.x[0] = 1;
    a.ids[1] = 0;
    assert(bs_cpu_moe_mxfp4_forward(pool, h.get(), 0, 1, a.x, a.ids, a.alpha, out, nullptr)
           == BS_CPU_INVALID);
    a.ids[0] = a.ids[1] = BS_CPU_SKIP;
    a.run(pool, h.get(), BS_CPU_AUTO, 1, out);
    assert(std::all_of(out, out+K, [](float v) { return v == 0; }));
    std::puts("zero/negative, z=5.91/5.92/10/1024, all-hit and failure cases PASS");
}

void wake_test(bs_cpu_pool *pool) {
    uint64_t ns;
    ok(bs_cpu_pool_probe(pool, &ns));
    auto start = std::clock();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    double idle = 1e3 * (std::clock()-start)/CLOCKS_PER_SEC;
    ok(bs_cpu_pool_probe(pool, &ns));
    double cold = ns/1e3;
    std::array<uint64_t, 1000> times;
    for (auto &v : times) ok(bs_cpu_pool_probe(pool, &v));
    std::sort(times.begin(), times.end());
    std::printf("workers=%u active last-start p50=%.3f p99=%.3f us cold=%.3f us "
                "idle CPU=%.3f ms/100ms\n", bs_cpu_pool_threads(pool),
                times[499]/1e3, times[989]/1e3, cold, idle);
    assert(times[499] < 5000 && idle < 20);
}

uint64_t anonymous_bytes() {
    std::ifstream rollup("/proc/self/smaps_rollup");
    std::string key;
    while (rollup >> key) {
        if (key == "Anonymous:") {
            uint64_t kb;
            rollup >> kb;
            return kb*1024;
        }
        rollup.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    std::abort();
}

constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
constexpr uint64_t full_layer = 2*tensor_bytes;
static_assert(full_layer == 1632*MiB);

void ram_boundaries() {
    auto boundary = [](const bs_cpu_ram_snapshot &s, uint64_t headroom) {
        ok(bs_cpu_ram_check(&s, headroom));
        assert(bs_cpu_ram_check(&s, headroom+1) == BS_CPU_NOMEM);
        assert(bs_cpu_ram_check(&s, UINT64_MAX) == BS_CPU_NOMEM);
    };
    // 23 GiB charged, 21 GiB on file LRUs. The 64 MiB being written
    // must stay charged, as must all 2 GiB outside the file LRUs.
    bs_cpu_ram_snapshot s{UINT64_MAX, 23*GiB, 32*GiB, 31*GiB,
                          19*GiB, 2*GiB, 48*MiB, 16*MiB};
    boundary(s, 30*GiB-64*MiB);
    assert(16*full_layer > s.mem_total-s.memory_current);
    ok(bs_cpu_ram_check(&s, 16*full_layer));
    auto step = s;
    for (unsigned i = 0; i < 16; ++i) {
        ok(bs_cpu_ram_check(&step, full_layer));
        step.mem_available -= full_layer;
        step.memory_current += full_layer;
        if (step.memory_current > step.mem_total) {
            step.inactive_file -= step.memory_current - step.mem_total;
            step.memory_current = step.mem_total;
        }
    }
    boundary(step, 30*GiB-64*MiB-16*full_layer);
    s.mem_total = s.mem_available = 64*GiB;
    boundary(s, 30*GiB-64*MiB); // CT ceiling
    s.mem_total = 30*GiB;
    boundary(s, 28*GiB-64*MiB);
    s.memory_max = 28*GiB;
    boundary(s, 26*GiB-64*MiB);
    s.mem_available = full_layer-1;
    assert(bs_cpu_ram_check(&s, full_layer) == BS_CPU_NOMEM);
    boundary(s, full_layer-1);
    s.mem_available = 30*GiB;
    s.inactive_file = 32*MiB;
    s.active_file = 0;
    boundary(s, 5*GiB); // pending > LRU, no unsigned wrap or credit
    s.memory_current = s.memory_max + 1;
    assert(bs_cpu_ram_check(&s, 1) == BS_CPU_NOMEM);
    s.active_file = UINT64_MAX;
    assert(bs_cpu_ram_check(&s, 1) == BS_CPU_INVALID);
    std::puts("RAM 16 simulated loads, dirty/writeback, CT/cgroup/MemTotal/MemAvailable, +1 B PASS");
}

// The loader marks its anonymous mapping MADV_DONTDUMP, separating it
// from neighboring VMAs. Check that mapping directly. Process-wide totals
// also include allocator and sanitizer bookkeeping during munmap.
bool has_full_layer() {
    std::ifstream smaps("/proc/self/smaps");
    assert(smaps);
    bool selected = false;
    for (std::string line; std::getline(smaps, line);) {
        unsigned long start, end, kb;
        char perms[5];
        if (std::sscanf(line.c_str(), "%lx-%lx %4s", &start, &end, perms) == 3) {
            selected = end-start == full_layer && !std::strcmp(perms, "rw-p");
        } else if (selected && std::sscanf(line.c_str(), "Anonymous: %lu kB", &kb) == 1) {
            assert(kb*1024 == full_layer);
            return true;
        }
    }
    assert(smaps.eof());
    return false;
}

void load_full_layer(const Index &index) {
    bs_cpu_ram_snapshot s;
    ok(bs_cpu_ram_read(&s));
    const auto limit = std::min({32*GiB, s.memory_max, s.mem_total});
    const auto lru = s.inactive_file + s.active_file;
    const auto pending = s.file_dirty + s.file_writeback;
    const auto clean = lru > pending ? lru-pending : 0;
    const auto used = s.memory_current > clean ? s.memory_current-clean : 0;
    const auto free = std::min(s.mem_available, limit > used ? limit-used : 0);
    const auto rc = bs_cpu_ram_check(&s, 16*full_layer);
    std::printf("RAM live current=%lu clean=%lu effective=%lu limit=%lu MemAvailable=%lu "
                "headroom=%lu preflight_16x512=%d\n",
                s.memory_current, clean, used, limit, s.mem_available, free, rc);
    assert(rc == (free >= 16*full_layer ? BS_CPU_OK : BS_CPU_NOMEM));
    assert(bs_cpu_ram_check(&s, free+1) == BS_CPU_NOMEM);
    ok(bs_cpu_ram_check(&s, full_layer));

    // Only one layer is resident. Probe its last expert to verify both
    // tensor tails and release it before any other live GGUF tests.
    const auto &up = index.get(3, true), &down = index.get(3, false);
    bs_cpu_experts *rejected = nullptr;
    assert(bs_cpu_experts_load(&up, &down, 0, 512, full_layer-1, &rejected, nullptr)
           == BS_CPU_NOMEM && !rejected);
    assert(!has_full_layer());
    const auto before = anonymous_bytes();
    const auto start = Clock::now();
    bs_cpu_load_info info{};
    auto h = load(up, down, 0, 512, &info);
    const double seconds = std::chrono::duration<double>(Clock::now()-start).count();
    assert(info.bytes == full_layer);
    check_pack(h.get(), 511, original(up, 511).data(), original(down, 511).data());
    assert(has_full_layer());
    const auto loaded = anonymous_bytes();
    h.reset();
    const auto after = anonymous_bytes();
    assert(!has_full_layer());
    std::printf("GGUF layer=3 count=512 payload=%lu e=[%u,%u] load=%.3f s "
                "anonymous before=%lu loaded=%lu after_free=%lu VMA=unmapped budget_minus_1=NOMEM\n",
                info.bytes, info.min_exponent, info.max_exponent, seconds, before, loaded, after);
}

void benchmark(bs_cpu_pool *pool, const Index &index) {
    constexpr unsigned layers[] = {3,4,5,7,8,9,10,12,13,22,23,24,25,27,28,29};
    const auto before = anonymous_bytes();
    std::vector<Handle> ring;
    for (auto l : layers) ring.emplace_back(load(index.get(l, true), index.get(l, false), 0, A));
    const size_t layer_bytes = 2*A*bytes;
    const auto loaded = anonymous_bytes();
    assert(loaded >= before + layer_bytes*ring.size());
    assert(loaded < before + layer_bytes*ring.size() + (8<<20));
    std::ifstream maps("/proc/self/maps");
    for (std::string line; std::getline(maps, line);)
        assert(line.find(".gguf") == std::string::npos);
    std::printf("ring=%zu bytes real GGUF, 10 shared experts/layer, 16 warmup + 160 samples\n",
                ring.size()*layer_bytes);
    Input a;
    a.randomize(A, 0, 211);
    float out[M*K];
    for (unsigned m : {1u, 4u}) {
        for (unsigned mode : {BS_CPU_BF16, BS_CPU_VNNI}) {
            std::vector<double> times;
            double checksum = 0;
            for (unsigned i = 0; i < 176; ++i) {
                auto *h = ring[i%16].get();
                const auto start = Clock::now();
                bs_cpu_forward_stats s{};
                ok(bs_cpu_moe_mxfp4_forward(pool, h, mode, m, a.x, a.ids, a.alpha, out, &s));
                const double us = std::chrono::duration<double, std::micro>(Clock::now()-start).count();
                assert(s.unique_experts == A && s.routes == m*A && s.fallback_rows == 0);
                assert(!s.quant_range_errors);
                for (unsigned t = 0; t < m; ++t) checksum += out[t*K + (i*37)%K];
                if (i >= 16) times.push_back(us);
            }
            assert(std::isfinite(checksum));
            std::sort(times.begin(), times.end());
            std::printf("%s M=%u p50=%.3f us p99=%.3f us %.3f GB/s checksum=%.8g\n",
                        label(mode), m, times[79], times[158], layer_bytes/times[79]/1e3, checksum);
        }
    }
    ring.clear();
    const auto after = anonymous_bytes();
    std::printf("Anonymous bytes before=%lu loaded=%lu after_free=%lu\n", before, loaded, after);
    assert(after < before + (8<<20)); // pool scratch can be faulted in during the run
}
} // namespace

int main(int argc, char **argv) {
    std::setbuf(stdout, nullptr);
    cpu_set_t before, after;
    assert(!sched_getaffinity(0, sizeof(before), &before));
    bs_cpu_pool *pool = nullptr;
    ok(bs_cpu_pool_create(0, &pool));
    assert(bs_cpu_pool_threads(pool) == unsigned(std::min(12, CPU_COUNT(&before))));
    wake_test(pool);
    const Index index;
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
        benchmark(pool, index);
    } else {
        ram_boundaries();
        load_full_layer(index);
        router();
        edges(pool);
        fast_exponents(pool);
        isolated_groups(pool);
        real(pool, index, 3, 217);
        real(pool, index, 17, 256);
        real(pool, index, 37, 255);
        rare_exponents(pool, index);
    }
    bs_cpu_pool_destroy(pool);
    assert(!sched_getaffinity(0, sizeof(after), &after) && CPU_EQUAL(&before, &after));
    std::puts("PASS");
}
