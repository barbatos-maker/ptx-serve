#include "muse_glimmer.cuh"
#include <cstring>
#include <future>
#include <memory>

namespace muse {
namespace {
struct Arena {
    Byte *p;
    size_t used{};
    template <class T> T *get(size_t n) {
        auto dst = p ? reinterpret_cast<T *>(p + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~size_t(255);
        return dst;
    }
};
// Slots are in logical projection order. Q/K/gate and gate/up have
// consecutive local weight tiles, and separate consecutive scale tiles.
size_t weights(Rank &r, Byte *base) {
    Arena a{base};
    int slot = 0;
    auto bind = [&](Byte *dst, int n, int bytes, int split, Encoding type, float *alpha = nullptr) {
        r.spans[slot++] = {dst, alpha, n, bytes, split, type};
    };
    auto norm = [&](int n = H, int m = 1) {
        BF *p = a.get<BF>(m * n);
        bind((Byte *)p, m, n * 2, 0, Encoding::BFloat);
        return p;
    };
    auto nv = [&](Matrix &p, int k, int split, std::initializer_list<int> rows, bool a16 = false) {
        int n = 0;
        for (int size : rows)
            n += size;
        p.w = a.get<Byte>(size_t(n) * k / 2);
        p.sf = a.get<Byte>(size_t(n) * k / 16);
        float *alpha[] = {&p.a, &p.b, &p.c, &p.d};
        int off = 0, part = 0;
        for (int size : rows) {
            bind(base ? p.w + off / 2 : nullptr, size, k / 2, split, Encoding::Packed);
            bind(base ? p.sf + off / 16 : nullptr, size, k / 16, split, Encoding::E4M3);
            bind(nullptr, 1, 4, 0, Encoding::Alpha, alpha[part++]);
            if (!a16)
                bind(nullptr, 1, 4, 0, Encoding::Input, part == 1 ? &p.input : &p.up_input);
            off += size * k;
        }
    };
    auto mx = [&](Matrix &p, int n, int k, int split) {
        p.w = a.get<Byte>(size_t(n) * k);
        p.sf = a.get<Byte>(size_t(n) * k / 32);
        bind(p.w, n, k, split, Encoding::E4M3);
        bind(p.sf, n, k / 32, split, Encoding::UE8M0);
    };
    nv(r.embed, H, 1, {V}, true);
    r.last = norm();
    if (r.qat)
        nv(r.head, H, 1, {V}, true);
    else
        mx(r.head, V, H, 1);
    for (auto &l : r.layers) {
        l.pre_attn = norm();
        l.post_attn = norm();
        l.pre_ff = norm();
        l.post_ff = norm();
        if (r.qat) {
            nv(l.qkg, H, 1, {Q, D, D, Q}, true);
        } else {
            l.v = a.get<BF>(H * D);
            bind((Byte *)l.v, D, 2 * H, 1, Encoding::BFloat);
            nv(l.qkg, H, 1, {Q, D, Q});
        }
        nv(l.o, Q, 2, {H}, r.qat);
        nv(l.gu, H, 1, {I, I});
        if (r.qat)
            nv(l.down, I, 2, {H});
        else
            mx(l.down, H, I, 2);
    }
    if (r.draft) {
        // Split each convolution tap by group, QKV by head and the two
        // output projections by output channel. Both vocab tables alias T.
        auto &d = r.a;
        nv(d.fc, 5 * H, 1, {H / 2}, true);
        d.hidden = norm();
        d.last = norm();
        d.projection = norm(H, 256);
        d.pred = norm(256, 2 * V);
        d.succ = norm(256, 2 * V);
        for (auto &l : d.layers) {
            l.pre[0] = norm();
            l.pre[1] = norm();
            l.qn = norm(D);
            l.kn = norm(D);
            for (int j = 0; j < 2; j++) {
                l.base[j] = norm(4 * H);
                l.projection[j] = a.get<BF>(H / 8 * H);
                bind((Byte *)l.projection[j], 4, H / 32 * H * 2, 2, Encoding::BFloat);
            }
            nv(l.qkv, H, 1, {Q, DraftKV, DraftKV}, true);
            nv(l.o, 2 * Q, 1, {H / 2}, true);
            nv(l.gu, H, 1, {I, I}, true);
            nv(l.down, 2 * I, 1, {H / 2}, true);
        }
    }
    r.slot_count = slot;
    return a.used;
}
size_t state(Rank &r, Byte *base, int batch) {
    Arena a{base};
    auto &c = r.cache;
    auto &w = r.w;
    r.kv_bytes = 0;
    auto cache = [&](Cache &kv, size_t slots) {
        size_t bytes = slots * kv.layout.token_bytes;
        kv.pages = int(slots >> kv.layout.page_shift);
        kv.data = a.get<Byte>(bytes);
        kv.table = a.get<int>(kv.pages);
        r.kv_bytes += bytes;
    };
    cache(c, size_t(batch) * 13 * c.cap);
    cache(r.swa, size_t(batch) * 39 * r.swa.ring);
    int outputs = r.qat ? batch * Block : batch;
    if (r.draft) {
        auto &d = r.a;
        // Context features are projected before the next iteration. Extra
        // slots protect the oldest 2047 live positions during verification.
        d.cache = a.get<BF>(5 * batch * (Window + Block) * 2 * DraftKV);
        d.features = a.get<BF>(Rows * 5 * H);
        d.tmp = a.get<BF>(batch * Block * 2 * DraftKV);
        d.delta = a.get<BF>(batch * Block * H / 4);
        d.top = a.get<bs_candidate_t>(batch * 15 * 16);
    }
    if (r.qat) {
        for (auto &l : r.layers) {
            l.gu.bias = a.get<uint2>((2 * I / 16) * (H / 512));
            l.down.bias = a.get<uint2>((H / 16) * ((I + 511) / 512));
        }
    }
    if (r.qat)
        w.tiles = a.get<BF>(Rows * H * (r.draft ? 5 : 1));
    w.trig = a.get<float2>(c.cap * 64);
    w.in = a.get<MuseInput>(1);
    w.out = a.get<MuseOutput>(1);
    w.signal = a.get<Signals>(Batch + 16);
    w.error = a.get<int>(1);
    r.digest = a.get<unsigned long long>(1);
    w.res = a.get<BF>(Rows * H);
    w.x = a.get<BF>(Rows * H);
    w.qkg = a.get<BF>(Rows * QatProj);
    w.qkg_aux = a.get<BF>(Rows * I);
    w.v = a.get<BF>(Rows * D);
    w.act = a.get<BF>(std::max(Rows * 2 * I, outputs * V));
    w.qx = a.get<Byte>(Rows * I);
    w.sx = a.get<Byte>(Rows * I / 16);
    w.partial = a.get<BF>(Rows * H);
    w.inbox = a.get<BF>(4 * Rows * H);
    w.keys = a.get<BF>(batch * std::min(c.cap, DenseLimit) * D);
    w.values = a.get<BF>(batch * std::min(c.cap, DenseLimit) * D);
    w.queries = a.get<BF>(Rows * Q);
    w.prob = a.get<BF>(size_t(Rows) * 16 * std::min(c.cap, DenseLimit));
    w.workspace = a.get<Byte>(8 << 20);
    w.logits = a.get<float>(outputs * V);
    w.candidates = a.get<bs_candidate_t>(128 * outputs);
    return a.used;
}

// Validate packed bytes on-device and fingerprint both rank-local slices.
// The checksum is for comparing reloads, not authenticating the checkpoint.
__global__ void inspect(const unsigned *p, int count, unsigned origin, Encoding type,
                        unsigned long long *digest, int *error) {
    unsigned long long sum = 0;
    bool invalid = false;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256) {
        unsigned v = p[i];
        if (type == Encoding::BFloat)
            invalid |= (v & 0x7f80) == 0x7f80 || (v & 0x7f800000) == 0x7f800000;
        if (type == Encoding::E4M3 || type == Encoding::UE8M0) {
            unsigned mask = type == Encoding::E4M3 ? 0x7f7f7f7fu : 0xffffffffu;
            unsigned z = (~v) & mask;
            invalid |= ((z - 0x01010101u) & ~z & 0x80808080u) != 0;
        }
        sum += (unsigned long long)v * ((origin + i) * 2654435761u + 1u);
    }
    if (invalid)
        atomicExch(error, BS_INVALID_ARGUMENT);
    for (int d = 16; d; d /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    if (!(threadIdx.x % 32))
        atomicAdd(digest, sum);
}

struct Upload {
    static constexpr size_t Chunk = 8 << 20;
    struct Buffer {
        Byte *data{};
        cudaEvent_t done[2]{};
        ~Buffer() {
            for (int i = 0; i < 2; i++)
                if (done[i]) {
                    cudaSetDevice(i);
                    cudaEventSynchronize(done[i]);
                    cudaEventDestroy(done[i]);
                }
            if (data)
                cudaFreeHost(data);
        }
    } buffers[2];
    int index{};
    bs_status_t stream(Rank *r, const MuseTensor *t, size_t count, bool wake) {
        for (auto &b : buffers) {
            CUDA(cudaHostAlloc(&b.data, Chunk, cudaHostAllocPortable));
            for (int i = 0; i < 2; i++) {
                CUDA(cudaSetDevice(i));
                CUDA(cudaEventCreateWithFlags(&b.done[i], cudaEventDisableTiming));
            }
        }
        std::array<bool, Slots> seen{};
        REQUIRE(count == size_t(r[0].slot_count) && count <= Slots);
        for (size_t j = 0; j < count; j++) {
            const auto &x = t[j];
            REQUIRE(x.src && unsigned(x.slot) < count && !seen[x.slot]);
            seen[x.slot] = true;
            auto &sp = r[0].spans[x.slot];
            REQUIRE(x.rows == sp.rows && x.row_bytes == sp.bytes && x.split == sp.split);
            if (!sp.dst) {
                float value;
                memcpy(&value, x.src, 4);
                REQUIRE(std::isfinite(value) && value > 0);
                if (sp.type == Encoding::Input && !r[0].qat)
                    REQUIRE(value == 1.f);
                {
                    REQUIRE(!wake || value == *sp.alpha);
                    *sp.alpha = *r[1].spans[x.slot].alpha = value;
                }
                continue;
            }
            size_t width = x.row_bytes, step = width * (x.split == 2 ? 2 : 1);
            size_t rows = x.rows * (x.split == 1 ? 2 : 1);
            for (size_t first = 0; first < rows;) {
                size_t n = std::min(rows - first, Chunk / step);
                auto &b = buffers[index++ % 2];
                for (auto ev : b.done)
                    CUDA(cudaEventSynchronize(ev));
                memcpy(b.data, x.src + first * step, n * step);
                for (int i = 0; i < 2; i++) {
                    size_t start = x.split == 1 ? i * x.rows : 0;
                    size_t lo = std::max(first, start), hi = std::min(first + n, start + x.rows);
                    if (lo >= hi)
                        continue;
                    CUDA(cudaSetDevice(i));
                    Byte *dst = r[i].spans[x.slot].dst + (lo - start) * width;
                    Byte *src = b.data + (lo - first) * step;
                    auto s = r[i].s;
                    if (x.split == 2)
                        CUDA(cudaMemcpy2DAsync(dst, width, src + i * width, step, width, hi - lo,
                                               cudaMemcpyHostToDevice, s));
                    else
                        CUDA(cudaMemcpyAsync(dst, src, (hi - lo) * width, cudaMemcpyHostToDevice,
                                             s));
                    CUDA(cudaEventRecord(b.done[i], s));
                }
                first += n;
            }
        }
        return BS_OK;
    }
};
} // namespace
bs_status_t Rank::allocate(int cap, int batch, bs_kv_config_t kv, bs_kv_config_t local) {
    batch_size = batch;
    REQUIRE(cache.layout.init(kv, 1) && swa.layout.init(local, 1));
    cache.cap = cap;
    // An entire chunk is appended before any query reads. Preserve the
    // preceding 2047 slots even when the chunk straddles the ring boundary.
    swa.ring = std::min(cap, Window + (qat ? Rows : 128));
    weight_bytes = muse::weights(*this, nullptr);
    state_bytes = muse::state(*this, nullptr, batch);
    CUDA(cudaSetDevice(id));
    CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    TRY(bs_vmm_reserve(rt, id, weight_bytes, &model));
    TRY(bs_vmm_reserve(rt, id, state_bytes, &state));
    void *addr;
    TRY(bs_vmm_address(model, &addr));
    weights = (Byte *)addr;
    TRY(bs_vmm_address(state, &addr));
    arena = (Byte *)addr;
    muse::weights(*this, weights);
    muse::state(*this, arena, batch);
    return BS_OK;
}

bs_status_t Rank::validate(bool wake) {
    CUDA(cudaSetDevice(id));
    CUDA(cudaMemsetAsync(w.error, 0, sizeof(int), s));
    CUDA(cudaMemsetAsync(w.signal, 0, (Batch + 16) * sizeof(Signals), s));
    CUDA(cudaMemsetAsync(digest, 0, sizeof(*digest), s));
    for (auto &p : spans)
        if (p.dst) {
            int n = p.rows * p.bytes / 4;
            inspect<<<std::min(1024, div_up(n, 256)), 256, 0, s>>>((const unsigned *)p.dst, n,
                                                                   unsigned((p.dst - weights) / 4),
                                                                   p.type, digest, w.error);
        }
    if (qat)
        for (auto &l : layers) {
            REQUIRE(l.qkg.a == l.qkg.b && l.qkg.a == l.qkg.c && l.qkg.a == l.qkg.d);
            REQUIRE(l.gu.a == l.gu.b && l.gu.input == l.gu.up_input);
        }
    if (draft)
        for (auto &l : a.layers)
            REQUIRE(l.qkv.a == l.qkv.b && l.qkv.a == l.qkv.c && l.gu.a == l.gu.b);
    init_cache(*this);
    TRY(pack());
    int error;
    unsigned long long hash;
    CUDA(cudaMemcpyAsync(&error, w.error, sizeof(error), cudaMemcpyDeviceToHost, s));
    CUDA(cudaMemcpyAsync(&hash, digest, sizeof(hash), cudaMemcpyDeviceToHost, s));
    CUDA(cudaStreamSynchronize(s));
    REQUIRE(!error && (!wake || hash == checksum));
    checksum = hash;
    return BS_OK;
}

bs_status_t upload_pair(Rank *r, const MuseTensor *ts, size_t n, bool wake) {
    if (wake)
        for (int i = 0; i < 2; i++) {
            TRY(bs_vmm_restore(r[i].model, nullptr, r[i].weight_bytes));
            TRY(bs_vmm_restore(r[i].state, nullptr, r[i].state_bytes));
        }
    Upload loader;
    TRY(loader.stream(r, ts, n, wake));
    auto job = std::async(std::launch::async, [&] { return r[0].validate(wake); });
    auto rc = r[1].validate(wake);
    TRY(job.get());
    return rc;
}
} // namespace muse
