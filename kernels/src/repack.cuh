// Weight tiles have the register order of mma.sync's A operand. One
// vector load per lane instead of four separate strided word loads.
__global__ void pack_tiles(const unsigned *src, uint4 *out, int words, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int tile = i / 32, lane = i % 32;
    int row = tile / (words / 8) * 16 + lane / 4;
    if (row >= rows) return;
    int j = row * words + tile % (words / 8) * 8 + lane % 4;
    out[i] = make_uint4(src[j], row + 8 < rows ? src[j + 8 * words] : 0, src[j + 4],
                        row + 8 < rows ? src[j + 8 * words + 4] : 0);
}
__global__ void pack_mx(const unsigned short *src, ushort4 *out, int pairs, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int tile = i / 32, lane = i % 32;
    int row = tile / (pairs / 8) * 16 + lane / 4;
    if (row >= rows) return;
    // Triton's LDSM.b16 reads four FP8 bytes per lane. HMMA uses
    // the low pair from every word before it consumes the high pairs.
    // Interleaving the two halves of each 32-wide MX block is observable
    // in the BF16 round after the FP32 MMA chain.
    int j = row * pairs + (tile / 2) % (pairs / 16) * 16 + (lane % 4) * 2 + tile % 2;
    out[i] = make_ushort4(src[j], src[j + 8 * pairs], src[j + 8], src[j + 8 * pairs + 8]);
}
template <class T> __global__ void pack_scales(const T *src, T *out, int tiles, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) out[i] = src[(i / 16 / tiles * 16 + i % 16) * tiles + (i / 16) % tiles];
}
// Canonical BF16 stays row-major for cuBLASLt. The low-M cache has
// the lifetime of the KV pool and is recreated at the same VA on wake.
static bs_status_t pack_decode(Rank &r) {
    for (auto &[name, t] : r.tensors)
        if (t.packed) {
            size_t bytes = size_t(div_up(t.rows, 16)) * 16 * t.words * 4;
            pack_tiles<<<div_up(bytes / 16, 256), 256, 0, r.s>>>(
                (const unsigned *)t.ptr, (uint4 *)t.packed, t.words, t.rows);
        }
    return status(cudaGetLastError());
}
static bs_status_t pack_weights(Rank &r, const std::vector<InkTensor> &ts) {
    std::vector<Weight *> cache;
    for (auto &t : ts) {
        std::string k = t.name;
        if (k.rfind("draft.", 0) == 0) continue;
        bool moe = k.find("mlp.experts.") != std::string::npos;
        bool nv = moe && r.tensors.count(k.substr(0, k.find("_weight") + 7) + "_amax");
        auto ptr = r.weights + t.offset;
        if (moe && k.find("_weight_scale") != std::string::npos) {
            int tiles = t.bytes / (64 * H * (nv ? 4 : 1));
            if (nv)
                pack_scales<<<div_up(t.bytes / 4, 256), 256, 0, r.s>>>(
                    (unsigned *)ptr, (unsigned *)r.staged, tiles, t.bytes / 4);
            else
                pack_scales<<<div_up(t.bytes, 256), 256, 0, r.s>>>(ptr, r.staged, tiles, t.bytes);
            CUDA(cudaMemcpyAsync(ptr, r.staged, t.bytes, cudaMemcpyDeviceToDevice, r.s));
            continue;
        }
        bool expert = moe && k.size() >= 7 && k.substr(k.size() - 7) == "_weight";
        if (!expert && k.find("controllers.") == std::string::npos &&
            k.find("mlp.gate.weight") == std::string::npos &&
            k.find("weight_proj") == std::string::npos &&
            !(k.find(".attn.") != std::string::npos && k.find("_sconv") == std::string::npos &&
              k.find(".weight") != std::string::npos))
            continue;
        int rows = expert ? 64 * H : t.rows, words = t.bytes / (rows * 4);
        if (!expert) {
            auto &w = r.tensors.at(k);
            w.rows = rows;
            w.words = words;
            cache.push_back(&w);
            continue;
        }
        for (int first = 0; first < rows; first += 8192) {
            int count = std::min(8192, rows - first);
            size_t bytes = size_t(div_up(count, 16)) * 16 * words * 4;
            auto begin = ptr + size_t(first) * words * 4;
            if (expert && !nv)
                pack_mx<<<div_up(bytes / 8, 256), 256, 0, r.s>>>(
                    (unsigned short *)begin, (ushort4 *)r.staged, words * 2, count);
            else
                pack_tiles<<<div_up(bytes / 16, 256), 256, 0, r.s>>>(
                    (unsigned *)begin, (uint4 *)r.staged, words, count);
            CUDA(cudaMemcpyAsync(begin, r.staged, bytes, cudaMemcpyDeviceToDevice, r.s));
        }
    }
    // Preserve adjacency of the six QKV tensors and controller pairs.
    std::sort(cache.begin(), cache.end(), [](auto a, auto b) { return a->ptr < b->ptr; });
    Arena a{r.w.packed};
    for (auto t : cache)
        t->packed = a.get<BF>(size_t(div_up(t->rows, 16)) * 16 * t->words * 2);
    REQUIRE(a.size <= Work::TileBytes);
    return pack_decode(r);
}
