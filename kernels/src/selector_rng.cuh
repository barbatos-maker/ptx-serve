#pragma once
namespace selector_rng {
__device__ inline unsigned mix(unsigned h, unsigned word) {
    unsigned k = word * 0xcc9e2d51u;
    k = ((k << 15) | (k >> 17)) * 0x1b873593u;
    h ^= k;
    return ((h << 13) | (h >> 19)) * 5u + 0xe6546b64u;
}
__device__ inline float gumbel(uint64_t seed, unsigned position, int id) {
    unsigned h = mix(mix(mix(mix(0, unsigned(seed)), unsigned(seed >> 32)), position), id) ^ 16u;
    h = (h ^ (h >> 16)) * 0x85ebca6bu;
    h = (h ^ (h >> 13)) * 0xc2b2ae35u;
    h ^= h >> 16;
    float u = (h >> 16) * 0x1p-16f + ((h & 65535u) + .5f) * 0x1p-32f;
    float neglog;
    if (u < .25f) {
        float poly = 1.f / 8;
#pragma unroll
        for (int i = 7; i > 0; i--)
            poly = fmaf(poly, u, 1.f / i);
        neglog = u * poly;
    } else
        neglog = -logf(fmaxf(1.f - u, 0x1p-24f));
    return -logf(neglog);
}
} // namespace selector_rng
