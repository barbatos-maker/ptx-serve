#pragma once
#include <cstdint>

// GGUF type 39. Byte i contains element i (low) and i + 16 (high).
struct MXBlock {
    uint8_t e;
    uint8_t qs[16];
    unsigned code(int i) const { return (qs[i % 16] >> (i / 16 * 4)) & 15; }
};
static_assert(sizeof(MXBlock) == 17);

inline float e2m1(unsigned code) {
    constexpr float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    return code & 8 ? -mag[code & 7] : mag[code & 7];
}
