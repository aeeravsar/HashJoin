#ifndef HASHJOIN_BYTES_H
#define HASHJOIN_BYTES_H

#include <stdint.h>

static inline uint32_t load32_le(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t load64_le(const uint8_t *p)
{
    return load32_le(p) | ((uint64_t)load32_le(p + 4) << 32);
}

static inline void store32_le(uint8_t *p, uint32_t x)
{
    for (unsigned i = 0; i < 4; ++i) {
        p[i] = (uint8_t)(x >> (8 * i));
    }
}

static inline void store64_le(uint8_t *p, uint64_t x)
{
    for (unsigned i = 0; i < 8; ++i) {
        p[i] = (uint8_t)(x >> (8 * i));
    }
}

#endif
