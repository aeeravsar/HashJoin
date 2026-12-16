#ifndef HASHJOIN_INTERNAL_H
#define HASHJOIN_INTERNAL_H

#include "bytes.h"
#include "hashjoin.h"

static inline void hashjoin_key_words(const uint8_t key[HASHJOIN_KEY_BYTES], uint32_t words[8])
{
    for (unsigned i = 0; i < 8; ++i) {
        words[i] = load32_le(key + 4 * i);
    }
}

static inline int hashjoin_indices_distinct(const uint32_t indices[HASHJOIN_LEAF_COUNT])
{
    for (unsigned i = 1; i < HASHJOIN_LEAF_COUNT; ++i) {
        for (unsigned j = 0; j < i; ++j) {
            if (indices[i] == indices[j]) {
                return 0;
            }
        }
    }
    return 1;
}

static inline int hashjoin_canonicalize_proof(uint32_t indices[HASHJOIN_LEAF_COUNT],
                                             uint8_t proof[HASHJOIN_PROOF_BYTES])
{
    if (!hashjoin_indices_distinct(indices)) {
        return 0;
    }
    for (unsigned half = 1; half < HASHJOIN_LEAF_COUNT; half *= 2) {
        for (unsigned off = 0; off < HASHJOIN_LEAF_COUNT; off += 2 * half) {
            /* Each child now starts with its smallest leaf. */
            if (indices[off] > indices[off + half]) {
                for (unsigned i = 0; i < half; ++i) {
                    uint32_t tmp = indices[off + i];
                    indices[off + i] = indices[off + half + i];
                    indices[off + half + i] = tmp;
                }
            }
        }
    }
    for (unsigned i = 0; i < HASHJOIN_LEAF_COUNT; ++i) {
        store32_le(proof + 4 * i, indices[i]);
    }
    return 1;
}

#endif
