#ifndef HASHJOIN_BLAKE3_REF_H
#define HASHJOIN_BLAKE3_REF_H

#include "hashjoin.h"

typedef struct {
    uint32_t cv[8];
    uint32_t stack[54][8];
    uint64_t chunk_counter;
    uint8_t block[64];
    unsigned block_len;
    unsigned blocks_compressed;
    unsigned stack_len;
} hashjoin_blake3_hasher_t;

/* Unkeyed streaming BLAKE3 with a 32-byte digest. */
void hashjoin_blake3_hasher_init(hashjoin_blake3_hasher_t *hasher);
void hashjoin_blake3_hasher_update(hashjoin_blake3_hasher_t *hasher, const void *input, size_t len);
void hashjoin_blake3_hasher_finalize(const hashjoin_blake3_hasher_t *hasher, uint8_t out[32]);

/* Single-block keyed hashes take 1 to 64 input bytes and write HASHJOIN_LABEL_BYTES.
   The output buffer must be disjoint from all inputs. */
void hashjoin_blake3_keyed_short(const uint32_t key_words[8], const uint8_t *msg,
                              size_t msg_len, uint8_t out[HASHJOIN_LABEL_BYTES]);

#endif
