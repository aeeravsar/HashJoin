#include "blake3_ref.h"

#include <stdlib.h>
#include <string.h>

#include "bytes.h"

enum {
    CHUNK_START = 1,
    CHUNK_END = 2,
    PARENT = 4,
    ROOT = 8,
    KEYED_HASH = 16
};

static const uint32_t blake3_iv[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};

static const uint8_t blake3_schedule[7][16] = {
    { 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15},
    { 2,  6,  3, 10,  7,  0,  4, 13,  1, 11, 12,  5,  9, 14, 15,  8},
    { 3,  4, 10, 12, 13,  2,  7, 14,  6,  5,  9,  0, 11, 15,  8,  1},
    {10,  7, 12,  9, 14,  3, 13, 15,  4,  0, 11,  2,  5,  8,  1,  6},
    {12, 13,  9, 11, 15, 10, 14,  8,  7,  2,  5,  3,  0,  1,  6,  4},
    { 9, 14, 11,  5,  8, 12, 15,  1, 13,  3,  0, 10,  2,  6,  4,  7},
    {11, 15,  5,  0,  1,  9,  8,  6, 14, 10,  2, 12,  3,  4,  7, 13}
};

typedef struct {
    uint32_t cv[8];
    uint32_t block[16];
    uint64_t counter;
    uint32_t len;
    uint32_t flags;
} output_t;

static inline uint32_t rotr32(uint32_t x, unsigned n)
{
    return (uint32_t)((x >> n) | ((0u + x) << (32 - n)));
}

static inline void mix(uint32_t v[16], unsigned a, unsigned b, unsigned c,
                       unsigned d, uint32_t x, uint32_t y)
{
    v[a] = (uint32_t)(0u + v[a] + v[b] + x);
    v[d] = rotr32(v[d] ^ v[a], 16);
    v[c] = (uint32_t)(0u + v[c] + v[d]);
    v[b] = rotr32(v[b] ^ v[c], 12);
    v[a] = (uint32_t)(0u + v[a] + v[b] + y);
    v[d] = rotr32(v[d] ^ v[a], 8);
    v[c] = (uint32_t)(0u + v[c] + v[d]);
    v[b] = rotr32(v[b] ^ v[c], 7);
}

static void hashjoin_blake3_compress(const uint32_t cv[8], const uint32_t block[16],
                                 uint64_t counter, uint32_t len, uint32_t flags,
                                 uint32_t out[8])
{
    uint32_t v[16];
    memcpy(v, cv, 8 * sizeof(*v));
    memcpy(v + 8, blake3_iv, 4 * sizeof(*v));
    v[12] = (uint32_t)counter;
    v[13] = (uint32_t)(counter >> 32);
    v[14] = len;
    v[15] = flags;

    for (unsigned r = 0; r < 7; ++r) {
        const uint8_t *s = blake3_schedule[r];
        mix(v, 0, 4,  8, 12, block[s[0]],  block[s[1]]);
        mix(v, 1, 5,  9, 13, block[s[2]],  block[s[3]]);
        mix(v, 2, 6, 10, 14, block[s[4]],  block[s[5]]);
        mix(v, 3, 7, 11, 15, block[s[6]],  block[s[7]]);
        mix(v, 0, 5, 10, 15, block[s[8]],  block[s[9]]);
        mix(v, 1, 6, 11, 12, block[s[10]], block[s[11]]);
        mix(v, 2, 7,  8, 13, block[s[12]], block[s[13]]);
        mix(v, 3, 4,  9, 14, block[s[14]], block[s[15]]);
    }
    for (unsigned i = 0; i < 8; ++i) {
        out[i] = v[i] ^ v[i + 8];
    }
}

static void load_block(uint32_t words[16], const uint8_t block[64])
{
    for (unsigned i = 0; i < 16; ++i) {
        words[i] = load32_le(block + 4 * i);
    }
}

static output_t chunk_output(const hashjoin_blake3_hasher_t *h)
{
    output_t o;
    memcpy(o.cv, h->cv, sizeof(o.cv));
    load_block(o.block, h->block);
    o.counter = h->chunk_counter;
    o.len = h->block_len;
    o.flags = CHUNK_END;
    if (h->blocks_compressed == 0) {
        o.flags |= CHUNK_START;
    }
    return o;
}

static output_t parent_output(const uint32_t left[8], const uint32_t right[8])
{
    output_t o;
    memcpy(o.cv, blake3_iv, sizeof(o.cv));
    memcpy(o.block, left, 8 * sizeof(*left));
    memcpy(o.block + 8, right, 8 * sizeof(*right));
    o.counter = 0;
    o.len = 64;
    o.flags = PARENT;
    return o;
}

static void output_cv(const output_t *o, uint32_t cv[8])
{
    hashjoin_blake3_compress(o->cv, o->block, o->counter, o->len, o->flags, cv);
}

static void start_chunk(hashjoin_blake3_hasher_t *h)
{
    memcpy(h->cv, blake3_iv, sizeof(h->cv));
    memset(h->block, 0, sizeof(h->block));
    h->block_len = 0;
    h->blocks_compressed = 0;
}

void hashjoin_blake3_hasher_init(hashjoin_blake3_hasher_t *h)
{
    h->chunk_counter = 0;
    h->stack_len = 0;
    start_chunk(h);
}

static void finish_chunk(hashjoin_blake3_hasher_t *h)
{
    uint32_t cv[8];
    output_t o = chunk_output(h);
    output_cv(&o, cv);
    uint64_t chunks = ++h->chunk_counter;

    /* Each trailing zero closes one pair of equal-sized subtrees. */
    for (; (chunks & 1u) == 0; chunks >>= 1) {
        o = parent_output(h->stack[--h->stack_len], cv);
        output_cv(&o, cv);
    }
    memcpy(h->stack[h->stack_len++], cv, sizeof(cv));
    start_chunk(h);
}

void hashjoin_blake3_hasher_update(hashjoin_blake3_hasher_t *h, const void *input, size_t len)
{
    const uint8_t *p = input;
    while (len != 0) {
        /* Keep the last block pending until its end flags are known. */
        if (h->block_len == 64) {
            if (h->blocks_compressed == 15) {
                finish_chunk(h);
            } else {
                uint32_t block[16];
                uint32_t flags = h->blocks_compressed == 0 ? CHUNK_START : 0;
                load_block(block, h->block);
                hashjoin_blake3_compress(h->cv, block, h->chunk_counter, 64, flags, h->cv);
                ++h->blocks_compressed;
                h->block_len = 0;
                memset(h->block, 0, sizeof(h->block));
            }
        }
        size_t take = 64 - h->block_len;
        if (take > len) {
            take = len;
        }
        memcpy(h->block + h->block_len, p, take);
        h->block_len += (unsigned)take;
        p += take;
        len -= take;
    }
}

void hashjoin_blake3_hasher_finalize(const hashjoin_blake3_hasher_t *h, uint8_t out[32])
{
    output_t o = chunk_output(h);
    for (unsigned n = h->stack_len; n != 0; --n) {
        uint32_t cv[8];
        output_cv(&o, cv);
        o = parent_output(h->stack[n - 1], cv);
    }

    uint32_t words[8];
    hashjoin_blake3_compress(o.cv, o.block, 0, o.len, o.flags | ROOT, words);
    for (unsigned i = 0; i < 8; ++i) {
        store32_le(out + 4 * i, words[i]);
    }
}

void hashjoin_blake3_keyed_short(const uint32_t key_words[8], const uint8_t *msg,
                              size_t msg_len, uint8_t out[HASHJOIN_LABEL_BYTES])
{
    uint8_t block[64] = {0};
    uint32_t input[16], words[8];
    if (msg_len == 0 || msg_len > sizeof(block)) {
        abort();
    }
    memcpy(block, msg, msg_len);
    load_block(input, block);
    hashjoin_blake3_compress(key_words, input, 0, (uint32_t)msg_len,
                          KEYED_HASH | CHUNK_START | CHUNK_END | ROOT, words);
    for (unsigned i = 0; i < HASHJOIN_LABEL_BYTES / 4; ++i) {
        store32_le(out + 4 * i, words[i]);
    }
}
