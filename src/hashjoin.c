#include "hashjoin_internal.h"

#include <string.h>

#include "blake3_ref.h"

typedef char hashjoin_status_is_int[sizeof(hashjoin_status_t) == sizeof(int) ? 1 : -1];

static const uint8_t key_domain[12] = {
    0x48, 0x41, 0x53, 0x48, 0x4a, 0x4f, 0x49, 0x4e,
    0x2d, 0x4b, 0x45, 0x59
}; /* "HASHJOIN-KEY" */

static const uint8_t id_domain[11] = {
    0x48, 0x41, 0x53, 0x48, 0x4a, 0x4f, 0x49, 0x4e,
    0x2d, 0x49, 0x44
}; /* "HASHJOIN-ID" */

static void hash_leaf(const uint32_t key[8], uint32_t index,
                      uint8_t out[HASHJOIN_LABEL_BYTES])
{
    uint8_t msg[4];
    store32_le(msg, index);
    hashjoin_blake3_keyed_short(key, msg, sizeof(msg), out);
}

static void hash_merge(const uint32_t key[8], const uint8_t *a, const uint8_t *b,
                       uint8_t out[HASHJOIN_LABEL_BYTES])
{
    uint8_t msg[2 * HASHJOIN_LABEL_BYTES];
    if (memcmp(a, b, HASHJOIN_LABEL_BYTES) > 0) {
        const uint8_t *tmp = a;
        a = b;
        b = tmp;
    }
    memcpy(msg, a, HASHJOIN_LABEL_BYTES);
    memcpy(msg + HASHJOIN_LABEL_BYTES, b, HASHJOIN_LABEL_BYTES);
    hashjoin_blake3_keyed_short(key, msg, sizeof(msg), out);
}

int hashjoin_params_valid(hashjoin_params_t p)
{
    return p.k == HASHJOIN_K && p.b >= 10 && p.b <= 30;
}

void hashjoin_derive_key(hashjoin_params_t p, const void *header, size_t header_len,
                         uint64_t nonce, uint8_t key[HASHJOIN_KEY_BYTES])
{
    hashjoin_blake3_hasher_t h;
    uint8_t prefix[sizeof(key_domain) + 3];
    uint8_t suffix[8];
    memcpy(prefix, key_domain, sizeof(key_domain));
    prefix[sizeof(key_domain) + 0] = p.k;
    prefix[sizeof(key_domain) + 1] = p.b;
    prefix[sizeof(key_domain) + 2] = HASHJOIN_LABEL_BYTES;
    store64_le(suffix, nonce);

    hashjoin_blake3_hasher_init(&h);
    hashjoin_blake3_hasher_update(&h, prefix, sizeof(prefix));
    hashjoin_blake3_hasher_update(&h, header, header_len);
    hashjoin_blake3_hasher_update(&h, suffix, sizeof(suffix));
    hashjoin_blake3_hasher_finalize(&h, key);
}

void hashjoin_leaf(const uint8_t key[HASHJOIN_KEY_BYTES], uint32_t index,
                   uint8_t out[HASHJOIN_LABEL_BYTES])
{
    uint32_t words[8];
    hashjoin_key_words(key, words);
    hash_leaf(words, index, out);
}

void hashjoin_merge(const uint8_t key[HASHJOIN_KEY_BYTES],
                    const uint8_t a[HASHJOIN_LABEL_BYTES],
                    const uint8_t b[HASHJOIN_LABEL_BYTES], uint8_t out[HASHJOIN_LABEL_BYTES])
{
    uint32_t words[8];
    hashjoin_key_words(key, words);
    hash_merge(words, a, b, out);
}

int hashjoin_prefix_match(const uint8_t a[HASHJOIN_LABEL_BYTES],
                          const uint8_t b[HASHJOIN_LABEL_BYTES], uint8_t b_bits)
{
    if (b_bits < 10 || b_bits > 30) {
        return 0;
    }
    unsigned bytes = b_bits / 8u;
    unsigned rem = b_bits % 8u;
    return memcmp(a, b, bytes) == 0 &&
           (rem == 0 || ((a[bytes] ^ b[bytes]) >> (8 - rem)) == 0);
}

int hashjoin_root_meets_target(const uint8_t root[HASHJOIN_LABEL_BYTES],
                               const uint8_t target[HASHJOIN_LABEL_BYTES])
{
    return memcmp(root, target, HASHJOIN_LABEL_BYTES) < 0;
}

void hashjoin_pow_id(const uint8_t key[HASHJOIN_KEY_BYTES],
                     const uint8_t proof[HASHJOIN_PROOF_BYTES],
                     uint8_t out[HASHJOIN_ID_BYTES])
{
    hashjoin_blake3_hasher_t h;
    hashjoin_blake3_hasher_init(&h);
    hashjoin_blake3_hasher_update(&h, id_domain, sizeof(id_domain));
    hashjoin_blake3_hasher_update(&h, key, HASHJOIN_KEY_BYTES);
    hashjoin_blake3_hasher_update(&h, proof, HASHJOIN_PROOF_BYTES);
    hashjoin_blake3_hasher_finalize(&h, out);
}

static hashjoin_status_t check_structure(hashjoin_params_t p, const uint8_t *proof,
                                        uint32_t indices[HASHJOIN_LEAF_COUNT])
{
    if (!hashjoin_params_valid(p)) {
        return HASHJOIN_ERR_PARAMS;
    }
    uint64_t n = UINT64_C(1) << (p.b + 1);
    for (unsigned i = 0; i < HASHJOIN_LEAF_COUNT; ++i) {
        indices[i] = load32_le(proof + 4 * i);
        if (indices[i] >= n) {
            return HASHJOIN_ERR_INDEX_RANGE;
        }
    }
    for (unsigned half = 1; half < HASHJOIN_LEAF_COUNT; half *= 2) {
        for (unsigned off = 0; off < HASHJOIN_LEAF_COUNT; off += 2 * half) {
            if (indices[off] >= indices[off + half]) {
                return HASHJOIN_ERR_ORDER;
            }
        }
    }
    if (!hashjoin_indices_distinct(indices)) {
        return HASHJOIN_ERR_DUPLICATE;
    }
    return HASHJOIN_OK;
}

static hashjoin_status_t check_subtree(uint8_t b, const uint32_t key[8],
                                       const uint32_t indices[HASHJOIN_LEAF_COUNT],
                                       unsigned pos, unsigned level, unsigned start_pair,
                                       uint8_t label[HASHJOIN_LABEL_BYTES])
{
    if (level == 0) {
        hash_leaf(key, indices[pos], label);
        return HASHJOIN_OK;
    }

    uint8_t child[2][HASHJOIN_LABEL_BYTES];
    unsigned half = 1u << (level - 1);
    unsigned first = level == 1 ? 0u : (start_pair >> (level - 2)) & 1u;
    for (unsigned i = 0; i < 2; ++i) {
        unsigned next = first ^ i;
        hashjoin_status_t status = check_subtree(b, key, indices, pos + next * half,
                                                 level - 1, start_pair, child[next]);
        if (status != HASHJOIN_OK) {
            return status;
        }
    }
    if (!hashjoin_prefix_match(child[0], child[1], b)) {
        return HASHJOIN_ERR_PREFIX_1 + (level - 1);
    }
    hash_merge(key, child[0], child[1], label);
    return HASHJOIN_OK;
}

static hashjoin_status_t check_labels(hashjoin_params_t p, const uint32_t key[8],
                                      const uint32_t indices[HASHJOIN_LEAF_COUNT],
                                      const uint8_t target[HASHJOIN_LABEL_BYTES],
                                      unsigned start_pair, uint8_t *root)
{
    uint8_t label[HASHJOIN_LABEL_BYTES];
    hashjoin_status_t status = check_subtree(p.b, key, indices, 0, HASHJOIN_K,
                                             start_pair % (HASHJOIN_LEAF_COUNT / 2), label);
    if (status != HASHJOIN_OK) {
        return status;
    }
    if (!hashjoin_root_meets_target(label, target)) {
        return HASHJOIN_ERR_ROOT_TARGET;
    }
    if (root != NULL) {
        memcpy(root, label, HASHJOIN_LABEL_BYTES);
    }
    return HASHJOIN_OK;
}

hashjoin_status_t hashjoin_verify(hashjoin_params_t p, const void *header,
                                  size_t header_len, uint64_t nonce,
                                  const uint8_t proof[HASHJOIN_PROOF_BYTES],
                                  const uint8_t target[HASHJOIN_LABEL_BYTES],
                                  unsigned start_pair, uint8_t *root, uint8_t *pow_id)
{
    uint32_t indices[HASHJOIN_LEAF_COUNT], words[8];
    uint8_t key[HASHJOIN_KEY_BYTES], root_buf[HASHJOIN_LABEL_BYTES];
    hashjoin_status_t status = check_structure(p, proof, indices);
    if (status != HASHJOIN_OK) {
        return status;
    }
    hashjoin_derive_key(p, header, header_len, nonce, key);
    hashjoin_key_words(key, words);
    status = check_labels(p, words, indices, target, start_pair,
                          root != NULL ? root_buf : NULL);
    if (status == HASHJOIN_OK) {
        if (pow_id != NULL) {
            hashjoin_pow_id(key, proof, pow_id);
        }
        if (root != NULL) {
            memcpy(root, root_buf, sizeof(root_buf));
        }
    }
    return status;
}

hashjoin_status_t hashjoin_verify_keyed(hashjoin_params_t p,
                                        const uint8_t key[HASHJOIN_KEY_BYTES],
                                        const uint8_t proof[HASHJOIN_PROOF_BYTES],
                                        const uint8_t target[HASHJOIN_LABEL_BYTES],
                                        unsigned start_pair)
{
    uint32_t indices[HASHJOIN_LEAF_COUNT];
    hashjoin_status_t status = check_structure(p, proof, indices);
    if (status != HASHJOIN_OK) {
        return status;
    }
    uint32_t words[8];
    hashjoin_key_words(key, words);
    return check_labels(p, words, indices, target, start_pair, NULL);
}
