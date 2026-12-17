#ifndef HASHJOIN_H
#define HASHJOIN_H

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define HASHJOIN_API __attribute__((visibility("default")))
#else
#define HASHJOIN_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum {
    HASHJOIN_K = 5,
    HASHJOIN_LEAF_COUNT = 1 << HASHJOIN_K,
    HASHJOIN_PROOF_BYTES = 4 * HASHJOIN_LEAF_COUNT,
    HASHJOIN_LABEL_BYTES = 16,
    HASHJOIN_KEY_BYTES = 32,
    HASHJOIN_ID_BYTES = 32
};

typedef struct {
    uint8_t k;
    uint8_t b;
} hashjoin_params_t;

typedef enum {
    HASHJOIN_OK,
    HASHJOIN_ERR_PARAMS,
    HASHJOIN_ERR_INDEX_RANGE,
    HASHJOIN_ERR_ORDER,
    HASHJOIN_ERR_DUPLICATE,
    HASHJOIN_ERR_PREFIX_1,
    HASHJOIN_ERR_PREFIX_2,
    HASHJOIN_ERR_PREFIX_3,
    HASHJOIN_ERR_PREFIX_4,
    HASHJOIN_ERR_PREFIX_5,
    HASHJOIN_ERR_ROOT_TARGET
} hashjoin_status_t;

HASHJOIN_API int hashjoin_params_valid(hashjoin_params_t params);
HASHJOIN_API void hashjoin_derive_key(hashjoin_params_t params, const void *header,
                                    size_t header_len, uint64_t nonce,
                                    uint8_t key[HASHJOIN_KEY_BYTES]);
HASHJOIN_API void hashjoin_leaf(const uint8_t key[HASHJOIN_KEY_BYTES], uint32_t index,
                              uint8_t out[HASHJOIN_LABEL_BYTES]);
HASHJOIN_API void hashjoin_merge(const uint8_t key[HASHJOIN_KEY_BYTES],
                               const uint8_t a[HASHJOIN_LABEL_BYTES],
                               const uint8_t b[HASHJOIN_LABEL_BYTES],
                               uint8_t out[HASHJOIN_LABEL_BYTES]);
/* Returns zero for b_bits outside 10..30 without reading either buffer. */
HASHJOIN_API int hashjoin_prefix_match(const uint8_t a[HASHJOIN_LABEL_BYTES],
                                     const uint8_t b[HASHJOIN_LABEL_BYTES], uint8_t b_bits);
HASHJOIN_API int hashjoin_root_meets_target(const uint8_t root[HASHJOIN_LABEL_BYTES],
                                          const uint8_t target[HASHJOIN_LABEL_BYTES]);
/* Hashes the already canonical proof bytes without validating structure. */
HASHJOIN_API void hashjoin_pow_id(const uint8_t key[HASHJOIN_KEY_BYTES],
                                const uint8_t proof[HASHJOIN_PROOF_BYTES],
                                uint8_t out[HASHJOIN_ID_BYTES]);

/* The caller supplies exactly HASHJOIN_PROOF_BYTES of proof data.
   Subtree checking proceeds depth-first from leaf pair start_pair % 16.
   The first failing prefix constraint in that traversal determines the
   HASHJOIN_ERR_PREFIX_* result. Proof validity is independent of start_pair.
   On success, non-NULL root and pow_id receive HASHJOIN_LABEL_BYTES and
   HASHJOIN_ID_BYTES respectively. Either may alias proof. When both are
   non-NULL, their buffers must be disjoint. */
HASHJOIN_API hashjoin_status_t hashjoin_verify(hashjoin_params_t params, const void *header,
                                              size_t header_len, uint64_t nonce,
                                              const uint8_t proof[HASHJOIN_PROOF_BYTES],
                                              const uint8_t target[HASHJOIN_LABEL_BYTES],
                                              unsigned start_pair, uint8_t *root, uint8_t *pow_id);
/* Same proof size and start_pair contract as hashjoin_verify. */
HASHJOIN_API hashjoin_status_t hashjoin_verify_keyed(hashjoin_params_t params,
                                                    const uint8_t key[HASHJOIN_KEY_BYTES],
                                                    const uint8_t proof[HASHJOIN_PROOF_BYTES],
                                                    const uint8_t target[HASHJOIN_LABEL_BYTES],
                                                    unsigned start_pair);

#ifdef __cplusplus
}
#endif

#endif
