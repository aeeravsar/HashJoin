#include "solver_cpu.h"

#include <stdlib.h>
#include <string.h>

#include "bytes.h"
#include "hashjoin_internal.h"

#define MAX_ROOT_CANDIDATES (UINT32_C(1) << 20)

typedef struct {
    uint8_t label[HASHJOIN_LABEL_BYTES];
    uint32_t leaves[HASHJOIN_LEAF_COUNT / 2];
    size_t next;
} node_t;

static void *grow_array(void *items, size_t *capacity, size_t size)
{
    if (*capacity > SIZE_MAX / size / 2) {
        return NULL;
    }
    size_t cap = *capacity ? 2 * *capacity : 1;
    void *grown = realloc(items, cap * size);
    if (grown != NULL) {
        *capacity = cap;
    }
    return grown;
}

static int collect_root(const uint8_t key[HASHJOIN_KEY_BYTES], const node_t *left, const node_t *right,
                        const uint8_t *target, size_t *capacity, hashjoin_solutions_t *out)
{
    uint8_t root[HASHJOIN_LABEL_BYTES];
    hashjoin_merge(key, left->label, right->label, root);
    if (!hashjoin_root_meets_target(root, target)) {
        return 1;
    }
    if (out->count + out->duplicate_leaves == MAX_ROOT_CANDIDATES) {
        return 0;
    }
    uint32_t leaves[HASHJOIN_LEAF_COUNT];
    memcpy(leaves, left->leaves, sizeof(left->leaves));
    memcpy(leaves + HASHJOIN_LEAF_COUNT / 2, right->leaves, sizeof(right->leaves));
    if (!hashjoin_indices_distinct(leaves)) {
        ++out->duplicate_leaves;
        return 1;
    }
    if (out->count == *capacity) {
        hashjoin_proof_t *grown = grow_array(out->proofs, capacity, sizeof(*grown));
        if (grown == NULL) {
            return 0;
        }
        out->proofs = grown;
    }
    uint8_t *proof = out->proofs[out->count++].bytes;
    for (unsigned i = 0; i < HASHJOIN_LEAF_COUNT; ++i) {
        store32_le(proof + 4 * i, leaves[i]);
    }
    return 1;
}

int hashjoin_solve_cpu(hashjoin_params_t p, const void *header, size_t header_len,
                    uint64_t nonce, const uint8_t *target,
                    hashjoin_solutions_t *out)
{
    *out = (hashjoin_solutions_t){0};
    if (!hashjoin_params_valid(p) || p.b > 20) {
        return 0;
    }
    uint64_t leaf_count = UINT64_C(1) << (p.b + 1);
    if (leaf_count > SIZE_MAX / sizeof(node_t)) {
        return 0;
    }

    size_t count = (size_t)leaf_count, buckets = count / 2, proof_capacity = 0;
    size_t *head = malloc(buckets * sizeof(*head));
    node_t *nodes = malloc(count * sizeof(*nodes)), *next = NULL;
    int ok = 0;
    if (head == NULL || nodes == NULL) {
        goto done;
    }

    uint8_t key[HASHJOIN_KEY_BYTES];
    hashjoin_derive_key(p, header, header_len, nonce, key);
    for (size_t i = 0; i < count; ++i) {
        nodes[i].leaves[0] = (uint32_t)i;
        hashjoin_leaf(key, (uint32_t)i, nodes[i].label);
    }

    for (uint8_t level = 1; level <= HASHJOIN_K && count >= 2; ++level) {
        size_t used = 0, capacity = 0;
        size_t half = (size_t)1 << (level - 1);
        for (size_t i = 0; i < buckets; ++i) {
            head[i] = SIZE_MAX;
        }
        for (size_t i = 0; i < count; ++i) {
            const uint8_t *label = nodes[i].label;
            uint32_t prefix = ((uint32_t)label[0] << 16) | ((uint32_t)label[1] << 8) | label[2];
            size_t bucket = prefix >> (24 - p.b);
            nodes[i].next = head[bucket];
            head[bucket] = i;
        }
        for (size_t bucket = 0; bucket < buckets; ++bucket) {
            for (size_t i = head[bucket]; i != SIZE_MAX; i = nodes[i].next) {
                for (size_t j = nodes[i].next; j != SIZE_MAX; j = nodes[j].next) {
                    /* Each subtree begins with its smallest leaf. */
                    int ordered = nodes[i].leaves[0] <= nodes[j].leaves[0];
                    const node_t *left = &nodes[ordered ? i : j];
                    const node_t *right = &nodes[ordered ? j : i];
                    if (level == HASHJOIN_K) {
                        if (!collect_root(key, left, right, target, &proof_capacity, out)) {
                            goto done;
                        }
                        continue;
                    }
                    if (used == capacity) {
                        node_t *grown = grow_array(next, &capacity, sizeof(*grown));
                        if (grown == NULL) {
                            goto done;
                        }
                        next = grown;
                    }
                    node_t *parent = &next[used++];
                    hashjoin_merge(key, left->label, right->label, parent->label);
                    memcpy(parent->leaves, left->leaves, half * sizeof(*parent->leaves));
                    memcpy(parent->leaves + half, right->leaves, half * sizeof(*parent->leaves));
                }
            }
        }
        free(nodes);
        nodes = next;
        next = NULL;
        count = used;
    }
    ok = 1;
done:
    free(head);
    free(nodes);
    free(next);
    if (!ok) {
        free(out->proofs);
        *out = (hashjoin_solutions_t){0};
    }
    return ok;
}
