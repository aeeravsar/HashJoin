#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "blake3_ref.h"
#include "hashjoin_internal.h"
#include "solver_cpu.h"

static const uint8_t header[] = "HASHJOIN-test";
#define HEADER_LEN (sizeof(header) - 1)

static void assert_hex(const uint8_t *data, size_t len, const char *expected)
{
    static const char hex[] = "0123456789abcdef";
    assert(strlen(expected) == 2 * len);
    for (size_t i = 0; i < len; ++i) {
        assert(hex[data[i] >> 4] == expected[2 * i]);
        assert(hex[data[i] & 15u] == expected[2 * i + 1]);
    }
}

/* BLAKE3-team/BLAKE3 test_vectors/test_vectors.json */
static void test_blake3(void)
{
    static const struct {
        size_t len;
        const char *hash;
    } vectors[] = {
        {0, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"},
        {3, "e1be4d7a8ab5560aa4199eea339849ba8e293d55ca0a81006726d184519e647f"},
        {64, "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"},
        {65, "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee"},
        {1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"},
        {1025, "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"},
        {2048, "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"},
        {2049, "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030"},
        {4097, "9b4052b38f1c5fc8b1f9ff7ac7b27cd242487b3d890d15c96a1c25b8aa0fb995"}
    }, keyed_vectors[] = {
        {3, "39e67b76b5a007d4921969779fe666da"},
        {5, "73ac69eecf286894d8102018a6fc729f"},
        {63, "bb1eb5d4afa793c1ebdd9fb08def6c36"},
        {64, "ba8ced36f327700d213f120b1a207a3b"}
    };
    static const uint8_t key[] = "whats the Elvish word for friend";
    static const size_t steps[] = {1, 63, 1024, 7, 257};
    uint8_t input[4097], digest[32];
    uint32_t words[8];

    for (size_t i = 0; i < sizeof(input); ++i) {
        input[i] = (uint8_t)(i % 251);
    }
    for (size_t i = 0; i < sizeof(vectors) / sizeof(vectors[0]); ++i) {
        hashjoin_blake3_hasher_t h;
        hashjoin_blake3_hasher_init(&h);
        hashjoin_blake3_hasher_update(&h, NULL, 0);
        size_t off = 0;
        for (size_t j = 0; off < vectors[i].len; ++j) {
            size_t step = steps[j % (sizeof(steps) / sizeof(steps[0]))];
            if (step > vectors[i].len - off) {
                step = vectors[i].len - off;
            }
            hashjoin_blake3_hasher_update(&h, input + off, step);
            off += step;
        }
        hashjoin_blake3_hasher_finalize(&h, digest);
        assert_hex(digest, sizeof(digest), vectors[i].hash);
    }

    hashjoin_key_words(key, words);
    for (size_t i = 0; i < sizeof(keyed_vectors) / sizeof(keyed_vectors[0]); ++i) {
        uint8_t label[HASHJOIN_LABEL_BYTES];
        hashjoin_blake3_keyed_short(words, input, keyed_vectors[i].len, label);
        assert_hex(label, sizeof(label), keyed_vectors[i].hash);
    }
}

static hashjoin_status_t verify(hashjoin_params_t p, uint64_t nonce, const uint8_t *proof,
                             const uint8_t *target, unsigned start)
{
    return hashjoin_verify(p, header, HEADER_LEN, nonce, proof, target, start, NULL, NULL);
}

static void swap_siblings(uint8_t *proof, unsigned off, unsigned half)
{
    uint8_t tmp[HASHJOIN_PROOF_BYTES / 2];
    uint8_t *left = proof + 4 * off;
    uint8_t *right = left + 4 * half;
    memcpy(tmp, left, 4 * half);
    memcpy(left, right, 4 * half);
    memcpy(right, tmp, 4 * half);
}

static void proof_labels(hashjoin_params_t p, const uint8_t key[HASHJOIN_KEY_BYTES],
                         const uint8_t *proof,
                         uint8_t labels[6][HASHJOIN_LEAF_COUNT][HASHJOIN_LABEL_BYTES])
{
    for (unsigned i = 0; i < HASHJOIN_LEAF_COUNT; ++i) {
        hashjoin_leaf(key, load32_le(proof + 4 * i), labels[0][i]);
    }
    for (unsigned r = 1; r <= 5; ++r) {
        for (unsigned i = 0; i < ((unsigned)HASHJOIN_LEAF_COUNT >> r); ++i) {
            const uint8_t *a = labels[r - 1][2 * i];
            const uint8_t *b = labels[r - 1][2 * i + 1];
            assert(hashjoin_prefix_match(a, b, p.b));
            hashjoin_merge(key, a, b, labels[r][i]);
        }
    }
}

static void test_prefix_failures(hashjoin_params_t p, uint64_t nonce,
                                 const uint8_t *target, const uint8_t *valid)
{
    static const hashjoin_status_t errors[] = {
        HASHJOIN_ERR_PREFIX_2, HASHJOIN_ERR_PREFIX_3, HASHJOIN_ERR_PREFIX_4,
        HASHJOIN_ERR_PREFIX_5
    };
    hashjoin_solutions_t sol;
    assert(hashjoin_solve_cpu(p, header, HEADER_LEN, nonce, target, &sol));
    for (unsigned half = 2, k = 0; half <= 16; half *= 2, ++k) {
        int found = 0;
        for (size_t i = 0; i < sol.count && !found; ++i) {
            for (unsigned off = 0; off < HASHJOIN_LEAF_COUNT && !found; off += half) {
                uint8_t proof[HASHJOIN_PROOF_BYTES];
                memcpy(proof, valid, sizeof(proof));
                memcpy(proof + 4 * off, sol.proofs[i].bytes + 4 * off, 4 * half);
                for (unsigned h = half; h < HASHJOIN_LEAF_COUNT; h *= 2) {
                    for (unsigned j = 0; j < HASHJOIN_LEAF_COUNT; j += 2 * h) {
                        if (load32_le(proof + 4 * j) > load32_le(proof + 4 * (j + h))) {
                            swap_siblings(proof, j, h);
                        }
                    }
                }
                found = verify(p, nonce, proof, target, 0) == errors[k];
            }
        }
        assert(found);
    }
    free(sol.proofs);
}

static void test_subtree_prefix_order(void)
{
    static const uint32_t indices[HASHJOIN_LEAF_COUNT] = {
        245, 7099, 4312, 7275,
        2055, 4813, 5261, 7568,
        886, 1354, 925, 2709,
        3783, 5211, 4417, 6095,
        287, 2075, 1273, 5883,  /* L2 failure in pairs 8 and 9 */
        4087, 4088, 4724, 8011, /* L1 failure in pair 10 */
        634, 6589, 889, 7123,
        2523, 2636, 4736, 8041
    };
    const hashjoin_params_t p = {HASHJOIN_K, 12};
    const uint64_t nonce = 1;
    const uint8_t target[HASHJOIN_LABEL_BYTES] = {[1] = 0x10};
    uint8_t key[HASHJOIN_KEY_BYTES], proof[HASHJOIN_PROOF_BYTES];

    hashjoin_derive_key(p, header, HEADER_LEN, nonce, key);
    for (unsigned i = 0; i < HASHJOIN_LEAF_COUNT; ++i) {
        store32_le(proof + 4 * i, indices[i]);
    }
    /* Bit 1 of the starting pair selects which failing quartet is visited first. */
    for (unsigned start = 0; start < 32; ++start) {
        hashjoin_status_t expected = (start & 2u) ? HASHJOIN_ERR_PREFIX_1 : HASHJOIN_ERR_PREFIX_2;
        assert(verify(p, nonce, proof, target, start) == expected);
        assert(hashjoin_verify_keyed(p, key, proof, target, start) == expected);
    }
}

static void test_small_graph_and_adversarial(void)
{
    const hashjoin_params_t p = {HASHJOIN_K, 12};
    const uint64_t nonce = 1;
    uint8_t target[HASHJOIN_LABEL_BYTES] = {[1] = 0x10};
    uint8_t key[HASHJOIN_KEY_BYTES], id[HASHJOIN_ID_BYTES], swapped_id[HASHJOIN_ID_BYTES];
    uint8_t proof[HASHJOIN_PROOF_BYTES];
    uint8_t root[HASHJOIN_LABEL_BYTES], separate_id[HASHJOIN_ID_BYTES], alias_id[HASHJOIN_ID_BYTES];
    uint8_t labels[6][HASHJOIN_LEAF_COUNT][HASHJOIN_LABEL_BYTES];
    hashjoin_solutions_t sol;

    assert(hashjoin_solve_cpu(p, header, HEADER_LEN, nonce, target, &sol));
    assert(sol.count != 0);
    for (size_t i = 0; i < sol.count; ++i) {
        assert(verify(p, nonce, sol.proofs[i].bytes, target, (unsigned)(i % 16)) == HASHJOIN_OK);
    }

    const uint8_t *valid = sol.proofs[0].bytes;
    for (size_t i = 1; i < sol.count; ++i) {
        if (memcmp(sol.proofs[i].bytes, valid, HASHJOIN_PROOF_BYTES) < 0) {
            valid = sol.proofs[i].bytes;
        }
    }
    hashjoin_derive_key(p, header, HEADER_LEN, nonce, key);
    proof_labels(p, key, valid, labels);
    hashjoin_pow_id(key, valid, id);
    assert_hex(key, sizeof(key), "fb32ff15ea36fd309d2e9d04d37c9ace6e646068148be515b78545a4727484d0");
    assert_hex(id, sizeof(id), "c57df98c060f26eb63319d2c2328cdead98e507f0deb88e6770a35db3fd4d29f");

    const uint8_t child[HASHJOIN_LABEL_BYTES] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    };
    hashjoin_merge(key, child, child, root);
    assert_hex(root, sizeof(root), "446a9eb86113c5a3028fcb361e1e8fc8");

    assert(hashjoin_verify(p, header, HEADER_LEN, nonce, valid, target, 0,
                                root, separate_id) == HASHJOIN_OK);
    assert(memcmp(root, labels[5][0], sizeof(root)) == 0);
    memcpy(proof, valid, sizeof(proof));
    assert(hashjoin_verify(p, header, HEADER_LEN, nonce, proof, target, 0,
                                proof, alias_id) == HASHJOIN_OK);
    assert(memcmp(proof, root, sizeof(root)) == 0);
    assert(memcmp(alias_id, separate_id, sizeof(separate_id)) == 0);
    uint8_t alias_root[HASHJOIN_LABEL_BYTES];
    memcpy(proof, valid, sizeof(proof));
    assert(hashjoin_verify(p, header, HEADER_LEN, nonce, proof, target, 0,
                           alias_root, proof) == HASHJOIN_OK);
    assert(memcmp(alias_root, root, sizeof(root)) == 0);
    assert(memcmp(proof, separate_id, sizeof(separate_id)) == 0);

    uint32_t n = (uint32_t)(UINT64_C(1) << (p.b + 1));
    memcpy(proof, valid, sizeof(proof));
    store32_le(proof, n);
    assert(verify(p, nonce, proof, target, 0) == HASHJOIN_ERR_INDEX_RANGE);
    for (unsigned half = 1; half < HASHJOIN_LEAF_COUNT; half *= 2) {
        memcpy(proof, valid, sizeof(proof));
        swap_siblings(proof, 0, half);
        assert(verify(p, nonce, proof, target, 0) == HASHJOIN_ERR_ORDER);
    }
    hashjoin_pow_id(key, proof, swapped_id);
    assert(memcmp(id, swapped_id, sizeof(id)) != 0);

    for (unsigned i = 0; i < HASHJOIN_LEAF_COUNT; ++i) {
        store32_le(proof + 4 * i, i);
    }
    store32_le(proof + 4 * 29, 31);
    assert(verify(p, nonce, proof, target, 0) == HASHJOIN_ERR_DUPLICATE);

    unsigned pair = 7;
    int found = 0;
    memcpy(proof, valid, sizeof(proof));
    for (uint32_t i = n - 1; i > load32_le(valid + 8 * pair); --i) {
        if (i == load32_le(valid + 8 * pair + 4)) {
            continue;
        }
        store32_le(proof + 8 * pair + 4, i);
        if (verify(p, nonce, proof, target, pair) == HASHJOIN_ERR_PREFIX_1) {
            found = 1;
            break;
        }
    }
    assert(found);

    const uint8_t *equal_target = labels[5][0];
    for (unsigned start = 0; start < 16; ++start) {
        assert(verify(p, nonce, valid, target, start) == HASHJOIN_OK);
        assert(verify(p, nonce, valid, equal_target, start) == HASHJOIN_ERR_ROOT_TARGET);
        assert(verify(p, nonce, proof, target, start) == HASHJOIN_ERR_PREFIX_1);
        assert(hashjoin_verify_keyed(p, key, valid, target, start + 32) == HASHJOIN_OK);
    }
    assert(verify(p, nonce, valid, target, UINT_MAX) == HASHJOIN_OK);
    memset(target, 0, sizeof(target));
    assert(verify(p, nonce, valid, target, 0) == HASHJOIN_ERR_ROOT_TARGET);
    memset(target, 0xff, sizeof(target));
    assert(verify(p, nonce, valid, target, 0) == HASHJOIN_OK);
    assert(!hashjoin_root_meets_target(target, target));
    test_prefix_failures(p, nonce, target, valid);
    free(sol.proofs);
}

static void test_structure_and_bits(void)
{
    const hashjoin_params_t p = {HASHJOIN_K, 30};
    uint8_t proof[HASHJOIN_PROOF_BYTES];
    const uint8_t target[HASHJOIN_LABEL_BYTES] = {[3] = 0x04};
    uint32_t n = (uint32_t)(UINT64_C(1) << (p.b + 1));
    for (unsigned i = 0; i < HASHJOIN_LEAF_COUNT; ++i) {
        store32_le(proof + 4 * i, n - HASHJOIN_LEAF_COUNT + i);
    }
    assert(verify(p, 0, proof, target, 0) == HASHJOIN_ERR_PREFIX_1);
    store32_le(proof + HASHJOIN_PROOF_BYTES - 4, n);
    assert(verify(p, 0, proof, target, 0) == HASHJOIN_ERR_INDEX_RANGE);
    assert(verify((hashjoin_params_t){4, 30}, 0, proof, target, 0) == HASHJOIN_ERR_PARAMS);
    assert(verify((hashjoin_params_t){HASHJOIN_K, 9}, 0, proof, target, 0) == HASHJOIN_ERR_PARAMS);
    assert(verify((hashjoin_params_t){HASHJOIN_K, 31}, 0, proof, target, 0) == HASHJOIN_ERR_PARAMS);

    uint8_t a[HASHJOIN_LABEL_BYTES] = {0};
    uint8_t b[HASHJOIN_LABEL_BYTES] = {0};
    assert(!hashjoin_prefix_match(NULL, NULL, 9));
    assert(!hashjoin_prefix_match(NULL, NULL, 31));
    for (unsigned bits = 10; bits <= 30; ++bits) {
        unsigned bit = bits - 1;
        b[bit / 8] = (uint8_t)(0x80u >> (bit % 8));
        assert(!hashjoin_prefix_match(a, b, (uint8_t)bits));
        b[bit / 8] = 0;
        b[bits / 8] = (uint8_t)(0x80u >> (bits % 8));
        assert(hashjoin_prefix_match(a, b, (uint8_t)bits));
        b[bits / 8] = 0;
    }

    uint8_t long_header[2113], key[HASHJOIN_KEY_BYTES], empty_key[HASHJOIN_KEY_BYTES];
    for (size_t i = 0; i < sizeof(long_header); ++i) {
        long_header[i] = (uint8_t)(i % 251);
    }
    hashjoin_derive_key(p, long_header, sizeof(long_header), UINT64_C(0x8877665544332211), key);
    assert_hex(key, sizeof(key), "5e12b07a44368a63f7239860b595a5ed0de7c912ec1aa8e15447ad1e3be701ab");
    hashjoin_derive_key(p, NULL, 0, 0, empty_key);
    hashjoin_derive_key(p, long_header, 0, 0, key);
    assert(memcmp(empty_key, key, sizeof(key)) == 0);
}

/* Golden vector from SPEC.md Appendix A. */
static void test_production_golden(void)
{
    static const uint8_t golden_header[] = "HASHJOIN";
    static const uint8_t golden_target[HASHJOIN_LABEL_BYTES] = {[3] = 0x10};
    static const uint8_t golden_root[HASHJOIN_LABEL_BYTES] = {
        0x00, 0x00, 0x00, 0x0e, 0x34, 0x12, 0x57, 0x22,
        0x52, 0xe9, 0xf2, 0x05, 0xa4, 0x72, 0xac, 0x22
    };
    static const uint8_t golden_id[HASHJOIN_ID_BYTES] = {
        0xd8, 0x0d, 0xd2, 0xc5, 0x0b, 0x98, 0x0e, 0x0d,
        0x59, 0x91, 0x03, 0x5c, 0x7a, 0xe6, 0x93, 0x99,
        0x48, 0x78, 0x8a, 0xce, 0x06, 0xdf, 0xb9, 0xad,
        0xce, 0xee, 0xe5, 0xc5, 0x37, 0x4a, 0x15, 0xf6
    };
    static const uint8_t golden_proof[HASHJOIN_PROOF_BYTES] = {
        0x4b, 0xb4, 0xf6, 0x00, 0x07, 0xae, 0xba, 0x15,
        0x86, 0x90, 0x21, 0x0b, 0xe1, 0x0f, 0x98, 0x15,
        0x39, 0x7c, 0xf5, 0x0a, 0x00, 0xdf, 0x07, 0x16,
        0x12, 0xd8, 0x4b, 0x0c, 0x8b, 0xd2, 0xda, 0x14,
        0xfb, 0x39, 0xd2, 0x01, 0xff, 0xa5, 0xec, 0x1a,
        0x48, 0xb3, 0xef, 0x02, 0x56, 0xba, 0x23, 0x03,
        0x37, 0x50, 0x5e, 0x09, 0x53, 0x60, 0x0d, 0x17,
        0x21, 0x7c, 0x1c, 0x1c, 0xd9, 0x08, 0x9f, 0x1f,
        0x44, 0x00, 0xc1, 0x01, 0xcf, 0xd8, 0x88, 0x0c,
        0x2b, 0xbb, 0x4a, 0x04, 0x37, 0xac, 0xb4, 0x0c,
        0x86, 0xc6, 0x6f, 0x09, 0x31, 0x4c, 0x36, 0x12,
        0x1d, 0x37, 0x56, 0x17, 0xbe, 0x47, 0x0d, 0x18,
        0x37, 0xbf, 0x98, 0x03, 0x56, 0x4d, 0xe5, 0x17,
        0x7e, 0x2b, 0xb5, 0x15, 0x27, 0xda, 0x9e, 0x16,
        0x8f, 0x82, 0x82, 0x06, 0xc3, 0xe6, 0x09, 0x0d,
        0x1f, 0x8a, 0x17, 0x1c, 0x7a, 0xee, 0x03, 0x1f
    };
    const hashjoin_params_t p = {HASHJOIN_K, 28};
    uint8_t root[HASHJOIN_LABEL_BYTES], id[HASHJOIN_ID_BYTES], proof[HASHJOIN_PROOF_BYTES];
    uint8_t target[HASHJOIN_LABEL_BYTES], hdr[8];

    assert(hashjoin_verify(p, golden_header, 8, 2, golden_proof,
                                golden_target, 0, root, id) == HASHJOIN_OK);
    assert(memcmp(root, golden_root, sizeof(root)) == 0);
    assert(memcmp(id, golden_id, sizeof(id)) == 0);

    memcpy(target, golden_root, sizeof(target));
    assert(hashjoin_verify(p, golden_header, 8, 2, golden_proof, target, 0, NULL, NULL) ==
           HASHJOIN_ERR_ROOT_TARGET);
    ++target[HASHJOIN_LABEL_BYTES - 1];
    assert(hashjoin_verify(p, golden_header, 8, 2, golden_proof, target, 0, NULL, NULL) == HASHJOIN_OK);

    for (unsigned half = 1; half < HASHJOIN_LEAF_COUNT; half *= 2) {
        memcpy(proof, golden_proof, sizeof(proof));
        swap_siblings(proof, 0, half);
        assert(hashjoin_verify(p, golden_header, 8, 2, proof, golden_target, 0, NULL, NULL) ==
               HASHJOIN_ERR_ORDER);
    }

    memcpy(hdr, golden_header, sizeof(hdr));
    hdr[0] ^= 1;
    assert(hashjoin_verify(p, hdr, 8, 2, golden_proof, golden_target, 0, NULL, NULL) ==
           HASHJOIN_ERR_PREFIX_1);
    assert(hashjoin_verify(p, golden_header, 8, 3, golden_proof, golden_target, 0, NULL, NULL) ==
           HASHJOIN_ERR_PREFIX_1);

    uint8_t sentinel[HASHJOIN_ID_BYTES];
    memset(sentinel, 0xa5, sizeof(sentinel));
    for (unsigned bit = 0; bit < 8 * sizeof(golden_proof); ++bit) {
        memcpy(proof, golden_proof, sizeof(proof));
        proof[bit / 8] ^= (uint8_t)(1u << (bit % 8));
        memset(root, 0xa5, sizeof(root));
        memset(id, 0xa5, sizeof(id));
        hashjoin_status_t status = hashjoin_verify(
            p, golden_header, 8, 2, proof, golden_target, bit % 16, root, id);
        assert(status != HASHJOIN_OK && status <= HASHJOIN_ERR_ROOT_TARGET);
        assert(memcmp(root, sentinel, sizeof(root)) == 0);
        assert(memcmp(id, sentinel, sizeof(id)) == 0);
    }
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        if (fputs("usage: test-hashjoin\n", stdout) == EOF || fflush(stdout) == EOF) {
            fputs("test-hashjoin: could not write help\n", stderr);
            return 1;
        }
        return 0;
    }
    if (argc != 1) {
        fputs("test-hashjoin: invalid arguments. See --help.\n", stderr);
        return 2;
    }
    test_blake3();
    test_structure_and_bits();
    test_subtree_prefix_order();
    test_small_graph_and_adversarial();
    test_production_golden();
    fputs("test-hashjoin: all tests passed\n", stderr);
    return 0;
}
