#include "vulkan_solver.h"

#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli.h"
#include "solver_cpu.h"

static int proof_compare(const void *a, const void *b)
{
    const hashjoin_proof_t *x = a, *y = b;
    return memcmp(x->bytes, y->bytes, sizeof(x->bytes));
}

static int check_proof_set(const Options *options, uint64_t nonce, hashjoin_proof_t *actual,
                           size_t count, unsigned duplicates)
{
    hashjoin_solutions_t expected;
    if (!hashjoin_solve_cpu(options->params, options->header, options->header_len, nonce,
                         options->target, &expected)) {
        fputs("test-vulkan: CPU reference solve failed\n", stderr);
        return 0;
    }
    int match = count == expected.count && duplicates == expected.duplicate_leaves;
    if (match && count) {
        qsort(actual, count, sizeof(*actual), proof_compare);
        qsort(expected.proofs, count, sizeof(*expected.proofs), proof_compare);
        for (size_t i = 0; i < count && match; ++i)
            match = proof_compare(actual + i, expected.proofs + i) == 0;
    }
    free(expected.proofs);
    if (!match)
        fprintf(stderr, "test-vulkan: CPU/GPU proof-set mismatch at b=%u nonce=%" PRIu64 "\n",
                (unsigned)options->params.b, nonce);
    return match;
}

static int test_nonce(const Graph *graph, const Options *options, uint64_t nonce, int force_retry,
                      Search *search, hashjoin_proof_t actual[MAX_ROOTS], unsigned *count)
{
    Push pc = vulkan_graph_push(graph, options, nonce);
    if (!vulkan_search_graph(graph, pc, search, 0) || !vulkan_graph_complete(&search->state, nonce))
        return 0;
    if (search->state.records[0] != graph->layout.leaves) {
        fputs("test-vulkan: self-test incorrect leaf count\n", stderr);
        return 0;
    }
    if (force_retry && search->state.retried_waves == 0) {
        fputs("test-vulkan: self-test expected a reservation retry\n", stderr);
        return 0;
    }
    const uint64_t total_roots = vulkan_root_count(&search->state);
    if (total_roots > MAX_ROOTS) {
        fprintf(stderr, "test-vulkan: self-test root buffer overflow (%" PRIu64 " > %u)\n",
                total_roots, (unsigned)MAX_ROOTS);
        return 0;
    }
    unsigned duplicates = 0;
    *count = 0;
    const unsigned roots = (unsigned)total_roots;
    for (unsigned i = 0; i < roots; ++i) {
        const enum Recovery status = vulkan_recover_proof(graph, pc, nonce, &search->state.roots[i], actual[*count].bytes);
        if (status == DUPLICATE_LEAF) {
            ++duplicates;
        } else {
            if (status != VALID_TREE || !vulkan_verify_proof(options, nonce, actual[*count].bytes))
                return 0;
            ++*count;
        }
    }
    if ((uint64_t)*count + duplicates != total_roots) {
        fputs("test-vulkan: self-test root count mismatch\n", stderr);
        return 0;
    }
    return check_proof_set(options, nonce, actual, *count, duplicates);
}

static int test_graph(const Graph *graph, const Options *options, unsigned nonces)
{
    unsigned proofs = 0;
    for (unsigned nonce = 0; nonce < nonces; ++nonce) {
        Search search = {0};
        hashjoin_proof_t actual[MAX_ROOTS];
        unsigned count;
        if (!test_nonce(graph, options, nonce, 0, &search, actual, &count))
            return 0;
        proofs += count;
    }
    if (!proofs) {
        fputs("test-vulkan: self-test requires valid proofs\n", stderr);
        return 0;
    }
    fprintf(stderr, "test-vulkan: b=%u subgroup_refill=%s, "
                    "%u GPU-recovered proofs match the CPU proof sets across %u nonces\n",
            (unsigned)options->params.b,
            graph->subgroup_refill ? "on" : "off", proofs, nonces);
    return 1;
}

static int test_targets(const Graph *graph, Options options)
{
    const char *invalid[] = {"ff", "00000000000000000000000000000000",
                             "00100000000000000000000000000001"};
    for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
        if (setup_mining_target(options.target, options.params.b, 0, invalid[i])) {
            fprintf(stderr, "test-vulkan: self-test accepted invalid target %s\n", invalid[i]);
            return 0;
        }
    }
    if (!setup_mining_target(options.target, options.params.b, 0, NULL))
        return 0;

    const uint8_t one[HASHJOIN_LABEL_BYTES] = {[HASHJOIN_LABEL_BYTES - 1] = 1};
    uint8_t root[HASHJOIN_LABEL_BYTES];
    const size_t last = sizeof(root) - 1;
    hashjoin_proof_t witness;
    uint64_t nonce;
    int found = 0;
    for (nonce = 0; nonce < 4 && !found; ++nonce) {
        hashjoin_solutions_t expected;
        if (!hashjoin_solve_cpu(options.params, options.header, options.header_len, nonce,
                             options.target, &expected))
            return 0;
        for (size_t i = 0; i < expected.count && !found; ++i) {
            witness = expected.proofs[i];
            // Keep L_root +/- 1 within the final byte.
            found = hashjoin_verify(options.params, options.header, options.header_len,
                                    nonce, witness.bytes, options.target, 0, root, NULL) == HASHJOIN_OK &&
                    root[last] != 0 && root[last] != UINT8_MAX;
        }
        free(expected.proofs);
    }
    if (!found) {
        fputs("test-vulkan: self-test could not find a root for target boundary checks\n", stderr);
        return 0;
    }
    --nonce;

    Search search = {0};
    hashjoin_proof_t actual[MAX_ROOTS];
    unsigned count;
    const uint8_t expected_target[HASHJOIN_LABEL_BYTES] = {[1] = 0x0f, [2] = 0xff, [3] = 0xff};
    if (!setup_mining_target(options.target, options.params.b, 0, "000fffff000000000000000000000000") ||
        memcmp(options.target, expected_target, sizeof(expected_target)) != 0 ||
        !test_nonce(graph, &options, nonce, 0, &search, actual, &count) || !count) {
        fputs("test-vulkan: self-test hexadecimal target parity failed\n", stderr);
        return 0;
    }
    const Push pc = vulkan_graph_push(graph, &options, nonce);
    WinningPair duplicate = search.state.roots[0];
    Proof proof;
    memcpy(duplicate.right, duplicate.left, sizeof(Label));
    if (vulkan_recover_proof(graph, pc, nonce, &duplicate, proof) != DUPLICATE_LEAF) {
        fputs("test-vulkan: self-test duplicate replay failed\n", stderr);
        return 0;
    }

    const char *offsets[] = {" - 1", "", " + 1"};
    memcpy(options.target, root, sizeof(root));
    for (int offset = 1; offset >= -1; --offset) {
        options.target[last] = (uint8_t)(root[last] + offset);
        if (!test_nonce(graph, &options, nonce, 0, &search, actual, &count))
            return 0;
        int present = 0;
        for (unsigned i = 0; i < count; ++i)
            present |= proof_compare(&witness, actual + i) == 0;
        if (present != (offset == 1)) {
            fprintf(stderr, "test-vulkan: self-test boundary mismatch at T = L_root%s\n", offsets[offset + 1]);
            return 0;
        }
    }

    memcpy(options.target, one, sizeof(one));
    if (!test_nonce(graph, &options, nonce, 0, &search, actual, &count))
        return 0;
    fputs("test-vulkan: b=12 proof sets match the CPU at T = L_root + 1, L_root, L_root - 1, and 1. "
          "Replay rejected duplicate leaves.\n",
          stderr);
    return 1;
}

static int vulkan_selftest(Context *ctx)
{
    uint8_t header[] = "HASHJOIN";
    Options options = {.params = {HASHJOIN_K, 12}, .header = header, .header_len = sizeof(header) - 1};
    if (!setup_mining_target(options.target, options.params.b, 0, NULL))
        return 0;
    Graph graph = {0};
    int ok = vulkan_make_graph(&graph, ctx, &options);
    graph.layout.leaf_groups = 3; // Each lane has enough hashes to fill and drain the L0 pipeline.
    const int subgroup = graph.subgroup_refill;
    Search search = {0};
    hashjoin_proof_t actual[MAX_ROOTS];
    unsigned count;
    graph.subgroup_refill = 0;
    graph.layout.leaf_headroom = 1;
    graph.layout.merge_headroom = MAX_RECORDS;
    ok = ok && test_nonce(&graph, &options, 1, 1, &search, actual, &count);

    graph.layout.leaf_headroom = MAX_RECORDS;
    for (int use_subgroup = 0; ok && use_subgroup <= subgroup; ++use_subgroup) {
        graph.subgroup_refill = use_subgroup;
        graph.layout.merge_headroom = 1;
        ok = test_nonce(&graph, &options, 1, 1, &search, actual, &count);
        graph.layout.merge_headroom = MAX_RECORDS;
        ok = ok && test_graph(&graph, &options, 4);
    }
    // High-population b=12 graph (11,510 L4 records) exercises outer-bucket partitioning.
    ok = ok && test_nonce(&graph, &options, 921, 0, &search, actual, &count) && count == 5;
    ok = ok && test_targets(&graph, options);
    vulkan_destroy_graph(&graph);

    if (ok) {
        graph = (Graph){0};
        options.params.b = 18;
        ok = setup_mining_target(options.target, options.params.b, 0, NULL) &&
             vulkan_make_graph(&graph, ctx, &options);
        if (ok)
            ok = test_graph(&graph, &options, 2);
        vulkan_destroy_graph(&graph);
    }
    return ok;
}

int main(int argc, char **argv)
{
    static const char usage[] = "usage: test-vulkan [--device INDEX] [--no-subgroup]\n";
    uint32_t device = UINT32_MAX;
    int no_subgroup = 0;
    if (argc == 2 && strcmp(argv[1], "--help") == 0)
        return cli_print_help(usage, "test-vulkan");
    for (int i = 1; i < argc; ++i) {
        uint64_t value;
        if (strcmp(argv[i], "--no-subgroup") == 0 && !no_subgroup) {
            no_subgroup = 1;
        } else if (strcmp(argv[i], "--device") == 0 && device == UINT32_MAX &&
                   ++i < argc && parse_u64(argv[i], &value) && value <= (uint64_t)INT_MAX) {
            device = (uint32_t)value;
        } else {
            fputs("test-vulkan: invalid arguments. See --help.\n", stderr);
            return 2;
        }
    }

    Context ctx = {0};
    const enum DeviceSelection selected = vulkan_select_device(&ctx, device, 0, vulkan_layout_for(18).size);
    const int ok = selected == DEVICE_SELECTED && vulkan_init_context(&ctx, no_subgroup) && vulkan_selftest(&ctx);
    vulkan_destroy_context(&ctx);
    if (selected == DEVICE_BAD_INDEX)
        return 2;
    return ok ? 0 : 1;
}
