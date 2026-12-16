#include "vulkan_solver.h"

#include <inttypes.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "bytes.h"
#include "hashjoin_internal.h"

volatile sig_atomic_t vulkan_signal;

#define PAGE_BYTES (PAGE_RECORDS * sizeof(Label))
#define SIDE_WORDS (MAX_PAGES + 2u)
#define METADATA_WORDS (2u * SIDE_WORDS + 2u)
// The std430 uvec2 array starts on an 8-byte boundary after State.
#define WAVE_DESC_OFFSET ((sizeof(State) + 7u) & ~(size_t)7u)
#define METADATA_FIXED_BYTES (WAVE_DESC_OFFSET + MAX_BUCKETS * 2u * sizeof(uint32_t))
#define POOL_PAGES(leaves, buckets) \
    ((leaves) / PAGE_RECORDS + 2u * (buckets) - (buckets) / 16u + 2048u)
#define MAX_B_PAGES POOL_PAGES(UINT64_C(1) << 29, MAX_BUCKETS)

typedef char layout_check[
    MAX_RECORDS % 2 == 0 && MAX_RECORDS < UINT16_MAX &&
    SHARED_BYTES == 38960 &&
    MAX_B_PAGES - 1u <= WAVE_PAGE_MASK && MAX_PAGES < (UINT32_MAX >> WAVE_PAGE_BITS) &&
    LEAF_TARGETS == HASHJOIN_LEAF_COUNT && MAX_B_PAGES % SLABS == 0 &&
    MAX_B_PAGES / SLABS * PAGE_BYTES < (UINT64_C(5) << 29) &&
    MAX_B_PAGES * PAGE_BYTES +
        (MAX_B_PAGES + (uint64_t)MAX_BUCKETS * METADATA_WORDS) * sizeof(uint32_t) +
        METADATA_FIXED_BYTES + sizeof(State) < 10 * GIB ? 1 : -1];

static uint32_t maximum(uint32_t a, uint32_t b)
{
    return a > b ? a : b;
}

Layout vulkan_layout_for(unsigned b)
{
    Layout layout = {0};
    // Reserve at least 2 outer prefix bits so small graphs stay below one
    // bucket's page cap, matching CUDA's layout.
    const uint32_t inner_bits = b - 2u < INNER_BITS ? b - 2u : INNER_BITS;
    Push *pc = &layout.push;
    pc->inner_slots = 1u << inner_bits;
    pc->buckets = 1u << (b - inner_bits);
    pc->prefix_shift = 32u - b;
    pc->bucket_shift = pc->prefix_shift + inner_bits;
    layout.leaves = (uint32_t)(UINT64_C(1) << (b + 1u));
    layout.leaf_waves = b >= 18 ? 16u : 1u;
    layout.merge_waves = b >= 18 ? 32u : 1u;
    layout.leaf_headroom = b >= 18 ? 704u : MAX_RECORDS;
    layout.merge_headroom = b >= 18 ? 400u : MAX_RECORDS;
    pc->num_pages = POOL_PAGES(layout.leaves, pc->buckets);
    pc->num_pages = vulkan_ceil_div(pc->num_pages, SLABS) * SLABS;
    layout.size.slab_bytes = (VkDeviceSize)(pc->num_pages / SLABS) * PAGE_BYTES;
    layout.size.metadata_bytes = METADATA_FIXED_BYTES +
        ((VkDeviceSize)pc->num_pages + (VkDeviceSize)pc->buckets * METADATA_WORDS) * sizeof(uint32_t);
    return layout;
}

int vulkan_make_graph(Graph *graph, Context *ctx, const Options *options)
{
    graph->layout = vulkan_layout_for(options->params.b);
    graph->subgroup_refill = ctx->pipeline[ROUND_SCATTER_SUBGROUP] != VK_NULL_HANDLE;
    return vulkan_make_graph_buffers(&graph->storage, ctx, graph->layout.size);
}

void vulkan_destroy_graph(Graph *graph)
{
    vulkan_destroy_graph_buffers(&graph->storage);
}

static uint32_t hash_groups(uint32_t count)
{
    const uint32_t groups = vulkan_ceil_div(count, WORKGROUP_SIZE);
    return groups < 4096u ? groups : 4096u;
}

static int build_levels(const Graph *graph, Push *pc, unsigned last_level, int timed)
{
    const Layout *layout = &graph->layout;
    Context *ctx = graph->storage.ctx;
    const uint32_t metadata_groups = vulkan_ceil_div(pc->buckets, WORKGROUP_SIZE);
    vulkan_dispatch(ctx, RESET, pc, hash_groups(pc->num_pages));
    for (unsigned level = 0; level <= last_level; ++level) {
        const uint32_t waves = level == 0 ? layout->leaf_waves : layout->merge_waves;
        const uint32_t count = (level == 0 ? layout->leaves : pc->buckets) / waves;
        const uint32_t headroom = level == 0 ? layout->leaf_headroom : layout->merge_headroom;
        uint32_t groups = level == 0 ? hash_groups(count) : count;
#ifdef HASHJOIN_VULKAN_TEST
        if (level == 0 && layout->leaf_groups)
            groups = layout->leaf_groups;
#endif
        const unsigned scatter = level == 0 ? GENERATE_SCATTER : ROUND_SCATTER;
        const unsigned first_scatter = level != 0 && graph->subgroup_refill ? ROUND_SCATTER_SUBGROUP : scatter;
        pc->level = level;
        for (uint32_t wave = 0; wave < waves; ++wave) {
            if (vulkan_signal)
                return 0;
            pc->first = wave * count;
            pc->count = count;
            pc->headroom = headroom;
            vulkan_dispatch(ctx, TOP_UP, pc, metadata_groups);
            vulkan_dispatch(ctx, first_scatter, pc, groups);

            // Retry dispatches return immediately when the first scatter fit.
            vulkan_dispatch(ctx, REWIND, pc, metadata_groups);
            vulkan_dispatch(ctx, scatter + COUNT, pc, groups);
            pc->headroom = 0;
            vulkan_dispatch(ctx, TOP_UP, pc, metadata_groups);
            vulkan_dispatch(ctx, scatter + RETRY_SCATTER, pc, groups);
            pc->count = level == 0 ? 0 : count;
            vulkan_dispatch(ctx, FREE_WAVE, pc, maximum(1u, vulkan_ceil_div(pc->count, WORKGROUP_SIZE)));
        }
        vulkan_dispatch(ctx, FINISH, pc, metadata_groups);
        if (timed)
            vulkan_write_time(ctx, level + 1u);
    }
    return !vulkan_signal;
}

Push vulkan_graph_push(const Graph *graph, const Options *options, uint64_t nonce)
{
    Push pc = graph->layout.push;
    uint8_t key[HASHJOIN_KEY_BYTES];
    hashjoin_derive_key(options->params, options->header, options->header_len, nonce, key);
    hashjoin_key_words(key, pc.key);
    for (unsigned i = 0; i < 4; ++i)
        pc.target[i] = load32_le(options->target + 4 * i);
    return pc;
}

int vulkan_search_graph(const Graph *graph, Push pc, Search *search, int timed)
{
    Context *ctx = graph->storage.ctx;
    if (!vulkan_begin_commands(&graph->storage))
        return 0;
    if (timed)
        vulkan_reset_times(ctx);
    vkCmdFillBuffer(ctx->cmd, graph->storage.buffers[METADATA].handle, 0, sizeof(State), 0);
    vulkan_transfer_to_compute(ctx->cmd);
    if (!build_levels(graph, &pc, 4, timed))
        return 0;
    pc.level = 5;
    pc.first = 0;
    pc.count = pc.buckets;
    vulkan_dispatch(ctx, ROUND_ROOT, &pc, pc.count);
    if (timed)
        vulkan_write_time(ctx, LEVELS);
    if (vulkan_signal || !vulkan_end_commands(&graph->storage, &search->state))
        return 0;
    return !vulkan_signal && (!timed || vulkan_read_times(ctx, search->level_ms));
}

int vulkan_graph_complete(const State *state, uint64_t nonce)
{
    if (state->failure == 0)
        return 1;
    fprintf(stderr, VULKAN_PROGRAM ": nonce=%" PRIu64 " graph failed at L%" PRIu32 ". ",
            nonce, state->failure_level);
    switch (state->failure) {
    case BUCKET_CAPACITY:
        fprintf(stderr, "bucket %" PRIu32 " needs at least %" PRIu32 " records (capacity %u)\n",
                state->failure_bucket, state->required_records, (unsigned)MAX_RECORDS);
        break;
    case PAGE_POOL:
        fprintf(stderr, "page pool exhausted reserving %" PRIu32 " records for bucket %" PRIu32 "\n",
                state->required_records, state->failure_bucket);
        break;
    case BAD_SCATTER:
        fputs("scatter exceeded its exact reservation\n", stderr);
        break;
    default:
        fprintf(stderr, "unknown graph error %" PRIu32 "\n", state->failure);
        break;
    }
    return 0;
}

/* Replay assumes each 128-bit label identifies a unique subtree. */
enum Recovery vulkan_recover_proof(const Graph *graph, Push pc, uint64_t nonce,
                              const WinningPair *root, Proof proof)
{
    Context *ctx = graph->storage.ctx;
    const VkBuffer metadata = graph->storage.buffers[METADATA].handle;
    Label targets[LEAF_TARGETS];
    memcpy(targets, root, sizeof(*root));
    unsigned target_count = 2;
    State state;

    for (unsigned level = 4; level > 0; --level) {
        if (vulkan_signal)
            return RECOVERY_INTERRUPTED;
        if (!vulkan_begin_commands(&graph->storage))
            return RECOVERY_ERROR;
        memset(&state, 0, sizeof(state));
        memcpy(state.targets, targets, target_count * sizeof(Label));
        vkCmdUpdateBuffer(ctx->cmd, metadata, 0, sizeof(state), &state);
        vulkan_transfer_to_compute(ctx->cmd);
        if (!build_levels(graph, &pc, level - 1, 0))
            return RECOVERY_INTERRUPTED;
        pc.level = level;
        pc.first = 0;
        pc.count = pc.buckets;
        pc.target_count = target_count;
        vulkan_dispatch(ctx, ROUND_MATCH, &pc, pc.count);
        if (vulkan_signal)
            return RECOVERY_INTERRUPTED;
        if (!vulkan_end_commands(&graph->storage, &state) || !vulkan_graph_complete(&state, nonce))
            return RECOVERY_ERROR;
        for (unsigned i = 0; i < target_count; ++i) {
            if (!state.found_children[i]) {
                fprintf(stderr, VULKAN_PROGRAM ": nonce=%" PRIu64 " replay did not find L%u target %u\n",
                        nonce, level, i);
                return RECOVERY_ERROR;
            }
        }
        target_count *= 2;
        memcpy(targets, state.children, target_count * sizeof(Label));
    }

    if (vulkan_signal)
        return RECOVERY_INTERRUPTED;
    if (!vulkan_begin_commands(&graph->storage))
        return RECOVERY_ERROR;
    vkCmdUpdateBuffer(ctx->cmd, metadata, offsetof(State, targets), sizeof(targets), targets);
    vkCmdFillBuffer(ctx->cmd, metadata, offsetof(State, indices), sizeof(state.indices), UINT32_MAX);
    vulkan_transfer_to_compute(ctx->cmd);
    pc.count = graph->layout.leaves;
    vulkan_dispatch(ctx, RECOVER, &pc, hash_groups(pc.count));
    if (!vulkan_end_commands(&graph->storage, &state))
        return RECOVERY_ERROR;
    for (unsigned i = 0; i < LEAF_TARGETS; ++i) {
        if (state.indices[i] == UINT32_MAX) {
            fprintf(stderr, VULKAN_PROGRAM ": nonce=%" PRIu64 " replay did not find all leaf indices\n", nonce);
            return RECOVERY_ERROR;
        }
    }
    return hashjoin_canonicalize_proof(state.indices, proof) ? VALID_TREE : DUPLICATE_LEAF;
}

uint64_t vulkan_root_count(const State *state)
{
    return ((uint64_t)state->roots_hi << 32) | state->roots_lo;
}

unsigned vulkan_stored_roots(const State *state)
{
    const uint64_t count = vulkan_root_count(state);
    return count < MAX_ROOTS ? (unsigned)count : MAX_ROOTS;
}

int vulkan_verify_proof(const Options *options, uint64_t nonce, const Proof proof)
{
    const hashjoin_status_t status = hashjoin_verify(options->params, options->header, options->header_len,
                                                   nonce, proof, options->target, 0, NULL, NULL);
    if (status == HASHJOIN_OK)
        return 1;
    fprintf(stderr, VULKAN_PROGRAM ": CPU verification failed for nonce %" PRIu64 " (status %d)\n", nonce, (int)status);
    return 0;
}
