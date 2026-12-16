#ifndef HASHJOIN_VULKAN_SOLVER_H
#define HASHJOIN_VULKAN_SOLVER_H

#include <signal.h>

#include "hashjoin.h"
#include "vulkan_context.h"

typedef uint8_t Proof[HASHJOIN_PROOF_BYTES];

typedef struct {
    uint32_t leaves, leaf_waves, merge_waves, leaf_headroom, merge_headroom;
    GraphSize size;
    Push push;
#ifdef HASHJOIN_VULKAN_TEST
    uint32_t leaf_groups;
#endif
} Layout;

typedef struct {
    Layout layout;
    GraphBuffers storage;
    int subgroup_refill;
} Graph;

typedef struct {
    State state;
    double level_ms[LEVELS];
} Search;

typedef struct {
    hashjoin_params_t params;
    uint64_t first, count, extra_bits;
    const char *header_hex, *target_hex;
    uint8_t *header;
    size_t header_len;
    uint8_t target[HASHJOIN_LABEL_BYTES];
} Options;

enum Recovery { RECOVERY_ERROR, RECOVERY_INTERRUPTED, DUPLICATE_LEAF, VALID_TREE };

extern volatile sig_atomic_t vulkan_signal;

Layout vulkan_layout_for(unsigned b);
int vulkan_make_graph(Graph *graph, Context *ctx, const Options *options);
void vulkan_destroy_graph(Graph *graph);
Push vulkan_graph_push(const Graph *graph, const Options *options, uint64_t nonce);
int vulkan_search_graph(const Graph *graph, Push pc, Search *search, int timed);
int vulkan_graph_complete(const State *state, uint64_t nonce);
uint64_t vulkan_root_count(const State *state);
unsigned vulkan_stored_roots(const State *state);
enum Recovery vulkan_recover_proof(const Graph *graph, Push pc, uint64_t nonce,
                              const WinningPair *root, Proof proof);
int vulkan_verify_proof(const Options *options, uint64_t nonce, const Proof proof);

#endif
