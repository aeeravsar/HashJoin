#define _POSIX_C_SOURCE 200809L

#include <signal.h>

#include "cli.h"
#include "hashjoin_internal.h"

typedef struct {
    hashjoin_params_t params;
    uint8_t *header;
    size_t header_len;
    uint8_t target[HASHJOIN_LABEL_BYTES];
} options_t;

typedef struct {
    uint8_t label[HASHJOIN_LABEL_BYTES];
    uint32_t leaves[HASHJOIN_LEAF_COUNT / 2];
    size_t next;
} node_t;

static volatile sig_atomic_t interrupted;

static void stop(int sig)
{
    interrupted = sig;
}

static const char *solve(const options_t *o, uint64_t nonce, uint64_t *solutions)
{
    hashjoin_params_t p = o->params;
    uint64_t leaves = UINT64_C(1) << (p.b + 1);
    if (leaves > SIZE_MAX / sizeof(node_t)) return "graph is too large";
    size_t count = (size_t)leaves, buckets = count / 2;
    size_t *head = malloc(buckets * sizeof(*head));
    node_t *nodes = malloc(count * sizeof(*nodes)), *next = NULL;
    uint8_t key[HASHJOIN_KEY_BYTES];
    const char *error = "could not allocate graph";
    if (!head || !nodes) goto done;

    hashjoin_derive_key(p, o->header, o->header_len, nonce, key);
    for (size_t i = 0; i < count; ++i) {
        if (i % 1024 == 0 && interrupted) goto stopped;
        nodes[i].leaves[0] = (uint32_t)i;
        hashjoin_leaf(key, (uint32_t)i, nodes[i].label);
    }

    for (uint8_t level = 1; level <= HASHJOIN_K && count >= 2; ++level) {
        size_t used = 0, capacity = 0;
        unsigned half = 1u << (level - 1);
        for (size_t i = 0; i < buckets; ++i) head[i] = SIZE_MAX;
        for (size_t i = 0; i < count; ++i) {
            if (i % 1024 == 0 && interrupted) goto stopped;
            const uint8_t *label = nodes[i].label;
            uint32_t prefix = ((uint32_t)label[0] << 16) | ((uint32_t)label[1] << 8) | label[2];
            size_t bucket = prefix >> (24 - p.b);
            nodes[i].next = head[bucket];
            head[bucket] = i;
        }
        for (size_t bucket = 0; bucket < buckets; ++bucket) {
            if (interrupted) goto stopped;
            for (size_t i = head[bucket]; i != SIZE_MAX; i = nodes[i].next) {
                for (size_t j = nodes[i].next; j != SIZE_MAX; j = nodes[j].next) {
                    int ordered = nodes[i].leaves[0] <= nodes[j].leaves[0];
                    const node_t *left = &nodes[ordered ? i : j];
                    const node_t *right = &nodes[ordered ? j : i];
                    if (level == HASHJOIN_K) {
                        uint8_t root[HASHJOIN_LABEL_BYTES];
                        hashjoin_merge(key, left->label, right->label, root);
                        if (!hashjoin_root_meets_target(root, o->target)) continue;
                        uint32_t indices[HASHJOIN_LEAF_COUNT];
                        memcpy(indices, left->leaves, sizeof(left->leaves));
                        memcpy(indices + half, right->leaves, sizeof(right->leaves));
                        if (!hashjoin_indices_distinct(indices)) continue;

                        uint8_t proof[HASHJOIN_PROOF_BYTES];
                        for (unsigned k = 0; k < HASHJOIN_LEAF_COUNT; ++k) {
                            store32_le(proof + 4 * k, indices[k]);
                        }
                        if (hashjoin_verify(p, o->header, o->header_len, nonce, proof,
                                            o->target, 0, NULL, NULL) != HASHJOIN_OK) {
                            error = "solver produced an invalid proof";
                            goto done;
                        }
                        if (!print_proof(p.b, o->header, o->header_len, nonce, o->target, proof)) {
                            error = "could not write proof";
                            goto done;
                        }
                        ++*solutions;
                    } else {
                        if (used == capacity) {
                            if (capacity > SIZE_MAX / sizeof(*next) / 2) goto done;
                            capacity = capacity ? 2 * capacity : 1024;
                            node_t *grown = realloc(next, capacity * sizeof(*next));
                            if (!grown) goto done;
                            next = grown;
                        }
                        node_t *parent = &next[used++];
                        hashjoin_merge(key, left->label, right->label, parent->label);
                        memcpy(parent->leaves, left->leaves, half * sizeof(uint32_t));
                        memcpy(parent->leaves + half, right->leaves, half * sizeof(uint32_t));
                    }
                }
            }
        }
        free(nodes);
        nodes = next;
        next = NULL;
        count = used;
    }
stopped:
    error = NULL;
done:
    free(head);
    free(nodes);
    free(next);
    return error;
}

int main(int argc, char **argv)
{
    static const char help[] =
        "usage: hashjoin-simple [-b B] [-n N] [-r N] [-H HEX] [-s N | --target HEX]\n"
        "       hashjoin-simple --help\n"
        "\n"
        "options:\n"
        "  -b B          Prefix bits, 10..20 (default 12)\n"
        "  -n N          First nonce, unsigned 64-bit integer (default 0)\n"
        "  -r N          Number of nonces, unsigned 64-bit integer (default 1)\n"
        "  -H HEX        Header bytes in hex (default 484153484a4f494e, empty allowed)\n"
        "  -s N          Extra difficulty bits, 0..128-B (default 0)\n"
        "  --target HEX  Target as 32 hex digits, 1..2^(128-B)\n"
        "  --help        Show this help\n";
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        return cli_print_help(help, "hashjoin-simple");
    }
    enum { B, NONCE, COUNT, HEADER, SHIFT, TARGET };
    static const char *const flags[] = {"-b", "-n", "-r", "-H", "-s", "--target"};
    const char *values[sizeof(flags) / sizeof(*flags)] = {0};
    const char *error = "invalid or duplicate option";
    for (int i = 1; i < argc; ++i) {
        int field = 0;
        while (field <= TARGET && strcmp(argv[i], flags[field]) != 0) ++field;
        if (field > TARGET || values[field] || i + 1 == argc) goto invalid;
        values[field] = argv[++i];
    }
    uint64_t b = 12, first = 0, count = 1, s = 0;
    error = "invalid prefix length or nonce count";
    if ((values[B] && (!parse_u64(values[B], &b) || b < 10 || b > 20)) ||
        (values[NONCE] && !parse_u64(values[NONCE], &first)) ||
        (values[COUNT] && !parse_u64(values[COUNT], &count))) goto invalid;
    if (count && count - 1 > UINT64_MAX - first) {
        error = "nonce range overflows uint64_t";
        goto invalid;
    }

    options_t o = {.params = {HASHJOIN_K, (uint8_t)b}};
    error = "invalid target. Supply 1 <= T <= 2^(128 - b) or 0 <= s <= 128 - b";
    if ((values[SHIFT] && (values[TARGET] || !parse_u64(values[SHIFT], &s))) ||
        !setup_mining_target(o.target, o.params.b, s, values[TARGET])) goto invalid;
    const char *header_hex = values[HEADER] ? values[HEADER] : "484153484a4f494e";
    int parsed = decode_header(header_hex, &o.header, &o.header_len);
    if (parsed < 0) {
        fputs("hashjoin-simple: out of memory\n", stderr);
        return 1;
    }
    if (parsed == 0) {
        error = "invalid hex header";
        goto invalid;
    }
    if (count == 0) {
        free(o.header);
        return 0;
    }

    struct sigaction action = {.sa_handler = stop, .sa_flags = SA_RESTART};
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, NULL) != 0 || sigaction(SIGTERM, &action, NULL) != 0) {
        free(o.header);
        fputs("hashjoin-simple: could not install signal handlers\n", stderr);
        return 1;
    }
    uint64_t done = 0, solutions = 0;
    while (done < count && !interrupted) {
        error = solve(&o, first + done, &solutions);
        if (error != NULL || interrupted) break;
        ++done;
    }
    free(o.header);
    fprintf(stderr, "hashjoin-simple: %" PRIu64 " nonces, %" PRIu64 " solutions\n",
            done, solutions);
    if (interrupted) return 128 + interrupted;
    if (done != count) {
        fprintf(stderr, "hashjoin-simple: nonce=%" PRIu64 ": %s\n", first + done, error);
        return 1;
    }
    return 0;

invalid:
    fprintf(stderr, "hashjoin-simple: %s. See --help.\n", error);
    return 2;
}
