#define _POSIX_C_SOURCE 200809L

#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bytes.h"
#include "cli.h"
#include "vulkan_solver.h"

enum Command { MINE, LIST, BENCH, HELP };

typedef struct {
    Options solver;
    uint32_t device, duration;
    int no_recover, no_subgroup;
    enum Command command;
} CliOptions;

static void interrupt(int sig)
{
    vulkan_signal = sig;
}

static int emit_proof(const Options *options, uint64_t nonce, const Proof proof)
{
    if (print_proof(options->params.b, options->header, options->header_len, nonce, options->target, proof))
        return 1;
    fputs("hashjoin-vulkan: could not write proof to stdout\n", stderr);
    return 0;
}

static double wall_seconds(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec / 1e9;
}

static CliOptions default_options(void)
{
    return (CliOptions){
        .solver = {
            .params = {HASHJOIN_K, 28}, .count = 1, .header_hex = "484153484a4f494e"
        },
        .device = UINT32_MAX, .duration = 15
    };
}

static int setup_options(Options *options)
{
    if (options->count && options->count - 1 > UINT64_MAX - options->first) {
        fputs("hashjoin-vulkan: nonce range overflows uint64_t\n", stderr);
        return 2;
    }
    if (!setup_mining_target(options->target, options->params.b, options->extra_bits, options->target_hex)) {
        fputs("hashjoin-vulkan: invalid target. Supply 1 <= T <= 2^(128 - b) or 0 <= s <= 128 - b\n", stderr);
        return 2;
    }
    const int decoded = decode_header(options->header_hex, &options->header, &options->header_len);
    if (decoded == 0) {
        fputs("hashjoin-vulkan: invalid hex header\n", stderr);
        return 2;
    }
    if (decoded < 0) {
        fputs("hashjoin-vulkan: out of memory\n", stderr);
        return 1;
    }
    return 0;
}

static void warn_root_overflow(uint64_t nonce, uint64_t roots)
{
    if (roots > MAX_ROOTS)
        fprintf(stderr, "hashjoin-vulkan: warning: nonce=%" PRIu64 " root buffer holds %u of %" PRIu64 " candidates\n",
                nonce, (unsigned)MAX_ROOTS, roots);
}

static int duplicate_root(const State *state, unsigned index)
{
    const WinningPair *root = &state->roots[index];
    for (unsigned i = 0; i < index; ++i) {
        const WinningPair *prior = &state->roots[i];
        if ((memcmp(prior->left, root->left, sizeof(Label)) == 0 &&
             memcmp(prior->right, root->right, sizeof(Label)) == 0) ||
            (memcmp(prior->left, root->right, sizeof(Label)) == 0 &&
             memcmp(prior->right, root->left, sizeof(Label)) == 0))
            return 1;
    }
    return 0;
}

typedef struct {
    unsigned index;
    uint8_t label[HASHJOIN_LABEL_BYTES];
} RootCandidate;

static int compare_roots(const void *first, const void *second)
{
    const RootCandidate *a = first, *b = second;
    const int order = memcmp(a->label, b->label, sizeof(a->label));
    if (order != 0)
        return order;
    return (a->index > b->index) - (a->index < b->index);
}

static unsigned sort_roots(const State *state, const uint32_t key_words[8], RootCandidate candidates[MAX_ROOTS])
{
    uint8_t key[HASHJOIN_KEY_BYTES];
    for (unsigned i = 0; i < HASHJOIN_KEY_BYTES / 4; ++i)
        store32_le(key + 4 * i, key_words[i]);

    unsigned unique = 0;
    const unsigned count = vulkan_stored_roots(state);
    for (unsigned i = 0; i < count && !vulkan_signal; ++i) {
        if (duplicate_root(state, i))
            continue;
        const WinningPair *pair = &state->roots[i];
        uint8_t left[HASHJOIN_LABEL_BYTES], right[HASHJOIN_LABEL_BYTES];
        for (unsigned word = 0; word < HASHJOIN_LABEL_BYTES / 4; ++word) {
            store32_le(left + 4 * word, pair->left[word]);
            store32_le(right + 4 * word, pair->right[word]);
        }
        candidates[unique].index = i;
        hashjoin_merge(key, left, right, candidates[unique].label);
        ++unique;
    }
    qsort(candidates, unique, sizeof(*candidates), compare_roots);
    return unique;
}

static int mine(Context *ctx, const Options *options, int no_recover)
{
    Graph graph = {0};
    int ok = vulkan_make_graph(&graph, ctx, options);
    int complete = 1;
    for (uint64_t i = 0; ok && i < options->count && !vulkan_signal; ++i) {
        const uint64_t nonce = options->first + i;
        const double start = wall_seconds();
        const Push pc = vulkan_graph_push(&graph, options, nonce);
        Search search = {0};
        if (!vulkan_search_graph(&graph, pc, &search, 0)) {
            ok = 0;
            break;
        }
        if (!vulkan_graph_complete(&search.state, nonce)) {
            complete = 0;
            continue;
        }

        const uint64_t roots = vulkan_root_count(&search.state);
        warn_root_overflow(nonce, roots);
        RootCandidate candidates[MAX_ROOTS];
        unsigned replayed = 0, proofs = 0, duplicates = 0;
        const unsigned count = no_recover ? 0 : sort_roots(&search.state, pc.key, candidates);
        for (unsigned j = 0; j < count && !vulkan_signal; ++j) {
            Proof proof;
            const WinningPair *root = &search.state.roots[candidates[j].index];
            const enum Recovery status = vulkan_recover_proof(&graph, pc, nonce, root, proof);
            if (status == RECOVERY_INTERRUPTED)
                break;
            ++replayed;
            if (status == RECOVERY_ERROR) {
                ok = 0;
                break;
            }
            if (status == DUPLICATE_LEAF) {
                ++duplicates;
                continue;
            }
            if (!vulkan_verify_proof(options, nonce, proof)) {
                ok = 0;
                break;
            }
            if (vulkan_signal)
                break;
            ok = emit_proof(options, nonce, proof);
            if (!ok)
                break;
            ++proofs;
        }
        if (!ok || vulkan_signal)
            break;
        if (!no_recover && roots > MAX_ROOTS)
            complete = 0;
        fprintf(stderr, "hashjoin-vulkan: nonce=%" PRIu64 " candidate roots=%" PRIu64, nonce, roots);
        if (!no_recover)
            fprintf(stderr, " replayed=%u proofs=%u duplicate leaves=%u", replayed, proofs, duplicates);
        fprintf(stderr, " wave retries=%" PRIu32 " wall=%.3f ms graph memory=%.3f GiB\n",
                search.state.retried_waves, 1000.0 * (wall_seconds() - start), vulkan_graph_gib(&graph.storage));
    }
    vulkan_destroy_graph(&graph);
    return ok && complete;
}

static int bench_recovery(const Graph *graph, const Options *options)
{
    for (uint64_t nonce = 1; nonce <= 64 && !vulkan_signal; ++nonce) {
        const Push pc = vulkan_graph_push(graph, options, nonce);
        Search search = {0};
        if (!vulkan_search_graph(graph, pc, &search, 0) || !vulkan_graph_complete(&search.state, nonce))
            return 0;
        warn_root_overflow(nonce, vulkan_root_count(&search.state));
        const double start = wall_seconds();
        const unsigned roots = vulkan_stored_roots(&search.state);
        for (unsigned i = 0; i < roots && !vulkan_signal; ++i) {
            if (duplicate_root(&search.state, i))
                continue;
            Proof proof;
            const enum Recovery status = vulkan_recover_proof(graph, pc, nonce, &search.state.roots[i], proof);
            if (status == RECOVERY_ERROR || status == RECOVERY_INTERRUPTED)
                return 0;
            if (status == DUPLICATE_LEAF)
                continue;
            const double recovered = wall_seconds();
            if (!vulkan_verify_proof(options, nonce, proof))
                return 0;
            const double verified = wall_seconds();
            if (!emit_proof(options, nonce, proof))
                return 0;
            fprintf(stderr, "hashjoin-vulkan: b=28 s=0 nonce=%" PRIu64 " recovery=%.6f ms CPU verification=%.6f ms\n",
                    nonce, 1000.0 * (recovered - start), 1000.0 * (verified - recovered));
            return 1;
        }
    }
    if (!vulkan_signal)
        fputs("hashjoin-vulkan: b=28 benchmark found no recoverable proof in 64 nonces\n", stderr);
    return 0;
}

static int bench_graph(const Graph *graph, const Options *options, double warmup_s, double measure_s)
{
    uint64_t nonce = 0;
    const double warmup = wall_seconds();
    do {
        Search search = {0};
        if (!vulkan_search_graph(graph, vulkan_graph_push(graph, options, nonce), &search, 0) ||
            !vulkan_graph_complete(&search.state, nonce))
            return 0;
        ++nonce;
    } while (!vulkan_signal && wall_seconds() - warmup < warmup_s);
    if (vulkan_signal)
        return 0;

    const double start = wall_seconds();
    double elapsed, level_ms[LEVELS] = {0};
    double logical_bytes = 0;
    uint64_t nonces = 0, roots = 0, retries = 0;
    do {
        Search search = {0};
        if (!vulkan_search_graph(graph, vulkan_graph_push(graph, options, nonce), &search, 1) ||
            !vulkan_graph_complete(&search.state, nonce))
            return 0;
        ++nonce;
        ++nonces;
        roots += vulkan_root_count(&search.state);
        retries += search.state.retried_waves;
        for (unsigned i = 0; i < LEVELS; ++i)
            level_ms[i] += search.level_ms[i];
        // Each stored label is written and read once in the traffic model.
        for (unsigned i = 0; i < LEVELS - 1; ++i)
            logical_bytes += 2.0 * sizeof(Label) * search.state.records[i];
        elapsed = wall_seconds() - start;
    } while (!vulkan_signal && elapsed < measure_s);
    if (vulkan_signal)
        return 0;

    double gpu_ms = 0;
    for (unsigned i = 0; i < LEVELS; ++i)
        gpu_ms += level_ms[i];
    char gpu_graph[32] = "n/a", bandwidth[32] = "n/a";
    if (gpu_ms > 0) {
        snprintf(gpu_graph, sizeof(gpu_graph), "%.3f", gpu_ms / (double)nonces);
        snprintf(bandwidth, sizeof(bandwidth), "%.3f", logical_bytes / (gpu_ms * 1e6));
    }
    const double g_s = elapsed > 0.0 ? (double)nonces / elapsed : 0.0;
    fprintf(stderr, "hashjoin-vulkan: b=%u graphs=%" PRIu64 " elapsed=%.3f s (%.3f G/s), "
                    "%.3f wall ms/graph, %s GPU ms/graph, %.3f GiB graph memory, %s logical GB/s, "
                    "roots=%" PRIu64 ", wave retries=%" PRIu64 ", subgroup_refill=%s\n",
            (unsigned)options->params.b, nonces, elapsed, g_s, 1000.0 * elapsed / (double)nonces,
            gpu_graph, vulkan_graph_gib(&graph->storage), bandwidth, roots, retries,
            graph->subgroup_refill ? "on" : "off");
    if (gpu_ms > 0) {
        fputs("hashjoin-vulkan:", stderr);
        for (unsigned i = 0; i < LEVELS; ++i)
            fprintf(stderr, " L%u=%.3f ms", i, level_ms[i] / (double)nonces);
        fputc('\n', stderr);
    }
    return 1;
}

static int benchmark(Context *ctx, Options options, uint32_t duration)
{
    const double warmup = duration < 5 ? duration : 5;
    for (unsigned b = 27; b <= 28 && !vulkan_signal; ++b) {
        options.params.b = (uint8_t)b;
        if (setup_options(&options) != 0)
            return 0;
        Graph graph = {0};
        const int ok = vulkan_make_graph(&graph, ctx, &options) && bench_graph(&graph, &options, warmup, duration) &&
                       (b != 28 || bench_recovery(&graph, &options));
        vulkan_destroy_graph(&graph);
        free(options.header);
        options.header = NULL;
        if (!ok)
            return 0;
    }
    return 1;
}

static const char usage[] =
    "usage: hashjoin-vulkan [-b B] [-n N] [-r N] [-H HEX] [-s N | --target HEX]\n"
    "                       [--device INDEX] [--no-subgroup] [--no-recover]\n"
    "       hashjoin-vulkan --bench [--duration SECONDS] [--device INDEX] [--no-subgroup]\n"
    "       hashjoin-vulkan --list\n"
    "       hashjoin-vulkan --help\n"
    "\n"
    "options:\n"
    "  -b B                Prefix bits, 10..28 (default 28)\n"
    "  -n N                First nonce, unsigned 64-bit integer (default 0)\n"
    "  -r N                Number of nonces, unsigned 64-bit integer (default 1)\n"
    "  -H HEX              Header bytes in hex (default 484153484a4f494e, empty allowed)\n"
    "  -s N                Extra difficulty bits, 0..128-B (default 0)\n"
    "  --target HEX        Target as 32 hex digits, 1..2^(128-B)\n"
    "  --device INDEX      Zero-based Vulkan device (default automatic)\n"
    "  --no-subgroup       Disable subgroup refill\n"
    "  --no-recover        Count candidate roots without recovering proofs\n"
    "  --bench             Benchmark b = 27 and b = 28, then b = 28 recovery\n"
    "  --duration SECONDS  Benchmark duration per b in seconds (default 15)\n"
    "  --list              List Vulkan devices\n"
    "  --help              Show this help\n";

static int parse_options(int argc, char **argv, CliOptions *cli)
{
    Options *options = &cli->solver;
    const char *short_flags = "bnrH";
    unsigned short_seen = 0;
    int mining_flags = 0, difficulty_seen = 0, duration_seen = 0;
    for (int i = 1; i < argc; ++i) {
        const char *flag = argv[i];
        enum Command command = MINE;
        if (strcmp(flag, "--help") == 0)
            command = HELP;
        else if (strcmp(flag, "--list") == 0)
            command = LIST;
        else if (strcmp(flag, "--bench") == 0)
            command = BENCH;
        if (command != MINE) {
            if (cli->command != MINE)
                return 0;
            cli->command = command;
            continue;
        }

        uint64_t value;
        if (strcmp(flag, "--duration") == 0) {
            if (duration_seen || ++i == argc || !parse_u64(argv[i], &value) ||
                value == 0 || value > UINT32_MAX)
                return 0;
            cli->duration = (uint32_t)value;
            duration_seen = 1;
            continue;
        }
        if (strcmp(flag, "--device") == 0) {
            if (cli->device != UINT32_MAX || ++i == argc ||
                !parse_u64(argv[i], &value) || value > (uint64_t)INT_MAX)
                return 0;
            cli->device = (uint32_t)value;
            continue;
        }
        if (strcmp(flag, "--no-subgroup") == 0) {
            if (cli->no_subgroup)
                return 0;
            cli->no_subgroup = 1;
            continue;
        }
        if (strcmp(flag, "--no-recover") == 0) {
            if (cli->no_recover)
                return 0;
            mining_flags = 1;
            cli->no_recover = 1;
            continue;
        }
        if (strcmp(flag, "-s") == 0 || strcmp(flag, "--target") == 0) {
            mining_flags = 1;
            if (difficulty_seen || ++i == argc)
                return 0;
            difficulty_seen = 1;
            if (strcmp(flag, "--target") == 0)
                options->target_hex = argv[i];
            else if (!parse_u64(argv[i], &options->extra_bits))
                return 0;
            continue;
        }
        if (strlen(flag) != 2 || flag[0] != '-' || ++i == argc)
            return 0;
        const char *option = strchr(short_flags, flag[1]);
        if (!option)
            return 0;
        const unsigned bit = 1u << (option - short_flags);
        if (short_seen & bit)
            return 0;
        short_seen |= bit;
        mining_flags = 1;
        if (flag[1] == 'H') {
            options->header_hex = argv[i];
            continue;
        }
        if (!parse_u64(argv[i], &value))
            return 0;
        switch (flag[1]) {
        case 'b':
            if (value < 10 || value > 28)
                return 0;
            options->params.b = (uint8_t)value;
            break;
        case 'n': options->first = value; break;
        case 'r': options->count = value; break;
        default: return 0;
        }
    }
    if (cli->command == HELP || cli->command == LIST)
        return argc == 2;
    return cli->command == BENCH ? !mining_flags : !duration_seen;
}

int main(int argc, char **argv)
{
    CliOptions cli = default_options();
    Options *options = &cli.solver;
    if (!parse_options(argc, argv, &cli)) {
        fputs("hashjoin-vulkan: invalid or duplicate option. See --help.\n", stderr);
        return 2;
    }
    if (cli.command == HELP)
        return cli_print_help(usage, "hashjoin-vulkan");
    if (cli.command == MINE) {
        const int status = setup_options(options);
        if (status != 0)
            return status;
        if (options->count == 0) {
            free(options->header);
            return EXIT_SUCCESS;
        }
    }

    struct sigaction action = {.sa_handler = interrupt, .sa_flags = SA_RESTART};
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, NULL) != 0 || sigaction(SIGTERM, &action, NULL) != 0) {
        fputs("hashjoin-vulkan: could not install signal handlers\n", stderr);
        free(options->header);
        return 1;
    }

    Context ctx = {0};
    const unsigned required_b = cli.command == BENCH ? 28u : options->params.b;
    const GraphSize size = vulkan_layout_for(required_b).size;
    const enum DeviceSelection selected = vulkan_select_device(&ctx, cli.device, cli.command == LIST, size);
    int ok = selected == DEVICE_SELECTED;
    if (ok && !vulkan_signal && cli.command != LIST && (ok = vulkan_init_context(&ctx, cli.no_subgroup)) &&
        !vulkan_signal)
        ok = cli.command == BENCH ? benchmark(&ctx, *options, cli.duration) : mine(&ctx, options, cli.no_recover);
    vulkan_destroy_context(&ctx);
    free(options->header);
    if (vulkan_signal)
        return 128 + vulkan_signal;
    if (cli.command == LIST && (fflush(stdout) != 0 || ferror(stdout))) {
        fputs("hashjoin-vulkan: could not write device list to stdout\n", stderr);
        return 1;
    }
    if (selected == DEVICE_BAD_INDEX)
        return 2;
    return ok ? 0 : 1;
}
