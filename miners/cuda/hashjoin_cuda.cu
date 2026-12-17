#include "kernels.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <inttypes.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef HASHJOIN_CUDA_TEST
#include <memory>
#endif

extern "C" {
#include "bytes.h"
#include "hashjoin_internal.h"
#ifdef HASHJOIN_CUDA_TEST
#include "solver_cpu.h"
#endif
}

namespace {

#ifdef HASHJOIN_CUDA_TEST
constexpr char program[] = "test-cuda";
inline void check_interrupt() {}
#else
constexpr char program[] = "hashjoin-cuda";
using Clock = std::chrono::steady_clock;

double seconds(Clock::duration elapsed)
{
    return std::chrono::duration<double>(elapsed).count();
}
std::atomic<int> pending_signal{0};
static_assert(std::atomic<int>::is_always_lock_free);

void request_stop(int signal)
{
    pending_signal.store(signal, std::memory_order_relaxed);
}

int interrupted_signal()
{
    return pending_signal.load(std::memory_order_relaxed);
}

struct Interrupted { int signal; };

void check_interrupt()
{
    if (const int signal = interrupted_signal()) {
        throw Interrupted{signal};
    }
}
#endif

template<class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) { CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(ptr_); }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    T *get() const { return ptr_; }

private:
    T *ptr_ = nullptr;
};

class LevelEvents {
public:
    LevelEvents()
    {
        try {
            for (auto &event : events_) {
                CUDA_CHECK(cudaEventCreate(&event));
            }
        } catch (...) {
            destroy();
            throw;
        }
    }

    ~LevelEvents() { destroy(); }

    void record(size_t i) const { CUDA_CHECK(cudaEventRecord(events_[i])); }

    double elapsed(size_t i) const
    {
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, events_[i], events_[i + 1]));
        return ms;
    }

    std::array<double, 6> times() const
    {
        std::array<double, 6> result;
        for (size_t i = 0; i < result.size(); ++i) {
            result[i] = elapsed(i);
        }
        return result;
    }

private:
    void destroy()
    {
        for (auto event : events_) {
            if (event) {
                cudaEventDestroy(event);
            }
        }
    }

    std::array<cudaEvent_t, 7> events_{};
};

template<u32 MaxPages>
Layout configure_layout(Layout layout)
{
    size_t free_bytes, total_bytes;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (layout.bytes() > free_bytes) {
        char message[160];
        std::snprintf(message, sizeof(message), "b=%u needs %.3f GiB, %.3f GiB device memory available",
                      layout.b, double(layout.bytes()) / gib, double(free_bytes) / gib);
        throw std::runtime_error(message);
    }
    set_shared_limit(bucket_round<Mode::Scatter, MaxPages>, layout.shared_bytes());
    set_shared_limit(bucket_round<Mode::RetryScatter, MaxPages>, layout.shared_bytes());
    set_shared_limit(bucket_round<Mode::Count, MaxPages>, layout.shared_bytes());
    set_shared_limit(bucket_round<Mode::Root, MaxPages>, layout.shared_bytes());
    set_shared_limit(bucket_round<Mode::MatchTargets, MaxPages>, layout.shared_bytes());
    return layout;
}

using Proof = std::array<uint8_t, HASHJOIN_PROOF_BYTES>;
using Target = std::array<uint8_t, HASHJOIN_LABEL_BYTES>;
using KeyBytes = std::array<uint8_t, HASHJOIN_KEY_BYTES>;

struct SearchResult {
    SearchState state;
    std::array<double, 6> level_ms{};
};

std::string graph_failure(const SearchState &state, u32 max_records)
{
    char message[192];
    switch (state.failure) {
    case Failure::BucketCapacity:
        std::snprintf(message, sizeof(message), "L%u bucket %u needs %llu records (capacity %u)",
                      state.failure_level, state.failure_bucket, state.required, max_records);
        return message;
    case Failure::PagePool:
        std::snprintf(message, sizeof(message), "L%u page pool exhausted while reserving %llu records for bucket %u",
                      state.failure_level, state.required, state.failure_bucket);
        return message;
    case Failure::Scatter:
        return "L" + std::to_string(state.failure_level) + " scatter exceeded its exact reservation";
    case Failure::None:
        return {};
    }
    return "unknown graph error";
}

u32 stored_roots(const SearchState &state)
{
    return static_cast<u32>(std::min<u64>(state.root_count, max_roots));
}

#ifndef HASHJOIN_CUDA_TEST
void warn_root_overflow(uint64_t nonce, const SearchState &state)
{
    if (state.root_count > max_roots) {
        std::fprintf(stderr, "hashjoin-cuda: warning: nonce=%" PRIu64 " root buffer holds %u of %llu candidates\n",
                     nonce, max_roots, state.root_count);
    }
}

bool duplicate_root(const SearchState &state, u32 i)
{
    const auto &root = state.roots[i];
    return std::any_of(state.roots, state.roots + i, [&](const WinningPair &prior) {
        return (equal(prior.left, root.left) && equal(prior.right, root.right)) ||
               (equal(prior.left, root.right) && equal(prior.right, root.left));
    });
}
#endif

void require_complete(const SearchState &state, const Layout &layout)
{
    if (state.failure != Failure::None) {
        throw std::runtime_error(graph_failure(state, layout.max_records));
    }
}

template<u32 MaxPages>
class Miner {
    using BucketSide = Side<MaxPages>;

public:
    Miner(Layout layout, const cudaDeviceProp &device
#ifdef HASHJOIN_CUDA_TEST
          , u32 grid_limit = UINT_MAX
#endif
          )
        : layout_(configure_layout<MaxPages>(layout)),
          work_grid_cap_(static_cast<u32>(device.multiProcessorCount) * 16),
          metadata_blocks_(blocks_for(layout_.buckets, metadata_threads)),
          page_pool_(size_t(layout_.num_pages) * page_records), free_pages_(layout_.num_pages),
          free_top_(1), side_data_(2 * layout_.buckets * (MaxPages + 2)),
          wave_counts_(layout_.buckets),
          scatter_meta_(layout_.buckets), state_(1), found_(1), leaves_(1)
    {
#ifdef HASHJOIN_CUDA_TEST
        work_grid_cap_ = std::min(work_grid_cap_, grid_limit);
#endif
    }

    template<Mode mode>
    int blocks_per_sm() const
    {
        int blocks;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, bucket_round<mode, MaxPages>, merge_threads<MaxPages>, layout_.shared_bytes()));
        return blocks;
    }

    const Layout &layout() const { return layout_; }

    SearchResult search(Key key, Label target, const LevelEvents *events = nullptr)
    {
        const BucketSide input = build(key, 4, events);
        bucket_round<Mode::Root, MaxPages><<<layout_.buckets, merge_threads<MaxPages>, layout_.shared_bytes()>>>(
            key, layout_.b, layout_.inner_slots, pool(), input, {}, 0, target, {}, nullptr);
        CUDA_CHECK(cudaGetLastError());
        if (events) {
            events->record(6);
        }

        SearchResult result;
        CUDA_CHECK(cudaMemcpy(&result.state, state_.get(), sizeof(result.state), cudaMemcpyDeviceToHost));
        if (events) {
            result.level_ms = events->times();
        }
        return result;
    }

    // False means the recovered tree uses a leaf more than once.
    // Replay assumes each 128-bit label identifies a unique subtree.
    bool recover(Key key, WinningPair root, Proof &proof)
    {
        MatchTargets targets{{root.left, root.right}, 2};
        LeafTargets leaf_targets;
        for (u32 level = 4; level > 0; --level) {
            const BucketSide input = build(key, level - 1, nullptr);
            CUDA_CHECK(cudaMemsetAsync(found_.get(), 0, sizeof(FoundChildren)));
            bucket_round<Mode::MatchTargets, MaxPages><<<layout_.buckets, merge_threads<MaxPages>, layout_.shared_bytes()>>>(
                key, layout_.b, layout_.inner_slots, pool(), input, {}, 0, {}, targets, found_.get());
            CUDA_CHECK(cudaGetLastError());

            FoundChildren children;
            CUDA_CHECK(cudaMemcpy(&children, found_.get(), sizeof(children), cudaMemcpyDeviceToHost));
            auto *next = level == 1 ? leaf_targets.labels : targets.labels;
            for (u32 i = 0; i < targets.count; ++i) {
                if (!children.flags[i]) {
                    SearchState state;
                    CUDA_CHECK(cudaMemcpy(&state, state_.get(), sizeof(state), cudaMemcpyDeviceToHost));
                    const auto failure = graph_failure(state, layout_.max_records);
                    throw std::runtime_error(failure.empty()
                        ? "replay did not find L" + std::to_string(level) + " target " + std::to_string(i)
                        : failure);
                }
                next[2 * i] = children.pairs[i].left;
                next[2 * i + 1] = children.pairs[i].right;
            }
            targets.count *= 2;
        }

        CUDA_CHECK(cudaMemsetAsync(leaves_.get(), 0xff, sizeof(LeafIndices)));
        recover_leaves<<<work_blocks(layout_.leaves), threads>>>(key, layout_.leaves, leaf_targets, leaves_.get());
        CUDA_CHECK(cudaGetLastError());
        LeafIndices result;
        CUDA_CHECK(cudaMemcpy(&result, leaves_.get(), sizeof(result), cudaMemcpyDeviceToHost));
        auto *indices = result.indices;
        if (std::find(indices, indices + HASHJOIN_LEAF_COUNT, UINT_MAX) != indices + HASHJOIN_LEAF_COUNT) {
            throw std::runtime_error("replay did not find all leaf indices");
        }
        return hashjoin_canonicalize_proof(indices, proof.data());
    }

private:
    u32 work_blocks(u32 count) const
    {
        return std::min(blocks_for(count, threads), work_grid_cap_);
    }

    Pool pool() const
    {
        return {page_pool_.get(), free_pages_.get(), free_top_.get(), wave_counts_.get(),
                scatter_meta_.get(), state_.get()};
    }

    BucketSide side(u32 i) const
    {
        const u32 buckets = layout_.buckets;
        auto *base = side_data_.get() + i * buckets * (MaxPages + 2);
        auto *allocated = base + buckets * MaxPages;
        return {base, allocated, allocated + buckets};
    }

    template<Mode mode>
    void scatter_wave(Key key, LeafPrecomp pre, u32 level, BucketSide input, BucketSide output,
                      u32 first, u32 count, Pool memory)
    {
        if (level == 0) {
            generate<mode, MaxPages><<<work_blocks(count), threads>>>(
                key, pre, first, count, 32 - layout_.b + layout_.inner_bits, memory, output);
        } else {
            bucket_round<mode, MaxPages><<<count, merge_threads<MaxPages>, layout_.shared_bytes()>>>(
                key, layout_.b, layout_.inner_slots, memory, input, output, first, {}, {}, nullptr);
        }
    }

    void reset(u32 buckets, BucketSide a, BucketSide b)
    {
        CUDA_CHECK(cudaMemsetAsync(state_.get(), 0, sizeof(SearchState)));
        const u32 reset_blocks = std::min(blocks_for(layout_.num_pages, metadata_threads), work_grid_cap_);
        reset_graph<<<reset_blocks, metadata_threads>>>(pool(), layout_.num_pages, a, b, buckets);
    }

    BucketSide build(Key key, u32 last_level, const LevelEvents *events)
    {
        if (events) {
            events->record(0);
        }
        reset(layout_.buckets, side(0), side(1));
        const LeafPrecomp pre = precompute_leaf(key);
        for (u32 level = 0; level <= last_level; ++level) {
            const BucketSide input = side((level + 1) % 2);
            const BucketSide output = side(level % 2);
            build_level(key, pre, level, input, output, events != nullptr);
            CUDA_CHECK(cudaGetLastError());
            if (events) {
                events->record(level + 1);
            }
        }
        return side(last_level % 2);
    }

    void build_level(Key key, LeafPrecomp pre, u32 level, BucketSide input, BucketSide output, bool track_free_pages)
    {
        const Pool memory = pool();
        const u32 waves = level == 0 ? layout_.leaf_waves : layout_.effective_merge_waves();
        const u32 count = (level == 0 ? layout_.leaves : layout_.buckets) / waves;
        const u32 headroom = level == 0 ? layout_.leaf_headroom : layout_.merge_headroom;
        const u32 expected_arrivals = std::max(1u, (level == 0 ? count : layout_.leaves / waves) / layout_.buckets);
        for (u32 wave = 0; wave < waves; ++wave) {
            check_interrupt();
            const u32 first = wave * count;
            top_up_pages<false, MaxPages><<<metadata_blocks_, metadata_threads>>>(
                memory, output, layout_.buckets, headroom, level, expected_arrivals, track_free_pages, wave == 0);
            scatter_wave<Mode::Scatter>(key, pre, level, input, output, first, count, memory);

            // These kernels exit immediately unless the fast scatter exceeded its reservation.
            rewind_wave<MaxPages><<<metadata_blocks_, metadata_threads>>>(memory, output, layout_.buckets);
            scatter_wave<Mode::Count>(key, pre, level, input, output, first, count, memory);
            top_up_pages<true, MaxPages><<<metadata_blocks_, metadata_threads>>>(
                memory, output, layout_.buckets, 0, level, 0, track_free_pages, false);
            scatter_wave<Mode::RetryScatter>(key, pre, level, input, output, first, count, memory);

            const u32 consumed = level == 0 ? 0 : count;
            const u32 blocks = std::max(1u, blocks_for(consumed, metadata_threads));
            free_wave_pages<<<blocks, metadata_threads>>>(memory, input, first, consumed, level);
        }
        finish_level<MaxPages><<<metadata_blocks_, metadata_threads>>>(memory, output, layout_.buckets, level);
    }

    Layout layout_;
    u32 work_grid_cap_, metadata_blocks_;
    DeviceBuffer<uint4> page_pool_;
    DeviceBuffer<u32> free_pages_;
    DeviceBuffer<int> free_top_;
    DeviceBuffer<u32> side_data_;
    DeviceBuffer<u64> wave_counts_, scatter_meta_;
    DeviceBuffer<SearchState> state_;
    DeviceBuffer<FoundChildren> found_;
    DeviceBuffer<LeafIndices> leaves_;
};

enum class Command { Mine, Bench };

Target power_target(unsigned zeros)
{
    Target target{};
    const unsigned bit = zeros - 1;
    target[bit / 8] = static_cast<uint8_t>(0x80u >> (bit % 8));
    return target;
}

struct Options {
    Command command = Command::Mine;
    u32 inner_bits = 12, duration = 15;
    int device = -1;
    hashjoin_params_t params{HASHJOIN_K, 28};
    uint64_t first = 0, count = 1, extra_bits = 0;
    std::string_view header_hex = "484153484a4f494e";
    std::string_view target_hex;
    std::vector<uint8_t> header;
    Target target{};
    bool no_recover = false;

    bool setup_target()
    {
        if (target_hex.empty()) {
            if (extra_bits > 8u * HASHJOIN_LABEL_BYTES - params.b) {
                return false;
            }
            target = power_target(params.b + static_cast<unsigned>(extra_bits));
            return true;
        }
        return target_hex.size() == 2 * target.size() && decode_hex(target_hex, target.data()) &&
               target > Target{} && target <= power_target(params.b);
    }

    void setup()
    {
        if (count && count - 1 > UINT64_MAX - first) {
            throw std::invalid_argument("nonce range overflows uint64_t");
        }
        if (header_hex.size() % 2 != 0) {
            throw std::invalid_argument("invalid hex header");
        }
        header.resize(header_hex.size() / 2);
        if (!decode_hex(header_hex, header.data())) {
            throw std::invalid_argument("invalid hex header");
        }
        if (!setup_target()) {
            throw std::invalid_argument("invalid target. Supply 1 <= T <= 2^(128 - b) or 0 <= s <= 128 - b");
        }
    }

    KeyBytes derive_key(uint64_t nonce) const
    {
        KeyBytes key;
        hashjoin_derive_key(params, header.data(), header.size(), nonce, key.data());
        return key;
    }

    Key key(uint64_t nonce) const
    {
        Key key;
        hashjoin_key_words(derive_key(nonce).data(), key.word);
        return key;
    }

    Label gpu_target() const
    {
        return {{load32_le(target.data()), load32_le(target.data() + 4),
                 load32_le(target.data() + 8), load32_le(target.data() + 12)}};
    }

    void verify(uint64_t nonce, const Proof &proof) const
    {
        const auto status = hashjoin_verify(params, header.data(), header.size(), nonce,
                                           proof.data(), target.data(), 0, nullptr, nullptr);
        if (status != HASHJOIN_OK) {
            throw std::runtime_error("CPU verification failed for nonce " + std::to_string(nonce)
                                     + " (status " + std::to_string(status) + ")");
        }
    }

private:
    static bool decode_hex(std::string_view hex, uint8_t *out)
    {
        for (size_t i = 0; i < hex.size(); i += 2) {
            const char *digits = hex.data() + i;
            unsigned value;
            const auto result = std::from_chars(digits, digits + 2, value, 16);
            if (result.ec != std::errc{} || result.ptr != digits + 2) {
                return false;
            }
            *out++ = static_cast<uint8_t>(value);
        }
        return true;
    }
};

bool parse_number(std::string_view arg, uint64_t &out)
{
    int base = 10;
    if (arg.size() >= 2 && arg[0] == '0' && (arg[1] == 'x' || arg[1] == 'X')) {
        arg.remove_prefix(2);
        base = 16;
    }
    const auto result = std::from_chars(arg.data(), arg.data() + arg.size(), out, base);
    return result.ec == std::errc{} && result.ptr == arg.data() + arg.size();
}

void check_stdout()
{
    if (std::fflush(stdout) != 0 || std::ferror(stdout)) {
        throw std::runtime_error("could not write to stdout");
    }
}

#ifndef HASHJOIN_CUDA_TEST
constexpr char usage[] =
    "usage: hashjoin-cuda [-b B] [-n N] [-r N] [-H HEX] [-s N | --target HEX]\n"
    "                     [--device INDEX] [--inner-bits N] [--no-recover]\n"
    "       hashjoin-cuda --bench [--duration SECONDS] [--device INDEX] [--inner-bits N]\n"
    "       hashjoin-cuda --list\n"
    "       hashjoin-cuda --help\n\n"
    "options:\n"
    "  -b B                Prefix bits, 10..28 (default 28)\n"
    "  -n N                First nonce, unsigned 64-bit integer (default 0)\n"
    "  -r N                Number of nonces, unsigned 64-bit integer (default 1)\n"
    "  -H HEX              Header bytes in hex (default 484153484a4f494e, empty allowed)\n"
    "  -s N                Extra difficulty bits, 0..128-B (default 0)\n"
    "  --target HEX        Target as 32 hex digits, 1..2^(128-B)\n"
    "  --device INDEX      Zero-based CUDA device (default 0)\n"
    "  --inner-bits N      12 or 13 (default 12). 13 requires B >= 14\n"
    "  --no-recover        Count candidate roots without recovering proofs\n"
    "  --bench             Benchmark b = 27 and b = 28, then b = 28 recovery\n"
    "  --duration SECONDS  Benchmark duration per b in seconds (default 15)\n"
    "  --list              List CUDA devices\n"
    "  --help              Show this help";

bool parse_options(int argc, char **argv, Options &options)
{
    enum {
        B = 1u << 0, Nonce = 1u << 1, Count = 1u << 2, Header = 1u << 3,
        Difficulty = 1u << 4, NoRecover = 1u << 5, Duration = 1u << 6,
        InnerBits = 1u << 7, Bench = 1u << 8, Device = 1u << 9
    };
    constexpr unsigned mining_options = B | Nonce | Count | Header | Difficulty | NoRecover;
    unsigned seen = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        unsigned option;
        if (flag == "-b") option = B;
        else if (flag == "-n") option = Nonce;
        else if (flag == "-r") option = Count;
        else if (flag == "-H") option = Header;
        else if (flag == "-s" || flag == "--target") option = Difficulty;
        else if (flag == "--no-recover") option = NoRecover;
        else if (flag == "--duration") option = Duration;
        else if (flag == "--inner-bits") option = InnerBits;
        else if (flag == "--device") option = Device;
        else if (flag == "--bench") option = Bench;
        else return false;

        if (seen & option) {
            return false;
        }
        seen |= option;
        if (option == Bench) {
            options.command = Command::Bench;
            continue;
        }
        if (option == NoRecover) {
            options.no_recover = true;
            continue;
        }
        if (++i == argc) {
            return false;
        }
        const std::string_view arg = argv[i];
        if (option == Header) {
            options.header_hex = arg;
            continue;
        }
        if (flag == "--target") {
            if (arg.empty()) {
                return false;
            }
            options.target_hex = arg;
            continue;
        }

        uint64_t value;
        if (!parse_number(arg, value)) {
            return false;
        }
        switch (option) {
        case Device:
            if (value > INT_MAX) {
                return false;
            }
            options.device = static_cast<int>(value);
            break;
        case Duration:
            if (value == 0 || value > UINT_MAX) {
                return false;
            }
            options.duration = static_cast<u32>(value);
            break;
        case InnerBits:
            if (value != 12 && value != 13) {
                return false;
            }
            options.inner_bits = static_cast<u32>(value);
            break;
        case B:
            if (value < 10 || value > 28) {
                return false;
            }
            options.params.b = static_cast<uint8_t>(value);
            break;
        case Nonce: options.first = value; break;
        case Count: options.count = value; break;
        case Difficulty: options.extra_bits = value; break;
        default: return false;
        }
    }
    return options.command == Command::Bench ? !(seen & mining_options) : !(seen & Duration);
}

void list_devices()
{
    int count;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp device;
        CUDA_CHECK(cudaGetDeviceProperties(&device, i));
        std::printf("%d: %s sm_%d%d\n", i, device.name, device.major, device.minor);
    }
    check_stdout();
}

void print_hex(const uint8_t *bytes, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        std::printf("%02x", static_cast<unsigned>(bytes[i]));
    }
}

void print_proof(const Options &options, uint64_t nonce, const Proof &proof)
{
    std::printf("b=%u\nheader=", unsigned(options.params.b));
    print_hex(options.header.data(), options.header.size());
    std::printf("\nnonce=%" PRIu64 "\ntarget=", nonce);
    print_hex(options.target.data(), options.target.size());
    std::printf("\nproof=");
    print_hex(proof.data(), proof.size());
    std::printf("\n\n");
    check_stdout();
}

Target label_bytes(uint4 label)
{
    Target bytes;
    store32_le(bytes.data(), label.x);
    store32_le(bytes.data() + 4, label.y);
    store32_le(bytes.data() + 8, label.z);
    store32_le(bytes.data() + 12, label.w);
    return bytes;
}

struct MiningRecovery {
    size_t replayed = 0, proofs = 0, duplicates = 0;
};

template<class MinerType>
MiningRecovery recover_proofs(MinerType &miner, const Options &options, uint64_t nonce,
                              Key key, const SearchState &state)
{
    MiningRecovery result;
    warn_root_overflow(nonce, state);
    KeyBytes key_bytes;
    for (size_t i = 0; i < key_bytes.size() / 4; ++i) {
        store32_le(key_bytes.data() + 4 * i, key.word[i]);
    }

    struct Candidate {
        u32 index;
        Target label;
    };
    std::array<Candidate, max_roots> candidates;
    u32 unique = 0;
    const u32 count = stored_roots(state);
    for (u32 i = 0; i < count; ++i) {
        if (duplicate_root(state, i)) {
            continue;
        }
        check_interrupt();
        const auto &pair = state.roots[i];
        auto &candidate = candidates[unique++];
        candidate.index = i;
        hashjoin_merge(key_bytes.data(), label_bytes(pair.left).data(), label_bytes(pair.right).data(),
                       candidate.label.data());
    }
    std::sort(candidates.begin(), candidates.begin() + unique, [](const Candidate &a, const Candidate &b) {
        const int order = std::memcmp(a.label.data(), b.label.data(), a.label.size());
        return order != 0 ? order < 0 : a.index < b.index;
    });

    for (u32 i = 0; i < unique; ++i) {
        check_interrupt();
        ++result.replayed;
        Proof proof;
        if (!miner.recover(key, state.roots[candidates[i].index], proof)) {
            ++result.duplicates;
            continue;
        }
        options.verify(nonce, proof);
        check_interrupt();
        print_proof(options, nonce, proof);
        ++result.proofs;
    }
    return result;
}

template<u32 MaxPages>
bool mine(const Options &options, const cudaDeviceProp &device)
{
    Miner<MaxPages> miner(Layout(options.params.b, options.inner_bits), device);
    bool complete = true;
    for (uint64_t i = 0; i < options.count && !interrupted_signal(); ++i) {
        const uint64_t nonce = options.first + i;
        const auto begin = Clock::now();
        const auto key = options.key(nonce);
        const auto search = miner.search(key, options.gpu_target());
        if (search.state.failure != Failure::None) {
            const auto failure = graph_failure(search.state, miner.layout().max_records);
            std::fprintf(stderr, "hashjoin-cuda: nonce=%" PRIu64 " skipped: %s\n", nonce, failure.c_str());
            complete = false;
            continue;
        }

        MiningRecovery recovery;
        if (!options.no_recover) {
            if (search.state.root_count > max_roots) {
                complete = false;
            }
            recovery = recover_proofs(miner, options, nonce, key, search.state);
        }

        check_interrupt();
        std::fprintf(stderr, "hashjoin-cuda: nonce=%" PRIu64 " candidate roots=%llu",
                     nonce, search.state.root_count);
        if (!options.no_recover) {
            std::fprintf(stderr, " replayed=%zu proofs=%zu duplicate leaves=%zu",
                         recovery.replayed, recovery.proofs, recovery.duplicates);
        }
        std::fprintf(stderr, " wave retries=%u wall=%.3f ms graph memory=%.3f GiB\n",
                     search.state.retried_waves, 1000.0 * seconds(Clock::now() - begin),
                     double(miner.layout().bytes()) / gib);
        if (options.no_recover) {
            warn_root_overflow(nonce, search.state);
        }
    }
    return complete;
}
#endif

} // namespace

#ifdef HASHJOIN_CUDA_TEST
#include "test_cuda.cuh"
#else

namespace {

struct BenchTotals {
    uint64_t nonces = 0;
    u64 roots = 0, total_records = 0, retries = 0;
    u32 min_free_pages = UINT_MAX;
    std::array<double, 6> level_ms{};

    void add(const SearchResult &search)
    {
        ++nonces;
        roots += search.state.root_count;
        retries += search.state.retried_waves;
        min_free_pages = std::min(min_free_pages, search.state.min_free_pages);
        for (size_t i = 0; i < level_ms.size(); ++i) {
            level_ms[i] += search.level_ms[i];
        }
        for (u64 records : search.state.records) {
            total_records += records;
        }
    }

    template<u32 MaxPages>
    void print(const Layout &layout, int merge_blocks, int root_blocks, double wall_seconds) const
    {
        double gpu_ms = 0;
        for (double ms : level_ms) {
            gpu_ms += ms;
        }
        // Each L0..L4 label is written and read once in the logical traffic
        // model. Pair loads, retries, and metadata use physical bandwidth.
        const double logical_bytes = 2.0 * sizeof(uint4) * total_records;
        const double gb_s = logical_bytes / (gpu_ms * 1.0e6);
        const double g_s = wall_seconds > 0.0 ? double(nonces) / wall_seconds : 0.0;
        std::fprintf(stderr, "hashjoin-cuda: b=%u graphs=%" PRIu64 " elapsed=%.3f s (%.3f G/s), "
                            "%.3f wall ms/graph, %.3f GPU ms/graph, %.3f GiB graph memory, "
                            "%.3f logical GB/s, roots=%llu, wave retries=%llu, "
                            "inner_bits=%u merge_waves=%u block_threads=%u merge_blocks_per_sm=%d "
                            "root_blocks_per_sm=%d min_free_pages=%u\n",
                     layout.b, nonces, wall_seconds, g_s, 1000.0 * wall_seconds / nonces,
                     gpu_ms / nonces, double(layout.bytes()) / gib, gb_s, roots, retries,
                     layout.inner_bits, layout.effective_merge_waves(), merge_threads<MaxPages>,
                     merge_blocks, root_blocks, min_free_pages);
        std::fputs("hashjoin-cuda:", stderr);
        for (size_t i = 0; i < level_ms.size(); ++i) {
            std::fprintf(stderr, " L%zu=%.3f ms", i, level_ms[i] / nonces);
        }
        std::fputc('\n', stderr);
    }
};

template<class MinerType>
void bench_recovery(MinerType &miner, const Options &options)
{
    for (uint64_t nonce = 1; nonce <= 64 && !interrupted_signal(); ++nonce) {
        const Key key = options.key(nonce);
        const auto search = miner.search(key, options.gpu_target());
        require_complete(search.state, miner.layout());
        const auto &state = search.state;
        warn_root_overflow(nonce, state);
        const auto start = Clock::now();
        const u32 count = stored_roots(state);
        for (u32 i = 0; i < count; ++i) {
            if (duplicate_root(state, i)) {
                continue;
            }
            check_interrupt();
            Proof proof;
            if (miner.recover(key, state.roots[i], proof)) {
                const auto recovered = Clock::now();
                options.verify(nonce, proof);
                const auto verified = Clock::now();
                print_proof(options, nonce, proof);
                std::fprintf(stderr, "hashjoin-cuda: b=28 s=0 nonce=%" PRIu64 " recovery=%.6f ms CPU verification=%.6f ms\n",
                             nonce, 1000.0 * seconds(recovered - start),
                             1000.0 * seconds(verified - recovered));
                return;
            }
        }
    }
    if (!interrupted_signal()) {
        throw std::runtime_error("b=28 benchmark found no recoverable proof in 64 nonces");
    }
}

template<u32 MaxPages>
void benchmark(const Options &config, const cudaDeviceProp &device)
{
    for (const u32 b : {27u, 28u}) {
        if (interrupted_signal()) {
            return;
        }
        Options options;
        options.params.b = static_cast<uint8_t>(b);
        options.setup();
        Miner<MaxPages> miner(Layout(b, config.inner_bits), device);
        const int merge_blocks = miner.template blocks_per_sm<Mode::Scatter>();
        const int root_blocks = miner.template blocks_per_sm<Mode::Root>();
        const LevelEvents events;
        uint64_t nonce = 0;
        const auto warmup_start = Clock::now();
        const auto warmup_duration = std::chrono::seconds(std::min(5u, config.duration));
        do {
            const auto warmup = miner.search(options.key(nonce++), options.gpu_target(), &events);
            require_complete(warmup.state, miner.layout());
        } while (!interrupted_signal() && Clock::now() - warmup_start < warmup_duration);
        if (interrupted_signal()) {
            return;
        }

        CUDA_CHECK(cudaDeviceSynchronize());
        BenchTotals totals;
        const auto begin = Clock::now();
        auto end = begin;
        while (!interrupted_signal() && end - begin < std::chrono::seconds(config.duration)) {
            const auto search = miner.search(options.key(nonce++), options.gpu_target(), &events);
            require_complete(search.state, miner.layout());
            totals.add(search);
            end = Clock::now();
        }
        if (interrupted_signal()) {
            return;
        }
        totals.print<MaxPages>(miner.layout(), merge_blocks, root_blocks, seconds(end - begin));

        if (b == 28) {
            bench_recovery(miner, options);
        }
    }
}

bool run(const Options &options, const cudaDeviceProp &device)
{
    const bool wide = options.inner_bits == 13;
    if (options.command == Command::Mine) {
        return wide ? mine<pages_per_bucket_13>(options, device) : mine<pages_per_bucket_12>(options, device);
    }
    if (wide) {
        benchmark<pages_per_bucket_13>(options, device);
    } else {
        benchmark<pages_per_bucket_12>(options, device);
    }
    return true;
}

} // namespace
#endif

int main(int argc, char **argv)
{
    const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
    Options options;
#ifdef HASHJOIN_CUDA_TEST
    constexpr char test_usage[] = "usage: test-cuda [--device INDEX]";
    if (!help) {
        for (int i = 1; i < argc; ++i) {
            uint64_t value;
            if (std::string_view(argv[i]) == "--device" && options.device < 0 &&
                ++i < argc && parse_number(argv[i], value) && value <= INT_MAX) {
                options.device = static_cast<int>(value);
            } else {
                std::fprintf(stderr, "test-cuda: invalid arguments. See --help.\n");
                return 2;
            }
        }
    }
#else
    const bool list = argc == 2 && std::string_view(argv[1]) == "--list";
    if (!help && !list && !parse_options(argc, argv, options)) {
        std::fprintf(stderr, "hashjoin-cuda: invalid or duplicate option. See --help.\n");
        return 2;
    }
#endif

    try {
        if (help) {
#ifdef HASHJOIN_CUDA_TEST
            std::puts(test_usage);
#else
            std::puts(usage);
#endif
            check_stdout();
            return EXIT_SUCCESS;
        }
#ifndef HASHJOIN_CUDA_TEST
        if (list) {
            list_devices();
            return EXIT_SUCCESS;
        }
        if (options.inner_bits == 13 && options.params.b < 14) {
            throw std::invalid_argument("--inner-bits 13 requires b >= 14");
        }
        if (options.command == Command::Mine) {
            options.setup();
            if (!options.count) {
                return EXIT_SUCCESS;
            }
        }
        if (std::signal(SIGINT, request_stop) == SIG_ERR || std::signal(SIGTERM, request_stop) == SIG_ERR) {
            throw std::runtime_error("could not install signal handlers");
        }
#endif
        int device_id = -1;
        if (options.device >= 0) {
            int count;
            CUDA_CHECK(cudaGetDeviceCount(&count));
            if (options.device >= count) {
                throw std::invalid_argument("CUDA device index out of range");
            }
            device_id = options.device;
            CUDA_CHECK(cudaSetDevice(device_id));
        }
        if (device_id < 0) {
            CUDA_CHECK(cudaGetDevice(&device_id));
        }
        cudaDeviceProp device;
        CUDA_CHECK(cudaGetDeviceProperties(&device, device_id));
        CUDA_CHECK(cudaFree(nullptr)); // Initialize the CUDA context before measuring memory.
        std::fprintf(stderr, "%s: device %d %s sm_%d%d\n", program, device_id, device.name, device.major, device.minor);

        check_interrupt();
#ifdef HASHJOIN_CUDA_TEST
        selftest(device);
        return EXIT_SUCCESS;
#else
        const bool complete = run(options, device);
        if (const int signal = interrupted_signal()) {
            return 128 + signal;
        }
        check_stdout();
        return complete ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const Interrupted &interrupted) {
        return 128 + interrupted.signal;
#endif
    } catch (const std::invalid_argument &error) {
        std::fprintf(stderr, "%s: %s\n", program, error.what());
        return 2;
    } catch (const std::exception &error) {
#ifndef HASHJOIN_CUDA_TEST
        if (const int signal = interrupted_signal()) {
            return 128 + signal;
        }
#endif
        std::fprintf(stderr, "%s: %s\n", program, error.what());
        return EXIT_FAILURE;
    }
}
