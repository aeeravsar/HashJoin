#pragma once

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "hashjoin-cuda requires CUDA compute capability 8.0 or newer"
#endif

#include "device_hash.cuh"
#include "hashjoin.h"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>

namespace {

using namespace hashjoin_cuda;
using u16 = uint16_t;
using u64 = unsigned long long;  // CUDA's 64-bit atomicAdd operand type.
constexpr u32 page_records = 1024;
constexpr u32 pages_per_bucket_12 = 11;
constexpr u32 pages_per_bucket_13 = 20;
template<u32 MaxPages>
constexpr u32 merge_threads = MaxPages == pages_per_bucket_13 ? 768 : 512;
constexpr u32 desc_page_bits = 20;
constexpr u32 desc_page_mask = (1u << desc_page_bits) - 1u;
constexpr u32 meta_slot_bits = 39;
constexpr u32 meta_logical_shift = meta_slot_bits + desc_page_bits;
constexpr u64 meta_slot_mask = (1ull << meta_slot_bits) - 1;
constexpr u32 max_roots = 64;
constexpr u32 threads = 512;
constexpr u32 metadata_threads = 256;
constexpr u32 lanes = 0xffffffffu;
constexpr u16 end_of_chain = 0xffff;
constexpr size_t gib = size_t{1} << 30;
static_assert(threads % 32 == 0);
static_assert(page_records * pages_per_bucket_13 < end_of_chain);
static_assert(pages_per_bucket_13 < (1u << (64 - meta_logical_shift)));

enum Failure : u32 { None, BucketCapacity, PagePool, Scatter };
enum class Mode { Scatter, Count, RetryScatter, Root, MatchTargets };

struct WinningPair {
    uint4 left, right;
};

struct SearchState {
    u64 records[5];
    u64 root_count;
    u64 required;
    u32 failure;
    u32 failure_level, failure_bucket;
    u32 retry_wave, retried_waves, bad_scatter;
    u32 min_free_pages;
    WinningPair roots[max_roots];
};

struct MatchTargets {
    uint4 labels[16];
    u32 count;
};

struct LeafTargets {
    uint4 labels[HASHJOIN_LEAF_COUNT];
};

struct FoundChildren {
    u32 flags[16];
    WinningPair pairs[16];
};

struct LeafIndices {
    u32 indices[HASHJOIN_LEAF_COUNT];
};

template<u32 MaxPages>
struct Side {
    u32 *dir, *allocated, *sizes;

    __device__ u32 *pages(u32 bucket) const { return dir + bucket * MaxPages; }
};

struct Pool {
    uint4 *records;
    u32 *free_pages;
    int *free_top;
    u64 *wave_counts;
    u64 *bucket_meta;
    SearchState *state;
};

// Page allocation and scatter metadata.
__host__ __device__ constexpr u32 dominant_page(u32 size, u32 allocated, u32 expected_arrivals)
{
    const u32 logical = size / page_records;
    const u32 remaining = page_records - size % page_records;
    return logical + (2u * remaining < expected_arrivals && logical + 1 < allocated);
}

__device__ __forceinline__ void prepare_scatter(Pool pool, u32 bucket, const u32 *pages, u32 allocated, u32 size,
                                               u32 expected_arrivals)
{
    const u32 dominant = dominant_page(size, allocated, expected_arrivals);
    const u32 physical = dominant < allocated ? pages[dominant] : desc_page_mask;
    pool.bucket_meta[bucket] = (u64{dominant} << meta_logical_shift) |
                               (u64{physical} << meta_slot_bits) | size;
}

static_assert(dominant_page(768, 2, 512) == 0);
static_assert(dominant_page(769, 2, 512) == 1);

template<u32 MaxPages>
__device__ __forceinline__ u32 scatter_size(Pool pool, u32 bucket)
{
    constexpr u32 max_records = MaxPages * page_records;
    const u64 count = pool.bucket_meta[bucket] & meta_slot_mask;
    return count < max_records ? static_cast<u32>(count) : max_records;
}

__device__ __forceinline__ uint4 *record_at(uint4 *pool, const u32 *pages, u32 slot)
{
    return pool + pages[slot / page_records] * page_records + slot % page_records;
}

__host__ __device__ __forceinline__ bool equal(uint4 a, uint4 b)
{
    return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

__device__ __forceinline__ u32 pages_for(u32 records)
{
    return (records + page_records - 1) / page_records;
}

template<u32 MaxPages>
__global__ void reset_graph(Pool pool, u32 num_pages, Side<MaxPages> a, Side<MaxPages> b, u32 buckets)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *pool.free_top = static_cast<int>(num_pages);
        pool.state->min_free_pages = num_pages;
    }
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x;
         i < num_pages; i += gridDim.x * blockDim.x) {
        pool.free_pages[i] = i;
        if (i < buckets) {
            a.allocated[i] = a.sizes[i] = 0;
            b.allocated[i] = b.sizes[i] = 0;
        }
    }
}

// Pops and pushes run in separate kernels. Undo an out-of-range decrement
// without waiting for another thread or reading an invalid stack slot.
__device__ int pop_page_slot(Pool pool)
{
    const int slot = atomicSub(pool.free_top, 1) - 1;
    if (slot < 0) {
        atomicAdd(pool.free_top, 1);
        return -1;
    }
    return slot;
}

template<u32 MaxPages>
__device__ void release_tail(Pool pool, Side<MaxPages> side, u32 bucket, u32 keep)
{
    const u32 old = side.allocated[bucket];
    if (old > keep) {
        const int start = atomicAdd(pool.free_top, static_cast<int>(old - keep));
        const u32 *pages = side.pages(bucket);
        for (u32 i = keep; i < old; ++i) {
            pool.free_pages[start + i - keep] = pages[i];
        }
        side.allocated[bucket] = keep;
    }
}

__device__ void fail_wave(SearchState *state, Failure reason, u32 level, u32 bucket, u64 needed)
{
    if (atomicCAS(&state->failure, Failure::None, reason) == Failure::None) {
        state->failure_level = level;
        state->failure_bucket = bucket;
        state->required = needed;
    }
}

template<bool Exact, u32 MaxPages>
__global__ void top_up_pages(Pool pool, Side<MaxPages> output, u32 buckets, u32 headroom, u32 level,
                             u32 expected_arrivals, bool track_free_pages, bool first_wave)
{
    const u32 bucket = blockIdx.x * blockDim.x + threadIdx.x;
    if (bucket >= buckets) {
        return;
    }
    // The exact pass can set failure in this kernel. Finish its allocations
    // before the next kernel observes that status.
    if constexpr (Exact) {
        if (!pool.state->retry_wave) {
            return;
        }
    } else {
        if (pool.state->failure != Failure::None) {
            return;
        }
    }

    constexpr u32 max_records = MaxPages * page_records;
    u32 size = output.sizes[bucket];
    u32 needed;
    if constexpr (Exact) {
        const u64 arrivals = pool.wave_counts[bucket];
        const u64 records = size + arrivals;
        if (records > max_records) {
            fail_wave(pool.state, Failure::BucketCapacity, level, bucket, records);
            return;
        }
        needed = static_cast<u32>(records);
        expected_arrivals = static_cast<u32>(arrivals);
    } else {
        if (!first_wave) {
            size = scatter_size<MaxPages>(pool, bucket);
            output.sizes[bucket] = size;
        }
        needed = min(size + headroom, max_records);
    }

    u32 allocated = output.allocated[bucket];
    const u32 wanted = pages_for(needed);
    u32 *pages = output.pages(bucket);
    u32 min_slot = UINT_MAX;
    while (allocated < wanted) {
        const int slot = pop_page_slot(pool);
        if (slot < 0) {
            if constexpr (Exact) {
                fail_wave(pool.state, Failure::PagePool, level, bucket, needed);
            }
            break;
        }
        pages[allocated++] = pool.free_pages[slot];
        min_slot = static_cast<u32>(slot);
    }
    if (track_free_pages) {
        // Each successful pop returns the free-page count immediately after the pop.
        const u32 active = __activemask();
        const u32 warp_min = __reduce_min_sync(active, min_slot);
        if (warp_min != UINT_MAX && (threadIdx.x & 31) == __ffs(active) - 1u) {
            atomicMin(&pool.state->min_free_pages, warp_min);
        }
    }
    output.allocated[bucket] = allocated;
    prepare_scatter(pool, bucket, pages, allocated, size, expected_arrivals);
}

// Reservations include padding, so the pool can run short of reservations
// even when all live records fit. Roll back only if scatter actually ran out
// of slots. Then count that wave, reserve its exact page demand, and retry it.
template<u32 MaxPages>
__global__ void rewind_wave(Pool pool, Side<MaxPages> output, u32 buckets)
{
    const u32 bucket = blockIdx.x * blockDim.x + threadIdx.x;
    if (bucket < buckets && pool.state->retry_wave) {
        const u32 size = output.sizes[bucket];
        release_tail(pool, output, bucket, pages_for(size));
        pool.wave_counts[bucket] = 0;
    }
}

template<u32 MaxPages>
__global__ void free_wave_pages(Pool pool, Side<MaxPages> input, u32 first, u32 count, u32 level)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        pool.state->retried_waves += pool.state->retry_wave;
        pool.state->retry_wave = 0;
    }
    if (pool.state->bad_scatter) {
        if (i == 0 && pool.state->failure == Failure::None) {
            pool.state->failure = Failure::Scatter;
            pool.state->failure_level = level;
        }
        return;
    }
    if (pool.state->failure != Failure::None) {
        return;
    }
    if (i < count) {
        const u32 bucket = first + i;
        release_tail(pool, input, bucket, 0);
        input.sizes[bucket] = 0;
    }
}

template<u32 MaxPages>
__global__ void finish_level(Pool pool, Side<MaxPages> side, u32 buckets, u32 level)
{
    if (pool.state->failure != Failure::None) {
        return;
    }
    const u32 bucket = blockIdx.x * blockDim.x + threadIdx.x;
    u32 count = 0;
    if (bucket < buckets) {
        count = scatter_size<MaxPages>(pool, bucket);
        side.sizes[bucket] = count;
        release_tail(pool, side, bucket, pages_for(count));
    }
    const u32 warp_records = __reduce_add_sync(lanes, count);
    if ((threadIdx.x & 31) == 0 && warp_records != 0) {
        atomicAdd(&pool.state->records[level], static_cast<u64>(warp_records));
    }
}

// Record stores and scatter reservations.
template<Mode mode, u32 MaxPages>
__device__ __noinline__ void store_output_slow(Pool pool, Side<MaxPages> output, u32 bucket, u32 slot, uint4 label)
{
    constexpr u32 max_records = MaxPages * page_records;
    if (slot < max_records && slot < __ldg(output.allocated + bucket) * page_records) {
        const u32 page = __ldg(output.pages(bucket) + slot / page_records);
        __stcg(pool.records + page * page_records + slot % page_records, label);
    } else {
        if constexpr (mode == Mode::Scatter) {
            atomicExch(&pool.state->retry_wave, 1);
        } else {
            atomicExch(&pool.state->bad_scatter, 1);
        }
    }
}

__device__ __forceinline__ u64 reserve_output(Pool pool, u32 bucket)
{
    return atomicAdd(pool.bucket_meta + bucket, 1ull);
}

template<Mode mode, u32 MaxPages>
__device__ __forceinline__ void finish_emit(Pool pool, Side<MaxPages> output, u32 bucket,
                                           u64 reservation, uint4 label)
{
    constexpr u32 max_records = MaxPages * page_records;
    const u64 absolute_slot = reservation & meta_slot_mask;
    const u32 slot = absolute_slot < max_records ? static_cast<u32>(absolute_slot) : max_records;
    const u32 physical = (reservation >> meta_slot_bits) & desc_page_mask;
    if (slot < max_records && slot / page_records == (reservation >> meta_logical_shift) &&
        physical != desc_page_mask) {
        __stcg(pool.records + physical * page_records + slot % page_records, label);
        return;
    }
    store_output_slow<mode>(pool, output, bucket, slot, label);
}

template<Mode mode, u32 MaxPages>
__device__ __forceinline__ void emit(Pool pool, Side<MaxPages> output, u32 bucket, uint4 label)
{
    if constexpr (mode == Mode::Count) {
        atomicAdd(pool.wave_counts + bucket, 1ull);
    } else {
        const auto reservation = reserve_output(pool, bucket);
        finish_emit<mode>(pool, output, bucket, reservation, label);
    }
}

template<Mode mode>
__device__ __forceinline__ bool skip_wave(const SearchState *state)
{
    if (state->failure != Failure::None) {
        return true;
    }
    if constexpr (mode == Mode::Count || mode == Mode::RetryScatter) {
        return state->retry_wave == 0;
    }
    return false;
}

struct PendingOutput {
    u64 reservation;
    uint4 label;
    u32 bucket;

    template<u32 MaxPages>
    __device__ __forceinline__ void finish(Pool pool, Side<MaxPages> output) const
    {
        finish_emit<Mode::Scatter>(pool, output, bucket, reservation, label);
    }

    __device__ __forceinline__ void reserve(Pool pool, u32 next_bucket, uint4 next_label)
    {
        reservation = reserve_output(pool, next_bucket);
        label = next_label;
        bucket = next_bucket;
    }
};

// L0 leaf generation.
template<Mode mode, u32 MaxPages>
__global__ __launch_bounds__(threads, 2) void generate(const __grid_constant__ Key key,
                                                       const __grid_constant__ LeafPrecomp pre,
                                                       u32 first, u32 count, u32 bucket_shift,
                                                       Pool pool, Side<MaxPages> output)
{
    if (skip_wave<mode>(pool.state)) {
        return;
    }
    const u32 step = gridDim.x * blockDim.x;
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    PendingOutput oldest{}, newest{};
    u32 issued = 0;
    for (; i < count; i += step) {
        const auto label = pack(leaf_fast(key, pre, first + i));
        const u32 bucket = big_endian(label.x) >> bucket_shift;
        if constexpr (mode == Mode::Scatter) {
            // Hash ahead before waiting on the oldest atomic reservation.
            if (issued >= 2) {
                oldest.finish(pool, output);
            }
            oldest = newest;
            newest.reserve(pool, bucket, label);
            ++issued;
        } else {
            emit<mode>(pool, output, bucket, label);
        }
    }
    if constexpr (mode == Mode::Scatter) {
        if (issued >= 2) {
            oldest.finish(pool, output);
        }
        if (issued) {
            newest.finish(pool, output);
        }
    }
}

// L1 through L5 merges and recovery scans.
template<Mode mode, u32 MaxPages>
__global__ __launch_bounds__(merge_threads<MaxPages>, MaxPages == pages_per_bucket_12 ? 2 : 1)
void bucket_round(const __grid_constant__ Key key, u32 b, u32 inner_slots,
                  Pool pool, Side<MaxPages> input, Side<MaxPages> output, u32 first,
                  Label target, const __grid_constant__ MatchTargets targets, FoundChildren *found)
{
    if (skip_wave<mode>(pool.state)) {
        return;
    }

    const u32 bucket = first + blockIdx.x;
    const u32 count = input.sizes[bucket];
    if (count < 2) {
        return;
    }
    const u32 *pages = input.pages(bucket);
    const u32 tid = threadIdx.x;
    __shared__ u32 s_pages[MaxPages];
    __shared__ u32 s_cursor;
    extern __shared__ u32 heads[];
    auto *next = reinterpret_cast<u16 *>(heads + inner_slots);

    if (tid < pages_for(count)) {
        s_pages[tid] = pages[tid];
    }
    if (tid == 0) {
        s_cursor = 0;
    }
    for (u32 i = tid; i < inner_slots; i += merge_threads<MaxPages>) {
        heads[i] = 0xffffffffu;
    }
    __syncthreads();

    for (u32 i = tid; i < count; i += merge_threads<MaxPages>) {
        const u32 word = __ldg(&record_at(pool.records, s_pages, i)->x);
        const u32 slot = (big_endian(word) >> (32 - b)) & (inner_slots - 1);
        next[i] = static_cast<u16>(atomicExch(heads + slot, i));
    }
    __syncthreads();

    const u32 bucket_shift = 32 - b + __ffs(inner_slots) - 1;
    const u32 lane = tid & 31u;
    const u32 lower_mask = (1u << lane) - 1u;
    u32 cur_i = 0;
    u16 cur_j = end_of_chain;
    uint4 cur_a{};
    bool have_a = false;
    PendingOutput pending{};
    bool has_pending = false;
    for (;;) {
        // Reserve a disjoint run of records for the empty lanes, including
        // records whose chains are empty and need another refill.
        for (;;) {
            const u32 need = __ballot_sync(lanes, cur_j == end_of_chain);
            if (!need) {
                break;
            }
            const u32 n = __popc(need);
            u32 base = 0;
            if (lane == 0) {
                base = atomicAdd(&s_cursor, n);
            }
            base = __shfl_sync(lanes, base, 0);
            if (base >= count) {
                break;
            }
            if (cur_j == end_of_chain) {
                const u32 idx = base + __popc(need & lower_mask);
                if (idx < count) {
                    cur_i = idx;
                    cur_j = next[idx];
                    have_a = false;
                }
            }
        }

        if (!__any_sync(lanes, cur_j != end_of_chain)) {
            break;
        }
        if (cur_j == end_of_chain) {
            continue;
        }

        if (!have_a) {
            cur_a = __ldg(record_at(pool.records, s_pages, cur_i));
            have_a = true;
        }
        const uint4 a = cur_a;
        const uint4 other = __ldg(record_at(pool.records, s_pages, cur_j));
        cur_j = next[cur_j];
        const Label merged = merge(key, unpack(a), unpack(other));
        if constexpr (mode == Mode::Root) {
            if (lex_greater(target, merged)) {
                const u64 slot = atomicAdd(&pool.state->root_count, 1ull);
                if (slot < max_roots) {
                    pool.state->roots[slot] = {a, other};
                }
            }
        } else {
            const uint4 result = pack(merged);
            if constexpr (mode == Mode::MatchTargets) {
                for (u32 m = 0; m < targets.count; ++m) {
                    if (equal(result, targets.labels[m]) && atomicCAS(&found->flags[m], 0, 1) == 0) {
                        found->pairs[m] = {a, other};
                    }
                }
            } else if constexpr (mode == Mode::Scatter) {
                if (has_pending) {
                    pending.finish(pool, output);
                }
                pending.reserve(pool, big_endian(result.x) >> bucket_shift, result);
                has_pending = true;
            } else {
                emit<mode>(pool, output, big_endian(result.x) >> bucket_shift, result);
            }
        }
    }
    if constexpr (mode == Mode::Scatter) {
        if (has_pending) {
            pending.finish(pool, output);
        }
    }
}

__global__ void recover_leaves(Key key, u32 count, const __grid_constant__ LeafTargets targets,
                               LeafIndices *found)
{
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x;
         i < count; i += gridDim.x * blockDim.x) {
        const uint4 label = pack(leaf(key, i));
        #pragma unroll
        for (u32 m = 0; m < HASHJOIN_LEAF_COUNT; ++m) {
            if (equal(label, targets.labels[m])) {
                atomicCAS(&found->indices[m], UINT_MAX, i);
            }
        }
    }
}

// Launch configuration and graph memory budget.
void cuda_check(cudaError_t status, const char *call)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
    }
}

#define CUDA_CHECK(call) cuda_check((call), #call)

constexpr u32 blocks_for(u32 count, u32 block_size)
{
    return (count + block_size - 1) / block_size;
}

struct Layout {
    constexpr Layout(u32 bits, u32 requested_inner_bits)
        : b(bits), inner_bits(requested_inner_bits == 13 ? 13 : std::min(12u, b - 2)),
          inner_slots(1u << inner_bits), buckets(1u << (b - inner_bits)),
          leaves(static_cast<u32>(UINT64_C(1) << (b + 1))), max_pages_per_bucket(inner_bits == 13 ? pages_per_bucket_13
                                                                      : pages_per_bucket_12),
          max_records(max_pages_per_bucket * page_records),
          leaf_waves(inner_bits == 13 ? 32 : (b >= 18 ? 16 : 1)),
          merge_waves(inner_bits == 13 ? 32 : 16),
          leaf_headroom(leaf_waves == 1 ? single_wave_headroom() : 704),
          merge_headroom(std::min(max_records, 704 * merge_waves / effective_merge_waves())),
          num_pages(leaves / page_records + 2 * buckets - buckets / 16 + 2048)
    {
        if (b == 28) {
            num_pages += inner_bits == 13 ? 2048 : 1024;
        }
    }

    constexpr u32 single_wave_headroom() const
    {
        // A bucket whose mean is one page can still need more than one page.
        return leaves / buckets < page_records ? page_records : max_records;
    }

    constexpr u32 effective_merge_waves() const { return std::min(merge_waves, buckets); }

    constexpr size_t shared_bytes() const { return inner_slots * sizeof(u32) + max_records * sizeof(u16); }

    constexpr size_t bytes() const
    {
        return size_t(num_pages) * (page_records * sizeof(uint4) + sizeof(u32))
             + size_t(2 * buckets) * (max_pages_per_bucket + 2) * sizeof(u32)
             + size_t(buckets) * 2 * sizeof(u64)
             + sizeof(int) + sizeof(SearchState) + sizeof(FoundChildren) + sizeof(LeafIndices);
    }

    u32 b, inner_bits, inner_slots, buckets, leaves, max_pages_per_bucket, max_records;
    u32 leaf_waves, merge_waves, leaf_headroom, merge_headroom, num_pages;
};

constexpr bool valid_b28_budgets()
{
    for (const u32 inner_bits : {12u, 13u}) {
        const Layout layout(28, inner_bits);
        if (layout.bytes() >= 10 * gib || layout.num_pages >= (1u << desc_page_bits) ||
            size_t(layout.num_pages) * page_records > UINT32_MAX ||
            layout.leaf_headroom > page_records || layout.merge_headroom > page_records) {
            return false;
        }
    }
    return true;
}

static_assert(valid_b28_budgets());

constexpr bool valid_scatter_bounds()
{
    for (u32 b = 10; b <= 28; ++b) {
        for (const u32 inner : {12u, 13u}) {
            if (inner == 13 && b < 14) {
                continue;
            }
            const Layout layout(b, inner);
            const u64 limit = layout.max_records;
            const u64 wave_buckets = layout.buckets / layout.effective_merge_waves();
            const u64 pairs = wave_buckets * limit * (limit - 1) / 2;
            if (pairs >= (1ull << 38) || limit + pairs > meta_slot_mask ||
                layout.num_pages > desc_page_mask) {
                return false;
            }
        }
    }
    return true;
}

static_assert(valid_scatter_bounds());

template<class Kernel>
void set_shared_limit(Kernel kernel, size_t dynamic_bytes)
{
    int device_id, optin_limit;
    CUDA_CHECK(cudaGetDevice(&device_id));
    CUDA_CHECK(cudaDeviceGetAttribute(&optin_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_id));
    cudaFuncAttributes attributes;
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    const size_t shared_total = dynamic_bytes + attributes.sharedSizeBytes;
    if (shared_total > static_cast<size_t>(optin_limit)) {
        throw std::runtime_error("kernel needs " + std::to_string(shared_total) +
                                 " bytes of shared memory per block, device opt-in limit is " +
                                 std::to_string(optin_limit));
    }
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(dynamic_bytes)));
}

} // namespace
