#ifndef HASHJOIN_VULKAN_GRAPH
#define HASHJOIN_VULKAN_GRAPH

#include "abi.h"

layout(local_size_x = WORKGROUP_SIZE) in;

layout(push_constant, std430) uniform Dispatch {
    uvec4 key_lo;
    uvec4 key_hi;
    uvec4 target;
    uint num_pages;
    uint buckets;
    uint inner_slots;
    uint prefix_shift;
    uint bucket_shift;
    uint first;
    uint count;
    uint level;
    uint headroom;
    uint target_count;
} pc;

layout(set = 0, binding = 4, std430) buffer Metadata {
    uvec4 roots[2 * MAX_ROOTS];
    uvec4 targets[LEAF_TARGETS];
    uvec4 children[2 * MATCH_TARGETS];
    uint claimed_roots[MAX_ROOTS];
    uint found_children[MATCH_TARGETS];
    uint indices[LEAF_TARGETS];
    uint records[5];
    uint roots_lo;
    uint roots_hi;
    uint failure;
    uint failure_level;
    uint failure_bucket;
    uint required_records;
    uint retry_wave;
    uint retried_waves;
    uint bad_scatter;
    int free_top;
    uvec2 wave_desc[MAX_BUCKETS];
    uint data[];
} meta;

// Each descriptor word holds a physical page ID and its logical page index.
// An all-ones word has a logical index outside the bucket's directory.
const uint invalid_wave_page = 0xffffffffu;

// After the free stack, each side holds sizes, page counts, and its directory.
// Checkpoints and exact wave counts follow the two sides.
uint size_slot(uint side, uint bucket)
{
    return pc.num_pages + side * pc.buckets * (MAX_PAGES + 2u) + bucket;
}

uint allocated_slot(uint side, uint bucket)
{
    return size_slot(side, bucket) + pc.buckets;
}

uint directory(uint side, uint bucket)
{
    return size_slot(side, 0u) + 2u * pc.buckets + bucket * MAX_PAGES;
}

uint checkpoint_slot(uint bucket)
{
    return pc.num_pages + 2u * pc.buckets * (MAX_PAGES + 2u) + bucket;
}

uint wave_count_slot(uint bucket)
{
    return checkpoint_slot(bucket) + pc.buckets;
}

uint pages_for(uint records)
{
    return (records + PAGE_RECORDS - 1u) / PAGE_RECORDS;
}

void fail_wave(uint failure, uint bucket, uint records)
{
    if (atomicCompSwap(meta.failure, 0u, failure) == 0u) {
        meta.failure_level = pc.level;
        meta.failure_bucket = bucket;
        meta.required_records = records;
    }
}

// Pops and pushes are in separate dispatches. Undo failed pops before the
// next dispatch can inspect free_top.
int pop_page()
{
    const int slot = atomicAdd(meta.free_top, -1) - 1;
    if (slot < 0) {
        atomicAdd(meta.free_top, 1);
        return -1;
    }
    return int(meta.data[slot]);
}

void release_tail(uint side, uint bucket, uint keep)
{
    const uint allocated = allocated_slot(side, bucket);
    const uint old = meta.data[allocated];
    if (old > keep) {
        const uint start = uint(atomicAdd(meta.free_top, int(old - keep)));
        const uint pages = directory(side, bucket);
        for (uint i = keep; i < old; ++i)
            meta.data[start + i - keep] = meta.data[pages + i];
        meta.data[allocated] = keep;
    }
}

#endif
