#ifndef HASHJOIN_VULKAN_CONTEXT_H
#define HASHJOIN_VULKAN_CONTEXT_H

#include <stdint.h>
#include <vulkan/vulkan.h>

#include "abi.h"

#ifdef HASHJOIN_VULKAN_TEST
#define VULKAN_PROGRAM "test-vulkan"
#else
#define VULKAN_PROGRAM "hashjoin-vulkan"
#endif

#define GIB (UINT64_C(1) << 30)
#define SHARED_BYTES ((INNER_SLOTS + MAX_RECORDS / 2 + MAX_PAGES + 1u) * sizeof(uint32_t))

typedef uint32_t Label[4];

typedef struct {
    Label left, right;
} WinningPair;

typedef struct {
    WinningPair roots[MAX_ROOTS];
    Label targets[LEAF_TARGETS];
    Label children[2 * MATCH_TARGETS];
    uint32_t claimed_roots[MAX_ROOTS];
    uint32_t found_children[MATCH_TARGETS];
    uint32_t indices[LEAF_TARGETS];
    uint32_t records[5], roots_lo, roots_hi;
    uint32_t failure, failure_level, failure_bucket, required_records;
    uint32_t retry_wave, retried_waves, bad_scatter;
    int32_t free_top;
} State;

typedef struct {
    uint32_t key[8];
    Label target;
    uint32_t num_pages, buckets, inner_slots, prefix_shift, bucket_shift;
    uint32_t first, count, level, headroom, target_count;
} Push;

enum {
    RESET, TOP_UP, REWIND, FREE_WAVE, FINISH,
    GENERATE_SCATTER, GENERATE_COUNT, GENERATE_RETRY,
    ROUND_SCATTER, ROUND_COUNT, ROUND_RETRY, ROUND_ROOT, ROUND_MATCH,
    ROUND_SCATTER_SUBGROUP, RECOVER, PIPELINE_COUNT, LEVELS = 6, TIMESTAMPS = LEVELS + 1,
    METADATA = SLABS, BINDINGS = SLABS + 1
};

typedef struct {
    VkPhysicalDevice handle;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties memory;
    VkDeviceSize vram, max_allocation;
    uint32_t family, timestamp_bits;
    int subgroup_ballot;
} Device;

typedef struct {
    Device gpu;
    VkInstance instance;
    VkDevice device;
    VkQueue queue;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout pipeline_layout;
    VkPipeline pipeline[PIPELINE_COUNT];
    VkCommandPool command_pool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkQueryPool timestamps;
} Context;

typedef struct {
    VkBuffer handle;
    VkDeviceMemory memory;
    VkDeviceSize size;
    VkMemoryPropertyFlags flags;
} Buffer;

typedef struct {
    VkDeviceSize slab_bytes, metadata_bytes;
} GraphSize;

typedef struct {
    Context *ctx;
    Buffer buffers[BINDINGS], readback;
    VkDeviceSize heap_use[VK_MAX_MEMORY_HEAPS], allocated;
    VkDescriptorPool descriptor_pool;
    VkDescriptorSet descriptors;
    void *mapped;
} GraphBuffers;

static inline uint32_t vulkan_ceil_div(uint32_t count, uint32_t divisor)
{
    return count / divisor + (count % divisor != 0);
}

enum DeviceSelection { DEVICE_ERROR, DEVICE_SELECTED, DEVICE_BAD_INDEX };

enum DeviceSelection vulkan_select_device(Context *ctx, uint32_t device_index, int list, GraphSize size);
int vulkan_init_context(Context *ctx, int no_subgroup);
void vulkan_destroy_context(Context *ctx);

int vulkan_make_graph_buffers(GraphBuffers *storage, Context *ctx, GraphSize size);
void vulkan_destroy_graph_buffers(GraphBuffers *storage);
double vulkan_graph_gib(const GraphBuffers *storage);

void vulkan_transfer_to_compute(VkCommandBuffer cmd);
int vulkan_begin_commands(const GraphBuffers *storage);
int vulkan_end_commands(const GraphBuffers *storage, State *state);
void vulkan_dispatch(Context *ctx, unsigned pipeline, const Push *pc, uint32_t groups);
void vulkan_reset_times(Context *ctx);
void vulkan_write_time(Context *ctx, uint32_t slot);
int vulkan_read_times(const Context *ctx, double ms[LEVELS]);

#endif
