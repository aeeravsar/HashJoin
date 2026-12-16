#include "vulkan_context.h"

#include <inttypes.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "build/reset_graph.spv.h"
#include "build/top_up_pages.spv.h"
#include "build/rewind_wave.spv.h"
#include "build/free_wave_pages.spv.h"
#include "build/finish_level.spv.h"
#include "build/generate.spv.h"
#include "build/bucket_round.spv.h"
#include "build/bucket_round_subgroup.spv.h"
#include "build/recover_leaves.spv.h"

typedef char push_abi_check[
    sizeof(Push) == 88 && offsetof(Push, target) == 32 ? 1 : -1];
typedef char state_abi_check[sizeof(State) == 3580 && offsetof(State, free_top) == 3576 ? 1 : -1];

static int vulkan_ok(VkResult result, const char *call)
{
    if (result == VK_SUCCESS)
        return 1;
    fprintf(stderr, VULKAN_PROGRAM ": %s failed (VkResult %d)\n", call, (int)result);
    return 0;
}

#define VULKAN_OK(call) vulkan_ok((call), #call)

static void print_device(FILE *out, const Device *gpu, uint32_t index)
{
    fprintf(out, "%s%" PRIu32 ": %s (vendor ID 0x%04" PRIx32 ") "
                    "Vulkan %u.%u.%u VRAM=%.3f GiB maxComputeSharedMemorySize=%" PRIu32
                    " B maxStorageBufferRange=%" PRIu32 " B\n",
            out == stderr ? VULKAN_PROGRAM ": " : "", index, gpu->props.deviceName, gpu->props.vendorID,
            (unsigned)VK_API_VERSION_MAJOR(gpu->props.apiVersion),
            (unsigned)VK_API_VERSION_MINOR(gpu->props.apiVersion),
            (unsigned)VK_API_VERSION_PATCH(gpu->props.apiVersion), (double)gpu->vram / GIB,
            gpu->props.limits.maxComputeSharedMemorySize, gpu->props.limits.maxStorageBufferRange);
}

static int describe_device(Device *gpu, VkPhysicalDevice handle, int list)
{
    gpu->handle = handle;
    vkGetPhysicalDeviceProperties(handle, &gpu->props);
    vkGetPhysicalDeviceMemoryProperties(handle, &gpu->memory);
    for (uint32_t i = 0; i < gpu->memory.memoryHeapCount; ++i)
        if (gpu->memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            gpu->vram += gpu->memory.memoryHeaps[i].size;

    gpu->family = UINT32_MAX;
    if (list || gpu->props.apiVersion < VK_API_VERSION_1_1)
        return 1;

    VkPhysicalDeviceSubgroupProperties subgroup = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES
    };
    VkPhysicalDeviceMaintenance3Properties maintenance = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES, .pNext = &subgroup
    };
    VkPhysicalDeviceProperties2 properties = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &maintenance
    };
    vkGetPhysicalDeviceProperties2(handle, &properties);
    gpu->max_allocation = maintenance.maxMemoryAllocationSize;
    const VkSubgroupFeatureFlags refill_ops = VK_SUBGROUP_FEATURE_BASIC_BIT |
                                           VK_SUBGROUP_FEATURE_BALLOT_BIT;
    gpu->subgroup_ballot = (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                          (subgroup.supportedOperations & refill_ops) == refill_ops;

    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(handle, &count, NULL);
    if (count == 0)
        return 1;
    VkQueueFamilyProperties *families = calloc(count, sizeof(*families));
    if (families == NULL) {
        fputs(VULKAN_PROGRAM ": cannot allocate queue family list\n", stderr);
        return 0;
    }
    vkGetPhysicalDeviceQueueFamilyProperties(handle, &count, families);
    for (uint32_t i = 0; i < count; ++i) {
        if ((families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && families[i].queueCount) {
            gpu->family = i;
            gpu->timestamp_bits = families[i].timestampValidBits;
            break;
        }
    }
    free(families);
    return 1;
}

static const char *device_limit(const Device *gpu, GraphSize size)
{
    const VkPhysicalDeviceLimits *limits = &gpu->props.limits;
    if (gpu->props.apiVersion < VK_API_VERSION_1_1)
        return "requires Vulkan 1.1";
    if (gpu->family == UINT32_MAX)
        return "requires a compute queue";
    if (limits->maxComputeSharedMemorySize < SHARED_BYTES)
        return "requires 38960 bytes of compute shared memory";
    if (limits->maxComputeWorkGroupInvocations < WORKGROUP_SIZE ||
        limits->maxComputeWorkGroupSize[0] < WORKGROUP_SIZE)
        return "requires 512 compute invocations per workgroup along the x axis";
    if (limits->maxPerStageDescriptorStorageBuffers < BINDINGS ||
        limits->maxDescriptorSetStorageBuffers < BINDINGS)
        return "requires five compute storage buffer bindings";
    if (limits->maxStorageBufferRange < size.slab_bytes ||
        limits->maxStorageBufferRange < size.metadata_bytes)
        return "maxStorageBufferRange is smaller than a graph buffer";
    if (gpu->max_allocation < size.slab_bytes ||
        gpu->max_allocation < size.metadata_bytes)
        return "maxMemoryAllocationSize is smaller than a graph buffer";
    if (gpu->vram < SLABS * size.slab_bytes + size.metadata_bytes)
        return "insufficient device-local memory for the graph";
    return NULL;
}

enum DeviceSelection vulkan_select_device(Context *ctx, uint32_t device_index, int list, GraphSize size)
{
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "hashjoin-vulkan", .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = VK_API_VERSION_1_1
    };
    VkInstanceCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
        .enabledExtensionCount = 0
    };
    VkInstance instance = VK_NULL_HANDLE;
    const VkResult created = vkCreateInstance(&info, NULL, &instance);
    if (created == VK_ERROR_INCOMPATIBLE_DRIVER) {
        fputs(VULKAN_PROGRAM ": no Vulkan 1.1 driver is available\n", stderr);
        return DEVICE_ERROR;
    }
    if (!vulkan_ok(created, "vkCreateInstance"))
        return DEVICE_ERROR;
    ctx->instance = instance;

    uint32_t count = 0;
    VkResult result = vkEnumeratePhysicalDevices(ctx->instance, &count, NULL);
    if (result == VK_ERROR_INITIALIZATION_FAILED || (result == VK_SUCCESS && count == 0)) {
        fputs(VULKAN_PROGRAM ": no Vulkan GPU detected\n", stderr);
        return DEVICE_ERROR;
    }
    if (!vulkan_ok(result, "vkEnumeratePhysicalDevices"))
        return DEVICE_ERROR;
    if (device_index != UINT32_MAX && device_index >= count) {
        fprintf(stderr, VULKAN_PROGRAM ": device index %" PRIu32 " is out of range\n", device_index);
        return DEVICE_BAD_INDEX;
    }

    VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
    if (devices == NULL) {
        fputs(VULKAN_PROGRAM ": cannot allocate device list\n", stderr);
        return DEVICE_ERROR;
    }
    enum DeviceSelection status = DEVICE_ERROR;
    uint32_t selected = UINT32_MAX;
    result = vkEnumeratePhysicalDevices(ctx->instance, &count, devices);
    if (!vulkan_ok(result, "vkEnumeratePhysicalDevices"))
        goto done;
    for (uint32_t i = 0; i < count; ++i) {
        Device gpu = {0};
        if (device_index != UINT32_MAX && device_index != i)
            continue;
        if (!describe_device(&gpu, devices[i], list))
            goto done;
        if (list) {
            print_device(stdout, &gpu, i);
            continue;
        }
        if (gpu.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && device_index == UINT32_MAX)
            continue;
        const char *limit = device_limit(&gpu, size);
        if (limit) {
            print_device(stderr, &gpu, i);
            fprintf(stderr, VULKAN_PROGRAM ": %s (%.3f GiB per slab, %.3f GiB total graph)\n", limit,
                    (double)size.slab_bytes / GIB,
                    (double)(SLABS * size.slab_bytes + size.metadata_bytes) / GIB);
        } else if (selected == UINT32_MAX ||
                   (ctx->gpu.props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
                    gpu.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)) {
            ctx->gpu = gpu;
            selected = i;
        }
    }
    if (list) {
        status = DEVICE_SELECTED;
    } else if (selected != UINT32_MAX) {
        print_device(stderr, &ctx->gpu, selected);
        status = DEVICE_SELECTED;
    } else {
        fputs(VULKAN_PROGRAM ": no suitable Vulkan 1.1 compute device found\n", stderr);
    }
done:
    free(devices);
    return status;
}

static int make_pipelines(Context *ctx, int no_subgroup)
{
    static const struct {
        const uint32_t *code;
        size_t size;
        unsigned first, count;
        int specialize;
        uint32_t modes[5];
    } shaders[] = {
        {reset_graph_spv, sizeof(reset_graph_spv), RESET, 1, 0, {0}},
        {top_up_pages_spv, sizeof(top_up_pages_spv), TOP_UP, 1, 0, {0}},
        {rewind_wave_spv, sizeof(rewind_wave_spv), REWIND, 1, 0, {0}},
        {free_wave_pages_spv, sizeof(free_wave_pages_spv), FREE_WAVE, 1, 0, {0}},
        {finish_level_spv, sizeof(finish_level_spv), FINISH, 1, 0, {0}},
        {generate_spv, sizeof(generate_spv), GENERATE_SCATTER, 3, 1,
         {SCATTER, COUNT, RETRY_SCATTER}},
        {bucket_round_spv, sizeof(bucket_round_spv), ROUND_SCATTER, 5, 1,
         {SCATTER, COUNT, RETRY_SCATTER, ROOT, MATCH}},
        {bucket_round_subgroup_spv, sizeof(bucket_round_subgroup_spv), ROUND_SCATTER_SUBGROUP, 1, 1,
         {SCATTER}},
        {recover_leaves_spv, sizeof(recover_leaves_spv), RECOVER, 1, 0, {0}}
    };
    const VkSpecializationMapEntry entry = {0, 0, sizeof(uint32_t)};
    for (size_t i = 0; i < sizeof(shaders) / sizeof(shaders[0]); ++i) {
        if (shaders[i].first == ROUND_SCATTER_SUBGROUP &&
            (!ctx->gpu.subgroup_ballot || no_subgroup))
            continue;
        VkShaderModule module;
        const VkShaderModuleCreateInfo module_info = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = shaders[i].size, .pCode = shaders[i].code
        };
        if (!VULKAN_OK(vkCreateShaderModule(ctx->device, &module_info, NULL, &module)))
            return 0;
        VkComputePipelineCreateInfo pipes[5];
        VkSpecializationInfo specializations[5];
        for (unsigned j = 0; j < shaders[i].count; ++j) {
            specializations[j] = (VkSpecializationInfo){
                .mapEntryCount = 1, .pMapEntries = &entry,
                .dataSize = sizeof(uint32_t), .pData = &shaders[i].modes[j]
            };
            pipes[j] = (VkComputePipelineCreateInfo){
                .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                .stage = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main",
                    .pSpecializationInfo = shaders[i].specialize ? &specializations[j] : NULL
                },
                .layout = ctx->pipeline_layout
            };
        }
        const VkResult result = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE,
            shaders[i].count, pipes, NULL, ctx->pipeline + shaders[i].first);
        vkDestroyShaderModule(ctx->device, module, NULL);
        if (!vulkan_ok(result, "vkCreateComputePipelines"))
            return 0;
    }
    return 1;
}

int vulkan_init_context(Context *ctx, int no_subgroup)
{
    const float priority = 1.0f;
    const VkDeviceQueueCreateInfo queue = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx->gpu.family, .queueCount = 1, .pQueuePriorities = &priority
    };
    const VkDeviceCreateInfo device = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue, .enabledExtensionCount = 0
    };
    VkDevice dev = VK_NULL_HANDLE;
    if (!VULKAN_OK(vkCreateDevice(ctx->gpu.handle, &device, NULL, &dev)))
        return 0;
    ctx->device = dev;
    vkGetDeviceQueue(ctx->device, ctx->gpu.family, 0, &ctx->queue);

    VkDescriptorSetLayoutBinding bindings[BINDINGS];
    for (uint32_t i = 0; i < BINDINGS; ++i) {
        bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
        };
    }
    const VkDescriptorSetLayoutCreateInfo set_layout = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = BINDINGS, .pBindings = bindings
    };
    const VkPushConstantRange push_range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    if (!VULKAN_OK(vkCreateDescriptorSetLayout(ctx->device, &set_layout, NULL, &dsl)))
        return 0;
    ctx->set_layout = dsl;
    const VkPipelineLayoutCreateInfo pipeline_layout = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
        .pSetLayouts = &ctx->set_layout, .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push_range
    };
    const VkCommandPoolCreateInfo pool = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx->gpu.family
    };
    const VkFenceCreateInfo fence = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkCommandPool cp = VK_NULL_HANDLE;
    if (!VULKAN_OK(vkCreatePipelineLayout(ctx->device, &pipeline_layout, NULL, &pl)))
        return 0;
    ctx->pipeline_layout = pl;
    if (!VULKAN_OK(vkCreateCommandPool(ctx->device, &pool, NULL, &cp)))
        return 0;
    ctx->command_pool = cp;

    const VkCommandBufferAllocateInfo allocation = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = ctx->command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fnc = VK_NULL_HANDLE;
    if (!VULKAN_OK(vkAllocateCommandBuffers(ctx->device, &allocation, &cmd)))
        return 0;
    ctx->cmd = cmd;
    if (!VULKAN_OK(vkCreateFence(ctx->device, &fence, NULL, &fnc)))
        return 0;
    ctx->fence = fnc;
    if (ctx->gpu.timestamp_bits) {
        const VkQueryPoolCreateInfo queries = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = TIMESTAMPS
        };
        VkQueryPool qp = VK_NULL_HANDLE;
        if (!VULKAN_OK(vkCreateQueryPool(ctx->device, &queries, NULL, &qp)))
            return 0;
        ctx->timestamps = qp;
    }
    return make_pipelines(ctx, no_subgroup);
}

void vulkan_destroy_context(Context *ctx)
{
    if (ctx->device) {
        vkDestroyQueryPool(ctx->device, ctx->timestamps, NULL);
        vkDestroyFence(ctx->device, ctx->fence, NULL);
        vkDestroyCommandPool(ctx->device, ctx->command_pool, NULL);
        for (unsigned i = 0; i < PIPELINE_COUNT; ++i)
            vkDestroyPipeline(ctx->device, ctx->pipeline[i], NULL);
        vkDestroyPipelineLayout(ctx->device, ctx->pipeline_layout, NULL);
        vkDestroyDescriptorSetLayout(ctx->device, ctx->set_layout, NULL);
        vkDestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance)
        vkDestroyInstance(ctx->instance, NULL);
}

static int make_buffer(GraphBuffers *storage, Buffer *buffer, VkDeviceSize bytes, VkBufferUsageFlags usage,
                       VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred)
{
    const VkDevice device = storage->ctx->device;
    const Device *gpu = &storage->ctx->gpu;
    const VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes, .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    buffer->size = bytes;
    VkBuffer handle = VK_NULL_HANDLE;
    if (!VULKAN_OK(vkCreateBuffer(device, &info, NULL, &handle)))
        return 0;
    buffer->handle = handle;
    VkMemoryRequirements needs;
    vkGetBufferMemoryRequirements(device, buffer->handle, &needs);
    if (needs.size > gpu->max_allocation) {
        fprintf(stderr, VULKAN_PROGRAM ": buffer allocation needs %" PRIu64
                        " B, maxMemoryAllocationSize=%" PRIu64 " B\n",
                needs.size, gpu->max_allocation);
        return 0;
    }
    if (needs.size >= 10 * GIB - storage->allocated) {
        fputs(VULKAN_PROGRAM ": graph buffer allocations must fit below 10 GiB\n", stderr);
        return 0;
    }

    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < gpu->memory.memoryTypeCount; ++i) {
        const VkMemoryType candidate = gpu->memory.memoryTypes[i];
        const VkDeviceSize available = gpu->memory.memoryHeaps[candidate.heapIndex].size -
                                       storage->heap_use[candidate.heapIndex];
        if (!(needs.memoryTypeBits & (1u << i)) ||
            (candidate.propertyFlags & required) != required || needs.size > available)
            continue;
        if (type == UINT32_MAX)
            type = i;
        if ((candidate.propertyFlags & preferred) == preferred) {
            type = i;
            break;
        }
    }
    if (type == UINT32_MAX) {
        fprintf(stderr, VULKAN_PROGRAM ": no compatible Vulkan memory heap can fit %" PRIu64 " B\n",
                needs.size);
        return 0;
    }

    const VkMemoryDedicatedAllocateInfo dedicated = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .buffer = buffer->handle
    };
    const VkMemoryAllocateInfo allocation = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &dedicated, .allocationSize = needs.size,
        .memoryTypeIndex = type
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (!VULKAN_OK(vkAllocateMemory(device, &allocation, NULL, &mem)))
        return 0;
    buffer->memory = mem;
    if (!VULKAN_OK(vkBindBufferMemory(device, buffer->handle, buffer->memory, 0)))
        return 0;
    const VkMemoryType selected = gpu->memory.memoryTypes[type];
    buffer->flags = selected.propertyFlags;
    storage->heap_use[selected.heapIndex] += needs.size;
    storage->allocated += needs.size;
    return 1;
}

int vulkan_make_graph_buffers(GraphBuffers *storage, Context *ctx, GraphSize size)
{
    storage->ctx = ctx;
    for (unsigned i = 0; i < SLABS; ++i) {
        if (!make_buffer(storage, &storage->buffers[i], size.slab_bytes,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0))
            return 0;
    }
    void *mapped = NULL;
    if (!make_buffer(storage, &storage->buffers[METADATA], size.metadata_bytes,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0) ||
        !make_buffer(storage, &storage->readback, sizeof(State), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ||
        !VULKAN_OK(vkMapMemory(ctx->device, storage->readback.memory, 0, VK_WHOLE_SIZE, 0, &mapped)))
        return 0;
    storage->mapped = mapped;

    const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, BINDINGS};
    const VkDescriptorPoolCreateInfo pool = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
        .poolSizeCount = 1, .pPoolSizes = &pool_size
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    if (!VULKAN_OK(vkCreateDescriptorPool(ctx->device, &pool, NULL, &dpool)))
        return 0;
    storage->descriptor_pool = dpool;
    const VkDescriptorSetAllocateInfo set = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = storage->descriptor_pool,
        .descriptorSetCount = 1, .pSetLayouts = &ctx->set_layout
    };
    if (!VULKAN_OK(vkAllocateDescriptorSets(ctx->device, &set, &storage->descriptors)))
        return 0;
    VkDescriptorBufferInfo buffers[BINDINGS];
    VkWriteDescriptorSet writes[BINDINGS];
    for (uint32_t i = 0; i < BINDINGS; ++i) {
        buffers[i] = (VkDescriptorBufferInfo){storage->buffers[i].handle, 0, storage->buffers[i].size};
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = storage->descriptors,
            .dstBinding = i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &buffers[i]
        };
    }
    vkUpdateDescriptorSets(ctx->device, BINDINGS, writes, 0, NULL);
    return 1;
}

void vulkan_destroy_graph_buffers(GraphBuffers *storage)
{
    if (!storage->ctx || !storage->ctx->device)
        return;
    const VkDevice device = storage->ctx->device;
    vkDestroyDescriptorPool(device, storage->descriptor_pool, NULL);
    if (storage->mapped)
        vkUnmapMemory(device, storage->readback.memory);
    vkDestroyBuffer(device, storage->readback.handle, NULL);
    vkFreeMemory(device, storage->readback.memory, NULL);
    for (unsigned i = 0; i < BINDINGS; ++i) {
        vkDestroyBuffer(device, storage->buffers[i].handle, NULL);
        vkFreeMemory(device, storage->buffers[i].memory, NULL);
    }
}

double vulkan_graph_gib(const GraphBuffers *storage)
{
    return (double)storage->allocated / GIB;
}

static void barrier(VkCommandBuffer cmd, VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                    VkPipelineStageFlags dst_stage, VkAccessFlags dst_access)
{
    const VkMemoryBarrier memory = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = src_access, .dstAccessMask = dst_access
    };
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &memory, 0, NULL, 0, NULL);
}

void vulkan_transfer_to_compute(VkCommandBuffer cmd)
{
    barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

int vulkan_begin_commands(const GraphBuffers *storage)
{
    Context *ctx = storage->ctx;
    const VkCommandBufferBeginInfo info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    if (!VULKAN_OK(vkResetCommandBuffer(ctx->cmd, 0)) || !VULKAN_OK(vkBeginCommandBuffer(ctx->cmd, &info)))
        return 0;
    vkCmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipeline_layout,
                            0, 1, &storage->descriptors, 0, NULL);
    return 1;
}

int vulkan_end_commands(const GraphBuffers *storage, State *state)
{
    Context *ctx = storage->ctx;
    barrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    const VkBufferCopy copy = {.size = sizeof(*state)};
    vkCmdCopyBuffer(ctx->cmd, storage->buffers[METADATA].handle, storage->readback.handle, 1, &copy);
    barrier(ctx->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);

    const VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &ctx->cmd
    };
    if (!VULKAN_OK(vkEndCommandBuffer(ctx->cmd)) ||
        !VULKAN_OK(vkResetFences(ctx->device, 1, &ctx->fence)) ||
        !VULKAN_OK(vkQueueSubmit(ctx->queue, 1, &submit, ctx->fence)))
        return 0;
    if (!VULKAN_OK(vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX))) {
        vulkan_ok(vkDeviceWaitIdle(ctx->device), "vkDeviceWaitIdle");
        return 0;
    }
    if (!(storage->readback.flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        const VkMappedMemoryRange range = {
            .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            .memory = storage->readback.memory, .size = VK_WHOLE_SIZE
        };
        if (!VULKAN_OK(vkInvalidateMappedMemoryRanges(ctx->device, 1, &range)))
            return 0;
    }
    memcpy(state, storage->mapped, sizeof(*state));
    return 1;
}

void vulkan_dispatch(Context *ctx, unsigned pipeline, const Push *pc, uint32_t groups)
{
    // A b=28 root scan has 65536 buckets. Flatten a 2-D grid so it also
    // fits devices with the Vulkan minimum of 65535 workgroups per axis.
    const uint32_t rows = vulkan_ceil_div(groups, ctx->gpu.props.limits.maxComputeWorkGroupCount[0]);
    const uint32_t columns = vulkan_ceil_div(groups, rows);
    vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipeline[pipeline]);
    vkCmdPushConstants(ctx->cmd, ctx->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(*pc), pc);
    vkCmdDispatch(ctx->cmd, columns, rows, 1);
    barrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

void vulkan_reset_times(Context *ctx)
{
    if (ctx->timestamps) {
        vkCmdResetQueryPool(ctx->cmd, ctx->timestamps, 0, TIMESTAMPS);
        vulkan_write_time(ctx, 0);
    }
}

void vulkan_write_time(Context *ctx, uint32_t slot)
{
    if (ctx->timestamps)
        vkCmdWriteTimestamp(ctx->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->timestamps, slot);
}

int vulkan_read_times(const Context *ctx, double ms[LEVELS])
{
    if (!ctx->timestamps)
        return 1;
    uint64_t ticks[TIMESTAMPS];
    if (!VULKAN_OK(vkGetQueryPoolResults(ctx->device, ctx->timestamps, 0, TIMESTAMPS,
                                   sizeof(ticks), ticks, sizeof(ticks[0]), VK_QUERY_RESULT_64_BIT)))
        return 0;
    const uint64_t mask = UINT64_MAX >> (64u - ctx->gpu.timestamp_bits);
    const double tick_ms = ctx->gpu.props.limits.timestampPeriod / 1e6;
    for (unsigned i = 0; i < LEVELS; ++i)
        ms[i] = (double)((ticks[i + 1] - ticks[i]) & mask) * tick_ms;
    return 1;
}
