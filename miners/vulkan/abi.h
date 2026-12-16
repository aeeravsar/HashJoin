#ifndef HASHJOIN_VULKAN_ABI_H
#define HASHJOIN_VULKAN_ABI_H

/* Shared by the C host and the GLSL shaders. */
#define SLABS 4
#define PAGE_RECORDS 1024
#define MAX_PAGES 11
#define MAX_RECORDS (PAGE_RECORDS * MAX_PAGES)
#define INNER_BITS 12
#define INNER_SLOTS (1 << INNER_BITS)
#define MAX_BUCKETS (1 << (28 - INNER_BITS))
#define WORKGROUP_SIZE 512
#define WAVE_PAGE_BITS 20
#define WAVE_PAGE_MASK ((1u << WAVE_PAGE_BITS) - 1u)
#define MAX_ROOTS 64
#define LEAF_TARGETS 32
#define MATCH_TARGETS (LEAF_TARGETS / 2)

#define SCATTER 0
#define COUNT 1
#define RETRY_SCATTER 2
#define ROOT 3
#define MATCH 4

#define BUCKET_CAPACITY 1
#define PAGE_POOL 2
#define BAD_SCATTER 3

#endif
