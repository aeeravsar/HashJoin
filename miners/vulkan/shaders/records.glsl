#ifndef HASHJOIN_VULKAN_RECORDS
#define HASHJOIN_VULKAN_RECORDS

#include "graph.glsl"
#include "blake3_common.glsl"

layout(set = 0, binding = 0, std430) buffer Slab0 { uvec4 slab0[]; };
layout(set = 0, binding = 1, std430) buffer Slab1 { uvec4 slab1[]; };
layout(set = 0, binding = 2, std430) buffer Slab2 { uvec4 slab2[]; };
layout(set = 0, binding = 3, std430) buffer Slab3 { uvec4 slab3[]; };

layout(constant_id = 0) const uint mode = SCATTER;

uvec4 load_record(uint page, uint offset)
{
    const uint i = (page >> 2u) * PAGE_RECORDS + offset;
    switch (page & 3u) {
    case 0u: return slab0[i];
    case 1u: return slab1[i];
    case 2u: return slab2[i];
    default: return slab3[i];
    }
}

void store_record(uint page, uint offset, uvec4 value)
{
    const uint i = (page >> 2u) * PAGE_RECORDS + offset;
    switch (page & 3u) {
    case 0u: slab0[i] = value; break;
    case 1u: slab1[i] = value; break;
    case 2u: slab2[i] = value; break;
    default: slab3[i] = value; break;
    }
}

bool skip_wave()
{
    return meta.failure != 0u ||
           ((mode == COUNT || mode == RETRY_SCATTER) && meta.retry_wave == 0u);
}

struct PendingOutput {
    uint bucket;
    uint slot;
    uvec2 desc;
    uvec4 label;
};

const uint no_slot = 0xffffffffu;
const PendingOutput no_output = PendingOutput(0u, no_slot, uvec2(0u), uvec4(0u));

uint output_bucket(uvec4 label)
{
    return big_endian(label.x) >> pc.bucket_shift;
}

PendingOutput reserve_output(uvec4 label)
{
    const uint bucket = output_bucket(label);
    const uvec2 desc = meta.wave_desc[bucket];
    const uint slot = atomicAdd(meta.data[size_slot(pc.level & 1u, bucket)], 1u);
    return PendingOutput(bucket, slot, desc, label);
}

void finish_output(PendingOutput output_record)
{
    const uint slot = output_record.slot;
    if (slot == no_slot)
        return;

    const uint logical = slot / PAGE_RECORDS;
    const uint offset = slot % PAGE_RECORDS;
    const uint entry = (output_record.desc.x >> WAVE_PAGE_BITS) == logical
                     ? output_record.desc.x : output_record.desc.y;
    if (slot < MAX_RECORDS && (entry >> WAVE_PAGE_BITS) == logical) {
        store_record(entry & WAVE_PAGE_MASK, offset, output_record.label);
        return;
    }

    // A wave can cross more pages than the descriptor caches, particularly
    // on exact retry or when all the records fit in a single wave.
    const uint side = pc.level & 1u;
    const uint bucket = output_record.bucket;
    if (slot < MAX_RECORDS && logical < meta.data[allocated_slot(side, bucket)]) {
        const uint page = meta.data[directory(side, bucket) + logical];
        store_record(page, offset, output_record.label);
    } else {
        if (slot >= MAX_RECORDS)
            atomicMin(meta.data[size_slot(side, bucket)], uint(MAX_RECORDS));
        if (mode == SCATTER)
            atomicOr(meta.retry_wave, 1u);
        else
            atomicOr(meta.bad_scatter, 1u);
    }
}

void emit_label(uvec4 label)
{
    if (mode == COUNT) {
        const uint bucket = output_bucket(label);
        const uint slot = wave_count_slot(bucket);
        // MAX_RECORDS + 1 is sufficient to report capacity failure. At most
        // one increment per invocation can be pending at the clamp.
        if (atomicAdd(meta.data[slot], 1u) >= MAX_RECORDS)
            atomicMin(meta.data[slot], uint(MAX_RECORDS + 1));
    } else {
        finish_output(reserve_output(label));
    }
}

#endif
