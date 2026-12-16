#ifndef HASHJOIN_VULKAN_BLAKE3
#define HASHJOIN_VULKAN_BLAKE3

uint rotr(uint x, uint n)
{
    return (x >> n) | (x << (32u - n));
}

void mix_words(inout uint a, inout uint b, inout uint c, inout uint d, uint x, uint y)
{
    a += b + x;
    d = rotr(d ^ a, 16u);
    c += d;
    b = rotr(b ^ c, 12u);
    a += b + y;
    d = rotr(d ^ a, 8u);
    c += d;
    b = rotr(b ^ c, 7u);
}

void hash_diagonals(inout uint v[16],
                    uint m8, uint m9, uint m10, uint m11,
                    uint m12, uint m13, uint m14, uint m15)
{
    mix_words(v[0], v[5], v[10], v[15], m8,  m9);
    mix_words(v[1], v[6], v[11], v[12], m10, m11);
    mix_words(v[2], v[7], v[8],  v[13], m12, m13);
    mix_words(v[3], v[4], v[9],  v[14], m14, m15);
}

void hash_round(inout uint v[16],
                uint m0, uint m1, uint m2, uint m3, uint m4, uint m5, uint m6, uint m7,
                uint m8, uint m9, uint m10, uint m11, uint m12, uint m13, uint m14, uint m15)
{
    mix_words(v[0], v[4], v[8],  v[12], m0,  m1);
    mix_words(v[1], v[5], v[9],  v[13], m2,  m3);
    mix_words(v[2], v[6], v[10], v[14], m4,  m5);
    mix_words(v[3], v[7], v[11], v[15], m6,  m7);
    hash_diagonals(v, m8, m9, m10, m11, m12, m13, m14, m15);
}

const uint short_flags = 0x1bu; // KEYED_HASH | ROOT | CHUNK_END | CHUNK_START

uvec4 last_six_rounds(inout uint v[16], uint m[16])
{
    hash_round(v, m[2],  m[6],  m[3],  m[10], m[7],  m[0],  m[4],  m[13],
                  m[1],  m[11], m[12], m[5],  m[9],  m[14], m[15], m[8]);
    hash_round(v, m[3],  m[4],  m[10], m[12], m[13], m[2],  m[7],  m[14],
                  m[6],  m[5],  m[9],  m[0],  m[11], m[15], m[8],  m[1]);
    hash_round(v, m[10], m[7],  m[12], m[9],  m[14], m[3],  m[13], m[15],
                  m[4],  m[0],  m[11], m[2],  m[5],  m[8],  m[1],  m[6]);
    hash_round(v, m[12], m[13], m[9],  m[11], m[15], m[10], m[14], m[8],
                  m[7],  m[2],  m[5],  m[3],  m[0],  m[1],  m[6],  m[4]);
    hash_round(v, m[9],  m[14], m[11], m[5],  m[8],  m[12], m[15], m[1],
                  m[13], m[3],  m[0],  m[10], m[2],  m[6],  m[4],  m[7]);
    hash_round(v, m[11], m[15], m[5],  m[0],  m[1],  m[9],  m[8],  m[6],
                  m[14], m[10], m[2],  m[12], m[3],  m[4],  m[7],  m[13]);

    return uvec4(v[0], v[1], v[2], v[3]) ^ uvec4(v[8], v[9], v[10], v[11]);
}

// Single keyed block, first root output block (counter 0).
uvec4 keyed_short(uvec4 key_lo, uvec4 key_hi, uint m[16], uint len)
{
    uint v[16] = uint[16](
        key_lo.x, key_lo.y, key_lo.z, key_lo.w, key_hi.x, key_hi.y, key_hi.z, key_hi.w,
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0u, 0u, len, short_flags);
    hash_round(v, m[0],  m[1],  m[2],  m[3],  m[4],  m[5],  m[6],  m[7],
                  m[8],  m[9],  m[10], m[11], m[12], m[13], m[14], m[15]);
    return last_six_rounds(v, m);
}

struct LeafPrecomp {
    uvec4 c1, c2, c3;
};

LeafPrecomp precompute_leaf(uvec4 key_lo, uvec4 key_hi)
{
    uvec4 c1 = uvec4(key_lo.y, key_hi.y, 0xbb67ae85u, 0u);
    uvec4 c2 = uvec4(key_lo.z, key_hi.z, 0x3c6ef372u, 4u);
    uvec4 c3 = uvec4(key_lo.w, key_hi.w, 0xa54ff53au, short_flags);
    mix_words(c1.x, c1.y, c1.z, c1.w, 0u, 0u);
    mix_words(c2.x, c2.y, c2.z, c2.w, 0u, 0u);
    mix_words(c3.x, c3.y, c3.z, c3.w, 0u, 0u);
    return LeafPrecomp(c1, c2, c3);
}

uvec4 leaf_fast(uint key0, uint key4, LeafPrecomp pre, uint index)
{
    const uint m[16] = uint[16](index, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                               0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    uint v[16] = uint[16](
        key0,        pre.c1.x, pre.c2.x, pre.c3.x,
        key4,        pre.c1.y, pre.c2.y, pre.c3.y,
        0x6a09e667u, pre.c1.z, pre.c2.z, pre.c3.z,
        0u,          pre.c1.w, pre.c2.w, pre.c3.w);
    mix_words(v[0], v[4], v[8], v[12], m[0], m[1]);
    hash_diagonals(v, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    return last_six_rounds(v, m);
}

uvec4 leaf(uvec4 key_lo, uvec4 key_hi, uint index)
{
    const uint m[16] = uint[16](index, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                               0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    return keyed_short(key_lo, key_hi, m, 4u);
}

uint big_endian(uint x)
{
    return (x << 24u) | ((x & 0xff00u) << 8u) | ((x >> 8u) & 0xff00u) | (x >> 24u);
}

bool lex_less(uvec4 a, uvec4 b)
{
    if (a.x != b.x) return big_endian(a.x) < big_endian(b.x);
    if (a.y != b.y) return big_endian(a.y) < big_endian(b.y);
    if (a.z != b.z) return big_endian(a.z) < big_endian(b.z);
    return big_endian(a.w) < big_endian(b.w);
}

uvec4 merge(uvec4 key_lo, uvec4 key_hi, uvec4 a, uvec4 b)
{
    if (lex_less(b, a)) {
        uvec4 temp = a;
        a = b;
        b = temp;
    }
    const uint m[16] = uint[16](
        a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    return keyed_short(key_lo, key_hi, m, 32u);
}

#endif
