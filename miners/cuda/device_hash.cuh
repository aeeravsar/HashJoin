#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace hashjoin_cuda {

using u32 = uint32_t;

struct Key {
    u32 word[8];
};

struct LeafPrecomp {
    u32 column[3][4];
};

struct Label {
    u32 word[4];
};

constexpr int label_words = 4;

static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16);

__device__ __forceinline__ Label unpack(uint4 value)
{
    return {{value.x, value.y, value.z, value.w}};
}

__device__ __forceinline__ uint4 pack(const Label &label)
{
    const auto &w = label.word;
    return {w[0], w[1], w[2], w[3]};
}

template<int Bits>
__host__ __device__ __forceinline__ u32 rotate_right(u32 value)
{
#ifdef __CUDA_ARCH__
    return __funnelshift_r(value, value, Bits);
#else
    return (value >> Bits) | (value << (32 - Bits));
#endif
}

__host__ __device__ __forceinline__ void mix(u32 &a, u32 &b, u32 &c, u32 &d, u32 x, u32 y)
{
    a += b + x;
    d = rotate_right<16>(d ^ a);
    c += d;
    b = rotate_right<12>(b ^ c);
    a += b + y;
    d = rotate_right<8>(d ^ a);
    c += d;
    b = rotate_right<7>(b ^ c);
}

// Keyed root output for a single chunk and a single block.
constexpr u32 short_flags = 16 | 8 | 2 | 1;

__host__ __device__ inline LeafPrecomp precompute_leaf(const Key &key)
{
    LeafPrecomp pre{{
        {key.word[1], key.word[5], 0xbb67ae85u, 0},
        {key.word[2], key.word[6], 0x3c6ef372u, 4},
        {key.word[3], key.word[7], 0xa54ff53au, short_flags}
    }};
    for (auto &col : pre.column) {
        mix(col[0], col[1], col[2], col[3], 0, 0);
    }
    return pre;
}

template<unsigned... Schedule>
__device__ __forceinline__ void blake_round(u32 (&v)[16], const u32 (&m)[16])
{
    constexpr unsigned s[] = {Schedule...};
    mix(v[0], v[4], v[ 8], v[12], m[s[0]],  m[s[1]]);
    mix(v[1], v[5], v[ 9], v[13], m[s[2]],  m[s[3]]);
    mix(v[2], v[6], v[10], v[14], m[s[4]],  m[s[5]]);
    mix(v[3], v[7], v[11], v[15], m[s[6]],  m[s[7]]);
    mix(v[0], v[5], v[10], v[15], m[s[8]],  m[s[9]]);
    mix(v[1], v[6], v[11], v[12], m[s[10]], m[s[11]]);
    mix(v[2], v[7], v[ 8], v[13], m[s[12]], m[s[13]]);
    mix(v[3], v[4], v[ 9], v[14], m[s[14]], m[s[15]]);
}

__device__ __forceinline__ void last_six_rounds(u32 (&v)[16], const u32 (&block)[16])
{
    blake_round< 2,  6,  3, 10,  7,  0,  4, 13,  1, 11, 12,  5,  9, 14, 15,  8>(v, block);
    blake_round< 3,  4, 10, 12, 13,  2,  7, 14,  6,  5,  9,  0, 11, 15,  8,  1>(v, block);
    blake_round<10,  7, 12,  9, 14,  3, 13, 15,  4,  0, 11,  2,  5,  8,  1,  6>(v, block);
    blake_round<12, 13,  9, 11, 15, 10, 14,  8,  7,  2,  5,  3,  0,  1,  6,  4>(v, block);
    blake_round< 9, 14, 11,  5,  8, 12, 15,  1, 13,  3,  0, 10,  2,  6,  4,  7>(v, block);
    blake_round<11, 15,  5,  0,  1,  9,  8,  6, 14, 10,  2, 12,  3,  4,  7, 13>(v, block);
}

__device__ __forceinline__ Label keyed_short(const Key &key, const u32 (&block)[16], u32 len)
{
    u32 v[16] = {
        key.word[0], key.word[1], key.word[2], key.word[3],
        key.word[4], key.word[5], key.word[6], key.word[7],
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0, 0, len, short_flags
    };
    blake_round<0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15>(v, block);
    last_six_rounds(v, block);

    return {{v[0] ^ v[8], v[1] ^ v[9], v[2] ^ v[10], v[3] ^ v[11]}};
}

__device__ __forceinline__ Label leaf(const Key &key, u32 index)
{
    const u32 block[16] = {index};
    return keyed_short(key, block, 4);
}

__device__ __forceinline__ Label leaf_fast(const Key &key, const LeafPrecomp &pre, u32 index)
{
    const u32 block[16] = {index};
    u32 v[16] = {
        key.word[0], pre.column[0][0], pre.column[1][0], pre.column[2][0],
        key.word[4], pre.column[0][1], pre.column[1][1], pre.column[2][1],
        0x6a09e667u, pre.column[0][2], pre.column[1][2], pre.column[2][2],
        0, pre.column[0][3], pre.column[1][3], pre.column[2][3]
    };
    mix(v[0], v[4], v[8],  v[12], index, 0);
    mix(v[0], v[5], v[10], v[15], 0, 0);
    mix(v[1], v[6], v[11], v[12], 0, 0);
    mix(v[2], v[7], v[8],  v[13], 0, 0);
    mix(v[3], v[4], v[9],  v[14], 0, 0);
    last_six_rounds(v, block);
    return {{v[0] ^ v[8], v[1] ^ v[9], v[2] ^ v[10], v[3] ^ v[11]}};
}

__device__ __forceinline__ u32 big_endian(u32 x)
{
    return __byte_perm(x, 0, 0x0123);
}

__device__ __forceinline__ bool lex_greater(const Label &a,
                                           const Label &b)
{
    #pragma unroll
    for (int i = 0; i < label_words; ++i) {
        if (a.word[i] != b.word[i]) {
            return big_endian(a.word[i]) > big_endian(b.word[i]);
        }
    }
    return false;
}

__device__ __forceinline__ Label merge_ordered(const Key &key, const Label &a, const Label &b)
{
    const u32 block[16] = {
        a.word[0], a.word[1], a.word[2], a.word[3],
        b.word[0], b.word[1], b.word[2], b.word[3]
    };
    return keyed_short(key, block, 32);
}

__device__ __forceinline__ Label merge(const Key &key, Label a, Label b)
{
    if (lex_greater(a, b)) {
        const auto tmp = a;
        a = b;
        b = tmp;
    }
    return merge_ordered(key, a, b);
}

} // namespace hashjoin_cuda
