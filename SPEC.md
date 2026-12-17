# HashJoin Specification

## 1. Parameters

HashJoin uses a perfect binary tree of height `k = 5` (32 leaves) and 128-bit labels (`LABEL_BYTES = 16`).

The prefix length `b` MUST satisfy `10 <= b <= 30`. Production HashJoin fixes `b = 28`. The other values in `10..30` include smaller test graphs and scaled graphs at `b = 29` and `b = 30`.

The graph has `N = 2^(b + 1)` leaves, indexed by `0 <= i < N`.

## 2. Byte and Bit Conventions

`LE32` and `LE64` encode unsigned integers in little-endian byte order. Leaf indices use `LE32`. The nonce uses `LE64`.

Labels are the first 16 raw output bytes of keyed BLAKE3. Concatenate labels in output byte order.

Interpret labels and targets as unsigned 128-bit big-endian integers: bit 0 is the most significant bit of byte 0, so lexicographic byte order matches unsigned integer order.

## 3. Graph Key

Let `H` be an arbitrary byte string of length `>= 0` (typically a serialized block header excluding the nonce and proof). Let `u8` encode an unsigned integer as one byte.

The 32-byte graph key `K` is the first 32 output bytes of standard unkeyed BLAKE3 over the following message, where `"HASHJOIN-KEY"` is 12 ASCII bytes:

```
K = BLAKE3("HASHJOIN-KEY" || u8(k) || u8(b) || u8(LABEL_BYTES) || H || LE64(nonce))
```

Key derivation takes time proportional to the length of `H`. Consensus integrations that require constant-time verification should bound `|H|` (for example, by using a fixed-size block header) or pass a pre-derived `K` to the verifier.

## 4. Label Functions and Target

Define `H_K(m) = BLAKE3_KEYED(K, m)[0:16]`, taking the first 16 raw output bytes of standard keyed BLAKE3 under `K`.

At level 0, leaf `i` has label `H_K(LE32(i))`. At every level from 1 through 5, sibling labels `A` and `B` MUST agree on their first `b` bits (`A >> (128 - b) == B >> (128 - b)`). Their parent label is `H_K(min(A, B) || max(A, B))`. Equal child labels are permitted when their leaves are distinct.

The level 5 root label `L_root` MUST satisfy `L_root < T`, where `0 <= T < 2^128`. Equality fails. `T = 0` admits no proof.

Note (single-compression equivalence): leaf inputs (4 bytes) and merge inputs (32 bytes) each fit in one 64-byte BLAKE3 block. `H_K(m)` equals one 7-round BLAKE3 compression with `K` loaded as 8 little-endian 32-bit words, `m` zero-padded to 64 bytes as 16 little-endian 32-bit words, `counter = 0`, `block_len = 4` (leaf) or `32` (merge), and `flags = KEYED_HASH | CHUNK_START | CHUNK_END | ROOT = 0x1b`, taking the first 16 little-endian bytes of the output words.

Note (expected solution rate): under uniform hashes, each level stays near `2^(b + 1)` entries, giving `E[S] ≈ 2^(b + 1) * T / 2^128` expected solutions per nonce (`~2` at `T = 2^(128 - b)`).

## 5. Canonical Proof and Verification

The proof `P` is 128 bytes encoding 32 leaf indices `i[0..31]` in left-to-right tree order as `LE32`. A proof is valid for `(k, b, H, nonce, T)` if and only if:

1. Every index satisfies `0 <= i[j] < N`.
2. Every internal node (including the root) places the subtree with the smaller minimum leaf index on the left. By induction, each oriented subtree's minimum leaf is its leftmost leaf, so `i[off] < i[off + stride / 2]` for each `stride` in `{2, 4, 8, 16, 32}` and each multiple `off` of `stride` with `0 <= off <= 32 - stride`.
3. All 32 indices are distinct.
4. At levels 1 through 5, every sibling pair agrees on its first `b` bits and its parent label follows Section 4.
5. The level 5 root label satisfies `L_root < T`.

Check length, parameters, range, canonical order, and distinctness before hashing. Derive `K` once or use a pre-derived key. The reference verifier checks subtrees depth-first from leaf pair `start_pair % 16`. It checks that pair after 2 keyed compressions, then checks its sibling pair and reaches their L2 prefix check after 6. The first L3 and L4 prefix checks cover 8 and 16 leaves and take 14 and 30 compressions, respectively. The L5 merge and `L_root < T` check finish the traversal at 63 keyed compressions. When prefix constraints fail on different branches, `start_pair` can change the reported failure level. Proof validity is independent of `start_pair`.

## 6. Proof Identifier (Optional)

`PoW_ID` is an optional 32-byte identifier outside proof validity, computed with standard unkeyed BLAKE3 over the 11-byte ASCII string `"HASHJOIN-ID"`, `K`, and `P`:

```
PoW_ID = BLAKE3("HASHJOIN-ID" || K || P)
```

`PoW_ID` excludes `T`, so the same proof keeps its identifier across nested share targets, and consensus callers must derive `T` independently or commit it in `H`.

## Appendix A. Golden Vector (Normative)

### Production Proof

Parameters: `k = 5`, `b = 28`, 8-byte ASCII header `HASHJOIN`. Byte strings are lowercase hex. `nonce` and `leaf_idx` are decimal.

```
k=5
b=28
header=484153484a4f494e
nonce=2
target=00000010000000000000000000000000
proof=4bb4f60007aeba158690210be10f9815397cf50a00df071612d84b0c8bd2da14fb39d201ffa5ec1a48b3ef0256ba230337505e0953600d17217c1c1cd9089f1f4400c101cfd8880c2bbb4a0437acb40c86c66f09314c36121d375617be470d1837bf9803564de5177e2bb51527da9e168f828206c3e6090d1f8a171c7aee031f
K=b23271068f91bf05281d8547a34f9873f9a89391bf3935e25f6a1a5e974b0415
leaf_idx[0]=16168011
leaf_idx[1]=364555783
leaf[0]=762c7eb2092180b1812e102175e758db
leaf[1]=762c7ebdfb5ddb2ae7f5d4b200fd990c
L1[0]=5d9b4addbbd3e61fda7a3e5e3af910b4
L2[0]=68fe55f983690c63a5e9d0d69545d4f8
L3[0]=35ee7add487457df4d90583772e2ed0f
L4[0]=43cee45b1628767600cd5422df56771e
L4[1]=43cee45c71c7143f2b58542414c1b1ac
root=0000000e3412572252e9f205a472ac22
PoW_ID=d80dd2c50b980e0d5991035c7ae6939948788ace06dfb9adceeee5c5374a15f6
```

Valid for the target above. Target boundary checks for the same header, nonce, and proof:

```
target=0000000e3412572252e9f205a472ac23  (root + 1)  valid
target=0000000e3412572252e9f205a472ac22  (root)      invalid (L_root >= T)
```
