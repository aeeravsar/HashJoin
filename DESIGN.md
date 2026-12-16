# HashJoin Design

## 1. The Join

HashJoin is a five-stage self-join over a keyed pseudorandom stream. From a 256-bit graph key `K`, stage 0 generates `N = 2^(b + 1)` 128-bit leaf labels `H_K(LE32(i))`. Each join stage partitions its input into `B = 2^b` buckets by the top `b` bits of each label and hashes every unordered colliding pair through keyed BLAKE3:

```
A * B = H_K(min(A, B) || max(A, B))    where A >> (128 - b) == B >> (128 - b)
```

Stages 1 through 4 materialize fresh 128-bit labels for the next join. Stage 5 evaluates colliding level-4 pairs on the fly and emits candidate roots strictly below target `T`. Rehashing colliding pairs into fresh full-width outputs decouples tree depth `k`, collision width `b`, and label width, while keeping all mining state in transient per-nonce lists with no epoch dataset or VM.

A candidate root yields a valid solution when its ancestry forms a perfect binary tree of 32 distinct leaves. Each internal node places the subtree with the smaller minimum leaf index on the left, and the canonical proof serializes the 32 leaf indices from left to right as 128 bytes of `LE32`.

With `B = 2^b` buckets and Poisson mean occupancy `lambda = N / B`, the expected number of unordered pairs per bucket is `E[X(X - 1) / 2] = lambda^2 / 2`. Solving `lambda^2 / 2 = lambda` yields the sole positive fixed point `lambda = 2`, which forces `N = 2B = 2^(b + 1)`. In normalized list size `x_i = M_i / N`, the recurrence is `x_{i + 1} = x_i^2`, with derivative `2` at `x = 1`. That fixed point is unstable: expected list size stays near `N` over five rounds while any shortfall doubles at every level, so solvers must reserve headroom above `N`.

## 2. Parameters

Labels are 128 bits wide, or 16 bytes. Sixteen-byte records match native GPU vector loads and keep two-label merges at 32 bytes. Both 4-byte leaves and 32-byte merges therefore fit inside a single 64-byte BLAKE3 compression block using `flags = 0x1b`, a public 256-bit key `K`, and plain ARX operations. At `b = 28`, 100 suffix bits remain after the bucket prefix, providing 100 bits of difficulty range below `2^(128 - b)` and keeping accidental full-label duplicates within a `2^29` list near `2^-71`. Generic full-label collision resistance is 64 bits.

Tree height is fixed at `k = 5`. A proof carries 32 leaves in 128 bytes, verification takes 63 keyed compressions, nominal search takes `6N` compressions, and the independent-drop exponent is 62. Lowering to `k = 4` cuts proofs to 64 bytes and 31 hashes with `5N` search and drop exponent 30, leaving only two full-width levels above level-1 leaf-pair compression. Raising to `k = 6` doubles proofs to 256 bytes and 127 hashes at the same peak graph memory.

Production HashJoin fixes `b = 28`, where one uncompressed level occupies `8.00 GiB`. That clears 4 GiB memory budgets while fitting demonstrated 12 GiB consumer GPUs. The specification permits `10 <= b <= 30` for testing and scaled graphs; `b = 31` indices still fit `LE32`, though `N = 2^32` requires wider counters and sentinels. On exact finite lists `E[M_1] = N - 1`, and distinct-leaf attrition reduces expected solutions by less than `10^-6` at `b = 28` versus roughly `22%` at `b = 10`.

## 3. Solving in Finite Memory

Double-buffering full levels requires `16 GiB`, and logging 29-bit parent row indices across levels 0 through 4 adds `16.31 GiB`. Practical solvers avoid both costs.

To cut live list memory, split the 28-bit prefix into coarse outer buckets of `2^15` or `2^16` partitions routed to DRAM pages and fine inner buckets of `2^13` or `2^12` slots resolved in shared memory or SRAM. Each outer bucket runs independently in one workgroup without global sorting. Group outer buckets into 16 or 32 waves, returning each consumed input wave's pages to a shared free pool so the output level reuses them on the same pass. Peak graph memory drops from `2.0x` one level to roughly `1.13x`, or `9.04 GiB` with 13 inner bits on GPU and `7.14 GiB` with 100-bit packed suffixes. Each wave reserves speculative headroom pages before scattering; if a wave exceeds its reservation, rewind only that wave, count exact arrivals, reserve exact pages, and scatter it again.

To eliminate parent logs during search, emit only winning level-4 pairs `(A_4, B_4)` whose merge beats `T`. When a candidate qualifies, walk backward from level 4 down to level 1: to resolve `2^(5 - l)` target labels at level `l`, rebuild levels `0` through `l - 1`, match level-`l` merges against the target set to capture their parent pairs, and finally scan level 0 to map the 32 leaf labels back to indices. Replaying `4, 3, 2, 1, 0` materialized levels costs `15N / 6N = 2.5x` the compressions of one search and takes about `2.3x` the measured GPU wall time. At mainnet difficulty, successful searches are rare, so the average replay cost per search is small. Miners with extra recovery memory can shrink this further without touching normal search: keeping 28-bit parent bucket prefixes in a `1.75 GiB` sidecar during recovery drops replay to `9N` on 12 GiB cards, and logging 44-bit bucket-local ancestry for L1 through L3 in `9.125 GiB` during one forward pass drops it to `5N` on 24 GiB cards.

## 4. Memory and Slicing Tradeoffs

One uncompressed level of `2^29` 16-byte labels is `8.000 GiB`, or `8.590 GB` decimal, totaling `85.90 GB` of logical list traffic across five write and read passes. Encoding the 28-bit prefix in bucket position leaves 100-bit suffixes: `6.250 GiB` bare, `6.344 GiB` with unary bucket boundaries, and `7.143 GiB` live under `1.126x` wave recycling. Under Poisson occupancy with mean 2, `1 - e^-2 = 86.47%` of entries land in buckets of size at least 2. Filtering singletons preserves every solution and lowers a packed level to `5.404 GiB` bare, or `6.244 GiB` recycled with histogram metadata, at the cost of two-pass generation totaling `~11N` compressions and histogram sweeps.

Level 0 can regenerate from 29-bit leaf indices in `1.813 GiB` bare. At level 1, an unordered distinct leaf pair has `binom(2^29, 2) ~= 2^57` states, taking 57 bits, or `3.563 GiB` bare and `3.656 GiB` with unary boundaries, at 3 extra compressions per reconstructed record and 6 per L2 pair without reuse. At level 2, direct ranking of four distinct leaves and their three pairings takes `3 * binom(2^29, 4) ~= 2^113`, or 113 bits, which exceeds a 100-bit suffix. Storing indirect pointers into a retained L1 table at ~57 bits, enumerating missing descriptor bits, or entropy-coding sorted suffixes near `100.44` bits per record can still trade compute or retained tables for smaller lists, so `6.25 GiB` and `7.14 GiB` are materialized layout benchmarks.

Because `x_{i + 1} = x_i^2` is unstable, thinning the graph collapses solution yield. Retaining an independent fraction `alpha` of L0 leaves scales yield as `alpha^32` and search hashing as `W(alpha) = N(alpha + alpha^2 + alpha^4 + alpha^8 + alpha^16 + alpha^32)` against `6N`. At 90% leaves, `3.43%` of yield survives for `50.3%` of work, costing `14.64x` hashes per solution; at 80%, `0.079%` survives for `34.1%` of work, costing `430.5x`. Across the `32 + 16 + 8 + 4 + 2 = 62` stored nodes of a proof tree, independent uniform drops of `0.5%` per level lose `26.7%` of solutions and `2%` lose `71.4%`. Occupancy-dependent bucket overflow can lose more because crowded buckets carry `X(X - 1) / 2` pairs.

Under naive depth-first `S`-way prefix slicing across all five stored levels with no retained upstream level, search hashing scales by `(1 + S + S^2 + S^3 + S^4 + S^5) / 6`, giving `10.5x`, `60.7x`, and `227.5x` at `S = 2, 3, 4`, while equal-width logical traffic scales by `(1 + S + S^2 + S^3 + S^4) / 5`, giving `6.2x`, `24.2x`, and `68.2x`. Simultaneous resident-slice buffers tighten this further: holding a `3.656 GiB` L1 table on a 4 GiB die leaves only ~352 MiB. A tightly packed 6 GiB fast-memory die can avoid slicing by holding most of each `6.344 GiB` level and spilling the `0.344 GiB` overflow, roughly `2.22 GB` across L2 through L4, to a backing channel, whereas 4 to 5 GiB dies spill `8 to 20 GB` and stall on cheap backing bandwidth.

## 5. Verification

Verification runs with constant auxiliary memory and zero graph allocation. The caller supplies 128 proof bytes. Before hashing, the verifier checks parameters, index range `0 <= i[j] < N`, canonical subtree order `i[off] < i[off + stride / 2]`, and distinctness of all 32 leaves. It then derives `K` once, checks one caller-selected leaf pair `start_pair` to reject non-colliding input in two keyed compressions, and finishes the remaining 15 leaf pairs, levels 1 through 5, and `L_root < T`. Full verification takes at most 63 keyed compressions, or 64 total compressions for headers up to 41 bytes, 65 for 80-byte headers, and 3 more for optional `PoW_ID`.

Measured single-core latency in portable C99 with no explicit SIMD intrinsics across 20,000 samples of `tests/golden_b28.txt`:

- Threadripper PRO 3955WX: `7.57 us` median, `10.13 us` p99 full verify; `0.58 us` early reject at pair 0
- EPYC 7551P: `11.51 us` median, `14.40 us` p99 full verify; `0.99 us` early reject at pair 0
- Core i5-3320M, ThinkPad X230: `11.24 us` median, `23.70 us` p99 full verify; `0.94 us` early reject at pair 0

Finding one 28-bit leaf collision takes ~20,535 hashes on average, and finding 16 disjoint pairs from one pool takes ~91,971 hashes. Those 16 pairs rearrange into `16! / 2^15 = 638,512,875` canonically ordered fake trees that all pass the leaf check. Randomizing `start_pair` improves early rejection on partially forged proofs, while the 63-compression full-verify ceiling bounds worst-case CPU load; the reference CLI passes `start_pair = 0`. An invalid proof leaves other proofs on the same graph valid, so caching `(H, nonce)` or `K` as invalid would allow block censorship.

The security model treats standard 7-round keyed BLAKE3 as independent uniform 128-bit outputs on distinct inputs. Four-byte leaves and 32-byte merges separate by length, while merge levels share the 32-byte domain. Changing `H` or `nonce` generates an independent graph, canonical ordering removes commutative ambiguity, distinct-leaf checks prevent repeated ancestry, and multiple targets can evaluate one graph for pool shares.

## 6. Benchmarks and Hardware Economics

Measured on the CUDA miner at `b = 28` with full 128-bit labels, zero wave retries, verified `nonce = 2` proofs, and directly sampled sustained board energy:

- RTX 5070, 12 GiB GDDR7, 200 W cap of 250 W default, `--inner-bits 13`: `2.55 G/s`, `391.9 ms/graph`, `9.039 GiB`, `219.2 logical GB/s`, `200.0 W`, `78.6 J/graph`, `894.4 ms` recovery, levels `L0=46.0, L1=72.9, L2=73.1, L3=73.1, L4=73.1, L5=53.7 ms`.
- RTX 4090, 24 GiB GDDR6X, 420 W cap of 450 W default, `--inner-bits 12`: `5.37 G/s`, `186.1 ms/graph`, `9.994 GiB`, `461.6 logical GB/s`, `415.2 W`, `80.8 J/graph`, `423.8 ms` recovery, levels `L0=24.7, L1=34.0, L2=34.5, L3=34.6, L4=34.8, L5=23.4 ms`. With `--inner-bits 13`: `4.72 G/s`, `212.0 ms/graph`, `9.039 GiB`.
- RTX 5090, 32 GiB GDDR7, 600 W default cap, `--inner-bits 12`: `7.08 G/s`, `141.2 ms/graph`, `9.994 GiB`, `608.2 logical GB/s`, `599.4 W`, `84.9 J/graph`, `319.0 ms` recovery, levels `L0=18.5, L1=25.7, L2=26.4, L3=26.5, L4=26.4, L5=17.7 ms`. With `--inner-bits 13`: `6.52 G/s`, `153.3 ms/graph`, `9.039 GiB`.

`L1` through `L4` track within ~3% on all three cards. The reference layouts use `9.04` to `9.99 GiB` of graph memory, making 12 GiB the smallest demonstrated GPU, though packed layouts could fit less.

Our ASIC sensitivity model calibrates logic and memory amplification from a synthesized 7-stage Verilog BLAKE3 merge unit at 136k NAND2 equivalents and ~30.9k transitions per merge, showing hashing silicon is tiny next to DRAM I/O, together with RTX 4090 Nsight Compute counters measuring `1.19x` DRAM read amplification, `3.69x` L2 amplification, and `33.9%` long-scoreboard stalls versus `12.8%` math-pipe stalls. The baseline scenario evaluates `k = 5, b = 28`, `T = 2^(128 - b - s)` at `s = 8`, 60-second blocks, and retail GPU prices of $549, $1,600, and $2,000.

Under central assumptions using 2 GiB 32-bit GDDR7 chips at 32 Gbps per pin, a 16-device 32 GiB GDDR7 board delivers `2,048 GB/s` for `$775`, giving `2.64 GB/s/$` peak and `1.85 GB/s/$` usable. The board buys 32 GiB to get a 512-bit bus around its `7.143 GiB` working set. A 2-stack HBM3E board with `44.7 GiB` and `2,400 GB/s` at `$2,219` gives `1.08 GB/s/$` peak and `0.81 GB/s/$` usable, and 3D WoW DRAM with `32 GiB` and `3,200 GB/s` at `$2,476` gives `1.29 GB/s/$` peak and `0.97 GB/s/$` usable. Because HashJoin scales across independent ~7 GiB solvers, commodity GDDR7 leads on purchase price. Combining scattered outer-bucket writes into 256 to 512 B bursts inside 8 to 16 MiB of on-chip SRAM keeps GDDR7 row-activation throughput well above its pin limit and well clear of the ~31% to 44% utilization crossover where HBM3E catches up on bandwidth per dollar.

Modeled accepted blocks/s/$ versus RTX 5070, 4090, and 5090:

- GDDR7, `a1+l0`: `6.21x / 8.53x / 8.07x`, ranging from `3.44x to 4.72x` adverse to `13.02x to 17.88x` favorable
- GDDR6, `a1+l0+l1`: `4.74x / 6.51x / 6.16x`
- HBM3E, `a1+l0`: `2.72x / 3.73x / 3.53x`, ranging `1.30x to 7.43x`
- 3D WoW DRAM, `a1`: `2.79x / 3.83x / 3.63x`, ranging `0.92x to 10.91x`

Stacked memory wins on power: `4.61 J/graph` for HBM3E and `4.17 J/graph` for WoW `a1`, versus `10.38 J/graph` for GDDR7 `a1+l0` at 15 pJ/bit, `4.84 to 7.65 J/graph` at 4.5 to 10 pJ/bit, and `78.6 to 84.9 J/graph` on the reference GPUs. Over a 2-year lifetime, CapEx dominates. At `$0.05/kWh`, total cost per million graphs is `$0.71` for GDDR7, split `$0.57` CapEx and `$0.14` power, versus `$1.36` for HBM3E at `$1.30` plus `$0.06`, and `$1.32` for WoW DRAM. At `$0.15/kWh`, GDDR7 is `$1.00` versus `$1.49` for HBM3E; HBM3E takes `18.2` years at `$0.05/kWh` and `6.1` years at `$0.15/kWh` to break even.

Three model assumptions carry the most sensitivity: whole-search stage overlap versus sequential stages, which adds 11% to 22% ASIC search latency; constant non-memory board cost from 192-bit to 512-bit buses, which omits PHY and routing growth; and sustained controller utilization on 100-bit packed scattered writes. On GPUs, L0 leaf replay, suffix packing, SoA key planes, shared-memory write combining, and SM undervolting with raised memory clocks remain open headroom.

## 7. Consensus Integration

Canonical tree orientation removes the `2^31` left/right encodings of one tree, while one graph can still have multiple distinct solutions: `P(S >= 2) = 1 - e^-mu * (1 + mu)` for `mu = N * T / 2^128`, or 59.4% at `s = 0`. A chain should bind network domain separation in `H`, commit block ID to `P` via `PoW_ID`, and award chainwork once per accepted block. Mining throughput is measured in graphs per second, `G/s`. Expected solutions per second are `G/s * mu`, and expected winning graphs per second are `G/s * (1 - e^-mu)`, which converge to `G/s * N * T / 2^128` at hard targets where relative work scales as `2^128 / T` and expected searches per block approach `2^128 / (N * T)`. `SPEC.md` permits `0 <= T < 2^128`, while all miners restrict `1 <= T <= 2^(128 - b)`.

Competing-block arrivals during replay recovery follow `1 - e^(-r / tau)`: `0.53% to 1.48%` at 60-second blocks versus `3.14% to 8.56%` at 10-second blocks, favoring intervals of 60 seconds or more. At `s = 8`, replay adds ~1.8% GPU time; easy pool shares at `s = 4` add ~28.5% and favor ancestry-storing ASICs, where `16.31 GiB` of dense ancestry plus `7.14 GiB` of packed lists fit a 32 GiB board at `23.46 GiB`. Pool miners should broadcast network-qualified blocks before recovering shares.

During initial block download, 1,000,000 proofs take ~7.6 s of single-core verify CPU time at the Threadripper median, plus 128 MB of proof bytes excluding header parsing and chain state, with no epoch state to build or store.

## 8. Open Questions

Nonuniform and hybrid solvers using adaptive pruning, sparse checkpointing, early abandonment, or specialized ancestry have not been ruled out and could shift solutions per dollar or joule. Sustained DRAM bandwidth on scattered 100-bit packed writes at multi-TB/s scale depends on real controller and routing silicon. If high-capacity stacked memory eventually commoditizes, raising `b` would require a hard fork and target renormalization.
