# HashJoin Design

## 1. The Join

HashJoin is a five-stage self-join over a keyed pseudorandom stream. From a 256-bit graph key `K`, stage 0 generates `N = 2^(b + 1)` 128-bit leaf labels `H_K(LE32(i))`. Each join stage partitions its input into `B = 2^b` buckets by the top `b` bits of each label and hashes every unordered colliding pair through keyed BLAKE3:

```
A * B = H_K(min(A, B) || max(A, B))    where A >> (128 - b) == B >> (128 - b)
```

Stages 1 through 4 materialize fresh 128-bit labels for the next join. Stage 5 evaluates colliding level-4 pairs on the fly and emits candidate roots strictly below target `T`. Tree depth `k`, collision width `b`, and label width are independent parameters. Mining state lives in transient per-nonce lists.

A candidate root yields a valid solution when its ancestry forms a perfect binary tree of 32 distinct leaves. Each internal node places the subtree with the smaller minimum leaf index on the left, and the canonical proof serializes the 32 leaf indices from left to right as 128 bytes of `LE32`.

Wagner's generalized birthday algorithm reduces collision lists in a binary tree and sizes the lists to stay roughly constant through the rounds. Algorithm-bound Equihash adds canonical subtree order and proves the joins with distinct leaf indices in a compact proof that a verifier can check without the lists. HashJoin departs from these predecessors by applying a full-width nonlinear keyed BLAKE3 rehash at every merge. [Wagner (2002)](https://people.eecs.berkeley.edu/~daw/papers/genbday.html), [Biryukov and Khovratovich (2016)](https://www.ndss-symposium.org/wp-content/uploads/2017/09/equihash-asymmetric-proof-of-work-based-generalized-birthday-problem.pdf).

With `B = 2^b` buckets and Poisson mean occupancy `lambda = N / B`, the expected number of unordered pairs per bucket is `E[X(X - 1) / 2] = lambda^2 / 2`. Solving `lambda^2 / 2 = lambda` yields the sole positive fixed point `lambda = 2`, which forces `N = 2B = 2^(b + 1)`. In normalized list size `x_i = M_i / N`, the recurrence is `x_{i + 1} = x_i^2`, with derivative `2` at `x = 1`. That fixed point is unstable: expected list size stays near `N` over five rounds while small relative shortfalls approximately double at every level, so solvers must reserve headroom above `N`.

## 2. Parameters

Labels are 128 bits wide, or 16 bytes. Sixteen-byte records match native GPU vector loads and keep two-label merges at 32 bytes. Both 4-byte leaves and 32-byte merges therefore fit inside a single 64-byte BLAKE3 compression block using `flags = 0x1b`, a public 256-bit key `K`, and plain ARX operations. At `b = 28`, 100 suffix bits remain after the bucket prefix, providing 100 bits of difficulty range below `2^(128 - b)` and keeping accidental full-label duplicates within a `2^29` list near `2^-71`. Generic full-label collision resistance is 64 bits.

Tree height is fixed at `k = 5`. A proof carries 32 leaves in 128 bytes, verification takes 63 keyed compressions, nominal search takes `6N` compressions, and the independent-drop exponent is 62. Lowering to `k = 4` cuts proofs to 64 bytes and 31 hashes with `5N` search and drop exponent 30, leaving only two full-width levels above level-1 leaf-pair compression. Raising to `k = 6` doubles proofs to 256 bytes and 127 hashes at the same peak graph memory.

Production HashJoin fixes `b = 28`. An uncompressed level occupies `8.00 GiB`, and the reference layout fits the demonstrated 12 GiB consumer GPUs. The sub-4 GiB schedule in Section 4 pays steep bandwidth and hashing costs per unit of yield. The specification permits `10 <= b <= 30` for testing and scaled graphs. At `b = 31` indices still fit `LE32`, though `N = 2^32` requires wider counters and sentinels. On exact finite lists `E[M_1] = N - 1`. Distinct-leaf attrition reduces expected solutions by less than `10^-6` at `b = 28` and roughly `22%` at `b = 10`.

Linearizing `x_{i + 1} = x_i^2` around list size `N` gives `V_(i + 1) ~= 4 V_i + N`, with `V_0 = 0`. Thus `V_i ~= N(4^i - 1) / 3`, and `V_5 ~= 341 N`. The relative standard deviation at L5 is `0.08%` at `b = 28`, supporting the production Poisson approximation. At `b = 10` it is `40.8%`, so small graphs are poor proxies for production statistics.

## 3. Solving in Finite Memory

Double-buffering full levels requires `16 GiB`, and logging 29-bit parent row indices across levels 0 through 4 adds `16.31 GiB`. Practical solvers avoid both costs.

To cut live list memory, route records to `2^15` or `2^16` coarse outer buckets in DRAM pages. A workgroup handles each outer bucket and resolves the remaining `2^13` or `2^12` inner slots in shared memory or SRAM. Group outer buckets into 16 or 32 waves. Returning each consumed wave's input pages to a shared pool lets the output level reuse them on the same pass. Each wave reserves headroom before scattering. If it exceeds its reservation, rewind that wave, count exact arrivals, reserve exact pages, and scatter again.

The outer bucket position encodes only 15 or 16 of the 28 prefix bits. Coarse-routed records therefore need 113 or 112 bits, or `7.063` or `7.000 GiB` bare per level, respectively. With `1.126x` wave recycling they need `7.952` or `7.882 GiB` live. Packing to 100-bit suffixes requires fine buckets whose positions encode all 28 bits. That layout takes `6.250 GiB` bare and `7.143 GiB` recycled with bucket boundaries. The `1.126x` factor is an allocator assumption. Measured CUDA graph memory with 128-bit records is `1.130x` one level at `--inner-bits 13` and `1.249x` at `--inner-bits 12`.

To eliminate parent logs during search, store only winning level-4 pairs `(A_4, B_4)` whose merge beats `T`. For each candidate, walk backward from level 4 to level 1. To resolve `2^(5 - l)` target labels at level `l`, rebuild levels `0` through `l - 1` and match level-`l` merges against the targets to capture their child pairs. Finally, scan level 0 to map the 32 leaf labels back to indices. Label-matched replay assumes one subtree per label and can miss solutions if distinct subtrees have equal labels, although the probability of an accidental collision among `6N` labels at `b = 28` is `~1.5e-20`.

Replaying `4, 3, 2, 1, 0` materialized levels costs `15N / 6N = 2.5x` the compressions of one search and takes about `2.3x` the measured GPU wall time. At hard network targets, successful searches are rare, so the average replay cost per search is small. Extra recovery memory can cut replay without changing search. Keeping 28-bit parent bucket prefixes in a `1.75 GiB` sidecar during recovery drops replay to `9N` on 12 GiB cards. Logging 44-bit bucket-local ancestry for L1 through L3 in `9.125 GiB` during one forward pass drops it to `5N` on 24 GiB cards.

## 4. Memory and Slicing Tradeoffs

Five write and read passes over full uncompressed levels move `85.90 GB` of logical list traffic. Fine-bucket 100-bit suffixes move `67.11 GB`. Full coarse-routed levels move `75.16 GB` at 112 bits per record and `75.83 GB` at 113 bits. With 16 outer routing bits, compact L0 uses 41-bit L0 records and 112-bit L1 through L4 records for `65.63 GB`. Compact L0 and L1 uses 41-bit L0, 69-bit L1, and 112-bit L2 through L4 records for `59.86 GB`.

A fine-bucket level takes `6.250 GiB` bare, `6.344 GiB` with unary bucket boundaries, and `7.143 GiB` under `1.126x` wave recycling. Under Poisson occupancy with mean 2, `1 - e^-2 = 86.47%` of records land in buckets of size at least 2. Filtering singletons preserves every solution and lowers a packed level to `5.404 GiB` bare, or `6.244 GiB` recycled with histogram metadata. Two-pass generation costs `~11N` compressions plus histogram sweeps.

Level 0 can regenerate from 29-bit leaf indices in `1.813 GiB` bare. At level 1, an unordered distinct leaf pair has `binom(2^29, 2) ~= 2^57` states, taking 57 bits, or `3.563 GiB` bare and `3.656 GiB` with unary boundaries, at 3 extra compressions per reconstructed record and 6 per L2 pair without reuse. At level 2, direct ranking of four distinct leaves and their three pairings takes `3 * binom(2^29, 4) ~= 2^113`, or 113 bits, which exceeds a 100-bit suffix. Storing indirect pointers into a retained L1 table at ~57 bits, enumerating missing descriptor bits, or entropy-coding sorted suffixes near `100.44` bits per record can still trade compute or retained tables for smaller lists, so `6.25 GiB` and `7.14 GiB` are materialized layout benchmarks.

Retaining an independent fraction `alpha` of L0 leaves scales yield as `alpha^32`. Search hashing becomes `N(alpha + alpha^2 + alpha^4 + alpha^8 + alpha^16 + alpha^32)` against `6N`. Keeping 90% of leaves costs `14.64x` hashes per expected solution, and keeping 80% costs `430.5x`. Across the 62 stored nodes of a proof tree, independent uniform drops of `0.5%` per level lose `26.7%` of solutions, and drops of `2%` lose `71.4%`. Overflow in crowded buckets can lose more because those buckets carry more pairs per record.

Naive `S`-way prefix slicing across all five stored levels retains no upstream level. Hashing scales by `(1 + S + S^2 + S^3 + S^4 + S^5) / 6`. Equal-width list traffic scales by `(1 + S + S^2 + S^3 + S^4) / 5`. At `S = 2, 3, 4`, hashing rises to `10.5x`, `60.7x`, and `227.5x`, and traffic rises to `6.2x`, `24.2x`, and `68.2x`. Keeping a `3.656 GiB` L1 table on a 4 GiB die leaves about `352 MiB` for other buffers. With 6 GiB of fast memory, spilling just the `0.344 GiB` excess of each `6.344 GiB` fine-bucket level would move about `2.21 GB` across L2 through L4, before allocator overhead. Uniform thinning and naive slicing do not bound occupancy-prioritized solvers.

In a `Poisson(2)` bucket of occupancy `X`, each stored record accounts for `(X - 1) / 2` pairs. Buckets with `X >= 3` hold `59.40%` of records and `86.47%` of pairs. Keeping whole buckets in descending occupancy order up to `50%` of the records preserves `77.07%` of immediate pairs, versus `25%` under uniform thinning.

An analytical schedule stores 29-bit L0 indices plus routing bits, singleton-filtered 57-bit L1 pairs plus routing bits, and caps both L2 and L3 at `0.5 N` records by occupancy. Peak storage is about `3.9 to 4.0 GiB`, subject to allocator overhead and histogramming. The schedule preserves `29.28%` of nominal root-candidate yield. A direct multinomial simulation at `N = 2^29` gave `29.29%`.

Each attempted graph costs `~14.56 N` compressions. Under 16-bit outer routing (41-bit L0, 69-bit singleton-filtered L1, and 112-bit L2 through L4, with two reads and one write on the three histogrammed inputs L0 through L2 and one write and one read on L3 and L4), bare idealized list traffic is `47.19 GB`. Matching the yield of one nominal full graph takes `8.29x` the hashing and `161.18 GB` of traffic, or `161.18 / mu` GB per expected solution before histogram traffic and controller amplification. Here `mu = N * T / 2^128` is the nominal expected yield at target `T`. The traffic per equivalent graph is `2.14x` that of full 112-bit coarse lists (`75.16 GB`), `2.46x` that of compact L0 (`65.63 GB`), and `2.69x` that of compact L0 and L1 (`59.86 GB`). To compete with full-memory commodity DRAM, this constrained schedule has to overcome more than twice the bandwidth per unit of yield and about `8.3x` the hashing.

## 5. Verification

Verification runs with constant auxiliary memory and zero graph allocation. The caller supplies 128 proof bytes. Before hashing, the verifier checks parameters, index range `0 <= i[j] < N`, canonical subtree order `i[off] < i[off + stride / 2]`, and distinctness of all 32 leaves. It derives `K` once or accepts a pre-derived key, then checks subtrees depth-first from leaf pair `start_pair % 16`. A bad first pair costs 2 keyed compressions. The first L2 prefix check costs 6 compressions, the first L3 check costs 14, and the first L4 check costs 30. With the L5 merge and `L_root < T` check, the worst case is 63 keyed compressions. The first failing prefix level is traversal-dependent when several constraints fail. Proof validity is independent of the starting pair.

Total verification work is `Theta(|H|) + O(63)` when the verifier derives `K`. Consensus callers must bound `|H|` for constant-time verification or supply a pre-derived `K`. Full verification takes 64 compressions for headers up to 41 bytes or 65 for 80-byte headers. Computing the optional `PoW_ID` takes 3 more.

These single-core latencies were measured on the prior breadth-first portable C99 verifier with no explicit SIMD intrinsics, across 20,000 samples of `tests/golden_b28.txt`. Both traversals use 63 compressions for a full tree and 2 for a rejection at the first pair.

- Threadripper PRO 3955WX, `7.57 us` median and `10.13 us` p99 full verify, `0.58 us` early reject at pair 0.
- EPYC 7551P, `11.51 us` median and `14.40 us` p99 full verify, `0.99 us` early reject at pair 0.
- Core i5-3320M (ThinkPad X230), `11.24 us` median and `23.70 us` p99 full verify, `0.94 us` early reject at pair 0.

Finding one 28-bit leaf collision takes about 20,535 hashes on average. Finding 16 disjoint pairs from one pool takes about 91,971 hashes. Those 16 pairs rearrange into `16! / 2^15 = 638,512,875` canonically ordered trees that satisfy every L1 prefix check. Under the random-oracle model, a given arrangement fails its first L2 check with probability `1 - 2^-28` and rejects after 6 compressions. Randomizing `start_pair` helps reject proofs forged to pass only a fixed subset of checks. The reference CLI passes `start_pair = 0`. An invalid proof leaves other proofs on the same graph valid, so caching `(H, nonce)` or `K` as invalid would allow block censorship.

The random-oracle model treats standard 7-round keyed BLAKE3 outputs as independent and uniform at 128 bits for distinct hash inputs. Four-byte leaves and 32-byte merges separate by length. Merge levels share the same 32-byte input domain, and distinct ancestry can yield identical merge inputs if child labels coincide. Under this model the chance of an accidental collision among `6N` labels at `b = 28` is about `1.5e-20`. Changing `H` or `nonce` changes the graph key. Canonical ordering removes commutative ambiguity, distinct-leaf checks prevent repeated ancestry within a proof, and pool shares can use multiple targets on one graph.

## 6. Benchmarks and Hardware Economics

Measured on the CUDA miner at `b = 28` with full 128-bit labels, zero wave retries, verified `nonce = 2` proofs, and directly sampled sustained board energy:

- RTX 5070, 12 GiB GDDR7, 200 W cap of 250 W default, `--inner-bits 13`: `2.55 G/s`, `391.9 ms/graph`, `9.039 GiB`, `219.2 logical GB/s`, `200.0 W`, `78.6 J/graph`, `894.4 ms` recovery, levels `L0=46.0, L1=72.9, L2=73.1, L3=73.1, L4=73.1, L5=53.7 ms`.
- RTX 4090, 24 GiB GDDR6X, 420 W cap of 450 W default, `--inner-bits 12`: `5.37 G/s`, `186.1 ms/graph`, `9.994 GiB`, `461.6 logical GB/s`, `415.2 W`, `80.8 J/graph`, `423.8 ms` recovery, levels `L0=24.7, L1=34.0, L2=34.5, L3=34.6, L4=34.8, L5=23.4 ms`. With `--inner-bits 13`: `4.72 G/s`, `212.0 ms/graph`, `9.039 GiB`.
- RTX 5090, 32 GiB GDDR7, 600 W default cap, `--inner-bits 12`: `7.08 G/s`, `141.2 ms/graph`, `9.994 GiB`, `608.2 logical GB/s`, `599.4 W`, `84.9 J/graph`, `319.0 ms` recovery, levels `L0=18.5, L1=25.7, L2=26.4, L3=26.5, L4=26.4, L5=17.7 ms`. With `--inner-bits 13`: `6.52 G/s`, `153.3 ms/graph`, `9.039 GiB`.

`L1` through `L4` track within ~3% on all three cards. The reference layouts use `9.04` to `9.99 GiB` of graph memory, making 12 GiB the smallest demonstrated GPU, though packed layouts could fit less.

Logical GB/s counts one write and one read per stored record. At nominal occupancy, the chain-walk join issues `~1.568 N` full 16-byte record load requests and `1.0 N` 4-byte prefix loads per join level. Cache hits can serve some of those requests. Speculative wave recycling schedules 7 kernels per wave even with zero retries. The wave work alone accounts for 560 launches at `--inner-bits 12`, 1,120 at `--inner-bits 13`, and 1,008 dispatches in Vulkan per production graph.

The ASIC model uses a synthesized 7-stage Verilog BLAKE3 merge unit at 136k NAND2 equivalents and about 30.9k transitions per merge. RTX 4090 Nsight Compute counters measured `1.19x` DRAM read amplification, `3.69x` L2 amplification, and `33.9%` long-scoreboard stalls versus `12.8%` math-pipe stalls. The baseline estimates use a fine-bucket layout with 100-bit label suffixes, `k = 5`, `b = 28`, and `T = 2^(128 - b - s)` at `s = 8`. They assume 60-second blocks and retail GPU prices of $549, $1,600, and $2,000.

The model prices a 16-device 32 GiB GDDR7 board at `$775` using 2 GiB 32-bit devices at 32 Gbps per pin. Peak bandwidth is `2,048 GB/s`, or `2.64 GB/s/$` peak and `1.85 GB/s/$` at 70% utilization. The board uses 32 GiB to get a 512-bit bus for a fine-bucket working set of `7.143 GiB`. The 2-stack HBM3E board gives `1.08 GB/s/$` peak and `0.81 GB/s/$` usable (`44.7 GiB`, `2,400 GB/s`, `$2,219`). The 3D WoW DRAM board gives `1.29 GB/s/$` peak and `0.97 GB/s/$` usable (`32 GiB`, `3,200 GB/s`, `$2,476`).

Write combining uses 256 to 512 B of SRAM per outer destination. With `2^15` destinations, the buffers need 8 to 16 MiB and full coarse records are 113 bits. With `2^16` destinations, the buffers need 16 to 32 MiB and full coarse records are 112 bits. Across 16 GDDR7 devices, 70% utilization means `22.4 GB/s/channel` on 64 independent channels with a 32 B access granularity. That is `87.5M` 256 B or `43.75M` 512 B transfers per second per channel. The controller must sustain that traffic with concurrent reads and read/write turnarounds. Row-activation headroom alone does not establish 70% sustained utilization. In the model, HBM3E catches up on bandwidth per dollar at about 31% to 44% GDDR7 utilization.

The fine-bucket estimates give the following accepted blocks per second per dollar relative to the RTX 5070, 4090, and 5090, in that order. `a1` uses materialized label records at every level, `a1+l0` compacts L0, and `a1+l0+l1` compacts L0 and L1.

- GDDR7 `a1+l0` gives `6.21x / 8.53x / 8.07x`. The adverse case ranges from `3.44x to 4.72x` and the favorable case from `13.02x to 17.88x`.
- GDDR6 `a1+l0+l1` gives `4.74x / 6.51x / 6.16x`.
- HBM3E `a1+l0` gives `2.72x / 3.73x / 3.53x`, with a modeled range of `1.30x to 7.43x`.
- 3D WoW DRAM `a1` gives `2.79x / 3.83x / 3.63x`, with a modeled range of `0.92x to 10.91x`.

For a first-order estimate with `2^16` outer destinations, add 12 inner routing bits to every stored record. This raises the sum of the five record widths from 500 to 560 bits for `a1`, from 429 to 489 bits for `a1+l0`, and from 386 to 446 bits for `a1+l0+l1`. Logical traffic rises by `12.0%`, `14.0%`, and `15.5%`, respectively. At fixed usable bandwidth and board cost, multiply the baseline throughput per dollar by the fine-to-coarse traffic ratio.

- GDDR7 `a1+l0` gives about `5.45x / 7.48x / 7.08x`.
- GDDR6 `a1+l0+l1` gives about `4.10x / 5.63x / 5.33x`.
- HBM3E `a1+l0` gives about `2.39x / 3.27x / 3.10x`.
- 3D WoW DRAM `a1` gives about `2.49x / 3.42x / 3.24x`.

Commodity GDDR7 still leads on accepted blocks per second per dollar under that scaling. The fine-bucket energy estimates are `4.61 J/graph` for HBM3E and `4.17 J/graph` for WoW `a1`. GDDR7 `a1+l0` uses an estimated `10.38 J/graph` at 15 pJ/bit or `4.84 to 7.65 J/graph` at 4.5 to 10 pJ/bit. The reference GPUs measured `78.6 to 84.9 J/graph`.

Over two years, the fine-bucket model puts total cost per million graphs at `$0.71` for GDDR7 (`$0.57` capital and `$0.14` power), `$1.36` for HBM3E (`$1.30` capital and `$0.06` power), and `$1.32` for WoW DRAM at `$0.05/kWh`. At `$0.15/kWh`, GDDR7 costs `$1.00` and HBM3E costs `$1.49`. The modeled HBM3E break-even horizon is `18.2` years at `$0.05/kWh` and `6.1` years at `$0.15/kWh`. A proportional coarse-routing adjustment leaves those horizons unchanged because both boards use `a1+l0` and the adjustment scales both capital and energy cost per graph by the same factor.

Sequential stages add 11% to 22% to modeled ASIC search latency compared with overlapping stages. The model holds non-memory board cost constant from 192-bit to 512-bit buses and omits PHY and routing growth. Controller utilization on scattered packed writes still needs measurement. GPU costs may change with L0 leaf replay, suffix packing, separate key arrays, shared-memory write combining, and lower SM voltage with higher memory clocks.

## 7. Consensus Integration

Canonical tree orientation selects one of the `2^31` left/right encodings of a tree. A graph can still have multiple distinct solutions. Under the Poisson approximation, `P(S >= 2) = 1 - e^-mu * (1 + mu)` for `mu = N * T / 2^128`, or 59.4% at `s = 0`. A chain should bind network domain separation in `H`, commit the block ID to `P` via `PoW_ID`, and award chainwork once per accepted block. `PoW_ID` excludes `T`, so chains must bind `T` in `H` or derive it from consensus rules.

Mining throughput is measured in graphs per second, `G/s`. Expected solutions per second are `G/s * mu`, and expected winning graphs per second are `G/s * (1 - e^-mu)`. At hard targets both approach `G/s * N * T / 2^128`. For `T > 0`, relative work scales as `2^128 / T`, and expected searches per block approach `2^128 / (N * T)`. `SPEC.md` permits `0 <= T < 2^128`. All miners restrict `1 <= T <= 2^(128 - b)`.

Under Poisson block arrivals with mean interval `tau`, the chance of a competing block during replay of duration `r` is `1 - e^(-r / tau)`. The measured replay times give `0.53% to 1.48%` at 60-second blocks and `3.14% to 8.56%` at 10-second blocks. At `s = 8`, replay adds about 1.8% GPU time. Pool shares at `s = 4` add about 28.5% and favor ASICs that store ancestry. With `16.31 GiB` of dense ancestry, recycled lists bring the total to `24.19 to 24.26 GiB` for coarse routing or `23.46 GiB` for fine buckets. Both layouts fit on a 32 GiB board.

Both reference GPU miners sort stored candidates by ascending `L_root` and emit each verified proof as soon as it is recovered. An earlier candidate can consume replay time before its ancestry proves invalid. When multiple candidates qualify as blocks, replaying each can still delay later candidates. Pool miners should broadcast network-qualified blocks before recovering shares.

During initial block download, 1,000,000 proofs take ~7.6 s of single-core verify CPU time at the Threadripper median, plus 128 MB of proof bytes excluding header parsing and chain state, with no epoch state to build or store.

## 8. Open Questions

A tight lower bound on the cost per valid solution as a function of memory capacity remains unknown. Occupancy-prioritized solvers still need measurements of hardware efficiency and of how many root candidates fail the distinct-leaf check. Adaptive pruning, sparse checkpointing, early abandonment, and specialized ancestry can change the cost per solution. Sustained DRAM bandwidth on scattered packed writes at multi-TB/s scale depends on the controller and routing hardware. If high-capacity stacked memory becomes widely available, raising `b` would require a hard fork and target renormalization.
