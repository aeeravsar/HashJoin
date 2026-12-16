# HashJoin

HashJoin is a memory-bandwidth-bound iterated-join proof of work. Mining moves gigabytes through DRAM on every nonce, while verifying a 128-byte proof needs no state and finishes in a few microseconds on one CPU core.

## How it works

A block header and 64-bit nonce hash to a 256-bit key `K`, which defines one graph. Stage 0 hashes each index `0..2^29 - 1` under `K` to build `2^29` 128-bit leaf labels (`8 GiB` uncompressed).

Mining runs five join rounds. Each round groups labels by their top 28 bits and hashes every colliding pair in sorted order with keyed BLAKE3, producing roughly `2^29` new 128-bit labels. In round five, any colliding pair whose hash is below the target `T` is a candidate root.

A candidate root is valid when its ancestry traces back to 32 distinct leaves. Those 32 leaf indices, ordered canonically as 4-byte little-endian integers, form the 128-byte proof. Verifying a proof takes 63 keyed BLAKE3 compressions up the tree and checks that the root is below `T`.

## Build

```sh
make
make test
```

Run `make shared` to build `libhashjoin.so`.

Production `b = 28` graphs require a GPU. For local testing, `hashjoin-simple` mines single-threaded on CPU for `10 <= b <= 20` (default `b = 12`):

```sh
./hashjoin-simple -b 12 -n 1 | ./hashjoin-verify
./hashjoin-verify < tests/golden_b28.txt
```

Miners print five-field proof stanzas separated by blank lines:

```text
b=<decimal>
header=<lowercase hex, empty allowed>
nonce=<decimal uint64>
target=<32 lowercase hex digits>
proof=<256 lowercase hex digits>
```

`hashjoin-verify` reads stanzas from stdin or verifies a single proof from command-line flags. Pass `--help` to any binary for its options.

## GPU miners

Both miners use 9 to 10 GiB of graph memory at `b = 28` and support `--list`, `--device INDEX`, and `--bench` (with `--duration SECONDS`, default 15).

### CUDA

Requires an NVIDIA GPU with compute capability `sm_80` or newer.

```sh
make -C miners/cuda
make -C miners/cuda test
./miners/cuda/hashjoin-cuda -b 28 -n 2 -r 1 | ./hashjoin-verify
./miners/cuda/hashjoin-cuda --bench --inner-bits 13
```

The default `--inner-bits 12` uses `9.99 GiB` and is faster on 24 GiB+ cards. `--inner-bits 13` uses `9.04 GiB` and fits 12 GiB cards.

### Vulkan

Requires Vulkan 1.1 with no extensions, 38,960 bytes of compute shared memory, 512-invocation workgroups, and 5 storage buffer bindings. Mining at `b = 28` also needs a 2.49 GiB maximum buffer allocation and storage buffer range.

```sh
make -C miners/vulkan check-shaders all
make -C miners/vulkan test
./miners/vulkan/hashjoin-vulkan --list
./miners/vulkan/hashjoin-vulkan -b 12 -n 1 -r 1 | ./hashjoin-verify
```

`check-shaders` compiles all compute shaders with `glslc` and `glslangValidator` and validates the SPIR-V with `spirv-val`.

## Files

- [DEFINITION](DEFINITION): 10-line mathematical definition
- [SPEC.md](SPEC.md): protocol specification and `b = 28` golden vector
- [DESIGN.md](DESIGN.md): solver architecture, memory tradeoffs, benchmarks, hardware model, and consensus notes
- [src/](src/): portable C99 verifier library (`hashjoin.h`) and BLAKE3 implementation
- [tools/](tools/): `hashjoin-simple` CPU miner and `hashjoin-verify`
- [tests/](tests/): unit tests, `golden_b28.txt`, and CPU test oracle
- [miners/cuda/](miners/cuda/), [miners/vulkan/](miners/vulkan/): GPU miners and differential tests
