#pragma once

// Included after the miner and proof recovery definitions in hashjoin_cuda.cu.
namespace {

Target label_bytes(uint4 label)
{
    Target bytes;
    store32_le(bytes.data(), label.x);
    store32_le(bytes.data() + 4, label.y);
    store32_le(bytes.data() + 8, label.z);
    store32_le(bytes.data() + 12, label.w);
    return bytes;
}

__global__ void test_scatter_prediction(u64 *metadata, u32 arrivals)
{
    const u32 i = threadIdx.x;
    const u32 pages[] = {5, 9};
    const u32 size = page_records - (i == 2 ? 0 : arrivals / 4);
    Pool pool{};
    pool.bucket_meta = metadata;
    prepare_scatter(pool, i, pages, i == 0 ? 2 : 1, size, arrivals);
}

constexpr u32 hash_test_indices = 1024;

struct HashTestResult {
    uint4 leaf, merge;
    u32 failed;
};

__host__ __device__ u32 hash_test_index(u32 i)
{
    return i * 0x9e3779b9u;
}

__global__ void test_fast_hashes(const __grid_constant__ Key key, const __grid_constant__ LeafPrecomp pre,
                                 HashTestResult *results)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 index = hash_test_index(i);
    const auto a = leaf_fast(key, pre, index);
    const auto other = leaf_fast(key, pre, ~index);
    const bool swap = lex_greater(a, other);
    const auto merged = merge_ordered(key, swap ? other : a, swap ? a : other);
    const u32 failed = !equal(pack(a), pack(leaf(key, index))) ||
                       !equal(pack(merged), pack(merge(key, other, a)));
    results[i] = {pack(a), pack(merged), failed};
}

struct CpuProofSet {
    std::vector<Proof> proofs;
    size_t duplicates;
};

CpuProofSet solve_cpu(const Options &options, uint64_t nonce)
{
    hashjoin_solutions_t solutions;
    if (!hashjoin_solve_cpu(options.params, options.header.data(), options.header.size(), nonce,
                         options.target.data(), &solutions)) {
        throw std::runtime_error("CPU reference solve failed");
    }
    const std::unique_ptr<hashjoin_proof_t, decltype(&std::free)> cleanup(solutions.proofs, std::free);
    CpuProofSet expected{{}, solutions.duplicate_leaves};
    for (size_t i = 0; i < solutions.count; ++i) {
        Proof proof;
        std::copy_n(solutions.proofs[i].bytes, proof.size(), proof.begin());
        expected.proofs.push_back(proof);
    }
    return expected;
}

template<class MinerType>
std::vector<Proof> test_nonce(MinerType &miner, const Options &options, uint64_t nonce,
                              const SearchState &state)
{
    const auto &layout = miner.layout();
    require_complete(state, layout);
    if (state.records[0] != layout.leaves) {
        throw std::runtime_error("self-test incorrect leaf count");
    }

    const auto key = options.key(nonce);
    std::vector<Proof> actual;
    size_t duplicates = 0;
    for (u32 i = 0; i < stored_roots(state); ++i) {
        Proof proof;
        if (!miner.recover(key, state.roots[i], proof)) {
            ++duplicates;
            continue;
        }
        options.verify(nonce, proof);
        actual.push_back(proof);
    }
    auto expected = solve_cpu(options, nonce);
    std::sort(actual.begin(), actual.end());
    std::sort(expected.proofs.begin(), expected.proofs.end());
    if (actual != expected.proofs || duplicates != expected.duplicates || state.root_count > max_roots) {
        throw std::runtime_error("CPU/GPU proof-set mismatch at b=" + std::to_string(layout.b)
                                 + " inner_bits=" + std::to_string(layout.inner_bits)
                                 + " nonce=" + std::to_string(nonce));
    }
    return actual;
}

struct BoundaryWitness {
    uint64_t nonce;
    Proof proof;
    Target root;
};

BoundaryWitness find_boundary_witness(const Options &options)
{
    for (uint64_t nonce = 0; nonce < 4; ++nonce) {
        for (const auto &proof : solve_cpu(options, nonce).proofs) {
            Target root;
            if (hashjoin_verify(options.params, options.header.data(), options.header.size(), nonce,
                                proof.data(), options.target.data(), 0, root.data(), nullptr) != HASHJOIN_OK) {
                throw std::runtime_error("CPU reference proof did not verify");
            }
            // Vary the last byte while keeping the high 64 bits nonzero.
            if (load64_le(root.data()) && root.back() != 0 && root.back() != UINT8_MAX) {
                return {nonce, proof, root};
            }
        }
    }
    throw std::runtime_error("self-test could not find a root for target boundary checks");
}

template<class MinerType>
void test_targets(MinerType &miner, Options options)
{
    const auto witness = find_boundary_witness(options);
    if (options.params.b == 12) {
        for (const char *invalid : {"ff", "00000000000000000000000000000000",
                                    "00100000000000000000000000000001"}) {
            options.target_hex = invalid;
            if (options.setup_target()) {
                throw std::runtime_error(std::string("self-test accepted invalid target ") + invalid);
            }
        }
    }

    Target above = witness.root;
    ++above.back();
    char target_hex[2 * HASHJOIN_LABEL_BYTES + 1];
    for (size_t i = 0; i < above.size(); ++i) {
        std::snprintf(target_hex + 2 * i, 3, "%02x", unsigned(above[i]));
    }
    options.target_hex = target_hex;
    if (!options.setup_target() || options.target != above) {
        throw std::runtime_error("self-test hexadecimal target decoding failed");
    }
    options.target_hex = {};
    const auto key = options.key(witness.nonce);
    const auto key_bytes = options.derive_key(witness.nonce);
    const char *targets[] = {"L_root - 1", "L_root", "L_root + 1"};
    for (int offset = 1; offset >= -1; --offset) {
        options.target.back() = static_cast<uint8_t>(witness.root.back() + offset);
        const auto search = miner.search(key, options.gpu_target());
        const auto proofs = test_nonce(miner, options, witness.nonce, search.state);
        const bool present = std::find(proofs.begin(), proofs.end(), witness.proof) != proofs.end();
        if (present != (offset == 1)) {
            throw std::runtime_error(std::string("self-test boundary mismatch at T = ") + targets[offset + 1]);
        }
        const auto *end = search.state.roots + stored_roots(search.state);
        const bool root_present = std::any_of(search.state.roots, end, [&](const WinningPair &root) {
            Target merged;
            hashjoin_merge(key_bytes.data(), label_bytes(root.left).data(), label_bytes(root.right).data(), merged.data());
            return merged == witness.root;
        });
        if (root_present != (offset == 1)) {
            throw std::runtime_error(std::string("self-test root boundary mismatch at T = ") + targets[offset + 1]);
        }
    }

    options.target_hex = "0000000000000000ffffff0000000000";
    if (!options.setup_target() || load64_le(options.target.data()) != 0) {
        throw std::runtime_error("self-test expected a target below 2^64");
    }
    const auto small_target = miner.search(options.key(witness.nonce), options.gpu_target());
    test_nonce(miner, options, witness.nonce, small_target.state);
    options.target_hex = {};
    options.extra_bits = 1;
    if (!options.setup_target()) {
        throw std::runtime_error("self-test extra difficulty bits target failed");
    }
    const auto search = miner.search(options.key(witness.nonce), options.gpu_target());
    test_nonce(miner, options, witness.nonce, search.state);
    std::fprintf(stderr, "test-cuda: b=%u target boundary proof sets match the CPU\n", miner.layout().b);

    if (options.params.b == 12) {
        options.target = above;
        const auto state = miner.search(key, options.gpu_target()).state;
        require_complete(state, miner.layout());
        Proof proof;
        if (!stored_roots(state) || miner.recover(key, {state.roots[0].left, state.roots[0].left}, proof)) {
            throw std::runtime_error("duplicate replay targets yielded distinct leaves");
        }
    }
}

template<u32 MaxPages>
void selftest_layout(u32 b, u32 inner_bits, const cudaDeviceProp &device)
{
    Options options;
    options.params.b = static_cast<uint8_t>(b);
    options.setup();
    Layout layout(b, inner_bits);
    // A small grid at b=12 makes each L0 lane traverse and drain the pipeline.
    Miner<MaxPages> miner(layout, device, b == 12 ? 3u : UINT_MAX);
    size_t proof_count = 0;
    const uint64_t nonce_count = b == 12 ? 4 : 2;
    for (uint64_t nonce = 0; nonce < nonce_count; ++nonce) {
        const Key key = options.key(nonce);
        const auto search = miner.search(key, options.gpu_target());
        proof_count += test_nonce(miner, options, nonce, search.state).size();
    }
    if (!proof_count) {
        throw std::runtime_error("self-test requires proofs");
    }
    std::fprintf(stderr, "test-cuda: b=%u inner_bits=%u merge_threads=%u: "
                         "%zu GPU-recovered proofs match CPU proof sets across %" PRIu64 " nonces\n",
                 b, layout.inner_bits, merge_threads<MaxPages>, proof_count, nonce_count);
    test_targets(miner, options);

    if (b == 12) {
        constexpr uint64_t nonce = 1;
        for (const bool leaf_retry : {true, false}) {
            layout.leaf_headroom = leaf_retry ? 1 : layout.max_records;
            layout.merge_headroom = leaf_retry ? layout.max_records : 1;
            Miner<MaxPages> retry_miner(layout, device, 3);
            const auto search = retry_miner.search(options.key(nonce), options.gpu_target());
            const char *stage = leaf_retry ? "leaf" : "merge";
            if (search.state.retried_waves == 0) {
                throw std::runtime_error(std::string("self-test did not exercise ") + stage + " reservation retries");
            }
            test_nonce(retry_miner, options, nonce, search.state);
            std::fprintf(stderr, "test-cuda: b=12 nonce=1 %s reservation retry proof set matches the CPU\n", stage);
        }
    }
}

void test_scatter_prediction(u32 arrivals)
{
    DeviceBuffer<u64> buffer(3);
    test_scatter_prediction<<<1, 3>>>(buffer.get(), arrivals);
    CUDA_CHECK(cudaGetLastError());
    u64 metadata[3];
    CUDA_CHECK(cudaMemcpy(metadata, buffer.get(), sizeof(metadata), cudaMemcpyDeviceToHost));
    const u32 physical[] = {9, 5, desc_page_mask};
    for (u32 i = 0; i < 3; ++i) {
        const u32 size = page_records - (i == 2 ? 0 : arrivals / 4);
        const u32 expected_page = i != 1;
        if ((metadata[i] >> meta_logical_shift) != expected_page ||
            ((metadata[i] >> meta_slot_bits) & desc_page_mask) != physical[i] ||
            (metadata[i] & meta_slot_mask) != size) {
            throw std::runtime_error("self-test wave-aware scatter prediction mismatch");
        }
    }
}

void test_fast_hashes()
{
    Options options;
    options.setup();
    const auto key = options.key(0);
    const auto key_bytes = options.derive_key(0);
    DeviceBuffer<HashTestResult> buffer(hash_test_indices);
    test_fast_hashes<<<hash_test_indices / metadata_threads, metadata_threads>>>(key, precompute_leaf(key), buffer.get());
    CUDA_CHECK(cudaGetLastError());
    std::array<HashTestResult, hash_test_indices> results;
    CUDA_CHECK(cudaMemcpy(results.data(), buffer.get(), sizeof(results), cudaMemcpyDeviceToHost));
    for (u32 i = 0; i < results.size(); ++i) {
        const u32 index = hash_test_index(i);
        Target a, other, merged;
        hashjoin_leaf(key_bytes.data(), index, a.data());
        hashjoin_leaf(key_bytes.data(), ~index, other.data());
        hashjoin_merge(key_bytes.data(), a.data(), other.data(), merged.data());
        if (results[i].failed || label_bytes(results[i].leaf) != a || label_bytes(results[i].merge) != merged) {
            throw std::runtime_error("self-test fast hash mismatch at index " + std::to_string(index));
        }
    }
    std::fputs("test-cuda: 1,024 leaf and merge hashes match the references\n", stderr);
}

void selftest(const cudaDeviceProp &device)
{
    test_fast_hashes();
    test_scatter_prediction(512);
    std::fputs("test-cuda: wave-aware scatter metadata and unavailable-page checks passed\n", stderr);
    selftest_layout<pages_per_bucket_12>(12, 12, device);
    selftest_layout<pages_per_bucket_12>(18, 12, device);
    selftest_layout<pages_per_bucket_13>(18, 13, device);
}

} // namespace
