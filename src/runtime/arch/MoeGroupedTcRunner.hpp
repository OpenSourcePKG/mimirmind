// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include <cstddef>
#include <cstdint>

namespace mimirmind::compute {
class ComputeOps;
class IMoeGroupedOps;
} // namespace mimirmind::compute

namespace mimirmind::core::gguf {
struct GgufTensor;
} // namespace mimirmind::core::gguf

namespace mimirmind::runtime {
struct BlockBuffers;
} // namespace mimirmind::runtime

namespace mimirmind::runtime::arch {

/**
 * FP4-tensor-core grouped-GEMM routed-expert FFN (Sub-Step E-d), shared by every
 * MoE backend whose routed experts are NVFP4_TC banks.
 *
 * Input is the device-side grouping produced by `moeGroupBuildAsync`
 * (per-expert row offsets, row -> source token, assignment -> row) plus the
 * per-assignment router weights. Each expert's rows are padded to 128 so its
 * scale sub-tensor is tile-aligned, the activations are act-quantised to NVFP4
 * once per chunk, and gate+up / down each run as ONE grouped GEMM that reads
 * every routed expert's weights once per call — instead of the fused-K kernels
 * that re-read the K selected experts for every token.
 *
 * Output: the weighted routed sum, scattered back to token order into
 * `moeAccum` (overwritten, no pre-zero needed). The shared expert is not part
 * of this runner.
 *
 * Extracted verbatim from Qwen3_5MoeBackend::runMoeGroupedTc (roadmap 5.34.33)
 * so Kolibri-1 prefill reuses the same path. Lossy vs the fused-K kernels: the
 * activations are quantised to NVFP4 (W4A4), the weights are unchanged.
 */
class MoeGroupedTcRunner {
public:
    /// `siluFuse` selects the fused silu*up + act-quant pass (5.21.8,
    /// MIMIRMIND_MOE_SILU_FUSE); bit-identical to the two-pass variant.
    MoeGroupedTcRunner(compute::ComputeOps& ops, bool siluFuse) noexcept
        : _ops(ops), _siluFuse(siluFuse) {}

    /// True when the compute backend links the CUTLASS grouped GEMM and all
    /// three expert banks carry the TC sidecar (nibbles + swizzled SFB).
    [[nodiscard]] bool available(const core::gguf::GgufTensor& gateExps,
                                 const core::gguf::GgufTensor& upExps,
                                 const core::gguf::GgufTensor& downExps) const noexcept;

    /// R = nSeq * K assignments. Scratch lives in `s` (lazily grown).
    void run(BlockBuffers& s, const float* moeInput,
             const core::gguf::GgufTensor& gateExps,
             const core::gguf::GgufTensor& upExps,
             const core::gguf::GgufTensor& downExps,
             const std::int32_t* expOffset, const std::int32_t* asnToRow,
             const std::int32_t* rowSrcTok, const float* kwSlot,
             float* moeAccum, std::size_t R, std::size_t nExperts,
             std::size_t K, std::size_t d_model, std::size_t n_ff_exp,
             std::size_t nSeq);

private:
    [[nodiscard]] compute::IMoeGroupedOps& mgOps() const;

    compute::ComputeOps& _ops;
    bool                 _siluFuse;
};

} // namespace mimirmind::runtime::arch
