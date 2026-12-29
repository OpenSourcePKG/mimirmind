// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "runtime/arch/ArchBackend.hpp"

#include <cstdint>
#include <span>

namespace mimirmind::compute {
class ComputeMatmul;
class ComputeOps;
} // namespace mimirmind::compute

namespace mimirmind::runtime {
enum class KvDtype : std::uint8_t;
class OpProfiler;
} // namespace mimirmind::runtime

namespace mimirmind::runtime::arch {

/**
 * Kolibri-1 (Aleph-Alpha `kolibri1`, `Kolibri1ForCausalLM`) — a PURE-ATTENTION
 * MoE: 50 layers of GQA (48 Q / 4 KV heads, head_dim 128) in a 4:1
 * sliding(513):full pattern, per-head QK-RMSNorm, a 384-expert / top-6 SIGMOID
 * router with a per-layer `moe.router.expert_bias` and one always-on shared
 * expert. FP8 128×128 block weights (attn + experts), bf16 everywhere else
 * (embeds / lm_head / norms / router / expert_bias), lm_head computed in f32.
 *
 * I-1 (roadmap 5.34.2) is a SEAM ONLY: the config parses into LlmConfig and the
 * arch factory selects this backend, but the forward is not yet implemented.
 * The reuse/diff map (from the I-0 recon) is:
 *   - attention: reuse Gemma-4 sliding-window attention (SWA 513) + Qwen3
 *     per-head QK-RMSNorm; full-attention layers are NoPE (RoPE only where
 *     slidingWindowPattern[l] == true) — the one real attention diff (I-4,
 *     roadmap 5.34.5);
 *   - MoE: reuse grouped-MoE + shared-expert + FP8 decode-GEMV; the router diff
 *     is a SIGMOID gate (not softmax), top-6 NOT renormalised, with expert_bias
 *     added to the logits for selection, and an always-on shared expert (I-5,
 *     roadmap 5.34.6);
 *   - 4 norms per layer (input / post_attention / post_attn / post_ffn) vs
 *     qwen3's 2 — the sandwich/peri-LN layout to wire in the forward;
 *   - FP8 128×128 block loader (compressed-tensors `weight_scale_inv`) — the
 *     weight-materialise gap (I-3, roadmap 5.34.4);
 *   - tokenizer: GPT-2/Qwen byte-level BPE, reuses `Tokenizer::loadFromHfJson`
 *     (I-2, roadmap 5.34.3).
 *
 * Deriving directly from ArchBackend (not Qwen3_5Backend) keeps the seam small
 * and free of the GatedDeltaNet machinery Kolibri does not use; the shared
 * attention / grouped-MoE helpers are pulled in when the forward lands.
 */
class Kolibri1Backend : public ArchBackend {
public:
    Kolibri1Backend(const model::LlmConfig&       config,
                    const core::gguf::WeightsMap& weights,
                    const model::FusedQkvWeights* fusedQkv,
                    compute::ComputeOps&          ops,
                    compute::ComputeMatmul&       gmm,
                    runtime::OpProfiler&          opProfiler,
                    bool                          moeGroupEnabled     = true,
                    bool                          moeFusedDownEnabled = false);

    void runBlock(std::size_t   blockIdx,
                  float*        x,
                  std::size_t   T,
                  KvCache&      cache,
                  BlockBuffers& buffers,
                  bool          traceBlock0) override;

    /// I-8 (5.34.9): synchronized batched decode — nSeq lock-step T=1 rows,
    /// each with its own contiguous F32 KvCache. Matmuls batch at M=nSeq; only
    /// attention + RoPE loop per sequence.
    void runBlockBatched(std::size_t               blockIdx,
                         float*                    x,
                         std::size_t               nSeq,
                         std::span<KvCache* const> caches,
                         BlockBuffers&             buffers,
                         bool                      diag) override;

    /// 5.34.36: ragged slab forward — decode rows and prefill chunks of
    /// several slots in one block forward (see ArchBackend::runBlockRagged).
    void runBlockRagged(std::size_t                  blockIdx,
                        float*                       x,
                        std::span<KvCache* const>    caches,
                        std::span<const std::size_t> seqT,
                        BlockBuffers&                buffers) override;

private:
    /// K/V projection, per-head QK-RMSNorm and (sliding layers) RoPE for T new
    /// rows of one slot, written at the cache's current length; Q (qRows, T
    /// rows) is normed / roped in place. F32 caches are written in place; FP16
    /// caches stage through fp32 scratch rows [stageRow, stageRow + T) of
    /// buffers.kvK/VFp32Scratch and are cast into the cache (5.34.37).
    void writeSlotQkv(std::size_t L, KvCache& cache, float* xRows, float* qRows,
                      std::size_t T, std::size_t stageRow, BlockBuffers& buffers);

public:

    [[nodiscard]] std::vector<std::size_t> kvDimPerLayer() const override;

    /// 5.34.37: the slab paths (runBlockBatched / runBlockRagged) take F32 or
    /// FP16 KV caches; FP16 stages K/V through fp32 scratch and casts on commit.
    [[nodiscard]] static bool slabKvDtypeSupported(KvDtype dtype) noexcept;

    [[nodiscard]] std::pair<std::size_t, std::size_t>
        maxQKVDims() const override;

    [[nodiscard]] const char* name() const noexcept override {
        return "kolibri1";
    }

    /// 7.4.4: Rune LowRank overlays on the attention projections and the
    /// always-on shared expert (runBlock, runBlockBatched, runKolibriMoe).
    /// Routed experts and the router take none.
    [[nodiscard]] bool supportsLowRank() const noexcept override { return true; }
    [[nodiscard]] bool supportsLowRankOn(std::string_view tensor) const noexcept override {
        return tensor == "attn_q.weight" || tensor == "attn_k.weight" || tensor == "attn_v.weight" ||
               tensor == "attn_output.weight" || tensor == "ffn_gate_shexp.weight" ||
               tensor == "ffn_up_shexp.weight" || tensor == "ffn_down_shexp.weight";
    }

    /// Enable per-stage parity dumps (`<prefix>-blk{N}-<stage>.bin`), for
    /// layer-parity against the aleph-alpha-inference vLLM oracle (I-4/I-5
    /// acceptance). Empty prefix = disabled.
    void setParityDumpPrefix(const std::string& prefix) noexcept override {
        _parityDumpPrefix = prefix;
    }

protected:
    [[nodiscard]] ArchCapabilities computeCapabilities() const override;

private:
    /// MoE FFN sublayer (sigmoid top-6 select-on-bias, no renorm, always-on
    /// shared expert). Reads `din` [T, d_model], writes the expert-weighted
    /// result into `buffers.moeAccumBuf` [T, d_model] (caller adds the residual).
    void runKolibriMoe(std::size_t blockIdx, const float* din, std::size_t T,
                       BlockBuffers& buffers);

    /// Attention of T query rows of one slot (post-norm Q in `qRows`) over the
    /// layer's KV source: sliding / full as before, Bienenelfe-1.1 sparse layers
    /// via the indexer (dense while every row still attends to all its keys).
    void attendLayer(std::size_t L, const float* qRows, KvCache& cache, std::size_t T,
                     float* out, BlockBuffers& buffers);

    /// FFN sublayer into moeAccumBuf: Bienenelfe-1.1 dense lead (SwiGLU) or
    /// the MoE (runKolibriMoe).
    void runFfn(std::size_t blockIdx, const float* din, std::size_t T,
                BlockBuffers& buffers);

    /// Always-on shared expert (ungated SwiGLU), added onto moeAccumBuf.
    void runKolibriSharedExpert(std::size_t blockIdx, const float* din,
                                std::size_t T, BlockBuffers& buffers);

    /// Dump one [Trow, dim] F32 stage to `<prefix>-blk{N}-<stage>.bin` (no-op
    /// when the prefix is empty); matches the llama-parity-dump layout.
    void dumpStage(const char* stage, std::size_t blockIdx, const float* p,
                   std::size_t Trow, std::size_t dim);

    const model::LlmConfig&        _config;
    const core::gguf::WeightsMap&  _weights;
    const model::FusedQkvWeights*  _fusedQkv;
    compute::ComputeOps&           _ops;
    compute::ComputeMatmul&        _gmm;
    runtime::OpProfiler&           _opProfiler;
    bool                           _moeGroupEnabled;
    bool                           _moeFusedDownEnabled;
    // 5.34.33: prefill chunks with T >= this run the routed experts through
    // the FP4-TC grouped GEMM (each routed expert read once per chunk) instead
    // of the fused-K kernels (K experts re-read per token). Default 16
    // (GB10: TTFT 14.8 s -> 3.0 s on a 2k-token prompt, Pegenaut check
    // unchanged); MIMIRMIND_KOLIBRI_MOE_GROUPED_MIN_T overrides, 0 = off.
    std::size_t                    _moeGroupedMinT{16};
    bool                           _moeSiluFuse{false};
    std::string                    _parityDumpPrefix;
    // Host-side top-6 routing scratch (sigmoid select-on-bias, no renorm),
    // grown to T*expertUsedCount per call; reused across calls.
    std::vector<int>               _selIdx;
    std::vector<float>             _selW;
};

} // namespace mimirmind::runtime::arch
