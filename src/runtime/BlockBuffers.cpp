// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "runtime/BlockBuffers.hpp"
#include "core/gpu/ScopedDeviceOnlyAlloc.hpp"

#include "compute/ComputeOps.hpp"
#include "core/gpu/AllocCategory.hpp"

#include <algorithm>
#include <cstdint>

namespace mimirmind::runtime {

BlockBuffers allocBlockBuffers(compute::ComputeOps&    ops,
                               const model::LlmConfig& config,
                               std::size_t             maxT,
                               std::size_t             maxSeq,
                               std::size_t             qDimMax,
                               std::size_t             kvDimMax,
                               bool                    withFusedQkv,
                               bool                    withKvFp32Scratch,
                               bool                    withQGate,
                               bool                    withSsm,
                               bool                    perSeqConvInput) {
    // 5.34.35 — per-forward activation scratch, booked as scratch.
    core::gpu::ScopedAllocCategory _sc{core::gpu::AllocCategory::Scratch};
    // 5.21.26: the large streaming activation buffers are touched by kernels
    // only, so they may live in plain device memory (MIMIRMIND_DEVICE_ALLOC=1).
    // Small routing / offset / tile scratch and upOut (the router logits that
    // cmp::moeTopKRoute reads on the host) stay on ops.allocate.
    auto dev = [&ops](std::size_t bytes) {
        core::gpu::ScopedDeviceOnlyAlloc guard{};
        return ops.allocate(bytes);
    };
    BlockBuffers b{};
    b.maxT    = maxT;
    b.maxSeq  = maxSeq;
    b.d_model = config.embeddingLength;
    b.q_dim   = qDimMax;
    b.kv_dim  = kvDimMax;
    b.ff_dim  = config.feedForwardLength;

    // FFN scratch width. For dense models this is `feedForwardLength`. For
    // MoE models the per-routed-expert (`expertFeedForwardLength`) and the
    // shared-expert (`expertSharedFeedForwardLength`) intermediate widths
    // can exceed the dense `ff_dim` (Qwen3-Next `qwen35moe` is pure MoE, so
    // its dense `ff_dim` need not bound either). Size the gate/up + MoE
    // compact buffers on the max so no per-expert matmul overruns them.
    const std::size_t ffScratch = std::max({
        static_cast<std::size_t>(config.feedForwardLength),
        static_cast<std::size_t>(config.expertFeedForwardLength),
        static_cast<std::size_t>(config.expertSharedFeedForwardLength),
        static_cast<std::size_t>(config.denseLeadFeedForwardLength)});

    const std::size_t qBytes            = maxT * b.q_dim   * sizeof(float);
    const std::size_t normBytes         = maxT * b.d_model * sizeof(float);
    const std::size_t attnOutBytes      = maxT * b.q_dim   * sizeof(float);
    const std::size_t projOutBytes      = maxT * b.d_model * sizeof(float);
    const std::size_t gateOutBytes      = maxT * ffScratch * sizeof(float);
    const std::size_t upOutBytes        = maxT * ffScratch * sizeof(float);
    const std::size_t scoreScratchBytes = maxSeq           * sizeof(float);
    const std::size_t matmulScratchBytes =
        std::max({b.d_model, b.q_dim, ffScratch}) * sizeof(float);

    b.qBuf          = dev(qBytes);
    b.normBuf       = dev(normBytes);
    b.attnOut       = dev(attnOutBytes);
    b.projOut       = dev(projOutBytes);
    b.gateOut       = dev(gateOutBytes);
    b.upOut         = ops.allocate(upOutBytes);
    b.matmulScratch = ops.allocate(matmulScratchBytes);
    b.scoreScratch  = ops.allocate(scoreScratchBytes);
    // 5.40.5 Bienenelfe-1.1 sparse attention: index scores [maxT, maxSeq] and
    // the selected key positions [maxT, topK]. Kernel-only, so device memory.
    if (config.indexTopK > 0) {
        b.sparseScores = dev(maxT * maxSeq * sizeof(float));
        b.sparseIdx    = dev(maxT * config.indexTopK * sizeof(std::int32_t));
    }
    // Q8_0 dp4a decode path: int8-quantized activation row + its per-row
    // scale (xQuantI8Async -> matmulDp4aAsync). Sized for the widest GEMV
    // input this backend feeds through it (d_model or the FFN width).
    b.xqI8     = ops.allocate(std::max(b.d_model, ffScratch) * sizeof(std::int8_t));
    b.xScaleI8 = ops.allocate(maxSeq * sizeof(float));

    if (withFusedQkv) {
        // Q + K + V fused output. Widest layer: Q width + two KV widths.
        const std::size_t fusedBytes =
            maxT * (b.q_dim + 2 * b.kv_dim) * sizeof(float);
        b.qkvFusedScratch = dev(fusedBytes);
    }

    if (withQGate) {
        // Qwen3-Next full-attention fused [Q|gate] projection + the split
        // gate. qGateFused holds the 2*q_dim matmul output; gateScratch
        // holds the de-interleaved gate that survives until the
        // post-attention sigmoid multiply.
        b.qGateFused  = dev(maxT * 2 * b.q_dim * sizeof(float));
        b.gateScratch = dev(maxT *     b.q_dim * sizeof(float));
    }

    if (withSsm) {
        // Qwen3-Next GatedDeltaNet linear-layer scratch (M-Q3N.3.2).
        const std::size_t convDim   = config.ssmConvDim();
        const std::size_t valueDim  = config.ssmInnerSize;   // = H_v * S
        const std::size_t hV        = config.ssmNumVHeads();
        const std::size_t dConv     = config.ssmConvKernel;
        const std::size_t f = sizeof(float);

        b.ssmQkvMixed  = dev(maxT * convDim * f);
        // Single-session prefill concatenates conv_state (d_conv-1 rows) with
        // the T prompt rows of ONE sequence: [(d_conv-1)+maxT, conv_dim]. The
        // batched serving path instead needs a private [d_conv, conv_dim]
        // concat per sequence (nSeq == maxT), i.e. maxT*d_conv rows — see
        // runLinearBlockBatched. maxT*d_conv >= (d_conv-1)+maxT always, so the
        // serving sizing is a strict superset.
        const std::size_t convRows =
            perSeqConvInput ? maxT * (dConv > 0 ? dConv : 1)
                            : (dConv > 0 ? dConv - 1 : 0) + maxT;
        b.ssmConvInput = dev(convRows * convDim * f);
        b.ssmZ         = dev(maxT * valueDim * f);
        b.ssmQ         = dev(maxT * valueDim * f);
        b.ssmK         = dev(maxT * valueDim * f);
        b.ssmV         = dev(maxT * valueDim * f);
        b.ssmDeltaOut  = dev(maxT * valueDim * f);
        b.ssmAlpha     = ops.allocate(maxT * hV * f);
        b.ssmBeta      = ops.allocate(maxT * hV * f);
        b.ssmGate      = ops.allocate(maxT * hV * f);
        // Chunked-prefill (T>1) scratch: K0 cumgate output + K1 inverse a0.
        // 5.21.9 serving (perSeqConvInput): the batched/ragged pipeline uses
        // the COMPACT a0 layout [sum(ceil(seqT/C)), H, C, C]. Every slot costs
        // at least one chunk block, so size for nChunksMax + the max slot
        // count (64, the serving maxBatch ceiling — the backend falls back to
        // the AR path if a forward would exceed this capacity). The K2
        // worker-pool kernel additionally needs a per-worker scratch
        // (kGdnChunkFwdWorkers * 7 * C * S floats; the TC variant uses segments six+
        // C*S segment for its bf16 operand mirrors), independent of nSeq.
        const std::size_t cChunk     = 64;
        const std::size_t nChunksMax = (maxT + cChunk - 1) / cChunk
                                     + (perSeqConvInput ? 64 : 0);
        b.ssmGCum = dev(maxT * hV * f);
        b.ssmA0   = dev(nChunksMax * hV * cChunk * cChunk * f);
        if (perSeqConvInput) {
            const std::size_t S = config.ssmStateSize;
            b.ssmChunkScratch = dev(
                compute::ComputeOps::kGdnChunkFwdWorkers * 7 * cChunk * S * f);
        }
        // The persistent recurrent state (ssmStatePtr / ssmConvStatePtr) is
        // NOT allocated here — it lives in a per-sequence SsmState object
        // that the engine binds after this allocation. Only the transient
        // per-forward scratch above is owned by BlockBuffers.
    }

    if (withKvFp32Scratch) {
        // Persistent fp32 K/V staging for the Q8_0 KV path. Sized for
        // the widest layer's kv_dim; every backend's Q8_0 branch writes
        // rmsnorm_qkv + RoPE output here and then invokes
        // kv_quant_commit_q8_0 to finalise into the cache slot.
        const std::size_t kvFp32Bytes =
            maxT * b.kv_dim * sizeof(float);
        b.kvKFp32Scratch = dev(kvFp32Bytes);
        b.kvVFp32Scratch = dev(kvFp32Bytes);
    }

    // The FFN-result accumulator feeds the shared post-FFN residual add in the
    // Qwen3_5 base backend (runLinearBlock / runFullAttentionBlock), which reads
    // s.moeAccumBuf regardless of the FFN flavour. Qwen3_5DenseBackend::runFfn
    // (dense SwiGLU) writes its down-projection here too, so it must exist even
    // when the model has no experts — otherwise the dense down matmul writes to
    // an unallocated buffer (illegal memory access). Cheap ([maxT, d_model]);
    // allocate it unconditionally.
    const std::size_t moeBytes = maxT * b.d_model * sizeof(float);
    b.moeAccumBuf = dev(moeBytes);

    if (config.expertCount > 0) {
        b.expertOutBuf = dev(moeBytes);

        // Expert-grouping scratch (M5i.F). Per-block worst-case row
        // count = maxT * expertUsedCount (K_top). Feed-forward per
        // expert is inferred from the block layout at run time —
        // BlockBuffers is sized on ff_dim (dense path A) which is a
        // safe upper bound: for Gemma 4 26B-A4B ff_dim == ffPerExpert.
        const std::size_t nRowsMax  = maxT * config.expertUsedCount;
        const std::size_t xBytes    = nRowsMax * b.d_model   * sizeof(float);
        const std::size_t gateBytes = nRowsMax * ffScratch   * sizeof(float);
        b.moeXCompact    = dev(xBytes);
        b.moeGateCompact = dev(gateBytes);
        b.moeUpCompact   = dev(gateBytes);
        b.moeW13Compact  = dev(2 * gateBytes);   // 5.18.8 fused gate+up out
        b.moeDownCompact = dev(xBytes);

        // Per-token expert-loop DP4A scratch (see BlockBuffers.hpp). Both
        // d_model and ffScratch are guaranteed multiples of 32 by the
        // Q8_0/Q6_K block-quant guards already enforced elsewhere in the
        // MoE path, so the /32 block counts below are exact.
        b.moeXq8GateUp      = ops.allocate(maxT * b.d_model * sizeof(std::int8_t));
        b.moeXq8GateUpScale = ops.allocate(maxT * (b.d_model / 32) * sizeof(float));
        b.moeXq8Down        = ops.allocate(maxT * ffScratch * sizeof(std::int8_t));
        b.moeXq8DownScale   = ops.allocate(maxT * (ffScratch / 32) * sizeof(float));

        // M-Cuda.MoeGroup — device token-grouping outputs (moe_group_build):
        // per-expert row-range offsets + the row->token / assignment->row
        // permutation the grouped GEMM gather/scatter consume. Sized on the
        // same worst-case nRowsMax as the compact activation scratch.
        b.moeGroupOffset = ops.allocate((config.expertCount + 1) * sizeof(std::int32_t));
        b.moeGroupRowTok = ops.allocate(nRowsMax * sizeof(std::int32_t));
        b.moeGroupRowKw  = ops.allocate(nRowsMax * sizeof(float));
        b.moeGroupAsnRow = ops.allocate(nRowsMax * sizeof(std::int32_t));
        // 5.22 OEA — [nExperts] active-expert mask scratch (batch-aware reroute).
        b.moeOeaActive   = ops.allocate(config.expertCount * sizeof(std::int32_t));

        // M-Cuda.MoeGroup Sub-Step E — tile-schedule scratch. Static upper
        // bound maxTiles = ceil(nRowsMax/kMoeTileM) + nExperts, so the grouped-
        // GEMM grid.y is host-sized. GD-b: decode uses tileM=4 (small-M kernel),
        // which produces more tiles than prefill's tileM=16 — size the arrays
        // for the smallest tileM so both fit. 5.18.9: the register-staged decode
        // path (MIMIRMIND_MOE_DECODE_REG) drops decode tileM to 2, so size for 2
        // (the smallest possible tileM) — a few extra int32/tile, negligible.
        constexpr std::size_t kMoeTileM = 2;
        const std::size_t maxTiles =
            (nRowsMax + kMoeTileM - 1) / kMoeTileM + config.expertCount;
        b.moeGroupTileExpert = ops.allocate(maxTiles * sizeof(std::int32_t));
        b.moeGroupTileRow0   = ops.allocate(maxTiles * sizeof(std::int32_t));
        b.moeGroupTileRows   = ops.allocate(maxTiles * sizeof(std::int32_t));
        b.moeGroupTileCount  = ops.allocate(sizeof(std::int32_t));

        // M-MoE.Fused-Decode — routing scratches. `blockCount *
        // expertUsedCount` slots so each layer owns its own K-tuple
        // across the recorded command stream.
        const std::size_t routeSlots =
            config.blockCount * config.expertUsedCount;
        const std::size_t idxBytes = routeSlots * sizeof(std::int32_t);
        const std::size_t kwBytes  = routeSlots * sizeof(float);
        b.moeExpIdxScratch = ops.allocate(idxBytes);
        b.moeKwScratch     = ops.allocate(kwBytes);

        // 5.27 I-3: [nRowsMax] routing slots for the single-session
        // runMoeFfnGrouped path (tc-only NVFP4_TC routed banks, qwen4_exp).
        b.moePrefillExpIdx = ops.allocate(nRowsMax * sizeof(std::int32_t));
        b.moePrefillKw     = ops.allocate(nRowsMax * sizeof(float));
    }
    return b;
}

} // namespace mimirmind::runtime