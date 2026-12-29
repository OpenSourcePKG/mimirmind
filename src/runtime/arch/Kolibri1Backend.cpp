// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "runtime/arch/Kolibri1Backend.hpp"
#include "runtime/arch/MoeGroupedTcRunner.hpp"

#include "compute/ComputeMatmul.hpp"
#include "compute/ComputeOps.hpp"
#include "core/gguf/WeightsMap.hpp"
#include "core/modelopt/BlockScaleSwizzle.hpp"
#include "core/log/Log.hpp"
#include "model/LlmConfig.hpp"
#include "runtime/BlockBuffers.hpp"
#include "runtime/KvCache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <limits>
#include <stdexcept>
#include <vector>

namespace mimirmind::runtime::arch {

namespace {
const core::gguf::GgufTensor&
requireBlk(const core::gguf::WeightsMap& w, std::size_t blockIdx,
           std::string_view suffix) {
    const auto* t = w.findBlock(blockIdx, suffix);
    if (t == nullptr) {
        throw std::runtime_error(
            "Kolibri1Backend: block " + std::to_string(blockIdx) +
            " missing tensor '" + std::string(suffix) + "'");
    }
    return *t;
}
} // namespace

Kolibri1Backend::Kolibri1Backend(const model::LlmConfig&       config,
                                 const core::gguf::WeightsMap& weights,
                                 const model::FusedQkvWeights* fusedQkv,
                                 compute::ComputeOps&          ops,
                                 compute::ComputeMatmul&       gmm,
                                 runtime::OpProfiler&          opProfiler,
                                 bool                          moeGroupEnabled,
                                 bool                          moeFusedDownEnabled)
    : _config(config),
      _weights(weights),
      _fusedQkv(fusedQkv),
      _ops(ops),
      _gmm(gmm),
      _opProfiler(opProfiler),
      _moeGroupEnabled(moeGroupEnabled),
      _moeFusedDownEnabled(moeFusedDownEnabled) {
    if (const char* g = std::getenv("MIMIRMIND_KOLIBRI_MOE_GROUPED_MIN_T")) {
        const long v = std::strtol(g, nullptr, 10);
        _moeGroupedMinT = v > 0 ? static_cast<std::size_t>(v) : 0;
    }
    MM_LOG_INFO("kolibri1",
                "prefill routed experts: grouped FP4-TC GEMM for T >= {} "
                "(0 = off, MIMIRMIND_KOLIBRI_MOE_GROUPED_MIN_T)",
                _moeGroupedMinT);
    if (const char* sf = std::getenv("MIMIRMIND_MOE_SILU_FUSE")) {
        _moeSiluFuse = (sf[0] == '1' && sf[1] == '\0');
    }
}

void Kolibri1Backend::runBlock(std::size_t   blockIdx,
                               float*        x,
                               std::size_t   T,
                               KvCache&      cache,
                               BlockBuffers& buffers,
                               bool          traceBlock0) {
    const std::size_t L       = blockIdx;
    const std::size_t d_model = _config.embeddingLength;
    const std::size_t headDim = _config.headDim(L);
    const std::size_t nHeads  = _config.headCount;
    const std::size_t nKvHeads = _config.headCountKvFor(L);
    const std::size_t qDim    = nHeads * headDim;
    const std::size_t kvDim   = nKvHeads * headDim;
    const float       eps     = _config.rmsNormEps;
    const std::size_t curLen  = cache.length();
    const std::size_t totalLen = curLen + T;
    const bool isSliding = (L < _config.slidingWindowPattern.size())
                           && static_cast<bool>(_config.slidingWindowPattern[L]);
    const bool diag = (blockIdx == 0 && curLen == 0 && traceBlock0);
    if (diag) {
        MM_LOG_INFO("blkdiag-k",
                    "blk0 kolibri1 T={} d_model={} qDim={} kvDim={} {} (window={})",
                    T, d_model, qDim, kvDim,
                    isSliding ? "sliding" : "full/NoPE",
                    isSliding ? _config.slidingWindow : 0);
    }

    // --- weights ---------------------------------------------------------
    const auto& attnNorm = requireBlk(_weights, L, "attn_norm.weight");
    const auto& qW       = requireBlk(_weights, L, "attn_q.weight");
    const auto& oW       = requireBlk(_weights, L, "attn_output.weight");
    const auto& postAttn = requireBlk(_weights, L, "post_attn_norm.weight");
    const auto& preFfn   = requireBlk(_weights, L, "post_attention_norm.weight");
    const auto& postFfn  = requireBlk(_weights, L, "post_ffn_norm.weight");

    float* const normBuf  = buffers.normBuf.as<float>();
    float* const qBuf     = buffers.qBuf.as<float>();
    float* const attnOut  = buffers.attnOut.as<float>();
    float* const projOut  = buffers.projOut.as<float>();
    float* const scratch  = buffers.matmulScratch.as<float>();

    // --- attention sublayer ---------------------------------------------
    // a = RMS(x) * w_input  (plain RMSNorm — NOT the Gemma (1+w) variant)
    _ops.rmsNormAsync(x, T, d_model,
                      static_cast<const float*>(attnNorm.usmPtr), eps, normBuf);
    dumpStage("attn_norm", L, normBuf, T, d_model);

    // Q/K/V projections (FP8/BF16 weights dispatch on GgmlType). K/V go
    // straight into this layer's cache slot at row curLen (F32-KV path);
    // Q into the fresh qBuf.
    // Q projection; K/V go into this layer's cache rows at curLen (F32 in
    // place, FP16 staged through fp32 scratch and cast, 5.34.37), with the
    // per-head QK-RMSNorm (no V norm in Kolibri-1) and RoPE on sliding layers
    // (full-attention layers are NoPE) — writeSlotQkv.
    _gmm.matmulAsync(qW.type, qW.usmPtr, qDim, d_model, normBuf, T, qBuf, scratch);
    // 7.4.4 Rune LowRank overlays (no-op without a lowrank rune).
    applyLowRank(L, "attn_q.weight", normBuf, T, qBuf, scratch);
    writeSlotQkv(L, cache, normBuf, qBuf, T, /*stageRow=*/0, buffers);
    if (diag) {
        dumpStage("q_pos", L, qBuf, T, qDim);
    }

    // Attention: full-causal on full layers (window 0), sliding-513 on SWA.
    const std::size_t window = isSliding ? _config.slidingWindow : 0;
    const float       scale  = _config.attentionScaleFor(headDim);

    // 7.3 Hugin: post-norm/post-RoPE Q, the whole K/V history this attention
    // reads (F32 cache rows [0, totalLen)), and the window, so attention
    // patterns can be rebuilt exactly. No-op unless a stage tap asks.
    tapStage(_gmm, _ops, "Qcur", L, qBuf, T, qDim);
    if (cache.dtype() == KvDtype::F32) {   // only an F32 cache holds plain floats
        const std::size_t src = _config.kvSourceFor(L);
        tapStage(_gmm, _ops, "Kcur", L, static_cast<const float*>(cache.baseK(src)), totalLen, kvDim);
        tapStage(_gmm, _ops, "Vcur", L, static_cast<const float*>(cache.baseV(src)), totalLen, kvDim);
    }

    attendLayer(L, qBuf, cache, T, attnOut, buffers);

    // 7.3 Hugin: per-head attention context before the O-projection, editable
    // (head ablation / scaling previews), plus the exact score scale + window.
    tapStageMutable(_gmm, _ops, "attn_ctx", L, attnOut, T, qDim);
    tapStageHost("attn_scale", L, &scale, 1, 1);
    const float windowF = static_cast<float>(window);
    tapStageHost("attn_window", L, &windowF, 1, 1);

    // Output projection, post-attn norm, residual add.
    _gmm.matmulAsync(oW.type, oW.usmPtr, d_model, qDim, attnOut, T, projOut, scratch);
    applyLowRank(L, "attn_output.weight", attnOut, T, projOut, scratch);
    _ops.rmsNormAsync(projOut, T, d_model,
                      static_cast<const float*>(postAttn.usmPtr), eps, projOut);
    dumpStage("attn_out", L, projOut, T, d_model);
    _ops.addResidualAsync(x, projOut, T * d_model);

    // --- MoE FFN sublayer ------------------------------------------------
    // d = RMS(x) * w_post_attention  (pre-MLP norm)
    _ops.rmsNormAsync(x, T, d_model,
                      static_cast<const float*>(preFfn.usmPtr), eps, normBuf);
    runFfn(L, normBuf, T, buffers);
    float* const moeAccum = buffers.moeAccumBuf.as<float>();
    // f = RMS(moe) * w_post_ffn  (post-MLP norm), then residual add.
    _ops.rmsNormAsync(moeAccum, T, d_model,
                      static_cast<const float*>(postFfn.usmPtr), eps, moeAccum);
    dumpStage("ffn_out", L, moeAccum, T, d_model);
    _ops.addResidualAsync(x, moeAccum, T * d_model);
    dumpStage("l_out", L, x, T, d_model);
}

bool Kolibri1Backend::slabKvDtypeSupported(KvDtype dtype) noexcept {
    return dtype == KvDtype::F32 || dtype == KvDtype::FP16;
}

void Kolibri1Backend::writeSlotQkv(std::size_t L, KvCache& cache, float* xRows, float* qRows,
                                   std::size_t T, std::size_t stageRow, BlockBuffers& buffers) {
    const std::size_t d_model  = _config.embeddingLength;
    const std::size_t headDim  = _config.headDim(L);
    const std::size_t nHeads   = _config.headCount;
    const std::size_t nKvHeads = _config.headCountKvFor(L);
    const std::size_t kvDim    = nKvHeads * headDim;
    const float       eps      = _config.rmsNormEps;
    const bool        isSliding = (L < _config.slidingWindowPattern.size())
                                  && static_cast<bool>(_config.slidingWindowPattern[L]);
    const std::size_t curLen   = cache.length();
    const KvDtype     dtype    = cache.dtype();
    const bool        staged   = dtype == KvDtype::FP16;
    if (!slabKvDtypeSupported(dtype)) {
        throw std::runtime_error("Kolibri1Backend: KV cache dtype must be F32 or FP16");
    }

    // Bienenelfe-1.1 shared-KV consumer: projects only Q. Per-head Q RMSNorm
    // (rows of head_dim); no RoPE (sparse layers are NoPE), no cache write.
    if (!_config.ownsKv(L)) {
        const auto& qNormOnly = requireBlk(_weights, L, "attn_q_norm.weight");
        _ops.rmsNormAsync(qRows, T * nHeads, headDim,
                          static_cast<const float*>(qNormOnly.usmPtr), eps, qRows);
        (void)xRows; (void)stageRow; (void)buffers; (void)d_model;
        return;
    }

    const auto& kW    = requireBlk(_weights, L, "attn_k.weight");
    const auto& vW    = requireBlk(_weights, L, "attn_v.weight");
    const auto& qNorm = requireBlk(_weights, L, "attn_q_norm.weight");
    const auto& kNorm = requireBlk(_weights, L, "attn_k_norm.weight");
    float* const scratch = buffers.matmulScratch.as<float>();

    if (staged && (buffers.kvKFp32Scratch.get() == nullptr || buffers.kvVFp32Scratch.get() == nullptr)) {
        throw std::runtime_error("Kolibri1Backend: FP16 slab KV needs the fp32 K/V staging scratch");
    }
    // F32: project straight into the cache slot at row curLen. FP16: project
    // into fp32 scratch rows, norm + RoPE there (RoPE cannot run on fp16
    // storage), then cast into the cache at curLen.
    float* const kRows = staged ? buffers.kvKFp32Scratch.as<float>() + stageRow * kvDim
                                : cache.writeSlotKf32(L);
    float* const vRows = staged ? buffers.kvVFp32Scratch.as<float>() + stageRow * kvDim
                                : cache.writeSlotVf32(L);
    {
        compute::UnorderedScope u{_ops};
        _gmm.matmulAsync(kW.type, kW.usmPtr, kvDim, d_model, xRows, T, kRows, scratch);
        _gmm.matmulAsync(vW.type, vW.usmPtr, kvDim, d_model, xRows, T, vRows, scratch);
    }
    applyLowRank(L, "attn_k.weight", xRows, T, kRows, scratch);
    applyLowRank(L, "attn_v.weight", xRows, T, vRows, scratch);

    // Per-head QK-RMSNorm (no V norm in Kolibri-1). F32 writes K back at row
    // curLen of the cache; staged works on the scratch rows (offset 0).
    void* const kNormBase = staged ? static_cast<void*>(kRows) : const_cast<void*>(cache.baseK(L));
    _ops.rmsNormQkvAsync(qRows, static_cast<const float*>(qNorm.usmPtr),
                         kNormBase, static_cast<const float*>(kNorm.usmPtr),
                         /*vBase=*/nullptr,
                         T * nHeads, T * nKvHeads, headDim, eps,
                         /*writeOffset=*/staged ? 0 : curLen, kvDim,
                         KvDtype::F32, /*useStagingSlot=*/staged);
    // RoPE only on sliding layers (full-attention layers are NoPE); the angle
    // always starts at curLen, the write stride is 0 on the scratch rows.
    if (isSliding) {
        const float ropeBase = _config.ropeFreqBaseSwa;
        compute::UnorderedScope u{_ops};
        _ops.ropeInPlaceAsync(qRows, T, nHeads, headDim, curLen, ropeBase);
        _ops.ropeInPlaceAsync(kNormBase, T, nKvHeads, headDim, curLen, ropeBase,
                              /*writeOffsetStride=*/staged ? 0 : kvDim, KvDtype::F32);
    }
    // Bienenelfe-1.1 `kv_cache_qat`: sparse-layer K (post-norm) and V are
    // NVFP4-rounded before they reach the cache, as in training. kRows/vRows
    // are the cache rows at curLen (F32) or the staging rows (FP16).
    if (_config.sparseKvNvfp4Round && _config.isSparseAttentionLayer(L)) {
        compute::UnorderedScope u{_ops};
        _ops.nvfp4RoundRowsAsync(kRows, T * kvDim);
        _ops.nvfp4RoundRowsAsync(vRows, T * kvDim);
    }
    if (staged) {
        _ops.kvCommitFp16Async(kRows, const_cast<void*>(cache.baseK(L)), T, kvDim, curLen);
        _ops.kvCommitFp16Async(vRows, const_cast<void*>(cache.baseV(L)), T, kvDim, curLen);
    }
}

void Kolibri1Backend::runBlockBatched(std::size_t               blockIdx,
                                      float*                    x,
                                      std::size_t               nSeq,
                                      std::span<KvCache* const> caches,
                                      BlockBuffers&             buffers,
                                      bool                      diag) {
    // Synchronized batched decode (I-8 / 5.34.9): nSeq lock-step decode rows
    // (each T=1), each owning its own contiguous F32 KvCache at its own length.
    // The position-independent matmuls (Q/K/V/O proj + MoE) run at M=nSeq; only
    // attention + RoPE loop per sequence (per-seq position + cache). Mirrors the
    // single-session runBlock wiring (plain RMSNorm sandwich, NoPE on full-attn,
    // per-head QK-norm, sigmoid-top6 MoE) — see runBlock for the rationale.
    (void)diag;
    const std::size_t L        = blockIdx;
    const std::size_t d_model  = _config.embeddingLength;
    const std::size_t headDim  = _config.headDim(L);
    const std::size_t nHeads   = _config.headCount;
    const std::size_t qDim     = nHeads * headDim;
    const float       eps      = _config.rmsNormEps;

    if (caches.size() != nSeq) {
        throw std::runtime_error("Kolibri1Backend::runBlockBatched: caches.size() != nSeq");
    }
    for (std::size_t i = 0; i < nSeq; ++i) {
        if (caches[i] == nullptr || !slabKvDtypeSupported(caches[i]->dtype())) {
            throw std::runtime_error(
                "Kolibri1Backend::runBlockBatched: batched decode needs a non-null F32 or FP16 KV cache per slot");
        }
    }

    const auto& attnNorm = requireBlk(_weights, L, "attn_norm.weight");
    const auto& qW       = requireBlk(_weights, L, "attn_q.weight");
    const auto& oW       = requireBlk(_weights, L, "attn_output.weight");
    const auto& postAttn = requireBlk(_weights, L, "post_attn_norm.weight");
    const auto& preFfn   = requireBlk(_weights, L, "post_attention_norm.weight");
    const auto& postFfn  = requireBlk(_weights, L, "post_ffn_norm.weight");

    float* const normBuf  = buffers.normBuf.as<float>();
    float* const qBuf     = buffers.qBuf.as<float>();
    float* const attnOut  = buffers.attnOut.as<float>();
    float* const projOut  = buffers.projOut.as<float>();
    float* const scratch  = buffers.matmulScratch.as<float>();

    // --- attention: batched pre-norm + Q proj --------------------------
    _ops.rmsNormAsync(x, nSeq, d_model,
                      static_cast<const float*>(attnNorm.usmPtr), eps, normBuf);
    _gmm.matmulAsync(qW.type, qW.usmPtr, qDim, d_model, normBuf, nSeq, qBuf, scratch);
    applyLowRank(L, "attn_q.weight", normBuf, nSeq, qBuf, scratch);

    // --- per-sequence K/V proj + fused QK-norm + RoPE + attention -------
    // Byte-identical to the single-session runBlock attention (T=1) per slot,
    // just looped over the nSeq independent caches (the matmuls above already
    // amortised the weight read at M=nSeq).
    for (std::size_t i = 0; i < nSeq; ++i) {
        KvCache&          cache    = *caches[i];
        float* const      xRow     = normBuf + i * d_model;
        float* const      qRow     = qBuf    + i * qDim;
        float* const      aRow     = attnOut + i * qDim;
        // K/V proj + QK-norm + RoPE into the slot (F32 in place, FP16 staged
        // through scratch row i), same math as the single-session runBlock.
        writeSlotQkv(L, cache, xRow, qRow, 1, /*stageRow=*/i, buffers);
        attendLayer(L, qRow, cache, 1, aRow, buffers);
    }

    // --- batched O proj + post-attn norm + residual ---------------------
    _gmm.matmulAsync(oW.type, oW.usmPtr, d_model, qDim, attnOut, nSeq, projOut, scratch);
    applyLowRank(L, "attn_output.weight", attnOut, nSeq, projOut, scratch);
    _ops.rmsNormAsync(projOut, nSeq, d_model,
                      static_cast<const float*>(postAttn.usmPtr), eps, projOut);
    _ops.addResidualAsync(x, projOut, nSeq * d_model);

    // --- MoE FFN sublayer (batched T=nSeq; FP4-TC fused-K when NVFP4) ----
    _ops.rmsNormAsync(x, nSeq, d_model,
                      static_cast<const float*>(preFfn.usmPtr), eps, normBuf);
    runFfn(L, normBuf, nSeq, buffers);
    float* const moeAccum = buffers.moeAccumBuf.as<float>();
    _ops.rmsNormAsync(moeAccum, nSeq, d_model,
                      static_cast<const float*>(postFfn.usmPtr), eps, moeAccum);
    _ops.addResidualAsync(x, moeAccum, nSeq * d_model);
}

void Kolibri1Backend::runBlockRagged(std::size_t                  blockIdx,
                                     float*                       x,
                                     std::span<KvCache* const>    caches,
                                     std::span<const std::size_t> seqT,
                                     BlockBuffers&                buffers) {
    // 5.34.36: the fold forward on the slab substrate. Slot s owns rows
    // [off_s, off_s + seqT[s]) of x and appends them at its own cache length.
    // Q/O projections and the MoE run once at M = R (all rows: the expert
    // weights are read once for decode rows and the prefill chunk together);
    // K/V projection, QK-norm, RoPE and attention run per slot at M = seqT[s],
    // exactly as runBlock (T > 1) / runBlockBatched (T = 1) do per slot.
    const std::size_t L        = blockIdx;
    const std::size_t d_model  = _config.embeddingLength;
    const std::size_t headDim  = _config.headDim(L);
    const std::size_t nHeads   = _config.headCount;
    const std::size_t qDim     = nHeads * headDim;
    const float       eps      = _config.rmsNormEps;

    if (caches.size() != seqT.size() || caches.empty()) {
        throw std::runtime_error(
            "Kolibri1Backend::runBlockRagged: caches/seqT size mismatch or empty");
    }
    std::size_t R = 0;
    for (std::size_t s = 0; s < caches.size(); ++s) {
        if (caches[s] == nullptr || !slabKvDtypeSupported(caches[s]->dtype()) || seqT[s] == 0) {
            throw std::runtime_error(
                "Kolibri1Backend::runBlockRagged: needs a non-null F32 or FP16 KV cache and "
                "seqT > 0 per slot");
        }
        R += seqT[s];
    }

    const auto& attnNorm = requireBlk(_weights, L, "attn_norm.weight");
    const auto& qW       = requireBlk(_weights, L, "attn_q.weight");
    const auto& oW       = requireBlk(_weights, L, "attn_output.weight");
    const auto& postAttn = requireBlk(_weights, L, "post_attn_norm.weight");
    const auto& preFfn   = requireBlk(_weights, L, "post_attention_norm.weight");
    const auto& postFfn  = requireBlk(_weights, L, "post_ffn_norm.weight");

    float* const normBuf  = buffers.normBuf.as<float>();
    float* const qBuf     = buffers.qBuf.as<float>();
    float* const attnOut  = buffers.attnOut.as<float>();
    float* const projOut  = buffers.projOut.as<float>();
    float* const scratch  = buffers.matmulScratch.as<float>();

    // --- attention: pre-norm + Q proj over all R rows --------------------
    _ops.rmsNormAsync(x, R, d_model,
                      static_cast<const float*>(attnNorm.usmPtr), eps, normBuf);
    _gmm.matmulAsync(qW.type, qW.usmPtr, qDim, d_model, normBuf, R, qBuf, scratch);
    applyLowRank(L, "attn_q.weight", normBuf, R, qBuf, scratch);

    // --- per slot: K/V proj into its cache, QK-norm, RoPE, attention -----
    std::size_t off = 0;
    for (std::size_t s = 0; s < caches.size(); ++s) {
        KvCache&          cache    = *caches[s];
        const std::size_t T        = seqT[s];
        const std::size_t curLen   = cache.length();
        const std::size_t totalLen = curLen + T;
        if (totalLen > cache.maxSeq()) {
            throw std::runtime_error(
                "Kolibri1Backend::runBlockRagged: slot rows overflow the slab context cap");
        }
        float* const xRows = normBuf + off * d_model;
        float* const qRows = qBuf    + off * qDim;
        float* const aRows = attnOut + off * qDim;
        // K/V proj + QK-norm + RoPE (F32 in place, FP16 staged through the
        // scratch rows of this slot's chunk).
        writeSlotQkv(L, cache, xRows, qRows, T, /*stageRow=*/off, buffers);
        attendLayer(L, qRows, cache, T, aRows, buffers);
        off += T;
    }

    // --- O proj + post-attn norm + residual over all R rows --------------
    _gmm.matmulAsync(oW.type, oW.usmPtr, d_model, qDim, attnOut, R, projOut, scratch);
    applyLowRank(L, "attn_output.weight", attnOut, R, projOut, scratch);
    _ops.rmsNormAsync(projOut, R, d_model,
                      static_cast<const float*>(postAttn.usmPtr), eps, projOut);
    _ops.addResidualAsync(x, projOut, R * d_model);

    // --- MoE FFN over all R rows (grouped FP4-TC path once R >= its min T)
    _ops.rmsNormAsync(x, R, d_model,
                      static_cast<const float*>(preFfn.usmPtr), eps, normBuf);
    runFfn(L, normBuf, R, buffers);
    float* const moeAccum = buffers.moeAccumBuf.as<float>();
    _ops.rmsNormAsync(moeAccum, R, d_model,
                      static_cast<const float*>(postFfn.usmPtr), eps, moeAccum);
    _ops.addResidualAsync(x, moeAccum, R * d_model);
}

void Kolibri1Backend::attendLayer(std::size_t L, const float* qRows, KvCache& cache,
                                  std::size_t T, float* out, BlockBuffers& buffers) {
    const std::size_t headDim  = _config.headDim(L);
    const std::size_t nHeads   = _config.headCount;
    const std::size_t nKvHeads = _config.headCountKvFor(L);
    const std::size_t curLen   = cache.length();
    const std::size_t totalLen = curLen + T;
    const float       scale    = _config.attentionScaleFor(headDim);
    const bool isSliding = (L < _config.slidingWindowPattern.size())
                           && static_cast<bool>(_config.slidingWindowPattern[L]);
    // Shared-KV consumers read their source layer's cache, which that layer
    // (earlier in this forward) has already extended to totalLen.
    const std::size_t src = _config.kvSourceFor(L);

    if (!_config.isSparseAttentionLayer(L)) {
        _ops.attentionAsync(qRows, cache.baseK(src), cache.baseV(src),
                            /*T_q=*/T, /*T_k=*/totalLen, nHeads, nKvHeads, headDim,
                            /*positionOffset=*/curLen, scale, out,
                            isSliding ? _config.slidingWindow : 0, cache.dtype());
        return;
    }

    // Bienenelfe-1.1 sparse layer. While every row attends to all its keys
    // (totalLen <= sinks + top-k + recent) it is exactly dense causal NoPE
    // attention, so the regular fast path runs.
    const std::size_t nSink  = _config.indexSinkTokens;
    const std::size_t nLocal = _config.indexLocalTokens;
    const std::size_t topK   = _config.indexTopK;
    if (totalLen <= nSink + topK + nLocal) {
        _ops.attentionAsync(qRows, cache.baseK(src), cache.baseV(src),
                            T, totalLen, nHeads, nKvHeads, headDim, curLen, scale, out,
                            /*slidingWindow=*/0, cache.dtype());
        return;
    }
    // Above the pool the reference adds a coarse 16-token block selection;
    // not implemented yet (roadmap 5.40.5 long-context follow-up).
    if (totalLen > _config.indexPoolSize) {
        throw std::runtime_error(
            "Kolibri1Backend: Bienenelfe-1.1 contexts above " +
            std::to_string(_config.indexPoolSize) +
            " tokens need the coarse block selection (not implemented)");
    }
    if (buffers.sparseScores.get() == nullptr || buffers.sparseIdx.get() == nullptr
        || T > buffers.maxT || totalLen > buffers.maxSeq) {
        throw std::runtime_error("Kolibri1Backend: sparse-attention scratch missing or too small");
    }
    // Indexers and reindexers run the same fine selection while the pool holds
    // the whole context (<= index_pool_size keys), each with its own queries.
    auto* const idx = buffers.sparseIdx.as<std::int32_t>();
    _ops.sparseIndexSelectAsync(qRows, cache.baseK(src), cache.dtype(), T, curLen,
                                nHeads, nKvHeads, headDim, _config.indexRouteHeads,
                                nSink, nLocal, topK, buffers.sparseScores.as<float>(),
                                /*ldS=*/buffers.maxSeq, idx);
    _ops.attentionSparseAsync(qRows, cache.baseK(src), cache.baseV(src), cache.dtype(), T,
                              nHeads, nKvHeads, headDim, curLen, scale, idx, nSink, nLocal,
                              topK, out);
}

void Kolibri1Backend::runFfn(std::size_t blockIdx, const float* din, std::size_t T,
                             BlockBuffers& buffers) {
    if (!_config.isDenseLeadLayer(blockIdx)) {
        runKolibriMoe(blockIdx, din, T, buffers);
        return;
    }
    // Bienenelfe-1.1 dense lead: SwiGLU MLP, result into moeAccumBuf like the
    // MoE path so the caller's post-FFN norm + residual stay unchanged.
    const std::size_t d_model = _config.embeddingLength;
    const std::size_t nFf     = _config.denseLeadFeedForwardLength;
    const auto& gW = requireBlk(_weights, blockIdx, "ffn_gate.weight");
    const auto& uW = requireBlk(_weights, blockIdx, "ffn_up.weight");
    const auto& dW = requireBlk(_weights, blockIdx, "ffn_down.weight");
    float* const gateOut  = buffers.gateOut.as<float>();
    float* const upOut    = buffers.upOut.as<float>();
    float* const moeAccum = buffers.moeAccumBuf.as<float>();
    float* const scratch  = buffers.matmulScratch.as<float>();
    {
        compute::UnorderedScope u{_ops};
        _gmm.matmulAsync(gW.type, gW.usmPtr, nFf, d_model, din, T, gateOut, scratch);
        _gmm.matmulAsync(uW.type, uW.usmPtr, nFf, d_model, din, T, upOut, scratch);
    }
    _ops.siluMulAsync(gateOut, upOut, T * nFf);
    _gmm.matmulAsync(dW.type, dW.usmPtr, d_model, nFf, gateOut, T, moeAccum, scratch);
}

void Kolibri1Backend::runKolibriMoe(std::size_t blockIdx, const float* din,
                                    std::size_t T, BlockBuffers& buffers) {
    const std::size_t d_model   = _config.embeddingLength;
    const std::size_t nExperts  = _config.expertCount;          // 384
    const std::size_t K         = _config.expertUsedCount;      // 6
    const std::size_t nFfExp    = _config.expertFeedForwardLength;        // 512
    const std::size_t nFfShexp  = _config.expertSharedFeedForwardLength;  // 512

    const auto& routerW = requireBlk(_weights, blockIdx, "ffn_gate_inp.weight");
    const auto& biasT   = requireBlk(_weights, blockIdx, "exp_probs_b.weight");
    const auto& gExps   = requireBlk(_weights, blockIdx, "ffn_gate_exps.weight");
    const auto& uExps   = requireBlk(_weights, blockIdx, "ffn_up_exps.weight");
    const auto& dExps   = requireBlk(_weights, blockIdx, "ffn_down_exps.weight");

    float* const gateOut   = buffers.gateOut.as<float>();
    float* const upOut     = buffers.upOut.as<float>();
    float* const expertOut = buffers.expertOutBuf.as<float>();
    float* const moeAccum  = buffers.moeAccumBuf.as<float>();
    float* const scratch   = buffers.matmulScratch.as<float>();

    // --- router: logits = din @ gate^T  [T, nExperts] --------------------
    // Reuse gateOut as the logits buffer (freed before the expert loop below;
    // [maxT, ff] >= [T, nExperts] since nExperts <= ff capacity).
    // Sigmoid top-6 with DeepSeek-V3-style bias: SELECT on (logits + bias),
    // WEIGHT by sigmoid(unbiased logit), NO renormalisation (norm_topk_prob
    // false). Bias affects selection only.
    float* const       logits = gateOut;
    const float* const bias   = static_cast<const float*>(biasT.usmPtr);

    // Device-side router keeps the whole MoE block on-stream (no per-layer host
    // sync). Only on the FP4-TC path, where the fused-K kernels read the routing
    // from the per-token USM slots the device kernel writes. The FP8 fallback
    // keeps the host selection (its per-token GEMV loop reads _selIdx on the CPU).
    const bool useDeviceRouter =
        (gExps.type == core::gguf::GgmlType::NVFP4_TC)
        && _ops.moeSigmoidTopKRouteBiasDeviceAvailable();

    if (useDeviceRouter) {
        _gmm.matmulAsync(routerW.type, routerW.usmPtr, nExperts, d_model, din, T,
                         logits, scratch);
        (void)applyExpertMask(blockIdx, logits, T);   // 7.3 rune expert disable
        _ops.moeSigmoidTopKRouteBiasDeviceAsync(
            logits, bias,
            buffers.moePrefillExpIdx.as<std::int32_t>(),
            buffers.moePrefillKw.as<float>(),
            T, nExperts, K, /*wScale=*/1.0F);
    } else {
        _gmm.matmul(routerW.type, routerW.usmPtr, nExperts, d_model, din, T,
                    logits, scratch);  // synchronous — host reads logits next
        if (applyExpertMask(blockIdx, logits, T)) {   // 7.3 rune expert disable
            _gmm.sync();
        }
        _selIdx.assign(T * K, 0);
        _selW.assign(T * K, 0.0F);
        std::vector<char> chosen(nExperts);
        for (std::size_t t = 0; t < T; ++t) {
            const float* lg = logits + t * nExperts;
            std::fill(chosen.begin(), chosen.end(), char{0});
            for (std::size_t k = 0; k < K; ++k) {
                int   best      = -1;
                float bestScore = -std::numeric_limits<float>::infinity();
                for (std::size_t e = 0; e < nExperts; ++e) {
                    if (chosen[e]) continue;
                    const float sc = lg[e] + bias[e];
                    if (sc > bestScore) { bestScore = sc; best = static_cast<int>(e); }
                }
                chosen[static_cast<std::size_t>(best)] = 1;
                _selIdx[t * K + k] = best;
                _selW[t * K + k]   = 1.0F / (1.0F + std::exp(-lg[static_cast<std::size_t>(best)]));
            }
        }
    }
    // 7.2 Hugin: the routing actually taken (no-op unless a stage tap asks).
    if (useDeviceRouter) {
        tapStageI32(_gmm, _ops, "moe_topk_idx", blockIdx,
                    buffers.moePrefillExpIdx.as<std::int32_t>(), T, K);
        tapStage(_gmm, _ops, "moe_topk_w", blockIdx, buffers.moePrefillKw.as<float>(), T, K);
    } else {
        tapStageHostI32("moe_topk_idx", blockIdx, _selIdx.data(), T, K);
        tapStageHost("moe_topk_w", blockIdx, _selW.data(), T, K);
    }

    _ops.zeroAsync(moeAccum, T * d_model);

    if (gExps.type == core::gguf::GgmlType::NVFP4_TC) {
        // --- routed experts, FP4-tensor-core fused-K (I-9 / 5.34.10) --------
        // One launch each for gate+up and down over all T rows x K experts,
        // instead of the T*K*3 per-token GEMVs below. Routing rides the per-token
        // USM slots (moePrefillExpIdx/Kw) — written on-device by the sigmoid-top-K
        // bias router (useDeviceRouter) or copied from the host selection.
        // moeGateCompact holds the [T*K, nFfExp] silu(gate)*up activation the down
        // kernel consumes.
        namespace mo = core::modelopt;
        float* const gateActAll = buffers.moeGateCompact.as<float>();
        auto* const  expIdx     = buffers.moePrefillExpIdx.as<std::int32_t>();
        auto* const  kwDev      = buffers.moePrefillKw.as<float>();
        if (!useDeviceRouter) {
            // Host selection path: copy the host indices/weights into the USM
            // slots. (The device router already wrote them in place.)
            for (std::size_t i = 0; i < T * K; ++i) {
                expIdx[i] = _selIdx[i];
                kwDev[i]  = _selW[i];
            }
        }
        // 5.34.33: long prefill chunks take the FP4-TC grouped GEMM — every
        // routed expert is read once per chunk instead of K experts per token.
        // Not for the REAP norm probe below (it needs the fused-K down kernel).
        MoeGroupedTcRunner grouped{_ops, _moeSiluFuse};
        if (_moeGroupEnabled && _moeGroupedMinT > 0 && T >= _moeGroupedMinT &&
            _ops.supportsMoeGrouping() &&
            !stageTapWants("moe_expert_norm", blockIdx) &&
            grouped.available(gExps, uExps, dExps)) {
            const std::size_t R = T * K;
            auto* const expOffset = buffers.moeGroupOffset.as<std::int32_t>();
            auto* const rowSrcTok = buffers.moeGroupRowTok.as<std::int32_t>();
            float* const rowKw    = buffers.moeGroupRowKw.as<float>();
            auto* const asnToRow  = buffers.moeGroupAsnRow.as<std::int32_t>();
            _ops.moeGroupBuildAsync(expIdx, kwDev, expOffset, rowSrcTok, rowKw,
                                    asnToRow, R, nExperts, K);
            // Overwrites moeAccum with the weighted routed sum (token order).
            grouped.run(
                buffers, din, gExps, uExps, dExps, expOffset, asnToRow,
                rowSrcTok, kwDev, moeAccum, R, nExperts, K, d_model, nFfExp, T);
            runKolibriSharedExpert(blockIdx, din, T, buffers);
            return;
        }
        const std::size_t sfbGu = mo::moeSwizzledScaleStride(nFfExp, d_model / 16);
        const std::size_t sfbDn = mo::moeSwizzledScaleStride(d_model, nFfExp / 16);
        _gmm.moeGateUpFusedKTcBatchedAsync(
            din, gExps.tcNibblePtr, uExps.tcNibblePtr,
            gExps.tcSfbPtr, uExps.tcSfbPtr,
            static_cast<const float*>(gExps.tcGlobalsPtr),
            static_cast<const float*>(uExps.tcGlobalsPtr),
            expIdx, gateActAll, T, d_model, nFfExp, K, sfbGu);
        // 7.9 Hugin: ||f_j(x)|| per (token, slot) for REAP saliency. The down
        // kernel is linear in the slot weights, so one extra launch per slot
        // with a one-hot weight yields exactly that slot's expert output, from
        // the same kernel as the real forward. Probe-only; serving never asks.
        if (stageTapWants("moe_expert_norm", blockIdx)) {
            _gmm.sync();   // device router writes kwDev on the stream
            const std::vector<float> kwSaved(kwDev, kwDev + T * K);
            std::vector<float>       norms(T * K, 0.0F);
            std::vector<float>       rows(T * d_model);
            for (std::size_t k = 0; k < K; ++k) {
                for (std::size_t i = 0; i < T * K; ++i) {
                    kwDev[i] = (i % K == k) ? 1.0F : 0.0F;
                }
                _ops.zeroAsync(expertOut, T * d_model);
                _gmm.moeDownFusedKTcBatchedAsync(
                    gateActAll, dExps.tcNibblePtr, dExps.tcSfbPtr,
                    static_cast<const float*>(dExps.tcGlobalsPtr),
                    expIdx, kwDev, expertOut, T, nFfExp, d_model, K, sfbDn);
                _gmm.sync();
                _ops.readbackToHost(rows.data(), expertOut, T * d_model * sizeof(float));
                for (std::size_t t = 0; t < T; ++t) {
                    double sq = 0.0;
                    for (std::size_t c = 0; c < d_model; ++c) {
                        const double v = rows[t * d_model + c];
                        sq += v * v;
                    }
                    norms[t * K + k] = static_cast<float>(std::sqrt(sq));
                }
            }
            std::copy(kwSaved.begin(), kwSaved.end(), kwDev);
            tapStageHost("moe_expert_norm", blockIdx, norms.data(), T, K);
        }
        _gmm.moeDownFusedKTcBatchedAsync(
            gateActAll, dExps.tcNibblePtr, dExps.tcSfbPtr,
            static_cast<const float*>(dExps.tcGlobalsPtr),
            expIdx, kwDev, moeAccum, T, nFfExp, d_model, K, sfbDn);
    } else {
        // --- routed experts (sequential per-token FP8 GEMV) ----------------
        // Per-expert byte strides for the stacked FP8_E4M3 32-block banks
        // (34 B / 32 elems). gate/up: [nFfExp, d_model]; down: [d_model, nFfExp].
        constexpr std::size_t kBlkElems = 32, kBlkBytes = 34;
        const std::size_t bytesGU   = (nFfExp * d_model / kBlkElems) * kBlkBytes;
        const std::size_t bytesDown = (d_model * nFfExp / kBlkElems) * kBlkBytes;
        const auto* const gateBase = static_cast<const std::uint8_t*>(gExps.usmPtr);
        const auto* const upBase   = static_cast<const std::uint8_t*>(uExps.usmPtr);
        const auto* const downBase = static_cast<const std::uint8_t*>(dExps.usmPtr);

        const bool tapNorms = stageTapWants("moe_expert_norm", blockIdx);   // 7.9 Hugin
        std::vector<float> norms(tapNorms ? T * K : 0);
        std::vector<float> row(tapNorms ? d_model : 0);
        for (std::size_t t = 0; t < T; ++t) {
            const float* const xt     = din      + t * d_model;
            float* const       accumT = moeAccum + t * d_model;
            for (std::size_t k = 0; k < K; ++k) {
                const std::size_t e  = static_cast<std::size_t>(_selIdx[t * K + k]);
                const float       wk = _selW[t * K + k];
                const void* Wg = gateBase + e * bytesGU;
                const void* Wu = upBase   + e * bytesGU;
                const void* Wd = downBase + e * bytesDown;
                _gmm.matmulAsync(gExps.type, Wg, nFfExp, d_model, xt, 1, gateOut, scratch);
                _gmm.matmulAsync(uExps.type, Wu, nFfExp, d_model, xt, 1, upOut,   scratch);
                _ops.siluMulAsync(gateOut, upOut, nFfExp);          // silu(gate)*up
                _gmm.matmulAsync(dExps.type, Wd, d_model, nFfExp, gateOut, 1, expertOut, scratch);
                if (tapNorms) {
                    _gmm.sync();
                    _ops.readbackToHost(row.data(), expertOut, d_model * sizeof(float));
                    double sq = 0.0;
                    for (const float v : row) {
                        sq += static_cast<double>(v) * v;
                    }
                    norms[t * K + k] = static_cast<float>(std::sqrt(sq));
                }
                _ops.scaledAddResidualAsync(accumT, expertOut, wk, d_model);
            }
        }
        if (tapNorms) {
            tapStageHost("moe_expert_norm", blockIdx, norms.data(), T, K);
        }
    }

    runKolibriSharedExpert(blockIdx, din, T, buffers);
}

void Kolibri1Backend::runKolibriSharedExpert(std::size_t blockIdx, const float* din,
                                             std::size_t T, BlockBuffers& buffers) {
    const std::size_t d_model  = _config.embeddingLength;
    const std::size_t nFfShexp = _config.expertSharedFeedForwardLength;  // 512
    float* const gateOut   = buffers.gateOut.as<float>();
    float* const upOut     = buffers.upOut.as<float>();
    float* const expertOut = buffers.expertOutBuf.as<float>();
    float* const moeAccum  = buffers.moeAccumBuf.as<float>();
    float* const scratch   = buffers.matmulScratch.as<float>();

    // --- always-on shared expert (ungated SwiGLU), added to the accum -----
    const auto& gSh = requireBlk(_weights, blockIdx, "ffn_gate_shexp.weight");
    const auto& uSh = requireBlk(_weights, blockIdx, "ffn_up_shexp.weight");
    const auto& dSh = requireBlk(_weights, blockIdx, "ffn_down_shexp.weight");
    _gmm.matmulAsync(gSh.type, gSh.usmPtr, nFfShexp, d_model, din, T, gateOut, scratch);
    _gmm.matmulAsync(uSh.type, uSh.usmPtr, nFfShexp, d_model, din, T, upOut,   scratch);
    applyLowRank(blockIdx, "ffn_gate_shexp.weight", din, T, gateOut, scratch);
    applyLowRank(blockIdx, "ffn_up_shexp.weight", din, T, upOut, scratch);
    _ops.siluMulAsync(gateOut, upOut, T * nFfShexp);
    _gmm.matmulAsync(dSh.type, dSh.usmPtr, d_model, nFfShexp, gateOut, T, expertOut, scratch);
    applyLowRank(blockIdx, "ffn_down_shexp.weight", gateOut, T, expertOut, scratch);
    _ops.addResidualAsync(moeAccum, expertOut, T * d_model);
}

void Kolibri1Backend::dumpStage(const char* stage, std::size_t blockIdx,
                                const float* p, std::size_t Trow,
                                std::size_t dim) {
    if (_parityDumpPrefix.empty()) {
        return;
    }
    _gmm.sync();  // the buffer is managed USM; make the device writes visible
    const std::string path = _parityDumpPrefix + "-blk" + std::to_string(blockIdx)
                             + "-" + stage + ".bin";
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        return;
    }
    const std::uint32_t hdr[3] = {static_cast<std::uint32_t>(blockIdx),
                                  static_cast<std::uint32_t>(Trow),
                                  static_cast<std::uint32_t>(dim)};
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(p),
            static_cast<std::streamsize>(Trow * dim * sizeof(float)));
}

std::vector<std::size_t> Kolibri1Backend::kvDimPerLayer() const {
    std::vector<std::size_t> dims;
    dims.reserve(_config.blockCount);
    for (std::size_t l = 0; l < _config.blockCount; ++l) {
        dims.push_back(static_cast<std::size_t>(_config.headCountKvFor(l))
                       * _config.headDim(l));
    }
    return dims;
}

std::pair<std::size_t, std::size_t> Kolibri1Backend::maxQKVDims() const {
    const std::size_t qDim =
        static_cast<std::size_t>(_config.headCount) * _config.headDim();
    std::size_t kvDimMax = 0;
    for (std::size_t l = 0; l < _config.blockCount; ++l) {
        kvDimMax = std::max(kvDimMax,
                            static_cast<std::size_t>(_config.headCountKvFor(l))
                                * _config.headDim(l));
    }
    return {qDim, kvDimMax};
}

ArchCapabilities Kolibri1Backend::computeCapabilities() const {
    // Pure-attention MoE. I-8 (5.34.9): synchronized batched decode is wired
    // (runBlockBatched — per-seq F32 caches, matmuls at M=nSeq, MoE via the
    // FP4-TC batched fused-K path at T=nSeq), so the ContinuousBatcher can serve
    // conc>1. CLR-safe MoE decode (device-side routing) stays off — the router
    // top-6 select-on-bias is a host read. Everything else keeps the
    // conservative pure-attention defaults.
    ArchCapabilities caps{};
    caps.supportsBatchedDecode = true;
    caps.lmHeadExact           = true;   // BF16 lm_head (checkpoint dtype), F32 activations
    caps.supportsRaggedSlab    = true;   // 5.34.36 runBlockRagged (slab fold)
    caps.supportsSlabKvFp16    = true;   // 5.34.37 FP16 slab KV (staged commit)
    caps.supportsSlabPrefixResume = true;   // 5.34.15 warm-slot prefix reuse
    return caps;
}

} // namespace mimirmind::runtime::arch
