// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "runtime/serving/SlabDecodeStepper.hpp"

#include "compute/ComputeMatmul.hpp"
#include "compute/ComputeOps.hpp"
#include "compute/Embedding.hpp"
#include "core/gpu/AllocCategory.hpp"
#include "core/gguf/GgufTypes.hpp"
#include "runtime/BlockBuffers.hpp"
#include "runtime/KvCache.hpp"
#include "runtime/arch/ArchBackend.hpp"
#include "runtime/serving/KvCacheSlabPool.hpp"
#include "runtime/serving/SlotSampling.hpp"
#include "runtime/TokenLogprobs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace mimirmind::runtime::serving {

SlabDecodeStepper::SlabDecodeStepper(compute::ComputeOps&    ops,
                                     compute::ComputeMatmul& gmm,
                                     arch::ArchBackend&      backend,
                                     KvCacheSlabPool&        slabPool,
                                     const Weights&          weights,
                                     const Dims&             dims,
                                     std::size_t             maxPrefillT)
    : _ops(ops),
      _gmm(gmm),
      _backend(backend),
      _slab(slabPool),
      _w(weights),
      _dims(dims),
      _embedScale(dims.scaleEmbedding
                      ? std::sqrt(static_cast<float>(dims.dModel))
                      : 1.0F),
      _capacity(slabPool.capacity()),
      _maxPrefillT(maxPrefillT)
{
    if (_capacity == 0) {
        throw std::invalid_argument(
            "SlabDecodeStepper: slab pool capacity must be > 0");
    }
    if (_maxPrefillT == 0) {
        throw std::invalid_argument(
            "SlabDecodeStepper: maxPrefillT must be > 0");
    }
    if (_w.tokEmb == nullptr || _w.outNorm == nullptr || _w.lmHead == nullptr) {
        throw std::invalid_argument(
            "SlabDecodeStepper: weight tensors must be non-null");
    }
    if (_dims.dModel == 0 || _dims.vocabLm == 0 || _dims.blockCount == 0) {
        throw std::invalid_argument(
            "SlabDecodeStepper: dModel / vocabLm / blockCount must be > 0");
    }

    // Blocked-NVFP4 lm_head gate: use the ".nv" sibling (if the loader built
    // one) only up to this batch size. Default 1 (single-user only); higher
    // values are for A/B once a crossover is found. env "0" disables.
    if (const char* lhe = std::getenv("MIMIRMIND_LMHEAD_NVFP4")) {
        _lmHeadNvMaxT = std::atoi(lhe);
    }

    // Decode scratch is sized for the wider of the decode batch (`_capacity`
    // rows) and one prefill chunk (`_maxPrefillT` rows) so the shared final-
    // norm / lm-head buffers cover the prefill first-token sample too.
    const std::size_t maxRows = std::max(_capacity, _maxPrefillT);
    // 5.34.35 — serving-session buffers (hidden rows, logits), as the paged
    // serving path books them.
    core::gpu::ScopedAllocCategory _sc{core::gpu::AllocCategory::Session};
    _xBuf    = _ops.allocate(_capacity   * _dims.dModel  * sizeof(float));
    _normBuf = _ops.allocate(maxRows     * _dims.dModel  * sizeof(float));
    _logits  = _ops.allocate(maxRows     * _dims.vocabLm * sizeof(float));
    _lmScr   = _ops.allocate(std::max(_dims.dModel, _dims.vocabLm) * sizeof(float));
    _xBufP   = _ops.allocate(_maxPrefillT * _dims.dModel * sizeof(float));
    _hostLogits.resize(maxRows * _dims.vocabLm);
    _caches.reserve(_capacity);
}

std::int32_t SlabDecodeStepper::prefillSlot(
        std::size_t                   slot,
        std::span<const std::int32_t> tokens,
        BlockBuffers&                 prefillSb,
        bool                          produceToken,
        SlotSampling&                 sampling,
        runtime::TokenLogprobs*       outLp) {
    const std::size_t T = tokens.size();
    if (T == 0) {
        return -1;
    }
    if (slot >= _capacity) {
        throw std::out_of_range(
            "SlabDecodeStepper::prefillSlot: slot " + std::to_string(slot) +
            " >= capacity " + std::to_string(_capacity));
    }
    if (T > _maxPrefillT) {
        throw std::invalid_argument(
            "SlabDecodeStepper::prefillSlot: chunk " + std::to_string(T) +
            " > maxPrefillT " + std::to_string(_maxPrefillT));
    }
    KvCache& cache = _slab.slot(slot);
    if (cache.length() + T > cache.maxSeq()) {
        throw std::out_of_range(
            "SlabDecodeStepper::prefillSlot: chunk overflows slab context cap");
    }

    float* const xBufP = _xBufP.as<float>();
    compute::embeddingLookup(_w.tokEmb->type, _w.tokEmb->usmPtr,
                             _dims.dModel, _dims.vocabEmb, tokens, xBufP);
    if (_dims.scaleEmbedding) {
        _ops.mulScalarAsync(xBufP, _embedScale, T * _dims.dModel);
    }
    _backend.prepareForward(tokens, xBufP, T);

    // Single-sequence T>1 forward into this slot's slab, appending at the
    // slab's current length. Drain per block on long prompts (the Xe-LPG
    // long-prefill safety cadence — mirrors InferenceEngine's prefill).
    constexpr std::size_t kPrefillDrainThreshold = 256;
    const bool drainPerBlock = T > kPrefillDrainThreshold;
    for (std::size_t b = 0; b < _dims.blockCount; ++b) {
        _backend.runBlock(b, xBufP, T, cache, prefillSb, /*traceBlock0=*/false);
        _backend.applyResidualSteer(b, xBufP, T);
        if (drainPerBlock) {
            _ops.flush();
        }
    }
    cache.commit(T);

    if (!produceToken) {
        return -1;
    }

    // Greedy first token from the last prompt row.
    float* const lastRow = xBufP + (T - 1) * _dims.dModel;
    float* const normBuf = _normBuf.as<float>();
    float* const logits  = _logits.as<float>();
    _ops.rmsNormAsync(lastRow, 1, _dims.dModel,
                      static_cast<const float*>(_w.outNorm->usmPtr),
                      _dims.rmsNormEps, normBuf);
    // Prefill first-token logits are M=1 -> use the blocked-NVFP4 lm_head
    // sibling when enabled (1 <= maxT); it is bandwidth-optimal at M=1.
    const core::gguf::GgufTensor* lhP =
        (_w.lmHeadNv != nullptr && 1 <= _lmHeadNvMaxT) ? _w.lmHeadNv : _w.lmHead;
    {
        const compute::ScopedExactBf16 exactHead{_gmm, _backend.capabilities().lmHeadExact};
        _gmm.matmul(lhP->type, lhP->usmPtr, _dims.vocabLm, _dims.dModel,
                    normBuf, 1, logits, _lmScr.as<float>());
    }
    _ops.flush();
    _ops.readbackToHost(_hostLogits.data(), logits, _dims.vocabLm * sizeof(float));
    // First token through the slot's sampling state (argmax when greedy).
    return sampling.select(slot, std::span<float>(_hostLogits.data(), _dims.vocabLm),
                           outLp);
}

void SlabDecodeStepper::step(std::span<const std::int32_t>        tokens,
                             std::span<std::int32_t>              outTokens,
                             BlockBuffers&                        sb,
                             SlotSampling&                        sampling,
                             std::vector<runtime::TokenLogprobs>* outLp) {
    const std::size_t nSeq = tokens.size();
    if (nSeq == 0) {
        return;
    }
    if (nSeq > _capacity) {
        throw std::out_of_range(
            "SlabDecodeStepper::step: nSeq " + std::to_string(nSeq) +
            " > capacity " + std::to_string(_capacity));
    }
    if (outTokens.size() != nSeq) {
        throw std::invalid_argument(
            "SlabDecodeStepper::step: outTokens size != tokens size");
    }

    float* const xBuf   = _xBuf.as<float>();
    float* const normBuf = _normBuf.as<float>();
    float* const logits = _logits.as<float>();

    // Row-parallel embedding lookup for the nSeq input tokens.
    compute::embeddingLookup(_w.tokEmb->type, _w.tokEmb->usmPtr,
                             _dims.dModel, _dims.vocabEmb, tokens, xBuf);
    if (_dims.scaleEmbedding) {
        _ops.mulScalarAsync(xBuf, _embedScale, nSeq * _dims.dModel);
    }

    // Per-slot KvCache span for the active prefix. Each slab sits at its
    // own length (== its decode position), so runBlockBatched writes the
    // new K/V row at that length and attention reads [0, length()+1).
    _slab.activeSlotCaches(nSeq, _caches);
    const std::span<KvCache* const> caches{_caches};

    for (std::size_t b = 0; b < _dims.blockCount; ++b) {
        _backend.runBlockBatched(b, xBuf, nSeq, caches, sb, /*diag=*/false);
        _backend.applyResidualSteer(b, xBuf, nSeq);
    }

    // Advance every active slab by one token — the runBlockBatched contract
    // commits each cache once after the whole block chain.
    for (std::size_t i = 0; i < nSeq; ++i) {
        _caches[i]->commit(1);
    }

    // Final norm + LM head → per-slot logits.
    _ops.profileSection("lmhead");
    _ops.rmsNormAsync(xBuf, nSeq, _dims.dModel,
                      static_cast<const float*>(_w.outNorm->usmPtr),
                      _dims.rmsNormEps, normBuf);
    // Blocked-NVFP4 lm_head only at low batch (nSeq <= maxT): ~3% faster
    // single-user; at higher batch keep BF16-TF32-TC (NVFP4 GEMM regresses
    // -15..-18% @conc16/32, measured).
    const core::gguf::GgufTensor* lh =
        (_w.lmHeadNv != nullptr && static_cast<int>(nSeq) <= _lmHeadNvMaxT)
            ? _w.lmHeadNv : _w.lmHead;
    {
        const compute::ScopedExactBf16 exactHead{_gmm, _backend.capabilities().lmHeadExact};
        _gmm.matmul(lh->type, lh->usmPtr, _dims.vocabLm, _dims.dModel,
                    normBuf, nSeq, logits, _lmScr.as<float>());
    }
    _ops.profileStepEnd();
    _ops.flush();
    _ops.readbackToHost(_hostLogits.data(), logits,
                        nSeq * _dims.vocabLm * sizeof(float));

    // Per-slot selection (8.19.5.1): sampling params, penalties, tool grammar,
    // logprobs. Greedy requests with neutral penalties stay a plain argmax.
    for (std::size_t i = 0; i < nSeq; ++i) {
        runtime::TokenLogprobs* lp =
            (outLp != nullptr && i < outLp->size()) ? &(*outLp)[i] : nullptr;
        outTokens[i] = sampling.select(
            i, std::span<float>(_hostLogits.data() + i * _dims.vocabLm, _dims.vocabLm), lp);
    }
}

} // namespace mimirmind::runtime::serving
