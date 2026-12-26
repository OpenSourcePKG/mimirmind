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

    // 5.34.15.6: the lookup is a HOST write into xBufP (unified memory). A
    // non-final chunk returns without a sync (no token readback), and a chunk
    // of T <= kPrefillDrainThreshold is not drained per block, so its forward
    // can still be running on xBufP here: the in-flight blocks would overwrite
    // this chunk's embeddings with the previous chunk's hidden states. That is
    // what a warm resume split at a chunk boundary (e.g. [460,512) + [512,521))
    // hit. Wait for the stream first; after a readback this returns at once.
    _ops.flush();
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
                             std::vector<runtime::TokenLogprobs>* outLp,
                             std::span<const std::uint8_t>        holes) {
    const std::size_t nSlots = tokens.size();
    if (nSlots == 0) {
        return;
    }
    if (nSlots > _capacity) {
        throw std::out_of_range(
            "SlabDecodeStepper::step: nSeq " + std::to_string(nSlots) +
            " > capacity " + std::to_string(_capacity));
    }
    if (outTokens.size() != nSlots) {
        throw std::invalid_argument(
            "SlabDecodeStepper::step: outTokens size != tokens size");
    }
    if (!holes.empty() && holes.size() != nSlots) {
        throw std::invalid_argument(
            "SlabDecodeStepper::step: holes size != tokens size");
    }

    // 5.34.15 — leave idle hole rows out of the forward: compact the live
    // rows to [0, nSeq). A hole's slab is not written or advanced, so a
    // warm-resident slot keeps its prefix and an idle slot cannot grow past
    // its context cap (each dummy step used to append one row).
    _slab.activeSlotCaches(nSlots, _caches);
    _liveIdx.clear();
    _liveTok.clear();
    for (std::size_t i = 0; i < nSlots; ++i) {
        if (!holes.empty() && holes[i] != 0) {
            outTokens[i] = 0;
            continue;
        }
        _liveIdx.push_back(i);
        _liveTok.push_back(tokens[i]);
        _caches[_liveIdx.size() - 1] = _caches[i];
    }
    const std::size_t nSeq = _liveIdx.size();
    if (nSeq == 0) {
        return;
    }
    _caches.resize(nSeq);

    float* const xBuf   = _xBuf.as<float>();
    float* const normBuf = _normBuf.as<float>();
    float* const logits = _logits.as<float>();

    // Row-parallel embedding lookup for the nSeq live input tokens.
    compute::embeddingLookup(_w.tokEmb->type, _w.tokEmb->usmPtr,
                             _dims.dModel, _dims.vocabEmb,
                             std::span<const std::int32_t>{_liveTok}, xBuf);
    if (_dims.scaleEmbedding) {
        _ops.mulScalarAsync(xBuf, _embedScale, nSeq * _dims.dModel);
    }

    // Per-slot KvCache span for the live rows. Each slab sits at its own
    // length (== its decode position), so runBlockBatched writes the new K/V
    // row at that length and attention reads [0, length()+1).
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
    for (std::size_t j = 0; j < nSeq; ++j) {
        const std::size_t       i  = _liveIdx[j];
        runtime::TokenLogprobs* lp =
            (outLp != nullptr && i < outLp->size()) ? &(*outLp)[i] : nullptr;
        outTokens[i] = sampling.select(
            i, std::span<float>(_hostLogits.data() + j * _dims.vocabLm, _dims.vocabLm), lp);
    }
}

void SlabDecodeStepper::prefillRagged(
        std::size_t                                    firstSlot,
        std::span<const std::span<const std::int32_t>> chunks,
        std::span<const std::size_t>                   startPositions,
        BlockBuffers&                                  sb,
        bool                                           produceToken,
        std::span<std::int32_t>                        outFirstTok,
        SlotSampling&                                  sampling,
        std::vector<runtime::TokenLogprobs>*           outLp,
        std::span<const std::uint8_t>                  holes) {
    const std::size_t nIn = chunks.size();
    if (nIn == 0) {
        return;
    }
    if (!_backend.capabilities().supportsRaggedSlab) {
        throw std::runtime_error(
            "SlabDecodeStepper::prefillRagged: backend has no ragged slab forward");
    }
    if (startPositions.size() != nIn || outFirstTok.size() != nIn) {
        throw std::invalid_argument("SlabDecodeStepper::prefillRagged: span length mismatch");
    }
    if (!holes.empty() && holes.size() != nIn) {
        throw std::invalid_argument("SlabDecodeStepper::prefillRagged: holes size mismatch");
    }
    if (firstSlot + nIn > _capacity) {
        throw std::out_of_range("SlabDecodeStepper::prefillRagged: slot run out of range");
    }

    // 5.34.15 — hole entries (idle slots' dummy rows) are left out of the
    // forward: their slab is not reset, written or advanced, so a warm-resident
    // slot below the highest live slot keeps its prefix rows.
    _liveIdx.clear();
    for (std::size_t e = 0; e < nIn; ++e) {
        if (!holes.empty() && holes[e] != 0) {
            outFirstTok[e] = -1;
            continue;
        }
        _liveIdx.push_back(e);
    }
    const std::size_t N = _liveIdx.size();
    if (N == 0) {
        return;
    }

    _raggedTok.clear();
    _raggedT.assign(N, 0);
    _raggedCaches.assign(N, nullptr);
    for (std::size_t s = 0; s < N; ++s) {
        const std::size_t e = _liveIdx[s];
        const std::size_t T = chunks[e].size();
        if (T == 0) {
            throw std::invalid_argument("SlabDecodeStepper::prefillRagged: empty chunk");
        }
        const std::size_t slot = firstSlot + e;
        if (startPositions[e] == 0) {
            _slab.resetSlot(slot);
        }
        KvCache& cache = _slab.slot(slot);
        if (cache.length() != startPositions[e]) {
            throw std::runtime_error(
                "SlabDecodeStepper::prefillRagged: slot " + std::to_string(slot) +
                " start " + std::to_string(startPositions[e]) +
                " != slab length " + std::to_string(cache.length()));
        }
        if (cache.length() + T > cache.maxSeq()) {
            throw std::out_of_range(
                "SlabDecodeStepper::prefillRagged: chunk overflows slab context cap");
        }
        _raggedT[s]      = T;
        _raggedCaches[s] = &cache;
        _raggedTok.insert(_raggedTok.end(), chunks[e].begin(), chunks[e].end());
    }
    const std::size_t R = _raggedTok.size();
    if (R > _maxPrefillT) {
        throw std::invalid_argument(
            "SlabDecodeStepper::prefillRagged: " + std::to_string(R) +
            " rows > maxPrefillT " + std::to_string(_maxPrefillT));
    }

    float* const xBufP = _xBufP.as<float>();
    const std::span<const std::int32_t> tok{_raggedTok.data(), R};
    // The lookup is a host write into xBufP; a preceding non-final prefill
    // chunk may still be running on it (see prefillSlot).
    _ops.flush();
    compute::embeddingLookup(_w.tokEmb->type, _w.tokEmb->usmPtr,
                             _dims.dModel, _dims.vocabEmb, tok, xBufP);
    if (_dims.scaleEmbedding) {
        _ops.mulScalarAsync(xBufP, _embedScale, R * _dims.dModel);
    }
    _backend.prepareForward(tok, xBufP, R);

    // Same per-block drain cadence as prefillSlot for long forwards.
    constexpr std::size_t kPrefillDrainThreshold = 256;
    const bool drainPerBlock = R > kPrefillDrainThreshold;
    const std::span<KvCache* const> caches{_raggedCaches};
    const std::span<const std::size_t> seqT{_raggedT};
    for (std::size_t b = 0; b < _dims.blockCount; ++b) {
        _backend.runBlockRagged(b, xBufP, caches, seqT, sb);
        _backend.applyResidualSteer(b, xBufP, R);
        if (drainPerBlock) {
            _ops.flush();
        }
    }
    for (std::size_t s = 0; s < N; ++s) {
        _raggedCaches[s]->commit(_raggedT[s]);
    }
    _ops.profileStepEnd();

    if (!produceToken) {
        _ops.flush();
        for (std::size_t s = 0; s < N; ++s) {
            outFirstTok[_liveIdx[s]] = -1;
        }
        return;
    }

    // Final norm of each slot's last row into a compact [N, dModel] buffer,
    // then one M=N lm_head and one readback.
    float* const normBuf = _normBuf.as<float>();
    float* const logits  = _logits.as<float>();
    std::size_t row = 0;
    for (std::size_t s = 0; s < N; ++s) {
        row += _raggedT[s];
        _ops.rmsNormAsync(xBufP + (row - 1) * _dims.dModel, 1, _dims.dModel,
                          static_cast<const float*>(_w.outNorm->usmPtr),
                          _dims.rmsNormEps, normBuf + s * _dims.dModel);
    }
    const core::gguf::GgufTensor* lh =
        (_w.lmHeadNv != nullptr && static_cast<int>(N) <= _lmHeadNvMaxT)
            ? _w.lmHeadNv : _w.lmHead;
    {
        const compute::ScopedExactBf16 exactHead{_gmm, _backend.capabilities().lmHeadExact};
        _gmm.matmul(lh->type, lh->usmPtr, _dims.vocabLm, _dims.dModel,
                    normBuf, N, logits, _lmScr.as<float>());
    }
    _ops.flush();
    _ops.readbackToHost(_hostLogits.data(), logits, N * _dims.vocabLm * sizeof(float));
    for (std::size_t s = 0; s < N; ++s) {
        const std::size_t       e  = _liveIdx[s];
        runtime::TokenLogprobs* lp =
            (outLp != nullptr && e < outLp->size()) ? &(*outLp)[e] : nullptr;
        outFirstTok[e] = sampling.select(
            firstSlot + e,
            std::span<float>(_hostLogits.data() + s * _dims.vocabLm, _dims.vocabLm), lp);
    }
}

} // namespace mimirmind::runtime::serving
