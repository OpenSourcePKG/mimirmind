// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "compute/ComputeBuffer.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace mimirmind::compute {
class ComputeOps;
class ComputeMatmul;
} // namespace mimirmind::compute

namespace mimirmind::core::gguf { struct GgufTensor; }

namespace mimirmind::runtime {
class KvCache;
struct BlockBuffers;
struct TokenLogprobs;
} // namespace mimirmind::runtime

namespace mimirmind::runtime::arch { class ArchBackend; }

namespace mimirmind::runtime::serving {

class KvCacheSlabPool;
class SlotSampling;

/**
 * Synchronized batched decode step for the L0 / Xe-LPG serving path
 * (M9.1 / ADR 2026-08-18 Step 3).
 *
 * One `step()` decodes ONE token for each of the active `nSeq` slots in
 * lock-step, driving the backend-neutral
 * `ArchBackend::runBlockBatched(std::span<KvCache* const>)` over a
 * `KvCacheSlabPool`. Each slot's slab `KvCache` sits at its OWN length
 * (== its decode position), so the substrate needs no shared block table
 * or paged pool — the non-paged slab pool is exactly the per-sequence
 * `KvCache` contract `runBlockBatched` already writes into.
 *
 * Self-contained: it depends only on the ComputeOps / ComputeMatmul /
 * ArchBackend interfaces + the slab pool, NOT on InferenceEngine, so the
 * serving substrate can be unit-tested and reasoned about in isolation.
 * The engine constructs it once per serving engine and feeds it the model
 * weight tensors + dims.
 *
 * F32 logits baseline; greedy argmax per slot (the serving parity gate,
 * matching the qwen35moe `ServingSession::stepServing` sampler).
 */
class SlabDecodeStepper {
public:
    /// Model weight tensors the decode step reads (owned by the engine).
    struct Weights {
        const core::gguf::GgufTensor* tokEmb;   ///< token embedding table
        const core::gguf::GgufTensor* outNorm;  ///< final RMSNorm weight
        const core::gguf::GgufTensor* lmHead;   ///< output projection (BF16)
        /// Optional native blocked-NVFP4 lm_head sibling ("output.weight.nv").
        /// Opt-in (MIMIRMIND_LMHEAD_NVFP4>=1), default OFF -> normally null.
        /// Dispatched instead of `lmHead` only at low batch (nSeq <= the
        /// MIMIRMIND_LMHEAD_NVFP4 threshold), while batch (M>1) keeps BF16-TF32-TC.
        /// NOTE: measured neutral on current main (cuBLAS BF16 lm_head matches it);
        /// kept only for non-cuBLAS / dense-NVFP4 paths. Null = absent.
        const core::gguf::GgufTensor* lmHeadNv = nullptr;
    };

    /// Scalar model dims + flags.
    struct Dims {
        std::size_t dModel;
        std::size_t vocabLm;
        std::size_t vocabEmb;
        std::size_t blockCount;
        float       rmsNormEps;
        bool        scaleEmbedding;  ///< Gemma: scale embed by sqrt(dModel)
    };

    /// Allocates decode scratch for up to `slabPool.capacity()` rows and a
    /// prefill activation buffer for up to `maxPrefillT` tokens (one prompt
    /// chunk). `maxPrefillT` must be > 0.
    SlabDecodeStepper(compute::ComputeOps&      ops,
                      compute::ComputeMatmul&   gmm,
                      arch::ArchBackend&        backend,
                      KvCacheSlabPool&          slabPool,
                      const Weights&            weights,
                      const Dims&               dims,
                      std::size_t               maxPrefillT);

    SlabDecodeStepper(const SlabDecodeStepper&)            = delete;
    SlabDecodeStepper& operator=(const SlabDecodeStepper&) = delete;
    SlabDecodeStepper(SlabDecodeStepper&&)                 = delete;
    SlabDecodeStepper& operator=(SlabDecodeStepper&&)      = delete;

    /**
     * One synchronized batched decode step over the active slot prefix
     * `[0, tokens.size())`. `tokens[i]` is slot i's input token; slot i's
     * slab `KvCache` MUST already sit at that slot's current length (its
     * position) — the caller prefills / advances it. Selects each slot's
     * next token through `sampling` (per-slot params, penalties, tool
     * grammar; greedy requests stay a plain argmax), writes it into
     * `outTokens`, fills `outLp[i]` for slots that asked for logprobs (when
     * `outLp` is non-null), and advances (commits one token into) each slab.
     *
     * `sb` is caller-owned block scratch sized for `maxT >= capacity()`.
     * Throws if `tokens.size() > capacity()` or `outTokens.size() != nSeq`.
     *
     * 5.34.15 — `holes` (empty, or one flag per slot): a non-zero flag marks an
     * idle slot inside the active prefix. Hole rows are left out of the forward
     * entirely: their slab is neither written nor advanced (a warm-resident
     * slot keeps its prefix rows, an idle slot never grows past its context
     * cap) and their `outTokens[i]` is 0.
     */
    void step(std::span<const std::int32_t>        tokens,
              std::span<std::int32_t>              outTokens,
              BlockBuffers&                        sb,
              SlotSampling&                        sampling,
              std::vector<runtime::TokenLogprobs>* outLp = nullptr,
              std::span<const std::uint8_t>        holes = {});

    /**
     * Prefill (or extend) slot `slot`'s slab with a `tokens.size()`-token
     * chunk via the single-sequence `ArchBackend::runBlock` (T>1). The chunk
     * is appended at the slab's current `length()` — the caller resets the
     * slab (`KvCacheSlabPool::resetSlot`) before the first chunk of a new
     * request and calls this repeatedly for chunked prefill. Commits the
     * chunk into the slab.
     *
     * When `produceToken` is true (the LAST chunk), returns the first decode
     * token selected by `sampling` for `slot` from the final prompt row (and
     * fills `outLp` if requested); otherwise returns -1.
     * `prefillSb` is caller-owned block scratch sized for `maxT >= tokens.size()`.
     * Throws if `slot >= capacity()`, `tokens.size() > maxPrefillT`, or the
     * chunk would overflow the slab's context cap.
     */
    [[nodiscard]] std::int32_t
    prefillSlot(std::size_t                   slot,
                std::span<const std::int32_t> tokens,
                BlockBuffers&                 prefillSb,
                bool                          produceToken,
                SlotSampling&                 sampling,
                runtime::TokenLogprobs*       outLp = nullptr);

    /**
     * 5.34.36 — ONE ragged forward over the contiguous slots
     * `[firstSlot, firstSlot + chunks.size())`: slot firstSlot+s appends
     * `chunks[s]` at `startPositions[s]` (a decode row is a 1-token chunk at
     * its current length, a prefill chunk T tokens). `startPositions[s] == 0`
     * resets the slab first (a new request, or an unused slot's dummy row);
     * any other start must equal the slab's current length. Needs
     * `ArchBackend::capabilities().supportsRaggedSlab`.
     *
     * With `produceToken`, selects each slot's next token from its LAST row
     * through `sampling` into `outFirstTok[s]` (logprobs into `(*outLp)[s]`
     * when requested); otherwise writes -1. Commits every chunk.
     * `sb` is caller-owned block scratch sized for `maxT >= sum(chunk sizes)`;
     * the sum must also be `<= maxPrefillT()`.
     *
     * 5.34.15 — `holes` (empty, or one flag per entry of `chunks`): a non-zero
     * flag marks an idle slot's dummy row. It is left out of the forward: the
     * slab is not reset, written or advanced, and `outFirstTok[s]` is -1.
     */
    void prefillRagged(std::size_t                                    firstSlot,
                       std::span<const std::span<const std::int32_t>> chunks,
                       std::span<const std::size_t>                   startPositions,
                       BlockBuffers&                                  sb,
                       bool                                           produceToken,
                       std::span<std::int32_t>                        outFirstTok,
                       SlotSampling&                                  sampling,
                       std::vector<runtime::TokenLogprobs>*           outLp = nullptr,
                       std::span<const std::uint8_t>                  holes = {});

    [[nodiscard]] std::size_t capacity()    const noexcept { return _capacity; }
    [[nodiscard]] std::size_t maxPrefillT() const noexcept { return _maxPrefillT; }

private:
    compute::ComputeOps&    _ops;
    compute::ComputeMatmul& _gmm;
    arch::ArchBackend&      _backend;
    KvCacheSlabPool&        _slab;
    Weights                 _w;
    Dims                    _dims;
    /// Max nSeq at which the blocked-NVFP4 lm_head sibling is used (from
    /// MIMIRMIND_LMHEAD_NVFP4, default 1 = single-user only; 0 = never).
    int                     _lmHeadNvMaxT = 1;
    float                   _embedScale;   ///< sqrt(dModel) or 1.0
    std::size_t             _capacity;
    std::size_t             _maxPrefillT;

    // Decode scratch (device), sized for `_capacity` rows.
    compute::ComputeBuffer _xBuf;    // [capacity, dModel]
    compute::ComputeBuffer _normBuf; // [capacity, dModel]
    compute::ComputeBuffer _logits;  // [capacity, vocabLm]
    compute::ComputeBuffer _lmScr;   // [max(dModel, vocabLm)]
    compute::ComputeBuffer _xBufP;   // [maxPrefillT, dModel] prefill activations
    std::vector<std::int32_t>  _raggedTok;    // flattened ragged input tokens
    std::vector<std::size_t>   _raggedT;      // per-slot row counts
    std::vector<KvCache*>      _raggedCaches; // per-slot caches
    std::vector<std::size_t>   _liveIdx;      // 5.34.15: non-hole entry -> input index
    std::vector<std::int32_t>  _liveTok;      // 5.34.15: compacted decode tokens

    // Host staging.
    std::vector<float>    _hostLogits; // [capacity * vocabLm]
    std::vector<KvCache*> _caches;     // reusable active-slot span backing
};

} // namespace mimirmind::runtime::serving
