// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "runtime/engine/ServingSession.hpp"

#include "model/ToolCallConstraint.hpp"

#include "compute/Embedding.hpp"
#include "compute/Sampling.hpp"
#include "core/gpu/AllocCategory.hpp"
#include "core/log/Log.hpp"
#include "runtime/BlockBuffers.hpp"
#include "runtime/KvCache.hpp"
#include "runtime/SsmState.hpp"
#include "runtime/TokenLogprobs.hpp"
#include "runtime/arch/Qwen3_5MoeBackend.hpp"
#include "runtime/engine/DFlashDecoder.hpp"
#include "runtime/serving/GdnPrefixIndex.hpp"
#include "runtime/serving/KvCacheSlabPool.hpp"
#include "runtime/serving/PagedKvPool.hpp"
#include "runtime/serving/SlabDecodeStepper.hpp"
#include "runtime/serving/SlotBlockTable.hpp"
#include "runtime/serving/SlotSampling.hpp"
#ifdef MIMIRMIND_HAVE_CUDA
#include "core/gpu/cuda/CudaGraph.hpp"
#include "compute/cuda/GpuOps.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mimirmind::runtime::engine {

// Serving KV cache element dtype for the CUDA paged pool (5.14 I1). FP16
// halves the KV read bandwidth of growing-context attention + halves KV
// memory. Dev-gated for A/B + parity; F32 stays the default so prod is
// untouched until the win is measured. The server (not a user toggle) will
// own the final default once validated.
namespace {
[[nodiscard]] bool envFlagSet(const char* name) noexcept {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
}

// 5.34.15 — slab substrate: leave idle hole rows out of the batched forward
// (no KV row written, slab not advanced). Default ON; MIMIRMIND_SLAB_HOLE_SKIP=0
// restores the old behaviour (every slot of the active prefix is stepped).
[[nodiscard]] bool slabHoleSkipEnabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("MIMIRMIND_SLAB_HOLE_SKIP");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

[[nodiscard]] KvDtype servingKvDtypeFromEnv() noexcept {
    // 5.16 FP8/E4M3 capacity tier takes precedence over the 5.14 FP16 tier
    // when both are set (FP8 is the deeper ~4× KV-memory drop). Both default
    // OFF → F32 baseline. FP8 is a CUDA/Bragi serving-paged-pool-only tier.
    if (envFlagSet("MIMIRMIND_SERVING_KV_FP8"))  return KvDtype::FP8_E4M3;
    if (envFlagSet("MIMIRMIND_SERVING_KV_FP16")) return KvDtype::FP16;
    return KvDtype::F32;
}

// Resolve the paged serving-pool KV dtype: the `serving.kvDtype` config
// override (via InferenceEngine::setServingKvDtype) wins; when unset we keep
// the legacy MIMIRMIND_SERVING_KV_* env flags, then F32. Config > env > F32.
[[nodiscard]] KvDtype servingKvDtypeFor(const InferenceEngine& e) noexcept {
    return e.servingKvDtypeOverride().value_or(servingKvDtypeFromEnv());
}


// 5.21.29 — copy the changed block-table entries to the device table. Stream-
// ordered (uploadHostBytes enqueues on the engine stream), so the following
// forward sees them and in-flight forwards keep reading the old entries.
void uploadDirtyBlockTables(compute::ComputeOps&             ops,
                            serving::SlotBlockTable&         blocks,
                            compute::ComputeBuffer&          dev) {
    const auto host = blocks.hostTable();
    for (const auto& r : blocks.takeDirtyRanges()) {
        ops.uploadHostBytes(static_cast<std::int32_t*>(dev.get()) + r.begin,
                            host.data() + r.begin,
                            (r.end - r.begin) * sizeof(std::int32_t));
    }
}

} // namespace

// =======================================================================
// 5.28.1.3 / 8.30.11.4 — GDN warm-slot checkpoint ring, extracted from the
// ServingState god-struct into an owning collaborator. Holds the per-slot ring
// of interior SSM+conv checkpoints and the capture/restore/prune/clear logic;
// the engine bits it needs (the live SsmState slab, the compute ops for the
// device copies, the recurrent-layer predicate + dims) are passed in per call,
// so it stays free of any InferenceEngine/ServingState back-reference. Bodies
// are the former ServingSession::*SlotSsmCkpt* methods verbatim (only the access
// prefixes changed: _state->slotCkpts -> slots, st.ssm-> -> ssm., _e.ops()-> ->
// ops., _e.config() -> config); the _state/ssm null-guards stay in the thin
// ServingSession delegators, the slots-empty/bounds guards live here.
// =======================================================================
struct SlotSsmCheckpointRing {
    // One densely-packed [nRec, elems] recurrent-only image per checkpoint for
    // ONE slot (5.28.1.4 recurrent-only trim). `pos`/`state`/`conv` are parallel.
    struct Ring {
        std::vector<std::size_t>            pos;    // token position of each ckpt
        std::vector<compute::ComputeBuffer> state;  // parallel to pos
        std::vector<compute::ComputeBuffer> conv;
    };
    std::vector<Ring>            slots;         // [maxBatch]
    static constexpr std::size_t kMaxPerSlot = 8;  // ~8*63MiB/slot cap (recurrent-only)
    // 5.21.29.8: effective depth, set once from the global checkpoint budget
    // (MIMIRMIND_GDN_CKPT_MAX_MIB) so maxBatch x depth x image stays bounded.
    std::size_t maxPerSlot{kMaxPerSlot};

    void capture(std::size_t slot, std::size_t pos, std::size_t maxBatch,
                 std::size_t blockCount, SsmState& ssm, compute::ComputeOps& ops,
                 const model::LlmConfig& config) {
        const std::size_t stStride = ssm.stateLayerStride();       // live slab
        const std::size_t cvStride = ssm.convStateLayerStride();
        const std::size_t stElems  = ssm.stateElemsPerLayer();
        const std::size_t cvElems  = ssm.convStateElemsPerLayer();
        if (slots.empty()) {
            slots.resize(maxBatch);
        }
        auto& ring = slots[slot];
        // 5.28.1.4 recurrent-only trim: store DENSELY-packed recurrent layers
        // only (index r = 0..nRec-1), not the full blockCount slab with holes.
        std::size_t nRec = 0;
        for (std::size_t L = 0; L < blockCount; ++L) {
            if (config.isRecurrentLayer(L)) ++nRec;
        }
        // Reuse an evicted buffer when the ring is full (drop the smallest pos),
        // else allocate.
        compute::ComputeBuffer sBuf, cBuf;
        if (ring.pos.size() >= maxPerSlot) {
            sBuf = std::move(ring.state.front());
            cBuf = std::move(ring.conv.front());
            ring.pos.erase(ring.pos.begin());
            ring.state.erase(ring.state.begin());
            ring.conv.erase(ring.conv.begin());
        } else {
            sBuf = ops.allocate(nRec * stElems * sizeof(float));
            cBuf = ops.allocate(nRec * cvElems * sizeof(float));
        }
        float* const sDst = sBuf.as<float>();
        float* const cDst = cBuf.as<float>();
        const float* const sSrc = ssm.statePtr();
        const float* const cSrc = ssm.convStatePtr();
        std::size_t r = 0;
        for (std::size_t L = 0; L < blockCount; ++L) {
            if (!config.isRecurrentLayer(L)) {
                continue;
            }
            ops.appendMemoryCopy(sDst + r * stElems,
                                 sSrc + L * stStride + slot * stElems,
                                 stElems * sizeof(float));
            ops.appendMemoryCopy(cDst + r * cvElems,
                                 cSrc + L * cvStride + slot * cvElems,
                                 cvElems * sizeof(float));
            ++r;
        }
        ring.pos.push_back(pos);
        ring.state.push_back(std::move(sBuf));
        ring.conv.push_back(std::move(cBuf));
    }

    [[nodiscard]] std::size_t bestPos(std::size_t slot, std::size_t lcp) const {
        if (slots.empty() || slot >= slots.size()) {
            return 0;
        }
        std::size_t best = 0;
        for (std::size_t p : slots[slot].pos) {
            if (p <= lcp && p > best) {
                best = p;
            }
        }
        return best;   // 0 == no usable checkpoint (do not reuse)
    }

    void restore(std::size_t slot, std::size_t pos, std::size_t blockCount,
                 SsmState& ssm, compute::ComputeOps& ops,
                 const model::LlmConfig& config) {
        if (slots.empty() || slot >= slots.size()) {
            return;
        }
        auto& ring = slots[slot];
        std::size_t idx = ring.pos.size();
        for (std::size_t k = 0; k < ring.pos.size(); ++k) {
            if (ring.pos[k] == pos) { idx = k; break; }
        }
        if (idx == ring.pos.size()) {
            return;   // no checkpoint at pos — caller must NOT reuse
        }
        const std::size_t stStride = ssm.stateLayerStride();
        const std::size_t cvStride = ssm.convStateLayerStride();
        const std::size_t stElems  = ssm.stateElemsPerLayer();
        const std::size_t cvElems  = ssm.convStateElemsPerLayer();
        float* const stDst = ssm.statePtr();
        float* const cvDst = ssm.convStatePtr();
        const float* const stSrc = ring.state[idx].as<float>();
        const float* const cvSrc = ring.conv[idx].as<float>();
        std::size_t r = 0;
        for (std::size_t L = 0; L < blockCount; ++L) {
            if (!config.isRecurrentLayer(L)) {
                continue;
            }
            ops.appendMemoryCopy(stDst + L * stStride + slot * stElems,
                                 stSrc + r * stElems, stElems * sizeof(float));
            ops.appendMemoryCopy(cvDst + L * cvStride + slot * cvElems,
                                 cvSrc + r * cvElems, cvElems * sizeof(float));
            ++r;
        }
    }

    void prune(std::size_t slot, std::size_t keepMaxPos) {
        if (slots.empty() || slot >= slots.size()) {
            return;
        }
        auto& ring = slots[slot];
        for (std::size_t k = ring.pos.size(); k-- > 0;) {
            if (ring.pos[k] > keepMaxPos) {
                ring.pos.erase(ring.pos.begin() + static_cast<std::ptrdiff_t>(k));
                ring.state.erase(ring.state.begin() + static_cast<std::ptrdiff_t>(k));
                ring.conv.erase(ring.conv.begin() + static_cast<std::ptrdiff_t>(k));
            }
        }
    }

    void swapSlots(std::size_t a, std::size_t b) {
        if (slots.empty() || a >= slots.size() || b >= slots.size()) {
            return;
        }
        std::swap(slots[a], slots[b]);
    }

    void clear(std::size_t slot) {
        if (slots.empty() || slot >= slots.size()) {
            return;
        }
        auto& ring = slots[slot];
        ring.pos.clear();
        ring.state.clear();
        ring.conv.clear();
    }
};

// =======================================================================
// Persistent per-slot substrate that lets an external event loop
// (ContinuousBatcher) admit/decode/complete requests asynchronously. Each
// of the `maxBatch` physical slots owns a contiguous run of paged-KV blocks
// and one SsmState sequence-slice, pinned for a request's lifetime.
// stepServing() runs one batched forward over a contiguous slot prefix,
// each slot at its OWN position.
// =======================================================================
struct ServingState {
    std::size_t maxBatch{0};
    std::size_t maxContext{0};
    std::size_t blockSize{16};
    std::size_t blocksPerSeq{0};
    std::size_t numBlocks{0};

    // Cached model dims + weights (valid while the model stays loaded).
    std::size_t d_model{0};
    std::size_t vocab_lm{0};
    std::size_t vocab_emb{0};
    std::size_t blockCount{0};
    const core::gguf::GgufTensor* tokEmb{nullptr};
    const core::gguf::GgufTensor* outNorm{nullptr};
    const core::gguf::GgufTensor* lmHead{nullptr};
    arch::Qwen3_5MoeBackend*       qb{nullptr};

    // Persistent device state.
    std::unique_ptr<serving::PagedKvPool> pool;
    // 5.21.29: slot -> physical block mapping of `pool` (static identity or
    // shared on-demand pool) + the host copy of blockTablesDev.
    std::unique_ptr<serving::SlotBlockTable> blocks;
    std::unique_ptr<SsmState>             ssm;
    std::optional<BlockBuffers>           sb;

    // 5.28.1.3 — GDN warm-slot prefix reuse via INTERIOR SSM+conv checkpoints.
    // A single fixed checkpoint (2a/2a') structurally cannot hit: the reusable
    // prefix is always a few tokens short of any late token-aligned checkpoint
    // (generation-prompt suffix + BPE cross-boundary re-tokenisation). So keep a
    // bounded RING of checkpoints per slot at interior boundaries (one per prefill
    // chunk); a follow-up resumes from the largest checkpoint <= its LCP. Each
    // buffer is a densely-packed [nRec, stateElemsPerLayer] / [nRec,
    // convElemsPerLayer] image for ONE slot (recurrent GatedDeltaNet layers only,
    // no nSeq dim, no holes for full-attn layers — 5.28.1.4 recurrent-only trim).
    // 8.30.11.4 — the ring + its capture/restore/prune/clear logic now live in
    // the SlotSsmCheckpointRing collaborator above; ServingSession delegates.
    SlotSsmCheckpointRing        ckptRing;

    // 5.28.1.2.b / 8.30.11.4 — CROSS-SLOT GDN prefix sharing (copy-based),
    // grouped out of the ServingState god-struct into one owning sub-struct. The
    // per-slot ckptRing above is same-slot only; this is a GLOBAL keyed store so
    // ANY admitted slot can restore a shared prefix produced by a now-recycled
    // slot — the multi-tenant RAG win. Each PrefixImage holds the recurrent-only
    // SSM+conv checkpoint (dense [nRec, elems], the 5.28.1.4 trim) PLUS the prefix
    // KV rows [0,pos) copied out of the producing slot's static block-run.
    // `GdnPrefixIndex` (host, tested) keys these by a block-aligned token prefix +
    // refcount/LRU; `prefixImages` owns the device memory. The snapshot/lookup/
    // restore/acquire/release/drain LOGIC stays on ServingSession — it needs the
    // engine's pool/ssm/dims, so it is serving-orchestration that USES this store,
    // not the store's own behaviour. Cap default OFF (MIMIRMIND_GDN_XSLOT=1).
    struct CrossSlotPrefixStore {
        struct PrefixImage {
            compute::ComputeBuffer state;   // [nRec, stateElemsPerLayer] dense
            compute::ComputeBuffer conv;    // [nRec, convElemsPerLayer] dense
            compute::ComputeBuffer kv;      // [nFullAttn, 2(K,V), pos, slotElems] dtype
            std::size_t            pos{0};  // block-aligned prefix length (tokens)
        };
        bool                                            xslot{false};
        std::unique_ptr<GdnPrefixIndex>                 prefixIndex;
        std::unordered_map<std::uint64_t, PrefixImage>  prefixImages;
        std::uint64_t                                   nextPayloadId{1};
        // 5.28.1.2.b (2b.2) — deferred device frees. An evicted/dup image's
        // producer fill-copies are stream-ordered, so freeing it inline would need
        // a full flush; instead the images move here and drainPrefixImageFrees()
        // releases them in bulk after a flush at a safe point (end of prefill).
        std::vector<PrefixImage>                        pendingFree;
    };
    CrossSlotPrefixStore         xstore;

    // Scratch (device).
    compute::ComputeBuffer expIdxBuf, kwBuf;
    compute::ComputeBuffer blockTablesDev, seqLensDev, startPosDev;
    compute::ComputeBuffer xBufB, normB, logitsB, lmScr;

    // Per-iteration host staging.
    std::vector<std::uint32_t> writeBlockId;  // [maxBatch]
    std::vector<std::int32_t>  writeSlot;      // [maxBatch]
    std::vector<std::int32_t>  seqLensH;       // [maxBatch]
    std::vector<std::int32_t>  startPosH;      // [maxBatch]
    std::vector<std::uint8_t>  isSeqStart;     // [maxBatch]
    std::vector<std::int32_t>  inputTok;       // [maxBatch]
    std::vector<float>         hostLogits;     // [maxBatch * vocab_lm]

    // 8.19.5 per-slot sampling, M7f penalty history, 8.19.13.2 tool-call
    // grammar, 8.19.14 logprobs (see serving::SlotSampling). MTP/verify paths
    // remain greedy by design.
    serving::SlotSampling sampling;

    // Opt-in on-device greedy argmax (MIMIRMIND_SERVING_GPU_ARGMAX): read back
    // only nSeq token ids/step (4 B each) instead of the full [maxBatch *
    // vocab_lm] logits plus a host argmax scan. Removes the per-token
    // full-logits D2H bubble on the serving decode path (vLLM samples on the
    // GPU). Greedy-only — the serving decode path applies no temperature here.
    bool                       gpuArgmax{false};
    compute::ComputeBuffer     argmaxDev;      // [maxBatch] device per-row argmax ids
    std::vector<std::int32_t>  argmaxHost;     // [maxBatch] token-id readback

    // ---- Increment A: chunked multi-token prefill scratch ---------------
    // A newly-admitted request's prompt is prefilled as a T>1 forward per
    // physical slot (reusing the single-session runBlock path over the slot's
    // contiguous paged-KV region + its SsmState slice) instead of token-by-
    // token. sbPrefill is sized for maxT = prefillChunk rows; xBufP holds the
    // chunk's hidden states. Built only when chunked prefill is enabled
    // (MIMIRMIND_CHUNKED_PREFILL != 0; chunk size MIMIRMIND_PREFILL_CHUNK).
    bool        chunkedPrefill{false};
    std::size_t prefillChunk{0};               // C (tokens per prefill forward)
    std::optional<BlockBuffers> sbPrefill;     // maxT = prefillChunk
    compute::ComputeBuffer      xBufP;         // [prefillChunk, d_model]
    std::vector<std::int32_t>   prefillTokH;   // [prefillChunk] host token staging
    // Device MoE routing scratch for the amortised batched-fused-K MoE the
    // prefill forwards use (runMoeFfnBatched via setPrefillMoeScratch).
    compute::ComputeBuffer      prefillExpIdx; // [prefillChunk * expertUsedCount]
    compute::ComputeBuffer      prefillKw;     // [prefillChunk * expertUsedCount]
    // 5.21-III Teil 4 — varlen prefill driver (prefillSlotVarlen). Per-token ctx
    // scratch: rope positions + KV write targets [prefillChunk]; per-slot (nSeq=1)
    // seqT/seqOff/convInOff/startPos [1]. Host staging + device copies.
    compute::ComputeBuffer      vlRopePosDev, vlWriteBlockIdDev, vlWriteSlotDev;
    compute::ComputeBuffer      vlSeqTDev, vlSeqOffDev, vlConvInOffDev, vlStartPosDev;
    std::vector<std::int32_t>   vlRopePosH, vlWriteSlotH, vlStartPosH;
    std::vector<std::uint32_t>  vlWriteBlockIdH;
    // 5.21-III MULTI-SLOT wall-fix — batch N contiguous slots' prefill chunks in
    // ONE forward. sbMixed sized maxT=nRowMax (perSeqConvInput=TRUE so the conv
    // input holds N per-slot [state-tail | tokens] runs: nRowMax*dConv >=
    // N*(dConv-1)+nRow always). Per-token vl* arrays are sized nRowMax; per-slot
    // arrays [maxBatch]. runVarlenPrefill drives it over slots [firstSlot,+N).
    std::optional<BlockBuffers> sbMixed;           // maxT = nRowMax, perSeqConvInput
    std::size_t                 nRowMax{0};         // bounded per-step token budget
    compute::ComputeBuffer      xBufMixed;          // [nRowMax, d_model]
    compute::ComputeBuffer      mixedExpIdx, mixedKw; // [nRowMax * K]
    std::vector<std::int32_t>   vlSeqTH, vlSeqOffH, vlConvInOffH; // [maxBatch] per-slot
    std::vector<std::uint8_t>   vlSeqStartH;        // [maxBatch] per-slot isSeqStart
    std::vector<std::int32_t>   prefillTokMixedH;   // [nRowMax] host token staging
    // 5.21-III HYBRID ATTENTION scratch — decode (seqT==1) rows of a mixed forward
    // gathered to a compact [D] set for split-K paged decode-V2, then scattered
    // back. Sized for up to maxBatch decode rows. Built per-forward in
    // runVarlenPrefill when the batch is truly mixed. See BatchedDecodeCtx hyb*.
    std::size_t                 qDimHyb{0};         // nHeads*headDim (decode-V2 width)
    compute::ComputeBuffer      hybRowMapDev, hybSeqLensDev; // [maxBatch]
    compute::ComputeBuffer      hybBlockTablesDev;  // [maxBatch * blocksPerSeq]
    compute::ComputeBuffer      hybSeqTPrefillDev;  // [maxBatch]
    compute::ComputeBuffer      hybQDecode, hybAttnDecode; // [maxBatch * qDimHyb]
    std::vector<std::int32_t>   hybRowMapH, hybSeqLensH, hybSeqTPrefillH; // [maxBatch]
    std::vector<std::int32_t>   hybBlockTablesH;    // [maxBatch * blocksPerSeq]

    // 8.30.11.4 — all MTP / speculative-decode serving state (verify scratch,
    // DFlash taps, per-slot nextn KV + draft scratch) grouped out of the
    // ServingState god-struct into one sub-struct. The driving logic
    // (generateBatchDflash/verifyForward/runMtpDraftStepBatched/...) stays on
    // ServingSession; this is the state it operates on.
    struct MtpServingState {
    // ---- Increment E1: MTP batched-verify scratch (lazily sized) --------
    // Sized for up to `maxBatch` slots × (verifyDepth + 1) verify tokens =
    // Mcap virtual rows. Full-attention runs over all Mcap rows at once;
    // the GatedDeltaNet layers run (verifyDepth + 1) sequential steps of
    // nSeq = maxBatch, snapshotting the recurrent state after each step.
    std::size_t verifyDepth{0};   // K (0 => verify scratch not yet built)
    std::size_t verifyMcap{0};    // maxBatch * (verifyDepth + 1)
    std::optional<BlockBuffers> vsb;                 // maxT = verifyMcap
    compute::ComputeBuffer vExpIdx, vKw;             // [Mcap * expertUsedCount]
    compute::ComputeBuffer vBlockTablesDev;          // [Mcap * blocksPerSeq]
    compute::ComputeBuffer vSeqLensDev, vStartPosDev;// [Mcap]
    compute::ComputeBuffer vXBuf, vNormB, vLogitsB, vLmScr;
    compute::ComputeBuffer vArgmaxDev;               // [Mcap] device per-row argmax ids
    std::vector<std::int32_t>  vArgmaxHost;          // [Mcap] argmax readback (draft+verify)
    // MV-d: compact per-position recurrent-state export written by the fused
    // verify kernel — [blockCount, Kp1, maxBatch, stateElems], time-major on
    // the verify position, packed with the runtime slot stride N. Replaces the
    // K+1 full-slab recurrent snapshots. conv state still snapshotted per
    // position (cheap) into convSnap.
    compute::ComputeBuffer ssmExport;
    std::vector<compute::ComputeBuffer> convSnap;    // [K+1] full SsmState conv images
    std::vector<std::int32_t>  vBlockTablesH;        // [Mcap * blocksPerSeq]
    std::vector<std::int32_t>  vSeqLensH, vStartPosH;
    std::vector<std::uint32_t> vWriteBlockId;
    std::vector<std::int32_t>  vWriteSlot;
    std::vector<std::uint8_t>  vIsSeqStart;          // full-attn virt-slot start flags
    std::vector<std::uint8_t>  vGdnSeqStart;         // [(K+1) * maxBatch] per-step GDN start flags
    std::vector<std::int32_t>  vInputTok;
    std::vector<float>         vHostLogits;          // [Mcap * vocab_lm]

    // ---- DFlash serving tap capture (5.9.1) -----------------------------
    // When armed by generateBatchDflash, verifyForward copies xBuf (the
    // [M=N*(K+1), d] time-major residual stream, row j*N+s = slot s / verify
    // position j) after each tapped block {1,6,11,16,22,27,32,37} into per-tap
    // sinks [verifyMcap, d], so each slot's 8-tap context is built from its
    // accepted verify positions (no separate tap forward). Inert when unarmed.
    bool                                dfTapActive{false};
    std::vector<int>                    dfTapSlot;   // [blockCount] tap-slot or -1
    std::vector<compute::ComputeBuffer> dfTapSink;   // [taps] each [verifyMcap, d]

    // ---- Increment E2: per-slot nextn (MTP) KV + draft scratch ----------
    // One 1-layer nextn self-attention KV cache per physical slot (the MTP
    // draft chain is independent per slot). Draft scratch is shared — the
    // draft loop runs one slot at a time (blk.<blockCount> is cheap).
    bool mtpReady{false};
    std::vector<std::unique_ptr<KvCache>> mtpKv;     // [maxBatch] 1-layer nextn cache
    compute::ComputeBuffer mtpEmb;                   // [d_model]   embed(prevTok)
    compute::ComputeBuffer mtpCat;                   // [2*d_model] concat(norms)
    compute::ComputeBuffer mtpEh;                    // [d_model]   eh_proj / next hidden
    compute::ComputeBuffer mtpDraftLogits;           // [vocab_lm]  draft logits
    compute::ComputeBuffer mtpLmScr;                 // [max(d,vocab)] lm-head scratch
    compute::ComputeBuffer mtpHid;                   // [maxBatch, d] per-slot round hidden
    std::vector<float>     mtpHostLogits;            // [vocab_lm]  argmax readback

    // ---- Increment E5b: BATCHED nextn draft (perf) ----------------------
    // The nextn KV lives in `pool` at a dedicated extra layer (mtpPoolLayer =
    // nFullAttn), reusing the per-slot block tables; per-slot nextn length is
    // tracked in nextnLen. One batched runMtpDraftStepBatched over N slots
    // replaces the N sequential runMtpDraftStep + per-step flush.
    std::size_t mtpPoolLayer{std::numeric_limits<std::size_t>::max()};
    std::vector<std::size_t>   nextnLen;             // [maxBatch] per-slot nextn KV length
    compute::ComputeBuffer mtpEmbB, mtpCatB, mtpEhB; // [maxBatch,d]/[maxBatch,2d]/[maxBatch,d]
    compute::ComputeBuffer mtpTmpE, mtpTmpH;         // [maxBatch,d] rmsnorm temps
    compute::ComputeBuffer mtpDraftLogitsB, mtpLmScrB;
    compute::ComputeBuffer mtpSeqLensDev, mtpStartPosDev; // [maxBatch] nextn positions
    compute::ComputeBuffer mtpSeedHid;               // [maxBatch,d] broadcast seed hidden
    std::vector<std::int32_t>  mtpSeqLensH, mtpStartPosH;
    std::vector<std::uint32_t> mtpWriteBlockId;
    std::vector<std::int32_t>  mtpWriteSlot;
    std::vector<std::int32_t>  mtpPrevTok;           // [maxBatch] host prevTok
    std::vector<float>         mtpHostLogitsB;       // [maxBatch*vocab_lm] batched readback
    };
    MtpServingState mtp;
};

// =======================================================================
// Non-paged L0 / Xe-LPG serving substrate (M9.1 / ADR 2026-08-18). One
// contiguous KvCache slab per slot (KvCacheSlabPool) driven by the
// backend-neutral ArchBackend::runBlockBatched via SlabDecodeStepper. No
// paged pool, no SsmState, no MoE routing scratch — Gemma 4 has no GDN and
// all layers hold KV, so the slab pool IS the per-sequence KvCache contract
// runBlockBatched already writes into. Selected when the loaded backend is
// not qwen35moe but reports capabilities().supportsBatchedDecode (Gemma 4 MoE).
// =======================================================================
struct L0ServingState {
    std::size_t maxBatch{0};
    std::size_t maxContext{0};
    std::size_t prefillChunk{0};
    // 5.34.36: row budget of one ragged slab forward (prefillChunk + maxBatch:
    // a full prefill chunk plus one row per slot), 0 = ragged path off.
    std::size_t raggedRows{0};

    std::unique_ptr<serving::KvCacheSlabPool>   slab;
    std::unique_ptr<serving::SlabDecodeStepper> stepper;
    std::optional<BlockBuffers>                 decodeSb;   // maxT = maxBatch
    std::optional<BlockBuffers>                 prefillSb;  // maxT = prefillChunk

    std::vector<std::int32_t> stepTokens;   // [maxBatch] decode input staging
    std::vector<std::uint8_t> stepHoles;    // 5.34.15 [maxBatch] idle-row flags

    // Per-slot sampling / penalties / tool grammar / logprobs (8.19.5.1).
    serving::SlotSampling sampling;
};

ServingSession::ServingSession(InferenceEngine& engine) : _e{engine} {}
ServingSession::~ServingSession() = default;

std::vector<std::vector<std::int32_t>>
ServingSession::generateBatch(
        const std::vector<std::vector<std::int32_t>>& prompts,
        std::size_t maxNew, std::int32_t eosId) {
    namespace cmp = mimirmind::compute;

    if (_e.backend() == nullptr) {
        throw std::runtime_error("generateBatch: no model loaded");
    }
    auto* qb = dynamic_cast<arch::Qwen3_5MoeBackend*>(_e.backend());
    if (qb == nullptr) {
        throw std::runtime_error(
            "generateBatch: batched serving only supports qwen35moe");
    }
    // 5.27 I-9a: a fresh batched run starts a new sequence per slot — clear any
    // carried per-sequence forward context (qwen4_exp PLE n-gram rolling context)
    // so a prior single-session/batched run cannot contaminate it. No-op for
    // other archs.
    qb->resetForwardContext();
    const std::size_t nSeq = prompts.size();
    if (nSeq == 0 || maxNew == 0) {
        throw std::runtime_error("generateBatch: empty request");
    }
    std::vector<std::size_t> Tps(nSeq);
    std::size_t maxTp = 0;
    for (std::size_t s = 0; s < nSeq; ++s) {
        if (prompts[s].empty()) {
            throw std::runtime_error("generateBatch: empty prompt in batch");
        }
        Tps[s] = prompts[s].size();
        maxTp  = std::max(maxTp, Tps[s]);
    }

    const auto* tokEmb  = _e.weights().find("token_embd.weight");
    const auto* outNorm = _e.weights().find("output_norm.weight");
    const auto* lmHead  = _e.weights().find("output.weight");
    if (lmHead == nullptr) {
        lmHead = tokEmb;
    }
    if (tokEmb == nullptr || outNorm == nullptr || lmHead == nullptr) {
        throw std::runtime_error("generateBatch: embed/norm/lm_head missing");
    }

    const std::size_t d_model   = _e.config().embeddingLength;
    const std::size_t vocab_lm  = lmHead->dimensions.size() >= 2
                                      ? lmHead->dimensions[1] : _e.tokenizer().vocabSize();
    const std::size_t vocab_emb = tokEmb->dimensions.size() >= 2
                                      ? tokEmb->dimensions[1] : _e.tokenizer().vocabSize();
    const std::size_t total     = maxTp + maxNew;

    const std::size_t nKvHeads   = _e.config().headCountKv;
    const std::size_t headDim    = _e.config().headDim();
    const std::size_t K          = _e.config().expertUsedCount;
    const std::size_t blockCount = _e.config().blockCount;
    std::size_t nFullAttn = 0;
    for (std::size_t b = 0; b < blockCount; ++b) {
        if (!_e.config().isRecurrentLayer(b)) ++nFullAttn;
    }

    // Paged pool with contiguous blocks per sequence (validation harness).
    const std::size_t blockSize    = 16;
    const std::size_t blocksPerSeq = (total + blockSize - 1) / blockSize;
    const std::size_t numBlocks    = nSeq * blocksPerSeq;
    serving::PagedKvPool pool(*_e.ops(), nFullAttn, numBlocks, blockSize,
                              nKvHeads, headDim, servingKvDtypeFor(_e));

    SsmState ssm(*_e.ops(), blockCount, _e.config().ssmStateElemsPerLayer(),
                 _e.config().ssmConvStateElemsPerLayer(), nSeq);

    const auto qkv = qb->maxQKVDims();
    BlockBuffers sb = allocBlockBuffers(*_e.ops(), _e.config(), /*maxT=*/nSeq,
                                        /*maxSeq=*/nSeq, qkv.first, qkv.second,
                                        /*withFusedQkv=*/false,
                                        /*withKvFp32Scratch=*/true,
                                        /*withQGate=*/true, /*withSsm=*/true,
                                        /*perSeqConvInput=*/true);
    sb.ssmStatePtr     = ssm.statePtr();
    sb.ssmConvStatePtr = ssm.convStatePtr();
    sb.ssmSlabNSeq     = ssm.nSeq();

    auto expIdxBuf = _e.ops()->allocate(nSeq * K * sizeof(std::int32_t));
    auto kwBuf     = _e.ops()->allocate(nSeq * K * sizeof(float));

    std::vector<std::int32_t> blockTablesH(nSeq * blocksPerSeq);
    for (std::size_t s = 0; s < nSeq; ++s) {
        for (std::size_t i = 0; i < blocksPerSeq; ++i) {
            blockTablesH[s * blocksPerSeq + i] =
                static_cast<std::int32_t>(s * blocksPerSeq + i);
        }
    }
    auto blockTablesDev = _e.ops()->allocate(blockTablesH.size() * sizeof(std::int32_t));
    _e.ops()->uploadHostBytes(blockTablesDev.get(), blockTablesH.data(),
                             blockTablesH.size() * sizeof(std::int32_t));
    auto seqLensDev  = _e.ops()->allocate(nSeq * sizeof(std::int32_t));
    auto startPosDev = _e.ops()->allocate(nSeq * sizeof(std::int32_t));

    auto xBufB   = _e.ops()->allocate(nSeq * d_model  * sizeof(float));
    auto normB   = _e.ops()->allocate(nSeq * d_model  * sizeof(float));
    auto logitsB = _e.ops()->allocate(nSeq * vocab_lm * sizeof(float));
    auto lmScr   = _e.ops()->allocate(std::max(d_model, vocab_lm) * sizeof(float));
    float* const xBuf   = xBufB.as<float>();
    float* const normBuf= normB.as<float>();
    float* const logits = logitsB.as<float>();

    std::vector<std::uint32_t> writeBlockId(nSeq);
    std::vector<std::int32_t>  writeSlot(nSeq);
    std::vector<std::int32_t>  seqLensH(nSeq);
    std::vector<std::int32_t>  startPosH(nSeq);
    std::vector<std::uint8_t>  isSeqStart(nSeq);
    std::vector<std::int32_t>  inputTok(nSeq);
    std::vector<std::vector<std::int32_t>> out(nSeq);

    const bool timing = std::getenv("MIMIRMIND_BATCH_TIMING") != nullptr;
    // Overhead probe: per decode step, measure host-enqueue (dispatch, no
    // flush) vs GPU-drain (a single flush after). NOTE: host-enqueue time is
    // NOT purely CUDA-graph-removable launch overhead — once the GPU is
    // saturated the async launches block on queue back-pressure, so dispatch
    // then tracks GPU compute, not removable overhead. Use the nSeq=1 dispatch
    // (~no back-pressure) as the genuine launch/host-overhead baseline; growth
    // beyond that with nSeq is dominated by GPU back-pressure (GPU-bound).
    // Distinct from `timing` (which flushes per block and thus serialises).
    const bool ohMode = std::getenv("MIMIRMIND_BATCH_OVERHEAD") != nullptr;
    double tFull = 0.0, tLin = 0.0, tLm = 0.0, tPre = 0.0;
    double tDisp = 0.0, tDrain = 0.0;
    double tDispFull = 0.0, tDispLin = 0.0;
    std::size_t ohSteps = 0;
    using clk = std::chrono::steady_clock;

    // Serving-decode CUDA-graph probe (Milestone 0): capture the device-driven
    // block loop once (after a warmup step so lazy decode-shape work is done) and
    // replay it. NOTE: correctness needs the per-step ctx values
    // (writeBlockId/writeSlot/maxSeqLen) to become device slots updated OUTSIDE
    // the graph; until then replay reuses the capture step's KV write location,
    // so this probe measures capturability + replay speed, not correct tokens.
    // Env-gated, CUDA-only.
#ifdef MIMIRMIND_HAVE_CUDA
    // Piecewise serving-decode CUDA graph (vLLM-style): capture the RECURRENT
    // (GDN) blocks — fixed-shape at T=1, no paged attention, no paged-KV write —
    // one graph per block, and run the full-attention blocks EAGER (their varlen
    // paged attention reads the true seqLensDev, so no context-length is baked
    // into a graph). The GDN blocks are ~9.4ms of the ~12.9ms host launch
    // overhead, so this captures the bulk while sidestepping varlen entirely.
    const bool servingGraphOn = std::getenv("MIMIRMIND_SERVING_GRAPH") != nullptr;
    std::vector<core::cuda::CudaGraph> blockGraphs;
    bool        servingGraphFailed = false;
    std::size_t decStep            = 0;
    if (servingGraphOn) {
        blockGraphs.resize(blockCount);
    }
#endif

    auto stepForward = [&](std::size_t p) {
        const auto tp0 = clk::now();
        cmp::embeddingLookup(tokEmb->type, tokEmb->usmPtr, d_model, vocab_emb,
                             std::span<const std::int32_t>{inputTok.data(), nSeq},
                             xBuf);
        for (std::size_t s = 0; s < nSeq; ++s) {
            writeBlockId[s] = static_cast<std::uint32_t>(s * blocksPerSeq + p / blockSize);
            writeSlot[s]    = static_cast<std::int32_t>(p % blockSize);
            seqLensH[s]     = static_cast<std::int32_t>(p + 1);
            startPosH[s]    = static_cast<std::int32_t>(p);
            isSeqStart[s]   = (p == 0) ? 1U : 0U;
        }
        // 5.27.11.2: per-slot PLE n-gram token feed (qwen4_exp). Each row is one
        // token of an independent slot; isSeqStart resets that slot's rolling
        // context. No-op for other archs.
        qb->prepareForwardBatched(
            std::span<const std::int32_t>{inputTok.data(), nSeq},
            std::span<const std::uint8_t>{isSeqStart.data(), nSeq}, nSeq);
        _e.ops()->uploadHostBytes(seqLensDev.get(),  seqLensH.data(),  nSeq * sizeof(std::int32_t));
        _e.ops()->uploadHostBytes(startPosDev.get(), startPosH.data(), nSeq * sizeof(std::int32_t));
        arch::BatchedDecodeCtx ctx{};
        ctx.nSeq            = nSeq;
        ctx.pool            = &pool;
        ctx.writeBlockId    = writeBlockId.data();
        ctx.writeSlot       = writeSlot.data();
        ctx.blockTablesDev  = static_cast<const std::int32_t*>(blockTablesDev.get());
        ctx.seqLensDev      = static_cast<const std::int32_t*>(seqLensDev.get());
        ctx.maxBlocksPerSeq = blocksPerSeq;
        ctx.maxSeqLen       = static_cast<std::int32_t>(p + 1); // uniform bench pos
        ctx.startPosDev     = static_cast<const std::int32_t*>(startPosDev.get());
        ctx.expIdxSlot      = expIdxBuf.as<std::int32_t>();
        ctx.kwSlot          = kwBuf.as<float>();
        ctx.isSeqStart      = isSeqStart.data();

        if (timing) {
            _e.ops()->flush();
            tPre += std::chrono::duration<double, std::milli>(clk::now() - tp0).count();
        }
        if (ohMode) {
            // Pure host enqueue per block (no per-block flush → non-serialising,
            // GPU work overlaps), bucketed by block class, then one drain.
            // Skip the first steps (first-touch PTX JIT / warm-up).
            double dFull = 0.0, dLin = 0.0;
            for (std::size_t b = 0; b < blockCount; ++b) {
                const auto tb0 = clk::now();
                qb->runBlockBatched(b, xBuf, ctx, sb);
                qb->applyResidualSteer(b, xBuf, (ctx.nRow != 0 ? ctx.nRow : ctx.nSeq));
                const double dt =
                    std::chrono::duration<double, std::milli>(clk::now() - tb0).count();
                if (_e.config().isRecurrentLayer(b)) dLin += dt; else dFull += dt;
            }
            const double tdisp = dFull + dLin;
            const auto tf0 = clk::now();
            _e.ops()->flush();
            const double tdrain =
                std::chrono::duration<double, std::milli>(clk::now() - tf0).count();
            if (p >= 4) {
                tDisp     += tdisp;
                tDrain    += tdrain;
                tDispFull += dFull;
                tDispLin  += dLin;
                ++ohSteps;
            }
        } else {
#ifdef MIMIRMIND_HAVE_CUDA
            if (servingGraphOn && !servingGraphFailed && !timing) {
                auto& gstream = _e.cudaOps().stream();
                // Piecewise by SEGMENT: capture each contiguous run of recurrent
                // (GDN) blocks as ONE graph (collapsing its many kernel launches
                // into a single replay — this is where the launch-overhead win
                // is), and run the full-attention blocks eager (varlen). The
                // segment's graph is stored at its start-block index.
                for (std::size_t b = 0; b < blockCount; ) {
                    if (!_e.config().isRecurrentLayer(b)) {
                        qb->runBlockBatched(b, xBuf, ctx, sb);      // full-attn eager
                        qb->applyResidualSteer(b, xBuf, (ctx.nRow != 0 ? ctx.nRow : ctx.nSeq));
                        ++b;
                        continue;
                    }
                    std::size_t segEnd = b;
                    while (segEnd < blockCount &&
                           _e.config().isRecurrentLayer(segEnd)) {
                        ++segEnd;
                    }
                    auto runSeg = [&] {
                        for (std::size_t bb = b; bb < segEnd; ++bb) {
                            qb->runBlockBatched(bb, xBuf, ctx, sb);
                            qb->applyResidualSteer(bb, xBuf, (ctx.nRow != 0 ? ctx.nRow : ctx.nSeq));
                        }
                    };
                    core::cuda::CudaGraph& g = blockGraphs[b];
                    if (g.valid()) {
                        g.launch(gstream);
                    } else if (decStep >= 1) {                      // warmup at 0
                        try {
                            g.capture(gstream, runSeg);
                            g.launch(gstream);
                        } catch (const std::exception& ex) {
                            MM_LOG_WARN("serving-graph",
                                "segment [{}, {}) capture FAILED: {} — eager",
                                b, segEnd, ex.what());
                            servingGraphFailed = true;
                            runSeg();
                        }
                    } else {
                        runSeg();                                   // warmup
                    }
                    b = segEnd;
                }
                if (decStep == 1 && !servingGraphFailed) {
                    MM_LOG_INFO("serving-graph",
                        "piecewise capture done (recurrent blocks graphed, "
                        "full-attn eager)");
                }
                ++decStep;
            } else
#endif
            {
                for (std::size_t b = 0; b < blockCount; ++b) {
                    const auto tb0 = timing ? clk::now() : clk::time_point{};
                    qb->runBlockBatched(b, xBuf, ctx, sb);
                    qb->applyResidualSteer(b, xBuf, (ctx.nRow != 0 ? ctx.nRow : ctx.nSeq));
                    if (timing) {
                        _e.ops()->flush();
                        const double dt =
                            std::chrono::duration<double, std::milli>(clk::now() - tb0).count();
                        if (_e.config().isRecurrentLayer(b)) tLin += dt; else tFull += dt;
                    }
                }
            }
        }
    };

    // Greedy sampling on-device: compute the per-row argmax with a device kernel
    // and read back only nSeq token ids (4 B each), instead of the full logits
    // (nSeq * vocab_lm floats = ~600 KB/seq) plus a host argmax over the whole
    // vocabulary. That host round-trip is a big per-step cost that CUDA graphs
    // do not remove (it is not launch overhead) and that vLLM avoids by sampling
    // on the GPU.
    auto argmaxDev = _e.ops()->allocate(nSeq * sizeof(std::int32_t));
    std::vector<std::int32_t> toksHost(nSeq);
    auto lmHeadSample = [&]() -> std::vector<std::int32_t> {
        // 5.27 I-9a: for Hyper-Connections archs (qwen4_exp) the top-level mixer
        // collapse REPLACES output_norm — collapse the 4 streams into xBuf and
        // feed lm_head directly (skip the plain final RMSNorm). Mirrors the
        // single-session useHc + sampleNext(skipFinalNorm=true).
        const float* lmIn = normBuf;
        if (qb->capabilities().usesHyperConnections) {
            qb->collapseHyperStreams(nSeq, sb, xBuf);
            lmIn = xBuf;
        } else {
            _e.ops()->rmsNormAsync(xBuf, nSeq, d_model,
                                  static_cast<const float*>(outNorm->usmPtr),
                                  _e.config().rmsNormEps, normBuf);
        }
        _e.gmm()->matmul(lmHead->type, lmHead->usmPtr, vocab_lm, d_model,
                        lmIn, nSeq, logits, lmScr.as<float>());
        _e.ops()->argmaxRowsAsync(logits, argmaxDev.as<std::int32_t>(),
                                 nSeq, vocab_lm);
        _e.ops()->flush();
        _e.ops()->readbackToHost(toksHost.data(), argmaxDev.get(),
                                nSeq * sizeof(std::int32_t));
        return toksHost;
    };

    // Lockstep decode: at global step g every sequence is at position g,
    // feeding its prompt token while g < its prompt length, then its own
    // last sampled token.
    std::vector<std::int32_t> lastTok(nSeq, 0);
    std::vector<char>         finished(nSeq, 0);
    const std::size_t totalSteps = maxTp + maxNew;
    for (std::size_t g = 0; g < totalSteps; ++g) {
        for (std::size_t s = 0; s < nSeq; ++s) {
            inputTok[s] = (g < Tps[s]) ? prompts[s][g] : lastTok[s];
        }
        stepForward(g);
        const auto tl0 = timing ? clk::now() : clk::time_point{};
        const std::vector<std::int32_t> toks = lmHeadSample();
        if (timing) {
            tLm += std::chrono::duration<double, std::milli>(clk::now() - tl0).count();
        }
        bool allDone = true;
        for (std::size_t s = 0; s < nSeq; ++s) {
            if (finished[s] != 0) {
                continue;
            }
            if (g + 1 >= Tps[s]) {              // toks[s] is a generated token
                out[s].push_back(toks[s]);
                lastTok[s] = toks[s];
                if (toks[s] == eosId || out[s].size() >= maxNew) {
                    finished[s] = 1;
                }
            }
            if (finished[s] == 0) {
                allDone = false;
            }
        }
        if (allDone) {
            break;
        }
    }
    if (timing) {
        std::fprintf(stderr,
            "[batch-timing] nSeq=%zu full-attn=%.1f ms  linear=%.1f ms  "
            "lm-head=%.1f ms  prep=%.1f ms  (total blocks-only=%.1f ms)\n",
            nSeq, tFull, tLin, tLm, tPre, tFull + tLin);
        std::fflush(stderr);
    }
    if (ohMode && ohSteps > 0) {
        const double disp  = tDisp / static_cast<double>(ohSteps);
        const double drain = tDrain / static_cast<double>(ohSteps);
        const double frac  = 100.0 * tDisp / (tDisp + tDrain);
        std::fprintf(stderr,
            "[batch-overhead] nSeq=%zu steps=%zu blocks=%zu  "
            "dispatch(host-enqueue)=%.3f ms/step  drain(gpu)=%.3f ms/step  "
            "=> host-enqueue=%.1f%% (launch overhead + GPU back-pressure; "
            "compare vs nSeq=1 for the removable share)\n"
            "               dispatch split: full-attn-blocks=%.3f ms/step  "
            "linear/GDN-blocks=%.3f ms/step\n",
            nSeq, ohSteps, blockCount, disp, drain, frac,
            tDispFull / static_cast<double>(ohSteps),
            tDispLin / static_cast<double>(ohSteps));
        std::fflush(stderr);
    }
    return out;
}

std::vector<std::vector<std::int32_t>>
ServingSession::generateServingParity(std::span<const std::int32_t> promptIds,
                                      std::size_t nSeq, std::size_t maxNew) {
    if (promptIds.empty()) {
        throw std::runtime_error("generateServingParity: empty prompt");
    }
    // nSeq copies of the SAME prompt, no EOS stop (eosId=-1 never matches a
    // valid token id) => exactly maxNew tokens per sequence, so the streams
    // are directly comparable to single-session greedy generate().
    const std::vector<std::int32_t>        p(promptIds.begin(), promptIds.end());
    std::vector<std::vector<std::int32_t>> prompts(nSeq, p);
    return generateBatch(prompts, maxNew, /*eosId=*/-1);
}

void ServingSession::ensureServingState(std::size_t maxBatch,
                                        std::size_t maxContext) {
    if (_e.backend() == nullptr) {
        throw std::runtime_error("ensureServingState: no model loaded");
    }
    auto* qb = dynamic_cast<arch::Qwen3_5MoeBackend*>(_e.backend());
    if (qb == nullptr) {
        // L0 / Xe-LPG path: a backend implementing the neutral synchronized
        // batched decode (Gemma 4 MoE) serves through the non-paged slab
        // substrate instead of the qwen35moe paged pool.
        if (!_e.backend()->capabilities().supportsBatchedDecode) {
            throw std::runtime_error(
                "ensureServingState: continuous batching requires qwen35moe or "
                "a backend that reports supportsBatchedDecode");
        }
        if (maxBatch == 0 || maxContext == 0) {
            throw std::runtime_error(
                "ensureServingState: maxBatch/maxContext must be > 0");
        }
        if (_l0 != nullptr && _l0->maxBatch >= maxBatch &&
            _l0->maxContext >= maxContext) {
            return;   // idempotent unless capacity must grow
        }

        const auto* tokEmb  = _e.weights().find("token_embd.weight");
        const auto* outNorm = _e.weights().find("output_norm.weight");
        const auto* lmHead  = _e.weights().find("output.weight");
        if (lmHead == nullptr) {
            lmHead = tokEmb;
        }
        if (tokEmb == nullptr || outNorm == nullptr || lmHead == nullptr) {
            throw std::runtime_error(
                "ensureServingState: embed/norm/lm_head missing");
        }

        auto l0 = std::make_unique<L0ServingState>();
        l0->maxBatch   = maxBatch;
        l0->maxContext = maxContext;
        // One prefill forward handles up to prefillChunk prompt tokens; the
        // batcher splits longer prompts into successive appends.
        l0->prefillChunk = std::min<std::size_t>(maxContext, 512);
        // 5.34.36: ragged slab forward (decode rows + a prefill chunk in one
        // forward) for backends that implement it. Default ON there (GB10
        // kolibri1 A/B: decode gap during a 16k prefill 34 s -> 1.1 s, TTFT
        // +4..8%); MIMIRMIND_SLAB_RAGGED=0 turns it off.
        {
            bool ragged = true;
            if (const char* e = std::getenv("MIMIRMIND_SLAB_RAGGED")) {
                ragged = (e[0] == '1' && e[1] == '\0');
            }
            if (ragged && _e.backend()->capabilities().supportsRaggedSlab) {
                l0->raggedRows = l0->prefillChunk + maxBatch;
            }
        }
        const std::size_t prefillRowsMax =
            std::max(l0->prefillChunk, l0->raggedRows);

        // Optional blocked-NVFP4 lm_head sibling (loader step 5f-lmhead); the
        // stepper dispatches it only at low batch (MIMIRMIND_LMHEAD_NVFP4).
        const auto* lmHeadNv = _e.weights().find("output.weight.nv");
        serving::SlabDecodeStepper::Weights w{tokEmb, outNorm, lmHead, lmHeadNv};
        serving::SlabDecodeStepper::Dims dims{};
        dims.dModel   = _e.config().embeddingLength;
        dims.vocabLm  = lmHead->dimensions.size() >= 2 ? lmHead->dimensions[1]
                                                       : _e.tokenizer().vocabSize();
        dims.vocabEmb = tokEmb->dimensions.size() >= 2 ? tokEmb->dimensions[1]
                                                       : _e.tokenizer().vocabSize();
        dims.blockCount     = _e.config().blockCount;
        dims.rmsNormEps     = _e.config().rmsNormEps;
        dims.scaleEmbedding = _e.backend()->capabilities().scalesEmbedding;

        // F32 KV by default. The Gemma 4 batched-decode attention (M-L0.Batch
        // Phase 1, runAttentionSectionBatched) supports F32 KV exclusively —
        // it throws on Q8_0/FP16 — so the slab substrate is F32, independent
        // of the engine's single-session `_kvDtype` (which may be Q8_0 on the
        // NUC). 5.34.37: backends whose slab paths stage K/V through fp32 and
        // cast on commit (kolibri1) take FP16 slabs with
        // MIMIRMIND_SLAB_KV_FP16=1 — half the slab memory.
        const KvDtype kvDtype = [&] {
            const char* e = std::getenv("MIMIRMIND_SLAB_KV_FP16");
            const bool  want = e != nullptr && e[0] == '1' && e[1] == '\0';
            if (want && !_e.backend()->capabilities().supportsSlabKvFp16) {
                MM_LOG_WARN("serving", "MIMIRMIND_SLAB_KV_FP16=1 ignored: backend '{}' has no FP16 slab path",
                            _e.backend()->name());
                return KvDtype::F32;
            }
            return want ? KvDtype::FP16 : KvDtype::F32;
        }();
        l0->slab = serving::KvCacheSlabPool::forBackend(
            *_e.ops(), *_e.backend(), maxBatch, maxContext, kvDtype);
        l0->stepper = std::make_unique<serving::SlabDecodeStepper>(
            *_e.ops(), *_e.gmm(), *_e.backend(), *l0->slab, w, dims,
            prefillRowsMax);

        const auto [qDimMax, kvDimMax] = _e.backend()->maxQKVDims();
        const bool withFusedQkv =
            _e.fusedQkv() != nullptr && _e.fusedQkv()->anyFused();
        const bool withKvFp32Scratch =
            (kvDtype == KvDtype::Q8_0 || kvDtype == KvDtype::FP16);
        const bool withQGate = _e.backend()->capabilities().needsQGateScratch;
        const bool withSsm   = _e.backend()->capabilities().needsSsmScratch;
        l0->decodeSb = allocBlockBuffers(
            *_e.ops(), _e.config(), /*maxT=*/maxBatch, /*maxSeq=*/maxContext,
            qDimMax, kvDimMax, withFusedQkv, withKvFp32Scratch,
            withQGate, withSsm);
        l0->prefillSb = allocBlockBuffers(
            *_e.ops(), _e.config(), /*maxT=*/prefillRowsMax, /*maxSeq=*/maxContext,
            qDimMax, kvDimMax, withFusedQkv, withKvFp32Scratch,
            withQGate, withSsm);
        l0->stepTokens.resize(maxBatch);
        l0->sampling.reset(maxBatch);

        MM_LOG_INFO("serving",
                    "L0 slab serving state: maxBatch={} maxContext={} "
                    "prefillChunk={} raggedRows={} kv={} (backend '{}')",
                    maxBatch, maxContext, l0->prefillChunk, l0->raggedRows,
                    kvDtype == KvDtype::FP16 ? "fp16" : "f32", _e.backend()->name());
        _l0 = std::move(l0);
        return;
    }
    if (maxBatch == 0 || maxContext == 0) {
        throw std::runtime_error("ensureServingState: maxBatch/maxContext must be > 0");
    }
    // Idempotent unless capacity must grow.
    if (_state != nullptr && _state->maxBatch >= maxBatch &&
        _state->maxContext >= maxContext) {
        return;
    }

    const auto* tokEmb  = _e.weights().find("token_embd.weight");
    const auto* outNorm = _e.weights().find("output_norm.weight");
    const auto* lmHead  = _e.weights().find("output.weight");
    if (lmHead == nullptr) {
        lmHead = tokEmb;
    }
    if (tokEmb == nullptr || outNorm == nullptr || lmHead == nullptr) {
        throw std::runtime_error("ensureServingState: embed/norm/lm_head missing");
    }

    auto st = std::make_unique<ServingState>();
    st->maxBatch   = maxBatch;
    st->maxContext = maxContext;
    st->blockSize  = 16;
    st->blocksPerSeq =
        (maxContext + st->blockSize - 1) / st->blockSize;

    st->d_model   = _e.config().embeddingLength;
    st->vocab_lm  = lmHead->dimensions.size() >= 2 ? lmHead->dimensions[1]
                                                   : _e.tokenizer().vocabSize();
    st->vocab_emb = tokEmb->dimensions.size() >= 2 ? tokEmb->dimensions[1]
                                                   : _e.tokenizer().vocabSize();
    st->blockCount = _e.config().blockCount;
    st->tokEmb  = tokEmb;
    st->outNorm = outNorm;
    st->lmHead  = lmHead;
    st->qb      = qb;

    const std::size_t nKvHeads = _e.config().headCountKv;
    const std::size_t headDim  = _e.config().headDim();
    const std::size_t K        = _e.config().expertUsedCount;
    std::size_t nFullAttn = 0;
    for (std::size_t b = 0; b < st->blockCount; ++b) {
        if (!_e.config().isRecurrentLayer(b)) ++nFullAttn;
    }

    // Increment E5b: one extra paged layer holds the nextn (MTP) KV so the
    // batched draft can attend it through the same per-slot block tables.
    const bool        hasMtp      = _e.mtpAvailable();
    const std::size_t nPoolLayers = nFullAttn + (hasMtp ? 1 : 0);
    st->mtp.mtpPoolLayer = hasMtp ? nFullAttn
                              : std::numeric_limits<std::size_t>::max();
    // 5.28.1.2.b cross-slot store settings, read here because the shared KV
    // pool below reserves the store's byte cap (the store is built further down).
    bool hasRecurrent = false;
    std::size_t nRecurrent = 0;
    for (std::size_t L = 0; L < st->blockCount; ++L) {
        if (_e.config().isRecurrentLayer(L)) { hasRecurrent = true; ++nRecurrent; }
    }
    bool xslotOn = hasRecurrent;
    if (const char* xs = std::getenv("MIMIRMIND_GDN_XSLOT")) {
        xslotOn = (std::atol(xs) > 0) && hasRecurrent;
    }
    // Byte budget: the entry cap alone does not bound memory, because an
    // image's KV part grows with its prefix length (64 entries near maxContext
    // reach tens of GiB). Default 16 GiB keeps the measured RAG working set
    // (~133 MiB/entry, ~8.5 GiB at 64) fully cached; 0 = unbounded.
    std::size_t xslotMaxMib = 16384;
    if (const char* xb = std::getenv("MIMIRMIND_GDN_XSLOT_MAX_MIB")) {
        const long v = std::atol(xb);
        if (v >= 0) xslotMaxMib = static_cast<std::size_t>(v);
    }
    // 5.21.29.8 — global byte budget of the warm-slot checkpoint rings. Each
    // checkpoint is one recurrent-only SSM+conv image (~63 MiB on qwen3.6); at
    // 8 per slot, 64 slots would reach ~32 GiB. The per-slot depth becomes
    // budget / (maxBatch x image), clamped to [1, 8]: 16 slots keep all 8 at
    // the default 8192 MiB, 64 slots keep 2 (the deepest ones).
    constexpr std::size_t kMiB = std::size_t{1} << 20;
    const std::size_t ckptImageBytes =
        nRecurrent * (_e.config().ssmStateElemsPerLayer() +
                      _e.config().ssmConvStateElemsPerLayer()) * sizeof(float);
    std::size_t ckptBudgetMib = 8192;
    if (const char* cb = std::getenv("MIMIRMIND_GDN_CKPT_MAX_MIB")) {
        const long v = std::atol(cb);
        if (v > 0) ckptBudgetMib = static_cast<std::size_t>(v);
    }
    if (ckptImageBytes > 0) {
        st->ckptRing.maxPerSlot = std::clamp<std::size_t>(
            ckptBudgetMib * kMiB / (maxBatch * ckptImageBytes), 1,
            SlotSsmCheckpointRing::kMaxPerSlot);
        MM_LOG_INFO("serving",
                    "GDN checkpoint ring: {} per slot x {} slots x {} MiB = {} MiB "
                    "(budget MIMIRMIND_GDN_CKPT_MAX_MIB={})",
                    st->ckptRing.maxPerSlot, maxBatch, ckptImageBytes / kMiB,
                    st->ckptRing.maxPerSlot * maxBatch * ckptImageBytes / kMiB,
                    ckptBudgetMib);
    }

    // 5.21.29: MIMIRMIND_KV_POOL=shared hands blocks out on demand from one
    // pool (vLLM-style) instead of reserving maxContext per slot. Its size is
    // the free device memory minus everything that grows after this point:
    // the SSM slab, the checkpoint rings at their cap, the cross-slot store at
    // its byte cap (when on) and a headroom for activation scratch / the host
    // (MIMIRMIND_KV_POOL_RESERVE_MIB, default 8192). Capped at the static
    // size; at least one full context. MIMIRMIND_KV_POOL_BLOCKS sets the
    // block count directly (tests).
    const bool sharedKv = [] {
        const char* e = std::getenv("MIMIRMIND_KV_POOL");
        return e != nullptr && std::string_view{e} == "shared";
    }();
    const std::size_t staticBlocks =
        serving::SlotBlockTable::staticPoolBlocks(maxBatch, st->blocksPerSeq);
    st->numBlocks = staticBlocks;
    if (sharedKv) {
        const KvDtype     kvDt = servingKvDtypeFor(_e);
        const std::size_t eb   = kvDt == KvDtype::FP8_E4M3 ? 1
                               : kvDt == KvDtype::FP16     ? 2 : 4;
        const std::size_t bytesPerBlock =
            nPoolLayers * 2 * st->blockSize * nKvHeads * headDim * eb;
        std::size_t reserveMib = 8192;
        if (const char* r = std::getenv("MIMIRMIND_KV_POOL_RESERVE_MIB")) {
            const long v = std::atol(r);
            if (v >= 0) reserveMib = static_cast<std::size_t>(v);
        }
        const std::size_t ssmBytes =
            maxBatch * st->blockCount *
            (_e.config().ssmStateElemsPerLayer() +
             _e.config().ssmConvStateElemsPerLayer()) * sizeof(float);
        const std::size_t ckptCapB = st->ckptRing.maxPerSlot * maxBatch * ckptImageBytes;
        const std::size_t xslotCapB = xslotOn ? xslotMaxMib * kMiB : 0;
        const std::size_t freeB   = _e.memoryTelemetry().deviceFreeBytes;
        const std::size_t keepB   = reserveMib * kMiB + ssmBytes + ckptCapB + xslotCapB;
        const std::size_t budgetB = freeB > keepB ? freeB - keepB : 0;
        std::size_t blocks = budgetB / bytesPerBlock + 1;   // + scratch
        if (const char* nb = std::getenv("MIMIRMIND_KV_POOL_BLOCKS")) {
            const long v = std::atol(nb);
            if (v > 1) blocks = static_cast<std::size_t>(v);
        }
        st->numBlocks = std::clamp<std::size_t>(blocks, st->blocksPerSeq + 1,
                                                staticBlocks);
        MM_LOG_INFO("serving",
                    "paged KV pool: shared, {} blocks x {} tok = {} MiB ({} full "
                    "{}-tok contexts; static would be {} MiB for maxBatch={}); "
                    "device free {} MiB, kept: headroom {} MiB + SSM {} MiB + "
                    "checkpoints {} MiB + cross-slot store {} MiB",
                    st->numBlocks, st->blockSize,
                    st->numBlocks * bytesPerBlock / kMiB,
                    (st->numBlocks - 1) / st->blocksPerSeq, maxContext,
                    staticBlocks * bytesPerBlock / kMiB, maxBatch, freeB / kMiB,
                    reserveMib, ssmBytes / kMiB, ckptCapB / kMiB, xslotCapB / kMiB);
    }
    st->blocks = std::make_unique<serving::SlotBlockTable>(
        sharedKv ? serving::SlotBlockTable::Mode::Shared
                 : serving::SlotBlockTable::Mode::Static,
        maxBatch, st->blocksPerSeq, st->blockSize, st->numBlocks);
    {   // 8.16 Stage B: paged-KV pool + SSM recurrent state = KvCache.
        core::gpu::ScopedAllocCategory _kc{core::gpu::AllocCategory::KvCache};
        st->pool = std::make_unique<serving::PagedKvPool>(
            *_e.ops(), nPoolLayers, st->numBlocks, st->blockSize, nKvHeads, headDim,
            servingKvDtypeFor(_e));
        st->ssm = std::make_unique<SsmState>(
            *_e.ops(), st->blockCount, _e.config().ssmStateElemsPerLayer(),
            _e.config().ssmConvStateElemsPerLayer(), maxBatch);
        // 5.28.1.0 (Inc 0) — per-sequence SSM+conv snapshot size, the storage
        // budget for the planned GDN prefix-checkpoint (one checkpoint/slot).
        const std::size_t ssmSnapBytes =
            st->blockCount *
            (_e.config().ssmStateElemsPerLayer() +
             _e.config().ssmConvStateElemsPerLayer()) * sizeof(float);
        MM_LOG_INFO("ssmstate",
                    "serving GatedDeltaNet state: {} layers, {}+{} elems/layer, "
                    "{} MiB per-sequence snapshot (5.28.1 prefix-checkpoint "
                    "budget), slab nSeq={}",
                    st->blockCount, _e.config().ssmStateElemsPerLayer(),
                    _e.config().ssmConvStateElemsPerLayer(),
                    ssmSnapBytes / (1024 * 1024), maxBatch);
    }

    const auto qkv = qb->maxQKVDims();
    // 8.16 Stage B: everything from here to the end of the CUDA serving-state
    // setup (block-buffer substrate + per-slot scratch: expIdx/kw/blockTables/
    // seqLens/startPos/x/norm/logits/lmScr) is the Session substrate.
    core::gpu::ScopedAllocCategory _sc{core::gpu::AllocCategory::Session};
    st->sb = allocBlockBuffers(*_e.ops(), _e.config(), /*maxT=*/maxBatch,
                               /*maxSeq=*/maxBatch, qkv.first, qkv.second,
                               /*withFusedQkv=*/false, /*withKvFp32Scratch=*/true,
                               /*withQGate=*/true, /*withSsm=*/true,
                               /*perSeqConvInput=*/true);
    st->sb->ssmStatePtr     = st->ssm->statePtr();
    st->sb->ssmConvStatePtr = st->ssm->convStatePtr();
    st->sb->ssmSlabNSeq     = st->ssm->nSeq();

    st->expIdxBuf = _e.ops()->allocate(maxBatch * K * sizeof(std::int32_t));
    st->kwBuf     = _e.ops()->allocate(maxBatch * K * sizeof(float));

    // 5.21.29: per-slot block tables (row = slot) live in st->blocks; the
    // device copy is refreshed by uploadDirtyBlockTables before each forward.
    st->blockTablesDev =
        _e.ops()->allocate(st->blocks->hostTable().size() * sizeof(std::int32_t));
    uploadDirtyBlockTables(*_e.ops(), *st->blocks, st->blockTablesDev);
    st->seqLensDev  = _e.ops()->allocate(maxBatch * sizeof(std::int32_t));
    st->startPosDev = _e.ops()->allocate(maxBatch * sizeof(std::int32_t));

    // 5.28.1.2.b — cross-slot GDN prefix sharing store. Cap default OFF
    // (MIMIRMIND_GDN_XSLOT=1 opts in); LRU entry cap via MIMIRMIND_GDN_XSLOT_MAX,
    // LRU byte budget via MIMIRMIND_GDN_XSLOT_MAX_MIB.
    // Key granularity == the prefill chunk (the SSM-checkpoint boundary, so the
    // stored SSM state and KV both align at the same positions).
    // 5.28.1.2.b DEFAULT ON for GDN-hybrid (recurrent) backends — gates green
    // 2026-09-21 (correctness bit-exact + memory-bounded soak + RAG ~50% TTFT /
    // hit-rate 29->67%). Opt out via MIMIRMIND_GDN_XSLOT=0. No recurrent layers =>
    // nothing to share, stays off (and the store ops no-op on ssm==nullptr).
    st->xstore.xslot = xslotOn;   // read above, next to the KV pool sizing
    // Default 64: one entry per distinct RAG prefix (the producer caches only the
    // DEEPEST 512-boundary per prefix, so entries ~= distinct working-set prefixes,
    // not prefixes x boundaries). ~133 MiB/entry -> ~8.5 GiB at 64, trivial on the
    // 128 GB unified pool. cap=8 was too small for multi-tenant RAG (bench 09-21).
    std::size_t xslotMax = 64;
    if (const char* xm = std::getenv("MIMIRMIND_GDN_XSLOT_MAX")) {
        const long v = std::atol(xm);
        if (v > 0) xslotMax = static_cast<std::size_t>(v);
    }
    const std::size_t xblk = prefillChunkSize() ? prefillChunkSize() : 512;
    st->xstore.prefixIndex = std::make_unique<GdnPrefixIndex>(
        xblk, xslotMax, xslotMaxMib * std::size_t{1024} * 1024);
    if (st->xstore.xslot) {
        MM_LOG_INFO("serving",
                    "5.28.1.2.b cross-slot GDN prefix sharing ENABLED "
                    "(blockSize={} tok, maxEntries={}, maxMiB={})",
                    xblk, xslotMax, xslotMaxMib);
    }

    st->xBufB   = _e.ops()->allocate(maxBatch * st->d_model  * sizeof(float));
    st->normB   = _e.ops()->allocate(maxBatch * st->d_model  * sizeof(float));
    st->logitsB = _e.ops()->allocate(maxBatch * st->vocab_lm * sizeof(float));
    st->lmScr   = _e.ops()->allocate(std::max(st->d_model, st->vocab_lm) * sizeof(float));

    st->writeBlockId.resize(maxBatch);
    st->writeSlot.resize(maxBatch);
    st->seqLensH.resize(maxBatch);
    st->startPosH.resize(maxBatch);
    st->isSeqStart.resize(maxBatch);
    st->inputTok.resize(maxBatch);
    st->hostLogits.resize(maxBatch * st->vocab_lm);
    // 8.19.5: per-slot sampling state (defaults = greedy; set at admission).
    st->sampling.reset(maxBatch);
    // Opt-in GPU greedy argmax scratch — allocate only when enabled so the
    // default path stays byte-for-byte unchanged. See stepServing.
    st->gpuArgmax = envFlagSet("MIMIRMIND_SERVING_GPU_ARGMAX");
    if (st->gpuArgmax) {
        st->argmaxDev = _e.ops()->allocate(maxBatch * sizeof(std::int32_t));
        st->argmaxHost.resize(maxBatch);
    }

    // ---- Increment A: chunked multi-token prefill scratch ---------------
    // Default ON with an env rollback (MIMIRMIND_CHUNKED_PREFILL=0 -> the
    // token-by-token prefill path in ContinuousBatcher stays). The prefill
    // forward reuses the single-session runBlock(T>1) path, so its scratch is
    // sized exactly like the single-session BlockBuffers (perSeqConvInput
    // false, no Q8_0 kv scratch), maxT = prefillChunk.
    {
        const char* cpEnv = std::getenv("MIMIRMIND_CHUNKED_PREFILL");
        st->chunkedPrefill = (cpEnv == nullptr) || !(cpEnv[0] == '0' && cpEnv[1] == '\0');
        // Tokens per prefill forward. A prompt longer than this ingests as
        // several chunked T>1 forwards, each carrying the KV + recurrent state
        // forward (the between-chunk flush in prefillSlot commits each chunk
        // before the next reads its state). Bounds the prefill scratch
        // (BlockBuffers + xBufP are sized for maxT = chunk) and the per-chunk
        // step latency. Overridable via MIMIRMIND_PREFILL_CHUNK.
        std::size_t chunk = 512;
        if (const char* c = std::getenv("MIMIRMIND_PREFILL_CHUNK")) {
            const long v = std::strtol(c, nullptr, 10);
            if (v >= 1) chunk = static_cast<std::size_t>(v);
        }
        // Never exceed the slot capacity; a chunk spanning more than the
        // context would overrun the slot's block run.
        chunk = std::min(chunk, maxContext);
        st->prefillChunk = chunk;
        if (st->chunkedPrefill) {
            // FP16 KV needs the fp32 staging scratch in the PREFILL path too
            // (the fp16Path projects K/V into kvKFp32Scratch before the
            // kv_commit_fp16 cast); F32 prefill writes the cache in place and
            // does not (5.14 I1).
            const bool prefillKvFp32Scratch =
                (servingKvDtypeFor(_e) == KvDtype::FP16);
            st->sbPrefill = allocBlockBuffers(
                *_e.ops(), _e.config(), /*maxT=*/chunk, /*maxSeq=*/maxContext,
                qkv.first, qkv.second, /*withFusedQkv=*/false,
                // 5.21-III: the varlen prefill driver uses runFullAttentionBlock-
                // Batched, whose kProj/vProj scratch is kvKFp32Scratch — always
                // allocate it (not just for FP16 KV) so the ragged path has it.
                /*withKvFp32Scratch=*/true, /*withQGate=*/true,
                /*withSsm=*/true, /*perSeqConvInput=*/false);
            // SSM state pointers are (re)bound per prefillSlot call to the
            // target slot's slab slice; ssmSlabNSeq is the full slab width so
            // the per-layer stride matches stepServing's slab layout.
            st->sbPrefill->ssmSlabNSeq = st->ssm->nSeq();
            st->xBufP = _e.ops()->allocate(chunk * st->d_model * sizeof(float));
            st->prefillExpIdx = _e.ops()->allocate(chunk * K * sizeof(std::int32_t));
            st->prefillKw     = _e.ops()->allocate(chunk * K * sizeof(float));
            st->prefillTokH.resize(chunk);
            // 5.21-III MULTI-SLOT: sbMixed sized nRowMax (bounded token budget) with
            // perSeqConvInput so the conv input holds N per-slot state-tail|token
            // runs. Per-token vl* scratch sized nRowMax; per-slot [maxBatch].
            const std::size_t nRowMax = std::min<std::size_t>(maxContext, 4 * chunk);
            st->nRowMax = nRowMax;
            st->sbMixed = allocBlockBuffers(
                *_e.ops(), _e.config(), /*maxT=*/nRowMax, /*maxSeq=*/maxContext,
                qkv.first, qkv.second, /*withFusedQkv=*/false,
                /*withKvFp32Scratch=*/true, /*withQGate=*/true,
                /*withSsm=*/true, /*perSeqConvInput=*/true);
            st->sbMixed->ssmSlabNSeq = st->ssm->nSeq();
            st->xBufMixed  = _e.ops()->allocate(nRowMax * st->d_model * sizeof(float));
            st->mixedExpIdx = _e.ops()->allocate(nRowMax * K * sizeof(std::int32_t));
            st->mixedKw     = _e.ops()->allocate(nRowMax * K * sizeof(float));
            // 5.21-III varlen prefill driver scratch (per-token nRowMax; per-slot maxBatch).
            st->vlRopePosDev      = _e.ops()->allocate(nRowMax * sizeof(std::int32_t));
            st->vlWriteBlockIdDev = _e.ops()->allocate(nRowMax * sizeof(std::uint32_t));
            st->vlWriteSlotDev    = _e.ops()->allocate(nRowMax * sizeof(std::int32_t));
            st->vlSeqTDev      = _e.ops()->allocate(maxBatch * sizeof(std::int32_t));
            st->vlSeqOffDev    = _e.ops()->allocate(maxBatch * sizeof(std::int32_t));
            st->vlConvInOffDev = _e.ops()->allocate(maxBatch * sizeof(std::int32_t));
            st->vlStartPosDev  = _e.ops()->allocate(maxBatch * sizeof(std::int32_t));
            st->vlRopePosH.resize(nRowMax);
            st->vlWriteBlockIdH.resize(nRowMax);
            st->vlWriteSlotH.resize(nRowMax);
            st->vlStartPosH.resize(maxBatch);
            st->vlSeqTH.resize(maxBatch);
            st->vlSeqOffH.resize(maxBatch);
            st->vlConvInOffH.resize(maxBatch);
            st->vlSeqStartH.resize(maxBatch);
            st->prefillTokMixedH.resize(nRowMax);
            // 5.21-III hybrid attention scratch (decode rows of a mixed forward).
            const std::size_t qDimHyb =
                _e.config().headCount * _e.config().headDim();
            st->qDimHyb = qDimHyb;
            st->hybRowMapDev      = _e.ops()->allocate(maxBatch * sizeof(std::int32_t));
            st->hybSeqLensDev     = _e.ops()->allocate(maxBatch * sizeof(std::int32_t));
            st->hybBlockTablesDev = _e.ops()->allocate(maxBatch * st->blocksPerSeq * sizeof(std::int32_t));
            st->hybSeqTPrefillDev = _e.ops()->allocate(maxBatch * sizeof(std::int32_t));
            st->hybQDecode        = _e.ops()->allocate(maxBatch * qDimHyb * sizeof(float));
            st->hybAttnDecode     = _e.ops()->allocate(maxBatch * qDimHyb * sizeof(float));
            st->hybRowMapH.resize(maxBatch);
            st->hybSeqLensH.resize(maxBatch);
            st->hybSeqTPrefillH.resize(maxBatch);
            st->hybBlockTablesH.resize(maxBatch * st->blocksPerSeq);
            MM_LOG_INFO("serving",
                        "chunked prefill ENABLED (chunk={}) — prompts prefill "
                        "as T>1 forwards per slot", chunk);
        } else {
            MM_LOG_INFO("serving", "chunked prefill DISABLED "
                        "(MIMIRMIND_CHUNKED_PREFILL=0) — token-by-token prefill");
        }
    }

    _state = std::move(st);
    // Size the cuDNN SDPA prefill graphs to the full serving context so long
    // prefills stay on the fused flash path instead of the slow hand-kernel
    // fallback (the head_dim=256 prefill cliff). Tracks runtime.maxContextTokens.
    _e.ops()->setCudnnPrefillMaxSeqLen(maxContext);
    MM_LOG_INFO("serving",
                "ensureServingState: maxBatch={} maxContext={} blocksPerSeq={} "
                "numBlocks={} vocab_lm={}",
                maxBatch, maxContext, _state->blocksPerSeq, _state->numBlocks,
                _state->vocab_lm);
}

serving::SlotSampling* ServingSession::slotSampling() noexcept {
    if (_l0 != nullptr) {
        return &_l0->sampling;
    }
    return _state != nullptr ? &_state->sampling : nullptr;
}

void ServingSession::setSlotSampling(std::size_t slot,
                                     const compute::SamplingParams& sp,
                                     std::span<const std::int32_t> promptTail) {
    // No serving state yet: keep the pre-sampling greedy behaviour.
    if (auto* s = slotSampling()) {
        s->configure(slot, sp, _e.finalLogitSoftcap(), promptTail);
    }
}

void ServingSession::setSlotToolConstraint(
        std::size_t slot, std::shared_ptr<model::ToolCallConstraint> c) {
    if (auto* s = slotSampling()) {
        s->setConstraint(slot, std::move(c));
    }
}

void ServingSession::stepServing(
        std::span<const InferenceEngine::ServingSlotStep> steps,
        std::span<std::int32_t>                           outTokens,
        std::vector<runtime::TokenLogprobs>*              outLp) {
    namespace cmp = mimirmind::compute;
    if (_l0 != nullptr) {
        // L0 slab path: each slot's slab sits at its own length (its decode
        // position), so the neutral batched decode needs only the per-slot
        // input tokens over the contiguous active prefix.
        const std::size_t nSeq = steps.size();
        if (nSeq == 0) {
            return;
        }
        if (nSeq > _l0->maxBatch) {
            throw std::runtime_error("stepServing: nSeq exceeds serving maxBatch");
        }
        if (outTokens.size() != nSeq) {
            throw std::runtime_error("stepServing: outTokens size != steps size");
        }
        // 5.34.15 — idle hole rows stay out of the slab forward (no KV row
        // written, slab not advanced) unless MIMIRMIND_SLAB_HOLE_SKIP=0.
        _l0->stepHoles.assign(nSeq, 0);
        bool anyHole = false;
        for (std::size_t i = 0; i < nSeq; ++i) {
            if (steps[i].slot != i) {
                throw std::runtime_error(
                    "stepServing: steps must be ordered by slot over a "
                    "contiguous prefix (steps[i].slot == i)");
            }
            _l0->stepTokens[i] = steps[i].token;
            if (steps[i].hole && slabHoleSkipEnabled()) {
                _l0->stepHoles[i] = 1;
                anyHole           = true;
            }
        }
        _l0->stepper->step(
            std::span<const std::int32_t>{_l0->stepTokens.data(), nSeq},
            outTokens, *_l0->decodeSb, _l0->sampling, outLp,
            anyHole ? std::span<const std::uint8_t>{_l0->stepHoles}
                    : std::span<const std::uint8_t>{});
        return;
    }
    if (_state == nullptr) {
        throw std::runtime_error("stepServing: ensureServingState not called");
    }
    auto& st = *_state;
    const std::size_t nSeq = steps.size();
    if (nSeq == 0) {
        return;
    }
    if (nSeq > st.maxBatch) {
        throw std::runtime_error("stepServing: nSeq exceeds serving maxBatch");
    }
    if (outTokens.size() != nSeq) {
        throw std::runtime_error("stepServing: outTokens size != steps size");
    }

    for (std::size_t i = 0; i < nSeq; ++i) {
        const InferenceEngine::ServingSlotStep& s = steps[i];
        if (s.slot != i) {
            throw std::runtime_error(
                "stepServing: steps must be ordered by slot over a contiguous "
                "prefix (steps[i].slot == i)");
        }
        const std::size_t pos = static_cast<std::size_t>(s.pos);
        if (pos >= st.maxContext) {
            throw std::runtime_error("stepServing: position exceeds maxContext");
        }
        st.inputTok[i]     = s.token;
        // 5.21.29: holes write to the scratch block; live rows need their block.
        if (!s.hole && !st.blocks->reserve(i, pos + 1)) {
            throw std::runtime_error("stepServing: KV block pool exhausted");
        }
        st.writeBlockId[i] = s.hole ? st.blocks->scratchBlock()
                                    : st.blocks->blockOf(i, pos);
        st.writeSlot[i]    = s.hole ? 0 : static_cast<std::int32_t>(pos % st.blockSize);
        st.seqLensH[i]     = static_cast<std::int32_t>(pos + 1);
        st.startPosH[i]    = static_cast<std::int32_t>(pos);
        st.isSeqStart[i]   = s.seqStart ? 1U : 0U;
    }
    uploadDirtyBlockTables(*_e.ops(), *st.blocks, st.blockTablesDev);
    _e.ops()->uploadHostBytes(st.seqLensDev.get(),  st.seqLensH.data(),
                             nSeq * sizeof(std::int32_t));
    _e.ops()->uploadHostBytes(st.startPosDev.get(), st.startPosH.data(),
                             nSeq * sizeof(std::int32_t));

    float* const xBuf   = st.xBufB.as<float>();
    float* const normBuf= st.normB.as<float>();
    float* const logits = st.logitsB.as<float>();

    cmp::embeddingLookup(st.tokEmb->type, st.tokEmb->usmPtr, st.d_model,
                         st.vocab_emb,
                         std::span<const std::int32_t>{st.inputTok.data(), nSeq},
                         xBuf);

    arch::BatchedDecodeCtx ctx{};
    ctx.nSeq            = nSeq;
    ctx.pool            = st.pool.get();
    ctx.writeBlockId    = st.writeBlockId.data();
    ctx.writeSlot       = st.writeSlot.data();
    ctx.blockTablesDev  = static_cast<const std::int32_t*>(st.blockTablesDev.get());
    ctx.seqLensDev      = static_cast<const std::int32_t*>(st.seqLensDev.get());
    ctx.maxBlocksPerSeq = st.blocksPerSeq;
    {
        std::int32_t mx = 0;
        for (std::size_t i = 0; i < nSeq; ++i) {
            mx = std::max(mx, st.seqLensH[i]);
        }
        ctx.maxSeqLen = mx;
    }
    ctx.startPosDev     = static_cast<const std::int32_t*>(st.startPosDev.get());
    ctx.expIdxSlot      = st.expIdxBuf.as<std::int32_t>();
    ctx.kwSlot          = st.kwBuf.as<float>();
    ctx.isSeqStart      = st.isSeqStart.data();

    // 5.27.11.2: per-slot PLE n-gram token feed (qwen4_exp). No-op for other archs.
    st.qb->prepareForwardBatched(
        std::span<const std::int32_t>{st.inputTok.data(), nSeq},
        std::span<const std::uint8_t>{st.isSeqStart.data(), nSeq}, nSeq);
    for (std::size_t b = 0; b < st.blockCount; ++b) {
        st.qb->runBlockBatched(b, xBuf, ctx, *st.sb);
        st.qb->applyResidualSteer(b, xBuf, (ctx.nRow != 0 ? ctx.nRow : ctx.nSeq));
    }

    _e.ops()->profileSection("lmhead");
    // 5.27.11.2: HC archs (qwen4_exp) collapse the streams (mixer replaces
    // output_norm) into xBuf and feed lm_head directly; others rms-norm as before.
    const float* lmIn = normBuf;
    if (st.qb->capabilities().usesHyperConnections) {
        st.qb->collapseHyperStreams(nSeq, *st.sb, xBuf);
        lmIn = xBuf;
    } else {
        _e.ops()->rmsNormAsync(xBuf, nSeq, st.d_model,
                              static_cast<const float*>(st.outNorm->usmPtr),
                              _e.config().rmsNormEps, normBuf);
    }
    _e.gmm()->matmul(st.lmHead->type, st.lmHead->usmPtr, st.vocab_lm, st.d_model,
                    lmIn, nSeq, logits, st.lmScr.as<float>());
    _e.ops()->profileStepEnd();

    // 8.19.5: the GPU-argmax fast path is a plain argmax — take it only when
    // every slot in this step both is greedy AND has no active penalties
    // (penalties reorder logits even under greedy, exactly like the
    // single-session M7f path). steps[i].slot == i is enforced above.
    bool allGreedy = true;
    for (std::size_t i = 0; i < nSeq; ++i) {
        // 8.19.14 — a slot requesting logprobs needs the full host-logits row,
        // so plainArgmax() also excludes it.
        if (!st.sampling.plainArgmax(i)) { allGreedy = false; break; }
    }

    if (st.gpuArgmax && allGreedy) {
        // Opt-in (MIMIRMIND_SERVING_GPU_ARGMAX): greedy argmax on the GPU, read
        // back only nSeq token ids (4 B each) instead of nSeq * vocab_lm floats
        // plus a host-side argmax over the whole vocabulary. That full-logits
        // round-trip is a per-token bubble CUDA graphs do not remove and that
        // vLLM avoids by sampling on the GPU. argmax_rows breaks ties to
        // the lowest index -> bit-identical token to the host scan below.
        // Mirrors the generateBatch lmHeadSample() path.
        _e.ops()->argmaxRowsAsync(logits, st.argmaxDev.as<std::int32_t>(),
                                 nSeq, st.vocab_lm);
        _e.ops()->flush();
        _e.ops()->readbackToHost(st.argmaxHost.data(), st.argmaxDev.get(),
                                nSeq * sizeof(std::int32_t));
        for (std::size_t i = 0; i < nSeq; ++i) {
            outTokens[i] = st.argmaxHost[i];
        }
        return;
    }

    _e.ops()->flush();
    _e.ops()->readbackToHost(st.hostLogits.data(), logits,
                            nSeq * st.vocab_lm * sizeof(float));
    for (std::size_t i = 0; i < nSeq; ++i) {
        // 8.19.5 per-slot sampling (argmax fast path when greedy with neutral
        // penalties), 8.19.13.2 grammar mask, 8.19.14 logprobs from the raw row.
        runtime::TokenLogprobs* lp =
            (outLp != nullptr && i < outLp->size()) ? &(*outLp)[i] : nullptr;
        outTokens[i] = st.sampling.select(
            i, std::span<float>(st.hostLogits.data() + i * st.vocab_lm, st.vocab_lm), lp);
    }
}

void ServingSession::runVarlenPrefill(
        std::size_t                                    firstSlot,
        std::span<const std::span<const std::int32_t>> chunks,
        std::span<const std::size_t>                   startPositions,
        bool                                           produceToken,
        std::span<std::int32_t>                        outFirstTok,
        std::vector<runtime::TokenLogprobs>*           outLp,
        std::span<const std::uint8_t>                  holeRows) {
    namespace cmp = mimirmind::compute;
    if (_l0 != nullptr) {
        // 5.34.36: the slab substrate's ragged forward (decode rows + prefill
        // chunks of contiguous slots in one forward).
        if (_l0->raggedRows == 0) {
            throw std::runtime_error("runVarlenPrefill: slab ragged forward not enabled");
        }
        if (firstSlot + chunks.size() > _l0->maxBatch) {
            throw std::runtime_error("runVarlenPrefill: slot run out of range");
        }
        _l0->stepper->prefillRagged(firstSlot, chunks, startPositions, *_l0->prefillSb,
                                    produceToken, outFirstTok, _l0->sampling, outLp,
                                    slabHoleSkipEnabled() ? holeRows
                                                          : std::span<const std::uint8_t>{});
        return;
    }
    if (_state == nullptr) {
        throw std::runtime_error("runVarlenPrefill: ensureServingState not called");
    }
    auto& st = *_state;
    if (!st.chunkedPrefill || !st.sbMixed.has_value()) {
        throw std::runtime_error("runVarlenPrefill: mixed prefill not enabled");
    }
    const std::size_t N = chunks.size();
    if (N == 0) {
        return;
    }
    if (N != startPositions.size() || N != outFirstTok.size()) {
        throw std::runtime_error("runVarlenPrefill: span length mismatch");
    }
    if (firstSlot + N > st.maxBatch) {
        throw std::runtime_error("runVarlenPrefill: slot run out of range");
    }

    const std::size_t d_model      = st.d_model;
    const std::size_t blocksPerSeq = st.blocksPerSeq;
    const std::size_t blockSize    = st.blockSize;
    const std::size_t dConv        = _e.config().ssmConvKernel;
    const std::size_t stateRows    = (dConv > 0 ? dConv - 1 : 0);

    // Build per-slot (nSeq=N) + per-token control arrays. Slots are laid out in
    // token order [slot0 tokens | slot1 tokens | ...]; seqOff[s]/convInOff[s] are
    // the running token / conv-input-row prefix sums, so the ragged kernels read
    // each slot's contiguous run. writeBlockId uses the PHYSICAL slot firstSlot+s
    // (block table slice below is offset to the same run).
    std::size_t tokRun = 0, convRun = 0, maxSeqT = 0;
    for (std::size_t s = 0; s < N; ++s) {
        const std::size_t Ts       = chunks[s].size();
        const std::size_t sp       = startPositions[s];
        const std::size_t physSlot = firstSlot + s;
        if (Ts == 0) {
            throw std::runtime_error("runVarlenPrefill: empty chunk");
        }
        if (sp + Ts > st.maxContext) {
            throw std::runtime_error("runVarlenPrefill: startPos+T exceeds maxContext");
        }
        // 5.21.29: holes write to the scratch block; live rows need their blocks.
        const bool hole = s < holeRows.size() && holeRows[s] != 0;
        if (!hole && !st.blocks->reserve(physSlot, sp + Ts)) {
            throw std::runtime_error("runVarlenPrefill: KV block pool exhausted");
        }
        st.vlSeqTH[s]      = static_cast<std::int32_t>(Ts);
        st.vlSeqOffH[s]    = static_cast<std::int32_t>(tokRun);
        st.vlConvInOffH[s] = static_cast<std::int32_t>(convRun);
        st.vlStartPosH[s]  = static_cast<std::int32_t>(sp);
        st.vlSeqStartH[s]  = (sp == 0) ? 1u : 0u;
        for (std::size_t i = 0; i < Ts; ++i) {
            const std::size_t pos = sp + i;
            const std::size_t tk  = tokRun + i;
            st.vlRopePosH[tk]      = static_cast<std::int32_t>(pos);
            st.vlWriteBlockIdH[tk] = hole ? st.blocks->scratchBlock()
                                          : st.blocks->blockOf(physSlot, pos);
            st.vlWriteSlotH[tk]    = hole ? 0 : static_cast<std::int32_t>(pos % blockSize);
            st.prefillTokMixedH[tk]= chunks[s][i];
        }
        tokRun  += Ts;
        convRun += stateRows + Ts;
        maxSeqT  = std::max<std::size_t>(maxSeqT, Ts);
    }
    const std::size_t totalTok = tokRun;
    if (totalTok > st.nRowMax) {
        throw std::runtime_error("runVarlenPrefill: token budget exceeds nRowMax");
    }

    uploadDirtyBlockTables(*_e.ops(), *st.blocks, st.blockTablesDev);
    _e.ops()->uploadHostBytes(st.vlRopePosDev.get(),      st.vlRopePosH.data(),      totalTok * sizeof(std::int32_t));
    _e.ops()->uploadHostBytes(st.vlWriteBlockIdDev.get(), st.vlWriteBlockIdH.data(), totalTok * sizeof(std::uint32_t));
    _e.ops()->uploadHostBytes(st.vlWriteSlotDev.get(),    st.vlWriteSlotH.data(),    totalTok * sizeof(std::int32_t));
    _e.ops()->uploadHostBytes(st.vlSeqTDev.get(),      st.vlSeqTH.data(),      N * sizeof(std::int32_t));
    _e.ops()->uploadHostBytes(st.vlSeqOffDev.get(),    st.vlSeqOffH.data(),    N * sizeof(std::int32_t));
    _e.ops()->uploadHostBytes(st.vlConvInOffDev.get(), st.vlConvInOffH.data(), N * sizeof(std::int32_t));
    _e.ops()->uploadHostBytes(st.vlStartPosDev.get(),  st.vlStartPosH.data(),  N * sizeof(std::int32_t));

    const std::size_t stateElems     = _e.config().ssmStateElemsPerLayer();
    const std::size_t convStateElems = _e.config().ssmConvStateElemsPerLayer();
    BlockBuffers& sb = *st.sbMixed;
    sb.ssmStatePtr     = st.ssm->statePtr()     + firstSlot * stateElems;
    sb.ssmConvStatePtr = st.ssm->convStatePtr() + firstSlot * convStateElems;

    float* const xBuf = st.xBufMixed.as<float>();
    cmp::embeddingLookup(st.tokEmb->type, st.tokEmb->usmPtr, d_model, st.vocab_emb,
                         std::span<const std::int32_t>{st.prefillTokMixedH.data(), totalTok},
                         xBuf);

    arch::BatchedDecodeCtx ctx{};
    ctx.nSeq            = N;
    ctx.pool            = st.pool.get();
    ctx.writeBlockIdDev = static_cast<const std::uint32_t*>(st.vlWriteBlockIdDev.get());
    ctx.writeSlotDev    = static_cast<const std::int32_t*>(st.vlWriteSlotDev.get());
    ctx.blockTablesDev  = static_cast<const std::int32_t*>(st.blockTablesDev.get())
                          + firstSlot * blocksPerSeq;
    ctx.maxBlocksPerSeq = blocksPerSeq;
    ctx.startPosDev     = static_cast<const std::int32_t*>(st.vlStartPosDev.get());
    ctx.expIdxSlot      = st.mixedExpIdx.as<std::int32_t>();
    ctx.kwSlot          = st.mixedKw.as<float>();
    ctx.isSeqStart      = st.vlSeqStartH.data();
    ctx.nRow            = totalTok;
    ctx.seqTDev         = static_cast<const std::int32_t*>(st.vlSeqTDev.get());
    ctx.seqTHost        = st.vlSeqTH.data();
    ctx.seqOffDev       = static_cast<const std::int32_t*>(st.vlSeqOffDev.get());
    ctx.convInOffDev    = static_cast<const std::int32_t*>(st.vlConvInOffDev.get());
    ctx.ropePosDev      = static_cast<const std::int32_t*>(st.vlRopePosDev.get());
    ctx.maxSeqT         = maxSeqT;

    // 5.21-III HYBRID ATTENTION — if this forward mixes decode (seqT==1) and
    // prefill (seqT>1) rows, split the decode rows out to split-K paged
    // decode-V2 instead of the O(seq_len) prefill-causal path. Build the compact
    // decode maps ONCE here (same for every layer).
    // MEASURED NEUTRAL (2026-08-24 conc16/64 sweep): the mixed-step decode-rate
    // drop is intrinsic to overlapping prefill+decode in ONE forward (decode rows
    // share the MoE-GEMM-dominated forward with prefill rows), NOT the attention
    // kernel — attention is a small fraction, so routing decode rows to decode-V2
    // does not move decode_tok_s_est and the per-layer gather/scatter adds a small
    // overhead. Kept as an opt-in for attention-bound very-long-context regimes.
    // MIMIRMIND_MIXED_STEP_HYBRID=1 enables (default OFF).
    static const bool hybridAttn = [] {
        const char* e = std::getenv("MIMIRMIND_MIXED_STEP_HYBRID");
        return e != nullptr && e[0] == '1' && e[1] == '\0';   // default OFF (neutral)
    }();
    std::size_t decCount = 0, preCount = 0;
    for (std::size_t s = 0; s < N; ++s) {
        if (st.vlSeqTH[s] == 1) ++decCount; else ++preCount;
    }
    if (hybridAttn && decCount > 0 && preCount > 0) {
        const std::size_t bps = blocksPerSeq;
        std::size_t maxDecLen = 0, d = 0;
        for (std::size_t s = 0; s < N; ++s) {
            if (st.vlSeqTH[s] == 1) {
                const std::size_t physSlot = firstSlot + s;
                const std::size_t sp       = startPositions[s];
                st.hybRowMapH[d]  = st.vlSeqOffH[s];                   // query row in xBuf/qBuf
                st.hybSeqLensH[d] = static_cast<std::int32_t>(sp + 1); // KV length
                const auto slotRow = st.blocks->row(physSlot);
                std::copy(slotRow.begin(), slotRow.end(),
                          st.hybBlockTablesH.begin() + static_cast<std::ptrdiff_t>(d * bps));
                maxDecLen = std::max(maxDecLen, sp + 1);
                st.hybSeqTPrefillH[s] = 0;                             // prefill-causal skips it
                ++d;
            } else {
                st.hybSeqTPrefillH[s] = st.vlSeqTH[s];
            }
        }
        _e.ops()->uploadHostBytes(st.hybRowMapDev.get(),      st.hybRowMapH.data(),      decCount * sizeof(std::int32_t));
        _e.ops()->uploadHostBytes(st.hybSeqLensDev.get(),     st.hybSeqLensH.data(),     decCount * sizeof(std::int32_t));
        _e.ops()->uploadHostBytes(st.hybBlockTablesDev.get(), st.hybBlockTablesH.data(), decCount * bps * sizeof(std::int32_t));
        _e.ops()->uploadHostBytes(st.hybSeqTPrefillDev.get(), st.hybSeqTPrefillH.data(), N * sizeof(std::int32_t));
        ctx.hybDecodeCount          = decCount;
        ctx.hybDecodeRowMapDev      = static_cast<const std::int32_t*>(st.hybRowMapDev.get());
        ctx.hybDecodeSeqLensDev     = static_cast<const std::int32_t*>(st.hybSeqLensDev.get());
        ctx.hybDecodeBlockTablesDev = static_cast<const std::int32_t*>(st.hybBlockTablesDev.get());
        ctx.hybSeqTPrefillDev       = static_cast<const std::int32_t*>(st.hybSeqTPrefillDev.get());
        ctx.hybQDecodeScratch       = st.hybQDecode.as<float>();
        ctx.hybAttnDecodeScratch    = st.hybAttnDecode.as<float>();
        ctx.hybMaxDecodeSeqLen      = maxDecLen;
    }

    st.qb->setPrefillMoeScratch(st.mixedExpIdx.as<std::int32_t>(),
                                st.mixedKw.as<float>());
    for (std::size_t b = 0; b < st.blockCount; ++b) {
        st.qb->runBlockBatched(b, xBuf, ctx, sb);
        st.qb->applyResidualSteer(b, xBuf, (ctx.nRow != 0 ? ctx.nRow : ctx.nSeq));
    }
    st.qb->setPrefillMoeScratch(nullptr, nullptr);
    _e.ops()->profileStepEnd();

    if (produceToken) {
        // Gather each slot's last-token hidden state, rms-norm into a compact
        // N-row buffer, then a single M=N lm_head matmul + one readback.
        float* const normBuf = st.normB.as<float>();
        float* const logits  = st.logitsB.as<float>();
        for (std::size_t s = 0; s < N; ++s) {
            const std::size_t lastRow =
                static_cast<std::size_t>(st.vlSeqOffH[s]) +
                static_cast<std::size_t>(st.vlSeqTH[s]) - 1;
            _e.ops()->rmsNormAsync(xBuf + lastRow * d_model, 1, d_model,
                                  static_cast<const float*>(st.outNorm->usmPtr),
                                  _e.config().rmsNormEps, normBuf + s * d_model);
        }
        _e.gmm()->matmul(st.lmHead->type, st.lmHead->usmPtr, st.vocab_lm, d_model,
                        normBuf, N, logits, st.lmScr.as<float>());
        _e.ops()->flush();
        _e.ops()->readbackToHost(st.hostLogits.data(), logits,
                                N * st.vocab_lm * sizeof(float));
        for (std::size_t s = 0; s < N; ++s) {
            // 8.19.5: the first token honours the slot's sampling params too;
            // history starts as the prompt tail (M7f).
            runtime::TokenLogprobs* lp =
                (outLp != nullptr && s < outLp->size()) ? &(*outLp)[s] : nullptr;
            outFirstTok[s] = st.sampling.select(
                firstSlot + s,
                std::span<float>(st.hostLogits.data() + s * st.vocab_lm, st.vocab_lm), lp);
        }
    } else {
        _e.ops()->flush();
        for (std::size_t s = 0; s < N; ++s) outFirstTok[s] = -1;
    }
    sb.ssmStatePtr     = st.ssm->statePtr();
    sb.ssmConvStatePtr = st.ssm->convStatePtr();
}

std::int32_t ServingSession::prefillSlot(
        std::size_t                   slot,
        std::span<const std::int32_t> tokens,
        std::size_t                   startPos,
        bool                          produceToken,
        runtime::TokenLogprobs*       outLp) {
    namespace cmp = mimirmind::compute;
    if (_l0 != nullptr) {
        if (slot >= _l0->maxBatch) {
            throw std::runtime_error("prefillSlot: slot out of range");
        }
        // A new request (startPos 0) resets its slab; later chunks append at
        // the slab's current length (== startPos for sequential prefill).
        if (startPos == 0) {
            _l0->slab->resetSlot(slot);
        }
        // 5.34.15: a warm resume truncated the slab to startPos first; any
        // mismatch would append at the wrong position.
        if (_l0->slab->slot(slot).length() != startPos) {
            throw std::runtime_error(
                "prefillSlot: slot " + std::to_string(slot) + " start " +
                std::to_string(startPos) + " != slab length " +
                std::to_string(_l0->slab->slot(slot).length()));
        }
        return _l0->stepper->prefillSlot(slot, tokens, *_l0->prefillSb,
                                         produceToken, _l0->sampling, outLp);
    }
    if (_state == nullptr) {
        throw std::runtime_error("prefillSlot: ensureServingState not called");
    }
    auto& st = *_state;
    if (!st.chunkedPrefill || !st.sbPrefill.has_value()) {
        throw std::runtime_error("prefillSlot: chunked prefill not enabled");
    }
    const std::size_t T = tokens.size();
    if (T == 0) {
        return -1;
    }
    if (T > st.prefillChunk) {
        throw std::runtime_error("prefillSlot: chunk larger than prefillChunk");
    }
    if (slot >= st.maxBatch) {
        throw std::runtime_error("prefillSlot: slot out of range");
    }
    if (startPos + T > st.maxContext) {
        throw std::runtime_error("prefillSlot: startPos+T exceeds maxContext");
    }

    // 5.21-III Teil 4 — varlen prefill driver: prefill this chunk through the
    // RAGGED batched forward (runBlockBatched: paged KV + prefill-causal attention
    // + varlen GDN/conv) instead of the single-session runBlock. nSeq=1, seqT=[T].
    // Reuses sbPrefill (sized prefillChunk). Env-gated MIMIRMIND_PREFILL_VARLEN=1
    // for the batched-prefill-vs-single-session A/B (greedy token-match gate).
    static const bool varlenPrefill = [] {
        const char* e = std::getenv("MIMIRMIND_PREFILL_VARLEN");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    if (varlenPrefill) {
        // N=1 path through the multi-slot driver — the A/B toggle validates the
        // ragged batched forward against the single-session runBlock below.
        std::int32_t firstTok = -1;
        const std::span<const std::int32_t> chunkSpan{tokens.data(), T};
        runVarlenPrefill(slot, std::span<const std::span<const std::int32_t>>{&chunkSpan, 1},
                         std::span<const std::size_t>{&startPos, 1}, produceToken,
                         std::span<std::int32_t>{&firstTok, 1});
        return firstTok;
    }

    // 5.21.29: the single-session path below views the slot's KV as one
    // contiguous run — only true for the static pool.
    if (st.blocks->shared()) {
        throw std::runtime_error(
            "prefillSlot: MIMIRMIND_KV_POOL=shared requires MIMIRMIND_PREFILL_VARLEN=1");
    }
    const std::size_t d_model  = st.d_model;
    const std::size_t nKvHeads = _e.config().headCountKv;
    const std::size_t headDim  = _e.config().headDim();
    const std::size_t kvDim    = nKvHeads * headDim;
    const std::size_t slotCap  = st.blocksPerSeq * st.blockSize;   // tokens
    const std::size_t slotElemBase = slot * slotCap * kvDim;       // elements

    // Non-owning per-block KvCache view over this slot's contiguous paged-KV
    // region. runBlock indexes the cache by blockIdx, so the view carries
    // blockCount layers: a full-attention block points at its dense pool
    // layer's slot region; a recurrent (GatedDeltaNet) block gets a valid
    // placeholder pointer (runLinearBlock never reads/writes cache K/V).
    std::vector<std::size_t> kvDimPerLayer(st.blockCount, kvDim);
    std::vector<void*>       kBases(st.blockCount, nullptr);
    std::vector<void*>       vBases(st.blockCount, nullptr);
    for (std::size_t b = 0; b < st.blockCount; ++b) {
        const std::size_t dense = st.qb->fullAttnDenseLayer(b);
        const std::size_t layer =
            (dense == std::numeric_limits<std::size_t>::max()) ? 0 : dense;
        // Pool base is void*; the per-slot offset is in ELEMENTS, so stride by
        // the pool's element width (fp32=4, fp16=2) to land on this slot's
        // region regardless of dtype (5.14 I1).
        const std::size_t byteOff = slotElemBase * st.pool->elemBytes();
        kBases[b] = static_cast<char*>(st.pool->keyPool(layer))   + byteOff;
        vBases[b] = static_cast<char*>(st.pool->valuePool(layer)) + byteOff;
    }
    KvCache view(KvCache::ExternalView{}, /*maxSeq=*/slotCap,
                 std::move(kvDimPerLayer), std::move(kBases), std::move(vBases),
                 /*initialLength=*/startPos, st.pool->dtype());

    // Bind the prefill BlockBuffers' SSM state base to this slot's slab slice.
    // runLinearBlock indexes `ssmStatePtr + blockIdx*(ssmSlabNSeq*elems)`, so a
    // base pre-offset by slot*elems (with ssmSlabNSeq == full slab width)
    // lands on exactly this slot's per-layer state — the same memory
    // stepServing evolves during decode. Kernels bake the pointer at enqueue,
    // so restoring the base afterwards is safe without a sync.
    const std::size_t stateElems     = _e.config().ssmStateElemsPerLayer();
    const std::size_t convStateElems = _e.config().ssmConvStateElemsPerLayer();
    BlockBuffers& sb = *st.sbPrefill;
    sb.ssmStatePtr     = st.ssm->statePtr()     + slot * stateElems;
    sb.ssmConvStatePtr = st.ssm->convStatePtr() + slot * convStateElems;

    // Embed the chunk tokens into the prefill hidden buffer.
    for (std::size_t i = 0; i < T; ++i) {
        st.prefillTokH[i] = tokens[i];
    }
    float* const xBuf = st.xBufP.as<float>();
    cmp::embeddingLookup(st.tokEmb->type, st.tokEmb->usmPtr, d_model,
                         st.vocab_emb,
                         std::span<const std::int32_t>{st.prefillTokH.data(), T},
                         xBuf);
    // 5.27.11.2: per-slot PLE n-gram context for this prefill chunk (qwen4_exp);
    // startPos==0 is the request's sequence start. No-op for other archs.
    st.qb->prepareForwardSlot(slot, tokens, /*seqStart=*/startPos == 0);

    // One T>1 forward reusing the single-session block path. runBlock reads
    // cache.length() == startPos for the causal boundary / KV write offset and
    // targets this slot's SSM slab slice. runLinearBlock zeroes the recurrent
    // + conv state only when cache.length() == 0 (startPos == 0 == the
    // request's first chunk), so multi-chunk prefill carries state forward.
    // Route this prefill forward's routed-MoE through the amortised batched
    // fused-K path (one pass over the T tokens) instead of the per-token
    // runMoeFfn — the prefill TTFT lever. Cleared after the loop so
    // single-session paths keep the per-token MoE.
    st.qb->setPrefillMoeScratch(st.prefillExpIdx.as<std::int32_t>(),
                                st.prefillKw.as<float>());
    for (std::size_t b = 0; b < st.blockCount; ++b) {
        st.qb->runBlock(b, xBuf, T, view, sb, /*traceBlock0=*/false);
        st.qb->applyResidualSteer(b, xBuf, T);
    }
    st.qb->setPrefillMoeScratch(nullptr, nullptr);
    // FP4-TC-peak bench: one profiler "step" per prefill chunk (DECODE_PROFILE
    // only). moe.tc + attn + ... sections print (see MIMIRMIND_PROFILE_EVERY) so
    // the wide-M FP4-TC MoE GEMM ms is visible for the TFLOP/s / %-peak calc.
    _e.ops()->profileStepEnd();

    std::int32_t firstTok = -1;
    if (produceToken) {
        // lm-head over the final prompt row -> the first generated token,
        // identical to the token-by-token step that samples at pos ==
        // promptLen-1 (isGen). Intermediate chunks skip this.
        float* const normBuf = st.normB.as<float>();
        float* const logits  = st.logitsB.as<float>();
        // 5.27.11.2: HC archs (qwen4_exp) collapse the T-row streams (mixer
        // replaces output_norm) and take the last prompt row; others rms-norm it.
        const float* lmIn = normBuf;
        if (st.qb->capabilities().usesHyperConnections) {
            st.qb->collapseHyperStreams(T, sb, xBuf);
            lmIn = xBuf + (T - 1) * d_model;
        } else {
            _e.ops()->rmsNormAsync(xBuf + (T - 1) * d_model, 1, d_model,
                                  static_cast<const float*>(st.outNorm->usmPtr),
                                  _e.config().rmsNormEps, normBuf);
        }
        _e.gmm()->matmul(st.lmHead->type, st.lmHead->usmPtr, st.vocab_lm, d_model,
                        lmIn, 1, logits, st.lmScr.as<float>());
        _e.ops()->flush();
        _e.ops()->readbackToHost(st.hostLogits.data(), logits,
                                st.vocab_lm * sizeof(float));
        // 8.19.5: first token honours the slot's sampling params (argmax fast
        // path when greedy with neutral penalties — bit-identical to the old
        // scan). History starts as the prompt tail (M7f).
        firstTok = st.sampling.select(
            slot, std::span<float>(st.hostLogits.data(), st.vocab_lm), outLp);
    } else {
        // Intermediate chunk: no lm-head. Flush so this chunk's KV/state
        // writes are fully committed before the next (carry) chunk reads
        // them — matches the single-chunk path's implicit flush.
        _e.ops()->flush();
    }

    // Restore the prefill SSM base to the slab origin so the next prefillSlot
    // (a different slot) re-offsets from a clean base.
    sb.ssmStatePtr     = st.ssm->statePtr();
    sb.ssmConvStatePtr = st.ssm->convStatePtr();
    return firstTok;
}

bool ServingSession::slabSubstrate() const noexcept {
    return _l0 != nullptr;
}

std::size_t ServingSession::prefillChunkSize() const noexcept {
    if (_l0 != nullptr) {
        return _l0->prefillChunk;
    }
    if (_state == nullptr || !_state->chunkedPrefill) {
        return 0;
    }
    return _state->prefillChunk;
}

std::size_t ServingSession::prefillMaxRows() const noexcept {
    if (_l0 != nullptr) {
        return _l0->raggedRows;
    }
    if (_state == nullptr || !_state->chunkedPrefill) {
        return 0;
    }
    return _state->nRowMax;
}

void ServingSession::ensureVerifyCapacity(std::size_t depth) {
    if (_state == nullptr) {
        throw std::runtime_error("stepServingVerify: ensureServingState not called");
    }
    auto& st = *_state;
    if (depth == 0) {
        depth = 1;   // K >= 1 (token0 + at least one draft)
    }
    if (st.mtp.verifyDepth >= depth && st.mtp.vsb.has_value()) {
        return;      // already sized for at least this depth
    }

    const std::size_t K       = std::max(st.mtp.verifyDepth, depth);
    const std::size_t Mcap    = st.maxBatch * (K + 1);
    const std::size_t d_model = st.d_model;
    const std::size_t vocab   = st.vocab_lm;
    const std::size_t nExp    = _e.config().expertUsedCount;

    st.mtp.verifyDepth = K;
    st.mtp.verifyMcap  = Mcap;

    const auto qkv = st.qb->maxQKVDims();
    st.mtp.vsb = allocBlockBuffers(*_e.ops(), _e.config(), /*maxT=*/Mcap,
                               /*maxSeq=*/Mcap, qkv.first, qkv.second,
                               /*withFusedQkv=*/false, /*withKvFp32Scratch=*/true,
                               /*withQGate=*/true, /*withSsm=*/true,
                               /*perSeqConvInput=*/true);
    // Bind the recurrent slab to the PERSISTENT per-slot SsmState (slab
    // width = maxBatch). Verify advances it in place; the snapshots let a
    // partial accept (Increment E3) restore it without a re-forward.
    st.mtp.vsb->ssmStatePtr     = st.ssm->statePtr();
    st.mtp.vsb->ssmConvStatePtr = st.ssm->convStatePtr();
    st.mtp.vsb->ssmSlabNSeq     = st.ssm->nSeq();

    st.mtp.vExpIdx = _e.ops()->allocate(Mcap * nExp * sizeof(std::int32_t));
    st.mtp.vKw     = _e.ops()->allocate(Mcap * nExp * sizeof(float));
    st.mtp.vBlockTablesDev =
        _e.ops()->allocate(Mcap * st.blocksPerSeq * sizeof(std::int32_t));
    st.mtp.vSeqLensDev  = _e.ops()->allocate(Mcap * sizeof(std::int32_t));
    st.mtp.vStartPosDev = _e.ops()->allocate(Mcap * sizeof(std::int32_t));
    st.mtp.vXBuf    = _e.ops()->allocate(Mcap * d_model * sizeof(float));
    st.mtp.vNormB   = _e.ops()->allocate(Mcap * d_model * sizeof(float));
    st.mtp.vLogitsB = _e.ops()->allocate(Mcap * vocab   * sizeof(float));
    st.mtp.vArgmaxDev = _e.ops()->allocate(Mcap * sizeof(std::int32_t));
    st.mtp.vLmScr   = _e.ops()->allocate(std::max(d_model, vocab) * sizeof(float));

    // MV-d: one compact recurrent-state export [blockCount, Kp1, maxBatch,
    // stateElems] (the fused verify kernel writes each layer's slab, packed
    // with slot stride N ≤ maxBatch). Replaces the K+1 full-slab recurrent
    // snapshots. conv state still snapshotted per position into convSnap.
    const std::size_t stateElems = st.ssm->stateElemsPerLayer();
    const std::size_t exportElems =
        st.ssm->blockCount() * (K + 1) * st.maxBatch * stateElems;
    st.mtp.ssmExport = _e.ops()->allocate(exportElems * sizeof(float));

    const std::size_t cvImgElems = st.ssm->blockCount() * st.ssm->convStateLayerStride();
    st.mtp.convSnap.clear();
    st.mtp.convSnap.reserve(K + 1);
    for (std::size_t j = 0; j <= K; ++j) {
        st.mtp.convSnap.push_back(_e.ops()->allocate(cvImgElems * sizeof(float)));
    }

    st.mtp.vBlockTablesH.assign(Mcap * st.blocksPerSeq, 0);
    st.mtp.vSeqLensH.assign(Mcap, 0);
    st.mtp.vStartPosH.assign(Mcap, 0);
    st.mtp.vWriteBlockId.assign(Mcap, 0);
    st.mtp.vWriteSlot.assign(Mcap, 0);
    st.mtp.vIsSeqStart.assign(Mcap, 0);
    st.mtp.vGdnSeqStart.assign((K + 1) * st.maxBatch, 0);
    st.mtp.vInputTok.assign(Mcap, 0);
    st.mtp.vHostLogits.assign(Mcap * vocab, 0.0F);
    st.mtp.vArgmaxHost.assign(Mcap, 0);

    MM_LOG_INFO("serving",
                "ensureVerifyCapacity: depth={} Mcap={} exportStateBytes={} convSnaps={}",
                K, Mcap, exportElems * sizeof(float), K + 1);
}

std::size_t
ServingSession::verifyForward(
        std::span<const InferenceEngine::VerifySlot> slots,
        std::span<const std::int32_t>                tokensTimeMajor,
        std::size_t                                  depth) {
    namespace cmp = mimirmind::compute;
    if (_state == nullptr) {
        throw std::runtime_error("stepServingVerify: ensureServingState not called");
    }
    auto& st = *_state;
    if (st.blocks->shared()) {
        throw std::runtime_error("verifyForward: MTP / verify paths require MIMIRMIND_KV_POOL=static (5.21.29)");
    }
    const std::size_t N = slots.size();
    if (N == 0) {
        return 0;
    }
    if (depth == 0) {
        depth = 1;
    }
    const std::size_t K   = depth;
    const std::size_t Kp1 = K + 1;
    const std::size_t M   = N * Kp1;
    if (N > st.maxBatch) {
        throw std::runtime_error("stepServingVerify: N exceeds serving maxBatch");
    }
    if (tokensTimeMajor.size() != M) {
        throw std::runtime_error(
            "stepServingVerify: tokensTimeMajor size != N*(depth+1)");
    }
    for (std::size_t s = 0; s < N; ++s) {
        if (slots[s].slot != s) {
            throw std::runtime_error(
                "stepServingVerify: slots must be a contiguous prefix "
                "(slots[s].slot == s)");
        }
        const std::size_t endPos =
            static_cast<std::size_t>(slots[s].basePos) + K;
        if (endPos >= st.maxContext) {
            throw std::runtime_error(
                "stepServingVerify: basePos+depth exceeds maxContext");
        }
    }
    ensureVerifyCapacity(K);

    const std::size_t d_model = st.d_model;
    const std::size_t vocab   = st.vocab_lm;
    const std::size_t bps     = st.blocksPerSeq;
    const std::size_t bsz     = st.blockSize;

    // --- host metadata for the N*(K+1) full-attention virtual slots ------
    // Row r = j*N + s is slot s's j-th verify token, at absolute position
    // basePos_s + j. It writes its K/V into slot s's paged blocks and, via
    // seqLens = pos+1, attends causally over [0, pos] — i.e. slot s's
    // committed prefix plus this round's earlier drafts, never the later ones.
    for (std::size_t j = 0; j < Kp1; ++j) {
        for (std::size_t s = 0; s < N; ++s) {
            const std::size_t r   = j * N + s;
            const std::size_t pos =
                static_cast<std::size_t>(slots[s].basePos) + j;
            st.mtp.vInputTok[r]     = tokensTimeMajor[r];
            st.mtp.vWriteBlockId[r] = static_cast<std::uint32_t>(s * bps + pos / bsz);
            st.mtp.vWriteSlot[r]    = static_cast<std::int32_t>(pos % bsz);
            st.mtp.vSeqLensH[r]     = static_cast<std::int32_t>(pos + 1);
            st.mtp.vStartPosH[r]    = static_cast<std::int32_t>(pos);
            st.mtp.vIsSeqStart[r]   = (pos == 0) ? 1U : 0U;
            for (std::size_t i = 0; i < bps; ++i) {
                st.mtp.vBlockTablesH[r * bps + i] =
                    static_cast<std::int32_t>(s * bps + i);
            }
        }
    }
    // per-step GatedDeltaNet sequence-start flags (nSeq = N per step): a
    // slot only starts fresh if its verify token j sits at absolute pos 0.
    for (std::size_t j = 0; j < Kp1; ++j) {
        for (std::size_t s = 0; s < N; ++s) {
            st.mtp.vGdnSeqStart[j * st.maxBatch + s] =
                (static_cast<std::size_t>(slots[s].basePos) + j == 0) ? 1U : 0U;
        }
    }

    _e.ops()->uploadHostBytes(st.mtp.vBlockTablesDev.get(), st.mtp.vBlockTablesH.data(),
                             M * bps * sizeof(std::int32_t));
    _e.ops()->uploadHostBytes(st.mtp.vSeqLensDev.get(),  st.mtp.vSeqLensH.data(),
                             M * sizeof(std::int32_t));
    _e.ops()->uploadHostBytes(st.mtp.vStartPosDev.get(), st.mtp.vStartPosH.data(),
                             M * sizeof(std::int32_t));

    float* const xBuf = st.mtp.vXBuf.as<float>();
    cmp::embeddingLookup(st.tokEmb->type, st.tokEmb->usmPtr, d_model,
                         st.vocab_emb,
                         std::span<const std::int32_t>{st.mtp.vInputTok.data(), M},
                         xBuf);

    // --- full-attention context (all M virtual slots at once) ------------
    arch::BatchedDecodeCtx ctxFull{};
    ctxFull.nSeq            = M;
    ctxFull.pool            = st.pool.get();
    ctxFull.writeBlockId    = st.mtp.vWriteBlockId.data();
    ctxFull.writeSlot       = st.mtp.vWriteSlot.data();
    ctxFull.blockTablesDev  = static_cast<const std::int32_t*>(st.mtp.vBlockTablesDev.get());
    ctxFull.seqLensDev      = static_cast<const std::int32_t*>(st.mtp.vSeqLensDev.get());
    ctxFull.maxBlocksPerSeq = bps;
    ctxFull.startPosDev     = static_cast<const std::int32_t*>(st.mtp.vStartPosDev.get());
    ctxFull.expIdxSlot      = st.mtp.vExpIdx.as<std::int32_t>();
    ctxFull.kwSlot          = st.mtp.vKw.as<float>();
    ctxFull.isSeqStart      = st.mtp.vIsSeqStart.data();

    // MV-d: per-position convSnap slab-image bases (Kp1); the recurrent state
    // is exported by the fused verify kernel into the single st.mtp.ssmExport.
    std::vector<float*> convSnapBases(Kp1);
    for (std::size_t j = 0; j < Kp1; ++j) {
        convSnapBases[j] = st.mtp.convSnap[j].as<float>();
    }

    for (std::size_t b = 0; b < st.blockCount; ++b) {
        if (_e.config().isRecurrentLayer(b)) {
            // MV-c/d: GatedDeltaNet verify — ONE batched layer over M=N*(K+1)
            // rows (proj/out-proj/MoE read each weight once vs K+1x), conv per
            // position, and ONE fused verify kernel for the recurrence that
            // exports every position's state into st.mtp.ssmExport.
            st.qb->runLinearBlockVerify(
                b, xBuf, N, Kp1, st.mtp.vExpIdx.as<std::int32_t>(),
                st.mtp.vKw.as<float>(), st.mtp.vGdnSeqStart.data(), st.maxBatch,
                st.mtp.ssmExport.as<float>(), convSnapBases.data(), *st.mtp.vsb);
        } else {
            st.qb->runBlockBatched(b, xBuf, ctxFull, *st.mtp.vsb);
            st.qb->applyResidualSteer(b, xBuf, (ctxFull.nRow != 0 ? ctxFull.nRow : ctxFull.nSeq));
        }
        // DFlash serving tap: stash the residual after each tapped block into
        // this tap's sink (all M time-major rows at once). CLR-safe device copy.
        if (st.mtp.dfTapActive) {
            const int k = st.mtp.dfTapSlot[b];
            if (k >= 0) {
                _e.ops()->appendMemoryCopy(
                    st.mtp.dfTapSink[static_cast<std::size_t>(k)].get(), xBuf,
                    M * d_model * sizeof(float));
            }
        }
    }

    // --- per-position logits over all M rows -----------------------------
    float* const normBuf = st.mtp.vNormB.as<float>();
    float* const logits  = st.mtp.vLogitsB.as<float>();
    _e.ops()->rmsNormAsync(xBuf, M, d_model,
                          static_cast<const float*>(st.outNorm->usmPtr),
                          _e.config().rmsNormEps, normBuf);
    _e.gmm()->matmul(st.lmHead->type, st.lmHead->usmPtr, vocab, d_model,
                    normBuf, M, logits, st.mtp.vLmScr.as<float>());
    // MTP-verify breakdown: one profiler "step" per verify round (DECODE_PROFILE
    // only). Accumulated verify.proj/conv/gdn/tail + moe.gemm/attn/lmhead sections
    // print every 32 rounds -> shows whether the batched-verify cost is the GDN
    // recurrence (verify.gdn) or the MoE expert-union (moe.gemm at M=N*(K+1)).
    _e.ops()->profileStepEnd();
    return M;
}

std::vector<std::vector<float>>
ServingSession::stepServingVerify(
        std::span<const InferenceEngine::VerifySlot> slots,
        std::span<const std::int32_t>                tokensTimeMajor,
        std::size_t                                  depth) {
    const std::size_t M = verifyForward(slots, tokensTimeMajor, depth);
    if (M == 0) {
        return {};
    }
    auto& st = *_state;
    const std::size_t vocab  = st.vocab_lm;
    float* const      logits = st.mtp.vLogitsB.as<float>();
    _e.ops()->flush();
    _e.ops()->readbackToHost(st.mtp.vHostLogits.data(), logits,
                            M * vocab * sizeof(float));

    std::vector<std::vector<float>> out;
    out.reserve(M);
    for (std::size_t r = 0; r < M; ++r) {
        const float* row = st.mtp.vHostLogits.data() + r * vocab;
        out.emplace_back(row, row + vocab);
    }
    return out;
}

std::vector<std::int32_t>
ServingSession::stepServingVerifyIds(
        std::span<const InferenceEngine::VerifySlot> slots,
        std::span<const std::int32_t>                tokensTimeMajor,
        std::size_t                                  depth) {
    const std::size_t M = verifyForward(slots, tokensTimeMajor, depth);
    if (M == 0) {
        return {};
    }
    auto& st = *_state;
    const std::size_t vocab  = st.vocab_lm;
    float* const      logits = st.mtp.vLogitsB.as<float>();
    // Device argmax over each of the M rows, then read back only the M ids
    // instead of the full M*vocab logits (tens of MB → a few bytes).
    _e.ops()->argmaxRowsAsync(logits, st.mtp.vArgmaxDev.as<std::int32_t>(),
                             static_cast<int>(M), static_cast<int>(vocab));
    _e.ops()->flush();
    _e.ops()->readbackToHost(st.mtp.vArgmaxHost.data(), st.mtp.vArgmaxDev.get(),
                            M * sizeof(std::int32_t));
    return {st.mtp.vArgmaxHost.begin(),
            st.mtp.vArgmaxHost.begin() + static_cast<std::ptrdiff_t>(M)};
}

void ServingSession::ensureMtpServingState() {
    if (_state == nullptr) {
        throw std::runtime_error("mtp serving: ensureServingState not called");
    }
    auto& st = *_state;
    if (st.mtp.mtpReady) {
        return;
    }
    if (!_e.mtpAvailable()) {
        throw std::runtime_error("mtp serving: model has no nextn (MTP) head");
    }
    const std::size_t d        = st.d_model;
    const std::size_t vocab    = st.vocab_lm;
    const std::size_t nKvHeads = _e.config().headCountKv;
    const std::size_t headDim  = _e.config().headDim();

    st.mtp.mtpKv.clear();
    st.mtp.mtpKv.reserve(st.maxBatch);
    for (std::size_t s = 0; s < st.maxBatch; ++s) {
        st.mtp.mtpKv.push_back(std::make_unique<KvCache>(
            *_e.ops(), /*nLayers=*/1, st.maxContext, nKvHeads, headDim, _e.kvDtype()));
    }
    st.mtp.mtpEmb         = _e.ops()->allocate(d * sizeof(float));
    st.mtp.mtpCat         = _e.ops()->allocate(2 * d * sizeof(float));
    st.mtp.mtpEh          = _e.ops()->allocate(d * sizeof(float));
    st.mtp.mtpDraftLogits = _e.ops()->allocate(vocab * sizeof(float));
    st.mtp.mtpLmScr       = _e.ops()->allocate(std::max(d, vocab) * sizeof(float));
    st.mtp.mtpHid         = _e.ops()->allocate(st.maxBatch * d * sizeof(float));
    st.mtp.mtpHostLogits.assign(vocab, 0.0F);

    // Increment E5b — batched nextn draft scratch (nSeq rows at a time).
    const std::size_t B = st.maxBatch;
    st.mtp.nextnLen.assign(B, 0);
    st.mtp.mtpEmbB         = _e.ops()->allocate(B * d * sizeof(float));
    st.mtp.mtpCatB         = _e.ops()->allocate(B * 2 * d * sizeof(float));
    st.mtp.mtpEhB          = _e.ops()->allocate(B * d * sizeof(float));
    st.mtp.mtpTmpE         = _e.ops()->allocate(B * d * sizeof(float));
    st.mtp.mtpTmpH         = _e.ops()->allocate(B * d * sizeof(float));
    st.mtp.mtpSeedHid      = _e.ops()->allocate(B * d * sizeof(float));
    st.mtp.mtpDraftLogitsB = _e.ops()->allocate(B * vocab * sizeof(float));
    st.mtp.mtpLmScrB       = _e.ops()->allocate(std::max(d, vocab) * sizeof(float));
    st.mtp.mtpSeqLensDev   = _e.ops()->allocate(B * sizeof(std::int32_t));
    st.mtp.mtpStartPosDev  = _e.ops()->allocate(B * sizeof(std::int32_t));
    st.mtp.mtpSeqLensH.assign(B, 0);
    st.mtp.mtpStartPosH.assign(B, 0);
    st.mtp.mtpWriteBlockId.assign(B, 0);
    st.mtp.mtpWriteSlot.assign(B, 0);
    st.mtp.mtpPrevTok.assign(B, 0);
    st.mtp.mtpHostLogitsB.assign(B * vocab, 0.0F);

    st.mtp.mtpReady = true;

    MM_LOG_INFO("serving",
                "ensureMtpServingState: {} per-slot nextn KV caches (maxContext={})",
                st.maxBatch, st.maxContext);
}

void ServingSession::draftKInto(KvCache& kv, const float* hidden0,
                                std::int32_t prevTok, std::size_t K,
                                std::vector<std::int32_t>& out) {
    auto& st = *_state;
    float* const emb  = st.mtp.mtpEmb.as<float>();
    float* const cat  = st.mtp.mtpCat.as<float>();
    float* const eh   = st.mtp.mtpEh.as<float>();
    float* const dlog = st.mtp.mtpDraftLogits.as<float>();
    float* const lmSc = st.mtp.mtpLmScr.as<float>();
    const std::size_t vocab = st.vocab_lm;

    const float*  hcur = hidden0;
    std::int32_t  prev = prevTok;
    for (std::size_t k = 0; k < K; ++k) {
        // one nextn draft step: writes logits into dlog, next hidden into eh.
        st.qb->runMtpDraftStep(hcur, prev, kv, *st.sb, emb, cat, eh, dlog, lmSc);
        kv.commit(1);
        _e.ops()->flush();
        _e.ops()->readbackToHost(st.mtp.mtpHostLogits.data(), dlog, vocab * sizeof(float));
        std::size_t best = 0;
        float       bv   = st.mtp.mtpHostLogits[0];
        for (std::size_t v = 1; v < vocab; ++v) {
            if (st.mtp.mtpHostLogits[v] > bv) { bv = st.mtp.mtpHostLogits[v]; best = v; }
        }
        out.push_back(static_cast<std::int32_t>(best));
        hcur = eh;                                   // block-<mtp> out = next hidden
        prev = static_cast<std::int32_t>(best);
    }
}

void ServingSession::mtpSeedBatched(std::size_t nSeq, const float* promptHiddens,
                                    std::span<const std::int32_t> prompt) {
    auto& st = *_state;
    if (st.blocks->shared()) {
        throw std::runtime_error("mtpSeedBatched: MTP / verify paths require MIMIRMIND_KV_POOL=static (5.21.29)");
    }
    const std::size_t d   = st.d_model;
    const std::size_t bps = st.blocksPerSeq;
    const std::size_t bsz = st.blockSize;
    const std::size_t P   = prompt.size();
    float* const seedHid = st.mtp.mtpSeedHid.as<float>();
    for (std::size_t s = 0; s < nSeq; ++s) st.mtp.nextnLen[s] = 0;
    for (std::size_t g = 0; g + 1 < P; ++g) {
        for (std::size_t s = 0; s < nSeq; ++s) {
            _e.ops()->appendMemoryCopy(seedHid + s * d, promptHiddens + g * d,
                                      d * sizeof(float));
            st.mtp.mtpPrevTok[s]      = prompt[g + 1];
            st.mtp.mtpWriteBlockId[s] = static_cast<std::uint32_t>(s * bps + g / bsz);
            st.mtp.mtpWriteSlot[s]    = static_cast<std::int32_t>(g % bsz);
            st.mtp.mtpSeqLensH[s]     = static_cast<std::int32_t>(g + 1);
            st.mtp.mtpStartPosH[s]    = static_cast<std::int32_t>(g);
        }
        _e.ops()->uploadHostBytes(st.mtp.mtpSeqLensDev.get(),  st.mtp.mtpSeqLensH.data(),
                                 nSeq * sizeof(std::int32_t));
        _e.ops()->uploadHostBytes(st.mtp.mtpStartPosDev.get(), st.mtp.mtpStartPosH.data(),
                                 nSeq * sizeof(std::int32_t));
        arch::BatchedDecodeCtx ctx{};
        ctx.nSeq            = nSeq;
        ctx.pool            = st.pool.get();
        ctx.writeBlockId    = st.mtp.mtpWriteBlockId.data();
        ctx.writeSlot       = st.mtp.mtpWriteSlot.data();
        ctx.blockTablesDev  = static_cast<const std::int32_t*>(st.blockTablesDev.get());
        ctx.seqLensDev      = static_cast<const std::int32_t*>(st.mtp.mtpSeqLensDev.get());
        ctx.maxBlocksPerSeq = bps;
        ctx.startPosDev     = static_cast<const std::int32_t*>(st.mtp.mtpStartPosDev.get());
        ctx.expIdxSlot      = st.expIdxBuf.as<std::int32_t>();
        ctx.kwSlot          = st.kwBuf.as<float>();
        st.qb->runMtpDraftStepBatched(
            seedHid, st.mtp.mtpPrevTok.data(), nSeq, ctx, st.mtp.mtpPoolLayer, *st.sb,
            st.mtp.mtpEmbB.as<float>(), st.mtp.mtpCatB.as<float>(), st.mtp.mtpEhB.as<float>(),
            st.mtp.mtpTmpE.as<float>(), st.mtp.mtpTmpH.as<float>(),
            st.mtp.mtpDraftLogitsB.as<float>(), st.mtp.mtpLmScrB.as<float>(),
            /*skipHead=*/true);
        for (std::size_t s = 0; s < nSeq; ++s) ++st.mtp.nextnLen[s];
    }
}

void ServingSession::draftBatchRound(
        std::size_t nSeq, std::size_t K,
        const std::vector<std::int32_t>&        token0,
        std::vector<std::vector<std::int32_t>>& drafts) {
    auto& st = *_state;
    if (st.blocks->shared()) {
        throw std::runtime_error("draftBatchRound: MTP / verify paths require MIMIRMIND_KV_POOL=static (5.21.29)");
    }
    const std::size_t d     = st.d_model;
    const std::size_t vocab = st.vocab_lm;
    const std::size_t bps   = st.blocksPerSeq;
    const std::size_t bsz   = st.blockSize;
    float* const hidB = st.mtp.mtpHid.as<float>();
    float* const ehB  = st.mtp.mtpEhB.as<float>();
    for (std::size_t s = 0; s < nSeq; ++s) {
        drafts[s].clear();
        st.mtp.mtpPrevTok[s] = token0[s];
    }
    const float* hcur = hidB;
    for (std::size_t k = 0; k < K; ++k) {
        for (std::size_t s = 0; s < nSeq; ++s) {
            const std::size_t pos = st.mtp.nextnLen[s];
            st.mtp.mtpWriteBlockId[s] = static_cast<std::uint32_t>(s * bps + pos / bsz);
            st.mtp.mtpWriteSlot[s]    = static_cast<std::int32_t>(pos % bsz);
            st.mtp.mtpSeqLensH[s]     = static_cast<std::int32_t>(pos + 1);
            st.mtp.mtpStartPosH[s]    = static_cast<std::int32_t>(pos);
        }
        _e.ops()->uploadHostBytes(st.mtp.mtpSeqLensDev.get(),  st.mtp.mtpSeqLensH.data(),
                                 nSeq * sizeof(std::int32_t));
        _e.ops()->uploadHostBytes(st.mtp.mtpStartPosDev.get(), st.mtp.mtpStartPosH.data(),
                                 nSeq * sizeof(std::int32_t));
        arch::BatchedDecodeCtx ctx{};
        ctx.nSeq            = nSeq;
        ctx.pool            = st.pool.get();
        ctx.writeBlockId    = st.mtp.mtpWriteBlockId.data();
        ctx.writeSlot       = st.mtp.mtpWriteSlot.data();
        ctx.blockTablesDev  = static_cast<const std::int32_t*>(st.blockTablesDev.get());
        ctx.seqLensDev      = static_cast<const std::int32_t*>(st.mtp.mtpSeqLensDev.get());
        ctx.maxBlocksPerSeq = bps;
        ctx.startPosDev     = static_cast<const std::int32_t*>(st.mtp.mtpStartPosDev.get());
        ctx.expIdxSlot      = st.expIdxBuf.as<std::int32_t>();
        ctx.kwSlot          = st.kwBuf.as<float>();
        st.qb->runMtpDraftStepBatched(
            hcur, st.mtp.mtpPrevTok.data(), nSeq, ctx, st.mtp.mtpPoolLayer, *st.sb,
            st.mtp.mtpEmbB.as<float>(), st.mtp.mtpCatB.as<float>(), ehB,
            st.mtp.mtpTmpE.as<float>(), st.mtp.mtpTmpH.as<float>(),
            st.mtp.mtpDraftLogitsB.as<float>(), st.mtp.mtpLmScrB.as<float>(),
            /*skipHead=*/false);
        // Device argmax over vocab -> read back only nSeq token ids (was the
        // full nSeq*vocab logits, ~19 MB/step). Lowest-index tie-break matches
        // the previous host scan, so the drafted ids are identical.
        _e.ops()->argmaxRowsAsync(st.mtp.mtpDraftLogitsB.as<float>(),
                                 st.mtp.vArgmaxDev.as<std::int32_t>(), nSeq, vocab);
        _e.ops()->flush();
        _e.ops()->readbackToHost(st.mtp.vArgmaxHost.data(), st.mtp.vArgmaxDev.get(),
                                nSeq * sizeof(std::int32_t));
        for (std::size_t s = 0; s < nSeq; ++s) {
            const std::int32_t best = st.mtp.vArgmaxHost[s];
            drafts[s].push_back(best);
            st.mtp.mtpPrevTok[s] = best;
            ++st.mtp.nextnLen[s];
        }
        hcur = ehB;
    }
}

InferenceEngine::MtpDraftParityResult
ServingSession::mtpDraftParity(std::span<const std::int32_t> prompt,
                               std::size_t nSeq, std::size_t depth) {
    InferenceEngine::MtpDraftParityResult res{};
    if (_e.backend() == nullptr) {
        throw std::runtime_error("mtpDraftParity: no model loaded");
    }
    auto* qb = dynamic_cast<arch::Qwen3_5MoeBackend*>(_e.backend());
    if (qb == nullptr || !_e.mtpAvailable()) {
        throw std::runtime_error(
            "mtpDraftParity: requires CUDA qwen35moe with a nextn head");
    }
    if (prompt.empty()) {
        throw std::runtime_error("mtpDraftParity: empty prompt");
    }
    if (nSeq == 0)  nSeq = 1;
    if (depth == 0) depth = 1;
    const std::size_t P = prompt.size();
    const std::size_t d = _e.config().embeddingLength;

    ensureServingState(nSeq, P + depth + 8);
    ensureMtpServingState();
    auto& st = *_state;

    // --- trunk prefill: single-session forwardVerify(prompt) -------------
    // Leaves the P trunk hiddens in _xBufH (untouched by draft steps, which
    // write only into MTP scratch); last row = the draft seed hidden.
    _e.resetCache();
    const std::vector<std::int32_t> pvec(prompt.begin(), prompt.end());
    const auto pf = _e.forwardVerify(pvec);
    float* const xBuf = _e.hostXBuffer().as<float>();
    const float* const hidS = xBuf + (P - 1) * d;
    std::size_t t0 = 0;
    {
        const auto& last = pf.back();
        float bv = last[0];
        for (std::size_t v = 1; v < last.size(); ++v) {
            if (last[v] > bv) { bv = last[v]; t0 = v; }
        }
    }
    const std::int32_t token0 = static_cast<std::int32_t>(t0);

    // Seed a nextn KV cache by replaying the prompt (P-1 steps), exactly
    // like MtpDecoder's prefill (runMtpDraftStep over prompt[1..P-1]).
    auto seed = [&](KvCache& kv) {
        kv.reset();
        float* const emb  = st.mtp.mtpEmb.as<float>();
        float* const cat  = st.mtp.mtpCat.as<float>();
        float* const eh   = st.mtp.mtpEh.as<float>();
        float* const dlog = st.mtp.mtpDraftLogits.as<float>();
        float* const lmSc = st.mtp.mtpLmScr.as<float>();
        for (std::size_t p = 0; p + 1 < P; ++p) {
            st.qb->runMtpDraftStep(xBuf + p * d, prompt[p + 1], kv, *st.sb,
                                   emb, cat, eh, dlog, lmSc);
            kv.commit(1);
        }
    };

    // --- reference: independent single-sequence nextn KV cache -----------
    KvCache refKv(*_e.ops(), /*nLayers=*/1, st.maxContext,
                  _e.config().headCountKv, _e.config().headDim(), _e.kvDtype());
    seed(refKv);
    draftKInto(refKv, hidS, token0, depth, res.refDrafts);

    // --- serving path: one per-slot MTP-KV per sequence ------------------
    res.slotDrafts.assign(nSeq, {});
    res.allSlotsAgree    = true;
    res.matchesReference = true;
    for (std::size_t s = 0; s < nSeq; ++s) {
        seed(*st.mtp.mtpKv[s]);
        draftKInto(*st.mtp.mtpKv[s], hidS, token0, depth, res.slotDrafts[s]);
        if (res.slotDrafts[s] != res.slotDrafts[0]) res.allSlotsAgree = false;
        if (res.slotDrafts[s] != res.refDrafts)     res.matchesReference = false;
    }
    return res;
}

void ServingSession::restoreSlotSsm(std::size_t slot, std::size_t a,
                                    std::size_t N) {
    auto& st = *_state;
    float* const       stDst = st.ssm->statePtr();
    float* const       cvDst = st.ssm->convStatePtr();
    const float* const exp   = st.mtp.ssmExport.as<float>();
    const float* const cvSrc = st.mtp.convSnap[a].as<float>();
    const std::size_t stStride = st.ssm->stateLayerStride();       // live slab
    const std::size_t cvStride = st.ssm->convStateLayerStride();
    const std::size_t stElems  = st.ssm->stateElemsPerLayer();
    const std::size_t cvElems  = st.ssm->convStateElemsPerLayer();
    const std::size_t Kp1        = st.mtp.verifyDepth + 1;
    const std::size_t expLStride = Kp1 * st.maxBatch * stElems;    // export slab
    for (std::size_t L = 0; L < st.blockCount; ++L) {
        if (!_e.config().isRecurrentLayer(L)) {
            continue;   // full-attention layers keep no recurrent state
        }
        _e.ops()->appendMemoryCopy(stDst + L * stStride + slot * stElems,
                                  exp + L * expLStride + (a * N + slot) * stElems,
                                  stElems * sizeof(float));
        _e.ops()->appendMemoryCopy(cvDst + L * cvStride + slot * cvElems,
                                  cvSrc + L * cvStride + slot * cvElems,
                                  cvElems * sizeof(float));
    }
}

void ServingSession::captureSlotSsmCkpt(std::size_t slot, std::size_t pos) {
    if (_state == nullptr || _state->ssm == nullptr) {
        return;   // L0 slab path or no serving state — warm-slot is CUDA-only
    }
    _state->ckptRing.capture(slot, pos, _state->maxBatch, _state->blockCount,
                             *_state->ssm, *_e.ops(), _e.config());
}

std::size_t ServingSession::slotCkptBestPos(std::size_t slot,
                                            std::size_t lcp) const {
    // 5.34.15 — pure attention on the slab: KV rows [0, lcp) are the whole
    // sequence state, so the LCP itself is the resume point.
    if (slabPrefixResume()) {
        return (slot < _l0->slab->capacity() &&
                lcp <= _l0->slab->slot(slot).length()) ? lcp : 0;
    }
    if (_state == nullptr) {
        return 0;
    }
    return _state->ckptRing.bestPos(slot, lcp);
}

bool ServingSession::slabPrefixResume() const noexcept {
    // Needs the hole skip: without it idle slots are stepped (and reset by the
    // fold's dummy rows), which overwrites a resident slot's prefix rows.
    return _l0 != nullptr && _l0->slab != nullptr && _e.backend() != nullptr &&
           _e.backend()->capabilities().supportsSlabPrefixResume &&
           slabHoleSkipEnabled();
}

bool ServingSession::resumeSlotKv(std::size_t slot, std::size_t pos) {
    if (_l0 == nullptr || _l0->slab == nullptr) {
        return true;   // paged pool: prefill takes the start position explicitly
    }
    if (slot >= _l0->slab->capacity()) {
        return false;
    }
    KvCache& cache = _l0->slab->slot(slot);
    if (pos > cache.length()) {
        return false;
    }
    cache.truncate(pos);
    return true;
}

void ServingSession::restoreSlotSsmCkptAtPos(std::size_t slot, std::size_t pos) {
    if (_state == nullptr || _state->ssm == nullptr) {
        return;
    }
    _state->ckptRing.restore(slot, pos, _state->blockCount,
                             *_state->ssm, *_e.ops(), _e.config());
}

void ServingSession::pruneSlotSsmCkpts(std::size_t slot, std::size_t keepMaxPos) {
    if (_state == nullptr) {
        return;
    }
    _state->ckptRing.prune(slot, keepMaxPos);
}

void ServingSession::clearSlotSsmCkpts(std::size_t slot) {
    if (_state == nullptr) {
        return;
    }
    _state->ckptRing.clear(slot);
}

// --- 5.34.35 KV-token budget support (L0 slab path) ------------------------

std::size_t ServingSession::servingKvBytesPerToken() const noexcept {
    return (_l0 != nullptr && _l0->slab != nullptr) ? _l0->slab->bytesPerToken()
                                                    : 0;
}

KvDtype ServingSession::servingKvDtype() const noexcept {
    return (_l0 != nullptr && _l0->slab != nullptr) ? _l0->slab->dtype()
                                                    : servingKvDtypeFor(_e);
}

bool ServingSession::sharedKvPool() const noexcept {
    return _state != nullptr && _state->blocks != nullptr && _state->blocks->shared();
}

bool ServingSession::swapIdleSlots(std::size_t a, std::size_t b) {
    // A warm-resident slot is its KV rows + its checkpoint ring: a warm hit
    // restores the SSM from the ring, never from the live sub-slab, so the
    // recurrent state does not move with it.
    if (_state == nullptr || _state->blocks == nullptr ||
        !_state->blocks->swapRows(a, b)) {
        return false;
    }
    _state->ckptRing.swapSlots(a, b);
    return true;
}

bool ServingSession::moveLiveSlot(std::size_t dst, std::size_t src) {
    // A live request is its KV rows (block table), its live SSM+conv rows,
    // its checkpoint ring and its sampling state. The rows and the ring change
    // owner; only the recurrent rows are copied (src -> dst, stream-ordered
    // after every queued step that wrote them). dst is idle: its live
    // recurrent rows carry nothing (a warm hit restores from the ring).
    if (_state == nullptr || _state->blocks == nullptr || dst == src ||
        !_state->mtp.nextnLen.empty() || dst >= _state->maxBatch ||
        src >= _state->maxBatch || !_state->blocks->swapRows(dst, src)) {
        return false;
    }
    _state->ckptRing.swapSlots(dst, src);
    _state->sampling.swapSlots(dst, src);
    if (_state->ssm != nullptr) {
        SsmState&           ssm      = *_state->ssm;
        compute::ComputeOps& ops     = *_e.ops();
        const std::size_t   stStride = ssm.stateLayerStride();
        const std::size_t   cvStride = ssm.convStateLayerStride();
        const std::size_t   stElems  = ssm.stateElemsPerLayer();
        const std::size_t   cvElems  = ssm.convStateElemsPerLayer();
        float* const        st       = ssm.statePtr();
        float* const        cv       = ssm.convStatePtr();
        for (std::size_t L = 0; L < _state->blockCount; ++L) {
            if (!_e.config().isRecurrentLayer(L)) {
                continue;
            }
            ops.appendMemoryCopy(st + L * stStride + dst * stElems,
                                 st + L * stStride + src * stElems,
                                 stElems * sizeof(float));
            ops.appendMemoryCopy(cv + L * cvStride + dst * cvElems,
                                 cv + L * cvStride + src * cvElems,
                                 cvElems * sizeof(float));
        }
    }
    return true;
}

bool ServingSession::reserveSlotKv(std::size_t slot, std::size_t nTok) {
    if (_state == nullptr || _state->blocks == nullptr) {
        return true;   // slab substrate / no paged pool: nothing to reserve
    }
    return _state->blocks->reserve(slot, nTok);
}

void ServingSession::trimSlotKv(std::size_t slot, std::size_t keepTok) {
    // Host bookkeeping only: the freed blocks are handed out again by a later
    // reserve, whose forward is stream-ordered after every queued use of them.
    if (_state != nullptr && _state->blocks != nullptr) {
        _state->blocks->trim(slot, keepTok);
    }
}

InferenceEngine::ServingKvBlocks ServingSession::kvBlocks() const noexcept {
    InferenceEngine::ServingKvBlocks b;
    if (_state != nullptr && _state->blocks != nullptr) {
        b.freeBlocks   = _state->blocks->freeBlocks();
        b.usableBlocks = _state->blocks->usableBlocks();
        b.blockSize    = _state->blocks->blockSize();
    }
    return b;
}

bool ServingSession::releaseServingSlotKv(std::size_t slot) {
    if (_l0 == nullptr || _l0->slab == nullptr ||
        slot >= _l0->slab->capacity()) {
        return false;
    }
    // Idle slots still take part in the batched decode as 1-token dummies, so
    // a queued step may reference the old buffers: drain the stream first.
    _e.ops()->flush();
    _l0->slab->releaseSlot(slot);
    return true;
}

// --- 5.28.1.2.b cross-slot GDN prefix sharing (copy-based) ----------------
//
// snapshot / restore mirror captureSlotSsmCkpt / restoreSlotSsmCkptAtPos but
// (a) copy IN/OUT of a GLOBAL keyed store (not the per-slot ring), so a prefix
// produced by slot A can be restored into slot B, and (b) also carry the prefix
// KV rows [0,pos) — the SSM alone is useless in serving because the attention KV
// cannot be rebuilt over [0,pos) without re-advancing (and clobbering) the
// recurrence. Copies are queued on the compute stream (NOT synced here): the
// producer queues them before the next prefill chunk advances the live SSM slab,
// and every consumer restore is queued after on the same stream, so a single
// worker thread + one stream keeps them correctly ordered without a stall.

std::uint64_t ServingSession::snapshotSlotToPrefixImage(
        std::size_t slot, std::size_t pos, const std::int32_t* tokens,
        std::string_view scope) {
    if (_state == nullptr || _state->ssm == nullptr || _state->pool == nullptr ||
        !_state->xstore.xslot || _state->xstore.prefixIndex == nullptr || tokens == nullptr ||
        pos == 0) {
        MM_LOG_DEBUG("serving", "cross-slot store: snapshot skipped slot={} pos={}", slot, pos);
        return GdnPrefixIndex::kNone;
    }
    auto& st = *_state;
    const std::size_t blk = st.xstore.prefixIndex->blockSize();
    if ((pos % blk) != 0 || pos > st.maxContext) {
        return GdnPrefixIndex::kNone;   // must be a checkpoint boundary
    }
    // --- SSM + conv copy-OUT into a dense recurrent-only image (mirror capture)
    const std::size_t stStride = st.ssm->stateLayerStride();
    const std::size_t cvStride = st.ssm->convStateLayerStride();
    const std::size_t stElems  = st.ssm->stateElemsPerLayer();
    const std::size_t cvElems  = st.ssm->convStateElemsPerLayer();
    std::size_t nRec = 0;
    for (std::size_t L = 0; L < st.blockCount; ++L) {
        if (_e.config().isRecurrentLayer(L)) ++nRec;
    }
    // The image is a copy of slot KV + recurrent state: book it as kv_cache so
    // GET /v1/system/memory shows it instead of lumping it into "unknown".
    core::gpu::ScopedAllocCategory _kc{core::gpu::AllocCategory::KvCache};
    ServingState::CrossSlotPrefixStore::PrefixImage img;
    img.pos   = pos;
    img.state = _e.ops()->allocate(nRec * stElems * sizeof(float));
    img.conv  = _e.ops()->allocate(nRec * cvElems * sizeof(float));
    float* const       sDst = img.state.as<float>();
    float* const       cDst = img.conv.as<float>();
    const float* const sSrc = st.ssm->statePtr();
    const float* const cSrc = st.ssm->convStatePtr();
    {
        std::size_t r = 0;
        for (std::size_t L = 0; L < st.blockCount; ++L) {
            if (!_e.config().isRecurrentLayer(L)) continue;
            _e.ops()->appendMemoryCopy(sDst + r * stElems,
                                      sSrc + L * stStride + slot * stElems,
                                      stElems * sizeof(float));
            _e.ops()->appendMemoryCopy(cDst + r * cvElems,
                                      cSrc + L * cvStride + slot * cvElems,
                                      cvElems * sizeof(float));
            ++r;
        }
    }
    // --- KV rows [0,pos) copy-OUT, one copy per run of physically
    // consecutive blocks (static pool: a single run; 5.21.29 shared pool: the
    // slot's block list). pos is block-aligned (multiple of the 512-token
    // chunk), so whole blocks are copied. Excludes the MTP pool layer.
    const std::size_t nFullAttn =
        (st.mtp.mtpPoolLayer == std::numeric_limits<std::size_t>::max())
            ? st.pool->numLayers() : st.mtp.mtpPoolLayer;
    const std::size_t slotElems = st.pool->slotElems();
    const std::size_t eb        = st.pool->elemBytes();
    const std::size_t kvBlk     = st.pool->blockSize();
    const std::size_t nElem     = pos * slotElems;
    img.kv = _e.ops()->allocate(nFullAttn * 2 * nElem * eb);
    std::uint8_t* const kvDst = static_cast<std::uint8_t*>(img.kv.get());
    st.blocks->forEachRun(slot, pos, [&](std::size_t lb, std::size_t pb, std::size_t nb) {
        const std::size_t dstElem = lb * kvBlk * slotElems;
        const std::size_t srcElem = pb * kvBlk * slotElems;
        const std::size_t runElem =
            (std::min(pos, (lb + nb) * kvBlk) - lb * kvBlk) * slotElems;
        for (std::size_t L = 0; L < nFullAttn; ++L) {
            const std::uint8_t* kSrc =
                static_cast<const std::uint8_t*>(st.pool->keyPool(L)) + srcElem * eb;
            const std::uint8_t* vSrc =
                static_cast<const std::uint8_t*>(st.pool->valuePool(L)) + srcElem * eb;
            _e.ops()->appendMemoryCopy(kvDst + ((L * 2 + 0) * nElem + dstElem) * eb, kSrc,
                                      runElem * eb);
            _e.ops()->appendMemoryCopy(kvDst + ((L * 2 + 1) * nElem + dstElem) * eb, vSrc,
                                      runElem * eb);
        }
    });
    // --- register in the keyed index (host). A duplicate prefix bounces our id
    // back in `evicted` (keep the existing entry); LRU victims also come back —
    // free every returned image's device memory.
    const std::uint64_t pid = st.xstore.nextPayloadId++;
    const std::size_t imgBytes = img.state.bytes() + img.conv.bytes() + img.kv.bytes();
    std::vector<std::uint64_t> evicted;
    st.xstore.prefixIndex->insert(tokens, pos, pid, imgBytes, evicted, scope);
    // Freeing a device image (an evicted LRU victim OR our own `img` when the
    // prefix was already cached) is an IMMEDIATE host-side free, but the producer
    // fill-copies are queued stream-ordered — freeing a buffer with an in-flight
    // copy is a use-after-free. 2b.2: DEFER the frees — move the images to
    // pendingFree and release them in bulk from drainPrefixImageFrees() after a
    // flush at a safe point (end of prefill), instead of a per-insert flush stall.
    bool ourIdBounced = false;   // dup prefix -> keep the existing entry
    for (const std::uint64_t e : evicted) {
        if (e == pid) { ourIdBounced = true; continue; }
        auto node = st.xstore.prefixImages.extract(e);   // LRU victim -> defer its free
        if (!node.empty()) {
            st.xstore.pendingFree.push_back(std::move(node.mapped()));
        }
    }
    MM_LOG_DEBUG("serving", "cross-slot store: snapshot slot={} pos={} scope='{}' {} "
                 "(entries {}, evicted {})", slot, pos, scope,
                 ourIdBounced ? "duplicate" : "stored", st.xstore.prefixIndex->size(),
                 evicted.size() - (ourIdBounced ? 1 : 0));
    if (ourIdBounced) {
        st.xstore.pendingFree.push_back(std::move(img));   // dup: defer our redundant img
        return GdnPrefixIndex::kNone;
    }
    st.xstore.prefixImages.emplace(pid, std::move(img));
    return pid;
}

bool ServingSession::lookupPrefixImage(const std::int32_t* prompt,
                                       std::size_t promptLen, std::size_t& outPos,
                                       std::uint64_t& outPayload,
                                       std::string_view scope) {
    outPos = 0;
    outPayload = GdnPrefixIndex::kNone;
    if (_state == nullptr || !_state->xstore.xslot || _state->xstore.prefixIndex == nullptr) {
        MM_LOG_DEBUG("serving", "cross-slot store: lookup skipped (store {})",
                     _state == nullptr ? "not set up" : "off");
        return false;
    }
    const auto hit = _state->xstore.prefixIndex->lookup(prompt, promptLen, scope);
    MM_LOG_DEBUG("serving", "cross-slot store: lookup len={} scope='{}' -> {} pos={} "
                 "(entries {})", promptLen, scope, hit.found ? "hit" : "miss", hit.pos,
                 _state->xstore.prefixIndex->size());
    if (!hit.found || _state->xstore.prefixImages.count(hit.payload) == 0) {
        return false;
    }
    outPos     = hit.pos;
    outPayload = hit.payload;
    return true;
}

bool ServingSession::restorePrefixImageToSlot(std::size_t slot,
                                              std::uint64_t payload) {
    if (_state == nullptr || _state->ssm == nullptr || _state->pool == nullptr ||
        !_state->xstore.xslot) {
        return false;
    }
    auto& st = *_state;
    const auto it = st.xstore.prefixImages.find(payload);
    if (it == st.xstore.prefixImages.end()) {
        return false;   // evicted between lookup and restore -> caller cold-prefills
    }
    ServingState::CrossSlotPrefixStore::PrefixImage& img = it->second;
    const std::size_t pos = img.pos;
    // 5.21.29: the slot needs blocks for [0,pos) before the KV copy-IN; when
    // the shared pool cannot cover them the caller cold-prefills instead.
    if (!st.blocks->reserve(slot, pos)) {
        return false;
    }
    // --- SSM + conv copy-IN into this slot's live slab slice (mirror restore) --
    const std::size_t stStride = st.ssm->stateLayerStride();
    const std::size_t cvStride = st.ssm->convStateLayerStride();
    const std::size_t stElems  = st.ssm->stateElemsPerLayer();
    const std::size_t cvElems  = st.ssm->convStateElemsPerLayer();
    float* const       stDst = st.ssm->statePtr();
    float* const       cvDst = st.ssm->convStatePtr();
    const float* const stSrc = img.state.as<float>();
    const float* const cvSrc = img.conv.as<float>();
    std::size_t r = 0;
    for (std::size_t L = 0; L < st.blockCount; ++L) {
        if (!_e.config().isRecurrentLayer(L)) continue;
        _e.ops()->appendMemoryCopy(stDst + L * stStride + slot * stElems,
                                  stSrc + r * stElems, stElems * sizeof(float));
        _e.ops()->appendMemoryCopy(cvDst + L * cvStride + slot * cvElems,
                                  cvSrc + r * cvElems, cvElems * sizeof(float));
        ++r;
    }
    // --- KV rows [0,pos) copy-IN into this slot's blocks, run by run ---------
    const std::size_t nFullAttn =
        (st.mtp.mtpPoolLayer == std::numeric_limits<std::size_t>::max())
            ? st.pool->numLayers() : st.mtp.mtpPoolLayer;
    const std::size_t slotElems = st.pool->slotElems();
    const std::size_t eb        = st.pool->elemBytes();
    const std::size_t kvBlk     = st.pool->blockSize();
    const std::size_t nElem     = pos * slotElems;
    const std::uint8_t* const kvSrc =
        static_cast<const std::uint8_t*>(img.kv.get());
    st.blocks->forEachRun(slot, pos, [&](std::size_t lb, std::size_t pb, std::size_t nb) {
        const std::size_t srcElem = lb * kvBlk * slotElems;
        const std::size_t dstElem = pb * kvBlk * slotElems;
        const std::size_t runElem =
            (std::min(pos, (lb + nb) * kvBlk) - lb * kvBlk) * slotElems;
        for (std::size_t L = 0; L < nFullAttn; ++L) {
            std::uint8_t* kDst =
                static_cast<std::uint8_t*>(st.pool->keyPool(L)) + dstElem * eb;
            std::uint8_t* vDst =
                static_cast<std::uint8_t*>(st.pool->valuePool(L)) + dstElem * eb;
            _e.ops()->appendMemoryCopy(kDst, kvSrc + ((L * 2 + 0) * nElem + srcElem) * eb,
                                      runElem * eb);
            _e.ops()->appendMemoryCopy(vDst, kvSrc + ((L * 2 + 1) * nElem + srcElem) * eb,
                                      runElem * eb);
        }
    });
    return true;
}

void ServingSession::acquirePrefixImage(std::uint64_t payload) {
    if (_state != nullptr && _state->xstore.xslot && _state->xstore.prefixIndex != nullptr) {
        _state->xstore.prefixIndex->acquire(payload);
    }
}

void ServingSession::releasePrefixImage(std::uint64_t payload) {
    if (_state != nullptr && _state->xstore.xslot && _state->xstore.prefixIndex != nullptr) {
        _state->xstore.prefixIndex->release(payload);
    }
}

bool ServingSession::crossSlotEnabled() const {
    return _state != nullptr && _state->xstore.xslot;
}

void ServingSession::drainPrefixImageFrees() {
    // 5.28.1.2.b (2b.2) — release deferred cross-slot store images. Called at a
    // safe point (end of a slot's prefill, after prefillSlot already flushed);
    // the flush here guarantees every queued fill-copy has completed before the
    // host-side frees, so a bulk clear() can never race an in-flight copy. No-op
    // (and NO flush) when nothing is pending — the common case, so this adds no
    // stall until the store is churning at its LRU cap.
    if (_state == nullptr || _state->xstore.pendingFree.empty()) {
        return;
    }
    _e.ops()->flush();
    _state->xstore.pendingFree.clear();   // ComputeBuffer dtors free the device memory
}

std::vector<std::vector<std::int32_t>>
ServingSession::generateBatchMtp(std::span<const std::int32_t> prompt,
                                 std::size_t nSeq, std::size_t maxNew,
                                 std::size_t depth, std::int32_t eosId) {
    if (_e.backend() == nullptr) {
        throw std::runtime_error("generateBatchMtp: no model loaded");
    }
    auto* qb = dynamic_cast<arch::Qwen3_5MoeBackend*>(_e.backend());
    if (qb == nullptr || !_e.mtpAvailable()) {
        throw std::runtime_error(
            "generateBatchMtp: requires CUDA qwen35moe with a nextn head");
    }
    if (nSeq == 0)  nSeq = 1;
    if (depth == 0) depth = 1;
    if (prompt.empty() || maxNew == 0) {
        return std::vector<std::vector<std::int32_t>>(nSeq);
    }
    const std::size_t P = prompt.size();
    const std::size_t d = _e.config().embeddingLength;

    ensureServingState(nSeq, P + maxNew + 8);
    ensureMtpServingState();
    ensureVerifyCapacity(depth);
    auto& st = *_state;

    auto argmax = [](const std::vector<float>& row) -> std::int32_t {
        std::size_t best = 0;
        float       bv   = row[0];
        for (std::size_t v = 1; v < row.size(); ++v) {
            if (row[v] > bv) { bv = row[v]; best = v; }
        }
        return static_cast<std::int32_t>(best);
    };

    // --- trunk prefill: single-session forwardVerify(prompt) -------------
    // Provides token0 + the trunk hiddens used to seed the nextn KV and the
    // first-round draft hidden (matches single-session generateMtp exactly).
    _e.resetCache();
    const std::vector<std::int32_t> pvec(prompt.begin(), prompt.end());
    const auto pf = _e.forwardVerify(pvec);
    float* const xBufH = _e.hostXBuffer().as<float>();
    const std::int32_t token0v = argmax(pf.back());

    // Increment E5b: seed the BATCHED nextn KV (paged pool layer, all slots
    // at once) by replaying the identical prompt, and broadcast the last
    // trunk hidden into each slot's round hidden.
    float* const mtpHid = st.mtp.mtpHid.as<float>();
    mtpSeedBatched(nSeq, xBufH, prompt);
    for (std::size_t s = 0; s < nSeq; ++s) {
        _e.ops()->appendMemoryCopy(mtpHid + s * d, xBufH + (P - 1) * d,
                                  d * sizeof(float));
    }

    // --- seed the paged trunk KV + SSM via a lockstep stepServing prefill.
    for (std::size_t g = 0; g < P; ++g) {
        std::vector<InferenceEngine::ServingSlotStep> steps(nSeq);
        for (std::size_t s = 0; s < nSeq; ++s) {
            steps[s].slot     = static_cast<std::uint32_t>(s);
            steps[s].token    = prompt[g];
            steps[s].pos      = static_cast<std::int32_t>(g);
            steps[s].seqStart = (g == 0);
        }
        std::vector<std::int32_t> toks(nSeq, 0);
        stepServing(steps, toks);
    }

    // --- per-slot decode state -------------------------------------------
    std::vector<std::size_t>               basePos(nSeq, P);
    std::vector<std::int32_t>              token0(nSeq, token0v);
    std::vector<std::vector<std::int32_t>> out(nSeq);
    std::vector<char>                      finished(nSeq, 0);

    while (true) {
        std::size_t nDone = 0;
        for (std::size_t s = 0; s < nSeq; ++s) nDone += (finished[s] != 0);
        if (nDone == nSeq) break;
        const std::size_t produced = out[0].size();
        if (produced >= maxNew) break;
        const std::size_t K = std::min(depth, maxNew - produced);

        // --- draft K tokens for ALL slots in one batched nextn pass (E5b) -
        std::vector<std::size_t>               nextnPre(nSeq);
        std::vector<std::vector<std::int32_t>> drafts(nSeq);
        for (std::size_t s = 0; s < nSeq; ++s) nextnPre[s] = st.mtp.nextnLen[s];
        draftBatchRound(nSeq, K, token0, drafts);

        // --- one batched verify over [token0, drafts...] per slot --------
        std::vector<InferenceEngine::VerifySlot> slots(nSeq);
        std::vector<std::int32_t> vtokTM((K + 1) * nSeq);
        for (std::size_t s = 0; s < nSeq; ++s) {
            slots[s].slot    = static_cast<std::uint32_t>(s);
            slots[s].basePos = static_cast<std::int32_t>(basePos[s]);
            vtokTM[0 * nSeq + s] = token0[s];
            for (std::size_t j = 1; j <= K; ++j) {
                vtokTM[j * nSeq + s] = drafts[s][j - 1];
            }
        }
        const auto vids = stepServingVerifyIds(slots, vtokTM, K);
        float* const vX = st.mtp.vXBuf.as<float>();   // M trunk hiddens (time-major)

        // --- per-slot accept-longest-prefix + snapshot restore -----------
        for (std::size_t s = 0; s < nSeq; ++s) {
            if (finished[s] != 0) continue;
            std::size_t a = 0;
            for (std::size_t i = 0; i < K; ++i) {
                if (vids[i * nSeq + s] == drafts[s][i]) ++a; else break;
            }
            const std::int32_t corrected = vids[a * nSeq + s];

            auto emit = [&](std::int32_t t) -> bool {
                out[s].push_back(t);
                if (eosId >= 0 && t == eosId) { finished[s] = 1; return false; }
                if (out[s].size() >= maxNew)  { finished[s] = 1; return false; }
                return true;
            };
            bool cont = emit(token0[s]);
            for (std::size_t i = 0; i < a && cont; ++i) cont = emit(drafts[s][i]);

            // Commit: KV for the accepted a+1 tokens is already correct (the
            // verify wrote it), so committing is just advancing the slot's
            // length. Restore the GatedDeltaNet state to the accepted step
            // (no re-forward), truncate the nextn KV, and carry the trunk
            // hidden at the accepted position into the next round's draft.
            basePos[s] += a + 1;
            // The fused verify kernel does not advance the live recurrent
            // state, so commit from the export for EVERY accept a (0..K).
            restoreSlotSsm(s, a, nSeq);
            st.mtp.nextnLen[s] = nextnPre[s] + a + 1;
            _e.ops()->appendMemoryCopy(mtpHid + s * d, vX + (a * nSeq + s) * d,
                                      d * sizeof(float));
            token0[s] = corrected;
        }
        _e.ops()->flush();
    }
    return out;
}

std::vector<std::vector<std::int32_t>>
ServingSession::generateBatchDflash(std::span<const std::int32_t> prompt,
                                    std::size_t nSeq, std::size_t maxNew,
                                    std::size_t depth, std::int32_t eosId,
                                    std::string_view drafterDir,
                                    std::size_t* draftedOut,
                                    std::size_t* acceptedOut) {
    if (_e.backend() == nullptr) {
        throw std::runtime_error("generateBatchDflash: no model loaded");
    }
    auto* qb = dynamic_cast<arch::Qwen3_5MoeBackend*>(_e.backend());
    if (qb == nullptr) {
        throw std::runtime_error("generateBatchDflash: requires CUDA qwen35moe");
    }
    if (nSeq == 0)  nSeq = 1;
    if (depth == 0) depth = 1;
    if (prompt.empty() || maxNew == 0) {
        return std::vector<std::vector<std::int32_t>>(nSeq);
    }
    const std::size_t P = prompt.size();
    const std::size_t d = _e.config().embeddingLength;
    const std::size_t K = depth;

    // --- drafter (borrowed via the engine's lazy DFlashDecoder) ----------
    DFlashDecoder& dfd = _e.ensureDflashDecoder();
    dfd.ensureDflashLoaded(drafterDir);
    const std::size_t taps = dfd.tapCount();
    const std::size_t rowC = dfd.ctxRowStride();      // taps * d

    ensureServingState(nSeq, P + maxNew + 8);
    ensureVerifyCapacity(K);
    auto& st = *_state;

    // --- arm the batched DFlash tap capture in verifyForward -------------
    st.mtp.dfTapSlot.assign(st.blockCount, -1);
    {
        const auto tl = dfd.tapLayers();
        for (std::size_t k = 0; k < tl.size(); ++k) {
            if (tl[k] < st.blockCount) st.mtp.dfTapSlot[tl[k]] = static_cast<int>(k);
        }
    }
    st.mtp.dfTapSink.clear();
    for (std::size_t k = 0; k < taps; ++k) {
        st.mtp.dfTapSink.push_back(
            _e.ops()->allocate(st.mtp.verifyMcap * d * sizeof(float)));
    }
    st.mtp.dfTapActive = true;

    // --- shared prompt context + anchor token0 (single-session tap prefill)
    std::size_t Pc = 0;
    const std::int32_t token0v = dfd.buildPromptContext(prompt, Pc);
    const float* const promptCtx = dfd.ctxHidden();   // rows [0, P), stride rowC

    // Per-slot context accumulators, seeded with the (identical) prompt ctx.
    std::vector<compute::ComputeBuffer> ctxSlot;
    std::vector<float*>                 ctxPtr;
    ctxSlot.reserve(nSeq);
    ctxPtr.reserve(nSeq);
    for (std::size_t s = 0; s < nSeq; ++s) {
        ctxSlot.push_back(
            _e.ops()->allocate(st.maxContext * rowC * sizeof(float)));
        ctxPtr.push_back(ctxSlot.back().as<float>());
        _e.ops()->appendMemoryCopy(ctxPtr[s], promptCtx, P * rowC * sizeof(float));
    }
    _e.ops()->flush();

    // --- seed the paged trunk KV + SSM via a lockstep stepServing prefill.
    for (std::size_t g = 0; g < P; ++g) {
        std::vector<InferenceEngine::ServingSlotStep> steps(nSeq);
        for (std::size_t s = 0; s < nSeq; ++s) {
            steps[s].slot     = static_cast<std::uint32_t>(s);
            steps[s].token    = prompt[g];
            steps[s].pos      = static_cast<std::int32_t>(g);
            steps[s].seqStart = (g == 0);
        }
        std::vector<std::int32_t> toks(nSeq, 0);
        stepServing(steps, toks);
    }

    // --- per-slot decode state -------------------------------------------
    std::vector<std::size_t>               basePos(nSeq, P), ctxLen(nSeq, P);
    std::vector<std::int32_t>              token0(nSeq, token0v);
    std::vector<std::vector<std::int32_t>> out(nSeq);
    std::vector<char>                      finished(nSeq, 0);
    std::vector<std::vector<std::int32_t>> drafts(nSeq);
    std::size_t drafted = 0, accepted = 0;

    while (true) {
        std::size_t nDone = 0;
        for (std::size_t s = 0; s < nSeq; ++s) nDone += (finished[s] != 0);
        if (nDone == nSeq) break;
        if (out[0].size() >= maxNew) break;
        const std::size_t Kr = std::min(K, maxNew - out[0].size());

        // --- block-draft Kr tokens per slot (drafter is cheap; sequential) -
        for (std::size_t s = 0; s < nSeq; ++s) {
            if (finished[s] != 0) continue;
            dfd.draftOneBlock(ctxPtr[s], ctxLen[s], token0[s], Kr, drafts[s]);
            drafted += Kr;
        }

        // --- ONE batched verify over [token0, drafts...] per slot --------
        std::vector<InferenceEngine::VerifySlot> slots(nSeq);
        std::vector<std::int32_t> vtokTM((Kr + 1) * nSeq);
        for (std::size_t s = 0; s < nSeq; ++s) {
            slots[s].slot    = static_cast<std::uint32_t>(s);
            slots[s].basePos = static_cast<std::int32_t>(basePos[s]);
            vtokTM[0 * nSeq + s] = token0[s];
            for (std::size_t j = 1; j <= Kr; ++j) {
                vtokTM[j * nSeq + s] = drafts[s][j - 1];
            }
        }
        const auto vids = stepServingVerifyIds(slots, vtokTM, Kr);

        // --- per-slot accept-longest-prefix + commit (no re-forward) ------
        for (std::size_t s = 0; s < nSeq; ++s) {
            if (finished[s] != 0) continue;
            std::size_t a = 0;
            for (std::size_t i = 0; i < Kr; ++i) {
                if (vids[i * nSeq + s] == drafts[s][i]) ++a; else break;
            }
            const std::int32_t corrected = vids[a * nSeq + s];
            accepted += a;

            auto emit = [&](std::int32_t t) -> bool {
                out[s].push_back(t);
                if (eosId >= 0 && t == eosId) { finished[s] = 1; return false; }
                if (out[s].size() >= maxNew)  { finished[s] = 1; return false; }
                return true;
            };
            bool cont = emit(token0[s]);
            for (std::size_t i = 0; i < a && cont; ++i) cont = emit(drafts[s][i]);

            // Commit: KV for the accepted a+1 is already correct; restore the
            // accepted-prefix SSM from the per-timestep export (no re-forward).
            restoreSlotSsm(s, a, nSeq);
            // feedContext: append the accepted a+1 positions' 8 taps (captured
            // in dfTapSink, time-major row j*nSeq+s) into this slot's context.
            for (std::size_t j = 0; j <= a; ++j) {
                for (std::size_t k = 0; k < taps; ++k) {
                    _e.ops()->appendMemoryCopy(
                        ctxPtr[s] + (ctxLen[s] + j) * rowC + k * d,
                        st.mtp.dfTapSink[k].as<float>() + (j * nSeq + s) * d,
                        d * sizeof(float));
                }
            }
            basePos[s] += a + 1;
            ctxLen[s]  += a + 1;
            token0[s]   = corrected;
        }
        _e.ops()->flush();
    }

    st.mtp.dfTapActive = false;
    if (draftedOut)  *draftedOut  = drafted;
    if (acceptedOut) *acceptedOut = accepted;
    return out;
}

std::vector<std::vector<std::int32_t>>
ServingSession::generateBatchMtpMulti(
        const std::vector<std::vector<std::int32_t>>& prompts,
        std::size_t maxNew, std::size_t depth, std::int32_t eosId) {
    if (_e.backend() == nullptr) {
        throw std::runtime_error("generateBatchMtpMulti: no model loaded");
    }
    auto* qb = dynamic_cast<arch::Qwen3_5MoeBackend*>(_e.backend());
    if (qb == nullptr || !_e.mtpAvailable()) {
        throw std::runtime_error(
            "generateBatchMtpMulti: requires CUDA qwen35moe with a nextn head");
    }
    const std::size_t N = prompts.size();
    if (N == 0 || maxNew == 0) {
        return std::vector<std::vector<std::int32_t>>(N);
    }
    if (depth == 0) depth = 1;
    for (const auto& p : prompts) {
        if (p.empty()) {
            throw std::runtime_error("generateBatchMtpMulti: empty prompt");
        }
    }
    const std::size_t d = _e.config().embeddingLength;

    // Physical slot p handles prompt order[p], sorted by DESCENDING length so
    // the token-by-token prefill always steps a contiguous slot prefix
    // (slots drop out of the prefill prefix once their prompt is exhausted).
    std::vector<std::size_t> order(N);
    for (std::size_t i = 0; i < N; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) {
                         return prompts[a].size() > prompts[b].size();
                     });
    const std::size_t maxLen = prompts[order[0]].size();

    // maxContext must hold the longest prompt plus the worst-case commit
    // growth: a slot rides along (padded) until the slowest slot finishes —
    // at most maxNew rounds, each committing at most depth+1 tokens.
    ensureServingState(N, maxLen + maxNew * (depth + 1) + 8);
    ensureMtpServingState();
    ensureVerifyCapacity(depth);
    auto& st = *_state;

    auto argmax = [](const std::vector<float>& row) -> std::int32_t {
        std::size_t best = 0;
        float       bv   = row[0];
        for (std::size_t v = 1; v < row.size(); ++v) {
            if (row[v] > bv) { bv = row[v]; best = v; }
        }
        return static_cast<std::int32_t>(best);
    };

    float* const mtpHid = st.mtp.mtpHid.as<float>();

    // --- per-slot prefill: single-session forwardVerify(prompt) for the
    //     first token + trunk hidden + nextn-KV seed. (The MTP head only
    //     proposes drafts, so seed/hidden fidelity affects accept-rate, not
    //     the greedy output — the trunk verify guarantees correctness.) -----
    std::vector<std::int32_t> token0(N);
    std::vector<std::size_t>  basePos(N);
    for (std::size_t p = 0; p < N; ++p) {
        const auto& pr = prompts[order[p]];
        const std::size_t P = pr.size();
        basePos[p] = P;
        _e.resetCache();
        const auto pf = _e.forwardVerify(pr);
        float* const xBufH = _e.hostXBuffer().as<float>();
        token0[p] = argmax(pf.back());
        st.mtp.mtpKv[p]->reset();
        {
            float* const emb  = st.mtp.mtpEmb.as<float>();
            float* const cat  = st.mtp.mtpCat.as<float>();
            float* const eh   = st.mtp.mtpEh.as<float>();
            float* const dlog = st.mtp.mtpDraftLogits.as<float>();
            float* const lmSc = st.mtp.mtpLmScr.as<float>();
            for (std::size_t q = 0; q + 1 < P; ++q) {
                st.qb->runMtpDraftStep(xBufH + q * d, pr[q + 1], *st.mtp.mtpKv[p],
                                       *st.sb, emb, cat, eh, dlog, lmSc);
                st.mtp.mtpKv[p]->commit(1);
            }
        }
        _e.ops()->appendMemoryCopy(mtpHid + p * d, xBufH + (P - 1) * d,
                                  d * sizeof(float));
        _e.ops()->flush();   // land the hidden copy before the next slot's forward
    }

    // --- seed the paged trunk KV + SSM via a sorted-descending lockstep
    //     stepServing prefill (each step advances a contiguous prefix). -----
    for (std::size_t g = 0; g < maxLen; ++g) {
        std::size_t k = 0;
        for (std::size_t p = 0; p < N; ++p) {
            if (prompts[order[p]].size() > g) ++k; else break;
        }
        std::vector<InferenceEngine::ServingSlotStep> steps(k);
        for (std::size_t p = 0; p < k; ++p) {
            steps[p].slot     = static_cast<std::uint32_t>(p);
            steps[p].token    = prompts[order[p]][g];
            steps[p].pos      = static_cast<std::int32_t>(g);
            steps[p].seqStart = (g == 0);
        }
        std::vector<std::int32_t> toks(k, 0);
        stepServing(steps, toks);
    }

    // --- per-slot divergent decode: all slots draft+verify+accept each
    //     round at their OWN positions; a finished slot stops emitting but
    //     keeps riding along (padding) so the batch stays a contiguous
    //     prefix. Every active slot emits >= 1 token/round, so <= maxNew
    //     rounds suffice for the slowest slot. --------------------------------
    std::vector<std::vector<std::int32_t>> out(N);
    std::vector<char>                      finished(N, 0);
    for (std::size_t round = 0; round < maxNew; ++round) {
        std::size_t nDone = 0;
        for (const char f : finished) nDone += (f != 0);
        if (nDone == N) break;
        const std::size_t K = depth;

        std::vector<std::size_t>               mtpPre(N);
        std::vector<std::vector<std::int32_t>> drafts(N);
        for (std::size_t p = 0; p < N; ++p) {
            mtpPre[p] = st.mtp.mtpKv[p]->length();
            draftKInto(*st.mtp.mtpKv[p], mtpHid + p * d, token0[p], K, drafts[p]);
        }

        std::vector<InferenceEngine::VerifySlot> slots(N);
        std::vector<std::int32_t> vtokTM((K + 1) * N);
        for (std::size_t p = 0; p < N; ++p) {
            slots[p].slot    = static_cast<std::uint32_t>(p);
            slots[p].basePos = static_cast<std::int32_t>(basePos[p]);
            vtokTM[0 * N + p] = token0[p];
            for (std::size_t j = 1; j <= K; ++j) {
                vtokTM[j * N + p] = drafts[p][j - 1];
            }
        }
        const auto vids = stepServingVerifyIds(slots, vtokTM, K);
        float* const vX = st.mtp.vXBuf.as<float>();

        for (std::size_t p = 0; p < N; ++p) {
            std::size_t a = 0;
            for (std::size_t i = 0; i < K; ++i) {
                if (vids[i * N + p] == drafts[p][i]) ++a; else break;
            }
            const std::int32_t corrected = vids[a * N + p];
            if (finished[p] == 0) {
                auto emit = [&](std::int32_t t) -> bool {
                    out[p].push_back(t);
                    if (eosId >= 0 && t == eosId) { finished[p] = 1; return false; }
                    if (out[p].size() >= maxNew)  { finished[p] = 1; return false; }
                    return true;
                };
                bool cont = emit(token0[p]);
                for (std::size_t i = 0; i < a && cont; ++i) cont = emit(drafts[p][i]);
            }
            basePos[p] += a + 1;
            // Fused verify kernel leaves live state at S_0 → commit every a.
            restoreSlotSsm(p, a, N);
            st.mtp.mtpKv[p]->truncate(mtpPre[p] + a + 1);
            _e.ops()->appendMemoryCopy(mtpHid + p * d, vX + (a * N + p) * d,
                                      d * sizeof(float));
            token0[p] = corrected;
        }
        _e.ops()->flush();
    }

    // --- restore input order ---------------------------------------------
    std::vector<std::vector<std::int32_t>> result(N);
    for (std::size_t p = 0; p < N; ++p) result[order[p]] = std::move(out[p]);
    return result;
}

std::size_t ServingSession::substrateMaxBatch() const noexcept {
    if (_state != nullptr) return _state->maxBatch;
    return _l0 != nullptr ? _l0->maxBatch : 0;
}

std::size_t ServingSession::substrateMaxContext() const noexcept {
    if (_state != nullptr) return _state->maxContext;
    return _l0 != nullptr ? _l0->maxContext : 0;
}

std::size_t ServingSession::maxBatch() const noexcept {
    return _state != nullptr ? _state->maxBatch : 0;
}

std::size_t ServingSession::maxContext() const noexcept {
    return _state != nullptr ? _state->maxContext : 0;
}

ServingSession::KvStats ServingSession::kvStats() const noexcept {
    KvStats st;
    if (_state == nullptr || _state->pool == nullptr) {
        return st;   // active=false: no paged pool allocated yet
    }
    const auto& pool = *_state->pool;
    st.active    = true;
    st.numLayers = pool.numLayers();
    st.numBlocks = pool.numBlocks();
    st.blockSize = pool.blockSize();
    st.elemBytes = pool.elemBytes();
    // Full device slab: numLayers x 2(K+V) x numBlocks x blockSize x
    // numKvHeads x headDim x elemBytes (the pool is allocated up-front).
    const std::size_t slotElems = pool.numKvHeads() * pool.headDim();
    st.residentBytes = pool.numLayers() * 2ULL * pool.numBlocks()
                     * pool.blockSize() * slotElems * pool.elemBytes();
    return st;
}

} // namespace mimirmind::runtime::engine
