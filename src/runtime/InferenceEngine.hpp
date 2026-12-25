// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "compute/ComputeMatmul.hpp"
#include "compute/ComputeOps.hpp"
#include "compute/Sampling.hpp"
#include "core/backend/ComputeContext.hpp"
#include "core/gguf/GgufReader.hpp"
#include "core/gguf/WeightsMap.hpp"
#include "core/ipc/SharedWeightArena.hpp"
#include "core/ipc/TensorManifest.hpp"
#include "core/ipc/WeightArenaExporter.hpp"
#include "core/rune/RuneApplier.hpp"
#include "model/FusedQkvWeights.hpp"
#include "core/config/Config.hpp"
#include "model/LlmConfig.hpp"
#include "runtime/serving/BatchCapacityProbe.hpp"
#include "model/Tokenizer.hpp"
#include "runtime/BlockBuffers.hpp"
#include "runtime/KvCache.hpp"
#include "runtime/SsmState.hpp"
#include "runtime/TokenLogprobs.hpp"
#include "runtime/perf/OpProfiler.hpp"

// L0-native includes are only pulled in when the L0 backend is
// compiled in. Downstream L0-only accessors (`ctx()`, `allocator()`,
// `computeContext()`) and the `l0Ops()` / `l0Gmm()` downcast helpers
// live under the same guard — HIP-only builds cannot see them.
#ifdef MIMIRMIND_HAVE_L0
#include "compute/l0/GpuMatmul.hpp"
#include "compute/l0/GpuOps.hpp"
#include "core/gpu/l0/CommandQueue.hpp"
#include "core/gpu/l0/L0Context.hpp"
#include "core/gpu/l0/L0ComputeContext.hpp"
#include "core/gpu/l0/UsmAllocator.hpp"
#endif

// CUDA-native includes for the CUDA-graph decode capture (M-Q3N.5 K4),
// only pulled in when the CUDA backend is compiled in.
#ifdef MIMIRMIND_HAVE_CUDA
#include "compute/cuda/GpuOps.hpp"
#include "core/gpu/cuda/CudaGraph.hpp"
#include "runtime/nvfp4/NvFp4Materializer.hpp"
#include "runtime/nvfp4/NvFp4Model.hpp"
#endif

namespace mimirmind::core::config {
struct Config;
}

namespace mimirmind::model { class ToolCallConstraint; }  // 8.19.13.2

namespace mimirmind::runtime {
class FanController;
class GpuClockGovernor;
class PerfRegressionDetector;
class PowerMonitor;
class SystemMonitor;
class ThermalGuard;
} // namespace mimirmind::runtime

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mimirmind::runtime {

#ifdef MIMIRMIND_HAVE_L0
using ::mimirmind::core::l0::L0Context;
using ::mimirmind::core::l0::UsmAllocator;
#endif
using ::mimirmind::core::config::Config;

namespace arch {
class ArchBackend;
} // namespace arch

namespace engine {
class Nvfp4Loader;    // friend collaborator — runs loadModelNvfp4's pipeline
class MtpDecoder;     // friend collaborator — native MTP greedy decode
class DFlashDecoder;  // friend collaborator — DFlash block-diffusion draft
class ServingSession; // collaborator — batched / continuous-batch decode
                      // (reaches the engine via public accessors, not friend)
} // namespace engine

/**
 * Sampling + generation knobs. Default is greedy/argmax — sampling.temperature
 * <= 0 keeps the decode loop bit-identical to plain argmax.
 *
 * `stopIds` is an additional list of token ids that terminate the loop
 * (besides the tokenizer's EOS). M7c populates it with chat-template
 * markers like Qwen's `<|im_end|>`.
 */
struct GenerateParams {
    std::size_t                  maxNewTokens{256};
    compute::SamplingParams      sampling{};
    std::vector<std::int32_t>    stopIds{};
    // 5.34.15 — prefix-reuse isolation scope (like vLLM's `cache_salt`): KV
    // computed for one scope is never reused for a request of another scope.
    // Set by the HTTP layer to the owning customer (tenant, else API key);
    // empty only when auth is off.
    std::string                  cacheScope{};
};

/**
 * Timings + counters from one generate() call. Optional output param.
 */
struct GenerateStats {
    std::size_t promptTokens{0};
    std::size_t generatedTokens{0};
    /// Prompt tokens that were already in the KV-cache from a previous
    /// generate() call (longest-common-prefix hit). Their prefill cost
    /// is skipped. `promptTokens - cachedTokens` is what actually ran
    /// through the transformer this turn.
    std::size_t cachedTokens{0};
    double      prefillMs{0.0};
    double      decodeMs{0.0};
    /// True if the decode loop broke because of a stop token (tokenizer
    /// EOS, chat-template stop, or user-supplied stop). False means we
    /// hit `maxNewTokens`.
    bool        hitStop{false};

    /// Energy consumed by the CPU package (in Joules) over the full
    /// generate() call. Only populated when a PowerMonitor is installed
    /// and the kernel exposes RAPL counters; otherwise stays 0.
    double      packageJoules{0.0};

    /// M9.11.4 — populated by SpeculativeDecoder when the spec-dec
    /// loop engages; stay at 0 on the target-only fall-through path.
    /// `specDecRounds`   how many draft+verify rounds ran
    /// `specDecDrafted`  total tokens the draft produced across all rounds
    /// `specDecAccepted` how many of those the target accepted (excludes
    ///                   the target's own bonus/recovery sample)
    std::size_t specDecRounds{0};
    std::size_t specDecDrafted{0};
    std::size_t specDecAccepted{0};
};

/**
 * Long-lived inference state: Level-Zero context, USM allocator, GPU
 * matmul dispatcher, plus the currently loaded model (GGUF tensors,
 * config, tokenizer, weights index, per-arch backend). Constructed once,
 * serves many generate() calls (one at a time — KV cache is built per
 * call for now).
 *
 * Lifetime + ownership:
 *   ctor: brings up L0 + USM (probeLimits) + GpuMatmul. Does NOT load
 *         a model — call loadModel(path) for that.
 *   dtor: releases everything in LIFO order.
 *
 * Not thread-safe. One generate() at a time.
 */
class InferenceEngine {
public:
    /// Called per emitted decode token. Returning false aborts the loop.
    using TokenCallback = std::function<bool(std::int32_t id)>;
    /// Payload delivered to the prefill-done callback. `promptTokens` is
    /// the full prompt length; `prefilledTokens` is what actually ran
    /// through the model this call (`promptTokens` minus any prefix
    /// cache-hit). `prefillMs` is the wall time of the prefill phase.
    struct PrefillDone {
        std::size_t promptTokens;
        std::size_t prefilledTokens;
        double      prefillMs;
    };

    /// Called once, immediately after prefill and before the first decode
    /// token is sampled. Used by the streaming server to emit a
    /// `prefill_done` SSE event so a client can flip its UX from "reading
    /// your prompt" to "answering" without waiting for the first token.
    using PrefillCallback = std::function<void(const PrefillDone&)>;

    /// Payload delivered to the per-block prefill-progress callback.
    /// `blocksDone` is 1-indexed count of transformer blocks that just
    /// finished (so it walks 1..blocksTotal). `elapsedMs` measures wall
    /// time since the start of the prefill phase — clients can use it to
    /// project remaining time via linear extrapolation.
    struct PrefillProgress {
        std::size_t blocksDone;
        std::size_t blocksTotal;
        double      elapsedMs;
    };

    /// Called after every transformer block during prefill so a
    /// streaming client can render a progress bar for long prompts.
    /// Callbacks are cheap by design — the server should still rate-
    /// limit outgoing SSE events since a 34-block model on a short
    /// prompt fires this 34 times in a few hundred milliseconds.
    ///
    /// Return value: `true` to keep going, `false` to abort the prefill
    /// at the next block barrier (M7g). Abort is best-effort — the
    /// currently running block finishes first. The engine then rolls
    /// back the partial KV state, skips the decode phase, and returns
    /// an empty result set with `outStats->prefillMs` populated.
    using PrefillProgressCallback = std::function<bool(const PrefillProgress&)>;

    /// `cfg` is stored by reference and consulted for the runtime section
    /// (spvDir → L0Context, usmProbeTotalGib → UsmAllocator), the feature
    /// section (flashPrefill → GpuOps, gemm/gemmMinM/gemmV2/dp4a → GpuMatmul
    /// autotune, fusedQkv → FusedQkvWeights), and the diagnostics section
    /// (traceBlock0, traceDecodeFile). Per-model runtime overrides are
    /// applied by the operator via `setKvDtype`/`setMaxContextTokens`
    /// after resolving `cfg.effectiveRuntime(modelId)`.
    ///
    /// Backend selection: the default ctor uses
    /// `BackendRegistry::autoSelect()` (respects `MIMIRMIND_BACKEND`
    /// env, else first available). The kind-parameterised overload lets
    /// callers force a specific backend — used by ServeMode's per-model
    /// `models[].backend` config so a dual-GPU host can put one engine
    /// on L0 and another on HIP in the same process.
    explicit InferenceEngine(const Config& cfg);
    InferenceEngine(const Config& cfg, core::backend::BackendKind kind);
    ~InferenceEngine();

    InferenceEngine(const InferenceEngine&)            = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;
    InferenceEngine(InferenceEngine&&)                 = delete;
    InferenceEngine& operator=(InferenceEngine&&)      = delete;

    /// Parse + load a GGUF model into USM. Throws if a model is already
    /// loaded (no hot-swap in M7a) or the file is malformed.
    void loadModel(std::string_view ggufPath);

    /// Serve model id (config.serve `id`) for the load about to run. Set by the
    /// serve driver BEFORE loadModel*, so the Layer-2 profile step can look up
    /// the per-(HW x model) overlay (configs/hw/<fp>/model-overlays/<id>.json). Empty =
    /// no overlay (HW-profile picks only). Cleared after each load.
    void setModelIdHint(std::string_view id) { _modelIdHint = std::string{id}; }

    /// 7.1 Futhark: Rune files (config `models[].runes`) to apply, in order,
    /// during the load about to run. Set BEFORE loadModel*. Empty = none (the
    /// load path is then byte-identical to a build without Futhark).
    void setRunes(std::vector<std::string> runePaths) { _runePaths = std::move(runePaths); }

    /**
     * Load a ModelOpt NVFP4 checkpoint directory (CUDA/Bragi only). Uploads
     * the NVFP4/FP8 weights, dequantises them to BF16 on device (weight-only
     * W4A16), and exposes them as a GGUF-convention BF16 WeightsMap the
     * qwen35moe backend consumes unchanged. `config.json` supplies LlmConfig;
     * `tokenizerGguf` supplies the tokenizer (the checkpoint's HF
     * tokenizer.json is not parsed yet). Throws on a non-CUDA backend or a
     * malformed checkpoint. See runtime/nvfp4/ + Synaipse
     * `development/nvfp4-phase-c-kernels-2026-07-23`.
     */
    void loadModelNvfp4(std::string_view checkpointDir,
                        std::string_view tokenizerGguf);

    /**
     * Attached-mode load for the M-Munin flow. Opens `ggufPath` only for
     * header parsing (LlmConfig + tokenizer + fingerprint verification),
     * then constructs the WeightsMap via
     * `WeightsMap::fromAttachedChunked(manifest, chunkBases)`. Every
     * tensor's `usmPtr` is `chunkBases[chunkIndex] + chunkOffset` —
     * Munin-owned USM, no copy. Does not call `_reader.loadTensors` —
     * that is what the deploy-downtime win is about.
     *
     * `manifest.modelFingerprint` is what the peer Munin advertised for
     * the model. This method recomputes the fingerprint locally from
     * `ggufPath` and refuses the attach if they disagree — see M-Munin
     * ADR "Modell-Fingerprint" for the reasoning ("Munin hat Q6, Worker
     * erwartet Q8"). Throws on mismatch, with both hashes in the
     * message.
     *
     * Throws if a model is already loaded on this engine.
     */
    void loadModelAttached(std::string_view                        ggufPath,
                           const core::ipc::TensorManifest&        manifest,
                           std::span<void* const>                  chunkBases);

    /**
     * Attached-mode load for an NVFP4 checkpoint (M-Munin.CUDA / GB10). The
     * manifest (`format=="nvfp4"`) describes the raw *.safetensors shards
     * held in the imported shm chunks; this reconstructs a SafetensorsModel
     * from those spans and runs the standard NVFP4 materialization
     * (`Nvfp4Loader::load`) against it, reading the small text sidecars
     * (config.json / hf_quant_config.json / tokenizer.json) locally from
     * `checkpointDir`. As a refuse-on-drift check, every manifest shard must
     * match a local file of the same size under `checkpointDir`. `tokenizerGguf`
     * (optional) overrides the checkpoint's tokenizer.json. Throws on a
     * non-CUDA backend, a format/shard mismatch, or a malformed checkpoint.
     */
    void loadModelAttachedNvfp4(std::string_view                    checkpointDir,
                                std::string_view                    tokenizerGguf,
                                const core::ipc::TensorManifest&    manifest,
                                std::span<void* const>              chunkBases);

    /// 7.2.3: publish this engine's materialized weights to attachers (Hugin).
    /// Set BEFORE loadModelNvfp4 (config `models[].sharedWeights`). The NVFP4
    /// loader then allocates its weights from a memfd arena instead of
    /// cudaMallocManaged, and after load the arena is served read-only on
    /// `socketPath`. `hostRegister` additionally cudaHostRegister()s the used
    /// extent (an A/B variant: 7.0 measured 130 vs 99 GB/s under contention).
    /// Requires a pageableMemoryAccess device (GB10); throws otherwise.
    struct SharedWeightsExport {
        std::string socketPath;
        bool        hostRegister{false};
    };
    void setSharedWeightsExport(std::optional<SharedWeightsExport> s) {
        _sharedExport = std::move(s);
    }

    /**
     * 7.2.3 attacher load: build this engine on ANOTHER engine's materialized
     * weights, received via `core::ipc::fetchWeightArena`. Reads only the
     * checkpoint header (config + tokenizer) from `checkpointDir`, refuses on a
     * checkpoint fingerprint mismatch or a rune-modified base, maps the arena
     * READ-ONLY and binds the weight map to it (no copy). Runes set via
     * setRunes may only add overlays (lowrank / steer / masks); a rune that
     * rewrites base bytes fails the load. Takes ownership of `handle.fd`.
     */
    void loadModelSharedArena(std::string_view          checkpointDir,
                              std::string_view          tokenizerGguf,
                              core::ipc::WeightArenaHandle handle);

    /// True when the weights are another process's read-only arena.
    [[nodiscard]] bool weightsAttachedReadOnly() const noexcept { return _weightsReadOnly; }
    /// The owner-side arena exporter, or nullptr (no sharedWeights configured).
    [[nodiscard]] const core::ipc::WeightArenaExporter* weightArenaExporter() const noexcept {
        return _arenaExporter.get();
    }

    [[nodiscard]] bool modelLoaded() const noexcept { return _modelLoaded; }

    /**
     * Prefill `promptIds` then decode up to `params.maxNewTokens` tokens
     * via greedy argmax. Stops early on EOS or when `onToken` returns
     * false. Returns the generated ids (without the prompt).
     */
    std::vector<std::int32_t>
    generate(std::span<const std::int32_t>   promptIds,
             const GenerateParams&           params,
             const TokenCallback&            onToken            = {},
             GenerateStats*                  outStats           = nullptr,
             const PrefillCallback&          onPrefillDone      = {},
             const PrefillProgressCallback&  onPrefillProgress  = {});

    /**
     * M-Cuda.MTP — greedy multi-token-prediction (model-native speculative
     * decoding). Drafts `mtpDepth` tokens per round with the model's nextn
     * module (blk.<blockCount>), verifies them in a single trunk forward
     * (forwardVerify), accepts the longest matching prefix. For temperature 0
     * the output is BIT-IDENTICAL to greedy generate() — verify guarantees
     * correctness; the draft only affects speed (accept rate). CUDA +
     * qwen35moe with a loaded MTP head only (nextnPredictLayers > 0).
     * `acceptedOut`/`draftedOut` (optional) report the accept-rate counters.
     */
    [[nodiscard]] std::vector<std::int32_t>
    generateMtp(std::span<const std::int32_t> promptIds,
                std::size_t                    maxNew,
                std::size_t                    mtpDepth,
                std::int32_t                   eosId,
                std::size_t*                   draftedOut  = nullptr,
                std::size_t*                   acceptedOut = nullptr);

    /// True iff the loaded model carries a native MTP (nextn) head and the
    /// backend supports the MTP draft path (CUDA qwen35moe).
    [[nodiscard]] bool mtpAvailable() const noexcept;

    /**
     * DFlash block-diffusion speculative decode (Phase 3.4, C1 single-stream).
     * Drafts a whole `draftN`-token block in ONE forward with the external
     * DFlash drafter loaded from `drafterDir` (conditioned on the target hidden
     * taps), verifies in one trunk forward (forwardVerify), accepts the longest
     * greedy prefix. Bit-identical to greedy generate() at temperature 0.
     * `draftedOut`/`acceptedOut` (optional) report the accept-rate counters.
     * The draft/verify/accept loop lives in engine::DFlashDecoder.
     */
    [[nodiscard]] std::vector<std::int32_t>
    generateDflash(std::span<const std::int32_t> promptIds,
                   std::size_t                    maxNew,
                   std::size_t                    draftN,
                   std::int32_t                   eosId,
                   std::string_view               drafterDir,
                   std::size_t*                   draftedOut  = nullptr,
                   std::size_t*                   acceptedOut = nullptr);

    /// True iff the DFlash draft path can run (CUDA qwen35moe target with a
    /// borrowable embed + lm_head). Does not check the drafter file itself —
    /// generateDflash throws if the checkpoint is missing.
    [[nodiscard]] bool dflashAvailable() const noexcept;

    /// Drop the persistent KV-cache so the next generate() starts from
    /// scratch. Cache *buffers* stay allocated — only the logical length
    /// and the cached-token bookkeeping are cleared. Used by tests, by
    /// loadModel(), and as the recovery path when a generate() fails
    /// partway through.
    void resetCache() noexcept;

    /**
     * M9.11.3 — batched forward pass for speculative-decode verification.
     *
     * Runs a single forward over `newTokens` starting from the current
     * KV-cache position, and returns one logits vector per input
     * position. The accept/reject logic (M9.11.4) consumes these to
     * decide how much of the draft's speculation to commit.
     *
     * Precondition: the KV cache is at position `cachedTokenCount()` —
     * i.e. a prior generate() has run through prefill (and possibly a
     * decode step) so the target's committed prefix already lives in
     * the cache. The N speculative tokens ride on top of it.
     *
     * Semantics:
     * - runBlock() writes provisional K/V rows at positions [len, len+N)
     *   but this method does NOT commit — the caller decides how many
     *   to accept and calls `commitVerified(k)` (or nothing to discard
     *   all N). Overwrites on the next forwardVerify() replace stale
     *   rows.
     * - Skips thermal / fan / perf-detector telemetry — verify is a
     *   sub-primitive inside a larger generate() call.
     * - Per-position logits: rmsNorm(final) + lmHead matmul is looped
     *   N times against M=1. The block matmuls dominate cost, so a
     *   batched lm-head path is not worth the extra scratch buffer.
     *
     * Throws if the KV cache would overflow (`cache.length() + N` past
     * the configured max), or if the model isn't loaded, or if
     * newTokens is empty.
     *
     * `probe` (7.2 Hugin, optional): observe the residual stream of THIS
     * forward without a second forward implementation. After each block
     * listed in `hiddenBlocks` the full [N x d_model] hidden state is copied
     * to the host; after each block in `lensBlocks` the hidden row at
     * `lensPosition` is projected through the model's own final norm +
     * lm_head (logit lens). Null probe = the unchanged verify path.
     */
    struct ForwardProbe {
        std::vector<std::uint32_t> hiddenBlocks;
        std::vector<std::uint32_t> lensBlocks;
        /// Position (0..N-1) for the lens; SIZE_MAX = last position.
        std::size_t lensPosition{static_cast<std::size_t>(-1)};
        /// Named backend stages (ArchBackend::StageTap, e.g. "Qcur", "Kcur",
        /// "Vcur", "attn_ctx", "attn_scale") to capture in `stageBlocks`
        /// (empty = every block). Which names exist is per architecture.
        std::vector<std::string>   stages;
        std::vector<std::uint32_t> stageBlocks;
        struct Stage {
            std::size_t        rows{0};
            std::size_t        cols{0};
            std::vector<float> data;
        };
        /// 7.3 Hugin write hooks (previews / activation patching), applied in
        /// this forward only. Residual edits run right after their block,
        /// BEFORE that block's hidden/lens capture, in list order.
        struct ResidualEdit {
            enum class Mode { Set, Add };
            std::uint32_t      block{0};
            Mode               mode{Mode::Add};
            /// Row to edit (0..N-1); SIZE_MAX = every row.
            std::size_t        position{static_cast<std::size_t>(-1)};
            std::vector<float> values;   // [d_model]
        };
        std::vector<ResidualEdit> residualEdits;
        /// Per-stage in-place edit (ArchBackend::StageTap::edit) at stages the
        /// backend marks editable (llama/qwen2: "attn_ctx"). Return true when
        /// `data` [rows x cols] was changed.
        struct StageEdit {
            std::string   stage;
            std::uint32_t block{0};
            std::function<bool(std::vector<float>& data, std::size_t rows,
                               std::size_t cols)> fn;
        };
        std::vector<StageEdit> stageEdits;
        /// Filled by forwardVerify: block -> [N * d_model] / block -> [vocab] /
        /// (stage, block) -> captured stage.
        std::map<std::uint32_t, std::vector<float>> hidden;
        std::map<std::uint32_t, std::vector<float>> lens;
        std::map<std::pair<std::string, std::uint32_t>, Stage> stageData;
    };
    std::vector<std::vector<float>> forwardVerify(
        std::span<const std::int32_t> newTokens,
        ForwardProbe*                 probe = nullptr);

    /// 7.11 Hugin preview: install projection / conditional steers on top of
    /// the load-time rune overlays, through the SAME backend overlay a rune
    /// uses (preview == rune by construction). Empty = only the rune ones
    /// again. Diagnostic path; never called by serving.
    void setPreviewConditionalSteers(std::vector<core::rune::RuneCondSteer> extra);
    /// Condition scores (cos) of the i-th conditional steer of the preview
    /// set, for the first `rows` rows of the last forward that reached its
    /// condition block.
    [[nodiscard]] std::vector<float> previewConditionScores(std::size_t i,
                                                            std::size_t rows) const;

    /**
     * M9.11.3 companion — commit `k` of the N speculative rows that
     * `forwardVerify()` just wrote provisionally. `k` must be
     * `<= last_verified_N`. Also appends the newly-committed token ids
     * to `_cachedTokens` so the prefix-cache stays consistent.
     *
     * Kept separate from `forwardVerify` so the accept logic can
     * inspect the returned logits before deciding how far to commit.
     */
    void commitVerified(std::span<const std::int32_t> acceptedTokens);

    /**
     * M-Cuda.Batch D2d — batched serving-path validation harness. Runs the
     * qwen35moe batched decode blocks (runBlockBatched) over `nSeq`
     * sequences that are all fed the SAME prompt, greedily generating
     * `maxNew` tokens each. Uses a self-contained contiguous-block PagedKvPool
     * (no scheduler — that is D2e) and feeds every token one at a time
     * through the T=1 batched path (so no separate prefill / state handoff).
     *
     * Returns one token stream per sequence. For identical prompts every
     * stream must be identical, and stream 0 must match single-session
     * greedy generate() — the end-to-end parity gate for the batched blocks.
     * CUDA + qwen35moe only; throws otherwise.
     */
    [[nodiscard]] std::vector<std::vector<std::int32_t>>
    generateServingParity(std::span<const std::int32_t> promptIds,
                          std::size_t nSeq, std::size_t maxNew);

    /**
     * M-Cuda.Batch D2e — batched multi-prompt greedy generation. Runs the
     * `prompts.size()` DIFFERENT prompts concurrently through the batched
     * decode path (paged full-attn + GatedDeltaNet + MoE), each generating
     * up to `maxNew` tokens and stopping early at `eosId` (pass a negative id
     * to disable the EOS stop). Lockstep by global position; a finished
     * sequence keeps stepping (output ignored) until all are done. Returns
     * one token stream per prompt. CUDA + qwen35moe only. This is the
     * serving-class throughput primitive — per-stream output equals each
     * prompt's single-session greedy generate().
     */
    [[nodiscard]] std::vector<std::vector<std::int32_t>>
    generateBatch(const std::vector<std::vector<std::int32_t>>& prompts,
                  std::size_t maxNew, std::int32_t eosId);

    /**
     * M-L0.Batch Phase 1 — synchronized batched greedy decode for the L0
     * Gemma 4 MoE backend. Runs `prompts.size()` sequences lock-step
     * through the batched decode block (`runBlockBatched`), each with its
     * OWN single-sequence KvCache so they may sit at different positions.
     * Each sequence is prefilled individually (single-seq runBlock), then
     * all sequences decode together at M=nSeq — the block matmuls amortize
     * their weight reads across the batch (the GEMV→GEMM lever).
     *
     * Greedy/argmax only (the parity gate): with identical prompts every
     * stream is identical AND matches single-session greedy generate();
     * with different prompts each stream matches that prompt's own greedy
     * generate(). A finished sequence (hit `eosId`, or a negative `eosId`
     * disables the stop) keeps stepping with output ignored until all are
     * done or `maxNew` tokens are produced. Returns one token stream per
     * prompt (excluding the prompt).
     *
     * Requires `_backend->capabilities().supportsBatchedDecode` (L0 Gemma 4 MoE) and
     * F32 KV; throws otherwise. Not thread-safe — one call at a time, like
     * generate().
     */
    [[nodiscard]] std::vector<std::vector<std::int32_t>>
    generateBatchL0(const std::vector<std::vector<std::int32_t>>& prompts,
                    std::size_t maxNew, std::int32_t eosId);

    // ================================================================
    // M-Cuda.Batch D2e.2 — continuous-batching serving primitives.
    //
    // These expose the batched decode substrate (runBlockBatched) as a
    // persistent, per-slot stepping interface so an external event loop
    // (ContinuousBatcher) can admit / decode / complete requests
    // asynchronously — each request pinned to a physical slot for its
    // lifetime (SsmState continuity), stepping at its OWN position.
    // CUDA + qwen35moe only. Not thread-safe: the batcher serialises all
    // calls onto its single worker thread.
    // ================================================================

    /// One per-slot step for `stepServing`. `slot` is the persistent
    /// physical slot index (0..maxBatch-1). `token` is the input token
    /// for this iteration (prompt token during prefill, last sampled
    /// token during decode). `pos` is the slot's current absolute
    /// position (0-based). `seqStart` MUST be true exactly on the slot's
    /// pos==0 iteration — it zeroes that slot's GatedDeltaNet recurrent +
    /// conv state (admit / reuse).
    struct ServingSlotStep {
        std::uint32_t slot{0};
        std::int32_t  token{0};
        std::int32_t  pos{0};
        bool          seqStart{false};
        /// 5.21.29: idle-hole dummy row (no live request in this slot). Its
        /// K/V goes to the pool's scratch block, never into the slot's blocks
        /// (they may belong to a warm-resident prefix).
        bool          hole{false};
    };

    /// M-Cuda.MTP Increment E1 — one per-slot descriptor for
    /// `stepServingVerify`. `slot` MUST equal the slot's index in the batch
    /// (verify slots are a contiguous prefix 0..N-1, mirroring stepServing).
    /// `basePos` is the slot's committed length — the absolute position of
    /// this slot's first verify token (token0). The committed per-slot KV +
    /// GatedDeltaNet state must already sit at exactly `basePos`.
    struct VerifySlot {
        std::uint32_t slot{0};
        std::int32_t  basePos{0};
    };

    /// M-Cuda.MTP Increment E2 — result of the per-slot MTP draft parity
    /// gate. `slotDrafts[s]` is slot s's `depth` drafted tokens; `refDrafts`
    /// is the same draft chain computed through an independent single-
    /// sequence KV cache. `allSlotsAgree` iff every slot produced the SAME
    /// chain (per-slot MTP-KV isolation); `matchesReference` iff they equal
    /// `refDrafts` (the serving per-slot KV path == single-session draft).
    struct MtpDraftParityResult {
        bool                                    allSlotsAgree{false};
        bool                                    matchesReference{false};
        std::vector<std::int32_t>               refDrafts;
        std::vector<std::vector<std::int32_t>>  slotDrafts;
    };

    /// Lazily build the persistent serving state for `maxBatch` slots,
    /// each able to hold up to `maxContext` tokens of paged KV. Idempotent
    /// for the same (maxBatch, maxContext); rebuilds if they grow. Must be
    /// called once before the first `stepServing`. CUDA + qwen35moe only.
    void ensureServingState(std::size_t maxBatch, std::size_t maxContext);

    /// Run ONE batched decode iteration over the slots described by
    /// `steps` (which must be ordered by slot and cover a contiguous
    /// prefix 0..steps.size()-1 — idle slots inside the prefix are passed
    /// as fresh 1-token dummies). Writes the greedy argmax token for each
    /// slot into `outTokens` (same order/length as `steps`). Per-slot KV
    /// and recurrent state persist across calls. Requires a prior
    /// `ensureServingState`.
    void stepServing(std::span<const ServingSlotStep> steps,
                     std::span<std::int32_t>          outTokens,
                     std::vector<TokenLogprobs>*      outLp = nullptr);

    /// 8.19.5: set `slot`'s sampling params for its first prefill token and
    /// every subsequent decode step until the slot is re-admitted. seed==0
    /// draws a fresh non-deterministic seed; temperature<=0 with neutral
    /// penalties is greedy argmax (bit-identical to the pre-sampling
    /// behaviour). `promptTail` seeds the M7f penalty window with the end of
    /// the prompt. No-op when the CUDA serving state is absent (L0 slab path
    /// stays greedy — 8.19.5.1).
    void setServingSlotSampling(std::size_t slot,
                                const compute::SamplingParams& sampling,
                                std::span<const std::int32_t> promptTail = {});

    /// 8.19.13.2 — bind a per-slot tool-call grammar constraint (nullptr =
    /// none). Delegates to the ServingSession; no-op without one.
    void setServingSlotToolConstraint(
        std::size_t slot, std::shared_ptr<model::ToolCallConstraint> c);

    /// M-Cuda.Batch Perf (Increment A) — prefill one physical serving `slot`'s
    /// prompt chunk `tokens` at absolute positions `[startPos, startPos+T)` as
    /// a single T>1 forward (reuses the single-session block path over the
    /// slot's contiguous paged-KV region + its SsmState slab slice), instead
    /// of token-by-token. Evolves the slot's KV + recurrent state in place.
    /// When `produceToken` (the chunk ending at the last prompt token),
    /// returns the greedy argmax of the final position's logits — the first
    /// generated token (identical to the token-by-token step at pos ==
    /// promptLen-1); otherwise returns -1. Requires chunked prefill enabled
    /// (see `servingPrefillChunk`) and a prior `ensureServingState`.
    [[nodiscard]] std::int32_t
    prefillSlot(std::size_t slot, std::span<const std::int32_t> tokens,
                std::size_t startPos, bool produceToken,
                TokenLogprobs* outLp = nullptr);

    /// 5.28.1.3 — GDN warm-slot prefix reuse: per-slot interior SSM-checkpoint
    /// ring (see ServingSession). Capture at prefill-chunk boundaries; on a reuse
    /// pick the best checkpoint <= LCP, restore it, and prune/clear as needed.
    void        captureSlotSsmCkpt(std::size_t slot, std::size_t pos);
    [[nodiscard]] std::size_t slotCkptBestPos(std::size_t slot, std::size_t lcp) const;
    void        restoreSlotSsmCkptAtPos(std::size_t slot, std::size_t pos);
    void        pruneSlotSsmCkpts(std::size_t slot, std::size_t keepMaxPos);
    void        clearSlotSsmCkpts(std::size_t slot);

    /// 5.34.15 — warm-slot prefix reuse for pure attention on the slab
    /// substrate (Kolibri-1). True when the serving substrate is the slab and
    /// the backend reports `supportsSlabPrefixResume`: then any LCP position is
    /// a valid resume point (`slotCkptBestPos` returns the LCP itself, no SSM
    /// checkpoint needed).
    [[nodiscard]] bool servingSlabPrefixResume() const noexcept;
    /// Walk `slot`'s slab back to `pos` rows before a warm resume, so the next
    /// prefill appends at `pos`. False if the slab holds fewer than `pos` rows
    /// (the caller must not reuse the slot). No-op (true) on the paged pool,
    /// whose prefill takes the start position explicitly.
    [[nodiscard]] bool servingResumeSlotKv(std::size_t slot, std::size_t pos);

    /// 5.34.35 — KV-token budget support for the ContinuousBatcher. Device
    /// bytes one token row of serving KV takes in one slot; 0 when the active
    /// serving substrate does not support the budget (only the L0 slab path
    /// does today).
    [[nodiscard]] std::size_t servingKvBytesPerToken() const noexcept;
    /// Free and re-create the serving KV buffers of the FREE slot `slot`, which
    /// returns its backed pages on lazily-backed memory. False if unsupported.
    bool        releaseServingSlotKv(std::size_t slot);

    /// 5.21.29 — shared paged KV block pool (MIMIRMIND_KV_POOL=shared). True
    /// when the serving pool hands blocks out on demand; then the batcher must
    /// reserve a slot's blocks before admitting a request into it and give them
    /// back when the slot goes idle. False for the static pool and the slab.
    [[nodiscard]] bool servingSharedKv() const noexcept;
    /// Back positions [0, nTok) of `slot` with blocks (all or nothing). False
    /// when the pool cannot cover them. Always true on the static pool.
    [[nodiscard]] bool servingReserveSlotKv(std::size_t slot, std::size_t nTok);
    /// 5.21.30 — exchange two IDLE slots' KV block rows and checkpoint rings
    /// (shared pool only, no copy). Lets the batcher keep live requests on the
    /// lowest slots so a decode step does not run idle hole rows. False when
    /// unsupported (static pool, slab).
    [[nodiscard]] bool servingSwapIdleSlots(std::size_t a, std::size_t b);
    /// 5.21.31 — move the live request of slot `src` into the idle slot `dst`
    /// (block rows + checkpoint ring + sampling state change owner, the
    /// recurrent rows are copied; dst's idle state goes to src). Shared pool
    /// only, not with MTP; false when unsupported.
    [[nodiscard]] bool servingMoveLiveSlot(std::size_t dst, std::size_t src);
    /// Keep only the blocks of [0, keepTok) of `slot` (0 = release all).
    void        servingTrimSlotKv(std::size_t slot, std::size_t keepTok);
    struct ServingKvBlocks {
        std::size_t freeBlocks{0};
        std::size_t usableBlocks{0};
        std::size_t blockSize{0};
    };
    [[nodiscard]] ServingKvBlocks servingKvBlocks() const noexcept;

    /// 5.28.1.2.b — CROSS-SLOT GDN prefix sharing (copy-based, cap default OFF via
    /// MIMIRMIND_GDN_XSLOT). Global keyed store so a prefix produced by one slot
    /// can be restored into another (the ring above is same-slot only). Delegates
    /// to the ServingSession; no-op without one. See ServingSession for semantics.
    std::uint64_t snapshotSlotToPrefixImage(std::size_t slot, std::size_t pos,
                                            const std::int32_t* tokens,
                                            std::string_view scope = {});
    bool          lookupPrefixImage(std::span<const std::int32_t> prompt,
                                    std::size_t& outPos, std::uint64_t& outPayload,
                                    std::string_view scope = {});
    bool          restorePrefixImageToSlot(std::size_t slot, std::uint64_t payload);
    void          acquirePrefixImage(std::uint64_t payload);
    void          releasePrefixImage(std::uint64_t payload);
    [[nodiscard]] bool crossSlotEnabled() const;
    void          drainPrefixImageFrees();

    /// Prefill chunk size C (max tokens per `prefillSlot` forward), or 0 when
    /// chunked prefill is disabled (MIMIRMIND_CHUNKED_PREFILL=0) — callers
    /// fall back to the token-by-token prefill path. Valid after
    /// `ensureServingState`.
    [[nodiscard]] std::size_t servingPrefillChunk() const;

    /// 5.21-III MULTI-SLOT — prefill N contiguous slots `[firstSlot,firstSlot+N)`
    /// in ONE ragged batched forward (the continuous-prefill-batching wall-fix).
    /// `chunks[s]` / `startPositions[s]` describe slot firstSlot+s; the greedy
    /// next token per slot (or -1 when `produceToken` is false) is written into
    /// `outFirstTok[s]`. Total tokens must be ≤ `servingPrefillMaxRows()`.
    /// Requires chunked prefill enabled + a prior `ensureServingState`.
    void prefillSlotsBatched(std::size_t firstSlot,
                             std::span<const std::span<const std::int32_t>> chunks,
                             std::span<const std::size_t>                   startPositions,
                             bool                                           produceToken,
                             std::span<std::int32_t>                        outFirstTok,
                             std::vector<TokenLogprobs>* outLp = nullptr,
                             std::span<const std::uint8_t> holeRows = {});

    /// Per-mixed-forward token budget `nRowMax` (max summed tokens across the
    /// batched slots of one `prefillSlotsBatched` call), or 0 when chunked
    /// prefill is disabled. Valid after `ensureServingState`.
    [[nodiscard]] std::size_t servingPrefillMaxRows() const;

    /// True when serving runs on the slab substrate (no paged pool; Kolibri-1,
    /// Gemma 4). Valid after `ensureServingState`.
    [[nodiscard]] bool servingSlabSubstrate() const;

    /// M-Cuda.MTP Increment E1 — one batched MTP *verify* forward. `slots`
    /// is a contiguous prefix (slots[s].slot == s, N = slots.size()), each
    /// carrying `depth + 1` verify tokens (token0 + `depth` drafts).
    /// `tokensTimeMajor` is `[(depth + 1) * N]`, laid out time-major: row
    /// `j * N + s` is slot s's j-th verify token.
    ///
    /// The full-attention layers run ONCE over all `N * (depth + 1)` tokens
    /// as virtual paged slots — virtual slot (s, j) sits at absolute
    /// position `basePos_s + j`, writes its K/V into slot s's paged blocks
    /// and attends causally over `[0, basePos_s + j]` (masked by per-slot
    /// seqLens). The GatedDeltaNet layers run as `depth + 1` sequential
    /// batched steps (nSeq = N), each advancing the per-slot recurrent
    /// state by one token; the state is snapshotted after every step so a
    /// later partial accept can be restored WITHOUT a re-forward (the
    /// Increment-E win-or-loss point).
    ///
    /// Returns `N * (depth + 1)` logit rows (host, time-major, same order
    /// as `tokensTimeMajor`). Requires a prior `ensureServingState` with the
    /// committed per-slot KV + SSM already advanced to `slots[s].basePos`.
    /// Does NOT commit; the caller accepts a prefix and (Increment E3)
    /// restores the recurrent state from the matching snapshot. CUDA +
    /// qwen35moe only.
    [[nodiscard]] std::vector<std::vector<float>>
    stepServingVerify(std::span<const VerifySlot>   slots,
                      std::span<const std::int32_t> tokensTimeMajor,
                      std::size_t                   depth);

    /// M-Cuda.MTP Increment E2 — per-slot MTP draft parity gate. Prefills
    /// the trunk on `prompt` (single-session forwardVerify) to obtain the
    /// last hidden + first token, seeds `nSeq` per-slot nextn KV caches by
    /// replaying the prompt, then drafts `depth` tokens per slot. Compares
    /// all slots against each other and against an independent single-
    /// sequence reference draft chain. Exercises the per-slot MTP-KV
    /// substrate that Increment E3 (generateBatchMtp) will drive. CUDA +
    /// qwen35moe with a loaded nextn head only.
    [[nodiscard]] MtpDraftParityResult
    mtpDraftParity(std::span<const std::int32_t> prompt,
                   std::size_t nSeq, std::size_t depth);

    /// M-Cuda.MTP Increment E3 — batched native MTP (speculative) decode.
    /// Runs `nSeq` copies of `prompt` concurrently through the serving
    /// substrate, drafting `depth` tokens per round with the nextn head and
    /// verifying them in ONE batched trunk forward (stepServingVerify). On a
    /// partial accept each slot's GatedDeltaNet state is restored from the
    /// matching per-step snapshot — NO re-forward — so the batched verify
    /// amortizes the trunk weight reads across N slots. Greedy (temperature
    /// 0). Returns one token stream per slot (excluding the prompt), each up
    /// to `maxNew` tokens, stopping early at `eosId` (negative disables).
    /// With identical prompts every stream is identical AND equals single-
    /// session generateMtp — the Increment E3 parity gate. CUDA + qwen35moe
    /// with a loaded nextn head only.
    [[nodiscard]] std::vector<std::vector<std::int32_t>>
    generateBatchMtp(std::span<const std::int32_t> prompt,
                     std::size_t nSeq, std::size_t maxNew,
                     std::size_t depth, std::int32_t eosId);

    /// DFlash serving-batched spec decode (5.9.1): shared prompt over nSeq slots,
    /// per-slot block-diffusion draft + batched verify over M=nSeq*(depth+1).
    [[nodiscard]] std::vector<std::vector<std::int32_t>>
    generateBatchDflash(std::span<const std::int32_t> prompt,
                        std::size_t nSeq, std::size_t maxNew, std::size_t depth,
                        std::int32_t eosId, std::string_view drafterDir,
                        std::size_t* draftedOut  = nullptr,
                        std::size_t* acceptedOut = nullptr);

    /// M-Cuda.MTP Increment E4 — batched native MTP decode over `prompts`
    /// DIFFERENT prompts (different content AND length) concurrently, the
    /// heterogeneous generalization of generateBatchMtp that a continuous
    /// batcher drives. Each slot prefills its own prompt, then all slots
    /// draft+verify+accept per round at their OWN (diverging) positions,
    /// finishing independently at `maxNew`/`eosId`. Greedy (temperature 0):
    /// each slot's stream equals that prompt's single-session generateMtp
    /// bit-for-bit — the Increment E4 parity gate. Returns one stream per
    /// prompt (excluding the prompt), input order preserved. CUDA +
    /// qwen35moe with a loaded nextn head only.
    [[nodiscard]] std::vector<std::vector<std::int32_t>>
    generateBatchMtpMulti(const std::vector<std::vector<std::int32_t>>& prompts,
                          std::size_t maxNew, std::size_t depth,
                          std::int32_t eosId);

    /// Physical slot capacity of the current serving state (0 if not yet
    /// built). The max concurrent sequences the batcher may pin.
    [[nodiscard]] std::size_t servingMaxBatch() const noexcept;

    /// Max context tokens per slot the serving state was sized for.
    [[nodiscard]] std::size_t servingMaxContext() const noexcept;

    /// Number of token ids currently cached (i.e. how long an exact
    /// prefix the next request could potentially skip-prefill).
    [[nodiscard]] std::size_t cachedTokenCount() const noexcept {
        return _cachedTokens.size();
    }

    /// Maximum total prompt + max_new_tokens any single generate() call
    /// can hold in the persistent KV-cache. The cache is sized to this
    /// number once and never reallocated for growth — that's what makes
    /// multi-turn prefix reuse actually work, since growing requests
    /// would otherwise reset the cache between turns.
    ///
    /// Setting a new value AFTER the cache is already allocated takes
    /// effect on the next loadModel()/resetCache cycle. Setting it
    /// before the first generate() is the normal path.
    void setMaxContextTokens(std::size_t n) noexcept { _maxContextTokens = n; }
    [[nodiscard]] std::size_t maxContextTokens() const noexcept {
        return _maxContextTokens;
    }

    /// M10.2 Phase 0 — configure KV cache element dtype. Same lifecycle
    /// caveat as setMaxContextTokens(): call once before the first
    /// generate() (i.e. before ensureCapacity() lazy-constructs the
    /// KvCache). Changing the value after the cache is built is a no-op
    /// until the cache is destroyed and rebuilt.
    ///
    /// M10.2 Phase 0 Commit 8 — when `dtype == FP16` this method
    /// validates the loaded model against the F32-only paths that
    /// remain after Commit 5: every own-KV block must have a
    /// fused-QKV entry (so the K/V projection routes through
    /// `qkv_split_fp16` instead of raw fp32 matmul), and no block may
    /// carry an `attn_k.bias` or `attn_v.bias` tensor (the fp32
    /// `addBiasAsync` would corrupt fp16 slots). Throws
    /// `std::runtime_error` with the failing block index and reason
    /// on violation. Requires `loadModel()` to have run first.
    /// F32 always passes; kept `noexcept`-behaviourally by early-exit.
    void setKvDtype(KvDtype dtype);
    [[nodiscard]] KvDtype kvDtype() const noexcept { return _kvDtype; }

    /// Paged serving-pool KV dtype, set from `serving.kvDtype` config. When
    /// unset the serving path falls back to the MIMIRMIND_SERVING_KV_* env
    /// flags, then F32 — so this is a config override, not a hard default.
    /// Governs the CONTINUOUS-BATCHING paged pool only; the non-paged single-
    /// session cache uses `_kvDtype` (setKvDtype).
    void setServingKvDtype(KvDtype dtype) noexcept { _servingKvDtypeOverride = dtype; }
    [[nodiscard]] std::optional<KvDtype> servingKvDtypeOverride() const noexcept {
        return _servingKvDtypeOverride;
    }

    /// Effective final-logit softcap applied to sampler + spec-dec verify.
    /// Sourced from `LlmConfig::finalLogitSoftcap` at model-load, then
    /// zeroed if the `MIMIRMIND_DISABLE_SOFTCAP=1` env override is set.
    /// 0 means the sampler skips the softcap pass entirely (non-Gemma
    /// archs, or explicit rollback).
    [[nodiscard]] float finalLogitSoftcap() const noexcept {
        return _finalLogitSoftcap;
    }

    /// Install (or remove with nullptr) the thermal guard the decode
    /// loop should consult. The engine does not own the guard. If set,
    /// generate() will call checkAdmission() before prefill (which may
    /// throw ThermalLimitExceeded) and pace the decode loop based on
    /// paceForCurrentReading() between every few tokens.
    void setThermalGuard(ThermalGuard* guard) noexcept { _thermalGuard = guard; }
    [[nodiscard]] ThermalGuard* thermalGuard() const noexcept { return _thermalGuard; }

    /// Install (or remove with nullptr) the power monitor. The engine
    /// does not own it. When set, generate() snapshots RAPL counters
    /// before prefill and after decode, and reports packageJoules in
    /// GenerateStats. No-op when monitor is unavailable.
    void setPowerMonitor(PowerMonitor* monitor) noexcept { _powerMonitor = monitor; }
    [[nodiscard]] PowerMonitor* powerMonitor() const noexcept { return _powerMonitor; }

    /// Install (or remove with nullptr) the GPU clock governor + the
    /// system monitor it reads temperatures from. Both must be
    /// non-null for the governor to tick during decode. The engine
    /// owns neither. When set, every kGovernorTickWindow decode tokens
    /// the engine reads package temp from the monitor and lets the
    /// governor adjust the iGPU max-freq cap toward its target.
    void setGpuClockGovernor(GpuClockGovernor* governor,
                             SystemMonitor*    monitor) noexcept {
        _gpuGovernor    = governor;
        _governorMonitor = monitor;
    }
    [[nodiscard]] GpuClockGovernor* gpuClockGovernor() const noexcept {
        return _gpuGovernor;
    }

    /// Install (or remove with nullptr) the in-process perf-regression
    /// detector. Non-owning. When set, generate() feeds it one Sample
    /// per decode token and calls onRunComplete() at the end. The
    /// detector persists a rolling baseline to a JSON file and exposes
    /// current/baseline p50 + last alert through /v1/system/status.
    void setPerfRegressionDetector(PerfRegressionDetector* d) noexcept {
        _perfDetector = d;
    }
    [[nodiscard]] PerfRegressionDetector* perfRegressionDetector() const noexcept {
        return _perfDetector;
    }

    /// Install (or remove with nullptr) the chassis-fan controller.
    /// Non-owning. When set, generate() calls boost() at the start of
    /// each request and releaseToAuto() at the end — proactive cooling
    /// so the GPU clock governor has headroom to hold high caps during
    /// sustained decode. No-op when the controller reports unavailable.
    void setFanController(FanController* c) noexcept {
        _fanController = c;
    }
    [[nodiscard]] FanController* fanController() const noexcept {
        return _fanController;
    }

    // --- Accessors (used by smoke path + diagnostics) -------------------
    //
    // Schicht 4 — these are L0-only downcasts. Consumers keep the
    // familiar names but each accessor throws if the runtime picked a
    // non-L0 backend, because the returned types (`L0Context&`,
    // `UsmAllocator&`, `L0ComputeContext&`) are L0-native and have no
    // meaning under HIP. Downstream diagnostics (SmokeSuite, SmokeMode,
    // SystemStatusBuilder) still call the L0-native accessors freely —
    // they self-gate to L0-only runs today. The accessors are only
    // compiled at all when the L0 backend is compiled in; HIP-only
    // builds cannot reach them and neither can the callers that they
    // themselves guard behind `#ifdef MIMIRMIND_HAVE_L0`.

#ifdef MIMIRMIND_HAVE_L0
    [[nodiscard]] L0Context&               ctx()             { return l0ComputeContext().l0Context(); }
    [[nodiscard]] const L0Context&         ctx()       const { return l0ComputeContext().l0Context(); }
    [[nodiscard]] UsmAllocator&            allocator()       { return l0ComputeContext().allocator(); }
    [[nodiscard]] const UsmAllocator&      allocator() const { return l0ComputeContext().allocator(); }
    [[nodiscard]] ::mimirmind::core::l0::L0ComputeContext& computeContext() {
        return l0ComputeContext();
    }
#endif

    /// Backend-neutral: which backend the runtime is bound to. Always
    /// safe to call regardless of L0 / HIP / anything future.
    [[nodiscard]] core::backend::BackendKind computeContextKind() const noexcept {
        return _computeCtx->kind();
    }
    [[nodiscard]] compute::ComputeMatmul&       gpuMatmul()        noexcept { return *_gmm; }
    [[nodiscard]] const compute::ComputeMatmul& gpuMatmul()  const noexcept { return *_gmm; }
    [[nodiscard]] const compute::ComputeOps&    gpuOps()     const noexcept { return *_ops; }

    /// Narrow non-const seams for the `ServingSession` collaborator (8.30.7).
    /// The batched / continuous-batch decode path drives the same compute
    /// backend, matmul, arch backend and host staging buffer the standalone
    /// path uses. These replace the former `friend`-level reach into private
    /// members (`_ops`, `_gmm`, `_backend`, `_xBufH`): serving now depends on
    /// these named accessors, not on the engine's private layout.
    [[nodiscard]] compute::ComputeOps*     ops()     noexcept { return _ops.get(); }
    [[nodiscard]] compute::ComputeMatmul*  gmm()     noexcept { return _gmm.get(); }
    [[nodiscard]] arch::ArchBackend*       backend() noexcept { return _backend.get(); }
    [[nodiscard]] const arch::ArchBackend* backend() const noexcept { return _backend.get(); }
    [[nodiscard]] compute::ComputeBuffer&  hostXBuffer() noexcept { return _xBufH; }
    /// Lazily construct (on first call) and return the native DFlash decoder.
    /// Shared by `generateDflash` and the serving DFlash path so the
    /// lazy-build lives on the engine, not in the collaborator.
    engine::DFlashDecoder& ensureDflashDecoder();

    /// Serving seam (8.30.11.3). Three access modes centralise the
    /// `_servingSession` lifecycle/guard boilerplate that the batched / MTP /
    /// DFlash entry points below used to repeat inline:
    ///   - `serving()`        lazily constructs the ServingSession on first use
    ///                        (the single home of the create-on-first-use
    ///                        pattern; used by every batch/generate entry).
    ///   - `servingOrThrow()` returns the existing session or throws
    ///                        `<ctx>: ensureServingState not called` — for the
    ///                        step/prefill paths that require a prepared state.
    ///   - `servingOrNull()`  returns the pointer WITHOUT creating one, so the
    ///                        null-safe query + no-op-setter paths keep their
    ///                        "missing session stays missing" semantics (e.g.
    ///                        the L0-slab path must keep the greedy default).
    /// Also the public access seam through which ServingSession's own state
    /// collaborators land without re-exposing engine internals (prerequisite
    /// for 8.30.7 clause 2).
    engine::ServingSession& serving();
    engine::ServingSession& servingOrThrow(const char* ctx);
    [[nodiscard]] engine::ServingSession* servingOrNull() noexcept {
        return _servingSession.get();
    }
    [[nodiscard]] const engine::ServingSession* servingOrNull() const noexcept {
        return _servingSession.get();
    }

#ifdef MIMIRMIND_HAVE_CUDA
    /// Guarded downcast of `_ops` to the concrete CUDA GpuOps — only valid
    /// when the runtime picked the CUDA backend. Used by the CUDA-graph
    /// decode capture path (M-Q3N.5 K4) in the standalone loop and in the
    /// ServingSession collaborator (a narrow, guarded seam — 8.30.7).
    [[nodiscard]] compute::cuda::GpuOps& cudaOps() noexcept {
        return static_cast<compute::cuda::GpuOps&>(*_ops);
    }
#endif

    [[nodiscard]] const model::FusedQkvWeights* fusedQkv() const noexcept {
        return _fusedQkv.get();
    }

    /// 5.28.1.2 — does the loaded backend carry recurrent SSM/GatedDeltaNet
    /// state (hybrid-recurrent)? Serving warm-slot prefix reuse is gated on this.
    [[nodiscard]] bool backendNeedsSsmScratch() const noexcept;

    [[nodiscard]] const core::gguf::GgufReader& reader()    const noexcept { return _reader; }
    [[nodiscard]] const model::LlmConfig&  config()    const noexcept { return _config; }
    [[nodiscard]] const model::Tokenizer&  tokenizer() const noexcept { return _tokenizer; }
    [[nodiscard]] const core::gguf::WeightsMap& weights()   const;

    /// Startup HW-capacity probe snapshot (M-Startup.CapacityProbe).
    /// Populated in `finalizeLoad()` once weights are on the device.
    /// Consumed by `SystemStatusBuilder` for the `/v1/system/info.serving`
    /// block, and (once the M-Cuda.Batch scheduler lands) by the runtime
    /// batching-gate to decide whether to enable PagedAttention +
    /// Continuous Batching for this engine instance.
    [[nodiscard]] const runtime::serving::BatchCapacityEstimate&
        batchCapacity() const noexcept { return _batchCapacity; }

    /// Backend-neutral memory-telemetry snapshot for the admin route
    /// GET /v1/system/memory (8.16 Stage A). Aggregates the resident owner
    /// categories (model weights, paged-KV pool) and the device envelope
    /// (total/free via the compute context) so the handler can report
    /// `external = deviceUsed - Σcategories`. Fragmentation / allocator
    /// live-bytes are backend-specific and handled by the caller (L0-only).
    /// deviceMemAvailable is false on backends that cannot report mem-info.
    struct MemoryTelemetry {
        std::size_t weightBytes{0};
        bool        servingActive{false};
        std::size_t kvResidentBytes{0};
        std::size_t kvNumBlocks{0};
        std::size_t kvBlockSize{0};
        std::size_t kvNumLayers{0};
        bool        deviceMemAvailable{false};
        std::size_t deviceTotalBytes{0};
        std::size_t deviceFreeBytes{0};
        // 8.16 Stage B — central-allocator per-category live/peak bytes
        // (index = core::gpu::AllocCategory). allocCatAvailable is true when the
        // backend tracks categories (any non-zero); then `external` can be
        // computed as deviceUsed - Σ(allocCatLive) instead of the owner-sum.
        bool allocCatAvailable{false};
        std::array<std::uint64_t, core::gpu::kAllocCategoryCount> allocCatLive{};
        std::array<std::uint64_t, core::gpu::kAllocCategoryCount> allocCatPeak{};
    };
    [[nodiscard]] MemoryTelemetry memoryTelemetry() const;

    /// Effective decision after the probe + the `serving.enableBatching`
    /// config gate. True means the runtime should route through the
    /// batching scheduler (once that scheduler exists — M-Cuda.Batch).
    /// Today no consumer reads this beyond `/v1/system/info` reporting.
    [[nodiscard]] bool servingClassEnabled() const noexcept {
        return _servingClassEnabled;
    }

    /// True when the loaded backend implements the neutral synchronized
    /// batched decode (Gemma 4 MoE) — the L0/Xe-LPG serving substrate. The
    /// serving gate (ServeMode) un-gates the ContinuousBatcher for these
    /// backends too, not only qwen35moe. Defined out-of-line (needs the
    /// complete ArchBackend).
    [[nodiscard]] bool supportsBatchedDecode() const noexcept;

    /// The serving-config block that drove the gate decision. Read-only
    /// view for `SystemStatusBuilder`; avoids threading a full `Config`
    /// reference through the builder ctor just for two knobs.
    [[nodiscard]] const core::config::ServingSettings& servingConfig() const noexcept {
        return _cfg.serving;
    }

private:
    // Collaborators that run a cohesive slice of the engine's work on its
    // internals (extracted to keep this translation unit focused).
    friend class engine::Nvfp4Loader;
    friend class engine::MtpDecoder;
    friend class engine::DFlashDecoder;
    // engine::ServingSession is no longer a friend (8.30.7): the batched /
    // continuous-batch decode path reaches the engine through the narrow
    // public accessors above (ops()/gmm()/backend()/hostXBuffer()/kvDtype()/
    // config()/tokenizer()/weights()/fusedQkv()/cudaOps()/ensureDflashDecoder())
    // instead of its private layout.

    /// Compute logits over the last hidden state row via final-norm +
    /// lm_head, then draw one token id using `_sampler` and `params`.
    /// `recentTokens` — ordered oldest-to-newest history that the
    /// sampler subspans internally for penalty accounting (M7f).
    std::int32_t sampleNext(const float*                   hidden,
                            std::size_t                    vocab_lm,
                            const core::gguf::GgufTensor&       outNorm,
                            const core::gguf::GgufTensor&       lmHead,
                            float*                         normScratch,
                            float*                         logits,
                            float*                         matmulScratch,
                            std::span<const std::int32_t>  recentTokens,
                            const compute::SamplingParams& sampling,
                            bool                           skipFinalNorm = false);

    /// Allocate (lazily on first call) the persistent KV-cache at the
    /// configured `_maxContextTokens`. Validates that the request fits.
    /// Reallocates the chunk-sized scratch (BlockBuffers, xBuf, logits)
    /// only when the request grew — these are state-free and can be
    /// thrown out without losing cached tokens.
    void ensureCapacity(std::size_t maxT, std::size_t Tp, std::size_t maxNew,
                       std::size_t vocab_lm, std::size_t d_model);

    // -- generate() decomposition (roadmap 8.30.11.1) ------------------
    // generate() is split into an orchestrator plus cohesive phase helpers
    // that keep full access to the engine internals. The structs carry the
    // load-time-stable tensors/dims and the per-request host-scratch
    // pointers between phases so each signature stays small. All moves are
    // behaviour-neutral extract-method.

    /// lm-head / embedding / final-norm tensors resolved once per call.
    struct GenTensors {
        const core::gguf::GgufTensor* tokEmb{nullptr};
        const core::gguf::GgufTensor* outNorm{nullptr};
        const core::gguf::GgufTensor* lmHead{nullptr};
    };

    /// Dimensions derived from the prompt + resolved tensors.
    struct GenDims {
        std::size_t Tp{0};        // prompt token count
        std::size_t maxNew{0};    // params.maxNewTokens
        std::size_t vocabLm{0};   // lm-head output width
        std::size_t vocabEmb{0};  // embedding table width
        std::size_t dModel{0};    // _config.embeddingLength
    };

    /// Per-request host-scratch pointers into the persistent USM buffers.
    struct GenScratch {
        float* xBuf{nullptr};
        float* normFinal{nullptr};
        float* logits{nullptr};
        float* logitsSc{nullptr};
    };

    /// Bundle handed to runPrefill/runDecode so each phase signature stays
    /// small while retaining member access for everything else.
    struct GenContext {
        GenTensors tensors;
        GenDims    dims;
        GenScratch scratch;
        bool       embedScaleEnabled{false};
        float      embedScale{1.0F};
    };

    /// M9.1 / 5.28.1.1 prefix-reuse decision for one prompt.
    struct PrefixReusePlan {
        std::size_t lcp{0};           // reusable leading tokens
        bool        ssmReuse{false};  // recurrent-state checkpoint restored
        std::size_t prefillStart{0};  // == lcp
        std::size_t prefillCount{0};  // Tp - lcp
    };

    /// Decide how many leading prompt tokens can reuse the cached KV/SSM
    /// state, truncate the cache to that point and (on SSM continuation)
    /// restore the recurrent checkpoint. Behaviour-neutral extract of the
    /// M9.1 prefix-cache block.
    [[nodiscard]] PrefixReusePlan
    planPrefixReuse(std::span<const std::int32_t> promptIds,
                    std::size_t Tp, KvCache& cache);

    /// Scale the token-embedding rows by sqrt(d_model) for the Gemma
    /// family; no-op otherwise. `enabled`/`scale` are precomputed once per
    /// call and carried in GenContext.
    void applyEmbeddingScale(float* dst, std::size_t T,
                             bool enabled, float scale) const;

    /// Prefill phase: embedding lookup + per-block forward over the
    /// [prefillStart, Tp) suffix, drain / double-buffer handling, timing
    /// and KV commit. Sets `prefillAborted` when the client cancels
    /// mid-prefill. Returns elapsed prefill milliseconds (computed even on
    /// abort).
    double runPrefill(const GenContext&               ctx,
                      const PrefixReusePlan&          plan,
                      std::span<const std::int32_t>   promptIds,
                      KvCache&                        cache,
                      BlockBuffers&                   buffers,
                      const PrefillCallback&          onPrefillDone,
                      const PrefillProgressCallback&  onPrefillProgress,
                      bool&                           prefillAborted);

    /// Decode phase: sampler seeding, first-token sample, the CLR /
    /// CUDA-graph / immediate decode loop, per-token telemetry and the
    /// perf-detector run-complete hook. Appends to `generated`, sets
    /// `decMs` / `hitStop` / `aborted`.
    void runDecode(const GenContext&              ctx,
                   std::span<const std::int32_t>  promptIds,
                   std::size_t                    prefillCount,
                   const GenerateParams&          params,
                   KvCache&                       cache,
                   BlockBuffers&                  buffers,
                   const TokenCallback&           onToken,
                   std::vector<std::int32_t>&     generated,
                   double&                        decMs,
                   bool&                          hitStop,
                   bool&                          aborted);

    /// Shared tail of loadModel / loadModelAttached. Runs after
    /// `_weights` is populated (standalone: from `_reader`; attached:
    /// from IPC-imported tensors). Builds FusedQkvWeights, autotunes,
    /// picks the arch backend, sets `_modelLoaded` and logs the ready
    /// line.
    void finalizeLoad();

    // finalizeLoad stages (8.30.11.6), in call order.
    void bakeFinalLogitSoftcap();
    void logLoadDiagnostics();
    /// 7.1 Futhark: apply `_runePaths` to `_weights` (no-op when empty). Must
    /// run before any derived weight copy is built. Throws on any rune error;
    /// the device weights are then left unmodified.
    void applyRunes();
    void installRuneSteers();        // after the arch backend exists
    void installRuneExpertMasks();   // after the arch backend exists
    void installRuneLowRanks();      // after the arch backend exists
    /// 7.11: rune projection / conditional steers (+ optional preview set).
    void installConditionalSteers(const std::vector<core::rune::RuneCondSteer>& extra);
    /// Throws when runes are configured for a Munin-attached (shared) load.
    void refuseRunesOnSharedWeights() const;
    /// 7.2.3 shared weight arena (owner side): create before the load, move
    /// stragglers in + optional host registration after it, start the
    /// exporter after finalizeLoad. requirePageableMemoryAccess throws unless
    /// the CUDA device lets kernels read pageable host memory.
    void requirePageableMemoryAccess(const char* what) const;
    void beginWeightArena();
    void sealWeightArena();
    /// 7.2.4: MADV_COLLAPSE [0, extent) of `arena`; logs, never throws.
    void collapseWeightArena(core::ipc::SharedWeightArena& arena, std::uint64_t extent);
    void publishWeightArena(std::string_view                checkpointDir,
                            const std::vector<std::string>& runes);
    /// FusedQkvWeights + GPU-op self-test + matmul autotune (L0-only paths).
    void prepareL0ComputePath();
#ifdef MIMIRMIND_HAVE_L0
    /// `_cfg.features` with the offline probe artefact's autotune pick applied.
    [[nodiscard]] core::config::FeatureSettings l0AutotuneFeatures() const;
#endif
    /// Per-HW profile + per-model overlay Layer-2 flags (CUDA only). Must run
    /// before the arch backend is constructed (getenv-owned flags).
    void applyCudaProfile();
    void attachQwen4ExpPleTable();
    /// BatchCapacityProbe estimate + serving-class gate (needs `_backend`).
    void probeBatchCapacity();
    void gateServingClass();

    /// Apply profile/overlay flags that the NVFP4 loader itself consumes
    /// (currently MIMIRMIND_GROUPED_MOE, which selects the expert-bank layout)
    /// BEFORE Nvfp4Loader::load runs — finalizeLoad's Layer-2 block is too late
    /// (the banks are already allocated by then). Uses `_modelIdHint` for the
    /// per-model overlay; explicit env still wins. CUDA-only, no-op otherwise.
    void applyEarlyLoaderProfileFlags();

    /// L0-only downcast helpers for the paths that still reach L0-native
    /// APIs (self-test, KTile-Q8 autotune, CommandQueue / curLenSlot for
    /// CLR record/replay). The paths that call these must first check
    /// `_computeCtx->kind() == LevelZero` — Schicht 4 turned the ctor
    /// factory into a real switch, so `_ops`/`_gmm` are the concrete L0
    /// subclass only when the runtime picked L0.
    ///
    /// Only compiled in L0-enabled builds. HIP-only builds guard their
    /// callers under the same `#ifdef MIMIRMIND_HAVE_L0` and never
    /// reach these declarations.
#ifdef MIMIRMIND_HAVE_L0
    [[nodiscard]] compute::l0::GpuOps& l0Ops() noexcept {
        return static_cast<compute::l0::GpuOps&>(*_ops);
    }
    [[nodiscard]] compute::l0::GpuMatmul& l0Gmm() noexcept {
        return static_cast<compute::l0::GpuMatmul&>(*_gmm);
    }

    /// Guarded downcast of `_computeCtx` to `L0ComputeContext&`. Throws
    /// if the runtime did not pick L0. Backing store for the public
    /// `ctx()` / `allocator()` / `computeContext()` accessors — those
    /// keep the pre-Schicht-4 names but inherit the throw contract.
    [[nodiscard]] ::mimirmind::core::l0::L0ComputeContext& l0ComputeContext();
    [[nodiscard]] const ::mimirmind::core::l0::L0ComputeContext& l0ComputeContext() const;
#endif


    // Held by reference for the whole process lifetime. Provided by main().
    const Config&                              _cfg;
    // Schicht 4 — backend-polymorphic runtime. The concrete subclass is
    // picked at ctor time via `BackendRegistry::autoSelect()` (respecting
    // `MIMIRMIND_BACKEND` env override); today the fallback + primary
    // path is L0. Downstream L0-only accessors (`ctx()`, `allocator()`,
    // `computeContext()`) downcast and throw if the runtime picked a
    // non-L0 backend.
    std::unique_ptr<core::backend::ComputeContext> _computeCtx;
    // M8.H.3: _ops is constructed BEFORE _gmm so GpuMatmul can hold
    // a reference to it (the DP4A dispatch path calls
    // GpuOps::xQuantI8Async to fill the internal Xq/Xscale scratch).
    //
    // Schritt 3c.4: both are held as unique_ptr to the backend-neutral
    // base. Schicht 4 wires up the factory switch on `_computeCtx->kind()`
    // so each pointer holds the matching concrete subclass at runtime.
    // Consumers hit the interface through the base accessors below;
    // L0-only paths (self-test, KTile-Q8 autotune, CLR record/replay
    // via CommandQueue) go through the private `l0Ops()` / `l0Gmm()`
    // static_cast helpers, gated on `_computeCtx->kind() == LevelZero`.
    std::unique_ptr<compute::ComputeOps>           _ops;
    std::unique_ptr<compute::ComputeMatmul>        _gmm;

#ifdef MIMIRMIND_HAVE_CUDA
    // M-Q3N.5 K4: CUDA-graph decode capture. Captured once (step 2), then
    // replayed per token; curLen flows through the device slot updated
    // outside the graph. Declared after _ops/_gmm so it destructs first,
    // while the CUDA context/stream it references is still alive. Sticky
    // disable flag once a capture attempt fails (fall back to immediate).
    core::cuda::CudaGraph _cudaDecodeGraph;
    bool                  _cudaGraphDisabled{false};
#endif
    // M8.K.0: diagnostic per-op timer. Constructed after `_ops` so it
    // can hold a reference to the L0 CommandQueue. Only populated when
    // the runtime picked L0 (HIP path leaves the optional empty — its
    // per-op timing would need a HIP-stream-event equivalent that
    // hasn't been wired). Off by default even on L0; opt in via
    // `diagnostics.traceOpTimes: true` in config.json.
    std::optional<OpProfiler>          _opProfiler;
    compute::Sampler                   _sampler{};

    /// Cached softcap injected into every Sampler::sample call from
    /// sampleNext, and queried by SpeculativeDecoder for its inline
    /// verify path. Zero until `finalizeLoad()` runs.
    float                              _finalLogitSoftcap{0.0F};

    core::gguf::GgufReader                  _reader;
    model::LlmConfig                   _config;
    std::string                        _modelIdHint;  // per-load, for the profile overlay
    std::vector<std::string>           _runePaths;    ///< 7.1 Futhark, per-load
    /// 7.1: base identity the Runes are bound to, set by each load path
    /// (GGUF tensorFingerprint / NVFP4 shard-set fingerprint). Empty for
    /// Munin-attached loads, whose weights are shared and never patched.
    std::string                        _runeBaseFingerprint;
    model::Tokenizer                   _tokenizer;
    // 7.2.3 shared weight arena. Declared BEFORE `_materializedBf16` /
    // `_weights` so it is destroyed AFTER every buffer that lives in it; the
    // host registration and the exporter are destroyed before the arena.
    std::optional<SharedWeightsExport>              _sharedExport;
    std::unique_ptr<core::ipc::SharedWeightArena>   _weightArena;
    std::unique_ptr<void, void (*)(void*)>          _arenaHostReg{nullptr, nullptr};
    std::unique_ptr<core::ipc::WeightArenaExporter> _arenaExporter;
    bool                                            _weightsReadOnly{false};
    bool                                            _runesTouchedBase{false};
#ifdef MIMIRMIND_HAVE_CUDA
    // NVFP4 load path (loadModelNvfp4). `_materializedBf16` owns the BF16
    // device buffers that `_weights` points into, so it is declared BEFORE
    // `_weights` — it must destruct AFTER it. `_nvfp4Model` (the packed NVFP4
    // uploads) is freed inside loadModelNvfp4 once materialization is done.
    std::unique_ptr<runtime::nvfp4::NvFp4Model>          _nvfp4Model;
    std::vector<runtime::nvfp4::MaterializedTensor>      _materializedBf16;
#endif
    std::optional<core::gguf::WeightsMap>       _weights;
    std::unique_ptr<model::FusedQkvWeights> _fusedQkv;
    std::unique_ptr<arch::ArchBackend>      _backend;
    bool                               _modelLoaded{false};
    std::string                        _pleCheckpointDir;  ///< 5.27 I-4: qwen4_exp PLE mmap dir

    // --- Persistent inference state (M9.1 prefix cache) -----------------
    // KvCache + BlockBuffers + scratch buffers stay around across
    // generate() calls so the second call into a conversation can reuse
    // the KV state for the matching prefix. _cachedTokens mirrors what
    // sits in the cache so the next generate() can compute the LCP.
    std::unique_ptr<KvCache>           _kvCache;
    std::optional<BlockBuffers>        _blockBuffers;
    // Per-sequence GatedDeltaNet recurrent state (hybrid-recurrent models
    // only). Allocated once beside _kvCache; persists across forward calls
    // and BlockBuffers reallocations. Its pointers are bound into
    // _blockBuffers after each scratch (re)allocation.
    std::unique_ptr<SsmState>          _ssmState;

    // --- 5.28.1.1 GDN prefix-cache checkpoint (single-session) ----------
    // A single end-of-prefill snapshot of the recurrent SSM + rolling conv
    // state, captured after each completed generate() at position
    // _cachedTokens.size(). On a PURE-CONTINUATION follow-up (the new prompt
    // extends the whole cached sequence) it is restored before prefill so the
    // GDN prefix is reused instead of replayed from a zeroed state — the reuse
    // the cross-request-contamination off-switch otherwise forbids. Reuse is
    // bit-exact for the recurrence (roadmap 5.28.1.0 gate), so no
    // contamination. Any non-continuation match falls back to lcp=0 (full
    // replay); interior checkpoints for lcp<cached-length are Inc 3. Opt-in
    // via capability MIMIRMIND_GDN_PREFIX_CKPT (server decides; env for A/B).
    compute::ComputeBuffer             _ssmSnapState;     // mirror of _ssmState state slab
    compute::ComputeBuffer             _ssmSnapConv;      // mirror of _ssmState conv slab
    bool                               _ssmSnapValid{false};
    std::size_t                        _ssmSnapTokens{0}; // capture position
    int                                _gdnPrefixCkpt{-1};// -1 unresolved, 0 off, 1 on

    /// Resolve (once, from MIMIRMIND_GDN_PREFIX_CKPT) and return whether the
    /// GDN prefix-cache checkpoint capability is enabled. Default OFF.
    bool gdnPrefixCkptEnabled();

    // --- M-Cuda.MTP — native multi-token-prediction draft decoder ------
    // The MTP scratch (private nextn KV cache, per-step buffers, GatedDeltaNet
    // rollback snapshot) + the draft/verify/accept loop live in
    // engine::MtpDecoder. Constructed lazily by generateMtp on first use;
    // reaches back into this engine (forwardVerify / commitVerified / weights /
    // backend / KV+SSM state) as a friend.
    std::unique_ptr<engine::MtpDecoder> _mtpDecoder;

    // --- M-Cuda.DFlash — block-diffusion draft decoder (Phase 3.4) ------
    // The DFlash drafter (external DFlashDraftModel + runner), tap sinks, and
    // the draft/verify/accept loop live in engine::DFlashDecoder. Constructed
    // lazily by generateDflash on first use; a friend like MtpDecoder.
    std::unique_ptr<engine::DFlashDecoder> _dflashDecoder;

    // --- M-Cuda.Batch — batched / continuous-batch decode substrate ----
    // The batched-generation harnesses (generateBatch / generateServingParity)
    // and the persistent per-slot continuous-batch state (ensureServingState /
    // stepServing) live in engine::ServingSession, which owns the ServingState.
    // Constructed lazily on the first serving call.
    std::unique_ptr<engine::ServingSession> _servingSession;

    // --- M-Startup.CapacityProbe ---------------------------------------
    // Populated in finalizeLoad() once weights are on the device.
    // Exposed via `batchCapacity()`; drives `_servingClassEnabled` via
    // the ServingSettings config-gate (Auto/Force/Disable).
    runtime::serving::BatchCapacityEstimate _batchCapacity{};
    bool                                    _servingClassEnabled{false};

    compute::ComputeBuffer             _xBufH;
    /// 7.3 Rune Steer overlay: host vectors from Futhark (summed per block),
    /// then device copies owned here for the backend's lifetime.
    std::map<std::uint32_t, std::vector<float>> _runeSteerHost;
    std::vector<compute::ComputeBuffer>         _runeSteerDev;
    /// 7.11 Rune projection / conditional steers (kept on the host so a Hugin
    /// preview set can be layered on top and removed again).
    std::vector<core::rune::RuneCondSteer>      _runeCondSteers;
    std::vector<compute::ComputeBuffer>         _runeCondDev;
    std::size_t                                 _previewCondOffset{0};
    /// 7.3 Rune expert disable: keep masks from Futhark (ANDed per block),
    /// then device router biases owned here for the backend's lifetime.
    std::map<std::uint32_t, std::vector<std::uint8_t>> _runeMaskHost;
    std::vector<compute::ComputeBuffer>                 _runeMaskDev;
    /// 7.4.3 Rune LowRank (LoRA) overlays: host factors from Futhark, then
    /// device copies owned here for the backend's lifetime.
    std::vector<core::rune::RuneLowRank>                _runeLowRankHost;
    std::vector<compute::ComputeBuffer>                 _runeLowRankDev;
    compute::ComputeBuffer             _normFinalH;
    compute::ComputeBuffer             _logitsH;
    compute::ComputeBuffer             _logitsScH;
    // Plain host scratch that mirrors _logitsH for the CPU-side
    // sampler pass. See sampleNext + ComputeOps::readbackToHost.
    std::vector<float>                 _logitsHostScratch;
    std::size_t                        _maxContextTokens{8192}; // see setMaxContextTokens
    KvDtype                            _kvDtype{KvDtype::F32};    // see setKvDtype
    std::optional<KvDtype>             _servingKvDtypeOverride{}; // see setServingKvDtype
    std::size_t                        _cacheMaxT    {0};   // max prompt-chunk scratch was sized for
    std::size_t                        _cacheVocabLm {0};   // lm-head vocab the logits buf fits
    std::vector<std::int32_t>          _cachedTokens;

    // --- Multi-entry prefix cache (RAG: keep N prefixes warm) -----------
    // The single active slot above (_kvCache + _cachedTokens) reuses the
    // LAST request's prefix; any foreign request in between evicts it (a
    // measured 26x prefill win on the NUC that a single interleaved request
    // throws away). These extra backup slots keep the N most-recently-distinct
    // prefixes warm so interleaved conversations each hit their own cached
    // prefix. Selection is an O(1) pointer swap of the best-LCP slot into the
    // active _kvCache — NO KV data is copied. Opt-in via
    // MIMIRMIND_PREFIX_CACHE_SLOTS (N>1); default 1 keeps the single-slot
    // behaviour + memory. Pure-attention only — SSM/GDN backends force lcp=0
    // and are never multi-slotted.
    struct PrefixSlot {
        std::unique_ptr<KvCache>  cache;
        std::vector<std::int32_t> tokens;
        std::uint64_t             lastUsed{0};
    };
    std::vector<PrefixSlot>            _prefixBackups;   // N-1 inactive slots
    std::size_t                       _prefixSlots{1};   // total slots incl. active
    std::uint64_t                     _prefixTick{0};
    std::uint64_t                     _activeLastUsed{0};// recency of the active slot

    /// Multi-entry prefix cache: swap the backup slot whose cached tokens
    /// share the longest prefix with `promptIds` into the active _kvCache /
    /// _cachedTokens (O(1) pointer swap). No-op when only one slot exists or
    /// the backend needs SSM scratch. Called at the top of generate() before
    /// the LCP truncate.
    void selectPrefixSlot(std::span<const std::int32_t> promptIds);

    // Optional non-owning thermal guard. Engine consults it once before
    // prefill (admission) and every few decode tokens (pacing).
    ThermalGuard*                      _thermalGuard{nullptr};
    // Optional non-owning power monitor. Engine snapshots counters
    // around each generate() call to populate GenerateStats.packageJoules.
    PowerMonitor*                      _powerMonitor{nullptr};
    // Optional non-owning GPU clock governor + system monitor for
    // dynamic iGPU frequency control during decode.
    GpuClockGovernor*                  _gpuGovernor{nullptr};
    SystemMonitor*                     _governorMonitor{nullptr};
    // Optional non-owning perf-regression detector. Fed per decode
    // token; consulted from /v1/system/status.
    PerfRegressionDetector*            _perfDetector{nullptr};
    // Optional non-owning fan controller. When present, generate()
    // boosts the fan on entry and releases to auto on exit — proactive
    // cooling for sustained-decode headroom.
    FanController*                     _fanController{nullptr};

    // One-shot block-0 trace. Default off so production serve mode is
    // quiet; enable via `diagnostics.traceBlock0: true` when bringing
    // up a new architecture handler. Flips to false after the first
    // call so even an enabled trace only fires once per process.
    bool                               _traceBlock0{false};

    // Per-decode-token telemetry. When `diagnostics.traceDecodeFile`
    // is a non-empty path, the engine opens an NDJSON sink at startup
    // and writes one line per decoded token: {tok, wall_ms, cap_mhz,
    // pkg_c}. Used to diagnose perf regressions (M5f.5 postmortem
    // motivated this) and to validate optimizations after the fact
    // instead of guessing. nullptr when unset — zero overhead in
    // production.
    std::FILE*                         _decodeTrace{nullptr};
};

} // namespace mimirmind::runtime