// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "compute/Sampling.hpp"
#include "runtime/TokenLogprobs.hpp"
#include "runtime/serving/KvTokenBudget.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace mimirmind::runtime {
class InferenceEngine;
}
namespace mimirmind::model { class ToolCallConstraint; }  // 8.19.13.2

namespace mimirmind::runtime::serving {

/**
 * Thrown (via `ServingRequest::overloaded`) when the batcher rejects a submit
 * because the in-flight bound is reached. The HTTP layer maps this to a 503
 * (retryable overload) rather than a 500 (server bug).
 */
struct ServingOverloadedError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/**
 * Thrown (via `ServingRequest::tenantQuotaExceeded`) when the batcher rejects a
 * submit because the requesting tenant already holds its per-tenant in-flight
 * quota — while the server as a whole may still have spare capacity. Distinct
 * from `ServingOverloadedError` so the HTTP layer can map it to 429 (rate limit
 * scoped to the caller) rather than 503 (whole-server overload).
 */
struct ServingTenantQuotaError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/**
 * A single in-flight serving request. Shared between the submitting HTTP
 * thread and the batcher worker: the worker appends generated token ids
 * under `mtx` and signals `cv`; the HTTP thread waits on `cv` to block for
 * completion or to stream tokens as they arrive.
 *
 * M-Cuda.Batch D2e.2.
 */
struct ServingRequest {
    std::mutex               mtx;
    std::condition_variable  cv;
    std::vector<std::int32_t> tokens;    // generated ids, appended by worker
    // 8.19.14 part B — parallel to `tokens` (same index, appended under the
    // same lock). Populated only when the request asked for logprobs
    // (SamplingParams::logprobsTopN >= 0); otherwise entries stay
    // captured=false and the handler omits the logprobs field. May be empty
    // for requests that never enabled logprobs.
    std::vector<TokenLogprobs> logprobs;
    bool                     done{false};
    bool                     cancelled{false};
    bool                     overloaded{false};  // rejected: in-flight bound hit
    bool                     tenantQuotaExceeded{false}; // rejected: per-tenant cap
    std::string              error;      // non-empty => request failed
    // Owning tenant label (API-key tenantId; empty when auth is off). Set at
    // submit() and immutable thereafter, so the worker and the per-tenant
    // admission scan can read it without extra synchronisation beyond `_mtx`.
    std::string              tenantId;

    // Prefill telemetry, set ONCE by the batcher when the slot finishes prefill
    // (i.e. the first token is produced), under `mtx`. `cachedTokens` = prompt
    // tokens served from a warm-slot / prefix-cache hit (their prefill is
    // skipped); `prefilledTokens` = promptTokens - cachedTokens actually ran the
    // transformer; `prefillMs` = admission -> first token wall time. Lets the
    // serving path report the same prefill/cache detail the single-session path
    // already does (usage.prompt_tokens_details.cached_tokens + prefill_done SSE).
    std::size_t              promptTokens{0};
    std::size_t              cachedTokens{0};
    std::size_t              prefilledTokens{0};
    double                   prefillMs{0.0};
    bool                     prefillSet{false};

    /// Block until the request completes; returns the full token stream.
    /// On failure the stream may be partial and `error` is set.
    std::vector<std::int32_t> waitAll();

    /// Streaming: wait until token index `next` is available or the request
    /// finishes. Returns true and writes `out` if a token at `next` exists;
    /// returns false when the request is done and no token `next` remains.
    bool waitToken(std::size_t next, std::int32_t& out);
};

/**
 * Continuous-batching serving loop — Sub-Step D2e.2 of M-Cuda.Batch.
 *
 * Owns a single worker thread that drives `InferenceEngine::stepServing`
 * over a fixed set of `maxBatch` physical slots. HTTP threads `submit()`
 * prompts asynchronously; the worker admits waiting prompts into free slots
 * (lowest index first, so the active set stays a tight prefix), steps every
 * active slot ONE token per iteration — at the slot's OWN position, so a
 * freshly admitted prompt prefills at position 0 while others decode at
 * position 500 in the SAME batched forward — and frees a slot the moment its
 * request hits EOS / a stop id / its token budget.
 *
 * v1 uses token-by-token prefill (one prompt token per slot per iteration):
 * correct and genuinely continuous. Chunked multi-token prefill is a later
 * optimization (needs a var-length attention kernel).
 *
 * CUDA + qwen35moe only (the engine's stepServing throws otherwise).
 */
class ContinuousBatcher {
public:
    /// `engine` must outlive the batcher. `maxBatch` physical slots,
    /// `maxContext` tokens (prompt + generated) per slot. `eosId` ends a
    /// request when generated (pass negative to disable the implicit EOS
    /// stop). The serving state is built eagerly here.
    /// `maxInflight` bounds the total accepted-but-unfinished requests
    /// (running slots + waiting queue). Beyond it, `submit()` rejects with
    /// `ServingRequest::overloaded` so the HTTP layer sheds load with a 503
    /// instead of growing an unbounded queue. Clamped up to `maxBatch` so the
    /// bound can never sit below the running capacity.
    /// `maxInflightPerTenant` optionally caps the accepted-but-unfinished
    /// requests a SINGLE tenant (API-key `tenantId`) may hold at once, so no
    /// one caller can monopolise the whole `maxInflight` budget and starve
    /// co-tenants. 0 disables per-tenant limiting (any tenant may use the whole
    /// global budget). Requests with an empty tenant label (auth off) are never
    /// per-tenant limited. A submit over the per-tenant cap is rejected via
    /// `ServingRequest::tenantQuotaExceeded` (HTTP 429), distinct from the
    /// whole-server overload (HTTP 503).
    ContinuousBatcher(InferenceEngine& engine, std::size_t maxBatch,
                      std::size_t maxContext, std::int32_t eosId,
                      std::size_t maxInflight,
                      std::size_t maxInflightPerTenant = 0);
    ~ContinuousBatcher();

    ContinuousBatcher(const ContinuousBatcher&)            = delete;
    ContinuousBatcher& operator=(const ContinuousBatcher&) = delete;
    ContinuousBatcher(ContinuousBatcher&&)                 = delete;
    ContinuousBatcher& operator=(ContinuousBatcher&&)      = delete;

    /// Enqueue a request. `prompt` must be non-empty; `maxNew` caps the
    /// generated tokens; `stopIds` are extra single-token stops (checked in
    /// addition to the ctor eosId). Returns immediately with a handle the
    /// caller waits/streams on. Thread-safe.
    /// `tenantId` is the owning API-key tenant (empty when auth is off); it
    /// feeds the optional per-tenant admission cap and is stored on the returned
    /// handle. A per-tenant-quota rejection sets `tenantQuotaExceeded` on the
    /// handle (mapped to 429) rather than `overloaded` (503).
    /// `sampling` (8.19.5) carries the request's temperature/top_p/top_k/seed
    /// into the slot at admission; the default is greedy argmax, matching the
    /// pre-sampling behaviour.
    std::shared_ptr<ServingRequest> submit(
        std::vector<std::int32_t> prompt,
        std::size_t               maxNew,
        std::vector<std::int32_t> stopIds,
        std::string               tenantId   = {},
        compute::SamplingParams   sampling   = {},
        std::shared_ptr<model::ToolCallConstraint> constraint = nullptr,
        std::string               cacheScope = {});

    /// Request early termination (e.g. the streaming client disconnected).
    /// The worker retires the request at the next iteration and frees its
    /// slot; already-produced tokens stay in the handle. Idempotent.
    void cancel(const std::shared_ptr<ServingRequest>& req);

    /// 5.34.15 — drop every warm-resident slot before the next admission (their
    /// KV was computed under the current weights). Called after a runtime
    /// weight change (7.7 rune apply/rollback). Thread-safe, non-blocking; the
    /// worker applies it at the start of its next admission pass.
    void invalidatePrefixReuse() noexcept;

    [[nodiscard]] std::size_t maxBatch()   const noexcept { return _maxBatch; }
    [[nodiscard]] std::size_t maxContext() const noexcept { return _maxContext; }
    [[nodiscard]] std::size_t maxInflight() const noexcept { return _maxInflight; }
    [[nodiscard]] std::size_t maxInflightPerTenant() const noexcept {
        return _maxInflightPerTenant;
    }

    /// Current accepted-but-unfinished requests (running slots + waiting).
    /// Thread-safe. A cheap pre-admission proxy for the HTTP layer to shed a
    /// streaming request with a clean 503 before it commits to an SSE body;
    /// `submit()` remains the authoritative hard cap.
    [[nodiscard]] std::size_t inflight() const;
    [[nodiscard]] bool        atCapacity() const { return inflight() >= _maxInflight; }

    /// 8.20 metrics gauges: occupied serving slots (running decoders) and the
    /// waiting-queue depth, split out of the combined `inflight()`. Thread-safe.
    [[nodiscard]] std::size_t activeSlots() const;
    [[nodiscard]] std::size_t queueDepth() const;

    /// 8.20.3 metrics gauge: KV tokens held by occupied slots — the sum of each
    /// running decoder's current sequence length (`Slot::pos`, i.e. the filled
    /// KV positions). Live KV-pool occupancy vs the up-front capacity reported
    /// by the memory telemetry. Thread-safe.
    [[nodiscard]] std::size_t kvTokensInUse() const;

    /// Accepted-but-unfinished requests currently owned by `tenantId` (running
    /// slots + waiting queue). Thread-safe. Returns 0 for an empty tenant label.
    [[nodiscard]] std::size_t inflightForTenant(std::string_view tenantId) const;

    /// Cheap pre-admission proxy mirroring `atCapacity()` but scoped to one
    /// tenant, so the HTTP layer can shed a per-tenant-quota request with a
    /// clean 429 before committing to an SSE body. Always false when per-tenant
    /// limiting is disabled (`_maxInflightPerTenant == 0`) or the tenant label
    /// is empty; `submit()` remains the authoritative hard cap for the race.
    [[nodiscard]] bool atCapacityForTenant(std::string_view tenantId) const;

private:
    struct Pending {
        std::shared_ptr<ServingRequest> req;
        std::vector<std::int32_t>       prompt;
        std::size_t                     maxNew{0};
        std::vector<std::int32_t>       stopIds;
        compute::SamplingParams         sampling{};  // 8.19.5, set at submit()
        std::shared_ptr<model::ToolCallConstraint> constraint;  // 8.19.13.2
        // 5.34.15 — id of the rune set the request runs under (0 = base model).
        // Part of the warm-slot match key: KV computed under one rune set is
        // never reused for another. Set per account once 7.19.2 lands.
        std::uint64_t                   runeSet{0};
        // 5.34.15 — customer isolation scope (GenerateParams::cacheScope).
        // Part of the warm-slot match key: no KV reuse across customers.
        std::string                     cacheScope;
    };

    struct Slot {
        bool                            occupied{false};
        std::shared_ptr<ServingRequest> req;
        std::vector<std::int32_t>       prompt;
        std::size_t                     promptLen{0};
        std::size_t                     pos{0};       // next input index / position
        std::int32_t                    lastTok{0};
        std::size_t                     maxNew{0};
        std::size_t                     produced{0};  // generated tokens so far
        std::vector<std::int32_t>       stopIds;
        // 5.21-III true mixed step: how many prompt tokens have been prefilled so
        // far (chunk by chunk, interleaved with other slots' decode). == promptLen
        // means the slot is fully prefilled and now decoding. Only used when
        // `_mixedStep` (else prefill is eager and this stays 0).
        std::size_t                     prefillPos{0};
        // 5.21.21 decode-interleaved eager prefill: the slot was admitted for
        // eager (dedicated-forward) prefill and has not finished it yet. While
        // pending, `pos` is the number of prompt tokens already ingested; the
        // worker runs at most a token budget of chunks per iteration while other
        // slots decode, and the decode step feeds the slot its next prompt token
        // (prompt[pos] at pos) so it never needs a freeze mask.
        bool                            pendingPrefill{false};
        // A discarded sample was drawn for this slot (prompt-feeding decode row
        // or an unfinished in-band chunk). Sampling draws advance the grammar
        // constraint + penalty window, so the slot's sampling state is re-applied
        // from `sampling`/`constraint` before its first real token.
        bool                            samplingDirty{false};
        compute::SamplingParams         sampling{};
        std::shared_ptr<model::ToolCallConstraint> constraint;

        // 5.28.1.2.a — GDN warm-slot session affinity (opt-in, SSM backends).
        // On clean completion the slot is kept RESIDENT (occupied stays false so
        // it is admissible, but its KV rows + SSM sub-slab + fed-token history
        // survive) so a pure-continuation follow-up can resume from lcp instead
        // of re-prefilling the whole prompt. `residentTokens` is the exact
        // sequence whose KV+SSM are committed (== positions [0, size)); a new
        // prompt that has residentTokens as a strict prefix reuses this slot.
        bool                            resident{false};
        std::vector<std::int32_t>       residentTokens;
        std::uint64_t                   residentTick{0};   // LRU recency
        std::uint64_t                   runeSet{0};        // 5.34.15, see Pending
        std::string                     cacheScope;        // 5.34.15, see Pending
        // Where this slot's prefill begins: 0 for a cold admit; the matched lcp
        // for a warm continuation reuse (so prefillSlot skips [0,lcp), keeps the
        // resident KV+SSM, and does NOT re-zero the recurrence).
        std::size_t                     prefillStart{0};
        // 5.28.1.2.b — if this slot was admitted via a CROSS-SLOT prefix-store
        // HIT, the pinned store entry it restored from (0 = none). Released back
        // to the store on retire so LRU eviction can reclaim it.
        std::uint64_t                   xslotPayload{0};
        // Admission timestamp — used to report the request's prefill wall time
        // (admission -> first token) in ServingRequest::prefillMs.
        std::chrono::steady_clock::time_point admitAt{};

        // 5.30.1 thinking-token-budget. thinkOpen: the slot is generating inside
        // a pre-opened <think> block (enable_thinking:true) that has not been
        // closed yet. reasoningTokens: generated tokens since the block opened.
        // When reasoningTokens hits _thinkBudget the slot enters `forcing`: it
        // emits the fixed transition sequence _thinkForceSeq (a short "answer now"
        // message + </think> + newlines, vLLM-style) one token per step, then the
        // model generates the answer. forceIdx is the cursor into that sequence.
        // Inert when _thinkBudget==0 (thinkOpen stays false).
        bool                            thinkOpen{false};
        std::size_t                     reasoningTokens{0};
        bool                            forcing{false};
        std::size_t                     forceIdx{0};
    };

    void workerLoop();

    /// workerLoop admission passes, extracted verbatim. Each runs UNDER the
    /// caller's _mtx lock (workerLoop holds it) and shares the per-iteration
    /// `admitted` counter + `toPrefill` list by reference, exactly as the inlined
    /// passes did. Warm/cross self-guard on _warmSlot/_xslot. admitColdSlots also
    /// takes the pressure-gate decision (eager-prefill vs in-band mixed prefill).
    void admitWarmSlots(std::size_t& admitted,
                        std::vector<std::size_t>& toPrefill);
    void admitCrossSlots(std::size_t& admitted,
                         std::vector<std::size_t>& toPrefill);
    void admitColdSlots(std::size_t& admitted,
                        std::vector<std::size_t>& toPrefill,
                        bool prefillPressure);

    [[nodiscard]] bool isStop(std::int32_t tok, const Slot& s) const;

    /// 5.30.1 — set the slot's thinking-budget state at admission by inspecting
    /// the prompt: an open <think> block (its last <think> token id after the
    /// last </think>) means enable_thinking:true pre-opened reasoning. No-op when
    /// the budget is disabled or the model has no <think>/</think> tokens.
    void initThinkState(Slot& s) const;

    /// 5.30.1 — thinking-token-budget enforcement, called once per generated
    /// token. While the slot is inside an open <think> block: a natural </think>
    /// closes it; otherwise the reasoning token is counted and, once the budget is
    /// reached, the slot enters `forcing` and `tok` is REWRITTEN over successive
    /// calls to each token of _thinkForceSeq (concluding message + </think> +
    /// newlines, vLLM-style), after which the model generates the answer. No-op
    /// when thinkOpen is false (budget disabled or block already closed).
    /// Worker-thread only.
    void applyThinkBudget(Slot& s, std::int32_t& tok) const;

    /// 5.28.1.2.a — retire a slot whose request has ended. `keepWarm` keeps it
    /// RESIDENT (KV+SSM+residentTokens survive) for continuation reuse; false
    /// wipes it cold (next admit re-zeros via seqStart). Warm retention only
    /// takes effect when the capability is on and residentTokens is non-empty
    /// (i.e. the slot was eager-prefilled). Caller MUST hold `_mtx`.
    void retireSlot(std::size_t slot, bool keepWarm);

    /// 5.28.8 — unpin the cross-slot store entry this slot restored from, if
    /// any. EVERY path that ends a request on a slot (retire, failure, cancel,
    /// stop, shutdown) and every re-admit must call it: a pin left behind keeps
    /// the entry's refcount above zero forever, so neither the entry cap nor the
    /// byte budget can ever evict it. Worker-thread only.
    void releaseXslotPin(Slot& s);

    /// 5.34.35 — KV-token budget. initKvBudget() runs once in the ctor, right
    /// after ensureServingState(), with the device free bytes measured before
    /// it: the budget is only enabled when the serving KV is lazily backed
    /// (free memory did not drop by the reservation) and slots x maxContext
    /// would not fit. kvNeed() = rows a request may write (prompt + maxNew).
    /// endSlotKv() must run on EVERY path that ends a request on a slot, next
    /// to releaseXslotPin(), so the budget learns the rows it really wrote.
    void initKvBudget(std::size_t freeBeforeBytes);

    /// 5.21.29 — shared paged KV block pool (InferenceEngine::servingSharedKv).
    /// reserveSlotKvForAdmit backs [0, need) of `slot` with blocks before a
    /// request is admitted into it, evicting least-recently-used warm-resident
    /// slots (other than `slot`) when the pool is short; false = the request
    /// waits. reclaimIdleKv returns the blocks of idle non-resident slots
    /// (covers every error / cancel path that drops a slot without retireSlot).
    /// evictResidentKv turns a warm-resident slot cold and frees its blocks.
    /// No-ops on the static pool and the slab. Worker thread, `_mtx` held.
    [[nodiscard]] bool reserveSlotKvForAdmit(std::size_t slot, std::size_t need);
    void reclaimIdleKv();
    /// 5.21.30 — compact placement. A decode step runs every row of the slot
    /// prefix [0, highest occupied], idle holes included (and their dummy rows
    /// still route through the MoE experts), so a request admitted behind warm
    /// slots slows every live stream. Returns the slot the request should use:
    /// the lowest free slot below `chosen`, after exchanging the two idle slots
    /// (KV block rows + checkpoint ring + batcher state, no copy), else
    /// `chosen`. Shared KV pool only; MIMIRMIND_SLOT_COMPACT=0 disables it.
    [[nodiscard]] std::size_t compactSlot(std::size_t chosen);
    /// 5.21.31 — condense after a retire (vLLM InputBatch.condense): while a
    /// hole sits below the highest live slot, move that slot's request down
    /// into the lowest hole, so the decode prefix shrinks to the live count.
    /// Only slots that are decoding move (no pending or in-band prefill, not
    /// admitted this iteration: `busy`). Shared KV pool only;
    /// MIMIRMIND_SLOT_CONDENSE=0 disables it.
    void condenseLiveSlots(const std::vector<std::size_t>& busy);
    void evictResidentKv(std::size_t slot);
    [[nodiscard]] std::size_t kvNeed(std::size_t promptLen,
                                     std::size_t maxNew) const noexcept;
    void endSlotKv(Slot& s);

    /// 5.28.1.2.a — find a RESIDENT (warm, unoccupied) slot whose residentTokens
    /// are a STRICT prefix of `prompt` (pure continuation, >=1 new token). Prefers
    /// the longest match, then most-recently-used. Returns the slot index or
    /// SIZE_MAX. Caller MUST hold `_mtx`. No-op unless `_warmSlot`.
    /// Returns the resident slot to reuse (SIZE_MAX if none) and, via
    /// `outReusePos`, the interior-checkpoint token position to resume from
    /// (0 when no slot matches). See the .cpp for the largest-checkpoint<=LCP rule.
    /// 5.34.15.1 — isolation key for the GDN cross-slot prefix store: customer
    /// scope + rune set. An image is restored only for a request of the same key.
    [[nodiscard]] static std::string reuseScope(std::string_view cacheScope,
                                                std::uint64_t runeSet);
    [[nodiscard]] std::string slotReuseScope(std::size_t slot) const;

    /// 5.34.15: only slots resident under the same `runeSet` AND the same
    /// customer `cacheScope` match.
    [[nodiscard]] std::size_t findWarmSlot(std::span<const std::int32_t> prompt,
                                           std::uint64_t runeSet,
                                           std::string_view cacheScope,
                                           std::size_t& outReusePos) const;

    /// 5.28.1.3 LRU-preserve — pick a free slot for a cold admit: lowest
    /// non-resident free slot, else the least-recently-used resident free slot
    /// (evict under pressure only), else SIZE_MAX. Caller MUST hold `_mtx`.
    [[nodiscard]] std::size_t pickColdSlot() const;

    /// Count `tenantId`'s accepted-but-unfinished requests (waiting queue +
    /// occupied slots). Caller MUST hold `_mtx`. Returns 0 for an empty label.
    [[nodiscard]] std::size_t countTenantLocked(std::string_view tenantId) const;

    /// Increment A — prefill a just-admitted slot's whole prompt as chunked
    /// T>1 forwards (see InferenceEngine::prefillSlot), then move it into
    /// decode state at pos == promptLen with its first generated token
    /// pushed. Runs the GPU work without holding `_mtx`. A prefill failure
    /// fails only that request. Only called when `_prefillChunk > 0`.
    void prefillSlotAdmitted(std::size_t slot);

    /// 5.21-III MULTI-SLOT — prefill a CONTIGUOUS run of just-admitted slots
    /// (`run` sorted ascending, run[k]==run[0]+k) by batching their prompts
    /// into ragged `prefillSlotsBatched` forwards (packed up to `_prefillMaxRows`
    /// tokens/forward), then committing each into decode. A slot whose prompt
    /// exceeds the per-forward budget falls back to single-slot chunked prefill.
    /// Runs the GPU work without holding `_mtx`. Only called when
    /// `_mixedBatchPrefill` is on. A prefill failure fails only the involved
    /// requests, leaving the rest of the batch's slots retired cleanly.
    void prefillSlotRunBatched(std::span<const std::size_t> run);

    /// 5.21.21 — advance a PENDING eager-prefill slot by at most `budget` prompt
    /// tokens (chunks <= _prefillChunk, aligned to _prefillChunk boundaries so
    /// SSM checkpoints / the cross-slot snapshot land where the one-shot path puts
    /// them). Commits the slot when its prompt is complete. Runs the GPU work
    /// without `_mtx`. Returns the number of tokens ingested.
    std::size_t advanceSlotPrefill(std::size_t slot, std::size_t budget);

    /// 5.21.21 — run this iteration's eager prefill work for all pending slots.
    /// With decoders running, the work is capped at `_interleaveTokens` so the
    /// decode step that follows is never delayed by more than one budget;
    /// without decoders the whole backlog is prefilled (pre-5.21.21 behaviour).
    void runPendingPrefills();

    /// 5.21.21 — vLLM-style fold: ONE ragged forward carrying every decode
    /// token plus the budgeted prefill chunk(s) of the pending eager slots.
    /// Returns false without doing anything unless pending and decoding slots
    /// coexist (no in-band prefill). Runs the forward without `_mtx`.
    bool runFoldStep();

    /// 5.21.21 — warm checkpoint / cross-slot snapshot for a pending slot whose
    /// live state sits at `pos` (same rules as the one-shot chunk loop).
    void checkpointPendingSlot(std::size_t slot, std::size_t pos,
                               const std::vector<std::int32_t>& prompt);

    /// 5.21.21 — re-apply the slot's request sampling params + tool constraint
    /// (fresh RNG, penalty window = prompt tail, grammar reset) so discarded
    /// draws never leak into its first real token. Caller must NOT hold `_mtx`.
    void resetSlotSampling(std::size_t slot);

    /// Commit a freshly-prefilled slot into decode state at pos == promptLen
    /// with its first generated token `firstTok` pushed (stop-condition checks
    /// included). Caller must NOT hold `_mtx`. Shared by the single-slot and
    /// multi-slot prefill paths.
    void commitPrefilledSlot(std::size_t slot,
                             const std::shared_ptr<ServingRequest>& req,
                             std::int32_t firstTok,
                             TokenLogprobs firstLp = {});

    /// 5.21-III TRUE MIXED STEP — one ragged forward over the active prefix
    /// [0,nActive) folding each slot's next PREFILL chunk (seqT>1) OR its DECODE
    /// token (seqT=1) into the same `runVarlenPrefill` call (vLLM-style prefill
    /// riding along with decode). Advances prefill positions, distributes decode
    /// tokens, retires finished requests. Runs the GPU forward without `_mtx`.
    /// Returns true if a slot was freed (submitters should be woken). Only called
    /// when `_mixedStep` is on and at least one slot is still prefilling.
    bool runMixedStep();

    InferenceEngine& _engine;
    std::size_t      _maxBatch;
    std::size_t      _maxContext;
    std::int32_t     _eosId;
    std::size_t      _maxInflight;
    // Per-tenant accepted-but-unfinished cap; 0 => per-tenant limiting off.
    std::size_t      _maxInflightPerTenant;
    // Chunked-prefill chunk size C (InferenceEngine::servingPrefillChunk());
    // 0 => disabled, prompts ingest token-by-token via the decode loop.
    std::size_t      _prefillChunk{0};
    // 5.21 Tier 1 (prefill/decode interleave): cap how many waiting requests are
    // admitted+prefilled per worker iteration. Each admitted slot is prefilled
    // to completion (single-slot, batch=1) before the iteration's decode step,
    // so a burst of N concurrent prompts would otherwise prefill all N (serial,
    // batch=1) before any decode runs -> in-flight decode stalls for the whole
    // burst. Capping admission to K per iteration interleaves a batched decode
    // step between prefills so in-flight sequences keep decoding while new ones
    // prefill. 0 => unlimited (legacy: admit all free slots at once).
    // MIMIRMIND_PREFILL_ADMIT_PER_ITER=<K>. Safe (no partial slot ever enters
    // the decode batch); overlap only — does NOT batch the prefills themselves.
    std::size_t      _admitPerIter{0};
    // 5.28.1.2.a — GDN warm-slot session affinity. When on, completed slots are
    // kept resident (KV+SSM+token history) and a pure-continuation follow-up is
    // routed back to its warm slot, resuming from lcp instead of re-prefilling.
    // 5.28.1.4: DEFAULT ON for SSM/GatedDeltaNet backends (both gates passed);
    // opt OUT via MIMIRMIND_GDN_PREFIX_CKPT=0. Set in the ctor. `_warmTick` is the
    // LRU clock, touched only by the worker thread under `_mtx`.
    bool             _warmSlot{false};
    std::uint64_t    _warmTick{0};
    // 5.34.15 — the warm-slot pass runs for pure attention on the slab
    // substrate (Kolibri-1): resume at the LCP itself, no SSM checkpoint.
    // Opt in via MIMIRMIND_ATTN_WARM_SLOT=1 until the GB10 gates pass.
    bool             _attnWarmSlot{false};
    // 5.34.15 — attention warm-slot match floor: a resident slot is reused only
    // for an LCP of at least this many tokens (a shared chat-template head is
    // not worth evicting another conversation's history for). Env
    // MIMIRMIND_ATTN_WARM_MIN_TOKENS, default 256.
    std::size_t      _attnWarmMinTokens{256};
    // 5.34.15 — set by invalidatePrefixReuse(), consumed by the worker.
    std::atomic<bool> _invalidatePrefix{false};
    // 5.28.1.2.b — CROSS-SLOT GDN prefix sharing. When on, a fresh admission can
    // restore a shared prefix (SSM+conv+KV) produced by a now-recycled slot from
    // a global keyed store, prefilling only the divergent tail (the multi-tenant
    // RAG win the same-slot warm path cannot deliver). Cap default OFF; opt in via
    // MIMIRMIND_GDN_XSLOT=1. Set in the ctor (the store lives in ServingSession).
    bool             _xslot{false};
    // 5.34.35 — KV-token budget (disabled unless initKvBudget enables it).
    // Mutated only on the worker thread under _mtx; budgetTokens() and
    // enabled() are fixed after the ctor, so submit() may read them.
    KvTokenBudget    _kvBudget;
    // 5.21.29 shared KV pool: enabled flag, usable tokens (submit-time check,
    // constant after construction) and a once-per-wait log latch.
    bool             _sharedKv{false};
    std::size_t      _sharedKvTokens{0};
    bool             _kvPoolWaitLogged{false};
    bool             _compactSlots{true};   // 5.21.30, shared pool only
    bool             _condenseSlots{true};  // 5.21.31, shared pool only
    bool             _kvWaitLogged{false};
    // 5.21-III MULTI-SLOT — batch newly-admitted slots' prefill into ONE ragged
    // forward (unlike admit-per-iter, this batches the prefill compute itself).
    // MIMIRMIND_PREFILL_MIXED_BATCH=1; default OFF. Needs chunked prefill.
    bool             _mixedBatchPrefill{false};
    // 5.21.21 — decode-interleaved eager prefill. Before, an eagerly-admitted
    // slot (the pressure gate's no-backlog case, warm/cross-slot hits) prefilled
    // its WHOLE prompt before the next decode step: a 16k prompt froze every live
    // stream for 14-47 s. Now, while other slots decode, each iteration ingests
    // at most `_interleaveTokens` prompt tokens (vLLM chunked-prefill token
    // budget, MIMIRMIND_PREFILL_INTERLEAVE_TOKENS, default = _prefillChunk),
    // folded with every decode token into ONE ragged forward (runFoldStep).
    // GB10 qwen3.6 A/B 2026-12-03: 16k TTFT +-0%, decode gap p50 13.8 -> 0.9 s
    // (max = one chunk forward, 2.6 s at 16k context), 2x4x8k +4% wall, 3x4x2k
    // with 8 decoders +33% wall (budget serialises small prompts). Set in the
    // ctor: DEFAULT ON where the fold is available (ragged substrate), opt-in
    // elsewhere (the separate-decode-step fallback costs +43-50% burst wall on
    // kolibri1). MIMIRMIND_PREFILL_INTERLEAVE=0/1 overrides.
    bool             _prefillInterleave{false};
    std::size_t      _interleaveTokens{0};
    // MIMIRMIND_PREFILL_TRACE — log per-chunk prefill and per-step decode wall
    // times (diagnostics for the interleave TTFT overhead; off by default).
    bool             _prefillTrace{false};
    // Fold the interleaved prefill chunk and the decode tokens into one ragged
    // forward (needs prefillMaxRows > 0). On with interleave; rollback
    // MIMIRMIND_PREFILL_INTERLEAVE_FOLD=0 (separate decode step).
    bool             _interleaveFold{false};
    // Per-mixed-forward token budget (InferenceEngine::servingPrefillMaxRows()).
    std::size_t      _prefillMaxRows{0};
    // 5.21-III TRUE MIXED STEP — fold each slot's prefill chunk OR decode token
    // into ONE ragged forward per iteration (prefill overlaps decode, vLLM-style).
    // Supersedes eager prefill: newly-admitted slots start prefilling in-band.
    // DEFAULT ON (server-decides, no user toggle): Spark A/B 2026-08-24 validated
    // green across burst/trickle/decode-heavy — +19% agg / -16% wall / -43% ttft
    // under load, and bit-identical pure-decode (inert once nothing prefills →
    // decode-v2 unchanged). Auto-disabled when the substrate has no chunked prefill
    // (prefillMaxRows==0). Rollback: MIMIRMIND_MIXED_STEP=0.
    //
    // 2026-08-24 the multi-model wedge: under real prod load (full serve set,
    // mixed multi-model traffic) mixedStep=1 triggered a non-deterministic kernel
    // WEDGE (hang, 96% util, no exception) — the isolated single-model A/B sweeps
    // never hit it, so the feature was reverted to env-opt-in for a year.
    // 2026-09-22 ROOT-CAUSED + FIXED (5.21.14): GpuOps::uploadHostBytes ran a plain
    // cudaMemcpy(H2D) on the LEGACY DEFAULT stream while all compute runs on
    // per-engine NON-BLOCKING streams — the mixed-path varlen uploads (loop-bound
    // seqT/seqOff) were unordered w.r.t. the consuming kernels, benign single-model
    // but a race multi-model (corrupt bound -> runaway-loop kernel). Fixed by
    // enqueuing on the engine stream (cudaMemcpyAsync). Validated on-box: sustained
    // heavy multi-model MIXED_STEP load (48-conc cold multi-chunk prefill + embed +
    // rerank, prefix-cache off) ran 8/8 rounds, 48/48 each, 0 CUDA errors, no wedge.
    // Back to DEFAULT ON (server-decides). Rollback: MIMIRMIND_MIXED_STEP=0.
    bool             _mixedStep{true};
    // 5.21-III PRESSURE GATE — only fold prefill into the decode forward when the
    // wait queue exceeds free-slot capacity (a real backlog). With no backlog,
    // newly-admitted slots take the eager chunked-prefill path so live decoders
    // keep the fast decode-v2 step. Default OFF: the 2026-08-24 Spark A/B showed
    // unconditional folding wins e2e (wall/agg/ttft) at every tested workload —
    // at conc<=maxBatch the gate reverts to prod and DROPS the +19%/-43% win,
    // while only recovering the decode_tok_s_est ACCOUNTING artifact. Kept as an
    // opt-in (MIMIRMIND_MIXED_STEP_PRESSURE=1) for the untested trickle-arrival
    // regime (steady decode pool + occasional new prefill), which the burst
    // sweep does not exercise.
    //
    // 2026-09-22 flipped DEFAULT ON alongside the wedge fix + mixed-step default-on.
    // A cache-OFF prefill-saturation A/B (conc32/64, ~1778-tok cold multi-chunk
    // prefills) showed UNCONDITIONAL folding LOSING badly (conc64 agg 27.7 vs 49.9,
    // ttft_p50 52s vs 34s) — under saturation the decode rows ride the heavy
    // MoE-GEMM prefill forward and starve. The pressure gate folds ONLY when the
    // wait queue actually exceeds free slots (a genuine burst > maxBatch), so at/below
    // capacity live decoders stay on decode-v2. Honest tension: the 2026-08-24 A/B
    // found unconditional folding wins at conc<=maxBatch in the representative
    // (cache-on) regime, so the gate may leave some win on the table there — a
    // cache-ON burst A/B would settle it; the gate is the conservative default that
    // provably avoids the saturation regression. Rollback: MIMIRMIND_MIXED_STEP_PRESSURE=0.
    bool             _mixedStepPressureGate{true};
    // 5.30.1 — thinking-token-budget: force </think> after this many generated
    // reasoning tokens when enable_thinking:true left <think> open, so the model
    // answers instead of rambling to max_tokens (vLLM thinking_token_budget).
    // 0 => disabled (default; no decode-loop behaviour change). Server/ops knob:
    // MIMIRMIND_THINKING_TOKEN_BUDGET=<N>. The <think>/</think> token ids are
    // resolved once in the ctor (<0 when the model has none -> feature inert).
    std::size_t      _thinkBudget{0};
    std::int32_t     _thinkStartId{-1};
    std::int32_t     _thinkEndId{-1};
    // 5.30.1 — the transition FORCED when the budget is spent: a short concluding
    // message ("answer now") + </think> + trailing newlines, tokenised once in the
    // ctor. Forcing the bare </think> alone yields garbage on this checkpoint
    // (measured 2026-09-15); vLLM injects a concluding message before the closer so
    // the model pivots cleanly to the answer. Always ends with _thinkEndId.
    std::vector<std::int32_t> _thinkForceSeq;

    std::vector<Slot>                     _slots;
    std::deque<Pending>                   _waiting;
    mutable std::mutex                    _mtx;
    std::condition_variable               _cv;      // wakes worker on submit/stop
    std::thread                           _worker;
    bool                                  _running{false};
};

} // namespace mimirmind::runtime::serving
