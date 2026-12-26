// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "runtime/serving/ContinuousBatcher.hpp"

#include "runtime/InferenceEngine.hpp"
#include "core/log/Log.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <exception>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace mimirmind::runtime::serving {

std::vector<std::int32_t> ServingRequest::waitAll() {
    std::unique_lock<std::mutex> lk(mtx);
    cv.wait(lk, [this] { return done; });
    return tokens;
}

bool ServingRequest::waitToken(std::size_t next, std::int32_t& out) {
    std::unique_lock<std::mutex> lk(mtx);
    cv.wait(lk, [this, next] { return tokens.size() > next || done; });
    if (tokens.size() > next) {
        out = tokens[next];
        return true;
    }
    return false;  // done and no further token
}

ContinuousBatcher::ContinuousBatcher(InferenceEngine& engine,
                                     std::size_t maxBatch,
                                     std::size_t maxContext,
                                     std::int32_t eosId,
                                     std::size_t maxInflight,
                                     std::size_t maxInflightPerTenant)
    : _engine(engine),
      _maxBatch(maxBatch),
      _maxContext(maxContext),
      _eosId(eosId),
      // Never let the admission bound sit below the running capacity — that
      // would reject requests that could start immediately. A zero config
      // value means "no extra queue", i.e. exactly maxBatch in flight.
      _maxInflight(std::max(maxInflight, maxBatch)),
      _maxInflightPerTenant(maxInflightPerTenant) {
    if (maxBatch == 0 || maxContext == 0) {
        throw std::runtime_error("ContinuousBatcher: maxBatch/maxContext > 0");
    }
    // Build the persistent per-slot serving state up front (qwen35moe paged
    // pool or, on L0/Xe-LPG, the Gemma 4 MoE slab substrate; throws for a
    // backend that supports neither, before any request is accepted).
    const std::size_t freeBeforeKv = _engine.memoryTelemetry().deviceFreeBytes;
    _engine.ensureServingState(maxBatch, maxContext);
    _prefillChunk = _engine.servingPrefillChunk();
    // 5.21.29 — shared KV block pool: admission reserves blocks per request.
    _sharedKv = _engine.servingSharedKv();
    if (const char* sc = std::getenv("MIMIRMIND_SLOT_COMPACT")) {
        _compactSlots = std::atol(sc) > 0;
    }
    if (const char* sc = std::getenv("MIMIRMIND_SLOT_CONDENSE")) {
        _condenseSlots = std::atol(sc) > 0;
    }
    if (_sharedKv) {
        const auto kb   = _engine.servingKvBlocks();
        _sharedKvTokens = kb.usableBlocks * kb.blockSize;
        MM_LOG_INFO("serving",
                    "shared KV pool: {} tokens for {} slots x {} ctx — admission "
                    "reserves min(maxContext, prompt + max_tokens) per request and "
                    "queues when the pool is short", _sharedKvTokens, maxBatch,
                    maxContext);
    }
    if (const char* ap = std::getenv("MIMIRMIND_PREFILL_ADMIT_PER_ITER")) {
        const long v = std::strtol(ap, nullptr, 10);
        if (v > 0) _admitPerIter = static_cast<std::size_t>(v);
    }
    // 5.21-III MULTI-SLOT — batch newly-admitted slots' prefill into ONE ragged
    // forward (the 6.6x continuous-prefill-batching wall-fix) instead of one
    // batch=1 forward per slot. Default OFF (env opt-in) while validating.
    if (const char* mb = std::getenv("MIMIRMIND_PREFILL_MIXED_BATCH")) {
        _mixedBatchPrefill = (mb[0] == '1' && mb[1] == '\0');
    }
    _prefillMaxRows = _engine.servingPrefillMaxRows();
    if (_mixedBatchPrefill && _prefillMaxRows == 0) {
        _mixedBatchPrefill = false;   // chunked prefill disabled -> no mixed path
    }
    // 5.21-III TRUE MIXED STEP — supersedes eager batched prefill: prefill chunks
    // fold into the same forward as decode. Requires chunked prefill (nRowMax>0).
    // DEFAULT ON (validated green on Spark 2026-08-24); MIMIRMIND_MIXED_STEP=0
    // rolls back to the pre-overlap eager/decode scheduler.
    if (const char* ms = std::getenv("MIMIRMIND_MIXED_STEP")) {
        _mixedStep = (ms[0] == '1' && ms[1] == '\0');
    }
    if (_mixedStep && _prefillMaxRows == 0) {
        _mixedStep = false;
    }
    // 5.21-III PRESSURE GATE — the mixed step folds decode tokens into the heavy
    // (MoE-GEMM-dominated) prefill forward, which costs decode throughput when
    // there is no prefill backlog to overlap with. Gate the in-band strategy on
    // real pressure: only fold when the wait queue exceeds free-slot capacity;
    // otherwise admit via eager chunked prefill (dedicated forward) so running
    // decoders stay on the fast decode-v2 path. Default OFF — the Spark A/B found
    // unconditional folding wins e2e everywhere tested; the gate only recovers an
    // accounting metric while dropping the win at conc<=maxBatch. Opt-in via
    // MIMIRMIND_MIXED_STEP_PRESSURE=1 for the untested trickle-arrival regime.
    if (const char* pg = std::getenv("MIMIRMIND_MIXED_STEP_PRESSURE")) {
        _mixedStepPressureGate = (pg[0] == '1' && pg[1] == '\0');
    }
    // 5.27.11.2: qwen4_exp — force single-slot prefill (no ragged runVarlenPrefill)
    // and no mixed prefill+decode step. The PLE dilated conv is only per-row-
    // correct in the pure single-slot prefill (single-session runBlock, T=prompt)
    // and pure batched-decode (T=1 per slot) paths; a ragged varlen prefill would
    // need a batched ragged PLE n-gram (deferred). Small prefill-throughput cost.
    if (_engine.config().architecture == "qwen4_exp") {
        _mixedBatchPrefill = false;
        _mixedStep         = false;
    }
    // 5.34.36: the slab substrate (Kolibri-1) exposes its ragged forward only
    // for the fold below. The in-band mixed step and the eager multi-slot
    // batched prefill stay off there unless explicitly requested by env.
    const bool slab = _engine.servingSlabSubstrate();
    if (slab && std::getenv("MIMIRMIND_MIXED_STEP") == nullptr) {
        _mixedStep = false;
    }
    if (slab && std::getenv("MIMIRMIND_PREFILL_MIXED_BATCH") == nullptr) {
        _mixedBatchPrefill = false;
    }
    // 5.21.21 — decode-interleaved eager prefill (see header). Needs chunked
    // prefill; the budget defaults to one chunk. DEFAULT ON exactly where the
    // fold (decode rows inside the prefill forward) is available: the ragged
    // multi-slot substrate (prefillMaxRows > 0) with ragged prefill legal for the
    // arch (qwen4_exp forces mixed/batched prefill off above), which includes
    // the kolibri1 slab since 5.34.36. Without a fold the separate-decode-step
    // variant costs +43-50% burst wall (measured on kolibri1), so it stays
    // opt-in there. MIMIRMIND_PREFILL_INTERLEAVE=0/1 overrides.
    const bool foldCapable =
        _prefillMaxRows > 0 && (_mixedStep || _mixedBatchPrefill || slab);
    _prefillInterleave = foldCapable;
    if (const char* il = std::getenv("MIMIRMIND_PREFILL_INTERLEAVE")) {
        _prefillInterleave = (il[0] == '1' && il[1] == '\0');
    }
    if (_prefillChunk == 0) {
        _prefillInterleave = false;
    }
    _interleaveTokens = _prefillChunk;
    _prefillTrace = std::getenv("MIMIRMIND_PREFILL_TRACE") != nullptr;
    // Fold needs the ragged multi-slot forward (prefillMaxRows > 0: the Qwen
    // paged substrate, or the slab substrate (MIMIRMIND_SLAB_RAGGED, default on) on a
    // backend with runBlockRagged, 5.34.36). Without it the separate decode
    // step remains.
    _interleaveFold = _prefillInterleave && foldCapable;
    if (const char* fo = std::getenv("MIMIRMIND_PREFILL_INTERLEAVE_FOLD")) {
        if (fo[0] == '0' && fo[1] == '\0') _interleaveFold = false;
    }
    if (const char* it = std::getenv("MIMIRMIND_PREFILL_INTERLEAVE_TOKENS")) {
        const long v = std::strtol(it, nullptr, 10);
        if (v > 0) _interleaveTokens = static_cast<std::size_t>(v);
    }
    // 5.28.1.4 — GDN warm-slot session affinity: DEFAULT ON for SSM/GatedDeltaNet
    // backends. Both default-on gates passed on GB10/qwen3.6 (2026-09-13):
    // hit-rate (51-92% TTFT drop on shared prefixes, ~100% hit, no contamination)
    // and a 3h memory soak (bounded, 0 errors, 21k req) + recurrent-only ckpt trim.
    // Only for SSM backends (the recurrent state is what re-prefill otherwise
    // replays from zero; pure-attention serving has no per-turn GDN cost) and only
    // on the EAGER prefill path (mixed-step is a separate, currently-off scheduler).
    // Server can opt OUT via MIMIRMIND_GDN_PREFIX_CKPT=0 (instant rollback, no
    // rebuild). The single-session generate() path stays opt-in (non-prod).
    _warmSlot = _engine.backendNeedsSsmScratch() && _prefillChunk > 0;
    if (const char* wc = std::getenv("MIMIRMIND_GDN_PREFIX_CKPT")) {
        _warmSlot = (std::atol(wc) > 0) && _engine.backendNeedsSsmScratch() &&
                    _prefillChunk > 0;
    }
    // 5.34.15 — the same warm-slot pass for pure attention on the slab
    // (Kolibri-1): the slot's KV rows [0, lcp) are its whole state, so the
    // resume point is the LCP itself and the slab is truncated to it. Opt in
    // via MIMIRMIND_ATTN_WARM_SLOT=1 until the GB10 gates pass (parity incl.
    // SWA, no cross-request bleed, memory soak, conc32 not regressed).
    if (const char* aw = std::getenv("MIMIRMIND_ATTN_WARM_SLOT")) {
        _attnWarmSlot = (std::atol(aw) > 0) && !_engine.backendNeedsSsmScratch() &&
                        _engine.servingSlabPrefixResume() && _prefillChunk > 0;
    }
    if (_attnWarmSlot) {
        _warmSlot = true;
        if (const char* mt = std::getenv("MIMIRMIND_ATTN_WARM_MIN_TOKENS")) {
            const long v = std::atol(mt);
            if (v > 0) _attnWarmMinTokens = static_cast<std::size_t>(v);
        }
    }
    // 5.28.1.2.b — cross-slot prefix sharing. DEFAULT ON for GDN/SSM backends with
    // chunked prefill (gates green 2026-09-21: correctness + memory-bounded + RAG
    // ~50% TTFT). Same precondition as the warm-slot path. Opt out via
    // MIMIRMIND_GDN_XSLOT=0. The ServingSession-side store defaults on with the same
    // recurrent-backend precondition, so both sides agree regardless of ctor order.
    _xslot = _engine.backendNeedsSsmScratch() && _prefillChunk > 0;
    if (const char* xs = std::getenv("MIMIRMIND_GDN_XSLOT")) {
        _xslot = (std::atol(xs) > 0) && _engine.backendNeedsSsmScratch() &&
                 _prefillChunk > 0;
    }
    // 5.30.1 — thinking-token-budget: resolve the <think>/</think> token ids once
    // and read the (server/ops) budget. Default 0 = disabled, so the decode loop
    // is bit-identical unless an operator sets a budget. Inert if the model has no
    // <think> tokens (findToken < 0), so this never affects non-thinking models.
    _thinkStartId = _engine.tokenizer().findToken("<think>");
    _thinkEndId   = _engine.tokenizer().findToken("</think>");
    if (const char* tb = std::getenv("MIMIRMIND_THINKING_TOKEN_BUDGET")) {
        const long v = std::strtol(tb, nullptr, 10);
        if (v > 0 && _thinkStartId >= 0 && _thinkEndId >= 0) {
            _thinkBudget = static_cast<std::size_t>(v);
        }
    }
    // Build the forced budget-exceeded transition ONCE: a concluding message that
    // tells the model to answer now (emitted as the tail of the reasoning) + the
    // </think> closer + trailing newlines (the training format is "</think>\n\n").
    // vLLM injects such a message before the closer; forcing the bare </think>
    // alone made this checkpoint emit garbage (2026-09-15 calibration). Ops can
    // override the message text via MIMIRMIND_THINKING_BUDGET_MSG.
    if (_thinkBudget > 0) {
        const char* msgEnv = std::getenv("MIMIRMIND_THINKING_BUDGET_MSG");
        const std::string msg =
            msgEnv != nullptr
                ? std::string(msgEnv)
                : std::string("\n\nI have enough information now; I will give the "
                              "final answer.\n");
        const auto& tk   = _engine.tokenizer();
        _thinkForceSeq   = tk.encode(msg, /*addBos=*/false);
        _thinkForceSeq.push_back(_thinkEndId);
        for (std::int32_t id : tk.encode("\n\n", /*addBos=*/false)) {
            _thinkForceSeq.push_back(id);
        }
    }

    _slots.resize(maxBatch);
    initKvBudget(freeBeforeKv);
    _running = true;
    _worker  = std::thread(&ContinuousBatcher::workerLoop, this);
    MM_LOG_INFO("serving",
                "ContinuousBatcher: started (maxBatch={} maxContext={} "
                "maxInflight={} maxInflightPerTenant={} eosId={} prefillChunk={} "
                "mixedBatchPrefill={} mixedStep={} mixedStepPressureGate={} "
                "prefillMaxRows={} gdnWarmSlot={} attnWarmSlot={} thinkBudget={} "
                "prefillInterleave={} interleaveFold={})",
                maxBatch, maxContext, _maxInflight,
                _maxInflightPerTenant, eosId, _prefillChunk,
                _mixedBatchPrefill ? 1 : 0, _mixedStep ? 1 : 0,
                (_mixedStep && _mixedStepPressureGate) ? 1 : 0, _prefillMaxRows,
                (_warmSlot && !_attnWarmSlot) ? 1 : 0, _attnWarmSlot ? 1 : 0,
                _thinkBudget,
                _prefillInterleave ? _interleaveTokens : 0, _interleaveFold ? 1 : 0);
}

ContinuousBatcher::~ContinuousBatcher() {
    {
        std::lock_guard<std::mutex> lk(_mtx);
        _running = false;
    }
    _cv.notify_all();
    if (_worker.joinable()) {
        _worker.join();
    }
}

namespace {
double msSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0).count();
}
} // namespace

bool ContinuousBatcher::isStop(std::int32_t tok, const Slot& s) const {
    return std::find(s.stopIds.begin(), s.stopIds.end(), tok) != s.stopIds.end();
}

void ContinuousBatcher::initThinkState(Slot& s) const {
    s.reasoningTokens = 0;
    s.thinkOpen       = false;
    s.forcing         = false;
    s.forceIdx        = 0;
    if (_thinkBudget == 0 || _thinkStartId < 0 || _thinkEndId < 0) {
        return;
    }
    // enable_thinking:true pre-opens <think> and does NOT close it in the prompt;
    // enable_thinking:false pre-closes it (<think> ... </think>). The block is
    // open iff the last <think> token id sits after the last </think> token id.
    long lastStart = -1;
    long lastEnd   = -1;
    for (std::size_t k = 0; k < s.prompt.size(); ++k) {
        if (s.prompt[k] == _thinkStartId) {
            lastStart = static_cast<long>(k);
        } else if (s.prompt[k] == _thinkEndId) {
            lastEnd = static_cast<long>(k);
        }
    }
    s.thinkOpen = (lastStart >= 0 && lastStart > lastEnd);
}

void ContinuousBatcher::applyThinkBudget(Slot& s, std::int32_t& tok) const {
    // Draining the forced transition: override each step's token with the next
    // queued id (concluding message + </think> + newlines) until the sequence is
    // spent, then the model generates the answer.
    if (s.forcing) {
        tok = _thinkForceSeq[s.forceIdx++];
        if (s.forceIdx >= _thinkForceSeq.size()) {
            s.forcing   = false;
            s.thinkOpen = false;
        }
        return;
    }
    if (!s.thinkOpen) {
        return;
    }
    if (tok == _thinkEndId) {
        s.thinkOpen = false;   // the model closed the reasoning block itself
        return;
    }
    if (++s.reasoningTokens >= _thinkBudget) {
        // Budget spent without a natural close. Force the transition sequence so
        // the model exits reasoning and answers (instead of rambling to
        // max_tokens). Each forced token is committed AND fed back, so the next
        // forward continues from it. Fall back to a bare </think> if the sequence
        // is somehow empty (defensive; the ctor always pushes _thinkEndId).
        if (_thinkForceSeq.empty()) {
            tok         = _thinkEndId;
            s.thinkOpen = false;
            return;
        }
        s.forcing  = true;
        s.forceIdx = 0;
        tok        = _thinkForceSeq[s.forceIdx++];
        if (s.forceIdx >= _thinkForceSeq.size()) {
            s.forcing   = false;
            s.thinkOpen = false;
        }
    }
}

void ContinuousBatcher::releaseXslotPin(Slot& s) {
    if (s.xslotPayload != 0) {
        _engine.releasePrefixImage(s.xslotPayload);
        s.xslotPayload = 0;
    }
}

void ContinuousBatcher::initKvBudget(std::size_t freeBeforeBytes) {
    const std::size_t bpt = _engine.servingKvBytesPerToken();
    if (bpt == 0) {
        return;   // substrate without budget support (paged pool / no slab)
    }
    if (_xslot || (_warmSlot && !_attnWarmSlot)) {
        // The cross-slot pass and the GDN warm pass do not book the budget
        // (5.34.15 books it for the slab warm pass).
        MM_LOG_WARN("serving", "KV budget: off (warm-slot / cross-slot reuse active)");
        return;
    }
    constexpr std::size_t kMiB = std::size_t{1} << 20;
    const std::size_t reservedTokens = _maxBatch * _maxContext;
    std::size_t budgetBytes = 0;
    if (const char* eb = std::getenv("MIMIRMIND_SERVING_KV_BUDGET_MIB")) {
        const long v = std::atol(eb);
        if (v <= 0) {
            MM_LOG_INFO("serving", "KV budget: off (MIMIRMIND_SERVING_KV_BUDGET_MIB={})", eb);
            return;
        }
        budgetBytes = static_cast<std::size_t>(v) * kMiB;
    } else {
        const std::size_t freeAfter = _engine.memoryTelemetry().deviceFreeBytes;
        if (freeBeforeBytes == 0 || freeAfter == 0) {
            return;   // backend reports no memory signal
        }
        const std::size_t dropped =
            freeBeforeBytes > freeAfter ? freeBeforeBytes - freeAfter : 0;
        if (dropped >= reservedTokens * bpt / 2) {
            // The reservation was backed up front: what was allocated fits.
            MM_LOG_INFO("serving",
                        "KV budget: off (serving KV is backed at allocation, "
                        "free dropped {} MiB)", dropped / kMiB);
            return;
        }
        std::size_t headroomMib = 8192;
        if (const char* eh = std::getenv("MIMIRMIND_SERVING_KV_HEADROOM_MIB")) {
            const long v = std::atol(eh);
            if (v >= 0) headroomMib = static_cast<std::size_t>(v);
        }
        const std::size_t headroom = headroomMib * kMiB;
        budgetBytes = freeAfter > headroom ? freeAfter - headroom : 0;
    }
    const std::size_t budgetTokens = budgetBytes / bpt;
    if (budgetTokens >= reservedTokens) {
        MM_LOG_INFO("serving",
                    "KV budget: off ({} slots x {} ctx = {} MiB fits the {} MiB budget)",
                    _maxBatch, _maxContext, reservedTokens * bpt / kMiB,
                    budgetBytes / kMiB);
        return;
    }
    if (budgetTokens < _maxContext) {
        MM_LOG_WARN("serving",
                    "KV budget: {} tokens is below maxContext {} — requests that "
                    "need more rows than the budget are rejected", budgetTokens,
                    _maxContext);
    }
    _kvBudget = KvTokenBudget(_maxBatch, budgetTokens);
    MM_LOG_INFO("serving",
                "KV budget: ON — {} MiB = {} tokens ({} B/token) for {} slots x {} "
                "ctx (= {} tokens reserved); admission queues when full",
                budgetBytes / kMiB, budgetTokens, bpt, _maxBatch, _maxContext,
                reservedTokens);
}

std::size_t ContinuousBatcher::kvNeed(std::size_t promptLen,
                                      std::size_t maxNew) const noexcept {
    return std::min(_maxContext, promptLen + maxNew);
}

void ContinuousBatcher::endSlotKv(Slot& s) {
    if (!_kvBudget.enabled()) {
        return;
    }
    const auto idx = static_cast<std::size_t>(&s - _slots.data());
    // Rows the request wrote: the whole prompt (prefill, even a failed one may
    // have written part of it) and every decoded position up to pos.
    _kvBudget.onEnd(idx, std::max(s.pos + 1, s.promptLen));
}

bool ContinuousBatcher::reserveSlotKvForAdmit(std::size_t slot, std::size_t need) {
    if (!_sharedKv) {
        return true;
    }
    while (!_engine.servingReserveSlotKv(slot, need)) {
        // Free the least-recently-used warm-resident slot's blocks and retry.
        std::size_t   victim = std::numeric_limits<std::size_t>::max();
        std::uint64_t tick   = std::numeric_limits<std::uint64_t>::max();
        for (std::size_t i = 0; i < _slots.size(); ++i) {
            const Slot& o = _slots[i];
            if (i != slot && !o.occupied && o.resident && o.residentTick < tick) {
                tick   = o.residentTick;
                victim = i;
            }
        }
        if (victim == std::numeric_limits<std::size_t>::max()) {
            if (!_kvPoolWaitLogged) {
                const auto kb = _engine.servingKvBlocks();
                MM_LOG_INFO("serving",
                            "shared KV pool: request waits — needs {} tokens, {} of "
                            "{} blocks free, {} queued",
                            need, kb.freeBlocks, kb.usableBlocks, _waiting.size());
                _kvPoolWaitLogged = true;
            }
            return false;
        }
        evictResidentKv(victim);
        MM_LOG_INFO("serving",
                    "shared KV pool: evicted warm slot {} to make room for {} tokens",
                    victim, need);
    }
    _kvPoolWaitLogged = false;
    return true;
}

std::size_t ContinuousBatcher::compactSlot(std::size_t chosen) {
    if (!_sharedKv || !_compactSlots) {
        return chosen;
    }
    for (std::size_t lo = 0; lo < chosen; ++lo) {
        if (_slots[lo].occupied) {
            continue;
        }
        if (!_engine.servingSwapIdleSlots(lo, chosen)) {
            return chosen;
        }
        std::swap(_slots[lo], _slots[chosen]);
        return lo;
    }
    return chosen;
}

void ContinuousBatcher::condenseLiveSlots(const std::vector<std::size_t>& busy) {
    if (!_sharedKv || !_condenseSlots) {
        return;
    }
    while (true) {
        std::size_t hi = _slots.size();
        for (std::size_t i = _slots.size(); i-- > 0;) {
            if (_slots[i].occupied) {
                hi = i;
                break;
            }
        }
        if (hi == _slots.size()) {
            return;
        }
        std::size_t lo = 0;
        while (lo < hi && _slots[lo].occupied) {
            ++lo;
        }
        if (lo == hi) {
            return;   // no hole below the highest live slot
        }
        const Slot& s = _slots[hi];
        const bool decoding = !s.pendingPrefill && s.pos >= s.promptLen &&
                              (!_mixedStep || s.prefillPos >= s.promptLen);
        if (!decoding ||
            std::find(busy.begin(), busy.end(), hi) != busy.end() ||
            !_engine.servingMoveLiveSlot(lo, hi)) {
            return;   // the top slot cannot move: the prefix cannot shrink
        }
        std::swap(_slots[lo], _slots[hi]);
        MM_LOG_DEBUG("serving", "condense: live slot {} -> {}", hi, lo);
    }
}

void ContinuousBatcher::reclaimIdleKv() {
    if (!_sharedKv) {
        return;
    }
    for (std::size_t i = 0; i < _slots.size(); ++i) {
        if (!_slots[i].occupied && !_slots[i].resident) {
            _engine.servingTrimSlotKv(i, 0);
        }
    }
}

void ContinuousBatcher::evictResidentKv(std::size_t slot) {
    Slot& s = _slots[slot];
    s.resident = false;
    s.prompt.clear();
    s.residentTokens.clear();
    _engine.clearSlotSsmCkpts(slot);
    _engine.servingTrimSlotKv(slot, 0);
}

void ContinuousBatcher::retireSlot(std::size_t slot, bool keepWarm) {
    // 5.28.1.3 — a request has ended on this slot. Warm retention keeps the slot's
    // KV rows + SSM sub-slab + token history + interior-checkpoint ring alive
    // (occupied=false so it is admissible, resident=true so findWarmSlot can match
    // it) for a continuation follow-up. Only when the capability is on AND the
    // slot accumulated a token history (eager-prefilled): a mixed-step or
    // never-committed slot has no residentTokens and retires cold. A cold retire
    // wipes it (incl. the checkpoint ring) so the next admit re-zeros the
    // recurrence via seqStart.
    Slot& s = _slots[slot];
    s.occupied = false;
    s.req.reset();
    s.prefillStart = 0;
    // 5.28.1.2.b — unpin the cross-slot store entry this slot restored from (if
    // any) so LRU can reclaim it once no live slot references it. The store entry
    // itself survives the slot recycle — that is the whole point of cross-slot.
    releaseXslotPin(s);
    endSlotKv(s);
    if (keepWarm && _warmSlot && !s.residentTokens.empty()) {
        s.resident     = true;
        s.residentTick = ++_warmTick;
        // Keep s.prompt / residentTokens / KV / SSM / checkpoint ring in place.
        // 5.21.29: on the shared pool keep only the resident prefix's blocks.
        _engine.servingTrimSlotKv(slot, s.residentTokens.size());
    } else {
        s.prompt.clear();
        s.residentTokens.clear();
        s.resident = false;
        _engine.clearSlotSsmCkpts(slot);
        _engine.servingTrimSlotKv(slot, 0);   // 5.21.29: no-op on the static pool
    }
}

std::string ContinuousBatcher::reuseScope(std::string_view cacheScope,
                                          std::uint64_t runeSet) {
    std::string k{cacheScope};
    k += '#';
    k += std::to_string(runeSet);
    return k;
}

std::string ContinuousBatcher::slotReuseScope(std::size_t slot) const {
    const Slot& s = _slots[slot];
    return reuseScope(s.cacheScope, s.runeSet);
}

std::size_t ContinuousBatcher::findWarmSlot(
        std::span<const std::int32_t> prompt, std::uint64_t runeSet,
        std::string_view cacheScope, std::size_t& outReusePos) const {
    outReusePos = 0;
    if (!_warmSlot || prompt.empty()) {
        return std::numeric_limits<std::size_t>::max();
    }
    // 5.28.1.3 — for each resident slot compute the token-LCP against the new
    // prompt, then ask the slot's interior-checkpoint ring for the largest
    // checkpoint <= LCP. Reuse the candidate with the largest such checkpoint
    // (most prefill skipped); tie-break most-recently-used. A checkpoint at
    // reusePos means KV[0,reusePos) is resident and the SSM can resume there,
    // even when the LCP falls short of residentLen (generation-prompt suffix /
    // BPE boundary) — the whole point of interior checkpoints.
    std::size_t best = std::numeric_limits<std::size_t>::max();
    std::size_t bestPos = 0;
    std::uint64_t bestTick = 0;
    bool bestCont = false;
    std::size_t residentCount = 0, diagBestLcp = 0;
    // 5.34.15 — attention warm slots: a match that is not a continuation of the
    // slot's own conversation (the new prompt diverges well before the end of
    // the resident prompt) would overwrite that conversation's history. Allow
    // it only when no cold free slot is left; continuations always win.
    constexpr std::size_t kContSlack = 64;   // generation-prompt / BPE tail
    bool coldFree = false;
    if (_attnWarmSlot) {
        for (const Slot& o : _slots) {
            if (!o.occupied && !o.resident) {
                coldFree = true;
                break;
            }
        }
    }
    for (std::size_t i = 0; i < _slots.size(); ++i) {
        const Slot& s = _slots[i];
        // 5.34.15: KV computed under another rune set is never reused.
        if (!s.resident || s.occupied || s.runeSet != runeSet ||
            s.cacheScope != cacheScope) {
            continue;
        }
        ++residentCount;
        const std::size_t rl = s.residentTokens.size();
        std::size_t lcp = 0;
        const std::size_t lim = std::min(rl, prompt.size());
        while (lcp < lim && s.residentTokens[lcp] == prompt[lcp]) {
            ++lcp;
        }
        if (lcp > diagBestLcp) { diagBestLcp = lcp; }
        // 5.34.15.5 — the whole new prompt is resident (identical resend, client
        // retry, regenerate): back off one token so the last prompt token is
        // recomputed for its logits, as vLLM prefix caching does. The slot's old
        // answer beyond the prompt is the same conversation being redone, so it
        // counts as a continuation.
        const bool fullyResident = lcp == prompt.size();
        if (fullyResident) {
            --lcp;
        }
        // Need >=1 new token to prefill, and the checkpoint must be strictly
        // inside the new prompt.
        if (lcp == 0) {
            continue;
        }
        const std::size_t pos = _engine.slotCkptBestPos(i, lcp);
        if (pos == 0 || pos >= prompt.size()) {
            continue;   // no usable interior checkpoint <= LCP
        }
        bool cont = true;
        if (_attnWarmSlot) {
            if (pos < _attnWarmMinTokens) {
                continue;   // only a shared template head: not worth a reuse
            }
            cont = fullyResident || lcp + kContSlack >= rl;
            if (!cont && coldFree) {
                continue;   // keep the other conversation; a cold slot is free
            }
        }
        const bool better = (cont != bestCont) ? cont
                          : (pos > bestPos || (pos == bestPos && s.residentTick > bestTick));
        if (best == std::numeric_limits<std::size_t>::max() || better) {
            best     = i;
            bestPos  = pos;
            bestTick = s.residentTick;
            bestCont = cont;
        }
    }
    if (best == std::numeric_limits<std::size_t>::max() && residentCount > 0) {
        MM_LOG_INFO("serving",
                    "warm-slot MISS: {} resident slot(s), best LCP {} tok "
                    "(new prompt {} tok) — no usable interior checkpoint, cold prefill",
                    residentCount, diagBestLcp, prompt.size());
    }
    outReusePos = bestPos;
    return best;
}

std::size_t ContinuousBatcher::pickColdSlot() const {
    // Prefer the lowest truly-cold (non-resident) free slot so warm slots are
    // preserved for continuation reuse; only under slot pressure (no cold free
    // slot) evict the least-recently-used resident free slot. SIZE_MAX if all
    // slots are occupied. When the warm-slot capability is off no slot is ever
    // resident, so this reduces to the original lowest-free pick.
    std::size_t nonResident = std::numeric_limits<std::size_t>::max();
    std::size_t lruResident = std::numeric_limits<std::size_t>::max();
    std::uint64_t lruTick    = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t i = 0; i < _slots.size(); ++i) {
        if (_slots[i].occupied) {
            continue;
        }
        if (!_slots[i].resident) {
            if (nonResident == std::numeric_limits<std::size_t>::max()) {
                nonResident = i;   // lowest cold free slot
            }
        } else if (_slots[i].residentTick < lruTick) {
            lruTick     = _slots[i].residentTick;
            lruResident = i;
        }
    }
    return nonResident != std::numeric_limits<std::size_t>::max() ? nonResident
                                                                  : lruResident;
}

std::shared_ptr<ServingRequest> ContinuousBatcher::submit(
        std::vector<std::int32_t> prompt, std::size_t maxNew,
        std::vector<std::int32_t> stopIds, std::string tenantId,
        compute::SamplingParams sampling,
        std::shared_ptr<model::ToolCallConstraint> constraint,
        std::string cacheScope) {
    auto req = std::make_shared<ServingRequest>();
    req->tenantId = std::move(tenantId);
    if (prompt.empty()) {
        req->error = "empty prompt";
        req->done  = true;
        return req;
    }
    if (prompt.size() >= _maxContext) {
        req->error = "prompt exceeds serving maxContext";
        req->done  = true;
        return req;
    }
    if (_sharedKv && kvNeed(prompt.size(), maxNew) > _sharedKvTokens) {
        req->error = "request needs " +
                     std::to_string(kvNeed(prompt.size(), maxNew)) +
                     " KV tokens (prompt + max_tokens), the shared KV pool holds " +
                     std::to_string(_sharedKvTokens);
        req->done  = true;
        return req;
    }
    if (_kvBudget.enabled() &&
        kvNeed(prompt.size(), maxNew) > _kvBudget.budgetTokens()) {
        req->error = "request needs " +
                     std::to_string(kvNeed(prompt.size(), maxNew)) +
                     " KV tokens (prompt + max_tokens), the serving KV budget is " +
                     std::to_string(_kvBudget.budgetTokens());
        req->done  = true;
        return req;
    }
    {
        std::lock_guard<std::mutex> lk(_mtx);
        if (!_running) {
            req->error     = "batcher stopped";
            req->done      = true;
            req->cancelled = true;
            return req;
        }
        // Bounded admission — the authoritative hard cap. Count running slots
        // plus the waiting queue; beyond `_maxInflight` shed load instead of
        // growing an unbounded queue (which would balloon memory and push tail
        // latency to minutes under a spike). The HTTP layer turns `overloaded`
        // into a 503 + Retry-After.
        std::size_t inFlight = _waiting.size();
        for (const auto& s : _slots) {
            if (s.occupied) ++inFlight;
        }
        if (inFlight >= _maxInflight) {
            req->error      = "server overloaded: request queue full";
            req->overloaded = true;
            req->done       = true;
            MM_LOG_WARN("serving",
                        "ContinuousBatcher: rejecting submit — {} in flight >= "
                        "maxInflight {} (load shedding)",
                        inFlight, _maxInflight);
            return req;
        }
        // Per-tenant fairness — the authoritative hard cap for one caller.
        // Reject before the whole server is full so a single tenant flooding
        // requests cannot starve co-tenants of the shared slot budget. Scoped
        // by tenantId (empty label / disabled cap => never limited). This is a
        // 429 (your quota), not a 503 (server overload) — a distinct handle
        // flag so the HTTP layer can signal the two cases apart.
        if (_maxInflightPerTenant > 0 && !req->tenantId.empty()) {
            const std::size_t tenantInFlight = countTenantLocked(req->tenantId);
            if (tenantInFlight >= _maxInflightPerTenant) {
                req->error               = "tenant quota exceeded: too many "
                                           "concurrent requests for this key";
                req->tenantQuotaExceeded = true;
                req->done                = true;
                MM_LOG_WARN("serving",
                            "ContinuousBatcher: rejecting submit — tenant '{}' "
                            "has {} in flight >= maxInflightPerTenant {} "
                            "(per-tenant load shedding)",
                            req->tenantId, tenantInFlight,
                            _maxInflightPerTenant);
                return req;
            }
        }
        Pending p;
        p.req        = req;
        p.prompt     = std::move(prompt);
        p.maxNew     = maxNew;
        p.stopIds    = std::move(stopIds);
        p.sampling   = sampling;
        p.constraint = std::move(constraint);
        p.cacheScope = std::move(cacheScope);
        _waiting.push_back(std::move(p));
    }
    _cv.notify_all();
    return req;
}

std::size_t ContinuousBatcher::inflight() const {
    std::lock_guard<std::mutex> lk(_mtx);
    std::size_t n = _waiting.size();
    for (const auto& s : _slots) {
        if (s.occupied) ++n;
    }
    return n;
}

std::size_t ContinuousBatcher::activeSlots() const {
    std::lock_guard<std::mutex> lk(_mtx);
    std::size_t n = 0;
    for (const auto& s : _slots) {
        if (s.occupied) ++n;
    }
    return n;
}

std::size_t ContinuousBatcher::queueDepth() const {
    std::lock_guard<std::mutex> lk(_mtx);
    return _waiting.size();
}

std::size_t ContinuousBatcher::kvTokensInUse() const {
    std::lock_guard<std::mutex> lk(_mtx);
    std::size_t n = 0;
    for (const auto& s : _slots) {
        if (s.occupied) {
            n += s.pos;   // filled KV positions [0, pos) for this running slot
        }
    }
    return n;
}

std::size_t ContinuousBatcher::countTenantLocked(
        std::string_view tenantId) const {
    // Derive per-tenant occupancy from live state rather than a maintained
    // counter: the same tenant label rides on every waiting Pending and every
    // occupied Slot via its ServingRequest, and requests leave flight from six
    // different sites (prefill-stop, decode-stop, cancel, step-fail, shutdown,
    // reject). A scan here mirrors the global inflight() and cannot drift out
    // of sync the way a hand-decremented counter across those sites would. n is
    // bounded by maxInflight (tens), so the O(n) scan is trivial off the
    // once-per-request submit path.
    if (tenantId.empty()) {
        return 0;
    }
    std::size_t n = 0;
    for (const auto& p : _waiting) {
        if (p.req && p.req->tenantId == tenantId) ++n;
    }
    for (const auto& s : _slots) {
        if (s.occupied && s.req && s.req->tenantId == tenantId) ++n;
    }
    return n;
}

std::size_t ContinuousBatcher::inflightForTenant(
        std::string_view tenantId) const {
    std::lock_guard<std::mutex> lk(_mtx);
    return countTenantLocked(tenantId);
}

bool ContinuousBatcher::atCapacityForTenant(std::string_view tenantId) const {
    if (_maxInflightPerTenant == 0 || tenantId.empty()) {
        return false;
    }
    return inflightForTenant(tenantId) >= _maxInflightPerTenant;
}

void ContinuousBatcher::invalidatePrefixReuse() noexcept {
    _invalidatePrefix.store(true, std::memory_order_release);
    _cv.notify_all();
}

void ContinuousBatcher::cancel(const std::shared_ptr<ServingRequest>& req) {
    if (!req) return;
    std::lock_guard<std::mutex> rl(req->mtx);
    req->cancelled = true;
    // The worker checks `cancelled` each iteration; wake it in case it is
    // idle-waiting (no active slots) so a still-queued request is retired.
    _cv.notify_all();
}

void ContinuousBatcher::prefillSlotAdmitted(std::size_t slot) {
    // Snapshot the prompt + request handle under a short lock; the GPU prefill
    // runs without holding _mtx so submitters/streamers never block on it.
    std::vector<std::int32_t>       prompt;
    std::shared_ptr<ServingRequest> req;
    std::size_t                     start = 0;
    {
        std::lock_guard<std::mutex> lk(_mtx);
        if (!_slots[slot].occupied) {
            return;   // cancelled/retired before we got here
        }
        prompt = _slots[slot].prompt;   // copy: read outside the lock
        req    = _slots[slot].req;
        // 5.28.1.2.a — a warm continuation resumes from lcp: [0,start) KV rows +
        // SSM state are already resident in this slot, so prefill only the new
        // tokens. prefillSlot with startPos>0 reuses the KV view [0,startPos) and
        // does NOT re-zero the recurrence. 0 for a cold admit (full prefill).
        start  = _slots[slot].prefillStart;
    }
    const std::size_t L = prompt.size();
    if (L == 0 || start >= L) {
        return;
    }

    // 5.28.1.3 — warm reuse (start>0): the slot's live SSM sub-slab still holds
    // the PREVIOUS request's end-of-sequence state. Restore the interior
    // checkpoint captured at position `start` so the recurrence resumes there;
    // KV[0,start) is already resident (same slot, same prefix tokens). `start`
    // came from slotCkptBestPos, so a checkpoint at exactly `start` exists.
    // Queued before the prefill forward on the same stream — ordering holds.
    if (start > 0) {
        _engine.restoreSlotSsmCkptAtPos(slot, start);
    }

    // Ingest the prompt (from `start`) as chunked T>1 forwards; the final chunk
    // yields the first generated token (identical to the token-by-token step at
    // pos == promptLen-1).
    std::int32_t firstTok = -1;
    TokenLogprobs firstLp;   // 8.19.14 — captured on the last (token-producing) chunk
    // 5.28.1.2.b — the deepest block-aligned boundary (<= L); the only position the
    // cross-slot producer snapshots (one store entry per prefix). 0 if the prompt
    // is shorter than one chunk (nothing to cache).
    const std::size_t xslotDeepest =
        (_xslot && _prefillChunk > 0) ? (L / _prefillChunk) * _prefillChunk : 0;
    try {
        const std::size_t C = _prefillChunk;
        for (std::size_t p = start; p < L; p += C) {
            const std::size_t t    = std::min(C, L - p);
            const bool        last = (p + t == L);
            const std::span<const std::int32_t> chunk{prompt.data() + p, t};
            const auto tc0 = std::chrono::steady_clock::now();
            const std::int32_t tk = _engine.prefillSlot(
                slot, chunk, p, last, last ? &firstLp : nullptr);
            if (_prefillTrace) {
                MM_LOG_INFO("serving", "prefill-trace eager slot={} pos={} T={} ms={:.1f}",
                            slot, p, t, msSince(tc0));
            }
            if (last) {
                firstTok = tk;
            }
            // 5.28.1.3 — checkpoint the SSM+conv state at this chunk boundary
            // (position p+t) so a later continuation can resume from the largest
            // checkpoint <= its LCP. Captured after prefillSlot advanced the live
            // state to p+t; queued on the same stream (ordered before the next
            // chunk's forward). Interior granularity == prefill chunk size.
            if (_warmSlot) {
                _engine.captureSlotSsmCkpt(slot, p + t);
            }
            // 5.28.1.2.b PRODUCER — publish this prefix to the GLOBAL cross-slot
            // store: SSM+conv state (live now, at p+t) + KV[0,p+t). Queued on the
            // same stream BEFORE the next chunk's forward advances the live SSM
            // slab, so the copies read the correct state@(p+t) without a per-chunk
            // sync. Only the DEEPEST block boundary (largest 512-multiple <= L) is
            // cached — one entry per prefix (a later request sharing the full
            // prefix restores here and prefills only its divergent tail), which
            // keeps the store's working set = distinct prefixes, not prefixes x
            // boundaries (bench 09-21: caching every boundary blew the LRU cap).
            if (_xslot && (p + t) == xslotDeepest && xslotDeepest > 0) {
                _engine.snapshotSlotToPrefixImage(slot, xslotDeepest, prompt.data(),
                                                  slotReuseScope(slot));
            }
        }
    } catch (const std::exception& ex) {
        std::lock_guard<std::mutex> lk(_mtx);
        Slot& s = _slots[slot];
        if (s.occupied && s.req == req) {
            {
                std::lock_guard<std::mutex> rl(s.req->mtx);
                s.req->error = std::string("prefill failed: ") + ex.what();
                s.req->done  = true;
                s.req->cv.notify_all();
            }
            releaseXslotPin(s);
            endSlotKv(s);
            s.occupied = false;
            s.req.reset();
            s.prompt.clear();
        }
        return;
    }

    // 5.28.1.2.b (2b.2) — release cross-slot store images deferred by this
    // prefill's LRU evictions. Safe here: the chunk loop's last prefillSlot
    // already flushed, so every deferred image's fill-copies have completed.
    if (_xslot) {
        _engine.drainPrefixImageFrees();
    }

    commitPrefilledSlot(slot, req, firstTok, std::move(firstLp));
}

void ContinuousBatcher::commitPrefilledSlot(
        std::size_t slot, const std::shared_ptr<ServingRequest>& req,
        std::int32_t firstTok, TokenLogprobs firstLp) {
    // Commit: the slot enters decode at pos == promptLen with firstTok already
    // produced. (Only the worker thread admits/frees slots, so the slot cannot
    // have been re-used mid-prefill; the guards are defensive.)
    std::lock_guard<std::mutex> lk(_mtx);
    Slot& s = _slots[slot];
    if (!s.occupied || s.req != req) {
        return;
    }
    // 5.30.1 — the first generated token is the first reasoning token when
    // <think> was pre-opened; enforce the budget on it too (may force </think>).
    applyThinkBudget(s, firstTok);
    s.pos      = s.promptLen;
    // Eager prefill drives the slot through the `pos` state machine, not the
    // in-band `prefillPos` one. Mark the whole prompt as ingested so the true
    // mixed step (runMixedStep) treats this slot as decode-only and never
    // re-prefills it — the two prefill strategies are chosen per-slot at
    // admission (pressure gate) and must not both fire for one slot.
    s.prefillPos = s.promptLen;
    s.pendingPrefill = false;   // 5.21.21
    s.lastTok  = firstTok;
    s.produced = 1;
    // 5.28.1.3 — the resident match key is the prompt token sequence (NOT
    // prompt+reply: a re-embedded assistant reply does not re-tokenise to the same
    // ids). The interior SSM checkpoints were already captured at each prefill
    // chunk boundary (incl. promptLen) in prefillSlotAdmitted; a follow-up resumes
    // from the largest checkpoint <= its LCP. Just record the key here.
    if (_warmSlot) {
        s.residentTokens = s.prompt;
    }

    bool cancelled = false;
    {
        std::lock_guard<std::mutex> rl(s.req->mtx);
        cancelled = s.req->cancelled;
        // Prefill telemetry (set once, before the first token is observed): how
        // much of the prompt was served from the warm-slot/prefix cache vs freshly
        // prefilled, and the prefill wall time. Mirrors GenerateStats on the
        // single-session path so serving usage can report cached_tokens.
        s.req->promptTokens    = s.promptLen;
        s.req->cachedTokens    = s.prefillStart;
        s.req->prefilledTokens = s.promptLen - s.prefillStart;
        s.req->prefillMs       = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now()
                                     - s.admitAt).count();
        s.req->prefillSet      = true;
        if (!cancelled) {
            s.req->tokens.push_back(firstTok);
            s.req->logprobs.push_back(std::move(firstLp));   // 8.19.14
            s.req->cv.notify_all();
        }
    }
    const bool ctxFull = (s.pos + 1 >= _maxContext);
    const bool stop =
        cancelled || (_eosId >= 0 && firstTok == _eosId) || isStop(firstTok, s) ||
        s.produced >= s.maxNew || ctxFull;
    if (stop) {
        {
            std::lock_guard<std::mutex> rl(s.req->mtx);
            s.req->done = true;
            s.req->cv.notify_all();
        }
        // Keep the slot warm on a clean stop (EOS/maxNew) so a continuation can
        // resume; a cancelled request retires cold.
        retireSlot(slot, /*keepWarm=*/!cancelled);
    }
}

void ContinuousBatcher::resetSlotSampling(std::size_t slot) {
    compute::SamplingParams                    params;
    std::shared_ptr<model::ToolCallConstraint> constraint;
    std::vector<std::int32_t>                  prompt;
    {
        std::lock_guard<std::mutex> lk(_mtx);
        Slot& s = _slots[slot];
        if (!s.occupied || !s.samplingDirty) {
            return;
        }
        params          = s.sampling;
        constraint      = s.constraint;
        prompt          = s.prompt;
        s.samplingDirty = false;
    }
    _engine.setServingSlotSampling(slot, params, std::span<const std::int32_t>(prompt));
    _engine.setServingSlotToolConstraint(slot, constraint);
}

std::size_t ContinuousBatcher::advanceSlotPrefill(std::size_t slot, std::size_t budget) {
    std::vector<std::int32_t>       prompt;
    std::shared_ptr<ServingRequest> req;
    std::size_t                     p = 0;
    {
        std::lock_guard<std::mutex> lk(_mtx);
        const Slot& s = _slots[slot];
        if (!s.occupied || !s.pendingPrefill) {
            return 0;
        }
        prompt = s.prompt;   // copy: read outside the lock
        req    = s.req;
        p      = s.pos;      // prompt tokens already ingested
    }
    const std::size_t L = prompt.size();
    const std::size_t C = _prefillChunk;
    if (p >= L || budget == 0 || C == 0) {
        return 0;
    }
    const std::size_t xslotDeepest = _xslot ? (L / C) * C : 0;

    std::int32_t  firstTok = -1;
    TokenLogprobs firstLp;
    std::size_t   used = 0;
    try {
        while (p < L && used < budget) {
            // Chunk ends at the next C-aligned boundary (or the prompt end), so
            // checkpoints match the one-shot path even after the decode step has
            // fed single prompt tokens in between.
            // Never spend a budget REMAINDER on a sliver chunk: a long-context
            // prefill forward costs nearly as much for T=1..8 as for T=2048
            // (GB10 trace: 0.17-2.1 s per sliver, +7 s TTFT on 16k). Only the
            // first chunk of a call may be clipped to the budget (budget < C).
            const std::size_t full = std::min(C - (p % C), L - p);
            if (used > 0 && full > budget - used) {
                break;
            }
            const std::size_t t    = std::min(full, budget - used);
            const bool        last = (p + t == L);
            if (last) {
                resetSlotSampling(slot);   // no-op unless a discarded draw happened
            }
            const std::span<const std::int32_t> chunk{prompt.data() + p, t};
            const auto tc0 = std::chrono::steady_clock::now();
            const std::int32_t tk = _engine.prefillSlot(
                slot, chunk, p, last, last ? &firstLp : nullptr);
            if (_prefillTrace) {
                MM_LOG_INFO("serving", "prefill-trace interleave slot={} pos={} T={} ms={:.1f}",
                            slot, p, t, msSince(tc0));
            }
            if (last) {
                firstTok = tk;
            }
            p    += t;
            used += t;
            if (_warmSlot && (p % C == 0 || p == L)) {
                _engine.captureSlotSsmCkpt(slot, p);
            }
            if (_xslot && p == xslotDeepest && xslotDeepest > 0) {
                _engine.snapshotSlotToPrefixImage(slot, xslotDeepest, prompt.data(),
                                                  slotReuseScope(slot));
            }
        }
    } catch (const std::exception& ex) {
        std::lock_guard<std::mutex> lk(_mtx);
        Slot& s = _slots[slot];
        if (s.occupied && s.req == req) {
            {
                std::lock_guard<std::mutex> rl(s.req->mtx);
                s.req->error = std::string("prefill failed: ") + ex.what();
                s.req->done  = true;
                s.req->cv.notify_all();
            }
            releaseXslotPin(s);
            endSlotKv(s);
            s.occupied       = false;
            s.pendingPrefill = false;
            s.req.reset();
            s.prompt.clear();
        }
        return used;
    }

    if (p < L) {
        std::lock_guard<std::mutex> lk(_mtx);
        Slot& s = _slots[slot];
        if (s.occupied && s.req == req) {
            s.pos = p;
        }
        return used;
    }
    if (_xslot) {
        _engine.drainPrefixImageFrees();
    }
    commitPrefilledSlot(slot, req, firstTok, std::move(firstLp));
    return used;
}

void ContinuousBatcher::checkpointPendingSlot(std::size_t slot, std::size_t pos,
                                              const std::vector<std::int32_t>& prompt) {
    // Same capture rules as the one-shot chunk loop: warm SSM checkpoint at every
    // C-aligned boundary and at promptLen; the cross-slot store snapshot only at
    // the deepest C-aligned boundary. `prompt` must hold the tokens when _xslot
    // (only its size is used otherwise). The live state must sit at `pos`.
    const std::size_t C = _prefillChunk;
    const std::size_t L = prompt.size();
    if (C == 0) {
        return;
    }
    if (_warmSlot && (pos % C == 0 || pos == L)) {
        _engine.captureSlotSsmCkpt(slot, pos);
    }
    const std::size_t deepest = (L / C) * C;
    if (_xslot && deepest > 0 && pos == deepest) {
        // Deferred LRU frees drain after the next flushed forward.
        _engine.snapshotSlotToPrefixImage(slot, deepest, prompt.data(),
                                          slotReuseScope(slot));
    }
}

bool ContinuousBatcher::runFoldStep() {
    // One ragged forward over [0,nActive): every decoding slot contributes its
    // next token, every pending eager slot its next prompt chunk (budgeted,
    // C-aligned, no slivers; at least the 1-token feed row). Same substrate and
    // row semantics as runMixedStep, but driving the eager `pos` state machine
    // (checkpoints, cross-slot snapshot, commitPrefilledSlot) so warm-slot /
    // cross-slot reuse keep working. Returns false (and does nothing) unless a
    // pending slot and a decoding slot coexist with no in-band prefill.
    struct Row {
        enum class Kind : std::uint8_t { Hole, Decode, Prefill } kind{Kind::Hole};
        std::size_t newPos{0};
        bool        finishes{false};
    };
    std::size_t nActive = 0;
    std::vector<std::vector<std::int32_t>>       chunkStore;
    std::vector<std::uint8_t>                    holeMask;   // 5.21.29 idle holes
    std::vector<std::span<const std::int32_t>>   chunks;
    std::vector<std::size_t>                     startPos;
    std::vector<std::shared_ptr<ServingRequest>> reqs;
    std::vector<Row>                             rows;
    std::vector<std::size_t>                     resetFirst;
    {
        std::lock_guard<std::mutex> lk(_mtx);
        bool pending = false, decoding = false, inBand = false;
        for (std::size_t i = 0; i < _maxBatch; ++i) {
            const Slot& s = _slots[i];
            if (!s.occupied) continue;
            nActive = i + 1;
            if (s.pendingPrefill) {
                pending = true;
            } else if (_mixedStep && s.prefillPos < s.promptLen) {
                inBand = true;
            } else {
                decoding = true;
            }
        }
        if (!pending || !decoding || inBand || nActive == 0) {
            return false;
        }
        if (_prefillMaxRows <= nActive) {
            return false;
        }
        chunkStore.resize(nActive);
        holeMask.assign(nActive, 0);
        chunks.resize(nActive);
        startPos.assign(nActive, 0);
        reqs.resize(nActive);
        rows.assign(nActive, Row{});

        // Budget for prefill rows beyond the one row every slot gets.
        std::size_t extra = std::min(_interleaveTokens, _prefillMaxRows - nActive);
        const std::size_t C = _prefillChunk;
        // FCFS over pending slots for the budget.
        std::vector<std::size_t> order;
        for (std::size_t i = 0; i < nActive; ++i) {
            if (_slots[i].occupied && _slots[i].pendingPrefill) order.push_back(i);
        }
        std::stable_sort(order.begin(), order.end(), [this](std::size_t a, std::size_t b) {
            return _slots[a].admitAt < _slots[b].admitAt;
        });
        std::vector<std::size_t> take(nActive, 1);
        bool gaveAny = false;
        for (std::size_t i : order) {
            const Slot& s = _slots[i];
            const std::size_t full = std::min(C - (s.pos % C), s.promptLen - s.pos);
            if (full - 1 <= extra) {
                take[i] = full;
                extra  -= full - 1;
                gaveAny = true;
            } else if (!gaveAny && extra > 0) {
                take[i] = 1 + extra;   // budget < C: clipped first chunk
                extra   = 0;
                gaveAny = true;
            }   // else: 1-token feed row only (no sliver chunk)
        }

        for (std::size_t i = 0; i < nActive; ++i) {
            Slot& s = _slots[i];
            if (!s.occupied) {
                chunkStore[i] = {0};
                holeMask[i]   = 1;
                chunks[i]     = std::span<const std::int32_t>(chunkStore[i]);
                continue;
            }
            reqs[i] = s.req;
            if (s.pendingPrefill) {
                const std::size_t c = take[i];
                chunkStore[i].assign(s.prompt.begin() + s.pos,
                                     s.prompt.begin() + s.pos + c);
                startPos[i]      = s.pos;
                rows[i].kind     = Row::Kind::Prefill;
                rows[i].newPos   = s.pos + c;
                rows[i].finishes = (rows[i].newPos == s.promptLen);
                if (!rows[i].finishes) {
                    s.samplingDirty = true;
                } else if (s.samplingDirty) {
                    resetFirst.push_back(i);
                }
            } else {
                chunkStore[i] = { s.lastTok };
                startPos[i]   = s.pos;
                rows[i].kind  = Row::Kind::Decode;
            }
            chunks[i] = std::span<const std::int32_t>(chunkStore[i]);
        }
    }

    if (_xslot) {
        _engine.drainPrefixImageFrees();   // previous forward flushed
    }
    for (std::size_t si : resetFirst) {
        resetSlotSampling(si);
    }

    std::vector<std::int32_t>  outTok(nActive, -1);
    std::vector<TokenLogprobs> lps(nActive);
    const auto tf0 = std::chrono::steady_clock::now();
    try {
        _engine.prefillSlotsBatched(/*firstSlot=*/0, chunks, startPos,
                                    /*produceToken=*/true, outTok, &lps, holeMask);
    } catch (const std::exception& ex) {
        std::lock_guard<std::mutex> lk(_mtx);
        for (std::size_t i = 0; i < nActive; ++i) {
            Slot& s = _slots[i];
            if (s.occupied) {
                {
                    std::lock_guard<std::mutex> rl(s.req->mtx);
                    s.req->error = std::string("fold step failed: ") + ex.what();
                    s.req->done  = true;
                    s.req->cv.notify_all();
                }
                releaseXslotPin(s);
                endSlotKv(s);
                s.occupied       = false;
                s.pendingPrefill = false;
                s.req.reset();
                s.prompt.clear();
            }
        }
        _cv.notify_all();
        return true;
    }
    if (_prefillTrace) {
        std::size_t rowsTot = 0;
        for (const auto& c : chunks) rowsTot += c.size();
        MM_LOG_INFO("serving", "prefill-trace fold nSeq={} rows={} ms={:.1f}",
                    nActive, rowsTot, msSince(tf0));
    }

    struct Done {
        std::size_t                     slot;
        std::shared_ptr<ServingRequest> req;
        std::int32_t                    tok;
        TokenLogprobs                   lp;
    };
    std::vector<Done> done;
    std::vector<std::pair<std::size_t, std::size_t>> ckpts;   // (slot, pos)
    std::vector<std::vector<std::int32_t>>           ckptPrompts;
    bool freedSlot = false;
    {
        std::lock_guard<std::mutex> lk(_mtx);
        for (std::size_t i = 0; i < nActive; ++i) {
            Slot& s = _slots[i];
            if (rows[i].kind == Row::Kind::Hole || !s.occupied || s.req != reqs[i]) {
                continue;
            }
            bool cancelled = false;
            {
                std::lock_guard<std::mutex> rl(s.req->mtx);
                cancelled = s.req->cancelled;
            }
            if (cancelled) {
                {
                    std::lock_guard<std::mutex> rl(s.req->mtx);
                    s.req->done = true;
                    s.req->cv.notify_all();
                }
                s.pendingPrefill = false;
                retireSlot(i, /*keepWarm=*/false);
                freedSlot = true;
                continue;
            }
            if (rows[i].kind == Row::Kind::Prefill) {
                if (rows[i].finishes) {
                    done.push_back({i, s.req, outTok[i], std::move(lps[i])});
                } else {
                    s.pos = rows[i].newPos;
                    const std::size_t C = _prefillChunk;
                    const std::size_t deepest = (s.promptLen / C) * C;
                    if ((_warmSlot && s.pos % C == 0) || (_xslot && s.pos == deepest)) {
                        ckpts.emplace_back(i, s.pos);
                        ckptPrompts.push_back(_xslot ? s.prompt
                                                     : std::vector<std::int32_t>(s.promptLen));
                    }
                }
                continue;
            }
            // Decode row — identical bookkeeping to the decode step.
            std::int32_t t = outTok[i];
            applyThinkBudget(s, t);
            {
                std::lock_guard<std::mutex> rl(s.req->mtx);
                s.req->tokens.push_back(t);
                s.req->logprobs.push_back(std::move(lps[i]));
                s.req->cv.notify_all();
            }
            s.lastTok = t;
            ++s.produced;
            const bool ctxFull = (s.pos + 2 >= _maxContext);
            const bool stop = (_eosId >= 0 && t == _eosId) || isStop(t, s) ||
                              s.produced >= s.maxNew || ctxFull;
            if (stop) {
                {
                    std::lock_guard<std::mutex> rl(s.req->mtx);
                    s.req->done = true;
                    s.req->cv.notify_all();
                }
                retireSlot(i, /*keepWarm=*/true);
                freedSlot = true;
                continue;
            }
            ++s.pos;
        }
    }
    for (std::size_t k = 0; k < ckpts.size(); ++k) {
        checkpointPendingSlot(ckpts[k].first, ckpts[k].second, ckptPrompts[k]);
    }
    for (Done& d : done) {
        std::vector<std::int32_t> prompt;
        {
            std::lock_guard<std::mutex> lk(_mtx);
            const Slot& s = _slots[d.slot];
            if (!s.occupied || s.req != d.req) continue;
            prompt = _xslot ? s.prompt : std::vector<std::int32_t>(s.promptLen);
        }
        checkpointPendingSlot(d.slot, prompt.size(), prompt);
        commitPrefilledSlot(d.slot, d.req, d.tok, std::move(d.lp));
        freedSlot = true;
    }
    if (freedSlot) {
        _cv.notify_all();
    }
    return true;
}

void ContinuousBatcher::runPendingPrefills() {
    // Snapshot the pending set + whether anything is decoding. An in-band
    // (mixed-step) prefill in flight disables the budget: those iterations are
    // driven by runMixedStep, which must never see a pending eager slot.
    struct Pend {
        std::size_t slot;
        std::size_t remain;
        bool        freshCold;   // nothing ingested yet, prefill from 0
        std::chrono::steady_clock::time_point admitAt;
    };
    std::vector<Pend> pend;
    bool decoding = false;
    bool inBand   = false;
    {
        std::lock_guard<std::mutex> lk(_mtx);
        for (std::size_t i = 0; i < _maxBatch; ++i) {
            const Slot& s = _slots[i];
            if (!s.occupied) continue;
            if (s.pendingPrefill) {
                pend.push_back({i, s.promptLen - std::min(s.pos, s.promptLen),
                                s.prefillStart == 0 && s.pos == 0, s.admitAt});
            } else if (_mixedStep && s.prefillPos < s.promptLen) {
                inBand = true;
            } else {
                decoding = true;
            }
        }
    }
    if (pend.empty()) {
        return;
    }
    const bool        capped = decoding && !inBand;
    if (_prefillTrace) {
        MM_LOG_INFO("serving", "prefill-trace pending n={} decoding={} inBand={} capped={}",
                    pend.size(), decoding ? 1 : 0, inBand ? 1 : 0, capped ? 1 : 0);
    }
    std::size_t       budget = capped ? _interleaveTokens
                                      : std::numeric_limits<std::size_t>::max();
    // First come, first served — a long prompt is not starved by later short ones.
    std::stable_sort(pend.begin(), pend.end(),
                     [](const Pend& a, const Pend& b) { return a.admitAt < b.admitAt; });

    // Whole-prompt cold admits that fit the remaining budget go through the
    // cross-slot batched forward (one ragged forward per contiguous run), as
    // before; everything else (warm/cross-slot resumes, prompts larger than the
    // budget, partially ingested slots) advances chunk by chunk.
    std::vector<std::size_t> batched;
    std::vector<std::size_t> chunked;
    {
        std::size_t left = budget;
        for (const Pend& pd : pend) {
            const bool fits = !capped || pd.remain <= left;
            if (pd.freshCold && (_mixedBatchPrefill || _mixedStep) && fits) {
                batched.push_back(pd.slot);
                if (capped) left -= pd.remain;
            } else {
                chunked.push_back(pd.slot);
            }
        }
        budget = left;
    }
    std::sort(batched.begin(), batched.end());
    std::size_t r0 = 0;
    while (r0 < batched.size()) {
        std::size_t r1 = r0 + 1;
        while (r1 < batched.size() && batched[r1] == batched[r1 - 1] + 1) {
            ++r1;
        }
        prefillSlotRunBatched(
            std::span<const std::size_t>{batched.data() + r0, r1 - r0});
        r0 = r1;
    }
    // A remainder below a quarter chunk is not worth a forward (see the sliver
    // note in advanceSlotPrefill) once this iteration has already done work.
    const std::size_t minSlice = std::max<std::size_t>(1, _prefillChunk / 4);
    bool didWork = !batched.empty();
    for (std::size_t slot : chunked) {
        if (budget == 0 || (capped && didWork && budget < minSlice)) {
            break;
        }
        didWork = true;
        const std::size_t used = advanceSlotPrefill(slot, budget);
        if (capped) {
            budget -= std::min(used, budget);
        }
    }
}

void ContinuousBatcher::prefillSlotRunBatched(std::span<const std::size_t> run) {
    // Snapshot each slot's prompt + request under a short lock; GPU prefill runs
    // without _mtx. Slots in `run` are contiguous & ascending (run[k]==run[0]+k)
    // — required so runVarlenPrefill's state/block-table slices address as
    // base + firstSlot*stride + seq*stride.
    const std::size_t R = run.size();
    if (R == 0) {
        return;
    }
    std::vector<std::vector<std::int32_t>>       prompts(R);
    std::vector<std::shared_ptr<ServingRequest>> reqs(R);
    // Warm-slot / cross-slot resumes (prefillStart > 0) need the checkpoint
    // restore + tail-only prefill of prefillSlotAdmitted; the whole-prompt
    // batched forward below would recompute them from position 0.
    std::vector<bool> resume(R, false);
    {
        std::lock_guard<std::mutex> lk(_mtx);
        for (std::size_t k = 0; k < R; ++k) {
            const std::size_t slot = run[k];
            if (_slots[slot].occupied) {
                prompts[k] = _slots[slot].prompt;   // copy: read outside the lock
                reqs[k]    = _slots[slot].req;
                resume[k]  = _slots[slot].prefillStart > 0;
            }
        }
    }

    // Fail one slot's request with an error message (mirrors the single-slot
    // catch path). Caller holds no lock.
    auto failSlot = [this](std::size_t slot,
                           const std::shared_ptr<ServingRequest>& req,
                           const std::string& msg) {
        std::lock_guard<std::mutex> lk(_mtx);
        Slot& s = _slots[slot];
        if (s.occupied && s.req == req) {
            {
                std::lock_guard<std::mutex> rl(s.req->mtx);
                s.req->error = msg;
                s.req->done  = true;
                s.req->cv.notify_all();
            }
            releaseXslotPin(s);
            endSlotKv(s);
            s.occupied = false;
            s.req.reset();
            s.prompt.clear();
        }
    };

    // Greedily pack a batch of consecutive slots whose prompts each fit the
    // per-forward budget and whose summed tokens stay within _prefillMaxRows,
    // then prefill the whole batch in ONE ragged forward. A single prompt larger
    // than the budget can't be one-shot batched → prefill it alone via the
    // chunked single-slot path. (Sequential prompt ingestion within a slot is
    // still one forward per chunk; the win is batching ACROSS slots.)
    std::size_t k = 0;
    while (k < R) {
        // Skip slots that vanished before we snapshotted them.
        if (reqs[k] == nullptr || prompts[k].empty()) { ++k; continue; }

        const std::size_t Lk = prompts[k].size();
        if (Lk > _prefillMaxRows || resume[k]) {
            // Oversized prompt or warm/cross-slot resume: single-slot chunked
            // prefill (chunks to _prefillChunk-sized forwards, resumes from
            // prefillStart and captures the interior checkpoints).
            prefillSlotAdmitted(run[k]);
            ++k;
            continue;
        }

        // Grow a contiguous batch [k, j) within the token budget.
        std::size_t j = k, tokBudget = 0;
        std::vector<std::span<const std::int32_t>> chunks;
        while (j < R && reqs[j] != nullptr && !prompts[j].empty()) {
            const std::size_t Lj = prompts[j].size();
            if (Lj > _prefillMaxRows || resume[j]) break;    // handled alone above
            if (tokBudget + Lj > _prefillMaxRows) break;     // budget full
            chunks.emplace_back(prompts[j].data(), Lj);   // whole prompt from pos 0
            tokBudget += Lj;
            ++j;
        }

        const std::size_t N = chunks.size();
        std::vector<std::int32_t> firstTok(N, -1);
        std::vector<TokenLogprobs> lps(N);   // 8.19.14 (opt-in per slot)
        bool ok = true;
        const auto tb0 = std::chrono::steady_clock::now();
        // Warm-slot reuse needs the SSM state at a position <= the follow-up's
        // LCP. One whole-prompt forward only yields the state at promptLen,
        // which a follow-up never matches (its generation-prompt suffix
        // diverges a few tokens before L), so each prompt longer than
        // 2*kWarmTail is split once at D = L - kWarmTail: one ragged forward
        // over [0,D) of every slot, SSM checkpoint at D, then one over [D,L)
        // with checkpoint at L. GB10 qwen3.6 7k prompt: splitting at every C
        // boundary cost +18% cold TTFT, at the deepest C boundary +12%; the
        // short tail forward is the cheap one. Without a warm-slot consumer it
        // stays one forward per batch.
        //
        // 5.34.15.3 — the cross-slot store needs a snapshot at a block-aligned
        // position (GdnPrefixIndex block, 512 tok). When the store is on, the
        // split point is rounded down to that block, and the image is taken
        // there — still the same two forwards, so no extra cold-TTFT cost; the
        // tail forward just grows by < 512 tokens. Without this the batched
        // path (the default prefill under MIMIRMIND_MIXED_STEP=1) never fed the
        // store.
        constexpr std::size_t kWarmTail   = 64;
        constexpr std::size_t kXslotBlock = 512;   // == GdnPrefixIndex block size
        const bool splitTail = (_warmSlot || _xslot) && _prefillChunk > 0;
        std::vector<std::size_t> split(N, 0);
        for (std::size_t q = 0; q < N; ++q) {
            const std::size_t L = chunks[q].size();
            std::size_t D = (splitTail && L > 2 * kWarmTail) ? L - kWarmTail : 0;
            if (_xslot && D >= kXslotBlock) {
                D = (D / kXslotBlock) * kXslotBlock;
            } else if (!_warmSlot) {
                D = 0;   // store-only and no aligned block: one forward
            }
            split[q] = D;
        }
        std::vector<std::size_t> done(N, 0);
        std::size_t rounds = 0;
        try {
            for (bool any = true; any;) {
                any = false;
                std::size_t b = 0;
                while (b < N) {
                    if (done[b] >= chunks[b].size()) { ++b; continue; }
                    std::size_t e = b;
                    std::vector<std::span<const std::int32_t>> rc;
                    std::vector<std::size_t>                   rp;
                    std::vector<std::size_t>                   resetFirst;
                    {
                        std::lock_guard<std::mutex> lk(_mtx);
                        for (; e < N && done[e] < chunks[e].size(); ++e) {
                            const std::size_t L = chunks[e].size();
                            const std::size_t D = split[e];
                            const std::size_t t =
                                (done[e] == 0 && D > 0) ? D : L - done[e];
                            rc.push_back(chunks[e].subspan(done[e], t));
                            rp.push_back(done[e]);
                            Slot& sl = _slots[run[k + e]];
                            if (done[e] + t < L) {
                                sl.samplingDirty = true;   // this row's draw is discarded
                            } else if (sl.samplingDirty) {
                                resetFirst.push_back(run[k + e]);
                            }
                        }
                    }
                    for (std::size_t si : resetFirst) {
                        resetSlotSampling(si);
                    }
                    const std::size_t n = e - b;
                    std::vector<std::int32_t>  tok(n, -1);
                    std::vector<TokenLogprobs> lp(n);
                    _engine.prefillSlotsBatched(run[k + b], rc, rp,
                                                /*produceToken=*/true, tok, &lp);
                    for (std::size_t x = 0; x < n; ++x) {
                        const std::size_t q = b + x;
                        done[q] += rc[x].size();
                        if (done[q] == chunks[q].size()) {
                            firstTok[q] = tok[x];
                            lps[q]      = std::move(lp[x]);
                        }
                        if (_warmSlot && splitTail) {
                            _engine.captureSlotSsmCkpt(run[k + q], done[q]);
                        }
                        if (_xslot && split[q] > 0 && done[q] == split[q]) {
                            _engine.snapshotSlotToPrefixImage(run[k + q], split[q],
                                                              chunks[q].data(),
                                                              slotReuseScope(run[k + q]));
                        }
                    }
                    ++rounds;
                    any = true;
                    b   = e;
                }
            }
            if (_prefillTrace) {
                MM_LOG_INFO("serving",
                            "prefill-trace batched first={} n={} tok={} forwards={} ms={:.1f}",
                            run[k], N, tokBudget, rounds, msSince(tb0));
            }
        } catch (const std::exception& ex) {
            ok = false;
            const std::string msg = std::string("prefill failed: ") + ex.what();
            for (std::size_t b = 0; b < N; ++b) failSlot(run[k + b], reqs[k + b], msg);
        }
        if (ok && _xslot) {
            _engine.drainPrefixImageFrees();   // 5.34.15.3: forwards above flushed
        }
        if (ok) {
            for (std::size_t b = 0; b < N; ++b) {
                commitPrefilledSlot(run[k + b], reqs[k + b], firstTok[b],
                                    std::move(lps[b]));
            }
        }
        k = j;
    }
}

bool ContinuousBatcher::runMixedStep() {
    // ONE ragged forward over the active prefix [0,nActive) that folds each
    // slot's next PREFILL chunk (seqT>1, startPos=prefillPos) OR its DECODE token
    // (seqT=1, startPos=pos). runVarlenPrefill derives per-slot rope/KV/state and
    // returns each slot's last-row greedy token; we use it for decode slots and
    // for prefill slots that just completed their prompt, and discard it for
    // still-prefilling slots.

    // Retire-with-error helper (inline; runMixedStep is off the worker's `finish`).
    auto failReq = [](const std::shared_ptr<ServingRequest>& req, std::string err) {
        std::lock_guard<std::mutex> rl(req->mtx);
        if (!err.empty()) req->error = std::move(err);
        req->done = true;
        req->cv.notify_all();
    };

    std::size_t nActive = 0;
    std::vector<std::vector<std::int32_t>>       chunkStore;   // stable token storage
    std::vector<std::uint8_t>                    holeMask;     // 5.21.29 idle holes
    std::vector<std::span<const std::int32_t>>   chunks;
    std::vector<std::size_t>                     startPos;
    std::vector<std::shared_ptr<ServingRequest>> reqs;
    std::vector<char> prefilling, finishesPrefill;             // per slot flags
    std::vector<std::size_t> newPrefillPos;
    std::vector<std::size_t> resetMixed;   // 5.21.21 sampling re-apply before forward

    {
        std::lock_guard<std::mutex> lk(_mtx);
        for (std::size_t i = 0; i < _maxBatch; ++i) {
            if (_slots[i].occupied) nActive = i + 1;
        }
        if (nActive == 0) {
            return false;
        }
        chunkStore.resize(nActive);
        holeMask.assign(nActive, 0);
        chunks.resize(nActive);
        startPos.assign(nActive, 0);
        reqs.resize(nActive);
        prefilling.assign(nActive, 0);
        finishesPrefill.assign(nActive, 0);
        newPrefillPos.assign(nActive, 0);

        // Reserve 1 row per active slot; hand the remaining budget to prefill
        // chunks in slot order. Guarantees every slot contributes >=1 row and the
        // summed tokens never exceed _prefillMaxRows.
        std::size_t extraBudget =
            (_prefillMaxRows > nActive) ? _prefillMaxRows - nActive : 0;

        for (std::size_t i = 0; i < nActive; ++i) {
            Slot& s = _slots[i];
            if (!s.occupied) {
                chunkStore[i] = {0};   // hole: dummy 1-token row, result discarded
                holeMask[i]   = 1;
                chunks[i]     = std::span<const std::int32_t>(chunkStore[i]);
                continue;
            }
            reqs[i] = s.req;
            if (s.prefillPos < s.promptLen) {
                const std::size_t remain = s.promptLen - s.prefillPos;
                const std::size_t want   = std::min(_prefillChunk, remain);   // >=1
                const std::size_t take   = std::min(want - 1, extraBudget);
                extraBudget -= take;
                const std::size_t c = 1 + take;
                chunkStore[i].assign(s.prompt.begin() + s.prefillPos,
                                     s.prompt.begin() + s.prefillPos + c);
                chunks[i]          = std::span<const std::int32_t>(chunkStore[i]);
                startPos[i]        = s.prefillPos;
                prefilling[i]      = 1;
                newPrefillPos[i]   = s.prefillPos + c;
                finishesPrefill[i] = (newPrefillPos[i] == s.promptLen) ? 1 : 0;
                // 5.21.21 — an unfinished chunk's draw is discarded but still
                // advances the grammar/penalty state: re-apply it before the
                // chunk that yields the first real token.
                if (!finishesPrefill[i]) {
                    s.samplingDirty = true;
                } else if (s.samplingDirty) {
                    resetMixed.push_back(i);
                }
            } else {
                chunkStore[i] = { s.lastTok };   // decode: single token at pos
                chunks[i]     = std::span<const std::int32_t>(chunkStore[i]);
                startPos[i]   = s.pos;
            }
        }
    }

    for (std::size_t si : resetMixed) {
        resetSlotSampling(si);
    }
    if (_xslot) {
        _engine.drainPrefixImageFrees();   // 5.34.15.3: previous forward flushed
    }

    std::vector<std::int32_t> outTok(nActive, -1);
    std::vector<TokenLogprobs> lps(nActive);   // 8.19.14 (opt-in per slot)
    try {
        _engine.prefillSlotsBatched(/*firstSlot=*/0, chunks, startPos,
                                    /*produceToken=*/true, outTok, &lps, holeMask);
    } catch (const std::exception& ex) {
        // A forward failure poisons the whole batch — fail every active request.
        std::lock_guard<std::mutex> lk(_mtx);
        for (std::size_t i = 0; i < nActive; ++i) {
            if (_slots[i].occupied) {
                failReq(_slots[i].req, std::string("mixed step failed: ") + ex.what());
                releaseXslotPin(_slots[i]);
                endSlotKv(_slots[i]);
                _slots[i].occupied = false;
                _slots[i].req.reset();
                _slots[i].prompt.clear();
            }
        }
        return true;
    }

    bool freedSlot = false;
    {
        std::lock_guard<std::mutex> lk(_mtx);
        for (std::size_t i = 0; i < nActive; ++i) {
            Slot& s = _slots[i];
            if (!s.occupied || s.req != reqs[i]) {
                continue;   // hole, or retired/reused since snapshot
            }

            bool cancelled = false;
            {
                std::lock_guard<std::mutex> rl(s.req->mtx);
                cancelled = s.req->cancelled;
            }
            if (cancelled) {
                failReq(s.req, "");
                releaseXslotPin(s);
                endSlotKv(s);
                s.occupied = false; s.req.reset(); s.prompt.clear();
                freedSlot = true;
                continue;
            }

            bool decodeAdvance = false;   // decode slots ++pos after emitting
            if (prefilling[i]) {
                s.prefillPos = newPrefillPos[i];
                // 5.34.15.3 — feed the cross-slot store from the true mixed step
                // too (it never did: 0 store hits with MIMIRMIND_MIXED_STEP=1).
                // Same rule as the fold / one-shot paths: one snapshot at the
                // deepest chunk-aligned boundary, while the live state sits there.
                if (_xslot && _prefillChunk > 0) {
                    const std::size_t deepest =
                        (s.promptLen / _prefillChunk) * _prefillChunk;
                    if (deepest > 0 && s.prefillPos == deepest) {
                        _engine.snapshotSlotToPrefixImage(i, deepest, s.prompt.data(),
                                                          slotReuseScope(i));
                    }
                }
                if (!finishesPrefill[i]) {
                    continue;             // still prefilling — no token this step
                }
                s.pos = s.promptLen;      // first generated token lands at promptLen
            } else {
                decodeAdvance = true;
            }

            std::int32_t t = outTok[i];
            applyThinkBudget(s, t);   // 5.30.1 — may rewrite t to </think>
            {
                std::lock_guard<std::mutex> rl(s.req->mtx);
                s.req->tokens.push_back(t);
                s.req->logprobs.push_back(std::move(lps[i]));   // 8.19.14
                s.req->cv.notify_all();
            }
            s.lastTok = t;
            ++s.produced;
            // ctxFull: decode feeds the next token at pos+1 (needs +2 headroom);
            // a just-finished prefill feeds it at promptLen (needs +1).
            const bool ctxFull = decodeAdvance ? (s.pos + 2 >= _maxContext)
                                               : (s.pos + 1 >= _maxContext);
            const bool stop =
                (_eosId >= 0 && t == _eosId) || isStop(t, s) ||
                s.produced >= s.maxNew || ctxFull;
            if (stop) {
                {
                    std::lock_guard<std::mutex> rl(s.req->mtx);
                    s.req->done = true;
                    s.req->cv.notify_all();
                }
                releaseXslotPin(s);
                endSlotKv(s);
                s.occupied = false; s.req.reset(); s.prompt.clear();
                freedSlot = true;
                continue;
            }
            if (decodeAdvance) {
                ++s.pos;
            }
        }
    }
    return freedSlot;
}

void ContinuousBatcher::workerLoop() {
    using Step = InferenceEngine::ServingSlotStep;

    // Fail-and-drain helper: marks a request done, optionally with an error.
    auto finish = [](const std::shared_ptr<ServingRequest>& req,
                     std::string err) {
        std::lock_guard<std::mutex> rl(req->mtx);
        if (!err.empty()) req->error = std::move(err);
        req->done = true;
        req->cv.notify_all();
    };

    std::vector<Step>         steps;
    std::vector<std::int32_t> toks;

    while (true) {
        std::size_t nActive = 0;
        std::vector<std::size_t> toPrefill;   // slots admitted this iter (chunked)
        std::vector<std::size_t> ssmRestore;  // 5.21.21 pending warm/xslot resumes
        {
            std::unique_lock<std::mutex> lk(_mtx);

            if (!_running) {
                // Shutdown: cancel everything still in flight.
                for (auto& p : _waiting) {
                    p.req->cancelled = true;
                    finish(p.req, "batcher stopped");
                }
                _waiting.clear();
                for (auto& s : _slots) {
                    if (s.occupied) {
                        s.req->cancelled = true;
                        finish(s.req, "batcher stopped");
                        releaseXslotPin(s);
                        endSlotKv(s);
                        s.occupied = false;
                        s.req.reset();
                    }
                }
                return;
            }

            // 5.21-III PRESSURE GATE — decide this iteration's prefill strategy
            // for the true mixed step. Pressure = the wait queue still exceeds
            // free-slot capacity (a real backlog worth overlapping). Under
            // pressure, admit slots for in-band mixed prefill (folded with
            // decode); with no backlog, admit them for eager chunked prefill so
            // running decoders keep the fast decode-v2 path. The choice is fixed
            // per slot at admission — an in-flight prefill always finishes on the
            // strategy it started with (the `pos` vs `prefillPos` state machines
            // are not interchangeable mid-prompt).
            bool prefillPressure = true;
            if (_mixedStep && _mixedStepPressureGate) {
                std::size_t nFree = 0;
                for (std::size_t i = 0; i < _maxBatch; ++i) {
                    if (!_slots[i].occupied) ++nFree;
                }
                prefillPressure = (_waiting.size() > nFree);
            }
            // 5.21.21 — while an eager prefill is still pending (interleaved with
            // decode), admit new cold slots eagerly too: an in-band mixed-step
            // prefill must never run alongside a pending eager slot.
            if (_prefillInterleave && prefillPressure) {
                for (std::size_t i = 0; i < _maxBatch; ++i) {
                    if (_slots[i].occupied && _slots[i].pendingPrefill) {
                        prefillPressure = false;
                        break;
                    }
                }
            }

            // Admit waiting requests into free slots (lowest index first so
            // the active set stays a tight prefix). 5.21 Tier 1: cap admits per
            // iteration so a burst does not prefill all slots (serial, batch=1)
            // before any decode step runs — interleaves decode with prefill.
            std::size_t admitted = 0;
            // 5.34.15 — weights changed (rune apply/rollback): no resident KV
            // may be reused. Live requests are the caller's to quiesce.
            if (_invalidatePrefix.exchange(false, std::memory_order_acq_rel)) {
                for (std::size_t i = 0; i < _slots.size(); ++i) {
                    if (!_slots[i].occupied && _slots[i].resident) {
                        evictResidentKv(i);
                    }
                }
                MM_LOG_INFO("serving", "warm-slot: resident prefixes invalidated");
            }
            reclaimIdleKv();   // 5.21.29: idle slots give their blocks back

            // 5.28.1.3 — warm-slot pass FIRST: route a continuation back to a
            // resident slot and resume from the largest interior checkpoint <= the
            // token-LCP (its KV rows + that checkpoint's SSM state are in place),
            // prefilling only [reusePos, promptLen). Runs before the cold loop so
            // a continuation reclaims its warm slot before a cold admit could
            // evict it. No-op unless the GDN warm-slot capability is on.
            admitWarmSlots(admitted, toPrefill);

            // 5.28.1.2.b — CROSS-SLOT pass: for requests the same-slot warm pass
            // could not place, consult the GLOBAL prefix store. A hit restores a
            // shared prefix (SSM+conv+KV) produced by a now-recycled slot into a
            // fresh cold slot and prefills only the divergent tail — the
            // multi-tenant RAG win. Runs after the warm pass (same-slot reuse is
            // cheaper: no copy) and before the cold loop. Cap OFF unless _xslot.
            admitCrossSlots(admitted, toPrefill);

            admitColdSlots(admitted, toPrefill, prefillPressure);

            // 5.21.21 — eager admits become PENDING: runPendingPrefills ingests
            // them under the decode-interleave budget; `pos` tracks progress.
            if (_prefillInterleave) {
                for (std::size_t si : toPrefill) {
                    Slot& s = _slots[si];
                    s.pendingPrefill = true;
                    s.pos            = s.prefillStart;
                    if (s.prefillStart > 0) {
                        ssmRestore.push_back(si);
                    }
                }
            }

            // 5.21.31 — holes left by retires: move live requests down.
            if (_sharedKv && _condenseSlots) {
                std::vector<std::size_t> busy = toPrefill;
                busy.insert(busy.end(), ssmRestore.begin(), ssmRestore.end());
                condenseLiveSlots(busy);
            }

            for (std::size_t i = 0; i < _maxBatch; ++i) {
                if (_slots[i].occupied) nActive = i + 1;
            }

            if (nActive == 0) {
                // Idle: wait for a submit (or shutdown).
                _cv.wait(lk, [this] { return !_running || !_waiting.empty(); });
                continue;
            }
        }

        // --- Chunked prefill of newly-admitted slots (Increment A) --------
        // Each slot's whole prompt ingests as T>1 forwards over its own slot
        // (GPU work, no lock), then the slot enters decode at pos==promptLen
        // with its first generated token already pushed. When disabled
        // (_prefillChunk==0) toPrefill is empty and prompts ingest
        // token-by-token through the decode step below (legacy path).
        // Batch the ragged prefill forward when explicitly enabled, OR when the
        // true mixed step diverted a no-backlog burst to eager prefill: those
        // slots must still prefill in a dedicated BATCHED forward (not one serial
        // single-slot forward each), else the pressure gate would regress prefill
        // throughput back to the pre-5.21 serialization.
        if (_prefillInterleave) {
            // 5.21.21 — warm/cross-slot resumes: put the interior checkpoint's
            // SSM state back before the first chunk or fed token touches the slot
            // (same restore prefillSlotAdmitted does; queued on the stream).
            for (std::size_t si : ssmRestore) {
                std::size_t start = 0;
                {
                    std::lock_guard<std::mutex> lk(_mtx);
                    if (!_slots[si].occupied) continue;
                    start = _slots[si].prefillStart;
                }
                _engine.restoreSlotSsmCkptAtPos(si, start);
            }
            // vLLM-style: while slots decode, fold the budgeted prefill chunk(s)
            // and every decode token into ONE ragged forward (Qwen substrate).
            if (_interleaveFold && runFoldStep()) {
                continue;
            }
            runPendingPrefills();
        } else if (_mixedBatchPrefill || _mixedStep) {
            // 5.21-III MULTI-SLOT — batch each maximal CONTIGUOUS run of admitted
            // slots into ragged forwards. toPrefill is ascending (admit loop
            // iterates slot index ascending), so a run breaks only at a gap.
            std::size_t r0 = 0;
            while (r0 < toPrefill.size()) {
                std::size_t r1 = r0 + 1;
                while (r1 < toPrefill.size() &&
                       toPrefill[r1] == toPrefill[r1 - 1] + 1) {
                    ++r1;
                }
                prefillSlotRunBatched(
                    std::span<const std::size_t>{toPrefill.data() + r0, r1 - r0});
                r0 = r1;
            }
        } else {
            for (std::size_t si : toPrefill) {
                prefillSlotAdmitted(si);
            }
        }

        // --- 5.21-III TRUE MIXED STEP ------------------------------------
        // When enabled, prefill was NOT done eagerly above (toPrefill empty). If
        // any slot still has prompt tokens to ingest, run ONE ragged forward
        // that folds every slot's next prefill chunk OR decode token together,
        // then loop. Pure-decode iterations (nothing prefilling) fall through to
        // the optimized decode step below (paged decode-v2).
        if (_mixedStep) {
            bool anyPrefilling = false;
            {
                std::lock_guard<std::mutex> lk(_mtx);
                for (std::size_t i = 0; i < _maxBatch; ++i) {
                    if (_slots[i].occupied && !_slots[i].pendingPrefill &&
                        _slots[i].prefillPos < _slots[i].promptLen) {
                        anyPrefilling = true;
                        break;
                    }
                }
            }
            if (anyPrefilling) {
                const bool freed = runMixedStep();
                if (freed) _cv.notify_all();
                continue;   // iteration fully handled by the mixed forward
            }
        }

        // Snapshot per-slot step inputs under the lock; run the forward
        // outside it so submitters never block on a decode iteration.
        // Re-taken after prefill: a slot may have retired (eos on the first
        // token / cancel) and prefilled slots now sit at pos==promptLen.
        std::vector<std::size_t> resetBeforeStep;   // 5.21.21 final fed prompt token
        {
            std::unique_lock<std::mutex> lk(_mtx);
            nActive = 0;
            for (std::size_t i = 0; i < _maxBatch; ++i) {
                if (_slots[i].occupied) nActive = i + 1;
            }
            if (nActive == 0) {
                continue;   // everything retired during prefill — loop back
            }
            steps.resize(nActive);
            for (std::size_t i = 0; i < nActive; ++i) {
                Step st{};
                st.slot = static_cast<std::uint32_t>(i);
                if (_slots[i].occupied) {
                    const Slot& s = _slots[i];
                    const std::size_t p = s.pos;
                    st.token    = (p < s.promptLen) ? s.prompt[p] : s.lastTok;
                    st.pos      = static_cast<std::int32_t>(p);
                    st.seqStart = (p == 0);
                    // 5.21.21 — a pending eager prefill rides along as a
                    // prompt-feeding row. Its draw is discarded unless this is
                    // the last prompt token, which yields the first real token
                    // (sampling state re-applied first if a discard happened).
                    if (s.pendingPrefill) {
                        if (p + 1 < s.promptLen) {
                            _slots[i].samplingDirty = true;
                        } else if (s.samplingDirty) {
                            resetBeforeStep.push_back(i);
                        }
                    }
                } else {
                    // Idle hole inside the prefix: fresh 1-token dummy.
                    st.token = 0; st.pos = 0; st.seqStart = true; st.hole = true;
                }
                steps[i] = st;
            }
        }

        for (std::size_t si : resetBeforeStep) {
            resetSlotSampling(si);
        }

        toks.assign(nActive, 0);
        std::vector<TokenLogprobs> lps(nActive);   // 8.19.14 (opt-in per slot)
        const auto td0 = std::chrono::steady_clock::now();
        try {
            _engine.stepServing(steps, toks, &lps);
            if (_prefillTrace) {
                std::size_t nFeed = 0;
                for (const Step& st : steps) {
                    if (_slots[st.slot].occupied && _slots[st.slot].pendingPrefill) ++nFeed;
                }
                if (nFeed > 0 || msSince(td0) > 200.0) {
                    MM_LOG_INFO("serving", "prefill-trace decode nSeq={} feeders={} ms={:.1f}",
                                nActive, nFeed, msSince(td0));
                }
            }
        } catch (const std::exception& ex) {
            // A forward failure poisons the whole batch — fail every active
            // request rather than silently losing tokens.
            std::lock_guard<std::mutex> lk(_mtx);
            for (std::size_t i = 0; i < nActive; ++i) {
                if (_slots[i].occupied) {
                    finish(_slots[i].req, std::string("stepServing failed: ") + ex.what());
                    releaseXslotPin(_slots[i]);
                    endSlotKv(_slots[i]);
                    _slots[i].occupied = false;
                    _slots[i].req.reset();
                }
            }
            continue;
        }

        // Distribute sampled tokens + retire finished requests.
        bool freedSlot = false;
        struct FedDone {
            std::size_t                     slot;
            std::shared_ptr<ServingRequest> req;
            std::int32_t                    tok;
            TokenLogprobs                   lp;
        };
        std::vector<FedDone> fedDone;   // 5.21.21 pending prefills completed here
        {
            std::lock_guard<std::mutex> lk(_mtx);
            for (std::size_t i = 0; i < nActive; ++i) {
                if (!_slots[i].occupied) continue;
                Slot& s = _slots[i];

                // Client-requested cancellation: retire + free immediately.
                bool cancelled = false;
                {
                    std::lock_guard<std::mutex> rl(s.req->mtx);
                    cancelled = s.req->cancelled;
                }
                if (cancelled) {
                    finish(s.req, "");
                    retireSlot(i, /*keepWarm=*/false);
                    freedSlot = true;
                    continue;
                }

                // 5.28.1.2.a' — residentTokens stays == the PROMPT (the match key
                // + the position of the end-of-prompt SSM checkpoint taken at
                // commit). We deliberately do NOT extend it with generated tokens:
                // the reusable checkpoint sits at promptLen, and a follow-up only
                // shares the prompt prefix anyway (the reply does not re-tokenise
                // identically). Decode still advances the live SSM sub-slab; the
                // checkpoint copy taken at commit preserves the promptLen state.

                // 5.21.21 — pending eager prefill: the step ingested prompt[pos].
                // The last prompt token's draw is the first generated token —
                // committed below like the chunked path's (outside the lock).
                if (s.pendingPrefill) {
                    if (s.pos + 1 >= s.promptLen) {
                        fedDone.push_back({i, s.req, toks[i], std::move(lps[i])});
                    } else {
                        ++s.pos;
                    }
                    continue;
                }

                const bool isGen = (s.pos + 1 >= s.promptLen);
                if (isGen) {
                    std::int32_t t = toks[i];
                    applyThinkBudget(s, t);   // 5.30.1 — may rewrite t to </think>
                    {
                        std::lock_guard<std::mutex> rl(s.req->mtx);
                        s.req->tokens.push_back(t);
                        s.req->logprobs.push_back(std::move(lps[i]));   // 8.19.14
                        s.req->cv.notify_all();
                    }
                    s.lastTok = t;
                    ++s.produced;
                    const bool ctxFull = (s.pos + 2 >= _maxContext);
                    const bool stop =
                        (_eosId >= 0 && t == _eosId) || isStop(t, s) ||
                        s.produced >= s.maxNew || ctxFull;
                    if (stop) {
                        {
                            std::lock_guard<std::mutex> rl(s.req->mtx);
                            s.req->done = true;
                            s.req->cv.notify_all();
                        }
                        // Clean stop (EOS/stop-id/maxNew/ctxFull): keep the slot
                        // warm so a pure-continuation follow-up can resume its
                        // KV+SSM instead of re-prefilling.
                        retireSlot(i, /*keepWarm=*/true);
                        freedSlot = true;
                        continue;
                    }
                }
                ++s.pos;
            }
        }
        // 5.21.21 — the decode step ingested the final prompt token of these
        // pending slots: the live SSM state now sits at promptLen. Take the
        // end-of-prompt checkpoint / cross-slot snapshot the chunked path would
        // have taken, then commit exactly like a chunked prefill.
        for (FedDone& fd : fedDone) {
            std::vector<std::int32_t> prompt;
            {
                std::lock_guard<std::mutex> lk(_mtx);
                const Slot& s = _slots[fd.slot];
                if (!s.occupied || s.req != fd.req) continue;
                if (_xslot) prompt = s.prompt;
                else        prompt.resize(s.promptLen);
            }
            checkpointPendingSlot(fd.slot, prompt.size(), prompt);
            commitPrefilledSlot(fd.slot, fd.req, fd.tok, std::move(fd.lp));
            freedSlot = true;   // commit may retire (EOS / maxNew) — wake admits
        }
        if (freedSlot) {
            _cv.notify_all();  // a slot opened — let waiting requests admit
        }
    }
}

void ContinuousBatcher::admitWarmSlots(std::size_t& admitted,
                                        std::vector<std::size_t>& toPrefill) {
            if (_warmSlot) {
                for (auto it = _waiting.begin();
                     it != _waiting.end() &&
                     (_admitPerIter == 0 || admitted < _admitPerIter); ) {
                    std::size_t reusePos = 0;
                    std::size_t ws = findWarmSlot(it->prompt, it->runeSet, it->cacheScope, reusePos);
                    if (ws == std::numeric_limits<std::size_t>::max()) {
                        ++it;
                        continue;
                    }
                    ws = compactSlot(ws);   // 5.21.30: resident moves down, no copy
                    Slot& s = _slots[ws];
                    const std::size_t need = kvNeed(it->prompt.size(), it->maxNew);
                    // 5.34.15: the slab KV-token budget — the slot's backed rows
                    // count once; over budget -> the cold pass decides (reclaim
                    // or wait).
                    if (!_kvBudget.fitsOn(ws, need)) {
                        ++it;
                        continue;
                    }
                    // 5.21.29: the continuation's blocks first (the slot keeps its
                    // resident prefix); short pool -> it waits for the cold pass.
                    if (!reserveSlotKvForAdmit(ws, need)) {
                        ++it;
                        continue;
                    }
                    // 5.34.15: walk the slab back to the resume point so the
                    // prefill appends at reusePos (no-op on the paged pool).
                    if (!_engine.servingResumeSlotKv(ws, reusePos)) {
                        evictResidentKv(ws);
                        ++it;
                        continue;
                    }
                    // Compute the token-LCP against the resident sequence so we can
                    // prune the diverged tail (checkpoints > LCP are from the
                    // previous request and would be WRONG to reuse next time).
                    std::size_t lcp = 0;
                    const std::size_t lim =
                        std::min(s.residentTokens.size(), it->prompt.size());
                    while (lcp < lim && s.residentTokens[lcp] == it->prompt[lcp]) {
                        ++lcp;
                    }
                    _engine.pruneSlotSsmCkpts(ws, lcp);
                    s.occupied     = true;
                    s.resident     = false;
                    releaseXslotPin(s);   // 5.28.1.2.b — same-slot reuse, no store pin
                    s.req          = std::move(it->req);
                    s.prompt       = std::move(it->prompt);
                    s.promptLen    = s.prompt.size();
                    initThinkState(s);   // 5.30.1 thinking-token-budget
                    s.pos          = 0;
                    s.lastTok      = 0;
                    s.maxNew       = it->maxNew;
                    s.produced     = 0;
                    s.stopIds      = std::move(it->stopIds);
                    s.prefillPos   = 0;
                    s.pendingPrefill = false;
                    s.samplingDirty  = false;
                    s.sampling       = it->sampling;
                    s.constraint     = it->constraint;
                    s.prefillStart = reusePos;   // resume from the interior checkpoint
                    s.runeSet      = it->runeSet;
                    s.cacheScope   = it->cacheScope;
                    s.admitAt      = std::chrono::steady_clock::now();
                    if (_kvBudget.enabled()) {
                        _kvBudget.onAdmit(ws, need);   // 5.34.15
                    }
                    _engine.setServingSlotSampling(
                        ws, it->sampling, std::span<const std::int32_t>(s.prompt));
                    _engine.setServingSlotToolConstraint(ws, it->constraint);
                    it = _waiting.erase(it);
                    if (_prefillChunk > 0 && s.promptLen > reusePos) {
                        toPrefill.push_back(ws);
                    }
                    ++admitted;
                    MM_LOG_INFO("serving",
                                "warm-slot HIT: slot={} resume@{} tok (LCP {}), "
                                "prefill only {} new tok (of {}) — {} resumed",
                                ws, reusePos, lcp, s.promptLen - reusePos, s.promptLen,
                                _attnWarmSlot ? "KV" : "KV+SSM");
                }
            }
}

void ContinuousBatcher::admitCrossSlots(std::size_t& admitted,
                                         std::vector<std::size_t>& toPrefill) {
            if (_xslot) {
                for (auto it = _waiting.begin();
                     it != _waiting.end() &&
                     (_admitPerIter == 0 || admitted < _admitPerIter); ) {
                    std::size_t   xpos = 0;
                    std::uint64_t xpid = 0;
                    if (!_engine.lookupPrefixImage(it->prompt, xpos, xpid,
                                                   reuseScope(it->cacheScope, it->runeSet)) ||
                        xpos == 0 || xpos >= it->prompt.size()) {
                        ++it;
                        continue;   // no usable cross-slot prefix -> cold loop
                    }
                    std::size_t i = pickColdSlot();
                    if (i == std::numeric_limits<std::size_t>::max()) {
                        break;      // no free slot this iteration
                    }
                    i = compactSlot(i);   // 5.21.30
                    // 5.21.29: blocks for the whole request before the copy-IN.
                    if (!reserveSlotKvForAdmit(i, kvNeed(it->prompt.size(), it->maxNew))) {
                        break;      // shared KV pool short: wait (FIFO)
                    }
                    // Copy the stored SSM+conv+KV[0,xpos) into the chosen slot.
                    // If the entry was evicted between lookup and here, fall back
                    // to the cold loop for this request.
                    if (!_engine.restorePrefixImageToSlot(i, xpid)) {
                        ++it;
                        continue;
                    }
                    _engine.acquirePrefixImage(xpid);   // pin for the slot lifetime
                    Slot& s = _slots[i];
                    // The cold pick may land on a warm-RESIDENT slot: wipe its
                    // stale interior checkpoint ring so prefillSlotAdmitted's
                    // same-slot restoreSlotSsmCkptAtPos(xpos) is a no-op and the
                    // cross-slot SSM we just copied in survives.
                    _engine.clearSlotSsmCkpts(i);
                    s.occupied     = true;
                    s.resident     = false;
                    s.xslotPayload = xpid;
                    s.req          = std::move(it->req);
                    s.prompt       = std::move(it->prompt);
                    s.promptLen    = s.prompt.size();
                    initThinkState(s);   // 5.30.1 thinking-token-budget
                    s.pos          = 0;
                    s.lastTok      = 0;
                    s.maxNew       = it->maxNew;
                    s.produced     = 0;
                    s.stopIds      = std::move(it->stopIds);
                    s.prefillPos   = 0;
                    s.pendingPrefill = false;
                    s.samplingDirty  = false;
                    s.sampling       = it->sampling;
                    s.constraint     = it->constraint;
                    s.prefillStart = xpos;   // KV+SSM for [0,xpos) copied in
                    s.runeSet      = it->runeSet;   // 5.34.15
                    s.cacheScope   = it->cacheScope;
                    s.admitAt      = std::chrono::steady_clock::now();
                    _engine.setServingSlotSampling(
                        i, it->sampling, std::span<const std::int32_t>(s.prompt));
                    _engine.setServingSlotToolConstraint(i, it->constraint);
                    it = _waiting.erase(it);
                    if (_prefillChunk > 0 && s.promptLen > xpos) {
                        toPrefill.push_back(i);
                    }
                    ++admitted;
                    MM_LOG_INFO("serving",
                                "GDN cross-slot HIT: slot={} resume@{} tok, prefill "
                                "only {} new tok (of {}) — KV+SSM copied from store",
                                i, xpos, s.promptLen - xpos, s.promptLen);
                }
            }
}

void ContinuousBatcher::admitColdSlots(std::size_t& admitted,
                                       std::vector<std::size_t>& toPrefill,
                                       bool prefillPressure) {
            while (!_waiting.empty()) {
                if (_admitPerIter != 0 && admitted >= _admitPerIter) break;
                // 5.28.1.3 LRU-preserve: prefer a truly-cold free slot so a
                // resident (warm) slot is only evicted under real slot pressure
                // (LRU). Identical to the old lowest-free pick when the warm-slot
                // capability is off (no slot is ever resident then).
                std::size_t i = std::numeric_limits<std::size_t>::max();
                std::size_t need = 0;
                if (_kvBudget.enabled()) {
                    // 5.34.35 — place the head request where it costs the least
                    // new KV memory; reclaim idle slots' pages if needed; else
                    // wait (FIFO) until a running request ends.
                    const Pending& head = _waiting.front();
                    need = kvNeed(head.prompt.size(), head.maxNew);
                    // 5.34.15 / 5.34.15.2: plan over cold (non-resident) free
                    // slots first; a warm slot is only given up when nothing
                    // else fits, and then the least recently used one first.
                    std::vector<std::uint8_t> isFree(_slots.size(), 0);
                    std::vector<std::size_t> residents;
                    for (std::size_t k = 0; k < _slots.size(); ++k) {
                        isFree[k] = (_slots[k].occupied || _slots[k].resident) ? 0 : 1;
                        if (!_slots[k].occupied && _slots[k].resident) {
                            residents.push_back(k);
                        }
                    }
                    std::sort(residents.begin(), residents.end(),
                              [this](std::size_t a, std::size_t b) {
                                  return _slots[a].residentTick < _slots[b].residentTick;
                              });
                    const auto plan = _kvBudget.planKeepingWarm(need, isFree, residents);
                    bool reclaimed = plan.slot != KvTokenBudget::kNoSlot;
                    for (const std::size_t r : plan.reclaim) {
                        const std::size_t hw = _kvBudget.highWater(r);
                        if (!_engine.releaseServingSlotKv(r)) {
                            reclaimed = false;
                            break;
                        }
                        _kvBudget.onReclaim(r);
                        if (_slots[r].resident) {
                            evictResidentKv(r);   // 5.34.15: its KV is gone
                        }
                        MM_LOG_INFO("serving",
                                    "KV budget: released idle slot {} ({} tokens)",
                                    r, hw);
                    }
                    if (!reclaimed) {
                        if (!_kvWaitLogged) {
                            MM_LOG_INFO("serving",
                                        "KV budget: request waits — needs {} tokens, "
                                        "{} of {} committed, {} queued",
                                        need, _kvBudget.committed(),
                                        _kvBudget.budgetTokens(), _waiting.size());
                            _kvWaitLogged = true;
                        }
                        break;
                    }
                    _kvWaitLogged = false;
                    i = plan.slot;
                } else {
                    i = pickColdSlot();
                    if (i != std::numeric_limits<std::size_t>::max()) {
                        i = compactSlot(i);   // 5.21.30
                    }
                }
                if (i == std::numeric_limits<std::size_t>::max()) {
                    break;   // no free slot this iteration
                }
                // 5.21.29: shared KV pool — back the whole request (prompt +
                // max_tokens) before admitting; otherwise it waits (FIFO).
                if (!reserveSlotKvForAdmit(i, kvNeed(_waiting.front().prompt.size(),
                                                     _waiting.front().maxNew))) {
                    break;
                }
                Pending p = std::move(_waiting.front());
                _waiting.pop_front();
                Slot& s     = _slots[i];
                s.occupied  = true;
                releaseXslotPin(s);   // 5.28.1.2.b — cold full prefill, no store pin
                s.req       = std::move(p.req);
                s.prompt    = std::move(p.prompt);
                s.promptLen = s.prompt.size();
                initThinkState(s);   // 5.30.1 thinking-token-budget
                s.pos       = 0;
                s.lastTok   = 0;
                s.maxNew    = p.maxNew;
                s.produced  = 0;
                s.stopIds   = std::move(p.stopIds);
                s.prefillPos = 0;   // 5.21-III mixed step: start prefilling in-band
                s.pendingPrefill = false;
                s.samplingDirty  = false;
                s.sampling       = p.sampling;
                s.constraint     = p.constraint;
                if (_kvBudget.enabled()) {
                    _kvBudget.onAdmit(i, need);   // 5.34.35
                }
                // 5.28.1.3 — cold admit: this may land on a resident (warm) slot;
                // evict it. Prefill from 0 so the first chunk's startPos==0
                // re-zeros the recurrence via seqStart, drop the stale token
                // history so findWarmSlot never matches this fresh request, and
                // free the slot's stale interior-checkpoint ring.
                s.prefillStart = 0;
                s.runeSet      = p.runeSet;   // 5.34.15
                s.cacheScope   = p.cacheScope;
                s.admitAt      = std::chrono::steady_clock::now();
                s.resident     = false;
                s.residentTokens.clear();
                _engine.clearSlotSsmCkpts(i);
                // 8.19.5: push the request's sampling params into the slot
                // before any forward touches it (first prefill token + every
                // decode step honour them); the prompt seeds the M7f penalty
                // window. Only the worker thread admits slots and drives
                // stepServing, so no extra synchronisation.
                _engine.setServingSlotSampling(
                    i, p.sampling,
                    std::span<const std::int32_t>(s.prompt));
                _engine.setServingSlotToolConstraint(i, p.constraint);  // 8.19.13.2
                // Chunked prefill: the whole prompt ingests as one or more
                // T>1 forwards (prefillSlotAdmitted splits it into
                // _prefillChunk-sized chunks, each carrying KV + recurrent
                // state forward), replacing token-by-token prompt ingestion.
                // The TRUE mixed step (_mixedStep) instead prefills in-band with
                // decode — no eager prefill, so it skips toPrefill. Under the
                // pressure gate, a mixed-step slot admitted with no backlog still
                // takes the eager path (keeps live decoders on the fast path).
                const bool eagerPrefill =
                    !_mixedStep || (_mixedStepPressureGate && !prefillPressure);
                if (_prefillChunk > 0 && s.promptLen > 0 && eagerPrefill) {
                    toPrefill.push_back(i);
                }
                ++admitted;
            }
}


} // namespace mimirmind::runtime::serving
