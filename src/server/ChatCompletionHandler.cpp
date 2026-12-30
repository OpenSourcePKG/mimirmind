// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/ChatCompletionHandler.hpp"

#include "server/ApiHelpers.hpp"
#include "server/ChatRequestParser.hpp"
#include "server/ChatResponseBuilder.hpp"
#include "server/PromptTrimmer.hpp"
#include "server/RequestDispatcher.hpp"
#include "server/RequestTracker.hpp"
#include "server/SessionTracker.hpp"
#include "server/SseEncoder.hpp"
#include "server/TenantMetrics.hpp"
#include "server/LogprobsBuilder.hpp"
#include "server/IToolCallParser.hpp"
#include "server/ToolCallExtractor.hpp"
#include "server/ToolCallParserRegistry.hpp"
#include "server/ThinkingPolicy.hpp"

#include "model/ResponseCleaner.hpp"
#include "model/ToolCallConstraint.hpp"
#include "server/BatcherRunner.hpp"
#include "server/ChatStreamState.hpp"
#include "server/InflightKeyRegistry.hpp"
#include "server/ToolCallSalvage.hpp"
#include "model/ToolCallParser.hpp"
#include "model/ToolCallStreamDetector.hpp"
#include "model/Tokenizer.hpp"
#include "model/chat/JinjaChatTemplate.hpp"
#include "core/log/Log.hpp"
#include "core/security/ScopedTenant.hpp"
#include "runtime/CudaContextPoison.hpp"
#include "runtime/serving/ContinuousBatcher.hpp"
#include "runtime/spec/SpeculativeDecoder.hpp"
#include "runtime/thermal/ThermalGuard.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <cctype>
#include <span>
#include <string>

namespace mimirmind::server {

using nlohmann::json;

namespace {

/// Resolve a model-emitted tool name to an OFFERED tool (8.19.13.1): exact
/// match first, then case-insensitive (kills `read` vs `Read`, `write` vs
/// `Write`), then — when exactly one tool is offered — the sole tool (kills a
/// canonical-name prior like coder-next's `run_shell_command` for an offered
/// `run_command`). Returns "" when nothing plausibly matches, so a genuinely
/// unknown name is not silently rewritten in a multi-tool request.
inline std::string resolveOfferedName(const std::string& name,
                                      std::span<const model::ToolSpec> specs) {
    for (const auto& s : specs) {
        if (s.name == name) { return name; }
    }
    const auto lower = [](std::string s) {
        for (char& c : s) { c = static_cast<char>(std::tolower(
                                static_cast<unsigned char>(c))); }
        return s;
    };
    const std::string ln = lower(name);
    for (const auto& s : specs) {
        if (lower(s.name) == ln) { return s.name; }
    }
    if (specs.size() == 1) { return specs.front().name; }
    return {};
}

/// Apply resolveOfferedName to every call, logging a remap.
inline void normalizeToolCallNames(std::vector<model::ToolCall>& calls,
                                   std::span<const model::ToolSpec> specs) {
    for (auto& c : calls) {
        const std::string resolved = resolveOfferedName(c.name, specs);
        if (!resolved.empty() && resolved != c.name) {
            MM_LOG_INFO("server",
                        "tool-call name '{}' normalised to offered tool '{}'",
                        c.name, resolved);
            c.name = resolved;
        }
    }
}

/// The 8.19.13.2 token-mask gate. 8.19.13.3: default ON (server-decided — this
/// is what vLLM/llama.cpp do for tool calls, and it is the only thing that
/// makes tool_choice:"required" structurally leak-proof). Opt-OUT rollback
/// hatch only: MIMIRMIND_TOOL_GRAMMAR=0 disables the mask (e.g. to A/B a
/// suspected regression); unset or any other value keeps it ON.
inline bool toolGrammarEnabled() {
    static const bool on = []() {
        const char* e = std::getenv("MIMIRMIND_TOOL_GRAMMAR");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

/// Build the per-request tool-call grammar constraint (8.19.13.2). Active for a
/// non-empty toolset with tool_choice != "none" while the mask is enabled;
/// returns nullptr otherwise so the sampler is untouched.
inline std::shared_ptr<model::ToolCallConstraint> makeToolConstraint(
        std::span<const model::ToolSpec> tools, const model::Tokenizer& tok,
        const std::string& toolChoice, model::ChatTemplate::ToolFormat toolFormat,
        std::string_view forcedToolOpener) {
    if (!toolGrammarEnabled() || tools.empty() || toolChoice == "none") {
        return nullptr;
    }
    // 8.25.12 — Hermes JSON (Kolibri-1, Qwen2.5). With the "<tool_call>\n"
    // opener prefilled (tool_choice required or a named tool) the generated
    // span IS the call body: force it to a schema-valid JSON call. auto stays
    // unconstrained, like vLLM (the XML grammar below never fires on JSON).
    if (toolFormat == model::ChatTemplate::ToolFormat::HermesJson) {
        if (toolChoice != "required" || forcedToolOpener.empty()) {
            return nullptr;
        }
        return model::ToolCallConstraint::forHermesJsonCall(tools, tok);
    }
    // 8.19.13.3: trigger-dispatched for BOTH auto and required. The
    // QwenChatML "required" forced-opener prefills only `<tool_call>\n` (see
    // toolCallOpenerIds) — NOT `<function=`, which is the TagDispatch trigger.
    // So the model still emits `<function=` itself; the trigger fires and the
    // grammar then masks NAME (to an offered tool) + parameter keys from that
    // point, killing the `<parameter=`/`<|im_end|>`-into-the-NAME leak while
    // keeping the block parseable (`<function=NAME>…` is what parseQwenXml
    // keys on). Body-rooted (assumeOpenerConsumed=true) is reserved for the
    // salvage re-decode, which prefills the fuller `<tool_call>\n<function=`.
    auto c = std::make_shared<model::ToolCallConstraint>(tools, tok);
    return c->active() ? c : nullptr;
}

/// 8.19.13.4 — pick the decode-time grammar constraint for the PRIMARY decode:
/// the tool-call grammar when tools are offered, else a `response_format` JSON
/// grammar when the client asked for json_object / json_schema (enforced, not
/// best-effort). Shares the MIMIRMIND_TOOL_GRAMMAR=0 kill-switch. Returns
/// nullptr (sampler untouched) otherwise. NOTE: JSON mode roots the grammar at
/// token 0, so it assumes thinking is OFF (the server default) — an explicit
/// enable_thinking=true together with a JSON response_format is contradictory
/// and the JSON grammar wins (no <think> can be emitted).
inline std::shared_ptr<model::ToolCallConstraint> makeDecodeConstraint(
        std::span<const model::ToolSpec> tools, const std::string& toolChoice,
        model::ChatTemplate::ToolFormat toolFormat, std::string_view forcedToolOpener,
        ResponseFormat responseFormat, std::string_view jsonSchema,
        const model::Tokenizer& tok) {
    if (!tools.empty()) {
        return makeToolConstraint(tools, tok, toolChoice, toolFormat, forcedToolOpener);
    }
    if (!toolGrammarEnabled()) { return nullptr; }
    if (responseFormat == ResponseFormat::JsonObject) {
        return model::ToolCallConstraint::forResponseFormatJson(tok, {});
    }
    if (responseFormat == ResponseFormat::JsonSchema) {
        return model::ToolCallConstraint::forResponseFormatJson(tok, jsonSchema);
    }
    return nullptr;
}


/// True if any parsed call names a non-offered tool OR omits a required schema
/// parameter — i.e. the call is structurally incomplete and the client would
/// reject it (`required parameter … missing`). Drives the grammar-forced
/// re-decode (8.19.13.2): a model that drifts to a non-`<function=` tool-call
/// dialect (seen under agent system prompts) slips past the trigger-dispatched
/// mask and closes with empty args, which this catches.
inline bool callsMissingRequired(
        const std::vector<model::ToolCall>& calls,
        std::span<const model::ToolSpec>    tools) {
    for (const auto& c : calls) {
        const model::ToolSpec* spec = nullptr;
        for (const auto& t : tools) {
            if (t.name == c.name) { spec = &t; break; }
        }
        if (spec == nullptr) { return true; }   // called a tool not offered
        const nlohmann::json tj =
            nlohmann::json::parse(spec->toolJson, nullptr, false);
        if (tj.is_discarded() || !tj.contains("function")
            || !tj["function"].is_object()
            || !tj["function"].contains("parameters")
            || !tj["function"]["parameters"].is_object()) {
            continue;
        }
        const nlohmann::json& params = tj["function"]["parameters"];
        if (!params.contains("required") || !params["required"].is_array()) {
            continue;
        }
        const nlohmann::json args =
            nlohmann::json::parse(c.argumentsJson, nullptr, false);
        for (const auto& r : params["required"]) {
            if (!r.is_string()) { continue; }
            const std::string key = r.get<std::string>();
            if (!args.is_object() || !args.contains(key)) { return true; }
            // 8.19.13.5 — a required arg present but a DEGENERATE empty/
            // whitespace-only string (observed: query="\n\n" from a minimal-context
            // forced tool call decoding into whitespace) is as useless as a missing
            // one — the tool rejects it ("missing required argument"). Treat it as a
            // salvage trigger so the (now-sampled) grammar re-decode gets a real
            // value instead of shipping a dead call.
            if (const auto& v = args[key]; v.is_string()) {
                const std::string s = v.get<std::string>();
                if (s.find_first_not_of(" \t\r\n\f\v") == std::string::npos) {
                    return true;
                }
            }
        }
    }
    return false;
}


} // namespace

ChatCompletionHandler::ChatCompletionHandler(RequestDispatcher&        dispatcher,
                                              RequestTracker&           tracker,
                                              SessionTracker&           sessions,
                                              TenantMetrics&            metrics,
                                              InflightKeyRegistry&      inflight,
                                              const ServerConfig&        cfg)
    : _dispatcher{dispatcher},
      _tracker{tracker},
      _sessions{sessions},
      _metrics{metrics},
      _inflight{inflight},
      _cfg{cfg} {}

bool ChatCompletionHandler::prepareChatRequest(
    runtime::InferenceEngine&      targetEngine,
    const ChatRequest&             cr,
    httplib::Response&             res,
    std::vector<std::int32_t>&     promptIds,
    std::vector<std::int32_t>&     stopIds,
    runtime::GenerateParams&       params,
    TrimReport&                    report,
    std::string&                   forcedToolOpener) {
    forcedToolOpener.clear();
    if (cr.messages.empty()) {
        sendError(res, 400, "invalid_request_error",
                  "messages must not be empty");
        return false;
    }

    const auto& tok = targetEngine.tokenizer();
    // The chat-template style is per-model: a multi-model server may serve
    // a gemma4 default alongside a qwen2 "fast" model, and each needs its
    // own template. Resolve it from the REQUESTED model's architecture,
    // not the process-wide default set at construction.
    const model::ChatTemplate::Style style =
        model::ChatTemplate::detectFromArch(
            targetEngine.config().architecture);
    // M-PT: work on a mutable copy so the trim loop can drop entries
    // without touching the parsed request. Also lets us report the
    // original prompt-token count in the response.
    std::vector<model::ChatMessage> msgs = cr.messages;

    // 8.19.11 — server-side HONESTY FLOOR. Small serve-class models
    // confabulate confidently on long-tail factual queries (the "Walter Moers
    // Hauptwerke" repro: three invented book series with years); sampling only
    // de-loops the failure, it cannot add missing knowledge. When the client
    // sends NO system message and NO tools (a raw consumer chat), prepend a
    // minimal honesty instruction so knowledge gaps surface as hedges instead
    // of fabricated specifics. Deliberately NARROW: any client-provided system
    // prompt (grounded RAG, agents, parity/needle harnesses) or tool offering
    // disables the injection, so those flows stay byte-identical. Server
    // decides (same philosophy as the M7f/anti-loop floors); ops rollback:
    // MIMIRMIND_HONESTY_FLOOR=0.
    // 5.31: DEFAULT OFF, per-(machine,model). An oracle A/B showed the floor makes
    // the model REFUSE long-tail knowledge questions that the un-floored vLLM
    // answers at par, so it now defaults off (LlmConfig.honestyFloor) and a
    // checkpoint re-enables it via its overlay. Explicit env still wins per-request.
    {
        const bool kHonestyFloor = [&] {
            const char* e = std::getenv("MIMIRMIND_HONESTY_FLOOR");
            if (e != nullptr) return e[0] != '0';         // ops override wins
            return targetEngine.config().honestyFloor;    // per-model default (off)
        }();
        const bool hasSystem = std::any_of(
            msgs.begin(), msgs.end(), [](const model::ChatMessage& m) {
                return m.role == model::ChatRole::System;
            });
        if (kHonestyFloor && !hasSystem && cr.tools.empty()) {
            model::ChatMessage sys;
            sys.role    = model::ChatRole::System;
            sys.content =
                "You are a helpful assistant. Be honest about the limits of "
                "your knowledge: when you are not confident about specific "
                "facts (names, titles, dates, numbers, lists of works), say "
                "so plainly and share only what you are sure of. Never invent "
                "titles, citations, or figures to fill a gap.";
            msgs.insert(msgs.begin(), std::move(sys));
        }
    }
    // 8.19.6: the tool markup is per-model too — Qwen3.5/3.6/3.8 are trained
    // on the Qwen3-Coder XML format, Qwen2.5/Qwen3 on Hermes JSON. Rendering
    // the wrong dialect kills tool_choice:"auto" (the model never calls).
    const model::ChatTemplate::ToolFormat toolFormat =
        model::ChatTemplate::toolFormatFromArch(
            targetEngine.config().architecture);
    // 8.24.4 — opt-in Jinja renderer gate. The SERVER decides (never the
    // client): per-model LlmConfig.enableJinja, ops override MIMIRMIND_ENABLE_JINJA.
    // When on AND the model shipped a chat_template, render it via minja;
    // otherwise (default) — and on any render/parse error — fall back to the
    // hardcoded per-family encoder, so default behaviour is byte-identical.
    const model::LlmConfig& cfg = targetEngine.config();
    const bool useJinja = ThinkingPolicy::jinjaActive(cfg);

    bool jinjaOk = false;
    if (useJinja) {
        try {
            const std::string bosText = tok.bosId() >= 0
                ? std::string{tok.tokenText(tok.bosId())} : std::string{};
            const std::string eosText = tok.eosId() >= 0
                ? std::string{tok.tokenText(tok.eosId())} : std::string{};
            model::chat::JinjaChatTemplate jt(cfg.chatTemplate, bosText, eosText);
            // Resolve enable_thinking (ThinkingPolicy: first-turn tool decisions
            // default thinking-ON for vLLM-parity tool-firing; explicit wins) and
            // pass a CONCRETE value so the template renders a matching
            // generation-prompt shape (pre-opened <think> when reasoning, else the
            // pre-closed <think>\n\n</think>\n\n). 8.24.5 / 2026-10-01 tool-fix.
            const std::optional<bool> effThinking{ThinkingPolicy::resolve(cr, cfg)};
            promptIds = jt.encode(tok, msgs, cr.tools,
                                  /*addGenerationPrompt=*/true, effThinking);
            jinjaOk = true;
            MM_LOG_INFO("server", "chat prompt via Jinja renderer ({} tokens)",
                        promptIds.size());
        } catch (const std::exception& ex) {
            MM_LOG_WARN("server",
                        "Jinja chat-template render failed ({}) — falling back "
                        "to the hardcoded encoder", ex.what());
        }
    }
    if (!jinjaOk) {
        promptIds = model::ChatTemplate::encode(
            style, tok, msgs, /*addGenerationPrompt=*/true, cr.tools,
            std::optional<bool>{ThinkingPolicy::resolve(cr, cfg)}, toolFormat,
            cfg.templateUsesThink, cfg.toolDefsStructuredXml);
    }

    // Debug teacher-forcing: append the raw prefill suffix (no BOS, no
    // special tokens) so the engine prefills the whole sequence in one pass.
    // Empty by default => no-op. See ChatRequest::assistantPrefill.
    if (!cr.assistantPrefill.empty()) {
        const auto suffix = tok.encode(cr.assistantPrefill, /*addBos=*/false);
        promptIds.insert(promptIds.end(), suffix.begin(), suffix.end());
        MM_LOG_INFO("server",
                    "assistant_prefill teacher-forcing: +{} tokens "
                    "(prompt now {})",
                    suffix.size(), promptIds.size());
    }
    // Raw-ID teacher-forcing (exact replay incl. special tokens).
    if (!cr.assistantPrefillIds.empty()) {
        promptIds.insert(promptIds.end(),
                         cr.assistantPrefillIds.begin(),
                         cr.assistantPrefillIds.end());
        MM_LOG_INFO("server",
                    "assistant_prefill_ids teacher-forcing: +{} ids "
                    "(prompt now {})",
                    cr.assistantPrefillIds.size(), promptIds.size());
    }
    // Debug: dump the exact prompt token IDs the engine will prefill, so the
    // same sequence can be replayed through an external oracle (vLLM/HF).
    // Env-gated, no-op in normal serving.
    if (const char* pd = std::getenv("MIMIRMIND_PROMPT_DUMP")) {
        std::ofstream pf(pd, std::ios::trunc);
        for (std::int32_t id : promptIds) {
            pf << id << "\n";
        }
        MM_LOG_INFO("server", "MIMIRMIND_PROMPT_DUMP wrote {} ids to {}",
                    promptIds.size(), pd);
    }

    stopIds = model::ChatTemplate::stopIds(style, tok);
    PromptTrimmer::extendStopIds(tok, cr.stopStrings, stopIds);

    // M-FunctionCalling: when tools are offered, also stop as soon as the model
    // emits one complete native tool call. Gemma 4 otherwise loops the same
    // <|tool_call>…<tool_call|> block until max_tokens (it never emits <turn|>
    // after a call), turning a single tool round into a multi-minute runaway
    // with dozens of duplicate calls. The closing marker stays in the model
    // output — the tool parse below reads the pre-trim `generated` ids.
    if (!cr.tools.empty()) {
        const auto toolStops = model::ChatTemplate::toolCallStopIds(style, tok);
        stopIds.insert(stopIds.end(), toolStops.begin(), toolStops.end());
    }

    params.maxNewTokens = cr.maxTokens > 0 ? cr.maxTokens : _cfg.defaultMaxNew;
    params.stopIds      = stopIds;
    // 5.34.15 — prefix-reuse scope: one customer never reuses (or can time)
    // another customer's cached KV. Tenant when set, else the API key.
    {
        const std::string& tenant = core::security::ScopedTenant::active();
        const std::string& keyId  = core::security::ScopedTenant::activeKeyId();
        params.cacheScope = !tenant.empty() ? "t:" + tenant
                          : !keyId.empty()  ? "k:" + keyId
                                            : std::string{};
    }

    // M-PT — server-side length discipline.
    {
        std::string trimErr;
        if (!PromptTrimmer::applyPromptTrim(msgs, promptIds, params.maxNewTokens,
                             targetEngine.maxContextTokens(),
                             targetEngine.config().contextLength,
                             tok, style, cr.tools,
                             std::optional<bool>{ThinkingPolicy::resolve(cr, targetEngine.config())},
                             toolFormat, targetEngine.config().templateUsesThink,
                             targetEngine.config().toolDefsStructuredXml,
                             report, trimErr)) {
            sendError(res, 400, "invalid_request_error", trimErr);
            return false;
        }
        if (report.fired()) {
            MM_LOG_INFO("server",
                "prompt-trim: dropped={} orig_tokens={} eff_tokens={} "
                "max_new={}→{} extrapolated_by={}",
                report.droppedMessages, report.originalPromptTokens,
                report.effectivePromptTokens,
                report.maxNewClampedFrom, report.maxNewClampedTo,
                report.contextExtrapolatedBy);
            if (report.contextExtrapolated) {
                MM_LOG_WARN("server",
                    "prompt Tp={} exceeds model-native context {} by {} "
                    "tokens — RoPE extrapolation zone",
                    report.effectivePromptTokens,
                    targetEngine.config().contextLength,
                    report.contextExtrapolatedBy);
            }
        }
        PromptTrimmer::attachTrimHeaders(res, report);
    }

    // M-FunctionCalling Phase 3 — tool_choice:"required". Force a tool call by
    // prefilling the model's native tool-call opener onto the prompt, so the
    // decoder must continue *inside* a call instead of choosing prose (the
    // failure mode small models like Qwen2.5-1.5B hit on some prompts). Done
    // AFTER prompt-trim: a trim re-encodes promptIds from the messages and
    // would otherwise wipe a pre-trim suffix. The opener is a handful of tokens
    // — well within the post-trim maxNew slack. Its text is echoed back through
    // `forcedToolOpener` so handleBlocking can prepend it before parsing (the
    // opener lives in the prompt, not the generated span).
    if (cr.toolChoice == "required" && !cr.tools.empty()) {
        const auto openerIds = model::ChatTemplate::toolCallOpenerIds(style, tok);
        if (!openerIds.empty()) {
            promptIds.insert(promptIds.end(), openerIds.begin(), openerIds.end());
            forcedToolOpener =
                std::string(model::ChatTemplate::toolCallOpenerText(style));
            MM_LOG_INFO("server",
                        "tool_choice=required: prefilled {} tool-call opener "
                        "token(s) (prompt now {})",
                        openerIds.size(), promptIds.size());
        }
    }

    applySamplingPolicy(targetEngine, cr, tok, params);
    return true;
}

void ChatCompletionHandler::applySamplingPolicy(
    runtime::InferenceEngine& targetEngine,
    const ChatRequest&        cr,
    const model::Tokenizer&   tok,
    runtime::GenerateParams&  params) {
    if (cr.hasTemperature) {
        params.sampling.temperature = cr.temperature;
    }
    params.sampling.topP = cr.topP;
    params.sampling.topK = cr.topK;
    params.sampling.seed = cr.seed;
    // 8.19.14 — min_p (explicit value, incl. 0, wins) + logit_bias.
    if (cr.hasMinP) { params.sampling.minP = cr.minP; }
    params.sampling.logitBias = cr.logitBias;
    // 8.19.14 part B — logprobs capture: -1 disabled, else top_logprobs count.
    params.sampling.logprobsTopN = cr.logprobs ? cr.topLogprobs : -1;
    // 8.19.14 part B — bad_words: tokenize each (no BOS) to a ban sequence.
    // BPE tokenizes a word differently at a word boundary (a leading space is
    // part of the piece: " Paris" != "Paris"), so add BOTH the raw and the
    // space-prefixed encoding — mirrors vLLM adding the add_prefix_space
    // variant — else a mid-sentence occurrence slips the ban.
    if (!cr.badWords.empty()) {
        params.sampling.badWords.reserve(cr.badWords.size() * 2);
        for (const auto& w : cr.badWords) {
            for (const std::string& variant : {w, " " + w}) {
                auto ids = tok.encode(variant, /*addBos=*/false);
                if (!ids.empty()) {
                    params.sampling.badWords.push_back(std::move(ids));
                }
            }
        }
    }

    // 8.19.7 — model-recommended truncation for sampled requests. A client
    // that asks for sampling (temperature>0) without its own top_p/top_k
    // (Claude Code via Bifröst/Loki sends only temperature=1.0) otherwise
    // samples the FULL distribution, and qwen3.6's tail produces foreign
    // tool markup and degenerate call arguments. Use the checkpoint's
    // generation_config.json values (vLLM behaviour); explicit client
    // values — even neutral ones — always win. Greedy requests unchanged.
    if (params.sampling.temperature > 0.0F) {
        const auto& mc = targetEngine.config();
        if (!cr.hasTopP && mc.samplingTopPDefault < 1.0F) {
            params.sampling.topP = mc.samplingTopPDefault;
        }
        if (!cr.hasTopK && mc.samplingTopKDefault > 0) {
            params.sampling.topK = mc.samplingTopKDefault;
        }
    }

    // 8.19.7 — mid-agent-loop turns decode greedy. Once the transcript
    // contains a tool result, sampled decoding is measurably unreliable on
    // qwen3.6 (temp=1.0: ~50% format breakouts untruncated, and even with
    // recommended truncation ~2/8 fabricated tool results / foreign markup),
    // while greedy deterministically produces a corrected follow-up call or
    // an honest answer. Diversity has no value mid-loop; correctness does —
    // the server decides (same philosophy as the M7f floor). The per-slot
    // anti-loop floor stays active under greedy (8.19.5). Rollback:
    // MIMIRMIND_TOOLLOOP_SAMPLED=1 restores client sampling in tool loops.
    if (!cr.tools.empty() && params.sampling.temperature > 0.0F &&
        !ThinkingPolicy::resolve(cr, targetEngine.config())) {
        const bool inToolLoop = std::any_of(
            cr.messages.begin(), cr.messages.end(),
            [](const model::ChatMessage& m) {
                return m.role == model::ChatRole::Tool;
            });
        const char* keep = std::getenv("MIMIRMIND_TOOLLOOP_SAMPLED");
        if (inToolLoop && (keep == nullptr || keep[0] == '0')) {
            MM_LOG_INFO("server",
                        "tool-loop greedy clamp: temperature {} -> 0 (tools + "
                        "tool result in transcript; MIMIRMIND_TOOLLOOP_SAMPLED=1 "
                        "to disable)",
                        params.sampling.temperature);
            params.sampling.temperature = 0.0F;
        }
    }

    // Thinking mode must not run greedy: reasoning degenerates into an endless
    // repetition loop under argmax ("No I will not... No I will not...") that no
    // history penalty reliably breaks. Lift a greedy/near-greedy reasoning request
    // to the MODEL'S recommended sampling — sourced from generation_config.json
    // via LlmConfig, NOT a hardcoded per-arch preset (this is the twin of the
    // answer-floor migration; a Gemma-4 reasoning variant must not be forced onto
    // Qwen3's numbers). Only when the checkpoint ships no recommendation do we
    // fall back to a GENERIC anti-degeneration sampling (same for every model —
    // any temp>0 escapes the argmax loop; thinking must never be pure argmax).
    // Fills only values the client left open; never lowers a hotter explicit temp.
    if (ThinkingPolicy::resolve(cr, targetEngine.config())) {
        const auto& mc = targetEngine.config();
        constexpr float        kGenericEscapeTemp = 0.6F;   // model-agnostic floor
        constexpr float        kGenericEscapeTopP = 0.95F;
        constexpr std::uint32_t kGenericEscapeTopK = 20U;
        // Priority: the model's THINKING preset (overlay: thinkingTemp/TopP/TopK,
        // the vendor's reasoning recommendation) BEFORE the generic
        // generation_config sampling (samplingTempDefault etc.). qwen3.6 ships a
        // do_sample temp of 1.0 in generation_config, but its card's reasoning
        // preset is 0.6 — reusing 1.0 over a long chain derails a 3B-active model.
        // Falls back to generation_config, then to the model-agnostic escape values.
        const float thinkTemp = mc.thinkingTemp > 0.0F        ? mc.thinkingTemp
                              : mc.samplingTempDefault > 0.0F ? mc.samplingTempDefault
                                                              : kGenericEscapeTemp;
        if (params.sampling.temperature < thinkTemp) {
            params.sampling.temperature = thinkTemp;
            const float tp = mc.thinkingTopP < 1.0F        ? mc.thinkingTopP
                           : mc.samplingTopPDefault < 1.0F ? mc.samplingTopPDefault
                                                           : kGenericEscapeTopP;
            const std::uint32_t tk = mc.thinkingTopK > 0        ? mc.thinkingTopK
                                   : mc.samplingTopKDefault > 0 ? mc.samplingTopKDefault
                                                               : kGenericEscapeTopK;
            if (params.sampling.topP >= 1.0F) params.sampling.topP = tp;
            if (params.sampling.topK == 0)    params.sampling.topK = tk;
            MM_LOG_INFO("server",
                        "thinking sampling floor: reasoning under greedy/near-greedy "
                        "-> temp={} top_p={} top_k={} (model thinking preset > "
                        "generation_config > generic fallback)",
                        params.sampling.temperature, params.sampling.topP,
                        params.sampling.topK);
        }
    }

    // Answer anti-loop sampling floor (non-thinking) — "how vLLM does it".
    //
    // A greedy (temp=0) free-text answer on this 3B-active-4bit MoE can
    // degenerate into a repetition loop (diagnosed 2026-09-13 via the Pegenaut
    // tool-mode trace: a 4096-token "### Wichtige Hinweise…" ×21 loop that hit
    // max_tokens; vLLM on the SAME nvfp4 ckpt stays coherent because it runs the
    // model at its recommended sampling rather than pure argmax). Mirror the
    // thinking floor: for a NON-thinking request that is greedy / near-greedy
    // (temp < 0.6), lift to Qwen3's recommended preset (temp 0.6, top_p 0.95,
    // top_k 20) so the decode can escape a degeneration loop. This runs AFTER the
    // tool-loop greedy clamp, so a tool-mode final answer is sampled (its call
    // FORMAT is still guaranteed by the xgrammar ToolCallConstraint). Only fills
    // values the client left open (topP==1 / topK==0); never lowers a hotter
    // explicit sampling. Server decides; ops rollback:
    // MIMIRMIND_ANSWER_SAMPLING_FLOOR=0. SKIPPED for parity teacher-forcing
    // (assistantPrefill / assistantPrefillIds), which needs deterministic argmax.
    {
        const char* off = std::getenv("MIMIRMIND_ANSWER_SAMPLING_FLOOR");
        const bool floorOn = (off == nullptr || off[0] != '0');
        const bool teacherForcing =
            !cr.assistantPrefill.empty() || !cr.assistantPrefillIds.empty();
        const bool greedy = params.sampling.temperature <= 0.0F ||
                            params.sampling.topK == 1;
        const auto& mc = targetEngine.config();
        // Values are MODEL-DECLARED (generation_config.json do_sample+temperature,
        // via LlmConfig), NOT a hardcoded per-arch preset — a model that ships no
        // sampling recommendation (samplingTempDefault==0) makes this a no-op, so
        // greedy stays greedy. Only a pure-greedy non-thinking request is lifted
        // (the loop-prone regime); any client that already samples is untouched.
        // Skipped for parity teacher-forcing; ops rollback via the env.
        if (floorOn && !teacherForcing && greedy &&
            !ThinkingPolicy::resolve(cr, targetEngine.config()) &&
            mc.samplingTempDefault > 0.0F) {
            // Cap the escape temperature: a checkpoint may declare temp=1.0
            // (qwen3.6), which escapes the loop but adds hedging/noise on factual
            // output. A model-agnostic ceiling keeps the floor just hot enough to
            // break degeneration while staying coherent. Not a per-arch preset —
            // a generic bound (ops-tunable via env).
            // The temperature-lift CAP is per-(machine,model) config
            // (LlmConfig.answerFloorTempCap), NOT a server constant. Its default is
            // 0 = lift OFF: on a small-active model (qwen3.6 3B-A) lifting a greedy
            // tool-answer to temp>0 garbles the summarisation — broken markdown /
            // hallucinated `<result_list>`/`<ref_list>`/HTML tags, early stops,
            // non-determinism — while the repetition + frequency penalties applied
            // below ALREADY break the greedy loops this lift was meant to escape
            // (A/B on the Pegenaut tool-answer path: temp 0.7 and even 0.3 stay
            // messy + non-deterministic, temp 0 + penalties is clean, deterministic,
            // loop-free). A checkpoint that still loops under penalties re-enables a
            // hot cap via its HW-fingerprint model overlay. Ops override:
            // MIMIRMIND_ANSWER_FLOOR_TEMP_CAP. cap <= 0 => sampling untouched
            // (greedy stays greedy).
            float tempCap = mc.answerFloorTempCap;
            if (const char* c = std::getenv("MIMIRMIND_ANSWER_FLOOR_TEMP_CAP")) {
                const float v = std::strtof(c, nullptr);
                if (v >= 0.0F) tempCap = v;
            }
            if (tempCap > 0.0F) {
                params.sampling.temperature =
                    std::min(mc.samplingTempDefault, tempCap);
                if (params.sampling.topP >= 1.0F && mc.samplingTopPDefault < 1.0F)
                    params.sampling.topP = mc.samplingTopPDefault;
                if (params.sampling.topK <= 1 && mc.samplingTopKDefault > 0)
                    params.sampling.topK = mc.samplingTopKDefault;
                MM_LOG_INFO("server",
                            "answer sampling floor: non-thinking greedy -> model "
                            "generation_config sampling temp={} top_p={} top_k={} "
                            "(MIMIRMIND_ANSWER_SAMPLING_FLOOR=0 to disable)",
                            params.sampling.temperature, params.sampling.topP,
                            params.sampling.topK);
            }
        }
    }

    // M7f — repetition-control penalties.
    //
    // Server-side defaults are opinionated: a 26B-A4B-it Q6_K model was
    // observed falling into a 1300-token repetition loop when no
    // client-side penalty was set, because SamplingParams alone has no
    // history-based mechanism to break out. Applying a mild frequency
    // + repetition penalty by default protects vanilla OpenAI clients
    // (that don't send any penalty) from the same failure mode. Clients
    // that explicitly set a penalty value (including 0) override the
    // default.
    // Defaults are per-model (LlmConfig), not hardcoded constants — a model that
    // does not loop is not saddled with another model's tuned penalties, and
    // repetitionPenaltyDefault can come from the checkpoint's generation_config.
    const auto& pmc = targetEngine.config();

    params.sampling.frequencyPenalty =
        cr.hasFrequencyPenalty  ? cr.frequencyPenalty  : pmc.frequencyPenaltyDefault;
    params.sampling.presencePenalty =
        cr.hasPresencePenalty   ? cr.presencePenalty   : 0.0F;
    params.sampling.repetitionPenalty =
        cr.hasRepetitionPenalty ? cr.repetitionPenalty : pmc.repetitionPenaltyDefault;
    params.sampling.penaltyWindow = pmc.penaltyWindowDefault;
    // Ops override for the frequency/repetition penalty window. mimirmind's
    // default window is narrow (a few dozen tokens), so a NEAR-repetition loop
    // whose recurring words are spread over a long answer escapes the penalty
    // (vLLM applies frequency_penalty over the WHOLE output). Widen via
    // MIMIRMIND_PENALTY_WINDOW=<tokens> (capped by the per-slot recent history).
    if (const char* w = std::getenv("MIMIRMIND_PENALTY_WINDOW")) {
        const long v = std::strtol(w, nullptr, 10);
        if (v > 0) params.sampling.penaltyWindow = static_cast<std::uint32_t>(v);
    }

    // Anti-repeat safety floor. A client that explicitly disables BOTH the
    // frequency and repetition penalties (e.g. frequency_penalty=0 +
    // repetition_penalty=1.0) leaves greedy decoding with no history-based way
    // to escape a degeneration loop — observed via the Pegenaut tool path as a
    // 1500+-token single-phrase repeat ("- Query: ..." / "0649 0649 ..."). Keep
    // a minimal repetition penalty in that fully-unprotected case so the backend
    // never streams garbage, while still honouring any client that sets a real
    // (>1.0 / >0) penalty value.
    // Floor covers two degeneration modes seen via the Pegenaut agentic path:
    //   1. exact-token loop ("0649 0649 ...")     -> repetition penalty breaks it
    //   2. incrementing-template loop             -> the varying number defeats the
    //      ("The text from page 104 ... page 105")   repetition penalty, but the
    //      constant words (text/page/about/...) recur, so a FREQUENCY penalty over
    //      a WIDE window breaks it.
    // Apply both, over a wide window, only when the client left it fully open.
    // Floor values are per-model (LlmConfig), not hardcoded constants.
    if (params.sampling.frequencyPenalty  <= 0.0F &&
        params.sampling.presencePenalty   <= 0.0F &&
        params.sampling.repetitionPenalty <= 1.0F) {
        params.sampling.repetitionPenalty = pmc.antiLoopRepetition;
        params.sampling.frequencyPenalty  = pmc.antiLoopFrequency;
        params.sampling.penaltyWindow     = pmc.antiLoopWindow;
        MM_LOG_INFO("server",
                    "anti-repeat floor: client disabled all penalties; applying "
                    "repetitionPenalty={} frequencyPenalty={} window={} safeguard",
                    pmc.antiLoopRepetition, pmc.antiLoopFrequency,
                    pmc.antiLoopWindow);
    }
}

void ChatCompletionHandler::handle(const httplib::Request& req,
                                    httplib::Response&       res) {
    json body;
    try {
        body = json::parse(req.body);
    } catch (const std::exception& e) {
        // Log the reason server-side too — a client stuck in a 400 retry
        // loop is otherwise undiagnosable from the prod logs (8.19.9 field
        // lesson: the response body never reaches the operator).
        MM_LOG_WARN("server", "chat.completions 400: invalid JSON: {}",
                    e.what());
        sendError(res, 400, "invalid_request_error",
                  std::string{"invalid JSON: "} + e.what());
        return;
    }

    ChatRequest cr;
    try {
        cr = parseChatRequest(body, req.body);
    } catch (const ChatRequestError& e) {
        // Malformed field value -> 400 with the offending field in `param`.
        MM_LOG_WARN("server", "chat.completions 400: {} (param={})",
                    e.what(), e.param());
        sendError(res, 400, "invalid_request_error", e.what(), e.param());
        return;
    } catch (const std::exception& e) {
        MM_LOG_WARN("server", "chat.completions 400: {}", e.what());
        sendError(res, 400, "invalid_request_error", e.what());
        return;
    }

    // Thermal admission BEFORE we commit to a stream: a 503 must ship as
    // a plain JSON response, not as half a chunked SSE body. Uses the
    // default engine's thermal guard as a proxy for the whole process —
    // per-engine thermal separation isn't a thing (single iGPU). ServeMode
    // keeps the default model eager even under M-Munin.3 pool mode
    // (defaultEnginePtr() is never null), so this check applies uniformly;
    // pool-managed (non-default) models don't get their own thermal guard —
    // the process-wide guard on the default engine is the only one.
    auto* thermalEngine = _dispatcher.defaultEnginePtr();
    if (auto* guard = thermalEngine != nullptr ? thermalEngine->thermalGuard()
                                               : nullptr;
        guard != nullptr) {
        try {
            guard->checkAdmission();
        } catch (const runtime::ThermalLimitExceeded& e) {
            MM_LOG_INFO("server",
                        "thermal refusal: {}", e.what());
            _metrics.recordOverloadRejected(
                core::security::ScopedTenant::active(),
                core::security::ScopedTenant::activeKeyId());
            res.set_header("Retry-After", "10");
            sendError(res, 503, "service_unavailable", e.what());
            return;
        }
    }

    // Serving-class load shedding BEFORE we commit to a stream: like the
    // thermal check above, the continuous batcher stands in as a process-wide
    // capacity proxy — but only for the DEFAULT engine's batcher. Rejecting
    // here ships a clean 503 as plain JSON rather than a truncated SSE body;
    // submit() still enforces the same bound authoritatively for the narrow
    // check-then-submit race. M-Munin.3 pool-mode models have their own
    // per-slot batcher (see target->batcher below) that this pre-check does
    // NOT cover — the model isn't resolved yet at this point in the request.
    // A pool model at its own capacity is still correctly rejected, just via
    // BatcherRunner::run's exception path (below) instead of this early clean-JSON
    // shortcut; only the "reject before any bytes ship" optimization is
    // default-engine-only.
    if (_cfg.batcher != nullptr && _cfg.batcher->atCapacity()) {
        MM_LOG_WARN("server",
                    "serving overloaded ({}/{} in flight) — shedding with 503",
                    _cfg.batcher->inflight(), _cfg.batcher->maxInflight());
        _metrics.recordOverloadRejected(core::security::ScopedTenant::active(),
                                        core::security::ScopedTenant::activeKeyId());
        res.set_header("Retry-After", "1");
        sendError(res, 503, "service_unavailable",
                  "server overloaded: too many concurrent requests");
        return;
    }

    // Per-tenant fairness pre-check — like the global shed above, ship a clean
    // 429 as plain JSON before committing to an SSE body when the authenticated
    // tenant is already at its concurrent quota (submit() re-checks
    // authoritatively for the narrow check-then-submit race). No-op when
    // per-tenant limiting is off or auth is disabled (empty tenant label).
    if (_cfg.batcher != nullptr) {
        const std::string& tenant = core::security::ScopedTenant::active();
        if (_cfg.batcher->atCapacityForTenant(tenant)) {
            MM_LOG_WARN("server",
                        "tenant '{}' at quota ({}/{} in flight) — shedding "
                        "with 429",
                        tenant, _cfg.batcher->inflightForTenant(tenant),
                        _cfg.batcher->maxInflightPerTenant());
            _metrics.recordQuotaRejected(
                tenant, core::security::ScopedTenant::activeKeyId());
            res.set_header("Retry-After", "1");
            sendError(res, 429, "rate_limit_exceeded",
                      "tenant quota exceeded: too many concurrent requests "
                      "for this API key");
            return;
        }
    }

    if (cr.stream) {
        handleStream(cr, res);
    } else {
        handleBlocking(cr, res);
    }
}

void ChatCompletionHandler::handleBlocking(const ChatRequest& cr,
                                            httplib::Response& res) {
    auto target = _dispatcher.resolveTarget(cr.model, res);
    if (!target) return;
    auto& engine = *target->engine;

    std::vector<std::int32_t> promptIds;
    std::vector<std::int32_t> stopIds;
    runtime::GenerateParams   params;
    TrimReport                trimReport;
    std::string               forcedToolOpener;
    if (!prepareChatRequest(engine, cr, res, promptIds, stopIds, params,
                            trimReport, forcedToolOpener)) {
        return;
    }

    const auto& tok = engine.tokenizer();

    // Owning tenant for this request (empty when auth is off) — feeds the
    // per-tenant usage metrics recorded at each outcome below. Same thread
    // start-to-finish on the blocking path, so the thread_local is stable.
    const std::string tenant = core::security::ScopedTenant::active();
    const std::string keyId  = core::security::ScopedTenant::activeKeyId();

    // 8.34.3 — register with the per-key in-flight registry so an admin who
    // revokes this key with abortInFlight can stop the request mid-flight.
    const auto ticket = _inflight.enter(keyId);

    runtime::GenerateStats stats;
    std::vector<std::int32_t> generated;
    std::vector<runtime::TokenLogprobs> lpVec;   // 8.19.14 part B (batcher path)

    // Reserve the response id up-front so the /v1/system/status
    // snapshot can carry it while the request is still running.
    const std::string respId = makeRequestId();
    _tracker.begin(respId, promptIds.size(),
                   params.maxNewTokens, /*streaming=*/false);
    RequestTracker::Guard requestGuard{&_tracker, respId};
    // 8.34.6 — book this request on the key's session (metadata only).
    const auto sessionScope = _sessions.beginRequest(keyId, respId, target->id, /*stream=*/false);

    auto onPrefillProgress =
        [this, &respId, &ticket](const runtime::InferenceEngine::PrefillProgress& p)
            -> bool {
            _tracker.updatePrefillProgress(respId, p.blocksDone, p.blocksTotal, p.elapsedMs);
            return !ticket->aborted();
        };
    auto onPrefillDone =
        [this, &respId](const runtime::InferenceEngine::PrefillDone&) {
            _tracker.markPrefillDone(respId);
        };
    auto onToken = [this, &respId, &ticket](std::int32_t) -> bool {
        _tracker.incrementDecodeTokens(respId);
        return !ticket->aborted();
    };

    // M-Cuda.Batch D2e.2 — when a continuous batcher is wired for the
    // resolved target, requests to it are serviced by the batcher's worker
    // thread (multi-tenant continuous batching) instead of the per-engine-
    // mutex single-session generate(). The batcher owns the engine's serving
    // state + GPU stream, so this path must NOT also take the engine mutex
    // or call generate() concurrently. M-Munin.3 (full): a pool-mode target
    // carries its OWN per-slot batcher (target->batcher); the default engine
    // still uses the process-wide _cfg.batcher as before.
    auto* activeBatcher =
        target->batcher != nullptr
            ? target->batcher
            : (target->engine == _dispatcher.defaultEnginePtr() ? _cfg.batcher
                                                                : nullptr);
    const bool useBatcher = activeBatcher != nullptr;

    // 8.19.12 — OpenAI `n`: extra choices run as PARALLEL batcher
    // submissions (continuous batching folds them into the same decode
    // batch), submitted BEFORE the blocking choice-0 wait so all n decode
    // together. v1 scope: blocking + batcher path + no tools; a fixed seed
    // is varied per choice (seed+i) so choices genuinely differ, seed==0
    // keeps the per-slot random_device draw.
    constexpr std::size_t kMaxN = 8;
    if (cr.n > kMaxN) {
        sendError(res, 400, "invalid_request_error",
                  "n must be between 1 and 8");
        return;
    }
    if (cr.n > 1 && !cr.tools.empty()) {
        sendError(res, 400, "invalid_request_error",
                  "n > 1 is not supported together with tools");
        return;
    }
    if (cr.n > 1 && !useBatcher) {
        sendError(res, 400, "invalid_request_error",
                  "n > 1 requires the continuous-batching serving path");
        return;
    }
    std::vector<std::shared_ptr<runtime::serving::ServingRequest>> extraReqs;
    if (useBatcher && cr.n > 1) {
        for (std::size_t i = 1; i < cr.n; ++i) {
            runtime::GenerateParams pi = params;
            if (pi.sampling.seed != 0) {
                pi.sampling.seed += i;
            }
            extraReqs.push_back(activeBatcher->submit(
                promptIds, params.maxNewTokens, stopIds, tenant,
                pi.sampling));
            ticket->abort().onAbort([activeBatcher, r = extraReqs.back()] {
                activeBatcher->cancel(r);
            });
        }
    }

    if (useBatcher) {
        try {
            generated = BatcherRunner::run(*activeBatcher, promptIds, params,
                                      stopIds, tenant, onToken,
                                      makeDecodeConstraint(
                                          cr.tools, cr.toolChoice,
                                          model::ChatTemplate::toolFormatFromArch(
                                              engine.config().architecture),
                                          forcedToolOpener,
                                          cr.responseFormat, cr.jsonSchema,
                                          tok),
                                      cr.logprobs ? &lpVec : nullptr,
                                      /*onLp=*/nullptr, /*outStats=*/&stats,
                                      /*onPrefillDone=*/nullptr,
                                      &ticket->abort());
        } catch (const runtime::serving::ServingTenantQuotaError& e) {
            // Per-tenant fairness shed, not a bug: retryable 429.
            _metrics.recordQuotaRejected(tenant, keyId);
            res.set_header("Retry-After", "1");
            sendError(res, 429, "rate_limit_exceeded", e.what());
            return;
        } catch (const runtime::serving::ServingOverloadedError& e) {
            // Load shedding, not a bug: retryable 503.
            _metrics.recordOverloadRejected(tenant, keyId);
            res.set_header("Retry-After", "1");
            sendError(res, 503, "service_unavailable", e.what());
            return;
        } catch (const std::exception& e) {
            MM_LOG_ERROR("server", "batcher generate failed: {}", e.what());
            _metrics.recordError(tenant, keyId);
            sendError(res, 500, "server_error",
                      std::string{"generate: "} + e.what());
            return;
        }
    } else {
        // Per-target mutex — requests to different models run in
        // parallel; requests to the same model serialise on its own
        // engine's mutable scratch + sampler state.
        std::lock_guard<std::mutex> lk{*target->mutex};
        try {
            // M9.11.4 — route through the spec-dec orchestrator when a
            // draft is loaded and target->spec is set (only when the
            // resolved engine is the spec-dec target). Bit-identical
            // fall-through to engine.generate() for sampled requests.
            if (target->spec != nullptr) {
                generated = target->spec->generate(
                    promptIds, params, onToken, &stats,
                    onPrefillDone, onPrefillProgress);
            } else {
                generated = engine.generate(promptIds, params,
                                            onToken, &stats,
                                            onPrefillDone,
                                            onPrefillProgress);
            }
        } catch (const runtime::ThermalLimitExceeded& e) {
            MM_LOG_INFO("server",
                        "thermal refusal at engine entry: {}", e.what());
            _metrics.recordOverloadRejected(tenant, keyId);
            res.set_header("Retry-After", "10");
            sendError(res, 503, "service_unavailable", e.what());
            return;
        } catch (const std::exception& e) {
            MM_LOG_ERROR("server", "generate failed: {}", e.what());
            // Fail-fast poison guard: an irrecoverable CUDA fault (e.g. a
            // long-context gemma4 request) poisons the shared context, after
            // which EVERY co-resident model (qwen incl.) serves garbage. Hard-
            // exit for a clean supervisor restart instead of limping on a dead
            // context. Recoverable errors fall through to the 500 below.
            runtime::guardCudaPoison("single-session generate()", e.what());
            _metrics.recordError(tenant, keyId);
            sendError(res, 500, "server_error",
                      std::string{"generate: "} + e.what());
            return;
        }
    }

    // 8.34.3 — the key was revoked with abortInFlight while this request ran:
    // answer like an auth failure instead of returning a truncated completion.
    if (ticket->aborted()) {
        sessionScope->aborted();
        MM_LOG_INFO("server", "request {}: aborted — API key {} revoked",
                    respId, ticket->keyId());
        sendError(res, 403, "permission_error", "API key revoked");
        return;
    }

    // Debug: dump the raw generated token IDs (pre-cleaning, incl. special
    // tokens) so a follow-up request can teacher-force the exact sequence via
    // assistant_prefill_ids. Env-gated, no-op in normal serving.
    if (const char* td = std::getenv("MIMIRMIND_TOKEN_DUMP")) {
        std::ofstream tf(td, std::ios::trunc);
        for (std::int32_t id : generated) {
            tf << id << "\n";
        }
        MM_LOG_INFO("server", "MIMIRMIND_TOKEN_DUMP wrote {} ids to {}",
                    generated.size(), td);
    }

    // Strip trailing stop tokens from the rendered text so clients don't
    // see "<|im_end|>" tacked onto the answer. Loop because at low
    // temperatures the model could in theory sample several stop tokens
    // in a row before the engine's stop-check breaks the loop.
    std::vector<std::int32_t> visible = generated;
    bool hitStop = stats.hitStop;
    auto isStop = [&](std::int32_t id) {
        if (id == tok.eosId()) return true;
        return std::find(stopIds.begin(), stopIds.end(), id) != stopIds.end();
    };
    while (!visible.empty() && isStop(visible.back())) {
        visible.pop_back();
        hitStop = true;
    }

    const std::string rawText  = tok.decode(visible, /*skipSpecial=*/true);
    // Split thinking out into `reasoning` so it can ride in
    // message.reasoning_content (vLLM / llama.cpp reasoning-model shape)
    // instead of being discarded. preserveThinking keeps the raw thinking
    // inline in content (debug / KV-cache-parity mode).
    std::string reasoning;
    std::string text           = _cfg.preserveThinking
        ? rawText
        : model::ChatTemplate::cleanResponse(
              model::ChatTemplate::detectFromArch(
                  engine.config().architecture),
              rawText, &reasoning,
              // enable_thinking:true pre-opens <think>; an unclosed block then
              // means the whole span is reasoning (mirror the streaming cleaner
              // + vLLM), not a content answer.
              /*thinkPreOpened=*/ThinkingPolicy::resolve(cr, engine.config()));

    // M-FunctionCalling: when tools were offered and the model emitted a tool
    // call, surface it as structured tool_calls instead of content. Decode
    // WITHOUT skipping specials — Gemma's tool markers are special tokens that
    // skipSpecial=true would strip; Qwen's are plain text (present either way).
    // Dispatch by marker: Gemma's `<|tool_call>` and Qwen's `<tool_call>` are
    // distinct (the leading pipe).
    std::vector<model::ToolCall> toolCalls;
    if (!cr.tools.empty() && cr.toolChoice != "none") {
        // With tool_choice:"required" the native opener was prefilled into the
        // prompt, so it is absent from the generated span — prepend it back so
        // the parser sees a whole tool-call block. Empty in the "auto" case.
        // Decode the pre-trim `generated` (not `visible`): when we stopped on
        // the tool-call closing marker (see toolCallStopIds) that marker is the
        // last token and `visible` has stripped it — the parser needs it to
        // delimit the block.
        const std::string toolText =
            forcedToolOpener + tok.decode(generated, /*skipSpecial=*/false);
        if (model::ToolCallParser::looksLikeGemmaToolCall(toolText)) {
            toolCalls = model::ToolCallParser::parseGemma(toolText);
        } else if (model::ToolCallParser::looksLikeQwenToolCall(toolText)) {
            // 8.19.6: both Qwen dialects share the outer <tool_call> marker;
            // try the model's native one first, then the other — Qwen3.6 has
            // been seen imitating the Hermes shape when driven by agent
            // prompts, and vice-versa a Hermes model can drift XML-wards.
            // 8.30.5 — the native-first / other-dialect / noisy-salvage ladder
            // now lives in ToolCallExtractor::parseQwenDialects; `usedNoisy` is
            // set iff the control-token-noised salvage is what produced the
            // result, so the noisy-specific log + content suppression below
            // reproduce the previous behaviour byte-for-byte.
            const model::ChatTemplate::ToolFormat toolFormat =
                model::ChatTemplate::toolFormatFromArch(
                    engine.config().architecture);
            bool usedNoisy = false;
            toolCalls = ToolCallExtractor::parseQwenDialects(
                toolText, toolFormat, cr.tools, /*tryNoisy=*/true, &usedNoisy);
            if (usedNoisy) {
                MM_LOG_INFO("server",
                            "tool-call salvaged from control-token-noised "
                            "span ({} call(s))",
                            toolCalls.size());
                // The whole visible span was the noised call — drop it so
                // the client sees a clean tool-call turn, not raw markup.
                const std::size_t open = text.find("<tool_call>");
                if (open != std::string::npos) {
                    text.erase(open);
                }
            }
            if (toolCalls.empty() &&
                model::ToolCallParser::looksLikeQwenToolCall(text)) {
                // Unparseable in every dialect: suppress the marker span from
                // the visible answer instead of leaking raw markup to the
                // client (agent transcripts choke on it). Content around the
                // block is kept.
                std::string preview = toolText.substr(0, 240);
                for (char& ch : preview) {
                    if (ch == '\n') { ch = '#'; }
                }
                MM_LOG_WARN("server",
                            "tool-call block failed to parse in any dialect — "
                            "suppressing {} byte marker span from content; raw="
                            "[{}]",
                            text.size(), preview);
                std::size_t open;
                while ((open = text.find("<tool_call>")) != std::string::npos) {
                    const std::size_t close = text.find("</tool_call>", open);
                    text.erase(open, close == std::string::npos
                                         ? std::string::npos
                                         : close + 12 - open);
                }
            }
        } else {
            // 8.19.9 — bare-XML fallback: after repeated error tool_responses
            // Qwen3.6 drops the <tool_call> envelope but keeps the
            // <function=…>…</function> payload (often with a dangling
            // </tool_call> at the end). Same failure class as the bare-JSON
            // leak (ffb6a4f). Name-gated on the offered tools and fenced
            // code blocks are ignored, so prose showing an example never
            // parses as a call.
            // 8.30.5 — the bare-XML → bare-JSON → tool_code fallback ladder now
            // lives in ToolCallExtractor::extractBareFallbacks (shared with the
            // streaming held-content path). The tool_code-specific log + content
            // clear stay here (blocking-only side-effect).
            auto fb = ToolCallExtractor::extractBareFallbacks(text, cr.tools);
            toolCalls = std::move(fb.calls);
            if (fb.fromToolCode) {
                MM_LOG_INFO("server",
                            "tool-call parsed from native tool_code fence "
                            "({} call(s))",
                            toolCalls.size());
                text.clear();   // the fence was the whole reply
            }
        }
    }

    // 8.19.10 — one-shot salvage re-decode. As the transcript grows qwen3.6
    // keeps inventing NEW broken tool markup (`<tooltool_0>…</invoke>` was
    // round 7 live) — a fallback parser cannot catch what has no structure.
    // When the response starts with '<', parsed into nothing, and smells of
    // tool markup, re-decode ONCE with the native opener force-prefilled
    // (the tool_choice:"required" trick): greedy, bounded, invisible to the
    // client. If even that yields no call, the salad is suppressed rather
    // than leaked. Interim until grammar-constrained decoding (8.19.11).
    // Rollback: MIMIRMIND_TOOL_SALVAGE=0.
    // 8.19.13.2 — a call parsed but MISSING a required param is also a salvage
    // trigger: under an agent system prompt the model drifts to a non-`<function=`
    // dialect (`<read> <file_path>…</path>`) that slips past the trigger-
    // dispatched mask and closes with empty args. Force a canonical re-decode.
    const bool grammarOn  = toolGrammarEnabled();
    const bool missingReq = grammarOn && !toolCalls.empty()
                          && callsMissingRequired(toolCalls, cr.tools);
    const std::vector<model::ToolCall> origToolCalls = toolCalls;
    const model::ChatTemplate::Style salvageStyle =
        model::ChatTemplate::detectFromArch(engine.config().architecture);
    if (!cr.tools.empty() && cr.toolChoice != "none"
        && (toolCalls.empty() || missingReq) &&
        salvageStyle == model::ChatTemplate::Style::QwenChatML) {
        const std::size_t nw  = text.find_first_not_of(" \t\n\r");
        const char*       off = std::getenv("MIMIRMIND_TOOL_SALVAGE");
        // 8.19.13.1 — broaden the re-decode trigger from just '<'-leading
        // markup salad to EVERY tool-intent leak: a ```tool_code/```bash/
        // ```python/```json fence, an XML opener, or a bare NAME(args) for an
        // offered tool. saladLike keeps the original suppress-on-failure
        // behaviour (foreign markup is not a real answer); the broadened
        // fence/call intents RESTORE the content on failure (a legit code
        // answer must not be eaten).
        const bool saladLike =
            (nw != std::string::npos && text[nw] == '<' &&
             model::ToolCallParser::looksLikeToolMarkupSalad(text));
        // STRONG tool-intent markers only — a ```tool_code fence (Gemma's
        // tool-call marker) or an XML opener. A bare ```python/```bash/```json
        // is NOT included: it is ambiguous with a legitimate code answer, and
        // if it actually holds a call, parseToolCodeCall already caught it
        // above (so toolCalls would be non-empty and we would not be here).
        bool fenceOrCall = false;
        for (const std::string_view h :
             model::ChatTemplate::toolIntentMarkers(salvageStyle)) {
            if (text.find(h) != std::string::npos) { fenceOrCall = true; break; }
        }
        if (!fenceOrCall) {
            for (const auto& s : cr.tools) {
                if (!s.name.empty()
                    && text.find(s.name + "(") != std::string::npos) {
                    fenceOrCall = true; break;
                }
            }
        }
        if ((missingReq || saladLike || fenceOrCall)
            && (off == nullptr || off[0] != '0')) {
            const model::ChatTemplate::ToolFormat salvageFormat =
                model::ChatTemplate::toolFormatFromArch(engine.config().architecture);
            const std::string_view kSalvageOpener =
                ToolCallSalvage::openerText(salvageStyle, salvageFormat);
            // 8.30.11.2 — shared salvage re-decode core (ToolCallSalvage);
            // blocking keeps the request's own sampling under a grammar mask,
            // greedy otherwise (alwaysGreedy=false). Executor: batcher-or-engine.
            auto redecoder = [&](const std::vector<std::int32_t>& sprompt,
                                 const runtime::GenerateParams&    sp,
                                 std::shared_ptr<model::ToolCallConstraint> fc)
                             -> std::vector<std::int32_t> {
                if (useBatcher) {
                    return BatcherRunner::run(*activeBatcher, sprompt, sp, stopIds,
                                         tenant, onToken, fc);
                }
                std::lock_guard<std::mutex> lk{*target->mutex};
                runtime::GenerateStats salvStats;
                return engine.generate(sprompt, sp, onToken, &salvStats,
                                       onPrefillDone, onPrefillProgress);
            };
            const std::vector<std::int32_t> redecoded =
                ToolCallSalvage::redecode(promptIds, params, cr.tools, tok,
                                          salvageStyle, salvageFormat, grammarOn,
                                          /*alwaysGreedy=*/false, redecoder,
                                          /*logCtx=*/"");
            if (!redecoded.empty()) {
                const std::string salvText =
                    std::string{kSalvageOpener} +
                    tok.decode(redecoded, /*skipSpecial=*/false);
                toolCalls = ToolCallSalvage::parse(salvText, cr.tools,
                                                   salvageStyle, salvageFormat);
            }
            if (!toolCalls.empty()) {
                MM_LOG_WARN("server",
                            "tool-salvage: {} re-decoded into {} call(s)",
                            missingReq ? "required-arg-missing call"
                                       : "unparseable tool-intent",
                            toolCalls.size());
                text.clear();   // the leaked intent is superseded by the call
            } else if (missingReq) {
                // Forced re-decode produced no call — do not drop below the
                // original: keep the incomplete call we already had.
                toolCalls = origToolCalls;
                MM_LOG_WARN("server",
                            "tool-salvage: forced re-decode yielded no call for "
                            "a required-arg-missing call — keeping original");
            } else if (saladLike) {
                MM_LOG_WARN("server",
                            "tool-salvage: unparseable markup salad ({} bytes) "
                            "suppressed — re-decode yielded no call",
                            text.size());
                text.clear();
            } else {
                // Broadened fence/NAME(args) intent that did not re-decode into
                // a call — keep the original content (a legit code answer must
                // not be eaten).
                MM_LOG_WARN("server",
                            "tool-salvage: re-decode yielded no call for a "
                            "fence/call intent ({} bytes) — content preserved",
                            text.size());
            }
        }
    }

    // Normalise every called name to an offered tool (8.19.13.1): exact,
    // case-insensitive, or the sole offered tool. Kills read/Read,
    // run_shell_command/run_command.
    if (!toolCalls.empty()) {
        normalizeToolCallNames(toolCalls, cr.tools);
    }
    // 8.25.8 — the parsers number calls per response ("call_0", ...); give each
    // a response-unique id before it goes on the wire.
    for (auto& call : toolCalls) {
        call.id = makeToolCallId();
    }

    const std::int64_t now   = unixNow();
    const std::string finish = !toolCalls.empty() ? "tool_calls"
                             : (hitStop ? "stop" : "length");

    const std::string echoModel = target->id;

    // 8.30.5 — usage / assistant-message / completion-envelope construction now
    // lives in ChatResponseBuilder (shared token accounting; identical shape).
    json usage = ChatResponseBuilder::buildUsage(
        promptIds.size(), visible.size(), stats, trimReport);

    json message =
        ChatResponseBuilder::buildAssistantMessage(text, toolCalls, reasoning);

    json response = ChatResponseBuilder::buildCompletion(
        respId, now, echoModel, std::move(message), finish,
        // 8.19.14 part B — OpenAI logprobs (null unless requested).
        cr.logprobs ? LogprobsBuilder::buildJson(generated, lpVec, tok) : json(nullptr),
        std::move(usage));

    // 8.19.12 — collect the extra `n` choices (parallel batcher submissions
    // made before the choice-0 wait). Plain text completions by scope (tools
    // were 400'd for n>1); each gets the same trailing-stop strip, and its
    // completion tokens are folded into usage.
    for (std::size_t ci = 0; ci < extraReqs.size(); ++ci) {
        auto toks = extraReqs[ci]->waitAll();
        if (extraReqs[ci]->tenantQuotaExceeded) {
            _metrics.recordQuotaRejected(tenant, keyId);
            res.set_header("Retry-After", "1");
            sendError(res, 429, "rate_limit_exceeded",
                      "tenant quota exceeded while expanding n choices");
            return;
        }
        if (extraReqs[ci]->overloaded) {
            _metrics.recordOverloadRejected(tenant, keyId);
            res.set_header("Retry-After", "1");
            sendError(res, 503, "service_unavailable",
                      "server overloaded while expanding n choices");
            return;
        }
        if (!extraReqs[ci]->error.empty()) {
            _metrics.recordError(tenant, keyId);
            sendError(res, 500, "server_error",
                      "n-choice generation failed: " + extraReqs[ci]->error);
            return;
        }
        bool choiceHitStop = false;
        while (!toks.empty() && isStop(toks.back())) {
            toks.pop_back();
            choiceHitStop = true;
        }
        const std::string text = tok.decode(toks, /*skipSpecial=*/true);
        const std::string choiceFinish =
            (!choiceHitStop && toks.size() >= params.maxNewTokens) ? "length"
                                                                   : "stop";
        response["choices"].push_back(json{
            {"index", static_cast<int>(ci + 1)},
            {"message", {{"role", "assistant"}, {"content", text}}},
            {"finish_reason", choiceFinish},
        });
        ChatResponseBuilder::addCompletionTokens(response["usage"], toks.size());
    }

    // Spec-dec accept-rate is the headline diagnostic for M9.11.4 — it
    // tells operators whether the draft is earning its keep. Suffix
    // stays empty when spec-dec was disabled or fell through.
    std::string specSuffix;
    if (stats.specDecRounds > 0 && stats.specDecDrafted > 0) {
        const double acceptRate = static_cast<double>(stats.specDecAccepted)
                                / static_cast<double>(stats.specDecDrafted);
        specSuffix = " spec_rounds=" + std::to_string(stats.specDecRounds)
                   + " spec_acc=" + std::to_string(stats.specDecAccepted)
                   + "/" + std::to_string(stats.specDecDrafted)
                   + " spec_rate=" + std::to_string(acceptRate);
    }
    MM_LOG_INFO("server",
                "chat.completion id={} model={} prompt={} cached={} new={} "
                "prefill={:.0f}ms decode={:.0f}ms energy={:.1f}J finish={}{}",
                respId, echoModel,
                promptIds.size(), stats.cachedTokens, visible.size(),
                stats.prefillMs, stats.decodeMs, stats.packageJoules,
                finish, specSuffix);

    _metrics.recordSuccess(tenant, promptIds.size(), visible.size(),
                           stats.packageJoules, stats.prefillMs, stats.decodeMs,
                           echoModel, keyId);
    sessionScope->succeeded(promptIds.size(), visible.size(), stats.prefillMs, finish);
    sendJson(res, 200, response);
}

void ChatCompletionHandler::handleStream(const ChatRequest& cr,
                                          httplib::Response& res) {
    // 8.19.12 v1 scope: multiple choices are blocking-only (per-choice SSE
    // index multiplexing is a separate increment).
    if (cr.n > 1) {
        sendError(res, 400, "invalid_request_error",
                  "n > 1 is not supported with stream=true");
        return;
    }
    auto target = _dispatcher.resolveTarget(cr.model, res);
    if (!target) return;
    auto& engine = *target->engine;

    std::vector<std::int32_t> promptIds;
    std::vector<std::int32_t> stopIds;
    runtime::GenerateParams   params;
    // M-PT — headers are attached inside prepareChatRequest before the
    // stream body starts, so a streaming client sees the same
    // x-mimirmind-* signals as the blocking path. We don't push the
    // report into a usage chunk here because mimirmind's SSE format
    // doesn't emit a terminal usage chunk (see prefill_done named
    // event for the token-count signal instead).
    TrimReport                trimReport;
    // M-FunctionCalling: the SSE path re-assembles structured tool_calls from
    // the same native markers the blocking path parses (see
    // ToolCallStreamDetector). tool_choice:"required" prefills the opener
    // onto the prompt (Qwen only — see ChatTemplate::toolCallOpenerText); its
    // text seeds the detector so the forced call's body is buffered from the
    // first generated token instead of leaking as content.
    std::string               forcedToolOpener;
    if (!prepareChatRequest(engine, cr, res, promptIds, stopIds, params,
                            trimReport, forcedToolOpener)) {
        return;
    }

    const std::string respId    = makeRequestId();
    const std::int64_t created  = unixNow();
    const std::string echoModel = target->id;

    // Disable proxy buffering / browser caching so SSE chunks reach the
    // client as they are produced.
    res.set_header("Cache-Control", "no-cache");
    res.set_header("Connection", "keep-alive");
    res.set_header("X-Accel-Buffering", "no");

    // The provider lambda owns the heavy work — taking the engine
    // mutex, running generate, writing chunks. The HTTP response
    // headers (200 + content-type) go out as soon as cpp-httplib
    // starts invoking the provider, so the client gets immediate
    // feedback that the request was accepted.
    //
    // Shared state lives on the heap so the provider lambda can be
    // re-entered safely if cpp-httplib calls it more than once.
    // StreamState relocated to server/ChatStreamState.hpp (8.30.11.2).
    const model::ChatTemplate::Style style =
        model::ChatTemplate::detectFromArch(engine.config().architecture);
    auto state = std::make_shared<ChatStreamState>(
        style, engine.tokenizer(), _cfg.preserveThinking,
        // Mirror ChatTemplate's thinkOn = enableThinking.value_or(false): the
        // prompt pre-closes the think block whenever thinking is off (default,
        // or explicit false), so the cleaner must start in content mode.
        /*thinkPreClosed=*/!ThinkingPolicy::resolve(cr, engine.config()));
    state->promptIds = std::move(promptIds);
    state->stopIds   = std::move(stopIds);
    state->params    = std::move(params);
    state->respId    = respId;
    state->created   = created;
    state->echoModel = echoModel;
    state->tenantId  = core::security::ScopedTenant::active();
    // 8.34.3 — lives as long as the SSE provider state (the handler returns
    // before the stream runs), so the request stays abortable throughout.
    state->keyId     = core::security::ScopedTenant::activeKeyId();
    state->ticket    = _inflight.enter(state->keyId);
    // 8.34.6 — session record; booked when the stream state is released.
    state->session   = _sessions.beginRequest(state->keyId, respId, echoModel, /*stream=*/true);
    state->includeUsage = cr.includeUsage;
    state->toolCallsEnabled = !cr.tools.empty() && cr.toolChoice != "none";
    state->toolFormat       = model::ChatTemplate::toolFormatFromArch(
        engine.config().architecture);
    state->toolSpecs        = cr.tools;
    // 8.25.6 — resolve the model's tool-call parser once (server-decided:
    // config.serve.json tool_call_parser, else auto-detect from arch). nullptr
    // for styles without a registered parser -> emitToolCallBlock keeps the
    // legacy extractBlock dispatch. For qwen3.6 this yields QwenToolParser whose
    // extractBlock is byte-identical to the old extractBlock(QwenChatML, QwenXml).
    state->toolParser       = ToolCallParserRegistry::instance().resolve(
        engine.config().toolCallParser, engine.config().architecture);
    state->toolChoice       = cr.toolChoice;
    state->forcedToolOpener = forcedToolOpener;
    state->responseFormat   = cr.responseFormat;
    state->jsonSchema       = cr.jsonSchema;
    state->logprobsWanted   = cr.logprobs;
    state->toolCallDetector = model::ToolCallStreamDetector(
        style, state->toolCallsEnabled, forcedToolOpener);
    // 8.25.9 — Hermes JSON (Kolibri-1, Qwen2.5) streams call arguments
    // incrementally; the XML dialect keeps the whole-block path.
    state->streamToolArgs =
        state->toolCallsEnabled && style == model::ChatTemplate::Style::QwenChatML &&
        state->toolFormat == model::ChatTemplate::ToolFormat::HermesJson;
    // M-Munin.3 (full): move (not copy) the pin into state so it outlives
    // this function — see ChatStreamState::pin.
    state->pin = std::move(target->pin);

    res.set_chunked_content_provider(
        "text/event-stream",
        [this, state,
         targetEngine  = target->engine,
         targetMutex   = target->mutex,
         targetSpec    = target->spec,
         targetBatcher = target->batcher]
        (std::size_t /*offset*/, httplib::DataSink& sink) -> bool {
            return runStreamSession(state, targetEngine, targetMutex,
                                    targetSpec, targetBatcher, sink);
        });
}

bool ChatCompletionHandler::runStreamSession(
        std::shared_ptr<ChatStreamState>     state,
        runtime::InferenceEngine*            targetEngine,
        std::mutex*                          targetMutex,
        runtime::SpeculativeDecoder*         targetSpec,
        runtime::serving::ContinuousBatcher* targetBatcher,
        httplib::DataSink&                   sink) {
            if (state->done) {
                return false;
            }
            state->done = true;
            // 8.19.10 — nothing may escape the provider: an uncaught throw
            // (historically: json::dump on invalid UTF-8 in model-derived
            // text) tears the chunked stream down after the role chunk with
            // NO finish_reason, and clients retry-storm. Body kept at its
            // original indentation; the catch at the bottom closes the
            // stream properly.
            try {

            auto& targetEng = *targetEngine;
            const auto& tok = targetEng.tokenizer();

            // M-FunctionCalling: parse one completed marker-delimited block
            // (see ToolCallStreamDetector) with the style-appropriate parser
            // and emit it as a `delta.tool_calls` chunk — the SSE shape
            // clients (and Bifröst's Anthropic-SSE translator) expect.
            // Returns false on a write failure (client gone), matching the
            // other Sse write helpers' contract. A block that fails to parse
            // in every dialect is suppressed (with a warning) instead of
            // leaking raw marker text into an agent transcript.
            // 8.25.9 — write one streamer step: announce the call (content held
            // before it goes first), then any new arguments fragment.
            auto writeToolStep = [&](const HermesToolCallStreamer::Step& step) -> bool {
                const int index = state->nextToolCallIndex;
                if (step.header) {
                    std::string before = std::move(state->heldContent);
                    state->heldContent.clear();
                    state->contentHoldActive = false;
                    before += state->utf8Pending;
                    state->utf8Pending.clear();
                    if (!before.empty() &&
                        !SseEncoder::writeSseEvent(
                            sink, SseEncoder::buildContentChunk(
                                      state->respId, state->created,
                                      state->echoModel, before))) {
                        return false;
                    }
                    state->streamingCallId    = makeToolCallId();
                    state->anyToolCallEmitted = true;
                    if (!SseEncoder::writeSseEvent(
                            sink, SseEncoder::buildToolCallChunk(
                                      state->respId, state->created, state->echoModel,
                                      index, state->streamingCallId,
                                      state->argStreamer.name(), ""))) {
                        return false;
                    }
                }
                if (!step.argsDelta.empty()) {
                    return SseEncoder::writeSseEvent(
                        sink, SseEncoder::buildToolCallArgsChunk(
                                  state->respId, state->created, state->echoModel,
                                  index, step.argsDelta));
                }
                return true;
            };
            // Advance the streamer over the detector's growing call buffer.
            auto advanceToolStream = [&]() -> bool {
                if (!state->streamToolArgs || !state->toolCallDetector.buffering()) {
                    return true;
                }
                return writeToolStep(
                    state->argStreamer.advance(state->toolCallDetector.completedBlock()));
            };

            auto emitToolCallBlock = [&](const std::string& block) -> bool {
                if (state->streamToolArgs) {
                    if (!writeToolStep(state->argStreamer.advance(block))) {
                        return false;
                    }
                    if (state->argStreamer.started()) {
                        // The call is already on the wire: close its arguments
                        // (rest + closers of a truncated object), then check the
                        // streamed JSON against the parser's result.
                        const std::string tail = state->argStreamer.finish();
                        state->streamedCallTruncated =
                            state->streamedCallTruncated || state->argStreamer.truncated();
                        if (!tail.empty() &&
                            !SseEncoder::writeSseEvent(
                                sink, SseEncoder::buildToolCallArgsChunk(
                                          state->respId, state->created,
                                          state->echoModel,
                                          state->nextToolCallIndex, tail))) {
                            return false;
                        }
                        const std::vector<model::ToolCall> parsed =
                            state->toolParser
                                ? state->toolParser->extractBlock(
                                      block, state->toolSpecs, /*bare=*/false)
                                : ToolCallExtractor::extractBlock(
                                      block, state->style, state->toolFormat,
                                      state->toolSpecs, /*bare=*/false);
                        const json streamed = json::parse(
                            state->argStreamer.streamed(), nullptr, false);
                        const bool same =
                            parsed.size() == 1 &&
                            parsed.front().name == state->argStreamer.name() &&
                            !streamed.is_discarded() &&
                            streamed == json::parse(parsed.front().argumentsJson,
                                                    nullptr, false);
                        if (!same && !state->argStreamer.truncated()) {
                            MM_LOG_WARN("server",
                                        "stream {}: streamed tool call '{}' does not "
                                        "match the parsed block ({} call(s)) — client "
                                        "sees the streamed arguments",
                                        state->respId, state->argStreamer.name(),
                                        parsed.size());
                        }
                        ++state->nextToolCallIndex;
                        state->argStreamer.reset();
                        return true;
                    }
                    state->argStreamer.reset();   // not streamable: whole-block path
                }
                // Same native-dialect-first, other-dialect-fallback order as
                // the blocking path (8.19.6). A block captured via the BARE
                // `<function=` opener (8.19.9 — envelope dropped) goes
                // through the name-gated bare parser.
                const bool bare =
                    block.rfind("<function=", 0) == 0;
                // 8.25.6 — route the block parse through the server-resolved
                // parser (registry). QwenToolParser/GemmaToolParser wrap the same
                // ToolCallExtractor::extractBlock ladder (8.30.5), so this is
                // byte-identical to the former inline dispatch; it just selects
                // the parser per-model instead of branching on style/toolFormat
                // here. nullptr (unmapped style) keeps the legacy dispatch.
                const std::vector<model::ToolCall> calls =
                    state->toolParser
                        ? state->toolParser->extractBlock(
                              block, state->toolSpecs, bare)
                        : ToolCallExtractor::extractBlock(
                              block, state->style, state->toolFormat,
                              state->toolSpecs, bare);
                if (calls.empty()) {
                    if (bare) {
                        // The bare capture is speculative (no envelope): a
                        // block that fails the name-gated parse is ordinary
                        // content — surface it instead of suppressing.
                        return SseEncoder::writeSseEvent(
                            sink,
                            SseEncoder::buildContentChunk(
                                state->respId, state->created,
                                state->echoModel, block));
                    }
                    // Unparseable in every dialect — suppress the raw marker
                    // span rather than leaking it as content (mirrors the
                    // blocking path, 8.19.6). Nothing to stream for it.
                    MM_LOG_WARN("server",
                                "stream {}: tool-call block failed to parse in "
                                "any dialect — suppressed {} byte marker span",
                                state->respId, block.size());
                    return true;
                }
                for (const auto& call : calls) {
                    const std::string callId = makeToolCallId();   // 8.25.8
                    if (!SseEncoder::writeSseEvent(
                            sink,
                            SseEncoder::buildToolCallChunk(
                                state->respId, state->created, state->echoModel,
                                state->nextToolCallIndex, callId, call.name,
                                call.argumentsJson))) {
                        return false;
                    }
                    ++state->nextToolCallIndex;
                    state->anyToolCallEmitted = true;
                }
                return true;
            };

            // 1. Initial role chunk so clients see {role:"assistant"}.
            if (!SseEncoder::writeSseEvent(
                    sink,
                    SseEncoder::buildRoleChunk(state->respId, state->created,
                                   state->echoModel))) {
                MM_LOG_INFO("server",
                            "stream {}: client closed before role chunk",
                            state->respId);
                return false;
            }

            // 2. Generate under the engine mutex; emit each non-stop
            //    token as a delta-content chunk. The onToken returning
            //    false causes generate() to abort cleanly.
            std::size_t              emittedTokens = 0;
            // 8.25.9 — every generated (non-stop) token, incl. tool-call and
            // reasoning tokens; emittedTokens counts content chunks only.
            std::size_t              generatedTokens = 0;
            runtime::GenerateStats   stats;
            bool                     clientGone    = false;

            auto isStop = [&](std::int32_t id) {
                if (id == tok.eosId()) return true;
                for (auto s : state->stopIds) {
                    if (id == s) return true;
                }
                return false;
            };

            auto onToken = [&](std::int32_t id) -> bool {
                // 8.34.3 — key revoked with abortInFlight: stop decoding.
                if (state->ticket && state->ticket->aborted()) {
                    return false;
                }
                if (isStop(id)) {
                    // Do not surface the stop token's text. The engine
                    // checks isStop on the next iteration and exits.
                    // M-FunctionCalling: Gemma 4's tool-call closer is one of
                    // stopIds (see ChatTemplate::toolCallStopIds) — its text
                    // never reaches the detector below, so finalize here
                    // instead when a call was in flight.
                    if (state->toolCallsEnabled && state->toolCallDetector.buffering()) {
                        state->toolCallDetector.closeOnStop();
                        if (!emitToolCallBlock(state->toolCallDetector.completedBlock())) {
                            clientGone = true;
                            return false;
                        }
                        state->toolCallDetector.reset();
                    }
                    return true;
                }
                // Snapshot the per-token progress even for stripped
                // tokens so /v1/system/status reflects real decode work.
                _tracker.incrementDecodeTokens(state->respId);
                ++generatedTokens;
                std::string txt = tok.decode(
                    std::span<const std::int32_t>{&id, 1},
                    /*skipSpecial=*/true);
                if (txt.empty()) {
                    return true;
                }

                // Split thinking from answer: `txt` becomes the answer content
                // (may be emptied), `reasoning` the thinking fragment. Structural
                // markup (Gemma 4 channel / Qwen3 <think>…</think>) is consumed.
                std::string reasoning;
                const bool hasContent = state->cleaner.feed(id, txt, reasoning);

                // Reasoning delta → delta.reasoning_content (own UTF-8 hold
                // buffer so a multibyte codepoint split across tokens never
                // ships broken). vLLM / llama.cpp reasoning-model shape.
                if (!reasoning.empty()) {
                    state->reasoningPending.append(reasoning);
                    const std::size_t rcut = SseEncoder::utf8IncompleteTailStart(
                        state->reasoningPending);
                    if (rcut > 0) {
                        std::string remit = state->reasoningPending.substr(0, rcut);
                        state->reasoningPending.erase(0, rcut);
                        if (!SseEncoder::writeSseEvent(
                                sink,
                                SseEncoder::buildReasoningChunk(
                                    state->respId, state->created,
                                    state->echoModel, remit))) {
                            clientGone = true;
                            return false;   // abort generate()
                        }
                    }
                }

                if (!hasContent) {
                    return true;
                }

                // M-FunctionCalling: detect a native tool-call marker span
                // within the answer content and buffer it instead of
                // streaming it as text — see ToolCallStreamDetector. `txt`
                // comes back shortened to whatever content (if any) precedes
                // an opener found this token; a no-op when disabled or no
                // marker is in play, so plain-text streaming is unchanged.
                const bool toolCallCompleted =
                    state->toolCallsEnabled && state->toolCallDetector.feed(txt);

                // 8.19.10 — decide/apply held-content mode. Detector-held
                // opener candidates never reach txt, so a proper tool call
                // does not trip this; only '<'-leading visible content does.
                if (!txt.empty() && state->toolCallsEnabled &&
                    !state->firstContentSeen) {
                    const std::size_t nw = txt.find_first_not_of(" \t\n\r");
                    if (nw != std::string::npos) {
                        state->firstContentSeen  = true;
                        state->contentHoldActive = (txt[nw] == '<');
                    }
                }
                if (!txt.empty() && state->contentHoldActive) {
                    state->heldContent.append(txt);
                    txt.clear();
                }

                // 8.25.9 — hold whitespace-only content after a tool call (the
                // "\n" between two calls); release it only before real text.
                if (!txt.empty() && state->anyToolCallEmitted) {
                    if (txt.find_first_not_of(" \t\n\r") == std::string::npos) {
                        state->wsAfterCall += txt;
                        txt.clear();
                    } else {
                        txt.insert(0, state->wsAfterCall);
                        state->wsAfterCall.clear();
                    }
                }
                if (!txt.empty()) {
                    state->utf8Pending.append(txt);
                    const std::size_t cut =
                        SseEncoder::utf8IncompleteTailStart(state->utf8Pending);
                    if (cut > 0) {
                        std::string emit = state->utf8Pending.substr(0, cut);
                        state->utf8Pending.erase(0, cut);

                        if (!SseEncoder::writeSseEvent(
                                sink,
                                SseEncoder::buildContentChunk(state->respId, state->created,
                                                  state->echoModel, emit))) {
                            clientGone = true;
                            return false;   // abort generate()
                        }
                        ++emittedTokens;
                    }
                }

                // 8.25.9 — stream the open call's header / argument fragments.
                if (!toolCallCompleted && !advanceToolStream()) {
                    clientGone = true;
                    return false;
                }

                if (toolCallCompleted) {
                    // Held prose preceding a real call is ordinary content —
                    // surface it before the call chunk, then leave hold mode
                    // (content after a call streams normally).
                    if (!state->heldContent.empty()) {
                        if (!SseEncoder::writeSseEvent(
                                sink,
                                SseEncoder::buildContentChunk(
                                    state->respId, state->created,
                                    state->echoModel, state->heldContent))) {
                            clientGone = true;
                            return false;
                        }
                        state->heldContent.clear();
                    }
                    state->contentHoldActive = false;
                    if (!emitToolCallBlock(state->toolCallDetector.completedBlock())) {
                        clientGone = true;
                        return false;
                    }
                    state->toolCallDetector.reset();
                }
                return true;
            };

            // Named SSE event fired between prefill and the first
            // decode token so a streaming client can flip its UX from
            // "reading your prompt" to "answering". The OpenAI stream
            // demuxer ignores named events, browsers pick it up via
            // EventSource.addEventListener.
            auto onPrefillDone =
                [&](const runtime::InferenceEngine::PrefillDone& p) {
                    _tracker.markPrefillDone(state->respId);
                    const json payload = {
                        {"prompt_tokens",    p.promptTokens},
                        {"prefilled_tokens", p.prefilledTokens},
                        {"prefill_ms",       p.prefillMs},
                        {"response_id",      state->respId},
                    };
                    if (!SseEncoder::writeSseNamedEvent(sink, "prefill_done", payload)) {
                        clientGone = true;
                    }
                };

            // Per-block prefill progress, rate-limited so a fast prefill
            // (~10 ms per block on Gemma 4 26B) doesn't fire 34 SSE
            // events in half a second. First and last blocks always
            // emit; in between we throttle to one event per ~200 ms so
            // a browser progress bar updates smoothly on long prompts
            // without spamming short ones.
            double lastProgressMs = -1.0;
            constexpr double kProgressMinIntervalMs = 200.0;
            auto onPrefillProgress =
                [&](const runtime::InferenceEngine::PrefillProgress& p)
                    -> bool {
                    // Snapshot for /v1/system/status polling — kept
                    // outside the SSE-rate-limit branch so the status
                    // block sees every completed transformer layer.
                    _tracker.updatePrefillProgress(state->respId, p.blocksDone, p.blocksTotal, p.elapsedMs);
                    // M7g — poll for a client-side disconnect on every
                    // block. If clientGone flipped between blocks (via
                    // the throttle branch below OR via a broken write
                    // from onToken during a previous prefill call —
                    // rare but possible in edge flows), tell the engine
                    // to stop at the next barrier.
                    if (clientGone ||
                        (state->ticket && state->ticket->aborted())) {
                        return false;
                    }
                    const bool isFirst = (p.blocksDone == 1);
                    const bool isLast  = (p.blocksDone == p.blocksTotal);
                    const bool dueByTime =
                        (p.elapsedMs - lastProgressMs) >=
                        kProgressMinIntervalMs;
                    if (!isFirst && !isLast && !dueByTime) {
                        return true;  // no SSE this tick, keep going
                    }
                    lastProgressMs = p.elapsedMs;
                    const json payload = {
                        {"blocks_done",  p.blocksDone},
                        {"blocks_total", p.blocksTotal},
                        {"elapsed_ms",   p.elapsedMs},
                        {"response_id",  state->respId},
                    };
                    if (!SseEncoder::writeSseNamedEvent(sink, "prefill_progress",
                                            payload)) {
                        clientGone = true;
                        return false;  // abort prefill at next barrier
                    }
                    return true;
                };

            std::vector<std::int32_t> generated;
            std::string               errorMessage;
            // Register this request with the status snapshot so
            // /v1/system/status can report prefill+decode progress
            // while it runs. The RAII guard releases on scope exit —
            // covers early error exits and generate() throws.
            _tracker.begin(state->respId,
                           state->promptIds.size(),
                           state->params.maxNewTokens,
                           /*streaming=*/true);
            RequestTracker::Guard requestGuard{&_tracker, state->respId};
            // M-Cuda.Batch D2e.2 — batcher-serviced streaming for the
            // resolved target. The batcher drives onToken per decoded token
            // exactly like generate(); it has no prefill-phase callbacks, so
            // a streaming client just sees decode deltas (no prefill_done /
            // prefill_progress events on this path). onToken returning
            // false (client gone) cancels the batcher request. M-Munin.3
            // (full): a pool-mode target carries its own per-slot batcher
            // (targetBatcher); the default engine still uses the
            // process-wide _cfg.batcher as before.
            auto* activeBatcher =
                targetBatcher != nullptr
                    ? targetBatcher
                    : (targetEngine == this->_dispatcher.defaultEnginePtr()
                           ? this->_cfg.batcher
                           : nullptr);
            const bool useBatcher = activeBatcher != nullptr;
            if (useBatcher) {
                try {
                    // 8.19.13.3: mask the primary decode to the tool-call
                    // grammar (body-rooted for "required" — the opener is
                    // prefilled). Mirrors the blocking path; the streaming
                    // twin previously ran the primary decode unconstrained.
                    // 8.19.14 part B — per-token logprobs chunk (streaming).
                    std::function<void(const runtime::TokenLogprobs&)> onLpFn;
                    if (state->logprobsWanted) {
                        onLpFn = [&](const runtime::TokenLogprobs& lp) {
                            if (!lp.captured) { return; }
                            nlohmann::json content = nlohmann::json::array();
                            content.push_back(
                                LogprobsBuilder::entryJson(lp.token, lp, tok));
                            if (!SseEncoder::writeSseEvent(
                                    sink, SseEncoder::buildLogprobsChunk(
                                              state->respId, state->created,
                                              state->echoModel,
                                              std::move(content)))) {
                                clientGone = true;
                            }
                        };
                    }
                    // Prefill telemetry now flows on the batcher path too:
                    // hand the prefill_done callback + GenerateStats through so a
                    // streaming client sees real prefilled/cached tokens instead
                    // of 0/0 (was single-session-only).
                    std::function<void(const runtime::InferenceEngine::PrefillDone&)>
                        onPrefillDoneFn = onPrefillDone;
                    generated = BatcherRunner::run(*activeBatcher,
                                              state->promptIds, state->params,
                                              state->stopIds, state->tenantId,
                                              onToken,
                                              makeDecodeConstraint(
                                                  state->toolSpecs,
                                                  state->toolChoice,
                                                  state->toolFormat,
                                                  state->forcedToolOpener,
                                                  state->responseFormat,
                                                  state->jsonSchema, tok),
                                              /*outLp=*/nullptr,
                                              onLpFn ? &onLpFn : nullptr,
                                              /*outStats=*/&stats,
                                              &onPrefillDoneFn,
                                              state->ticket
                                                  ? &state->ticket->abort()
                                                  : nullptr);
                } catch (const runtime::serving::ServingTenantQuotaError& e) {
                    // Race-path 429 (pre-check in handle() sheds the rest).
                    this->_metrics.recordQuotaRejected(state->tenantId, state->keyId);
                    errorMessage = e.what();
                } catch (const runtime::serving::ServingOverloadedError& e) {
                    this->_metrics.recordOverloadRejected(state->tenantId, state->keyId);
                    errorMessage = e.what();
                } catch (const std::exception& e) {
                    this->_metrics.recordError(state->tenantId, state->keyId);
                    errorMessage = e.what();
                }
            } else {
                std::lock_guard<std::mutex> lk{*targetMutex};
                try {
                    if (targetSpec != nullptr) {
                        generated = targetSpec->generate(
                            state->promptIds, state->params,
                            onToken, &stats,
                            onPrefillDone, onPrefillProgress);
                    } else {
                        generated = targetEng.generate(state->promptIds,
                                                    state->params,
                                                    onToken,
                                                    &stats,
                                                    onPrefillDone,
                                                    onPrefillProgress);
                    }
                } catch (const std::exception& e) {
                    this->_metrics.recordError(state->tenantId, state->keyId);
                    errorMessage = e.what();
                }
            }

            if (clientGone) {
                // Distinguish prefill vs decode abort in the log so the
                // operator can spot Pegenaut cancels happening during
                // the (potentially long) prefill phase — those are the
                // highest-value ones to see, they show the user gave up
                // while waiting for the first token.
                const bool cancelledInPrefill = (generatedTokens == 0);
                MM_LOG_INFO("server",
                            "stream {}: aborted mid-{} "
                            "(emitted={}, prefill={:.0f}ms)",
                            state->respId,
                            cancelledInPrefill ? "prefill" : "decode",
                            emittedTokens, stats.prefillMs);
                if (state->session) state->session->cancelled();
                sink.done();
                return false;
            }

            // 8.34.3 — key revoked with abortInFlight: end the stream with a
            // structured permission error + a proper finish/[DONE] so the
            // client does not treat it as a retryable truncated stream.
            if (state->ticket && state->ticket->aborted()) {
                if (state->session) state->session->aborted();
                MM_LOG_INFO("server", "stream {}: aborted — API key {} revoked",
                            state->respId, state->ticket->keyId());
                json errChunk = SseEncoder::streamChunkSkeleton(state->respId,
                                                    state->created,
                                                    state->echoModel);
                errChunk["error"] = json{
                    {"message", "API key revoked"},
                    {"type",    "permission_error"},
                };
                (void)SseEncoder::writeSseEvent(sink, errChunk);
                (void)SseEncoder::writeSseEvent(
                    sink,
                    SseEncoder::buildFinishChunk(state->respId, state->created,
                                                 state->echoModel, "stop"));
                (void)SseEncoder::writeSseDone(sink);
                sink.done();
                return false;
            }

            if (!errorMessage.empty()) {
                // Surface the error as an SSE event so the client sees
                // a structured failure rather than just a half-stream.
                json errChunk = SseEncoder::streamChunkSkeleton(state->respId,
                                                    state->created,
                                                    state->echoModel);
                errChunk["error"] = json{
                    {"message", errorMessage},
                    {"type",    "server_error"},
                };
                (void)SseEncoder::writeSseEvent(sink, errChunk);
                MM_LOG_ERROR("server",
                             "stream {}: generate failed: {}",
                             state->respId, errorMessage);
                // 8.19.10 — even a failed stream must TERMINATE properly:
                // a finish_reason chunk + [DONE]. Clients treat a stream
                // that just ends after the role chunk as retryable and
                // retry-storm (~20 empty responses seen live).
                (void)SseEncoder::writeSseEvent(
                    sink,
                    SseEncoder::buildFinishChunk(state->respId, state->created,
                                                 state->echoModel, "stop"));
                (void)SseEncoder::writeSseDone(sink);
                sink.done();
                return false;
            }

            // 8.25.10 — the cleaner may still hold a tail that looked like the
            // start of a split marker but never completed (e.g. a trailing '<').
            // It is ordinary output: route it like a last token (tool-call
            // detector, held-content mode, UTF-8 flush) so it is not dropped.
            {
                std::string tailReasoning;
                std::string tail = state->cleaner.flush(tailReasoning);
                state->reasoningPending.append(tailReasoning);
                bool tailCompletedCall = false;
                if (!tail.empty() && state->toolCallsEnabled) {
                    tailCompletedCall = state->toolCallDetector.feed(tail);
                }
                if (!tail.empty() && state->toolCallsEnabled &&
                    !state->firstContentSeen) {
                    const std::size_t nw = tail.find_first_not_of(" \t\n\r");
                    if (nw != std::string::npos) {
                        state->firstContentSeen  = true;
                        state->contentHoldActive = (tail[nw] == '<');
                    }
                }
                if (state->contentHoldActive) {
                    state->heldContent.append(tail);
                } else {
                    state->utf8Pending.append(tail);
                }
                if (tailCompletedCall) {
                    if (!state->heldContent.empty()) {
                        state->utf8Pending.insert(0, state->heldContent);
                        state->heldContent.clear();
                    }
                    state->contentHoldActive = false;
                    if (!state->utf8Pending.empty()) {
                        (void)SseEncoder::writeSseEvent(
                            sink, SseEncoder::buildContentChunk(
                                      state->respId, state->created,
                                      state->echoModel, state->utf8Pending));
                        state->utf8Pending.clear();
                    }
                    (void)emitToolCallBlock(state->toolCallDetector.completedBlock());
                    state->toolCallDetector.reset();
                }
            }

            // M-FunctionCalling: a call still open here means generation
            // ended without a closer reaching either the detector (Qwen) or
            // isStop (Gemma 4) — most likely max_tokens hit mid-call. Finalize
            // best-effort, mirroring ToolCallParser's tolerance for an
            // unterminated final block, rather than silently dropping it.
            // Any text held back purely as a defensive tail against a marker
            // split across tokens (and that never became part of a call) is
            // ordinary trailing content — fold it into the normal UTF-8 flush
            // below instead of a separate write.
            if (state->toolCallsEnabled) {
                if (state->toolCallDetector.buffering()) {
                    state->toolCallDetector.closeOnStop();
                    (void)emitToolCallBlock(state->toolCallDetector.completedBlock());
                    state->toolCallDetector.reset();
                }
                state->utf8Pending.append(state->toolCallDetector.takePendingFlush());
            }

            // 8.19.10 — end-of-turn resolution of HELD content ('<'-leading
            // answer while tools were offered, buffered server-side instead
            // of streamed). Try the whole-response fallback parsers first
            // (bare XML / bare JSON — previously blocking-only), then the
            // one-shot salvage re-decode for unparseable tool-markup salad;
            // genuine '<'-leading prose (raw HTML/code) streams out here.
            if (state->toolCallsEnabled && !state->anyToolCallEmitted &&
                (state->contentHoldActive || !state->heldContent.empty())) {
                std::string full = std::move(state->heldContent);
                state->heldContent.clear();
                full += state->utf8Pending;
                state->utf8Pending.clear();

                // 8.30.5 — bare-XML → bare-JSON → tool_code fallback ladder,
                // shared with the blocking else branch via
                // ToolCallExtractor::extractBareFallbacks. The tool_code log line
                // stays here (stream-specific wording).
                auto streamFb =
                    ToolCallExtractor::extractBareFallbacks(full, state->toolSpecs);
                std::vector<model::ToolCall> calls = std::move(streamFb.calls);
                if (streamFb.fromToolCode) {
                    MM_LOG_INFO("server",
                                "stream {}: tool-call parsed from native "
                                "tool_code fence ({} call(s))",
                                state->respId, calls.size());
                }

                bool saladSuppressed = false;
                const char* off = std::getenv("MIMIRMIND_TOOL_SALVAGE");
                // 8.19.13.1 — broadened tool-intent trigger (blocking twin):
                // salad OR a fence / XML opener / bare NAME(args) for an offered
                // tool in the held content.
                bool streamFenceOrCall = false;
                for (const char* h : {"```tool_code", "<function", "<tool_call"}) {
                    if (full.find(h) != std::string::npos) {
                        streamFenceOrCall = true; break;
                    }
                }
                if (!streamFenceOrCall) {
                    for (const auto& s : state->toolSpecs) {
                        if (!s.name.empty()
                            && full.find(s.name + "(") != std::string::npos) {
                            streamFenceOrCall = true; break;
                        }
                    }
                }
                // 8.19.13.2 — a parsed-but-required-arg-missing call is also a
                // salvage trigger (a dialect drift past the trigger-mask closed
                // it empty); force a canonical, grammar-constrained re-decode.
                const bool streamGrammarOn  = toolGrammarEnabled();
                const bool streamMissingReq = streamGrammarOn && !calls.empty()
                    && callsMissingRequired(calls, state->toolSpecs);
                const std::vector<model::ToolCall> streamOrigCalls = calls;
                if ((calls.empty() || streamMissingReq) &&
                    (off == nullptr || off[0] != '0') &&
                    state->style == model::ChatTemplate::Style::QwenChatML &&
                    (streamMissingReq
                     || model::ToolCallParser::looksLikeToolMarkupSalad(full)
                     || streamFenceOrCall)) {
                    // One-shot forced re-decode — the blocking path's twin.
                    const std::string_view kSalvageOpener =
                        ToolCallSalvage::openerText(state->style, state->toolFormat);
                    // 8.30.11.2 — shared salvage re-decode core (ToolCallSalvage);
                    // streaming always forces greedy (alwaysGreedy=true).
                    auto redecoder =
                        [&](const std::vector<std::int32_t>& sprompt,
                            const runtime::GenerateParams&    sp,
                            std::shared_ptr<model::ToolCallConstraint> fc)
                        -> std::vector<std::int32_t> {
                        auto noopToken = [](std::int32_t) { return true; };
                        if (useBatcher) {
                            return BatcherRunner::run(
                                *activeBatcher, sprompt, sp, state->stopIds,
                                state->tenantId, noopToken, fc);
                        }
                        std::lock_guard<std::mutex> lk{*targetMutex};
                        runtime::GenerateStats salvStats;
                        auto noPrefillDone =
                            [](const runtime::InferenceEngine::PrefillDone&) {};
                        auto noPrefillProgress =
                            [](const runtime::InferenceEngine::PrefillProgress&) {
                                return true;
                            };
                        return targetEng.generate(
                            sprompt, sp, noopToken, &salvStats,
                            noPrefillDone, noPrefillProgress);
                    };
                    const std::vector<std::int32_t> redecoded =
                        ToolCallSalvage::redecode(
                            state->promptIds, state->params, state->toolSpecs,
                            tok, state->style, state->toolFormat, streamGrammarOn,
                            /*alwaysGreedy=*/true, redecoder,
                            "stream " + state->respId + ": ");
                    if (!redecoded.empty()) {
                        const std::string salvText =
                            std::string{kSalvageOpener} +
                            tok.decode(redecoded, /*skipSpecial=*/false);
                        calls = ToolCallSalvage::parse(salvText, state->toolSpecs,
                                                       state->style, state->toolFormat);
                    }
                    if (calls.empty() && streamMissingReq) {
                        // Do not drop below the original incomplete call.
                        calls = streamOrigCalls;
                        MM_LOG_WARN("server",
                                    "stream {}: tool-salvage: forced re-decode "
                                    "yielded no call for a required-arg-missing "
                                    "call — keeping original", state->respId);
                    } else if (calls.empty()) {
                        MM_LOG_WARN("server",
                                    "stream {}: tool-salvage: {} byte markup "
                                    "salad suppressed — re-decode yielded no "
                                    "call", state->respId, full.size());
                        saladSuppressed = true;
                    } else {
                        MM_LOG_WARN("server",
                                    "stream {}: tool-salvage: {} byte markup "
                                    "salad re-decoded into {} call(s)",
                                    state->respId, full.size(), calls.size());
                    }
                }

                // Normalise names to offered tools (blocking-path twin).
                if (!calls.empty()) {
                    normalizeToolCallNames(calls, state->toolSpecs);
                }
                if (!calls.empty()) {
                    for (const auto& call : calls) {
                        const std::string callId = makeToolCallId();   // 8.25.8
                        (void)SseEncoder::writeSseEvent(
                            sink,
                            SseEncoder::buildToolCallChunk(
                                state->respId, state->created,
                                state->echoModel, state->nextToolCallIndex,
                                callId, call.name, call.argumentsJson));
                        ++state->nextToolCallIndex;
                        state->anyToolCallEmitted = true;
                    }
                } else if (!saladSuppressed && !full.empty()) {
                    // Genuine '<'-leading prose — deliver it now in one chunk.
                    (void)SseEncoder::writeSseEvent(
                        sink,
                        SseEncoder::buildContentChunk(state->respId,
                                                      state->created,
                                                      state->echoModel, full));
                }
            }

            // Flush any leftover reasoning buffer first (a model that stops
            // while still "thinking" — e.g. length cutoff mid-<think> — should
            // still surface what it reasoned).
            if (!state->reasoningPending.empty()) {
                (void)SseEncoder::writeSseEvent(
                    sink,
                    SseEncoder::buildReasoningChunk(state->respId, state->created,
                                      state->echoModel, state->reasoningPending));
                state->reasoningPending.clear();
            }

            // 8.25.9 — trailing whitespace after a tool call is not an answer.
            if (state->anyToolCallEmitted &&
                state->utf8Pending.find_first_not_of(" \t\n\r") == std::string::npos) {
                state->utf8Pending.clear();
            }
            // Flush any UTF-8 buffer leftover (partial codepoint at the
            // end — rare but possible when the model stops mid-grapheme
            // on length cutoff). Receivers may show U+FFFD.
            if (!state->utf8Pending.empty()) {
                (void)SseEncoder::writeSseEvent(
                    sink,
                    SseEncoder::buildContentChunk(state->respId, state->created,
                                      state->echoModel,
                                      state->utf8Pending));
                state->utf8Pending.clear();
            }

            // 3. Finish chunk + DONE sentinel. finish_reason is "stop"
            //    if a stop token broke the decode loop, "length" if we
            //    exhausted maxNewTokens.
            const bool hitStop = stats.hitStop
                || (!generated.empty() && isStop(generated.back()));
            // M-FunctionCalling: matches the blocking path — a turn that
            // emitted a tool call reports "tool_calls" regardless of which
            // stop condition ended decoding.
            // 8.25.9 — a streamed call cut by max_tokens is not a finished
            // call: report "length" like the blocking path (which drops it).
            const std::string finish =
                state->anyToolCallEmitted && !state->streamedCallTruncated
                    ? "tool_calls"
                    : (hitStop && !state->streamedCallTruncated ? "stop" : "length");

            (void)SseEncoder::writeSseEvent(
                sink,
                SseEncoder::buildFinishChunk(state->respId, state->created,
                                 state->echoModel, finish));

            // OpenAI stream_options.include_usage: a terminal usage chunk
            // (empty choices + usage) after the finish chunk, before [DONE].
            if (state->includeUsage) {
                (void)SseEncoder::writeSseEvent(
                    sink,
                    SseEncoder::buildUsageChunk(state->respId, state->created,
                                     state->echoModel, state->promptIds.size(),
                                     generatedTokens, stats.cachedTokens));
            }
            (void)SseEncoder::writeSseDone(sink);

            std::string streamSpecSuffix;
            if (stats.specDecRounds > 0 && stats.specDecDrafted > 0) {
                const double acceptRate =
                    static_cast<double>(stats.specDecAccepted)
                  / static_cast<double>(stats.specDecDrafted);
                streamSpecSuffix =
                      " spec_rounds=" + std::to_string(stats.specDecRounds)
                    + " spec_acc="   + std::to_string(stats.specDecAccepted)
                    + "/"            + std::to_string(stats.specDecDrafted)
                    + " spec_rate="  + std::to_string(acceptRate);
            }
            MM_LOG_INFO("server",
                        "stream {} model={} prompt={} cached={} emitted={} "
                        "generated={} prefill={:.0f}ms decode={:.0f}ms "
                        "energy={:.1f}J finish={}{}",
                        state->respId, state->echoModel,
                        state->promptIds.size(), stats.cachedTokens,
                        emittedTokens, generatedTokens,
                        stats.prefillMs, stats.decodeMs,
                        stats.packageJoules, finish, streamSpecSuffix);

            this->_metrics.recordSuccess(
                state->tenantId, state->promptIds.size(), generatedTokens,
                stats.packageJoules, stats.prefillMs, stats.decodeMs,
                state->echoModel, state->keyId);
            if (state->session) {
                state->session->succeeded(state->promptIds.size(), generatedTokens,
                                          stats.prefillMs, finish);
            }

            sink.done();
            return false;
            } catch (const std::exception& e) {
                // 8.19.10 catch-all (see the try at the top): close the
                // stream with an error chunk + finish_reason + [DONE] so the
                // client sees a terminated response, never a bare role chunk.
                MM_LOG_ERROR("server",
                             "stream {}: provider exception: {}",
                             state->respId, e.what());
                json errChunk = SseEncoder::streamChunkSkeleton(
                    state->respId, state->created, state->echoModel);
                errChunk["error"] = json{
                    {"message", std::string{"internal: "} + e.what()},
                    {"type",    "server_error"},
                };
                (void)SseEncoder::writeSseEvent(sink, errChunk);
                (void)SseEncoder::writeSseEvent(
                    sink,
                    SseEncoder::buildFinishChunk(state->respId, state->created,
                                                 state->echoModel, "stop"));
                (void)SseEncoder::writeSseDone(sink);
                sink.done();
                return false;
            }
}

} // namespace mimirmind::server