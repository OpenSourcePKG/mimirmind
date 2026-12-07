// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/ModelSettingsJson.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <string_view>

extern char** environ;   // POSIX

namespace mimirmind::server {

namespace {

using json = nlohmann::json;

json orNull(std::size_t v) { return v > 0 ? json(v) : json(nullptr); }

json optBool(const std::optional<bool>& v) { return v ? json(*v) : json(nullptr); }

} // namespace

bool ModelSettingsJson::looksSecret(const std::string& name) {
    std::string up(name);
    std::transform(up.begin(), up.end(), up.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    static constexpr std::array<std::string_view, 5> kMarks{"KEY", "TOKEN", "SECRET", "PASS", "AUTH"};
    return std::any_of(kMarks.begin(), kMarks.end(),
                       [&](std::string_view m) { return up.find(m) != std::string::npos; });
}

std::vector<std::pair<std::string, std::string>> ModelSettingsJson::collectEnvFlags() {
    std::vector<std::pair<std::string, std::string>> out;
    constexpr std::string_view kPrefix = "MIMIRMIND_";
    for (char** e = environ; e != nullptr && *e != nullptr; ++e) {
        const std::string_view kv(*e);
        if (!kv.starts_with(kPrefix)) continue;
        const auto eq = kv.find('=');
        if (eq == std::string_view::npos) continue;
        std::string name(kv.substr(0, eq));
        if (looksSecret(name)) continue;
        out.emplace_back(std::move(name), std::string(kv.substr(eq + 1)));
    }
    std::sort(out.begin(), out.end());
    return out;
}

json ModelSettingsJson::build(const Inputs& in) {
    const model::LlmConfig& c = in.config;

    json context{
        {"engine_max_tokens", orNull(in.maxContextTokens)},
        {"trained_tokens",    orNull(c.contextLength)},
        {"rope_scaling",      c.ropeScalingType.empty() ? json(nullptr) : json(c.ropeScalingType)},
        {"rope_scaling_factor", c.ropeScalingFactor},
        {"sliding_window",    orNull(c.slidingWindow)},
    };

    json serving = nullptr;
    if (in.serving) {
        const Serving& s = *in.serving;
        serving = json{
            {"substrate",          s.slab ? "slab" : "paged"},
            {"max_batch",          s.maxBatch},
            {"slot_context_tokens", orNull(s.maxContext)},
            {"prefill_chunk",      orNull(s.prefillChunk)},
            {"prefill_max_rows",   orNull(s.prefillMaxRows)},
            {"kv_dtype",           s.kvDtype},
            {"kv_bytes_per_token", orNull(s.kvBytesPerToken)},
            {"shared_kv_pool",     s.sharedKvPool},
            {"cross_slot_prefix",  s.crossSlot},
        };
        if (!s.slab) {
            serving["kv_block_size"]    = s.kvBlockSize;
            serving["kv_usable_blocks"] = s.kvUsableBlocks;
            serving["kv_free_blocks"]   = s.kvFreeBlocks;
        }
    }

    json sampling{
        {"temperature",         c.samplingTempDefault},
        {"top_p",               c.samplingTopPDefault},
        {"top_k",               c.samplingTopKDefault},
        {"repetition_penalty",  c.repetitionPenaltyDefault},
        {"frequency_penalty",   c.frequencyPenaltyDefault},
        {"penalty_window",      c.penaltyWindowDefault},
        {"anti_loop_repetition", c.antiLoopRepetition},
        {"anti_loop_frequency", c.antiLoopFrequency},
        {"anti_loop_window",    c.antiLoopWindow},
        {"answer_floor_temp_cap", c.answerFloorTempCap},
        {"thinking_temperature", c.thinkingTemp},
        {"thinking_top_p",      c.thinkingTopP},
        {"thinking_top_k",      c.thinkingTopK},
        {"honesty_floor",       c.honestyFloor},
    };

    json chat{
        {"jinja_renderer",       c.enableJinja},
        {"has_chat_template",    !c.chatTemplate.empty()},
        {"template_uses_think",  optBool(c.templateUsesThink)},
        {"tool_defs_structured_xml", optBool(c.toolDefsStructuredXml)},
        {"tool_call_parser",     c.toolCallParser.empty() ? json("auto") : json(c.toolCallParser)},
    };

    json env = json::array();
    for (const auto& [k, v] : in.env) env.push_back(json{{"name", k}, {"value", v}});

    return json{
        {"id",             in.id},
        {"architecture",   c.architecture},
        {"backend",        in.backend},
        {"serving_class",  in.servingClass},
        {"engine_kv_dtype", in.engineKvDtype},
        {"context",        std::move(context)},
        {"serving",        std::move(serving)},
        {"sampling",       std::move(sampling)},
        {"chat",           std::move(chat)},
        {"env",            std::move(env)},
    };
}

} // namespace mimirmind::server
