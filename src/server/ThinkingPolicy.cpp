// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/ThinkingPolicy.hpp"

#include "core/log/Log.hpp"
#include "model/chat/JinjaChatTemplate.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>

namespace mimirmind::server {

bool ThinkingPolicy::jinjaActive(const model::LlmConfig& cfg) {
    if (cfg.chatTemplate.empty()) {
        return false;
    }
    if (const char* e = std::getenv("MIMIRMIND_ENABLE_JINJA")) {
        return e[0] != '0';   // ops override wins
    }
    return cfg.enableJinja;   // per-model default (off)
}

bool ThinkingPolicy::flipKeepsPrefix(const model::LlmConfig& cfg) {
    if (!jinjaActive(cfg)) {
        return true;   // hardcoded encoders: flag only shapes the generation prompt
    }
    static std::mutex                               mtx;
    static std::unordered_map<std::size_t, bool>    cache;   // template hash -> stable
    const std::size_t key = std::hash<std::string>{}(cfg.chatTemplate);
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (const auto it = cache.find(key); it != cache.end()) {
            return it->second;
        }
    }
    bool stable = true;
    try {
        // Probe: one system + one user turn, no generation prompt — the part a
        // follow-up turn must reproduce byte for byte. Rendered without and with
        // a tool (some templates only open the system block when tools exist).
        const model::chat::JinjaChatTemplate jt(cfg.chatTemplate, "", "");
        const std::array<model::ChatMessage, 2> msgs{{
            {model::ChatRole::System, "You are a helpful assistant."},
            {model::ChatRole::User,   "Hello."},
        }};
        const std::array<model::ToolSpec, 1> tools{{
            {"probe", R"({"type":"function","function":{"name":"probe",)"
                      R"("description":"probe","parameters":{"type":"object",)"
                      R"("properties":{}}}})"},
        }};
        for (const std::span<const model::ToolSpec> t :
             {std::span<const model::ToolSpec>{}, std::span<const model::ToolSpec>{tools}}) {
            const std::string on  = jt.render(msgs, t, /*addGenerationPrompt=*/false, true);
            const std::string off = jt.render(msgs, t, /*addGenerationPrompt=*/false, false);
            stable = stable && on == off;
        }
    } catch (const std::exception& ex) {
        MM_LOG_WARN("server", "thinking policy: template probe failed ({}) — "
                    "keeping the per-turn thinking default", ex.what());
        stable = true;
    }
    MM_LOG_INFO("server", "thinking policy: enable_thinking {} the conversation prefix "
                "for this chat template -> {}", stable ? "does not change" : "changes",
                stable ? "first tool turn thinks, tool loop does not"
                       : "default constant off (prefix stays reusable)");
    std::lock_guard<std::mutex> lk(mtx);
    cache.emplace(key, stable);
    return stable;
}

bool ThinkingPolicy::resolve(const ChatRequest& cr, const model::LlmConfig& cfg) {
    if (cr.enableThinking.has_value()) {
        return *cr.enableThinking;
    }
    const bool toolsOffered = !cr.tools.empty() && cr.toolChoice != "none";
    if (!toolsOffered) {
        return false;
    }
    if (!flipKeepsPrefix(cfg)) {
        return false;   // 5.34.15.4: constant, so turn 2 reuses turn 1's prefix
    }
    const bool inToolLoop = std::any_of(
        cr.messages.begin(), cr.messages.end(),
        [](const model::ChatMessage& m) { return m.role == model::ChatRole::Tool; });
    return !inToolLoop;   // reason on the first tool decision, not mid-loop
}

} // namespace mimirmind::server
