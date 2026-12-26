// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "model/LlmConfig.hpp"
#include "server/ChatRequestParser.hpp"

namespace mimirmind::server {

/// Server-side `enable_thinking` decision for a chat request (server decides,
/// no user toggle; an explicit request value always wins).
///
/// When the client leaves it unset, the default is thinking-ON for the
/// FIRST-TURN tool decision (tools offered, tool_choice != "none", no tool
/// result yet) and OFF otherwise. Why (2026-10-01, measured vs vLLM@nvfp4, same
/// quant + same jinja template): with thinking forced OFF qwen3.6 under-fires
/// tools (3/8 vs vLLM 7/8, ours 8/8 with thinking on). Tool-loop continuations
/// stay fast (thinking off + greedy clamp); plain chat stays thinking-off.
///
/// 5.34.15.4 — that flip between turn 1 and the tool loop is only safe when the
/// model's template uses the flag in the generation prompt alone (qwen3.6). A
/// template that renders it into the conversation prefix (Kolibri-1 writes
/// "Reasoning effort ..." into the system block) would change the prompt right
/// after the system message between turn 1 and 2, so every agent session (e.g.
/// Claude Code via Bifröst) re-prefilled ~11k tokens on turn 2. For such
/// templates the default is a constant OFF instead (user decision 2026-12-26).
class ThinkingPolicy {
public:
    /// Effective enable_thinking for `cr` on the model described by `cfg`.
    [[nodiscard]] static bool resolve(const ChatRequest& cr, const model::LlmConfig& cfg);

    /// True when the model's prompt rendering uses enable_thinking only in the
    /// generation prompt (so toggling it per request keeps the conversation
    /// prefix stable). Probed once per chat template via a Jinja render with
    /// both values; the hardcoded encoders (Jinja off) count as stable.
    [[nodiscard]] static bool flipKeepsPrefix(const model::LlmConfig& cfg);

    /// The same Jinja gate the prompt builder uses: per-model
    /// LlmConfig.enableJinja, ops override MIMIRMIND_ENABLE_JINJA, and a
    /// shipped chat_template.
    [[nodiscard]] static bool jinjaActive(const model::LlmConfig& cfg);
};

} // namespace mimirmind::server
