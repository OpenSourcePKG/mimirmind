// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <string_view>

namespace mimirmind::server {

/// Small helpers shared by every endpoint handler in `src/server/`.

/// Random `chatcmpl-<24 alnum>` id for chat/completions responses.
[[nodiscard]] std::string makeRequestId();

/// 8.25.8 — random `call_<24 alnum>` id for an emitted tool call (OpenAI
/// shape; vLLM uses `chatcmpl-tool-<uuid>`). Must be unique across responses:
/// agent clients such as Claude Code key tool_use blocks by id, and a repeated
/// per-response `call_0` makes them drop the later turns as interrupted.
[[nodiscard]] std::string makeToolCallId();

/// Seconds since Unix epoch as int64 — the OpenAI shape for
/// `created` in chat.completion and chat.completion.chunk.
[[nodiscard]] std::int64_t unixNow();

/// `res.status = status; res.set_content(body.dump(), "application/json");`
void sendJson(httplib::Response& res, int status, const nlohmann::json& body);

/// Emit an OpenAI-shaped `{error: {message, type, param, code}}` envelope.
/// `param` names the offending request field for a malformed-input 400 (the
/// OpenAI `param`); pass empty to emit `param: null` (server/other errors).
void sendError(httplib::Response& res, int status,
                std::string_view type, std::string_view message,
                std::string_view param = {});

} // namespace mimirmind::server