// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "server/AdminKeyHandler.hpp"
#include "server/HuginClient.hpp"

#include <nlohmann/json.hpp>

#include <expected>
#include <functional>
#include <string>

namespace mimirmind::server {

/**
 * Admin Net view routes (roadmap 8.34.11). The engine runs no trace itself:
 * it forwards to the Hugin daemon (7.2.7), which attaches to the serving
 * weights on demand and answers with its `trace` tool (the shape jsNGraph's
 * NetHugin reads). Admin-only; the caller gates on `requireAdmin`.
 *
 *   GET  /v1/admin/hugin  → 200 {configured, reachable, busy, daemon?, error?}
 *   POST /v1/admin/trace  {text, position?, top_k?, attention?}
 *                         → 200 Hugin trace JSON
 *                           400 bad body · 409 busy · 422 tool error
 *                           502/503/504 daemon problems
 */
class AdminTraceHandler {
public:
    using Call = std::function<std::expected<nlohmann::json, HuginClient::Error>(
        const std::string& tool, const nlohmann::json& args)>;

    static constexpr std::size_t kMaxTextChars = 4000;
    /// Longest token-id input (prompt + stepped answer).
    static constexpr std::size_t kMaxTokens = 8192;

    /// `configured` false → every call answers "not configured".
    AdminTraceHandler(bool configured, std::string socketPath, Call call);

    [[nodiscard]] AdminResponse status();
    [[nodiscard]] AdminResponse trace(const std::string& body);

private:
    [[nodiscard]] static AdminResponse fromError(const HuginClient::Error& e);

    bool        _configured;
    std::string _socketPath;
    Call        _call;
};

} // namespace mimirmind::server
