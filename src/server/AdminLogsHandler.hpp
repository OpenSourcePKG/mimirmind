// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "core/log/LogRing.hpp"
#include "server/AdminKeyHandler.hpp"
#include "server/HuginClient.hpp"

#include <nlohmann/json.hpp>

#include <expected>
#include <functional>
#include <memory>
#include <string>

namespace mimirmind::server {

/**
 * Live log view (roadmap 8.34.13). Admin-only (the caller gates).
 *
 *   GET /v1/admin/logs?source=engine|hugin&after=<seq>&limit=<1..2000>
 *     → 200 {source, enabled, lines:[{seq, t, stream, text}], next, oldest, truncated}
 *
 * `after` = 0 returns the tail; then pass `next` back to get only new
 * lines. Engine lines come from the in-memory stdout/stderr capture; Hugin
 * lines from the daemon's `logs` tool (409 while a trace runs, the daemon
 * serves one call at a time).
 */
class AdminLogsHandler {
public:
    using Call = std::function<std::expected<nlohmann::json, HuginClient::Error>(
        const std::string& tool, const nlohmann::json& args)>;

    static constexpr std::size_t kMaxLimit = 2000;

    AdminLogsHandler(std::shared_ptr<core::log::LogRing> ring, bool huginConfigured, Call hugin);

    [[nodiscard]] AdminResponse get(const std::string& source, const std::string& after,
                                    const std::string& limit) const;

    /// JSON shape of one ring page (shared with Hugin's `logs` tool).
    [[nodiscard]] static nlohmann::json pageJson(const core::log::LogRing::Page& page);

private:
    std::shared_ptr<core::log::LogRing> _ring;
    bool                                _huginConfigured;
    Call                                _hugin;
};

} // namespace mimirmind::server
