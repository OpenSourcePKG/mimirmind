// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/AdminLogsHandler.hpp"

#include <charconv>
#include <optional>
#include <utility>

namespace mimirmind::server {

using json = nlohmann::json;

namespace {

std::optional<std::uint64_t> parseU64(const std::string& s, std::uint64_t fallback) {
    if (s.empty()) return fallback;
    std::uint64_t v = 0;
    const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || p != s.data() + s.size()) return std::nullopt;
    return v;
}

} // namespace

AdminLogsHandler::AdminLogsHandler(std::shared_ptr<core::log::LogRing> ring, bool huginConfigured, Call hugin)
    : _ring(std::move(ring)), _huginConfigured(huginConfigured), _hugin(std::move(hugin)) {}

json AdminLogsHandler::pageJson(const core::log::LogRing::Page& page) {
    json lines = json::array();
    for (const auto& l : page.lines) {
        lines.push_back({{"seq", l.seq}, {"t", l.timeMs}, {"stream", l.stream == 'o' ? "stdout" : "stderr"},
                         {"text", l.text}});
    }
    return {{"lines", std::move(lines)}, {"next", page.next}, {"oldest", page.oldest},
            {"truncated", page.truncated}};
}

AdminResponse AdminLogsHandler::get(const std::string& source, const std::string& afterStr,
                                    const std::string& limitStr) const {
    const auto after = parseU64(afterStr, 0);
    const auto limit = parseU64(limitStr, 500);
    if (!after) {
        return AdminKeyHandler::error(400, "invalid_request_error", "after must be a sequence number", "after");
    }
    if (!limit || *limit < 1 || *limit > kMaxLimit) {
        return AdminKeyHandler::error(400, "invalid_request_error", "limit must be 1..2000", "limit");
    }
    if (source.empty() || source == "engine") {
        if (_ring == nullptr) {
            return {200, json{{"source", "engine"}, {"enabled", false}, {"lines", json::array()},
                              {"next", 0}, {"oldest", 0}, {"truncated", false}}};
        }
        json out      = pageJson(_ring->since(*after, static_cast<std::size_t>(*limit)));
        out["source"]  = "engine";
        out["enabled"] = true;
        return {200, std::move(out)};
    }
    if (source == "hugin") {
        if (!_huginConfigured) {
            return AdminKeyHandler::error(503, "hugin_not_configured", "Hugin is not configured (server.admin.hugin.socket)");
        }
        auto r = _hugin("logs", {{"after", *after}, {"limit", *limit}});
        if (!r) {
            return AdminKeyHandler::error(HuginClient::httpStatus(r.error().kind),
                                          r.error().kind == HuginClient::ErrorKind::Busy ? "hugin_busy" : "hugin_error",
                                          r.error().message);
        }
        json out      = std::move(*r);
        out["source"]  = "hugin";
        out["enabled"] = true;
        return {200, std::move(out)};
    }
    return AdminKeyHandler::error(400, "invalid_request_error", "source must be engine or hugin", "source");
}

} // namespace mimirmind::server
