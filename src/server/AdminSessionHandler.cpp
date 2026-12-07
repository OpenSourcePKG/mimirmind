// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/AdminSessionHandler.hpp"

#include "server/IsoTime.hpp"
#include "server/SessionTracker.hpp"

#include <charconv>
#include <optional>
#include <string>

namespace mimirmind::server {

namespace {

using json = nlohmann::json;

AdminResponse badRequest(std::string_view message, std::string_view param) {
    return {400, json{{"error", {
        {"message", std::string{message}},
        {"type",    "invalid_request_error"},
        {"param",   std::string{param}},
        {"code",    nullptr},
    }}}};
}

/// Non-negative integer, or nullopt.
std::optional<std::size_t> parseCount(std::string_view s) {
    std::size_t v = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || ptr != s.data() + s.size()) return std::nullopt;
    return v;
}

} // namespace

AdminSessionHandler::AdminSessionHandler(SessionTracker& sessions) : _sessions{sessions} {}

json AdminSessionHandler::liveById(const json& liveStatus) {
    json out = json::object();
    if (!liveStatus.is_object() || !liveStatus.contains("requests") ||
        !liveStatus["requests"].is_array()) {
        return out;
    }
    for (const json& r : liveStatus["requests"]) {
        if (r.contains("request_id") && r["request_id"].is_string()) {
            out[r["request_id"].get<std::string>()] = r;
        }
    }
    return out;
}

AdminResponse AdminSessionHandler::active(const json& liveStatus) const {
    return {200, _sessions.activeJson(liveById(liveStatus))};
}

AdminResponse AdminSessionHandler::history(std::string_view keyId, std::string_view since,
                                           std::string_view cursor,
                                           std::string_view limit) const {
    SessionTracker::HistoryQuery q;
    q.keyId = std::string{keyId};
    if (!since.empty()) {
        const auto t = IsoTime::parse(std::string{since});
        if (!t) return badRequest("since must be an ISO-8601 time", "since");
        q.since = *t;
    }
    if (!cursor.empty()) {
        const auto c = parseCount(cursor);
        if (!c) return badRequest("cursor must be a non-negative integer", "cursor");
        q.offset = *c;
    }
    if (!limit.empty()) {
        const auto l = parseCount(limit);
        if (!l || *l == 0 || *l > 500) return badRequest("limit must be 1..500", "limit");
        q.limit = *l;
    }
    return {200, _sessions.historyJson(q)};
}

AdminResponse AdminSessionHandler::get(std::string_view sessionId, const json& liveStatus) const {
    auto s = _sessions.sessionJson(std::string{sessionId}, liveById(liveStatus));
    if (!s) {
        return {404, json{{"error", {
            {"message", "session not found"},
            {"type",    "not_found_error"},
            {"param",   nullptr},
            {"code",    nullptr},
        }}}};
    }
    return {200, std::move(*s)};
}

} // namespace mimirmind::server
