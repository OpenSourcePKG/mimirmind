// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "server/AdminKeyHandler.hpp"   // AdminResponse

#include <nlohmann/json.hpp>

#include <string_view>

namespace mimirmind::server {

class SessionTracker;

/**
 * Session admin routes (roadmap 8.34.6). Admin-only, gated by ApiServer.
 *
 *   GET /v1/admin/sessions/active
 *   GET /v1/admin/sessions/history?key_id=&since=&cursor=&limit=
 *   GET /v1/admin/sessions/{session_id}
 *
 * `liveStatus` is RequestTracker::buildStatusBlock(); its `requests[]`
 * snapshots are attached to the matching running request records so the
 * UI shows prefill/decode progress. Metadata only — no content.
 */
class AdminSessionHandler {
public:
    explicit AdminSessionHandler(SessionTracker& sessions);

    [[nodiscard]] AdminResponse active(const nlohmann::json& liveStatus) const;
    [[nodiscard]] AdminResponse history(std::string_view keyId, std::string_view since,
                                        std::string_view cursor, std::string_view limit) const;
    [[nodiscard]] AdminResponse get(std::string_view sessionId,
                                    const nlohmann::json& liveStatus) const;

    /// `{request_id: snapshot}` from a RequestTracker status block.
    [[nodiscard]] static nlohmann::json liveById(const nlohmann::json& liveStatus);

private:
    SessionTracker& _sessions;
};

} // namespace mimirmind::server
