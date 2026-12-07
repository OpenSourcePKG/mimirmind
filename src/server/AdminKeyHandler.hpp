// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "core/security/ApiKey.hpp"

#include <nlohmann/json.hpp>

#include <memory>
#include <string>
#include <string_view>

namespace mimirmind::core::security {
class ApiKeyStore;
}

namespace mimirmind::server {

class AdminAuditLog;
class InflightKeyRegistry;
class KeyUsageMetrics;

/// Status + JSON body of one admin API answer (transport-agnostic, so the
/// handler is unit-testable without an HTTP server).
struct AdminResponse {
    int            status{200};
    nlohmann::json body{};
};

/**
 * API key management routes (roadmap 8.34.3). All admin-only — the caller
 * (ApiServer) gates on `requireAdmin` before dispatching here.
 *
 *   GET    /v1/admin/keys          → 200 {keys:[…]}
 *   POST   /v1/admin/keys          → 201 {key, secret}   (secret shown once)
 *   PATCH  /v1/admin/keys/{id}     → 200 {key, aborted_requests}
 *   DELETE /v1/admin/keys/{id}     → 200 {id, deleted:true}
 *   GET    /v1/admin/keys/{id}/usage?hours=N → 200 {key_id, total, buckets}
 *
 * JSON is snake_case like the rest of the engine API; timestamps are
 * ISO-8601 UTC strings or null. Secrets and hashes are never returned.
 * Revoking with `abort_in_flight: true` also stops the key's running
 * chat requests (decision 8.34.1: the admin decides per action).
 * Every mutation is written to the audit log with the acting key id.
 */
class AdminKeyHandler {
public:
    AdminKeyHandler(std::shared_ptr<core::security::ApiKeyStore> store,
                    InflightKeyRegistry&                         inflight,
                    AdminAuditLog&                               audit,
                    const KeyUsageMetrics&                       usage);

    [[nodiscard]] AdminResponse list() const;
    [[nodiscard]] AdminResponse create(std::string_view body, std::string_view actor);
    [[nodiscard]] AdminResponse update(std::string_view id, std::string_view body,
                                       std::string_view actor);
    [[nodiscard]] AdminResponse remove(std::string_view id, std::string_view actor);
    /// Per-key token usage: totals + dense hourly series (8.34.4).
    /// `hours` empty → 168 (7 days); clamped to the 30-day retention.
    [[nodiscard]] AdminResponse usage(std::string_view id, std::string_view hours) const;

    /// Public JSON shape of one key (no secret, no hash).
    [[nodiscard]] nlohmann::json keyJson(const core::security::ApiKey& key) const;

    /// OpenAI-style error body; shared by the other admin handlers.
    [[nodiscard]] static AdminResponse error(int status, std::string_view type,
                                             std::string_view message,
                                             std::string_view param = {});

private:

    std::shared_ptr<core::security::ApiKeyStore> _store;
    InflightKeyRegistry&                         _inflight;
    AdminAuditLog&                               _audit;
    const KeyUsageMetrics&                       _usage;
};

} // namespace mimirmind::server
