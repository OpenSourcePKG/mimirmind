// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include <cstdint>
#include <string>

namespace mimirmind::core::security {

/// Lifecycle of an API key. `Deleted` is a tombstone: the entry stays in the
/// persisted store (hash kept) so a key that still sits in a legacy keyfile
/// cannot be re-imported on the next boot. Deleted keys are never listed.
enum class ApiKeyStatus {
    Active,
    Revoked,
    Deleted,
};

/// Where a key came from. `Config` keys (`server.auth.keys[]`) are pinned:
/// held in memory only, never persisted and never mutable through the admin
/// API — so an API misclick cannot lock the operator out.
enum class ApiKeySource {
    Config,
    Store,
};

/**
 * One bearer API key. The plaintext secret is never kept: `keyHash` is the
 * lowercase hex SHA-256 of `Authorization: Bearer <secret>`, and the
 * secret is only ever returned once, at creation.
 *
 * `tenantId` feeds per-tenant serving admission + metrics. `isAdmin` gates
 * the operator-only routes (`/v1/admin/...`, `/v1/system/memory`, `/metrics`).
 * Timestamps are unix seconds; 0 means "not set".
 */
struct ApiKey {
    std::string   id{};
    std::string   name{};
    std::string   keyHash{};
    std::string   displayPrefix{};
    std::string   tenantId{};
    bool          isAdmin{false};
    ApiKeyStatus  status{ApiKeyStatus::Active};
    ApiKeySource  source{ApiKeySource::Store};
    std::int64_t  createdAt{0};
    std::int64_t  revokedAt{0};
    std::int64_t  expiresAt{0};

    [[nodiscard]] bool pinned() const { return source == ApiKeySource::Config; }

    /// Usable for authentication at `now` (unix seconds).
    [[nodiscard]] bool usableAt(std::int64_t now) const {
        return status == ApiKeyStatus::Active && (expiresAt == 0 || now < expiresAt);
    }
};

[[nodiscard]] inline const char* toString(ApiKeyStatus status) {
    switch (status) {
        case ApiKeyStatus::Active:  return "active";
        case ApiKeyStatus::Revoked: return "revoked";
        case ApiKeyStatus::Deleted: return "deleted";
    }
    return "revoked";
}

/// Parses "active" / "revoked" / "deleted". Unknown values map to Revoked
/// (fail closed: an unreadable status never grants access).
[[nodiscard]] inline ApiKeyStatus apiKeyStatusFromString(const std::string& value) {
    if (value == "active")  return ApiKeyStatus::Active;
    if (value == "deleted") return ApiKeyStatus::Deleted;
    return ApiKeyStatus::Revoked;
}

} // namespace mimirmind::core::security
