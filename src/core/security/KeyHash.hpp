// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include <string>
#include <string_view>

namespace mimirmind::core::security {

/**
 * Hashing + derived display fields for API key secrets.
 *
 * Keys are high-entropy random tokens (32 CSPRNG bytes), so a plain
 * SHA-256 is sufficient — no password KDF needed. The stable key id is
 * derived from the hash, which keeps config keys (never persisted) on the
 * same id across restarts.
 */
class KeyHash {
public:
    /// Lowercase hex SHA-256 of `secret` (64 chars). Empty on OpenSSL failure.
    [[nodiscard]] static std::string sha256Hex(std::string_view secret);

    /// Stable public id: `k` + first 12 hex chars of the hash.
    [[nodiscard]] static std::string idFromHash(std::string_view hashHex);

    /// Display-only prefix that never reveals enough to guess the key:
    /// `sk-mimir-` + 4 chars + `…`, or the first 4 chars + `…` for
    /// operator-chosen secrets.
    [[nodiscard]] static std::string displayPrefix(std::string_view secret);
};

} // namespace mimirmind::core::security
