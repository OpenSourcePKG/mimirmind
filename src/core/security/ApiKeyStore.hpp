// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "core/security/ApiKey.hpp"

#include <cstdint>
#include <expected>
#include <functional>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <vector>

namespace mimirmind::core::security {

/// A key as written by an operator: config `keys[]` entry or keyfile line
/// (`name:secret[:tenantId[:role]]`). Holds the plaintext only until it is
/// hashed into the store.
struct KeySecretEntry {
    std::string name{};
    std::string secret{};
    std::string tenantId{};
    bool        isAdmin{false};
};

enum class KeyStoreError {
    NotFound,         ///< no (non-deleted) key with that id
    Pinned,           ///< config key — read-only through the API
    LastAdmin,        ///< change would leave no usable admin key
    NotRevoked,       ///< delete requires a revoked key
    InvalidArgument,  ///< bad name / tenant / status / expiry
    PersistFailed,    ///< store file could not be written; change rolled back
    ReadOnly,         ///< store file was unreadable at boot; writes refused
    Crypto,           ///< CSPRNG or hash failure
};

[[nodiscard]] const char* toString(KeyStoreError error);

/// Result of `create()`: the stored record plus the plaintext secret, which
/// exists only in this value and is never retrievable again.
struct CreatedKey {
    ApiKey      key{};
    std::string secret{};
};

/// Partial update for `update()`. Only set fields change. `status` accepts
/// Active / Revoked (Deleted goes through `remove()`). `expiresAt` 0 clears.
struct KeyUpdate {
    std::optional<std::string>  name{};
    std::optional<ApiKeyStatus> status{};
    std::optional<std::int64_t> expiresAt{};
};

/**
 * Thread-safe, runtime-mutable set of API keys (roadmap 8.34.2).
 *
 * ---- Sources -------------------------------------------------------------
 *  - Pinned config keys (`addPinned`): memory only, immutable via the API.
 *  - The JSON store (`storePath`): keys created through the admin API plus
 *    keys migrated from the legacy keyfile. Only SHA-256 hashes are stored.
 *
 * ---- Concurrency ---------------------------------------------------------
 * The request path (`match`) takes a shared lock. Writers are serialized by
 * a separate mutex, build the new key vector and persist it *outside* the
 * shared lock, then swap it in under a short exclusive lock — so a slow
 * disk write never stalls authentication. A failed write leaves the
 * in-memory set unchanged (no divergence between disk and memory).
 *
 * ---- Persistence ---------------------------------------------------------
 * Atomic: write `<path>.tmp` (mode 0600), fsync, rename. If the store file
 * exists but cannot be parsed at boot, the store turns read-only: it keeps
 * serving the pinned keys but refuses every write, so a damaged file is
 * never overwritten (fail closed, operator fixes it by hand).
 */
class ApiKeyStore {
public:
    using Clock = std::function<std::int64_t()>;

    /// `storePath` empty → memory only (writes succeed, nothing persisted).
    /// `clock` returns unix seconds; defaults to the system clock.
    explicit ApiKeyStore(std::string storePath = {}, Clock clock = {});

    ApiKeyStore(const ApiKeyStore&)            = delete;
    ApiKeyStore& operator=(const ApiKeyStore&) = delete;

    // ---- Boot ---------------------------------------------------------------

    /// Load the JSON store. A missing file is fine (empty store, true). An
    /// unreadable / malformed file returns false and makes the store
    /// read-only.
    bool loadStore();

    /// Add a pinned config key. Duplicates (same hash) are ignored.
    void addPinned(const KeySecretEntry& entry);

    /// Import legacy keyfile entries into the store (hashed). Entries whose
    /// hash is already known — including revoked / deleted tombstones — are
    /// skipped, so a key deleted via the API is never resurrected. Returns
    /// the number of newly imported keys (persisted in one write).
    std::size_t importLegacy(const std::vector<KeySecretEntry>& entries);

    // ---- Request path -------------------------------------------------------

    /// Constant-time lookup of a presented bearer token. Returns a copy of
    /// the matching key when it is usable now (active, not expired).
    [[nodiscard]] std::optional<ApiKey> match(std::string_view token) const;

    // ---- Admin API ----------------------------------------------------------

    /// All non-deleted keys, pinned first, then by creation time.
    [[nodiscard]] std::vector<ApiKey> list() const;

    [[nodiscard]] std::optional<ApiKey> find(std::string_view id) const;

    /// Create a new random key. `tenantId` empty → `name`.
    [[nodiscard]] std::expected<CreatedKey, KeyStoreError>
    create(const std::string& name, const std::string& tenantId, bool isAdmin,
           std::int64_t expiresAt = 0);

    [[nodiscard]] std::expected<ApiKey, KeyStoreError>
    update(std::string_view id, const KeyUpdate& change);

    /// Delete a revoked key (kept as a tombstone in the store file).
    [[nodiscard]] std::expected<void, KeyStoreError> remove(std::string_view id);

    /// Number of keys usable for authentication right now.
    [[nodiscard]] std::size_t usableCount() const;
    [[nodiscard]] bool        readOnly() const { return _readOnly; }
    [[nodiscard]] const std::string& storePath() const { return _storePath; }

    // ---- Helpers ------------------------------------------------------------

    /// Fresh CSPRNG secret shaped like an OpenAI key:
    /// `sk-mimir-<43 base64url chars>` (32 random bytes). Empty on failure.
    [[nodiscard]] static std::string generateKey();

    /// Parse `secret` or `name:secret[:tenantId[:role]]`. A bare secret gets
    /// `defaultName` and tenant "default". `role` == "admin" sets isAdmin.
    /// Returns nullopt for an empty secret.
    [[nodiscard]] static std::optional<KeySecretEntry>
    parseEntry(std::string_view raw, std::string_view defaultName);

    /// Parse a legacy keyfile (one entry per non-empty, non-`#` line).
    /// Missing or unreadable file yields an empty vector.
    [[nodiscard]] static std::vector<KeySecretEntry> loadKeyFile(const std::string& path);

    /// Names / tenant ids: 1..64 chars, no control characters, no ':'.
    [[nodiscard]] static bool validLabel(std::string_view label);

private:
    [[nodiscard]] std::int64_t now() const;
    [[nodiscard]] ApiKey makeKey(const KeySecretEntry& entry, ApiKeySource source) const;
    [[nodiscard]] std::vector<ApiKey> snapshot() const;
    [[nodiscard]] bool hasUsableAdmin(const std::vector<ApiKey>& keys) const;
    [[nodiscard]] bool persist(const std::vector<ApiKey>& keys) const;

    /// Persist `next` and swap it in. Caller holds `_writeMutex`.
    [[nodiscard]] std::expected<void, KeyStoreError> commit(std::vector<ApiKey> next);

    std::string             _storePath{};
    Clock                   _clock{};
    bool                    _readOnly{false};
    mutable std::shared_mutex _mutex{};
    std::mutex              _writeMutex{};
    std::vector<ApiKey>     _keys{};
};

} // namespace mimirmind::core::security
