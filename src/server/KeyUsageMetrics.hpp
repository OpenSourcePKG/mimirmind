// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include <nlohmann/json.hpp>

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace mimirmind::server {

/**
 * Per-API-key usage accounting (roadmap 8.34.4).
 *
 * TenantMetrics aggregates per tenant — several keys may share one tenant,
 * so it cannot answer "how many tokens did *this key* use". This class keeps
 * one row per key id: lifetime totals plus hourly buckets for the last
 * `kRetentionHours` (30 days), which feed the admin UI's usage charts.
 * Metadata only — no request content.
 *
 * ---- Feeding ------------------------------------------------------------
 * `touch()` runs in the auth hook for every authenticated request (any
 * route) and stamps `last_used_at`. The chat outcome calls are forwarded by
 * TenantMetrics, so every existing record site counts per key too.
 *
 * ---- Persistence ----------------------------------------------------------
 * JSON file, loaded on construction, flushed by a background thread every
 * few seconds when dirty and once on shutdown. The snapshot is taken under
 * the lock, the file is written outside it (tmp + rename), so the request
 * path never waits on disk I/O. Empty path → in-memory only.
 */
class KeyUsageMetrics {
public:
    using Clock = std::function<std::int64_t()>;   // unix seconds

    static constexpr std::int64_t kRetentionHours = 30 * 24;

    struct Totals {
        std::uint64_t requests{0};          ///< successful chat requests
        std::uint64_t prompt_tokens{0};
        std::uint64_t completion_tokens{0};
        std::uint64_t errors{0};
        std::uint64_t rejected{0};          ///< 429 quota + 503 overload
        double        energy_joules{0.0};
        std::int64_t  last_used_at{0};      ///< any authenticated request
    };

    struct Bucket {
        std::int64_t  hour{0};              ///< unix seconds / 3600
        std::uint64_t requests{0};
        std::uint64_t prompt_tokens{0};
        std::uint64_t completion_tokens{0};
        std::uint64_t errors{0};
    };

    explicit KeyUsageMetrics(std::string persistPath = {}, Clock clock = {});
    ~KeyUsageMetrics();

    KeyUsageMetrics(const KeyUsageMetrics&)            = delete;
    KeyUsageMetrics& operator=(const KeyUsageMetrics&) = delete;

    // ---- Recording (request path; empty keyId = auth off → ignored) -------

    void touch(const std::string& keyId);
    void recordSuccess(const std::string& keyId, std::uint64_t promptTokens,
                       std::uint64_t completionTokens, double energyJoules);
    void recordRejected(const std::string& keyId);
    void recordError(const std::string& keyId);

    // ---- Reading (admin routes) ----------------------------------------------

    [[nodiscard]] std::optional<Totals> totals(const std::string& keyId) const;

    /// Dense hourly series for the last `hours` hours (oldest first,
    /// missing hours zero-filled), clamped to [1, kRetentionHours].
    [[nodiscard]] std::vector<Bucket> series(const std::string& keyId, std::int64_t hours) const;

    /// Synchronous write (no-op without a path).
    void flush() const;

private:
    struct KeyRow {
        Totals              totals{};
        std::vector<Bucket> buckets{};   ///< sparse, ascending by hour
    };

    [[nodiscard]] std::int64_t now() const;
    /// Row + current-hour bucket, pruning expired buckets. Caller holds _mtx.
    Bucket& bucketLocked(KeyRow& row, std::int64_t hour);

    void load();
    [[nodiscard]] nlohmann::json snapshotLocked() const;
    void writeFile(const nlohmann::json& j) const;
    void flushLoop();

    std::string                             _persistPath;
    Clock                                   _clock;
    mutable std::mutex                      _mtx;
    mutable std::mutex                      _writeMtx;   ///< serializes file writes
    std::unordered_map<std::string, KeyRow> _rows;
    mutable bool                            _dirty{false};
    bool                                    _running{false};
    std::condition_variable                 _cv;
    std::thread                             _flusher;
};

} // namespace mimirmind::server
