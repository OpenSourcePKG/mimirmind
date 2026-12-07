// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace mimirmind::server {

/**
 * Sessions = API keys in active use (roadmap 8.34.6, decision 8.34.1).
 *
 * A session opens with a key's first authenticated request and stays open
 * while the key has chat requests running or was used within the idle
 * timeout (default 5 min). Then it closes and moves to the history.
 *
 * Privacy: metadata only. A session and its per-request records carry ids,
 * model names, token counts, timings and outcome — never prompt or
 * completion content (decision 8.34.1, no opt-in).
 *
 * History: closed sessions are appended to a JSONL file (0600) and the most
 * recent `historyInMemory` are kept in memory for the admin routes. On boot
 * the file is trimmed to `retentionDays`. Open sessions are closed into the
 * history on shutdown.
 *
 * Idle sessions are closed lazily on every call (no background thread).
 * Thread-safe (one internal mutex; the history file write happens under it,
 * but only on session close, which is rare).
 */
class SessionTracker {
public:
    using Clock = std::function<std::int64_t()>;   // unix seconds

    struct Options {
        std::string  historyPath{};          ///< empty → memory only
        std::int64_t idleTimeoutSeconds{300};
        std::size_t  historyInMemory{2000};
        std::int64_t retentionDays{30};
        std::size_t  maxRequestsPerSession{200};
    };

    enum class Outcome { Failed, Ok, Aborted, Cancelled };

    /// Records one chat request for its whole lifetime. The outcome defaults
    /// to Failed and is set by the handler at the matching exit; the
    /// destructor books it on the session (and the per-model counters; with
    /// an empty key id only the per-model counters).
    class RequestScope {
    public:
        RequestScope(SessionTracker* tracker, std::string keyId, std::string requestId,
                     std::string model = {});
        ~RequestScope();

        RequestScope(const RequestScope&)            = delete;
        RequestScope& operator=(const RequestScope&) = delete;

        void succeeded(std::uint64_t promptTokens, std::uint64_t completionTokens,
                       double ttftMs, std::string finishReason);
        void aborted() { _outcome = Outcome::Aborted; }
        void cancelled() { _outcome = Outcome::Cancelled; }

    private:
        SessionTracker*                       _tracker;
        std::string                           _keyId;
        std::string                           _requestId;
        std::string                           _model;
        std::chrono::steady_clock::time_point _start{std::chrono::steady_clock::now()};
        Outcome                               _outcome{Outcome::Failed};
        std::uint64_t                         _promptTokens{0};
        std::uint64_t                         _completionTokens{0};
        double                                _ttftMs{0.0};
        std::string                           _finishReason{};
    };

    struct HistoryQuery {
        std::string  keyId{};
        std::int64_t since{0};      ///< ended_at >= since (unix seconds)
        std::size_t  offset{0};
        std::size_t  limit{50};
    };

    SessionTracker();   ///< defaults, memory only
    explicit SessionTracker(Options options, Clock clock = {});
    ~SessionTracker();

    SessionTracker(const SessionTracker&)            = delete;
    SessionTracker& operator=(const SessionTracker&) = delete;

    /// Any authenticated request (auth hook): opens or extends the key's session.
    void activity(const std::string& keyId, const std::string& keyName,
                  const std::string& tenantId);

    /// A chat request starts. Returns its scope (keep it alive until the
    /// request ends — stream: inside the SSE provider).
    [[nodiscard]] std::unique_ptr<RequestScope>
    beginRequest(const std::string& keyId, const std::string& requestId,
                 const std::string& model, bool stream);

    /// Open sessions, newest activity first. `liveById` maps request id →
    /// RequestTracker snapshot (progress of running requests).
    [[nodiscard]] nlohmann::json activeJson(const nlohmann::json& liveById);

    /// Closed sessions, newest first, without per-request records.
    /// `next_cursor` is the offset of the next page or null.
    [[nodiscard]] nlohmann::json historyJson(const HistoryQuery& query);

    /// One session (open or in memory history) incl. its request records.
    [[nodiscard]] std::optional<nlohmann::json> sessionJson(const std::string& sessionId,
                                                            const nlohmann::json& liveById);

    /// Close idle sessions now (also done lazily by every other call).
    void sweep();

    /// Chat requests per model (8.34.10): running now + started since boot.
    /// Counts every request, also with auth off (empty key id).
    struct ModelActivity {
        std::size_t   running{0};
        std::uint64_t requestsSinceBoot{0};
    };
    [[nodiscard]] std::unordered_map<std::string, ModelActivity> modelActivity() const;

private:
    struct RequestRecord {
        std::string   requestId;
        std::string   model;
        bool          stream{false};
        std::int64_t  startedAt{0};
        bool          running{true};
        Outcome       outcome{Outcome::Failed};
        double        durationMs{0.0};
        double        ttftMs{0.0};
        std::uint64_t promptTokens{0};
        std::uint64_t completionTokens{0};
        std::string   finishReason{};
    };

    struct Session {
        std::string                sessionId;
        std::string                keyId;
        std::string                keyName;
        std::string                tenantId;
        std::int64_t               startedAt{0};
        std::int64_t               lastActivityAt{0};
        std::int64_t               endedAt{0};
        std::uint64_t              apiCalls{0};
        std::uint64_t              requests{0};
        std::uint64_t              promptTokens{0};
        std::uint64_t              completionTokens{0};
        std::uint64_t              errors{0};
        std::vector<std::string>   models{};
        std::vector<RequestRecord> records{};
        std::size_t                running{0};
    };

    friend class RequestScope;
    void finishRequest(const std::string& keyId, const std::string& requestId,
                       const std::string& model, Outcome outcome,
                       double durationMs, double ttftMs, std::uint64_t promptTokens,
                       std::uint64_t completionTokens, const std::string& finishReason);

    [[nodiscard]] std::int64_t now() const;
    Session& openLocked(const std::string& keyId, std::int64_t t);
    void sweepLocked(std::int64_t t);
    void closeLocked(Session&& s);
    void appendHistoryFile(const nlohmann::json& line) const;
    void loadHistory();

    [[nodiscard]] static nlohmann::json summaryJson(const Session& s);
    [[nodiscard]] static nlohmann::json recordsJson(const Session& s, const nlohmann::json& liveById);
    [[nodiscard]] static nlohmann::json toHistoryLine(const Session& s);
    [[nodiscard]] static std::optional<Session> fromHistoryLine(const nlohmann::json& j);

    Options                                  _options;
    Clock                                    _clock;
    mutable std::mutex                       _mtx;
    std::unordered_map<std::string, Session> _open;      ///< by key id
    std::deque<Session>                      _history;   ///< newest at front
    std::unordered_map<std::string, ModelActivity> _models;   ///< by model id
    std::uint32_t                            _seq{0};
};

} // namespace mimirmind::server
