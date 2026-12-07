// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/SessionTracker.hpp"

#include "core/log/Log.hpp"
#include "server/IsoTime.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mimirmind::server {

namespace {

using json = nlohmann::json;

json timeOrNull(std::int64_t t) {
    return t == 0 ? json(nullptr) : json(IsoTime::format(t));
}

const char* outcomeName(SessionTracker::Outcome o) {
    switch (o) {
        case SessionTracker::Outcome::Ok:        return "ok";
        case SessionTracker::Outcome::Aborted:   return "aborted";
        case SessionTracker::Outcome::Cancelled: return "cancelled";
        case SessionTracker::Outcome::Failed:    return "failed";
    }
    return "failed";
}

} // namespace

// ---- RequestScope ---------------------------------------------------------------

SessionTracker::RequestScope::RequestScope(SessionTracker* tracker, std::string keyId,
                                           std::string requestId, std::string model)
    : _tracker{tracker},
      _keyId{std::move(keyId)},
      _requestId{std::move(requestId)},
      _model{std::move(model)} {}

SessionTracker::RequestScope::~RequestScope() {
    if (_tracker == nullptr) return;
    const double durationMs = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - _start)
                                  .count();
    _tracker->finishRequest(_keyId, _requestId, _model, _outcome, durationMs, _ttftMs, _promptTokens,
                            _completionTokens, _finishReason);
}

void SessionTracker::RequestScope::succeeded(std::uint64_t promptTokens,
                                             std::uint64_t completionTokens, double ttftMs,
                                             std::string finishReason) {
    _outcome          = Outcome::Ok;
    _promptTokens     = promptTokens;
    _completionTokens = completionTokens;
    _ttftMs           = ttftMs;
    _finishReason     = std::move(finishReason);
}

// ---- Lifecycle --------------------------------------------------------------------

SessionTracker::SessionTracker() : SessionTracker(Options{}) {}

SessionTracker::SessionTracker(Options options, Clock clock)
    : _options{std::move(options)}, _clock{std::move(clock)} {
    if (!_options.historyPath.empty()) loadHistory();
}

SessionTracker::~SessionTracker() {
    std::lock_guard lk{_mtx};
    const std::int64_t t = now();
    for (auto& [id, s] : _open) {
        s.endedAt = std::max(s.lastActivityAt, t);
        for (auto& r : s.records) r.running = false;
        s.running = 0;
        closeLocked(std::move(s));
    }
    _open.clear();
}

std::int64_t SessionTracker::now() const {
    if (_clock) return _clock();
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

// ---- Recording --------------------------------------------------------------------

SessionTracker::Session& SessionTracker::openLocked(const std::string& keyId, std::int64_t t) {
    auto it = _open.find(keyId);
    if (it == _open.end()) {
        Session s;
        // Unique, sortable, not guessable from the key: time + sequence.
        char buf[40];
        std::snprintf(buf, sizeof buf, "s%llx%04x", static_cast<unsigned long long>(t),
                      static_cast<unsigned>(++_seq & 0xffff));
        s.sessionId = buf;
        s.keyId     = keyId;
        s.startedAt = t;
        it          = _open.emplace(keyId, std::move(s)).first;
    }
    it->second.lastActivityAt = t;
    return it->second;
}

void SessionTracker::activity(const std::string& keyId, const std::string& keyName,
                              const std::string& tenantId) {
    if (keyId.empty()) return;
    const std::int64_t t = now();
    std::lock_guard lk{_mtx};
    sweepLocked(t);
    Session& s = openLocked(keyId, t);
    s.keyName  = keyName;
    s.tenantId = tenantId;
    s.apiCalls += 1;
}

std::unique_ptr<SessionTracker::RequestScope>
SessionTracker::beginRequest(const std::string& keyId, const std::string& requestId,
                             const std::string& model, bool stream) {
    const std::int64_t t = now();
    {
        std::lock_guard lk{_mtx};
        ModelActivity& m = _models[model];
        m.running += 1;
        m.requestsSinceBoot += 1;
        if (keyId.empty()) {
            // Auth off: no session, but the per-model counters still count.
            return std::make_unique<RequestScope>(this, std::string{}, requestId, model);
        }
        sweepLocked(t);
        Session& s = openLocked(keyId, t);
        s.requests += 1;
        s.running += 1;
        if (!model.empty() && std::find(s.models.begin(), s.models.end(), model) == s.models.end()) {
            s.models.push_back(model);
        }
        if (s.records.size() >= _options.maxRequestsPerSession) {
            // Drop the oldest finished record; running ones stay visible.
            const auto old = std::find_if(s.records.begin(), s.records.end(),
                                          [](const RequestRecord& r) { return !r.running; });
            if (old != s.records.end()) s.records.erase(old);
        }
        s.records.push_back(RequestRecord{
            .requestId = requestId, .model = model, .stream = stream, .startedAt = t});
    }
    return std::make_unique<RequestScope>(this, keyId, requestId, model);
}

void SessionTracker::finishRequest(const std::string& keyId, const std::string& requestId,
                                   const std::string& model, Outcome outcome, double durationMs, double ttftMs,
                                   std::uint64_t promptTokens, std::uint64_t completionTokens,
                                   const std::string& finishReason) {
    const std::int64_t t = now();
    std::lock_guard lk{_mtx};
    if (const auto m = _models.find(model); m != _models.end() && m->second.running > 0) {
        m->second.running -= 1;
    }
    if (keyId.empty()) return;
    const auto it = _open.find(keyId);
    if (it == _open.end()) return;   // closed meanwhile (shutdown)
    Session& s       = it->second;
    s.lastActivityAt = t;
    if (s.running > 0) s.running -= 1;
    s.promptTokens += promptTokens;
    s.completionTokens += completionTokens;
    if (outcome == Outcome::Failed) s.errors += 1;
    for (auto r = s.records.rbegin(); r != s.records.rend(); ++r) {
        if (r->requestId != requestId || !r->running) continue;
        r->running          = false;
        r->outcome          = outcome;
        r->durationMs       = durationMs;
        r->ttftMs           = ttftMs;
        r->promptTokens     = promptTokens;
        r->completionTokens = completionTokens;
        r->finishReason     = finishReason;
        break;
    }
}

std::unordered_map<std::string, SessionTracker::ModelActivity>
SessionTracker::modelActivity() const {
    std::lock_guard lk{_mtx};
    return _models;
}

void SessionTracker::sweep() {
    std::lock_guard lk{_mtx};
    sweepLocked(now());
}

void SessionTracker::sweepLocked(std::int64_t t) {
    for (auto it = _open.begin(); it != _open.end();) {
        Session& s = it->second;
        if (s.running == 0 && t - s.lastActivityAt >= _options.idleTimeoutSeconds) {
            s.endedAt = s.lastActivityAt;
            closeLocked(std::move(s));
            it = _open.erase(it);
        } else {
            ++it;
        }
    }
}

void SessionTracker::closeLocked(Session&& s) {
    if (!_options.historyPath.empty()) appendHistoryFile(toHistoryLine(s));
    _history.push_front(std::move(s));
    while (_history.size() > _options.historyInMemory) _history.pop_back();
}

// ---- JSON -------------------------------------------------------------------------

json SessionTracker::summaryJson(const Session& s) {
    return json{
        {"session_id",        s.sessionId},
        {"key_id",            s.keyId},
        {"key_name",          s.keyName},
        {"tenant_id",         s.tenantId},
        {"started_at",        timeOrNull(s.startedAt)},
        {"last_activity_at",  timeOrNull(s.lastActivityAt)},
        {"ended_at",          timeOrNull(s.endedAt)},
        {"duration_seconds",  (s.endedAt != 0 ? s.endedAt : s.lastActivityAt) - s.startedAt},
        {"api_calls",         s.apiCalls},
        {"requests",          s.requests},
        {"running_requests",  s.running},
        {"prompt_tokens",     s.promptTokens},
        {"completion_tokens", s.completionTokens},
        {"errors",            s.errors},
        {"models",            s.models},
    };
}

json SessionTracker::recordsJson(const Session& s, const json& liveById) {
    json out = json::array();
    for (auto r = s.records.rbegin(); r != s.records.rend(); ++r) {
        json j{
            {"request_id",        r->requestId},
            {"model",             r->model},
            {"stream",            r->stream},
            {"started_at",        timeOrNull(r->startedAt)},
            {"status",            r->running ? "running" : outcomeName(r->outcome)},
            {"duration_ms",       r->running ? json(nullptr) : json(r->durationMs)},
            {"ttft_ms",           r->running || r->ttftMs <= 0.0 ? json(nullptr) : json(r->ttftMs)},
            {"prompt_tokens",     r->promptTokens},
            {"completion_tokens", r->completionTokens},
            {"finish_reason",     r->finishReason.empty() ? json(nullptr) : json(r->finishReason)},
        };
        if (r->running && liveById.is_object() && liveById.contains(r->requestId)) {
            j["live"] = liveById[r->requestId];
        }
        out.push_back(std::move(j));
    }
    return out;
}

json SessionTracker::activeJson(const json& liveById) {
    std::lock_guard lk{_mtx};
    sweepLocked(now());
    std::vector<const Session*> open;
    open.reserve(_open.size());
    for (const auto& [id, s] : _open) open.push_back(&s);
    std::sort(open.begin(), open.end(), [](const Session* a, const Session* b) {
        return a->lastActivityAt > b->lastActivityAt;
    });
    json sessions = json::array();
    for (const Session* s : open) {
        json j        = summaryJson(*s);
        j["requests_detail"] = recordsJson(*s, liveById);
        sessions.push_back(std::move(j));
    }
    return json{{"idle_timeout_seconds", _options.idleTimeoutSeconds},
                {"sessions", std::move(sessions)}};
}

json SessionTracker::historyJson(const HistoryQuery& q) {
    const std::size_t limit = std::clamp<std::size_t>(q.limit, 1, 500);
    std::lock_guard lk{_mtx};
    sweepLocked(now());
    json        sessions = json::array();
    std::size_t matched  = 0;
    bool        more     = false;
    for (const Session& s : _history) {
        if (!q.keyId.empty() && s.keyId != q.keyId) continue;
        if (q.since != 0 && s.endedAt < q.since) continue;
        if (matched++ < q.offset) continue;
        if (sessions.size() == limit) {
            more = true;
            break;
        }
        sessions.push_back(summaryJson(s));
    }
    return json{{"sessions", std::move(sessions)},
                {"next_cursor", more ? json(q.offset + limit) : json(nullptr)}};
}

std::optional<json> SessionTracker::sessionJson(const std::string& sessionId,
                                                const json& liveById) {
    std::lock_guard lk{_mtx};
    sweepLocked(now());
    for (const auto& [id, s] : _open) {
        if (s.sessionId != sessionId) continue;
        json j               = summaryJson(s);
        j["active"]          = true;
        j["requests_detail"] = recordsJson(s, liveById);
        return j;
    }
    for (const Session& s : _history) {
        if (s.sessionId != sessionId) continue;
        json j               = summaryJson(s);
        j["active"]          = false;
        j["requests_detail"] = recordsJson(s, json::object());
        return j;
    }
    return std::nullopt;
}

// ---- History file -----------------------------------------------------------------

json SessionTracker::toHistoryLine(const Session& s) {
    json records = json::array();
    for (const RequestRecord& r : s.records) {
        records.push_back(json{
            {"id", r.requestId}, {"model", r.model}, {"stream", r.stream},
            {"t", r.startedAt}, {"outcome", outcomeName(r.outcome)},
            {"ms", r.durationMs}, {"ttft", r.ttftMs}, {"pt", r.promptTokens},
            {"ct", r.completionTokens}, {"fin", r.finishReason},
        });
    }
    return json{
        {"session_id", s.sessionId}, {"key_id", s.keyId}, {"key_name", s.keyName},
        {"tenant_id", s.tenantId}, {"started_at", s.startedAt},
        {"last_activity_at", s.lastActivityAt}, {"ended_at", s.endedAt},
        {"api_calls", s.apiCalls}, {"requests", s.requests},
        {"prompt_tokens", s.promptTokens}, {"completion_tokens", s.completionTokens},
        {"errors", s.errors}, {"models", s.models}, {"records", std::move(records)},
    };
}

std::optional<SessionTracker::Session> SessionTracker::fromHistoryLine(const json& j) {
    if (!j.is_object() || !j.contains("session_id") || !j.contains("key_id")) return std::nullopt;
    try {
        Session s;
        s.sessionId        = j.at("session_id").get<std::string>();
        s.keyId            = j.at("key_id").get<std::string>();
        s.keyName          = j.value("key_name", std::string{});
        s.tenantId         = j.value("tenant_id", std::string{});
        s.startedAt        = j.value("started_at", std::int64_t{0});
        s.lastActivityAt   = j.value("last_activity_at", std::int64_t{0});
        s.endedAt          = j.value("ended_at", std::int64_t{0});
        s.apiCalls         = j.value("api_calls", std::uint64_t{0});
        s.requests         = j.value("requests", std::uint64_t{0});
        s.promptTokens     = j.value("prompt_tokens", std::uint64_t{0});
        s.completionTokens = j.value("completion_tokens", std::uint64_t{0});
        s.errors           = j.value("errors", std::uint64_t{0});
        s.models           = j.value("models", std::vector<std::string>{});
        if (j.contains("records") && j["records"].is_array()) {
            for (const json& r : j["records"]) {
                RequestRecord rec;
                rec.requestId        = r.value("id", std::string{});
                rec.model            = r.value("model", std::string{});
                rec.stream           = r.value("stream", false);
                rec.startedAt        = r.value("t", std::int64_t{0});
                rec.running          = false;
                const std::string o  = r.value("outcome", std::string{"failed"});
                rec.outcome          = o == "ok"          ? Outcome::Ok
                                       : o == "aborted"   ? Outcome::Aborted
                                       : o == "cancelled" ? Outcome::Cancelled
                                                          : Outcome::Failed;
                rec.durationMs       = r.value("ms", 0.0);
                rec.ttftMs           = r.value("ttft", 0.0);
                rec.promptTokens     = r.value("pt", std::uint64_t{0});
                rec.completionTokens = r.value("ct", std::uint64_t{0});
                rec.finishReason     = r.value("fin", std::string{});
                s.records.push_back(std::move(rec));
            }
        }
        return s;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

void SessionTracker::appendHistoryFile(const json& line) const {
    const int fd = ::open(_options.historyPath.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC,
                          0600);
    if (fd < 0) {
        MM_LOG_WARN("sessions", "SessionTracker: cannot open {} — history not persisted",
                    _options.historyPath);
        return;
    }
    const std::string s = line.dump() + "\n";
    const ssize_t     n = ::write(fd, s.data(), s.size());
    if (n != static_cast<ssize_t>(s.size())) {
        MM_LOG_WARN("sessions", "SessionTracker: short write to {}", _options.historyPath);
    }
    ::close(fd);
}

void SessionTracker::loadHistory() {
    std::ifstream in{_options.historyPath};
    if (!in) return;
    const std::int64_t cutoff = now() - _options.retentionDays * 86400;
    std::vector<std::string> kept;
    std::size_t              dropped = 0;
    std::string              line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const json j = json::parse(line, nullptr, /*allow_exceptions=*/false);
        auto       s = fromHistoryLine(j);
        if (!s || s->endedAt < cutoff) {
            ++dropped;
            continue;
        }
        kept.push_back(std::move(line));
        _history.push_front(std::move(*s));
        if (_history.size() > _options.historyInMemory) _history.pop_back();
    }
    in.close();

    if (dropped > 0) {
        // Rewrite atomically without the expired / damaged lines.
        const std::string tmp = _options.historyPath + ".tmp";
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (fd >= 0) {
            std::string body;
            for (const std::string& l : kept) body += l + "\n";
            const bool ok = ::write(fd, body.data(), body.size()) ==
                            static_cast<ssize_t>(body.size());
            ::fsync(fd);
            ::close(fd);
            std::error_code ec;
            if (ok) std::filesystem::rename(tmp, _options.historyPath, ec);
            if (!ok || ec) std::remove(tmp.c_str());
        }
    }
    MM_LOG_INFO("sessions", "SessionTracker: {} session(s) restored from {} ({} expired dropped)",
                _history.size(), _options.historyPath, dropped);
}

} // namespace mimirmind::server
