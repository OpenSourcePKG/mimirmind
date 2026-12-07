// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/KeyUsageMetrics.hpp"

#include "core/log/Log.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace mimirmind::server {

namespace {
using json = nlohmann::json;
constexpr int kVersion = 1;
} // namespace

KeyUsageMetrics::KeyUsageMetrics(std::string persistPath, Clock clock)
    : _persistPath{std::move(persistPath)}, _clock{std::move(clock)} {
    if (_persistPath.empty()) return;
    load();
    _running = true;
    _flusher = std::thread(&KeyUsageMetrics::flushLoop, this);
    MM_LOG_INFO("metrics", "KeyUsageMetrics: per-key usage persisted to {} ({} key row(s) restored)",
                _persistPath, _rows.size());
}

KeyUsageMetrics::~KeyUsageMetrics() {
    if (_persistPath.empty()) return;
    {
        std::lock_guard lk{_mtx};
        _running = false;
    }
    _cv.notify_all();
    if (_flusher.joinable()) _flusher.join();
    flush();   // never lose the last window
}

std::int64_t KeyUsageMetrics::now() const {
    if (_clock) return _clock();
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

KeyUsageMetrics::Bucket& KeyUsageMetrics::bucketLocked(KeyRow& row, std::int64_t hour) {
    auto& b = row.buckets;
    const std::int64_t oldest = hour - kRetentionHours + 1;
    if (!b.empty() && b.front().hour < oldest) {
        b.erase(b.begin(), std::find_if(b.begin(), b.end(),
                                        [oldest](const Bucket& x) { return x.hour >= oldest; }));
    }
    if (b.empty() || b.back().hour < hour) {
        b.push_back(Bucket{.hour = hour});
        return b.back();
    }
    // Clock stepped back or same hour: find / insert in order.
    auto it = std::lower_bound(b.begin(), b.end(), hour,
                               [](const Bucket& x, std::int64_t h) { return x.hour < h; });
    if (it == b.end() || it->hour != hour) it = b.insert(it, Bucket{.hour = hour});
    return *it;
}

// ---- Recording ----------------------------------------------------------------

void KeyUsageMetrics::touch(const std::string& keyId) {
    if (keyId.empty()) return;
    const std::int64_t t = now();
    std::lock_guard lk{_mtx};
    _rows[keyId].totals.last_used_at = t;
    _dirty = true;
}

void KeyUsageMetrics::recordSuccess(const std::string& keyId, std::uint64_t promptTokens,
                                    std::uint64_t completionTokens, double energyJoules) {
    if (keyId.empty()) return;
    const std::int64_t t = now();
    std::lock_guard lk{_mtx};
    KeyRow& row = _rows[keyId];
    row.totals.requests          += 1;
    row.totals.prompt_tokens     += promptTokens;
    row.totals.completion_tokens += completionTokens;
    row.totals.energy_joules     += energyJoules;
    Bucket& b = bucketLocked(row, t / 3600);
    b.requests          += 1;
    b.prompt_tokens     += promptTokens;
    b.completion_tokens += completionTokens;
    _dirty = true;
}

void KeyUsageMetrics::recordRejected(const std::string& keyId) {
    if (keyId.empty()) return;
    std::lock_guard lk{_mtx};
    _rows[keyId].totals.rejected += 1;
    _dirty = true;
}

void KeyUsageMetrics::recordError(const std::string& keyId) {
    if (keyId.empty()) return;
    const std::int64_t t = now();
    std::lock_guard lk{_mtx};
    KeyRow& row = _rows[keyId];
    row.totals.errors += 1;
    bucketLocked(row, t / 3600).errors += 1;
    _dirty = true;
}

// ---- Reading --------------------------------------------------------------------

std::optional<KeyUsageMetrics::Totals> KeyUsageMetrics::totals(const std::string& keyId) const {
    std::lock_guard lk{_mtx};
    const auto it = _rows.find(keyId);
    if (it == _rows.end()) return std::nullopt;
    return it->second.totals;
}

std::vector<KeyUsageMetrics::Bucket> KeyUsageMetrics::series(const std::string& keyId,
                                                             std::int64_t hours) const {
    hours = std::clamp<std::int64_t>(hours, 1, kRetentionHours);
    const std::int64_t last  = now() / 3600;
    const std::int64_t first = last - hours + 1;

    std::vector<Bucket> out;
    out.reserve(static_cast<std::size_t>(hours));
    for (std::int64_t h = first; h <= last; ++h) out.push_back(Bucket{.hour = h});

    std::lock_guard lk{_mtx};
    const auto it = _rows.find(keyId);
    if (it == _rows.end()) return out;
    for (const Bucket& b : it->second.buckets) {
        if (b.hour < first || b.hour > last) continue;
        out[static_cast<std::size_t>(b.hour - first)] = b;
    }
    return out;
}

// ---- Persistence ----------------------------------------------------------------

void KeyUsageMetrics::load() {
    std::ifstream in{_persistPath};
    if (!in) return;
    json j;
    try {
        j = json::parse(in);
    } catch (const std::exception& e) {
        MM_LOG_WARN("metrics", "KeyUsageMetrics: {} unreadable ({}) — starting empty",
                    _persistPath, e.what());
        return;
    }
    if (!j.is_object() || j.value("version", 0) != kVersion || !j.contains("keys") ||
        !j["keys"].is_object()) {
        return;
    }
    const std::int64_t oldest = now() / 3600 - kRetentionHours + 1;
    for (const auto& [id, v] : j["keys"].items()) {
        KeyRow row;
        row.totals.requests          = v.value("requests", std::uint64_t{0});
        row.totals.prompt_tokens     = v.value("prompt_tokens", std::uint64_t{0});
        row.totals.completion_tokens = v.value("completion_tokens", std::uint64_t{0});
        row.totals.errors            = v.value("errors", std::uint64_t{0});
        row.totals.rejected          = v.value("rejected", std::uint64_t{0});
        row.totals.energy_joules     = v.value("energy_joules", 0.0);
        row.totals.last_used_at      = v.value("last_used_at", std::int64_t{0});
        if (v.contains("buckets") && v["buckets"].is_array()) {
            for (const json& b : v["buckets"]) {
                if (!b.is_array() || b.size() != 5) continue;
                Bucket x{b[0].get<std::int64_t>(), b[1].get<std::uint64_t>(),
                         b[2].get<std::uint64_t>(), b[3].get<std::uint64_t>(),
                         b[4].get<std::uint64_t>()};
                if (x.hour >= oldest) row.buckets.push_back(x);
            }
            std::sort(row.buckets.begin(), row.buckets.end(),
                      [](const Bucket& a, const Bucket& b) { return a.hour < b.hour; });
        }
        _rows.emplace(id, std::move(row));
    }
}

json KeyUsageMetrics::snapshotLocked() const {
    json keys = json::object();
    for (const auto& [id, row] : _rows) {
        json buckets = json::array();
        for (const Bucket& b : row.buckets) {
            buckets.push_back(json::array({b.hour, b.requests, b.prompt_tokens,
                                           b.completion_tokens, b.errors}));
        }
        keys[id] = {
            {"requests",          row.totals.requests},
            {"prompt_tokens",     row.totals.prompt_tokens},
            {"completion_tokens", row.totals.completion_tokens},
            {"errors",            row.totals.errors},
            {"rejected",          row.totals.rejected},
            {"energy_joules",     row.totals.energy_joules},
            {"last_used_at",      row.totals.last_used_at},
            {"buckets",           std::move(buckets)},
        };
    }
    return json{{"version", kVersion}, {"keys", std::move(keys)}};
}

void KeyUsageMetrics::writeFile(const json& j) const {
    std::lock_guard wl{_writeMtx};
    const std::string tmp = _persistPath + ".tmp";
    {
        std::ofstream out{tmp, std::ios::binary | std::ios::trunc};
        if (!out) {
            MM_LOG_WARN("metrics", "KeyUsageMetrics: cannot write {}", tmp);
            return;
        }
        out << j.dump();
        if (!out) {
            MM_LOG_WARN("metrics", "KeyUsageMetrics: write to {} failed", tmp);
            return;
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, _persistPath, ec);
    if (ec) {
        MM_LOG_WARN("metrics", "KeyUsageMetrics: rename {} -> {} failed ({})", tmp,
                    _persistPath, ec.message());
        std::remove(tmp.c_str());
    }
}

void KeyUsageMetrics::flush() const {
    if (_persistPath.empty()) return;
    json snap;
    {
        std::lock_guard lk{_mtx};
        if (!_dirty) return;
        snap   = snapshotLocked();
        _dirty = false;
    }
    writeFile(snap);
}

void KeyUsageMetrics::flushLoop() {
    constexpr auto kInterval = std::chrono::seconds(15);
    std::unique_lock lk{_mtx};
    while (_running) {
        _cv.wait_for(lk, kInterval, [this] { return !_running; });
        if (!_running || !_dirty) continue;
        json snap = snapshotLocked();
        _dirty    = false;
        lk.unlock();
        writeFile(snap);   // disk I/O outside the request-path lock
        lk.lock();
    }
}

} // namespace mimirmind::server
