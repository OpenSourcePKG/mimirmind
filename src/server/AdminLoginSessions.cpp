// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/AdminLoginSessions.hpp"

#include "core/security/ApiKeyStore.hpp"
#include "core/security/KeyHash.hpp"

#include <openssl/rand.h>

#include <algorithm>
#include <array>
#include <chrono>

namespace mimirmind::server {

namespace sec = core::security;

AdminLoginSessions::AdminLoginSessions(std::shared_ptr<sec::ApiKeyStore> store, Options options,
                                       Clock clock)
    : _store{std::move(store)}, _options{options}, _clock{std::move(clock)} {}

std::int64_t AdminLoginSessions::now() const {
    if (_clock) return _clock();
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

bool AdminLoginSessions::valid(const Session& s, std::int64_t t) const {
    return t < s.expiresAt && t - s.lastSeenAt < _options.idleSeconds;
}

void AdminLoginSessions::pruneLocked(std::int64_t t) {
    std::erase_if(_sessions, [&](const auto& kv) { return !valid(kv.second, t); });
    std::erase_if(_failures, [&](auto& kv) {
        auto& q = kv.second;
        while (!q.empty() && t - q.front() >= _options.failureWindowSeconds) q.pop_front();
        return q.empty();
    });
}

std::int64_t AdminLoginSessions::blockedForLocked(const std::string& addr, std::int64_t t) {
    const auto it = _failures.find(addr);
    if (it == _failures.end()) return 0;
    auto& q = it->second;
    while (!q.empty() && t - q.front() >= _options.failureWindowSeconds) q.pop_front();
    if (q.size() < _options.maxFailures) return 0;
    return std::max<std::int64_t>(1, q.front() + _options.failureWindowSeconds - t);
}

void AdminLoginSessions::recordFailureLocked(const std::string& addr, std::int64_t t) {
    if (_failures.size() >= _options.maxTrackedAddresses && !_failures.contains(addr)) {
        pruneLocked(t);
        // Still full: refuse to grow (an address flood must not exhaust memory);
        // the attempt itself already failed.
        if (_failures.size() >= _options.maxTrackedAddresses) return;
    }
    auto& q = _failures[addr];
    q.push_back(t);
    while (q.size() > _options.maxFailures) q.pop_front();
}

std::expected<AdminLoginSessions::LoginResult, AdminLoginSessions::LoginFailure>
AdminLoginSessions::login(std::string_view secret, const std::string& remoteAddr) {
    const std::int64_t t = now();
    std::lock_guard lk{_mtx};

    if (const auto wait = blockedForLocked(remoteAddr, t); wait > 0) {
        return std::unexpected(LoginFailure{LoginError::RateLimited, wait});
    }

    const auto key = _store->match(secret);
    if (!key) {
        recordFailureLocked(remoteAddr, t);
        return std::unexpected(LoginFailure{LoginError::Invalid});
    }
    if (!key->isAdmin) {
        recordFailureLocked(remoteAddr, t);
        return std::unexpected(LoginFailure{LoginError::NotAdmin});
    }

    std::array<unsigned char, 32> raw{};
    if (RAND_bytes(raw.data(), static_cast<int>(raw.size())) != 1) {
        return std::unexpected(LoginFailure{LoginError::Crypto});
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string token;
    token.reserve(raw.size() * 2);
    for (unsigned char b : raw) {
        token.push_back(kHex[b >> 4]);
        token.push_back(kHex[b & 0x0f]);
    }
    const std::string hash = sec::KeyHash::sha256Hex(token);
    if (hash.empty()) return std::unexpected(LoginFailure{LoginError::Crypto});

    pruneLocked(t);
    if (_sessions.size() >= _options.maxSessions) {
        // Evict the least recently used session rather than refusing a
        // legitimate admin.
        const auto lru = std::min_element(_sessions.begin(), _sessions.end(),
                                          [](const auto& a, const auto& b) {
                                              return a.second.lastSeenAt < b.second.lastSeenAt;
                                          });
        _sessions.erase(lru);
    }
    Session s{key->id, t, t, t + _options.lifetimeSeconds};
    _sessions.emplace(hash, s);
    _failures.erase(remoteAddr);
    return LoginResult{std::move(token), *key, s};
}

std::optional<AdminLoginSessions::Resolved> AdminLoginSessions::resolve(std::string_view token) {
    if (token.size() != 64) return std::nullopt;
    const std::string hash = sec::KeyHash::sha256Hex(token);
    const std::int64_t t   = now();

    Session s;
    {
        std::lock_guard lk{_mtx};
        const auto it = _sessions.find(hash);
        if (it == _sessions.end()) return std::nullopt;
        if (!valid(it->second, t)) {
            _sessions.erase(it);
            return std::nullopt;
        }
        s = it->second;
    }

    // The key must still be usable and admin (revoke / demote ends the session).
    const auto key = _store->find(s.keyId);
    if (!key || !key->isAdmin || !key->usableAt(t)) {
        logout(token);
        return std::nullopt;
    }

    std::lock_guard lk{_mtx};
    const auto it = _sessions.find(hash);
    if (it == _sessions.end()) return std::nullopt;
    it->second.lastSeenAt = t;
    return Resolved{*key, it->second};
}

void AdminLoginSessions::logout(std::string_view token) {
    if (token.empty()) return;
    const std::string hash = sec::KeyHash::sha256Hex(token);
    std::lock_guard lk{_mtx};
    _sessions.erase(hash);
}

std::size_t AdminLoginSessions::sessionCount() const {
    std::lock_guard lk{_mtx};
    return _sessions.size();
}

std::string AdminLoginSessions::cookieValue(std::string_view header, std::string_view name) {
    std::size_t pos = 0;
    while (pos < header.size()) {
        std::size_t end = header.find(';', pos);
        if (end == std::string_view::npos) end = header.size();
        std::string_view part = header.substr(pos, end - pos);
        while (!part.empty() && part.front() == ' ') part.remove_prefix(1);
        if (part.size() > name.size() && part.substr(0, name.size()) == name &&
            part[name.size()] == '=') {
            return std::string{part.substr(name.size() + 1)};
        }
        pos = end + 1;
    }
    return {};
}

} // namespace mimirmind::server
