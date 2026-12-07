// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "core/security/ApiKey.hpp"

#include <cstdint>
#include <deque>
#include <expected>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace mimirmind::core::security {
class ApiKeyStore;
}

namespace mimirmind::server {

/**
 * Cookie sessions for the admin UI (roadmap 8.34.5).
 *
 * `POST /v1/admin/login` exchanges an ADMIN API key for a random session
 * token (sent as an HttpOnly, SameSite=Strict cookie). Only the SHA-256 of
 * the token is kept, in memory — a restart logs everybody out.
 *
 * A session is valid while (a) it is younger than the absolute lifetime
 * (8 h), (b) it was used within the idle timeout (30 min) and (c) the key
 * behind it is still usable and still admin — so revoking or demoting the
 * key ends its UI sessions on the next request.
 *
 * Brute-force guard: per remote address, `maxFailures` failed logins
 * within `failureWindow` block that address until the oldest failure ages
 * out (429 + Retry-After). The failure table is bounded.
 */
class AdminLoginSessions {
public:
    using Clock = std::function<std::int64_t()>;   // unix seconds

    struct Options {
        std::int64_t lifetimeSeconds{8 * 3600};
        std::int64_t idleSeconds{30 * 60};
        std::size_t  maxFailures{5};
        std::int64_t failureWindowSeconds{300};
        std::size_t  maxSessions{256};
        std::size_t  maxTrackedAddresses{4096};
    };

    enum class LoginError { Invalid, NotAdmin, RateLimited, Crypto };

    struct LoginFailure {
        LoginError   error{LoginError::Invalid};
        std::int64_t retryAfterSeconds{0};   ///< set for RateLimited
    };

    struct Session {
        std::string  keyId;
        std::int64_t createdAt{0};
        std::int64_t lastSeenAt{0};
        std::int64_t expiresAt{0};            ///< absolute end
    };

    struct LoginResult {
        std::string          token;           ///< cookie value, shown once
        core::security::ApiKey key;
        Session              session;
    };

    struct Resolved {
        core::security::ApiKey key;
        Session                session;
    };

    AdminLoginSessions(std::shared_ptr<core::security::ApiKeyStore> store, Options options,
                       Clock clock = {});

    [[nodiscard]] std::expected<LoginResult, LoginFailure> login(std::string_view secret,
                                                                 const std::string& remoteAddr);

    /// Validate a cookie token and refresh its idle timer.
    [[nodiscard]] std::optional<Resolved> resolve(std::string_view token);

    void logout(std::string_view token);

    [[nodiscard]] std::size_t sessionCount() const;

    static constexpr std::string_view kCookieName = "mimir_admin";

    /// Value of cookie `name` in a `Cookie:` header, or empty.
    [[nodiscard]] static std::string cookieValue(std::string_view header, std::string_view name);

private:
    [[nodiscard]] std::int64_t now() const;
    [[nodiscard]] bool valid(const Session& s, std::int64_t t) const;
    void pruneLocked(std::int64_t t);
    [[nodiscard]] std::int64_t blockedForLocked(const std::string& addr, std::int64_t t);
    void recordFailureLocked(const std::string& addr, std::int64_t t);

    std::shared_ptr<core::security::ApiKeyStore>             _store;
    Options                                                  _options;
    Clock                                                    _clock;
    mutable std::mutex                                       _mtx;
    std::unordered_map<std::string, Session>                 _sessions;   ///< by token hash
    std::unordered_map<std::string, std::deque<std::int64_t>> _failures;  ///< by remote addr
};

} // namespace mimirmind::server
