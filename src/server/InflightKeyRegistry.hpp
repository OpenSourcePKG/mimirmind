// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "server/RequestAbort.hpp"

#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mimirmind::server {

/**
 * In-flight requests grouped by API key id (roadmap 8.34.3).
 *
 * Every chat request enters the registry with its key id for its whole
 * lifetime (blocking: the handler scope; streaming: the SSE provider state).
 * Revoking a key with `abortInFlight` calls `abortKey()`, which signals every
 * registered RequestAbort of that key.
 *
 * Requests with an empty key id (auth off) get a working RequestAbort but
 * are not registered — nothing can target them.
 */
class InflightKeyRegistry {
public:
    /// RAII registration. Holds the request's abort signal; leaves the
    /// registry on destruction.
    class Ticket {
    public:
        Ticket(InflightKeyRegistry* registry, std::string keyId,
               std::shared_ptr<RequestAbort> abort)
            : _registry{registry}, _keyId{std::move(keyId)}, _abort{std::move(abort)} {}
        ~Ticket();

        Ticket(const Ticket&)            = delete;
        Ticket& operator=(const Ticket&) = delete;
        Ticket(Ticket&&)                 = delete;
        Ticket& operator=(Ticket&&)      = delete;

        [[nodiscard]] RequestAbort&       abort() { return *_abort; }
        [[nodiscard]] bool                aborted() const { return _abort->aborted(); }
        [[nodiscard]] const std::string&  keyId() const { return _keyId; }

    private:
        InflightKeyRegistry*          _registry;
        std::string                   _keyId;
        std::shared_ptr<RequestAbort> _abort;
    };

    InflightKeyRegistry() = default;
    InflightKeyRegistry(const InflightKeyRegistry&)            = delete;
    InflightKeyRegistry& operator=(const InflightKeyRegistry&) = delete;

    /// Register a request for `keyId` (may be empty → unregistered ticket).
    [[nodiscard]] std::shared_ptr<Ticket> enter(std::string keyId);

    /// Abort every in-flight request of `keyId`. Returns how many were signalled.
    std::size_t abortKey(std::string_view keyId);

    /// Number of in-flight requests currently registered for `keyId`.
    [[nodiscard]] std::size_t inflightForKey(std::string_view keyId) const;

private:
    void leave(const std::string& keyId, const RequestAbort* abort);

    mutable std::mutex _mutex{};
    std::unordered_map<std::string, std::vector<std::shared_ptr<RequestAbort>>> _byKey{};
};

} // namespace mimirmind::server
