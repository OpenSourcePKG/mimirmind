// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <expected>
#include <mutex>
#include <string>

namespace mimirmind::server {

/**
 * 8.34.11 — the engine's client for the Hugin daemon (7.2.7): one JSON-RPC
 * `tools/call` per request over the daemon's Unix socket (newline-delimited,
 * the same protocol Hugin speaks on stdio).
 *
 * Calls are serialized (one in flight; Hugin serves one connection at a
 * time anyway): a second caller gets `Busy` immediately instead of queueing
 * behind a minute-long first trace. Errors never throw.
 */
class HuginClient {
public:
    struct Options {
        std::string  socketPath;
        std::int64_t timeoutSeconds{300};
        std::size_t  maxResponseBytes{256u << 20};
    };

    enum class ErrorKind {
        NotConfigured,   ///< no socket path
        Unavailable,     ///< connect failed (daemon not running)
        Busy,            ///< another call is in flight
        Timeout,
        Protocol,        ///< malformed / oversized / JSON-RPC error
        Tool             ///< the tool reported an error (message from Hugin)
    };

    struct Error {
        ErrorKind   kind;
        std::string message;
    };

    explicit HuginClient(Options options);

    [[nodiscard]] bool configured() const noexcept { return !_options.socketPath.empty(); }
    [[nodiscard]] const std::string& socketPath() const noexcept { return _options.socketPath; }

    /// Call tool `name` with `arguments`; returns its structured result.
    [[nodiscard]] std::expected<nlohmann::json, Error>
    call(const std::string& name, const nlohmann::json& arguments);

    /// HTTP status for an error kind (503 / 409 / 504 / 502 / 422).
    [[nodiscard]] static int httpStatus(ErrorKind kind) noexcept;

private:
    [[nodiscard]] std::expected<std::string, Error> roundTrip(const std::string& line,
                                                              std::chrono::steady_clock::time_point deadline);

    Options       _options;
    std::mutex    _mtx;
    std::uint64_t _nextId{1};
};

} // namespace mimirmind::server
