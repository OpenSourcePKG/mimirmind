// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "core/log/LogRing.hpp"
#include "hugin/McpServer.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace mimirmind::hugin {

class ForwardTools;

/**
 * 7.2.7 — Hugin as a long-running daemon on a Unix socket, next to the
 * serving engine (which forwards admin trace requests to it).
 *
 * Same protocol as stdio: newline-delimited JSON-RPC 2.0 handled by the
 * McpServer, one line in, one line out. Connections are served one at a
 * time (the forward tools are single-threaded); a client may send several
 * requests on one connection.
 *
 * Idle release: Hugin starts empty and loads (attaches) its engine lazily on
 * the first forward tool call. After `idleReleaseSeconds` without a call the
 * daemon drops every engine again (ForwardTools::releaseEngines), so the
 * working set beside serving only exists while someone is tracing. Status
 * polls (engine_status, logs, ping, tools/list) do not count as use.
 *
 * Registers tools on the server:
 *  - engine_status    resident?, target, attach socket, idle timings, calls
 *  - release_engines  drop the engines now
 *  - logs             captured stderr lines after a sequence number (8.34.13;
 *                     only with a log ring)
 *
 * The socket file is created 0600 (owner only); a stale file is replaced.
 */
class McpSocketDaemon {
public:
    struct Options {
        std::string  socketPath;
        std::int64_t idleReleaseSeconds{600};   ///< <= 0: never release
        std::int64_t clientIdleSeconds{120};    ///< close a silent connection
        std::size_t  maxLineBytes{1u << 20};
        /// Captured stderr for the `logs` tool; null → no tool.
        std::shared_ptr<core::log::LogRing> logRing{};
    };

    McpSocketDaemon(McpServer& server, ForwardTools& forward, Options options);

    McpSocketDaemon(const McpSocketDaemon&)            = delete;
    McpSocketDaemon& operator=(const McpSocketDaemon&) = delete;

    /// Bind, listen and serve until `stopRequested()` turns true (checked at
    /// least once per second). Throws std::runtime_error when the socket
    /// cannot be bound. Unlinks the socket file on return.
    void run(const std::function<bool()>& stopRequested);

private:
    using Clock = std::chrono::steady_clock;

    void registerTools();
    void registerLogsTool();
    void serveClient(int fd, const std::function<bool()>& stopRequested);
    void maybeRelease();
    /// engine_status / ping / tools/list / initialize: no activity.
    [[nodiscard]] static bool isStatusCall(const std::string& line);
    [[nodiscard]] bool writeLine(int fd, const std::string& line) const;

    McpServer&        _server;
    ForwardTools&     _forward;
    Options           _options;
    Clock::time_point _lastCall{Clock::now()};
    Clock::time_point _started{Clock::now()};
    std::uint64_t     _calls{0};
    std::uint64_t     _releases{0};
};

} // namespace mimirmind::hugin
