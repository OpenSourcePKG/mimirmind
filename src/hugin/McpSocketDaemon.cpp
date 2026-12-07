// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "hugin/McpSocketDaemon.hpp"

#include "hugin/ForwardTools.hpp"

#include <cerrno>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace mimirmind::hugin {

using json = nlohmann::json;

namespace {

/// Closes an fd on scope exit.
class FdGuard {
public:
    explicit FdGuard(int fd) noexcept : _fd(fd) {}
    ~FdGuard() {
        if (_fd >= 0) {
            ::close(_fd);
        }
    }
    FdGuard(const FdGuard&)            = delete;
    FdGuard& operator=(const FdGuard&) = delete;

private:
    int _fd;
};

std::int64_t secondsSince(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t).count();
}

} // namespace

McpSocketDaemon::McpSocketDaemon(McpServer& server, ForwardTools& forward, Options options)
    : _server(server), _forward(forward), _options(std::move(options)) {
    registerTools();
    registerLogsTool();
}

void McpSocketDaemon::registerTools() {
    const json noArgs{{"type", "object"}, {"properties", json::object()}};
    _server.addTool(
        "engine_status",
        "Daemon state: whether an engine is resident (attached / loaded), the model target, the "
        "attach socket, seconds since the last tool call, the idle release timeout and counters.",
        noArgs, [this](const json&) {
            const auto t = _forward.target();
            return json{{"resident", _forward.resident()},
                        {"model", t.path},
                        {"attach_socket", _forward.attachSocket()},
                        {"idle_seconds", secondsSince(_lastCall)},
                        {"idle_release_seconds", _options.idleReleaseSeconds},
                        {"uptime_seconds", secondsSince(_started)},
                        {"calls", _calls},
                        {"releases", _releases}};
        });
    _server.addTool(
        "release_engines",
        "Drop every resident engine now (gives the attached working set back to serving). The "
        "next forward tool call loads again.",
        noArgs, [this](const json&) {
            const bool was = _forward.resident();
            _forward.releaseEngines();
            if (was) {
                ++_releases;
            }
            return json{{"released", was}};
        });
}

void McpSocketDaemon::registerLogsTool() {
    if (_options.logRing == nullptr) {
        return;
    }
    _server.addTool(
        "logs",
        "Hugin's own log (stderr) lines with a sequence number greater than 'after' (0: the newest "
        "'limit' lines). Pass the returned 'next' as 'after' to follow. Memory only.",
        {{"type", "object"},
         {"properties", {{"after", {{"type", "integer"}}}, {"limit", {{"type", "integer"}}}}}},
        [this](const json& a) {
            const auto after = a.value("after", std::uint64_t{0});
            const auto limit = std::min<std::uint64_t>(a.value("limit", std::uint64_t{500}), 2000);
            const auto page  = _options.logRing->since(after, static_cast<std::size_t>(limit));
            json lines = json::array();
            for (const auto& l : page.lines) {
                lines.push_back({{"seq", l.seq}, {"t", l.timeMs},
                                 {"stream", l.stream == 'o' ? "stdout" : "stderr"}, {"text", l.text}});
            }
            return json{{"lines", std::move(lines)}, {"next", page.next}, {"oldest", page.oldest},
                        {"truncated", page.truncated}};
        });
}

void McpSocketDaemon::run(const std::function<bool()>& stopRequested) {
    const std::string& path = _options.socketPath;
    sockaddr_un addr{};
    if (path.empty() || path.size() >= sizeof(addr.sun_path)) {
        throw std::runtime_error("hugin: invalid --listen socket path '" + path + "'");
    }
    const int lfd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (lfd < 0) {
        throw std::runtime_error(std::string{"hugin: socket(): "} + std::strerror(errno));
    }
    FdGuard lguard{lfd};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    ::unlink(path.c_str());   // stale socket from a previous run
    const mode_t old = ::umask(0177);
    const int    rc  = ::bind(lfd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
    ::umask(old);
    if (rc != 0) {
        throw std::runtime_error("hugin: bind('" + path + "'): " + std::strerror(errno));
    }
    if (::listen(lfd, 4) != 0) {
        ::unlink(path.c_str());
        throw std::runtime_error(std::string{"hugin: listen(): "} + std::strerror(errno));
    }
    std::cerr << "hugin: daemon listening on '" << path << "' (idle release "
              << _options.idleReleaseSeconds << " s)\n";

    while (!stopRequested()) {
        pollfd p{lfd, POLLIN, 0};
        const int n = ::poll(&p, 1, 1000);
        if (n < 0 && errno != EINTR) {
            std::cerr << "hugin: poll(): " << std::strerror(errno) << "\n";
            break;
        }
        if (n > 0 && (p.revents & POLLIN) != 0) {
            const int cfd = ::accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC);
            if (cfd >= 0) {
                FdGuard cguard{cfd};
                serveClient(cfd, stopRequested);
            }
        }
        maybeRelease();
    }
    ::unlink(path.c_str());
    std::cerr << "hugin: daemon stopped\n";
}

void McpSocketDaemon::serveClient(int fd, const std::function<bool()>& stopRequested) {
    std::string buf;
    auto        lastData = Clock::now();
    char        chunk[65536];
    while (!stopRequested()) {
        // Serve every complete line already buffered.
        std::size_t nl;
        while ((nl = buf.find('\n')) != std::string::npos) {
            std::string line = buf.substr(0, nl);
            buf.erase(0, nl + 1);
            if (line.find_first_not_of(" \t\r") == std::string::npos) {
                continue;
            }
            // Status polls (the admin UI asks every few seconds) must not
            // keep the engines resident: only other calls count as use.
            const bool activity = !isStatusCall(line);
            const auto resp     = _server.handleLine(line);
            if (activity) {
                ++_calls;
                _lastCall = Clock::now();
            }
            if (resp && !writeLine(fd, *resp)) {
                return;
            }
            if (activity) {
                _lastCall = Clock::now();   // idle counts from the end of a (long) call
            }
        }
        if (buf.size() > _options.maxLineBytes) {
            std::cerr << "hugin: client line exceeds " << _options.maxLineBytes << " bytes, closing\n";
            return;
        }
        pollfd p{fd, POLLIN, 0};
        const int n = ::poll(&p, 1, 1000);
        if (n < 0 && errno != EINTR) {
            return;
        }
        if (n == 0) {
            if (secondsSince(lastData) >= _options.clientIdleSeconds) {
                return;
            }
            maybeRelease();
            continue;
        }
        if (n < 0) {
            continue;
        }
        const ssize_t got = ::recv(fd, chunk, sizeof(chunk), 0);
        if (got <= 0) {
            return;   // EOF or error
        }
        buf.append(chunk, static_cast<std::size_t>(got));
        lastData = Clock::now();
    }
}

bool McpSocketDaemon::isStatusCall(const std::string& line) {
    const json msg = json::parse(line, nullptr, false);
    if (!msg.is_object()) {
        return false;
    }
    const std::string method = msg.value("method", std::string{});
    if (method == "ping" || method == "tools/list" || method == "initialize") {
        return true;
    }
    if (method != "tools/call" || !msg.contains("params") || !msg["params"].is_object()) {
        return false;
    }
    const std::string tool = msg["params"].value("name", std::string{});
    return tool == "engine_status" || tool == "logs";
}

void McpSocketDaemon::maybeRelease() {
    if (_options.idleReleaseSeconds <= 0 || !_forward.resident()) {
        return;
    }
    if (secondsSince(_lastCall) < _options.idleReleaseSeconds) {
        return;
    }
    _forward.releaseEngines();
    ++_releases;
    std::cerr << "hugin: idle for " << _options.idleReleaseSeconds << " s, engines released\n";
}

bool McpSocketDaemon::writeLine(int fd, const std::string& line) const {
    std::string out = line;
    out.push_back('\n');
    std::size_t off = 0;
    while (off < out.size()) {
        const ssize_t w = ::send(fd, out.data() + off, out.size() - off, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        off += static_cast<std::size_t>(w);
    }
    return true;
}

} // namespace mimirmind::hugin
