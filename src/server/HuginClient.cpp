// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/HuginClient.hpp"

#include <cerrno>
#include <cstring>
#include <utility>

#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace mimirmind::server {

using json = nlohmann::json;

namespace {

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

int remainingMs(std::chrono::steady_clock::time_point deadline) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - std::chrono::steady_clock::now()).count();
    return left <= 0 ? 0 : static_cast<int>(std::min<long long>(left, 1000));
}

} // namespace

HuginClient::HuginClient(Options options) : _options(std::move(options)) {}

int HuginClient::httpStatus(ErrorKind kind) noexcept {
    switch (kind) {
        case ErrorKind::NotConfigured:
        case ErrorKind::Unavailable:   return 503;
        case ErrorKind::Busy:          return 409;
        case ErrorKind::Timeout:       return 504;
        case ErrorKind::Protocol:      return 502;
        case ErrorKind::Tool:          return 422;
    }
    return 500;
}

std::expected<json, HuginClient::Error>
HuginClient::call(const std::string& name, const json& arguments) {
    if (!configured()) {
        return std::unexpected(Error{ErrorKind::NotConfigured, "Hugin is not configured (server.admin.hugin.socket)"});
    }
    std::unique_lock lock{_mtx, std::try_to_lock};
    if (!lock.owns_lock()) {
        return std::unexpected(Error{ErrorKind::Busy, "another Hugin call is running, try again when it is done"});
    }
    const auto  deadline = std::chrono::steady_clock::now() + std::chrono::seconds(_options.timeoutSeconds);
    const json  req{{"jsonrpc", "2.0"}, {"id", _nextId++}, {"method", "tools/call"},
                    {"params", {{"name", name}, {"arguments", arguments}}}};
    auto line = roundTrip(req.dump(), deadline);
    if (!line) {
        return std::unexpected(line.error());
    }
    json resp;
    try {
        resp = json::parse(*line);
    } catch (const json::exception& e) {
        return std::unexpected(Error{ErrorKind::Protocol, std::string{"invalid response from Hugin: "} + e.what()});
    }
    if (resp.contains("error")) {
        return std::unexpected(Error{ErrorKind::Protocol, resp["error"].value("message", std::string{"JSON-RPC error"})});
    }
    const json& result = resp.contains("result") ? resp["result"] : json();
    if (!result.is_object()) {
        return std::unexpected(Error{ErrorKind::Protocol, "Hugin response without result"});
    }
    if (result.value("isError", false)) {
        std::string msg = "Hugin tool error";
        if (result.contains("content") && result["content"].is_array() && !result["content"].empty()) {
            msg = result["content"][0].value("text", msg);
        }
        return std::unexpected(Error{ErrorKind::Tool, msg});
    }
    if (!result.contains("structuredContent")) {
        return std::unexpected(Error{ErrorKind::Protocol, "Hugin result without structuredContent"});
    }
    return result["structuredContent"];
}

std::expected<std::string, HuginClient::Error>
HuginClient::roundTrip(const std::string& line, std::chrono::steady_clock::time_point deadline) {
    sockaddr_un addr{};
    if (_options.socketPath.size() >= sizeof(addr.sun_path)) {
        return std::unexpected(Error{ErrorKind::NotConfigured, "Hugin socket path too long"});
    }
    const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        return std::unexpected(Error{ErrorKind::Unavailable, std::string{"socket(): "} + std::strerror(errno)});
    }
    FdGuard guard{fd};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, _options.socketPath.c_str(), _options.socketPath.size() + 1);
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        return std::unexpected(Error{ErrorKind::Unavailable,
                                     "Hugin daemon not reachable on '" + _options.socketPath + "': " +
                                         std::strerror(errno)});
    }

    const std::string out = line + "\n";
    std::size_t       off = 0;
    while (off < out.size()) {
        const ssize_t w = ::send(fd, out.data() + off, out.size() - off, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return std::unexpected(Error{ErrorKind::Unavailable, std::string{"send(): "} + std::strerror(errno)});
        }
        off += static_cast<std::size_t>(w);
    }

    std::string in;
    char        buf[65536];
    while (true) {
        if (const auto nl = in.find('\n'); nl != std::string::npos) {
            in.resize(nl);
            return in;
        }
        if (in.size() > _options.maxResponseBytes) {
            return std::unexpected(Error{ErrorKind::Protocol, "Hugin response too large"});
        }
        const int wait = remainingMs(deadline);
        if (wait == 0) {
            return std::unexpected(Error{ErrorKind::Timeout,
                                         "Hugin did not answer within " + std::to_string(_options.timeoutSeconds) + " s"});
        }
        pollfd p{fd, POLLIN, 0};
        const int n = ::poll(&p, 1, wait);
        if (n < 0 && errno != EINTR) {
            return std::unexpected(Error{ErrorKind::Protocol, std::string{"poll(): "} + std::strerror(errno)});
        }
        if (n <= 0) continue;
        const ssize_t got = ::recv(fd, buf, sizeof(buf), 0);
        if (got <= 0) {
            return std::unexpected(Error{ErrorKind::Protocol, "Hugin closed the connection without an answer"});
        }
        in.append(buf, static_cast<std::size_t>(got));
    }
}

} // namespace mimirmind::server
