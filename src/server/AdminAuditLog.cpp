// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/AdminAuditLog.hpp"

#include "core/log/Log.hpp"
#include "server/IsoTime.hpp"

#include <chrono>

#include <fcntl.h>
#include <unistd.h>

namespace mimirmind::server {

AdminAuditLog::AdminAuditLog(std::string path) : _path{std::move(path)} {}

void AdminAuditLog::record(std::string_view actor, std::string_view action,
                           std::string_view target, const nlohmann::json& detail) {
    const nlohmann::json entry{
        {"ts",     IsoTime::format(std::chrono::duration_cast<std::chrono::seconds>(
                       std::chrono::system_clock::now().time_since_epoch()).count())},
        {"actor",  actor.empty() ? std::string{"auth-off"} : std::string{actor}},
        {"action", std::string{action}},
        {"target", std::string{target}},
        {"detail", detail},
    };
    const std::string line = entry.dump() + "\n";
    MM_LOG_INFO("audit", "{}", entry.dump());

    if (_path.empty()) return;
    std::lock_guard lock{_mutex};
    const int fd = ::open(_path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (fd < 0) {
        MM_LOG_WARN("audit", "cannot open audit log {} — entry kept in server log only", _path);
        return;
    }
    std::size_t off = 0;
    while (off < line.size()) {
        const ssize_t n = ::write(fd, line.data() + off, line.size() - off);
        if (n <= 0) {
            MM_LOG_WARN("audit", "write to audit log {} failed", _path);
            break;
        }
        off += static_cast<std::size_t>(n);
    }
    ::close(fd);
}

} // namespace mimirmind::server
