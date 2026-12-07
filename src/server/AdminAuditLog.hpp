// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include <nlohmann/json.hpp>

#include <mutex>
#include <string>
#include <string_view>

namespace mimirmind::server {

/**
 * Append-only audit trail for admin mutations (roadmap 8.34.3).
 *
 * One JSON object per line: `{ts, actor, action, target, detail}` where
 * `actor` is the id of the admin key that made the change. Never contains
 * secrets. Every record is also written to the server log (category
 * `audit`), so an unwritable file loses nothing that the log keeps.
 * File mode 0600, opened O_APPEND per record (survives log rotation).
 */
class AdminAuditLog {
public:
    /// Empty `path` → server log only.
    explicit AdminAuditLog(std::string path = {});

    AdminAuditLog(const AdminAuditLog&)            = delete;
    AdminAuditLog& operator=(const AdminAuditLog&) = delete;

    void record(std::string_view actor, std::string_view action,
                std::string_view target, const nlohmann::json& detail = nlohmann::json::object());

private:
    std::string _path;
    std::mutex  _mutex{};
};

} // namespace mimirmind::server
