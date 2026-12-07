// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace mimirmind::server {

/**
 * Host CPU / RAM readings from procfs (Linux), for the admin system time
 * series (roadmap 8.34.7). The parsers take the file text so they are
 * unit-testable; `read*()` return nullopt when procfs is unavailable.
 */
class HostProbe {
public:
    /// Cumulative CPU jiffies from the aggregate `cpu` line of /proc/stat.
    struct CpuTimes {
        std::uint64_t busy{0};
        std::uint64_t total{0};
    };

    struct MemInfo {
        std::uint64_t totalBytes{0};
        std::uint64_t availableBytes{0};
    };

    [[nodiscard]] static std::optional<CpuTimes> parseStat(std::string_view text);
    [[nodiscard]] static std::optional<MemInfo>  parseMeminfo(std::string_view text);

    [[nodiscard]] static std::optional<CpuTimes> readCpu();
    [[nodiscard]] static std::optional<MemInfo>  readMemory();

    /// Busy percent between two CpuTimes readings (0 when no time passed).
    [[nodiscard]] static double loadPercent(const CpuTimes& before, const CpuTimes& after);
};

} // namespace mimirmind::server
