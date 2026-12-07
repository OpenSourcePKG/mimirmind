// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/HostProbe.hpp"

#include <charconv>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace mimirmind::server {

namespace {

std::optional<std::string> slurp(const char* path) {
    std::ifstream in{path};
    if (!in) return std::nullopt;
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

/// Parse the unsigned integers following `prefix` on its line.
std::vector<std::uint64_t> numbersAfter(std::string_view text, std::string_view prefix) {
    std::vector<std::uint64_t> out;
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t eol  = text.find('\n', pos);
        const std::string_view line =
            text.substr(pos, eol == std::string_view::npos ? text.size() - pos : eol - pos);
        if (line.substr(0, prefix.size()) == prefix) {
            const char* p   = line.data() + prefix.size();
            const char* end = line.data() + line.size();
            while (p < end) {
                while (p < end && (*p < '0' || *p > '9')) ++p;
                if (p >= end) break;
                std::uint64_t v = 0;
                const auto r = std::from_chars(p, end, v);
                if (r.ec != std::errc{}) break;
                out.push_back(v);
                p = r.ptr;
            }
            return out;
        }
        if (eol == std::string_view::npos) break;
        pos = eol + 1;
    }
    return out;
}

} // namespace

std::optional<HostProbe::CpuTimes> HostProbe::parseStat(std::string_view text) {
    // cpu  user nice system idle iowait irq softirq steal guest guest_nice
    const auto v = numbersAfter(text, "cpu ");
    if (v.size() < 4) return std::nullopt;
    std::uint64_t total = 0;
    for (std::size_t i = 0; i < v.size() && i < 8; ++i) total += v[i];   // guest is in user
    const std::uint64_t idle = v[3] + (v.size() > 4 ? v[4] : 0);        // idle + iowait
    return CpuTimes{total - idle, total};
}

std::optional<HostProbe::MemInfo> HostProbe::parseMeminfo(std::string_view text) {
    const auto total = numbersAfter(text, "MemTotal:");
    const auto avail = numbersAfter(text, "MemAvailable:");
    if (total.empty() || avail.empty()) return std::nullopt;
    return MemInfo{total[0] * 1024, avail[0] * 1024};   // kB → bytes
}

std::optional<HostProbe::CpuTimes> HostProbe::readCpu() {
    const auto text = slurp("/proc/stat");
    return text ? parseStat(*text) : std::nullopt;
}

std::optional<HostProbe::MemInfo> HostProbe::readMemory() {
    const auto text = slurp("/proc/meminfo");
    return text ? parseMeminfo(*text) : std::nullopt;
}

double HostProbe::loadPercent(const CpuTimes& before, const CpuTimes& after) {
    if (after.total <= before.total || after.busy < before.busy) return 0.0;
    return 100.0 * static_cast<double>(after.busy - before.busy) /
           static_cast<double>(after.total - before.total);
}

} // namespace mimirmind::server
