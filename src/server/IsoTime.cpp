// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/IsoTime.hpp"

#include <array>
#include <cctype>
#include <ctime>

namespace mimirmind::server {

namespace {

/// Read exactly `n` digits at `pos`; advances `pos`. -1 on failure.
int readDigits(std::string_view s, std::size_t& pos, std::size_t n) {
    if (pos + n > s.size()) return -1;
    int v = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const char c = s[pos + i];
        if (std::isdigit(static_cast<unsigned char>(c)) == 0) return -1;
        v = v * 10 + (c - '0');
    }
    pos += n;
    return v;
}

bool expect(std::string_view s, std::size_t& pos, char c) {
    if (pos >= s.size() || s[pos] != c) return false;
    ++pos;
    return true;
}

} // namespace

std::string IsoTime::format(std::int64_t unixSeconds) {
    const auto t = static_cast<std::time_t>(unixSeconds);
    std::tm tm{};
    gmtime_r(&t, &tm);
    std::array<char, 32> buf{};
    const std::size_t n = std::strftime(buf.data(), buf.size(), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return std::string{buf.data(), n};
}

std::optional<std::int64_t> IsoTime::parse(std::string_view s) {
    std::size_t pos = 0;
    const int year = readDigits(s, pos, 4);
    if (year < 0 || !expect(s, pos, '-')) return std::nullopt;
    const int month = readDigits(s, pos, 2);
    if (month < 1 || month > 12 || !expect(s, pos, '-')) return std::nullopt;
    const int day = readDigits(s, pos, 2);
    if (day < 1 || day > 31 || !expect(s, pos, 'T')) return std::nullopt;
    const int hour = readDigits(s, pos, 2);
    if (hour < 0 || hour > 23 || !expect(s, pos, ':')) return std::nullopt;
    const int minute = readDigits(s, pos, 2);
    if (minute < 0 || minute > 59 || !expect(s, pos, ':')) return std::nullopt;
    const int second = readDigits(s, pos, 2);
    if (second < 0 || second > 60) return std::nullopt;

    if (pos < s.size() && s[pos] == '.') {
        ++pos;
        const std::size_t start = pos;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos])) != 0) ++pos;
        if (pos == start) return std::nullopt;
    }

    int offsetSeconds = 0;
    if (pos < s.size() && s[pos] == 'Z') {
        ++pos;
    } else if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) {
        const int sign = s[pos] == '-' ? -1 : 1;
        ++pos;
        const int oh = readDigits(s, pos, 2);
        if (oh < 0 || oh > 23 || !expect(s, pos, ':')) return std::nullopt;
        const int om = readDigits(s, pos, 2);
        if (om < 0 || om > 59) return std::nullopt;
        offsetSeconds = sign * (oh * 3600 + om * 60);
    } else {
        return std::nullopt;   // a timezone is required
    }
    if (pos != s.size()) return std::nullopt;

    std::tm tm{};
    tm.tm_year = year - 1900;
    tm.tm_mon  = month - 1;
    tm.tm_mday = day;
    tm.tm_hour = hour;
    tm.tm_min  = minute;
    tm.tm_sec  = second;
    const std::time_t t = timegm(&tm);
    return static_cast<std::int64_t>(t) - offsetSeconds;
}

} // namespace mimirmind::server
