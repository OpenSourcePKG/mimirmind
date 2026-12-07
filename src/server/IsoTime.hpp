// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace mimirmind::server {

/// ISO-8601 UTC timestamps for the admin API (unix seconds internally).
class IsoTime {
public:
    /// `2026-12-07T19:00:00Z`.
    [[nodiscard]] static std::string format(std::int64_t unixSeconds);

    /// Accepts `YYYY-MM-DDTHH:MM:SS` with optional fractional seconds and a
    /// `Z` or `±HH:MM` offset (what JavaScript's `toISOString()` emits).
    /// Returns nullopt for anything else.
    [[nodiscard]] static std::optional<std::int64_t> parse(std::string_view text);
};

} // namespace mimirmind::server
