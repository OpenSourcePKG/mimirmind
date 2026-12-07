// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace mimirmind::core::log {

/**
 * Bounded in-memory ring of output lines for the admin live log view
 * (roadmap 8.34.13). Each line gets a sequence number (starting at 1) so a
 * reader can ask for everything after the last line it saw. Memory only:
 * nothing is persisted, a restart starts empty. Thread-safe.
 */
class LogRing {
public:
    struct Line {
        std::uint64_t seq{0};
        std::int64_t  timeMs{0};   ///< capture time, unix ms
        char          stream{'e'}; ///< 'e' stderr, 'o' stdout
        std::string   text;
    };

    struct Page {
        std::vector<Line> lines;
        std::uint64_t     next{0};      ///< pass as `after` next time
        std::uint64_t     oldest{0};    ///< oldest seq still held (0: empty)
        bool              truncated{false};   ///< `after` was older than the ring
    };

    explicit LogRing(std::size_t capacity);

    void append(std::string_view text, char stream, std::int64_t timeMs);

    /// Lines with seq > `after`, oldest first, at most `limit`. `after` = 0
    /// on first use returns the newest `limit` lines (tail).
    [[nodiscard]] Page since(std::uint64_t after, std::size_t limit) const;

    [[nodiscard]] std::size_t capacity() const noexcept { return _capacity; }

private:
    std::size_t       _capacity;
    mutable std::mutex _mtx;
    std::deque<Line>  _lines;
    std::uint64_t     _seq{0};
};

} // namespace mimirmind::core::log
