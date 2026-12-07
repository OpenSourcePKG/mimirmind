// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "core/log/LogRing.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace mimirmind::core::log {

LogRing::LogRing(std::size_t capacity, std::int64_t watchWindowMs, Clock clock)
    : _capacity(std::max<std::size_t>(capacity, 1)), _watchWindowMs(watchWindowMs), _clock(std::move(clock)) {}

std::int64_t LogRing::now() const {
    if (_clock) {
        return _clock();
    }
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
}

bool LogRing::watched() const noexcept {
    if (_watchWindowMs <= 0) {
        return true;
    }
    const auto last = _lastRead.load(std::memory_order_relaxed);
    return last != 0 && now() - last <= _watchWindowMs;
}

std::size_t LogRing::size() const {
    std::scoped_lock lock{_mtx};
    return _lines.size();
}

void LogRing::append(std::string_view text, char stream, std::int64_t timeMs) {
    if (!watched()) {
        if (_lastRead.load(std::memory_order_relaxed) != 0) {
            // The reader went away: free the buffer once, then drop lines.
            std::scoped_lock lock{_mtx};
            std::deque<Line>{}.swap(_lines);
            _lastRead.store(0, std::memory_order_relaxed);
        }
        return;
    }
    std::scoped_lock lock{_mtx};
    _lines.push_back(Line{++_seq, timeMs, stream, std::string{text}});
    while (_lines.size() > _capacity) {
        _lines.pop_front();
    }
}

LogRing::Page LogRing::since(std::uint64_t after, std::size_t limit) const {
    _lastRead.store(std::max<std::int64_t>(now(), 1), std::memory_order_relaxed);
    std::scoped_lock lock{_mtx};
    Page page;
    page.next   = _seq;
    page.oldest = _lines.empty() ? 0 : _lines.front().seq;
    if (_lines.empty() || limit == 0) {
        page.next = std::max(after, _seq);
        return page;
    }
    std::size_t start;
    if (after == 0) {
        start = _lines.size() > limit ? _lines.size() - limit : 0;   // tail
    } else if (after < page.oldest - 1) {
        page.truncated = true;   // reader fell behind the ring
        start          = 0;
    } else {
        start = static_cast<std::size_t>(std::min<std::uint64_t>(after - (page.oldest - 1), _lines.size()));
    }
    const std::size_t end = std::min(_lines.size(), start + limit);
    page.lines.assign(_lines.begin() + static_cast<std::ptrdiff_t>(start),
                      _lines.begin() + static_cast<std::ptrdiff_t>(end));
    page.next = end == 0 ? after : _lines[end - 1].seq;
    if (page.lines.empty()) {
        page.next = std::max(after, _seq);
    }
    return page;
}

} // namespace mimirmind::core::log
