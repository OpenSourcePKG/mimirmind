// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "core/log/LogRing.hpp"

#include <algorithm>

namespace mimirmind::core::log {

LogRing::LogRing(std::size_t capacity) : _capacity(std::max<std::size_t>(capacity, 1)) {}

void LogRing::append(std::string_view text, char stream, std::int64_t timeMs) {
    std::scoped_lock lock{_mtx};
    _lines.push_back(Line{++_seq, timeMs, stream, std::string{text}});
    while (_lines.size() > _capacity) {
        _lines.pop_front();
    }
}

LogRing::Page LogRing::since(std::uint64_t after, std::size_t limit) const {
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
