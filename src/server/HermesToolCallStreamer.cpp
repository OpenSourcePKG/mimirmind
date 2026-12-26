// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/HermesToolCallStreamer.hpp"

namespace mimirmind::server {

namespace {

constexpr std::string_view kOpen = "<tool_call>";

bool isWs(char c) noexcept {
    return c == ' ' || c == '\n' || c == '\t' || c == '\r';
}

/// Length of the longest prefix of `s` that does not end inside a UTF-8
/// codepoint.
std::size_t utf8CompleteLen(std::string_view s) noexcept {
    std::size_t i = s.size();
    std::size_t cont = 0;
    while (i > 0 && cont < 3 &&
           (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) {
        --i;
        ++cont;
    }
    if (i == 0) {
        return s.size();
    }
    const auto lead = static_cast<unsigned char>(s[i - 1]);
    std::size_t need = 0;
    if      ((lead & 0x80) == 0x00) { need = 0; }
    else if ((lead & 0xE0) == 0xC0) { need = 1; }
    else if ((lead & 0xF0) == 0xE0) { need = 2; }
    else if ((lead & 0xF8) == 0xF0) { need = 3; }
    else                            { return s.size(); }   // malformed: pass on
    return cont >= need ? s.size() : i - 1;
}

/// Cursor over the header: literal / whitespace / quoted-name steps that report
/// NeedMore when the buffer ends mid-way.
class HeaderCursor {
public:
    explicit HeaderCursor(std::string_view s) noexcept : _s{s} {}

    bool atEnd() const noexcept { return _p >= _s.size(); }
    void skipWs() noexcept { while (_p < _s.size() && isWs(_s[_p])) { ++_p; } }

    /// 1 = matched, 0 = need more, -1 = mismatch.
    int lit(std::string_view l) noexcept {
        for (char c : l) {
            if (_p >= _s.size()) { return 0; }
            if (_s[_p] != c)     { return -1; }
            ++_p;
        }
        return 1;
    }
    int quoted(std::string& out) noexcept {
        if (_p >= _s.size()) { return 0; }
        if (_s[_p] != '"')   { return -1; }
        for (std::size_t q = _p + 1; q < _s.size(); ++q) {
            const char c = _s[q];
            if (c == '\\' || c == '\n') { return -1; }   // tool names are plain
            if (c == '"') {
                out.assign(_s.substr(_p + 1, q - _p - 1));
                _p = q + 1;
                return out.empty() ? -1 : 1;
            }
        }
        return 0;
    }
    std::size_t pos() const noexcept { return _p; }

private:
    std::string_view _s;
    std::size_t      _p{0};
};

} // namespace

HermesToolCallStreamer::Match
HermesToolCallStreamer::matchHeader(std::string_view block, std::size_t& argsStart) {
    HeaderCursor c{block};
    std::string name;
    const auto step = [](int r) {
        return r > 0 ? Match::Ok : (r == 0 ? Match::NeedMore : Match::Fail);
    };
    Match m = step(c.lit(kOpen));
    if (m != Match::Ok) { return m; }
    c.skipWs();
    if ((m = step(c.lit("{"))) != Match::Ok) { return m; }
    c.skipWs();
    if ((m = step(c.lit("\"name\""))) != Match::Ok) { return m; }
    c.skipWs();
    if ((m = step(c.lit(":"))) != Match::Ok) { return m; }
    c.skipWs();
    if ((m = step(c.quoted(name))) != Match::Ok) { return m; }
    c.skipWs();
    if ((m = step(c.lit(","))) != Match::Ok) { return m; }
    c.skipWs();
    if ((m = step(c.lit("\"arguments\""))) != Match::Ok) { return m; }
    c.skipWs();
    if ((m = step(c.lit(":"))) != Match::Ok) { return m; }
    c.skipWs();
    if (c.atEnd()) { return Match::NeedMore; }
    // Only an object streams raw; a string-encoded value is re-decoded by the
    // parser, so its bytes are not the final arguments.
    if ((m = step(c.lit("{"))) != Match::Ok) { return m; }
    _name     = std::move(name);
    argsStart = c.pos() - 1;   // at the '{'
    return Match::Ok;
}

HermesToolCallStreamer::Step HermesToolCallStreamer::advance(std::string_view block) {
    Step out;
    if (_phase == Phase::Header) {
        std::size_t start = 0;
        const Match m = matchHeader(block, start);
        if (m == Match::NeedMore) { return out; }
        if (m == Match::Fail) { _phase = Phase::Off; return out; }
        _phase = Phase::Args;
        _scan  = start;
        out.header = true;
    }
    if (_phase == Phase::Args) {
        for (; _scan < block.size() && _phase == Phase::Args; ++_scan) {
            const char ch = block[_scan];
            _args.push_back(ch);
            if (_inString) {
                if (_escape)          { _escape = false; }
                else if (ch == '\\')  { _escape = true; }
                else if (ch == '"')   { _inString = false; }
                continue;
            }
            if (ch == '"') {
                _inString = true;
            } else if (ch == '{' || ch == '[') {
                _stack.push_back(ch);
            } else if (ch == '}' || ch == ']') {
                if (!_stack.empty()) { _stack.pop_back(); }
                if (_stack.empty())  { _phase = Phase::Closed; }
            }
        }
    }
    if (_phase == Phase::Args || _phase == Phase::Closed) {
        const std::string_view pending = std::string_view{_args}.substr(_sent.size());
        const std::size_t n = _phase == Phase::Closed ? pending.size()
                                                      : utf8CompleteLen(pending);
        out.argsDelta.assign(pending.substr(0, n));
        _sent.append(out.argsDelta);
    }
    return out;
}

std::string HermesToolCallStreamer::finish() {
    if (!started()) {
        return {};
    }
    std::string tail = _args.substr(_sent.size());
    _truncated = _phase == Phase::Args;
    _phase     = Phase::Closed;
    _sent.append(tail);
    return tail;
}

void HermesToolCallStreamer::reset() noexcept {
    _phase    = Phase::Header;
    _name.clear();
    _scan     = 0;
    _args.clear();
    _sent.clear();
    _stack.clear();
    _inString  = false;
    _escape    = false;
    _truncated = false;
}

} // namespace mimirmind::server
