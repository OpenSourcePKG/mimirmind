// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace mimirmind::server {

/// 8.25.9 — incremental SSE streaming of one Hermes-JSON tool call
/// (`<tool_call>\n{"name": "X", "arguments": {...}}\n</tool_call>`, the
/// Kolibri-1 / Qwen2.5 dialect) the way vLLM's hermes parser streams it: the
/// call is announced (id + name) as soon as the name is known, then the
/// arguments object streams as raw `function.arguments` fragments while the
/// model writes it, instead of one chunk after the closer.
///
/// Fed the tool-call detector's growing opener..closer buffer. Pure text logic:
/// it recognises the header `{"name": "<name>", "arguments": {` (whitespace
/// tolerant, name first), then scans the arguments object with a string-aware
/// bracket stack so only bytes of that object are ever emitted (never the outer
/// `}` or the closer). Anything else (arguments before name, a string-encoded
/// arguments value, the XML dialect) turns the streamer off and the caller keeps
/// the buffered whole-block path. Fragments never split a UTF-8 codepoint.
class HermesToolCallStreamer {
public:
    struct Step {
        bool        header{false};   // the call is announced now (name valid)
        std::string argsDelta;       // new arguments bytes to stream (may be empty)
    };

    /// Advance over `block` (the full buffer so far; it only ever grows).
    [[nodiscard]] Step advance(std::string_view block);

    /// The header was emitted: the caller owns an open streamed call.
    [[nodiscard]] bool started() const noexcept { return _phase == Phase::Args || _phase == Phase::Closed; }
    /// The arguments object's closing brace has been seen.
    [[nodiscard]] bool closed() const noexcept { return _phase == Phase::Closed; }
    [[nodiscard]] const std::string& name() const noexcept { return _name; }
    /// Every arguments byte streamed so far.
    [[nodiscard]] const std::string& streamed() const noexcept { return _sent; }

    /// End of the call: the bytes not yet streamed (empty when the object was
    /// complete and fully streamed). A truncated object (max_tokens mid-call)
    /// is NOT closed: it stays unparseable so no client executes half a call
    /// (the blocking path returns no call at all); see truncated().
    [[nodiscard]] std::string finish();
    /// finish() ran before the arguments object closed.
    [[nodiscard]] bool truncated() const noexcept { return _truncated; }

    void reset() noexcept;

private:
    enum class Phase { Header, Args, Closed, Off };
    enum class Match { Ok, NeedMore, Fail };

    Match matchHeader(std::string_view block, std::size_t& argsStart);

    Phase             _phase{Phase::Header};
    std::string       _name;
    std::size_t       _scan{0};       // next unscanned offset in the block
    std::string       _args;          // scanned arguments bytes
    std::string       _sent;          // streamed prefix of _args
    std::vector<char> _stack;         // open '{' / '['
    bool              _inString{false};
    bool              _escape{false};
    bool              _truncated{false};
};

} // namespace mimirmind::server
