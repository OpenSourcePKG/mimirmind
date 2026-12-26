// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace mimirmind::server {

/// Server-Sent-Events chunk builders and writers for
/// `/v1/chat/completions` in streaming mode.
///
/// Free functions in a class-scoped namespace — kept as a struct
/// with static methods so future stateful extensions (e.g. per-client
/// backpressure) have a natural home without touching call sites.
struct SseEncoder {
    /// Empty skeleton with the id/created/model triple shared by every
    /// chunk on the stream.
    [[nodiscard]] static nlohmann::json streamChunkSkeleton(
        const std::string& id,
        std::int64_t       created,
        const std::string& model);

    /// Initial delta chunk with `role: "assistant"`.
    [[nodiscard]] static nlohmann::json buildRoleChunk(
        const std::string& id,
        std::int64_t       created,
        const std::string& model);

    /// Delta chunk carrying a piece of assistant text.
    [[nodiscard]] static nlohmann::json buildContentChunk(
        const std::string& id,
        std::int64_t       created,
        const std::string& model,
        std::string_view   text);

    /// Delta chunk carrying a piece of the model's reasoning (thinking).
    /// Emitted as `delta.reasoning_content`, the shape vLLM / llama.cpp use
    /// for reasoning models so clients can show a "thinking…" indicator
    /// separately from the answer content.
    [[nodiscard]] static nlohmann::json buildReasoningChunk(
        const std::string& id,
        std::int64_t       created,
        const std::string& model,
        std::string_view   reasoning);

    /// Delta chunk carrying one complete, structured tool call — the SSE
    /// counterpart to the blocking path's `message.tool_calls[]` entry.
    /// Emitted whole (name + arguments together) once the streaming
    /// tool-call marker span has closed; no partial-JSON argument streaming
    /// (spec-compliant either way — Bifröst's Anthropic-SSE translator
    /// already knows how to consume a whole-chunk tool call).
    [[nodiscard]] static nlohmann::json buildToolCallChunk(
        const std::string& id,
        std::int64_t       created,
        const std::string& model,
        int                toolCallIndex,
        const std::string& callId,
        const std::string& name,
        const std::string& argumentsJson);

    /// 8.25.9 — a follow-up fragment of an announced streamed tool call:
    /// `delta.tool_calls[{index, function:{arguments: fragment}}]` (no id /
    /// name, OpenAI incremental shape; the concatenation of all fragments is
    /// the call's arguments JSON).
    [[nodiscard]] static nlohmann::json buildToolCallArgsChunk(
        const std::string& id,
        std::int64_t       created,
        const std::string& model,
        int                toolCallIndex,
        const std::string& argumentsFragment);

    /// 8.19.14 part B — chunk carrying per-token logprobs at
    /// `choices[0].logprobs.content` (delta empty; the text was already streamed
    /// as content chunks). `content` is the OpenAI logprobs content array.
    [[nodiscard]] static nlohmann::json buildLogprobsChunk(
        const std::string& id,
        std::int64_t       created,
        const std::string& model,
        nlohmann::json     content);

    /// Terminal chunk with `finish_reason`.
    [[nodiscard]] static nlohmann::json buildFinishChunk(
        const std::string& id,
        std::int64_t       created,
        const std::string& model,
        std::string_view   finishReason);

    /// Terminal `usage` chunk for `stream_options.include_usage`: an otherwise
    /// empty chunk (`choices: []`) carrying the token usage, sent after the
    /// finish chunk and before `data: [DONE]`. Matches the OpenAI shape.
    [[nodiscard]] static nlohmann::json buildUsageChunk(
        const std::string& id,
        std::int64_t       created,
        const std::string& model,
        std::size_t        promptTokens,
        std::size_t        completionTokens,
        std::size_t        cachedTokens = 0);

    /// Format `payload` as one SSE event and push it onto `sink`.
    /// Returns false if the sink refused the write — caller should
    /// treat that as "client disconnected".
    [[nodiscard]] static bool writeSseEvent(httplib::DataSink& sink,
                                            const nlohmann::json& payload);

    /// Named SSE event: `event: <name>\ndata: <json>\n\n`. OpenAI-style
    /// stream consumers ignore named events, so this is a safe place
    /// to publish mimirmind-specific side-channel signals (e.g.
    /// `prefill_done`, `prefill_progress`).
    [[nodiscard]] static bool writeSseNamedEvent(httplib::DataSink& sink,
                                                  std::string_view    name,
                                                  const nlohmann::json& payload);

    /// Final `data: [DONE]\n\n` sentinel.
    [[nodiscard]] static bool writeSseDone(httplib::DataSink& sink);

    /// Index of the first byte of an incomplete UTF-8 codepoint at the
    /// end of `s`, or `s.size()` if the buffer ends on a codepoint
    /// boundary. Used to split a token-stream into "safe-to-emit"
    /// prefix + "buffer for next token" suffix — GPT-2 BPE can put a
    /// multi-byte UTF-8 char across two tokens, and SSE consumers
    /// choke on partial codepoints.
    [[nodiscard]] static std::size_t utf8IncompleteTailStart(const std::string& s);
};

} // namespace mimirmind::server