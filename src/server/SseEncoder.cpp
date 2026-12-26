// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/SseEncoder.hpp"

#include <string>

namespace mimirmind::server {

using nlohmann::json;

json SseEncoder::streamChunkSkeleton(const std::string& id,
                                     std::int64_t       created,
                                     const std::string& model) {
    return json{
        {"id",      id},
        {"object",  "chat.completion.chunk"},
        {"created", created},
        {"model",   model},
    };
}

json SseEncoder::buildRoleChunk(const std::string& id, std::int64_t created,
                                 const std::string& model) {
    json out = streamChunkSkeleton(id, created, model);
    out["choices"] = json::array({
        json{
            {"index",         0},
            {"delta",         json{{"role", "assistant"}, {"refusal", nullptr}}},
            {"finish_reason", nullptr},
        },
    });
    return out;
}

json SseEncoder::buildContentChunk(const std::string& id, std::int64_t created,
                                    const std::string& model, std::string_view text) {
    json out = streamChunkSkeleton(id, created, model);
    out["choices"] = json::array({
        json{
            {"index",         0},
            {"delta",         json{{"content", std::string{text}}}},
            {"finish_reason", nullptr},
        },
    });
    return out;
}

json SseEncoder::buildLogprobsChunk(const std::string& id, std::int64_t created,
                                    const std::string& model, json content) {
    json out = streamChunkSkeleton(id, created, model);
    out["choices"] = json::array({
        json{
            {"index",         0},
            {"delta",         json::object()},
            {"logprobs",      json{{"content", std::move(content)}}},
            {"finish_reason", nullptr},
        },
    });
    return out;
}

json SseEncoder::buildReasoningChunk(const std::string& id, std::int64_t created,
                                     const std::string& model,
                                     std::string_view reasoning) {
    json out = streamChunkSkeleton(id, created, model);
    out["choices"] = json::array({
        json{
            {"index",         0},
            {"delta",         json{{"reasoning_content", std::string{reasoning}}}},
            {"finish_reason", nullptr},
        },
    });
    return out;
}

json SseEncoder::buildToolCallChunk(const std::string& id, std::int64_t created,
                                     const std::string& model, int toolCallIndex,
                                     const std::string& callId,
                                     const std::string& name,
                                     const std::string& argumentsJson) {
    json out = streamChunkSkeleton(id, created, model);
    out["choices"] = json::array({
        json{
            {"index", 0},
            {"delta", json{
                {"tool_calls", json::array({
                    json{
                        {"index", toolCallIndex},
                        {"id",    callId},
                        {"type",  "function"},
                        {"function", {
                            {"name",      name},
                            {"arguments", argumentsJson},
                        }},
                    },
                })},
            }},
            {"finish_reason", nullptr},
        },
    });
    return out;
}

json SseEncoder::buildToolCallArgsChunk(const std::string& id, std::int64_t created,
                                         const std::string& model, int toolCallIndex,
                                         const std::string& argumentsFragment) {
    json out = streamChunkSkeleton(id, created, model);
    out["choices"] = json::array({
        json{
            {"index", 0},
            {"delta", json{
                {"tool_calls", json::array({
                    json{
                        {"index", toolCallIndex},
                        {"function", {{"arguments", argumentsFragment}}},
                    },
                })},
            }},
            {"finish_reason", nullptr},
        },
    });
    return out;
}

json SseEncoder::buildFinishChunk(const std::string& id, std::int64_t created,
                                   const std::string& model, std::string_view finishReason) {
    json out = streamChunkSkeleton(id, created, model);
    out["choices"] = json::array({
        json{
            {"index",         0},
            {"delta",         json::object()},
            {"finish_reason", std::string{finishReason}},
        },
    });
    return out;
}

json SseEncoder::buildUsageChunk(const std::string& id, std::int64_t created,
                                  const std::string& model,
                                  std::size_t promptTokens,
                                  std::size_t completionTokens,
                                  std::size_t cachedTokens) {
    json out = streamChunkSkeleton(id, created, model);
    // OpenAI's include_usage terminal chunk carries an EMPTY choices array
    // (the finish chunk already delivered the final choice) plus usage.
    out["choices"] = json::array();
    out["usage"]   = json{
        {"prompt_tokens",     promptTokens},
        {"completion_tokens", completionTokens},
        {"total_tokens",      promptTokens + completionTokens},
        // OpenAI/vLLM-compatible prefix-cache visibility (0 on a full cold prefill).
        {"prompt_tokens_details", json{{"cached_tokens", cachedTokens}}},
    };
    return out;
}

bool SseEncoder::writeSseEvent(httplib::DataSink& sink, const json& payload) {
    // Payloads carry model-derived text; an invalid UTF-8 byte must not
    // make dump() throw out of the chunked-content provider (the stream
    // then dies after the role chunk with no finish_reason — 8.19.10).
    const std::string line =
        "data: " +
        payload.dump(-1, ' ', false, json::error_handler_t::replace) +
        "\n\n";
    return sink.write(line.data(), line.size());
}

bool SseEncoder::writeSseNamedEvent(httplib::DataSink&     sink,
                                     std::string_view       name,
                                     const json&            payload) {
    std::string line;
    const std::string data =
        payload.dump(-1, ' ', false, json::error_handler_t::replace);
    line.reserve(name.size() + data.size() + 16);
    line.append("event: ").append(name).append("\n");
    line.append("data: ").append(data).append("\n\n");
    return sink.write(line.data(), line.size());
}

bool SseEncoder::writeSseDone(httplib::DataSink& sink) {
    static constexpr std::string_view kDone = "data: [DONE]\n\n";
    return sink.write(kDone.data(), kDone.size());
}

std::size_t SseEncoder::utf8IncompleteTailStart(const std::string& s) {
    if (s.empty()) return 0;

    // Walk back over continuation bytes (10xxxxxx). Max 3 trailing
    // continuations are legal in UTF-8 (4-byte codepoint).
    std::size_t i        = s.size();
    std::size_t contSeen = 0;
    while (i > 0 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80
                 && contSeen < 3) {
        --i;
        ++contSeen;
    }
    if (i == 0) {
        // Pathological: buffer is all continuation bytes. Emit and let
        // the receiver deal with it — we can't keep buffering forever.
        return s.size();
    }

    const auto lead = static_cast<unsigned char>(s[i - 1]);
    std::size_t expectedCont;
    if      ((lead & 0x80) == 0)    expectedCont = 0;  // ASCII
    else if ((lead & 0xE0) == 0xC0) expectedCont = 1;
    else if ((lead & 0xF0) == 0xE0) expectedCont = 2;
    else if ((lead & 0xF8) == 0xF0) expectedCont = 3;
    else                            return s.size();   // malformed lead

    if (contSeen >= expectedCont) {
        return s.size();        // last codepoint is complete
    }
    return i - 1;               // last codepoint starts here and is partial
}

} // namespace mimirmind::server