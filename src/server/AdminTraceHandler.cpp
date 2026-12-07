// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/AdminTraceHandler.hpp"

#include <utility>

namespace mimirmind::server {

using json = nlohmann::json;

AdminTraceHandler::AdminTraceHandler(bool configured, std::string socketPath, Call call)
    : _configured(configured), _socketPath(std::move(socketPath)), _call(std::move(call)) {}

AdminResponse AdminTraceHandler::fromError(const HuginClient::Error& e) {
    const char* type = "hugin_error";
    switch (e.kind) {
        case HuginClient::ErrorKind::NotConfigured: type = "hugin_not_configured"; break;
        case HuginClient::ErrorKind::Unavailable:   type = "hugin_unavailable"; break;
        case HuginClient::ErrorKind::Busy:          type = "hugin_busy"; break;
        case HuginClient::ErrorKind::Timeout:       type = "hugin_timeout"; break;
        case HuginClient::ErrorKind::Protocol:      type = "hugin_protocol_error"; break;
        case HuginClient::ErrorKind::Tool:          type = "hugin_tool_error"; break;
    }
    return AdminKeyHandler::error(HuginClient::httpStatus(e.kind), type, e.message);
}

AdminResponse AdminTraceHandler::status() {
    json out{{"configured", _configured}, {"reachable", false}, {"busy", false}};
    if (!_configured) {
        return {200, out};
    }
    out["socket"] = _socketPath;
    const auto r = _call("engine_status", json::object());
    if (r) {
        out["reachable"] = true;
        out["daemon"]    = *r;
    } else if (r.error().kind == HuginClient::ErrorKind::Busy) {
        out["reachable"] = true;   // a trace is running right now
        out["busy"]      = true;
    } else {
        out["error"] = r.error().message;
    }
    return {200, out};
}

AdminResponse AdminTraceHandler::trace(const std::string& body) {
    const json in = json::parse(body, nullptr, false);
    if (!in.is_object()) {
        return AdminKeyHandler::error(400, "invalid_request_error", "body must be a JSON object");
    }
    // Either text, or token ids (Net view's step-by-step answer: the previous
    // step's input ids plus the token it predicted).
    const bool hasTokens = in.contains("tokens");
    if (hasTokens) {
        const auto& t = in["tokens"];
        if (!t.is_array() || t.empty() || t.size() > kMaxTokens) {
            return AdminKeyHandler::error(400, "invalid_request_error",
                                          "tokens must be 1.." + std::to_string(kMaxTokens) + " token ids", "tokens");
        }
        for (const auto& v : t) {
            if (!v.is_number_integer() || v.get<std::int64_t>() < 0 || v.get<std::int64_t>() > 0x7fffffff) {
                return AdminKeyHandler::error(400, "invalid_request_error", "tokens must be token ids", "tokens");
            }
        }
    } else if (!in.contains("text") || !in["text"].is_string() || in["text"].get<std::string>().empty()) {
        return AdminKeyHandler::error(400, "invalid_request_error", "text is required", "text");
    }
    const auto text = in.contains("text") && in["text"].is_string() ? in["text"].get<std::string>() : std::string{};
    if (text.size() > kMaxTextChars) {
        return AdminKeyHandler::error(400, "invalid_request_error",
                                      "text is limited to " + std::to_string(kMaxTextChars) + " bytes", "text");
    }
    json args{{"values", true}, {"attention", true}};
    if (hasTokens) {
        args["tokens"] = in["tokens"];
    } else {
        args["text"] = text;
    }
    if (in.contains("position")) {
        if (!in["position"].is_number_integer()) {
            return AdminKeyHandler::error(400, "invalid_request_error", "position must be an integer", "position");
        }
        args["position"] = in["position"];
    }
    if (in.contains("top_k")) {
        if (!in["top_k"].is_number_integer() || in["top_k"].get<int>() < 1 || in["top_k"].get<int>() > 20) {
            return AdminKeyHandler::error(400, "invalid_request_error", "top_k must be 1..20", "top_k");
        }
        args["top_k"] = in["top_k"];
    }
    if (in.contains("attention")) {
        if (!in["attention"].is_boolean()) {
            return AdminKeyHandler::error(400, "invalid_request_error", "attention must be a boolean", "attention");
        }
        args["attention"] = in["attention"];
    }
    if (in.contains("chat")) {
        if (!in["chat"].is_boolean()) {
            return AdminKeyHandler::error(400, "invalid_request_error", "chat must be a boolean", "chat");
        }
        args["chat"] = in["chat"];
    }
    if (!_configured) {
        return fromError({HuginClient::ErrorKind::NotConfigured,
                          "Hugin is not configured (server.admin.hugin.socket)"});
    }
    auto r = _call("trace", args);
    if (!r) {
        return fromError(r.error());
    }
    json out = std::move(*r);
    if (out.is_object() && !out.contains("prompt") && !text.empty()) {
        out["prompt"] = text;
    }
    return {200, std::move(out)};
}

} // namespace mimirmind::server
