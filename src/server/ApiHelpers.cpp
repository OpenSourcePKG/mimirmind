// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/ApiHelpers.hpp"

#include <chrono>
#include <random>

namespace mimirmind::server {

using nlohmann::json;

namespace {

/// `prefix` + 24 random alphanumerics.
std::string randomId(std::string_view prefix) {
    // thread_local: chat requests to different models run on parallel
    // dispatcher threads (per-target mutex), so a shared PRNG would be a
    // data race on its internal state and could hand out duplicate ids.
    thread_local std::mt19937_64 rng{std::random_device{}()};
    static constexpr char kAlpha[] =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string out{prefix};
    out.reserve(out.size() + 24);
    std::uniform_int_distribution<std::size_t> d{0, sizeof(kAlpha) - 2};
    for (int i = 0; i < 24; ++i) {
        out.push_back(kAlpha[d(rng)]);
    }
    return out;
}

} // namespace

std::string makeRequestId() {
    return randomId("chatcmpl-");
}

std::string makeToolCallId() {
    return randomId("call_");
}

std::int64_t unixNow() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

void sendJson(httplib::Response& res, int status, const json& body) {
    res.status = status;
    res.set_content(body.dump(), "application/json");
}

void sendError(httplib::Response& res, int status,
               std::string_view type, std::string_view message,
               std::string_view param) {
    json body = {
        {"error", {
            {"message", std::string{message}},
            {"type",    std::string{type}},
            {"param",   param.empty() ? json(nullptr)
                                      : json(std::string{param})},
            {"code",    nullptr},
        }},
    };
    sendJson(res, status, body);
}

} // namespace mimirmind::server