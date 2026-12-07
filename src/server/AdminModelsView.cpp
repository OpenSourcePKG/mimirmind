// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/AdminModelsView.hpp"

#include "server/IsoTime.hpp"

namespace mimirmind::server {

namespace {

using json = nlohmann::json;

/// Tasks whose engines report no memory snapshot but are resident from boot.
bool alwaysResident(const std::string& task) {
    return task == "transcribe" || task == "speak" || task == "systemone";
}

} // namespace

json AdminModelsView::build(const Inputs& in) {
    std::unordered_map<std::string, const ResidentModelMemory*> mem;
    for (const auto& r : in.resident) mem.emplace(r.id, &r);

    json        models       = json::array();
    std::size_t loaded       = 0;
    std::size_t totalWeights = 0;
    for (const ServedModel& m : in.served) {
        const auto  it  = mem.find(m.id);
        const auto* r   = it == mem.end() ? nullptr : it->second;
        const bool  res = r != nullptr || alwaysResident(m.task);

        json j{
            {"id",             m.id},
            {"title",          m.title.empty() ? m.id : m.title},
            {"task",           m.task},
            {"default",        m.task == "chat" && m.id == in.defaultId},
            {"loaded",         res},
            {"context_tokens", m.contextTokens > 0 ? json(m.contextTokens) : json(nullptr)},
            {"weights_bytes",  r != nullptr ? json(r->weightBytes) : json(nullptr)},
            {"kv_resident_bytes",
             r != nullptr && r->servingActive ? json(r->kvResidentBytes) : json(nullptr)},
            {"serving_active", r != nullptr && r->servingActive},
            {"running_requests",    0},
            {"requests_since_boot", 0},
        };
        if (m.task == "chat") {
            if (const auto a = in.activity.find(m.id); a != in.activity.end()) {
                j["running_requests"]    = a->second.running;
                j["requests_since_boot"] = a->second.requestsSinceBoot;
            }
        }
        if (res) ++loaded;
        if (r != nullptr) totalWeights += r->weightBytes;
        models.push_back(std::move(j));
    }

    return json{
        {"started_at",    IsoTime::format(in.startedAt)},
        {"pool_mode",     in.poolMode},
        {"default_model", in.defaultId.empty() ? json(nullptr) : json(in.defaultId)},
        {"loaded_count",  loaded},
        {"weights_bytes", totalWeights},
        {"models",        std::move(models)},
    };
}

} // namespace mimirmind::server
