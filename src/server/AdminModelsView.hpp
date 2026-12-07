// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "server/ModelProvider.hpp"   // ResidentModelMemory
#include "server/SessionTracker.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mimirmind::server {

/**
 * `GET /v1/admin/models` (roadmap 8.34.10): which models this engine serves
 * and which of them are loaded right now.
 *
 * Joins three sources by model id:
 *  - the served model list (every task: chat, embed, rerank, decide, …) —
 *    the same set `/v1/models` lists;
 *  - the resident memory snapshot (weights + paged KV per loaded engine);
 *  - chat activity per model (running now / started since boot).
 *
 * A model is `loaded` when it is resident. In pool (model-switch) mode a
 * chat model that is not materialized is listed with `loaded:false`.
 * Tasks without a memory snapshot (transcribe, speak, systemone) are loaded
 * at boot and stay resident, so they count as loaded with unknown weights.
 */
class AdminModelsView {
public:
    struct ServedModel {
        std::string id;
        std::string title;
        std::string task;          ///< chat | embed | rerank | decide | systemone | transcribe | speak
        std::size_t contextTokens{0};   ///< 0 = unknown
    };

    struct Inputs {
        std::vector<ServedModel>                                     served;
        std::vector<ResidentModelMemory>                             resident;
        std::unordered_map<std::string, SessionTracker::ModelActivity> activity;
        std::string                                                  defaultId;
        bool                                                         poolMode{false};
        std::int64_t                                                 startedAt{0};   ///< unix s
    };

    [[nodiscard]] static nlohmann::json build(const Inputs& in);
};

} // namespace mimirmind::server
