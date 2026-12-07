// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/ModelArchitectureJson.hpp"

namespace mimirmind::server {

using json = nlohmann::json;

json ModelArchitectureJson::build(const std::string& id, const model::LlmConfig& cfg) {
    json kinds = json::array();
    for (std::uint32_t b = 0; b < cfg.blockCount; ++b) {
        if (cfg.isHybridRecurrent()) {
            kinds.push_back(cfg.isRecurrentLayer(b) ? "linear" : "full");
        } else if (b < cfg.slidingWindowPattern.size()) {
            kinds.push_back(cfg.slidingWindowPattern[b] ? "sliding" : "global");
        } else {
            kinds.push_back("full");
        }
    }
    json out{{"id", id},
             {"architecture", cfg.architecture},
             {"d_model", cfg.embeddingLength},
             {"blocks", cfg.blockCount},
             {"heads", cfg.headCount},
             {"kv_heads", cfg.headCountKv},
             {"head_dim", cfg.headDim()},
             {"ffn", cfg.feedForwardLength},
             {"context", cfg.contextLength},
             {"experts", cfg.expertCount},
             {"experts_per_token", cfg.expertUsedCount},
             {"expert_ffn", cfg.expertFeedForwardLength},
             {"shared_expert_ffn", cfg.expertSharedFeedForwardLength},
             {"sliding_window", cfg.slidingWindow},
             {"block_kinds", std::move(kinds)}};
    if (!cfg.headCountKvPerLayer.empty()) {
        out["kv_heads_per_block"] = cfg.headCountKvPerLayer;
    }
    return out;
}

} // namespace mimirmind::server
