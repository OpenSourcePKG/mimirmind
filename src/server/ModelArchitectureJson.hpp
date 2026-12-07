// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "model/LlmConfig.hpp"

#include <nlohmann/json.hpp>

#include <string>

namespace mimirmind::server {

/**
 * Shape of a loaded chat model for the admin Model / Net views (8.34.12):
 * sizes only, no weights. Field names follow Hugin's `trace.model` section
 * (d_model, blocks, heads, kv_heads, experts, experts_per_token,
 * block_kinds) so jsNGraph's NetHugin.model() reads either.
 *
 * block_kinds per block: "linear" / "full" for hybrid recurrent models
 * (GatedDeltaNet), "sliding" / "global" for sliding-window patterns, else
 * "full".
 */
class ModelArchitectureJson {
public:
    [[nodiscard]] static nlohmann::json build(const std::string& id, const model::LlmConfig& cfg);
};

} // namespace mimirmind::server
