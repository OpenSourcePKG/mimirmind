// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "model/LlmConfig.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mimirmind::server {

/**
 * `GET /v1/admin/models/{id}/settings` (roadmap 8.34.14): the settings a
 * resident chat model runs with right now — context, KV substrate, batching
 * caps, sampling defaults, chat template / tool parser and the engine's
 * MIMIRMIND_* environment flags.
 *
 * Pure JSON shaping over a snapshot the dispatcher takes, so it is testable
 * without an engine. Environment values whose names look like credentials
 * are never part of the snapshot (see `collectEnvFlags`).
 */
class ModelSettingsJson {
public:
    /// Continuous-batching state of the model's serving session.
    struct Serving {
        bool        slab{false};             ///< slab substrate (else paged blocks)
        std::size_t maxBatch{0};
        std::size_t maxContext{0};           ///< per-slot context cap (tokens)
        std::size_t prefillChunk{0};
        std::size_t prefillMaxRows{0};
        std::string kvDtype;                 ///< f32 | fp16 | q8_0 | fp8_e4m3
        std::size_t kvBytesPerToken{0};      ///< slab only, 0 = unknown
        bool        sharedKvPool{false};
        bool        crossSlot{false};
        std::size_t kvBlockSize{0};          ///< paged only
        std::size_t kvUsableBlocks{0};
        std::size_t kvFreeBlocks{0};
    };

    struct Inputs {
        std::string                                      id;
        model::LlmConfig                                 config;
        std::string                                      backend;           ///< arch backend name
        std::size_t                                      maxContextTokens{0};
        std::string                                      engineKvDtype;     ///< single-session KV
        bool                                             servingClass{false};
        std::optional<Serving>                           serving;
        std::vector<std::pair<std::string, std::string>> env;               ///< sorted by name
    };

    [[nodiscard]] static nlohmann::json build(const Inputs& in);

    /// MIMIRMIND_* variables of this process, sorted by name. Names that look
    /// like credentials (KEY, TOKEN, SECRET, PASS, AUTH) are skipped.
    [[nodiscard]] static std::vector<std::pair<std::string, std::string>> collectEnvFlags();

    /// True when an environment variable name looks like it holds a credential.
    [[nodiscard]] static bool looksSecret(const std::string& name);
};

} // namespace mimirmind::server
