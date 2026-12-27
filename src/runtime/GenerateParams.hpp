// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "compute/Sampling.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mimirmind::runtime {

/**
 * Sampling + generation knobs. Default is greedy/argmax — sampling.temperature
 * <= 0 keeps the decode loop bit-identical to plain argmax.
 *
 * `stopIds` is an additional list of token ids that terminate the loop
 * (besides the tokenizer's EOS). M7c populates it with chat-template
 * markers like Qwen's `<|im_end|>`.
 */
struct GenerateParams {
    std::size_t                  maxNewTokens{256};
    compute::SamplingParams      sampling{};
    std::vector<std::int32_t>    stopIds{};
    // 5.34.15 — prefix-reuse isolation scope (like vLLM's `cache_salt`): KV
    // computed for one scope is never reused for a request of another scope.
    // Set by the HTTP layer to the owning customer (tenant, else API key);
    // empty only when auth is off.
    std::string                  cacheScope{};
};

} // namespace mimirmind::runtime
