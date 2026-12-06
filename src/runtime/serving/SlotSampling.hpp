// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "compute/Sampling.hpp"
#include "runtime/TokenLogprobs.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace mimirmind::model { class ToolCallConstraint; }

namespace mimirmind::runtime::serving {

/**
 * Per-slot token selection state of a serving substrate (8.19.5 sampling,
 * M7f penalty history, 8.19.13.2 tool-call grammar, 8.19.14 logprobs).
 *
 * Both serving substrates own one: the qwen35moe paged pool and the L0-slab
 * path (Kolibri-1, Gemma 4), which decoded greedy-only before because it had
 * nowhere to keep this state. `select()` is the one place that turns a slot's
 * host logits row into its next token. temperature <= 0 with neutral
 * penalties takes the sampler's plain-argmax fast path, so greedy requests
 * stay bit-identical to a host argmax scan.
 */
class SlotSampling {
public:
    /// Size for `maxBatch` slots, all greedy, no history, no constraint.
    void reset(std::size_t maxBatch);

    [[nodiscard]] std::size_t size() const noexcept { return _params.size(); }

    /// Admit a request into `slot`: its sampling params (with the model's
    /// final-logit softcap overlaid), a reseeded sampler, and the prompt tail
    /// as the initial penalty history. Out-of-range slots are ignored.
    void configure(std::size_t                    slot,
                   const compute::SamplingParams& params,
                   float                          finalLogitSoftcap,
                   std::span<const std::int32_t>  promptTail);

    /// Install (or clear with nullptr) `slot`'s tool-call grammar constraint.
    void setConstraint(std::size_t slot,
                       std::shared_ptr<model::ToolCallConstraint> constraint);

    [[nodiscard]] const compute::SamplingParams& params(std::size_t slot) const {
        return _params[slot];
    }

    /// True when `slot` can take a device-side plain argmax: greedy, no active
    /// penalties, no logprobs request. (A grammar constraint is checked by the
    /// caller where it applies.)
    [[nodiscard]] bool plainArgmax(std::size_t slot) const;

    /// Pick `slot`'s next token from its logits row. Masks the row in place
    /// for an active grammar constraint, samples, records the token in the
    /// penalty history and the constraint, and fills `outLp` from the raw
    /// row when the slot requested logprobs and `outLp` is non-null.
    [[nodiscard]] std::int32_t select(std::size_t           slot,
                                      std::span<float>      row,
                                      runtime::TokenLogprobs* outLp);

    /// 5.21.31 — exchange the whole sampling state (params, sampler RNG,
    /// grammar constraint, penalty history) of two slots, so a live request
    /// keeps its stream when the batcher moves it to another slot.
    void swapSlots(std::size_t a, std::size_t b);

private:
    // The sampler only reads the `penaltyWindow` tail of the history.
    static constexpr std::size_t kRecentCap = 512;

    void pushRecent(std::size_t slot, std::int32_t token);

    std::vector<compute::SamplingParams>                    _params;
    std::vector<compute::Sampler>                           _samplers;
    std::vector<std::shared_ptr<model::ToolCallConstraint>> _constraints;
    std::vector<std::vector<std::int32_t>>                  _recent;
    std::vector<float>                                      _rawRow;   // logprobs snapshot
};

/// Log-softmax capture for one row (8.19.14): the chosen token's logprob and
/// the top-`topN` alternatives. Call on the RAW (unmasked) row.
[[nodiscard]] runtime::TokenLogprobs captureLogprobs(const float* row,
                                                     std::size_t  vocab,
                                                     std::int32_t chosen,
                                                     int          topN);

} // namespace mimirmind::runtime::serving
