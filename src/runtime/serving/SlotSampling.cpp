// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "runtime/serving/SlotSampling.hpp"

#include "model/ToolCallConstraint.hpp"

#include <algorithm>
#include <cmath>

namespace mimirmind::runtime::serving {

void SlotSampling::reset(std::size_t maxBatch) {
    _params.assign(maxBatch, compute::SamplingParams{});
    _samplers = std::vector<compute::Sampler>(maxBatch);
    _constraints.assign(maxBatch, nullptr);
    _recent.assign(maxBatch, {});
}

void SlotSampling::swapSlots(std::size_t a, std::size_t b) {
    if (a == b || a >= _params.size() || b >= _params.size()) {
        return;
    }
    std::swap(_params[a], _params[b]);
    std::swap(_samplers[a], _samplers[b]);
    std::swap(_constraints[a], _constraints[b]);
    std::swap(_recent[a], _recent[b]);
}

void SlotSampling::configure(std::size_t                    slot,
                             const compute::SamplingParams& params,
                             float                          finalLogitSoftcap,
                             std::span<const std::int32_t>  promptTail) {
    if (slot >= _params.size()) {
        return;
    }
    _params[slot] = params;
    // Softcap runs before penalties/temperature in the sampler, exactly like
    // the single-session lmHeadSample path.
    _params[slot].finalLogitSoftcap = finalLogitSoftcap;
    // seed == 0 => Sampler::reseed(0) draws from std::random_device, so
    // unseeded requests genuinely vary run to run.
    _samplers[slot].reseed(params.seed);
    auto& r = _recent[slot];
    const std::size_t keep = std::min(promptTail.size(), kRecentCap / 2);
    r.assign(promptTail.end() - static_cast<std::ptrdiff_t>(keep), promptTail.end());
}

void SlotSampling::setConstraint(std::size_t slot,
                                 std::shared_ptr<model::ToolCallConstraint> constraint) {
    if (slot >= _constraints.size()) {
        return;
    }
    if (constraint) {
        constraint->reset();
    }
    _constraints[slot] = std::move(constraint);
}

bool SlotSampling::plainArgmax(std::size_t slot) const {
    const auto& p = _params[slot];
    const bool penalties = p.penaltyWindow > 0
        && (p.repetitionPenalty != 1.0F || p.frequencyPenalty != 0.0F
            || p.presencePenalty != 0.0F)
        && !_recent[slot].empty();
    return p.temperature <= 0.0F && !penalties && p.logprobsTopN < 0;
}

std::int32_t SlotSampling::select(std::size_t             slot,
                                  std::span<float>        row,
                                  runtime::TokenLogprobs* outLp) {
    const int lpN = _params[slot].logprobsTopN;
    const bool wantLp = lpN >= 0 && outLp != nullptr;
    // Snapshot the RAW row before masking so logprobs reflect the model's own
    // distribution, not the grammar-constrained head.
    if (wantLp) {
        _rawRow.assign(row.begin(), row.end());
    }
    auto& constraint = _constraints[slot];
    if (constraint && constraint->active()) {
        constraint->maskLogits(row.data(), row.size());
    }
    const std::int32_t token = _samplers[slot].sample(
        std::span<const float>(row.data(), row.size()),
        std::span<const std::int32_t>(_recent[slot]), _params[slot]);
    pushRecent(slot, token);
    if (constraint && constraint->active()) {
        constraint->advance(token);
    }
    if (wantLp) {
        *outLp = captureLogprobs(_rawRow.data(), _rawRow.size(), token, lpN);
    }
    return token;
}

void SlotSampling::pushRecent(std::size_t slot, std::int32_t token) {
    // Trim in bulk (halve at the cap) so the erase cost amortises to O(1).
    auto& r = _recent[slot];
    if (r.size() >= kRecentCap) {
        r.erase(r.begin(), r.begin() + static_cast<std::ptrdiff_t>(kRecentCap / 2));
    }
    r.push_back(token);
}

runtime::TokenLogprobs captureLogprobs(const float* row, std::size_t vocab,
                                       std::int32_t chosen, int topN) {
    runtime::TokenLogprobs out;
    if (row == nullptr || vocab == 0) {
        return out;
    }
    float mx = row[0];
    for (std::size_t i = 1; i < vocab; ++i) {
        if (row[i] > mx) {
            mx = row[i];
        }
    }
    double se = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) {
        se += std::exp(static_cast<double>(row[i] - mx));
    }
    const double lse = static_cast<double>(mx) + std::log(se);   // logsumexp
    out.captured = true;
    out.token    = chosen;
    out.logprob  = (chosen >= 0 && static_cast<std::size_t>(chosen) < vocab)
        ? static_cast<float>(static_cast<double>(row[chosen]) - lse)
        : 0.0F;
    const int k = std::max(0, topN);
    if (k > 0) {
        const std::size_t kk = std::min<std::size_t>(static_cast<std::size_t>(k), vocab);
        std::vector<std::int32_t> idx(vocab);
        for (std::size_t i = 0; i < vocab; ++i) {
            idx[i] = static_cast<std::int32_t>(i);
        }
        std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(kk),
                          idx.end(),
                          [&](std::int32_t a, std::int32_t b) { return row[a] > row[b]; });
        out.top.reserve(kk);
        for (std::size_t i = 0; i < kk; ++i) {
            out.top.push_back(
                {idx[i], static_cast<float>(static_cast<double>(row[idx[i]]) - lse)});
        }
    }
    return out;
}

} // namespace mimirmind::runtime::serving
