// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/RequestTracker.hpp"

#ifdef MIMIRMIND_HAVE_CUDA
#include "runtime/thermal/NvmlTelemetry.hpp"
#endif

namespace mimirmind::server {

using nlohmann::json;

std::optional<double> RequestTracker::gpuEnergyJoulesNow() {
#ifdef MIMIRMIND_HAVE_CUDA
    const auto s = runtime::thermal::nvmlTelemetry().sample();
    if (s.total_energy_mj.has_value()) {
        return static_cast<double>(*s.total_energy_mj) / 1000.0;
    }
#endif
    return std::nullopt;
}

void RequestTracker::begin(std::string id, std::size_t promptTokens,
                             std::size_t maxNew, bool streaming) {
    std::lock_guard<std::mutex> lk{_mutex};
    CurrentRequest r;
    r.request_id       = id;
    r.started_at       = std::chrono::steady_clock::now();
    r.prompt_tokens    = promptTokens;
    r.max_new_tokens   = maxNew;
    r.streaming        = streaming;
    r.started_energy_j = gpuEnergyJoulesNow();
    _requests[std::move(id)] = std::move(r);
}

void RequestTracker::end(const std::string& id) noexcept {
    std::lock_guard<std::mutex> lk{_mutex};
    _requests.erase(id);
}

void RequestTracker::updatePrefillProgress(const std::string& id,
                                            std::size_t blocksDone,
                                            std::size_t blocksTotal,
                                            double      elapsedMs) {
    std::lock_guard<std::mutex> lk{_mutex};
    auto it = _requests.find(id);
    if (it == _requests.end()) return;
    it->second.prefill_blocks_done  = blocksDone;
    it->second.prefill_blocks_total = blocksTotal;
    it->second.prefill_elapsed_ms   = elapsedMs;
}

void RequestTracker::markPrefillDone(const std::string& id) {
    std::lock_guard<std::mutex> lk{_mutex};
    auto it = _requests.find(id);
    if (it == _requests.end()) return;
    if (!it->second.prefill_done) _prefillTokensTotal += it->second.prompt_tokens;
    it->second.prefill_done = true;
}

void RequestTracker::incrementDecodeTokens(const std::string& id) {
    std::lock_guard<std::mutex> lk{_mutex};
    auto it = _requests.find(id);
    if (it == _requests.end()) return;
    // Paths without a prefill-done callback: the first decoded token proves
    // the prefill finished (8.34.7 prefill throughput counter).
    if (!it->second.prefill_done) {
        it->second.prefill_done = true;
        _prefillTokensTotal += it->second.prompt_tokens;
    }
    ++it->second.decode_tokens_emitted;
    ++_decodeTokensTotal;
}

RequestTracker::TokenCounters RequestTracker::tokenCounters() const {
    std::lock_guard<std::mutex> lk{_mutex};
    return TokenCounters{_prefillTokensTotal, _decodeTokensTotal};
}

json RequestTracker::requestJson(const CurrentRequest& r,
                                 std::optional<double>  nowEnergyJ) {
    const double elapsedMs =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - r.started_at).count();
    json j{
        {"request_id",      r.request_id},
        {"streaming",       r.streaming},
        {"elapsed_ms",      elapsedMs},
        {"prompt_tokens",   r.prompt_tokens},
        {"prefill", {
            {"blocks_done",  r.prefill_blocks_done},
            {"blocks_total", r.prefill_blocks_total},
            {"elapsed_ms",   r.prefill_elapsed_ms},
            {"done",         r.prefill_done},
        }},
        {"decode", {
            {"tokens_emitted", r.decode_tokens_emitted},
            {"max_new_tokens", r.max_new_tokens},
        }},
    };
    // 5.17: energy consumed by this request so far (GPU joules), when the NVML
    // energy counter is available. Non-negative; monotonic counter, wrap-free
    // at any sane request length.
    if (r.started_energy_j.has_value() && nowEnergyJ.has_value()) {
        j["energy_joules"] = *nowEnergyJ - *r.started_energy_j;
    }
    return j;
}

json RequestTracker::buildStatusBlock() const {
    // Sample the GPU energy counter once for the whole block (outside the lock
    // — the NVML read is independent of the request map).
    const std::optional<double> nowEnergyJ = gpuEnergyJoulesNow();

    std::lock_guard<std::mutex> lk{_mutex};
    if (_requests.empty()) {
        return json{{"active", false}};
    }

    // Deterministic ordering by admission time so the single-tenant
    // mirror (and the array) are stable across polls rather than at the
    // mercy of unordered_map bucket order.
    const CurrentRequest* oldest = nullptr;
    json requests = json::array();
    for (const auto& [id, r] : _requests) {
        requests.push_back(requestJson(r, nowEnergyJ));
        if (oldest == nullptr || r.started_at < oldest->started_at) {
            oldest = &r;
        }
    }

    // Mirror the oldest active request's fields at the top level so the
    // pre-multi-tenant `current_request.request_id` contract keeps
    // working; `requests[]` carries the full concurrent set.
    json out = requestJson(*oldest, nowEnergyJ);
    out["active"]   = true;
    out["count"]    = _requests.size();
    out["requests"] = std::move(requests);
    return out;
}

} // namespace mimirmind::server