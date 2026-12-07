// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/SystemSampleSource.hpp"

#include "runtime/serving/ContinuousBatcher.hpp"
#include "server/HostProbe.hpp"
#include "server/RequestTracker.hpp"

#ifdef MIMIRMIND_HAVE_CUDA
#include "runtime/thermal/NvmlTelemetry.hpp"
#endif

namespace mimirmind::server {

SystemSampleSource::SystemSampleSource(const RequestTracker&                      tracker,
                                       const runtime::serving::ContinuousBatcher* batcher)
    : _tracker{tracker}, _batcher{batcher} {}

SystemTimeseries::Raw SystemSampleSource::operator()() const {
    SystemTimeseries::Raw r;

#ifdef MIMIRMIND_HAVE_CUDA
    const auto g = runtime::thermal::nvmlTelemetry().sample();
    if (g.gpu_util_pct) r.gpuUtilPct = static_cast<double>(*g.gpu_util_pct);
    r.gpuTempC  = g.temp_c;
    r.gpuPowerW = g.power_w;
    if (g.sm_clock_mhz) r.gpuClockMhz = static_cast<double>(*g.sm_clock_mhz);
    if (g.mem_used_mib) r.vramUsedBytes = *g.mem_used_mib * 1024ULL * 1024ULL;
    if (g.mem_total_mib) r.vramTotalBytes = *g.mem_total_mib * 1024ULL * 1024ULL;
#endif

    r.cpu = HostProbe::readCpu();
    r.ram = HostProbe::readMemory();

    if (_batcher != nullptr) {
        r.slotsBusy  = _batcher->inflight();
        r.slotsTotal = _batcher->maxInflight();
    }

    const auto tokens       = _tracker.tokenCounters();
    r.prefillTokensTotal    = tokens.prefillTokens;
    r.decodeTokensTotal     = tokens.decodeTokens;
    return r;
}

} // namespace mimirmind::server
