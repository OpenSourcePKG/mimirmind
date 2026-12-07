// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "server/HostProbe.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace mimirmind::server {

/**
 * Rolling system-load history for the admin UI (roadmap 8.34.7; the data
 * layer Heimdall 8.3 builds on).
 *
 * A background thread calls the injected `Source` every `interval` and turns
 * the raw reading into a sample: gauges are copied, cumulative counters (CPU
 * jiffies, prefill/decode tokens) become rates against the previous reading.
 * Samples live in a fixed ring (default 24 h at 5 s = 17 280 entries, about
 * 2 MB). In memory only — a restart starts a fresh history.
 *
 * The source is composed by ApiServer (NVML, procfs, batcher, request
 * tracker), so this class has no hardware dependency and is unit-testable
 * via `sampleNow()` without the thread.
 */
class SystemTimeseries {
public:
    /// One raw reading; every field is optional (missing hardware → absent).
    struct Raw {
        std::optional<double>              gpuUtilPct;
        std::optional<double>              gpuTempC;
        std::optional<double>              gpuPowerW;
        std::optional<double>              gpuClockMhz;
        std::optional<std::uint64_t>       vramUsedBytes;
        std::optional<std::uint64_t>       vramTotalBytes;
        std::optional<HostProbe::CpuTimes> cpu;
        std::optional<HostProbe::MemInfo>  ram;
        std::optional<std::uint64_t>       slotsBusy;
        std::optional<std::uint64_t>       slotsTotal;
        std::optional<std::uint64_t>       prefillTokensTotal;
        std::optional<std::uint64_t>       decodeTokensTotal;
    };
    using Source = std::function<Raw()>;
    using Clock  = std::function<std::int64_t()>;   // unix milliseconds

    struct Options {
        std::chrono::milliseconds interval{5000};
        std::chrono::seconds      retention{24 * 3600};
        bool                      startThread{true};
    };

    SystemTimeseries(Source source, Options options, Clock clock = {});
    ~SystemTimeseries();

    SystemTimeseries(const SystemTimeseries&)            = delete;
    SystemTimeseries& operator=(const SystemTimeseries&) = delete;

    /// Take one sample now (the thread calls this; tests call it directly).
    void sampleNow();

    /// `GET /v1/admin/system/timeseries`: samples of the last `windowSeconds`
    /// (oldest first), averaged into at most `maxPoints` buckets.
    [[nodiscard]] nlohmann::json toJson(std::int64_t windowSeconds, std::size_t maxPoints) const;

    [[nodiscard]] std::size_t capacity() const noexcept { return _capacity; }

private:
    struct Sample {
        std::int64_t          tMs{0};
        std::optional<double> gpuUtilPct, gpuTempC, gpuPowerW, gpuClockMhz;
        std::optional<double> vramUsedBytes, vramTotalBytes;
        std::optional<double> cpuLoadPct;
        std::optional<double> ramUsedBytes, ramTotalBytes;
        std::optional<double> slotsBusy, slotsTotal;
        std::optional<double> prefillTokS, decodeTokS;
    };

    [[nodiscard]] std::int64_t nowMs() const;
    void loop();
    [[nodiscard]] static nlohmann::json sampleJson(const std::vector<const Sample*>& bucket);

    Source                    _source;
    Options                   _options;
    Clock                     _clock;
    std::size_t               _capacity;

    mutable std::mutex        _mtx;
    std::vector<Sample>       _ring;
    std::size_t               _head{0};    ///< next write position
    std::size_t               _size{0};
    std::optional<Raw>        _prev;
    std::int64_t              _prevMs{0};

    bool                      _running{false};
    std::condition_variable   _cv;
    std::thread               _thread;
};

} // namespace mimirmind::server
