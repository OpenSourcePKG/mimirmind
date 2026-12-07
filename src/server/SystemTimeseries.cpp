// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/SystemTimeseries.hpp"

#include "server/IsoTime.hpp"

#include <algorithm>

namespace mimirmind::server {

namespace {

using json = nlohmann::json;

std::optional<double> toDouble(const std::optional<std::uint64_t>& v) {
    return v ? std::optional<double>{static_cast<double>(*v)} : std::nullopt;
}

/// Rate per second of a cumulative counter between two readings.
std::optional<double> rate(const std::optional<std::uint64_t>& before,
                           const std::optional<std::uint64_t>& after, double seconds) {
    if (!before || !after || seconds <= 0.0 || *after < *before) return std::nullopt;
    return static_cast<double>(*after - *before) / seconds;
}

} // namespace

SystemTimeseries::SystemTimeseries(Source source, Options options, Clock clock)
    : _source{std::move(source)},
      _options{options},
      _clock{std::move(clock)},
      _capacity{static_cast<std::size_t>(std::max<std::int64_t>(
          1, std::chrono::duration_cast<std::chrono::milliseconds>(options.retention).count() /
                 std::max<std::int64_t>(1, options.interval.count())))} {
    _ring.resize(_capacity);
    if (_options.startThread) {
        _running = true;
        _thread  = std::thread(&SystemTimeseries::loop, this);
    }
}

SystemTimeseries::~SystemTimeseries() {
    {
        std::lock_guard lk{_mtx};
        _running = false;
    }
    _cv.notify_all();
    if (_thread.joinable()) _thread.join();
}

std::int64_t SystemTimeseries::nowMs() const {
    if (_clock) return _clock();
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

void SystemTimeseries::sampleNow() {
    // Read the hardware outside the lock — NVML / procfs can take a moment.
    const Raw          raw = _source ? _source() : Raw{};
    const std::int64_t t   = nowMs();

    Sample s;
    s.tMs            = t;
    s.gpuUtilPct     = raw.gpuUtilPct;
    s.gpuTempC       = raw.gpuTempC;
    s.gpuPowerW      = raw.gpuPowerW;
    s.gpuClockMhz    = raw.gpuClockMhz;
    s.vramUsedBytes  = toDouble(raw.vramUsedBytes);
    s.vramTotalBytes = toDouble(raw.vramTotalBytes);
    if (raw.ram) {
        s.ramTotalBytes = static_cast<double>(raw.ram->totalBytes);
        s.ramUsedBytes  = static_cast<double>(raw.ram->totalBytes - std::min(raw.ram->availableBytes,
                                                                             raw.ram->totalBytes));
    }
    s.slotsBusy  = toDouble(raw.slotsBusy);
    s.slotsTotal = toDouble(raw.slotsTotal);

    std::lock_guard lk{_mtx};
    if (_prev) {
        const double dt = static_cast<double>(t - _prevMs) / 1000.0;
        if (raw.cpu && _prev->cpu) s.cpuLoadPct = HostProbe::loadPercent(*_prev->cpu, *raw.cpu);
        s.prefillTokS = rate(_prev->prefillTokensTotal, raw.prefillTokensTotal, dt);
        s.decodeTokS  = rate(_prev->decodeTokensTotal, raw.decodeTokensTotal, dt);
    }
    _prev   = raw;
    _prevMs = t;

    _ring[_head] = s;
    _head        = (_head + 1) % _capacity;
    _size        = std::min(_size + 1, _capacity);
}

void SystemTimeseries::loop() {
    std::unique_lock lk{_mtx};
    while (_running) {
        lk.unlock();
        sampleNow();
        lk.lock();
        _cv.wait_for(lk, _options.interval, [this] { return !_running; });
    }
}

json SystemTimeseries::sampleJson(const std::vector<const Sample*>& bucket) {
    json j{{"t", IsoTime::format(bucket.back()->tMs / 1000)}};
    auto avg = [&](const char* key, std::optional<double> Sample::*field) {
        double      sum = 0.0;
        std::size_t n   = 0;
        for (const Sample* s : bucket) {
            if (const auto& v = s->*field) {
                sum += *v;
                ++n;
            }
        }
        if (n > 0) j[key] = sum / static_cast<double>(n);
    };
    avg("gpu_util_pct",     &Sample::gpuUtilPct);
    avg("gpu_temp_c",       &Sample::gpuTempC);
    avg("gpu_power_w",      &Sample::gpuPowerW);
    avg("gpu_clock_mhz",    &Sample::gpuClockMhz);
    avg("vram_used_bytes",  &Sample::vramUsedBytes);
    avg("vram_total_bytes", &Sample::vramTotalBytes);
    avg("cpu_load_pct",     &Sample::cpuLoadPct);
    avg("ram_used_bytes",   &Sample::ramUsedBytes);
    avg("ram_total_bytes",  &Sample::ramTotalBytes);
    avg("slots_busy",       &Sample::slotsBusy);
    avg("slots_total",      &Sample::slotsTotal);
    avg("prefill_tok_s",    &Sample::prefillTokS);
    avg("decode_tok_s",     &Sample::decodeTokS);
    return j;
}

json SystemTimeseries::toJson(std::int64_t windowSeconds, std::size_t maxPoints) const {
    maxPoints = std::max<std::size_t>(1, maxPoints);
    const std::int64_t since = nowMs() - windowSeconds * 1000;

    std::lock_guard lk{_mtx};
    std::vector<const Sample*> picked;
    picked.reserve(_size);
    for (std::size_t i = 0; i < _size; ++i) {
        const Sample& s = _ring[(_head + _capacity - _size + i) % _capacity];
        if (s.tMs >= since) picked.push_back(&s);
    }

    nlohmann::json samples = nlohmann::json::array();
    const std::size_t per = (picked.size() + maxPoints - 1) / maxPoints;   // ≥ 1 when non-empty
    for (std::size_t i = 0; i < picked.size(); i += per) {
        const std::vector<const Sample*> bucket(
            picked.begin() + static_cast<std::ptrdiff_t>(i),
            picked.begin() + static_cast<std::ptrdiff_t>(std::min(i + per, picked.size())));
        samples.push_back(sampleJson(bucket));
    }
    return nlohmann::json{
        {"interval_ms",        _options.interval.count() * static_cast<std::int64_t>(std::max<std::size_t>(1, per))},
        {"sample_interval_ms", _options.interval.count()},
        {"window_seconds",     windowSeconds},
        {"samples",            std::move(samples)},
    };
}

} // namespace mimirmind::server
