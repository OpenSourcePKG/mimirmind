// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "server/SystemTimeseries.hpp"

namespace mimirmind::runtime::serving {
class ContinuousBatcher;
}

namespace mimirmind::server {

class RequestTracker;

/**
 * Composes one SystemTimeseries::Raw reading from the live process
 * (roadmap 8.34.7): NVML (CUDA builds), procfs CPU/RAM, the default
 * batcher's in-flight gauge and the request tracker's token counters.
 * Every part is optional — a missing source just leaves its fields empty.
 */
class SystemSampleSource {
public:
    SystemSampleSource(const RequestTracker&                      tracker,
                       const runtime::serving::ContinuousBatcher* batcher);

    [[nodiscard]] SystemTimeseries::Raw operator()() const;

private:
    const RequestTracker&                      _tracker;
    const runtime::serving::ContinuousBatcher* _batcher;
};

} // namespace mimirmind::server
