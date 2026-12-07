// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include <atomic>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

namespace mimirmind::server {

/**
 * Abort signal for one in-flight request (roadmap 8.34.3).
 *
 * Set by an admin who revokes the request's API key with `abortInFlight`.
 * The generation callbacks poll `aborted()` (cheap atomic load) and stop at
 * the next token / prefill barrier. Paths that can be cancelled without
 * waiting for a callback — a batcher request still queued or in a long
 * prefill — register a hook via `onAbort()` that cancels them directly.
 *
 * Thread-safe. `abort()` is idempotent and runs every hook exactly once, on
 * the aborting thread, outside the internal lock.
 */
class RequestAbort {
public:
    [[nodiscard]] bool aborted() const noexcept {
        return _aborted.load(std::memory_order_acquire);
    }

    void abort() {
        std::vector<std::function<void()>> hooks;
        {
            std::lock_guard lock{_mutex};
            if (_aborted.exchange(true, std::memory_order_acq_rel)) return;
            hooks.swap(_hooks);
        }
        for (auto& hook : hooks) hook();
    }

    /// Register a cancel hook. Runs immediately if the request is already
    /// aborted (so a late registration never misses the signal).
    void onAbort(std::function<void()> hook) {
        {
            std::lock_guard lock{_mutex};
            if (!_aborted.load(std::memory_order_acquire)) {
                _hooks.push_back(std::move(hook));
                return;
            }
        }
        hook();
    }

private:
    std::atomic<bool>                  _aborted{false};
    std::mutex                         _mutex{};
    std::vector<std::function<void()>> _hooks{};
};

} // namespace mimirmind::server
