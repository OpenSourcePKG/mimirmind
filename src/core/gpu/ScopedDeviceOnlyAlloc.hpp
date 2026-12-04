// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling
#pragma once

namespace mimirmind::core::gpu {

/**
 * RAII guard marking the allocations made on the calling thread as
 * device-only: the host never dereferences them (no host-side embedding
 * write, no logits readback through the pointer, no host memset).
 *
 * On integrated GPUs `GpuOps::allocate` hands out managed memory so the host
 * can touch any buffer. With MIMIRMIND_DEVICE_ALLOC=1 (5.21.26, opt-in), an
 * allocation made inside this guard uses plain device memory instead: on
 * GB10, managed buffers cost 1.3-1.8x per streaming kernel and a fresh
 * managed KV pool pays first-touch faults. Only wrap call sites whose
 * buffers are consumed by kernels exclusively.
 *
 * Same stash/restore idiom as `ScopedAllocCategory`, so nested guards and
 * reused pool threads never inherit a stale flag.
 */
class ScopedDeviceOnlyAlloc {
public:
    ScopedDeviceOnlyAlloc() noexcept : _previous{slot()} { slot() = true; }
    ~ScopedDeviceOnlyAlloc() { slot() = _previous; }

    ScopedDeviceOnlyAlloc(const ScopedDeviceOnlyAlloc&)            = delete;
    ScopedDeviceOnlyAlloc& operator=(const ScopedDeviceOnlyAlloc&) = delete;
    ScopedDeviceOnlyAlloc(ScopedDeviceOnlyAlloc&&)                 = delete;
    ScopedDeviceOnlyAlloc& operator=(ScopedDeviceOnlyAlloc&&)      = delete;

    /// True while a guard is alive on the calling thread.
    [[nodiscard]] static bool active() noexcept { return slot(); }

private:
    static bool& slot() noexcept {
        static thread_local bool on{false};
        return on;
    }

    bool _previous;
};

} // namespace mimirmind::core::gpu
