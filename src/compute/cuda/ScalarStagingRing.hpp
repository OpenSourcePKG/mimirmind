// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "core/gpu/cuda/CudaMemoryAllocator.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace mimirmind::compute::cuda {

/**
 * Pinned-host ring for scalar (int32) H2D staging on the decode hot path
 * (8.30.11.4, carved out of GpuOps). The hot path updates a device scalar slot
 * (`_curLenSlotUsm`) ~3× per block × N blocks per token; a sync copy from a
 * stack local forced the host to wait for the compute stream to drain each time
 * (profiling showed the GPU ~96% idle in decode). A page-locked ring lets
 * `cudaMemcpyAsync` truly enqueue without stalling.
 *
 * Reuse fence: the copy reads its slot when the GPU executes it, not when it
 * is enqueued, so a slot must not be rewritten while its copy is pending. A
 * batched serving step can enqueue thousands of copies with no host sync
 * (Kolibri-1: 180 per sequence per step). The ring is split into two halves;
 * entering a half records an event for the other one and waits for the event
 * recorded when this half was last left. In normal operation the GPU is far
 * past that point and the wait returns at once; it only blocks when the host
 * runs a whole half ahead of the GPU, which would otherwise corrupt values.
 * During stream capture the fence is skipped (no host sync is legal there).
 *
 * RAII: `init()` allocates the pinned ring from the given allocator; the dtor
 * frees it. The allocator must outlive the ring (GpuOps holds it via its
 * CudaComputeContext, destroyed after this member). CUDA-only.
 */
class ScalarStagingRing {
public:
    ScalarStagingRing() = default;
    ScalarStagingRing(const ScalarStagingRing&)            = delete;
    ScalarStagingRing& operator=(const ScalarStagingRing&) = delete;

    ~ScalarStagingRing() {
        for (cudaEvent_t& ev : _halfDone) {
            if (ev != nullptr) {
                cudaEventDestroy(ev);
            }
        }
        if (_ring != nullptr) {
            _alloc->deallocate(_ring, kSize * sizeof(std::int32_t),
                               core::cuda::CudaAllocKind::HostPinned);
        }
    }

    /// Allocate the pinned ring. Call once, at owner construction.
    void init(core::cuda::CudaMemoryAllocator& alloc) {
        _alloc = &alloc;
        _ring  = static_cast<std::int32_t*>(
            alloc.allocate(kSize * sizeof(std::int32_t),
                           core::cuda::CudaAllocKind::HostPinned));
        _idx = 0;
        for (cudaEvent_t& ev : _halfDone) {
            check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "event create");
        }
    }

    /// Stage `value` into the next pinned slot, advance the ring, and return the
    /// slot pointer for an async H2D copy the caller enqueues on `stream`. The
    /// slot is not rewritten before that copy has executed (half fence).
    [[nodiscard]] std::int32_t* stage(std::int32_t value, cudaStream_t stream) {
        if ((_idx & (kHalf - 1)) == 0) {
            enterHalf(_idx / kHalf, stream);
        }
        std::int32_t* slot = &_ring[_idx];
        *slot = value;
        _idx  = (_idx + 1) & (kSize - 1);
        return slot;
    }

private:
    // kSize is a power of two so the advance is a mask, not a modulo. A half
    // (4096 slots) covers a full Kolibri-1 batched step up to N=22 sequences
    // without ever waiting; beyond that the fence keeps it correct.
    static constexpr std::size_t kSize = 8192;
    static constexpr std::size_t kHalf = kSize / 2;

    static void check(cudaError_t rc, const char* what) {
        if (rc != cudaSuccess) {
            throw std::runtime_error(std::string{"compute::cuda::ScalarStagingRing: "} +
                                     what + " failed: " + cudaGetErrorString(rc));
        }
    }

    // Called before the first slot of half `h` is written. Every copy of the
    // other half has been enqueued by now, so its event marks their completion.
    void enterHalf(std::size_t h, cudaStream_t stream) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        check(cudaStreamIsCapturing(stream, &cap), "capture query");
        if (cap != cudaStreamCaptureStatusNone) {
            _recorded[0] = _recorded[1] = false;   // events no longer describe the slots
            return;
        }
        const std::size_t other = h ^ 1U;
        if (_used) {
            check(cudaEventRecord(_halfDone[other], stream), "event record");
            _recorded[other] = true;
        }
        if (_recorded[h]) {
            check(cudaEventSynchronize(_halfDone[h]), "event synchronize");
        }
        _used = true;
    }

    core::cuda::CudaMemoryAllocator* _alloc{nullptr};
    std::int32_t*                    _ring{nullptr};
    std::size_t                      _idx{0};
    cudaEvent_t                      _halfDone[2]{nullptr, nullptr};
    bool                             _recorded[2]{false, false};
    bool                             _used{false};
};

} // namespace mimirmind::compute::cuda
