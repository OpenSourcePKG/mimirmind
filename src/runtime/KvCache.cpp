// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "runtime/KvCache.hpp"

#include "compute/ComputeOps.hpp"
#include "core/gpu/AllocCategory.hpp"
#include "core/log/Log.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace mimirmind::runtime {

KvCache::KvCache(compute::ComputeOps&     ops,
                 std::size_t              maxSeq,
                 std::vector<std::size_t> kvDimPerLayer,
                 std::vector<std::size_t> kvSourceLayer,
                 KvDtype                  dtype)
    : _maxSeq{maxSeq},
      _kvDim{std::move(kvDimPerLayer)},
      _dtype{dtype},
      _kvSource{std::move(kvSourceLayer)} {
    allocateLayers(ops);
}

KvCache::KvCache(compute::ComputeOps& ops,
                 std::size_t   nLayers,
                 std::size_t   maxSeq,
                 std::size_t   nKvHeads,
                 std::size_t   headDim,
                 KvDtype       dtype)
    : _maxSeq{maxSeq},
      _kvDim(nLayers, nKvHeads * headDim),
      _dtype{dtype} {
    allocateLayers(ops);
}

KvCache::KvCache(ExternalView,
                 std::size_t              maxSeq,
                 std::vector<std::size_t> kvDimPerLayer,
                 std::vector<void*>       kBases,
                 std::vector<void*>       vBases,
                 std::size_t              initialLength,
                 KvDtype                  dtype)
    : _maxSeq{maxSeq},
      _kvDim{std::move(kvDimPerLayer)},
      _dtype{dtype},
      _length{initialLength} {
    const std::size_t nLayers = _kvDim.size();
    if (kBases.size() != nLayers || vBases.size() != nLayers) {
        throw std::invalid_argument(
            "KvCache(ExternalView): kBases/vBases size must equal "
            "kvDimPerLayer size");
    }
    if (_dtype == KvDtype::Q8_0) {
        throw std::invalid_argument(
            "KvCache(ExternalView): Q8_0 block storage is not a plain "
            "external view — use F32/FP16");
    }
    if (initialLength > maxSeq) {
        throw std::invalid_argument(
            "KvCache(ExternalView): initialLength exceeds maxSeq");
    }
    // No allocation: owners stay empty (default-constructed), the raw
    // pointers alias the caller-provided external storage. _kvSource is
    // identity — every layer is its own "owner" for read purposes even
    // though nothing is owned here.
    _layerBytes.assign(nLayers, 0);
    _kOwners.resize(nLayers);
    _vOwners.resize(nLayers);
    _kvSource.resize(nLayers);
    _kBuf.assign(nLayers, nullptr);
    _vBuf.assign(nLayers, nullptr);
    for (std::size_t i = 0; i < nLayers; ++i) {
        _kvSource[i] = i;
        _kBuf[i]     = kBases[i];
        _vBuf[i]     = vBases[i];
    }
}

namespace {

const char* dtypeName(KvDtype d) noexcept {
    switch (d) {
        case KvDtype::F32:  return "f32";
        case KvDtype::FP16: return "fp16";
        case KvDtype::Q8_0: return "q8_0";
        case KvDtype::FP8_E4M3: return "fp8_e4m3";
    }
    return "?";
}

} // namespace

std::size_t KvCache::bytesPerToken() const noexcept {
    if (_maxSeq == 0) {
        return 0;
    }
    std::size_t sum = 0;
    for (const std::size_t b : _layerBytes) {
        sum += 2 * b;   // _layerBytes holds the K bytes; V is the same size
    }
    return sum / _maxSeq;
}

void KvCache::allocateLayers(compute::ComputeOps& ops) {
    // 5.34.35 — every owning KvCache (single-session cache, serving slab
    // slots, MTP nextn cache) books its K/V buffers as kv_cache in
    // GET /v1/system/memory instead of "unknown".
    core::gpu::ScopedAllocCategory _kc{core::gpu::AllocCategory::KvCache};
    const std::size_t nLayers = _kvDim.size();
    _layerBytes.assign(nLayers, 0);
    _kOwners.clear();
    _vOwners.clear();
    _kOwners.resize(nLayers);
    _vOwners.resize(nLayers);
    _kBuf.assign(nLayers, nullptr);
    _vBuf.assign(nLayers, nullptr);

    // Identity fallback so downstream code can always read _kvSource[L].
    if (_kvSource.empty()) {
        _kvSource.resize(nLayers);
        for (std::size_t i = 0; i < nLayers; ++i) _kvSource[i] = i;
    }

    // M10.2 Phase 1a — Q8_0 stores in 32-element blocks. Every layer's
    // kvDim must be a multiple of 32 so no block spans a fraction of a
    // token's row. Enforced at construction so misconfigured models fail
    // loudly instead of silently corrupting adjacent rows.
    if (_dtype == KvDtype::Q8_0) {
        const std::size_t blkE = kvBlockElements(_dtype);
        for (std::size_t i = 0; i < nLayers; ++i) {
            if (_kvDim[i] % blkE != 0) {
                throw std::runtime_error(
                    "KvCache: layer " + std::to_string(i) +
                    " kvDim=" + std::to_string(_kvDim[i]) +
                    " is not a multiple of " + std::to_string(blkE) +
                    " — Q8_0 storage requires block-aligned rows. "
                    "Use dtype=fp16 or f32 for this model, or verify "
                    "the backend's kvDimPerLayer() computation.");
            }
        }
    }

    std::size_t ownedBytes  = 0;
    std::size_t savedBytes  = 0;
    std::size_t ownCount    = 0;
    std::size_t aliasCount  = 0;
    std::size_t minDim = _kvDim.empty() ? 0 : _kvDim[0];
    std::size_t maxDim = minDim;
    for (std::size_t i = 0; i < nLayers; ++i) {
        const std::size_t src = _kvSource[i];
        // Row-major footprint per token, dtype-aware. For F32/FP16 the
        // formula reduces to `_kvDim[i] * elementBytes`; for Q8_0 it is
        // `(_kvDim[i] / 32) * 34`. `_maxSeq` rows fit end to end in the
        // per-layer allocation.
        const std::size_t bytesPerRow =
            kvBytesForElements(_dtype, _kvDim[i]);
        const std::size_t bytes = _maxSeq * bytesPerRow;
        minDim = std::min(minDim, _kvDim[i]);
        maxDim = std::max(maxDim, _kvDim[i]);
        if (src == i) {
            _layerBytes[i] = bytes;
            _kOwners[i] = ops.allocate(bytes);
            _vOwners[i] = ops.allocate(bytes);
            _kBuf[i] = _kOwners[i].get();
            _vBuf[i] = _vOwners[i].get();
            ownedBytes += 2 * bytes;
            ++ownCount;
        } else {
            // Source must have been visited already (src < i) — the
            // backend guarantees this via the shared-KV offset math.
            // Owner slot stays empty (default-constructed ComputeBuffer);
            // the raw pointers alias into the source's owning buffer.
            _layerBytes[i] = 0;
            _kBuf[i] = _kBuf[src];
            _vBuf[i] = _vBuf[src];
            savedBytes += 2 * bytes;
            ++aliasCount;
        }
    }
    const double totalMiB =
        static_cast<double>(ownedBytes) / (1024.0 * 1024.0);
    const double savedMiB =
        static_cast<double>(savedBytes) / (1024.0 * 1024.0);
    MM_LOG_INFO("kvcache",
                "allocated nLayers={} maxSeq={} kvDim={}{} dtype={} "
                "(block {}B × {}elem) own={} aliased={} total {:.2f} MiB "
                "(saved {:.2f} MiB via alias)",
                nLayers, _maxSeq,
                minDim,
                (minDim == maxDim
                     ? std::string{}
                     : std::string{".."} + std::to_string(maxDim)),
                dtypeName(_dtype),
                kvBlockBytes(_dtype), kvBlockElements(_dtype),
                ownCount, aliasCount, totalMiB, savedMiB);
}

// Schicht 5.5 — ComputeBuffer RAII replaces the manual dealloc loop.
// Aliased layers hold an empty owner and their raw pointers alias the
// source layer's ComputeBuffer, so the vector's destructor cleans up
// exactly the owned allocations and leaves the aliases as dangling
// void* — which is fine because the source layer that owns the memory
// is destroyed at the same moment.
KvCache::~KvCache() = default;

void* KvCache::writeSlotK(std::size_t layer) noexcept {
    // Dtype-aware byte stride per row. For F32/FP16 this is
    // kvDim*elementBytes; for Q8_0 it is (kvDim/32)*34. Same call
    // for all three dtypes keeps the slot pointer correct without
    // per-dtype branches at every call site.
    const std::size_t byteOffset =
        _length * kvBytesForElements(_dtype, _kvDim[layer]);
    return static_cast<std::byte*>(_kBuf[layer]) + byteOffset;
}

void* KvCache::writeSlotV(std::size_t layer) noexcept {
    const std::size_t byteOffset =
        _length * kvBytesForElements(_dtype, _kvDim[layer]);
    return static_cast<std::byte*>(_vBuf[layer]) + byteOffset;
}

const void* KvCache::baseK(std::size_t layer) const noexcept {
    return _kBuf[layer];
}

const void* KvCache::baseV(std::size_t layer) const noexcept {
    return _vBuf[layer];
}

} // namespace mimirmind::runtime