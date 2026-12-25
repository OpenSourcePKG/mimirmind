// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "runtime/InferenceEngine.hpp"

#include "runtime/engine/DFlashDecoder.hpp"
#include "runtime/engine/MtpDecoder.hpp"
#include "runtime/engine/Nvfp4Loader.hpp"
#include "runtime/engine/ServingSession.hpp"

#include "compute/Embedding.hpp"
#include "compute/cpu/GpuMatmul.hpp"
#include "core/gpu/AllocCategory.hpp"
#include "compute/cpu/GpuOps.hpp"
#include "core/backend/BackendRegistry.hpp"
#include "core/backend/HwFingerprint.hpp"
#include "runtime/ProbeConfig.hpp"
#include "runtime/ProfileOverlayApplier.hpp"
#include "core/rune/Futhark.hpp"
#include "core/safetensors/CheckpointFingerprint.hpp"
#include "core/cpu/CpuContext.hpp"
#include "core/gguf/GgufTypes.hpp"
#include "core/gguf/TensorFingerprint.hpp"
#include "core/config/Config.hpp"
#include "runtime/thermal/FanController.hpp"
#include "runtime/Lcp.hpp"
#include "runtime/RequestTelemetryScope.hpp"
#include "core/log/Log.hpp"
#include "runtime/thermal/GpuClockGovernor.hpp"
#include "runtime/perf/PerfRegressionDetector.hpp"
#include "runtime/thermal/PowerMonitor.hpp"
#include "runtime/thermal/SystemMonitor.hpp"
#include "runtime/thermal/ThermalGuard.hpp"
#include "runtime/arch/ArchBackend.hpp"
#include "runtime/arch/Qwen3_5MoeBackend.hpp"
#include "runtime/arch/Qwen4ExpBackend.hpp"
#include "runtime/serving/PagedKvPool.hpp"

#ifdef MIMIRMIND_HAVE_HIP
#include "compute/hip/GpuMatmul.hpp"
#include "compute/hip/GpuOps.hpp"
#include "core/gpu/hip/HipComputeContext.hpp"
#endif

#ifdef MIMIRMIND_HAVE_CUDA
#include "compute/cuda/GpuMatmul.hpp"
#include "compute/cuda/GpuOps.hpp"
#include "compute/cuda/CudaMaterializerOps.hpp"
#include "core/gpu/cuda/CudaComputeContext.hpp"
#include <cuda_runtime.h>
#include "core/modelopt/HfQuantConfig.hpp"
#include "core/modelopt/Qwen3_5MoeMaterializer.hpp"
#include "core/safetensors/SafetensorsModel.hpp"
#include "runtime/nvfp4/ComputeOpsUploader.hpp"
#include "runtime/nvfp4/NvFp4WeightsMap.hpp"
#include "runtime/nvfp4/SharedArenaWeights.hpp"
#include "runtime/nvfp4/PleNgramTable.hpp"
#include "runtime/nvfp4/Qwen3_5MoeConfig.hpp"
#include <filesystem>
#include <sstream>
#endif

#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace mimirmind::runtime {

namespace {

/// One-shot diagnostic: log the suffix names + quant types of one
/// transformer block. Truth for the architecture handler.
void logBlockTensorInventory(const core::gguf::GgufReader& reader,
                             std::size_t              blockIdx) {
    const std::string prefix = "blk." + std::to_string(blockIdx) + ".";
    std::size_t hits = 0;
    for (const auto& t : reader.tensors()) {
        if (t.name.compare(0, prefix.size(), prefix) != 0) {
            continue;
        }
        ++hits;
        std::string dims;
        for (std::size_t i = 0; i < t.dimensions.size(); ++i) {
            if (i > 0) {
                dims += ',';
            }
            dims += std::to_string(t.dimensions[i]);
        }
        MM_LOG_INFO("inventory",
                    "  {} type={} dims=[{}] bytes={}",
                    t.name, core::gguf::typeInfo(t.type).name,
                    dims, t.nbytes);
    }
    MM_LOG_INFO("inventory", "block {} has {} tensor(s)", blockIdx, hits);
}

/// Dump every top-level (non-blk.*) tensor plus a canonical set of
/// per-block suffix names sorted by frequency. Answers "does this GGUF
/// carry the AltUp / Laurel / PLE side tensors we need for Gemma 4 E-Series"
/// without swamping the log with 720 lines. Cheap enough to leave in
/// for any architecture — non-E-series models just show their own set.
void logTensorTaxonomy(const core::gguf::GgufReader& reader) {
    std::size_t totalCount = 0;
    std::size_t topLevelCount = 0;
    std::map<std::string, std::size_t> suffixCount;
    for (const auto& t : reader.tensors()) {
        ++totalCount;
        if (t.name.compare(0, 4, "blk.") != 0) {
            std::string dims;
            for (std::size_t i = 0; i < t.dimensions.size(); ++i) {
                if (i > 0) dims += ',';
                dims += std::to_string(t.dimensions[i]);
            }
            MM_LOG_INFO("taxonomy",
                        "top-level: {} type={} dims=[{}] bytes={}",
                        t.name, core::gguf::typeInfo(t.type).name, dims, t.nbytes);
            ++topLevelCount;
            continue;
        }
        // blk.<N>.<suffix>  →  strip the block index, keep the suffix.
        const auto dot1 = t.name.find('.', 4);
        if (dot1 == std::string::npos) continue;
        const auto suffix = t.name.substr(dot1 + 1);
        ++suffixCount[suffix];
    }
    MM_LOG_INFO("taxonomy",
                "== {} tensors total, {} top-level, {} distinct per-block suffixes ==",
                totalCount, topLevelCount, suffixCount.size());
    for (const auto& [suffix, count] : suffixCount) {
        MM_LOG_INFO("taxonomy", "per-block suffix: {} × {}", suffix, count);
    }
}

// Schicht 4 — factory helpers. `_computeCtx` is picked via
// BackendRegistry::autoSelect (respects MIMIRMIND_BACKEND env var; falls
// back to LevelZero, which keeps existing setups untouched). `_ops` and
// `_gmm` factories switch on the resulting kind and forward to the
// matching concrete ctor. Compile-time guards drop each branch when the
// corresponding backend isn't built in — a config that asks for HIP on
// an L0-only build throws with a clear diagnostic.

std::unique_ptr<core::backend::ComputeContext>
makeComputeContext(const Config& cfg, core::backend::BackendKind kind) {
    switch (kind) {
        case core::backend::BackendKind::LevelZero:
#ifdef MIMIRMIND_HAVE_L0
            return std::make_unique<core::l0::L0ComputeContext>(
                core::l0::L0ComputeContext::Options{
                    .spvDirOverride    = std::string{cfg.runtime.spvDir.value_or("")},
                    .usmProbeTotalGiB  = cfg.runtime.usmProbeTotalGib,
                    .usmKindOverride   = std::nullopt});
#else
            throw std::runtime_error{
                "InferenceEngine: LevelZero requested but not compiled in "
                "(MIMIRMIND_ENABLE_L0=OFF at build time)"};
#endif

        case core::backend::BackendKind::Hip:
#ifdef MIMIRMIND_HAVE_HIP
            (void)cfg;  // HIP path takes no config knobs yet.
            return std::make_unique<core::hip::HipComputeContext>();
#else
            throw std::runtime_error{
                "InferenceEngine: HIP requested but not compiled in "
                "(MIMIRMIND_ENABLE_HIP=OFF at build time)"};
#endif

        case core::backend::BackendKind::Cuda:
#ifdef MIMIRMIND_HAVE_CUDA
            (void)cfg;  // CUDA path takes no config knobs yet.
            return std::make_unique<core::cuda::CudaComputeContext>();
#else
            throw std::runtime_error{
                "InferenceEngine: CUDA requested but not compiled in "
                "(MIMIRMIND_ENABLE_CUDA=OFF at build time)"};
#endif

        case core::backend::BackendKind::Cpu:
            // Cpu is always compiled in — no ifdef. Reference backend
            // with no config knobs; used as the graceful-degradation
            // path when no GPU driver is reachable, or explicitly via
            // MIMIRMIND_BACKEND=Cpu for parity / diagnosis.
            (void)cfg;
            return std::make_unique<core::cpu::CpuContext>();

        default:
            throw std::runtime_error{
                "InferenceEngine: no supported compute backend for kind "
                + std::to_string(static_cast<int>(kind))};
    }
}

std::unique_ptr<compute::ComputeOps>
makeGpuOps(core::backend::ComputeContext&        ctx,
           const core::config::FeatureSettings&  features) {
    switch (ctx.kind()) {
        case core::backend::BackendKind::LevelZero:
#ifdef MIMIRMIND_HAVE_L0
            return std::make_unique<compute::l0::GpuOps>(
                static_cast<core::l0::L0ComputeContext&>(ctx),
                features.flashPrefill,
                features.flashPrefillGqaQ8,
                features.flashPrefillKTileQ8,
                features.q8_0Reorder);
#else
            break;
#endif

        case core::backend::BackendKind::Hip:
#ifdef MIMIRMIND_HAVE_HIP
            return std::make_unique<compute::hip::GpuOps>(
                static_cast<core::hip::HipComputeContext&>(ctx),
                features.flashPrefill,
                features.flashPrefillGqaQ8,
                features.flashPrefillKTileQ8,
                features.q8_0Reorder);
#else
            break;
#endif

        case core::backend::BackendKind::Cuda:
#ifdef MIMIRMIND_HAVE_CUDA
            return std::make_unique<compute::cuda::GpuOps>(
                static_cast<core::cuda::CudaComputeContext&>(ctx),
                features.flashPrefill,
                features.flashPrefillGqaQ8,
                features.flashPrefillGqaQ8Bq,
                features.flashPrefillKTileQ8,
                features.q8_0Reorder);
#else
            break;
#endif

        case core::backend::BackendKind::Cpu:
            // features.* aren't threaded through — CPU GpuOps returns
            // neutral defaults for every feature-flag accessor (flash
            // disabled, no reorder, self-test "cpu-noop").
            (void)features;
            return std::make_unique<compute::cpu::GpuOps>(
                static_cast<core::cpu::CpuContext&>(ctx));

        default:
            break;
    }
    throw std::runtime_error{
        "InferenceEngine::makeGpuOps: no compute::*::GpuOps impl for the "
        "resolved backend kind"};
}

std::unique_ptr<compute::ComputeMatmul>
makeGpuMatmul(core::backend::ComputeContext& ctx,
              compute::ComputeOps&           ops) {
    switch (ctx.kind()) {
        case core::backend::BackendKind::LevelZero:
#ifdef MIMIRMIND_HAVE_L0
            return std::make_unique<compute::l0::GpuMatmul>(
                static_cast<core::l0::L0ComputeContext&>(ctx),
                static_cast<compute::l0::GpuOps&>(ops));
#else
            break;
#endif

        case core::backend::BackendKind::Hip:
#ifdef MIMIRMIND_HAVE_HIP
            return std::make_unique<compute::hip::GpuMatmul>(
                static_cast<core::hip::HipComputeContext&>(ctx),
                static_cast<compute::hip::GpuOps&>(ops));
#else
            break;
#endif

        case core::backend::BackendKind::Cuda:
#ifdef MIMIRMIND_HAVE_CUDA
            return std::make_unique<compute::cuda::GpuMatmul>(
                static_cast<core::cuda::CudaComputeContext&>(ctx),
                static_cast<compute::cuda::GpuOps&>(ops));
#else
            break;
#endif

        case core::backend::BackendKind::Cpu:
            // GpuMatmul on CPU doesn't need a GpuOps reference — no
            // shared kernel state or DP4A workspace to coordinate.
            (void)ops;
            return std::make_unique<compute::cpu::GpuMatmul>(
                static_cast<core::cpu::CpuContext&>(ctx));

        default:
            break;
    }
    throw std::runtime_error{
        "InferenceEngine::makeGpuMatmul: no compute::*::GpuMatmul impl "
        "for the resolved backend kind"};
}

} // namespace

InferenceEngine::InferenceEngine(const Config& cfg)
    : InferenceEngine{cfg, core::backend::BackendRegistry::autoSelect(
                              core::backend::BackendKind::LevelZero)} {}

InferenceEngine::InferenceEngine(const Config&                  cfg,
                                 core::backend::BackendKind     kind)
    : _cfg{cfg},
      _computeCtx{makeComputeContext(cfg, kind)},
      _ops{makeGpuOps(*_computeCtx, cfg.features)},
      _gmm{makeGpuMatmul(*_computeCtx, *_ops)},
      _opProfiler{} {
    // Re-read the kind from `_computeCtx` (the factory may have
    // resolved a different backend when the requested one was compiled
    // out — today it just throws, but the accessor is authoritative).
    kind = _computeCtx->kind();
    MM_LOG_INFO("engine",
                "InferenceEngine: runtime bound to backend '{}'",
                core::backend::BackendRegistry::name(kind));

    // OpProfiler wiring — the L0 timing pipeline needs the L0
    // CommandQueue; on HIP we emplace a no-op instance (Schicht 5.3
    // default ctor) so arch-backend deref of `_opProfiler.value()`
    // stays valid regardless of backend. Every `mark/finish/dump`
    // call is behind an `if (!_enabled) return` early-return anyway.
#ifdef MIMIRMIND_HAVE_L0
    if (kind == core::backend::BackendKind::LevelZero) {
        _opProfiler.emplace(l0ComputeContext().queue(),
                            cfg.diagnostics.traceOpTimes);
        MM_LOG_INFO("engine", "InferenceEngine: probing USM limits");
        allocator().probeLimits();
    } else {
        _opProfiler.emplace();  // disabled no-op profiler for non-L0
    }
#else
    (void)kind;
    _opProfiler.emplace();  // HIP-only or CPU-only build: profiler disabled
#endif

    if (cfg.diagnostics.traceBlock0) {
        _traceBlock0 = true;
        MM_LOG_INFO("engine",
                    "diagnostics.traceBlock0=true — block-0 trace enabled "
                    "for first forward only");
    }

    // Per-decode-token NDJSON telemetry sink. Opens the file truncating;
    // the engine never rotates so a long-running process keeps appending.
    // Operators should rotate externally if they care.
    if (!cfg.diagnostics.traceDecodeFile.empty()) {
        const std::string& path = cfg.diagnostics.traceDecodeFile;
        _decodeTrace = std::fopen(path.c_str(), "w");
        if (_decodeTrace != nullptr) {
            MM_LOG_INFO("engine",
                        "diagnostics.traceDecodeFile={} — per-token "
                        "decode trace enabled (wall_ms, cap_mhz, pkg_c)",
                        path);
        } else {
            MM_LOG_WARN("engine",
                        "diagnostics.traceDecodeFile={} — could not open "
                        "for writing, decode trace disabled",
                        path);
        }
    }
}

InferenceEngine::~InferenceEngine() {
    if (_decodeTrace != nullptr) {
        std::fclose(_decodeTrace);
        _decodeTrace = nullptr;
    }
}

// Schicht 4 — L0-only downcast of the polymorphic `_computeCtx`. The
// public `ctx()` / `allocator()` / `computeContext()` accessors route
// through here; each throws with a clear diagnostic on non-L0 runs so
// the failure surfaces at the call site rather than as UB from a bad
// static_cast. Only compiled when L0 is compiled in.
#ifdef MIMIRMIND_HAVE_L0
core::l0::L0ComputeContext& InferenceEngine::l0ComputeContext() {
    if (_computeCtx == nullptr ||
        _computeCtx->kind() != core::backend::BackendKind::LevelZero) {
        throw std::runtime_error{
            "InferenceEngine::l0ComputeContext: runtime is not bound to "
            "LevelZero — L0-only accessor called on a "
            + std::string{core::backend::BackendRegistry::name(
                  _computeCtx ? _computeCtx->kind()
                              : core::backend::BackendKind::Unknown)}
            + " backend"};
    }
    return static_cast<core::l0::L0ComputeContext&>(*_computeCtx);
}

const core::l0::L0ComputeContext& InferenceEngine::l0ComputeContext() const {
    if (_computeCtx == nullptr ||
        _computeCtx->kind() != core::backend::BackendKind::LevelZero) {
        throw std::runtime_error{
            "InferenceEngine::l0ComputeContext: runtime is not bound to "
            "LevelZero — L0-only accessor called on a "
            + std::string{core::backend::BackendRegistry::name(
                  _computeCtx ? _computeCtx->kind()
                              : core::backend::BackendKind::Unknown)}
            + " backend"};
    }
    return static_cast<const core::l0::L0ComputeContext&>(*_computeCtx);
}
#endif // MIMIRMIND_HAVE_L0

const core::gguf::WeightsMap& InferenceEngine::weights() const {
    if (!_weights.has_value()) {
        throw std::runtime_error("InferenceEngine: no model loaded");
    }
    return *_weights;
}

InferenceEngine::MemoryTelemetry InferenceEngine::memoryTelemetry() const {
    MemoryTelemetry mt;
    // Model weights: resident footprint captured by the startup probe.
    mt.weightBytes = _batchCapacity.weightBytes;
    // Paged-KV pool (serving path only; absent in single-session generate()).
    if (_servingSession != nullptr) {
        const auto kv = _servingSession->kvStats();
        mt.servingActive   = kv.active;
        mt.kvResidentBytes = kv.residentBytes;
        mt.kvNumBlocks     = kv.numBlocks;
        mt.kvBlockSize     = kv.blockSize;
        mt.kvNumLayers     = kv.numLayers;
    }
    // Device envelope (backend-neutral; 0 on backends that can't report it).
    const std::size_t total = _computeCtx->deviceTotalMemoryBytes();
    if (total > 0) {
        mt.deviceMemAvailable = true;
        mt.deviceTotalBytes   = total;
        mt.deviceFreeBytes    = _computeCtx->deviceFreeMemoryBytes();
    }
    // 8.16 Stage B — central-allocator per-category bytes (neutral virtual;
    // all-zero on backends without tracking -> owner-sum path in the handler).
    mt.allocCatLive = _ops->allocatorCategoryLiveBytes();
    mt.allocCatPeak = _ops->allocatorCategoryPeakBytes();
    std::uint64_t catSum = 0;
    for (const auto v : mt.allocCatLive) catSum += v;
    mt.allocCatAvailable = catSum > 0;
    return mt;
}

void InferenceEngine::loadModel(std::string_view ggufPath) {
    if (_modelLoaded) {
        throw std::runtime_error("InferenceEngine: model already loaded");
    }
    if (_sharedExport) {
        throw std::runtime_error("sharedWeights is supported for NVFP4 checkpoints "
                                 "only (GGUF load of '" + std::string{ggufPath} + "')");
    }

    MM_LOG_INFO("engine", "loadModel: opening '{}'", ggufPath);
    _reader.open(ggufPath);

    _config.parseFromGguf(_reader);
    _tokenizer.loadFromGguf(_reader);
    if (!_runePaths.empty()) {
        _runeBaseFingerprint = core::gguf::tensorFingerprint(_reader);
    }

    MM_LOG_INFO("engine", "loadModel: copying tensors into USM");
    {
        core::gpu::ScopedAllocCategory _wc{core::gpu::AllocCategory::Weights};
        _reader.loadTensors(*_ops);   // 8.16 Stage B: tag GGUF weights
    }

    _weights.emplace(_reader);

    finalizeLoad();
}

void InferenceEngine::applyEarlyLoaderProfileFlags() {
    if (_computeCtx->kind() != core::backend::BackendKind::Cuda) {
        return;
    }
    if (std::getenv("MIMIRMIND_GROUPED_MOE") != nullptr) {
        return;   // explicit env wins — do not override
    }
    const ResolvedProfile profile =
        ProfileOverlayApplier::resolve(*_computeCtx, _modelIdHint);
    const auto& picks = profile.picks;
    if (!picks) {
        return;
    }
    if (picks->applyGroupedMoe) {
        const std::string mode = std::to_string(*picks->applyGroupedMoe);
        ::setenv("MIMIRMIND_GROUPED_MOE", mode.c_str(), 1);
        MM_LOG_INFO("probe",
                    "early loader flag (pre-Nvfp4Loader): grouped-MoE path -> "
                    "mode {} (model '{}')",
                    mode, _modelIdHint);
    }
}

void InferenceEngine::loadModelNvfp4(std::string_view checkpointDir,
                                     std::string_view tokenizerGguf) {
    if (_modelLoaded) {
        throw std::runtime_error("InferenceEngine: model already loaded");
    }
    if (!_runePaths.empty()) {
        _runeBaseFingerprint = core::safetensors::checkpointFingerprint(checkpointDir);
    }
    applyEarlyLoaderProfileFlags();
    const std::vector<std::string> runesForLoad = _runePaths;
    if (_sharedExport) {
        beginWeightArena();
    }
    // The NVFP4 checkpoint load pipeline lives in engine::Nvfp4Loader (a friend
    // collaborator) to keep this translation unit focused on generation. It
    // populates _config / _tokenizer / _materializedBf16 / _weights; we run the
    // shared finalize tail here.
    {
        core::gpu::ScopedAllocCategory _wc{core::gpu::AllocCategory::Weights};
        // 7.2.3: nullptr (no sharedWeights) leaves every allocation untouched.
        core::ipc::ScopedWeightArena   _wa{_weightArena.get()};
        engine::Nvfp4Loader::load(*this, checkpointDir, tokenizerGguf);
        engine::Nvfp4Loader::compactAfterLoad(*this);   // 7.2.5
    }
    if (_weightArena) {
        sealWeightArena();
    }
    // 5.27 I-4: remember the checkpoint dir so finalizeLoad can host-mmap the
    // off-VRAM PLE n-gram table for qwen4_exp (NVFP4-load path only).
    _pleCheckpointDir = std::string{checkpointDir};
    finalizeLoad();
    if (_weightArena) {
        publishWeightArena(checkpointDir, runesForLoad);
    }
}

void InferenceEngine::loadModelSharedArena(std::string_view             checkpointDir,
                                           std::string_view             tokenizerGguf,
                                           core::ipc::WeightArenaHandle handle) {
#ifndef MIMIRMIND_HAVE_CUDA
    (void)checkpointDir;
    (void)tokenizerGguf;
    if (handle.fd >= 0) ::close(handle.fd);
    throw std::runtime_error("InferenceEngine::loadModelSharedArena: needs the CUDA "
                             "backend (built without MIMIRMIND_ENABLE_CUDA)");
#else
    // Own the fd from here on, whatever happens.
    auto arena = core::ipc::SharedWeightArena::attach(handle.fd, handle.manifest.mapBytes,
                                                      /*readOnly=*/true);
    if (!arena) {
        throw std::runtime_error("InferenceEngine::loadModelSharedArena: " + arena.error());
    }
    if (_modelLoaded) {
        throw std::runtime_error("InferenceEngine: model already loaded");
    }
    requirePageableMemoryAccess("shared-weight attach");
    const auto& m = handle.manifest;
    if (m.baseModified) {
        throw std::runtime_error(
            "InferenceEngine::loadModelSharedArena: the owner applied rune(s) that "
            "rewrote base bytes; attach needs a pristine base");
    }
    const std::string localFp = core::safetensors::checkpointFingerprint(checkpointDir);
    if (localFp != m.fingerprint) {
        throw std::runtime_error(
            "InferenceEngine::loadModelSharedArena: checkpoint fingerprint mismatch — "
            "owner '" + m.fingerprint + "' vs local '" + localFp + "' for '" +
            std::string{checkpointDir} + "'");
    }
    _weightArena     = std::move(*arena);
    _weightsReadOnly = true;
    if (!_runePaths.empty()) {
        _runeBaseFingerprint = localFp;
    }
    if (_modelIdHint.empty()) {
        _modelIdHint = m.modelId;   // same per-model profile overlay as the owner
    }
    applyEarlyLoaderProfileFlags();
    engine::Nvfp4Loader::loadHeaderOnly(*this, checkpointDir, tokenizerGguf);
    if (_config.architecture != m.architecture) {
        throw std::runtime_error("InferenceEngine::loadModelSharedArena: owner arch '" +
                                 m.architecture + "' vs local '" + _config.architecture +
                                 "'");
    }
    _materializedBf16 = runtime::nvfp4::SharedArenaWeights::bind(m, _weightArena->base());
    _weights.emplace(runtime::nvfp4::buildBf16WeightsMap(_materializedBf16));
    MM_LOG_INFO("arena",
                "attached '{}' read-only: {} tensors, {} MiB mapped (owner model '{}')",
                std::string{checkpointDir}, _materializedBf16.size(), m.mapBytes >> 20,
                m.modelId);
    // The owner's page cache already holds 2 MiB folios; this only installs
    // PMD mappings in our own page tables.
    collapseWeightArena(*_weightArena, m.mapBytes);
    _pleCheckpointDir = std::string{checkpointDir};
    finalizeLoad();
#endif
}

void InferenceEngine::requirePageableMemoryAccess(const char* what) const {
#ifdef MIMIRMIND_HAVE_CUDA
    if (_computeCtx && _computeCtx->kind() == core::backend::BackendKind::Cuda) {
        const auto& info = static_cast<const core::cuda::CudaComputeContext&>(*_computeCtx)
                               .cudaContext()
                               .cudaDeviceInfo();
        if (info.pageableMemoryAccess) {
            return;
        }
    }
#endif
    throw std::runtime_error(std::string{what} +
                             ": needs a CUDA device with pageableMemoryAccess "
                             "(kernels read the memfd arena's host pointer directly)");
}

void InferenceEngine::beginWeightArena() {
    requirePageableMemoryAccess("sharedWeights");
#ifdef MIMIRMIND_HAVE_CUDA
    const auto& info = static_cast<const core::cuda::CudaComputeContext&>(*_computeCtx)
                           .cudaContext()
                           .cudaDeviceInfo();
    // Sparse reserve: the memfd only consumes the pages that are touched.
    const std::uint64_t reserve = info.totalVram;
    auto arena = core::ipc::SharedWeightArena::create(
        "mimirmind-weights-" + (_modelIdHint.empty() ? std::string{"model"} : _modelIdHint),
        reserve);
    if (!arena) {
        throw std::runtime_error("sharedWeights: " + arena.error());
    }
    _weightArena = std::move(*arena);
    MM_LOG_INFO("arena", "model '{}': weights load into a shared memfd arena "
                "(reserve {} GiB, sparse)", _modelIdHint, reserve >> 30);
#endif
}

void InferenceEngine::collapseWeightArena(core::ipc::SharedWeightArena& arena,
                                          std::uint64_t                 extent) {
    // 7.2.4: 2 MiB pages for the GPU's ATS reads (see collapseHugePages).
    const char* env = std::getenv("MIMIRMIND_ARENA_HUGE");
    if (env != nullptr && env[0] == '0') {
        MM_LOG_INFO("arena", "model '{}': huge-page collapse skipped (MIMIRMIND_ARENA_HUGE=0)",
                    _modelIdHint);
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto st = arena.collapseHugePages(0, extent);
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (st.failedBytes == 0) {
        MM_LOG_INFO("arena", "model '{}': {} MiB collapsed onto 2 MiB pages in {:.1f} s "
                    "({} KiB partial tail stays on 4 KiB pages)",
                    _modelIdHint, st.collapsedBytes >> 20, secs, st.skippedBytes >> 10);
    } else {
        MM_LOG_WARN("arena",
                    "model '{}': huge-page collapse incomplete — {} MiB collapsed, {} MiB "
                    "left on 4 KiB pages ({}); scattered GPU reads on those ranges are slower",
                    _modelIdHint, st.collapsedBytes >> 20, st.failedBytes >> 20,
                    std::strerror(st.firstErrno));
    }
}

void InferenceEngine::sealWeightArena() {
#ifdef MIMIRMIND_HAVE_CUDA
    auto& alloc =
        static_cast<core::cuda::CudaComputeContext&>(*_computeCtx).allocator();
    const std::size_t moved = runtime::nvfp4::SharedArenaWeights::migrateInto(
        _materializedBf16, *_weightArena,
        [&alloc](void* dst, const void* src, std::size_t n) { alloc.copyD2D(dst, src, n); });
    // The weight map holds raw pointers; rebuild it if anything moved.
    if (moved > 0) {
        _weights.reset();
        _weights.emplace(runtime::nvfp4::buildBf16WeightsMap(_materializedBf16));
    }
    MM_LOG_INFO("arena",
                "model '{}': arena sealed — {} live allocations, {} MiB live, {} MiB peak, "
                "{} buffer(s) moved in after load",
                _modelIdHint, _weightArena->liveAllocations(),
                _weightArena->liveBytes() >> 20, _weightArena->peakBytes() >> 20, moved);
    collapseWeightArena(*_weightArena, _weightArena->highWaterBytes());
    if (_sharedExport && _sharedExport->hostRegister) {
        const std::uint64_t extent = _weightArena->highWaterBytes();
        void* base = _weightArena->base();
        const cudaError_t rc = cudaHostRegister(base, extent, cudaHostRegisterDefault);
        if (rc != cudaSuccess) {
            throw std::runtime_error(std::string{"sharedWeights.hostRegister: "
                                                 "cudaHostRegister failed: "} +
                                     cudaGetErrorString(rc));
        }
        _arenaHostReg = std::unique_ptr<void, void (*)(void*)>(
            base, [](void* p) { (void)cudaHostUnregister(p); });
        MM_LOG_INFO("arena", "model '{}': arena extent {} MiB host-registered",
                    _modelIdHint, extent >> 20);
    }
#endif
}

void InferenceEngine::publishWeightArena(std::string_view                checkpointDir,
                                         const std::vector<std::string>& runes) {
#ifdef MIMIRMIND_HAVE_CUDA
    core::ipc::WeightArenaManifest m =
        runtime::nvfp4::SharedArenaWeights::describe(_materializedBf16, *_weightArena);
    m.modelId       = _modelIdHint;
    m.architecture  = _config.architecture;
    m.checkpointDir = std::string{checkpointDir};
    m.fingerprint   = core::safetensors::checkpointFingerprint(checkpointDir);
    m.runes         = runes;
    m.baseModified  = _runesTouchedBase;
    const std::size_t nTensors = m.tensors.size();
    const std::uint64_t mapBytes = m.mapBytes;
    auto exp = std::make_unique<core::ipc::WeightArenaExporter>();
    auto ok  = exp->start(_sharedExport->socketPath, _weightArena->fd(), std::move(m));
    if (!ok) {
        throw std::runtime_error("sharedWeights: " + ok.error());
    }
    _arenaExporter = std::move(exp);
    MM_LOG_INFO("arena", "model '{}': {} tensors / {} MiB published read-only on '{}'",
                _modelIdHint, nTensors, mapBytes >> 20, _sharedExport->socketPath);
#else
    (void)checkpointDir;
    (void)runes;
#endif
}

void InferenceEngine::loadModelAttached(
        std::string_view                     ggufPath,
        const core::ipc::TensorManifest&     manifest,
        std::span<void* const>               chunkBases) {
    if (_modelLoaded) {
        throw std::runtime_error("InferenceEngine: model already loaded");
    }
    if (manifest.tensors.empty()) {
        throw std::runtime_error("InferenceEngine::loadModelAttached: "
                                 "manifest.tensors is empty — nothing to attach");
    }
    refuseRunesOnSharedWeights();

    MM_LOG_INFO("engine",
                "loadModelAttached: opening '{}' (header only)", ggufPath);
    _reader.open(ggufPath);
    _config.parseFromGguf(_reader);
    _tokenizer.loadFromGguf(_reader);

    // Refuse-on-drift check. The local GGUF header must produce the
    // same fingerprint Munin advertised for this model — otherwise
    // the tensor list we just accepted from Munin describes a
    // different model than our config/tokenizer expects. The whole
    // point of the manifest protocol is to catch this at handshake
    // time rather than during the first decode.
    const std::string localFingerprint =
        core::gguf::tensorFingerprint(_reader);
    if (localFingerprint != manifest.modelFingerprint) {
        throw std::runtime_error(
            std::string{"InferenceEngine::loadModelAttached: fingerprint "
                        "mismatch — Munin advertised '"} +
            manifest.modelFingerprint +
            "' for this model but the local GGUF hashes to '" +
            localFingerprint +
            "'. Refusing attach. Either the wrong file is mounted on "
            "the worker or Munin loaded a different revision. Restart "
            "Munin with the correct file or rebuild the worker with a "
            "matching config.");
    }

    MM_LOG_INFO("engine",
                "loadModelAttached: fingerprint match ({}), materialising {} "
                "attached tensors from {} chunk base(s) (Munin-owned USM)",
                localFingerprint, manifest.tensors.size(), chunkBases.size());
    _weights.emplace(
        core::gguf::WeightsMap::fromAttachedChunked(manifest, chunkBases));

    finalizeLoad();
}

void InferenceEngine::loadModelAttachedNvfp4(
        std::string_view                     checkpointDir,
        std::string_view                     tokenizerGguf,
        const core::ipc::TensorManifest&     manifest,
        std::span<void* const>               chunkBases) {
#ifndef MIMIRMIND_HAVE_CUDA
    (void)checkpointDir;
    (void)tokenizerGguf;
    (void)manifest;
    (void)chunkBases;
    throw std::runtime_error("InferenceEngine::loadModelAttachedNvfp4: NVFP4 "
                             "attach requires the CUDA backend (built without "
                             "MIMIRMIND_ENABLE_CUDA)");
#else
    if (_modelLoaded) {
        throw std::runtime_error("InferenceEngine: model already loaded");
    }
    if (manifest.format != "nvfp4") {
        throw std::runtime_error(
            "InferenceEngine::loadModelAttachedNvfp4: manifest.format is '" +
            manifest.format + "', expected 'nvfp4'");
    }
    if (manifest.shards.empty()) {
        throw std::runtime_error("InferenceEngine::loadModelAttachedNvfp4: "
                                 "manifest.shards is empty — nothing to attach");
    }
    refuseRunesOnSharedWeights();

    // Refuse-on-drift: every shard Munin advertised must match a local file of
    // the same size under checkpointDir (the worker still has the checkpoint
    // mounted for config.json / tokenizer.json). Catches a wrong or renamed
    // checkpoint on the worker before we dereference the wrong bytes.
    const std::filesystem::path dir{std::string{checkpointDir}};
    for (const auto& sh : manifest.shards) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(dir / sh.name, ec);
        if (ec || sz != sh.bytes) {
            throw std::runtime_error(
                "InferenceEngine::loadModelAttachedNvfp4: local shard '" +
                sh.name + "' missing or size " + std::to_string(ec ? 0 : sz) +
                " != Munin-advertised " + std::to_string(sh.bytes) +
                " — wrong checkpoint mounted on the worker, or Munin loaded a "
                "different revision. Refusing attach.");
        }
    }

    // Reconstruct the checkpoint from the imported shm chunks — each shard's
    // raw *.safetensors image is a span inside chunkBases[chunkIndex].
    std::vector<core::safetensors::SafetensorsModel::ShardImage> images;
    images.reserve(manifest.shards.size());
    for (const auto& sh : manifest.shards) {
        if (sh.chunkIndex >= chunkBases.size()) {
            throw std::runtime_error(
                "InferenceEngine::loadModelAttachedNvfp4: shard '" + sh.name +
                "' references chunk " + std::to_string(sh.chunkIndex) +
                " but only " + std::to_string(chunkBases.size()) +
                " chunk base(s) were imported");
        }
        const auto* base = static_cast<const std::uint8_t*>(chunkBases[sh.chunkIndex]);
        images.push_back({sh.name,
                          std::span<const std::uint8_t>(base + sh.chunkOffset, sh.bytes)});
    }
    core::safetensors::SafetensorsModel sm;
    sm.openFromShards(
        std::span<const core::safetensors::SafetensorsModel::ShardImage>(
            images.data(), images.size()),
        manifest.declaredTotalSize);

    MM_LOG_INFO("engine",
                "loadModelAttachedNvfp4: reconstructed {} shard(s) ({} tensors) "
                "from shm, materialising via the NVFP4 loader",
                images.size(), sm.tensorCount());

    // The materialization reads the shards from `sm` (shm-backed) and uploads
    // BF16 to the device; the text sidecars come from the local checkpointDir.
    applyEarlyLoaderProfileFlags();
    {
        core::gpu::ScopedAllocCategory _wc{core::gpu::AllocCategory::Weights};
        engine::Nvfp4Loader::load(*this, checkpointDir, tokenizerGguf, &sm);
        engine::Nvfp4Loader::compactAfterLoad(*this);   // 7.2.5
    }
    finalizeLoad();
#endif // MIMIRMIND_HAVE_CUDA
}

void InferenceEngine::finalizeLoad() {
    bakeFinalLogitSoftcap();
    logLoadDiagnostics();
    applyRunes();   // 7.1 Futhark — before ANY derived weight copy is built
    prepareL0ComputePath();
    applyCudaProfile();

    // Pick the arch backend now that weights are available. Returns
    // nullptr for unsupported architectures so generate() can refuse
    // gracefully with the original architecture string in the error.
    // Schicht 5.1 — arch backends now consume ComputeOps / ComputeMatmul
    // through the base. `_ops` / `_gmm` are unique_ptr<Base>, deref-passes
    // the referenced instance. OpProfiler is still L0-only (guarded on
    // ctor); if a HIP model-load path lands (Schicht 5.2+ around
    // GgufReader), the profiler needs its own backend-neutral variant.
    _backend = arch::createArchBackend(
        _config.architecture, _config, *_weights, _fusedQkv.get(),
        *_ops, *_gmm, _opProfiler.value(), _cfg.features.moeGroup,
        _cfg.features.moeFusedDown != core::config::TriState::Disable);
    attachQwen4ExpPleTable();
    installRuneSteers();
    installRuneExpertMasks();
    installRuneLowRanks();
    installConditionalSteers({});

    _modelLoaded = true;
    // Defensive: a previous model's KV state must not survive into the
    // new model. The current API throws on loadModel-while-loaded so
    // this is theoretical, but it keeps the invariant local.
    resetCache();
    MM_LOG_INFO("engine",
                "loadModel: ready — arch={} blocks={} d_model={} ff={} heads={} kv={}",
                _config.architecture, _config.blockCount,
                _config.embeddingLength, _config.feedForwardLength,
                _config.headCount, _config.headCountKv);

    probeBatchCapacity();
}

void InferenceEngine::refuseRunesOnSharedWeights() const {
    if (_runePaths.empty()) {
        return;
    }
    // Munin-attached weights live in memory shared with the daemon and every
    // other attached worker; patching them in place would change the model
    // for all of them. Runes on attached loads need a copy-on-write overlay
    // (follow-up) — until then refuse loudly instead of silently skipping.
    throw std::runtime_error(
        "InferenceEngine: model '" + _modelIdHint + "' has " +
        std::to_string(_runePaths.size()) +
        " rune(s) configured, but runes are not supported on Munin-attached "
        "(shared) weights yet. Load the model standalone or remove `runes`.");
}

void InferenceEngine::installRuneSteers() {
    _runeSteerDev.clear();
    if (_runeSteerHost.empty()) {
        return;
    }
    if (!_backend) {
        throw std::runtime_error("Futhark: rune steer overlay needs an arch backend "
                                 "(architecture '" + _config.architecture + "')");
    }
    const std::size_t dModel = _config.embeddingLength;
    std::vector<std::pair<std::size_t, const float*>> steers;
    _runeSteerDev.reserve(_runeSteerHost.size());
    for (const auto& [block, values] : _runeSteerHost) {
        if (block >= _config.blockCount) {
            throw std::runtime_error("Futhark: steer on block " + std::to_string(block) +
                                     " but the model has " +
                                     std::to_string(_config.blockCount) + " blocks");
        }
        if (values.size() != dModel) {
            throw std::runtime_error("Futhark: steer on block " + std::to_string(block) +
                                     " has " + std::to_string(values.size()) +
                                     " values, model d_model is " + std::to_string(dModel));
        }
        _runeSteerDev.push_back(_ops->allocate(dModel * sizeof(float)));
        _ops->uploadHostBytes(_runeSteerDev.back().as<float>(), values.data(),
                              dModel * sizeof(float));
        steers.emplace_back(block, _runeSteerDev.back().as<float>());
        MM_LOG_INFO("futhark", "model '{}': steer overlay after block {} (||v|| applied "
                    "on every forward path)", _modelIdHint, block);
    }
    _backend->setResidualSteers(*_ops, dModel, steers);
    _runeSteerHost.clear();
}

void InferenceEngine::installConditionalSteers(
    const std::vector<core::rune::RuneCondSteer>& extra) {
    if (_runeCondSteers.empty() && extra.empty()) {
        if (_backend) {
            _backend->clearConditionalSteers();
        }
        _runeCondDev.clear();
        _previewCondOffset = 0;
        return;
    }
    if (!_backend) {
        throw std::runtime_error("Futhark: projection / conditional steer needs an arch "
                                 "backend (architecture '" + _config.architecture + "')");
    }
    if (_ops->runeSteerOps() == nullptr) {
        throw std::runtime_error("Futhark: model '" + _modelIdHint + "' has projection / "
                                 "conditional steer runes, but this compute backend has no "
                                 "IRuneSteerOps (CPU and CUDA only)");
    }
    const std::size_t dModel = _config.embeddingLength;
    std::vector<arch::ArchBackend::SteerCondition>   conds;
    std::vector<arch::ArchBackend::ConditionalSteer> steers;
    std::vector<compute::ComputeBuffer>              dev;
    auto upload = [&](const std::vector<float>& v) -> const float* {
        dev.push_back(_ops->allocate(dModel * sizeof(float)));
        _ops->uploadHostBytes(dev.back().as<float>(), v.data(), dModel * sizeof(float));
        return dev.back().as<float>();
    };
    std::size_t condCount = 0;
    auto add = [&](const core::rune::RuneCondSteer& st, bool preview) {
        const std::string where = std::string{preview ? "preview" : "Futhark"} +
                                  ": conditional steer on block " + std::to_string(st.block);
        if (st.block >= _config.blockCount ||
            (st.hasCondition && st.conditionBlock >= _config.blockCount)) {
            throw std::runtime_error(where + " but the model has " +
                                     std::to_string(_config.blockCount) + " blocks");
        }
        if (st.values.size() != dModel ||
            (st.hasCondition && st.condition.size() != dModel)) {
            throw std::runtime_error(where + ": vector length != d_model " +
                                     std::to_string(dModel));
        }
        arch::ArchBackend::ConditionalSteer cs;
        cs.block   = st.block;
        cs.project = st.mode == core::rune::RuneSteerMode::Project;
        cs.values  = upload(st.values);
        cs.alpha   = st.alpha;
        if (st.hasCondition) {
            conds.push_back({st.conditionBlock, upload(st.condition), st.threshold});
            cs.condition = static_cast<int>(conds.size() - 1);
            ++condCount;
        }
        steers.push_back(cs);
        MM_LOG_INFO("futhark", "model '{}': {} {} steer after block {}{}", _modelIdHint,
                    preview ? "preview" : "rune", cs.project ? "projection" : "add",
                    st.block,
                    st.hasCondition ? " gated on cos(x_" + std::to_string(st.conditionBlock) +
                                      ", c) > " + std::to_string(st.threshold)
                                    : std::string{});
    };
    for (const auto& st : _runeCondSteers) {
        add(st, false);
    }
    _previewCondOffset = condCount;
    for (const auto& st : extra) {
        add(st, true);
    }
    _backend->setConditionalSteers(*_ops, dModel, std::move(conds), std::move(steers));
    _runeCondDev = std::move(dev);
}

void InferenceEngine::setPreviewConditionalSteers(
    std::vector<core::rune::RuneCondSteer> extra) {
    _gmm->sync();   // no in-flight forward may still read the old overlay buffers
    installConditionalSteers(extra);
}

std::vector<float> InferenceEngine::previewConditionScores(std::size_t i,
                                                           std::size_t rows) const {
    if (!_backend) {
        throw std::runtime_error("previewConditionScores: no arch backend");
    }
    return _backend->readConditionScores(_previewCondOffset + i, rows);
}

void InferenceEngine::installRuneExpertMasks() {
    _runeMaskDev.clear();
    if (_runeMaskHost.empty()) {
        return;
    }
    if (!_backend) {
        throw std::runtime_error("Futhark: rune expert mask needs an arch backend "
                                 "(architecture '" + _config.architecture + "')");
    }
    const std::size_t nExperts = _config.expertCount;
    const std::size_t topK     = _config.expertUsedCount;
    if (nExperts == 0) {
        throw std::runtime_error("Futhark: expert mask rune on model '" + _modelIdHint +
                                 "', which has no MoE experts");
    }
    std::vector<std::pair<std::size_t, const float*>> masks;
    _runeMaskDev.reserve(_runeMaskHost.size());
    for (const auto& [block, keep] : _runeMaskHost) {
        const std::string where = "Futhark: expert mask on block " + std::to_string(block);
        if (block >= _config.blockCount) {
            throw std::runtime_error(where + " but the model has " +
                                     std::to_string(_config.blockCount) + " blocks");
        }
        if (keep.size() != nExperts) {
            throw std::runtime_error(where + " has " + std::to_string(keep.size()) +
                                     " experts, the model has " + std::to_string(nExperts));
        }
        std::vector<float> bias(nExperts, 0.0F);
        std::size_t        kept = 0;
        for (std::size_t e = 0; e < nExperts; ++e) {
            if (keep[e] != 0) {
                ++kept;
            } else {
                bias[e] = arch::ArchBackend::kExpertMaskedLogit;
            }
        }
        // Top-K must still find K real experts, or the router would pick masked
        // ones (with ~0 weight) and the block would silently degrade.
        if (kept < topK) {
            throw std::runtime_error(where + " keeps " + std::to_string(kept) +
                                     " experts, fewer than top-K " + std::to_string(topK));
        }
        _runeMaskDev.push_back(_ops->allocate(nExperts * sizeof(float)));
        _ops->uploadHostBytes(_runeMaskDev.back().as<float>(), bias.data(),
                              nExperts * sizeof(float));
        masks.emplace_back(block, _runeMaskDev.back().as<float>());
        MM_LOG_INFO("futhark", "model '{}': block {} router masks {} of {} experts",
                    _modelIdHint, block, nExperts - kept, nExperts);
    }
    _backend->setExpertMasks(*_ops, nExperts, masks);
    _runeMaskHost.clear();
}

void InferenceEngine::installRuneLowRanks() {
    _runeLowRankDev.clear();
    if (_runeLowRankHost.empty()) {
        return;
    }
    if (!_backend || !_backend->supportsLowRank()) {
        throw std::runtime_error("Futhark: lowrank runes are not implemented for architecture '" +
                                 _config.architecture + "' yet");
    }
    std::vector<arch::ArchBackend::LowRankOverlay> overlays;
    const auto upload = [this](const std::vector<float>& v) {
        _runeLowRankDev.push_back(_ops->allocate(v.size() * sizeof(float)));
        _ops->uploadHostBytes(_runeLowRankDev.back().as<float>(), v.data(), v.size() * sizeof(float));
        return static_cast<const float*>(_runeLowRankDev.back().as<float>());
    };
    for (const auto& lr : _runeLowRankHost) {
        // Target spelling: blk.<i>.<tensor>.
        const std::string& t = lr.target;
        const auto dot = t.find('.', 4);
        std::size_t block = 0;
        bool ok = t.rfind("blk.", 0) == 0 && dot != std::string::npos && dot > 4;
        if (ok) {
            try {
                block = static_cast<std::size_t>(std::stoul(t.substr(4, dot - 4)));
            } catch (const std::exception&) {
                ok = false;
            }
        }
        if (!ok || block >= _config.blockCount) {
            throw std::runtime_error("Futhark: lowrank target '" + t +
                                     "' is not a projection 'blk.<i>.<tensor>' of this model");
        }
        arch::ArchBackend::LowRankOverlay o;
        o.block  = block;
        o.tensor = t.substr(dot + 1);
        o.rank   = lr.rank;
        o.in     = lr.in;
        o.out    = lr.out;
        o.a      = upload(lr.a);
        o.b      = upload(lr.b);
        overlays.push_back(std::move(o));
        MM_LOG_INFO("futhark", "model '{}': lowrank rank {} on {} [{} x {}]", _modelIdHint,
                    lr.rank, t, lr.out, lr.in);
    }
    _backend->setLowRanks(*_ops, *_gmm, std::move(overlays));
    _runeLowRankHost.clear();
}

void InferenceEngine::applyRunes() {
    if (_runePaths.empty()) {
        return;
    }
    const std::vector<std::string> paths = std::move(_runePaths);
    _runePaths.clear();
    const std::string base = std::move(_runeBaseFingerprint);
    _runeBaseFingerprint.clear();
    if (base.empty()) {
        throw std::runtime_error("Futhark: no base fingerprint for this load path — "
                                 "cannot bind runes");
    }

    core::rune::FutharkDeviceIo io;
    io.readback = [this](void* dst, const void* src, std::size_t n) {
        _ops->readbackToHost(dst, src, n);
    };
    io.upload = [this](void* dst, const void* src, std::size_t n) {
        if (_weightsReadOnly) {
            // 7.2.3: the weights are another process's read-only arena.
            throw std::runtime_error(
                "rune rewrites base tensor bytes, but this engine runs on a "
                "read-only shared weight arena — only overlay runes (lowrank, "
                "steer, expert mask) apply on attached weights");
        }
        _ops->uploadHostBytes(dst, src, n);
    };
    core::rune::Futhark futhark{std::move(io)};
    auto res = futhark.applyFiles(paths, base, *_weights);
    if (!res) {
        MM_LOG_ERROR("futhark", "model '{}': rune apply failed: {}", _modelIdHint,
                     res.error());
        throw std::runtime_error("Futhark: " + res.error());
    }
    _runeSteerHost.clear();
    _runeMaskHost.clear();
    _runeCondSteers.clear();
    _runeLowRankHost.clear();
    for (const auto& rep : res->reports) {
        MM_LOG_INFO("futhark", "model '{}': rune '{}' applied — {} op(s), {} tensor(s), "
                    "{} steer overlay(s), {} projection/conditional steer(s), {} expert "
                    "mask(s)", _modelIdHint, rep.runeName, rep.opsApplied,
                    rep.touched.size(), rep.steers.size(), rep.condSteers.size(),
                    rep.expertMasks.size());
        _runeCondSteers.insert(_runeCondSteers.end(), rep.condSteers.begin(),
                               rep.condSteers.end());
        _runeLowRankHost.insert(_runeLowRankHost.end(), rep.lowRanks.begin(),
                                rep.lowRanks.end());
        for (const auto& m : rep.expertMasks) {
            auto& acc = _runeMaskHost[m.block];
            if (acc.empty()) {
                acc = m.keep;
            } else if (acc.size() != m.keep.size()) {
                throw std::runtime_error("Futhark: expert masks for block " +
                                         std::to_string(m.block) + " differ in length");
            } else {
                for (std::size_t e = 0; e < acc.size(); ++e) {
                    acc[e] = static_cast<std::uint8_t>(acc[e] & m.keep[e]);
                }
            }
        }
        for (const auto& st : rep.steers) {
            auto& acc = _runeSteerHost[st.block];
            if (acc.empty()) {
                acc.assign(st.values.size(), 0.0F);
            }
            if (acc.size() != st.values.size()) {
                throw std::runtime_error("Futhark: steer vectors for block " +
                                         std::to_string(st.block) + " differ in length");
            }
            for (std::size_t i = 0; i < acc.size(); ++i) {
                acc[i] += st.values[i];
            }
        }
        for (const auto& t : rep.touched) {
            MM_LOG_INFO("futhark", "  {}: {} -> {}", t.name, t.hashBefore, t.hashAfter);
        }
    }
    _runesTouchedBase = _runesTouchedBase || res->tensorsUploaded > 0;
    MM_LOG_INFO("futhark", "model '{}': {} rune(s) over base '{}', uploaded {} tensor(s) "
                "/ {} bytes", _modelIdHint, res->reports.size(), base,
                res->tensorsUploaded, res->bytesUploaded);
}

void InferenceEngine::bakeFinalLogitSoftcap() {
    // Bake the final-logit softcap from LlmConfig into the engine field
    // that the sampler + spec-dec verify read. `MIMIRMIND_DISABLE_SOFTCAP=1`
    // is a correctness rollback — clears the value to zero so we get
    // the pre-fix behaviour (argmax stays correct, sampling distribution
    // reverts to the too-sharp shape).
    _finalLogitSoftcap = _config.finalLogitSoftcap;
    if (_finalLogitSoftcap > 0.0F) {
        if (const char* env = std::getenv("MIMIRMIND_DISABLE_SOFTCAP");
            env != nullptr && env[0] != '\0' && env[0] != '0') {
            MM_LOG_WARN("engine",
                        "MIMIRMIND_DISABLE_SOFTCAP set — dropping "
                        "final_logit_softcap {} (sampling distribution "
                        "will diverge from llama.cpp reference)",
                        _config.finalLogitSoftcap);
            _finalLogitSoftcap = 0.0F;
        } else {
            MM_LOG_INFO("engine",
                        "final_logit_softcap = {} (applied to sampler + "
                        "spec-dec verify)",
                        _finalLogitSoftcap);
        }
    }
}

void InferenceEngine::logLoadDiagnostics() {
    // One-shot architecture diagnostic. For gemma4 also dump the first
    // shared-KV block (block 5 in the standard 26B-A4B layout) — we
    // need to see if its Q tensor has a different output dim than block 0,
    // which would tell us full-attention layers use head_dim_full while
    // SWA layers use head_dim_swa.
    logBlockTensorInventory(_reader, 0);
    if (_config.architecture == "gemma4" && _config.blockCount > 5) {
        logBlockTensorInventory(_reader, 5);
    }
    logTensorTaxonomy(_reader);
}

void InferenceEngine::prepareL0ComputePath() {
    // M5i.B: Try to fuse per-block attn_q/k/v weights so the QKV
    // projections can dispatch as one matmul. The class no-ops when
    // `features.fusedQkv` is false or when a block doesn't qualify
    // (missing tensors, mismatched types).
    // Gemma 4 E4B (and any future arch with shared-KV layers) skips
    // fusion for the trailing reuse-KV blocks. E4B also mixes attn_q
    // (Q6_K/Q4_K) with attn_k (Q5_K) per own-KV block, which would kill
    // fusion entirely — the requant-to-Q8_0 path rescues those blocks
    // at load time (quality neutral-to-better, ~70 MiB overhead on E4B).
    // Schicht 5.4 — FusedQkvWeights + load-time diagnostics are L0-only.
    // On HIP `_fusedQkv` stays nullptr (downstream code already handles
    // "fusion off"). selfTest / autotune / autotune-KTile-Q8 stay skipped
    // — they exercise the L0 SPV kernels via UsmAllocator; the HIP-side
    // equivalents don't exist yet and aren't blockers for a load attempt.
#ifdef MIMIRMIND_HAVE_L0
    if (_computeCtx->kind() == core::backend::BackendKind::LevelZero) {
        const bool requantToQ8_0 =
            (_config.architecture == "gemma4") && (_config.sharedKvLayers > 0);
        _fusedQkv = std::make_unique<model::FusedQkvWeights>(
            *_weights, allocator(), _config.blockCount,
            _cfg.features.fusedQkv,
            _config.sharedKvLayers, requantToQ8_0,
            /*q8_0ReorderEnabled=*/
            _cfg.features.q8_0Reorder != core::config::TriState::Disable);

        // M8.K.Q8_0-Reorder Phase 5b — register every fused-QKV block that
        // grew a reorder-layout copy with GpuOps so the /v1/system/status
        // .kernels.q8_0_reorder counter reflects the real number of
        // tensors on the reorder path. One note per block keeps the
        // tensor-count accurate (~24 fused blocks in E4B post-shared-KV
        // filtering) instead of collapsing them into a single hit.
        for (std::size_t b = 0; b < _fusedQkv->numBlocks(); ++b) {
            const auto* blk = _fusedQkv->at(b);
            if (blk == nullptr || blk->reorderUsmPtr == nullptr) continue;
            _ops->noteQ8_0ReorderApplied(
                blk->reorderBytes,
                "fused_qkv[" + std::to_string(b) + "]");
        }

        // M5i.D: Load-time self-tests of the GPU compute path. selfTest
        // verifies every non-matmul GPU op against a CPU reference on a
        // tiny fixed input — catches broken SPV loads and driver bugs on
        // unfamiliar iGPU µarchs. autotune runs a matvec-vs-GEMM micro-
        // bench (with its own parity gate) and pins the dispatch decision
        // per QuantType. Honours `features.gemm` / `features.dp4a`.
        l0Ops().selfTest(allocator());

        // M-Probe.1 — persisted autotune pick from the offline probe artefact.
        const core::config::FeatureSettings tunedFeatures =
            l0AutotuneFeatures();
        l0Gmm().autotune(allocator(), _config.embeddingLength, tunedFeatures);
    } else {
        MM_LOG_INFO("engine",
                    "non-L0 backend ({}) — skipping FusedQkvWeights, "
                    "GPU-op self-test, and matmul autotune (L0-only paths)",
                    core::backend::BackendRegistry::name(_computeCtx->kind()));
    }
#else
    // No L0 compiled in — same "skipped" info line for parity with the
    // else branch above. FusedQkv, selfTest, autotune are all L0-native.
    MM_LOG_INFO("engine",
                "non-L0 backend ({}) — skipping FusedQkvWeights, "
                "GPU-op self-test, and matmul autotune (L0-only paths)",
                core::backend::BackendRegistry::name(_computeCtx->kind()));
#endif
}

#ifdef MIMIRMIND_HAVE_L0
core::config::FeatureSettings InferenceEngine::l0AutotuneFeatures() const {
    // M-Probe.1 — consult the offline probe artefact for this exact HW
    // (fingerprint-matched). A hit lets us apply the persisted
    // kernel-variant decision and skip the online autotune bench;
    // behaviour-identical on matching hardware, just faster startup. A
    // miss (the default — no artefact deployed) falls straight through to
    // the normal online autotune, so this is inert until an operator runs
    // `mimirmind-probe --sweep` and deploys the result.
    core::config::FeatureSettings tunedFeatures = _cfg.features;
    // HW profile only — the per-model overlay carries no autotune pick.
    const ResolvedProfile profile =
        ProfileOverlayApplier::resolve(*_computeCtx, /*modelIdHint=*/{});
    const std::string& fp    = profile.fingerprint;
    const std::string& dir   = profile.dir;
    const auto&        picks = profile.picks;
    ProfileOverlayApplier::logDrift(profile);
    if (picks && picks->hasAutotune && picks->gemmNeverForAllMatmul &&
        tunedFeatures.gemm == core::config::TriState::Auto) {
        tunedFeatures.gemm = core::config::TriState::Disable;
        MM_LOG_INFO("probe",
                    "probe artefact HIT (fp={} model='{}' status={}) — "
                    "applying persisted pick (GEMM never wins, matvec "
                    "everywhere); skipping the online autotune bench",
                    fp, picks->modelId, picks->probeStatus);
    } else if (picks) {
        MM_LOG_INFO("probe",
                    "probe artefact for fp={} has no actionable pick "
                    "(hasAutotune={}, gemmNever={}) — online autotune",
                    fp, picks->hasAutotune, picks->gemmNeverForAllMatmul);
    } else {
        MM_LOG_INFO("probe",
                    "no probe artefact for fp={} under {} — online "
                    "autotune (run mimirmind-probe --sweep to generate)",
                    fp, dir);
    }
    return tunedFeatures;
}
#endif

void InferenceEngine::applyCudaProfile() {
    // M-Probe.1 / 5.19 — HW-fingerprint + per-HW profile lookup + Layer-2
    // flag-apply for the CUDA backend. prepareL0ComputePath() computes the
    // fingerprint and applies its persisted GEMM-vs-vec pick; CUDA has no online
    // autotune (dense -> cuBLAS, MoE -> specialised NVFP4/FP4-TC kernels), so
    // here the profile drives the parity-gated prefill fast-path flags instead.
    // Only flags the profile opts into ("apply": true) are applied, and never
    // over an explicit env (env = debug override, wins) — so lossy /
    // precision-unvalidated flags stay opt-in until the goldset (Increment C).
    // Keeping them out of the ephemeral container env is the whole point: a
    // from-scratch restart can no longer silently drop the fast prefill path.
    // See ADR decisions/2026-08-21-hw-fingerprint-perf-profiles.
    if (_computeCtx->kind() != core::backend::BackendKind::Cuda) {
        return;
    }
    const ResolvedProfile profile =
        ProfileOverlayApplier::resolve(*_computeCtx, _modelIdHint);
    if (!profile.picks) {
        // WARN, not INFO: on CUDA the profile carries the serving fast paths, and
        // a silent miss cost GB10 prod its Layer-2 flags twice (5.19.1).
        MM_LOG_WARN("probe",
                    "HW fingerprint={} hw-class={} backend=Cuda — per-HW profile "
                    "not deployed under {} (run mimirmind-probe)",
                    profile.fingerprint, profile.hwClass, profile.dir);
        ProfileOverlayApplier::logDrift(profile);
        return;
    }
    MM_LOG_INFO("probe",
                "HW fingerprint={} backend=Cuda — per-HW profile FOUND "
                "under {}{}, applying Layer-2 flags (explicit env wins)",
                profile.fingerprint, profile.dir,
                profile.viaHwClass ? " via hw-class " + profile.hwClass
                                   : std::string{});
    ProfileOverlayApplier::logDrift(profile);
    if (profile.overlayMerged) {
        MM_LOG_INFO("probe",
                    "  per-model overlay FOUND for '{}' — merged "
                    "(model wins over HW profile)",
                    _modelIdHint);
    }
    ProfileOverlayApplier{*_ops, *_gmm, _config}.apply(*profile.picks);
}

void InferenceEngine::attachQwen4ExpPleTable() {
    // 5.27 I-4: for qwen4_exp, host-mmap the off-VRAM PLE n-gram table and hand
    // it to the backend (with the ple gguf layer + eos). No-op for other archs /
    // GGUF loads (empty _pleCheckpointDir). The table stays on disk (page-cache);
    // only the ~16 rows/token the gather touches ever fault in.
    if (_config.architecture == "qwen4_exp" && !_config.pleLayerIds.empty()
        && !_pleCheckpointDir.empty()) {
        auto* q4e = dynamic_cast<arch::Qwen4ExpBackend*>(_backend.get());
        if (q4e != nullptr) {
            const int pleGgufLayer = static_cast<int>(_config.pleLayerIds[0]) - 1;
            const std::size_t ngramHeads =
                (_config.ngramSize - 1) * _config.headsPerNgram;
            const std::size_t cols =
                ngramHeads != 0 ? _config.pleEmbedDim / ngramHeads : 0;
            runtime::nvfp4::PleNgramTable table;
            table.open(_pleCheckpointDir,
                       "model.language_model.layers." + std::to_string(pleGgufLayer),
                       cols);
            const std::int64_t rows = table.rowsTotal();
            q4e->setPleTable(std::move(table), pleGgufLayer,
                             static_cast<std::int64_t>(_tokenizer.eosId()));
            MM_LOG_INFO("engine",
                        "loadModel: qwen4_exp PLE table host-mmap'd off-VRAM "
                        "(layer {}, {} rows x {} cols)", pleGgufLayer, rows, cols);
        }
    }
}

void InferenceEngine::probeBatchCapacity() {
    // M-Startup.CapacityProbe — HW-roofline probe + serving-class gate.
    // Backend-agnostic: takes scalar inputs, so the probe lib doesn't
    // link against any backend SDK. Log both the raw estimate and the
    // gate decision so operators see WHY serving-class did or didn't
    // light up. `dtypeBytes` for KV: 2 (FP16) is the target of M10.2
    // Phase 0 and matches what M-Cuda.Batch will use — safe estimator
    // even while _kvDtype is still F32 today (over-estimates batch, not
    // under, so the gate stays conservative).
    const std::size_t bwGBps      = _computeCtx->bandwidthGBps();
    // Reader-borrowed (GGUF) path fills totalTensorBytes(); the non-GGUF
    // (NVFP4 -> synthesised tensors) path leaves the reader empty, so fall
    // back to the resident weight footprint from the WeightsMap. Without
    // this the probe sees weight=0, reports "insufficient probe data", and
    // pins serving-class off on the Spark NVFP4 path.
    std::size_t weightBytes = _reader.totalTensorBytes();
    if (weightBytes == 0 && _weights.has_value()) {
        weightBytes = _weights->totalTensorBytes();
    }
    const std::size_t kvPerTok    = _config.kvBytesPerToken(/*dtypeBytes=*/2);
    const std::size_t ctx         = _maxContextTokens > 0 ? _maxContextTokens
                                                          : _config.contextLength;
    // Free device memory (0 on backends that can't report it) makes the
    // probe size the batch from real headroom instead of a bandwidth
    // tier. On a co-resident multi-model host this is an upper bound
    // (load-order dependent) — the probe reserves a conservative
    // fraction and operators pin an exact cap via
    // MIMIRMIND_SERVING_MAXBATCH; see BatchCapacityProbe::estimate.
    const std::size_t freeMemBytes = _computeCtx->deviceFreeMemoryBytes();
    _batchCapacity = runtime::serving::BatchCapacityProbe::estimate(
        bwGBps, weightBytes, kvPerTok, ctx, freeMemBytes);

    gateServingClass();

    using core::config::TriState;
    MM_LOG_INFO("serving",
                "BatchCapacityProbe: {}", _batchCapacity.reasoning);
    MM_LOG_INFO("serving",
                "serving-class {} (config.enableBatching={}, minBatch={}, probeRecommended={})",
                _servingClassEnabled ? "ENABLED" : "disabled",
                _cfg.serving.enableBatching == TriState::Auto    ? "auto"
              : _cfg.serving.enableBatching == TriState::Force   ? "force"
                                                                 : "disable",
                _cfg.serving.minBatchForEnable,
                _batchCapacity.servingClassRecommended);
}

void InferenceEngine::gateServingClass() {
    // Config gate — Auto respects the probe, Force overrides on
    // (with a warning if the probe disagreed), Disable overrides off.
    // No user-per-request toggle (feedback_no_user_toggles).
    using core::config::TriState;
    switch (_cfg.serving.enableBatching) {
        case TriState::Auto:
            _servingClassEnabled = _batchCapacity.servingClassRecommended
                && _batchCapacity.sustainableBatch >= _cfg.serving.minBatchForEnable;
            break;
        case TriState::Force:
            _servingClassEnabled = true;
            if (!_batchCapacity.servingClassRecommended) {
                MM_LOG_WARN("serving",
                            "serving.enableBatching=force but probe reports "
                            "sustainableBatch={} < minBatchForEnable={} — "
                            "enabling anyway on operator request",
                            _batchCapacity.sustainableBatch,
                            _cfg.serving.minBatchForEnable);
            }
            break;
        case TriState::Disable:
            _servingClassEnabled = false;
            break;
    }

    // E2 guard — Bragi-v1 restricted serving-class (continuous batching)
    // to CUDA. M9.1 relaxes it: a non-CUDA backend that implements the
    // NEUTRAL synchronized batched decode (Gemma 4 MoE on L0/Xe-LPG,
    // served through the non-paged slab substrate) is now a valid
    // serving-class substrate. HIP/CPU and non-batched L0 archs (qwen2)
    // still stay single-session — they have no runBlockBatched.
    const bool neutralBatched =
        _backend != nullptr && _backend->capabilities().supportsBatchedDecode;
    if (_servingClassEnabled &&
        _computeCtx->kind() != core::backend::BackendKind::Cuda &&
        !neutralBatched) {
        const auto backendName =
            core::backend::BackendRegistry::name(_computeCtx->kind());
        // Downgrade to single-session + warn — even under Force, which now
        // applies PER-MODEL: a multi-model config may force batching for
        // its Gemma-4 MoE serving model while an auxiliary model whose
        // backend has no neutral batched decode (a non-CUDA qwen2, or
        // HIP/CPU) simply stays single-session, rather than aborting the
        // whole server. (Was a hard throw under Force before M9.1.)
        _servingClassEnabled = false;
        if (_cfg.serving.enableBatching == TriState::Force) {
            MM_LOG_WARN("serving",
                        "serving.enableBatching=force but backend '{}' has "
                        "no neutral batched decode — this model stays "
                        "single-session (force applies per-model; batchable "
                        "models still engage).", backendName);
        } else {
            MM_LOG_WARN("serving",
                        "batching would engage but backend '{}' is not CUDA "
                        "and has no neutral batched decode — falling back "
                        "to single-session.", backendName);
        }
    }
}

void InferenceEngine::resetCache() noexcept {
    if (_kvCache != nullptr) {
        _kvCache->reset();
    }
    _cachedTokens.clear();
    // 5.28.1.1: the SSM snapshot is tied to _cachedTokens; drop it so a fresh
    // conversation can never restore a stale recurrent state. (The state slab
    // itself is re-zeroed lazily by the backend on the next length==0 forward.)
    _ssmSnapValid = false;
    // 5.27 I-9a: clear any per-sequence forward context (qwen4_exp PLE n-gram
    // rolling context) so a fresh conversation starts clean. No-op for others.
    if (_backend != nullptr) {
        _backend->resetForwardContext();
    }
}

void InferenceEngine::setKvDtype(KvDtype dtype) {
    // F32 is unconditionally safe — bit-identical to pre-M10.2 behaviour.
    if (dtype == KvDtype::F32) {
        _kvDtype = dtype;
        return;
    }

    // FP16 and Q8_0 both require the model to route every own-KV block
    // through the fused-QKV → qkv_split_*[fp16|q8_0] path. Raw fp32
    // matmul writes and fp32 bias adds on non-fp32 K/V slots would
    // silently corrupt the cache. See F32-only-Pfade comments in
    // Qwen2Backend.cpp / GemmaBaseBackend.cpp (M10.2 Commit 5). This
    // guard catches the mismatch at startup instead of shipping
    // garbage tokens.
    // Q8_0 additionally requires kvDim % 32 == 0 per own-KV layer
    // because storage is block-based (32 elements per block); the
    // KvCache ctor also asserts this but the engine-side guard here
    // surfaces the specific dtype-vs-model mismatch with a clearer
    // error before the cache is even constructed.
    const char* dtypeName =
        (dtype == KvDtype::FP16) ? "FP16"
                                 : "Q8_0";
    if (!_modelLoaded) {
        throw std::runtime_error(
            std::string{"InferenceEngine::setKvDtype("} + dtypeName +
            "): loadModel() must run first — the guard needs to "
            "inspect fused-QKV and attn_k/v.bias coverage per block");
    }

    const auto kvSource = _backend->kvSourceLayerPerLayer();
    const bool hasSharedKvMap = !kvSource.empty();
    const auto kvDimPerLayer  = _backend->kvDimPerLayer();
    constexpr std::size_t kQ8BlockElements = 32;
    for (std::size_t b = 0; b < _config.blockCount; ++b) {
        // Shared-KV blocks never touch the K/V projection themselves —
        // they alias an earlier block's slot. The earlier own-KV block
        // is what actually matters, and it will be validated on its own
        // iteration.
        const bool ownsKv = !hasSharedKvMap || kvSource[b] == b;
        if (!ownsKv) {
            continue;
        }
        // M10.2 Phase 1a Commit 5 relaxation: Q8_0 routes both fused and
        // non-fused K/V writes through the fp32 staging buffers in
        // BlockBuffers (kFp32Scratch / vFp32Scratch), then folds each
        // row into a Q8_0 block via kv_quant_commit_q8_0. The Q8_0 slot
        // never sees a raw fp32 matmul, so fused-QKV is NOT required
        // for correctness under Q8_0. FP16 still needs fused-QKV
        // because a raw fp32 K/V matmul would land bytes directly in
        // an fp16-typed slot and corrupt it — the FP16 write path has
        // no staging redirect.
        // FP16 needs fused-QKV UNLESS the backend routes fp16 K/V writes
        // through an fp32 staging redirect (project→fp32 scratch→rmsnorm/rope
        // in fp32→kv_commit_fp16 cast), in which case a raw fp32 matmul never
        // lands in the fp16 slot. Qwen35's IMRoPE path does exactly this.
        const bool fp16StagingSafe = _backend->capabilities().supportsFp16KvStaging;
        if (dtype == KvDtype::FP16 && !fp16StagingSafe &&
            (_fusedQkv == nullptr || _fusedQkv->find(b) == nullptr)) {
            throw std::runtime_error(
                std::string{"InferenceEngine::setKvDtype("} + dtypeName +
                "): block " + std::to_string(b) +
                " has no fused-QKV entry — raw fp32 matmul would corrupt "
                "the fp16 K/V slot. Rebuild the model with fused-QKV weights "
                "(see FusedQkvWeights) or set runtime.kvDtype='q8_0' in "
                "config.json (which routes non-fused writes through fp32 "
                "staging) or leave runtime.kvDtype unset for the f32 default.");
        }
        if (_weights->findBlock(b, "attn_k.bias") != nullptr) {
            throw std::runtime_error(
                std::string{"InferenceEngine::setKvDtype("} + dtypeName +
                "): block " + std::to_string(b) +
                " carries attn_k.bias — the fp32 addBiasAsync would "
                "corrupt the K slot. Only bias-less K/V projections "
                "(Qwen 2.5+ style, Gemma family) are safe on non-F32 "
                "KV today.");
        }
        if (_weights->findBlock(b, "attn_v.bias") != nullptr) {
            throw std::runtime_error(
                std::string{"InferenceEngine::setKvDtype("} + dtypeName +
                "): block " + std::to_string(b) +
                " carries attn_v.bias — the fp32 addBiasAsync would "
                "corrupt the V slot. Only bias-less K/V projections "
                "(Qwen 2.5+ style, Gemma family) are safe on non-F32 "
                "KV today.");
        }
        if (dtype == KvDtype::Q8_0 &&
            b < kvDimPerLayer.size() &&
            kvDimPerLayer[b] % kQ8BlockElements != 0)
        {
            throw std::runtime_error(
                "InferenceEngine::setKvDtype(Q8_0): block " +
                std::to_string(b) + " kvDim=" +
                std::to_string(kvDimPerLayer[b]) +
                " is not a multiple of 32 — Q8_0 stores 32-element "
                "blocks so misaligned rows would straddle block "
                "boundaries. Use dtype=fp16 for this model.");
        }
    }

    _kvDtype = dtype;
    const std::size_t ownKvBlocks =
        _config.blockCount -
        (hasSharedKvMap ? _config.sharedKvLayers : 0);
    if (dtype == KvDtype::FP16) {
        MM_LOG_INFO("engine",
                    "setKvDtype: fp16 enablement guard passed — "
                    "{} own-KV blocks all fused, no attn_k/v.bias tensors",
                    ownKvBlocks);
    } else {
        // Q8_0 guard is intentionally lighter: fused-QKV is not required,
        // the non-fused path stages through kvKFp32Scratch/kvVFp32Scratch.
        std::size_t nFused = 0;
        for (std::size_t b = 0; b < _config.blockCount; ++b) {
            const bool ownsKv =
                !hasSharedKvMap || kvSource[b] == b;
            if (!ownsKv) continue;
            if (_fusedQkv != nullptr && _fusedQkv->find(b) != nullptr) {
                ++nFused;
            }
        }
        MM_LOG_INFO("engine",
                    "setKvDtype: q8_0 enablement guard passed — "
                    "{} own-KV blocks ({} fused, {} routed through fp32 "
                    "staging), no attn_k/v.bias tensors, "
                    "all kvDim are multiples of 32",
                    ownKvBlocks, nFused, ownKvBlocks - nFused);
    }

    // R5 — K-tile autotune for the packed Q8_0 GQA prefill kernel. Only
    // fires when features.flashPrefillKTileQ8 == 0 (autotune requested)
    // AND the model has a GQA shape AND we're actually running Q8_0 KV
    // storage. Guards inside `autotuneKTileQ8` early-out with an info
    // log for every other case. Uses SWA head_dim when available (most
    // Gemma 4 layers) since that's the geometry the packed kernel spends
    // most of its time on. L0-only — driven by the L0 kernel-bench path.
#ifdef MIMIRMIND_HAVE_L0
    if (_computeCtx->kind() == core::backend::BackendKind::LevelZero) {
        const std::size_t autotuneHeadDim = static_cast<std::size_t>(
            _config.keyLengthSwa > 0 ? _config.keyLengthSwa
                                     : _config.keyLength);
        l0Ops().autotuneKTileQ8(allocator(),
                             static_cast<std::size_t>(_config.headCount),
                             static_cast<std::size_t>(_config.headCountKv),
                             autotuneHeadDim,
                             _kvDtype);
    }
#endif
}

void InferenceEngine::ensureCapacity(std::size_t maxT, std::size_t Tp,
                                     std::size_t maxNew,
                                     std::size_t vocab_lm, std::size_t d_model) {
    // KvCache + cachedTokens: lifetime-critical. Allocate once at the
    // configured _maxContextTokens; never realloc on request growth.
    // This is the change that makes multi-turn prefix reuse actually
    // work — previously a growing prompt or max_tokens would trip the
    // realloc-and-reset path and lose every cached token.
    if (_kvCache == nullptr) {
        _kvCache = std::make_unique<KvCache>(
            *_ops, _maxContextTokens,
            _backend->kvDimPerLayer(),
            _backend->kvSourceLayerPerLayer(),
            _kvDtype);
        const char* dtypeLabel = "f32";
        if (_kvDtype == KvDtype::FP16) dtypeLabel = "fp16";
        else if (_kvDtype == KvDtype::Q8_0) dtypeLabel = "q8_0";
        MM_LOG_INFO("kvcache",
                    "pre-allocated for {} tokens dtype={} "
                    "(set via runtime.maxContextTokens / runtime.kvDtype)",
                    _maxContextTokens, dtypeLabel);

        // Multi-entry prefix cache — allocate N-1 backup KvCaches so
        // interleaved conversations each keep a warm prefix (opt-in via
        // MIMIRMIND_PREFIX_CACHE_SLOTS). Pure-attention only: SSM/GDN
        // backends force lcp=0 and must never carry a stale recurrence.
        _prefixSlots = 1;
        if (!_backend->capabilities().needsSsmScratch) {
            if (const char* s = std::getenv("MIMIRMIND_PREFIX_CACHE_SLOTS")) {
                const long v = std::atol(s);
                if (v > 1) _prefixSlots = static_cast<std::size_t>(v);
            }
        }
        for (std::size_t i = 1; i < _prefixSlots; ++i) {
            _prefixBackups.push_back(PrefixSlot{
                std::make_unique<KvCache>(
                    *_ops, _maxContextTokens,
                    _backend->kvDimPerLayer(),
                    _backend->kvSourceLayerPerLayer(), _kvDtype),
                {}, 0});
        }
        if (_prefixSlots > 1) {
            MM_LOG_INFO("kvcache",
                        "multi-entry prefix cache: {} slots "
                        "(1 active + {} backup KvCache @ {} tokens each)",
                        _prefixSlots, _prefixSlots - 1, _maxContextTokens);
        }
    }

    // Per-sequence GatedDeltaNet recurrent state (hybrid-recurrent models
    // only). Like the KvCache, allocated once — its size is
    // context-length-independent — and it lives here rather than inside the
    // transient BlockBuffers so it survives scratch reallocation and can
    // become one-per-sequence for multi-tenant serving.
    if (_ssmState == nullptr && _backend->capabilities().needsSsmScratch) {
        _ssmState = std::make_unique<SsmState>(
            *_ops, _config.blockCount,
            _config.ssmStateElemsPerLayer(),
            _config.ssmConvStateElemsPerLayer());
        MM_LOG_INFO("ssmstate",
                    "pre-allocated per-sequence GatedDeltaNet state "
                    "({} layers, {}+{} elems/layer)",
                    _config.blockCount,
                    _config.ssmStateElemsPerLayer(),
                    _config.ssmConvStateElemsPerLayer());
    }

    // Hard cap: a request that doesn't fit gets a clear error rather
    // than silently overflowing the cache. Operator can raise
    // `runtime.maxContextTokens` in config.json if the workload needs it.
    if (Tp + maxNew + 4 > _maxContextTokens) {
        throw std::runtime_error(
            "generate: request needs " + std::to_string(Tp + maxNew + 4) +
            " tokens of KV (prompt " + std::to_string(Tp) +
            " + max_new " + std::to_string(maxNew) +
            " + slack 4) but the engine is configured for "
            + std::to_string(_maxContextTokens) +
            " — raise runtime.maxContextTokens or shrink the request");
    }

    // BlockBuffers + scratch: purely transient, safe to realloc on
    // demand. scoreScratch inside BlockBuffers is sized to the cache
    // capacity (not the request chunk) so attention can scan the full
    // current KV length even when the chunk is just 1 decode token.
    const bool needScratchGrow =
        !_blockBuffers.has_value() ||
        maxT      > _cacheMaxT ||
        vocab_lm  > _cacheVocabLm;

    if (!needScratchGrow) {
        return;
    }

    const auto [qDimMax, kvDimMax] = _backend->maxQKVDims();
    const bool withFusedQkv =
        _fusedQkv != nullptr && _fusedQkv->anyFused();
    // M10.2 Phase 1a Commit 5 — Q8_0 KV requires a persistent fp32 K/V
    // workspace: rmsnorm_qkv + RoPE run fp32-in-place there and then
    // `kv_quant_commit_q8_0` folds the rows into the Q8_0 cache slot. FP16 KV
    // on a staging-redirect backend (Qwen35 IMRoPE) needs the same fp32
    // workspace, folded by kv_commit_fp16 instead.
    const bool withKvFp32Scratch =
        (_kvDtype == KvDtype::Q8_0 || _kvDtype == KvDtype::FP16);
    const bool withQGate = _backend->capabilities().needsQGateScratch;
    const bool withSsm   = _backend->capabilities().needsSsmScratch;
    _blockBuffers = allocBlockBuffers(*_ops, _config,
                                      maxT, _maxContextTokens,
                                      qDimMax, kvDimMax,
                                      withFusedQkv,
                                      withKvFp32Scratch,
                                      withQGate,
                                      withSsm);

    // Bind the per-sequence SSM state into the freshly (re)allocated
    // scratch. The SsmState itself is stable across BlockBuffers reallocs;
    // only the BlockBuffers pointers need re-pointing here.
    if (_ssmState != nullptr) {
        _blockBuffers->ssmStatePtr     = _ssmState->statePtr();
        _blockBuffers->ssmConvStatePtr = _ssmState->convStatePtr();
        _blockBuffers->ssmSlabNSeq     = _ssmState->nSeq();
    }

    _xBufH      = _ops->allocate(maxT      * d_model  * sizeof(float));
    _normFinalH = _ops->allocate(d_model   * sizeof(float));
    _logitsH    = _ops->allocate(vocab_lm  * sizeof(float));
    _logitsScH  = _ops->allocate(d_model   * sizeof(float));

    _cacheMaxT     = maxT;
    _cacheVocabLm  = vocab_lm;
}

std::int32_t
InferenceEngine::sampleNext(const float*                   hidden,
                            std::size_t                    vocab_lm,
                            const core::gguf::GgufTensor&       outNorm,
                            const core::gguf::GgufTensor&       lmHead,
                            float*                         normScratch,
                            float*                         logits,
                            float*                         matmulScratch,
                            std::span<const std::int32_t>  recentTokens,
                            const compute::SamplingParams& sampling,
                            bool                           skipFinalNorm) {
    // Final-norm runs on the same queue as the residual-add that
    // produced `hidden`. The subsequent _gmm->matmul flushes and syncs,
    // so CPU argmax sees a fully-resolved logits buffer.
    //
    // Both Qwen and Gemma 4 use plain `w * rms_norm(x)` at runtime:
    // Gemma 3 stored (1+w) in HF and the converter shifts w_gguf =
    // w_hf + 1; Gemma 4's converter (gemma.py:621-623) returns
    // norm_shift = 0.0 because the HF reference uses standard weight
    // (init at 1.0) — so the GGUF weight is already the multiplicative
    // scale.
    // 5.27 I-3: for Hyper-Connections archs (qwen4_exp) `hidden` is already the
    // mixer-collapsed, mixer-hc-norm'd state — skip the plain final RMSNorm (the
    // mixer replaced it) and feed lm_head directly.
    const float* lmInput = hidden;
    if (!skipFinalNorm) {
        _ops->rmsNormAsync(
            hidden, 1, _config.embeddingLength,
            static_cast<const float*>(outNorm.usmPtr),
            _config.rmsNormEps,
            normScratch);
        lmInput = normScratch;
    }

    {
        const compute::ScopedExactBf16 exactHead{
            *_gmm, _backend != nullptr && _backend->capabilities().lmHeadExact};
        _gmm->matmul(
            lmHead.type, lmHead.usmPtr,
            vocab_lm, _config.embeddingLength,
            lmInput, 1,
            logits, matmulScratch);
    }

    // Bring logits over to a plain host buffer before the sampler's
    // argmax / top-p scan touches them. On L0 iGPU / USM this is a
    // cheap memcpy inside the same address space; on HIP discrete
    // gfx1101 it is a single bulk `hipMemcpy(D→H)` that replaces the
    // 152 k byte-by-byte PCIe reads the sampler used to do (~100 ms
    // per token gone). See ComputeOps::readbackToHost doc-comment.
    if (_logitsHostScratch.size() < vocab_lm) {
        _logitsHostScratch.resize(vocab_lm);
    }
    _ops->readbackToHost(_logitsHostScratch.data(), logits,
                         vocab_lm * sizeof(float));

    // Overlay the model's final-logit softcap onto the caller's params
    // right before the sampler runs. The Sampler applies the cap before
    // penalties/temperature/top-k — matching llama.cpp gemma4.cpp's
    // compute-graph placement. Zero softcap (non-Gemma archs, or the
    // MIMIRMIND_DISABLE_SOFTCAP rollback) skips the cap pass entirely.
    compute::SamplingParams effSampling = sampling;
    effSampling.finalLogitSoftcap = _finalLogitSoftcap;

    return _sampler.sample(
        std::span<const float>{_logitsHostScratch.data(), vocab_lm},
        recentTokens, effSampling);
}

// --------------------------------------------------------------------------
// Multi-entry prefix cache
//
// The single-slot prefix cache (M9.1) reuses the last request's leading K/V
// only when the very next prompt shares that exact prefix. Interleaved
// conversations (A, B, A, B, ...) therefore evict each other every turn — a
// cold reprefill each time. This keeps a small pool of backup KvCache slots
// and, for each new prompt, swaps into the active slot whichever cached
// sequence shares the longest prefix. The swap is an O(1) exchange of the
// KvCache pointer and the token vector — no K/V data is copied.
//
// Policy (only runs when MIMIRMIND_PREFIX_CACHE_SLOTS > 1):
//   * If some backup shares a strictly longer prefix than the active slot,
//     swap it in (the vacated active becomes a backup, keeping its recency).
//   * Else, if the active shares only a trivial prefix with this prompt
//     (a fresh conversation), evict the LRU backup instead of the active —
//     the current active is preserved as a backup so its owner can return.
//   * Else keep the active slot (it already matches best).
// SSM/GDN backends are excluded upstream (no backups allocated).
void InferenceEngine::selectPrefixSlot(std::span<const std::int32_t> promptIds) {
    if (_prefixBackups.empty() || _backend->capabilities().needsSsmScratch) {
        return;   // single-slot mode or recurrent backend — nothing to do
    }
    const std::uint64_t now = ++_prefixTick;

    const std::size_t activeLcp = longestCommonPrefix(
        promptIds, std::span<const std::int32_t>{_cachedTokens});
    std::size_t bestLcp = activeLcp;
    int bestIdx = -1;   // -1 == the active slot
    for (std::size_t i = 0; i < _prefixBackups.size(); ++i) {
        const std::size_t l = longestCommonPrefix(
            promptIds, std::span<const std::int32_t>{_prefixBackups[i].tokens});
        if (l > bestLcp) {
            bestLcp = l;
            bestIdx = static_cast<int>(i);
        }
    }

    // "Continuing the active slot" means this prompt extends what the active
    // cache already holds — the shared prefix covers essentially the whole
    // cached sequence. If instead the prompt diverges early (it shares only
    // the chat-template / system-prompt preamble, which every request has in
    // common), the active slot holds a *different* conversation that we must
    // preserve before overwriting it. A fixed absolute LCP threshold cannot
    // tell these apart — the common preamble is tens of tokens — so compare
    // the match against the active's own cached length instead.
    constexpr std::size_t kContMargin = 4;   // slack for the last generated token
    const bool continuingActive =
        _cachedTokens.empty() ||
        activeLcp + kContMargin >= _cachedTokens.size();

    if (bestIdx >= 0) {
        // A backup continues its conversation better than the active — swap
        // it in. The old active is preserved in that backup slot (with its
        // own recency) so its owner can come back to it later.
        PrefixSlot& b = _prefixBackups[static_cast<std::size_t>(bestIdx)];
        std::swap(_kvCache, b.cache);
        std::swap(_cachedTokens, b.tokens);
        b.lastUsed = _activeLastUsed;
    } else if (!continuingActive) {
        // A new/foreign conversation while the active holds a different one —
        // preserve the active by parking it in the least-recently-used
        // backup; the new conversation takes over that disposable slot.
        std::size_t lru = 0;
        for (std::size_t i = 1; i < _prefixBackups.size(); ++i) {
            if (_prefixBackups[i].lastUsed < _prefixBackups[lru].lastUsed) {
                lru = i;
            }
        }
        PrefixSlot& b = _prefixBackups[lru];
        std::swap(_kvCache, b.cache);
        std::swap(_cachedTokens, b.tokens);
        b.lastUsed = _activeLastUsed;
    }
    // else: continuing the active slot — keep it.
    // else: the active slot already shares the longest prefix — keep it.

    _activeLastUsed = now;
}

bool InferenceEngine::backendNeedsSsmScratch() const noexcept {
    return _backend != nullptr && _backend->capabilities().needsSsmScratch;
}

bool InferenceEngine::gdnPrefixCkptEnabled() {
    if (_gdnPrefixCkpt < 0) {
        _gdnPrefixCkpt = 0;
        if (const char* s = std::getenv("MIMIRMIND_GDN_PREFIX_CKPT")) {
            if (std::atol(s) > 0) {
                _gdnPrefixCkpt = 1;
            }
        }
        if (_gdnPrefixCkpt == 1) {
            MM_LOG_INFO("ssmstate",
                        "GDN prefix-cache checkpoint ENABLED "
                        "(MIMIRMIND_GDN_PREFIX_CKPT) — single-session "
                        "continuation reuse; snapshot ~{} MiB/seq",
                        _ssmState != nullptr
                            ? (_ssmState->blockCount() *
                               (_ssmState->stateLayerStride() +
                                _ssmState->convStateLayerStride()) *
                               sizeof(float)) / (1024 * 1024)
                            : 0);
        }
    }
    return _gdnPrefixCkpt == 1;
}

std::vector<std::int32_t>
InferenceEngine::generate(std::span<const std::int32_t>   promptIds,
                          const GenerateParams&           params,
                          const TokenCallback&            onToken,
                          GenerateStats*                  outStats,
                          const PrefillCallback&          onPrefillDone,
                          const PrefillProgressCallback&  onPrefillProgress) {
    if (!_modelLoaded) {
        throw std::runtime_error("InferenceEngine::generate: no model loaded");
    }
    if (promptIds.empty()) {
        throw std::runtime_error("InferenceEngine::generate: empty prompt");
    }
    if (_backend == nullptr) {
        throw std::runtime_error(
            "generate: architecture '" + _config.architecture +
            "' is not recognised. Model is loaded into USM but the "
            "engine has no handler for it. See "
            "Memory/mimirmind/research/m8-gemma4-staging.md for the "
            "list of supported architectures.");
    }

    // Per-request environmental telemetry. Construction runs M9.2 thermal
    // admission (throws ThermalLimitExceeded here → ApiServer turns that
    // into HTTP 503 + Retry-After, before any side effect), then the
    // M9.11.b proactive fan boost and the RAPL start snapshot. RAII: the
    // fan is released back to auto on every exit, including exceptions.
    RequestTelemetryScope telemetry{_thermalGuard, _fanController, _powerMonitor};

    // -- Resolve tensors + dimensions (once per call) --------------------
    GenContext  ctx{};
    GenTensors& tensors = ctx.tensors;
    tensors.tokEmb = _weights->find("token_embd.weight");
    if (tensors.tokEmb == nullptr) {
        tensors.tokEmb = _weights->find("tok_embeddings.weight");
    }
    tensors.outNorm = _weights->find("output_norm.weight");
    tensors.lmHead  = _weights->find("output.weight");
    if (tensors.lmHead == nullptr) {
        tensors.lmHead = _weights->find("token_embd.weight");
    }

    if (tensors.tokEmb == nullptr) {
        throw std::runtime_error("generate: token embedding tensor missing");
    }
    if (tensors.outNorm == nullptr ||
        tensors.outNorm->type != core::gguf::GgmlType::F32) {
        throw std::runtime_error(
            "generate: output_norm.weight missing or not F32");
    }
    if (tensors.lmHead == nullptr) {
        throw std::runtime_error("generate: lm_head tensor missing");
    }

    GenDims& dims = ctx.dims;
    dims.Tp       = promptIds.size();
    dims.maxNew   = params.maxNewTokens;
    dims.vocabLm  = tensors.lmHead->dimensions.size() >= 2
                        ? tensors.lmHead->dimensions[1]
                        : _tokenizer.vocabSize();
    dims.vocabEmb = tensors.tokEmb->dimensions.size() >= 2
                        ? tensors.tokEmb->dimensions[1]
                        : _tokenizer.vocabSize();
    dims.dModel   = _config.embeddingLength;
    const std::size_t maxT = std::max<std::size_t>(dims.Tp, 1);

    ensureCapacity(maxT, dims.Tp, dims.maxNew, dims.vocabLm, dims.dModel);
    BlockBuffers& buffers = *_blockBuffers;

    ctx.scratch.xBuf      = _xBufH     .as<float>();
    ctx.scratch.normFinal = _normFinalH.as<float>();
    ctx.scratch.logits    = _logitsH   .as<float>();
    ctx.scratch.logitsSc  = _logitsScH .as<float>();

    // Gemma family scales the token embedding by sqrt(d_model) before it
    // enters the first block — the per-token vectors are otherwise in the
    // ~0.05 range and attention/FFN expects them at unit-ish scale.
    // Qwen/Llama don't do this. Backend tells us. Computed once here and
    // carried in the context so prefill and decode share the same value.
    ctx.embedScaleEnabled = _backend->capabilities().scalesEmbedding;
    ctx.embedScale = ctx.embedScaleEnabled
        ? std::sqrt(static_cast<float>(dims.dModel))
        : 1.0F;

    // -- Prefix cache ----------------------------------------------------
    // Swap in the backup slot whose cached tokens share the longest prefix
    // with this prompt (O(1) pointer swap, no KV copy). No-op unless
    // MIMIRMIND_PREFIX_CACHE_SLOTS > 1. Bind the cache AFTER the swap —
    // _kvCache may change. planPrefixReuse() then decides the reusable
    // prefix, truncates the cache and restores any SSM checkpoint.
    selectPrefixSlot(promptIds);
    KvCache&              cache = *_kvCache;
    const PrefixReusePlan plan  = planPrefixReuse(promptIds, dims.Tp, cache);

    std::vector<std::int32_t> generated;
    double preMs          = 0.0;
    double decMs          = 0.0;
    bool   hitStop        = false;
    bool   aborted        = false;
    bool   prefillAborted = false;

    try {
        preMs = runPrefill(ctx, plan, promptIds, cache, buffers,
                           onPrefillDone, onPrefillProgress, prefillAborted);

        // The decode work — sampler seeding, first sample, the decode loop,
        // per-token telemetry, perf-detector run-complete — is work that a
        // client cancelling during prefill has explicitly asked us not to
        // do (M7g). Skip the whole phase on a prefill abort.
        if (!prefillAborted) {
            runDecode(ctx, promptIds, plan.prefillCount, params, cache,
                      buffers, onToken, generated, decMs, hitStop, aborted);
        }
    } catch (...) {
        // Mid-flight failure leaves the KV state partially written.
        // Discarding the cache is cheap and keeps the next call honest.
        resetCache();
        throw;
    }

    // -- Update the prefix cache so the next generate() can resume -------
    //
    // Maintain the invariant `_cachedTokens.size() == cache.length()`.
    // cache.length() at this point is: prefillStart + prefillCount +
    // (decode steps that committed). The first sampled token is not
    // yet committed; each subsequent loop iteration commits exactly one
    // token (the previous step's sample) before sampling the next one.
    //
    // M7g — skip when prefill was aborted. resetCache() has already run
    // and cache.length() is 0; writing promptIds here anyway would make
    // the next request see a bogus prefix-cache hit on a prompt whose
    // KV was never actually committed.
    if (!prefillAborted) {
        const std::size_t finalLen     = cache.length();
        const std::size_t genFromCache = (finalLen > dims.Tp) ? (finalLen - dims.Tp) : 0;
        const std::size_t take         = std::min(genFromCache, generated.size());

        _cachedTokens.clear();
        _cachedTokens.reserve(finalLen);
        _cachedTokens.insert(_cachedTokens.end(),
                             promptIds.begin(), promptIds.end());
        _cachedTokens.insert(_cachedTokens.end(),
                             generated.begin(),
                             generated.begin() +
                                 static_cast<std::ptrdiff_t>(take));

        // 5.28.1.1: capture the end-of-prefill/decode SSM+conv snapshot so the
        // next pure-continuation request can restore it instead of replaying
        // the recurrence from zero. At this point _ssmState holds the state
        // after all committed tokens, i.e. position _cachedTokens.size() ==
        // cache.length(). The copy is queued on the same stream as the next
        // request's restore, so ordering is preserved without an explicit
        // flush. Opt-in via the GDN prefix-cache checkpoint capability.
        if (_ssmState != nullptr && gdnPrefixCkptEnabled()) {
            const std::size_t stBytes =
                _ssmState->blockCount() * _ssmState->stateLayerStride() * sizeof(float);
            const std::size_t cvBytes =
                _ssmState->blockCount() * _ssmState->convStateLayerStride() * sizeof(float);
            if (_ssmSnapState.get() == nullptr) {
                _ssmSnapState = _ops->allocate(stBytes);
                _ssmSnapConv  = _ops->allocate(cvBytes);
            }
            _ops->appendMemoryCopy(_ssmSnapState.get(), _ssmState->statePtr(),     stBytes);
            _ops->appendMemoryCopy(_ssmSnapConv.get(),  _ssmState->convStatePtr(), cvBytes);
            _ssmSnapValid  = true;
            _ssmSnapTokens = _cachedTokens.size();
        }
    }

    if (outStats != nullptr) {
        outStats->promptTokens    = dims.Tp;
        outStats->generatedTokens = generated.size();
        outStats->cachedTokens    = plan.lcp;
        outStats->prefillMs       = preMs;
        outStats->decodeMs        = decMs;
        outStats->hitStop         = hitStop;

        // The first discovered RAPL domain is the package socket
        // (intel-rapl:0). Report that as the headline figure; operators
        // who want the per-sub-domain split scrape /v1/system/status.
        if (const auto joules = telemetry.packageJoules(); joules.has_value()) {
            outStats->packageJoules = *joules;
        }
    }

    return generated;
}

InferenceEngine::PrefixReusePlan
InferenceEngine::planPrefixReuse(std::span<const std::int32_t> promptIds,
                                 std::size_t Tp, KvCache& cache) {
    // -- M9.1 prefix cache -----------------------------------------------
    //
    // _cachedTokens holds the ids whose K/V state is currently sitting in
    // `cache` from a previous generate() call. Compute how many leading
    // tokens of the new prompt match — those tokens can re-use the
    // existing KV rows.
    //
    // Clamp to Tp - 1: even on a perfect prefix match we still need to
    // re-run prefill for the final prompt token, because sampleNext()
    // reads its hidden state directly from xBuf (the cache only stores
    // K/V, not the hidden state that feeds the lm-head).
    // Backends with a recurrent SSM/GatedDeltaNet state normally cannot
    // prefix-reuse: the linear layers hold a running recurrence whose value at
    // position `lcp` depends on every token in [0, lcp), and that state lives
    // outside the KV cache. The per-block seq-start zero fires on
    // `cache.length() == 0` (see Qwen3_5MoeBackend::runLinearBlock) — a
    // non-zero prefix leaves the KV length at `lcp`, so the SSM state is never
    // zeroed and would carry over from the previous request, degrading
    // generation on every call after the first (the cross-request
    // contamination that forced lcp=0). So the default remains lcp=0: a full
    // prefill replays the recurrence from a zeroed state each request.
    //
    // 5.28.1.1: when the GDN prefix-cache checkpoint capability is on AND this
    // request is a PURE CONTINUATION of the cached sequence (the new prompt
    // extends the entire cached prefix), restore the end-of-prefill SSM
    // snapshot instead and reuse the prefix. Reuse is bit-exact for the
    // recurrence (roadmap 5.28.1.0 gate) so there is no contamination. Any
    // shorter match (branch / shared preamble only) still falls back to lcp=0;
    // interior checkpoints that would lift that restriction are Inc 3.
    PrefixReusePlan plan{};
    if (_backend->capabilities().needsSsmScratch) {
        plan.lcp = 0;
        if (gdnPrefixCkptEnabled() && _ssmSnapValid && !_cachedTokens.empty()) {
            const std::size_t match = longestCommonPrefix(
                promptIds, std::span<const std::int32_t>{_cachedTokens});
            // The single checkpoint sits at _cachedTokens.size()
            // (== _ssmSnapTokens). Reuse only when the whole cached sequence is
            // a prefix of this prompt (pure continuation) and at least one new
            // token remains to prefill (so the last-token hidden state is still
            // recomputed). Identical re-submissions (match == Tp) take the safe
            // full-replay path — the checkpoint is one token past where a
            // truncated re-prefill would need it.
            if (match == _cachedTokens.size() && match == _ssmSnapTokens &&
                match >= 1 && match < Tp) {
                plan.lcp      = match;
                plan.ssmReuse = true;
            }
        }
    } else {
        plan.lcp = longestCommonPrefix(
            promptIds, std::span<const std::int32_t>{_cachedTokens});
        if (plan.lcp >= Tp) {
            plan.lcp = Tp - 1;
        }
    }
    cache.truncate(plan.lcp);

    // 5.28.1.1: restore the recurrent state to position `lcp` before prefill.
    // runLinearBlock only zeroes the SSM state when cache.length()==0; here
    // cache.length()==lcp!=0, so without this the linear layers would run on
    // the previous request's leftover state. The restore lands the exact state
    // after tokens [0,lcp) into the slab the backend reads (its pointers were
    // bound in ensureCapacity), so prefill [lcp,Tp) continues the recurrence.
    if (plan.ssmReuse && _ssmState != nullptr) {
        const std::size_t stBytes =
            _ssmState->blockCount() * _ssmState->stateLayerStride() * sizeof(float);
        const std::size_t cvBytes =
            _ssmState->blockCount() * _ssmState->convStateLayerStride() * sizeof(float);
        _ops->appendMemoryCopy(_ssmState->statePtr(),     _ssmSnapState.get(), stBytes);
        _ops->appendMemoryCopy(_ssmState->convStatePtr(), _ssmSnapConv.get(),  cvBytes);
    }
    plan.prefillStart = plan.lcp;
    plan.prefillCount = Tp - plan.lcp;
    return plan;
}

void InferenceEngine::applyEmbeddingScale(float* dst, std::size_t T,
                                          bool enabled, float scale) const {
    if (enabled && T > 0) {
        _ops->mulScalarAsync(dst, scale, T * _config.embeddingLength);
    }
}

double
InferenceEngine::runPrefill(const GenContext&               ctx,
                            const PrefixReusePlan&          plan,
                            std::span<const std::int32_t>   promptIds,
                            KvCache&                        cache,
                            BlockBuffers&                   buffers,
                            const PrefillCallback&          onPrefillDone,
                            const PrefillProgressCallback&  onPrefillProgress,
                            bool&                           prefillAborted) {
    namespace cmp = mimirmind::compute;
    using clock = std::chrono::steady_clock;

    const GenTensors& tensors      = ctx.tensors;
    const std::size_t Tp           = ctx.dims.Tp;
    const std::size_t d_model      = ctx.dims.dModel;
    const std::size_t vocab_emb    = ctx.dims.vocabEmb;
    const std::size_t prefillStart = plan.prefillStart;
    const std::size_t prefillCount = plan.prefillCount;
    float* const      xBuf         = ctx.scratch.xBuf;

    prefillAborted = false;

    // -- Prefill ---------------------------------------------------------
    //
    // Optional parity-test dump. `diagnostics.parityDump: "PREFIX"` in
    // config.json makes the backend write PREFIX-blk{N}-<stage>.bin at
    // multiple stages inside each block during prefill. Format matches
    // llama-parity-dump.
    if (!_cfg.diagnostics.parityDump.empty()) {
        const std::string& dumpPrefix = _cfg.diagnostics.parityDump;
        _backend->setParityDumpPrefix(dumpPrefix.c_str());
        // Log the token sequence so the operator can hand the same tokens
        // to llama-parity-dump and compare block-0 outputs.
        std::string idsCsv;
        const std::size_t nShow = std::min(promptIds.size(), std::size_t{48});
        for (std::size_t i = 0; i < nShow; ++i) {
            if (!idsCsv.empty()) idsCsv.push_back(',');
            idsCsv += std::to_string(promptIds[i]);
        }
        MM_LOG_INFO("parity",
                    "diagnostics.parityDump={} — prefill token count={}, "
                    "first {}: [{}]",
                    dumpPrefix, promptIds.size(), nShow, idsCsv);
        // dumpStage() sync-flushes the GPU and writes T*d_model*4 bytes per
        // stage. On a 42-block E4B with ~6 stages/block this scales to
        // multi-GB per request; a 3431-token prefill has been observed to
        // stall for >30 minutes with the flag left on in production.
        if (prefillCount > 256) {
            MM_LOG_WARN("parity",
                        "diagnostics.parityDump is set with prefillCount={} — "
                        "expect multi-GB synchronous disk writes and severely "
                        "degraded prefill throughput. Clear the field for "
                        "production traffic.",
                        prefillCount);
        }
    }

    const auto preT0 = clock::now();
    const auto prefillIds = promptIds.subspan(prefillStart, prefillCount);
    cmp::embeddingLookup(
        tensors.tokEmb->type, tensors.tokEmb->usmPtr,
        d_model, vocab_emb,
        prefillIds, xBuf);
    applyEmbeddingScale(xBuf, prefillCount, ctx.embedScaleEnabled, ctx.embedScale);

    // Parity-dump the post-embed-scale hidden state so we can diff
    // it against llama.cpp's `inp_scaled` tensor. Written as
    // `<prefix>-blk0-input_scaled.bin` for parity-diff to pick up.
    // No-op unless `diagnostics.parityDump` is non-empty.
    if (!_cfg.diagnostics.parityDump.empty()) {
        const std::string& dumpPrefix = _cfg.diagnostics.parityDump;
        // applyEmbeddingScale submitted `mulScalarAsync` — it's still
        // queued on the GPU. Flush before the CPU reads xBuf, otherwise
        // the dump captures the un-scaled embedding and parity-diff
        // reports a spurious factor-of-sqrt(n_embd) divergence (RMSNorm
        // inside block 0 cancels it so the rest of the pipeline still
        // runs on the scaled value).
        _ops->flush();
        const std::string fname =
            dumpPrefix + "-blk0-inp_scaled.bin";
        std::ofstream f(fname, std::ios::binary);
        if (f) {
            const std::uint32_t hdr[3] = {
                0U,
                static_cast<std::uint32_t>(prefillCount),
                static_cast<std::uint32_t>(d_model),
            };
            f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            f.write(reinterpret_cast<const char*>(xBuf),
                    static_cast<std::streamsize>(prefillCount * d_model *
                                                 sizeof(float)));
        }
    }

    // Per-forward architecture hook. Non-E-series backends no-op;
    // Gemma4E4BBackend dequantizes its PLE slices AND runs the
    // per_layer_model_proj chain on the token embeddings before
    // the block loop starts.
    _backend->prepareForward(prefillIds, xBuf, prefillCount);

    // L0 long-prefill wedge guard. runBlock() only submits async ops
    // and never flushes, so a whole multi-block prefill otherwise
    // piles into one immediate command list whose final
    // zeCommandQueueSynchronize never returns above ~370-520 prompt
    // tokens on Xe-LPG (100% CPU busy-poll — the L0-long-prefill-hang;
    // reproduced at 519 tokens, hung >5 min). Draining the queue once
    // per block bounds the in-flight command list and makes it
    // complete — the same side effect that the per-op-category flush
    // in OpProfiler (diagnostics.traceOpTimes=true) had, which is why
    // tracing masked the hang.
    //
    // The drain is NOT free: it breaks the cross-block submission
    // pipelining that keeps the Xe-LPG queue busy without host
    // round-trips, so an always-on per-block flush drags a 149-token
    // prefill from ~0.12 s to ~10 s (measured). We therefore gate it
    // on prompt length: short prompts (the common interactive-chat
    // case) keep the fast single-flush path with zero regression;
    // only long prompts — which are exactly the ones that wedge, and
    // were already multi-second on the pre-Bragi build — pay for
    // safety. Prompts up to ~260 tokens completed unflushed in every
    // test; the threshold sits below that. Reducing the large-prompt
    // cost (chunked prefill / double-buffered command lists) is a
    // follow-up. Decode is a single small block replayed via CLR
    // (self-syncs), so it never reaches this loop.
    constexpr std::size_t kPrefillDrainThreshold = 256;
    const bool drainPerBlock = prefillCount > kPrefillDrainThreshold;

    // M8.L (4.5.5): opt-in double-buffered chunked prefill on L0. Instead
    // of the per-block full-queue flush() (a mid-workload
    // zeCommandQueueSynchronize — pathologically slow on Xe-LPG, a single
    // mid-workload flush measured ~6.5 s), each block ends
    // with a checkpoint() that submits the built list async and waits only
    // on the OTHER list's own event — bounding in-flight work to two lists
    // without the host-spin. Env-gated (default OFF = the safe ace27e8
    // per-block drain, zero regression) until bit-parity + the on-NUC T_k
    // sweep validate it. Relies on runBlock() not doing host readbacks
    // mid-prefill — which it does not (that un-synced accumulation is
    // exactly what makes the wedge); the bit-parity gate catches any model
    // that would violate it.
    static const bool kPrefillDbuf =
        std::getenv("MIMIRMIND_L0_PREFILL_DBUF") != nullptr;
    const bool useDbuf = drainPerBlock && kPrefillDbuf
                      && _ops->supportsDoubleBufferedPrefill();
    if (useDbuf) {
        _ops->flush();                     // land prepareForward's pending work
        _ops->beginDoubleBufferedPrefill();
    }

    for (std::uint32_t b = 0; b < _config.blockCount; ++b) {
        _backend->runBlock(b, xBuf, prefillCount, cache, buffers,
                           _traceBlock0);
        _backend->applyResidualSteer(b, xBuf, prefillCount);
        if (useDbuf) {
            _ops->checkpointPrefill();     // async submit + bounded 2-in-flight
        } else if (drainPerBlock) {
            _ops->flush();
        }
        if (onPrefillProgress) {
            const auto now = clock::now();
            const double elapsedMs =
                std::chrono::duration<double, std::milli>(now - preT0)
                    .count();
            const bool keepGoing = onPrefillProgress(PrefillProgress{
                static_cast<std::size_t>(b) + 1,
                static_cast<std::size_t>(_config.blockCount),
                elapsedMs,
            });
            if (!keepGoing) {
                // M7g client-cancel during prefill. Break at the next
                // block barrier — the currently-executing block has
                // already finished by the time we're here.
                prefillAborted = true;
                break;
            }
        }
    }

    // M8.L: drain + disarm the double buffer once (both normal exit and
    // the client-cancel break above) so the immediate list is idle again
    // before the timing read, KV commit and the decode loop.
    if (useDbuf) {
        _ops->endDoubleBufferedPrefill();
    }

    // Compute the elapsed prefill time regardless of abort so the
    // operator can see how far the client got in outStats + logs.
    const auto preT1 = clock::now();
    const double preMs =
        std::chrono::duration<double, std::milli>(preT1 - preT0).count();

    if (prefillAborted) {
        // Partial KV writes are invalid without a matching commit.
        // Wiping keeps the next request honest and avoids any bogus
        // prefix-cache hits on the aborted prompt.
        resetCache();
    } else {
        cache.commit(prefillCount);
        if (onPrefillDone) {
            onPrefillDone(PrefillDone{Tp, prefillCount, preMs});
        }
    }

    _traceBlock0 = false;  // diagnostic done; mute for further calls
    return preMs;
}

void
InferenceEngine::runDecode(const GenContext&              ctx,
                           std::span<const std::int32_t>  promptIds,
                           std::size_t                    prefillCount,
                           const GenerateParams&          params,
                           KvCache&                       cache,
                           BlockBuffers&                  buffers,
                           const TokenCallback&           onToken,
                           std::vector<std::int32_t>&     generated,
                           double&                        decMs,
                           bool&                          hitStop,
                           bool&                          aborted) {
    namespace cmp = mimirmind::compute;
    using clock = std::chrono::steady_clock;

    const GenTensors& tensors   = ctx.tensors;
    const std::size_t vocab_lm  = ctx.dims.vocabLm;
    const std::size_t vocab_emb = ctx.dims.vocabEmb;
    const std::size_t d_model   = ctx.dims.dModel;
    const std::size_t maxNew    = ctx.dims.maxNew;
    float* const xBuf      = ctx.scratch.xBuf;
    float* const normFinal = ctx.scratch.normFinal;
    float* const logits    = ctx.scratch.logits;
    float* const logitsSc  = ctx.scratch.logitsSc;

    // Reseed the sampler per generate() call so deterministic seeds
    // produce reproducible streams. seed == 0 ⇒ random_device.
    _sampler.reseed(params.sampling.seed);

    auto isStop = [&](std::int32_t id) -> bool {
        if (id == _tokenizer.eosId()) {
            return true;
        }
        for (auto s : params.stopIds) {
            if (id == s) {
                return true;
            }
        }
        return false;
    };

    // Sample first new token from the last prefill row. xBuf only
    // holds the freshly-prefilled suffix, so the last row sits at
    // (prefillCount - 1) * d_model — not (Tp - 1).
    //
    // M7f: seed the penalty window with the last stretch of the
    // prompt so an immediate first-token repeat (e.g. echoing the
    // prompt's last phrase) is discouraged as well. Sampler
    // subspans to `sampling.penaltyWindow` internally.
    // 5.27 I-3: collapse the Hyper-Connections streams into xBuf (replaces
    // the plain output_norm) so the last row is the lm_head input.
    const bool useHc = _backend->capabilities().usesHyperConnections;
    if (useHc) {
        _backend->collapseHyperStreams(prefillCount, buffers, xBuf);
    }
    const float* lastRow = xBuf + (prefillCount - 1) * d_model;
    std::int32_t nextId = sampleNext(lastRow, vocab_lm,
                                     *tensors.outNorm, *tensors.lmHead,
                                     normFinal, logits, logitsSc,
                                     promptIds,
                                     params.sampling,
                                     /*skipFinalNorm=*/useHc);

    generated.reserve(maxNew);
    generated.push_back(nextId);

    if (onToken && !onToken(nextId)) {
        aborted = true;
    }

    // -- Decode loop -------------------------------------------------

    const auto decT0 = clock::now();

    // M-CLR.4: opt-in Command-List-Replay for the decode block loop.
    // Step 1 stays immediate (warms the KV cache with the first
    // sampled token). Step 2 records the block loop into a
    // persistent command list and executes it via replay. Steps 3+
    // update the shared USM curLen slot and re-execute the same
    // recorded list — no per-token appendLaunch, no per-token
    // barrier setup, no per-kernel arg binding.
    const bool clrEnvOn = _cfg.features.clr;
    // MoE models were historically NOT CLR-safe: the host top-K path
    // in `Gemma4MoeBackend::runBlock` (`cmp::moeTopKRoute` reading the
    // router matmul output on the CPU) plus per-expert matmul dispatches
    // that captured a fixed expert weight pointer via setPtr at record
    // time meant steps 3+ replayed step-2's stale expert selection —
    // repetition loop, noise tokens. Confirmed on L0_TARGET_HOST with
    // Gemma 4 26B-A4B-it-Q6_K under both KvDtype::F32 and KvDtype::Q8_0.
    //
    // M-CLR.MoE Increment 2 removed that breach: with device expert
    // dispatch (MIMIRMIND_MOE_DEVICE_TOPK) the router pick is read on
    // the GPU (device top-K → device gate_up → fused-K down) and no host
    // op touches the routing, so the block records cleanly and each
    // replay re-derives the routing from the current hidden state. The
    // router matmul being synchronous is NOT a breach: flush() is a
    // no-op while recording (it early-returns on !_hasPending, which
    // appendLaunch never sets during a record). The lift is gated per
    // backend by `capabilities().moeDecodeClrSafe` below; a MoE model without device
    // dispatch still runs immediate-mode decode.
    // Schicht 5.5 — CLR record/replay lives on the L0 CommandQueue.
    // HIP has no equivalent (hipGraph would be the door, but not
    // wired). Adding the kind-gate here disables every downstream
    // `l0Ops().queue()` / `curLenSlot()` call in the decode path
    // via the existing `if (clrEnabled)` blocks — one flag, all
    // sites covered.
    // M-CLR.MoE Increment 3: an MoE backend running fully device-side
    // expert dispatch (Increment 2) has no host routing read in the
    // decode block, so the stale-expert breach above no longer applies
    // and CLR may capture the block. Gated behind the backend's own
    // capabilities().moeDecodeClrSafe so a host-routing fallback path can never be
    // recorded.
    const bool moeClrSafe =
        _config.expertCount > 0 && _backend->capabilities().moeDecodeClrSafe;
    // Dense decode is CLR-safe only when the backend writes K/V through
    // a replay-stable destination. A backend that falls onto the
    // unfused-QKV path (mixed-quant QKV that FusedQkvWeights refuses to
    // fuse — e.g. Qwen2.5 Q4_K_M with attn_v=Q6_K != attn_q/k=Q4_K)
    // bakes a per-token K/V slot pointer into the recording; replayed
    // steps clobber that stale slot, stalling the KV cache and
    // degenerating output after the first (recorded) step. Gate on the
    // backend's own report so such models drop to immediate-mode decode.
    const bool qkvClrSafe = _backend->capabilities().decodeQkvClrSafe;
    const bool clrEnabled =
        clrEnvOn &&
        (_config.expertCount == 0 || moeClrSafe) &&
        qkvClrSafe &&
        (_computeCtx->kind() == core::backend::BackendKind::LevelZero);
    if (clrEnvOn && _config.expertCount == 0 && !qkvClrSafe) {
        MM_LOG_WARN("engine",
                    "features.clr=true requested but disabled — this "
                    "model's QKV is not fully fused, so decode uses the "
                    "unfused K/V path that bakes a per-token cache slot "
                    "into the CLR recording; replaying it would clobber "
                    "the stale slot and corrupt generation. Immediate-"
                    "mode decode used instead (see "
                    "ArchBackend::decodeQkvClrSafe).");
    }
    if (clrEnvOn && _config.expertCount > 0 && !moeClrSafe) {
        MM_LOG_WARN("engine",
                    "features.clr=true requested but disabled "
                    "for this MoE model (expertCount={}) — CLR replay "
                    "of the MoE decode block is not yet verified "
                    "(see Gemma4MoeBackend::moeDecodeClrSafe). "
                    "Immediate-mode decode used instead.",
                    _config.expertCount);
    } else if (clrEnvOn && moeClrSafe) {
        MM_LOG_INFO("engine",
                    "features.clr=true — MoE decode is CLR-safe via "
                    "device expert dispatch (expertCount={}); "
                    "record/replay enabled",
                    _config.expertCount);
    }
#ifdef MIMIRMIND_HAVE_L0
    if (clrEnabled) {
        MM_LOG_INFO("engine",
                    "features.clr=true — decode uses record/replay "
                    "from step 2 on");
        l0Ops().queue().resetRecording();
        // Right-size the FlashAttention partial launch geometry to
        // what THIS generate() call could possibly need. `kFlashMaxKTiles`
        // is a coarse upper bound (32768 / 64 = 512 post-M9.8b) that
        // wastes ~511/512 work-groups per attention call at typical
        // chat context. Bound by prompt + max_new saves 30-90 ms/tok
        // on short-context E4B.
        const std::size_t maxCurLen =
            promptIds.size() + params.maxNewTokens;
        const std::size_t replayKTiles = std::min(
            (maxCurLen + compute::l0::GpuOps::kFlashKTileSize - 1) /
                compute::l0::GpuOps::kFlashKTileSize,
            compute::l0::GpuOps::kFlashMaxKTiles);
        _ops->setReplayMaxKTiles(replayKTiles);
        MM_LOG_INFO("engine",
                    "features.clr right-sized flash launch "
                    "geometry to {} k-tiles (max curLen {})",
                    replayKTiles, maxCurLen);
    } else {
        _ops->setReplayMaxKTiles(0);
    }
#else
    // No L0 compiled in — CLR is L0-native. Always immediate mode.
    (void)clrEnabled;
    _ops->setReplayMaxKTiles(0);
#endif

#ifdef MIMIRMIND_HAVE_CUDA
    // M-Q3N.5 K4: CUDA-graph decode capture. Reset any graph from a prior
    // generate() (a different length => a different capture), then arm on
    // the CUDA backend when features.clr is on. MoE needs device-top-K
    // (MIMIRMIND_MOE_DEVICE_TOPK) so the decode block is host-sync-free;
    // if a residual sync remains, cudaStreamEndCapture throws and we fall
    // back to immediate mode for the rest of the run.
    _cudaDecodeGraph    = core::cuda::CudaGraph{};
    _cudaGraphDisabled  = false;
    // Opt-in via MIMIRMIND_CUDA_GRAPH (NOT features.clr) — experimental,
    // off by default until the decode-replay path is bit-identical to
    // immediate mode (a divergence remains under investigation).
    const bool cudaGraphEnabled =
        std::getenv("MIMIRMIND_CUDA_GRAPH") != nullptr &&
        _computeCtx->kind() == core::backend::BackendKind::Cuda;
    if (cudaGraphEnabled) {
        const std::size_t maxCurLen =
            promptIds.size() + params.maxNewTokens;
        const std::size_t replayKTiles = std::min(
            (maxCurLen + compute::cuda::GpuOps::kFlashKTileSize - 1) /
                compute::cuda::GpuOps::kFlashKTileSize,
            compute::cuda::GpuOps::kFlashMaxKTiles);
        cudaOps().setReplayMaxKTiles(replayKTiles);
        MM_LOG_INFO("engine",
                    "features.clr on CUDA — decode-graph capture armed, "
                    "flash geometry right-sized to {} k-tiles "
                    "(max curLen {})",
                    replayKTiles, maxCurLen);
    }
#endif

    // Inter-token thermal pacing — consult guard every kPaceWindow
    // tokens so /sys reads don't dominate the inner loop. Window of
    // 4 keeps overhead under a millisecond per token at ~145 ms/tok
    // decode while still reacting to a fast temperature climb
    // within ~500 ms.
    constexpr std::size_t kPaceWindow = 4;
    // The GPU clock governor adjusts the iGPU max-freq cap; this
    // happens at a slower cadence than the per-token pacing
    // because a fresh sysfs write costs ~200 µs and reaches the
    // hardware on the next dispatch. 8 tokens at ~145 ms each is
    // ~1.2 s between adjustments — well within the package
    // thermal time constant.
    constexpr std::size_t kGovernorWindow = 8;

    for (std::size_t step = 1;
         !aborted && step < maxNew && cache.length() < _maxContextTokens;
         ++step)
    {
        if (isStop(nextId)) {
            hitStop = true;
            break;
        }

        if (_thermalGuard != nullptr && (step % kPaceWindow) == 0) {
            const auto pause = _thermalGuard->paceForCurrentReading();
            if (pause.count() > 0) {
                std::this_thread::sleep_for(pause);
            }
        }

        if (_gpuGovernor != nullptr && !_gpuGovernor->pinned()
            && _governorMonitor != nullptr
            && (step % kGovernorWindow) == 0) {
            (void)_gpuGovernor->tick(*_governorMonitor);
        }

        const auto tokT0 = clock::now();

        std::array<std::int32_t, 1> oneId{nextId};
        cmp::embeddingLookup(
            tensors.tokEmb->type, tensors.tokEmb->usmPtr,
            d_model, vocab_emb,
            oneId, xBuf);
        applyEmbeddingScale(xBuf, 1, ctx.embedScaleEnabled, ctx.embedScale);

        _backend->prepareForward(
            std::span<const std::int32_t>{oneId}, xBuf, 1);

        // M-CLR.4: three modes for the block loop:
        //   step == 1                 → immediate (warm)
        //   step == 2 && clrEnabled   → record + replay-once
        //   step >  2 && recording    → update curLen slot + replay
        //
        // CLR is L0-native (record/replay live on the L0 CommandQueue).
        // HIP-only or CPU-only builds compile only the immediate path;
        // `clrEnabled` is forced to false above under the same guard.
#ifdef MIMIRMIND_HAVE_L0
        if (clrEnabled && l0Ops().queue().hasRecording()) {
            // Replay-only path. `applyEmbeddingScale` above queued a
            // `mulScalarAsync` (embedding scale) into the IMMEDIATE list;
            // the recorded block loop reads xBuf, so that scale must
            // execute before replay() or block 0 reads the unscaled
            // embedding and the whole step diverges. The step-1 record
            // path below flushes for the same reason — E4B masks it via
            // a flush inside prepareForward, but MoE / Dense have a
            // no-op prepareForward and need this explicit drain. (Bug:
            // MoE decode replay produced token noise from step 2 without
            // this — M-CLR.MoE Increment 3 root cause.)
            _ops->flush();
            // Update the shared USM slot so every recorded rope /
            // attention / qkv_split / rmsnorm_qkv kernel sees the
            // current KV-cache length.
            *l0Ops().curLenSlot() =
                static_cast<std::int32_t>(cache.length());
            l0Ops().queue().replay();
        } else if (clrEnabled && step == 1) {
            // Step 1 records into the persistent list AND executes it
            // via a first replay(). Subsequent steps reuse the
            // recording without re-dispatching.
            //
            // `applyEmbeddingScale` above dispatches `mulScalarAsync`
            // into the immediate list whenever the backend scales its
            // embeddings (all Gemma-4 variants do). `beginRecord()`
            // requires the immediate list to be idle — the E4B backend
            // used to mask this by flushing internally inside its
            // `prepareForward`, but MoE / Dense have a no-op default
            // and would trip the "immediate work is pending" throw.
            // Flush the immediate list explicitly so the invariant
            // holds independently of the backend.
            _ops->flush();
            l0Ops().queue().beginRecord();
            for (std::uint32_t b = 0; b < _config.blockCount; ++b) {
                _backend->runBlock(b, xBuf, 1, cache, buffers, false);
                _backend->applyResidualSteer(b, xBuf, 1);
            }
            l0Ops().queue().endRecord();
            l0Ops().queue().replay();
        } else
#endif
#ifdef MIMIRMIND_HAVE_CUDA
        if (cudaGraphEnabled && _cudaDecodeGraph.valid()) {
            // Replay: update the curLen slot outside the graph (stream-
            // ordered before the launch), replay the captured prefix, then
            // run the final (non-capturable) block immediately.
            cudaOps().updateDecodeCurLen(
                static_cast<std::int32_t>(cache.length()));
            _cudaDecodeGraph.launch(cudaOps().stream());
            _backend->runBlock(_config.blockCount - 1, xBuf, 1, cache,
                               buffers, false);
            _backend->applyResidualSteer(_config.blockCount - 1, xBuf, 1);
        } else if (cudaGraphEnabled && step == 2) {
            // Warmup-before-capture (vLLM's dummy-run pattern): step 1 runs
            // the first decode-shaped forward in IMMEDIATE mode (the else
            // branch below), so all lazy decode-shape work — cuBLAS(Lt)
            // workspace + algo selection, dynamic-smem opt-in
            // (cudaFuncSetAttribute), first-touch scratch allocs — happens
            // BEFORE capture. Capturing at step 1 recorded those illegal ops
            // and always failed at block 0 (GDN). Capture the warmed trunk at
            // step 2. The engine now owns the curLen slot
            // (per-kernel staging off) and pre-sets it; the embedding /
            // scale enqueued above run before capture (drained by the
            // sync), so only the block loop is captured.
            cudaOps().setPerKernelCurLenStaging(false);
            cudaOps().updateDecodeCurLen(
                static_cast<std::int32_t>(cache.length()));
            cudaOps().stream().synchronize();
            try {
                // Capture all but the final block. Qwen3-Next-style models
                // have a heterogeneous last trunk layer (gate/up quant with
                // no fused-K kernel => host top-K => a mid-record sync that
                // cannot be captured); it runs immediately after the graph.
                // If an EARLIER block is also non-capturable the capture
                // throws and we fall back to full immediate mode below.
                const std::uint32_t nCap =
                    _config.blockCount > 0 ? _config.blockCount - 1 : 0;
                _cudaDecodeGraph.capture(cudaOps().stream(), [&] {
                    for (std::uint32_t b = 0; b < nCap; ++b) {
                        _backend->runBlock(b, xBuf, 1, cache, buffers, false);
                        _backend->applyResidualSteer(b, xBuf, 1);
                    }
                });
                _cudaDecodeGraph.launch(cudaOps().stream());
                _backend->runBlock(_config.blockCount - 1, xBuf, 1, cache,
                                   buffers, false);
                _backend->applyResidualSteer(_config.blockCount - 1, xBuf, 1);
            } catch (const std::exception& e) {
                // Residual host sync mid-record (e.g. device-top-K off) —
                // fall back to immediate mode for the rest of the run.
                MM_LOG_WARN("engine",
                            "CUDA-graph decode capture failed ({}); "
                            "falling back to immediate mode", e.what());
                _cudaGraphDisabled = true;
                cudaOps().setPerKernelCurLenStaging(true);
                for (std::uint32_t b = 0; b < _config.blockCount; ++b) {
                    _backend->runBlock(b, xBuf, 1, cache, buffers, false);
                    _backend->applyResidualSteer(b, xBuf, 1);
                }
            }
        } else
#endif
        {
            for (std::uint32_t b = 0; b < _config.blockCount; ++b) {
                _backend->runBlock(b, xBuf, 1, cache, buffers, false);
                _backend->applyResidualSteer(b, xBuf, 1);
            }
        }
        cache.commit(1);

        // 5.27 I-3: collapse the HC streams for this decode step (replaces
        // output_norm) into xBuf before lm_head.
        if (useHc) {
            _backend->collapseHyperStreams(1, buffers, xBuf);
        }
        nextId = sampleNext(xBuf, vocab_lm,
                            *tensors.outNorm, *tensors.lmHead,
                            normFinal, logits, logitsSc,
                            std::span<const std::int32_t>{generated},
                            params.sampling,
                            /*skipFinalNorm=*/useHc);
        generated.push_back(nextId);

        // Per-token telemetry. Both the env-controlled NDJSON sink
        // and the in-process perf-regression detector (when set)
        // consume the same three numbers (wall_ms, cap_mhz, pkg_c),
        // so the sensor reads happen once.
        // sampleNext sync-waits on the lmHead matmul so tokT1 is
        // real wall-time including the whole layer chain.
        if (_decodeTrace != nullptr || _perfDetector != nullptr) {
            const auto tokT1 = clock::now();
            const double tokMs = std::chrono::duration<double, std::milli>(
                tokT1 - tokT0).count();
            std::uint32_t cap = 0;
            double pkg = -1.0;
            if (_gpuGovernor != nullptr) {
                cap = _gpuGovernor->currentCapMhz();
            }
            if (_governorMonitor != nullptr) {
                const auto r = _governorMonitor->read();
                if (r.package_temp_c.has_value()) {
                    pkg = static_cast<double>(*r.package_temp_c);
                }
            }
            if (_decodeTrace != nullptr) {
                std::fprintf(_decodeTrace,
                             "{\"tok\":%zu,\"wall_ms\":%.3f,"
                             "\"cap_mhz\":%u,\"pkg_c\":%.1f}\n",
                             step, tokMs, cap, pkg);
            }
            if (_perfDetector != nullptr) {
                _perfDetector->onDecodeToken(
                    PerfRegressionDetector::Sample{tokMs, cap, pkg});
            }
            // M8.K.0 diagnostic: emits a per-category share summary
            // every 50 tokens when diagnostics.traceOpTimes=true.
            // No-op otherwise. Only present on L0 today (see ctor).
            if (_opProfiler) {
                _opProfiler->maybeDumpAndReset(step);
            }
        }

        if (onToken && !onToken(nextId)) {
            aborted = true;
        }
    }

    if (_decodeTrace != nullptr) {
        std::fflush(_decodeTrace);
    }

    const auto decT1 = clock::now();
    decMs =
        std::chrono::duration<double, std::milli>(decT1 - decT0).count();

    // Detector consults the ring buffer once per run — computes p50,
    // compares against the rolling baseline, alerts + persists.
    // Never throws (noexcept), so it stays outside the try body's
    // hot path but inside the outer generate() try where a failure
    // is at worst logged.
    if (_perfDetector != nullptr) {
        _perfDetector->onRunComplete(generated.size());
    }
}

std::vector<std::vector<std::int32_t>>
InferenceEngine::generateBatchL0(
        const std::vector<std::vector<std::int32_t>>& prompts,
        std::size_t maxNew, std::int32_t eosId) {
    namespace cmp = mimirmind::compute;

    if (!_modelLoaded) {
        throw std::runtime_error("generateBatchL0: no model loaded");
    }
    if (prompts.empty()) {
        throw std::runtime_error("generateBatchL0: no prompts");
    }
    if (!_backend->capabilities().supportsBatchedDecode) {
        throw std::runtime_error(
            "generateBatchL0: the active backend does not implement "
            "synchronized batched decode (L0 Gemma 4 MoE only in Phase 1)");
    }
    if (_kvDtype != KvDtype::F32) {
        throw std::runtime_error(
            "generateBatchL0: Phase 1 supports F32 KV only");
    }
    const std::size_t nSeq = prompts.size();
    for (const auto& p : prompts) {
        if (p.empty()) {
            throw std::runtime_error("generateBatchL0: empty prompt");
        }
    }
    if (maxNew == 0) {
        return std::vector<std::vector<std::int32_t>>(nSeq);
    }

    // --- weight tensors (mirror generate()) -----------------------------
    const auto* tokEmb = _weights->find("token_embd.weight");
    if (tokEmb == nullptr) {
        tokEmb = _weights->find("tok_embeddings.weight");
    }
    const auto* outNorm = _weights->find("output_norm.weight");
    const auto* lmHead  = _weights->find("output.weight");
    if (lmHead == nullptr) {
        lmHead = _weights->find("token_embd.weight");
    }
    if (tokEmb == nullptr) {
        throw std::runtime_error("generateBatchL0: token embedding missing");
    }
    if (outNorm == nullptr || outNorm->type != core::gguf::GgmlType::F32) {
        throw std::runtime_error(
            "generateBatchL0: output_norm.weight missing or not F32");
    }
    if (lmHead == nullptr) {
        throw std::runtime_error("generateBatchL0: lm_head tensor missing");
    }

    const std::size_t d_model  = _config.embeddingLength;
    const std::size_t vocab_lm = lmHead->dimensions.size() >= 2
                                    ? lmHead->dimensions[1]
                                    : _tokenizer.vocabSize();
    const std::size_t vocab_emb = tokEmb->dimensions.size() >= 2
                                    ? tokEmb->dimensions[1]
                                    : _tokenizer.vocabSize();

    std::size_t maxPrefill = 0;
    for (const auto& p : prompts) {
        maxPrefill = std::max(maxPrefill, p.size());
    }
    // BlockBuffers / xBuf must hold the wider of a prefill chunk (T=Tp)
    // and a batched decode row-set (T=nSeq).
    const std::size_t maxT = std::max(maxPrefill, nSeq);
    ensureCapacity(maxT, maxPrefill, maxNew, vocab_lm, d_model);

    BlockBuffers& buffers  = *_blockBuffers;
    float* const  xBuf     = _xBufH     .as<float>();
    float* const  normFinal= _normFinalH.as<float>();
    float* const  logits   = _logitsH   .as<float>();
    float* const  logitsSc = _logitsScH .as<float>();

    // One independent single-sequence KvCache per stream. These are local
    // to the call (the persistent _kvCache is the single-session path).
    std::vector<std::unique_ptr<KvCache>> caches;
    std::vector<KvCache*>                 cachePtrs;
    caches.reserve(nSeq);
    cachePtrs.reserve(nSeq);
    for (std::size_t i = 0; i < nSeq; ++i) {
        caches.push_back(std::make_unique<KvCache>(
            *_ops, _maxContextTokens,
            _backend->kvDimPerLayer(),
            _backend->kvSourceLayerPerLayer(),
            _kvDtype));
        cachePtrs.push_back(caches.back().get());
    }
    const std::span<KvCache* const> cacheSpan{cachePtrs};

    const bool  embedScaleEnabled = _backend->capabilities().scalesEmbedding;
    const float embedScale = embedScaleEnabled
        ? std::sqrt(static_cast<float>(d_model))
        : 1.0F;
    auto scaleEmbeddingIfNeeded = [&](float* dst, std::size_t T) {
        if (embedScaleEnabled && T > 0) {
            _ops->mulScalarAsync(dst, embedScale, T * d_model);
        }
    };

    // Greedy sampling — the parity gate. temperature <= 0 is argmax; the
    // final-logit softcap is applied inside sampleNext.
    compute::SamplingParams greedy{};
    greedy.temperature = 0.0F;

    std::vector<std::vector<std::int32_t>> streams(nSeq);
    std::vector<std::int32_t>              current(nSeq, 0);
    std::vector<bool>                      finished(nSeq, false);

    // --- per-sequence prefill (single-seq runBlock into each cache) -----
    constexpr std::size_t kPrefillDrainThreshold = 256;
    for (std::size_t i = 0; i < nSeq; ++i) {
        const std::span<const std::int32_t> ids{prompts[i]};
        const std::size_t Tp = ids.size();

        cmp::embeddingLookup(tokEmb->type, tokEmb->usmPtr,
                             d_model, vocab_emb, ids, xBuf);
        scaleEmbeddingIfNeeded(xBuf, Tp);
        _backend->prepareForward(ids, xBuf, Tp);

        const bool drainPerBlock = Tp > kPrefillDrainThreshold;
        for (std::uint32_t b = 0; b < _config.blockCount; ++b) {
            _backend->runBlock(b, xBuf, Tp, *caches[i], buffers, false);
            _backend->applyResidualSteer(b, xBuf, Tp);
            if (drainPerBlock) {
                _ops->flush();
            }
        }
        caches[i]->commit(Tp);

        // First token from the last prefill row.
        const float* lastRow = xBuf + (Tp - 1) * d_model;
        const std::int32_t first = sampleNext(
            lastRow, vocab_lm, *outNorm, *lmHead,
            normFinal, logits, logitsSc, ids, greedy);
        streams[i].push_back(first);
        current[i] = first;
        if (eosId >= 0 && first == eosId) {
            finished[i] = true;
        }
    }

    // --- lock-step batched decode ---------------------------------------
    // Each iteration embeds every stream's current token into a contiguous
    // [nSeq, d_model] batch, runs the batched block chain, commits one row
    // to every cache, then greedily samples per stream.
    for (std::size_t produced = 1; produced < maxNew; ++produced) {
        bool allDone = true;
        for (std::size_t i = 0; i < nSeq; ++i) {
            if (!finished[i]) { allDone = false; break; }
        }
        if (allDone) {
            break;
        }
        // Position guard — every cache advances one row this step; stop if
        // the batch would overflow the configured context.
        std::size_t maxLen = 0;
        for (std::size_t i = 0; i < nSeq; ++i) {
            maxLen = std::max(maxLen, caches[i]->length());
        }
        if (maxLen + 1 > _maxContextTokens) {
            break;
        }

        cmp::embeddingLookup(tokEmb->type, tokEmb->usmPtr,
                             d_model, vocab_emb,
                             std::span<const std::int32_t>{current}, xBuf);
        scaleEmbeddingIfNeeded(xBuf, nSeq);
        _backend->prepareForward(
            std::span<const std::int32_t>{current}, xBuf, nSeq);

        for (std::uint32_t b = 0; b < _config.blockCount; ++b) {
            _backend->runBlockBatched(b, xBuf, nSeq, cacheSpan, buffers, false);
            _backend->applyResidualSteer(b, xBuf, nSeq);
        }
        for (std::size_t i = 0; i < nSeq; ++i) {
            caches[i]->commit(1);
        }

        for (std::size_t i = 0; i < nSeq; ++i) {
            // Finished streams keep stepping (their row was computed and
            // committed to keep the batch lock-step) but produce no output.
            if (finished[i]) {
                continue;
            }
            const std::int32_t next = sampleNext(
                xBuf + i * d_model, vocab_lm, *outNorm, *lmHead,
                normFinal, logits, logitsSc,
                std::span<const std::int32_t>{streams[i]}, greedy);
            streams[i].push_back(next);
            current[i] = next;
            if (eosId >= 0 && next == eosId) {
                finished[i] = true;
            }
        }
    }

    return streams;
}

std::vector<std::vector<float>>
InferenceEngine::forwardVerify(std::span<const std::int32_t> newTokens,
                               ForwardProbe*                 probe) {
    namespace cmp = mimirmind::compute;

    if (!_modelLoaded) {
        throw std::runtime_error(
            "InferenceEngine::forwardVerify: no model loaded");
    }
    if (newTokens.empty()) {
        return {};
    }
    if (_backend == nullptr) {
        throw std::runtime_error(
            "forwardVerify: architecture '" + _config.architecture +
            "' has no backend");
    }

    const auto* tokEmb = _weights->find("token_embd.weight");
    if (tokEmb == nullptr) {
        tokEmb = _weights->find("tok_embeddings.weight");
    }
    const auto* outNorm = _weights->find("output_norm.weight");
    const auto* lmHead  = _weights->find("output.weight");
    if (lmHead == nullptr) {
        lmHead = _weights->find("token_embd.weight");
    }
    if (tokEmb == nullptr) {
        throw std::runtime_error("forwardVerify: token embedding missing");
    }
    if (outNorm == nullptr || outNorm->type != core::gguf::GgmlType::F32) {
        throw std::runtime_error(
            "forwardVerify: output_norm.weight missing or not F32");
    }
    if (lmHead == nullptr) {
        throw std::runtime_error("forwardVerify: lm_head tensor missing");
    }

    const std::size_t N        = newTokens.size();
    const std::size_t vocab_lm = lmHead->dimensions.size() >= 2
                                    ? lmHead->dimensions[1]
                                    : _tokenizer.vocabSize();
    const std::size_t vocab_emb = tokEmb->dimensions.size() >= 2
                                     ? tokEmb->dimensions[1]
                                     : _tokenizer.vocabSize();
    const std::size_t d_model  = _config.embeddingLength;

    // Admission + scratch sizing. Reuse the same helper as generate();
    // Tp is where the KV would end up if we committed everything,
    // maxNew=0 because verify never extends past N.
    const std::size_t curLen = (_kvCache != nullptr) ? _kvCache->length() : 0;
    ensureCapacity(N, curLen + N, 0, vocab_lm, d_model);

    KvCache&      cache   = *_kvCache;
    BlockBuffers& buffers = *_blockBuffers;

    float* const xBuf      = _xBufH     .as<float>();
    float* const normFinal = _normFinalH.as<float>();
    float* const logits    = _logitsH   .as<float>();
    float* const logitsSc  = _logitsScH .as<float>();

    // Gemma-family sqrt(d_model) embedding scale, delegated to backend.
    const bool  embedScaleEnabled = _backend->capabilities().scalesEmbedding;
    const float embedScale = embedScaleEnabled
        ? std::sqrt(static_cast<float>(d_model)) : 1.0F;

    cmp::embeddingLookup(tokEmb->type, tokEmb->usmPtr,
                         d_model, vocab_emb,
                         newTokens, xBuf);
    if (embedScaleEnabled) {
        _ops->mulScalarAsync(xBuf, embedScale, N * d_model);
    }

    _backend->prepareForward(newTokens, xBuf, N);

    // Per-row logits: rmsNorm(final) + lmHead into _logitsHostScratch.
    // `logits` is device memory on HIP discrete (HipAllocKind::Device).
    // A bulk D→H copy is required before the host-side vector copy —
    // otherwise `emplace_back(logits, logits + vocab_lm)` reads stale
    // or unmapped device pages and the caller sees garbage. On L0 UMA
    // the readback is a no-op-cost intra-address-space memcpy.
    if (_logitsHostScratch.size() < vocab_lm) {
        _logitsHostScratch.resize(vocab_lm);
    }
    const auto rowLogits = [&](const float* row) {
        _ops->rmsNormAsync(row, 1, d_model,
                          static_cast<const float*>(outNorm->usmPtr),
                          _config.rmsNormEps, normFinal);
        _gmm->matmul(lmHead->type, lmHead->usmPtr,
                    vocab_lm, d_model, normFinal, 1,
                    logits, logitsSc);
        _ops->readbackToHost(_logitsHostScratch.data(), logits,
                             vocab_lm * sizeof(float));
        return std::vector<float>(_logitsHostScratch.begin(),
                                  _logitsHostScratch.begin() +
                                      static_cast<std::ptrdiff_t>(vocab_lm));
    };
    const auto listed = [](const std::vector<std::uint32_t>& v, std::uint32_t b) {
        return std::find(v.begin(), v.end(), b) != v.end();
    };
    std::size_t lensPos = N - 1;
    // Stage tap (7.2 Hugin): installed for this forward only, removed on every
    // exit path so a throwing block never leaves a tap on the backend.
    struct TapGuard {
        arch::ArchBackend* b{nullptr};
        ~TapGuard() { if (b != nullptr) b->clearStageTap(); }
    } tapGuard;
    if (probe != nullptr) {
        probe->hidden.clear();
        probe->lens.clear();
        probe->stageData.clear();
        if (!probe->stages.empty() || !probe->stageEdits.empty()) {
            const auto observed = [probe](std::string_view stage, std::size_t block) {
                const bool nameOk = std::find(probe->stages.begin(), probe->stages.end(),
                                              stage) != probe->stages.end();
                const bool blockOk = probe->stageBlocks.empty() ||
                    std::find(probe->stageBlocks.begin(), probe->stageBlocks.end(),
                              static_cast<std::uint32_t>(block)) != probe->stageBlocks.end();
                return nameOk && blockOk;
            };
            const auto edited = [probe](std::string_view stage, std::size_t block) {
                return std::any_of(probe->stageEdits.begin(), probe->stageEdits.end(),
                                   [&](const ForwardProbe::StageEdit& e) {
                                       return e.stage == stage && e.block == block;
                                   });
            };
            arch::ArchBackend::StageTap tap;
            tap.wants = [observed, edited](std::string_view stage, std::size_t block) {
                return observed(stage, block) || edited(stage, block);
            };
            tap.onStage = [probe, observed](std::string_view stage, std::size_t block,
                                            std::vector<float>&& data, std::size_t rows,
                                            std::size_t cols) {
                if (observed(stage, block)) {
                    probe->stageData[{std::string{stage}, static_cast<std::uint32_t>(block)}] =
                        ForwardProbe::Stage{rows, cols, std::move(data)};
                }
            };
            tap.edit = [probe](std::string_view stage, std::size_t block,
                               std::vector<float>& data, std::size_t rows, std::size_t cols) {
                bool changed = false;
                for (const auto& e : probe->stageEdits) {
                    if (e.stage == stage && e.block == block && e.fn) {
                        changed = e.fn(data, rows, cols) || changed;
                    }
                }
                return changed;
            };
            _backend->setStageTap(std::move(tap));
            tapGuard.b = _backend.get();
        }
        if (probe->lensPosition != static_cast<std::size_t>(-1)) {
            if (probe->lensPosition >= N) {
                throw std::runtime_error("forwardVerify: probe lensPosition out of range");
            }
            lensPos = probe->lensPosition;
        }
    }

    // Batched block forward. runBlock writes provisional K/V rows to
    // [curLen, curLen+N); commit is deferred to commitVerified().
    for (std::uint32_t b = 0; b < _config.blockCount; ++b) {
        _backend->runBlock(b, xBuf, N, cache, buffers, false);
        _backend->applyResidualSteer(b, xBuf, N);
        if (probe == nullptr) {
            continue;
        }
        // 7.3 residual write hooks (host round trip; preview path only).
        bool anyEdit = false;
        for (const auto& re : probe->residualEdits) {
            anyEdit = anyEdit || re.block == b;
        }
        if (anyEdit) {
            std::vector<float> h(N * d_model);
            _ops->readbackToHost(h.data(), xBuf, h.size() * sizeof(float));
            for (const auto& re : probe->residualEdits) {
                if (re.block != b) {
                    continue;
                }
                if (re.values.size() != d_model) {
                    throw std::runtime_error("forwardVerify: residual edit needs d_model values");
                }
                const bool all = re.position == static_cast<std::size_t>(-1);
                if (!all && re.position >= N) {
                    throw std::runtime_error("forwardVerify: residual edit position out of range");
                }
                for (std::size_t r = all ? 0 : re.position; r < (all ? N : re.position + 1); ++r) {
                    float* row = h.data() + r * d_model;
                    for (std::size_t i = 0; i < d_model; ++i) {
                        row[i] = re.mode == ForwardProbe::ResidualEdit::Mode::Set
                                     ? re.values[i] : row[i] + re.values[i];
                    }
                }
            }
            _ops->uploadHostBytes(xBuf, h.data(), h.size() * sizeof(float));
        }
        if (listed(probe->hiddenBlocks, b)) {
            std::vector<float> h(N * d_model);
            _ops->readbackToHost(h.data(), xBuf, h.size() * sizeof(float));
            probe->hidden.emplace(b, std::move(h));
        }
        if (listed(probe->lensBlocks, b)) {
            probe->lens.emplace(b, rowLogits(xBuf + lensPos * d_model));
        }
    }

    // Per-position logits. rmsNorm + lmHead matmul is cheap next to the
    // block chain, so no need to batch M=N here — a loop keeps the
    // scratch requirement at vocab_lm floats (M=1).
    std::vector<std::vector<float>> out;
    out.reserve(N);
    for (std::size_t i = 0; i < N; ++i) {
        out.push_back(rowLogits(xBuf + i * d_model));
    }
    return out;
}

void InferenceEngine::commitVerified(
    std::span<const std::int32_t> acceptedTokens) {
    if (acceptedTokens.empty()) {
        return;
    }
    if (_kvCache == nullptr) {
        throw std::runtime_error(
            "commitVerified: KV cache not allocated (forwardVerify never ran)");
    }
    _kvCache->commit(acceptedTokens.size());
    _cachedTokens.insert(_cachedTokens.end(),
                         acceptedTokens.begin(), acceptedTokens.end());
}

// --- Serving substrate ------------------------------------------------
// The batched-generation harnesses + persistent continuous-batch state live
// in engine::ServingSession (a friend collaborator, lazily constructed).
engine::ServingSession& InferenceEngine::serving() {
    // Single home of the create-on-first-use lifecycle the batch / generate /
    // MTP / DFlash entry points used to repeat inline (8.30.11.3 seam).
    if (_servingSession == nullptr) {
        _servingSession = std::make_unique<engine::ServingSession>(*this);
    }
    return *_servingSession;
}

engine::ServingSession& InferenceEngine::servingOrThrow(const char* ctx) {
    // For the step/prefill paths that require a prepared serving state: never
    // lazily create — a missing session is a caller error.
    if (_servingSession == nullptr) {
        throw std::runtime_error(std::string(ctx) +
                                 ": ensureServingState not called");
    }
    return *_servingSession;
}

std::vector<std::vector<std::int32_t>>
InferenceEngine::generateBatch(
        const std::vector<std::vector<std::int32_t>>& prompts,
        std::size_t maxNew, std::int32_t eosId) {
    return serving().generateBatch(prompts, maxNew, eosId);
}

std::vector<std::vector<std::int32_t>>
InferenceEngine::generateServingParity(std::span<const std::int32_t> promptIds,
                                       std::size_t nSeq, std::size_t maxNew) {
    return serving().generateServingParity(promptIds, nSeq, maxNew);
}

void InferenceEngine::ensureServingState(std::size_t maxBatch,
                                         std::size_t maxContext) {
    serving().ensureServingState(maxBatch, maxContext);
}

void InferenceEngine::stepServing(std::span<const ServingSlotStep> steps,
                                  std::span<std::int32_t>          outTokens,
                                  std::vector<TokenLogprobs>*      outLp) {
    servingOrThrow("stepServing").stepServing(steps, outTokens, outLp);
}

void InferenceEngine::setServingSlotSampling(
        std::size_t slot, const compute::SamplingParams& sampling,
        std::span<const std::int32_t> promptTail) {
    // 8.19.5: per-slot sampling for the serving decode path. Called by the
    // batcher at admission; a missing session (or the L0 slab path) keeps the
    // greedy default, matching pre-sampling behaviour.
    if (_servingSession != nullptr) {
        _servingSession->setSlotSampling(slot, sampling, promptTail);
    }
}

void InferenceEngine::setServingSlotToolConstraint(
        std::size_t slot, std::shared_ptr<model::ToolCallConstraint> c) {
    // 8.19.13.2: per-slot tool-call grammar constraint (nullptr = none).
    if (_servingSession != nullptr) {
        _servingSession->setSlotToolConstraint(slot, std::move(c));
    }
}

std::int32_t InferenceEngine::prefillSlot(std::size_t slot,
                                          std::span<const std::int32_t> tokens,
                                          std::size_t startPos,
                                          bool produceToken,
                                          TokenLogprobs* outLp) {
    return servingOrThrow("prefillSlot").prefillSlot(slot, tokens, startPos,
                                                     produceToken, outLp);
}

void InferenceEngine::captureSlotSsmCkpt(std::size_t slot, std::size_t pos) {
    if (_servingSession != nullptr) {
        _servingSession->captureSlotSsmCkpt(slot, pos);
    }
}

std::size_t InferenceEngine::slotCkptBestPos(std::size_t slot,
                                             std::size_t lcp) const {
    return _servingSession == nullptr ? 0
                                      : _servingSession->slotCkptBestPos(slot, lcp);
}

void InferenceEngine::restoreSlotSsmCkptAtPos(std::size_t slot, std::size_t pos) {
    if (_servingSession != nullptr) {
        _servingSession->restoreSlotSsmCkptAtPos(slot, pos);
    }
}

void InferenceEngine::pruneSlotSsmCkpts(std::size_t slot, std::size_t keepMaxPos) {
    if (_servingSession != nullptr) {
        _servingSession->pruneSlotSsmCkpts(slot, keepMaxPos);
    }
}

void InferenceEngine::clearSlotSsmCkpts(std::size_t slot) {
    if (_servingSession != nullptr) {
        _servingSession->clearSlotSsmCkpts(slot);
    }
}

bool InferenceEngine::servingSlabPrefixResume() const noexcept {
    return _servingSession != nullptr && _servingSession->slabPrefixResume();
}

bool InferenceEngine::servingResumeSlotKv(std::size_t slot, std::size_t pos) {
    return _servingSession == nullptr || _servingSession->resumeSlotKv(slot, pos);
}

std::size_t InferenceEngine::servingKvBytesPerToken() const noexcept {
    return _servingSession == nullptr ? 0
                                      : _servingSession->servingKvBytesPerToken();
}

bool InferenceEngine::releaseServingSlotKv(std::size_t slot) {
    return _servingSession != nullptr &&
           _servingSession->releaseServingSlotKv(slot);
}

bool InferenceEngine::servingSharedKv() const noexcept {
    return _servingSession != nullptr && _servingSession->sharedKvPool();
}

bool InferenceEngine::servingReserveSlotKv(std::size_t slot, std::size_t nTok) {
    return _servingSession == nullptr || _servingSession->reserveSlotKv(slot, nTok);
}

bool InferenceEngine::servingSwapIdleSlots(std::size_t a, std::size_t b) {
    return _servingSession != nullptr && _servingSession->swapIdleSlots(a, b);
}

bool InferenceEngine::servingMoveLiveSlot(std::size_t dst, std::size_t src) {
    return _servingSession != nullptr && _servingSession->moveLiveSlot(dst, src);
}

void InferenceEngine::servingTrimSlotKv(std::size_t slot, std::size_t keepTok) {
    if (_servingSession != nullptr) {
        _servingSession->trimSlotKv(slot, keepTok);
    }
}

InferenceEngine::ServingKvBlocks InferenceEngine::servingKvBlocks() const noexcept {
    return _servingSession != nullptr ? _servingSession->kvBlocks() : ServingKvBlocks{};
}

// --- 5.28.1.2.b cross-slot GDN prefix sharing (delegating wrappers) --------
std::uint64_t InferenceEngine::snapshotSlotToPrefixImage(
        std::size_t slot, std::size_t pos, const std::int32_t* tokens,
        std::string_view scope) {
    return _servingSession == nullptr
               ? 0
               : _servingSession->snapshotSlotToPrefixImage(slot, pos, tokens, scope);
}

bool InferenceEngine::lookupPrefixImage(std::span<const std::int32_t> prompt,
                                        std::size_t& outPos,
                                        std::uint64_t& outPayload,
                                        std::string_view scope) {
    outPos = 0;
    outPayload = 0;
    return _servingSession != nullptr &&
           _servingSession->lookupPrefixImage(prompt.data(), prompt.size(),
                                              outPos, outPayload, scope);
}

bool InferenceEngine::restorePrefixImageToSlot(std::size_t slot,
                                               std::uint64_t payload) {
    return _servingSession != nullptr &&
           _servingSession->restorePrefixImageToSlot(slot, payload);
}

void InferenceEngine::acquirePrefixImage(std::uint64_t payload) {
    if (_servingSession != nullptr) {
        _servingSession->acquirePrefixImage(payload);
    }
}

void InferenceEngine::releasePrefixImage(std::uint64_t payload) {
    if (_servingSession != nullptr) {
        _servingSession->releasePrefixImage(payload);
    }
}

bool InferenceEngine::crossSlotEnabled() const {
    return _servingSession != nullptr && _servingSession->crossSlotEnabled();
}

void InferenceEngine::drainPrefixImageFrees() {
    if (_servingSession != nullptr) {
        _servingSession->drainPrefixImageFrees();
    }
}

std::size_t InferenceEngine::servingPrefillChunk() const {
    return _servingSession == nullptr ? 0
                                      : _servingSession->prefillChunkSize();
}

void InferenceEngine::prefillSlotsBatched(
        std::size_t                                    firstSlot,
        std::span<const std::span<const std::int32_t>> chunks,
        std::span<const std::size_t>                   startPositions,
        bool                                           produceToken,
        std::span<std::int32_t>                        outFirstTok,
        std::vector<TokenLogprobs>*                    outLp,
        std::span<const std::uint8_t>                  holeRows) {
    servingOrThrow("prefillSlotsBatched")
        .runVarlenPrefill(firstSlot, chunks, startPositions, produceToken,
                          outFirstTok, outLp, holeRows);
}

std::size_t InferenceEngine::servingPrefillMaxRows() const {
    return _servingSession == nullptr ? 0
                                      : _servingSession->prefillMaxRows();
}

bool InferenceEngine::servingSlabSubstrate() const {
    return _servingSession != nullptr && _servingSession->slabSubstrate();
}

bool InferenceEngine::supportsBatchedDecode() const noexcept {
    return _backend != nullptr && _backend->capabilities().supportsBatchedDecode;
}

std::vector<std::vector<float>>
InferenceEngine::stepServingVerify(std::span<const VerifySlot>   slots,
                                   std::span<const std::int32_t> tokensTimeMajor,
                                   std::size_t                   depth) {
    return servingOrThrow("stepServingVerify")
        .stepServingVerify(slots, tokensTimeMajor, depth);
}

InferenceEngine::MtpDraftParityResult
InferenceEngine::mtpDraftParity(std::span<const std::int32_t> prompt,
                                std::size_t nSeq, std::size_t depth) {
    return serving().mtpDraftParity(prompt, nSeq, depth);
}

std::vector<std::vector<std::int32_t>>
InferenceEngine::generateBatchMtp(std::span<const std::int32_t> prompt,
                                  std::size_t nSeq, std::size_t maxNew,
                                  std::size_t depth, std::int32_t eosId) {
    return serving().generateBatchMtp(prompt, nSeq, maxNew, depth, eosId);
}

std::vector<std::vector<std::int32_t>>
InferenceEngine::generateBatchDflash(std::span<const std::int32_t> prompt,
                                     std::size_t nSeq, std::size_t maxNew,
                                     std::size_t depth, std::int32_t eosId,
                                     std::string_view drafterDir,
                                     std::size_t* draftedOut,
                                     std::size_t* acceptedOut) {
    return serving().generateBatchDflash(prompt, nSeq, maxNew, depth,
                                         eosId, drafterDir, draftedOut,
                                         acceptedOut);
}

std::vector<std::vector<std::int32_t>>
InferenceEngine::generateBatchMtpMulti(
        const std::vector<std::vector<std::int32_t>>& prompts,
        std::size_t maxNew, std::size_t depth, std::int32_t eosId) {
    return serving().generateBatchMtpMulti(prompts, maxNew, depth, eosId);
}

std::size_t InferenceEngine::servingMaxBatch() const noexcept {
    return _servingSession != nullptr ? _servingSession->maxBatch() : 0;
}

std::size_t InferenceEngine::servingMaxContext() const noexcept {
    return _servingSession != nullptr ? _servingSession->maxContext() : 0;
}

bool InferenceEngine::mtpAvailable() const noexcept {
    if (_config.nextnPredictLayers == 0 || !_weights.has_value()) {
        return false;
    }
    if (dynamic_cast<arch::Qwen3_5MoeBackend*>(_backend.get()) == nullptr) {
        return false;
    }
    return _weights->findBlock(_config.blockCount, "nextn.eh_proj.weight") != nullptr;
}

std::vector<std::int32_t>
InferenceEngine::generateMtp(std::span<const std::int32_t> promptIds,
                             std::size_t maxNew, std::size_t mtpDepth,
                             std::int32_t eosId,
                             std::size_t* draftedOut, std::size_t* acceptedOut) {
    // The draft/verify/accept loop + MTP scratch live in engine::MtpDecoder
    // (a friend collaborator). Constructed lazily on first use.
    if (_mtpDecoder == nullptr) {
        _mtpDecoder = std::make_unique<engine::MtpDecoder>(*this);
    }
    return _mtpDecoder->generate(promptIds, maxNew, mtpDepth, eosId,
                                 draftedOut, acceptedOut);
}

bool InferenceEngine::dflashAvailable() const noexcept {
    if (!_weights.has_value()) {
        return false;
    }
    if (dynamic_cast<arch::Qwen3_5MoeBackend*>(_backend.get()) == nullptr) {
        return false;
    }
    // Needs a borrowable embed + lm_head (tied embeddings are fine).
    const auto* tokEmb = _weights->find("token_embd.weight");
    if (tokEmb == nullptr) {
        tokEmb = _weights->find("tok_embeddings.weight");
    }
    return tokEmb != nullptr;
}

std::vector<std::int32_t>
InferenceEngine::generateDflash(std::span<const std::int32_t> promptIds,
                                std::size_t maxNew, std::size_t draftN,
                                std::int32_t eosId, std::string_view drafterDir,
                                std::size_t* draftedOut, std::size_t* acceptedOut) {
    // The DFlash drafter + tap sinks + draft/verify/accept loop live in
    // engine::DFlashDecoder (a friend collaborator). Constructed lazily.
    return ensureDflashDecoder().generate(promptIds, maxNew, draftN, eosId,
                                          drafterDir, draftedOut, acceptedOut);
}

engine::DFlashDecoder& InferenceEngine::ensureDflashDecoder() {
    if (_dflashDecoder == nullptr) {
        _dflashDecoder = std::make_unique<engine::DFlashDecoder>(*this);
    }
    return *_dflashDecoder;
}

} // namespace mimirmind::runtime