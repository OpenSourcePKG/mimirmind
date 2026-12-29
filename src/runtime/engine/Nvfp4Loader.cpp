// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "runtime/engine/Nvfp4Loader.hpp"

#include "runtime/InferenceEngine.hpp"

#ifdef MIMIRMIND_HAVE_CUDA

#include "compute/cuda/CudaMaterializerOps.hpp"
#include "core/gpu/cuda/CudaComputeContext.hpp"
#include "core/gpu/cuda/CudaMemoryAllocator.hpp"
#include "core/ipc/SharedWeightArena.hpp"
#include "core/log/Log.hpp"
#include "core/modelopt/BlockScaleSwizzle.hpp"
#include "core/modelopt/CompressedTensorsConfig.hpp"
#include "core/modelopt/Gemma4Materializer.hpp"
#include "core/modelopt/HfQuantConfig.hpp"
#include "core/modelopt/Kolibri1Materializer.hpp"
#include "core/modelopt/Qwen3_5DenseMaterializer.hpp"
#include "core/modelopt/Qwen3_5MoeMaterializer.hpp"
#include "core/safetensors/SafetensorsModel.hpp"
#include "runtime/nvfp4/ComputeOpsUploader.hpp"
#include "runtime/nvfp4/Gemma4Config.hpp"
#include "runtime/nvfp4/Kolibri1Config.hpp"
#include "runtime/nvfp4/NvFp4WeightsMap.hpp"
#include "runtime/nvfp4/Qwen3_5MoeConfig.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#endif

namespace mimirmind::runtime::engine {

#ifndef MIMIRMIND_HAVE_CUDA

void Nvfp4Loader::load(InferenceEngine&, std::string_view, std::string_view,
                       core::safetensors::SafetensorsModel*) {
    throw std::runtime_error("Nvfp4Loader::load: NVFP4 requires the CUDA "
                             "backend (built without MIMIRMIND_ENABLE_CUDA)");
}

void Nvfp4Loader::compactAfterLoad(InferenceEngine&) {}

void Nvfp4Loader::loadHeaderOnly(InferenceEngine&, std::string_view, std::string_view) {
    throw std::runtime_error("Nvfp4Loader::loadHeaderOnly: NVFP4 requires the CUDA "
                             "backend (built without MIMIRMIND_ENABLE_CUDA)");
}

#else

namespace {

// GB10 driver behaviour (verified via OOM-dump forensics on the 122B load):
// cudaFree hands device pages back to the DRIVER pool, not the OS, and the
// pool does not serve differently-sized re-allocations — interleaving
// ~400 MiB source frees with ~500 MiB bank allocations therefore grows the
// physical footprint monotonically until the global OOM killer fires (or,
// under pool pressure, live neighbouring managed mappings get corrupted:
// the blk.7/blk.22 illegal-access ladder). Fix: every big block (expert
// source slab, expert bank) comes from ONE process-lifetime pool in ONE
// size class, so a freed source slab physically becomes the next bank.
// 7.2.5: banks built by buildMoeExpertBanks (FP4-TC) do not come from this
// pool, so on Kolibri-1 all 150 source slabs ended up free and pinned ~41 GiB
// for the process lifetime. compactAfterLoad releases free blocks once the load
// is done; a 2026-11-22 GB10 probe (CUDA 13.3, driver 580) showed cudaFree of
// managed and device memory returning the pages to the OS, including reuse at
// a different size.
constexpr std::size_t kBigBlockMin   = 256ull << 20;
constexpr std::size_t kBigBlockQuant = 512ull << 20;

struct BigBlockPool {
    std::mutex                          mtx;
    std::vector<void*>                  freeBlocks;   // all kBigBlockQuant
    std::vector<compute::ComputeBuffer> chunks;       // owned until trimmed
    // 7.2.5: block -> bytes of the live view handed out on it. A reused block
    // keeps the pages its largest earlier tenant touched, so a 300 MiB bank on
    // a block that held a 480 MiB source slab pins ~180 MiB nobody reads.
    std::unordered_map<void*, std::size_t> inUse;
};

BigBlockPool& bigBlockPool() {
    static BigBlockPool* p = new BigBlockPool();   // intentionally leaked
    return *p;
}

compute::ComputeBuffer bigBlockAlloc(core::cuda::CudaComputeContext& ctx,
                                     std::size_t bytes) {
    if (bytes > kBigBlockQuant) {
        throw std::runtime_error(
            "bigBlockAlloc: request " + std::to_string(bytes)
            + " exceeds the 512 MiB block quantum");
    }
    // 7.2.3: under a shared weight arena, bypass the process-lifetime pool —
    // the arena itself recycles a freed slab's range for the next bank and
    // punches the pages back to the OS, and pool blocks must never outlive
    // the engine that owns the arena.
    if (core::ipc::ScopedWeightArena::current() != nullptr) {
        void* raw = ctx.allocator().allocate(bytes, core::cuda::CudaAllocKind::Managed);
        return compute::ComputeBuffer{
            raw, bytes,
            [](void* p, std::size_t b, void* c) noexcept {
                static_cast<core::cuda::CudaMemoryAllocator*>(c)
                    ->deallocate(p, b, core::cuda::CudaAllocKind::Managed);
            },
            &ctx.allocator()};
    }
    auto& pool = bigBlockPool();
    void* ptr = nullptr;
    {
        std::lock_guard<std::mutex> g(pool.mtx);
        if (!pool.freeBlocks.empty()) {
            ptr = pool.freeBlocks.back();
            pool.freeBlocks.pop_back();
        }
    }
    if (ptr == nullptr) {
        // Managed, not Device: the pool never returns blocks to the driver
        // (recycling is in-process), so the driver's size-class reuse quirk
        // cannot bite — and Managed avoids the ~97 GiB device carve-out the
        // 122B load hit at 180 pooled chunks (90 GiB).
        void* raw = ctx.allocator().allocate(
            kBigBlockQuant, core::cuda::CudaAllocKind::Managed);
        if (raw == nullptr) {
            throw std::runtime_error(
                "bigBlockAlloc: OOM allocating a 512 MiB pool block");
        }
        compute::ComputeBuffer chunk{
            raw, kBigBlockQuant,
            [](void* p, std::size_t b, void* c) noexcept {
                static_cast<core::cuda::CudaMemoryAllocator*>(c)
                    ->deallocate(p, b, core::cuda::CudaAllocKind::Managed);
            },
            &ctx.allocator()};
        ptr = raw;
        std::lock_guard<std::mutex> g(pool.mtx);
        pool.chunks.push_back(std::move(chunk));
    }
    {
        std::lock_guard<std::mutex> g(pool.mtx);
        pool.inUse[ptr] = bytes;
    }
    // Non-owning view; the "deleter" returns the block to the pool.
    return compute::ComputeBuffer{
        ptr, bytes,
        [](void* p, std::size_t, void*) noexcept {
            auto& pl = bigBlockPool();
            std::lock_guard<std::mutex> g(pl.mtx);
            pl.inUse.erase(p);
            pl.freeBlocks.push_back(p);
        },
        nullptr};
}

/// MemAvailable in MiB (diagnostics only; -1 if unreadable).
long memAvailableMiB() {
    std::ifstream f("/proc/meminfo");
    std::string   key, unit;
    long          kib = 0;
    while (f >> key >> kib >> unit) {
        if (key == "MemAvailable:") {
            return kib / 1024;
        }
    }
    return -1;
}

void logBigBlockPool(const char* stage) {
    auto&         pool = bigBlockPool();
    std::size_t   chunks = 0, freeN = 0, used = 0;
    std::uint64_t usedBytes = 0;
    {
        std::lock_guard<std::mutex> g(pool.mtx);
        chunks = pool.chunks.size();
        freeN  = pool.freeBlocks.size();
        used   = pool.inUse.size();
        for (const auto& kv : pool.inUse) usedBytes += kv.second;
    }
    MM_LOG_INFO("engine",
                "big-block pool {}: {} blocks ({} MiB), {} in use holding {} MiB, {} free; "
                "MemAvailable {} MiB",
                stage, chunks, (chunks * kBigBlockQuant) >> 20, used, usedBytes >> 20, freeN,
                memAvailableMiB());
}

/// DeviceUploader that routes big allocations (the per-expert source slabs)
/// through the big-block pool and everything else to the plain ComputeOps
/// path (managed memory — host-readable, as embeddings/norms need).
class PooledUploader final : public runtime::nvfp4::DeviceUploader {
public:
    PooledUploader(core::cuda::CudaComputeContext& ctx,
                   compute::ComputeOps&            ops) noexcept
        : _ctx(ctx), _inner(ops) {}

    [[nodiscard]] compute::ComputeBuffer allocate(std::size_t bytes) override {
        // Pool only quantum-sized blocks (the expert source slabs). Larger
        // single tensors (embed_tokens / lm_head BF16, ~1.4 GiB) stay on the
        // managed path — the host reads embeddings directly, and they are
        // never part of the free/realloc churn the pool exists to absorb.
        if (bytes >= kBigBlockMin && bytes <= kBigBlockQuant) {
            return bigBlockAlloc(_ctx, bytes);
        }
        return _inner.allocate(bytes);
    }
    void uploadHostBytes(void* deviceDst, const void* hostSrc,
                         std::size_t bytes) override {
        _inner.uploadHostBytes(deviceDst, hostSrc, bytes);
    }

private:
    core::cuda::CudaComputeContext&    _ctx;
    runtime::nvfp4::ComputeOpsUploader _inner;
};

/// True if `config.json` names a Gemma-4 model (compressed-tensors
/// "nvfp4-pack-quantized"), vs a ModelOpt qwen35moe checkpoint. Keyed on the
/// top-level `model_type` / `architectures[0]` (a Gemma-4 unified multimodal
/// checkpoint reports e.g. "Gemma4UnifiedForConditionalGeneration").
bool isGemma4Config(const std::string& configText) {
    nlohmann::json j =
        nlohmann::json::parse(configText, nullptr, /*allow_exceptions=*/false);
    if (!j.is_object()) {
        return false;
    }
    auto lower = [](std::string s) {
        for (char& ch : s) ch = static_cast<char>(std::tolower(
                              static_cast<unsigned char>(ch)));
        return s;
    };
    auto contains = [&](const std::string& hay, const char* needle) {
        return lower(hay).find(needle) != std::string::npos;
    };
    if (j.contains("model_type") && j["model_type"].is_string()
        && contains(j["model_type"].get<std::string>(), "gemma")) {
        return true;
    }
    if (j.contains("architectures") && j["architectures"].is_array()
        && !j["architectures"].empty() && j["architectures"][0].is_string()) {
        return contains(j["architectures"][0].get<std::string>(), "gemma");
    }
    return false;
}

} // namespace

namespace {

/// 8.19.7: pick up the checkpoint's recommended sampling truncation
/// (generation_config.json top_p/top_k) as per-model server defaults —
/// vLLM does the same. Absent file / fields leave the neutral values.
void applyGenerationConfigDefaults(model::LlmConfig&            cfg,
                                   const std::filesystem::path& dir) {
    std::ifstream f(dir / "generation_config.json");
    if (!f) {
        return;
    }
    const auto j = nlohmann::json::parse(f, /*cb=*/nullptr,
                                         /*allow_exceptions=*/false);
    if (j.is_discarded() || !j.is_object()) {
        return;
    }
    if (j.contains("top_p") && j["top_p"].is_number()) {
        cfg.samplingTopPDefault = j["top_p"].get<float>();
    }
    if (j.contains("top_k") && j["top_k"].is_number_integer()) {
        cfg.samplingTopKDefault = j["top_k"].get<std::uint32_t>();
    }
    // 5.x: the checkpoint's recommended TEMPERATURE, but only when it ships
    // do_sample=true (i.e. the model is meant to be sampled, not argmax'd). This
    // is what the server's non-thinking anti-loop floor lifts a greedy request to
    // — model-declared, not hardcoded (vLLM reads the same field). 0 = no
    // recommendation (GGUF path / do_sample=false) => floor stays a no-op.
    const bool doSample = j.contains("do_sample") && j["do_sample"].is_boolean()
                          && j["do_sample"].get<bool>();
    if (doSample && j.contains("temperature") && j["temperature"].is_number()) {
        cfg.samplingTempDefault = j["temperature"].get<float>();
    }
    // HF-standard repetition_penalty (when the checkpoint ships one) becomes the
    // server's per-model default repetition penalty — model-declared, not a
    // hardcoded constant. freq/window stay at the LlmConfig defaults (not
    // HF-standard fields); those are tunable per model via config, not per arch
    // in server code.
    if (j.contains("repetition_penalty") && j["repetition_penalty"].is_number()) {
        cfg.repetitionPenaltyDefault = j["repetition_penalty"].get<float>();
    }
    if (cfg.samplingTopPDefault < 1.0F || cfg.samplingTopKDefault > 0 ||
        cfg.samplingTempDefault > 0.0F) {
        MM_LOG_INFO("engine",
                    "generation_config.json sampling defaults: temp={} top_p={} "
                    "top_k={} (do_sample={}; applied when a request samples "
                    "without its own / anti-loop floor)",
                    cfg.samplingTempDefault, cfg.samplingTopPDefault,
                    cfg.samplingTopKDefault, doSample ? 1 : 0);
    }
}

// Detect whether the checkpoint's chat template actually uses a <think>
// reasoning block. Qwen3-Coder-Next ships the <think>/</think> tokens in its
// vocab but its chat_template.jinja never references them — feeding it the
// empty pre-closed think block (the qwen3.6 "thinking off" prompt shape) is
// out-of-distribution. Data-driven so it is right for every model without an
// arch switch; absent template file leaves it unknown (heuristic fallback).
void detectTemplateThinking(model::LlmConfig&            cfg,
                            const std::filesystem::path& dir) {
    std::ifstream f(dir / "chat_template.jinja");
    if (!f) {
        return;   // unknown -> encoder keeps its <think>-token heuristic
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string tpl = ss.str();
    // 8.24: store the raw template for the opt-in JinjaChatTemplate renderer.
    cfg.chatTemplate = tpl;
    const bool uses = tpl.find("<think>") != std::string::npos
                      || tpl.find("enable_thinking") != std::string::npos;
    cfg.templateUsesThink = uses;
    MM_LOG_INFO("engine",
                "chat_template.jinja: think block {} (generation prompt {})",
                uses ? "used" : "NOT used",
                uses ? "pre-opens <think>" : "plain assistant turn");

    // Tool-definition dialect: Qwen3-Coder-Next renders each tool as structured
    // XML (via a render_extra_keys macro building <function><name>…), while
    // qwen3.6 uses `tool | tojson`. Detect the structured form by its macro /
    // structural markers; anything else keeps the JSON form. Feeding the wrong
    // form breaks auto-mode tool calling (bare ```json body, no <tool_call>).
    const bool structuredTools =
        tpl.find("render_extra_keys") != std::string::npos
        || (tpl.find("<function>") != std::string::npos
            && tpl.find("<name>") != std::string::npos);
    cfg.toolDefsStructuredXml = structuredTools;
    MM_LOG_INFO("engine",
                "chat_template.jinja: tool definitions rendered as {}",
                structuredTools ? "structured XML (<function><name>…)"
                                : "JSON (tool | tojson)");
}

/// Strip a trailing ".weight" (7 chars) from an NVFP4 tensor base name to get
/// the sidecar-scale stem (`<stem>.weight_scale` / `.weight_scale_2`). Matches
/// the historical inline logic exactly: drops the last 7 chars when the name is
/// longer than 7, else returns it unchanged (no suffix check).
std::string stripDotWeight(const std::string& name) {
    return name.size() > 7 ? name.substr(0, name.size() - 7) : name;
}

/// The single-projection NVFP4 -> blocked-NVFP4 repack shared by every dense
/// keep-path (Gemma-4 dense, qwen3_5 dense, shared experts, lm_head sibling):
/// allocate the blocked buffer, run the repackage kernel, and sync. `blkBytes`
/// is (elems/32)*20; the caller keeps it for its own byte accounting.
compute::ComputeBuffer repackNvfp4Blk(
        compute::cuda::CudaMaterializerOps& devOps,
        core::cuda::CudaComputeContext&     cudaCtx,
        std::size_t                         blkBytes,
        const runtime::nvfp4::NvFp4DeviceTensor* pk,
        const runtime::nvfp4::NvFp4DeviceTensor* bs,
        float global, std::uint64_t rows, std::uint64_t in) {
    compute::ComputeBuffer nb = devOps.allocateWeight(blkBytes);
    devOps.repackageNvfp4ToBlk(nb.get(), pk->devPtr, bs->devPtr, global, rows, in);
    cudaCtx.stream().synchronize();
    return nb;
}

} // namespace

void Nvfp4Loader::loadGemma4(InferenceEngine&                     e,
                             const std::string&                   dir,
                             const std::string&                   configText,
                             std::string_view                     checkpointDir,
                             std::string_view                     tokenizerGguf,
                             core::safetensors::SafetensorsModel* attachedSm) {
        MM_LOG_INFO("engine",
                    "loadModelNvfp4: '{}' — Gemma-4 (compressed-tensors, dense "
                    "text tower)", checkpointDir);
        e._config = runtime::nvfp4::parseGemma4SafetensorsConfig(configText);
        applyGenerationConfigDefaults(e._config, dir);

        if (tokenizerGguf.empty()) {
            e._tokenizer.loadFromHfJson(dir);
        } else {
            e._reader.open(tokenizerGguf);
            e._tokenizer.loadFromGguf(e._reader);
        }

        runtime::nvfp4::ComputeOpsUploader uploader(*e._ops);
        e._nvfp4Model = std::make_unique<runtime::nvfp4::NvFp4Model>(
            attachedSm ? runtime::nvfp4::loadNvfp4Model(*attachedSm, dir, uploader)
                       : runtime::nvfp4::loadNvfp4Model(dir, uploader));

        core::safetensors::SafetensorsModel localSm;
        if (attachedSm == nullptr) localSm.open(dir);
        core::safetensors::SafetensorsModel& sm = attachedSm ? *attachedSm : localSm;
        core::modelopt::Gemma4Arch garch;
        garch.numLayers = static_cast<int>(e._config.blockCount);
        garch.isFullAttn.assign(e._config.blockCount, false);
        for (std::size_t L = 0; L < e._config.blockCount; ++L) {
            // Full-attention where the per-layer SWA mask says NOT sliding.
            const bool sliding = (L < e._config.slidingWindowPattern.size())
                                     ? static_cast<bool>(
                                           e._config.slidingWindowPattern[L])
                                     : true;
            garch.isFullAttn[L] = !sliding;
        }
        const std::vector<core::modelopt::MaterializationStep> gsteps =
            core::modelopt::planGemma4Materialization(sm, garch);

        auto& gCudaCtx =
            static_cast<core::cuda::CudaComputeContext&>(*e._computeCtx);
        compute::cuda::CudaMaterializerOps gDevOps(gCudaCtx, *e._ops);
        e._materializedBf16 =
            runtime::nvfp4::executeMaterialization(gsteps, *e._nvfp4Model,
                                                   gDevOps);
        gCudaCtx.stream().synchronize();

        // 5.13 (M-Cuda.Gemma-NVFP4-TC) — keep the dense projections in native
        // blocked-NVFP4 instead of the just-materialised BF16, so decode reads
        // 4-bit weights (¼ the bytes) on the weight-bandwidth-bound path. Same
        // repackage as the qwen shared-expert keep-path below (repackageNvfp4ToBlk
        // + isNvfp4Blk → NVFP4_BLK in buildBf16WeightsMap; the Gemma backend
        // dispatch is type-driven so it routes to matmul_nvfp4blk automatically).
        // Gemma4 has no experts/GDN → EVERY NVFP4-sourced projection is dense;
        // norms/embeds are BF16 passthroughs (src.kind != Nvfp4) and stay BF16.
        // Opt-in, default OFF (prod stays on the BF16 path until A/B'd).
        if (const char* ge = std::getenv("MIMIRMIND_GEMMA_NVFP4_DECODE");
            ge != nullptr && std::string_view{ge} != "0") {
            std::size_t nRepack = 0;
            std::uint64_t bytesBefore = 0, bytesAfter = 0;
            for (const auto& step : gsteps) {
                if (step.sources.size() != 1) continue;
                const auto& src = step.sources[0];
                if (src.kind != core::modelopt::SourceKind::Nvfp4) continue;
                if ((src.in % 32) != 0) continue;
                auto it = std::find_if(
                    e._materializedBf16.begin(), e._materializedBf16.end(),
                    [&](const runtime::nvfp4::MaterializedTensor& t) {
                        return t.ggufName == step.ggufName;
                    });
                if (it == e._materializedBf16.end() || it->isF32) continue;
                // compressed-tensors gemma4 sets the scale sidecar names
                // explicitly on the source (packed=.weight_packed,
                // block=.weight_scale, global=.weight_global_scale stored as a
                // RECIPROCAL). Use those directly rather than reconstructing the
                // qwen35moe .weight/.weight_scale_2 convention.
                const auto* pk = e._nvfp4Model->find(src.hfWeightName);
                const auto* bs = src.blockScaleName.empty()
                                     ? nullptr
                                     : e._nvfp4Model->find(src.blockScaleName);
                const auto* gs = src.globalScaleName.empty()
                                     ? nullptr
                                     : e._nvfp4Model->find(src.globalScaleName);
                if (pk == nullptr || bs == nullptr || gs == nullptr) continue;
                float global = gDevOps.readF32(gs->devPtr);
                if (src.globalIsReciprocal) {
                    global = 1.0F / global;   // dequant MULTIPLIES by the global
                }
                const std::size_t blkBytes =
                    (static_cast<std::size_t>(it->elems) / 32) * 20;
                compute::ComputeBuffer nb = repackNvfp4Blk(
                    gDevOps, gCudaCtx, blkBytes, pk, bs, global,
                    src.rows, src.in);
                bytesBefore += static_cast<std::uint64_t>(it->elems) * 2;
                bytesAfter  += blkBytes;
                it->buffer     = std::move(nb);   // frees the BF16 buffer (RAII)
                it->isNvfp4Blk = true;
                ++nRepack;
            }
            MM_LOG_INFO("engine",
                        "loadModelNvfp4: gemma4 kept {} dense projections native "
                        "blocked-NVFP4 (MIMIRMIND_GEMMA_NVFP4_DECODE) "
                        "({} MiB -> {} MiB)",
                        nRepack, bytesBefore >> 20, bytesAfter >> 20);
        }

        e._weights.emplace(
            runtime::nvfp4::buildBf16WeightsMap(e._materializedBf16));
        e._nvfp4Model.reset();
        MM_LOG_INFO("engine",
                    "loadModelNvfp4: gemma4 materialised {} BF16 tensors",
                    e._materializedBf16.size());
}

void Nvfp4Loader::compactAfterLoad(InferenceEngine& e) {
    logBigBlockPool("after load");
    const char* env = std::getenv("MIMIRMIND_POOL_COMPACT");
    if (env != nullptr && env[0] == '0') {
        return;   // A/B escape hatch: keep the pool exactly as the load left it
    }
    auto& pool = bigBlockPool();
    auto isPoolView = [&pool](const void* p) {
        std::lock_guard<std::mutex> g(pool.mtx);
        return pool.inUse.count(const_cast<void*>(p)) != 0;
    };
    auto& cudaCtx = static_cast<core::cuda::CudaComputeContext&>(*e._computeCtx);
    cudaCtx.stream().synchronize();
    // 1. Move every pool-backed weight buffer into an exact-size allocation,
    //    one at a time (peak +1 buffer); its block goes back to the free list.
    std::size_t   moved = 0;
    std::uint64_t movedBytes = 0;
    for (auto& t : e._materializedBf16) {
        for (compute::ComputeBuffer* buf :
             {&t.buffer, &t.tcNibbleBank, &t.tcSfbBank, &t.tcGlobalsBank}) {
            if (buf->get() == nullptr || buf->bytes() == 0 || !isPoolView(buf->get())) {
                continue;
            }
            compute::ComputeBuffer exact = e._ops->allocateWeight(buf->bytes());
            if (exact.get() == nullptr) {
                throw std::runtime_error("Nvfp4Loader::compactAfterLoad: allocation failed "
                                         "for '" + t.ggufName + "'");
            }
            cudaCtx.allocator().copyD2D(exact.get(), buf->get(), buf->bytes());
            movedBytes += buf->bytes();
            *buf = std::move(exact);   // old view's deleter frees the block to the pool
            ++moved;
        }
    }
    // 2. Release every free block to the driver (cudaFree returns the pages
    //    to the OS on GB10 — 7.2.5 probe). Blocks still in use (none for the
    //    weight map after step 1) stay.
    std::size_t trimmed = 0;
    {
        std::lock_guard<std::mutex> g(pool.mtx);
        for (void* p : pool.freeBlocks) {
            auto it = std::find_if(pool.chunks.begin(), pool.chunks.end(),
                                   [p](const compute::ComputeBuffer& c) { return c.get() == p; });
            if (it != pool.chunks.end()) {
                pool.chunks.erase(it);   // ComputeBuffer dtor -> cudaFree
                ++trimmed;
            }
        }
        pool.freeBlocks.clear();
    }
    if (moved > 0) {
        e._weights.reset();
        e._weights.emplace(runtime::nvfp4::buildBf16WeightsMap(e._materializedBf16));
    }
    MM_LOG_INFO("engine",
                "big-block pool compacted: {} weight buffer(s) / {} MiB moved to exact-size "
                "allocations, {} block(s) released (MIMIRMIND_POOL_COMPACT=0 disables)",
                moved, movedBytes >> 20, trimmed);
    logBigBlockPool("after compaction");
}

void Nvfp4Loader::loadKolibri1Header(InferenceEngine&   e,
                                     const std::string& dir,
                                     const std::string& configText,
                                     std::string_view   tokenizerGguf) {
    // 1. Arch params from config.json.
    e._config = runtime::nvfp4::parseKolibri1SafetensorsConfig(configText);
    // 5.40 Bienenelfe-1.1 (kolibri1_1) shares this path: Kolibri1Backend runs
    // its dense lead, shared KV and sparse attention from the parsed config.
    // The coarse block selection above index_pool_size is not implemented, so
    // the context is capped there.
    if (e._config.indexPoolSize > 0 && e._config.contextLength > e._config.indexPoolSize) {
        MM_LOG_INFO("engine",
                    "kolibri1_1: context capped {} -> {} (coarse block selection "
                    "not implemented)", e._config.contextLength, e._config.indexPoolSize);
        e._config.contextLength = e._config.indexPoolSize;
    }
    applyGenerationConfigDefaults(e._config, dir);
    detectTemplateThinking(e._config, dir);

    // 2. Tokenizer — plain GPT-2/Qwen byte-level BPE (I-2), parsed from the
    //    checkpoint's tokenizer.json unless an explicit GGUF tokenizer wins.
    if (tokenizerGguf.empty()) {
        e._tokenizer.loadFromHfJson(dir);
    } else {
        e._reader.open(tokenizerGguf);
        e._tokenizer.loadFromGguf(e._reader);
    }
}

void Nvfp4Loader::loadHeaderOnly(InferenceEngine& e,
                                 std::string_view checkpointDir,
                                 std::string_view tokenizerGguf) {
    const std::string dir{checkpointDir};
    std::ifstream f(std::filesystem::path{dir} / "config.json");
    if (!f) {
        throw std::runtime_error("Nvfp4Loader::loadHeaderOnly: cannot read " + dir +
                                 "/config.json");
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string configText = ss.str();
    // 7.2.3: shared-weight attach rebuilds the weight map from the owner's
    // manifest, so only the header (config + tokenizer) is read here. Kolibri-1
    // is the first architecture wired; the others keep their config parse
    // interleaved with the upload and refuse until they are split the same way.
    if (!runtime::nvfp4::isKolibri1Config(configText)) {
        throw std::runtime_error("Nvfp4Loader::loadHeaderOnly: shared-weight attach "
                                 "supports kolibri1 checkpoints only (got '" + dir + "')");
    }
    loadKolibri1Header(e, dir, configText, tokenizerGguf);
}

void Nvfp4Loader::loadKolibri1(InferenceEngine&                     e,
                               const std::string&                   dir,
                               const std::string&                   configText,
                               std::string_view                     checkpointDir,
                               std::string_view                     tokenizerGguf,
                               core::safetensors::SafetensorsModel* attachedSm) {
    MM_LOG_INFO("engine",
                "loadModelNvfp4: '{}' — Kolibri-1 (pure-attention MoE, FP8 "
                "128x128-block)", checkpointDir);
    // 1.+2. Arch params from config.json, tokenizer.
    loadKolibri1Header(e, dir, configText, tokenizerGguf);

    // 3. Upload the FP8 weights (+ F32 block-scale grids + BF16 passthroughs)
    //    to the device. The routed-expert sources go through the big-block pool
    //    (one consolidated slab per layer+projection via expertSlabKey) so each
    //    freed slab physically becomes the next expert bank during the streaming
    //    requant below.
    auto& poolCtx =
        static_cast<core::cuda::CudaComputeContext&>(*e._computeCtx);
    PooledUploader uploader(poolCtx, *e._ops);
    e._nvfp4Model = std::make_unique<runtime::nvfp4::NvFp4Model>(
        attachedSm ? runtime::nvfp4::loadNvfp4Model(*attachedSm, dir, uploader)
                   : runtime::nvfp4::loadNvfp4Model(dir, uploader));

    // 4. Build the materialization plan (checkpoint-truth FP8/BF16 classes).
    core::safetensors::SafetensorsModel localSm;
    if (attachedSm == nullptr) localSm.open(dir);
    core::safetensors::SafetensorsModel& sm = attachedSm ? *attachedSm : localSm;
    core::modelopt::Kolibri1Arch karch{
        static_cast<int>(e._config.blockCount),
        static_cast<int>(e._config.expertCount)};
    karch.denseLeadLayers = static_cast<int>(e._config.denseLeadLayers);
    if (!e._config.kvSourceLayer.empty()) {
        for (std::size_t l = 0; l < e._config.blockCount; ++l) {
            karch.ownsKv.push_back(e._config.ownsKv(l));
        }
    }
    const std::vector<core::modelopt::MaterializationStep> steps =
        core::modelopt::planKolibri1Materialization(sm, karch);

    // 5. Dequantise to BF16/F32 on device, DEFERRING the routed experts — their
    //    full BF16 image (~156 GiB across 50 layers x 384 experts) would OOM the
    //    128 GiB part. The deferred steps emit empty placeholders; the streaming
    //    requant fills them straight into blocked-FP8 banks.
    auto& cudaCtx = static_cast<core::cuda::CudaComputeContext&>(*e._computeCtx);
    compute::cuda::CudaMaterializerOps devOps(cudaCtx, *e._ops);
    const std::function<bool(const std::string&)> deferExperts =
        [](const std::string& n) {
            return n.size() > 5
                && (n.rfind(".ffn_gate_exps.weight") != std::string::npos
                    || n.rfind(".ffn_up_exps.weight") != std::string::npos
                    || n.rfind(".ffn_down_exps.weight") != std::string::npos);
        };
    e._materializedBf16 =
        runtime::nvfp4::executeMaterialization(steps, *e._nvfp4Model, devOps,
                                               deferExperts);
    cudaCtx.stream().synchronize();

    // 6. Stream the deferred routed experts into stacked expert banks. The
    //    checkpoint decides the bank type per the plan's expert source kind:
    //    Nvfp4 (I-9 offline requant, 5.34.10) -> FP4-TC banks via the shared
    //    buildMoeExpertBanks; Fp8Block128 (the native FP8 baseline) -> blocked
    //    FP8 banks. A mixed checkpoint (NVFP4 routed experts, FP8 shared/attn)
    //    is fine — the shared expert and attention stay on their FP8/BF16 path.
    const bool expertsNvfp4 = [&steps] {
        for (const auto& st : steps) {
            if (st.ggufName.find(".ffn_gate_exps.weight") != std::string::npos) {
                return !st.sources.empty()
                    && st.sources.front().kind
                           == core::modelopt::SourceKind::Nvfp4;
            }
        }
        return false;
    }();
    if (expertsNvfp4) {
        buildMoeExpertBanks(e, steps, cudaCtx, devOps);
    } else {
        buildMoeExpertBanksFp8Block128(e, steps, cudaCtx, devOps);
    }

    // 6b. Survivor check: every deferred expert must now hold a real bank
    //     (FP8 blocked, or an NVFP4-TC / NVFP4-blk bank from buildMoeExpertBanks).
    for (const auto& t : e._materializedBf16) {
        if (deferExperts(t.ggufName) && t.buffer.bytes() == 0
            && !t.isFp8 && !t.isNvfp4Tc && !t.isNvfp4Blk) {
            throw std::runtime_error(
                "Nvfp4Loader: deferred Kolibri-1 expert '" + t.ggufName +
                "' was not repacked to a bank (empty buffer)");
        }
    }

    // 7. Expose the result as a GGUF-convention WeightsMap and drop the uploads.
    e._weights.emplace(runtime::nvfp4::buildBf16WeightsMap(e._materializedBf16));
    e._nvfp4Model.reset();
    MM_LOG_INFO("engine",
                "loadModelNvfp4: kolibri1 materialised {} tensors",
                e._materializedBf16.size());
}

void Nvfp4Loader::buildMoeExpertBanksFp8Block128(
        InferenceEngine&                                        e,
        const std::vector<core::modelopt::MaterializationStep>& steps,
        core::cuda::CudaComputeContext&                         cudaCtx,
        compute::cuda::CudaMaterializerOps&                     devOps) {
    if (!e._nvfp4Model) {
        return;
    }
    auto isExpert = [](std::string_view n) {
        return n.ends_with(".ffn_gate_exps.weight")
            || n.ends_with(".ffn_up_exps.weight")
            || n.ends_with(".ffn_down_exps.weight");
    };

    // Free a repacked step's FP8 source slab (the per-expert `.weight` + its
    // `.weight_scale_inv` grid). expertSlabKey grouped all of a (layer,
    // projection)'s experts into ONE pool block, refcounted by member count;
    // releasing every member (384 weights + 384 scale grids) drops the refcount
    // to zero and returns the ~480 MiB block to the pool, where the next bank
    // (~510 MiB, same size class) reuses it.
    auto releaseStepSources =
        [&](const core::modelopt::MaterializationStep& st) {
            for (const auto& src : st.sources) {
                const std::string b{src.hfWeightName};
                const std::string bNoW =
                    b.size() > 7 ? b.substr(0, b.size() - 7) : b;
                e._nvfp4Model->releaseTensor(b);
                e._nvfp4Model->releaseTensor(bNoW + ".weight_scale_inv");
            }
        };

    compute::ComputeBuffer scratch;       // BF16 image of ONE expert, reused
    std::uint64_t          scratchElems = 0;
    std::size_t            nBanks = 0;
    std::uint64_t          bytesEquivBf16 = 0, bytesAfter = 0;

    for (const auto& step : steps) {
        if (!isExpert(step.ggufName)) {
            continue;
        }
        auto it = std::find_if(
            e._materializedBf16.begin(), e._materializedBf16.end(),
            [&](const runtime::nvfp4::MaterializedTensor& t) {
                return t.ggufName == step.ggufName;
            });
        if (it == e._materializedBf16.end()) {
            continue;
        }
        if ((it->elems % 32) != 0) {
            throw std::runtime_error(
                "Nvfp4Loader: Kolibri-1 expert bank '" + step.ggufName +
                "' has an element count not divisible by 32 (FP8 32-block)");
        }
        const std::size_t bankBytes =
            (static_cast<std::size_t>(it->elems) / 32) * 34;
        compute::ComputeBuffer bank =
            (bankBytes >= kBigBlockMin && bankBytes <= kBigBlockQuant)
                ? bigBlockAlloc(cudaCtx, bankBytes)
                : devOps.allocateWeight(bankBytes);
        if (bank.get() == nullptr) {
            throw std::runtime_error(
                "Nvfp4Loader: Kolibri-1 expert bank alloc failed ("
                + step.ggufName + ", " + std::to_string(bankBytes >> 20)
                + " MiB) — device memory exhausted during streaming requant");
        }
        auto* bankPtr = static_cast<std::uint8_t*>(bank.get());

        for (const auto& src : step.sources) {
            if (src.kind != core::modelopt::SourceKind::Fp8Block128) {
                throw std::runtime_error(
                    "Nvfp4Loader: Kolibri-1 expert source '" + src.hfWeightName
                    + "' is not block-128 FP8");
            }
            const runtime::nvfp4::NvFp4DeviceTensor* w =
                e._nvfp4Model->find(src.hfWeightName);
            const std::string base = stripDotWeight(src.hfWeightName);
            const runtime::nvfp4::NvFp4DeviceTensor* sc =
                e._nvfp4Model->find(base + ".weight_scale_inv");
            if (w == nullptr || sc == nullptr) {
                throw std::runtime_error(
                    "Nvfp4Loader: Kolibri-1 expert source '" + src.hfWeightName
                    + "' (or its .weight_scale_inv) is not resident");
            }
            const std::uint64_t perExpert = src.rows * src.in;
            if (scratchElems < perExpert) {
                scratch = devOps.allocateWeight(
                    static_cast<std::size_t>(perExpert) * 2);  // BF16
                scratchElems = perExpert;
            }
            // On-disk FP8 128x128-block -> BF16 scratch -> 32-block FP8 bank.
            // Both kernels run on the context stream, so the quantize reads a
            // completed dequant and the next expert's dequant waits on this
            // quantize — scratch is safely reused without a per-expert sync.
            devOps.dequantFp8Block128(w->devPtr, sc->devPtr, src.rows, src.in,
                                      scratch.get());
            const std::size_t byteOff =
                (static_cast<std::size_t>(src.dstElemOffset) / 32) * 34;
            devOps.quantizeBf16ToFp8(bankPtr + byteOff, scratch.get(),
                                     src.rows, src.in);
        }
        // All dequant/quantize kernels for this step are enqueued; sync before
        // freeing the sources they read (releaseStepSources) and before the
        // scratch is reused by the next step.
        cudaCtx.stream().synchronize();

        bytesEquivBf16 += static_cast<std::uint64_t>(it->elems) * 2;
        bytesAfter     += bankBytes;
        it->buffer = std::move(bank);   // fills the deferred placeholder
        it->isFp8  = true;
        ++nBanks;
        releaseStepSources(step);
    }
    MM_LOG_INFO("engine",
                "loadModelNvfp4: kolibri1 routed experts -> {} blocked-FP8 "
                "E4M3 banks (deferred BF16 {} MiB -> FP8 {} MiB)",
                nBanks, bytesEquivBf16 >> 20, bytesAfter >> 20);
}

void Nvfp4Loader::regroupGatedDeltaNetValueHeads(
        InferenceEngine& e, core::cuda::CudaComputeContext& cudaCtx,
        compute::cuda::CudaMaterializerOps& devOps) {
        const std::size_t KH  = e._config.ssmNumKHeads();   // num k heads (16)
        const std::size_t VH  = e._config.ssmNumVHeads();   // num v heads (32)
        const std::size_t HD  = e._config.ssmHeadDim();     // head dim (128)
        const std::size_t GQA = (KH > 0) ? VH / KH : 1;     // v-per-k (2)
        const std::size_t vDim = VH * HD;                   // value dim (4096)
        if (GQA >= 2 && KH * GQA * HD == vDim) {
            std::vector<std::size_t> perm(vDim);
            for (std::size_t k = 0; k < KH; ++k) {
                for (std::size_t j = 0; j < GQA; ++j) {
                    for (std::size_t d = 0; d < HD; ++d) {
                        const std::size_t src = k * GQA * HD + j * HD + d;
                        const std::size_t dst = j * KH * HD + k * HD + d;
                        perm[dst] = src;
                    }
                }
            }
            // Per-HEAD permutation (same (k,j)->(j,k) regroup, but at head
            // granularity) for the per-value-head decay/beta tensors. These
            // (ssm_alpha/ssm_beta projections + ssm_a/ssm_dt biases) select one
            // scalar per value head, so they must be regrouped to [rep,k] to
            // stay paired with the [rep,k] value stream — otherwise the
            // delta-rule recurrence applies each head's decay/beta to the wrong
            // value head, which is norm-invisible per token but compounds over
            // the sequence into long-generation degeneration.
            std::vector<std::size_t> permHead(VH);
            for (std::size_t k = 0; k < KH; ++k) {
                for (std::size_t j = 0; j < GQA; ++j) {
                    permHead[j * KH + k] = k * GQA + j;
                }
            }
            // Upload the two index arrays to device once (int, values < vDim/VH).
            // The gathers run on-device, so the whole regroup never round-trips
            // the tensors through host memory — but the result is byte-identical
            // to the old host memcpy loop (same permutation, same bytes).
            std::vector<int> permI(vDim), permHeadI(VH);
            for (std::size_t i = 0; i < vDim; ++i) {
                permI[i] = static_cast<int>(perm[i]);
            }
            for (std::size_t i = 0; i < VH; ++i) {
                permHeadI[i] = static_cast<int>(permHead[i]);
            }
            compute::ComputeBuffer permDev =
                devOps.allocateWeight(vDim * sizeof(int));
            compute::ComputeBuffer permHeadDev =
                devOps.allocateWeight(VH * sizeof(int));
            e._ops->uploadHostBytes(permDev.get(), permI.data(),
                                    vDim * sizeof(int));
            e._ops->uploadHostBytes(permHeadDev.get(), permHeadI.data(),
                                    VH * sizeof(int));
            const auto* permDevI     = static_cast<const int*>(permDev.get());
            const auto* permHeadDevI = static_cast<const int*>(permHeadDev.get());
            // Each gather writes to fresh scratch (a device gather cannot alias
            // src=dst), then a D2D copy folds it back into `base`; both are on
            // the context stream, and a per-tensor sync makes the scratch safe
            // to free (the old host path was likewise synchronous per tensor via
            // readbackToHost).
            auto regroupRows = [&](runtime::nvfp4::MaterializedTensor& t,
                                   std::size_t rowStart) {
                const std::size_t inCols    = t.ggufDims[0];
                const std::size_t elemBytes = t.isF32 ? 4 : 2;
                const std::size_t rowBytes  = inCols * elemBytes;
                const std::size_t nbytes    = vDim * rowBytes;
                auto* base = static_cast<std::uint8_t*>(t.buffer.get())
                             + rowStart * rowBytes;
                compute::ComputeBuffer scratch = devOps.allocateWeight(nbytes);
                devOps.permuteRowsAsync(scratch.get(), base, permDevI,
                                        vDim, rowBytes);
                devOps.copyBytes(base, scratch.get(), nbytes);
                cudaCtx.stream().synchronize();
            };
            auto regroupCols = [&](runtime::nvfp4::MaterializedTensor& t) {
                const std::size_t cols      = t.ggufDims[0];  // == vDim
                const std::size_t rows      = t.ggufDims[1];
                const std::size_t elemBytes = t.isF32 ? 4 : 2;
                const std::size_t nbytes    = rows * cols * elemBytes;
                auto* base = static_cast<std::uint8_t*>(t.buffer.get());
                compute::ComputeBuffer scratch = devOps.allocateWeight(nbytes);
                devOps.permuteColsAsync(scratch.get(), base, permDevI,
                                        rows, cols, elemBytes);
                devOps.copyBytes(base, scratch.get(), nbytes);
                cudaCtx.stream().synchronize();
            };
            // Permute the VH output rows (one per value head) of a per-head
            // projection weight ([VH, inCols] row-major), or the VH elements of
            // a 1-D per-head bias, by permHead.
            auto regroupHeadRows = [&](runtime::nvfp4::MaterializedTensor& t) {
                const std::size_t inCols    = t.ggufDims[0];
                const std::size_t elemBytes = t.isF32 ? 4 : 2;
                const std::size_t rowBytes  = inCols * elemBytes;
                const std::size_t nbytes    = VH * rowBytes;
                auto* base = static_cast<std::uint8_t*>(t.buffer.get());
                compute::ComputeBuffer scratch = devOps.allocateWeight(nbytes);
                devOps.permuteRowsAsync(scratch.get(), base, permHeadDevI,
                                        VH, rowBytes);
                devOps.copyBytes(base, scratch.get(), nbytes);
                cudaCtx.stream().synchronize();
            };
            auto regroupHeadVec = [&](runtime::nvfp4::MaterializedTensor& t) {
                const std::size_t elemBytes = t.isF32 ? 4 : 2;
                const std::size_t nbytes    = VH * elemBytes;
                auto* base = static_cast<std::uint8_t*>(t.buffer.get());
                compute::ComputeBuffer scratch = devOps.allocateWeight(nbytes);
                devOps.permuteRowsAsync(scratch.get(), base, permHeadDevI,
                                        VH, elemBytes);
                devOps.copyBytes(base, scratch.get(), nbytes);
                cudaCtx.stream().synchronize();
            };
            auto numElems = [](const runtime::nvfp4::MaterializedTensor& t) {
                std::size_t n = 1;
                for (std::size_t dd : t.ggufDims) n *= dd;
                return n;
            };
            std::size_t regrouped = 0;
            for (auto& t : e._materializedBf16) {
                const std::string& n = t.ggufName;
                if (n.ends_with(".attn_qkv.weight")) {
                    regroupRows(t, /*rowStart=*/2 * KH * HD);
                    ++regrouped;
                } else if (n.ends_with(".ssm_conv1d.weight")) {
                    regroupRows(t, /*rowStart=*/2 * KH * HD);
                    ++regrouped;
                } else if (n.ends_with(".attn_gate.weight")) {
                    regroupRows(t, /*rowStart=*/0);
                    ++regrouped;
                } else if (n.ends_with(".ssm_out.weight")) {
                    regroupCols(t);
                    ++regrouped;
                } else if (n.ends_with(".ssm_alpha.weight") ||
                           n.ends_with(".ssm_beta.weight")) {
                    // Per-head decay/beta projections: VH output rows.
                    regroupHeadRows(t);
                    ++regrouped;
                } else if (n.ends_with(".ssm_a") || n.ends_with(".ssm_dt.bias")) {
                    // Per-head scalar biases ([VH]); regroup the VH elements.
                    if (numElems(t) == VH) {
                        regroupHeadVec(t);
                        ++regrouped;
                    } else {
                        MM_LOG_WARN("engine",
                                    "GDN regroup: {} has {} elems (expected VH={}) "
                                    "— skipped",
                                    n, numElems(t), VH);
                    }
                }
            }
            cudaCtx.stream().synchronize();
            MM_LOG_INFO("engine",
                        "loadModelNvfp4: GatedDeltaNet value-head regroup "
                        "applied to {} tensors (KH={} GQA={} HD={})",
                        regrouped, KH, GQA, HD);
        }
}

void Nvfp4Loader::buildMoeExpertBanks(
        InferenceEngine&                                        e,
        const std::vector<core::modelopt::MaterializationStep>& steps,
        core::cuda::CudaComputeContext&                         cudaCtx,
        compute::cuda::CudaMaterializerOps&                     devOps) {
        const char* mq = std::getenv("MIMIRMIND_NVFP4_MOE");
        const std::string_view moeMode = (mq == nullptr) ? "nvfp4" : mq;
        auto isExpert = [](std::string_view n) {
            return n.ends_with(".ffn_gate_exps.weight")
                || n.ends_with(".ffn_up_exps.weight")
                || n.ends_with(".ffn_down_exps.weight");
        };
        if (moeMode == "nvfp4" && e._nvfp4Model) {
            // Routed experts, three modes (MIMIRMIND_GROUPED_MOE):
            //   default = "additive": blocked-NVFP4 bank (decode) + FP4-TC side
            //             banks (prefill grouped GEMM). Both wins, ~2x routed
            //             memory. The default when CUTLASS is linked.
            //   "3" = "tc-only": one plain-nibble bank (NVFP4_TC) used by BOTH
            //             prefill AND decode; no blocked bank (saves memory, but
            //             the TC decode kernel is ~18% slower than blocked).
            //   "0" = "blocked": legacy blocked-NVFP4 only (no prefill win).
            const bool tcAvail = e._ops->moeGroupedGemmNvfp4TcAvailable();
            const char* gEnv = std::getenv("MIMIRMIND_GROUPED_MOE");
            const std::string_view gv = gEnv ? std::string_view(gEnv) : std::string_view();
            const bool forceBlocked = (gv == "0") || !tcAvail;
            const bool tcOnly   = !forceBlocked && (gv == "3");
            const bool additive = !forceBlocked && !tcOnly;   // default
            std::size_t nBanks = 0, tcBanks = 0;
            std::uint64_t bytesBefore = 0, bytesAfter = 0;

            auto findSrc = [&](const core::modelopt::MaterializationSource& src,
                               const runtime::nvfp4::NvFp4DeviceTensor*& pk,
                               const runtime::nvfp4::NvFp4DeviceTensor*& bs,
                               const runtime::nvfp4::NvFp4DeviceTensor*& gs) {
                pk = e._nvfp4Model->find(src.hfWeightName);
                const std::string base{src.hfWeightName};
                const std::string baseNoW = stripDotWeight(base);
                bs = e._nvfp4Model->find(baseNoW + ".weight_scale");
                gs = e._nvfp4Model->find(baseNoW + ".weight_scale_2");
                return pk != nullptr && bs != nullptr && gs != nullptr;
            };

            // 5.27 I-2 streaming repack: free an expert step's NVFP4 SOURCE
            // tensors (packed + block-scale + global-scale) once its bank is
            // built, so the 63 GiB expert source and the growing 63 GiB banks
            // never co-reside (the OOM that stopped the load at blk.5 with the
            // source fully resident). Only meaningful when the source will not
            // be read again — true for routed experts after their repack.
            auto releaseStepSources =
                [&](const core::modelopt::MaterializationStep& st) {
                    for (const auto& src : st.sources) {
                        const std::string b{src.hfWeightName};
                        const std::string bNoW =
                            b.size() > 7 ? b.substr(0, b.size() - 7) : b;
                        e._nvfp4Model->releaseTensor(b);
                        e._nvfp4Model->releaseTensor(bNoW + ".weight_scale");
                        e._nvfp4Model->releaseTensor(bNoW + ".weight_scale_2");
                    }
                };

            for (const auto& step : steps) {
                if (!isExpert(step.ggufName)) continue;
                auto it = std::find_if(
                    e._materializedBf16.begin(), e._materializedBf16.end(),
                    [&](const runtime::nvfp4::MaterializedTensor& t) {
                        return t.ggufName == step.ggufName;
                    });
                if (it == e._materializedBf16.end() || it->isF32) continue;
                if ((it->elems % 32) != 0) continue;
                const int nExp = static_cast<int>(step.sources.size());
                const std::uint64_t tcN = step.sources.empty() ? 0 : step.sources.front().rows;
                const std::uint64_t tcK = step.sources.empty() ? 0 : step.sources.front().in;

                if (tcOnly && nExp > 0 && tcK % 32 == 0) {
                    // --- FP4-TC-only banks (nibbles = the tensor buffer) -------
                    const std::size_t nibBytes = static_cast<std::size_t>(it->elems) / 2;
                    const std::size_t sfbBytes =
                        core::modelopt::moeSwizzledScaleBankBytes(
                            static_cast<std::uint64_t>(nExp), tcN, tcK / 16);
                    compute::ComputeBuffer nibBank  =
                        nibBytes >= kBigBlockMin
                            ? bigBlockAlloc(cudaCtx, nibBytes)
                            : devOps.allocateWeight(nibBytes);
                    compute::ComputeBuffer sfbBank  = devOps.allocateWeightDeviceOnly(sfbBytes);
                    compute::ComputeBuffer globBank = devOps.allocateWeightDeviceOnly(
                        static_cast<std::size_t>(nExp) * sizeof(float));
                    auto* nibB = static_cast<std::uint8_t*>(nibBank.get());
                    auto* sfbB = static_cast<std::uint8_t*>(sfbBank.get());
                    std::vector<float> globHost(static_cast<std::size_t>(nExp), 0.0f);
                    bool ok = true;
                    for (const auto& src : step.sources) {
                        const runtime::nvfp4::NvFp4DeviceTensor *pk, *bs, *gs;
                        if (src.kind != core::modelopt::SourceKind::Nvfp4
                            || (src.in % 32) != 0 || !findSrc(src, pk, bs, gs)) {
                            ok = false; break;
                        }
                        const int eIdx = static_cast<int>(
                            src.dstElemOffset
                            / (static_cast<std::uint64_t>(src.rows) * src.in));
                        devOps.copyBytes(
                            nibB + static_cast<std::size_t>(eIdx) * src.rows * (src.in / 2),
                            pk->devPtr,
                            static_cast<std::size_t>(src.rows) * (src.in / 2));
                        devOps.swizzleWeightSf(
                            sfbB + static_cast<std::size_t>(eIdx)
                                * core::modelopt::moeSwizzledScaleStride(src.rows, src.in / 16),
                            bs->devPtr, src.rows, src.in);
                        if (eIdx >= 0 && eIdx < nExp) {
                            globHost[static_cast<std::size_t>(eIdx)] = devOps.readF32(gs->devPtr);
                        }
                    }
                    if (!ok) continue;
                    e._ops->uploadHostBytes(globBank.get(), globHost.data(),
                                            globHost.size() * sizeof(float));
                    cudaCtx.stream().synchronize();
                    bytesBefore += static_cast<std::uint64_t>(it->elems) * 2;
                    bytesAfter  += nibBytes + sfbBytes;
                    it->buffer        = std::move(nibBank);  // frees the BF16 bank
                    it->tcSfbBank     = std::move(sfbBank);
                    it->tcGlobalsBank = std::move(globBank);
                    it->isNvfp4Tc     = true;
                    ++tcBanks;
                } else {
                    // --- blocked-NVFP4 bank (decode) [+ additive TC sidecars
                    //     for the prefill grouped GEMM] --------------------------
                    const std::size_t blkBytes =
                        (static_cast<std::size_t>(it->elems) / 32) * 20;
                    compute::ComputeBuffer bank =
                        blkBytes >= kBigBlockMin
                            ? bigBlockAlloc(cudaCtx, blkBytes)
                            : devOps.allocateWeight(blkBytes);
                    if (bank.get() == nullptr) {
                        throw std::runtime_error(
                            "Nvfp4Loader: expert bank alloc failed ("
                            + step.ggufName + ", "
                            + std::to_string(blkBytes >> 20) + " MiB) - device"
                            " memory exhausted during streaming repack");
                    }
                    auto* bankBytes = static_cast<std::uint8_t*>(bank.get());
                    const bool tcAdd = additive && nExp > 0 && tcK % 32 == 0;
                    compute::ComputeBuffer tcNib, tcSfb, tcGlob;
                    std::uint8_t *tcNibB = nullptr, *tcSfbB = nullptr;
                    std::size_t sfbBytes = 0;
                    std::vector<float> tcGlobHost;
                    if (tcAdd) {
                        sfbBytes = core::modelopt::moeSwizzledScaleBankBytes(
                            static_cast<std::uint64_t>(nExp), tcN, tcK / 16);
                        tcNib  = (static_cast<std::size_t>(it->elems) / 2) >= kBigBlockMin
                            ? bigBlockAlloc(cudaCtx, static_cast<std::size_t>(it->elems) / 2)
                            : devOps.allocateWeight(static_cast<std::size_t>(it->elems) / 2);
                        tcSfb  = devOps.allocateWeightDeviceOnly(sfbBytes);
                        tcGlob = devOps.allocateWeightDeviceOnly(static_cast<std::size_t>(nExp) * sizeof(float));
                        tcNibB = static_cast<std::uint8_t*>(tcNib.get());
                        tcSfbB = static_cast<std::uint8_t*>(tcSfb.get());
                        tcGlobHost.assign(static_cast<std::size_t>(nExp), 0.0f);
                    }
                    bool ok = true;
                    for (const auto& src : step.sources) {
                        const runtime::nvfp4::NvFp4DeviceTensor *pk, *bs, *gs;
                        if (src.kind != core::modelopt::SourceKind::Nvfp4
                            || (src.in % 32) != 0 || !findSrc(src, pk, bs, gs)) {
                            ok = false; break;
                        }
                        const float global = devOps.readF32(gs->devPtr);
                        const std::size_t byteOff =
                            (static_cast<std::size_t>(src.dstElemOffset) / 32) * 20;
                        devOps.repackageNvfp4ToBlk(bankBytes + byteOff, pk->devPtr,
                                                   bs->devPtr, global, src.rows, src.in);
                        if (tcAdd) {
                            const int eIdx = static_cast<int>(
                                src.dstElemOffset
                                / (static_cast<std::uint64_t>(src.rows) * src.in));
                            devOps.copyBytes(
                                tcNibB + static_cast<std::size_t>(eIdx) * src.rows * (src.in / 2),
                                pk->devPtr,
                                static_cast<std::size_t>(src.rows) * (src.in / 2));
                            devOps.swizzleWeightSf(
                                tcSfbB + static_cast<std::size_t>(eIdx)
                                    * core::modelopt::moeSwizzledScaleStride(src.rows, src.in / 16),
                                bs->devPtr, src.rows, src.in);
                            if (eIdx >= 0 && eIdx < nExp) {
                                tcGlobHost[static_cast<std::size_t>(eIdx)] = global;
                            }
                        }
                    }
                    if (!ok) continue;
                    if (tcAdd) {
                        e._ops->uploadHostBytes(tcGlob.get(), tcGlobHost.data(),
                                                tcGlobHost.size() * sizeof(float));
                    }
                    cudaCtx.stream().synchronize();
                    bytesBefore += static_cast<std::uint64_t>(it->elems) * 2;
                    bytesAfter  += blkBytes;
                    it->buffer     = std::move(bank);
                    it->isNvfp4Blk = true;
                    ++nBanks;
                    if (tcAdd) {
                        bytesAfter += static_cast<std::uint64_t>(it->elems) / 2 + sfbBytes;
                        it->tcNibbleBank  = std::move(tcNib);
                        it->tcSfbBank     = std::move(tcSfb);
                        it->tcGlobalsBank = std::move(tcGlob);
                        ++tcBanks;
                    }
                }
                // 5.27 I-2: both repack paths converge here (tcOnly skips the
                // else); a `!ok` step took `continue` above, so this only runs
                // for a successfully-repacked expert. Free its NVFP4 source.
                releaseStepSources(step);
            }
            MM_LOG_INFO("engine",
                        "loadModelNvfp4: routed experts -> {} blocked-NVFP4 + {} "
                        "FP4-TC banks (BF16 {} MiB -> {} MiB)",
                        nBanks, tcBanks, bytesBefore >> 20, bytesAfter >> 20);
        } else if (moeMode == "kquant") {
            std::size_t nQuant = 0;
            std::uint64_t bytesBefore = 0, bytesAfter = 0;
            for (auto& t : e._materializedBf16) {
                if (t.isF32 || t.isQ8_0) continue;
                const std::string& n = t.ggufName;
                const bool isGateUp = n.ends_with(".ffn_gate_exps.weight")
                                   || n.ends_with(".ffn_up_exps.weight");
                const bool isDown   = n.ends_with(".ffn_down_exps.weight");
                if (!isGateUp && !isDown) continue;
                if ((t.elems % 256) != 0) continue;
                const std::size_t qBytes = isGateUp
                    ? (static_cast<std::size_t>(t.elems) / 256) * 144
                    : (static_cast<std::size_t>(t.elems) / 256) * 210;
                compute::ComputeBuffer q = devOps.allocateWeight(qBytes);
                if (isGateUp) devOps.quantizeBf16ToQ4K(q.get(), t.buffer.get(), t.elems);
                else          devOps.quantizeBf16ToQ6K(q.get(), t.buffer.get(), t.elems);
                cudaCtx.stream().synchronize();
                bytesBefore += static_cast<std::uint64_t>(t.elems) * 2;
                bytesAfter  += qBytes;
                t.buffer = std::move(q); // frees the BF16 bank (RAII)
                if (isGateUp) t.isQ4K = true;
                else          t.isQ6K = true;
                ++nQuant;
            }
            MM_LOG_INFO("engine",
                        "loadModelNvfp4: re-quantised {} MoE expert banks "
                        "(gate/up->Q4_K, down->Q6_K) BF16 -> Kquant ({} MiB -> {} MiB)",
                        nQuant, bytesBefore >> 20, bytesAfter >> 20);
        }
}


void Nvfp4Loader::repackDenseNvfp4(
        InferenceEngine&                                        e,
        const std::vector<core::modelopt::MaterializationStep>& steps,
        core::cuda::CudaComputeContext&                         cudaCtx,
        compute::cuda::CudaMaterializerOps&                     devOps,
        const std::function<bool(const std::string&)>&          keep,
        const char*                                             label) {
    std::size_t nRepack = 0;
    std::uint64_t bytesBefore = 0, bytesAfter = 0;
    for (const auto& step : steps) {
        if (step.sources.size() != 1) continue;
        const auto& src = step.sources[0];
        if (src.kind != core::modelopt::SourceKind::Nvfp4) continue;
        if ((src.in % 32) != 0) continue;
        if (keep && !keep(step.ggufName)) continue;
        auto it = std::find_if(
            e._materializedBf16.begin(), e._materializedBf16.end(),
            [&](const runtime::nvfp4::MaterializedTensor& t) {
                return t.ggufName == step.ggufName;
            });
        if (it == e._materializedBf16.end() || it->isF32) continue;
        if (it->isNvfp4Blk || it->isNvfp4Tc || it->isFp8
            || it->isQ8_0 || it->isQ4K || it->isQ6K) continue;
        if (it->buffer.get() == nullptr) continue; // deferred placeholder
        const std::string base{src.hfWeightName};
        const std::string baseNoW = stripDotWeight(base);
        const std::string bsName = src.blockScaleName.empty()
            ? (baseNoW + ".weight_scale") : src.blockScaleName;
        const std::string gsName = src.globalScaleName.empty()
            ? (baseNoW + ".weight_scale_2") : src.globalScaleName;
        const auto* pk = e._nvfp4Model->find(src.hfWeightName);
        const auto* bs = e._nvfp4Model->find(bsName);
        const auto* gs = e._nvfp4Model->find(gsName);
        if (pk == nullptr || bs == nullptr || gs == nullptr) continue;
        float global = devOps.readF32(gs->devPtr);
        if (src.globalIsReciprocal) global = 1.0F / global;
        const std::size_t blkBytes =
            (static_cast<std::size_t>(it->elems) / 32) * 20;
        compute::ComputeBuffer nb = repackNvfp4Blk(
            devOps, cudaCtx, blkBytes, pk, bs, global,
            src.rows, src.in);
        bytesBefore += static_cast<std::uint64_t>(it->elems) * 2;
        bytesAfter  += blkBytes;
        it->buffer     = std::move(nb);   // frees the BF16 buffer (RAII)
        it->isNvfp4Blk = true;
        ++nRepack;
    }
    MM_LOG_INFO("engine",
                "loadModelNvfp4: {} — repacked {} dense projections "
                "BF16 -> blocked-NVFP4 ({} MiB -> {} MiB)",
                label, nRepack, bytesBefore >> 20, bytesAfter >> 20);
}

void Nvfp4Loader::applyDenseNvfp4DecodeLever(
        InferenceEngine&                                        e,
        const std::vector<core::modelopt::MaterializationStep>& steps,
        core::cuda::CudaComputeContext&                         cudaCtx,
        compute::cuda::CudaMaterializerOps&                     devOps,
        const core::modelopt::CompressedTensorsConfig&          ctCfg) {
    // 5e-dense. Qwen3_5 DENSE decode bandwidth lever — keep the dense
    // compressed-tensors NVFP4 projections native 4-bit (blocked-NVFP4) instead
    // of the just-materialised BF16. The dense 27B is decode weight-bandwidth
    // bound (~53.7 GiB BF16 / token @ 273 GB/s ≈ 197 ms floor; measured ~346 ms),
    // and the MLP (ffn_gate/up/down, ff=17408) dominates. Every NVFP4-sourced
    // dense projection is read every token (no routing), so repackaging E2M1 +
    // per-16 E4M3 block-scale + global into the single-pointer blocked format the
    // matmul_nvfp4blk kernels consume (¼ the bytes) is LOSSLESS (the BF16 held
    // the widened NVFP4 values; re-quantising BF16 would double-quant instead).
    // compressed-tensors names the sidecars explicitly on the source
    // (.weight_packed / .weight_scale / .weight_global_scale, reciprocal global)
    // — use those directly, NOT the ModelOpt .weight/.weight_scale_2 convention.
    // Opt-in (default OFF until A/B'd on the HTTP anchor); FP8-sourced
    // projections (late-layer MLP + lm_head) stay BF16 here.
    if (ctCfg.valid() && e._config.expertCount == 0 && e._nvfp4Model) {
        const char* de = std::getenv("MIMIRMIND_QWEN_DENSE_NVFP4_DECODE");
        if (de != nullptr && std::string_view{de} != "0") {
            // Dense 27B: repack ALL single-source NVFP4 projections (opt-in,
            // post-MoE — the dense plan has no routed experts to peak against).
            repackDenseNvfp4(e, steps, cudaCtx, devOps, {}, "qwen3_5 dense (MIMIRMIND_QWEN_DENSE_NVFP4_DECODE)");
        }
    }
}

void Nvfp4Loader::repackSharedExpertsNvfp4(
        InferenceEngine&                                        e,
        const std::vector<core::modelopt::MaterializationStep>& steps,
        core::cuda::CudaComputeContext&                         cudaCtx,
        compute::cuda::CudaMaterializerOps&                     devOps) {
    // 5f. Keep the dense NVFP4 projections native 4-bit (blocked-NVFP4).
    //
    // The MoE shared-expert projections (ffn_*_shexp) are W4A16_NVFP4 in the
    // checkpoint and go through the dense matmulAsync (always active, read every
    // token). Their BF16 materialisation holds exactly the NVFP4 values widened,
    // so keeping them 4-bit is LOSSLESS (no re-quant; re-quantising BF16 back to
    // the very coarse E2M1 would double-quant and degrade). Repackage the
    // original NVFP4 (packed E2M1 + per-16 E4M3 block-scale + global, still
    // resident in _nvfp4Model) into a single-pointer blocked format the
    // matmul_nvfp4blk kernels consume (embedded folded scale, no plumbing).
    //
    // NB: the full-attention self_attn.{q,k,v,o} are NOT quantised in this
    // checkpoint (no quantized_layers entry) — they stay full-precision BF16 by
    // design, so there is no native NVFP4 form to keep for them.
    // MIMIRMIND_NVFP4_SHEXP=0 keeps BF16 (A/B).
    if (e._nvfp4Model) {
        // DEFAULT ON: the shared experts stay native blocked-NVFP4 alongside the
        // routed experts. An earlier "routed-NVFP4 + shared-NVFP4 degenerates"
        // report was a MISDIAGNOSIS (it compared different prompts): a 40-block
        // probe shows shared-NVFP4 matches shared-BF16 to <=0.18% with no NaN,
        // and an A/B with repetition_penalty has the both-NVFP4 output as the
        // MOST coherent of the set. The residual short-prompt greedy repetition
        // collapse is identical with shared BF16, so it is a decode/chat-template
        // artefact, not a quant bug. MIMIRMIND_NVFP4_SHEXP=0 keeps BF16 for A/B.
        const char* faenv = std::getenv("MIMIRMIND_NVFP4_SHEXP");
        const bool faNvblk = (faenv == nullptr) || (std::string_view{faenv} != "0");
        if (faNvblk) {
            auto isFullAttn = [](std::string_view n) {
                return n.ends_with(".ffn_gate_shexp.weight")
                    || n.ends_with(".ffn_up_shexp.weight")
                    || n.ends_with(".ffn_down_shexp.weight");
            };
            // Track B (stage R prefill fix): in addition to the blocked-NVFP4
            // bank (kept for decode), build FP4-tensor-core sidecars (plain
            // E2M1 nibbles + swizzled UE4M3 SFB + F32 global) for each shared
            // expert so the prefill path can run it through the CUTLASS grouped
            // GEMM as a single group (nExp=1). The dense blocked kernel's
            // kGemmMaxM=16 loop re-streams the whole weight ~M/16 times at large
            // M — the measured 48 s@7.6k prefill bottleneck. A shared expert is
            // a single matrix, so its sidecar is the nExp=1, eIdx=0 degenerate
            // case of the routed tcAdd path above. Additive in every TC mode;
            // skipped only when CUTLASS is absent or GROUPED_MOE=0 forces
            // blocked-only. The generic NvFp4WeightsMap bridge exposes these as
            // tcNibblePtr/tcSfbPtr/tcGlobalsPtr once tcSfbBank is set.
            const bool tcAvail = e._ops->moeGroupedGemmNvfp4TcAvailable();
            const char* gEnv = std::getenv("MIMIRMIND_GROUPED_MOE");
            const std::string_view gv =
                gEnv ? std::string_view(gEnv) : std::string_view();
            const bool shexpTcAdd = tcAvail && (gv != "0");
            std::size_t nRepack = 0, tcSidecars = 0;
            std::uint64_t bytesBefore = 0, bytesAfter = 0;
            for (const auto& step : steps) {
                if (!isFullAttn(step.ggufName) || step.sources.size() != 1) continue;
                const auto& src = step.sources[0];
                if (src.kind != core::modelopt::SourceKind::Nvfp4) continue;
                if ((src.in % 32) != 0) continue;
                auto it = std::find_if(
                    e._materializedBf16.begin(), e._materializedBf16.end(),
                    [&](const runtime::nvfp4::MaterializedTensor& t) {
                        return t.ggufName == step.ggufName;
                    });
                if (it == e._materializedBf16.end() || it->isF32) continue;
                // 5.27 I-2 lever (a): qwen4_exp's pre-MoE dense pass already
                // repacked the shared experts to blocked-NVFP4 (no TC sidecars,
                // to fit) — skip them here. No-op for qwen3.6 (its shared experts
                // reach this pass still BF16), so prod is unchanged.
                if (it->isNvfp4Blk || it->isNvfp4Tc) continue;
                const auto* pk = e._nvfp4Model->find(src.hfWeightName);
                const std::string base{src.hfWeightName};
                const std::string baseNoW = stripDotWeight(base);
                const auto* bs = e._nvfp4Model->find(baseNoW + ".weight_scale");
                const auto* gs = e._nvfp4Model->find(baseNoW + ".weight_scale_2");
                if (pk == nullptr || bs == nullptr || gs == nullptr) continue;
                const float global = devOps.readF32(gs->devPtr);
                const std::size_t blkBytes =
                    (static_cast<std::size_t>(it->elems) / 32) * 20;
                compute::ComputeBuffer nb = repackNvfp4Blk(
                    devOps, cudaCtx, blkBytes, pk, bs, global,
                    src.rows, src.in);
                bytesBefore += static_cast<std::uint64_t>(it->elems) * 2;
                bytesAfter  += blkBytes;
                it->buffer     = std::move(nb); // frees the BF16 buffer (RAII)
                it->isNvfp4Blk = true;
                ++nRepack;

                // Additive FP4-TC sidecar (single matrix -> nExp=1, eIdx=0).
                if (shexpTcAdd) {
                    const std::size_t nibBytes =
                        static_cast<std::size_t>(it->elems) / 2;
                    const std::size_t sfbBytes =
                        core::modelopt::moeSwizzledScaleBankBytes(
                            1, src.rows, src.in / 16);
                    compute::ComputeBuffer tcNib  = devOps.allocateWeight(nibBytes);
                    compute::ComputeBuffer tcSfb  = devOps.allocateWeight(sfbBytes);
                    compute::ComputeBuffer tcGlob = devOps.allocateWeight(sizeof(float));
                    devOps.copyBytes(tcNib.get(), pk->devPtr, nibBytes);
                    devOps.swizzleWeightSf(tcSfb.get(), bs->devPtr,
                                           src.rows, src.in);
                    e._ops->uploadHostBytes(tcGlob.get(), &global, sizeof(float));
                    cudaCtx.stream().synchronize();
                    bytesAfter        += nibBytes + sfbBytes;
                    it->tcNibbleBank   = std::move(tcNib);
                    it->tcSfbBank      = std::move(tcSfb);
                    it->tcGlobalsBank  = std::move(tcGlob);
                    ++tcSidecars;
                }
            }
            MM_LOG_INFO("engine",
                        "loadModelNvfp4: kept {} dense NVFP4 (shared-expert) "
                        "projections native blocked-NVFP4 (+{} FP4-TC sidecars) "
                        "({} MiB -> {} MiB)",
                        nRepack, tcSidecars, bytesBefore >> 20, bytesAfter >> 20);
        }
    }
}

void Nvfp4Loader::addLmHeadNvfp4Sibling(
        InferenceEngine&                                        e,
        const std::vector<core::modelopt::MaterializationStep>& steps,
        core::cuda::CudaComputeContext&                         cudaCtx,
        compute::cuda::CudaMaterializerOps&                     devOps) {
    // 5f-lmhead. M==1-gated dual-copy for the lm_head (output projection).
    //
    // The Qwen3.6-35B MoE ModelOpt checkpoint stores lm_head as W4A16_NVFP4,
    // but step 5 dequantised it to BF16. Reading the 4-bit form on the M=1
    // decode/prefill logits GEMV is ~3% faster single-user (bandwidth-bound,
    // measured HTTP anchor 35.6->36.7 tok/s), BUT at serving batch (M=nSeq>1)
    // the NVFP4 blocked GEMM loses to BF16-TF32-TC (measured -15..-18% decode
    // throughput @conc16/32). So we KEEP the BF16 "output.weight" AND add a
    // native blocked-NVFP4 sibling "output.weight.nv" (lossless repack of the
    // original NVFP4 in _nvfp4Model), and SlabDecodeStepper dispatches the .nv
    // variant only when nSeq <= MIMIRMIND_LMHEAD_NVFP4 (single-user only) and the
    // BF16 copy at higher batch. Costs ~+303 MiB (the NVFP4 copy; the BF16 stays).
    //
    // Default OFF (opt-in). Runtime A/B on current main (2026-08-23, config.prof.json,
    // Qwen3.6-35B primary) showed NO measurable single-user win: 39.41 (BF16) vs 39.33
    // (NVFP4) tok/s = noise. The earlier +3% (35.6->36.7) was vs an OLD tree; on current
    // main MIMIRMIND_CUBLAS=1 routes the BF16 lm_head GEMV through cuBLAS-TF32-TC, which
    // now matches the NVFP4 blocked path, so the sibling earns nothing. Kept as a
    // conditional opt-in for future non-cuBLAS BF16 paths / dense-NVFP4-only models:
    // set MIMIRMIND_LMHEAD_NVFP4>=1 to load the sibling (and dispatch it at nSeq<=that).
    if (e._nvfp4Model) {
        const char* lhEnv = std::getenv("MIMIRMIND_LMHEAD_NVFP4");
        const bool lhOn =
            (lhEnv != nullptr) && (std::string_view{lhEnv} != "0");
        if (lhOn) {
            auto isLmHead = [](std::string_view n) {
                return n == "output.weight" || n.ends_with(".output.weight");
            };
            std::size_t nSib = 0;
            std::uint64_t addBytes = 0;
            std::vector<runtime::nvfp4::MaterializedTensor> siblings;
            for (const auto& step : steps) {
                if (!isLmHead(step.ggufName) || step.sources.size() != 1) continue;
                const auto& src = step.sources[0];
                if (src.kind != core::modelopt::SourceKind::Nvfp4) continue;
                if ((src.in % 32) != 0) continue;
                auto it = std::find_if(
                    e._materializedBf16.begin(), e._materializedBf16.end(),
                    [&](const runtime::nvfp4::MaterializedTensor& t) {
                        return t.ggufName == step.ggufName;
                    });
                if (it == e._materializedBf16.end() || it->isF32) continue;
                const auto* pk = e._nvfp4Model->find(src.hfWeightName);
                const std::string base{src.hfWeightName};
                const std::string baseNoW = stripDotWeight(base);
                const auto* bs = e._nvfp4Model->find(baseNoW + ".weight_scale");
                const auto* gs = e._nvfp4Model->find(baseNoW + ".weight_scale_2");
                if (pk == nullptr || bs == nullptr || gs == nullptr) continue;
                const float global = devOps.readF32(gs->devPtr);
                const std::size_t blkBytes =
                    (static_cast<std::size_t>(it->elems) / 32) * 20;
                compute::ComputeBuffer nb = repackNvfp4Blk(
                    devOps, cudaCtx, blkBytes, pk, bs, global,
                    src.rows, src.in);
                runtime::nvfp4::MaterializedTensor v;
                v.ggufName   = it->ggufName + ".nv";  // "output.weight.nv"
                v.buffer     = std::move(nb);
                v.ggufDims   = it->ggufDims;
                v.elems      = it->elems;
                v.isNvfp4Blk = true;
                siblings.push_back(std::move(v));
                addBytes += blkBytes;
                ++nSib;
            }
            for (auto& v : siblings) {
                e._materializedBf16.push_back(std::move(v));
            }
            MM_LOG_INFO("engine",
                        "loadModelNvfp4: added {} lm_head '.nv' blocked-NVFP4 "
                        "sibling(s) (+{} MiB), BF16 kept; NVFP4 used for nSeq<=maxT "
                        "(MIMIRMIND_LMHEAD_NVFP4 opt-in, default OFF)",
                        nSib, addBytes >> 20);
        }
    }
}

void Nvfp4Loader::addDenseFp8LowMVariants(
        InferenceEngine& e, core::cuda::CudaComputeContext& cudaCtx,
        compute::cuda::CudaMaterializerOps& devOps) {
    // 5g. M-dependent dense FP8 (dual-copy). KEEP the BF16 dense projections
    // AND add a blocked-FP8 E4M3 ".fp8" variant of each, exposed as a separate
    // WeightsMap tensor. The backend then reads FP8 at low batch (decode is
    // memory-bound there: FP8 halves the always-read dense traffic, +~15%
    // single-request, bit-coherent since these projections are natively FP8 in
    // the checkpoint) and the BF16 copy at high batch (compute-bound, where the
    // TF32 tensor-core path wins). Opt-in via MIMIRMIND_DENSE_FP8_LOWM=<maxSeq>
    // (the FP8 copy costs ~1.3 GiB — trivial on 128 GB unified). Independent of
    // the static 5e MIMIRMIND_NVFP4_ATTN_FP8 replace-in-place path.
    {
        const char* lowmEnv = std::getenv("MIMIRMIND_DENSE_FP8_LOWM");
        if (lowmEnv != nullptr && std::atoi(lowmEnv) > 0) {
            auto isDense = [](std::string_view n) {
                return n.ends_with(".attn_qkv.weight")
                    || n.ends_with(".attn_gate.weight")
                    || n.ends_with(".ssm_out.weight")
                    || n.ends_with(".attn_q.weight")
                    || n.ends_with(".attn_k.weight")
                    || n.ends_with(".attn_v.weight")
                    || n.ends_with(".attn_output.weight");
            };
            std::vector<runtime::nvfp4::MaterializedTensor> variants;
            std::size_t   nDual = 0;
            std::uint64_t addBytes = 0;
            for (auto& t : e._materializedBf16) {
                if (t.isF32 || t.isQ8_0 || t.isQ4K || t.isQ6K || t.isFp8 ||
                    t.isNvfp4Blk) {
                    continue;
                }
                if (t.ggufDims.size() < 2 || !isDense(t.ggufName)) {
                    continue;
                }
                const std::uint64_t K    = t.ggufDims[0];
                const std::uint64_t rows = t.ggufDims[1];
                if (K == 0 || rows == 0 || (K % 32) != 0 || K * rows != t.elems) {
                    continue;
                }
                const std::size_t fp8Bytes =
                    (static_cast<std::size_t>(t.elems) / 32) * 34;
                compute::ComputeBuffer fp8 = devOps.allocateWeight(fp8Bytes);
                devOps.quantizeBf16ToFp8(fp8.get(), t.buffer.get(), rows, K);
                cudaCtx.stream().synchronize();
                runtime::nvfp4::MaterializedTensor v;
                v.ggufName = t.ggufName + ".fp8";
                v.buffer   = std::move(fp8);
                v.ggufDims = t.ggufDims;
                v.elems    = t.elems;
                v.isFp8    = true;
                variants.push_back(std::move(v));
                addBytes += fp8Bytes;
                ++nDual;
            }
            for (auto& v : variants) {
                e._materializedBf16.push_back(std::move(v));
            }
            MM_LOG_INFO("engine",
                        "loadModelNvfp4: M-dependent dense FP8 — added {} FP8 "
                        "'.fp8' variants (+{} MiB), BF16 kept (FP8 used for "
                        "nSeq<={})",
                        nDual, addBytes >> 20, std::atoi(lowmEnv));
        }
    }
}

void Nvfp4Loader::applyMtpEhProjSwap(InferenceEngine&                e,
                                     core::cuda::CudaComputeContext& cudaCtx) {
    // 5b'. MTP eh_proj concat-half swap. The HF checkpoint stores the fused
    // pre-fc projection as fc(cat(hnorm, enorm)) — hidden-norm half first. The
    // backend's runMtpBlock feeds cat(enorm, hnorm) (embed-norm first, matching
    // the llama.cpp GGUF convert which swaps the halves). So swap the two
    // input-halves of blk.<blockCount>.nextn.eh_proj.weight. Layout is
    // [out(ne1) rows][in(ne0) cols] with in = 2*d_model contiguous per row.
    // eh_proj concat-half swap is OPT-IN: MTP accept-rate testing showed this
    // Qwen3.6-VL checkpoint's mtp.fc is already cat(enorm, hnorm) (no swap:
    // accept 0.30 vs 0.04 with swap). The llama.cpp swap-on-convert note
    // applies to Qwen3-Next, not this VL head. Kept behind MIMIRMIND_MTP_EHSWAP
    // for other checkpoints.
    if (std::getenv("MIMIRMIND_MTP_EHSWAP") != nullptr) {
        for (auto& t : e._materializedBf16) {
            if (!t.ggufName.ends_with(".nextn.eh_proj.weight")) {
                continue;
            }
            if (t.ggufDims.size() < 2 || (t.ggufDims[0] % 2) != 0) {
                MM_LOG_WARN("engine", "MTP eh_proj: unexpected dims for {}",
                            t.ggufName);
                break;
            }
            const std::size_t inCols    = t.ggufDims[0];       // 2 * d_model
            const std::size_t rows      = t.ggufDims[1];       // d_model (out)
            const std::size_t half      = inCols / 2;
            const std::size_t elemBytes = t.isF32 ? 4 : 2;
            const std::size_t rowBytes  = inCols * elemBytes;
            const std::size_t nbytes    = rows * rowBytes;
            auto* base = static_cast<std::uint8_t*>(t.buffer.get());
            std::vector<std::uint8_t> in(nbytes), out(nbytes);
            e._ops->readbackToHost(in.data(), base, nbytes);
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint8_t* ri = in.data() + r * rowBytes;
                std::uint8_t*       ro = out.data() + r * rowBytes;
                std::memcpy(ro,                       ri + half * elemBytes,
                            half * elemBytes);          // enorm half -> front
                std::memcpy(ro + half * elemBytes,    ri,
                            half * elemBytes);          // hnorm half -> back
            }
            e._ops->uploadHostBytes(base, out.data(), nbytes);
            cudaCtx.stream().synchronize();
            MM_LOG_INFO("engine",
                        "loadModelNvfp4: MTP eh_proj concat-half swap applied "
                        "({} rows x {} in)", rows, inCols);
            break;
        }
    }
}

void Nvfp4Loader::requantDenseAttnProjQ8_0(
        InferenceEngine& e, core::cuda::CudaComputeContext& cudaCtx,
        compute::cuda::CudaMaterializerOps& devOps) {
    // 5c. Re-quantise the dense attention projections BF16 -> Q8_0.
    //
    // DEFAULT OFF: empirically this BREAKS coherence on qwen35moe. Q8_0 is a
    // per-32-block *linear* quant, but these projections are FP8(e4m3)/NVFP4
    // origin — *logarithmic*, wide-dynamic-range. In a block with one large +
    // many small weights, Q8_0's absmax scale crushes the small weights to ~0;
    // e4m3/NVFP4 preserve them via log/grouped scales, and the model is
    // calibrated for that. Kept behind MIMIRMIND_NVFP4_Q8_PROJ (off) for A/B.
    // See lesson q8_0-linear-requant-crushes-fp8-weights.
    //   "all"/"1"/"fa"/"gdn" — quantise that group   "0"/unset — keep BF16
    {
        const char* q8env = std::getenv("MIMIRMIND_NVFP4_Q8_PROJ");
        const std::string_view q8mode = (q8env == nullptr) ? "0" : q8env;
        const bool q8proj = (q8mode != "0");
        if (q8proj) {
            const bool wantFa  = (q8mode == "all" || q8mode == "1" || q8mode == "fa");
            const bool wantGdn = (q8mode == "all" || q8mode == "1" || q8mode == "gdn");
            auto isFa = [](std::string_view n) {
                return n.ends_with(".attn_q.weight") || n.ends_with(".attn_k.weight")
                    || n.ends_with(".attn_v.weight") || n.ends_with(".attn_output.weight");
            };
            auto isGdn = [](std::string_view n) {
                return n.ends_with(".attn_qkv.weight") || n.ends_with(".attn_gate.weight")
                    || n.ends_with(".ssm_out.weight");
            };
            auto isProj = [&](std::string_view n) {
                return (wantFa && isFa(n)) || (wantGdn && isGdn(n));
            };
            std::size_t nQuant = 0;
            std::uint64_t bytesBefore = 0, bytesAfter = 0;
            for (auto& t : e._materializedBf16) {
                if (t.isF32 || t.isNvfp4Blk || t.isNvfp4Tc) continue;
                if (t.ggufDims.size() < 2 || !isProj(t.ggufName)) continue;
                const std::uint64_t K    = t.ggufDims[0];  // input dim (contiguous)
                const std::uint64_t rows = t.ggufDims[1];  // output dim
                if (K == 0 || rows == 0 || (K % 32) != 0 || K * rows != t.elems) continue;
                const std::size_t q8Bytes =
                    (static_cast<std::size_t>(t.elems) / 32) * 34;
                compute::ComputeBuffer q8 = devOps.allocateWeight(q8Bytes);
                devOps.quantizeBf16ToQ8_0(q8.get(), t.buffer.get(), rows, K);
                cudaCtx.stream().synchronize(); // finish before the BF16 buffer frees
                bytesBefore += static_cast<std::uint64_t>(t.elems) * 2;
                bytesAfter  += q8Bytes;
                t.buffer = std::move(q8); // frees the BF16 buffer (RAII)
                t.isQ8_0 = true;
                ++nQuant;
            }
            MM_LOG_INFO("engine",
                        "loadModelNvfp4: re-quantised {} attention projections "
                        "BF16 -> Q8_0 (mode='{}', {} MiB -> {} MiB)",
                        nQuant, q8mode, bytesBefore >> 20, bytesAfter >> 20);
        }
    }
}

void Nvfp4Loader::requantDenseAttnProjFp8(
        InferenceEngine& e, core::cuda::CudaComputeContext& cudaCtx,
        compute::cuda::CudaMaterializerOps& devOps) {
    // 5e. Re-quantise the dense attention projections BF16 -> blocked-FP8 (E4M3).
    //
    // These log-distributed FP8/NVFP4-origin projections are exactly what a
    // linear Q8_0 crushes (q8_0-linear-requant lesson). Blocked-FP8 keeps the
    // E4M3 log format per 32-block (34 B / 32 ≈ 1.06 B/elem vs 2 B BF16) so the
    // small weights survive; the matmul_fp8_vec/_gemm kernels consume it (scale
    // embedded per block, so no scale plumbing / matmulAsync signature change).
    // Halves the always-read attention traffic (all layers, every token).
    // MIMIRMIND_NVFP4_ATTN_FP8=0 keeps BF16 (A/B).
    {
        // MIMIRMIND_NVFP4_ATTN_FP8 selects which projections to keep FP8:
        //   unset / "gdn" — only the GatedDeltaNet linear projections
        //                   (attn_qkv/attn_gate/ssm_out), which ARE natively FP8
        //                   in the checkpoint → E4M3 is lossless-ish + coherent
        //   "fa"          — full-attention q/k/v/output only (NVFP4/BF16 origin;
        //                   E4M3 is a downgrade there — degrades)
        //   "all"         — both     "0" — disabled (keep BF16)
        // Default flipped to "0" (keep BF16) 2026-08-03: the FP8 requant halves
        // the attention weight bytes but matmul_fp8_gemm is slower than the
        // BF16 tf32-TC path at decode-M, and it dominates the decode step (it is
        // on all 30 GDN layers × 3 proj). Back-to-back HTTP A/B on GB10
        // (qwen3.6-35B-NVFP4): BF16 84.6 vs FP8 70.5 gen-tok/s @conc32 (+20%),
        // for +900 MiB (trivial on 128 GB). Precision-neutral (these projections
        // are natively FP8 in the checkpoint, so BF16 holds them exactly).
        // `MIMIRMIND_NVFP4_ATTN_FP8=gdn` restores the memory-saving FP8 path.
        const char* fp8env = std::getenv("MIMIRMIND_NVFP4_ATTN_FP8");
        const std::string_view mode = (fp8env == nullptr) ? "0" : fp8env;
        if (mode != "0") {
            const bool wantFa  = (mode == "all" || mode == "fa");
            const bool wantGdn = (mode == "all" || mode == "gdn");
            auto isFa = [](std::string_view n) {
                return n.ends_with(".attn_q.weight") || n.ends_with(".attn_k.weight")
                    || n.ends_with(".attn_v.weight") || n.ends_with(".attn_output.weight");
            };
            auto isGdn = [](std::string_view n) {
                return n.ends_with(".attn_qkv.weight") || n.ends_with(".attn_gate.weight")
                    || n.ends_with(".ssm_out.weight");
            };
            auto isAttnProj = [&](std::string_view n) {
                return (wantFa && isFa(n)) || (wantGdn && isGdn(n));
            };
            std::size_t nQuant = 0;
            std::uint64_t bytesBefore = 0, bytesAfter = 0;
            for (auto& t : e._materializedBf16) {
                if (t.isF32 || t.isQ8_0 || t.isQ4K || t.isQ6K || t.isNvfp4Blk
                    || t.isNvfp4Tc) continue;
                if (t.ggufDims.size() < 2 || !isAttnProj(t.ggufName)) continue;
                const std::uint64_t K    = t.ggufDims[0];  // input dim (contiguous)
                const std::uint64_t rows = t.ggufDims[1];  // output dim
                if (K == 0 || rows == 0 || (K % 32) != 0 || K * rows != t.elems) continue;
                const std::size_t fp8Bytes =
                    (static_cast<std::size_t>(t.elems) / 32) * 34;
                compute::ComputeBuffer fp8 = devOps.allocateWeight(fp8Bytes);
                devOps.quantizeBf16ToFp8(fp8.get(), t.buffer.get(), rows, K);
                cudaCtx.stream().synchronize();
                bytesBefore += static_cast<std::uint64_t>(t.elems) * 2;
                bytesAfter  += fp8Bytes;
                t.buffer = std::move(fp8); // frees the BF16 buffer (RAII)
                t.isFp8  = true;
                ++nQuant;
            }
            MM_LOG_INFO("engine",
                        "loadModelNvfp4: re-quantised {} attention projections "
                        "BF16 -> blocked-FP8 E4M3 (mode='{}', {} MiB -> {} MiB)",
                        nQuant, mode, bytesBefore >> 20, bytesAfter >> 20);
        }
    }
}

void Nvfp4Loader::load(InferenceEngine&                     e,
                       std::string_view                     checkpointDir,
                       std::string_view                     tokenizerGguf,
                       core::safetensors::SafetensorsModel* attachedSm) {
    if (e._computeCtx->kind() != core::backend::BackendKind::Cuda) {
        throw std::runtime_error("Nvfp4Loader::load: NVFP4 needs the CUDA "
                                 "backend, but this engine picked another");
    }
    const std::string dir{checkpointDir};
    auto readText = [](const std::filesystem::path& p) -> std::string {
        std::ifstream f(p);
        if (!f) throw std::runtime_error("Nvfp4Loader::load: cannot read " + p.string());
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };

    const std::string configText =
        readText(std::filesystem::path{dir} / "config.json");

    // --- Arch dispatch --------------------------------------------------
    // compressed-tensors Gemma-4 (dense text tower) takes a dedicated,
    // self-contained path: a different config schema (quant config lives IN
    // config.json, not hf_quant_config.json), a different NVFP4 name-triple
    // (.weight_packed / .weight_scale / .weight_global_scale, reciprocal
    // global), and none of the qwen35moe post-passes (GDN regroup / MTP /
    // MoE banks / shared-expert repack). It reuses the generic upload +
    // dequant + WeightsMap tail. The shared finalize (createArchBackend off
    // _config.architecture == "gemma4") then selects Gemma4DenseBackend.
    if (isGemma4Config(configText)) {
        loadGemma4(e, dir, configText, checkpointDir, tokenizerGguf, attachedSm);
        return;
    }

    // 5.34 Kolibri-1 (Aleph-Alpha `kolibri1`): pure-attention SWA+full GQA MoE,
    // FP8 128x128-block weights. Self-contained load path (I-3): its own planner
    // + a streaming routed-expert requant to blocked-FP8. The forward (I-4/I-5)
    // is still stubbed in Kolibri1Backend, so this loads the weights resident but
    // a generate call will throw until the forward lands.
    if (runtime::nvfp4::isKolibri1Config(configText)) {
        loadKolibri1(e, dir, configText, checkpointDir, tokenizerGguf, attachedSm);
        return;
    }

    // 1. Arch params from config.json (GGUF-metadata parse is GGUF-only).
    e._config = runtime::nvfp4::parseQwen3_5MoeSafetensorsConfig(configText);
    applyGenerationConfigDefaults(e._config, dir);
    detectTemplateThinking(e._config, dir);

    // 2. Tokenizer. NVFP4 checkpoints ship no GGUF tokenizer, so by default
    //    parse the checkpoint's HF tokenizer.json directly (byte-level BPE,
    //    Qwen family). An explicit models[].tokenizerGguf still wins — e.g.
    //    to reuse a llama.cpp GGUF tokenizer for parity testing.
    if (tokenizerGguf.empty()) {
        MM_LOG_INFO("engine",
                    "loadModelNvfp4: '{}' (tokenizer from tokenizer.json)",
                    checkpointDir);
        e._tokenizer.loadFromHfJson(dir);
    } else {
        MM_LOG_INFO("engine",
                    "loadModelNvfp4: '{}' (tokenizer from GGUF '{}')",
                    checkpointDir, tokenizerGguf);
        e._reader.open(tokenizerGguf);
        e._tokenizer.loadFromGguf(e._reader);
    }

    // 3. Upload the NVFP4/FP8 weights (+ BF16 passthroughs) to the device.
    // Big allocations (per-expert source slabs) go through the big-block
    // pool so their frees can be recycled into the expert banks below.
    auto& poolCtx =
        static_cast<core::cuda::CudaComputeContext&>(*e._computeCtx);
    PooledUploader uploader(poolCtx, *e._ops);
    e._nvfp4Model = std::make_unique<runtime::nvfp4::NvFp4Model>(
        attachedSm ? runtime::nvfp4::loadNvfp4Model(*attachedSm, dir, uploader)
                   : runtime::nvfp4::loadNvfp4Model(dir, uploader));

    // 4. Build the materialization plan (tensor shapes + per-module schemes).
    core::safetensors::SafetensorsModel localSm;
    if (attachedSm == nullptr) localSm.open(dir);
    core::safetensors::SafetensorsModel& sm = attachedSm ? *attachedSm : localSm;
    // compressed-tensors dialect (Qwen3-Coder-Next): normalise this view to
    // the ModelOpt names too (idempotent — a no-op if already normalised or
    // not a compressed-tensors checkpoint).
    runtime::nvfp4::normalizeCompressedTensorsCheckpoint(sm);
    // 5.27 I-2: qwen4_exp (Qwen3.8-Flash-Next) reuses this qwen3_5 MoE walk for
    // the backbone, but its MTP head differs (mtp.fc_embedding/fc_hidden +
    // mtp.layers.0..23 + hyper_connection_mixer) from the single-nextn-block the
    // current MTP name builder assumes — so force mtpLayers=0 to skip MTP here.
    // The 24-layer MTP is a later increment (I-5). The PLE table + vision tower
    // are skipped at upload (NvFp4Model), and Hyper-Connections are stubbed
    // (I-3), so this walk loads the qwen4_exp BACKBONE resident (all except PLE).
    const bool isQwen4Exp = (e._config.architecture == "qwen4_exp");
    // The single-nextn-block MTP walk requires the fused expert-stacked BF16
    // layout (mtp.layers.0.mlp.experts.gate_up_proj). Some ModelOpt exports
    // (Qwen3.5-122B-A10B) ship the MTP experts per-expert instead
    // (mtp.layers.0.mlp.experts.{E}.gate_proj/up_proj/down_proj); until that
    // layout is wired up, load those checkpoints without the MTP head —
    // serving is unaffected, speculative decoding just stays unavailable.
    const bool hasStackedMtp =
        sm.find("mtp.layers.0.mlp.experts.gate_up_proj") != nullptr;
    if (!isQwen4Exp && e._config.nextnPredictLayers > 0 && !hasStackedMtp) {
        MM_LOG_WARN("engine",
                    "loadModelNvfp4: MTP head uses a per-expert layout this "
                    "loader does not materialize yet - loading without MTP");
    }
    const core::modelopt::Qwen3_5MoeArch arch{
        static_cast<int>(e._config.blockCount),
        static_cast<int>(e._config.expertCount),
        4 /* full_attention_interval; layer_types agrees for this model */,
        (isQwen4Exp || !hasStackedMtp)
            ? 0 : static_cast<int>(e._config.nextnPredictLayers),
        /*hyperConn=*/isQwen4Exp};

    // Two quant-config formats share the qwen3_5 arch walk: the ModelOpt MoE
    // checkpoint (hf_quant_config.json sidecar, per-tensor NVFP4/FP8) and the
    // compressed-tensors DENSE checkpoint (Qwen3.8-27B: quant config lives IN
    // config.json, mixed per-channel FP8 / NVFP4 / BF16, dense SwiGLU MLP, no
    // experts / shared expert / MTP). Detect the latter by a valid
    // compressed-tensors `quantization_config` + a dense config (expertCount 0),
    // and swap only the plan — the shared upload, dequant, GatedDeltaNet
    // value-head regroup, and WeightsMap tail below are format-agnostic. The
    // MoE-only post-passes (5c-5g) key on expert / shared-expert / MTP tensor
    // names, so they no-op on the dense plan.
    const core::modelopt::CompressedTensorsConfig ctCfg =
        core::modelopt::CompressedTensorsConfig::parse(configText);
    std::vector<core::modelopt::MaterializationStep> steps;
    if (ctCfg.valid() && e._config.expertCount == 0) {
        MM_LOG_INFO("engine",
                    "loadModelNvfp4: '{}' — qwen3_5 DENSE (compressed-tensors, "
                    "mixed FP8/NVFP4)", checkpointDir);
        steps = core::modelopt::planQwen3_5DenseMaterialization(sm, ctCfg, arch);
    } else {
        // ModelOpt checkpoints ship hf_quant_config.json; normalised
        // compressed-tensors MoE checkpoints (Qwen3-Coder-Next) use the
        // synthetic uniform-NVFP4 equivalent instead.
        const std::filesystem::path hfQuantPath =
            std::filesystem::path{dir} / "hf_quant_config.json";
        const core::modelopt::HfQuantConfig hfCfg =
            core::modelopt::HfQuantConfig::parse(
                std::filesystem::is_regular_file(hfQuantPath)
                    ? readText(hfQuantPath)
                    : runtime::nvfp4::syntheticCtHfQuantConfigJson());
        steps = core::modelopt::planQwen3_5MoeMaterialization(sm, hfCfg, arch);
    }

    // 5. Dequantise every weight to BF16 on device (weight-only W4A16).
    auto& cudaCtx = static_cast<core::cuda::CudaComputeContext&>(*e._computeCtx);
    compute::cuda::CudaMaterializerOps devOps(cudaCtx, *e._ops);
    // 5.27 I-2 streaming repack: for qwen4_exp on the NVFP4 MoE path, DEFER the
    // routed experts — do not dequant them to BF16 here (the MoE bank repack
    // below reads the NVFP4 source directly and never touches the BF16), so the
    // ~225 GiB transient BF16 expert peak that OOMed the 126 GiB checkpoint at
    // layer ~5 never forms. The deferred tensors carry metadata + an empty
    // buffer; the repack fills them (a survivor with an empty buffer is caught
    // by the assert after the MoE block). qwen3.6 keeps the exact BF16 path
    // (predicate empty) — no change to the live prod load.
    std::function<bool(const std::string&)> deferExperts{};
    {
        const char* mq = std::getenv("MIMIRMIND_NVFP4_MOE");
        const bool moeNvfp4 = (mq == nullptr) || std::string_view{mq} == "nvfp4";
        // Qwen3.5-122B-A10B ships the same per-expert NVFP4 main-stack layout
        // as qwen4_exp (experts.{E}.gate_proj/up_proj/down_proj, each with its
        // own scale set) — and the same transient-BF16 OOM (a 244 GiB peak on
        // a 121 GiB part). Defer those experts too — but decide PER LAYER:
        // qwen3.6-35B is a HYBRID (layers 0-39 per-expert U8, 40+ a different
        // layout the repack cannot read); a blanket defer left blk.40+ banks
        // empty and tripped the survivor assert. Only a layer whose expert
        // weights are really packed NVFP4 (U8) may skip BF16 materialization.
        const bool perExpertNvfp4 =
            sm.find("model.language_model.layers.1.mlp.experts.0.gate_proj"
                    ".weight") != nullptr;
        if (isQwen4Exp && moeNvfp4) {
            deferExperts = [](const std::string& n) {
                return n.size() > 5
                    && (n.rfind(".ffn_gate_exps.weight") != std::string::npos
                        || n.rfind(".ffn_up_exps.weight") != std::string::npos
                        || n.rfind(".ffn_down_exps.weight") != std::string::npos);
            };
        } else if (perExpertNvfp4 && moeNvfp4) {
            deferExperts = [&sm](const std::string& n) {
                if (n.rfind("blk.", 0) != 0) return false;
                if (n.rfind(".ffn_gate_exps.weight") == std::string::npos
                    && n.rfind(".ffn_up_exps.weight") == std::string::npos
                    && n.rfind(".ffn_down_exps.weight") == std::string::npos) {
                    return false;
                }
                const auto dot = n.find('.', 4);
                if (dot == std::string::npos) return false;
                const auto* t = sm.find(
                    "model.language_model.layers." + n.substr(4, dot - 4)
                    + ".mlp.experts.0.gate_proj.weight");
                return t != nullptr
                    && t->dtype == core::safetensors::SafetensorsDtype::U8;
            };
        }
    }
    e._materializedBf16 =
        runtime::nvfp4::executeMaterialization(steps, *e._nvfp4Model, devOps,
                                               deferExperts);
    cudaCtx.stream().synchronize(); // all dequant kernels + D2D copies complete

    // 5b. GatedDeltaNet value-head regroup (HF -> GGUF layout).
    //
    // llama.cpp's GGUF conversion stores the linear-attention value stream
    // as (gqa, num_k_heads, head_dim), while the HF checkpoint stores it as
    // (num_k_heads, gqa, head_dim). The NVFP4 materializer emits raw HF
    // layout, but the backend that consumes these BF16 tensors was written
    // for the GGUF convention — so without this regroup the 32 value heads
    // are scrambled, the delta-rule recurrence reads the wrong channels, and
    // the whole model degenerates into incoherent tokens. Full-attention
    // layers are unaffected. Verified against the coherent GGUF Q4_K weights.
    //
    // The regroup is a pure element permutation of the vDim value channels:
    //   dst(j,k,d) <- src(k,j,d)   (k: k-head, j: gqa slot, d: head dim)
    // applied to the value ROWS of attn_qkv / ssm_conv1d, ALL rows of
    // attn_gate, and the value COLUMNS of ssm_out. The SAME regroup at head
    // granularity (dst(j,k) <- src(k,j)) applies to the per-value-head decay /
    // beta tensors — ssm_alpha.weight / ssm_beta.weight (VH output rows) and
    // ssm_a / ssm_dt.bias (VH scalars) — so each head's decay and beta stay
    // paired with the regrouped value head. Missing these was the Qwen3.6
    // long-generation degeneration bug (vLLM-oracle-localised): the recurrence
    // applied every value head's decay/beta to the wrong head, invisible per
    // token but compounding over the sequence.
    regroupGatedDeltaNetValueHeads(e, cudaCtx, devOps);

    applyMtpEhProjSwap(e, cudaCtx);

    // 5.27 I-2 lever (a) — dense-NVFP4 repack of NON-expert projections. Shared
    // by the qwen3_5 DENSE 27B decode lever (post-MoE, opt-in, below) and the
    // qwen4_exp peak-memory fix (pre-MoE, default-on, just after this): repack
    // every single-source, NVFP4-sourced projection matching `keep` from its
    // just-materialised BF16 image into the blocked-NVFP4 format the
    // matmul_nvfp4blk kernels consume (¼ the bytes), freeing the BF16 in place
    // (RAII). Lossless — the BF16 held the widened NVFP4 values. Resolves the
    // scale sidecars the format-agnostic way: explicit names when the plan
    // supplies them (compressed-tensors), else reconstructed from the weight
    // base (ModelOpt: base + ".weight_scale" / ".weight_scale_2"). Skips
    // tensors an earlier pass already re-quantised (idempotent) and deferred
    // placeholders (empty buffer). NOTE: leaves the NVFP4 SOURCE resident (as
    // the dense-27B path always has); freeing it is the separate lever (b).

    // NOTE (5.27 I-2): qwen4_exp's non-expert projections are UNQUANTISED BF16
    // in the checkpoint (not NVFP4), so there is no NVFP4 source to repack here.
    // Their peak-memory fix lives in the materialization plan instead
    // (Qwen3_5MoeMaterializer: keep the 2-D BF16 matmul projections BF16 verbatim
    // rather than widening them to F32) — see isBf16MatmulProjection. The
    // repackDenseNvfp4 helper remains for the dense-27B NVFP4 checkpoint.

    requantDenseAttnProjQ8_0(e, cudaCtx, devOps);

    // 5d. MoE routed-expert banks. The experts dominate the decode-time weight
    // traffic and the qwen35moe decode is memory-bound. MIMIRMIND_NVFP4_MOE:
    //   "nvfp4" (default) — keep the checkpoint's native NVFP4 by repackaging
    //       each expert into the blocked format (32-elem supers, exact E2M1).
    //       LOSSLESS (fused-K NVFP4 kernels), ~0.625 B/elem.
    //   "kquant"          — gate/up -> Q4_K, down -> Q6_K (a lossy but coherent
    //       re-quant, make_qkx2/make_qx_quants). Slightly smaller (~0.56 B).
    //   "0"               — keep BF16.
    buildMoeExpertBanks(e, steps, cudaCtx, devOps);

    requantDenseAttnProjFp8(e, cudaCtx, devOps);

    applyDenseNvfp4DecodeLever(e, steps, cudaCtx, devOps, ctCfg);

    repackSharedExpertsNvfp4(e, steps, cudaCtx, devOps);

    addLmHeadNvfp4Sibling(e, steps, cudaCtx, devOps);

    // 5.27 I-2 streaming-repack safety: every DEFERRED expert (empty BF16
    // buffer) must have been filled by the MoE bank repack above. A survivor
    // with an empty buffer would reach the WeightsMap as garbage — fail loud.
    if (deferExperts) {
        for (const auto& t : e._materializedBf16) {
            if (deferExperts(t.ggufName) && t.buffer.bytes() == 0
                && !t.isNvfp4Blk && !t.isNvfp4Tc && !t.isQ4K && !t.isQ6K) {
                throw std::runtime_error(
                    "Nvfp4Loader: deferred expert '" + t.ggufName +
                    "' was not repacked to an NVFP4 bank (empty buffer) — the "
                    "MoE repack predicate must match the defer predicate");
            }
        }
    }

    addDenseFp8LowMVariants(e, cudaCtx, devOps);

    // 6. Expose the BF16 tensors as a GGUF-convention WeightsMap.
    e._weights.emplace(runtime::nvfp4::buildBf16WeightsMap(e._materializedBf16));

    // 7. Release the packed NVFP4 uploads — only the BF16 result is needed.
    e._nvfp4Model.reset();

    MM_LOG_INFO("engine", "loadModelNvfp4: materialised {} BF16 tensors",
                e._materializedBf16.size());
}

#endif // MIMIRMIND_HAVE_CUDA

} // namespace mimirmind::runtime::engine
