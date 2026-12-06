// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "runtime/ProbeConfig.hpp"

#include "core/log/Log.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>

namespace mimirmind::runtime {

namespace {

// Parse a `flags` object (shared by the HW profile and the per-model overlay)
// into `picks`. An entry drives its flag only with "apply": true; otherwise it
// stays advisory and the corresponding optional is left untouched.
void parseFlagsBlock(const nlohmann::json& flags, ProbePicks& picks) {
    if (!flags.is_object()) {
        return;
    }
    const auto readFlag = [&flags](const char* key) -> std::optional<bool> {
        const auto it = flags.find(key);
        if (it == flags.end() || !it->is_object()) return std::nullopt;
        if (!it->value("apply", false)) return std::nullopt;
        return it->value("value", 0) != 0;
    };
    const auto readIntFlag = [&flags](const char* key) -> std::optional<int> {
        const auto it = flags.find(key);
        if (it == flags.end() || !it->is_object()) return std::nullopt;
        if (!it->value("apply", false)) return std::nullopt;
        return it->value("value", 0);
    };
    const auto readFloatFlag = [&flags](const char* key) -> std::optional<float> {
        const auto it = flags.find(key);
        if (it == flags.end() || !it->is_object()) return std::nullopt;
        if (!it->value("apply", false)) return std::nullopt;
        return it->value("value", 0.0F);
    };
    // Only overwrite when the flag is present-and-applied, so an overlay that
    // omits a key leaves the base value in place (see mergeOverlay).
    if (auto v = readFlag("MIMIRMIND_ATTN_CUDNN"))        picks.applyPrefillCudnn = v;
    if (auto v = readFlag("MIMIRMIND_F32_TC_PREFILL"))    picks.applyF32TcPrefill = v;
    if (auto v = readFlag("MIMIRMIND_CUBLAS_FP8_PREFILL")) picks.applyCublasFp8Prefill = v;
    if (auto v = readFlag("MIMIRMIND_MMQ"))               picks.applyMmq = v;
    if (auto v = readFlag("MIMIRMIND_MMQ_TC"))            picks.applyMmqTc = v;
    if (auto v = readFlag("MIMIRMIND_ATTN_CUDNN_PAGED"))  picks.applyAttnCudnnPaged = v;
    if (auto v = readFlag("MIMIRMIND_MOE_SILU_FUSE"))     picks.applyMoeSiluFuse = v;
    if (auto v = readFlag("MIMIRMIND_GDN_PROJ_FUSE_BATCH")) picks.applyGdnProjFuseBatch = v;
    if (auto v = readFlag("MIMIRMIND_DEVICE_ALLOC"))      picks.applyDeviceAlloc = v;
    if (auto v = readFlag("MIMIRMIND_KV_POOL_SHARED"))    picks.applyKvPoolShared = v;
    if (auto v = readFlag("MIMIRMIND_GROUPED_MOE_DECODE_TC")) picks.applyGroupedMoeDecodeTc = v;
    if (auto v = readIntFlag("MIMIRMIND_SHEXP_TC_MINM"))   picks.applyShexpTcMinM = v;
    if (auto v = readIntFlag("MIMIRMIND_MOE_DECODE_REG")) picks.applyMoeDecodeReg = v;
    if (auto v = readIntFlag("MIMIRMIND_GROUPED_MOE"))    picks.applyGroupedMoe = v;
    if (auto v = readIntFlag("MIMIRMIND_PREFILL_CHUNK"))  picks.applyPrefillChunk = v;
    if (auto v = readFloatFlag("MIMIRMIND_ANSWER_FLOOR_TEMP_CAP"))
        picks.applyAnswerFloorTempCap = v;
    if (auto v = readFloatFlag("MIMIRMIND_THINKING_TEMP"))  picks.applyThinkingTemp = v;
    if (auto v = readFloatFlag("MIMIRMIND_THINKING_TOP_P")) picks.applyThinkingTopP = v;
    if (auto v = readIntFlag("MIMIRMIND_THINKING_TOP_K"))   picks.applyThinkingTopK = v;
    if (auto v = readFlag("MIMIRMIND_HONESTY_FLOOR"))       picks.applyHonestyFloor = v;
    if (auto v = readFlag("MIMIRMIND_ENABLE_JINJA"))        picks.applyEnableJinja = v;
}

// Kernel release the artefact was probed on: the probe tool records it under
// hardware.host.kernel; hand-curated profiles may carry provenance.kernel.
std::string probedKernelOf(const nlohmann::json& j) {
    const auto hw = j.find("hardware");
    if (hw != j.end() && hw->is_object()) {
        const auto host = hw->find("host");
        if (host != hw->end() && host->is_object()) {
            return host->value("kernel", std::string{});
        }
    }
    const auto prov = j.find("provenance");
    if (prov != j.end() && prov->is_object()) {
        return prov->value("kernel", std::string{});
    }
    return {};
}

// Device name an artefact was authored for (curated: device.device_name;
// probe tool: hardware.backend.device_name).
std::string deviceNameOf(const nlohmann::json& j) {
    const auto dev = j.find("device");
    if (dev != j.end() && dev->is_object()) {
        return dev->value("device_name", std::string{});
    }
    const auto hw = j.find("hardware");
    if (hw != j.end() && hw->is_object()) {
        const auto be = hw->find("backend");
        if (be != hw->end() && be->is_object()) {
            return be->value("device_name", std::string{});
        }
    }
    return {};
}

} // namespace

std::vector<std::string>
findProfilesForDevice(const std::string& dir, const std::string& deviceName) {
    namespace fs = std::filesystem;
    std::vector<std::string> out;
    if (deviceName.empty()) {
        return out;
    }
    std::error_code ec;
    fs::directory_iterator it{fs::path{dir} / "hw", ec};
    if (ec) {
        return out;
    }
    for (const auto& entry : it) {
        const fs::path path = entry.path() / "probe-result.json";
        std::ifstream f{path};
        if (!f) {
            continue;
        }
        const nlohmann::json j = nlohmann::json::parse(f, nullptr, /*allow_exceptions=*/false);
        if (j.is_object() && deviceNameOf(j) == deviceName) {
            out.push_back(entry.path().filename().string());
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::optional<ProbePicks>
loadProbePicks(const std::string& dir, const std::string& key) {
    namespace fs = std::filesystem;
    const fs::path path = fs::path{dir} / "hw" / key / "probe-result.json";

    std::error_code ec;
    if (!fs::exists(path, ec)) {
        return std::nullopt;   // no artefact for this HW — the common case
    }

    std::ifstream f{path};
    if (!f) {
        MM_LOG_WARN("probe", "probe artefact {} exists but is unreadable", path.string());
        return std::nullopt;
    }

    nlohmann::json j;
    try {
        f >> j;
    } catch (const std::exception& e) {
        MM_LOG_WARN("probe", "probe artefact {} failed to parse: {}", path.string(), e.what());
        return std::nullopt;
    }

    ProbePicks picks;
    picks.fingerprint = j.value("fingerprint", std::string{});
    picks.hwClass     = j.value("hw_class", std::string{});
    picks.modelId     = j.value("model_id", std::string{});
    picks.probeStatus = j.value("probe_status", std::string{});
    picks.probedKernel = probedKernelOf(j);

    // Defensive: the key lives in the path AND the file; a mismatch means a
    // stale/corrupt artefact — refuse it rather than apply the wrong
    // hardware's picks. The directory may be keyed by the exact fingerprint or
    // by the stable hw-class key (5.19.1).
    if (picks.fingerprint != key && picks.hwClass != key) {
        MM_LOG_WARN("probe",
                    "probe artefact {} names fingerprint '{}' / hw_class '{}', "
                    "expected '{}' — ignoring",
                    path.string(), picks.fingerprint, picks.hwClass, key);
        return std::nullopt;
    }

    const auto autotuneIt = j.find("autotune");
    if (autotuneIt != j.end() && autotuneIt->is_array() && !autotuneIt->empty()) {
        picks.hasAutotune = true;
        bool anyGemmPicked = false;
        for (const auto& a : *autotuneIt) {
            if (a.value("gemm_available", false) && a.value("gemm_picked", false)) {
                anyGemmPicked = true;
                break;
            }
        }
        picks.gemmNeverForAllMatmul = !anyGemmPicked;
    }

    // Layer-2 flag intents. A flag drives the runtime only if its entry opts in
    // with "apply": true; otherwise it stays advisory (record-only) and the
    // runtime keeps its own value. This is the quality guardrail — lossy /
    // precision-unvalidated flags are authored apply:false until goldsetted.
    const auto flagsIt = j.find("flags");
    if (flagsIt != j.end()) {
        parseFlagsBlock(*flagsIt, picks);
    }

    return picks;
}

std::optional<ProbePicks>
loadModelOverlay(const std::string& dir, const std::string& key,
                 const std::string& modelId) {
    namespace fs = std::filesystem;
    if (modelId.empty()) {
        return std::nullopt;
    }
    // Sanitise the model id to a bare filename — it comes from serve config and
    // must not escape the profile dir (no '/', '\\' or '..').
    if (modelId.find('/') != std::string::npos
        || modelId.find('\\') != std::string::npos
        || modelId.find("..") != std::string::npos) {
        MM_LOG_WARN("probe", "model overlay: refusing unsafe model id '{}'", modelId);
        return std::nullopt;
    }
    // Dir name is "model-overlays", NOT "models" — the latter is .gitignore'd
    // (model weight directories), which would leave the overlay untracked.
    const fs::path path =
        fs::path{dir} / "hw" / key / "model-overlays" / (modelId + ".json");

    std::error_code ec;
    if (!fs::exists(path, ec)) {
        return std::nullopt;   // no per-model overlay — the common case
    }
    std::ifstream f{path};
    if (!f) {
        MM_LOG_WARN("probe", "model overlay {} exists but is unreadable", path.string());
        return std::nullopt;
    }
    nlohmann::json j;
    try {
        f >> j;
    } catch (const std::exception& e) {
        MM_LOG_WARN("probe", "model overlay {} failed to parse: {}", path.string(), e.what());
        return std::nullopt;
    }

    ProbePicks over;
    over.modelId = j.value("model_id", modelId);
    const auto flagsIt = j.find("flags");
    if (flagsIt != j.end()) {
        parseFlagsBlock(*flagsIt, over);
    }
    return over;
}

void mergeOverlay(ProbePicks& base, const ProbePicks& over) {
    if (over.applyPrefillCudnn)     base.applyPrefillCudnn     = over.applyPrefillCudnn;
    if (over.applyF32TcPrefill)     base.applyF32TcPrefill     = over.applyF32TcPrefill;
    if (over.applyCublasFp8Prefill) base.applyCublasFp8Prefill = over.applyCublasFp8Prefill;
    if (over.applyMmq)              base.applyMmq              = over.applyMmq;
    if (over.applyMmqTc)            base.applyMmqTc            = over.applyMmqTc;
    if (over.applyAttnCudnnPaged)   base.applyAttnCudnnPaged   = over.applyAttnCudnnPaged;
    if (over.applyMoeSiluFuse)      base.applyMoeSiluFuse      = over.applyMoeSiluFuse;
    if (over.applyMoeDecodeReg)     base.applyMoeDecodeReg     = over.applyMoeDecodeReg;
    if (over.applyGroupedMoe)       base.applyGroupedMoe       = over.applyGroupedMoe;
    if (over.applyPrefillChunk)     base.applyPrefillChunk     = over.applyPrefillChunk;
    if (over.applyGdnProjFuseBatch) base.applyGdnProjFuseBatch = over.applyGdnProjFuseBatch;
    if (over.applyDeviceAlloc)      base.applyDeviceAlloc      = over.applyDeviceAlloc;
    if (over.applyKvPoolShared)     base.applyKvPoolShared     = over.applyKvPoolShared;
    if (over.applyGroupedMoeDecodeTc) base.applyGroupedMoeDecodeTc = over.applyGroupedMoeDecodeTc;
    if (over.applyShexpTcMinM)      base.applyShexpTcMinM      = over.applyShexpTcMinM;
    if (over.applyAnswerFloorTempCap)
        base.applyAnswerFloorTempCap = over.applyAnswerFloorTempCap;
    if (over.applyThinkingTemp) base.applyThinkingTemp = over.applyThinkingTemp;
    if (over.applyThinkingTopP) base.applyThinkingTopP = over.applyThinkingTopP;
    if (over.applyThinkingTopK) base.applyThinkingTopK = over.applyThinkingTopK;
    if (over.applyHonestyFloor) base.applyHonestyFloor = over.applyHonestyFloor;
    if (over.applyEnableJinja)  base.applyEnableJinja  = over.applyEnableJinja;
}

} // namespace mimirmind::runtime
