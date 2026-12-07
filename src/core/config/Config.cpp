// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "core/config/Config.hpp"

#include <algorithm>
#include <fstream>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace mimirmind::core::config {

using ::mimirmind::runtime::ThermalProfile;

namespace {

[[noreturn]] void fail(std::string_view where, std::string_view msg) {
    std::ostringstream os;
    os << "Config '" << where << "': " << msg;
    throw std::runtime_error(os.str());
}

// Enforce a whitelist of keys at the current JSON object. Any key present
// in `j` but not in `allowed` triggers a fail() — typo protection.
void checkKnownKeys(std::string_view                          path,
                    std::string_view                          section,
                    const nlohmann::json&                     j,
                    std::initializer_list<const char*>        allowed) {
    if (!j.is_object()) {
        return; // callers already validated shape
    }
    const std::unordered_set<std::string> allow(allowed.begin(), allowed.end());
    for (const auto& item : j.items()) {
        if (allow.find(item.key()) == allow.end()) {
            std::ostringstream os;
            os << "unknown field '" << section << "." << item.key() << "' — "
               << "allowed: [";
            bool first = true;
            for (const char* k : allowed) {
                if (!first) os << ", ";
                os << k;
                first = false;
            }
            os << "]";
            fail(path, os.str());
        }
    }
}

// ---- Small typed readers with clear error messages --------------------------

template <typename T>
std::optional<T> readOpt(std::string_view                             path,
                         std::string_view                             section,
                         const nlohmann::json&                        j,
                         const char*                                  key);

template <>
std::optional<bool> readOpt<bool>(std::string_view      path,
                                  std::string_view      section,
                                  const nlohmann::json& j,
                                  const char*           key) {
    if (!j.contains(key) || j[key].is_null()) return std::nullopt;
    if (!j[key].is_boolean()) {
        std::ostringstream os;
        os << section << "." << key << " must be boolean";
        fail(path, os.str());
    }
    return j[key].get<bool>();
}

template <>
std::optional<int> readOpt<int>(std::string_view      path,
                                std::string_view      section,
                                const nlohmann::json& j,
                                const char*           key) {
    if (!j.contains(key) || j[key].is_null()) return std::nullopt;
    if (!j[key].is_number_integer()) {
        std::ostringstream os;
        os << section << "." << key << " must be integer";
        fail(path, os.str());
    }
    return j[key].get<int>();
}

template <>
std::optional<std::size_t> readOpt<std::size_t>(std::string_view      path,
                                                std::string_view      section,
                                                const nlohmann::json& j,
                                                const char*           key) {
    if (!j.contains(key) || j[key].is_null()) return std::nullopt;
    if (!j[key].is_number_unsigned() && !(j[key].is_number_integer() && j[key].get<int>() >= 0)) {
        std::ostringstream os;
        os << section << "." << key << " must be a non-negative integer";
        fail(path, os.str());
    }
    return static_cast<std::size_t>(j[key].get<long long>());
}

template <>
std::optional<float> readOpt<float>(std::string_view      path,
                                    std::string_view      section,
                                    const nlohmann::json& j,
                                    const char*           key) {
    if (!j.contains(key) || j[key].is_null()) return std::nullopt;
    if (!j[key].is_number()) {
        std::ostringstream os;
        os << section << "." << key << " must be a number";
        fail(path, os.str());
    }
    return j[key].get<float>();
}

template <>
std::optional<double> readOpt<double>(std::string_view      path,
                                      std::string_view      section,
                                      const nlohmann::json& j,
                                      const char*           key) {
    // Peer to the float specialisation above. Used by
    // serving.preemptFreeBlockThreshold which mirrors
    // PreemptionPolicy's double signature.
    if (!j.contains(key) || j[key].is_null()) return std::nullopt;
    if (!j[key].is_number()) {
        std::ostringstream os;
        os << section << "." << key << " must be a number";
        fail(path, os.str());
    }
    return j[key].get<double>();
}

template <>
std::optional<std::string> readOpt<std::string>(std::string_view      path,
                                                std::string_view      section,
                                                const nlohmann::json& j,
                                                const char*           key) {
    if (!j.contains(key) || j[key].is_null()) return std::nullopt;
    if (!j[key].is_string()) {
        std::ostringstream os;
        os << section << "." << key << " must be string";
        fail(path, os.str());
    }
    return j[key].get<std::string>();
}

TriState parseTriState(std::string_view      path,
                       std::string_view      section,
                       const nlohmann::json& j,
                       const char*           key,
                       TriState              defaultValue) {
    if (!j.contains(key) || j[key].is_null()) return defaultValue;
    if (!j[key].is_string()) {
        std::ostringstream os;
        os << section << "." << key << " must be one of \"auto\" | \"force\" | \"disable\"";
        fail(path, os.str());
    }
    const auto s = j[key].get<std::string>();
    if (s == "auto")    return TriState::Auto;
    if (s == "force")   return TriState::Force;
    if (s == "disable") return TriState::Disable;
    std::ostringstream os;
    os << section << "." << key << "='" << s << "' — expected \"auto\" | \"force\" | \"disable\"";
    fail(path, os.str());
}

// ---- Section parsers --------------------------------------------------------

RuntimeSettings parseRuntime(std::string_view      path,
                             std::string_view      section,
                             const nlohmann::json& j) {
    checkKnownKeys(path, section, j,
                   {"kvDtype", "maxContextTokens", "usmProbeTotalGib",
                    "preserveThinking", "spvDir"});
    RuntimeSettings r{};
    r.kvDtype           = readOpt<std::string>(path, section, j, "kvDtype");
    r.maxContextTokens  = readOpt<std::size_t>(path, section, j, "maxContextTokens");
    r.usmProbeTotalGib  = readOpt<int>(path, section, j, "usmProbeTotalGib");
    r.preserveThinking  = readOpt<bool>(path, section, j, "preserveThinking");
    r.spvDir            = readOpt<std::string>(path, section, j, "spvDir");
    if (r.kvDtype.has_value()) {
        const auto& v = *r.kvDtype;
        if (!v.empty() && v != "f32" && v != "fp16" && v != "q8_0") {
            std::ostringstream os;
            os << section << ".kvDtype='" << v
               << "' — expected \"\", \"f32\", \"fp16\", or \"q8_0\"";
            fail(path, os.str());
        }
    }
    return r;
}

std::optional<ModelFormat> modelFormatFromString(std::string_view s) noexcept {
    if (s == "auto")  return ModelFormat::Auto;
    if (s == "gguf")  return ModelFormat::Gguf;
    if (s == "nvfp4") return ModelFormat::Nvfp4;
    return std::nullopt;
}

std::string_view modelFormatName(ModelFormat f) noexcept {
    switch (f) {
        case ModelFormat::Gguf:  return "gguf";
        case ModelFormat::Nvfp4: return "nvfp4";
        case ModelFormat::Auto:
        default:                 return "auto";
    }
}

std::optional<ModelTask> modelTaskFromString(std::string_view s) noexcept {
    if (s == "chat")       return ModelTask::Chat;
    if (s == "rerank")     return ModelTask::Rerank;
    if (s == "embed")      return ModelTask::Embed;
    if (s == "transcribe") return ModelTask::Transcribe;
    if (s == "speak")      return ModelTask::Speak;
    if (s == "decide")     return ModelTask::Decide;
    if (s == "systemone")  return ModelTask::SystemOne;
    return std::nullopt;
}

std::string_view modelTaskName(ModelTask t) noexcept {
    switch (t) {
        case ModelTask::Rerank:     return "rerank";
        case ModelTask::Embed:      return "embed";
        case ModelTask::Transcribe: return "transcribe";
        case ModelTask::Speak:      return "speak";
        case ModelTask::Decide:     return "decide";
        case ModelTask::SystemOne:  return "systemone";
        case ModelTask::Chat:
        default:                    return "chat";
    }
}

ModelEntry parseModel(std::string_view      path,
                      const nlohmann::json& j,
                      std::size_t           index) {
    std::ostringstream sec;
    sec << "models[" << index << "]";
    const std::string section = sec.str();
    if (!j.is_object()) {
        fail(path, section + " must be an object");
    }
    checkKnownKeys(path, section, j,
                   {"id", "title", "path", "format", "tokenizerGguf", "codec",
                    "headsDir", "runes", "sharedWeights", "loadOnStart", "runtime", "backend",
                    "task"});

    ModelEntry m{};
    if (!j.contains("id") || !j["id"].is_string() || j["id"].get<std::string>().empty()) {
        fail(path, section + ".id is required (non-empty string)");
    }
    m.id = j["id"].get<std::string>();
    if (const auto v = readOpt<std::string>(path, section, j, "title"); v.has_value()) {
        m.title = *v;
    }
    if (!j.contains("path") || !j["path"].is_string() || j["path"].get<std::string>().empty()) {
        fail(path, section + ".path is required (non-empty string)");
    }
    m.path = j["path"].get<std::string>();
    if (const auto v = readOpt<std::string>(path, section, j, "format"); v.has_value()) {
        const auto fmt = modelFormatFromString(*v);
        if (!fmt.has_value()) {
            fail(path, section + ".format must be one of \"auto\", \"gguf\", \"nvfp4\"");
        }
        m.format = *fmt;
    }
    if (const auto v = readOpt<std::string>(path, section, j, "tokenizerGguf"); v.has_value()) {
        m.tokenizerGguf = *v;
    }
    if (const auto v = readOpt<std::string>(path, section, j, "codec"); v.has_value()) {
        m.codecPath = *v;
    }
    if (const auto v = readOpt<std::string>(path, section, j, "headsDir"); v.has_value()) {
        m.decideHeadsDir = *v;
    }
    if (j.contains("runes")) {
        const auto& rj = j["runes"];
        if (!rj.is_array()) {
            fail(path, section + ".runes must be an array of file paths");
        }
        for (const auto& r : rj) {
            if (!r.is_string() || r.get<std::string>().empty()) {
                fail(path, section + ".runes entries must be non-empty strings");
            }
            m.runes.push_back(r.get<std::string>());
        }
    }
    if (j.contains("sharedWeights")) {
        const auto& sj = j["sharedWeights"];
        const std::string ss = section + ".sharedWeights";
        if (!sj.is_object()) {
            fail(path, ss + " must be an object");
        }
        checkKnownKeys(path, ss, sj, {"socket", "hostRegister"});
        ModelEntry::SharedWeights sw{};
        if (!sj.contains("socket") || !sj["socket"].is_string() ||
            sj["socket"].get<std::string>().empty()) {
            fail(path, ss + ".socket is required (non-empty string)");
        }
        sw.socket = sj["socket"].get<std::string>();
        if (const auto v = readOpt<bool>(path, ss, sj, "hostRegister"); v.has_value()) {
            sw.hostRegister = *v;
        }
        m.sharedWeights = std::move(sw);
    }
    if (const auto v = readOpt<std::string>(path, section, j, "task"); v.has_value()) {
        const auto t = modelTaskFromString(*v);
        if (!t.has_value()) {
            fail(path, section +
                 ".task must be one of \"chat\", \"rerank\", \"embed\", "
                 "\"transcribe\", \"speak\", \"decide\", \"systemone\"");
        }
        m.task = *t;
    }
    if (const auto v = readOpt<bool>(path, section, j, "loadOnStart"); v.has_value()) {
        m.loadOnStart = *v;
    }
    if (j.contains("runtime")) {
        m.runtime = parseRuntime(path, section + ".runtime", j["runtime"]);
    }
    if (const auto v = readOpt<std::string>(path, section, j, "backend"); v.has_value()) {
        // Shape check only — the concrete pool lookup happens in
        // ServeMode after `BackendPool::discoverAll()`. Accept
        // "auto"/"cpu" as-is, and "l0"|"hip" with an optional ":<n>".
        const std::string& tok = *v;
        auto looksValid = [&]() -> bool {
            if (tok.empty() || tok == "auto" || tok == "cpu") return true;
            auto colon = tok.find(':');
            const auto head = tok.substr(0, colon);
            if (head != "l0" && head != "hip") return false;
            if (colon == std::string::npos) return true;
            const auto tail = tok.substr(colon + 1);
            if (tail.empty()) return false;
            for (char c : tail) if (c < '0' || c > '9') return false;
            return true;
        };
        if (!looksValid()) {
            fail(path, section +
                       ".backend='" + tok +
                       "' — expected auto | cpu | l0[:N] | hip[:N]");
        }
        m.backend = tok;
    }
    return m;
}

ServerSettings parseServer(std::string_view      path,
                           const nlohmann::json& j) {
    checkKnownKeys(path, "server", j, {"port", "log", "tls", "auth", "metrics", "admin"});
    ServerSettings s{};
    if (const auto v = readOpt<int>(path, "server", j, "port"); v.has_value()) {
        if (*v <= 0 || *v > 65535) {
            fail(path, "server.port must be in 1..65535");
        }
        s.port = *v;
    }
    if (j.contains("log")) {
        const auto& lj = j["log"];
        if (!lj.is_object()) fail(path, "server.log must be an object");
        checkKnownKeys(path, "server.log", lj, {"file", "level"});
        if (const auto v = readOpt<std::string>(path, "server.log", lj, "file"); v.has_value()) {
            s.log.file = *v;
        }
        if (const auto v = readOpt<std::string>(path, "server.log", lj, "level"); v.has_value()) {
            s.log.level = *v;
        }
    }
    if (j.contains("tls")) {
        const auto& tj = j["tls"];
        if (!tj.is_object()) fail(path, "server.tls must be an object");
        checkKnownKeys(path, "server.tls", tj, {"enabled", "certFile", "keyFile"});
        s.tls.enabled = readOpt<bool>(path, "server.tls", tj, "enabled");
        if (const auto v = readOpt<std::string>(path, "server.tls", tj, "certFile"); v.has_value()) {
            s.tls.certFile = *v;
        }
        if (const auto v = readOpt<std::string>(path, "server.tls", tj, "keyFile"); v.has_value()) {
            s.tls.keyFile = *v;
        }
    }
    if (j.contains("auth")) {
        const auto& aj = j["auth"];
        if (!aj.is_object()) fail(path, "server.auth must be an object");
        checkKnownKeys(path, "server.auth", aj,
                       {"enabled", "autoGenerateKey", "keys", "keyFile", "storeFile"});
        s.auth.enabled = readOpt<bool>(path, "server.auth", aj, "enabled");
        if (const auto v = readOpt<bool>(path, "server.auth", aj, "autoGenerateKey"); v.has_value()) {
            s.auth.autoGenerateKey = *v;
        }
        if (aj.contains("keys") && !aj["keys"].is_null()) {
            if (!aj["keys"].is_array()) {
                fail(path, "server.auth.keys must be an array of strings");
            }
            for (const auto& item : aj["keys"]) {
                if (!item.is_string()) {
                    fail(path, "server.auth.keys[] entries must be strings");
                }
                s.auth.keys.push_back(item.get<std::string>());
            }
        }
        if (const auto v = readOpt<std::string>(path, "server.auth", aj, "keyFile"); v.has_value()) {
            s.auth.keyFile = *v;
        }
        if (const auto v = readOpt<std::string>(path, "server.auth", aj, "storeFile"); v.has_value()) {
            s.auth.storeFile = *v;
        }
    }
    if (j.contains("metrics")) {
        const auto& mj = j["metrics"];
        checkKnownKeys(path, "server.metrics", mj, {"enabled", "path"});
        if (const auto v = readOpt<bool>(path, "server.metrics", mj, "enabled"); v.has_value()) {
            s.metrics.enabled = *v;
        }
        if (const auto v = readOpt<std::string>(path, "server.metrics", mj, "path"); v.has_value()) {
            s.metrics.path = *v;
        }
    }
    if (j.contains("admin")) {
        const auto& aj = j["admin"];
        checkKnownKeys(path, "server.admin", aj, {"ui", "uiDir", "hugin", "logLines"});
        if (const auto v = readOpt<int>(path, "server.admin", aj, "logLines"); v.has_value()) {
            if (*v < 0 || *v > 200000) {
                throw std::runtime_error(std::string{path} + ": server.admin.logLines must be 0..200000");
            }
            s.admin.logLines = static_cast<std::size_t>(*v);
        }
        if (const auto v = readOpt<bool>(path, "server.admin", aj, "ui"); v.has_value()) {
            s.admin.ui = *v;
        }
        if (const auto v = readOpt<std::string>(path, "server.admin", aj, "uiDir"); v.has_value()) {
            s.admin.uiDir = *v;
        }
        if (aj.contains("hugin")) {
            const auto& hj = aj["hugin"];
            checkKnownKeys(path, "server.admin.hugin", hj, {"socket", "timeoutSeconds"});
            if (const auto v = readOpt<std::string>(path, "server.admin.hugin", hj, "socket"); v.has_value()) {
                s.admin.hugin.socket = *v;
            }
            if (const auto v = readOpt<int>(path, "server.admin.hugin", hj, "timeoutSeconds"); v.has_value()) {
                if (*v < 5 || *v > 3600) {
                    throw std::runtime_error(std::string{path} + ": server.admin.hugin.timeoutSeconds must be 5..3600");
                }
                s.admin.hugin.timeoutSeconds = *v;
            }
        }
    }
    return s;
}

FeatureSettings parseFeatures(std::string_view      path,
                              const nlohmann::json& j) {
    checkKnownKeys(path, "features", j,
                   {"clr", "flashPrefill", "flashPrefillGqaQ8",
                    "flashPrefillGqaQ8Bq",
                    "flashPrefillKTileQ8",
                    "fusedQkv", "moeGroup",
                    "gemm", "gemmV2", "gemmMinM", "dp4a",
                    "q8_0Reorder", "moeFusedDown"});
    FeatureSettings f{};
    if (const auto v = readOpt<bool>(path, "features", j, "clr");               v) f.clr               = *v;
    if (const auto v = readOpt<bool>(path, "features", j, "flashPrefill");      v) f.flashPrefill      = *v;
    if (const auto v = readOpt<bool>(path, "features", j, "flashPrefillGqaQ8"); v) f.flashPrefillGqaQ8 = *v;
    if (const auto v = readOpt<bool>(path, "features", j, "flashPrefillGqaQ8Bq"); v) f.flashPrefillGqaQ8Bq = *v;
    if (const auto v = readOpt<std::size_t>(path, "features", j, "flashPrefillKTileQ8"); v) {
        if (*v != 0 && *v != 64 && *v != 128) {
            fail(path,
                 "features.flashPrefillKTileQ8 must be 0 (autotune), 64, "
                 "or 128 (got " + std::to_string(*v) + ")");
        }
        f.flashPrefillKTileQ8 = *v;
    }
    if (const auto v = readOpt<bool>(path, "features", j, "fusedQkv");          v) f.fusedQkv          = *v;
    if (const auto v = readOpt<bool>(path, "features", j, "moeGroup");     v) f.moeGroup     = *v;
    if (const auto v = readOpt<bool>(path, "features", j, "gemmV2");       v) f.gemmV2       = *v;
    f.gemm     = parseTriState(path, "features", j, "gemm",  TriState::Auto);
    f.dp4a     = parseTriState(path, "features", j, "dp4a",  TriState::Disable);
    f.q8_0Reorder = parseTriState(path, "features", j, "q8_0Reorder",
                                  TriState::Disable);
    f.moeFusedDown = parseTriState(path, "features", j, "moeFusedDown",
                                   TriState::Disable);
    f.gemmMinM = readOpt<std::size_t>(path, "features", j, "gemmMinM");
    return f;
}

SpeculativeSettings parseSpeculative(std::string_view      path,
                                     const nlohmann::json& j) {
    checkKnownKeys(path, "speculative", j,
                   {"enabled", "drafter", "target", "draft", "n",
                    "ngramMinK", "ngramMaxK"});
    SpeculativeSettings s{};
    if (const auto v = readOpt<bool>(path, "speculative", j, "enabled"); v) s.enabled = *v;
    if (const auto v = readOpt<std::string>(path, "speculative", j, "drafter"); v) {
        if (*v == "model") {
            s.drafter = SpeculativeSettings::Drafter::Model;
        } else if (*v == "ngram") {
            s.drafter = SpeculativeSettings::Drafter::NGram;
        } else {
            fail(path, "speculative.drafter must be 'model' or 'ngram'");
        }
    }
    if (const auto v = readOpt<std::string>(path, "speculative", j, "target"); v) s.target = *v;
    if (const auto v = readOpt<std::string>(path, "speculative", j, "draft");  v) s.draft  = *v;
    if (const auto v = readOpt<int>(path, "speculative", j, "n"); v) {
        if (*v < 1 || *v > 32) fail(path, "speculative.n must be in 1..32");
        s.n = *v;
    }
    if (const auto v = readOpt<int>(path, "speculative", j, "ngramMinK"); v) {
        if (*v < 1 || *v > 32) fail(path, "speculative.ngramMinK must be in 1..32");
        s.ngramMinK = *v;
    }
    if (const auto v = readOpt<int>(path, "speculative", j, "ngramMaxK"); v) {
        if (*v < 1 || *v > 32) fail(path, "speculative.ngramMaxK must be in 1..32");
        s.ngramMaxK = *v;
    }
    if (s.ngramMaxK < s.ngramMinK) {
        fail(path, "speculative.ngramMaxK must be >= speculative.ngramMinK");
    }
    return s;
}

ThermalProfile parseThermalInline(std::string_view      path,
                                  const nlohmann::json& j) {
    // Same schema as the standalone thermal-profile files, inlined.
    checkKnownKeys(path, "governor.thermal", j,
                   {"name", "description", "package_temp_soft_c",
                    "package_temp_hard_c", "package_throttle_max_ms",
                    "gpu_target_temp_c"});
    ThermalProfile t{};
    if (const auto v = readOpt<std::string>(path, "governor.thermal", j, "name"); v)
        t.name = *v;
    if (const auto v = readOpt<std::string>(path, "governor.thermal", j, "description"); v)
        t.description = *v;
    t.package_temp_soft_c = readOpt<float>(path, "governor.thermal", j, "package_temp_soft_c");
    t.package_temp_hard_c = readOpt<float>(path, "governor.thermal", j, "package_temp_hard_c");
    if (t.package_temp_soft_c.has_value() != t.package_temp_hard_c.has_value()) {
        fail(path,
             "governor.thermal: package_temp_soft_c and package_temp_hard_c must be "
             "set together (both or neither)");
    }
    if (t.hasPackageLimits() && !(*t.package_temp_soft_c < *t.package_temp_hard_c)) {
        std::ostringstream os;
        os << "governor.thermal: package_temp_soft_c (" << *t.package_temp_soft_c
           << ") must be strictly less than package_temp_hard_c ("
           << *t.package_temp_hard_c << ")";
        fail(path, os.str());
    }
    if (const auto v = readOpt<int>(path, "governor.thermal", j, "package_throttle_max_ms"); v) {
        if (*v < 0) fail(path, "governor.thermal.package_throttle_max_ms must be >= 0");
        t.package_throttle_max_ms = *v;
    }
    t.gpu_target_temp_c = readOpt<float>(path, "governor.thermal", j, "gpu_target_temp_c");
    if (t.gpu_target_temp_c.has_value() && t.hasPackageLimits() &&
        *t.gpu_target_temp_c >= *t.package_temp_soft_c) {
        std::ostringstream os;
        os << "governor.thermal.gpu_target_temp_c (" << *t.gpu_target_temp_c
           << ") must be strictly less than package_temp_soft_c ("
           << *t.package_temp_soft_c << ")";
        fail(path, os.str());
    }
    return t;
}

GovernorSettings parseGovernor(std::string_view      path,
                               const nlohmann::json& j) {
    checkKnownKeys(path, "governor", j,
                   {"gpuClockPin", "tickLog", "tickLogFile", "fan", "thermal"});
    GovernorSettings g{};
    g.gpuClockPin = readOpt<std::string>(path, "governor", j, "gpuClockPin");
    if (const auto v = readOpt<bool>(path, "governor", j, "tickLog"); v) g.tickLog = *v;
    if (const auto v = readOpt<std::string>(path, "governor", j, "tickLogFile"); v)
        g.tickLogFile = *v;

    if (j.contains("fan")) {
        const auto& fj = j["fan"];
        if (!fj.is_object()) fail(path, "governor.fan must be an object");
        checkKnownKeys(path, "governor.fan", fj, {"boost", "pwmBoost", "pwmMin"});
        if (const auto v = readOpt<bool>(path, "governor.fan", fj, "boost"); v)
            g.fan.boost = *v;
        g.fan.pwmBoost = readOpt<int>(path, "governor.fan", fj, "pwmBoost");
        g.fan.pwmMin   = readOpt<int>(path, "governor.fan", fj, "pwmMin");
        auto validatePwm = [&](const char* which, const std::optional<int>& v) {
            if (!v.has_value()) return;
            if (*v < 0 || *v > 255) {
                std::ostringstream os;
                os << "governor.fan." << which << " must be in 0..255";
                fail(path, os.str());
            }
        };
        validatePwm("pwmBoost", g.fan.pwmBoost);
        validatePwm("pwmMin",   g.fan.pwmMin);
    }
    if (j.contains("thermal") && !j["thermal"].is_null()) {
        if (!j["thermal"].is_object()) fail(path, "governor.thermal must be an object");
        g.thermal = parseThermalInline(path, j["thermal"]);
    }
    return g;
}

DiagnosticsSettings parseDiagnostics(std::string_view      path,
                                     const nlohmann::json& j) {
    checkKnownKeys(path, "diagnostics", j,
                   {"parityDump", "traceBlock0", "traceDecodeFile",
                    "traceOpTimes", "gpuBench", "regressionAlert"});
    DiagnosticsSettings d{};
    if (const auto v = readOpt<std::string>(path, "diagnostics", j, "parityDump"); v)
        d.parityDump = *v;
    if (const auto v = readOpt<bool>(path, "diagnostics", j, "traceBlock0"); v)
        d.traceBlock0 = *v;
    if (const auto v = readOpt<std::string>(path, "diagnostics", j, "traceDecodeFile"); v)
        d.traceDecodeFile = *v;
    if (const auto v = readOpt<bool>(path, "diagnostics", j, "traceOpTimes"); v)
        d.traceOpTimes = *v;
    if (const auto v = readOpt<bool>(path, "diagnostics", j, "gpuBench"); v)
        d.gpuBench = *v;
    if (const auto v = readOpt<bool>(path, "diagnostics", j, "regressionAlert"); v)
        d.regressionAlert = *v;
    return d;
}

ServingSettings parseServing(std::string_view      path,
                             const nlohmann::json& j) {
    checkKnownKeys(path, "serving", j,
                   {"enableBatching", "minBatchForEnable", "kvDtype",
                    "tokenBudget", "maxActiveRequests",
                    "maxActiveRequestsPerTenant",
                    "preemptFreeBlockThreshold", "blockSize",
                    "modelPoolCapacity"});
    ServingSettings s{};
    s.enableBatching = parseTriState(path, "serving", j, "enableBatching",
                                     TriState::Auto);
    s.kvDtype = readOpt<std::string>(path, "serving", j, "kvDtype");
    if (s.kvDtype.has_value()) {
        const auto& v = *s.kvDtype;
        if (!v.empty() && v != "f32" && v != "fp16" && v != "fp8") {
            fail(path, "serving.kvDtype='" + v +
                       "' invalid — expected f32, fp16 or fp8 (the paged "
                       "serving pool supports these; q8_0 is non-paged only "
                       "via runtime.kvDtype)");
        }
    }
    if (const auto v = readOpt<std::size_t>(path, "serving", j,
                                            "minBatchForEnable"); v) {
        if (*v < 1 || *v > 1024) {
            fail(path, "serving.minBatchForEnable must be in 1..1024 "
                       "(got " + std::to_string(*v) + ")");
        }
        s.minBatchForEnable = *v;
    }
    if (const auto v = readOpt<std::size_t>(path, "serving", j,
                                            "tokenBudget"); v) {
        if (*v < 1 || *v > 8192) {
            fail(path, "serving.tokenBudget must be in 1..8192 "
                       "(got " + std::to_string(*v) + ")");
        }
        s.tokenBudget = *v;
    }
    if (const auto v = readOpt<std::size_t>(path, "serving", j,
                                            "maxActiveRequests"); v) {
        if (*v < 1 || *v > 256) {
            fail(path, "serving.maxActiveRequests must be in 1..256 "
                       "(got " + std::to_string(*v) + ")");
        }
        s.maxActiveRequests = *v;
    }
    if (const auto v = readOpt<std::size_t>(path, "serving", j,
                                            "maxActiveRequestsPerTenant"); v) {
        // 0 = off; otherwise cap one tenant's concurrent share. Upper bound
        // matches maxActiveRequests' 256 ceiling (a per-tenant cap above the
        // global pool is harmless but pointless).
        if (*v > 256) {
            fail(path, "serving.maxActiveRequestsPerTenant must be in 0..256 "
                       "(got " + std::to_string(*v) + ")");
        }
        s.maxActiveRequestsPerTenant = *v;
    }
    if (const auto v = readOpt<double>(path, "serving", j,
                                       "preemptFreeBlockThreshold"); v) {
        // Same [0.0, 1.0] contract as PreemptionPolicy's ctor. NaN
        // caught by the negated in-range check.
        if (!(*v >= 0.0 && *v <= 1.0)) {
            fail(path, "serving.preemptFreeBlockThreshold must be in "
                       "[0.0, 1.0] (got " + std::to_string(*v) + ")");
        }
        s.preemptFreeBlockThreshold = *v;
    }
    if (const auto v = readOpt<std::size_t>(path, "serving", j,
                                            "blockSize"); v) {
        // Must be a power of 2 in {8, 16, 32} per M-Cuda.Batch design.
        if (*v != 8U && *v != 16U && *v != 32U) {
            fail(path, "serving.blockSize must be one of {8, 16, 32} "
                       "(got " + std::to_string(*v) + ")");
        }
        s.blockSize = *v;
    }
    if (const auto v = readOpt<std::size_t>(path, "serving", j,
                                            "modelPoolCapacity"); v) {
        // 0 = eager (default); upper bound is a sanity cap, not a real
        // limit — MVP targets K=1, K>1 is an unverified follow-up per the
        // ADR, but the parser doesn't need to enforce that itself.
        if (*v > 64) {
            fail(path, "serving.modelPoolCapacity must be in 0..64 "
                       "(got " + std::to_string(*v) + ")");
        }
        s.modelPoolCapacity = *v;
    }
    return s;
}

} // namespace

// ---- merge / accessors ------------------------------------------------------

RuntimeSettings mergeRuntime(const RuntimeSettings& base,
                             const RuntimeSettings& override_) {
    RuntimeSettings r = base;
    if (override_.kvDtype.has_value())          r.kvDtype          = override_.kvDtype;
    if (override_.maxContextTokens.has_value()) r.maxContextTokens = override_.maxContextTokens;
    if (override_.usmProbeTotalGib.has_value()) r.usmProbeTotalGib = override_.usmProbeTotalGib;
    if (override_.preserveThinking.has_value()) r.preserveThinking = override_.preserveThinking;
    if (override_.spvDir.has_value())           r.spvDir           = override_.spvDir;
    return r;
}

RuntimeSettings Config::effectiveRuntime(std::string_view modelId) const {
    for (const auto& m : models) {
        if (m.id == modelId) {
            return mergeRuntime(runtime, m.runtime);
        }
    }
    std::ostringstream os;
    os << "effectiveRuntime: no model with id='" << modelId << "'";
    throw std::runtime_error(os.str());
}

const ModelEntry& Config::model(std::string_view id) const {
    for (const auto& m : models) {
        if (m.id == id) return m;
    }
    std::ostringstream os;
    os << "Config::model: no model with id='" << id << "'";
    throw std::runtime_error(os.str());
}

const ModelEntry& Config::defaultModelEntry() const {
    if (models.empty()) {
        throw std::runtime_error("Config::defaultModelEntry: `models` is empty");
    }
    if (!defaultModel.empty()) {
        return model(defaultModel);
    }
    return models.front();
}

// ---- loader -----------------------------------------------------------------

Config loadConfig(std::string_view path) {
    std::ifstream in{std::string{path}};
    if (!in.is_open()) {
        std::ostringstream os;
        os << "cannot open file '" << path << "' — copy config.example.json to "
              "config.json and edit for your host";
        throw std::runtime_error(os.str());
    }

    nlohmann::json j;
    try {
        in >> j;
    } catch (const std::exception& e) {
        std::ostringstream os;
        os << "Config '" << path << "': invalid JSON: " << e.what();
        throw std::runtime_error(os.str());
    }
    if (!j.is_object()) {
        fail(path, "top-level JSON must be an object");
    }

    checkKnownKeys(path, "<root>", j,
                   {"defaultModel", "models", "server", "runtime", "features",
                    "speculative", "governor", "diagnostics", "serving"});

    Config cfg{};

    if (const auto v = readOpt<std::string>(path, "<root>", j, "defaultModel"); v) {
        cfg.defaultModel = *v;
    }

    if (!j.contains("models") || !j["models"].is_array()) {
        fail(path, "'models' is required and must be an array");
    }
    const auto& mj = j["models"];
    if (mj.empty()) {
        fail(path, "'models' must contain at least one entry");
    }
    cfg.models.reserve(mj.size());
    for (std::size_t i = 0; i < mj.size(); ++i) {
        cfg.models.push_back(parseModel(path, mj[i], i));
    }
    // No duplicate ids.
    for (std::size_t i = 0; i < cfg.models.size(); ++i) {
        for (std::size_t k = i + 1; k < cfg.models.size(); ++k) {
            if (cfg.models[i].id == cfg.models[k].id) {
                std::ostringstream os;
                os << "duplicate model id '" << cfg.models[i].id
                   << "' at models[" << i << "] and models[" << k << "]";
                fail(path, os.str());
            }
        }
    }
    // Multi-load is now wired: each loadOnStart:true entry gets its own
    // InferenceEngine and chat/completions dispatches on request.model.
    // Duplicate ids already blocked above.
    const auto loadOnStartCount = std::count_if(
        cfg.models.begin(), cfg.models.end(),
        [](const ModelEntry& m) { return m.loadOnStart; });
    if (loadOnStartCount == 0) {
        fail(path,
             "no model has loadOnStart:true — set at least one entry to "
             "loadOnStart:true so the server has something to serve");
    }
    // Default model must resolve.
    if (!cfg.defaultModel.empty()) {
        const auto exists = std::any_of(
            cfg.models.begin(), cfg.models.end(),
            [&](const ModelEntry& m) { return m.id == cfg.defaultModel; });
        if (!exists) {
            std::ostringstream os;
            os << "defaultModel='" << cfg.defaultModel
               << "' does not match any models[].id";
            fail(path, os.str());
        }
    }

    if (j.contains("server"))       cfg.server       = parseServer(path, j["server"]);
    if (j.contains("runtime"))      cfg.runtime      = parseRuntime(path, "runtime", j["runtime"]);
    if (j.contains("features"))     cfg.features     = parseFeatures(path, j["features"]);
    if (j.contains("speculative"))  cfg.speculative  = parseSpeculative(path, j["speculative"]);
    if (j.contains("governor"))     cfg.governor     = parseGovernor(path, j["governor"]);
    if (j.contains("diagnostics"))  cfg.diagnostics  = parseDiagnostics(path, j["diagnostics"]);
    if (j.contains("serving"))      cfg.serving      = parseServing(path, j["serving"]);

    // Cross-section validation: speculative model ids must resolve.
    // `target` is required for either drafter; `draft` is only required
    // for the model-based drafter — the n-gram drafter has no draft
    // model.
    if (cfg.speculative.enabled) {
        auto exists = [&](const std::string& id) {
            return std::any_of(cfg.models.begin(), cfg.models.end(),
                               [&](const ModelEntry& m) { return m.id == id; });
        };
        if (cfg.speculative.target.empty()) {
            fail(path, "speculative.enabled=true requires speculative.target (model id)");
        }
        if (!exists(cfg.speculative.target)) {
            std::ostringstream os;
            os << "speculative.target='" << cfg.speculative.target
               << "' does not match any models[].id";
            fail(path, os.str());
        }
        if (cfg.speculative.drafter == SpeculativeSettings::Drafter::Model) {
            if (cfg.speculative.draft.empty()) {
                fail(path, "speculative.enabled=true with drafter='model' "
                           "requires speculative.draft (model id)");
            }
            if (!exists(cfg.speculative.draft)) {
                std::ostringstream os;
                os << "speculative.draft='" << cfg.speculative.draft
                   << "' does not match any models[].id";
                fail(path, os.str());
            }
            if (cfg.speculative.target == cfg.speculative.draft) {
                fail(path, "speculative.target and speculative.draft must differ");
            }
        }
    }

    return cfg;
}

void applyCliOverrides(Config& cfg, const CliOverrides& cli) {
    if (cli.modelPath.has_value()) {
        if (cfg.models.empty()) {
            ModelEntry m{};
            m.id   = "primary";
            m.path = *cli.modelPath;
            cfg.models.push_back(std::move(m));
        } else {
            const std::string targetId =
                cfg.defaultModel.empty() ? cfg.models.front().id : cfg.defaultModel;
            bool applied = false;
            for (auto& m : cfg.models) {
                if (m.id == targetId) {
                    m.path  = *cli.modelPath;
                    applied = true;
                    break;
                }
            }
            if (!applied) {
                std::ostringstream os;
                os << "applyCliOverrides: default model id '" << targetId
                   << "' not found in models[]";
                throw std::runtime_error(os.str());
            }
        }
    }
    if (cli.port.has_value()) {
        if (*cli.port <= 0 || *cli.port > 65535) {
            throw std::runtime_error("--port must be in 1..65535");
        }
        cfg.server.port = *cli.port;
    }
    if (cli.logFile.has_value())  cfg.server.log.file  = *cli.logFile;
    if (cli.logLevel.has_value()) cfg.server.log.level = *cli.logLevel;
}

} // namespace mimirmind::core::config