// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "runtime/nvfp4/Kolibri1Config.hpp"

#include "core/log/Log.hpp"

#include <nlohmann/json.hpp>

#include <cctype>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace mimirmind::runtime::nvfp4 {

namespace {
[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("kolibri1 config: " + msg);
}
std::uint32_t requireU(const nlohmann::json& c, const char* key) {
    if (!c.contains(key) || !c[key].is_number_integer()) {
        fail(std::string("missing required integer '") + key + "'");
    }
    return c[key].get<std::uint32_t>();
}

std::vector<std::uint32_t> uintList(const nlohmann::json& c, const char* key) {
    std::vector<std::uint32_t> out;
    if (!c.contains(key)) {
        return out;
    }
    if (!c[key].is_array()) {
        fail(std::string("'") + key + "' is not an array");
    }
    for (const auto& v : c[key]) {
        if (!v.is_number_integer() || v.get<std::int64_t>() < 0) {
            fail(std::string("'") + key + "' holds a non-index entry");
        }
        out.push_back(v.get<std::uint32_t>());
    }
    return out;
}

/// Bienenelfe-1.1 (`kolibri1_1`, roadmap 5.40) keys: dense lead layers,
/// shared-KV map, sparse-attention indexer, NVFP4 KV rounding. Absent on
/// Kolibri-1, where every field stays at its empty default. Every structural
/// rule the reference converter (llama.cpp PR 32891) enforces is checked here,
/// so a checkpoint outside those rules fails at load instead of mis-running.
void parseBienenelfeExtras(const nlohmann::json& c, model::LlmConfig& cfg,
                           bool anySparse) {
    const std::size_t n = cfg.blockCount;

    // Dense lead: must be exactly [0, k).
    const auto dense = uintList(c, "mlp_only_layers");
    for (std::size_t i = 0; i < dense.size(); ++i) {
        if (dense[i] != i) {
            fail("mlp_only_layers must be the leading layers [0, k)");
        }
    }
    if (!dense.empty()) {
        cfg.denseLeadLayers            = static_cast<std::uint32_t>(dense.size());
        cfg.denseLeadFeedForwardLength = requireU(c, "mlp_only_intermediate_size");
    }

    if (!anySparse) {
        for (const char* key : {"index_layers", "kv_source_layers", "index_topk"}) {
            if (c.contains(key)) {
                fail(std::string("'") + key + "' set without indexed_attention layers");
            }
        }
        return;
    }

    // Shared-KV map. Absent = every layer owns its K/V.
    const auto src = uintList(c, "kv_source_layers");
    if (!src.empty()) {
        if (src.size() != n) {
            fail("kv_source_layers must have one entry per layer");
        }
        for (std::size_t l = 0; l < n; ++l) {
            const std::size_t s = src[l];
            if (s == l) {
                continue;
            }
            if (s > l || !cfg.isSparseAttentionLayer(l) || !cfg.isSparseAttentionLayer(s)
                || src[s] != s) {
                fail("kv_source_layers[" + std::to_string(l)
                     + "] must name an earlier sparse layer that owns its K/V");
            }
        }
        cfg.kvSourceLayer = src;
    }

    // Indexers: sparse layers only; the first sparse layer must be one.
    cfg.indexerPattern.assign(n, false);
    for (std::uint32_t l : uintList(c, "index_layers")) {
        if (l >= n || !cfg.isSparseAttentionLayer(l)) {
            fail("index_layers entry " + std::to_string(l) + " is not a sparse layer");
        }
        cfg.indexerPattern[l] = true;
    }
    for (std::size_t l = 0; l < n; ++l) {
        if (cfg.isSparseAttentionLayer(l)) {
            if (!cfg.indexerPattern[l]) {
                fail("the first indexed_attention layer must be in index_layers");
            }
            break;
        }
    }

    cfg.indexTopK        = requireU(c, "index_topk");
    cfg.indexPoolSize    = requireU(c, "index_pool_size");
    cfg.indexBlockSize   = requireU(c, "index_compression");
    cfg.indexLocalTokens = requireU(c, "index_num_local_tokens");
    cfg.indexSinkTokens  = requireU(c, "index_num_sink_tokens");
    cfg.indexRouteHeads  = requireU(c, "index_num_heads");
    if (cfg.indexBlockSize == 0 || cfg.indexPoolSize % cfg.indexBlockSize != 0) {
        fail("index_pool_size must be a multiple of index_compression");
    }
    if (cfg.headCountKv == 0
        || cfg.indexRouteHeads != cfg.headCount / cfg.headCountKv) {
        fail("index_num_heads must equal the query heads of one KV group");
    }
    if (cfg.indexLocalTokens == 0) {
        fail("index_num_local_tokens must include the current token (>= 1)");
    }

    // kv_cache_qat: the reference converter refuses checkpoints without it, so
    // the forward always rounds the sparse-layer K/V to NVFP4.
    if (!c.contains("kv_cache_qat") || !c["kv_cache_qat"].is_boolean()
        || !c["kv_cache_qat"].get<bool>()) {
        fail("indexed_attention requires kv_cache_qat=true");
    }
    cfg.sparseKvNvfp4Round = true;

    std::size_t sparse = 0, owners = 0, indexers = 0;
    for (std::size_t l = 0; l < n; ++l) {
        sparse   += cfg.isSparseAttentionLayer(l) ? 1U : 0U;
        owners   += (cfg.isSparseAttentionLayer(l) && cfg.ownsKv(l)) ? 1U : 0U;
        indexers += cfg.indexerPattern[l] ? 1U : 0U;
    }
    MM_LOG_INFO("model",
                "kolibri1_1 config: {} sparse layers ({} own K/V, {} indexers), "
                "top-{} of pool {} (block {}), sink {} + local {}, {} route heads, "
                "dense lead {} x ff {}, NVFP4-rounded sparse KV",
                sparse, owners, indexers, cfg.indexTopK, cfg.indexPoolSize,
                cfg.indexBlockSize, cfg.indexSinkTokens, cfg.indexLocalTokens,
                cfg.indexRouteHeads, cfg.denseLeadLayers,
                cfg.denseLeadFeedForwardLength);
}
} // namespace

bool isKolibri1Config(const std::string& configText) {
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
    // `kolibri1` = Kolibri-1 / Bienenelfe-1, `kolibri1_1` = Bienenelfe-1.1
    // (sparse attention + shared KV, roadmap 5.40). Both share this parser and
    // Kolibri1Backend; the 1.1 extras are parsed below and fail loudly when a
    // key this engine does not implement shows up.
    if (j.contains("model_type") && j["model_type"].is_string()) {
        const std::string mt = lower(j["model_type"].get<std::string>());
        if (mt == "kolibri1" || mt == "kolibri1_1") {
            return true;
        }
    }
    if (j.contains("architectures") && j["architectures"].is_array()) {
        for (const auto& a : j["architectures"]) {
            if (a.is_string()
                && lower(a.get<std::string>()).find("kolibri") != std::string::npos) {
                return true;
            }
        }
    }
    return false;
}

model::LlmConfig parseKolibri1SafetensorsConfig(std::string_view configJson) {
    nlohmann::json top =
        nlohmann::json::parse(configJson.begin(), configJson.end(), nullptr,
                              /*allow_exceptions=*/false);
    if (top.is_discarded() || !top.is_object()) {
        fail("not a JSON object");
    }
    // Kolibri-1 ships a flat text-only config (no `text_config` nesting), but
    // honour the nested form defensively so a future multimodal wrap still
    // parses the text tower.
    const nlohmann::json& c =
        (top.contains("text_config") && top["text_config"].is_object())
            ? top["text_config"]
            : top;

    auto reqU = [&](const char* key) -> std::uint32_t {
        if (!c.contains(key) || !c[key].is_number_integer()) {
            fail(std::string("missing required integer '") + key + "'");
        }
        return c[key].get<std::uint32_t>();
    };
    auto optU = [&](const char* key, std::uint32_t def) -> std::uint32_t {
        return (c.contains(key) && c[key].is_number_integer())
                   ? c[key].get<std::uint32_t>() : def;
    };
    auto optF = [&](const char* key, float def) -> float {
        return (c.contains(key) && c[key].is_number())
                   ? c[key].get<float>() : def;
    };
    auto optB = [&](const char* key, bool def) -> bool {
        return (c.contains(key) && c[key].is_boolean())
                   ? c[key].get<bool>() : def;
    };
    auto optS = [&](const char* key) -> std::string {
        return (c.contains(key) && c[key].is_string())
                   ? c[key].get<std::string>() : std::string{};
    };

    model::LlmConfig cfg;
    cfg.architecture      = "kolibri1";
    cfg.blockCount        = reqU("num_hidden_layers");
    cfg.contextLength     = optU("max_position_embeddings", 262144);
    cfg.embeddingLength   = reqU("hidden_size");
    cfg.feedForwardLength = 0;  // MoE: experts below (1.1 dense lead in extras)
    cfg.headCount         = reqU("num_attention_heads");
    cfg.headCountKv       = optU("num_key_value_heads", cfg.headCount);
    cfg.rmsNormEps        = optF("rms_norm_eps", 1e-6F);

    // Uniform head_dim across all layers (no Gemma-style SWA/full split): set
    // keyLength/valueLength only and leave keyLengthSwa == 0, so
    // LlmConfig::headDim(block) returns the uniform value even though
    // slidingWindowPattern below is populated.
    const std::uint32_t headDim = optU("head_dim", 0);
    cfg.keyLength   = headDim;
    cfg.valueLength = headDim;

    cfg.slidingWindow = optU("sliding_window", 0);

    // RoPE theta 1e4 drives the SLIDING layers. The full-attention layers are
    // NoPE (no positional encoding) — not expressible here; Kolibri1Backend
    // must skip RoPE on layers where slidingWindowPattern[l] == false (I-4).
    // ropeFreqBase is set to the same value so a backend that (wrongly) rotated
    // a full layer would at least use the right theta, but the correct forward
    // is NoPE on full.
    const float ropeTheta = optF("rope_theta", 10000.0F);
    cfg.ropeFreqBase    = ropeTheta;
    cfg.ropeFreqBaseSwa = ropeTheta;

    // Per-layer sliding mask from `layer_types` ("sliding_attention" -> true,
    // "full_attention" -> false). KV-head count is uniform (4) across layers,
    // so headCountKvPerLayer stays empty (headCountKvFor falls back to
    // headCountKv). Kolibri's pattern is 4 sliding : 1 full (full at layers
    // 4,9,...,blockCount-1).
    // Bienenelfe-1.1 (5.40) replaces "full_attention" by "indexed_attention"
    // (sparse, NoPE); any other string is rejected so a future layer kind
    // cannot silently run as full attention.
    bool anySparse = false;
    if (c.contains("layer_types") && c["layer_types"].is_array()) {
        for (const auto& lt : c["layer_types"]) {
            const std::string kind = lt.is_string() ? lt.get<std::string>() : std::string{};
            if (kind != "sliding_attention" && kind != "full_attention"
                && kind != "indexed_attention") {
                fail("unsupported layer_types entry '" + kind + "'");
            }
            cfg.slidingWindowPattern.push_back(kind == "sliding_attention");
            cfg.sparseAttentionPattern.push_back(kind == "indexed_attention");
            anySparse = anySparse || kind == "indexed_attention";
        }
        if (cfg.slidingWindowPattern.size() != cfg.blockCount) {
            fail("layer_types has " + std::to_string(cfg.slidingWindowPattern.size())
                 + " entries for " + std::to_string(cfg.blockCount) + " layers");
        }
    }
    if (!anySparse) {
        cfg.sparseAttentionPattern.clear();
    }
    parseBienenelfeExtras(c, cfg, anySparse);

    // MoE. Router MATH (sigmoid gate + per-layer expert_bias + no top-K renorm)
    // is NOT captured here — LlmConfig has no router-type field. Kolibri1Backend
    // implements the sigmoid top-6 selection with bias and the always-on shared
    // expert in I-5; these fields only size the expert tensors.
    cfg.expertCount                   = optU("num_experts", 0);
    cfg.expertUsedCount               = optU("num_experts_per_tok", 0);
    cfg.expertFeedForwardLength       = optU("moe_intermediate_size", 0);
    cfg.expertSharedFeedForwardLength = optU("shared_expert_intermediate_size", 0);

    // --- Config hardening: fail/warn on knobs the engine assumes, instead of
    // silently mis-loading (same discipline as the qwen35moe parser).
    const std::string act = optS("hidden_act");
    if (!act.empty() && act != "silu") {
        fail("hidden_act '" + act + "' is not supported (SwiGLU/SiLU is assumed)");
    }
    if (optB("attention_bias", false)) {
        fail("attention_bias=true is not supported (no Q/K/V/O bias is loaded)");
    }
    // TODO(5.34.6 / I-5): sigmoid router + no-renorm + expert_bias. Warn loudly
    // so a checkpoint that flips these away from Kolibri's values is noticed.
    if (c.contains("norm_topk_prob") && c["norm_topk_prob"].is_boolean()
        && c["norm_topk_prob"].get<bool>()) {
        MM_LOG_WARN("model",
                    "kolibri1: config sets norm_topk_prob=true, but the router "
                    "follows Kolibri's no-renormalisation convention (TODO I-5)");
    }
    // TODO(5.34.5 / I-4): full-attention layers are NoPE. Recorded here as a
    // breadcrumb; the backend owns the per-layer RoPE skip.
    MM_LOG_INFO("model",
                "kolibri1 config: {} layers ({} experts/top-{}, moe_ff {}, "
                "shared_ff {}), SWA {} (RoPE only in sliding layers; full=NoPE)",
                cfg.blockCount, cfg.expertCount, cfg.expertUsedCount,
                cfg.expertFeedForwardLength, cfg.expertSharedFeedForwardLength,
                cfg.slidingWindow);

    return cfg;
}

} // namespace mimirmind::runtime::nvfp4
