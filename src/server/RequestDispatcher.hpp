// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "server/ApiServer.hpp"
#include "server/ModelProvider.hpp"
#include "server/ModelSettingsJson.hpp"

#include "runtime/spec/SpeculativeDecoder.hpp"

#include <httplib.h>

#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace mimirmind::runtime {
class Drafter;
class InferenceEngine;
}

namespace mimirmind::server {

/// Owns the loaded-engine pool, per-engine dispatch mutexes, and the
/// M9.11.4 spec-dec orchestrator (when applicable), and resolves a
/// chat request's `model` field to a concrete dispatch target.
///
/// The dispatcher is constructed by ApiServer::Impl at startup with
/// the engines the operator loaded. Each engine keeps its own mutex,
/// so requests to different models run in parallel; requests to the
/// same model still serialise on that engine's mutex.
class RequestDispatcher {
public:
    /// Resolved handle used by the chat handler to lock, dispatch,
    /// and optionally route through spec-dec.
    struct Target {
        runtime::InferenceEngine*     engine{nullptr};
        std::mutex*                   mutex{nullptr};
        runtime::SpeculativeDecoder*  spec{nullptr};  // null for extras
        std::string                   id;             // resolved model id
        std::string                   title;
        /// M-Munin.3 (full, pool mode only): this slot's own continuous
        /// batcher, when the pool built one for it (see
        /// AttachedModelProvider). Always null on the eager path — the
        /// eager default engine's batcher lives on ServerConfig::batcher
        /// instead (ChatCompletionHandler combines both sources).
        runtime::serving::ContinuousBatcher* batcher{nullptr};
        /// M-Munin.3: when the target came from a ModelProvider (pool mode),
        /// this pins the worker-side slot so `engine`/`mutex` stay valid for
        /// the whole request (incl. async stream). Empty on the eager path,
        /// where engines are process-lifetime resident. Keep it alive as long
        /// as the target is in use.
        std::shared_ptr<void>         pin{};
    };

    struct ModelEntry {
        std::string id;
        std::string title;
        /// Resolved context budget (`InferenceEngine::maxContextTokens()`) for
        /// the additive `meta.n_ctx` field of GET /v1/models, so clients can
        /// read the hard context limit the same way they do off llama.cpp.
        /// 0 = unknown (pool-mode model not currently materialized).
        std::size_t nCtx{0};
    };

    /// `engines` must be non-empty. `modelId` (if set) picks the
    /// default engine — must match one of the entries. `drafter`
    /// (non-owning) enables spec-dec on the default engine when
    /// `speculativeTargetId` is empty or matches the default id;
    /// otherwise spec-dec stays off with a warning. Pass nullptr to
    /// keep spec-dec off.
    RequestDispatcher(std::vector<LoadedEngine>                  engines,
                       const std::string&                          modelId,
                       runtime::Drafter*                           drafter,
                       const std::string&                          speculativeTargetId,
                       const runtime::SpeculativeDecoder::Config&  speculativeConfig);

    RequestDispatcher(const RequestDispatcher&)            = delete;
    RequestDispatcher& operator=(const RequestDispatcher&) = delete;
    RequestDispatcher(RequestDispatcher&&)                 = delete;
    RequestDispatcher& operator=(RequestDispatcher&&)      = delete;

    [[nodiscard]] runtime::InferenceEngine&    defaultEngine() noexcept { return *_defaultEngine; }
    /// Nullptr-safe accessor: the eager default engine, or nullptr in
    /// M-Munin.3 pool mode (no always-resident default). Callers on paths that
    /// can run under a ModelProvider MUST use this instead of defaultEngine()
    /// so pool mode does not dereference a null default.
    [[nodiscard]] runtime::InferenceEngine*    defaultEnginePtr() noexcept { return _defaultEngine; }
    [[nodiscard]] const std::string&           defaultId()     const noexcept { return _defaultId; }
    [[nodiscard]] const std::string&           defaultTitle()  const noexcept { return _defaultTitle; }
    [[nodiscard]] std::mutex&                  defaultMutex()  noexcept { return _defaultMutex; }
    [[nodiscard]] runtime::SpeculativeDecoder* speculativeDecoder() noexcept { return _speculativeDecoder.get(); }
    [[nodiscard]] runtime::Drafter*            drafter()       noexcept { return _drafter; }

    /// Install a per-request model provider (M-Munin.3 pool mode). When set,
    /// resolveTarget()/listModels() route through the provider instead of the
    /// eager engine table; the provider is non-owning and must outlive the
    /// dispatcher. Passing nullptr (the default) keeps the eager behavior.
    /// Set once at startup by ServeMode in attached mode.
    void setModelProvider(ModelProvider* provider) noexcept { _provider = provider; }

    /// All loaded models in order: default first, then extras.
    [[nodiscard]] std::vector<ModelEntry> listModels() const;

    /// Per-resident-model memory snapshot for GET /v1/system/memory. Always
    /// lists the eager anchor(s) — the always-resident default engine plus
    /// every co-resident extra — so a multi-model host attributes weight/KV
    /// bytes per model instead of lumping the extras into `external`. When a
    /// provider is set (pool mode), the provider's currently-materialized slots
    /// are appended, deduped against the default (mirrors listModels()).
    /// Read-only: takes no generate lock.
    [[nodiscard]] std::vector<ResidentModelMemory> residentModelsMemory() const;

    /// 8.34.12 — model config of an eagerly loaded chat model (default or
    /// co-resident extra) by id; nullopt for unknown ids and pool slots.
    /// The config is fixed after load, so the copy needs no lock.
    [[nodiscard]] std::optional<model::LlmConfig> residentConfig(const std::string& id) const;

    /// 8.34.14 — effective settings snapshot of an eagerly loaded chat model
    /// (see ModelSettingsJson); nullopt for unknown ids and pool slots.
    [[nodiscard]] std::optional<ModelSettingsJson::Inputs> residentSettings(const std::string& id) const;

    /// True when a per-request model provider is installed (M-Munin.3 pool
    /// mode). The default engine can still be eager alongside the pool.
    [[nodiscard]] bool isPoolMode() const noexcept { return _provider != nullptr; }

    /// Pool capacity (K) when a provider is set; 1 otherwise (eager / K=1).
    [[nodiscard]] std::size_t poolCapacity() const;

    /// Resolve the request's `model` to a dispatch target. Empty or
    /// matching-default returns the default engine. Unknown model id
    /// sends 400 to `res` and returns nullopt.
    [[nodiscard]] std::optional<Target> resolveTarget(const std::string& model,
                                                       httplib::Response& res);

private:
    struct ExtraHandle {
        std::string                                  id;
        std::string                                  title;
        runtime::InferenceEngine*                    engine{nullptr};
        std::unique_ptr<std::mutex>                  mutex{std::make_unique<std::mutex>()};
    };

    runtime::InferenceEngine*                    _defaultEngine{nullptr};
    std::string                                  _defaultId;
    std::string                                  _defaultTitle;
    std::mutex                                   _defaultMutex;
    runtime::Drafter*                            _drafter{nullptr};
    std::unique_ptr<runtime::SpeculativeDecoder> _speculativeDecoder;
    std::vector<ExtraHandle>                     _extraHandles;
    ModelProvider*                               _provider{nullptr};  // M-Munin.3, non-owning
};

} // namespace mimirmind::server