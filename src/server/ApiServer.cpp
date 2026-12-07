// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/ApiServer.hpp"

#include "server/AdminAuditLog.hpp"
#include "server/AdminKeyHandler.hpp"
#include "server/InflightKeyRegistry.hpp"
#include "server/KeyUsageMetrics.hpp"
#include "server/AdminSessionHandler.hpp"
#include "server/SessionTracker.hpp"
#include "server/SystemSampleSource.hpp"
#include "server/SystemTimeseries.hpp"
#include "server/AdminLoginSessions.hpp"
#include "server/AdminModelsView.hpp"
#include "server/AdminLogsHandler.hpp"
#include "server/AdminTraceHandler.hpp"
#include "server/HuginClient.hpp"
#include "server/ModelArchitectureJson.hpp"
#include "server/ModelSettingsJson.hpp"
#include "server/IsoTime.hpp"

#include "server/ApiHelpers.hpp"
#include "server/ChatCompletionHandler.hpp"
#include "server/RerankHandler.hpp"
#include "server/DecideHandler.hpp"
#include "server/SystemOneHandler.hpp"
#include "server/EmbeddingsHandler.hpp"
#include "server/TranscriptionsHandler.hpp"
#include "server/SpeechHandler.hpp"
#include "server/RequestDispatcher.hpp"
#include "server/RequestTracker.hpp"
#include "server/SystemStatusBuilder.hpp"
#include "server/TenantMetrics.hpp"

#include "model/ChatTemplate.hpp"
#include "runtime/InferenceEngine.hpp"
#include "runtime/serving/ContinuousBatcher.hpp"
#include "runtime/serving/MetricsRegistry.hpp"
#include "core/gpu/AllocCategory.hpp"
#include "core/log/Log.hpp"
#include "core/security/ScopedTenant.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
#include <openssl/pem.h>
#include <openssl/x509.h>
#endif

#include <atomic>
#include <charconv>
#include <chrono>
#include <optional>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace mimirmind::server {

using nlohmann::json;

namespace {

/// Extract the raw token from an `Authorization: Bearer <token>` header.
/// Returns an empty view when the scheme is absent or malformed.
std::string_view bearerToken(std::string_view header) noexcept {
    constexpr std::string_view kPrefix = "Bearer ";
    if (header.size() <= kPrefix.size()) return {};
    if (header.substr(0, kPrefix.size()) != kPrefix) return {};
    std::string_view tok = header.substr(kPrefix.size());
    // Tolerate leading spaces after the scheme (some clients emit two).
    while (!tok.empty() && tok.front() == ' ') tok.remove_prefix(1);
    return tok;
}

#ifdef CPPHTTPLIB_OPENSSL_SUPPORT

// Owns the OpenSSL cert/key objects for the SSLServer's lifetime. httplib's
// in-memory SSLServer ctor installs these into its SSL_CTX; keeping our own
// references alive here is robust regardless of upstream ref-count
// semantics, and frees them deterministically on server teardown.
struct TlsMaterial {
    X509*     cert{nullptr};
    EVP_PKEY* key{nullptr};

    ~TlsMaterial() {
        if (cert) X509_free(cert);
        if (key)  EVP_PKEY_free(key);
    }
    TlsMaterial() = default;
    TlsMaterial(const TlsMaterial&)            = delete;
    TlsMaterial& operator=(const TlsMaterial&) = delete;
};

// Parse in-memory PEM strings into an X509 + EVP_PKEY. Returns false and
// leaves `out` empty on any parse failure.
bool parsePemMaterial(const std::string& certPem, const std::string& keyPem,
                      TlsMaterial& out) {
    BIO* cbio = BIO_new_mem_buf(certPem.data(),
                                static_cast<int>(certPem.size()));
    BIO* kbio = BIO_new_mem_buf(keyPem.data(),
                                static_cast<int>(keyPem.size()));
    bool ok = false;
    if (cbio && kbio) {
        out.cert = PEM_read_bio_X509(cbio, nullptr, nullptr, nullptr);
        out.key  = PEM_read_bio_PrivateKey(kbio, nullptr, nullptr, nullptr);
        ok = out.cert != nullptr && out.key != nullptr;
    }
    if (cbio) BIO_free(cbio);
    if (kbio) BIO_free(kbio);
    return ok;
}

#endif // CPPHTTPLIB_OPENSSL_SUPPORT

} // namespace

struct ApiServer::Impl {
    RequestDispatcher                     dispatcher;
    runtime::InferenceEngine*             engine;    // dispatcher.defaultEnginePtr() — null in pool mode
    ServerConfig                          cfg;
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
    TlsMaterial                           tls;       // kept alive for `server`
#endif
    std::unique_ptr<httplib::Server>      server;
    std::atomic_bool                      started{false};

    // In-flight request snapshot for /v1/system/status.current_request.
    RequestTracker                        requestTracker;

    // Per-tenant (per-API-key) usage accounting for /v1/admin/tenants +
    // /metrics. Loads persisted totals + starts its flush thread on ctor;
    // declared before chatHandler because the handler binds it by reference.
    // 8.34.4 — per-API-key usage (totals + hourly buckets). Declared before
    // tenantMetrics, which forwards every outcome with a key id to it.
    KeyUsageMetrics                       keyUsage;
    TenantMetrics                         tenantMetrics;

    // 8.34.3 — in-flight chat requests per API key id (admin revoke with
    // abort_in_flight), the admin audit trail and the key management routes.
    // Declared before chatHandler, which binds the registry by reference.
    InflightKeyRegistry                   inflightKeys;
    AdminAuditLog                         auditLog;
    AdminKeyHandler                       adminKeys;
    // 8.34.6 — sessions (keys in active use) + history; before chatHandler.
    SessionTracker                        sessions;
    AdminSessionHandler                   adminSessions;
    // 8.34.7 — rolling system-load history (5 s samples, 24 h ring). After
    // requestTracker + cfg, which its sample source reads.
    SystemTimeseries                      timeseries;
    // 8.34.5 — admin UI cookie sessions (in memory; restart logs out).
    AdminLoginSessions                    loginSessions;
    // 8.34.11 — Net view traces via the Hugin daemon.
    HuginClient                           hugin;
    AdminTraceHandler                     adminTrace;
    // 8.34.13 — live logs (engine capture + Hugin daemon).
    AdminLogsHandler                      adminLogs;
    // 8.34.10 — process start (models load before the server listens).
    std::int64_t                          startedAt{std::chrono::duration_cast<std::chrono::seconds>(
                                              std::chrono::system_clock::now().time_since_epoch()).count()};

    // Populates /v1/system/info (static) and /v1/system/status (dynamic).
    // Owns the RAPL power baseline snapshot captured at construction.
    SystemStatusBuilder                   statusBuilder;

    // POST /v1/chat/completions dispatcher + streaming/blocking handlers.
    ChatCompletionHandler                 chatHandler;

    // POST /v1/rerank — cross-encoder reranker(s). Empty when no model
    // with task=rerank is configured.
    RerankHandler                         rerankHandler;

    // POST /v1/embeddings — bi-encoder embedding model(s). Empty when no
    // model with task=embed is configured.
    EmbeddingsHandler                     embeddingsHandler;

    // POST /v1/decide — "System-One" typed-decision model(s). Empty when no
    // model with task=decide is configured.
    DecideHandler                         decideHandler;

    // POST /v1/audio/transcriptions — Whisper-class ASR model(s). Empty when
    // no model with task=transcribe is configured.
    TranscriptionsHandler                 transcriptionsHandler;

    // POST /v1/audio/speech — Orpheus TTS model(s). Empty when no model with
    // task=speak is configured.
    SpeechHandler                         speechHandler;

    // POST /v1/systemone — native Laya typed-decision model(s). Empty when no
    // model with task=systemone is configured.
    SystemOneHandler                      systemOneHandler;

    Impl(std::vector<LoadedEngine> in, ServerConfig c,
         runtime::Drafter*         drafter,
         std::vector<LoadedReranker> rerankers,
         std::vector<LoadedEmbedder> embedders,
         std::vector<LoadedTranscriber> transcribers,
         std::vector<LoadedSpeaker> speakers,
         std::vector<LoadedDecider> deciders,
         std::vector<LoadedSystemOne> systemOnes)
        : dispatcher{std::move(in), c.modelId, drafter,
                     c.speculativeTargetId, c.speculative},
          engine{dispatcher.defaultEnginePtr()},
          cfg{std::move(c)},
          keyUsage{cfg.keyUsagePath},
          tenantMetrics{cfg.tenantMetricsPath},
          auditLog{cfg.auth.auditPath},
          adminKeys{cfg.auth.store, inflightKeys, auditLog, keyUsage},
          sessions{SessionTracker::Options{.historyPath = cfg.auth.sessionHistoryPath}},
          adminSessions{sessions},
          timeseries{SystemSampleSource{requestTracker, cfg.batcher},
                     SystemTimeseries::Options{}},
          loginSessions{cfg.auth.store, AdminLoginSessions::Options{}},
          hugin{HuginClient::Options{.socketPath     = cfg.huginSocket,
                                     .timeoutSeconds = cfg.huginTimeoutSeconds}},
          adminTrace{!cfg.huginSocket.empty(), cfg.huginSocket,
                     [this](const std::string& tool, const nlohmann::json& args) {
                         return hugin.call(tool, args);
                     }},
          adminLogs{cfg.logRing, !cfg.huginSocket.empty(),
                    [this](const std::string& tool, const nlohmann::json& args) {
                        return hugin.call(tool, args);
                    }},
          statusBuilder{engine, dispatcher, requestTracker, cfg.modelId},
          chatHandler{dispatcher, requestTracker, sessions, tenantMetrics, inflightKeys, cfg},
          rerankHandler{std::move(rerankers), cfg},
          embeddingsHandler{std::move(embedders), cfg},
          decideHandler{std::move(deciders), cfg},
          transcriptionsHandler{std::move(transcribers), cfg},
          speechHandler{std::move(speakers), cfg},
          systemOneHandler{std::move(systemOnes), cfg} {
        // M-Munin.3 (full): when a provider is set, ServeMode keeps the
        // default model eager (so `engine`/thermal/batcher/spec-dec above
        // all have their usual concrete anchor) and only registers
        // NON-default chat models with the pool; the dispatcher checks the
        // eager default+extras first and falls back to the provider for
        // anything else (see RequestDispatcher::resolveTarget).
        dispatcher.setModelProvider(cfg.modelProvider);
        tenantMetrics.attachKeyUsage(&keyUsage);
        // GET /v1/system/memory enumerates the non-pool encoder engines
        // (embedding/rerank) per-model alongside chat. Wired here (not at
        // statusBuilder construction) because the handlers are constructed
        // after statusBuilder in the member list.
        statusBuilder.setAuxModelMemoryProvider([this] { return auxModelMemory(); });
        makeServer();
        installRoutes();
    }

    // Build the concrete listener: an OpenSSL SSLServer when TLS is enabled
    // (from the in-memory PEM material ServeMode provisioned), otherwise the
    // plain HTTP Server. SSLServer derives from Server, so every route /
    // pool / listen call below is identical through the base pointer.
    void makeServer() {
        if (cfg.tls.enabled) {
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
            if (cfg.tls.certPem.empty() || cfg.tls.keyPem.empty()) {
                throw std::runtime_error(
                    "ApiServer: TLS enabled but no certificate material "
                    "provided");
            }
            if (!parsePemMaterial(cfg.tls.certPem, cfg.tls.keyPem, tls)) {
                throw std::runtime_error(
                    "ApiServer: failed to parse TLS certificate/key PEM");
            }
            auto ssl = std::make_unique<httplib::SSLServer>(tls.cert, tls.key);
            if (!ssl->is_valid()) {
                throw std::runtime_error(
                    "ApiServer: SSLServer rejected the certificate/key "
                    "(mismatched pair or unsupported key?)");
            }
            server = std::move(ssl);
            MM_LOG_INFO("server", "TLS: in-process HTTPS enabled ({}cert)",
                        cfg.tls.selfSigned ? "self-signed " : "");
#else
            throw std::runtime_error(
                "ApiServer: TLS requested but binary built without OpenSSL "
                "(CPPHTTPLIB_OPENSSL_SUPPORT)");
#endif
        } else {
            server = std::make_unique<httplib::Server>();
            MM_LOG_WARN("server",
                        "TLS: DISABLED — HTTP is served in cleartext");
        }
    }

    // Bearer-token gate. Installed as httplib's pre-routing handler so it
    // runs before any route match and can short-circuit with a 401. When
    // auth is enabled EVERY path is gated with no exceptions — including
    // `/health` — so an internet scanner cannot read or POST to anything
    // without a valid key. Health checks must therefore send the key too
    // (see the Docker note) or probe TLS reachability instead.
    void installAuthHook() {
        server->set_pre_routing_handler(
            [this](const httplib::Request& req, httplib::Response& res) {
                using HR = httplib::Server::HandlerResponse;
                if (!cfg.auth.enabled) return HR::Unhandled;

                // get_header_value returns by value — keep it alive so the
                // string_view carved out of it does not dangle.
                const std::string authHeader =
                    req.get_header_value("Authorization");
                const std::string_view tok = bearerToken(authHeader);
                std::optional<core::security::ApiKey> hit =
                    cfg.auth.store->match(tok);

                // 8.34.5/8.34.8 — the static admin UI and the login route are
                // public (the files hold no secrets; login does its own
                // check + brute-force guard). Everything else stays gated.
                if (!hit.has_value() && isPublicAdminPath(req)) {
                    return HR::Unhandled;
                }

                // 8.34.5 — admin UI session cookie, accepted only on the
                // admin/system routes. Mutating calls need the CSRF header
                // (a cross-site form cannot set custom headers).
                if (!hit.has_value() && cookieAuthPath(req.path)) {
                    const std::string token = AdminLoginSessions::cookieValue(
                        req.get_header_value("Cookie"), AdminLoginSessions::kCookieName);
                    if (auto r = token.empty() ? std::nullopt : loginSessions.resolve(token)) {
                        const bool safeMethod = req.method == "GET" || req.method == "HEAD";
                        if (!safeMethod && req.get_header_value("X-Mimir-Admin") != "1") {
                            core::security::ScopedTenant::set({}, /*isAdmin=*/false);
                            res.set_header("Cache-Control", "no-store");
                            sendError(res, 403, "permission_error",
                                      "missing X-Mimir-Admin header");
                            return HR::Handled;
                        }
                        hit = std::move(r->key);
                    }
                }
                if (!hit.has_value()) {
                    core::security::ScopedTenant::set({}, /*isAdmin=*/false);
                    res.set_header("WWW-Authenticate",
                                   "Bearer realm=\"mimirmind\"");
                    res.set_header("Cache-Control", "no-store");
                    sendError(res, 401, "unauthorized",
                              "invalid or missing API key");
                    return HR::Handled;
                }
                // Carry the tenant label + admin flag for the rest of this
                // request on this pool thread. Per-tenant serving admission
                // reads the label; the operator-only routes read isAdmin.
                core::security::ScopedTenant::set(hit->tenantId, hit->isAdmin, hit->id);
                keyUsage.touch(hit->id);   // 8.34.4 last_used_at, any route
                sessions.activity(hit->id, hit->name, hit->tenantId);   // 8.34.6
                return HR::Unhandled;
            });
    }

    /// Reachable without credentials when auth is on: the static admin UI
    /// and the login endpoint (8.34.5 / 8.34.8).
    [[nodiscard]] bool isPublicAdminPath(const httplib::Request& req) const {
        if (req.method == "POST" && req.path == "/v1/admin/login") return true;
        if (cfg.adminUiDir.empty()) return false;
        if (req.method != "GET" && req.method != "HEAD") return false;
        return req.path == "/admin" || req.path.starts_with("/admin/");
    }

    /// Routes where the admin session cookie is accepted (never inference).
    [[nodiscard]] static bool cookieAuthPath(std::string_view path) {
        return path.starts_with("/v1/admin/") || path.starts_with("/v1/system/") ||
               path == "/metrics";
    }

    [[nodiscard]] std::string sessionCookie(std::string_view value, std::int64_t maxAge) const {
        std::string c = std::string{AdminLoginSessions::kCookieName} + "=" + std::string{value} +
                        "; Path=/; HttpOnly; SameSite=Strict; Max-Age=" + std::to_string(maxAge);
        if (cfg.tls.enabled) c += "; Secure";
        return c;
    }

    // 8.34.5 — admin UI login / logout / session.
    void installAdminLoginRoutes() {
        server->Post("/v1/admin/login",
                    [this](const httplib::Request& req, httplib::Response& res) {
            res.set_header("Cache-Control", "no-store");
            if (!cfg.auth.enabled) {
                // Auth off (dev): every route is open; nothing to log in to.
                sendJson(res, 200, nlohmann::json{{"key_name", "auth disabled"},
                                                  {"expires_at", nullptr}});
                return;
            }
            const auto body = nlohmann::json::parse(req.body, nullptr, false);
            if (!body.is_object() || !body.contains("key") || !body["key"].is_string()) {
                sendError(res, 400, "invalid_request_error", "body must be {\"key\": \"...\"}");
                return;
            }
            auto r = loginSessions.login(body["key"].get<std::string>(), req.remote_addr);
            if (!r) {
                using E = AdminLoginSessions::LoginError;
                switch (r.error().error) {
                    case E::RateLimited:
                        res.set_header("Retry-After", std::to_string(r.error().retryAfterSeconds));
                        sendError(res, 429, "rate_limit_exceeded",
                                  "too many failed logins, try again later");
                        return;
                    case E::Crypto:
                        sendError(res, 500, "server_error", "could not create a session");
                        return;
                    case E::Invalid:
                    case E::NotAdmin:
                        MM_LOG_WARN("audit", "admin login failed from {}", req.remote_addr);
                        // Same answer for both: do not reveal whether the key exists.
                        sendError(res, 401, "unauthorized", "invalid admin key");
                        return;
                }
            }
            auditLog.record(r->key.id, "admin.login", r->key.id,
                            nlohmann::json{{"remote_addr", req.remote_addr}});
            res.set_header("Set-Cookie",
                           sessionCookie(r->token, r->session.expiresAt - r->session.createdAt));
            sendJson(res, 200, nlohmann::json{
                {"key_id",     r->key.id},
                {"key_name",   r->key.name},
                {"expires_at", IsoTime::format(r->session.expiresAt)},
            });
        });
        server->Post("/v1/admin/logout",
                    [this](const httplib::Request& req, httplib::Response& res) {
            const std::string token = AdminLoginSessions::cookieValue(
                req.get_header_value("Cookie"), AdminLoginSessions::kCookieName);
            loginSessions.logout(token);
            res.set_header("Cache-Control", "no-store");
            res.set_header("Set-Cookie", sessionCookie("", 0));
            sendJson(res, 200, nlohmann::json{{"logged_out", true}});
        });
        server->Get("/v1/admin/session",
                   [this](const httplib::Request& req, httplib::Response& res) {
            res.set_header("Cache-Control", "no-store");
            if (!cfg.auth.enabled) {
                sendJson(res, 200, nlohmann::json{{"key_name", "auth disabled"},
                                                  {"expires_at", nullptr}});
                return;
            }
            const std::string token = AdminLoginSessions::cookieValue(
                req.get_header_value("Cookie"), AdminLoginSessions::kCookieName);
            const auto r = token.empty() ? std::nullopt : loginSessions.resolve(token);
            if (!r) {
                sendError(res, 401, "unauthorized", "no admin session");
                return;
            }
            sendJson(res, 200, nlohmann::json{
                {"key_id",     r->key.id},
                {"key_name",   r->key.name},
                {"expires_at", IsoTime::format(r->session.expiresAt)},
            });
        });
    }

    // 8.34.8 — serve the built admin frontend under /admin/ with strict
    // browser security headers. No-op when no UI directory was found.
    void installAdminUi() {
        if (cfg.adminUiDir.empty()) return;
        if (!server->set_mount_point("/admin", cfg.adminUiDir)) {
            MM_LOG_WARN("server", "admin UI: cannot mount {}", cfg.adminUiDir);
            return;
        }
        server->Get("/admin", [](const httplib::Request&, httplib::Response& res) {
            res.set_redirect("/admin/");
        });
        server->set_post_routing_handler([](const httplib::Request& req, httplib::Response& res) {
            if (req.path != "/admin" && !req.path.starts_with("/admin/")) return;
            res.set_header("Content-Security-Policy",
                           "default-src 'self'; img-src 'self' data:; style-src 'self' "
                           "'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; "
                           "form-action 'self'");
            res.set_header("X-Frame-Options", "DENY");
            res.set_header("X-Content-Type-Options", "nosniff");
            res.set_header("Referrer-Policy", "no-referrer");
            // Hashed asset names are immutable; index.html must revalidate.
            if (req.path.starts_with("/admin/assets/")) {
                res.set_header("Cache-Control", "public, max-age=31536000, immutable");
            } else {
                res.set_header("Cache-Control", "no-cache");
            }
        });
        MM_LOG_INFO("server", "admin UI served from {} at /admin/", cfg.adminUiDir);
    }

    // 8.20 — declare the server-level Prometheus families (counters/histograms
    // are updated per finished request in TenantMetrics) and register the
    // pull-based slot/queue gauges (evaluated at scrape against the live
    // batcher). Idempotent; called once from installRoutes(). 8.20.3 adds the
    // memory + KV gauges: KV capacity/category from engine->memoryTelemetry()
    // (the 8.16 owner-stats), and live KV occupancy via the batcher's new
    // kvTokensInUse() (the prod path owns a per-slot KvCache, not a
    // PagedKvBlockAllocator, so "used" is summed from the running slots).
    void registerServerMetrics() {
        auto& reg = runtime::serving::MetricsRegistry::instance();
        reg.declareCounter("mimirmind_prompt_tokens_total",
                           "Prompt tokens processed (label: model).");
        reg.declareCounter("mimirmind_generation_tokens_total",
                           "Generation tokens produced (label: model).");
        reg.declareCounter("mimirmind_requests_total",
                           "Chat requests by outcome (labels: model, status).");
        reg.declareHistogram(
            "mimirmind_ttft_seconds", "Time to first token, seconds.",
            runtime::serving::MetricsRegistry::latencyBuckets());
        reg.declareHistogram(
            "mimirmind_e2e_seconds", "End-to-end request latency, seconds.",
            runtime::serving::MetricsRegistry::latencyBuckets());
        if (auto* b = cfg.batcher) {
            reg.registerGauge("mimirmind_slots_active",
                              "Occupied serving slots (running decoders).",
                              [b] { return static_cast<double>(b->activeSlots()); });
            reg.registerGauge("mimirmind_slots_max",
                              "Max serving slots (maxBatch).",
                              [b] { return static_cast<double>(b->maxBatch()); });
            reg.registerGauge("mimirmind_queue_depth",
                              "Waiting request queue depth.",
                              [b] { return static_cast<double>(b->queueDepth()); });
            reg.registerGauge("mimirmind_kv_tokens_used",
                              "KV tokens held by occupied slots (live sequence lengths).",
                              [b] { return static_cast<double>(b->kvTokensInUse()); });
        }

        // 8.20.3 — memory + KV-capacity gauges from the 8.16 owner-stats
        // telemetry. Pull-based: engine->memoryTelemetry() is a cheap const
        // snapshot (one backend mem-info query + array copies, no generate-lock)
        // evaluated ONLY at scrape time — never on the decode hot path, so the
        // decode anchor stays neutral. `engine` is null only in model-pool mode.
        if (auto* e = engine) {
            reg.registerGauge("mimirmind_device_memory_total_bytes",
                              "Total device memory, bytes (backend mem-info).",
                              [e] { return static_cast<double>(e->memoryTelemetry().deviceTotalBytes); });
            reg.registerGauge("mimirmind_device_memory_free_bytes",
                              "Free device memory, bytes (backend mem-info).",
                              [e] { return static_cast<double>(e->memoryTelemetry().deviceFreeBytes); });
            reg.registerGauge(
                "mimirmind_device_memory_used_bytes",
                "Used device memory, bytes (total - free).",
                [e] {
                    const auto mt = e->memoryTelemetry();
                    const std::size_t used = mt.deviceTotalBytes >= mt.deviceFreeBytes
                        ? mt.deviceTotalBytes - mt.deviceFreeBytes
                        : 0;
                    return static_cast<double>(used);
                });
            reg.registerGauge("mimirmind_model_weight_bytes",
                              "Resident model weight bytes (startup capacity probe).",
                              [e] { return static_cast<double>(e->memoryTelemetry().weightBytes); });
            reg.registerGauge("mimirmind_kv_bytes_resident",
                              "Paged-KV pool device slab, bytes (allocated up-front).",
                              [e] { return static_cast<double>(e->memoryTelemetry().kvResidentBytes); });
            reg.registerGauge("mimirmind_kv_blocks_total",
                              "Total KV blocks in the pool.",
                              [e] { return static_cast<double>(e->memoryTelemetry().kvNumBlocks); });
            reg.registerGauge(
                "mimirmind_kv_tokens_capacity",
                "Total KV token capacity (blocks * block size in tokens).",
                [e] {
                    const auto mt = e->memoryTelemetry();
                    return static_cast<double>(mt.kvNumBlocks * mt.kvBlockSize);
                });

            // Central-allocator per-category live bytes (CUDA tracks these; L0/
            // HIP report zero → owner-sum fallback). Registered only when the
            // backend actually tracks categories, so non-CUDA scrapes stay clean.
            if (e->memoryTelemetry().allocCatAvailable) {
                for (std::size_t i = 0; i < core::gpu::kAllocCategoryCount; ++i) {
                    const std::string name =
                        "mimirmind_alloc_" +
                        std::string{core::gpu::allocCategoryName(i)} + "_bytes";
                    reg.registerGauge(
                        name, "Central-allocator live bytes for this category.",
                        [e, i] { return static_cast<double>(e->memoryTelemetry().allocCatLive[i]); });
                }
            }
        }
    }

    void installRoutes() {
        installAuthHook();   // pre-routing: runs before every route match
        installAdminLoginRoutes();
        installAdminUi();
        registerServerMetrics();   // 8.20 — declare families + gauges once
        server->Get("/health", [this](const httplib::Request& req,
                                     httplib::Response&       res) {
            handleHealth(req, res);
        });
        server->Get("/v1/models", [this](const httplib::Request& req,
                                        httplib::Response&       res) {
            handleModels(req, res);
        });
        server->Get("/v1/system/status",
                   [this](const httplib::Request&, httplib::Response& res) {
                       sendJson(res, 200, statusBuilder.buildStatus());
                   });
        server->Get("/v1/system/info",
                   [this](const httplib::Request&, httplib::Response& res) {
                       sendJson(res, 200, statusBuilder.buildInfo());
                   });
        // 8.16 Stage A — admin-gated categorized RAM/VRAM breakdown
        // (weights / paged-KV / device envelope / external residual +
        // L0 free-list fragmentation). Memory figures are operator-only.
        server->Get("/v1/system/memory",
                   [this](const httplib::Request&, httplib::Response& res) {
                       if (!requireAdmin(res)) return;
                       sendJson(res, 200, statusBuilder.buildMemory());
                   });

        // Operator-only per-tenant usage accounting. Auth already gated the
        // request to a valid key (pre-routing hook); these two additionally
        // require an ADMIN key so a normal tenant cannot read every tenant's
        // usage. When auth is off (dev), there is no admin distinction — the
        // routes are open like everything else.
        server->Get("/v1/admin/tenants",
                   [this](const httplib::Request&, httplib::Response& res) {
                       if (!requireAdmin(res)) return;
                       sendJson(res, 200,
                                tenantMetrics.snapshotJson(cfg.batcher));
                   });
        // 8.34.3 — API key management (admin-only). Ids are `k` + 12 hex.
        server->Get("/v1/admin/keys",
                   [this](const httplib::Request&, httplib::Response& res) {
                       if (!requireAdmin(res)) return;
                       sendAdmin(res, adminKeys.list());
                   });
        server->Post("/v1/admin/keys",
                    [this](const httplib::Request& req, httplib::Response& res) {
                        if (!requireAdmin(res)) return;
                        sendAdmin(res, adminKeys.create(
                            req.body, core::security::ScopedTenant::activeKeyId()));
                    });
        server->Patch(R"(/v1/admin/keys/([A-Za-z0-9]{1,32}))",
                     [this](const httplib::Request& req, httplib::Response& res) {
                         if (!requireAdmin(res)) return;
                         sendAdmin(res, adminKeys.update(
                             req.matches[1].str(), req.body,
                             core::security::ScopedTenant::activeKeyId()));
                     });
        server->Get(R"(/v1/admin/keys/([A-Za-z0-9]{1,32})/usage)",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       if (!requireAdmin(res)) return;
                       sendAdmin(res, adminKeys.usage(
                           req.matches[1].str(), req.get_param_value("hours")));
                   });
        // 8.34.6 — sessions = keys in active use (metadata only).
        server->Get("/v1/admin/sessions/active",
                   [this](const httplib::Request&, httplib::Response& res) {
                       if (!requireAdmin(res)) return;
                       sendAdmin(res, adminSessions.active(requestTracker.buildStatusBlock()));
                   });
        server->Get("/v1/admin/sessions/history",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       if (!requireAdmin(res)) return;
                       sendAdmin(res, adminSessions.history(
                           req.get_param_value("key_id"), req.get_param_value("since"),
                           req.get_param_value("cursor"), req.get_param_value("limit")));
                   });
        server->Get(R"(/v1/admin/sessions/(s[0-9a-f]{1,32}))",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       if (!requireAdmin(res)) return;
                       sendAdmin(res, adminSessions.get(req.matches[1].str(),
                                                        requestTracker.buildStatusBlock()));
                   });
        server->Get("/v1/admin/models",
                   [this](const httplib::Request&, httplib::Response& res) {
                       if (!requireAdmin(res)) return;
                       handleAdminModels(res);
                   });
        server->Get(R"(/v1/admin/models/([A-Za-z0-9._:\-]{1,128})/architecture)",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       if (!requireAdmin(res)) return;
                       const auto id  = req.matches[1].str();
                       const auto cfg = dispatcher.residentConfig(id);
                       if (!cfg) {
                           sendError(res, 404, "not_found_error",
                                     "no resident chat model '" + id + "'");
                           return;
                       }
                       res.set_header("Cache-Control", "no-store");
                       sendJson(res, 200, ModelArchitectureJson::build(id, *cfg));
                   });
        // 8.34.14 — effective settings of a resident chat model.
        server->Get(R"(/v1/admin/models/([A-Za-z0-9._:\-]{1,128})/settings)",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       if (!requireAdmin(res)) return;
                       const auto id = req.matches[1].str();
                       const auto in = dispatcher.residentSettings(id);
                       if (!in) {
                           sendError(res, 404, "not_found_error",
                                     "no resident chat model '" + id + "'");
                           return;
                       }
                       res.set_header("Cache-Control", "no-store");
                       sendJson(res, 200, ModelSettingsJson::build(*in));
                   });
        // 8.34.11 — Net view: Hugin daemon status + one-prompt trace.
        server->Get("/v1/admin/hugin",
                   [this](const httplib::Request&, httplib::Response& res) {
                       if (!requireAuthenticatedAdmin(res)) return;
                       sendAdmin(res, adminTrace.status());
                   });
        server->Post("/v1/admin/trace",
                    [this](const httplib::Request& req, httplib::Response& res) {
                        if (!requireAuthenticatedAdmin(res)) return;
                        sendAdmin(res, adminTrace.trace(req.body));
                    });
        server->Get("/v1/admin/logs",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       if (!requireAuthenticatedAdmin(res)) return;
                       sendAdmin(res, adminLogs.get(req.get_param_value("source"),
                                                    req.get_param_value("after"),
                                                    req.get_param_value("limit")));
                   });
        // 8.34.7 — system load history: ?window=<seconds 60..86400, default
        // 900>&max_points=<1..2000, default 300> (buckets are averaged).
        server->Get("/v1/admin/system/timeseries",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       if (!requireAdmin(res)) return;
                       const auto window = intParam(req, "window", 900, 60, 86400);
                       const auto points = intParam(req, "max_points", 300, 1, 2000);
                       if (!window || !points) {
                           sendError(res, 400, "invalid_request_error",
                                     !window ? "window must be 60..86400 seconds"
                                             : "max_points must be 1..2000");
                           return;
                       }
                       res.set_header("Cache-Control", "no-store");
                       sendJson(res, 200, timeseries.toJson(*window,
                                                            static_cast<std::size_t>(*points)));
                   });
        server->Delete(R"(/v1/admin/keys/([A-Za-z0-9]{1,32}))",
                      [this](const httplib::Request& req, httplib::Response& res) {
                          if (!requireAdmin(res)) return;
                          sendAdmin(res, adminKeys.remove(
                              req.matches[1].str(),
                              core::security::ScopedTenant::activeKeyId()));
                      });
        server->Get("/metrics",
                   [this](const httplib::Request&, httplib::Response& res) {
                       if (!requireAdmin(res)) return;
                       // OpenMetrics/Prometheus text exposition format: the
                       // per-tenant accounting (TenantMetrics) + the 8.20
                       // server-level families (token counters, TTFT/e2e
                       // histograms, slot/queue gauges) from MetricsRegistry.
                       std::string body =
                           tenantMetrics.snapshotOpenMetrics(cfg.batcher);
                       body += runtime::serving::MetricsRegistry::instance()
                                   .exposition();
                       res.set_content(
                           body, "text/plain; version=0.0.4; charset=utf-8");
                       res.status = 200;
                   });
        server->Post("/v1/chat/completions",
                    [this](const httplib::Request& req,
                           httplib::Response&       res) {
                        // M9.8b observability follow-up: log request
                        // acceptance BEFORE handing off to the
                        // ChatCompletionHandler. The httplib access-log
                        // (set_logger below) only fires when the handler
                        // returns — for streaming responses that means
                        // the log is silent from request-accept until the
                        // client either receives all chunks or
                        // disconnects. A start-log makes the request
                        // visible in stdout the moment it arrives, so
                        // hung/disconnected requests can be correlated
                        // against a clear "accepted" line.
                        MM_LOG_INFO(
                            "server",
                            "POST /v1/chat/completions accepted "
                            "from {} (content-length={} B)",
                            req.remote_addr, req.body.size());
                        chatHandler.handle(req, res);
                    });

        server->Post("/v1/rerank",
                    [this](const httplib::Request& req,
                           httplib::Response&       res) {
                        MM_LOG_INFO(
                            "server",
                            "POST /v1/rerank accepted from {} "
                            "(content-length={} B)",
                            req.remote_addr, req.body.size());
                        rerankHandler.handle(req, res);
                    });

        server->Post("/v1/embeddings",
                    [this](const httplib::Request& req,
                           httplib::Response&       res) {
                        MM_LOG_INFO(
                            "server",
                            "POST /v1/embeddings accepted from {} "
                            "(content-length={} B)",
                            req.remote_addr, req.body.size());
                        embeddingsHandler.handle(req, res);
                    });

        server->Post("/v1/decide",
                    [this](const httplib::Request& req,
                           httplib::Response&       res) {
                        MM_LOG_INFO(
                            "server",
                            "POST /v1/decide accepted from {} "
                            "(content-length={} B)",
                            req.remote_addr, req.body.size());
                        decideHandler.handle(req, res);
                    });

        server->Post("/v1/systemone",
                    [this](const httplib::Request& req,
                           httplib::Response&       res) {
                        MM_LOG_INFO(
                            "server",
                            "POST /v1/systemone accepted from {} "
                            "(content-length={} B)",
                            req.remote_addr, req.body.size());
                        systemOneHandler.handle(req, res);
                    });

        // 8.23 head push — admin-only: the offline trainer POSTs a finished
        // head (JSON spec + inline weight/bias) and the DecideEngine persists +
        // hot-reloads it, so a new head goes live without a serve restart.
        server->Post("/v1/decide/heads",
                    [this](const httplib::Request& req,
                           httplib::Response&       res) {
                        if (!requireAdmin(res)) return;
                        MM_LOG_INFO(
                            "server",
                            "POST /v1/decide/heads accepted from {} "
                            "(content-length={} B)",
                            req.remote_addr, req.body.size());
                        decideHandler.handleUpload(req, res);
                    });

        // 8.23 in-process head training — admin-only: Pegenaut delivers labelled
        // examples, mimirmind embeds them on the resident bge-m3 encoder, fits a
        // softmax linear probe, and installs the head live. The only training the
        // engine does — a convex fit over frozen features, no external trainer.
        server->Post("/v1/decide/train",
                    [this](const httplib::Request& req,
                           httplib::Response&       res) {
                        if (!requireAdmin(res)) return;
                        MM_LOG_INFO(
                            "server",
                            "POST /v1/decide/train accepted from {} "
                            "(content-length={} B)",
                            req.remote_addr, req.body.size());
                        decideHandler.handleTrain(req, res);
                    });

        server->Post("/v1/audio/transcriptions",
                    [this](const httplib::Request& req,
                           httplib::Response&       res) {
                        MM_LOG_INFO(
                            "server",
                            "POST /v1/audio/transcriptions accepted from {} "
                            "(content-length={} B)",
                            req.remote_addr, req.body.size());
                        transcriptionsHandler.handle(req, res);
                    });

        server->Post("/v1/audio/speech",
                    [this](const httplib::Request& req,
                           httplib::Response&       res) {
                        MM_LOG_INFO(
                            "server",
                            "POST /v1/audio/speech accepted from {} "
                            "(content-length={} B)",
                            req.remote_addr, req.body.size());
                        speechHandler.handle(req, res);
                    });

        server->set_exception_handler(
            [](const httplib::Request& req,
               httplib::Response& res,
               const std::exception_ptr& ep) {
                std::string msg = "internal error";
                try {
                    if (ep) std::rethrow_exception(ep);
                } catch (const std::exception& e) {
                    msg = e.what();
                } catch (...) {
                    msg = "non-std exception in handler";
                }
                MM_LOG_ERROR("server",
                             "handler exception on {} {} from {}: {}",
                             req.method, req.path, req.remote_addr, msg);
                sendError(res, 500, "server_error", msg);
            });

        server->set_logger([](const httplib::Request& req,
                             const httplib::Response& res) {
            // Access-log with remote IP so operators can correlate
            // request-start (chat-completions POST accept-log above)
            // with request-end. Fires when the handler returns; for
            // streaming responses that is after the last SSE chunk or
            // client disconnect.
            MM_LOG_INFO("server", "{} {} -> {} (from {})",
                        req.method, req.path, res.status, req.remote_addr);
        });
    }

    // Gate the operator-only routes on an admin-scoped key. Returns true to
    // proceed. When auth is disabled there is no privilege distinction, so
    // the routes are as open as the rest of the API. A valid-but-non-admin
    // key gets a 403 (distinct from the 401 an invalid key already got).
    // Admin answers carry secrets (POST /v1/admin/keys) or per-key state —
    // never cache them.
    /// Integer query parameter in [lo, hi]; `def` when absent, nullopt when invalid.
    static std::optional<std::int64_t> intParam(const httplib::Request& req, const char* name,
                                                std::int64_t def, std::int64_t lo, std::int64_t hi) {
        if (!req.has_param(name)) return def;
        const std::string v = req.get_param_value(name);
        std::int64_t      n = 0;
        const auto [ptr, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
        if (ec != std::errc{} || ptr != v.data() + v.size() || n < lo || n > hi) return std::nullopt;
        return n;
    }

    static void sendAdmin(httplib::Response& res, const AdminResponse& r) {
        res.set_header("Cache-Control", "no-store");
        sendJson(res, r.status, r.body);
    }

    /// Like requireAdmin, but also refuses when auth is off: routes that
    /// run the model outside serving (8.34.11 traces) are never open.
    bool requireAuthenticatedAdmin(httplib::Response& res) {
        if (!cfg.auth.enabled) {
            sendError(res, 403, "forbidden",
                      "this route needs server.auth enabled and an admin API key");
            return false;
        }
        return requireAdmin(res);
    }

    bool requireAdmin(httplib::Response& res) {
        if (cfg.auth.enabled && !core::security::ScopedTenant::activeIsAdmin()) {
            sendError(res, 403, "forbidden",
                      "admin API key required for this route");
            return false;
        }
        return true;
    }

    void handleHealth(const httplib::Request&, httplib::Response& res) {
        sendJson(res, 200, {
            {"status", "ok"},
            {"model",  cfg.modelId},
        });
    }

    /// Every model this engine serves, across all tasks (the set /v1/models
    /// lists and /v1/admin/models joins with memory + activity).
    [[nodiscard]] std::vector<AdminModelsView::ServedModel> servedModels() const {
        std::vector<AdminModelsView::ServedModel> out;
        for (const auto& m : dispatcher.listModels()) {
            out.push_back({m.id, m.title.empty() ? m.id : m.title, "chat", m.nCtx});
        }
        auto add = [&out](const auto& list, const char* task) {
            for (const auto& m : list) out.push_back({m.id, m.title, task, 0});
        };
        add(rerankHandler.listModels(), "rerank");
        add(embeddingsHandler.listModels(), "embed");
        add(decideHandler.listModels(), "decide");
        add(systemOneHandler.listModels(), "systemone");
        add(transcriptionsHandler.listModels(), "transcribe");
        add(speechHandler.listModels(), "speak");
        return out;
    }

    /// Memory snapshot of the encoder-style engines outside the chat pool.
    [[nodiscard]] std::vector<ResidentModelMemory> auxModelMemory() {
        std::vector<ResidentModelMemory> v;
        for (auto& m : rerankHandler.residentModelsMemory()) v.push_back(std::move(m));
        for (auto& m : embeddingsHandler.residentModelsMemory()) v.push_back(std::move(m));
        for (auto& m : decideHandler.residentModelsMemory()) v.push_back(std::move(m));
        for (auto& m : systemOneHandler.residentModelsMemory()) v.push_back(std::move(m));
        return v;
    }

    void handleModels(const httplib::Request&, httplib::Response& res) {
        json data = json::array();
        for (const auto& m : servedModels()) {
            json entry{
                {"id",       m.id},
                {"title",    m.title},
                {"object",   "model"},
                {"created",  0},
                {"owned_by", "mimirmind"},
            };
            if (m.task == "chat") {
                // Additive OpenAI-style parity with llama.cpp's /v1/models: the
                // hard context limit as `meta.n_ctx` (only when known).
                if (m.contextTokens > 0) entry["meta"] = json{{"n_ctx", m.contextTokens}};
            } else {
                entry["task"] = m.task;
            }
            data.push_back(std::move(entry));
        }
        sendJson(res, 200, {
            {"object", "list"},
            {"data",   std::move(data)},
        });
    }

    // 8.34.10 — admin view of served + loaded models.
    void handleAdminModels(httplib::Response& res) {
        AdminModelsView::Inputs in;
        in.served    = servedModels();
        in.resident  = dispatcher.residentModelsMemory();
        for (auto& m : auxModelMemory()) in.resident.push_back(std::move(m));
        in.activity  = sessions.modelActivity();
        in.defaultId = dispatcher.defaultId();
        in.poolMode  = dispatcher.isPoolMode();
        in.startedAt = startedAt;
        res.set_header("Cache-Control", "no-store");
        sendJson(res, 200, AdminModelsView::build(in));
    }

    void run() {
        // Serving-class load management: size the HTTP worker pool to the
        // batcher's admission bound (+ headroom for health/monitoring routes)
        // so the batcher — which knows the GPU's real serving capacity — is the
        // authoritative admission controller and its clean 503 actually fires.
        // With the default pool (~hw_concurrency) smaller than maxInflight, the
        // undersized pool becomes the silent bottleneck: excess requests queue
        // in httplib's unbounded task queue for tens of seconds instead of
        // getting a fast 503. Pool threads waiting on the batcher are just
        // blocked on a condvar (no CPU), so a larger pool is cheap. The accept
        // queue is bounded too, so an extreme flood sheds (connection close)
        // rather than growing httplib's queue without limit. Non-serving
        // (single-session) keeps httplib's default pool.
        if (cfg.batcher != nullptr) {
            constexpr std::size_t kHeadroom = 8;   // health/models/system routes
            const std::size_t poolSize =
                cfg.batcher->maxInflight() + kHeadroom;
            const std::size_t queueMax = cfg.batcher->maxInflight() * 4;
            server->new_task_queue = [poolSize, queueMax] {
                return new httplib::ThreadPool(poolSize, queueMax);
            };
            MM_LOG_INFO("server",
                        "serving-class HTTP pool = {} workers (maxInflight {} + "
                        "headroom {}), accept-queue bound {} — batcher governs "
                        "admission with clean 503s",
                        poolSize, cfg.batcher->maxInflight(), kHeadroom, queueMax);
        }
        MM_LOG_INFO("server", "binding {}:{} (model={})",
                    cfg.host, cfg.port, cfg.modelId);
        started.store(true);
        if (!server->listen(cfg.host, cfg.port)) {
            started.store(false);
            throw std::runtime_error("ApiServer: failed to bind " +
                                     cfg.host + ":" + std::to_string(cfg.port));
        }
    }

    void stop() {
        if (started.exchange(false)) {
            server->stop();
            // Persist the final metrics window promptly on shutdown (the
            // dtor also flushes, but stop() may run well before teardown).
            tenantMetrics.flush();
        }
    }
};

ApiServer::ApiServer(std::vector<LoadedEngine>       engines,
                     ServerConfig                    cfg,
                     runtime::Drafter*               drafter,
                     std::vector<LoadedReranker>     rerankers,
                     std::vector<LoadedEmbedder>     embedders,
                     std::vector<LoadedTranscriber>  transcribers,
                     std::vector<LoadedSpeaker>      speakers,
                     std::vector<LoadedDecider>      deciders,
                     std::vector<LoadedSystemOne>    systemOnes)
    : _impl{std::make_unique<Impl>(std::move(engines),
                                   std::move(cfg), drafter,
                                   std::move(rerankers),
                                   std::move(embedders),
                                   std::move(transcribers),
                                   std::move(speakers),
                                   std::move(deciders),
                                   std::move(systemOnes))} {}

ApiServer::~ApiServer() = default;

void ApiServer::run()  { _impl->run(); }
void ApiServer::stop() { _impl->stop(); }

} // namespace mimirmind::server