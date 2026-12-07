// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/AdminKeyHandler.hpp"

#include "core/security/ApiKeyStore.hpp"
#include "server/AdminAuditLog.hpp"
#include "server/InflightKeyRegistry.hpp"
#include "server/IsoTime.hpp"

#include <optional>

namespace mimirmind::server {

namespace {

using json = nlohmann::json;
namespace sec = core::security;

json timeOrNull(std::int64_t t) {
    return t == 0 ? json(nullptr) : json(IsoTime::format(t));
}

/// Map a store error to an HTTP status + OpenAI-style error type.
std::pair<int, const char*> httpFor(sec::KeyStoreError e) {
    switch (e) {
        case sec::KeyStoreError::NotFound:        return {404, "not_found_error"};
        case sec::KeyStoreError::InvalidArgument: return {400, "invalid_request_error"};
        case sec::KeyStoreError::Pinned:
        case sec::KeyStoreError::LastAdmin:
        case sec::KeyStoreError::NotRevoked:
        case sec::KeyStoreError::ReadOnly:        return {409, "conflict_error"};
        case sec::KeyStoreError::PersistFailed:
        case sec::KeyStoreError::Crypto:          return {500, "server_error"};
    }
    return {500, "server_error"};
}

/// Parse an `expires_at` value: ISO string, unix seconds, or null (→ 0).
/// Returns nullopt for an invalid value.
std::optional<std::int64_t> parseExpiry(const json& v) {
    if (v.is_null()) return 0;
    if (v.is_number_integer()) {
        const auto n = v.get<std::int64_t>();
        return n >= 0 ? std::optional<std::int64_t>{n} : std::nullopt;
    }
    if (v.is_string()) return IsoTime::parse(v.get<std::string>());
    return std::nullopt;
}

std::optional<json> parseObject(std::string_view body) {
    json j = json::parse(body, nullptr, /*allow_exceptions=*/false);
    if (j.is_discarded() || !j.is_object()) return std::nullopt;
    return j;
}

} // namespace

AdminKeyHandler::AdminKeyHandler(std::shared_ptr<sec::ApiKeyStore> store,
                                 InflightKeyRegistry&              inflight,
                                 AdminAuditLog&                    audit)
    : _store{std::move(store)}, _inflight{inflight}, _audit{audit} {}

AdminResponse AdminKeyHandler::error(int status, std::string_view type,
                                     std::string_view message, std::string_view param) {
    return {status, json{{"error", {
        {"message", std::string{message}},
        {"type",    std::string{type}},
        {"param",   param.empty() ? json(nullptr) : json(std::string{param})},
        {"code",    nullptr},
    }}}};
}

json AdminKeyHandler::keyJson(const sec::ApiKey& k) const {
    return json{
        {"id",                k.id},
        {"name",              k.name},
        {"tenant_id",         k.tenantId},
        {"role",              k.isAdmin ? "admin" : "user"},
        {"status",            sec::toString(k.status)},
        {"display_prefix",    k.displayPrefix},
        {"pinned",            k.pinned()},
        {"created_at",        timeOrNull(k.createdAt)},
        {"revoked_at",        timeOrNull(k.revokedAt)},
        {"expires_at",        timeOrNull(k.expiresAt)},
        {"inflight_requests", _inflight.inflightForKey(k.id)},
    };
}

AdminResponse AdminKeyHandler::list() const {
    json keys = json::array();
    for (const sec::ApiKey& k : _store->list()) keys.push_back(keyJson(k));
    return {200, json{{"keys", std::move(keys)}}};
}

AdminResponse AdminKeyHandler::create(std::string_view body, std::string_view actor) {
    const auto j = parseObject(body);
    if (!j) return error(400, "invalid_request_error", "body must be a JSON object");

    if (!j->contains("name") || !(*j)["name"].is_string()) {
        return error(400, "invalid_request_error", "name is required", "name");
    }
    const std::string name = (*j)["name"].get<std::string>();

    std::string tenantId;
    if (j->contains("tenant_id") && !(*j)["tenant_id"].is_null()) {
        if (!(*j)["tenant_id"].is_string()) {
            return error(400, "invalid_request_error", "tenant_id must be a string", "tenant_id");
        }
        tenantId = (*j)["tenant_id"].get<std::string>();
    }

    bool isAdmin = false;
    if (j->contains("role")) {
        const json& role = (*j)["role"];
        if (!role.is_string() || (role != "admin" && role != "user")) {
            return error(400, "invalid_request_error", "role must be \"admin\" or \"user\"", "role");
        }
        isAdmin = role == "admin";
    }

    std::int64_t expiresAt = 0;
    if (j->contains("expires_at")) {
        const auto e = parseExpiry((*j)["expires_at"]);
        if (!e) return error(400, "invalid_request_error", "expires_at must be an ISO-8601 time or null", "expires_at");
        expiresAt = *e;
    }

    auto created = _store->create(name, tenantId, isAdmin, expiresAt);
    if (!created) {
        const auto [status, type] = httpFor(created.error());
        return error(status, type, sec::toString(created.error()));
    }

    _audit.record(actor, "key.create", created->key.id,
                  json{{"name", created->key.name},
                       {"tenant_id", created->key.tenantId},
                       {"role", isAdmin ? "admin" : "user"},
                       {"expires_at", timeOrNull(expiresAt)}});
    return {201, json{{"key", keyJson(created->key)}, {"secret", created->secret}}};
}

AdminResponse AdminKeyHandler::update(std::string_view id, std::string_view body,
                                      std::string_view actor) {
    const auto j = parseObject(body);
    if (!j) return error(400, "invalid_request_error", "body must be a JSON object");

    sec::KeyUpdate change;
    json           auditDetail = json::object();

    if (j->contains("name")) {
        if (!(*j)["name"].is_string()) {
            return error(400, "invalid_request_error", "name must be a string", "name");
        }
        change.name         = (*j)["name"].get<std::string>();
        auditDetail["name"] = *change.name;
    }
    if (j->contains("status")) {
        const json& st = (*j)["status"];
        if (!st.is_string() || (st != "active" && st != "revoked")) {
            return error(400, "invalid_request_error", "status must be \"active\" or \"revoked\"", "status");
        }
        change.status         = st == "active" ? sec::ApiKeyStatus::Active : sec::ApiKeyStatus::Revoked;
        auditDetail["status"] = st;
    }
    if (j->contains("expires_at")) {
        const auto e = parseExpiry((*j)["expires_at"]);
        if (!e) return error(400, "invalid_request_error", "expires_at must be an ISO-8601 time or null", "expires_at");
        change.expiresAt          = *e;
        auditDetail["expires_at"] = timeOrNull(*e);
    }
    bool abortInFlight = false;
    if (j->contains("abort_in_flight")) {
        if (!(*j)["abort_in_flight"].is_boolean()) {
            return error(400, "invalid_request_error", "abort_in_flight must be a boolean", "abort_in_flight");
        }
        abortInFlight = (*j)["abort_in_flight"].get<bool>();
    }
    if (abortInFlight && change.status != sec::ApiKeyStatus::Revoked) {
        return error(400, "invalid_request_error",
                     "abort_in_flight requires status \"revoked\"", "abort_in_flight");
    }

    auto updated = _store->update(id, change);
    if (!updated) {
        const auto [status, type] = httpFor(updated.error());
        return error(status, type, sec::toString(updated.error()));
    }

    // Revoke first, then abort: no new request can enter with this key once
    // the store swapped, so the abort catches every request still running.
    std::size_t aborted = 0;
    if (abortInFlight) {
        aborted = _inflight.abortKey(updated->id);
        auditDetail["abort_in_flight"]  = true;
        auditDetail["aborted_requests"] = aborted;
    }
    _audit.record(actor, "key.update", updated->id, auditDetail);
    return {200, json{{"key", keyJson(*updated)}, {"aborted_requests", aborted}}};
}

AdminResponse AdminKeyHandler::remove(std::string_view id, std::string_view actor) {
    auto removed = _store->remove(id);
    if (!removed) {
        const auto [status, type] = httpFor(removed.error());
        return error(status, type, sec::toString(removed.error()));
    }
    _audit.record(actor, "key.delete", id);
    return {200, json{{"id", std::string{id}}, {"deleted", true}}};
}

} // namespace mimirmind::server
