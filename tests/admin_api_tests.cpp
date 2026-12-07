// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

// Pure-CPU tests for the admin key API (roadmap 8.34.3): AdminKeyHandler
// (JSON in/out, no HTTP server), per-key abort registry, ISO time, audit log.
// Run via:  cmake --build build --target admin_api_tests && build/admin_api_tests

#include "TestFramework.hpp"

#include "core/security/ApiKeyStore.hpp"
#include "server/AdminAuditLog.hpp"
#include "server/AdminKeyHandler.hpp"
#include "server/InflightKeyRegistry.hpp"
#include "server/IsoTime.hpp"
#include "server/RequestAbort.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include <unistd.h>

#define EXPECT_FALSE(c) EXPECT_TRUE(!(c))

namespace sec = mimirmind::core::security;
namespace srv = mimirmind::server;
using json    = nlohmann::json;

namespace {

/// Store + registry + audit + handler wired like ApiServer does.
struct Fixture {
    std::shared_ptr<sec::ApiKeyStore> store = std::make_shared<sec::ApiKeyStore>();
    srv::InflightKeyRegistry          inflight;
    srv::AdminAuditLog                audit;
    srv::AdminKeyHandler              handler{store, inflight, audit};
    std::string                       adminId;

    Fixture() {
        store->addPinned({"root", "root-secret", "default", true});
        adminId = store->match("root-secret")->id;
    }

    srv::AdminResponse create(const json& body) { return handler.create(body.dump(), adminId); }
    srv::AdminResponse patch(const std::string& id, const json& body) {
        return handler.update(id, body.dump(), adminId);
    }
};

} // namespace

TEST(iso_time_roundtrip_and_offsets) {
    EXPECT_EQ(srv::IsoTime::format(0), std::string{"1970-01-01T00:00:00Z"});
    EXPECT_EQ(*srv::IsoTime::parse("2026-12-07T19:00:00Z"), std::int64_t{1796670000});
    EXPECT_EQ(*srv::IsoTime::parse("2026-12-07T19:00:00.123Z"), std::int64_t{1796670000});
    EXPECT_EQ(*srv::IsoTime::parse("2026-12-07T20:00:00+01:00"), std::int64_t{1796670000});
    EXPECT_EQ(srv::IsoTime::format(1796670000), std::string{"2026-12-07T19:00:00Z"});
    EXPECT_FALSE(srv::IsoTime::parse("2026-12-07T19:00:00").has_value());   // tz required
    EXPECT_FALSE(srv::IsoTime::parse("2026-13-07T19:00:00Z").has_value());
    EXPECT_FALSE(srv::IsoTime::parse("yesterday").has_value());
}

TEST(request_abort_runs_hooks_once_and_late_hooks_immediately) {
    srv::RequestAbort a;
    int calls = 0;
    a.onAbort([&] { ++calls; });
    a.abort();
    a.abort();
    EXPECT_EQ(calls, 1);
    EXPECT_TRUE(a.aborted());
    a.onAbort([&] { ++calls; });   // registered after the abort
    EXPECT_EQ(calls, 2);
}

TEST(registry_aborts_only_the_target_key) {
    srv::InflightKeyRegistry reg;
    auto a1 = reg.enter("kA");
    auto a2 = reg.enter("kA");
    auto b  = reg.enter("kB");
    auto anon = reg.enter("");
    EXPECT_EQ(reg.inflightForKey("kA"), std::size_t{2});
    EXPECT_EQ(reg.abortKey("kA"), std::size_t{2});
    EXPECT_TRUE(a1->aborted());
    EXPECT_TRUE(a2->aborted());
    EXPECT_FALSE(b->aborted());
    EXPECT_FALSE(anon->aborted());
    a1.reset();
    EXPECT_EQ(reg.inflightForKey("kA"), std::size_t{1});
    a2.reset();
    EXPECT_EQ(reg.inflightForKey("kA"), std::size_t{0});
    EXPECT_EQ(reg.abortKey("kA"), std::size_t{0});
}

TEST(create_returns_secret_once_and_list_hides_it) {
    Fixture f;
    auto r = f.create({{"name", "pegenaut"}, {"role", "user"}});
    EXPECT_EQ(r.status, 201);
    const std::string secret = r.body["secret"].get<std::string>();
    EXPECT_TRUE(secret.starts_with("sk-mimir-"));
    EXPECT_EQ(r.body["key"]["tenant_id"].get<std::string>(), std::string{"pegenaut"});
    EXPECT_TRUE(r.body["key"]["expires_at"].is_null());
    EXPECT_TRUE(f.store->match(secret).has_value());

    auto l = f.handler.list();
    EXPECT_EQ(l.status, 200);
    EXPECT_EQ(l.body["keys"].size(), std::size_t{2});
    const std::string dump = l.body.dump();
    EXPECT_TRUE(dump.find(secret) == std::string::npos);
    EXPECT_TRUE(dump.find("keyHash") == std::string::npos);
    EXPECT_TRUE(dump.find("key_hash") == std::string::npos);
    EXPECT_TRUE(l.body["keys"][0]["pinned"].get<bool>());   // config key first
}

TEST(create_validates_input) {
    Fixture f;
    EXPECT_EQ(f.handler.create("not json", f.adminId).status, 400);
    EXPECT_EQ(f.create(json::object()).status, 400);
    EXPECT_EQ(f.create({{"name", "x"}, {"role", "root"}}).status, 400);
    EXPECT_EQ(f.create({{"name", "x"}, {"expires_at", "tomorrow"}}).status, 400);
    EXPECT_EQ(f.create({{"name", "x"}, {"expires_at", "2000-01-01T00:00:00Z"}}).status, 400);
    auto ok = f.create({{"name", "x"}, {"expires_at", "2999-01-01T00:00:00Z"}});
    EXPECT_EQ(ok.status, 201);
    EXPECT_EQ(ok.body["key"]["expires_at"].get<std::string>(), std::string{"2999-01-01T00:00:00Z"});
}

TEST(revoke_without_abort_leaves_running_requests) {
    Fixture f;
    auto c = f.create({{"name", "svc"}});
    const std::string id = c.body["key"]["id"].get<std::string>();
    auto running = f.inflight.enter(id);

    auto r = f.patch(id, {{"status", "revoked"}});
    EXPECT_EQ(r.status, 200);
    EXPECT_EQ(r.body["key"]["status"].get<std::string>(), std::string{"revoked"});
    EXPECT_EQ(r.body["aborted_requests"].get<std::size_t>(), std::size_t{0});
    EXPECT_FALSE(running->aborted());
    EXPECT_FALSE(f.store->match(c.body["secret"].get<std::string>()).has_value());
}

TEST(revoke_with_abort_stops_running_requests_and_cancels_hooks) {
    Fixture f;
    auto c = f.create({{"name", "svc"}});
    const std::string id = c.body["key"]["id"].get<std::string>();
    auto r1 = f.inflight.enter(id);
    auto r2 = f.inflight.enter(id);
    bool batcherCancelled = false;
    r2->abort().onAbort([&] { batcherCancelled = true; });

    auto r = f.patch(id, {{"status", "revoked"}, {"abort_in_flight", true}});
    EXPECT_EQ(r.status, 200);
    EXPECT_EQ(r.body["aborted_requests"].get<std::size_t>(), std::size_t{2});
    EXPECT_TRUE(r1->aborted());
    EXPECT_TRUE(r2->aborted());
    EXPECT_TRUE(batcherCancelled);
}

TEST(abort_requires_revoke) {
    Fixture f;
    auto c = f.create({{"name", "svc"}});
    const std::string id = c.body["key"]["id"].get<std::string>();
    EXPECT_EQ(f.patch(id, {{"abort_in_flight", true}}).status, 400);
    EXPECT_EQ(f.patch(id, {{"status", "active"}, {"abort_in_flight", true}}).status, 400);
    EXPECT_EQ(f.patch(id, {{"abort_in_flight", "yes"}, {"status", "revoked"}}).status, 400);
}

TEST(conflicts_map_to_409_and_unknown_to_404) {
    Fixture f;
    // Pinned config admin key.
    EXPECT_EQ(f.patch(f.adminId, {{"status", "revoked"}}).status, 409);
    // Delete needs a revoked key.
    auto c = f.create({{"name", "svc"}});
    const std::string id = c.body["key"]["id"].get<std::string>();
    EXPECT_EQ(f.handler.remove(id, f.adminId).status, 409);
    EXPECT_EQ(f.patch("knotthere", {{"name", "x"}}).status, 404);
    EXPECT_EQ(f.handler.remove("knotthere", f.adminId).status, 404);

    // Last API-managed admin is protected only together with the pinned one:
    // with the pinned admin present a store admin can be revoked.
    auto a = f.create({{"name", "admin2"}, {"role", "admin"}});
    EXPECT_EQ(f.patch(a.body["key"]["id"].get<std::string>(), {{"status", "revoked"}}).status, 200);
}

TEST(delete_after_revoke) {
    Fixture f;
    auto c = f.create({{"name", "svc"}});
    const std::string id = c.body["key"]["id"].get<std::string>();
    EXPECT_EQ(f.patch(id, {{"status", "revoked"}}).status, 200);
    auto d = f.handler.remove(id, f.adminId);
    EXPECT_EQ(d.status, 200);
    EXPECT_TRUE(d.body["deleted"].get<bool>());
    EXPECT_EQ(f.handler.list().body["keys"].size(), std::size_t{1});
}

TEST(audit_log_records_actor_without_secrets) {
    const auto path = (std::filesystem::temp_directory_path() /
                       ("mm_audit_" + std::to_string(::getpid()) + ".jsonl")).string();
    std::filesystem::remove(path);
    {
        auto store = std::make_shared<sec::ApiKeyStore>();
        store->addPinned({"root", "root-secret", "default", true});
        srv::InflightKeyRegistry reg;
        srv::AdminAuditLog       audit{path};
        srv::AdminKeyHandler     handler{store, reg, audit};
        auto c = handler.create(json{{"name", "svc"}}.dump(), "kactor");
        const std::string id = c.body["key"]["id"].get<std::string>();
        (void)handler.update(id, json{{"status", "revoked"}, {"abort_in_flight", true}}.dump(), "kactor");

        std::ifstream in{path};
        std::string l1;
        std::string l2;
        std::getline(in, l1);
        std::getline(in, l2);
        const json e1 = json::parse(l1);
        const json e2 = json::parse(l2);
        EXPECT_EQ(e1["actor"].get<std::string>(), std::string{"kactor"});
        EXPECT_EQ(e1["action"].get<std::string>(), std::string{"key.create"});
        EXPECT_EQ(e2["action"].get<std::string>(), std::string{"key.update"});
        EXPECT_TRUE(e2["detail"]["abort_in_flight"].get<bool>());
        EXPECT_TRUE(l1.find(c.body["secret"].get<std::string>()) == std::string::npos);
    }
    std::filesystem::remove(path);
}

int main() { return mm::test::run(); }
