// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

// Pure-CPU tests for the admin key API (roadmap 8.34.3): AdminKeyHandler
// (JSON in/out, no HTTP server), per-key abort registry, ISO time, audit log.
// Run via:  cmake --build build --target admin_api_tests && build/admin_api_tests

#include "TestFramework.hpp"

#include "core/security/ApiKeyStore.hpp"
#include "server/AdminAuditLog.hpp"
#include "server/ApiHelpers.hpp"
#include "server/AdminKeyHandler.hpp"
#include "server/InflightKeyRegistry.hpp"
#include "server/IsoTime.hpp"
#include "server/KeyUsageMetrics.hpp"
#include "server/AdminSessionHandler.hpp"
#include "server/SessionTracker.hpp"
#include "server/HostProbe.hpp"
#include "server/AdminLoginSessions.hpp"
#include "server/AdminModelsView.hpp"
#include "server/AdminLogsHandler.hpp"
#include "core/log/LogRing.hpp"
#include "core/log/StreamCapture.hpp"
#include "server/AdminTraceHandler.hpp"
#include "server/HuginClient.hpp"
#include "server/ModelArchitectureJson.hpp"
#include "server/ModelSettingsJson.hpp"
#include "server/SystemTimeseries.hpp"
#include "server/RequestAbort.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <unordered_set>
#include <chrono>
#include <cstring>
#include <expected>

#include <sys/socket.h>
#include <sys/un.h>

#include <fcntl.h>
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
    std::int64_t                      now = 1796670000;   // 2026-12-07T19:00:00Z
    srv::KeyUsageMetrics              usage{{}, [this] { return now; }};
    srv::AdminKeyHandler              handler{store, inflight, audit, usage};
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
        srv::KeyUsageMetrics     usage;
        srv::AdminKeyHandler     handler{store, reg, audit, usage};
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

TEST(key_usage_totals_and_hourly_buckets) {
    std::int64_t now = 1796670000;
    srv::KeyUsageMetrics m{{}, [&now] { return now; }};
    m.recordSuccess("kA", 100, 20, 1.5);
    m.recordSuccess("kA", 50, 10, 0.5);
    m.recordError("kA");
    m.recordRejected("kA");
    m.recordSuccess("", 999, 999, 0);   // auth off: ignored
    now += 2 * 3600;                    // two hours later
    m.recordSuccess("kA", 7, 3, 0);
    m.touch("kA");

    const auto t = m.totals("kA");
    EXPECT_TRUE(t.has_value());
    EXPECT_EQ(t->requests, std::uint64_t{3});
    EXPECT_EQ(t->prompt_tokens, std::uint64_t{157});
    EXPECT_EQ(t->completion_tokens, std::uint64_t{33});
    EXPECT_EQ(t->errors, std::uint64_t{1});
    EXPECT_EQ(t->rejected, std::uint64_t{1});
    EXPECT_EQ(t->last_used_at, now);
    EXPECT_FALSE(m.totals("").has_value());

    const auto s = m.series("kA", 3);    // dense: [h-2, h-1, h]
    EXPECT_EQ(s.size(), std::size_t{3});
    EXPECT_EQ(s[0].prompt_tokens, std::uint64_t{150});
    EXPECT_EQ(s[0].errors, std::uint64_t{1});
    EXPECT_EQ(s[1].requests, std::uint64_t{0});
    EXPECT_EQ(s[2].prompt_tokens, std::uint64_t{7});
    EXPECT_EQ(m.series("kA", 100000).size(),
              static_cast<std::size_t>(srv::KeyUsageMetrics::kRetentionHours));
}

TEST(key_usage_expires_after_retention_and_persists) {
    const auto path = (std::filesystem::temp_directory_path() /
                       ("mm_usage_" + std::to_string(::getpid()) + ".json")).string();
    std::filesystem::remove(path);
    std::int64_t now = 1796670000;
    {
        srv::KeyUsageMetrics m{path, [&now] { return now; }};
        m.recordSuccess("kA", 10, 5, 0);
    }   // destructor flushes
    {
        srv::KeyUsageMetrics m{path, [&now] { return now; }};
        EXPECT_EQ(m.totals("kA")->prompt_tokens, std::uint64_t{10});
        EXPECT_EQ(m.series("kA", 1)[0].prompt_tokens, std::uint64_t{10});
        now += (srv::KeyUsageMetrics::kRetentionHours + 1) * 3600;
        m.recordSuccess("kA", 1, 1, 0);   // prunes the old bucket
        const auto s = m.series("kA", srv::KeyUsageMetrics::kRetentionHours);
        std::uint64_t sum = 0;
        for (const auto& b : s) sum += b.prompt_tokens;
        EXPECT_EQ(sum, std::uint64_t{1});
        EXPECT_EQ(m.totals("kA")->prompt_tokens, std::uint64_t{11});   // lifetime keeps it
    }
    std::filesystem::remove(path);
}

TEST(usage_route_and_list_summary) {
    Fixture f;
    auto c = f.create({{"name", "svc"}});
    const std::string id = c.body["key"]["id"].get<std::string>();
    EXPECT_TRUE(f.handler.list().body["keys"][1]["usage"].is_null());   // never used yet

    f.usage.touch(id);
    f.usage.recordSuccess(id, 40, 2, 0.25);
    auto l = f.handler.list();
    EXPECT_EQ(l.body["keys"][1]["usage"]["prompt_tokens"].get<std::uint64_t>(), std::uint64_t{40});
    EXPECT_EQ(l.body["keys"][1]["last_used_at"].get<std::string>(), std::string{"2026-12-07T19:00:00Z"});

    auto u = f.handler.usage(id, "24");
    EXPECT_EQ(u.status, 200);
    EXPECT_EQ(u.body["buckets"].size(), std::size_t{24});
    EXPECT_EQ(u.body["buckets"][23]["hour"].get<std::string>(), std::string{"2026-12-07T19:00:00Z"});
    EXPECT_EQ(u.body["buckets"][23]["prompt_tokens"].get<std::uint64_t>(), std::uint64_t{40});
    EXPECT_EQ(u.body["total"]["completion_tokens"].get<std::uint64_t>(), std::uint64_t{2});
    EXPECT_EQ(f.handler.usage(id, "").body["buckets"].size(), std::size_t{168});
    EXPECT_EQ(f.handler.usage(id, "abc").status, 400);
    EXPECT_EQ(f.handler.usage(id, "0").status, 400);
    EXPECT_EQ(f.handler.usage("knotthere", "24").status, 404);
}

TEST(session_opens_tracks_requests_and_closes_after_idle) {
    std::int64_t now = 1796670000;
    srv::SessionTracker t{srv::SessionTracker::Options{.idleTimeoutSeconds = 300},
                          [&now] { return now; }};
    t.activity("", "x", "x");                        // auth off: ignored
    t.activity("kA", "svc", "team");
    {
        auto r = t.beginRequest("kA", "chatcmpl-1", "qwen", true);
        now += 400;                                   // running request keeps it open
        auto a = t.activeJson(nlohmann::json{{"chatcmpl-1", {{"elapsed_ms", 5}}}});
        EXPECT_EQ(a["sessions"].size(), std::size_t{1});
        EXPECT_EQ(a["sessions"][0]["running_requests"].get<int>(), 1);
        EXPECT_EQ(a["sessions"][0]["requests_detail"][0]["status"].get<std::string>(),
                  std::string{"running"});
        EXPECT_TRUE(a["sessions"][0]["requests_detail"][0].contains("live"));
        r->succeeded(100, 20, 33.0, "stop");
    }
    {
        auto r = t.beginRequest("kA", "chatcmpl-2", "gemma", false);
        r->aborted();
    }
    { auto r = t.beginRequest("kA", "chatcmpl-3", "qwen", false); }   // failed (default)

    auto a = t.activeJson(nlohmann::json::object());
    const auto& s = a["sessions"][0];
    EXPECT_EQ(s["key_name"].get<std::string>(), std::string{"svc"});
    EXPECT_EQ(s["requests"].get<int>(), 3);
    EXPECT_EQ(s["prompt_tokens"].get<int>(), 100);
    EXPECT_EQ(s["errors"].get<int>(), 1);
    EXPECT_EQ(s["models"].size(), std::size_t{2});
    EXPECT_EQ(s["requests_detail"][0]["status"].get<std::string>(), std::string{"failed"});
    EXPECT_EQ(s["requests_detail"][1]["status"].get<std::string>(), std::string{"aborted"});
    EXPECT_EQ(s["requests_detail"][2]["finish_reason"].get<std::string>(), std::string{"stop"});
    const std::string sid = s["session_id"].get<std::string>();

    now += 299;
    EXPECT_EQ(t.activeJson(nlohmann::json::object())["sessions"].size(), std::size_t{1});
    now += 1;                                         // idle timeout reached
    EXPECT_EQ(t.activeJson(nlohmann::json::object())["sessions"].size(), std::size_t{0});
    auto h = t.historyJson({});
    EXPECT_EQ(h["sessions"].size(), std::size_t{1});
    EXPECT_EQ(h["sessions"][0]["session_id"].get<std::string>(), sid);
    EXPECT_FALSE(h["sessions"][0].contains("requests_detail"));
    auto one = t.sessionJson(sid, nlohmann::json::object());
    EXPECT_TRUE(one.has_value());
    EXPECT_FALSE((*one)["active"].get<bool>());
    EXPECT_EQ((*one)["requests_detail"].size(), std::size_t{3});

    t.activity("kA", "svc", "team");                  // new session afterwards
    auto a2 = t.activeJson(nlohmann::json::object());
    EXPECT_TRUE(a2["sessions"][0]["session_id"].get<std::string>() != sid);
}

TEST(session_history_persists_filters_and_pages) {
    const auto path = (std::filesystem::temp_directory_path() /
                       ("mm_sessions_" + std::to_string(::getpid()) + ".jsonl")).string();
    std::filesystem::remove(path);
    std::int64_t now = 1796670000;
    {
        srv::SessionTracker t{srv::SessionTracker::Options{.historyPath = path},
                              [&now] { return now; }};
        for (int i = 0; i < 5; ++i) {
            t.activity(i % 2 == 0 ? "kA" : "kB", "n", "t");
            now += 1000;                              // each closes the previous one
            t.sweep();
        }
        { auto r = t.beginRequest("kA", "chatcmpl-x", "qwen", false); r->succeeded(1, 2, 0, "stop"); }
    }   // destructor closes the open session into the file
    EXPECT_EQ(std::filesystem::status(path).permissions() & std::filesystem::perms::others_read,
              std::filesystem::perms::none);
    {
        srv::SessionTracker t{srv::SessionTracker::Options{.historyPath = path},
                              [&now] { return now; }};
        EXPECT_EQ(t.historyJson({})["sessions"].size(), std::size_t{6});
        auto kA = t.historyJson({.keyId = "kA"});
        EXPECT_EQ(kA["sessions"].size(), std::size_t{4});
        EXPECT_EQ(kA["sessions"][0]["prompt_tokens"].get<int>(), 1);   // newest first
        auto p1 = t.historyJson({.limit = 4});
        EXPECT_EQ(p1["sessions"].size(), std::size_t{4});
        EXPECT_EQ(p1["next_cursor"].get<int>(), 4);
        auto p2 = t.historyJson({.offset = 4, .limit = 4});
        EXPECT_EQ(p2["sessions"].size(), std::size_t{2});
        EXPECT_TRUE(p2["next_cursor"].is_null());
    }
    now += 31 * 86400;                                // past 30-day retention
    {
        srv::SessionTracker t{srv::SessionTracker::Options{.historyPath = path},
                              [&now] { return now; }};
        EXPECT_EQ(t.historyJson({})["sessions"].size(), std::size_t{0});
    }
    std::filesystem::remove(path);
}

TEST(session_admin_handler_validates_params) {
    srv::SessionTracker      t;
    srv::AdminSessionHandler h{t};
    EXPECT_EQ(h.history("", "", "", "").status, 200);
    EXPECT_EQ(h.history("", "yesterday", "", "").status, 400);
    EXPECT_EQ(h.history("", "", "-1", "").status, 400);
    EXPECT_EQ(h.history("", "", "", "0").status, 400);
    EXPECT_EQ(h.history("", "", "", "501").status, 400);
    EXPECT_EQ(h.history("", "2026-12-01T00:00:00Z", "10", "20").status, 200);
    EXPECT_EQ(h.get("s1", nlohmann::json::object()).status, 404);
    const auto live = srv::AdminSessionHandler::liveById(
        nlohmann::json{{"active", true}, {"requests", {{{"request_id", "r1"}, {"elapsed_ms", 1}}}}});
    EXPECT_TRUE(live.contains("r1"));
    EXPECT_TRUE(srv::AdminSessionHandler::liveById(nlohmann::json{{"active", false}}).empty());
}

TEST(host_probe_parses_procfs) {
    const auto cpu = srv::HostProbe::parseStat(
        "cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 2 3 4\nintr 5\n");
    EXPECT_TRUE(cpu.has_value());
    EXPECT_EQ(cpu->total, std::uint64_t{1000});
    EXPECT_EQ(cpu->busy, std::uint64_t{150});
    const srv::HostProbe::CpuTimes later{cpu->busy + 30, cpu->total + 100};
    EXPECT_EQ(static_cast<int>(srv::HostProbe::loadPercent(*cpu, later)), 30);
    EXPECT_EQ(srv::HostProbe::loadPercent(later, *cpu), 0.0);
    EXPECT_FALSE(srv::HostProbe::parseStat("intr 1\n").has_value());

    const auto mem = srv::HostProbe::parseMeminfo(
        "MemTotal:       16000 kB\nMemFree: 1 kB\nMemAvailable:    4000 kB\n");
    EXPECT_TRUE(mem.has_value());
    EXPECT_EQ(mem->totalBytes, std::uint64_t{16000 * 1024});
    EXPECT_EQ(mem->availableBytes, std::uint64_t{4000 * 1024});
    EXPECT_FALSE(srv::HostProbe::parseMeminfo("MemTotal: 1 kB\n").has_value());
}

TEST(system_timeseries_rates_ring_and_downsampling) {
    std::int64_t  nowMs   = 1796670000000;
    std::uint64_t decode  = 0;
    std::uint64_t busy    = 0;
    std::uint64_t total   = 0;
    srv::SystemTimeseries ts{
        [&] {
            srv::SystemTimeseries::Raw r;
            r.decodeTokensTotal = decode;
            r.cpu               = srv::HostProbe::CpuTimes{busy, total};
            r.ram               = srv::HostProbe::MemInfo{1000, 250};
            r.slotsBusy         = 3;
            return r;
        },
        srv::SystemTimeseries::Options{.interval    = std::chrono::milliseconds{5000},
                                       .retention   = std::chrono::seconds{60},
                                       .startThread = false},
        [&] { return nowMs; }};
    EXPECT_EQ(ts.capacity(), std::size_t{12});

    ts.sampleNow();                                   // first: no rates yet
    for (int i = 0; i < 3; ++i) {
        nowMs += 5000; decode += 100; busy += 50; total += 100;
        ts.sampleNow();
    }
    auto j = ts.toJson(3600, 100);
    EXPECT_EQ(j["samples"].size(), std::size_t{4});
    EXPECT_FALSE(j["samples"][0].contains("decode_tok_s"));
    EXPECT_EQ(j["samples"][1]["decode_tok_s"].get<double>(), 20.0);
    EXPECT_EQ(j["samples"][1]["cpu_load_pct"].get<double>(), 50.0);
    EXPECT_EQ(j["samples"][1]["ram_used_bytes"].get<double>(), 750.0);
    EXPECT_EQ(j["samples"][1]["slots_busy"].get<double>(), 3.0);
    EXPECT_FALSE(j["samples"][1].contains("gpu_util_pct"));   // no GPU source

    auto d = ts.toJson(3600, 2);                      // 4 samples → 2 buckets
    EXPECT_EQ(d["samples"].size(), std::size_t{2});
    EXPECT_EQ(d["interval_ms"].get<int>(), 10000);
    EXPECT_EQ(d["samples"][1]["decode_tok_s"].get<double>(), 20.0);

    for (int i = 0; i < 20; ++i) { nowMs += 5000; ts.sampleNow(); }   // ring wraps
    EXPECT_EQ(ts.toJson(3600, 100)["samples"].size(), std::size_t{12});
    EXPECT_EQ(ts.toJson(10, 100)["samples"].size(), std::size_t{3});   // window filter
    EXPECT_EQ(ts.toJson(3600, 100)["samples"][11]["decode_tok_s"].get<double>(), 0.0);
}

TEST(admin_login_sessions_lifecycle) {
    Fixture f;
    std::int64_t now = f.now;
    srv::AdminLoginSessions ls{f.store, srv::AdminLoginSessions::Options{}, [&now] { return now; }};
    const auto user = f.store->create("svc", "team", false, 0);
    EXPECT_TRUE(user.has_value());

    EXPECT_TRUE(ls.login(user->secret, "10.0.0.1").error().error ==
                srv::AdminLoginSessions::LoginError::NotAdmin);
    EXPECT_TRUE(ls.login("nope", "10.0.0.1").error().error ==
                srv::AdminLoginSessions::LoginError::Invalid);

    auto ok = ls.login("root-secret", "10.0.0.2");
    EXPECT_TRUE(ok.has_value());
    EXPECT_EQ(ok->token.size(), std::size_t{64});
    EXPECT_EQ(ok->session.expiresAt, now + 8 * 3600);
    EXPECT_TRUE(ls.resolve(ok->token).has_value());
    EXPECT_FALSE(ls.resolve(std::string(64, 'a')).has_value());
    EXPECT_FALSE(ls.resolve("short").has_value());

    now += 29 * 60;                                    // within idle window
    EXPECT_TRUE(ls.resolve(ok->token).has_value());    // refreshes idle timer
    now += 29 * 60;
    EXPECT_TRUE(ls.resolve(ok->token).has_value());
    now += 30 * 60;                                    // idle timeout
    EXPECT_FALSE(ls.resolve(ok->token).has_value());
    EXPECT_EQ(ls.sessionCount(), std::size_t{0});

    auto again = ls.login("root-secret", "10.0.0.2");
    for (int i = 0; i < 25; ++i) { now += 20 * 60; (void)ls.resolve(again->token); }
    EXPECT_FALSE(ls.resolve(again->token).has_value()); // 8 h absolute lifetime

    auto third = ls.login("root-secret", "10.0.0.2");
    ls.logout(third->token);
    EXPECT_FALSE(ls.resolve(third->token).has_value());
}

TEST(admin_login_ends_when_key_revoked_and_rate_limits) {
    Fixture f;
    std::int64_t now = f.now;
    srv::AdminLoginSessions ls{f.store, srv::AdminLoginSessions::Options{}, [&now] { return now; }};
    const auto second = f.store->create("ops", "default", true, 0);
    auto s = ls.login(second->secret, "10.0.0.3");
    EXPECT_TRUE(ls.resolve(s->token).has_value());
    sec::KeyUpdate revoke;
    revoke.status = sec::ApiKeyStatus::Revoked;
    EXPECT_TRUE(f.store->update(second->key.id, revoke).has_value());
    EXPECT_FALSE(ls.resolve(s->token).has_value());     // revoke ends the UI session

    for (int i = 0; i < 5; ++i) (void)ls.login("wrong", "10.0.0.9");
    auto blocked = ls.login("root-secret", "10.0.0.9");  // even the right key is blocked
    EXPECT_TRUE(blocked.error().error == srv::AdminLoginSessions::LoginError::RateLimited);
    EXPECT_TRUE(blocked.error().retryAfterSeconds > 0);
    EXPECT_TRUE(ls.login("root-secret", "10.0.0.10").has_value());   // other address fine
    now += 301;
    EXPECT_TRUE(ls.login("root-secret", "10.0.0.9").has_value());    // window passed
}

TEST(cookie_value_parsing) {
    using L = srv::AdminLoginSessions;
    EXPECT_EQ(L::cookieValue("a=1; mimir_admin=abc; b=2", "mimir_admin"), std::string{"abc"});
    EXPECT_EQ(L::cookieValue("mimir_admin=xyz", "mimir_admin"), std::string{"xyz"});
    EXPECT_EQ(L::cookieValue("xmimir_admin=1; mimir_adminx=2", "mimir_admin"), std::string{});
    EXPECT_EQ(L::cookieValue("", "mimir_admin"), std::string{});
}

TEST(session_tracker_counts_requests_per_model) {
    srv::SessionTracker t;
    {
        auto a = t.beginRequest("kA", "r1", "qwen", false);
        auto b = t.beginRequest("", "r2", "qwen", true);    // auth off still counts
        auto c = t.beginRequest("kB", "r3", "kolibri1", false);
        const auto m = t.modelActivity();
        EXPECT_EQ(m.at("qwen").running, std::size_t{2});
        EXPECT_EQ(m.at("kolibri1").running, std::size_t{1});
    }
    const auto m = t.modelActivity();
    EXPECT_EQ(m.at("qwen").running, std::size_t{0});
    EXPECT_EQ(m.at("qwen").requestsSinceBoot, std::uint64_t{2});
    EXPECT_EQ(m.at("kolibri1").requestsSinceBoot, std::uint64_t{1});
}

TEST(admin_models_view_joins_served_memory_activity) {
    srv::AdminModelsView::Inputs in;
    in.served = {
        {"kolibri1", "Kolibri", "chat", 32768},
        {"qwen3.6", "", "chat", 0},          // pool mode, not materialized
        {"embed", "bge-m3", "embed", 0},
        {"whisper", "Whisper", "transcribe", 0},
    };
    srv::ResidentModelMemory k;
    k.id = "kolibri1"; k.weightBytes = 40; k.servingActive = true; k.kvResidentBytes = 7;
    srv::ResidentModelMemory e;
    e.id = "embed"; e.weightBytes = 2; e.role = "embedding"; e.inGenerativePool = false;
    in.resident  = {k, e};
    in.activity  = {{"kolibri1", {3, 120}}};
    in.defaultId = "kolibri1";
    in.poolMode  = true;
    in.startedAt = 1796670000;

    const auto j = srv::AdminModelsView::build(in);
    EXPECT_EQ(j["loaded_count"].get<int>(), 3);
    EXPECT_EQ(j["weights_bytes"].get<int>(), 42);
    EXPECT_EQ(j["started_at"].get<std::string>(), std::string{"2026-12-07T19:00:00Z"});
    const auto& m = j["models"];
    EXPECT_TRUE(m[0]["default"].get<bool>());
    EXPECT_TRUE(m[0]["loaded"].get<bool>());
    EXPECT_EQ(m[0]["context_tokens"].get<int>(), 32768);
    EXPECT_EQ(m[0]["kv_resident_bytes"].get<int>(), 7);
    EXPECT_EQ(m[0]["running_requests"].get<int>(), 3);
    EXPECT_EQ(m[0]["requests_since_boot"].get<int>(), 120);
    EXPECT_FALSE(m[1]["loaded"].get<bool>());
    EXPECT_EQ(m[1]["title"].get<std::string>(), std::string{"qwen3.6"});
    EXPECT_TRUE(m[1]["weights_bytes"].is_null());
    EXPECT_TRUE(m[2]["loaded"].get<bool>());
    EXPECT_TRUE(m[2]["kv_resident_bytes"].is_null());
    EXPECT_FALSE(m[2]["default"].get<bool>());
    EXPECT_TRUE(m[3]["loaded"].get<bool>());          // transcribe: resident from boot
    EXPECT_TRUE(m[3]["weights_bytes"].is_null());
}


namespace {

using HE = srv::HuginClient::Error;
using HK = srv::HuginClient::ErrorKind;

} // namespace

TEST(trace_handler_validates_and_forwards) {
    std::string    lastTool;
    nlohmann::json lastArgs;
    srv::AdminTraceHandler h{true, "/x.sock", [&](const std::string& t, const nlohmann::json& a)
        -> std::expected<nlohmann::json, HE> {
        lastTool = t;
        lastArgs = a;
        return nlohmann::json{{"model", {{"blocks", 2}}}};
    }};
    EXPECT_EQ(h.trace("nope").status, 400);
    EXPECT_EQ(h.trace(R"({"text":""})").status, 400);
    EXPECT_EQ(h.trace(R"({"text":"a","top_k":99})").status, 400);
    EXPECT_EQ(h.trace(R"({"text":"a","position":"x"})").status, 400);
    EXPECT_EQ(h.trace(nlohmann::json{{"text", std::string(5000, 'a')}}.dump()).status, 400);
    const auto r = h.trace(R"({"text":"The capital of France is","position":-1,"top_k":3,"attention":false})");
    EXPECT_EQ(r.status, 200);
    EXPECT_EQ(lastTool, std::string{"trace"});
    EXPECT_TRUE(lastArgs["values"].get<bool>());
    EXPECT_TRUE(!lastArgs["attention"].get<bool>());
    EXPECT_EQ(lastArgs["top_k"].get<int>(), 3);
    EXPECT_EQ(lastArgs["position"].get<int>(), -1);
    EXPECT_EQ(r.body["prompt"].get<std::string>(), std::string{"The capital of France is"});
    EXPECT_TRUE(!lastArgs.contains("chat"));
    EXPECT_EQ(h.trace(R"({"text":"a","chat":"yes"})").status, 400);
    EXPECT_EQ(h.trace(R"({"text":"Hi","chat":true})").status, 200);
    EXPECT_TRUE(lastArgs["chat"].get<bool>());
    // token-id input for the step-by-step answer
    EXPECT_EQ(h.trace(R"({"tokens":[1,2,3]})").status, 200);
    EXPECT_TRUE(!lastArgs.contains("text"));
    EXPECT_EQ(lastArgs["tokens"].size(), 3u);
    EXPECT_TRUE(!h.trace(R"({"tokens":[1,2,3]})").body.contains("prompt"));
    EXPECT_EQ(h.trace(R"({"tokens":[]})").status, 400);
    EXPECT_EQ(h.trace(R"({"tokens":[1,-2]})").status, 400);
    EXPECT_EQ(h.trace(R"({"tokens":["a"]})").status, 400);
    EXPECT_EQ(h.trace(nlohmann::json{{"tokens", std::vector<int>(9000, 1)}}.dump()).status, 400);
}

TEST(trace_handler_maps_errors_and_status) {
    HK next = HK::Busy;
    srv::AdminTraceHandler h{true, "/x.sock", [&](const std::string&, const nlohmann::json&)
        -> std::expected<nlohmann::json, HE> { return std::unexpected(HE{next, "m"}); }};
    EXPECT_EQ(h.trace(R"({"text":"a"})").status, 409);
    const auto busy = h.status();
    EXPECT_TRUE(busy.body["reachable"].get<bool>() && busy.body["busy"].get<bool>());
    next = HK::Unavailable;
    EXPECT_EQ(h.trace(R"({"text":"a"})").status, 503);
    const auto down = h.status();
    EXPECT_TRUE(!down.body["reachable"].get<bool>());
    EXPECT_EQ(down.body["error"].get<std::string>(), std::string{"m"});
    next = HK::Tool;
    const auto tool = h.trace(R"({"text":"a"})");
    EXPECT_EQ(tool.status, 422);
    EXPECT_EQ(tool.body["error"]["type"].get<std::string>(), std::string{"hugin_tool_error"});
    next = HK::Timeout;
    EXPECT_EQ(h.trace(R"({"text":"a"})").status, 504);

    srv::AdminTraceHandler off{false, "", [](const std::string&, const nlohmann::json&)
        -> std::expected<nlohmann::json, HE> { return nlohmann::json::object(); }};
    EXPECT_TRUE(!off.status().body["configured"].get<bool>());
    EXPECT_EQ(off.trace(R"({"text":"a"})").status, 503);
}

TEST(hugin_client_round_trip_over_unix_socket) {
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("mm_hugin_c_" + std::to_string(::getpid()) + ".sock")).string();
    ::unlink(path.c_str());
    const int lfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    std::memcpy(a.sun_path, path.c_str(), path.size() + 1);
    EXPECT_EQ(::bind(lfd, reinterpret_cast<const sockaddr*>(&a), sizeof(a)), 0);
    EXPECT_EQ(::listen(lfd, 4), 0);
    // Fake daemon: answers 3 connections — a result, a tool error, then silence.
    std::thread daemon([lfd] {
        for (int i = 0; i < 3; ++i) {
            const int c = ::accept(lfd, nullptr, nullptr);
            std::string in;
            char        buf[4096];
            while (in.find('\n') == std::string::npos) {
                const ssize_t n = ::recv(c, buf, sizeof(buf), 0);
                if (n <= 0) break;
                in.append(buf, static_cast<std::size_t>(n));
            }
            const auto req = nlohmann::json::parse(in.substr(0, in.find('\n')));
            nlohmann::json result;
            if (i == 0) {
                result = {{"content", nlohmann::json::array()}, {"isError", false},
                          {"structuredContent", {{"tool", req["params"]["name"]},
                                                 {"text", req["params"]["arguments"]["text"]}}}};
            } else if (i == 1) {
                result = {{"content", {{{"type", "text"}, {"text", "no model loaded"}}}}, {"isError", true}};
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(2500));
                ::close(c);
                continue;
            }
            const std::string out =
                nlohmann::json{{"jsonrpc", "2.0"}, {"id", req["id"]}, {"result", result}}.dump() + "\n";
            ::send(c, out.data(), out.size(), MSG_NOSIGNAL);
            ::close(c);
        }
    });
    srv::HuginClient client{{.socketPath = path, .timeoutSeconds = 1}};
    const auto ok = client.call("trace", {{"text", "hi"}});
    EXPECT_TRUE(ok.has_value());
    EXPECT_EQ((*ok)["tool"].get<std::string>(), std::string{"trace"});
    EXPECT_EQ((*ok)["text"].get<std::string>(), std::string{"hi"});
    const auto err = client.call("trace", {{"text", "hi"}});
    EXPECT_TRUE(!err.has_value() && err.error().kind == HK::Tool);
    EXPECT_EQ(err.error().message, std::string{"no model loaded"});
    const auto slow = client.call("trace", {{"text", "hi"}});
    EXPECT_TRUE(!slow.has_value() && slow.error().kind == HK::Timeout);
    daemon.join();
    ::close(lfd);
    ::unlink(path.c_str());

    srv::HuginClient none{{.socketPath = path}};
    const auto down = none.call("engine_status", nlohmann::json::object());
    EXPECT_TRUE(!down.has_value() && down.error().kind == HK::Unavailable);
    srv::HuginClient unset{{}};
    EXPECT_TRUE(unset.call("x", {}).error().kind == HK::NotConfigured);
}


TEST(model_architecture_json_block_kinds) {
    mimirmind::model::LlmConfig c;
    c.architecture = "qwen35moe"; c.blockCount = 4; c.embeddingLength = 2048; c.headCount = 16;
    c.headCountKv = 2; c.expertCount = 256; c.expertUsedCount = 8;
    c.recurrentLayerPattern = {true, true, true, false};
    auto j = srv::ModelArchitectureJson::build("qwen3.6", c);
    EXPECT_EQ(j["d_model"].get<int>(), 2048);
    EXPECT_EQ(j["experts_per_token"].get<int>(), 8);
    EXPECT_EQ(j["block_kinds"][0].get<std::string>(), std::string{"linear"});
    EXPECT_EQ(j["block_kinds"][3].get<std::string>(), std::string{"full"});
    c.recurrentLayerPattern.clear();
    c.slidingWindowPattern = {true, false};
    j = srv::ModelArchitectureJson::build("g", c);
    EXPECT_EQ(j["block_kinds"][0].get<std::string>(), std::string{"sliding"});
    EXPECT_EQ(j["block_kinds"][1].get<std::string>(), std::string{"global"});
    EXPECT_EQ(j["block_kinds"][2].get<std::string>(), std::string{"full"});   // pattern shorter than blocks
}


TEST(model_settings_json_shapes_snapshot_and_hides_secrets) {
    srv::ModelSettingsJson::Inputs in;
    in.id = "kolibri1";
    in.config.architecture = "kolibri1";
    in.config.contextLength = 262144;
    in.config.toolCallParser = "";
    in.backend = "kolibri1";
    in.maxContextTokens = 32768;
    in.engineKvDtype = "f32";
    srv::ModelSettingsJson::Serving sv;
    sv.slab = true; sv.maxBatch = 16; sv.maxContext = 32768; sv.kvDtype = "fp16";
    sv.kvBytesPerToken = 102400;
    in.serving = sv;
    in.env = {{"MIMIRMIND_CUBLAS", "1"}};
    auto j = srv::ModelSettingsJson::build(in);
    EXPECT_EQ(j["context"]["engine_max_tokens"].get<int>(), 32768);
    EXPECT_EQ(j["context"]["trained_tokens"].get<int>(), 262144);
    EXPECT_EQ(j["serving"]["substrate"].get<std::string>(), std::string{"slab"});
    EXPECT_EQ(j["serving"]["kv_dtype"].get<std::string>(), std::string{"fp16"});
    EXPECT_FALSE(j["serving"].contains("kv_block_size"));
    EXPECT_EQ(j["chat"]["tool_call_parser"].get<std::string>(), std::string{"auto"});
    EXPECT_TRUE(j["chat"]["template_uses_think"].is_null());
    EXPECT_EQ(j["env"][0]["name"].get<std::string>(), std::string{"MIMIRMIND_CUBLAS"});
    in.serving.reset();
    j = srv::ModelSettingsJson::build(in);
    EXPECT_TRUE(j["serving"].is_null());

    EXPECT_TRUE(srv::ModelSettingsJson::looksSecret("MIMIRMIND_API_KEY"));
    EXPECT_TRUE(srv::ModelSettingsJson::looksSecret("MIMIRMIND_hf_token"));
    EXPECT_TRUE(srv::ModelSettingsJson::looksSecret("MIMIRMIND_ADMIN_PASSWORD"));
    EXPECT_FALSE(srv::ModelSettingsJson::looksSecret("MIMIRMIND_SLAB_KV_FP16"));
    ::setenv("MIMIRMIND_TEST_SECRET_X", "s", 1);
    ::setenv("MIMIRMIND_TEST_FLAG_X", "7", 1);
    bool sawFlag = false, sawSecret = false;
    for (const auto& [k, v] : srv::ModelSettingsJson::collectEnvFlags()) {
        if (k == "MIMIRMIND_TEST_FLAG_X" && v == "7") sawFlag = true;
        if (k == "MIMIRMIND_TEST_SECRET_X") sawSecret = true;
    }
    EXPECT_TRUE(sawFlag);
    EXPECT_FALSE(sawSecret);
}

TEST(log_ring_tail_follow_and_truncation) {
    namespace lg = mimirmind::core::log;
    lg::LogRing ring{4, 0};   // always recording (live-only behaviour: next test)
    auto p = ring.since(0, 10);
    EXPECT_TRUE(p.lines.empty());
    EXPECT_EQ(p.next, 0u);
    for (int i = 1; i <= 3; ++i) ring.append("l" + std::to_string(i), 'e', i);
    p = ring.since(0, 2);                                  // tail
    EXPECT_EQ(p.lines.size(), 2u);
    EXPECT_EQ(p.lines[0].text, std::string{"l2"});
    EXPECT_EQ(p.next, 3u);
    p = ring.since(3, 10);                                 // nothing new
    EXPECT_TRUE(p.lines.empty());
    EXPECT_EQ(p.next, 3u);
    for (int i = 4; i <= 9; ++i) ring.append("l" + std::to_string(i), 'o', i);
    p = ring.since(3, 10);                                 // 4,5 fell out (capacity 4)
    EXPECT_TRUE(p.truncated);
    EXPECT_EQ(p.lines.front().seq, 6u);
    EXPECT_EQ(p.lines.back().seq, 9u);
    p = ring.since(7, 1);                                  // paging
    EXPECT_EQ(p.lines.size(), 1u);
    EXPECT_EQ(p.lines[0].seq, 8u);
    EXPECT_EQ(p.next, 8u);
}

TEST(stream_capture_tees_fd_into_ring) {
    namespace lg = mimirmind::core::log;
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("mm_cap_" + std::to_string(::getpid()) + ".txt")).string();
    const int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC, 0600);
    auto ring = std::make_shared<lg::LogRing>(100, 0);
    {
        lg::StreamCapture cap{fd, 'e', ring};
        EXPECT_TRUE(cap.active());
        const std::string data = "first line\r\nsecond\n\npartial";
        EXPECT_EQ(::write(fd, data.data(), data.size()), static_cast<ssize_t>(data.size()));
    }   // restores fd, drains
    const std::string again = "\nafter\n";
    EXPECT_EQ(::write(fd, again.data(), again.size()), static_cast<ssize_t>(again.size()));
    ::close(fd);
    std::ifstream in(path, std::ios::binary);
    const std::string file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    EXPECT_EQ(file, std::string{"first line\r\nsecond\n\npartial\nafter\n"});   // target saw everything unchanged
    const auto p = ring->since(0, 100);
    EXPECT_EQ(p.lines.size(), 4u);   // after restore nothing more is captured
    EXPECT_EQ(p.lines[0].text, std::string{"first line"});
    EXPECT_EQ(p.lines[1].text, std::string{"second"});
    EXPECT_EQ(p.lines[2].text, std::string{""});
    EXPECT_EQ(p.lines[3].text, std::string{"partial"});
    std::filesystem::remove(path);
}

TEST(admin_logs_handler_engine_and_hugin) {
    auto ring = std::make_shared<mimirmind::core::log::LogRing>(10, 0);
    ring->append("boot", 'o', 1);
    ring->append("[WARN ] x", 'e', 2);
    nlohmann::json lastArgs;
    bool busy = false;
    srv::AdminLogsHandler h{ring, true, [&](const std::string& tool, const nlohmann::json& a)
        -> std::expected<nlohmann::json, HE> {
        lastArgs = a;
        if (busy) return std::unexpected(HE{HK::Busy, "trace running"});
        EXPECT_EQ(tool, std::string{"logs"});
        return nlohmann::json{{"lines", nlohmann::json::array()}, {"next", 7}};
    }};
    auto r = h.get("", "", "");
    EXPECT_EQ(r.status, 200);
    EXPECT_EQ(r.body["lines"].size(), 2u);
    EXPECT_EQ(r.body["lines"][0]["stream"].get<std::string>(), std::string{"stdout"});
    EXPECT_EQ(r.body["next"].get<int>(), 2);
    EXPECT_EQ(h.get("engine", "2", "10").body["lines"].size(), 0u);
    EXPECT_EQ(h.get("engine", "x", "").status, 400);
    EXPECT_EQ(h.get("engine", "", "0").status, 400);
    EXPECT_EQ(h.get("engine", "", "5000").status, 400);
    EXPECT_EQ(h.get("other", "", "").status, 400);
    r = h.get("hugin", "5", "50");
    EXPECT_EQ(r.status, 200);
    EXPECT_EQ(r.body["source"].get<std::string>(), std::string{"hugin"});
    EXPECT_EQ(lastArgs["after"].get<int>(), 5);
    EXPECT_EQ(lastArgs["limit"].get<int>(), 50);
    busy = true;
    EXPECT_EQ(h.get("hugin", "", "").status, 409);
    srv::AdminLogsHandler off{nullptr, false, [](const std::string&, const nlohmann::json&)
        -> std::expected<nlohmann::json, HE> { return nlohmann::json::object(); }};
    EXPECT_TRUE(!off.get("engine", "", "").body["enabled"].get<bool>());
    EXPECT_EQ(off.get("hugin", "", "").status, 503);
}


TEST(log_ring_records_only_while_watched) {
    namespace lg = mimirmind::core::log;
    std::int64_t now = 1'000'000;
    lg::LogRing ring{100, 15000, [&] { return now; }};
    ring.append("nobody watches", 'e', now);
    EXPECT_EQ(ring.size(), 0u);                 // dropped, nothing kept
    EXPECT_TRUE(ring.since(0, 10).lines.empty());   // opening the view starts empty
    EXPECT_TRUE(ring.watched());
    ring.append("live 1", 'e', now);
    now += 10'000;
    ring.append("live 2", 'e', now);
    auto p = ring.since(0, 10);
    EXPECT_EQ(p.lines.size(), 2u);
    now += 16'000;                              // reader gone longer than the window
    EXPECT_TRUE(!ring.watched());
    ring.append("dropped", 'e', now);
    EXPECT_EQ(ring.size(), 0u);                 // buffer freed
    p = ring.since(p.next, 10);                 // reader back: only new lines
    ring.append("live 3", 'e', now);
    p = ring.since(p.next, 10);
    EXPECT_EQ(p.lines.size(), 1u);
    EXPECT_EQ(p.lines[0].text, std::string{"live 3"});
}

// 8.25.8 — tool-call ids are unique across calls (agent clients key tool_use
// blocks by id; a per-response "call_0" made Claude Code drop later turns).
TEST(tool_call_ids_are_unique_and_openai_shaped) {
    std::unordered_set<std::string> seen;
    for (int i = 0; i < 10000; ++i) {
        const std::string id = mimirmind::server::makeToolCallId();
        EXPECT_EQ(id.size(), std::size_t{5 + 24});
        EXPECT_TRUE(id.rfind("call_", 0) == 0);
        EXPECT_TRUE(seen.insert(id).second);
    }
    EXPECT_TRUE(mimirmind::server::makeRequestId().rfind("chatcmpl-", 0) == 0);
}

int main() { return mm::test::run(); }
