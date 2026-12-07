// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

// Pure-CPU tests for the runtime-mutable API key store (roadmap 8.34.2).
// Run via:  cmake --build build --target security_tests && build/security_tests

#include "TestFramework.hpp"

#include "core/security/ApiKeyStore.hpp"
#include "core/security/KeyHash.hpp"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#define EXPECT_FALSE(c) EXPECT_TRUE(!(c))

namespace sec = mimirmind::core::security;
namespace fs  = std::filesystem;

namespace {

/// Per-test scratch dir under the system temp dir, removed on scope exit.
class TempDir {
public:
    TempDir() {
        _path = fs::temp_directory_path() /
                ("mm_sec_" + std::to_string(::getpid()) + "_" + std::to_string(_counter++));
        fs::create_directories(_path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(_path, ec);
    }
    [[nodiscard]] std::string file(const std::string& name) const { return (_path / name).string(); }

private:
    static inline int _counter = 0;
    fs::path          _path;
};

void writeText(const std::string& path, const std::string& text) {
    std::ofstream out{path, std::ios::trunc};
    out << text;
}

} // namespace

TEST(sha256_known_vector) {
    EXPECT_EQ(sec::KeyHash::sha256Hex("abc"),
              std::string{"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"});
    EXPECT_EQ(sec::KeyHash::idFromHash("ba7816bf8f01cfea"), std::string{"kba7816bf8f01"});
}

TEST(display_prefix_hides_secret) {
    EXPECT_EQ(sec::KeyHash::displayPrefix("sk-mimir-AbCdEfGhIj"), std::string{"sk-mimir-AbCd…"});
    EXPECT_EQ(sec::KeyHash::displayPrefix("operatorsecret"), std::string{"oper…"});
}

TEST(parse_entry_grammar) {
    auto bare = sec::ApiKeyStore::parseEntry("tok123", "config");
    EXPECT_TRUE(bare.has_value());
    EXPECT_EQ(bare->name, std::string{"config"});
    EXPECT_EQ(bare->tenantId, std::string{"default"});

    auto full = sec::ApiKeyStore::parseEntry("ops:tok:team-a:admin", "x");
    EXPECT_EQ(full->name, std::string{"ops"});
    EXPECT_EQ(full->secret, std::string{"tok"});
    EXPECT_EQ(full->tenantId, std::string{"team-a"});
    EXPECT_TRUE(full->isAdmin);

    auto noTenant = sec::ApiKeyStore::parseEntry("bob:tok", "x");
    EXPECT_EQ(noTenant->tenantId, std::string{"bob"});
    EXPECT_FALSE(noTenant->isAdmin);

    EXPECT_FALSE(sec::ApiKeyStore::parseEntry("bob:", "x").has_value());
}

TEST(create_match_revoke_without_restart) {
    sec::ApiKeyStore store;   // memory only
    auto created = store.create("alice", "", false);
    EXPECT_TRUE(created.has_value());
    EXPECT_EQ(created->key.tenantId, std::string{"alice"});
    EXPECT_TRUE(created->secret.starts_with("sk-mimir-"));

    auto hit = store.match(created->secret);
    EXPECT_TRUE(hit.has_value());
    EXPECT_EQ(hit->id, created->key.id);
    EXPECT_FALSE(store.match("sk-mimir-wrong").has_value());
    EXPECT_FALSE(store.match("").has_value());

    auto revoked = store.update(created->key.id, {.status = sec::ApiKeyStatus::Revoked});
    EXPECT_TRUE(revoked.has_value());
    EXPECT_TRUE(revoked->revokedAt > 0);
    EXPECT_FALSE(store.match(created->secret).has_value());

    auto again = store.update(created->key.id, {.status = sec::ApiKeyStatus::Active});
    EXPECT_TRUE(again.has_value());
    EXPECT_TRUE(store.match(created->secret).has_value());
}

TEST(expired_key_does_not_match) {
    std::int64_t now = 1000;
    sec::ApiKeyStore store{{}, [&now] { return now; }};
    auto created = store.create("temp", "", false, 2000);
    EXPECT_TRUE(created.has_value());
    EXPECT_TRUE(store.match(created->secret).has_value());
    now = 2000;
    EXPECT_FALSE(store.match(created->secret).has_value());

    // Expiry in the past is rejected at creation.
    EXPECT_FALSE(store.create("late", "", false, 1500).has_value());
}

TEST(pinned_config_keys_are_read_only) {
    sec::ApiKeyStore store;
    store.addPinned({"cfg", "pinned-secret", "default", true});
    auto list = store.list();
    EXPECT_EQ(list.size(), std::size_t{1});
    EXPECT_TRUE(list[0].pinned());
    EXPECT_TRUE(store.match("pinned-secret").has_value());

    auto r = store.update(list[0].id, {.status = sec::ApiKeyStatus::Revoked});
    EXPECT_FALSE(r.has_value());
    EXPECT_TRUE(r.error() == sec::KeyStoreError::Pinned);
    EXPECT_TRUE(store.remove(list[0].id).error() == sec::KeyStoreError::Pinned);
}

TEST(last_admin_cannot_be_revoked) {
    sec::ApiKeyStore store;
    auto admin = store.create("root", "", true);
    auto user  = store.create("user", "", false);

    auto r = store.update(admin->key.id, {.status = sec::ApiKeyStatus::Revoked});
    EXPECT_TRUE(r.error() == sec::KeyStoreError::LastAdmin);
    EXPECT_TRUE(store.match(admin->secret).has_value());

    // Expiring it now is the same as revoking it.
    auto e = store.update(admin->key.id, {.expiresAt = 1});
    EXPECT_TRUE(e.error() == sec::KeyStoreError::LastAdmin);

    // With a second admin the first one can go.
    auto admin2 = store.create("root2", "", true);
    EXPECT_TRUE(store.update(admin->key.id, {.status = sec::ApiKeyStatus::Revoked}).has_value());
    EXPECT_TRUE(store.update(user->key.id, {.status = sec::ApiKeyStatus::Revoked}).has_value());
    (void)admin2;
}

TEST(delete_requires_revoked_and_hides_key) {
    sec::ApiKeyStore store;
    auto k = store.create("gone", "", false);
    EXPECT_TRUE(store.remove(k->key.id).error() == sec::KeyStoreError::NotRevoked);
    EXPECT_TRUE(store.update(k->key.id, {.status = sec::ApiKeyStatus::Revoked}).has_value());
    EXPECT_TRUE(store.remove(k->key.id).has_value());
    EXPECT_FALSE(store.find(k->key.id).has_value());
    EXPECT_EQ(store.list().size(), std::size_t{0});
    EXPECT_TRUE(store.remove(k->key.id).error() == sec::KeyStoreError::NotFound);
}

TEST(invalid_labels_rejected) {
    sec::ApiKeyStore store;
    EXPECT_TRUE(store.create("", "", false).error() == sec::KeyStoreError::InvalidArgument);
    EXPECT_TRUE(store.create("a:b", "", false).error() == sec::KeyStoreError::InvalidArgument);
    EXPECT_TRUE(store.create("ok", "bad\ntenant", false).error() == sec::KeyStoreError::InvalidArgument);
    EXPECT_TRUE(store.create(std::string(65, 'x'), "", false).error() == sec::KeyStoreError::InvalidArgument);
}

TEST(persist_roundtrip_hash_only_and_0600) {
    TempDir dir;
    const std::string path = dir.file("keys.json");
    std::string secret;
    std::string id;
    {
        sec::ApiKeyStore store{path};
        EXPECT_TRUE(store.loadStore());
        store.addPinned({"cfg", "config-secret", "default", true});
        auto k = store.create("svc", "team", false);
        secret = k->secret;
        id     = k->key.id;
    }

    std::ifstream in{path};
    const std::string body{std::istreambuf_iterator<char>{in}, {}};
    EXPECT_TRUE(body.find(secret) == std::string::npos);          // never plaintext
    EXPECT_TRUE(body.find("config-secret") == std::string::npos);
    EXPECT_TRUE(body.find(sec::KeyHash::sha256Hex(secret)) != std::string::npos);
    EXPECT_TRUE(body.find("\"cfg\"") == std::string::npos);       // pinned keys not persisted

    struct stat st{};
    EXPECT_EQ(::stat(path.c_str(), &st), 0);
    EXPECT_EQ(st.st_mode & 0777, 0600u);

    sec::ApiKeyStore reloaded{path};
    EXPECT_TRUE(reloaded.loadStore());
    auto hit = reloaded.match(secret);
    EXPECT_TRUE(hit.has_value());
    EXPECT_EQ(hit->id, id);
    EXPECT_EQ(hit->tenantId, std::string{"team"});
}

TEST(legacy_keyfile_migrates_once_and_tombstone_blocks_resurrection) {
    TempDir dir;
    const std::string storePath = dir.file("keys.json");
    const std::string keyfile   = dir.file("keys.txt");
    writeText(keyfile, "# comment\nops:legacy-admin:ops:admin\nbob:legacy-bob\nbaretoken\n");

    std::string bobId;
    {
        sec::ApiKeyStore store{storePath};
        EXPECT_TRUE(store.loadStore());
        EXPECT_EQ(store.importLegacy(sec::ApiKeyStore::loadKeyFile(keyfile)), std::size_t{2});
        EXPECT_TRUE(store.match("legacy-admin")->isAdmin);
        bobId = store.match("legacy-bob")->id;
        EXPECT_FALSE(store.match("baretoken").has_value());   // bare lines need a name
        EXPECT_TRUE(store.update(bobId, {.status = sec::ApiKeyStatus::Revoked}).has_value());
        EXPECT_TRUE(store.remove(bobId).has_value());
    }
    {
        // Next boot: keyfile still lists bob, but the tombstone wins.
        sec::ApiKeyStore store{storePath};
        EXPECT_TRUE(store.loadStore());
        EXPECT_EQ(store.importLegacy(sec::ApiKeyStore::loadKeyFile(keyfile)), std::size_t{0});
        EXPECT_FALSE(store.match("legacy-bob").has_value());
        EXPECT_TRUE(store.match("legacy-admin").has_value());
    }
}

TEST(damaged_store_turns_read_only) {
    TempDir dir;
    const std::string path = dir.file("keys.json");
    writeText(path, "{ this is not json");
    sec::ApiKeyStore store{path};
    EXPECT_FALSE(store.loadStore());
    EXPECT_TRUE(store.readOnly());
    EXPECT_TRUE(store.create("x", "", true).error() == sec::KeyStoreError::ReadOnly);

    std::ifstream in{path};
    const std::string body{std::istreambuf_iterator<char>{in}, {}};
    EXPECT_EQ(body, std::string{"{ this is not json"});   // untouched
}

TEST(unwritable_store_rolls_back) {
    sec::ApiKeyStore store{"/nonexistent-dir-mm/keys.json"};
    EXPECT_TRUE(store.loadStore());
    auto r = store.create("x", "", false);
    EXPECT_TRUE(r.error() == sec::KeyStoreError::PersistFailed);
    EXPECT_EQ(store.list().size(), std::size_t{0});
}

TEST(concurrent_match_during_mutation) {
    sec::ApiKeyStore store;
    auto stable = store.create("stable", "", true);
    std::atomic<bool> stop{false};
    std::atomic<int>  misses{0};
    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i) {
        readers.emplace_back([&] {
            while (!stop.load()) {
                if (!store.match(stable->secret).has_value()) misses.fetch_add(1);
            }
        });
    }
    for (int i = 0; i < 200; ++i) {
        auto k = store.create("churn" + std::to_string(i), "", false);
        (void)store.update(k->key.id, {.status = sec::ApiKeyStatus::Revoked});
        (void)store.remove(k->key.id);
    }
    stop = true;
    for (auto& t : readers) t.join();
    EXPECT_EQ(misses.load(), 0);
}

int main() { return mm::test::run(); }
