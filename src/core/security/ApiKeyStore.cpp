// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "core/security/ApiKeyStore.hpp"

#include "core/log/Log.hpp"
#include "core/security/ConstantTimeCompare.hpp"
#include "core/security/KeyHash.hpp"

#include <nlohmann/json.hpp>
#include <openssl/rand.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mimirmind::core::security {

namespace {

using json = nlohmann::json;

constexpr int kStoreVersion = 1;

/// base64url alphabet (RFC 4648 §5) — URL/filename safe, no padding.
constexpr char kB64Url[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

std::string base64UrlNoPad(const unsigned char* data, std::size_t len) {
    std::string out;
    out.reserve((len + 2) / 3 * 4);
    std::size_t i = 0;
    for (; i + 3 <= len; i += 3) {
        const std::uint32_t n = (static_cast<std::uint32_t>(data[i]) << 16) |
                                (static_cast<std::uint32_t>(data[i + 1]) << 8) |
                                static_cast<std::uint32_t>(data[i + 2]);
        out.push_back(kB64Url[(n >> 18) & 0x3F]);
        out.push_back(kB64Url[(n >> 12) & 0x3F]);
        out.push_back(kB64Url[(n >> 6) & 0x3F]);
        out.push_back(kB64Url[n & 0x3F]);
    }
    const std::size_t rem = len - i;
    if (rem == 1) {
        const std::uint32_t n = static_cast<std::uint32_t>(data[i]) << 16;
        out.push_back(kB64Url[(n >> 18) & 0x3F]);
        out.push_back(kB64Url[(n >> 12) & 0x3F]);
    } else if (rem == 2) {
        const std::uint32_t n = (static_cast<std::uint32_t>(data[i]) << 16) |
                                (static_cast<std::uint32_t>(data[i + 1]) << 8);
        out.push_back(kB64Url[(n >> 18) & 0x3F]);
        out.push_back(kB64Url[(n >> 12) & 0x3F]);
        out.push_back(kB64Url[(n >> 6) & 0x3F]);
    }
    return out;
}

json toJson(const ApiKey& k) {
    return json{
        {"id",            k.id},
        {"name",          k.name},
        {"keyHash",       k.keyHash},
        {"displayPrefix", k.displayPrefix},
        {"tenantId",      k.tenantId},
        {"role",          k.isAdmin ? "admin" : "user"},
        {"status",        toString(k.status)},
        {"createdAt",     k.createdAt},
        {"revokedAt",     k.revokedAt},
        {"expiresAt",     k.expiresAt},
    };
}

/// Throws nlohmann::json exceptions on a malformed entry; loadStore() turns
/// any of them into "store unreadable".
ApiKey fromJson(const json& j) {
    ApiKey k;
    k.id            = j.at("id").get<std::string>();
    k.name          = j.at("name").get<std::string>();
    k.keyHash       = j.at("keyHash").get<std::string>();
    k.displayPrefix = j.value("displayPrefix", std::string{});
    k.tenantId      = j.value("tenantId", k.name);
    k.isAdmin       = j.value("role", std::string{"user"}) == "admin";
    k.status        = apiKeyStatusFromString(j.value("status", std::string{"revoked"}));
    k.source        = ApiKeySource::Store;
    k.createdAt     = j.value("createdAt", std::int64_t{0});
    k.revokedAt     = j.value("revokedAt", std::int64_t{0});
    k.expiresAt     = j.value("expiresAt", std::int64_t{0});
    if (k.keyHash.size() != 64 || k.id.empty()) {
        throw std::runtime_error("invalid key entry");
    }
    return k;
}

} // namespace

const char* toString(KeyStoreError error) {
    switch (error) {
        case KeyStoreError::NotFound:        return "key not found";
        case KeyStoreError::Pinned:          return "key comes from the server config and is read-only";
        case KeyStoreError::LastAdmin:       return "change would leave no usable admin key";
        case KeyStoreError::NotRevoked:      return "only revoked keys can be deleted";
        case KeyStoreError::InvalidArgument: return "invalid argument";
        case KeyStoreError::PersistFailed:   return "key store could not be written";
        case KeyStoreError::ReadOnly:        return "key store is read-only (store file unreadable at boot)";
        case KeyStoreError::Crypto:          return "cryptographic failure";
    }
    return "unknown error";
}

ApiKeyStore::ApiKeyStore(std::string storePath, Clock clock)
    : _storePath{std::move(storePath)}, _clock{std::move(clock)} {}

std::int64_t ApiKeyStore::now() const {
    if (_clock) return _clock();
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

ApiKey ApiKeyStore::makeKey(const KeySecretEntry& entry, ApiKeySource source) const {
    ApiKey k;
    k.keyHash       = KeyHash::sha256Hex(entry.secret);
    k.id            = KeyHash::idFromHash(k.keyHash);
    k.displayPrefix = KeyHash::displayPrefix(entry.secret);
    k.name          = entry.name;
    k.tenantId      = entry.tenantId.empty() ? entry.name : entry.tenantId;
    k.isAdmin       = entry.isAdmin;
    k.source        = source;
    k.createdAt     = now();
    return k;
}

std::vector<ApiKey> ApiKeyStore::snapshot() const {
    std::shared_lock lock{_mutex};
    return _keys;
}

// ---- Boot ------------------------------------------------------------------

bool ApiKeyStore::loadStore() {
    if (_storePath.empty()) return true;
    std::error_code ec;
    if (!std::filesystem::exists(_storePath, ec)) return true;

    std::vector<ApiKey> loaded;
    try {
        std::ifstream in{_storePath};
        if (!in) throw std::runtime_error("cannot open");
        const json root = json::parse(in);
        if (root.value("version", 0) != kStoreVersion) {
            throw std::runtime_error("unsupported store version");
        }
        for (const json& j : root.at("keys")) {
            loaded.push_back(fromJson(j));
        }
    } catch (const std::exception& e) {
        _readOnly = true;
        MM_LOG_ERROR("server",
                     "ApiKeyStore: key store {} is unreadable ({}) — store is "
                     "READ-ONLY, its keys are not loaded; fix or remove the file",
                     _storePath, e.what());
        return false;
    }

    std::unique_lock lock{_mutex};
    for (ApiKey& k : loaded) _keys.push_back(std::move(k));
    return true;
}

void ApiKeyStore::addPinned(const KeySecretEntry& entry) {
    if (entry.secret.empty()) return;
    ApiKey k = makeKey(entry, ApiKeySource::Config);
    if (k.keyHash.empty()) return;
    std::unique_lock lock{_mutex};
    const bool known = std::any_of(_keys.begin(), _keys.end(),
                                   [&](const ApiKey& e) { return e.keyHash == k.keyHash; });
    if (!known) _keys.push_back(std::move(k));
}

std::size_t ApiKeyStore::importLegacy(const std::vector<KeySecretEntry>& entries) {
    std::lock_guard writeLock{_writeMutex};
    std::vector<ApiKey> next = snapshot();
    std::size_t imported = 0;
    for (const KeySecretEntry& e : entries) {
        if (e.secret.empty()) continue;
        ApiKey k = makeKey(e, ApiKeySource::Store);
        if (k.keyHash.empty()) continue;
        const bool known = std::any_of(next.begin(), next.end(),
                                       [&](const ApiKey& x) { return x.keyHash == k.keyHash; });
        if (known) continue;
        next.push_back(std::move(k));
        ++imported;
    }
    if (imported == 0) return 0;

    if (_readOnly || !persist(next)) {
        // Keep the legacy keys usable for this run even if they cannot be
        // migrated — refusing them would lock the operator out.
        MM_LOG_WARN("server",
                    "ApiKeyStore: could not migrate {} keyfile key(s) into {} — "
                    "serving them from memory for this run",
                    imported, _storePath);
    }
    std::unique_lock lock{_mutex};
    _keys = std::move(next);
    return imported;
}

// ---- Request path ----------------------------------------------------------

std::optional<ApiKey> ApiKeyStore::match(std::string_view token) const {
    if (token.empty()) return std::nullopt;
    const std::string hash = KeyHash::sha256Hex(token);
    if (hash.empty()) return std::nullopt;

    const std::int64_t t = now();
    std::shared_lock lock{_mutex};
    const ApiKey* hit = nullptr;
    // Walk every entry (no early return) so lookup time does not reveal
    // which slot — or whether any slot — matched.
    for (const ApiKey& k : _keys) {
        if (constantTimeEquals(hash, k.keyHash) && k.usableAt(t)) {
            hit = &k;
        }
    }
    if (hit == nullptr) return std::nullopt;
    return *hit;
}

// ---- Admin API -------------------------------------------------------------

std::vector<ApiKey> ApiKeyStore::list() const {
    std::vector<ApiKey> out;
    for (ApiKey& k : snapshot()) {
        if (k.status != ApiKeyStatus::Deleted) out.push_back(std::move(k));
    }
    std::stable_sort(out.begin(), out.end(), [](const ApiKey& a, const ApiKey& b) {
        if (a.pinned() != b.pinned()) return a.pinned();
        return a.createdAt < b.createdAt;
    });
    return out;
}

std::optional<ApiKey> ApiKeyStore::find(std::string_view id) const {
    std::shared_lock lock{_mutex};
    for (const ApiKey& k : _keys) {
        if (k.id == id && k.status != ApiKeyStatus::Deleted) return k;
    }
    return std::nullopt;
}

std::expected<CreatedKey, KeyStoreError>
ApiKeyStore::create(const std::string& name, const std::string& tenantId,
                    bool isAdmin, std::int64_t expiresAt) {
    if (!validLabel(name) || (!tenantId.empty() && !validLabel(tenantId)) || expiresAt < 0) {
        return std::unexpected{KeyStoreError::InvalidArgument};
    }
    if (expiresAt != 0 && expiresAt <= now()) {
        return std::unexpected{KeyStoreError::InvalidArgument};
    }

    CreatedKey created;
    created.secret = generateKey();
    if (created.secret.empty()) return std::unexpected{KeyStoreError::Crypto};

    created.key = makeKey({name, created.secret, tenantId, isAdmin}, ApiKeySource::Store);
    if (created.key.keyHash.empty()) return std::unexpected{KeyStoreError::Crypto};
    created.key.expiresAt = expiresAt;

    std::lock_guard writeLock{_writeMutex};
    std::vector<ApiKey> next = snapshot();
    next.push_back(created.key);
    if (auto r = commit(std::move(next)); !r) return std::unexpected{r.error()};
    return created;
}

std::expected<ApiKey, KeyStoreError>
ApiKeyStore::update(std::string_view id, const KeyUpdate& change) {
    if (change.name && !validLabel(*change.name)) {
        return std::unexpected{KeyStoreError::InvalidArgument};
    }
    if (change.status && *change.status == ApiKeyStatus::Deleted) {
        return std::unexpected{KeyStoreError::InvalidArgument};
    }
    if (change.expiresAt && *change.expiresAt < 0) {
        return std::unexpected{KeyStoreError::InvalidArgument};
    }

    std::lock_guard writeLock{_writeMutex};
    std::vector<ApiKey> next = snapshot();
    auto it = std::find_if(next.begin(), next.end(), [&](const ApiKey& k) {
        return k.id == id && k.status != ApiKeyStatus::Deleted;
    });
    if (it == next.end()) return std::unexpected{KeyStoreError::NotFound};
    if (it->pinned()) return std::unexpected{KeyStoreError::Pinned};

    const bool hadUsableAdmin = hasUsableAdmin(next);
    if (change.name) it->name = *change.name;
    if (change.expiresAt) it->expiresAt = *change.expiresAt;
    if (change.status && *change.status != it->status) {
        it->status    = *change.status;
        it->revokedAt = (it->status == ApiKeyStatus::Revoked) ? now() : 0;
    }
    if (hadUsableAdmin && !hasUsableAdmin(next)) {
        return std::unexpected{KeyStoreError::LastAdmin};
    }

    ApiKey result = *it;
    if (auto r = commit(std::move(next)); !r) return std::unexpected{r.error()};
    return result;
}

std::expected<void, KeyStoreError> ApiKeyStore::remove(std::string_view id) {
    std::lock_guard writeLock{_writeMutex};
    std::vector<ApiKey> next = snapshot();
    auto it = std::find_if(next.begin(), next.end(), [&](const ApiKey& k) {
        return k.id == id && k.status != ApiKeyStatus::Deleted;
    });
    if (it == next.end()) return std::unexpected{KeyStoreError::NotFound};
    if (it->pinned()) return std::unexpected{KeyStoreError::Pinned};
    if (it->status != ApiKeyStatus::Revoked) return std::unexpected{KeyStoreError::NotRevoked};

    // Tombstone: keep the hash so a legacy keyfile cannot resurrect it.
    it->status = ApiKeyStatus::Deleted;
    it->name.clear();
    it->tenantId.clear();
    it->displayPrefix.clear();
    return commit(std::move(next));
}

std::size_t ApiKeyStore::usableCount() const {
    const std::int64_t t = now();
    std::shared_lock lock{_mutex};
    return static_cast<std::size_t>(std::count_if(
        _keys.begin(), _keys.end(), [t](const ApiKey& k) { return k.usableAt(t); }));
}

bool ApiKeyStore::hasUsableAdmin(const std::vector<ApiKey>& keys) const {
    const std::int64_t t = now();
    return std::any_of(keys.begin(), keys.end(),
                       [t](const ApiKey& k) { return k.isAdmin && k.usableAt(t); });
}

std::expected<void, KeyStoreError> ApiKeyStore::commit(std::vector<ApiKey> next) {
    if (_readOnly) return std::unexpected{KeyStoreError::ReadOnly};
    if (!persist(next)) return std::unexpected{KeyStoreError::PersistFailed};
    std::unique_lock lock{_mutex};
    _keys = std::move(next);
    return {};
}

bool ApiKeyStore::persist(const std::vector<ApiKey>& keys) const {
    if (_storePath.empty()) return true;

    json arr = json::array();
    for (const ApiKey& k : keys) {
        if (k.source == ApiKeySource::Store) arr.push_back(toJson(k));
    }
    const std::string body =
        json{{"version", kStoreVersion}, {"keys", std::move(arr)}}.dump(2) + "\n";

    const std::string tmp = _storePath + ".tmp";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        MM_LOG_ERROR("server", "ApiKeyStore: cannot open {} for writing", tmp);
        return false;
    }
    // O_CREAT honours the mode only for new files — force 0600 for a stale tmp.
    (void)::fchmod(fd, 0600);
    std::size_t off = 0;
    bool ok = true;
    while (off < body.size()) {
        const ssize_t n = ::write(fd, body.data() + off, body.size() - off);
        if (n <= 0) { ok = false; break; }
        off += static_cast<std::size_t>(n);
    }
    ok = ok && ::fsync(fd) == 0;
    ok = (::close(fd) == 0) && ok;
    if (!ok) {
        MM_LOG_ERROR("server", "ApiKeyStore: write to {} failed", tmp);
        ::unlink(tmp.c_str());
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, _storePath, ec);
    if (ec) {
        MM_LOG_ERROR("server", "ApiKeyStore: rename {} -> {} failed ({})",
                     tmp, _storePath, ec.message());
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

// ---- Helpers ---------------------------------------------------------------

std::string ApiKeyStore::generateKey() {
    std::array<unsigned char, 32> raw{};
    if (RAND_bytes(raw.data(), static_cast<int>(raw.size())) != 1) {
        MM_LOG_ERROR("server", "ApiKeyStore: RAND_bytes failed — cannot generate key");
        return {};
    }
    return "sk-mimir-" + base64UrlNoPad(raw.data(), raw.size());
}

std::optional<KeySecretEntry> ApiKeyStore::parseEntry(std::string_view raw,
                                                      std::string_view defaultName) {
    KeySecretEntry e;
    const auto c1 = raw.find(':');
    if (c1 == std::string_view::npos) {
        e.name     = std::string{defaultName};
        e.secret   = std::string{raw};
        e.tenantId = "default";
    } else {
        e.name        = std::string{raw.substr(0, c1)};
        const auto c2 = raw.find(':', c1 + 1);
        if (c2 == std::string_view::npos) {
            e.secret = std::string{raw.substr(c1 + 1)};
        } else {
            e.secret      = std::string{raw.substr(c1 + 1, c2 - c1 - 1)};
            const auto c3 = raw.find(':', c2 + 1);
            if (c3 == std::string_view::npos) {
                e.tenantId = std::string{raw.substr(c2 + 1)};
            } else {
                e.tenantId = std::string{raw.substr(c2 + 1, c3 - c2 - 1)};
                e.isAdmin  = raw.substr(c3 + 1) == "admin";
            }
        }
        if (e.tenantId.empty()) e.tenantId = e.name;
    }
    if (e.secret.empty()) return std::nullopt;
    return e;
}

std::vector<KeySecretEntry> ApiKeyStore::loadKeyFile(const std::string& path) {
    std::vector<KeySecretEntry> out;
    std::ifstream in{path};
    if (!in) return out;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        // Keyfile lines always carry a name — a bare token is not accepted.
        if (line.find(':') == std::string::npos) continue;
        if (auto e = parseEntry(line, {}); e.has_value()) out.push_back(std::move(*e));
    }
    return out;
}

bool ApiKeyStore::validLabel(std::string_view label) {
    if (label.empty() || label.size() > 64) return false;
    return std::none_of(label.begin(), label.end(), [](char c) {
        const auto u = static_cast<unsigned char>(c);
        return u < 0x20 || u == 0x7F || c == ':';
    });
}

} // namespace mimirmind::core::security
