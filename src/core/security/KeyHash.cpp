// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "core/security/KeyHash.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <array>

namespace mimirmind::core::security {

std::string KeyHash::sha256Hex(std::string_view secret) {
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int len = 0;
    if (EVP_Digest(secret.data(), secret.size(), digest.data(), &len,
                   EVP_sha256(), nullptr) != 1) {
        return {};
    }
    constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(static_cast<std::size_t>(len) * 2);
    for (unsigned int i = 0; i < len; ++i) {
        out.push_back(kHex[digest[i] >> 4]);
        out.push_back(kHex[digest[i] & 0x0F]);
    }
    return out;
}

std::string KeyHash::idFromHash(std::string_view hashHex) {
    return "k" + std::string{hashHex.substr(0, 12)};
}

std::string KeyHash::displayPrefix(std::string_view secret) {
    constexpr std::string_view kPrefix = "sk-mimir-";
    constexpr std::size_t      kShown  = 4;
    if (secret.starts_with(kPrefix) && secret.size() > kPrefix.size() + kShown) {
        return std::string{secret.substr(0, kPrefix.size() + kShown)} + "…";
    }
    return std::string{secret.substr(0, std::min(kShown, secret.size()))} + "…";
}

} // namespace mimirmind::core::security
