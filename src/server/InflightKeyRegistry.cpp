// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "server/InflightKeyRegistry.hpp"

#include <algorithm>

namespace mimirmind::server {

InflightKeyRegistry::Ticket::~Ticket() {
    if (_registry != nullptr && !_keyId.empty()) {
        _registry->leave(_keyId, _abort.get());
    }
}

std::shared_ptr<InflightKeyRegistry::Ticket> InflightKeyRegistry::enter(std::string keyId) {
    auto abort = std::make_shared<RequestAbort>();
    if (!keyId.empty()) {
        std::lock_guard lock{_mutex};
        _byKey[keyId].push_back(abort);
    }
    return std::make_shared<Ticket>(this, std::move(keyId), std::move(abort));
}

std::size_t InflightKeyRegistry::abortKey(std::string_view keyId) {
    std::vector<std::shared_ptr<RequestAbort>> targets;
    {
        std::lock_guard lock{_mutex};
        const auto it = _byKey.find(std::string{keyId});
        if (it == _byKey.end()) return 0;
        targets = it->second;
    }
    // Signal outside the lock: hooks call into the batcher.
    for (auto& a : targets) a->abort();
    return targets.size();
}

std::size_t InflightKeyRegistry::inflightForKey(std::string_view keyId) const {
    std::lock_guard lock{_mutex};
    const auto it = _byKey.find(std::string{keyId});
    return it == _byKey.end() ? 0 : it->second.size();
}

void InflightKeyRegistry::leave(const std::string& keyId, const RequestAbort* abort) {
    std::lock_guard lock{_mutex};
    const auto it = _byKey.find(keyId);
    if (it == _byKey.end()) return;
    auto& vec = it->second;
    vec.erase(std::remove_if(vec.begin(), vec.end(),
                             [abort](const auto& p) { return p.get() == abort; }),
              vec.end());
    if (vec.empty()) _byKey.erase(it);
}

} // namespace mimirmind::server
