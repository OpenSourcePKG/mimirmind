// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling
//
// Roadmap 5.34.35 — KV-token budget for serving admission.
//
// On unified-memory devices (GB10) the per-slot serving KV is allocated as
// lazily-backed managed memory: every slot reserves maxContext rows, but a
// page only becomes physical when a kernel writes it, and it stays physical
// for as long as the buffer lives. Sizing slots x maxContext to fit memory
// wastes most of it; oversizing it lets enough long chats exhaust the device.
//
// This class is the host-side policy that lets the batcher oversubscribe the
// reservation safely. It tracks, per slot, in TOKENS (rows):
//   * highWater — rows already backed by physical pages (survives the request);
//   * reserve   — rows the running request may still write (prompt + maxNew).
// The committed total is the sum over slots of max(highWater, reserve). A new
// request is admitted only if the committed total stays within the budget; if
// it does not, free slots can be reclaimed (the caller frees and re-creates
// their KV buffers, which returns the pages) before the request has to wait.
//
// Pure host, STL only, header-only — unit-tested on a bare host like
// GdnPrefixIndex. It never touches device memory; the batcher does.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace mimirmind::runtime::serving {

class KvTokenBudget {
public:
    static constexpr std::size_t kNoSlot = std::numeric_limits<std::size_t>::max();

    KvTokenBudget() = default;

    /// `budgetTokens` == 0 disables the budget (every query admits, plan()
    /// is never consulted by the batcher).
    KvTokenBudget(std::size_t nSlots, std::size_t budgetTokens)
        : _budget(budgetTokens), _slots(nSlots) {}

    [[nodiscard]] bool        enabled()      const noexcept { return _budget > 0; }
    [[nodiscard]] std::size_t budgetTokens() const noexcept { return _budget; }

    /// Sum over slots of max(highWater, reserve).
    [[nodiscard]] std::size_t committed() const noexcept {
        std::size_t sum = 0;
        for (const auto& s : _slots) {
            sum += std::max(s.highWater, s.reserve);
        }
        return sum;
    }

    [[nodiscard]] std::size_t highWater(std::size_t slot) const noexcept {
        return slot < _slots.size() ? _slots[slot].highWater : 0;
    }

    struct Plan {
        std::size_t              slot{kNoSlot};   // kNoSlot = must wait
        std::vector<std::size_t> reclaim;         // free slots to release first
    };

    /// Where can a request that writes up to `need` rows go? `isFree[i]` marks
    /// (non-zero) the slots that may take it. Picks the free slot that costs the least new
    /// memory: the smallest high-water that already covers `need`, else the
    /// largest high-water. If the committed total would exceed the budget,
    /// reclaims other free slots (largest high-water first) until it fits.
    /// Returns kNoSlot when even that is not enough — the running requests hold
    /// the budget and the caller waits for one of them to finish.
    [[nodiscard]] Plan plan(std::size_t need, std::span<const std::uint8_t> isFree) const {
        Plan p;
        if (!enabled() || need > _budget) {
            return p;
        }
        std::size_t best = kNoSlot;
        for (std::size_t i = 0; i < _slots.size() && i < isFree.size(); ++i) {
            if (!isFree[i]) continue;
            if (best == kNoSlot) { best = i; continue; }
            const std::size_t hb = _slots[best].highWater;
            const std::size_t hi = _slots[i].highWater;
            const bool coversBest = hb >= need;
            const bool coversI    = hi >= need;
            if (coversI && (!coversBest || hi < hb)) {
                best = i;        // tighter covering fit
            } else if (!coversI && !coversBest && hi > hb) {
                best = i;        // largest partial fit = smallest increase
            }
        }
        if (best == kNoSlot) {
            return p;            // no free slot
        }
        const std::size_t hwBest = _slots[best].highWater;
        const std::size_t inc    = need > hwBest ? need - hwBest : 0;
        std::size_t total = committed() + inc;
        if (total > _budget) {
            std::vector<std::size_t> others;
            for (std::size_t i = 0; i < _slots.size() && i < isFree.size(); ++i) {
                if (isFree[i] && i != best && _slots[i].highWater > 0) {
                    others.push_back(i);
                }
            }
            std::sort(others.begin(), others.end(), [this](std::size_t a, std::size_t b) {
                return _slots[a].highWater > _slots[b].highWater;
            });
            for (const std::size_t r : others) {
                if (total <= _budget) break;
                total -= _slots[r].highWater;   // free slot: reserve is 0
                p.reclaim.push_back(r);
            }
            if (total > _budget) {
                p.reclaim.clear();
                return p;        // must wait for a running request
            }
        }
        p.slot = best;
        return p;
    }

    /// 5.34.15.2 — plan() that keeps warm conversations. `isColdFree` marks the
    /// free slots that hold no reusable conversation; `residentsOldestFirst`
    /// lists the free warm-resident slots, least recently used first. The cold
    /// slots are tried alone first (reclaiming their idle pages is free); only
    /// when that cannot fit are warm slots drawn in, one at a time and oldest
    /// first, so the most recent conversations are the last to lose their KV.
    [[nodiscard]] Plan planKeepingWarm(std::size_t need,
                                       std::span<const std::uint8_t> isColdFree,
                                       std::span<const std::size_t> residentsOldestFirst) const {
        Plan p = plan(need, isColdFree);
        if (p.slot != kNoSlot || residentsOldestFirst.empty()) {
            return p;
        }
        std::vector<std::uint8_t> free(_slots.size(), 0);
        for (std::size_t i = 0; i < free.size() && i < isColdFree.size(); ++i) {
            free[i] = isColdFree[i];
        }
        for (const std::size_t r : residentsOldestFirst) {
            if (r >= free.size()) {
                continue;
            }
            free[r] = 1;
            p = plan(need, free);
            if (p.slot != kNoSlot) {
                return p;
            }
        }
        return p;
    }

    /// 5.34.15 — would a request that writes up to `need` rows fit on the free
    /// `slot` (a warm-resident slot whose pages are already backed) without
    /// exceeding the budget? Disabled budget: always true.
    [[nodiscard]] bool fitsOn(std::size_t slot, std::size_t need) const noexcept {
        if (!enabled()) {
            return true;
        }
        if (slot >= _slots.size() || need > _budget) {
            return false;
        }
        const Slot&       s   = _slots[slot];
        const std::size_t cur = std::max(s.highWater, s.reserve);
        const std::size_t nxt = std::max(s.highWater, need);
        return committed() - cur + nxt <= _budget;
    }

    /// A request that writes up to `need` rows starts on `slot`.
    void onAdmit(std::size_t slot, std::size_t need) noexcept {
        if (slot < _slots.size()) {
            _slots[slot].reserve = need;
        }
    }

    /// The request on `slot` ended after writing `touched` rows (clipped to its
    /// reservation). The pages stay backed, so they become the high-water.
    void onEnd(std::size_t slot, std::size_t touched) noexcept {
        if (slot >= _slots.size()) return;
        Slot& s = _slots[slot];
        s.highWater = std::max(s.highWater, std::min(touched, s.reserve));
        s.reserve   = 0;
    }

    /// The caller freed and re-created the KV buffers of the free `slot`.
    void onReclaim(std::size_t slot) noexcept {
        if (slot < _slots.size()) {
            _slots[slot].highWater = 0;
        }
    }

private:
    struct Slot {
        std::size_t highWater{0};
        std::size_t reserve{0};
    };

    std::size_t       _budget{0};
    std::vector<Slot> _slots;
};

} // namespace mimirmind::runtime::serving
