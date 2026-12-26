// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling
//
// Roadmap 5.34.35 — serving KV-token budget (KvTokenBudget). Pure CPU:
//   cmake --build build --target kv_token_budget_tests &&
//   build/kv_token_budget_tests

#include "TestFramework.hpp"

#include "runtime/serving/KvTokenBudget.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace {

using ::mimirmind::runtime::serving::KvTokenBudget;

TEST(kv_budget_disabled_never_plans) {
    KvTokenBudget b(4, 0);
    const std::array<std::uint8_t, 4> free{1, 1, 1, 1};
    EXPECT_TRUE(!b.enabled());
    EXPECT_EQ(b.plan(10, free).slot, KvTokenBudget::kNoSlot);
}

TEST(kv_budget_admits_until_full_then_waits) {
    KvTokenBudget b(4, 100);
    std::array<std::uint8_t, 4> free{1, 1, 1, 1};
    auto p = b.plan(40, free);
    EXPECT_EQ(p.slot, std::size_t{0});
    b.onAdmit(0, 40); free[0] = 0;
    p = b.plan(40, free);
    EXPECT_EQ(p.slot, std::size_t{1});
    b.onAdmit(1, 40); free[1] = 0;
    EXPECT_EQ(b.committed(), std::size_t{80});
    p = b.plan(40, free);                       // 80 + 40 > 100
    EXPECT_EQ(p.slot, KvTokenBudget::kNoSlot);
    p = b.plan(20, free);                       // 80 + 20 == 100 fits
    EXPECT_EQ(p.slot, std::size_t{2});
}

TEST(kv_budget_end_keeps_touched_pages_as_high_water) {
    KvTokenBudget b(2, 100);
    b.onAdmit(0, 60);
    b.onEnd(0, 25);                             // wrote 25 of 60 reserved rows
    EXPECT_EQ(b.highWater(0), std::size_t{25});
    EXPECT_EQ(b.committed(), std::size_t{25});
    b.onAdmit(0, 10);                           // covered by the high-water
    EXPECT_EQ(b.committed(), std::size_t{25});
    b.onEnd(0, 10);
    EXPECT_EQ(b.highWater(0), std::size_t{25}); // never shrinks on its own
}

TEST(kv_budget_prefers_covering_slot) {
    KvTokenBudget b(3, 1000);
    b.onAdmit(0, 50);  b.onEnd(0, 50);
    b.onAdmit(1, 300); b.onEnd(1, 300);
    b.onAdmit(2, 120); b.onEnd(2, 120);
    const std::array<std::uint8_t, 3> free{1, 1, 1};
    EXPECT_EQ(b.plan(100, free).slot, std::size_t{2});   // tightest cover (120)
    EXPECT_EQ(b.plan(500, free).slot, std::size_t{1});   // largest partial (300)
    EXPECT_EQ(b.plan(10, free).slot, std::size_t{0});    // tightest cover (50)
}

TEST(kv_budget_reclaims_idle_slots_instead_of_deadlocking) {
    // Every slot is idle but its pages fill the budget: without reclaim the
    // request would wait forever, since no running request can free anything.
    KvTokenBudget b(4, 100);
    for (std::size_t i = 0; i < 4; ++i) { b.onAdmit(i, 25); b.onEnd(i, 25); }
    const std::array<std::uint8_t, 4> free{1, 1, 1, 1};
    const auto p = b.plan(60, free);
    EXPECT_TRUE(p.slot != KvTokenBudget::kNoSlot);
    // target keeps its 25 rows (+35); two others go: 100 + 35 - 50 = 85
    EXPECT_EQ(p.reclaim.size(), std::size_t{2});
    for (const std::size_t r : p.reclaim) {
        EXPECT_TRUE(r != p.slot);
    }
}

TEST(kv_budget_waits_when_running_requests_hold_it) {
    KvTokenBudget b(3, 100);
    b.onAdmit(0, 90);                           // running, not reclaimable
    b.onAdmit(1, 5); b.onEnd(1, 5);             // idle, 5 rows
    const std::array<std::uint8_t, 3> free{0, 1, 1};
    const auto p = b.plan(20, free);            // 90 + 5 + 20 - 5 = 110 > 100
    EXPECT_EQ(p.slot, KvTokenBudget::kNoSlot);
    EXPECT_TRUE(p.reclaim.empty());
}

TEST(kv_budget_rejects_need_above_budget) {
    KvTokenBudget b(2, 100);
    const std::array<std::uint8_t, 2> free{1, 1};
    EXPECT_EQ(b.plan(101, free).slot, KvTokenBudget::kNoSlot);
}

TEST(kv_budget_reclaim_resets_high_water) {
    KvTokenBudget b(2, 100);
    b.onAdmit(1, 70); b.onEnd(1, 70);
    b.onReclaim(1);
    EXPECT_EQ(b.highWater(1), std::size_t{0});
    EXPECT_EQ(b.committed(), std::size_t{0});
}

// 5.34.15 — warm-slot admit: a resident slot's backed pages count once.
TEST(kv_budget_fits_on_warm_slot) {
    KvTokenBudget b(2, 100);
    b.onAdmit(0, 60); b.onEnd(0, 60);           // warm slot 0 holds 60 rows
    b.onAdmit(1, 30);                           // slot 1 running, 30 reserved
    EXPECT_EQ(b.committed(), std::size_t{90});
    EXPECT_TRUE(b.fitsOn(0, 60));               // covered by its own high-water
    EXPECT_TRUE(b.fitsOn(0, 70));               // 30 + 70 == 100
    EXPECT_TRUE(!b.fitsOn(0, 71));              // 30 + 71 > 100
    EXPECT_TRUE(!b.fitsOn(0, 101));             // above the whole budget
    EXPECT_TRUE(!b.fitsOn(5, 10));              // out of range
    KvTokenBudget off(2, 0);
    EXPECT_TRUE(off.fitsOn(0, 1000));           // disabled budget: always fits
}

// 5.34.15.2 — a cold admit never takes a warm conversation while cold free
// slots can hold it (even if their idle pages must be reclaimed first).
TEST(kv_budget_keep_warm_prefers_cold_slots) {
    KvTokenBudget b(4, 100);
    b.onAdmit(0, 30); b.onEnd(0, 30);           // warm, old
    b.onAdmit(1, 30); b.onEnd(1, 30);           // warm, fresh
    b.onAdmit(2, 30); b.onEnd(2, 30);           // cold free, idle pages
    const std::array<std::uint8_t, 4> cold{0, 0, 1, 1};
    const std::array<std::size_t, 2> warm{0, 1};   // oldest first
    const auto p = b.planKeepingWarm(40, cold, warm);
    EXPECT_TRUE(p.slot == 2 || p.slot == 3);
    for (const std::size_t r : p.reclaim) {
        EXPECT_TRUE(r != 0 && r != 1);
    }
}

// 5.34.15.2 — when only warm slots are left, the least recently used one goes
// first; the freshest conversation keeps its KV.
TEST(kv_budget_keep_warm_gives_up_oldest_first) {
    KvTokenBudget b(3, 100);
    b.onAdmit(0, 45); b.onEnd(0, 45);           // warm, fresh
    b.onAdmit(1, 45); b.onEnd(1, 45);           // warm, old
    b.onAdmit(2, 5);                            // running
    const std::array<std::uint8_t, 3> cold{0, 0, 0};
    const std::array<std::size_t, 2> warm{1, 0};   // slot 1 is the oldest
    const auto p = b.planKeepingWarm(40, cold, warm);
    EXPECT_EQ(p.slot, std::size_t{1});
    for (const std::size_t r : p.reclaim) {
        EXPECT_TRUE(r != 0);
    }
    // Nothing fits even with all warm slots: wait.
    const auto none = b.planKeepingWarm(101, cold, warm);
    EXPECT_EQ(none.slot, KvTokenBudget::kNoSlot);
}

} // namespace

int main() {
    return mm::test::run();
}
