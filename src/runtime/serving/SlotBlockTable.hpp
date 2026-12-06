// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "runtime/serving/PagedKvBlockAllocator.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace mimirmind::runtime::serving {

/**
 * 5.21.29 — per-slot block tables of the serving paged KV pool.
 *
 * Maps (slot, position) to a physical block of `PagedKvPool` and keeps the
 * host copy of the kernel-facing table `[maxSlots, blocksPerSeq]` (int32,
 * row = slot) plus which rows changed since the last upload.
 *
 *  - **Static** (historical layout): slot s owns blocks
 *    [s*blocksPerSeq, (s+1)*blocksPerSeq), the table is the identity and
 *    never changes. The pool must hold `maxSlots*blocksPerSeq + 1` blocks.
 *  - **Shared** (vLLM-style): blocks come from one `PagedKvBlockAllocator`
 *    on demand (`reserve`) and go back on `release`. The pool can be smaller
 *    than maxSlots x maxContext; `reserve` fails when it runs out.
 *
 * In both modes one block is a **scratch** block: idle-hole dummy rows of a
 * batched step write their K/V there instead of into a real slot's block 0
 * (which may belong to a warm-resident slot), and unreserved table entries
 * point at it so a kernel that reads past the reserved range stays in bounds.
 *
 * Not thread-safe: the serving loop owns it (single worker thread).
 */
class SlotBlockTable {
public:
    enum class Mode { Static, Shared };

    /// Pool size (blocks) a static table needs: every slot's full run + scratch.
    [[nodiscard]] static std::size_t staticPoolBlocks(std::size_t maxSlots,
                                                      std::size_t blocksPerSeq) noexcept {
        return maxSlots * blocksPerSeq + 1;
    }

    /// `numBlocks` = physical blocks of the pool (scratch included). Static
    /// mode requires `numBlocks >= staticPoolBlocks(...)`; shared mode at least
    /// one block besides scratch. Throws std::invalid_argument otherwise.
    SlotBlockTable(Mode mode, std::size_t maxSlots, std::size_t blocksPerSeq,
                   std::size_t blockSize, std::size_t numBlocks);

    SlotBlockTable(const SlotBlockTable&)            = delete;
    SlotBlockTable& operator=(const SlotBlockTable&) = delete;

    [[nodiscard]] Mode          mode()         const noexcept { return _mode; }
    [[nodiscard]] bool          shared()       const noexcept { return _mode == Mode::Shared; }
    [[nodiscard]] std::size_t   maxSlots()     const noexcept { return _maxSlots; }
    [[nodiscard]] std::size_t   blocksPerSeq() const noexcept { return _blocksPerSeq; }
    [[nodiscard]] std::size_t   blockSize()    const noexcept { return _blockSize; }
    [[nodiscard]] std::size_t   numBlocks()    const noexcept { return _numBlocks; }
    [[nodiscard]] std::uint32_t scratchBlock() const noexcept { return _scratch; }

    /// Blocks a slot needs to hold `nTok` positions.
    [[nodiscard]] std::size_t blocksFor(std::size_t nTok) const noexcept {
        return (nTok + _blockSize - 1) / _blockSize;
    }

    /// Make slot `slot` able to hold positions [0, nTok). Shared: allocates the
    /// missing blocks, all or nothing (false and no change when the pool cannot
    /// cover them). Static: true iff nTok fits the slot's run.
    [[nodiscard]] bool reserve(std::size_t slot, std::size_t nTok);

    /// Shared: return all of the slot's blocks to the pool and point its row at
    /// scratch. Static: no-op.
    void release(std::size_t slot) { trim(slot, 0); }

    /// Shared: keep only the blocks covering positions [0, nTok) and return the
    /// rest to the pool (a warm-resident slot keeps just its prefix). Static: no-op.
    void trim(std::size_t slot, std::size_t nTok);

    /// Shared: exchange the block rows of slots `a` and `b` (no KV is copied —
    /// the blocks change owner). False in static mode, where a row is tied to
    /// its slot's physical run.
    [[nodiscard]] bool swapRows(std::size_t a, std::size_t b);

    /// Positions [0, reservedTokens) of `slot` are backed by blocks.
    [[nodiscard]] std::size_t reservedTokens(std::size_t slot) const noexcept;

    /// Physical block holding position `pos` of `slot`. The position must be
    /// reserved (throws std::out_of_range otherwise).
    [[nodiscard]] std::uint32_t blockOf(std::size_t slot, std::size_t pos) const;

    /// Free / total blocks available to slots (scratch excluded).
    [[nodiscard]] std::size_t freeBlocks()   const noexcept;
    [[nodiscard]] std::size_t usableBlocks() const noexcept { return _numBlocks - 1; }

    /// Host table [maxSlots * blocksPerSeq], row = slot.
    [[nodiscard]] std::span<const std::int32_t> hostTable() const noexcept {
        return {_table.data(), _table.size()};
    }
    /// Row of one slot.
    [[nodiscard]] std::span<const std::int32_t> row(std::size_t slot) const noexcept {
        return {_table.data() + slot * _blocksPerSeq, _blocksPerSeq};
    }

    /// Changed table entries since the last call, as [begin, end) element
    /// ranges into hostTable() (at most one range per changed row), then
    /// cleared. The caller uploads exactly these ranges.
    struct Range { std::size_t begin; std::size_t end; };
    [[nodiscard]] std::vector<Range> takeDirtyRanges();

    /// Calls f(logicalBlock, physicalBlock, count) for each maximal run of
    /// physically consecutive blocks covering positions [0, nTok) of `slot`
    /// (the positions must be reserved). Static: one run.
    template <class F>
    void forEachRun(std::size_t slot, std::size_t nTok, F&& f) const {
        const std::size_t nb = blocksFor(nTok);
        std::size_t       i  = 0;
        while (i < nb) {
            const std::uint32_t start = blockOf(slot, i * _blockSize);
            std::size_t         n     = 1;
            while (i + n < nb &&
                   blockOf(slot, (i + n) * _blockSize) == start + n) {
                ++n;
            }
            f(i, static_cast<std::size_t>(start), n);
            i += n;
        }
    }

private:
    void markDirty(std::size_t slot, std::size_t fromIdx, std::size_t toIdx);

    Mode                                 _mode;
    std::size_t                          _maxSlots;
    std::size_t                          _blocksPerSeq;
    std::size_t                          _blockSize;
    std::size_t                          _numBlocks;
    std::uint32_t                        _scratch{0};
    std::optional<PagedKvBlockAllocator> _alloc;          // shared only
    std::vector<std::size_t>             _nBlocks;        // per slot, reserved blocks
    std::vector<std::int32_t>            _table;          // [maxSlots * blocksPerSeq]
    std::vector<std::size_t>             _dirtyLo;        // per slot, npos = clean
    std::vector<std::size_t>             _dirtyHi;
};

} // namespace mimirmind::runtime::serving
