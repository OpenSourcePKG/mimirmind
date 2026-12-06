// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "runtime/serving/SlotBlockTable.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace mimirmind::runtime::serving {

namespace {
constexpr std::size_t kClean = std::numeric_limits<std::size_t>::max();
} // namespace

SlotBlockTable::SlotBlockTable(Mode mode, std::size_t maxSlots,
                               std::size_t blocksPerSeq, std::size_t blockSize,
                               std::size_t numBlocks)
    : _mode{mode}, _maxSlots{maxSlots}, _blocksPerSeq{blocksPerSeq},
      _blockSize{blockSize}, _numBlocks{numBlocks},
      _nBlocks(maxSlots, 0), _table(maxSlots * blocksPerSeq, 0),
      _dirtyLo(maxSlots, kClean), _dirtyHi(maxSlots, 0) {
    if (maxSlots == 0 || blocksPerSeq == 0 || blockSize == 0) {
        throw std::invalid_argument{"SlotBlockTable: zero dimension"};
    }
    if (numBlocks > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument{"SlotBlockTable: numBlocks exceeds int32 table range"};
    }
    if (_mode == Mode::Static) {
        if (numBlocks < staticPoolBlocks(maxSlots, blocksPerSeq)) {
            throw std::invalid_argument{
                "SlotBlockTable: static mode needs maxSlots*blocksPerSeq+1 blocks"};
        }
        _scratch = static_cast<std::uint32_t>(maxSlots * blocksPerSeq);
        for (std::size_t i = 0; i < _table.size(); ++i) {
            _table[i] = static_cast<std::int32_t>(i);
        }
        std::fill(_nBlocks.begin(), _nBlocks.end(), blocksPerSeq);
    } else {
        if (numBlocks < 2) {
            throw std::invalid_argument{"SlotBlockTable: shared mode needs >= 2 blocks"};
        }
        _alloc.emplace(numBlocks, blockSize);
        _scratch = _alloc->allocate();   // id 0, never released
        std::fill(_table.begin(), _table.end(), static_cast<std::int32_t>(_scratch));
    }
    // Everything is dirty once so the first upload writes the whole table.
    for (std::size_t s = 0; s < maxSlots; ++s) {
        markDirty(s, 0, blocksPerSeq);
    }
}

bool SlotBlockTable::reserve(std::size_t slot, std::size_t nTok) {
    if (slot >= _maxSlots) {
        throw std::out_of_range{"SlotBlockTable::reserve: slot out of range"};
    }
    const std::size_t need = blocksFor(nTok);
    if (need > _blocksPerSeq) {
        return false;
    }
    if (_mode == Mode::Static || need <= _nBlocks[slot]) {
        return true;
    }
    const std::size_t have = _nBlocks[slot];
    if (_alloc->numBlocksFree() < need - have) {
        return false;
    }
    std::int32_t* const r = _table.data() + slot * _blocksPerSeq;
    for (std::size_t i = have; i < need; ++i) {
        r[i] = static_cast<std::int32_t>(_alloc->allocate());
    }
    _nBlocks[slot] = need;
    markDirty(slot, have, need);
    return true;
}

void SlotBlockTable::trim(std::size_t slot, std::size_t nTok) {
    if (slot >= _maxSlots) {
        throw std::out_of_range{"SlotBlockTable::trim: slot out of range"};
    }
    const std::size_t keep = blocksFor(nTok);
    if (_mode == Mode::Static || _nBlocks[slot] <= keep) {
        return;
    }
    std::int32_t* const r = _table.data() + slot * _blocksPerSeq;
    const std::size_t   n = _nBlocks[slot];
    for (std::size_t i = keep; i < n; ++i) {
        _alloc->release(static_cast<std::uint32_t>(r[i]));
        r[i] = static_cast<std::int32_t>(_scratch);
    }
    _nBlocks[slot] = keep;
    markDirty(slot, keep, n);
}

bool SlotBlockTable::swapRows(std::size_t a, std::size_t b) {
    if (a >= _maxSlots || b >= _maxSlots) {
        throw std::out_of_range{"SlotBlockTable::swapRows: slot out of range"};
    }
    if (_mode == Mode::Static) {
        return false;
    }
    if (a == b) {
        return true;
    }
    const std::size_t n = std::max(_nBlocks[a], _nBlocks[b]);
    std::swap_ranges(_table.begin() + static_cast<std::ptrdiff_t>(a * _blocksPerSeq),
                     _table.begin() + static_cast<std::ptrdiff_t>(a * _blocksPerSeq + n),
                     _table.begin() + static_cast<std::ptrdiff_t>(b * _blocksPerSeq));
    std::swap(_nBlocks[a], _nBlocks[b]);
    markDirty(a, 0, n);
    markDirty(b, 0, n);
    return true;
}

std::size_t SlotBlockTable::reservedTokens(std::size_t slot) const noexcept {
    return slot < _maxSlots ? _nBlocks[slot] * _blockSize : 0;
}

std::uint32_t SlotBlockTable::blockOf(std::size_t slot, std::size_t pos) const {
    const std::size_t b = pos / _blockSize;
    if (slot >= _maxSlots || b >= _nBlocks[slot]) {
        throw std::out_of_range{"SlotBlockTable::blockOf: position not reserved"};
    }
    return static_cast<std::uint32_t>(_table[slot * _blocksPerSeq + b]);
}

std::size_t SlotBlockTable::freeBlocks() const noexcept {
    if (_mode == Mode::Static) {
        return 0;
    }
    return _alloc->numBlocksFree();
}

std::vector<SlotBlockTable::Range> SlotBlockTable::takeDirtyRanges() {
    std::vector<Range> out;
    for (std::size_t s = 0; s < _maxSlots; ++s) {
        if (_dirtyLo[s] == kClean) {
            continue;
        }
        out.push_back(Range{s * _blocksPerSeq + _dirtyLo[s],
                            s * _blocksPerSeq + _dirtyHi[s]});
        _dirtyLo[s] = kClean;
        _dirtyHi[s] = 0;
    }
    return out;
}

void SlotBlockTable::markDirty(std::size_t slot, std::size_t fromIdx,
                               std::size_t toIdx) {
    if (fromIdx >= toIdx) {
        return;
    }
    _dirtyLo[slot] = std::min(_dirtyLo[slot], fromIdx);
    _dirtyHi[slot] = std::max(_dirtyHi[slot], toIdx);
}

} // namespace mimirmind::runtime::serving
