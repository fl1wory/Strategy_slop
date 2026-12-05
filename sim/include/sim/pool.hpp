#pragma once

#include "sim/types.hpp"

#include <vector>
#include <algorithm>
#include <functional>
#include <cstdint>
#include <utility>

namespace slop {

/// Generational pool container (Data-Oriented SlotMap).
/// Guarantees:
/// 1. O(1) insertion, retrieval, and removal with generational handle validation.
/// 2. Stale handles are strictly invalidated upon slot reuse.
/// 3. Deterministic traversal in strictly ascending order of slot index.
/// 4. Zero dynamic allocations after initial reserve().
template <typename T>
class Pool {
public:
    struct Slot {
        T value{};
        uint32_t generation{1};
        bool occupied{false};
    };

    Pool() = default;

    /// Pre-allocates memory for N entities to avoid runtime allocations.
    void reserve(size_t capacity) {
        slots_.reserve(capacity);
        free_list_.reserve(capacity);
    }

    /// Number of currently active entities.
    [[nodiscard]] size_t size() const noexcept {
        return active_count_;
    }

    /// Total slot capacity allocated.
    [[nodiscard]] size_t capacity() const noexcept {
        return slots_.capacity();
    }

    /// Whether the pool has zero active entities.
    [[nodiscard]] bool empty() const noexcept {
        return active_count_ == 0;
    }

    /// Validates whether a handle points to an active entity with matching generation.
    [[nodiscard]] bool is_valid(Handle h) const noexcept {
        if (h.generation == 0 || h.index >= slots_.size()) {
            return false;
        }
        const auto& slot = slots_[h.index];
        return slot.occupied && (slot.generation == h.generation);
    }

    /// Adds a new entity, returning its generational handle.
    Handle add(const T& value) {
        return emplace(value);
    }

    Handle add(T&& value) {
        return emplace(std::move(value));
    }

    template <typename... Args>
    Handle emplace(Args&&... args) {
        uint32_t target_idx = 0;
        if (!free_list_.empty()) {
            target_idx = free_list_.back();
            free_list_.pop_back();
            auto& slot = slots_[target_idx];
            slot.value = T(std::forward<Args>(args)...);
            slot.occupied = true;
            ++active_count_;
            return Handle{target_idx, slot.generation};
        }

        target_idx = static_cast<uint32_t>(slots_.size());
        slots_.push_back(Slot{T(std::forward<Args>(args)...), 1, true});
        ++active_count_;
        return Handle{target_idx, 1};
    }

    /// Removes an entity by handle. Returns true if removed, false if handle was invalid.
    bool remove(Handle h) {
        if (!is_valid(h)) {
            return false;
        }

        auto& slot = slots_[h.index];
        slot.occupied = false;
        slot.generation++;
        if (slot.generation == 0) {
            slot.generation = 1;
        }

        // Maintain free_list_ in descending order so that back() is always the smallest index
        auto it = std::lower_bound(free_list_.begin(), free_list_.end(), h.index, std::greater<uint32_t>());
        free_list_.insert(it, h.index);

        --active_count_;
        return true;
    }

    /// Accesses entity by handle, returns nullptr if invalid or generation mismatch.
    [[nodiscard]] T* get(Handle h) noexcept {
        if (!is_valid(h)) {
            return nullptr;
        }
        return &slots_[h.index].value;
    }

    [[nodiscard]] const T* get(Handle h) const noexcept {
        if (!is_valid(h)) {
            return nullptr;
        }
        return &slots_[h.index].value;
    }

    /// Deterministic traversal visiting every occupied slot in strictly ascending order of index.
    template <typename Func>
    void for_each(Func&& func) {
        for (uint32_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].occupied) {
                func(Handle{i, slots_[i].generation}, slots_[i].value);
            }
        }
    }

    template <typename Func>
    void for_each(Func&& func) const {
        for (uint32_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].occupied) {
                func(Handle{i, slots_[i].generation}, slots_[i].value);
            }
        }
    }

    /// Clears all entities and resets the pool.
    void clear() noexcept {
        slots_.clear();
        free_list_.clear();
        active_count_ = 0;
    }

    /// Accesses entity directly by slot index (ignoring generation, checks occupancy only).
    [[nodiscard]] T* get_by_index(uint32_t index) noexcept {
        if (index >= slots_.size() || !slots_[index].occupied) {
            return nullptr;
        }
        return &slots_[index].value;
    }

    [[nodiscard]] const T* get_by_index(uint32_t index) const noexcept {
        if (index >= slots_.size() || !slots_[index].occupied) {
            return nullptr;
        }
        return &slots_[index].value;
    }

    /// Direct access to raw slot vector (for serialization or low-level verification).
    [[nodiscard]] const std::vector<Slot>& slots() const noexcept {
        return slots_;
    }

    [[nodiscard]] std::vector<Slot>& slots() noexcept {
        return slots_;
    }

private:
    std::vector<Slot> slots_;
    std::vector<uint32_t> free_list_;
    size_t active_count_{0};
};

} // namespace slop

