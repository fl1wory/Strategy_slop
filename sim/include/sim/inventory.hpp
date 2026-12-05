#pragma once

#include "sim/ids.hpp"

#include <array>
#include <cstdint>
#include <algorithm>

namespace slop {

/// Fixed-size item storage indexed by ItemId. No heap allocations, trivially copyable,
/// deterministic traversal in ascending ItemId order.
///
/// Each item has a stack limit. Limits set explicitly via set_stack_limit() take
/// precedence over the default limit (set_default_stack_limit()), regardless of call order.
class Inventory {
public:
    Inventory() = default;

    /// Sets the fallback limit for items without an explicit limit. Default is 1000.
    void set_default_stack_limit(uint32_t limit) noexcept { default_limit_ = limit; }

    [[nodiscard]] uint32_t default_stack_limit() const noexcept { return default_limit_; }

    /// Sets or updates the maximum storage limit for a specific item.
    void set_stack_limit(ItemId item, uint32_t limit) noexcept {
        if (!in_range(item)) return;
        limits_[item.index()] = limit;
        explicit_mask_ |= bit(item);
    }

    /// Drops all explicit limits; every item falls back to the default limit.
    void reset_stack_limits() noexcept { explicit_mask_ = 0; }

    [[nodiscard]] uint32_t get_count(ItemId item) const noexcept {
        return in_range(item) ? counts_[item.index()] : 0u;
    }

    [[nodiscard]] uint32_t get_stack_limit(ItemId item) const noexcept {
        if (!in_range(item)) return 0u;
        return (explicit_mask_ & bit(item)) ? limits_[item.index()] : default_limit_;
    }

    [[nodiscard]] uint32_t get_free_space(ItemId item) const noexcept {
        uint32_t cur = get_count(item);
        uint32_t lim = get_stack_limit(item);
        return (cur < lim) ? (lim - cur) : 0u;
    }

    /// Adds up to `amount` items respecting stack limit. Returns actual items added.
    uint32_t add(ItemId item, uint32_t amount) noexcept {
        uint32_t to_add = std::min(amount, get_free_space(item));
        if (to_add > 0) counts_[item.index()] += to_add;
        return to_add;
    }

    /// Removes up to `amount` items. Returns actual count removed.
    uint32_t remove(ItemId item, uint32_t amount) noexcept {
        if (!in_range(item)) return 0u;
        uint32_t to_remove = std::min(amount, counts_[item.index()]);
        counts_[item.index()] -= to_remove;
        return to_remove;
    }

    [[nodiscard]] bool has(ItemId item, uint32_t amount) const noexcept {
        return get_count(item) >= amount;
    }

    /// Clears all items (limits are kept).
    void clear() noexcept { counts_.fill(0); }

    [[nodiscard]] bool empty() const noexcept {
        return std::all_of(counts_.begin(), counts_.end(), [](uint32_t c) { return c == 0; });
    }

    [[nodiscard]] uint32_t total_count() const noexcept {
        uint32_t sum = 0;
        for (uint32_t c : counts_) sum += c;
        return sum;
    }

    /// Visits every item with a non-zero count in ascending ItemId order: f(ItemId, count).
    template <typename Func>
    void for_each_item(Func&& f) const {
        for (size_t i = 0; i < kMaxItemTypes; ++i) {
            if (counts_[i] != 0) f(ItemId::from_index(i), counts_[i]);
        }
    }

    /// Raw per-item counts (index == ItemId::index()).
    [[nodiscard]] const std::array<uint32_t, kMaxItemTypes>& counts() const noexcept { return counts_; }

private:
    [[nodiscard]] static constexpr bool in_range(ItemId item) noexcept {
        return item.index() < kMaxItemTypes;
    }
    [[nodiscard]] static constexpr uint32_t bit(ItemId item) noexcept {
        return 1u << item.index();
    }

    std::array<uint32_t, kMaxItemTypes> counts_{};
    std::array<uint32_t, kMaxItemTypes> limits_{};
    uint32_t explicit_mask_{0};
    uint32_t default_limit_{1000u};
};

static_assert(kMaxItemTypes <= 32, "explicit_mask_ is 32 bits wide");

} // namespace slop
