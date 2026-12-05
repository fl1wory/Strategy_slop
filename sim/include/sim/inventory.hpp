#pragma once

#include <string>
#include <map>
#include <cstdint>
#include <algorithm>

namespace slop {

/// Container for managing item quantities, stack limits, and transfers.
/// Uses std::map for strictly deterministic key-ordered traversal.
class Inventory {
public:
    Inventory() = default;

    /// Sets the fallback limit for items not explicitly specified in limits. Default is 1000.
    void set_default_stack_limit(uint32_t limit) noexcept {
        default_limit_ = limit;
    }

    [[nodiscard]] uint32_t default_stack_limit() const noexcept {
        return default_limit_;
    }

    /// Sets or updates the maximum storage limit for a specific item.
    void set_stack_limit(const std::string& item_id, uint32_t limit) {
        limits_[item_id] = limit;
    }

    /// Returns the current count of an item in inventory.
    [[nodiscard]] uint32_t get_count(const std::string& item_id) const {
        auto it = items_.find(item_id);
        return (it != items_.end()) ? it->second : 0u;
    }

    /// Returns the configured stack limit for an item. Default is default_limit_.
    [[nodiscard]] uint32_t get_stack_limit(const std::string& item_id) const {
        auto it = limits_.find(item_id);
        return (it != limits_.end()) ? it->second : default_limit_;
    }

    /// Returns remaining capacity available for the item before reaching stack limit.
    [[nodiscard]] uint32_t get_free_space(const std::string& item_id) const {
        uint32_t cur = get_count(item_id);
        uint32_t max_lim = get_stack_limit(item_id);
        return (cur < max_lim) ? (max_lim - cur) : 0u;
    }

    /// Adds up to `amount` items respecting stack limit. Returns actual items added.
    uint32_t add(const std::string& item_id, uint32_t amount) {
        if (amount == 0) {
            return 0;
        }
        uint32_t space = get_free_space(item_id);
        uint32_t to_add = std::min(amount, space);
        if (to_add > 0) {
            items_[item_id] += to_add;
        }
        return to_add;
    }

    /// Removes up to `amount` items. Returns actual count removed.
    uint32_t remove(const std::string& item_id, uint32_t amount) {
        if (amount == 0) {
            return 0;
        }
        auto it = items_.find(item_id);
        if (it == items_.end() || it->second == 0) {
            return 0;
        }
        uint32_t to_remove = std::min(amount, it->second);
        it->second -= to_remove;
        if (it->second == 0) {
            items_.erase(it);
        }
        return to_remove;
    }

    /// Checks if the inventory contains at least `amount` of item.
    [[nodiscard]] bool has(const std::string& item_id, uint32_t amount) const {
        return get_count(item_id) >= amount;
    }

    /// Clears all items.
    void clear() noexcept {
        items_.clear();
    }

    /// Total sum of all items in inventory.
    [[nodiscard]] uint32_t total_count() const noexcept {
        uint32_t sum = 0;
        for (const auto& [id, count] : items_) {
            sum += count;
        }
        return sum;
    }

    /// Const reference to the ordered item store.
    [[nodiscard]] const std::map<std::string, uint32_t>& items() const noexcept {
        return items_;
    }

private:
    std::map<std::string, uint32_t> items_;
    std::map<std::string, uint32_t> limits_;
    uint32_t default_limit_{1000u};
};

} // namespace slop

