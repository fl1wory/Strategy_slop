#pragma once

#include "sim/types.hpp"
#include "sim/map.hpp"
#include "sim/building.hpp"
#include "sim/config.hpp"

#include <array>
#include <vector>
#include <cstdint>

namespace slop {

/// State of an individual conveyor tile on the map.
struct ConveyorTile {
    Vec2i pos{0, 0};
    Direction direction{Direction::right};
    bool has_item{false};
    ItemId item{};
    uint32_t progress_ticks{0};
    Direction last_serviced_dir{Direction::none}; // For round-robin merge arbitration
    uint32_t conveyor_id{0}; // Entity ID / index for deterministic tie-breaking
};

/// Manages logistics, continuous movement, merges, turns, backpressure, and building insertion.
class ConveyorSystem {
public:
    explicit ConveyorSystem(Map& map, BuildingSystem& buildings, const GameConfig& config);

    /// Registers a newly built conveyor tile.
    void register_conveyor(Vec2i pos, Direction dir, uint32_t id = 0);

    /// Unregisters a demolished conveyor tile. Returns true if removed.
    bool unregister_conveyor(Vec2i pos);

    /// Injects an item directly onto a conveyor tile (e.g. from drill/factory/test).
    /// Returns true if accepted (slot was empty).
    bool inject_item(Vec2i pos, ItemId item);

    /// Checks if a conveyor exists at pos.
    [[nodiscard]] bool has_conveyor(Vec2i pos) const noexcept;

    /// Gets conveyor at pos (nullptr if none).
    [[nodiscard]] ConveyorTile* get_conveyor(Vec2i pos) noexcept;
    [[nodiscard]] const ConveyorTile* get_conveyor(Vec2i pos) const noexcept;

    /// Advances the conveyor simulation by 1 tick:
    /// 1. Finds ready items (progress == ticks_per_tile - 1).
    /// 2. Performs deterministic round-robin merge arbitration.
    /// 3. Propagates movement through conveyor chains/cycles/buildings.
    /// 4. Executes simultaneous non-overlapping item transfers.
    /// 5. Advances progress of remaining items.
    void tick();

    /// Counts total items currently on all conveyors in the system (for conservation tests).
    [[nodiscard]] uint32_t total_items_on_conveyors() const noexcept;

    /// Clears all conveyors.
    void clear() noexcept;

    [[nodiscard]] uint32_t ticks_per_tile() const noexcept { return ticks_per_tile_; }
    [[nodiscard]] size_t conveyor_count() const noexcept { return conveyors_.size(); }

    [[nodiscard]] const std::vector<ConveyorTile>& conveyors() const noexcept {
        return conveyors_;
    }

private:
    Map& map_;
    BuildingSystem& buildings_;
    const GameConfig& config_;
    uint32_t ticks_per_tile_{15};
    uint32_t next_conveyor_id_{1};

    std::vector<ConveyorTile> conveyors_;
    std::vector<int32_t> grid_; // Flat 128x128 map index into conveyors_ (-1 if none)

    /// Item state a conveyor will have after the current tick commits.
    struct NextState {
        bool has_item{false};
        ItemId item{};
        uint32_t progress_ticks{0};
        Direction last_serviced_dir{Direction::none};
    };

    /// Up to 4 neighbouring conveyors whose ready item points into a given conveyor,
    /// in ascending conveyor-vector index order.
    struct IncomingCandidates {
        std::array<int32_t, 4> idx{-1, -1, -1, -1};
        uint8_t count{0};
    };

    // Per-tick scratch buffers, reused across ticks (no allocations once capacity is reached)
    std::vector<uint8_t> is_ready_;
    std::vector<int32_t> target_conv_;
    std::vector<Building*> target_bld_;
    std::vector<IncomingCandidates> incoming_;
    std::vector<int32_t> selected_pred_;
    std::vector<uint8_t> will_move_;
    std::vector<uint8_t> color_;
    std::vector<size_t> path_;
    std::vector<size_t> bld_deliveries_;
    std::vector<NextState> next_states_;
};

} // namespace slop

