#pragma once

#include "sim/types.hpp"
#include "sim/pool.hpp"
#include "sim/inventory.hpp"
#include "sim/config.hpp"
#include "sim/map.hpp"

#include <string>
#include <cstdint>

namespace slop {

/// Lifecycle state of a building.
enum class BuildingState : uint8_t {
    under_construction = 0,
    active = 1
};

/// Result codes for the build command.
enum class BuildResult : uint8_t {
    success = 0,
    err_out_of_bounds,
    err_tile_not_buildable,
    err_tile_occupied,
    err_insufficient_resources,
    err_drill_requires_ore,
    err_invalid_building_type,
    err_pre_placed_only,
    err_building_limit_reached
};

/// Result codes for the demolish command.
enum class DemolishResult : uint8_t {
    success = 0,
    err_out_of_bounds,
    err_no_building_at_tile,
    err_not_owner,
    err_cannot_demolish_core
};

/// A single building instance in the world.
struct Building {
    Handle handle{};
    std::string config_id;
    uint8_t owner_player_id{0}; // 1 or 2
    Vec2i top_left{0, 0};
    uint32_t width{1};
    uint32_t height{1};
    Direction direction{Direction::none};
    uint32_t current_health{0};
    uint32_t max_health{0};
    BuildingState state{BuildingState::under_construction};
    uint32_t build_progress_ticks{0};
    uint32_t build_time_ticks{0};

    Inventory inventory; // Core storage, buffers, or internal payload

    // Production & logistics fields
    std::string active_recipe_id;
    uint32_t craft_progress_ticks{0};
    uint32_t mine_progress[4]{0, 0, 0, 0};
    uint32_t last_export_port_idx{0};
};

class ConveyorSystem;

/// Manages building pool, tile occupancy, construction lifecycle, and commands.
class BuildingSystem {
public:
    explicit BuildingSystem(Map& map, const GameConfig& config);

    /// Spawns Player 1 and Player 2 cores with initial starting resources.
    void init_cores();

    /// Executes player command to place a building.
    /// Returns BuildResult::success or a specific error code.
    /// Does NOT mutate game state if any validation check fails.
    BuildResult build(uint8_t player_id, const std::string& building_type, Vec2i pos, Direction direction = Direction::none, Handle* out_handle = nullptr);
    BuildResult build(uint8_t player_id, const std::string& building_type, Vec2i pos, Handle* out_handle) {
        return build(player_id, building_type, pos, Direction::none, out_handle);
    }

    /// Sets active recipe for a resource_factory and sets input/output buffer limits.
    bool set_recipe(Handle handle, const std::string& recipe_id);
    bool set_recipe(Building* bld, const std::string& recipe_id);

    /// Executes player command to demolish a friendly building.
    /// Refunds 50% of the build cost to the player's core and frees occupied tiles.
    DemolishResult demolish(uint8_t player_id, Vec2i pos);

    /// Permanently destroys a building by handle, clears inventory, and frees tiles.
    bool destroy_building(Handle handle);

    /// Advances construction timers by delta_ticks and activates completed buildings.
    void update_construction(uint32_t delta_ticks = 1);

    /// Advances production timers (drills mine ore, factories craft recipes, and export to conveyors/buildings).
    void update_production(ConveyorSystem* conveyors = nullptr);

    /// Accessors
    [[nodiscard]] Building* get_building(Handle handle) noexcept;
    [[nodiscard]] const Building* get_building(Handle handle) const noexcept;

    [[nodiscard]] Building* get_building_at(Vec2i pos) noexcept;
    [[nodiscard]] const Building* get_building_at(Vec2i pos) const noexcept;

    [[nodiscard]] Building* get_core(uint8_t player_id) noexcept;
    [[nodiscard]] const Building* get_core(uint8_t player_id) const noexcept;

    [[nodiscard]] uint32_t count_player_buildings(uint8_t player_id) const noexcept;

    [[nodiscard]] const Pool<Building>& pool() const noexcept { return buildings_; }
    [[nodiscard]] Pool<Building>& pool() noexcept { return buildings_; }

    static const char* to_string(BuildResult res) noexcept;
    static const char* to_string(DemolishResult res) noexcept;

private:
    void tick_drill(Building& b, ConveyorSystem* conveyors);
    void tick_factory(Building& b, ConveyorSystem* conveyors);
    bool try_export_item(Building& b, const std::string& item_id, ConveyorSystem* conveyors);

    Map& map_;
    const GameConfig& config_;
    Pool<Building> buildings_;
    Handle player_cores_[3]{}; // Index 1 = Player 1, Index 2 = Player 2
};

} // namespace slop

