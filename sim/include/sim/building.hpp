#pragma once

#include "sim/types.hpp"
#include "sim/pool.hpp"
#include "sim/inventory.hpp"
#include "sim/config.hpp"
#include "sim/map.hpp"

#include <vector>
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

/// Result codes for the produce_unit command.
enum class ProduceResult : uint8_t {
    success = 0,
    err_out_of_bounds,
    err_no_building_at_tile,
    err_not_owner,
    err_not_unit_factory,
    err_not_active,
    err_queue_full,
    err_invalid_unit_type,
    err_insufficient_resources
};

/// A single building instance in the world.
struct Building {
    Handle handle{};
    BuildingTypeId type{};
    BuildingKind kind{BuildingKind::generic};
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
    RecipeId active_recipe{};
    uint32_t craft_progress_ticks{0};
    uint32_t mine_progress[4]{0, 0, 0, 0};
    uint32_t last_export_port_idx{0};

    // Unit factory: one queued unit (spawn_queue_capacity = 1). Assembly is complete when
    // unit_progress_ticks reaches the unit's build_time_ticks; the unit then waits in the
    // factory (blocked) until UnitSystem spawns it.
    UnitTypeId queued_unit{};
    uint32_t unit_progress_ticks{0};

    // Turret
    uint32_t reload_cooldown_ticks{0};

    // Shield generator (HP stored in milli-HP so 0.33 HP/tick recharge stays integral)
    uint32_t shield_hp_milli{0};
    uint32_t ticks_since_shield_hit{0};
    bool shield_collapsed{false};
};

/// Visits the tiles just outside a building's footprint, clockwise, starting from the
/// owner's own "north" edge: world north for player 1, world south for player 2 (whose
/// egocentric frame is rotated by 180°). Mirrored buildings of the two players are
/// therefore visited in mirrored order, which keeps every perimeter tie-break fair.
template <typename Func>
void for_each_perimeter_tile(const Building& b, Func&& f) {
    const int32_t x = b.top_left.x;
    const int32_t y = b.top_left.y;
    const int32_t w = static_cast<int32_t>(b.width);
    const int32_t h = static_cast<int32_t>(b.height);
    auto north = [&] { for (int32_t i = 0; i < w; ++i) f(Vec2i{x + i, y - 1}); };
    auto east  = [&] { for (int32_t j = 0; j < h; ++j) f(Vec2i{x + w, y + j}); };
    auto south = [&] { for (int32_t i = 0; i < w; ++i) f(Vec2i{x + w - 1 - i, y + h}); };
    auto west  = [&] { for (int32_t j = 0; j < h; ++j) f(Vec2i{x - 1, y + h - 1 - j}); };
    if (b.owner_player_id == 2) {
        south(); west(); north(); east();
    } else {
        north(); east(); south(); west();
    }
}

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
    BuildResult build(uint8_t player_id, BuildingTypeId building_type, Vec2i pos, Direction direction = Direction::none, Handle* out_handle = nullptr);
    BuildResult build(uint8_t player_id, BuildingTypeId building_type, Vec2i pos, Handle* out_handle) {
        return build(player_id, building_type, pos, Direction::none, out_handle);
    }

    /// Sets active recipe for a resource_factory and sets input/output buffer limits.
    bool set_recipe(Handle handle, RecipeId recipe);
    bool set_recipe(Building* bld, RecipeId recipe);

    /// Orders a unit at the unit_factory occupying `pos`. The unit cost is paid from the
    /// player's core immediately (docs/08 §2.4); assembly then runs in update_production().
    ProduceResult order_unit(uint8_t player_id, Vec2i pos, UnitTypeId unit_type);

    /// True if the factory has a fully assembled unit waiting to be spawned.
    [[nodiscard]] bool unit_ready(const Building& b) const noexcept;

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

    /// Counts the player's active buildings of the given kind.
    [[nodiscard]] uint32_t count_active(uint8_t player_id, BuildingKind kind) const noexcept;

    /// Incremented whenever a non-walkable building footprint is added or removed
    /// (used to invalidate navigation data; conveyors are walkable and do not count).
    [[nodiscard]] uint32_t topology_version() const noexcept { return topology_version_; }

    [[nodiscard]] const Pool<Building>& pool() const noexcept { return buildings_; }
    [[nodiscard]] Pool<Building>& pool() noexcept { return buildings_; }

    static const char* to_string(BuildResult res) noexcept;
    static const char* to_string(DemolishResult res) noexcept;
    static const char* to_string(ProduceResult res) noexcept;

private:
    void tick_drill(Building& b, ConveyorSystem* conveyors);
    void tick_factory(Building& b, ConveyorSystem* conveyors);
    void tick_unit_factory(Building& b);
    bool try_export_item(Building& b, ItemId item, ConveyorSystem* conveyors);

    /// Output target of a building edge, collected by try_export_item().
    struct ExportPort {
        bool is_conveyor{false};
        Vec2i pos{0, 0};
        Handle bld_handle{};
    };

    Map& map_;
    const GameConfig& config_;
    Pool<Building> buildings_;
    Handle player_cores_[3]{}; // Index 1 = Player 1, Index 2 = Player 2
    uint32_t topology_version_{0};

    // Reused scratch buffers (no per-tick allocations once warmed up)
    std::vector<ExportPort> scratch_ports_;
};

} // namespace slop

