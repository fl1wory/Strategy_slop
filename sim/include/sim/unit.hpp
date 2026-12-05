#pragma once

#include "sim/types.hpp"
#include "sim/ids.hpp"
#include "sim/fixed.hpp"
#include "sim/pool.hpp"
#include "sim/config.hpp"
#include "sim/map.hpp"
#include "sim/building.hpp"
#include "sim/flow_field.hpp"

#include <array>
#include <optional>
#include <vector>
#include <cstdint>

namespace slop {

/// A combat unit on the map. Geometry is fixed-point, in pixels (docs/02 §1.3).
struct Unit {
    Handle handle{};
    UnitTypeId type{};
    uint8_t owner_player_id{0}; // 1 or 2
    FixedVec2 pos{};            // hitbox centre, pixels
    FixedVec2 vel{};            // displacement applied during the last movement step, px/tick
    Fixed radius{};             // hitbox radius, pixels
    uint32_t current_health{0};
    uint32_t max_health{0};
    uint32_t reload_cooldown_ticks{0};

    // Current target chosen by CombatSystem (phase 6). At most one is valid; movement in
    // the next tick's phase 5 holds position when it is in attack range, otherwise chases it.
    Handle target_unit{};
    Handle target_building{};
};

/// Per-unit-type parameters converted to fixed point once at construction.
struct UnitTypeParams {
    Fixed speed_per_tick{}; // pixels per tick
    Fixed radius{};         // pixels
    Fixed attack_range{};   // pixels
    Fixed detection_range{};// pixels
    Fixed projectile_speed{};// pixels per tick (0 for hitscan)
};

/// Phase 5 of the tick (docs/06 §3): unit spawning, flow-field navigation,
/// obstacle sliding and unit-to-unit soft separation (docs/05 §6).
///
/// Every iteration is in ascending unit slot index order, all geometry is
/// fixed-point, so the phase is bit-for-bit deterministic.
class UnitSystem {
public:
    /// Absolute per-player unit limit (docs/06 §4, max_units_hard_cap).
    static constexpr uint32_t kMaxUnitsHardCap = 50;

    UnitSystem(const Map& map, BuildingSystem& buildings, const GameConfig& config);

    /// Removes all units and rally points and invalidates navigation.
    void reset();

    /// Sets the player's rally point (flow-field goal). Returns false if out of bounds.
    bool set_rally_point(uint8_t player_id, Vec2i tile);

    /// Clears the rally point; units then head for the enemy core.
    void clear_rally_point(uint8_t player_id);

    [[nodiscard]] std::optional<Vec2i> rally_point(uint8_t player_id) const noexcept;

    /// Runs phase 5: refresh navigation if needed, spawn finished units, move, separate.
    void update();

    /// Spawns a unit centred at `pos` (pixels). Returns an invalid handle if the type
    /// is unknown, the player id is wrong or the player is at the hard cap.
    Handle spawn_unit(uint8_t player_id, UnitTypeId type, FixedVec2 pos);

    /// Phase 7: removes units whose health reached 0. Returns how many were removed.
    uint32_t remove_dead();

    [[nodiscard]] uint32_t unit_count(uint8_t player_id) const noexcept;

    /// Current army limit: core base cap + command center bonuses, clamped to the hard cap.
    [[nodiscard]] uint32_t unit_cap(uint8_t player_id) const noexcept;

    /// True if any unit's hitbox overlaps the given tile rectangle (blocks construction).
    [[nodiscard]] bool any_unit_overlaps(Vec2i top_left, uint32_t width, uint32_t height) const noexcept;

    [[nodiscard]] const Pool<Unit>& pool() const noexcept { return units_; }
    [[nodiscard]] Pool<Unit>& pool() noexcept { return units_; }
    [[nodiscard]] const Unit* get_unit(Handle h) const noexcept { return units_.get(h); }
    [[nodiscard]] Unit* get_unit(Handle h) noexcept { return units_.get(h); }

    /// Navigation field toward the player's current goal. Kept up to date by update()
    /// only while the player has units or a unit is about to spawn.
    [[nodiscard]] const FlowField& flow_field(uint8_t player_id) const noexcept { return fields_[player_id]; }

    [[nodiscard]] const UnitTypeParams& params(UnitTypeId type) const noexcept { return params_[type.index()]; }
    [[nodiscard]] Fixed tile_size() const noexcept { return tile_size_; }

    /// Pixel centre of a building footprint.
    [[nodiscard]] FixedVec2 building_center(const Building& b) const noexcept;

    /// Squared distance (raw^2) from a point to the nearest point of a building footprint.
    [[nodiscard]] int64_t dist_sq_to_building(FixedVec2 p, const Building& b) const noexcept;

    /// Resolves the unit's current target. Returns false if it has none or it is gone.
    /// `aim` is where to shoot (unit centre / building centre); `range_dist_sq` is what is
    /// compared against attack range (to unit centre / nearest footprint point).
    [[nodiscard]] bool target_geometry(const Unit& u, FixedVec2& aim, int64_t& range_dist_sq) const noexcept;

    /// Pixel centre of a tile.
    [[nodiscard]] FixedVec2 tile_center(Vec2i tile) const noexcept;

    /// Tile containing a pixel position (world-frame floor).
    [[nodiscard]] Vec2i tile_of(FixedVec2 pos) const noexcept;

    /// Tile containing a pixel position, with boundary rounding done in `frame_player`'s
    /// egocentric frame. Positions of mirrored units are exact mirrors (p <-> W - p), but
    /// floor() of a point exactly on a tile edge is not; flooring in each player's own
    /// frame keeps mirrored situations mirrored. Identical to tile_of(pos) for player 1.
    [[nodiscard]] Vec2i tile_of(FixedVec2 pos, uint8_t frame_player) const noexcept;

    /// Whether units can stand on the tile (in bounds, not rock, no building except conveyors).
    [[nodiscard]] bool tile_passable(Vec2i tile) const noexcept;

    /// Forces navigation fields to be recomputed on the next update().
    void invalidate_navigation() noexcept;

private:
    void refresh_navigation();
    void rebuild_passability();
    void compute_field(uint8_t player_id);
    void spawn_from_factories();
    [[nodiscard]] bool find_spawn_tile(const Building& factory, Fixed new_radius, Vec2i& out) const;
    void move_units();
    void separate_units();
    void resolve_obstacles(Unit& u) const;
    [[nodiscard]] bool blocked_for_collision(int32_t tx, int32_t ty) const noexcept;

    const Map& map_;
    BuildingSystem& buildings_;
    const GameConfig& config_;

    Fixed tile_size_{};
    std::vector<UnitTypeParams> params_;

    Pool<Unit> units_;

    // Navigation. Index 1 = player 1, index 2 = player 2.
    std::array<FlowField, 3> fields_{};
    std::array<std::optional<Vec2i>, 3> rally_{};
    std::array<bool, 3> field_dirty_{true, true, true};
    uint32_t nav_topology_version_{0};
    bool nav_initialized_{false};
    std::vector<uint8_t> passable_;

    // Scratch buffers (reused, no per-tick allocations once warmed up)
    std::vector<Vec2i> goals_scratch_;
    std::vector<Handle> handles_scratch_;
};

} // namespace slop
