#pragma once

#include "sim/types.hpp"
#include "sim/ids.hpp"
#include "sim/fixed.hpp"
#include "sim/config.hpp"
#include "sim/map.hpp"
#include "sim/building.hpp"
#include "sim/unit.hpp"

#include <array>
#include <vector>
#include <cstdint>

namespace slop {

/// A projectile in flight. Flies in a straight line toward the point its target occupied
/// when it was fired (no homing), so fast units can dodge slow shells.
struct Projectile {
    uint8_t owner_player_id{0};
    FixedVec2 pos{};
    FixedVec2 step{};     // displacement per tick
    Fixed speed{};        // |step|
    Fixed remaining{};    // distance left before the projectile expires
    uint32_t base_damage{0};
    DamageTypeId damage_type{};
    Handle target_building{}; // conveyors are only hit when they are the aimed target
};

/// Cumulative counters (debugging, tests, RL reward shaping).
struct CombatStats {
    uint64_t shots_fired{0};
    uint64_t unit_hits{0};
    uint64_t building_hits{0};
    uint64_t shield_hits{0};
    uint64_t terrain_hits{0};   // absorbed by rock / left the map
    uint64_t expired{0};        // flew out of range without hitting anything
    uint64_t damage_to_units{0};
    uint64_t damage_to_buildings{0};
    uint64_t damage_to_shields{0};
};

/// Weapon parameters converted to fixed point once.
struct WeaponParams {
    bool armed{false};
    bool hitscan{false};
    Fixed attack_range{};    // pixels
    Fixed detection_range{}; // pixels
    Fixed speed_per_tick{};  // pixels per tick (projectiles)
};

/// Phase 6 of the tick (docs/06 §3, docs/05 §3-5):
///   1. shield recharge,
///   2. turrets (ascending building id) pick targets and fire,
///   3. units (ascending unit id) pick targets and fire,
///   4. projectiles (creation order) advance, collide and apply damage.
///
/// Projectiles and hitscan shots share one tracer: the path is sampled every
/// kTraceStepPx pixels and the first enemy shield entry, enemy unit hitbox,
/// rock, or enemy building footprint absorbs the shot. Own units, own buildings
/// and own walls never block or take damage. Lines of fire for targeting are
/// blocked by rocks and enemy walls (Q-005).
class CombatSystem {
public:
    static constexpr uint32_t kMaxProjectiles = 2000;
    static constexpr int32_t kTraceStepPx = 2;
    static constexpr int32_t kLosStepPx = 4;

    CombatSystem(const Map& map, BuildingSystem& buildings, UnitSystem& units, const GameConfig& config);

    void reset();

    /// Runs phase 6.
    void update();

    /// True if nothing static blocks a shot from `from` to `to` for `owner`:
    /// no rock, no wall owned by someone else (except `target_building` itself).
    [[nodiscard]] bool line_of_fire_clear(uint8_t owner, FixedVec2 from, FixedVec2 to,
                                          Handle target_building) const noexcept;

    [[nodiscard]] const std::vector<Projectile>& projectiles() const noexcept { return projectiles_; }
    [[nodiscard]] const CombatStats& stats() const noexcept { return stats_; }
    [[nodiscard]] const WeaponParams& unit_weapon(UnitTypeId t) const noexcept { return unit_weapons_[t.index()]; }
    [[nodiscard]] const WeaponParams& building_weapon(BuildingTypeId t) const noexcept { return building_weapons_[t.index()]; }

    /// Shield dome radius in pixels for a shield building type (0 if not a shield).
    [[nodiscard]] Fixed shield_radius(BuildingTypeId t) const noexcept { return shield_radius_[t.index()]; }

private:
    struct Candidate {
        bool is_unit{false};
        Handle handle{};
        uint8_t rank{0};
        int64_t dist_sq{0}; // to unit centre / nearest footprint point
        FixedVec2 aim{};
    };

    enum class TraceResult : uint8_t { none, shield, unit, building, terrain };

    void tick_shields();
    void fire_turrets();
    void fire_units();
    void advance_projectiles();
    void collect_shields();

    bool select_target(uint8_t owner, FixedVec2 pos, Fixed detection_range,
                       const TargetPriorities& priorities, Candidate& out);
    bool fire(uint8_t owner, FixedVec2 from, const Candidate& target,
              const WeaponConfig& weapon, const WeaponParams& wp);
    TraceResult trace(const Projectile& p, FixedVec2 from, FixedVec2 to);

    void damage_unit(Unit& u, const Projectile& p);
    void damage_building(Building& b, const Projectile& p);
    void damage_shield(Building& s, const Projectile& p);

    [[nodiscard]] bool inside_shield(const Building& s, FixedVec2 pt) const noexcept;

    const Map& map_;
    BuildingSystem& buildings_;
    UnitSystem& units_;
    const GameConfig& config_;

    std::vector<WeaponParams> unit_weapons_;
    std::vector<WeaponParams> building_weapons_;
    std::vector<Fixed> shield_radius_;

    std::vector<Projectile> projectiles_;
    CombatStats stats_{};

    // Scratch (reused between ticks)
    std::vector<Candidate> candidates_;
    std::vector<uint32_t> building_stamp_;
    uint32_t stamp_{0};
    std::vector<Handle> shields_;                  // active shield generators, ascending id
    std::array<std::vector<Handle>, 3> live_units_; // per owner, ascending id
};

} // namespace slop
