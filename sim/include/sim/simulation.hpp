#pragma once

#include "sim/config.hpp"
#include "sim/prng.hpp"
#include "sim/map.hpp"
#include "sim/building.hpp"
#include "sim/conveyor.hpp"
#include "sim/unit.hpp"
#include "sim/combat.hpp"
#include "sim/match.hpp"
#include "sim/xxhash.hpp"

#include <vector>
#include <cstdint>

namespace slop {

/// Types of player commands that can be submitted to the simulation.
enum class CommandType : uint8_t {
    build = 0,
    build_conveyor = 1,
    demolish = 2,
    set_recipe = 3,
    produce_unit = 4,    // pos = any tile of the unit factory, unit_type = what to build
    set_rally_point = 5, // pos = target tile (flow-field goal for the player's units)
};

/// A single command from one player. All references are typed config ids;
/// translate JSON/agent strings with GameConfig::*_id() before submitting.
struct PlayerCommand {
    CommandType type{CommandType::build};
    BuildingTypeId building_type{};
    Vec2i pos{0, 0};
    Direction direction{Direction::none};
    RecipeId recipe{};
    UnitTypeId unit_type{};
};

/// Per-tick statistics reported after each step.
struct StepStats {
    uint32_t rejected_commands_p1{0};
    uint32_t rejected_commands_p2{0};
    bool match_finished{false}; // true once the match has ended (this tick or earlier)
};

/// Top-level simulation container. Owns ALL mutable game state.
/// No global or static variables. Fully deterministic given (config, seed).
///
/// Tick pipeline (docs/06, phases implemented so far):
///   Phase 1: Increment tick
///   Phase 2: Execute player commands (build, demolish, set_recipe, build_conveyor,
///            produce_unit, set_rally_point)
///   Phase 3: Production (drills, resource factories, unit assembly)
///   Phase 4: Conveyor logistics
///   Phase 5: Unit spawn, flow-field navigation, collisions
///   Phase 6: Combat (shield recharge, turrets, units, projectiles, damage)
///   Phase 7: Cleanup (remove dead units and destroyed buildings), victory / timeout check
class Simulation {
public:
    /// Constructs a fully initialized simulation world.
    /// Generates the map, places both player cores with starting resources.
    explicit Simulation(const GameConfig& config, uint64_t seed);

    /// Advances the simulation by exactly 1 tick.
    /// commands_p1 and commands_p2 are the action bundles for each player.
    /// Once the match is finished this is a no-op (the tick counter stops).
    StepStats step(const std::vector<PlayerCommand>& commands_p1,
                   const std::vector<PlayerCommand>& commands_p2 = {});

    /// Current simulation tick (starts at 0, incremented at the beginning of each step).
    [[nodiscard]] uint32_t current_tick() const noexcept { return current_tick_; }

    /// Seed the match was generated from.
    [[nodiscard]] uint64_t seed() const noexcept { return seed_; }

    /// Match outcome (docs/06 §2). `finished` is false while the match is running.
    [[nodiscard]] const MatchResult& result() const noexcept { return result_; }
    [[nodiscard]] bool is_finished() const noexcept { return result_.finished; }

    /// Current net-worth score of a player in milli-points (docs/06 §2.3).
    [[nodiscard]] int64_t player_score_milli(uint8_t player_id) const noexcept;

    /// Read-only access to subsystems (for observation layers and C-API).
    [[nodiscard]] const GameConfig& config() const noexcept { return config_; }
    [[nodiscard]] const Map& map() const noexcept { return map_; }
    [[nodiscard]] const BuildingSystem& buildings() const noexcept { return buildings_; }
    [[nodiscard]] const ConveyorSystem& conveyors() const noexcept { return conveyors_; }
    [[nodiscard]] const UnitSystem& units() const noexcept { return units_; }
    [[nodiscard]] const CombatSystem& combat() const noexcept { return combat_; }
    [[nodiscard]] const Rng& rng() const noexcept { return rng_; }

    /// Mutable access (for internal use only; test helpers).
    [[nodiscard]] BuildingSystem& buildings_mut() noexcept { return buildings_; }
    [[nodiscard]] ConveyorSystem& conveyors_mut() noexcept { return conveyors_; }
    [[nodiscard]] UnitSystem& units_mut() noexcept { return units_; }
    [[nodiscard]] CombatSystem& combat_mut() noexcept { return combat_; }

    /// Version of the canonical binary state image (bump when serialize_state changes).
    static constexpr uint32_t kStateFormatVersion = 1;

    /// Writes the canonical little-endian binary image of the whole simulation state
    /// (tick, RNG, map, buildings with inventories, conveyors, units, rally points,
    /// factory queues, turrets, shields, match result, projectiles) into `w`.
    void serialize_state(ByteWriter& w) const;

    /// xxHash64 of serialize_state() (docs/07 §4.1 state checkpoints).
    [[nodiscard]] uint64_t compute_state_hash() const;

private:
    void execute_commands(uint8_t player_id, const std::vector<PlayerCommand>& commands,
                          uint32_t& rejected_count);
    void cleanup_destroyed();
    void check_match_end();
    [[nodiscard]] bool footprint_blocked_by_units(BuildingTypeId type, Vec2i pos) const;

    const GameConfig& config_;
    BuildingTypeId conveyor_type_{};
    uint64_t seed_{0};
    uint32_t current_tick_{0};
    Rng rng_;
    Map map_;
    BuildingSystem buildings_;
    ConveyorSystem conveyors_;
    UnitSystem units_;
    CombatSystem combat_;
    MatchResult result_{};

    std::vector<Handle> scratch_destroyed_;
    mutable ByteWriter state_writer_;
};

} // namespace slop

