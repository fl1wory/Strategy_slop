#pragma once

#include "sim/config.hpp"
#include "sim/building.hpp"
#include "sim/conveyor.hpp"
#include "sim/unit.hpp"

#include <array>
#include <cstdint>

namespace slop {

/// Why a match ended (names match data/schemas/match_replay.schema.json).
enum class MatchEndReason : uint8_t {
    none = 0,             // still running
    core_destroyed,       // exactly one core destroyed
    mutual_destruction,   // both cores destroyed on the same tick, decided by score
    timeout_core_hp,      // max_match_ticks reached, decided by core HP
    timeout_score,        // max_match_ticks reached, equal core HP, decided by score
    draw,                 // no tiebreak could separate the players
    disqualification      // reserved for the agent runner
};

[[nodiscard]] const char* to_string(MatchEndReason r) noexcept;

/// Final (or current) outcome of a match.
struct MatchResult {
    bool finished{false};
    uint8_t winner_player_id{0}; // 0 = draw / undecided, 1 or 2
    MatchEndReason reason{MatchEndReason::none};
    uint32_t finish_tick{0};
    /// Net-worth scores in milli-points, index = player id (index 0 unused).
    std::array<int64_t, 3> score_milli{};

    [[nodiscard]] double score(uint8_t player_id) const noexcept {
        return static_cast<double>(score_milli[player_id]) / 1000.0;
    }
};

/// Net-worth score of a player in milli-points (docs/06 §2.3):
///   Σ buildings  BaseBuildCost × (0.5 + 0.5 × hp / max_hp)
/// + Σ units      BaseUnitCost  × (0.5 + 0.5 × hp / max_hp)
/// + Σ items stored in the player's building inventories and on the player's conveyors
/// + full value of units already paid for and queued in the player's factories.
/// Item values come from items.json `score_value`. Integer math only.
[[nodiscard]] int64_t compute_score_milli(uint8_t player_id, const GameConfig& config,
                                          const BuildingSystem& buildings,
                                          const ConveyorSystem& conveyors,
                                          const UnitSystem& units) noexcept;

/// Value of an item list (costs) in whole points.
[[nodiscard]] int64_t cost_value(const GameConfig& config, const std::vector<ItemCost>& cost) noexcept;

/// Decides the match outcome per docs/06 §2. Call after phase 7 cleanup.
/// `core_alive[p]` tells whether player p's core still stands. Returns an unfinished
/// result while both cores stand and `tick < max_ticks`.
[[nodiscard]] MatchResult evaluate_match(uint32_t tick, uint32_t max_ticks,
                                         const std::array<bool, 3>& core_alive,
                                         const std::array<uint32_t, 3>& core_hp,
                                         const std::array<int64_t, 3>& score_milli) noexcept;

} // namespace slop
