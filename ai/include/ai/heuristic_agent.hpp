#pragma once

#include "ai/agent_env.hpp"

#include <optional>
#include <string>
#include <vector>
#include <cstdint>

namespace slop::ai {

/// Parameters of the scripted baseline (docs/07 §2, data/schemas/heuristic_agent_config.schema.json).
struct HeuristicConfig {
    std::string agent_name{"rule_based_v1"};
    std::string version{"1.0.0"};

    // economic_thresholds
    uint32_t min_drills_per_ore_patch{2};        // drill lines per ore type
    uint32_t reserve_iron_plates_for_defense{40}; // plates the army may not spend while defense is unfinished
    uint32_t reserve_ammo_packs_before_attack{50};// ammo stocked in turrets before the army may leave
    uint32_t factory_expansion_trigger_plates{60};// core plates needed before adding extra drill lines

    // utility_weights
    double weight_economy_expansion{1.25};
    double weight_base_defense{2.0};
    double weight_army_production{1.5};
    double weight_attack_enemy_core{0.8};

    // behavior_tree_params
    uint32_t army_attack_threshold_units{15};
    double army_retreat_health_ratio{0.35};
    double scout_to_tank_ratio{2.0};
    double turret_density_radius{10.0};

    /// Parses and validates a config (throws std::invalid_argument on errors).
    static HeuristicConfig from_json(const std::string& text);
};

/// Rule/utility-based opponent and evaluation baseline.
///
/// It reads the (fully observable) world but acts only through regular egocentric
/// AgentActions checked against the action mask, exactly like a learned policy, and its
/// logic is written in its own frame — so the same code plays either side.
///
/// Base layout (offsets from the own core's top-left corner, in the ego frame):
///   P  (+4,+1) iron plates   — touches core and C
///   C  (+4,+3) circuits      — touches core, P and W (paused while circuits are plentiful)
///   W  (+2,+4) copper wire   — touches core and C
///   A  (+6,+1) ammo          — touches P (plates); wire arrives by a feeder line from W
///   T1 (+6,-1), T2 (+6,+3)   turret slots touching A, which reloads them
///   E1..E4                   expansion factory slots on the free north / west core sides
/// Drills on ore patches feed the plate / wire factories through conveyor lines found by
/// BFS that never pass next to another exporting building (which would mix items into the
/// line). A factory converts at most one drill line's worth of ore, so the economy grows
/// by adding factory + drill pairs, not more drills per factory.
class HeuristicAgent {
public:
    HeuristicAgent(uint8_t player_id, HeuristicConfig config = {});

    /// Up to max_actions_per_step orders for the current state (no-ops are not returned).
    std::vector<AgentAction> act(const AgentEnv& env);

    [[nodiscard]] uint8_t player_id() const noexcept { return player_; }
    [[nodiscard]] const HeuristicConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] bool attacking() const noexcept { return attacking_; }

private:
    struct Line {
        ItemId item{};                // ore carried (or wire for the feeder)
        bool from_drill{true};        // false: feeder line from a factory
        Vec2i source{};               // ego top-left of the drill / source factory
        Vec2i target{};               // ego top-left of the target factory
        std::vector<Vec2i> tiles;     // ego conveyor tiles, source -> target
        std::vector<Direction> dirs;  // ego directions
    };

    class Step; // per-act() working context

    bool bootstrap_and_economy(Step& s, bool expansion);
    bool ensure_factory(Step& s, Vec2i spot, const char* building, const char* recipe);
    bool ensure_drill_line(Step& s, ItemId ore, Vec2i factory_spot, uint32_t wanted_lines);
    bool ensure_feeder_line(Step& s);
    bool economy_expansion(Step& s, bool& needed);
    bool economy_expansion_needed(Step& s, bool& below_minimum) const;
    void circuits(Step& s);
    bool build_line(Step& s, Line& line);
    bool defense(Step& s);
    bool army(Step& s);
    void rally(Step& s);

    std::optional<Line> plan_drill_line(Step& s, ItemId ore, Vec2i factory_spot);
    std::optional<Line> plan_path(Step& s, Vec2i source_tl, uint32_t source_size, Vec2i target_tl, ItemId item, bool from_drill);
    std::optional<Vec2i> find_spot(Step& s, const char* building, Vec2i near, int max_radius, bool allow_reserved_ring);

    uint8_t player_;
    HeuristicConfig cfg_;
    std::vector<Line> lines_;
    std::vector<std::pair<Vec2i, ItemId>> expansions_; // (slot, ore) of started expansions
    bool circuits_paused_{false};
    bool defense_done_{false};
    bool attacking_{false};
    std::optional<Vec2i> last_rally_;
};

} // namespace slop::ai
