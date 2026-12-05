#pragma once

#include "ai/ego_frame.hpp"
#include "sim/simulation.hpp"
#include "sim/replay.hpp"

#include <array>
#include <memory>
#include <span>
#include <vector>
#include <cstdint>

namespace slop::ai {

/// Discrete action types (docs/09 §3.1). Values are part of the C ABI.
enum class ActionType : uint8_t {
    noop = 0,
    build = 1,          // param = building type id, (x, y) = top-left of the footprint
    build_conveyor = 2, // param = direction 0 up, 1 right, 2 down, 3 left
    demolish = 3,       // (x, y) = any tile of the building
    set_recipe = 4,     // param = recipe id, (x, y) = any tile of a resource_factory
    produce_unit = 5,   // param = unit type id, (x, y) = any tile of a unit_factory
    set_rally = 6,      // (x, y) = rally tile
    count = 7
};

/// One agent order, in the agent's own ego frame. Layout matches SlopAction in slop_c_api.h.
struct AgentAction {
    uint8_t action_type{0};
    uint8_t tile_x{0};
    uint8_t tile_y{0};
    uint8_t param{0};
};
static_assert(sizeof(AgentAction) == 4);

/// Static description of the observation / action interface for one configuration.
struct AgentSpec {
    uint32_t map_width{0};
    uint32_t map_height{0};
    uint32_t spatial_channels{0};
    uint32_t dense_size{0};
    uint32_t num_action_types{0};
    uint32_t max_actions_per_step{0};
    uint32_t action_interval_ticks{0};
    uint32_t max_match_ticks{0};
    uint32_t num_building_types{0};
    uint32_t num_recipes{0};
    uint32_t num_unit_types{0};
    uint32_t num_items{0};
    uint32_t param_size{0}; // number of values `param` can take (max over action types)

    // Action mask layout: byte offsets into one flat uint8 array of `mask_size` bytes.
    // Spatial blocks are row-major [y][x] in the ego frame.
    uint32_t mask_action_type{0};    // [num_action_types]
    uint32_t mask_build{0};          // [num_building_types][H][W]  valid footprint top-left corners
    uint32_t mask_conveyor{0};       // [H][W]
    uint32_t mask_demolish{0};       // [H][W]
    uint32_t mask_recipe_tile{0};    // [H][W]
    uint32_t mask_recipe_param{0};   // [num_recipes]
    uint32_t mask_produce_tile{0};   // [H][W]
    uint32_t mask_unit_param{0};     // [num_unit_types]
    uint32_t mask_rally{0};          // [H][W]
    uint32_t mask_size{0};
};

/// Spatial channel indices (docs/09 §2.1, extended with one channel per building type).
namespace channel {
inline constexpr uint32_t terrain = 0;
inline constexpr uint32_t ore_iron = 1;
inline constexpr uint32_t ore_copper = 2;
inline constexpr uint32_t friendly_buildings = 3;
inline constexpr uint32_t enemy_buildings = 4;
inline constexpr uint32_t conveyor_flow_x = 5;
inline constexpr uint32_t conveyor_flow_y = 6;
inline constexpr uint32_t friendly_units = 7;
inline constexpr uint32_t enemy_units = 8;
inline constexpr uint32_t shield_coverage = 9;
inline constexpr uint32_t building_type_base = 10; // + BuildingTypeId: +hp own, -hp enemy
} // namespace channel

/// Size of the dense feature vector (docs/09 §2.2).
inline constexpr uint32_t kDenseSize = 64;
/// Window for the resource income feature (5 s at 30 Hz).
inline constexpr uint32_t kIncomeWindowTicks = 150;

/// Result of the last AgentEnv::step().
struct AgentStepInfo {
    uint32_t ticks_advanced{0};
    std::array<uint32_t, 3> rejected{}; // per player: malformed + simulation-rejected commands
};

/// Agent-facing wrapper around Simulation: macro-steps of `action_interval_ticks`,
/// egocentric observations, action decoding and action masks. Owns its GameConfig.
/// Non-copyable and non-movable (Simulation keeps a reference to the config).
class AgentEnv {
public:
    AgentEnv(GameConfig config, uint64_t seed);
    AgentEnv(const AgentEnv&) = delete;
    AgentEnv& operator=(const AgentEnv&) = delete;

    /// Starts a new match with a fresh map from `seed`.
    void reset(uint64_t seed);

    [[nodiscard]] const AgentSpec& spec() const noexcept { return spec_; }

    /// Applies both players' orders on the first tick, then advances until
    /// action_interval_ticks ticks have passed or the match ended.
    /// At most max_actions_per_step orders per player are used; extra ones count as rejected.
    /// Returns true while the match is still running.
    bool step(std::span<const AgentAction> p1, std::span<const AgentAction> p2);

    /// Writes the player's observation. `spatial` must hold spatial_channels * H * W floats
    /// ([c][y][x], ego frame); `dense` must hold dense_size floats.
    void observe(uint8_t player_id, float* spatial, float* dense) const;

    /// Writes the player's action mask (spec().mask_size bytes, 0/1).
    void action_mask(uint8_t player_id, uint8_t* mask) const;

    /// Translates an ego-frame action into a world-frame command.
    /// Returns false for noop and for malformed actions (unknown type / param, off-map tile).
    [[nodiscard]] bool decode(uint8_t player_id, const AgentAction& action, PlayerCommand& out) const;

    /// Starts recording a replay of the current match (must be at tick 0, i.e. right after
    /// construction or reset()). Recording stops by itself when the match ends; reset()
    /// discards it. Commands are stored decoded, in world coordinates.
    void start_recording(ReplayPlayer p1, ReplayPlayer p2);
    [[nodiscard]] bool recording() const noexcept { return recorder_.active(); }
    /// Replay recorded so far (complete with outcome once the match has ended).
    [[nodiscard]] const Replay& replay() const noexcept { return recorder_.replay(); }
    [[nodiscard]] bool has_replay() const noexcept { return has_replay_; }

    [[nodiscard]] const AgentStepInfo& last_step() const noexcept { return last_step_; }
    [[nodiscard]] const Simulation& sim() const noexcept { return *sim_; }
    [[nodiscard]] Simulation& sim_mut() noexcept { return *sim_; }
    [[nodiscard]] const GameConfig& config() const noexcept { return config_; }

    [[nodiscard]] EgoFrame frame(uint8_t player_id) const noexcept {
        return EgoFrame(spec_.map_width, spec_.map_height, player_id);
    }

private:
    void build_spec();
    void record_history();
    void encode_dense(uint8_t player_id, float* dense) const;

    GameConfig config_;
    AgentSpec spec_{};
    std::unique_ptr<Simulation> sim_;
    AgentStepInfo last_step_{};
    ReplayRecorder recorder_;
    bool has_replay_{false};

    // Core inventory history for the income feature: ring of kIncomeWindowTicks + 1 snapshots.
    std::array<std::vector<std::array<uint32_t, kMaxItemTypes>>, 3> history_{};
    uint32_t history_head_{0};
    uint32_t history_len_{0};

    // Reused buffers
    std::array<std::vector<PlayerCommand>, 3> commands_{};
    mutable std::vector<int32_t> prefix_blocked_;
    mutable std::vector<int32_t> prefix_ore_;
    mutable std::vector<int32_t> prefix_units_;
};

} // namespace slop::ai
