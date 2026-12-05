#pragma once

#include "sim/simulation.hpp"

#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdint>

namespace slop {

/// docs/07 §4: a replay stores only the inputs (seed, rules fingerprint, every command)
/// plus periodic state hashes; the match is reproduced by re-simulating it.
///
/// Tick convention: a command entry with `tick = T` is applied by the step() that starts
/// at current_tick() == T (and advances the simulation to T + 1). A checkpoint with
/// `tick = T` is the state hash once current_tick() == T (tick 0 = initial state).

class ReplayError : public std::runtime_error {
public:
    explicit ReplayError(const std::string& m) : std::runtime_error(m) {}
};

struct ReplayPlayer {
    std::string name{"unknown"};
    std::string agent_type{"unknown"};
};

struct ReplayCommandEntry {
    uint32_t tick{0};
    uint8_t player_id{1};
    std::vector<PlayerCommand> commands;
};

struct ReplayCheckpoint {
    uint32_t tick{0};
    uint64_t state_hash{0};
};

struct Replay {
    static constexpr uint32_t kVersion = 1;

    uint32_t version{kVersion};
    uint64_t seed{0};
    uint32_t ticks_per_second{30};
    uint64_t map_gen_hash{0};
    uint64_t rules_spec_hash{0};
    ReplayPlayer player_1;
    ReplayPlayer player_2;
    std::vector<ReplayCommandEntry> command_log; // ascending tick, player 1 before player 2
    std::vector<ReplayCheckpoint> checkpoints;   // ascending tick
    std::optional<MatchResult> outcome;
};

/// Records a match as it is played. Feed it every step's commands and resulting state.
class ReplayRecorder {
public:
    static constexpr uint32_t kCheckpointIntervalTicks = 100; // docs/07 §4.1

    /// Starts recording; the simulation must be at tick 0.
    void begin(const Simulation& sim, const GameConfig& config, ReplayPlayer p1, ReplayPlayer p2);

    /// Call immediately before sim.step(c1, c2).
    void record_commands(uint32_t tick_before, std::span<const PlayerCommand> c1, std::span<const PlayerCommand> c2);

    /// Call immediately after every sim.step(): adds checkpoints and, once finished, the outcome.
    void after_step(const Simulation& sim);

    [[nodiscard]] bool active() const noexcept { return active_; }
    [[nodiscard]] const Replay& replay() const noexcept { return replay_; }
    void stop() noexcept { active_ = false; }

private:
    Replay replay_;
    bool active_{false};
};

/// JSON (data/schemas/match_replay.schema.json). Command fields follow docs/06 §5.1.
[[nodiscard]] std::string replay_to_json(const Replay& replay, const GameConfig& config, int indent = 1);

/// Parses a replay. Throws ReplayError on malformed input.
[[nodiscard]] Replay replay_from_json(const std::string& json_text, const GameConfig& config);

/// Outcome of re-simulating a replay.
struct ReplayVerification {
    bool ok{false};
    std::string message;
    uint32_t ticks_simulated{0};
    uint32_t checkpoints_verified{0};
    std::optional<uint32_t> desync_tick;     // first checkpoint whose hash differs
    uint64_t expected_hash{0};
    uint64_t actual_hash{0};
    MatchResult result{};                     // result of the re-simulation
};

/// Re-simulates the replay with `config` and checks the rules fingerprint, the map,
/// every state checkpoint and the recorded outcome. Never throws for content problems.
[[nodiscard]] ReplayVerification verify_replay(const Replay& replay, const GameConfig& config);

/// "0123456789ABCDEF"-style 16-digit hex, as used in replay files.
[[nodiscard]] std::string hash_to_hex(uint64_t h);

} // namespace slop
