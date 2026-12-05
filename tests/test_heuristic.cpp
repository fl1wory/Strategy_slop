#include <gtest/gtest.h>
#include "ai/heuristic_agent.hpp"
#include "sim/prng.hpp"

#include "test_helpers.hpp"

#include <fstream>
#include <memory>
#include <sstream>

using namespace slop;
using namespace slop::ai;
using namespace slop::test;

namespace {

std::string read_file(const std::string& path) {
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

struct MatchSummary {
    MatchResult result{};
    uint64_t rejected[3]{};
    uint64_t issued[3]{};
    uint64_t final_hash{0};
};

/// Plays a full match. `bots[p]` (may be null = idle player) act for player p.
MatchSummary play(uint64_t seed, HeuristicAgent* p1, HeuristicAgent* p2) {
    AgentEnv env(shared_config(), seed);
    MatchSummary m;
    while (!env.sim().is_finished()) {
        std::vector<AgentAction> a1 = p1 ? p1->act(env) : std::vector<AgentAction>{};
        std::vector<AgentAction> a2 = p2 ? p2->act(env) : std::vector<AgentAction>{};
        m.issued[1] += a1.size();
        m.issued[2] += a2.size();
        env.step(a1, a2);
        m.rejected[1] += env.last_step().rejected[1];
        m.rejected[2] += env.last_step().rejected[2];
    }
    m.result = env.sim().result();
    m.final_hash = env.sim().compute_state_hash();
    return m;
}

} // namespace

TEST(HeuristicConfigTest, LoadsDefaultFileAndRejectsBadInput) {
    const HeuristicConfig c = HeuristicConfig::from_json(read_file(std::string(TEST_DATA_DIR) + "/agents/heuristic_default.json"));
    EXPECT_EQ(c.agent_name, "rule_based_v1");
    EXPECT_EQ(c.min_drills_per_ore_patch, 2u);
    EXPECT_DOUBLE_EQ(c.weight_base_defense, 2.0);
    EXPECT_EQ(c.army_attack_threshold_units, 15u);

    EXPECT_THROW(HeuristicConfig::from_json("{"), std::invalid_argument);
    EXPECT_THROW(HeuristicConfig::from_json(R"({"agent_name": "x", "version": "1"})"), std::invalid_argument);
    std::string bad = read_file(std::string(TEST_DATA_DIR) + "/agents/heuristic_default.json");
    bad.replace(bad.find("0.35"), 4, "1.50"); // retreat ratio must be <= 1
    EXPECT_THROW(HeuristicConfig::from_json(bad), std::invalid_argument);
}

TEST(HeuristicAgentTest, BuildsEconomyDefenseAndDestroysIdleOpponent) {
    HeuristicAgent bot(1);
    const MatchSummary m = play(1, &bot, nullptr);
    EXPECT_EQ(m.result.reason, MatchEndReason::core_destroyed);
    EXPECT_EQ(m.result.winner_player_id, 1u);
    EXPECT_LT(m.result.finish_tick, 15000u) << "should win well before the timeout";
    EXPECT_GT(m.issued[1], 50u);
    EXPECT_EQ(m.rejected[1], 0u) << "every order goes through the mask, none should be rejected";
}

TEST(HeuristicAgentTest, PlaysIdenticallyFromEitherSide) {
    // Egocentric logic + mirror-symmetric simulation: the same game, rotated.
    HeuristicAgent as_p1(1), as_p2(2);
    const MatchSummary a = play(2, &as_p1, nullptr);
    const MatchSummary b = play(2, nullptr, &as_p2);
    EXPECT_EQ(b.result.winner_player_id, 2u);
    EXPECT_EQ(a.result.finish_tick, b.result.finish_tick);
    EXPECT_EQ(a.result.score_milli[1], b.result.score_milli[2]);
    EXPECT_EQ(a.issued[1], b.issued[2]);
}

TEST(HeuristicAgentTest, DeterministicAndBeatsRandomPlay) {
    const MatchSummary first = [] { HeuristicAgent bot(1); return play(3, &bot, nullptr); }();
    const MatchSummary again = [] { HeuristicAgent bot(1); return play(3, &bot, nullptr); }();
    EXPECT_EQ(first.final_hash, again.final_hash);

    // Against a random mask-valid opponent
    AgentEnv env(shared_config(), 4);
    HeuristicAgent bot(1);
    Rng rng(4);
    std::vector<uint8_t> mask(env.spec().mask_size);
    const AgentSpec& s = env.spec();
    const size_t hw = static_cast<size_t>(s.map_width) * s.map_height;
    while (!env.sim().is_finished()) {
        std::vector<AgentAction> a1 = bot.act(env);
        AgentAction a2{};
        env.action_mask(2, mask.data());
        // random rally / conveyor spam: cheap, always-valid noise
        std::vector<uint32_t> cells;
        const uint32_t off = (rng.next_range(0, 1) == 0) ? s.mask_rally : s.mask_conveyor;
        for (uint32_t c = 0; c < hw; ++c) if (mask[off + c]) cells.push_back(c);
        if (!cells.empty()) {
            const uint32_t c = cells[rng.next_range(0, static_cast<uint32_t>(cells.size() - 1))];
            a2 = AgentAction{static_cast<uint8_t>(off == s.mask_rally ? ActionType::set_rally : ActionType::build_conveyor),
                             static_cast<uint8_t>(c % s.map_width), static_cast<uint8_t>(c / s.map_width),
                             static_cast<uint8_t>(rng.next_range(0, 3))};
        }
        env.step(a1, std::span(&a2, 1));
    }
    EXPECT_EQ(env.sim().result().winner_player_id, 1u) << to_string(env.sim().result().reason);
}
