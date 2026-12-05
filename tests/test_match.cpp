#include <gtest/gtest.h>
#include "sim/match.hpp"
#include "sim/simulation.hpp"

#include "test_helpers.hpp"

using namespace slop;
using namespace slop::test;

// ============================================================================
// evaluate_match: pure decision logic (docs/06 §2)
// ============================================================================

namespace {
constexpr std::array<bool, 3> kBothAlive{false, true, true};
constexpr std::array<uint32_t, 3> kFullHp{0, 10000, 10000};
constexpr std::array<int64_t, 3> kEqualScore{0, 610000, 610000};
} // namespace

TEST(MatchRulesTest, OngoingWhileBothCoresStandBeforeTimeout) {
    MatchResult r = evaluate_match(17999, 18000, kBothAlive, kFullHp, kEqualScore);
    EXPECT_FALSE(r.finished);
    EXPECT_EQ(r.reason, MatchEndReason::none);
}

TEST(MatchRulesTest, SingleCoreDestroyed) {
    MatchResult r = evaluate_match(500, 18000, {false, false, true}, {0, 0, 10000}, {0, 999999, 1});
    EXPECT_TRUE(r.finished);
    EXPECT_EQ(r.winner_player_id, 2u);
    EXPECT_EQ(r.reason, MatchEndReason::core_destroyed);
    EXPECT_EQ(r.finish_tick, 500u);

    r = evaluate_match(18000, 18000, {false, true, false}, {0, 1, 0}, kEqualScore);
    EXPECT_EQ(r.winner_player_id, 1u) << "destruction outranks the timeout tiebreak";
    EXPECT_EQ(r.reason, MatchEndReason::core_destroyed);
}

TEST(MatchRulesTest, MutualDestructionDecidedByScoreOrDraw) {
    const std::array<bool, 3> both_dead{false, false, false};
    MatchResult r = evaluate_match(700, 18000, both_dead, {0, 0, 0}, {0, 100, 2500});
    EXPECT_EQ(r.winner_player_id, 2u);
    EXPECT_EQ(r.reason, MatchEndReason::mutual_destruction);

    r = evaluate_match(700, 18000, both_dead, {0, 0, 0}, {0, 100, 100});
    EXPECT_TRUE(r.finished);
    EXPECT_EQ(r.winner_player_id, 0u);
    EXPECT_EQ(r.reason, MatchEndReason::draw);
}

TEST(MatchRulesTest, TimeoutTiebreakOrder) {
    // 1. Core HP
    MatchResult r = evaluate_match(18000, 18000, kBothAlive, {0, 9000, 9500}, {0, 999999, 0});
    EXPECT_EQ(r.winner_player_id, 2u);
    EXPECT_EQ(r.reason, MatchEndReason::timeout_core_hp);
    // 2. Score
    r = evaluate_match(18000, 18000, kBothAlive, kFullHp, {0, 610001, 610000});
    EXPECT_EQ(r.winner_player_id, 1u);
    EXPECT_EQ(r.reason, MatchEndReason::timeout_score);
    // 3. Draw
    r = evaluate_match(18000, 18000, kBothAlive, kFullHp, kEqualScore);
    EXPECT_EQ(r.winner_player_id, 0u);
    EXPECT_EQ(r.reason, MatchEndReason::draw);
    EXPECT_EQ(r.score_milli, kEqualScore);
}

TEST(MatchRulesTest, ReasonNamesMatchReplaySchema) {
    EXPECT_STREQ(to_string(MatchEndReason::core_destroyed), "core_destroyed");
    EXPECT_STREQ(to_string(MatchEndReason::mutual_destruction), "mutual_destruction");
    EXPECT_STREQ(to_string(MatchEndReason::timeout_core_hp), "timeout_core_hp");
    EXPECT_STREQ(to_string(MatchEndReason::timeout_score), "timeout_score");
    EXPECT_STREQ(to_string(MatchEndReason::draw), "draw");
}

// ============================================================================
// Score (net worth)
// ============================================================================

class MatchSimTest : public ::testing::Test {
protected:
    void SetUp() override { config = DataLoader::load_from_directory(TEST_DATA_DIR); }

    static PlayerCommand build_cmd(std::string_view type, Vec2i pos) {
        return PlayerCommand{.type = CommandType::build, .building_type = B(type), .pos = pos};
    }

    GameConfig config;
};

TEST_F(MatchSimTest, ItemScoreValuesLoaded) {
    EXPECT_EQ(config.find_item("iron_ore")->score_value, 1u);
    EXPECT_EQ(config.find_item("iron_plate")->score_value, 3u);
    EXPECT_EQ(config.find_item("ammo_pack")->score_value, 8u);
    EXPECT_EQ(config.find_item("circuit")->score_value, 10u);
    EXPECT_EQ(cost_value(config, config.find_unit("scout_unit")->cost), 27);   // 5x3 + 4x3
    EXPECT_EQ(cost_value(config, config.find_unit("tank_unit")->cost), 80);    // 15x3 + 5x3 + 2x10
}

TEST_F(MatchSimTest, NetWorthScore) {
    Simulation sim(config, 1337ULL);
    // Starting core: 100 x 3 + 50 x 3 + 20 x 8 = 610
    EXPECT_EQ(sim.player_score_milli(1), 610'000);
    EXPECT_EQ(sim.player_score_milli(2), 610'000);

    // Building converts stored items into an equally valued building (wall = 4 plates = 12)
    ASSERT_EQ(sim.step({build_cmd("wall", {22, 22})}).rejected_commands_p1, 0u);
    EXPECT_EQ(sim.player_score_milli(1), 610'000);

    // Half-damaged wall is worth 0.75 of its cost: 12 -> 9
    Building* wall = sim.buildings_mut().get_building_at({22, 22});
    wall->current_health = wall->max_health / 2;
    EXPECT_EQ(sim.player_score_milli(1), 607'000);

    // Units count with the same health scaling
    Handle scout = sim.units_mut().spawn_unit(1, U("scout_unit"), sim.units().tile_center({30, 30}));
    EXPECT_EQ(sim.player_score_milli(1), 634'000);
    sim.units_mut().get_unit(scout)->current_health = 0; // 27 x 0.5 = 13.5
    EXPECT_EQ(sim.player_score_milli(1), 620'500);

    // Items on the player's conveyors count; player 2 is unaffected
    PlayerCommand conv{.type = CommandType::build_conveyor, .pos = {25, 25}, .direction = Direction::right};
    ASSERT_EQ(sim.step({conv}).rejected_commands_p1, 0u);
    const int64_t before = sim.player_score_milli(1);
    ASSERT_TRUE(sim.conveyors_mut().inject_item({25, 25}, I("circuit")));
    EXPECT_EQ(sim.player_score_milli(1), before + 10'000);
    EXPECT_EQ(sim.player_score_milli(2), 610'000);
}

// ============================================================================
// Victory conditions inside the simulation
// ============================================================================

TEST_F(MatchSimTest, CoreDestructionEndsMatchAndFreezesSimulation) {
    Simulation sim(config, 1337ULL);
    for (int i = 0; i < 10; ++i) sim.step({});
    EXPECT_FALSE(sim.is_finished());

    sim.buildings_mut().get_core(2)->current_health = 0;
    StepStats st = sim.step({});
    EXPECT_TRUE(st.match_finished);
    ASSERT_TRUE(sim.is_finished());
    EXPECT_EQ(sim.result().winner_player_id, 1u);
    EXPECT_EQ(sim.result().reason, MatchEndReason::core_destroyed);
    EXPECT_EQ(sim.result().finish_tick, 11u);
    EXPECT_EQ(sim.buildings().get_core(2), nullptr);

    // Further steps change nothing
    const uint64_t hash = sim.compute_state_hash();
    st = sim.step({build_cmd("wall", {22, 22})});
    EXPECT_TRUE(st.match_finished);
    EXPECT_EQ(sim.current_tick(), 11u);
    EXPECT_EQ(sim.compute_state_hash(), hash);
    EXPECT_EQ(sim.buildings().get_building_at({22, 22}), nullptr);
}

TEST_F(MatchSimTest, MutualDestruction) {
    // Symmetric map and empty bases: a draw
    {
        Simulation sim(config, 1337ULL);
        sim.buildings_mut().get_core(1)->current_health = 0;
        sim.buildings_mut().get_core(2)->current_health = 0;
        sim.step({});
        ASSERT_TRUE(sim.is_finished());
        EXPECT_EQ(sim.result().winner_player_id, 0u);
        EXPECT_EQ(sim.result().reason, MatchEndReason::draw);
    }
    // Player 1 owns one more scout: wins on score
    {
        Simulation sim(config, 1337ULL);
        sim.units_mut().spawn_unit(1, U("scout_unit"), sim.units().tile_center({30, 30}));
        sim.buildings_mut().get_core(1)->current_health = 0;
        sim.buildings_mut().get_core(2)->current_health = 0;
        sim.step({});
        ASSERT_TRUE(sim.is_finished());
        EXPECT_EQ(sim.result().winner_player_id, 1u);
        EXPECT_EQ(sim.result().reason, MatchEndReason::mutual_destruction);
        EXPECT_GT(sim.result().score_milli[1], sim.result().score_milli[2]);
    }
}

TEST_F(MatchSimTest, TimeoutTiebreaks) {
    config.simulation.max_match_ticks = 50;

    {   // Fully symmetric -> draw exactly at the limit
        Simulation sim(config, 1337ULL);
        for (int i = 0; i < 49; ++i) EXPECT_FALSE(sim.step({}).match_finished);
        EXPECT_TRUE(sim.step({}).match_finished);
        EXPECT_EQ(sim.result().finish_tick, 50u);
        EXPECT_EQ(sim.result().reason, MatchEndReason::draw);
        EXPECT_EQ(sim.result().score_milli[1], 610'000);
    }
    {   // Core HP decides first, even against a better score
        Simulation sim(config, 1337ULL);
        sim.buildings_mut().get_core(2)->current_health -= 1;
        sim.buildings_mut().get_core(2)->inventory.add(I("circuit"), 500);
        for (int i = 0; i < 50; ++i) sim.step({});
        EXPECT_EQ(sim.result().winner_player_id, 1u);
        EXPECT_EQ(sim.result().reason, MatchEndReason::timeout_core_hp);
    }
    {   // Equal HP -> score
        Simulation sim(config, 1337ULL);
        sim.buildings_mut().get_core(2)->inventory.add(I("iron_ore"), 1);
        for (int i = 0; i < 50; ++i) sim.step({});
        EXPECT_EQ(sim.result().winner_player_id, 2u);
        EXPECT_EQ(sim.result().reason, MatchEndReason::timeout_score);
        EXPECT_EQ(sim.result().score_milli[2] - sim.result().score_milli[1], 1'000);
    }
}

TEST_F(MatchSimTest, SiegeTanksDestroyUndefendedCore) {
    Simulation sim(config, 1337ULL);
    const Building* core2 = sim.buildings().get_core(2);
    ASSERT_NE(core2, nullptr);

    // Six player-1 tanks on passable tiles 5-8 tiles from the enemy core
    int spawned = 0;
    for (int32_t y = 100; y <= 106 && spawned < 6; ++y) {
        for (int32_t x = 100; x <= 106 && spawned < 6; x += 2) {
            const Vec2i t{x, y};
            if (!sim.units().tile_passable(t)) continue;
            if (sim.units_mut().spawn_unit(1, U("tank_unit"), sim.units().tile_center(t)).is_valid()) ++spawned;
        }
    }
    ASSERT_EQ(spawned, 6);

    int ticks = 0;
    while (!sim.is_finished() && ticks < 3000) {
        sim.step({});
        ++ticks;
    }
    ASSERT_TRUE(sim.is_finished());
    EXPECT_EQ(sim.result().winner_player_id, 1u);
    EXPECT_EQ(sim.result().reason, MatchEndReason::core_destroyed);
    // 10000 HP / (60 x 2.0 = 120 per shell) = 84 shells; 6 tanks x 1 shell / 45 ticks
    EXPECT_GT(sim.result().finish_tick, 84u / 6u * 45u);
    EXPECT_GT(sim.combat().stats().damage_to_buildings, 9999u);
}
