#include <gtest/gtest.h>
#include "ai/agent_env.hpp"
#include "sim/prng.hpp"
#include "sim/replay.hpp"
#include "sim/xxhash.hpp"

#include "test_helpers.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace slop;
using namespace slop::ai;
using namespace slop::test;

// ============================================================================
// XXH64 against the reference implementation (python-xxhash 3.x)
// ============================================================================

TEST(XXH64Test, MatchesReferenceVectors) {
    EXPECT_EQ(XXH64::hash(std::string_view{}), 0xEF46DB3751D8E999ULL);
    EXPECT_EQ(XXH64::hash(std::string_view{}, 12345), 0x95584AF7701F808DULL);
    EXPECT_EQ(XXH64::hash("abc"), 0x44BC2CF5AD770999ULL);
    EXPECT_EQ(XXH64::hash("abc", 12345), 0x01700E64F6F23509ULL);
    EXPECT_EQ(XXH64::hash("Nobody inspects the spammish repetition"), 0xFBCEA83C8A378BF1ULL);
    EXPECT_EQ(XXH64::hash("Nobody inspects the spammish repetition", 12345), 0x081A876428A9313BULL);
    std::vector<uint8_t> big(768);
    for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<uint8_t>(i % 256);
    EXPECT_EQ(XXH64::hash_bytes(big.data(), big.size()), 0x8E03C838C596036FULL);
    EXPECT_EQ(XXH64::hash_bytes(big.data(), big.size(), 12345), 0x6ECAC135863F12B2ULL);
}

TEST(StateHashTest, CanonicalImageHash) {
    const GameConfig& cfg = shared_config();
    Simulation a(cfg, 9), b(cfg, 9), c(cfg, 10);
    EXPECT_EQ(a.compute_state_hash(), b.compute_state_hash());
    EXPECT_NE(a.compute_state_hash(), c.compute_state_hash());

    ByteWriter w;
    a.serialize_state(w);
    ASSERT_GE(w.bytes().size(), 8u);
    EXPECT_EQ(w.bytes()[0], Simulation::kStateFormatVersion); // little-endian version first
    EXPECT_EQ(w.xxh64(), a.compute_state_hash());

    a.step({});
    EXPECT_NE(a.compute_state_hash(), b.compute_state_hash());
    b.step({});
    EXPECT_EQ(a.compute_state_hash(), b.compute_state_hash());
}

TEST(RulesHashTest, FingerprintsDataFiles) {
    const GameConfig& cfg = shared_config();
    EXPECT_NE(cfg.rules_hash, 0u);
    EXPECT_EQ(DataLoader::load_from_directory(TEST_DATA_DIR).rules_hash, cfg.rules_hash);
}

// ============================================================================
// Replays
// ============================================================================

namespace {

/// Picks a random order that player `p`'s mask allows (or a no-op).
AgentAction random_masked_action(const AgentEnv& env, uint8_t p, Rng& rng, std::vector<uint8_t>& mask) {
    const AgentSpec& s = env.spec();
    const size_t hw = static_cast<size_t>(s.map_width) * s.map_height;
    env.action_mask(p, mask.data());
    const uint8_t t = static_cast<uint8_t>(1 + rng.next_range(0, 5));
    if (!mask[s.mask_action_type + t]) return {};
    uint32_t off = 0;
    uint8_t param = 0;
    switch (static_cast<ActionType>(t)) {
        case ActionType::build: {
            std::vector<uint8_t> types;
            for (uint32_t b = 0; b < s.num_building_types; ++b) {
                const uint8_t* plane = mask.data() + s.mask_build + b * hw;
                if (std::any_of(plane, plane + hw, [](uint8_t m) { return m != 0; })) types.push_back(static_cast<uint8_t>(b));
            }
            param = types[rng.next_range(0, static_cast<uint32_t>(types.size() - 1))];
            off = s.mask_build + param * static_cast<uint32_t>(hw);
            break;
        }
        case ActionType::build_conveyor: off = s.mask_conveyor; param = static_cast<uint8_t>(rng.next_range(0, 3)); break;
        case ActionType::demolish: off = s.mask_demolish; break;
        case ActionType::set_recipe: off = s.mask_recipe_tile; param = static_cast<uint8_t>(rng.next_range(0, s.num_recipes - 1)); break;
        case ActionType::produce_unit: {
            off = s.mask_produce_tile;
            std::vector<uint8_t> ok;
            for (uint32_t u = 0; u < s.num_unit_types; ++u) if (mask[s.mask_unit_param + u]) ok.push_back(static_cast<uint8_t>(u));
            param = ok[rng.next_range(0, static_cast<uint32_t>(ok.size() - 1))];
            break;
        }
        default: off = s.mask_rally; break;
    }
    std::vector<uint32_t> cells;
    for (uint32_t c = 0; c < hw; ++c) if (mask[off + c]) cells.push_back(c);
    const uint32_t c = cells[rng.next_range(0, static_cast<uint32_t>(cells.size() - 1))];
    return AgentAction{t, static_cast<uint8_t>(c % s.map_width), static_cast<uint8_t>(c / s.map_width), param};
}

} // namespace

class ReplayTest : public ::testing::Test {
protected:
    void SetUp() override {
        GameConfig cfg = DataLoader::load_from_directory(TEST_DATA_DIR);
        cfg.simulation.max_match_ticks = 1500; // short match that ends by timeout
        config = cfg;
    }

    /// Plays a random (mask-valid) match with recording on.
    Replay record_random_match(uint64_t seed, int max_steps = 1000) {
        AgentEnv env(config, seed);
        env.start_recording({"rand_a", "random"}, {"rand_b", "random"});
        Rng rng(seed * 7 + 1);
        std::vector<uint8_t> mask(env.spec().mask_size);
        for (int i = 0; i < max_steps && !env.sim().is_finished(); ++i) {
            AgentAction a1 = random_masked_action(env, 1, rng, mask);
            AgentAction a2 = random_masked_action(env, 2, rng, mask);
            env.step(std::span(&a1, 1), std::span(&a2, 1));
        }
        final_hash = env.sim().compute_state_hash();
        return env.replay();
    }

    GameConfig config;
    uint64_t final_hash{0};
};

TEST_F(ReplayTest, CommandJsonRoundTripsEveryType) {
    Replay r;
    r.command_log.push_back({0, 1, {
        PlayerCommand{.type = CommandType::build, .building_type = config.building_type_id("turret"), .pos = {20, 21}},
        PlayerCommand{.type = CommandType::build_conveyor, .pos = {3, 4}, .direction = Direction::left},
        PlayerCommand{.type = CommandType::demolish, .pos = {5, 6}},
        PlayerCommand{.type = CommandType::set_recipe, .pos = {7, 8}, .recipe = config.recipe_id("recipe_circuit")},
        PlayerCommand{.type = CommandType::produce_unit, .pos = {9, 10}, .unit_type = config.unit_type_id("tank_unit")},
        PlayerCommand{.type = CommandType::set_rally_point, .pos = {60, 61}},
        PlayerCommand{.type = CommandType::build, .building_type = BuildingTypeId::invalid(), .pos = {1, 1}},
    }});
    const std::string text = replay_to_json(r, config);
    const nlohmann::json j = nlohmann::json::parse(text);
    const auto& cmds = j["command_log"][0]["commands"];
    EXPECT_EQ(cmds[0]["building_type"], "turret");
    EXPECT_EQ(cmds[1]["direction"], "dir_left");
    EXPECT_EQ(cmds[3]["recipe_id"], "recipe_circuit");
    EXPECT_EQ(cmds[4]["factory_tile_x"], 9);
    EXPECT_EQ(cmds[5]["target_tile_y"], 61);

    const Replay back = replay_from_json(text, config);
    ASSERT_EQ(back.command_log.size(), 1u);
    const auto& a = r.command_log[0].commands;
    const auto& b = back.command_log[0].commands;
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].type, b[i].type) << i;
        EXPECT_EQ(a[i].pos, b[i].pos) << i;
        EXPECT_EQ(a[i].direction, b[i].direction) << i;
        EXPECT_EQ(a[i].building_type, b[i].building_type) << i;
        EXPECT_EQ(a[i].recipe, b[i].recipe) << i;
        EXPECT_EQ(a[i].unit_type, b[i].unit_type) << i;
    }
}

TEST_F(ReplayTest, RecordedMatchVerifies) {
    const Replay r = record_random_match(31);
    ASSERT_TRUE(r.outcome.has_value()) << "match should end by timeout at 1500";
    EXPECT_EQ(r.outcome->finish_tick, 1500u);
    EXPECT_EQ(r.checkpoints.front().tick, 0u);
    EXPECT_EQ(r.checkpoints.back().tick, 1500u);
    EXPECT_EQ(r.checkpoints.size(), 1500u / 100u + 1u);
    EXPECT_EQ(r.checkpoints.back().state_hash, final_hash);
    EXPECT_GT(r.command_log.size(), 50u);
    EXPECT_EQ(r.rules_spec_hash, config.rules_hash);

    // Through JSON and back, then re-simulated from scratch
    const Replay parsed = replay_from_json(replay_to_json(r, config), config);
    const ReplayVerification v = verify_replay(parsed, config);
    EXPECT_TRUE(v.ok) << v.message;
    EXPECT_EQ(v.ticks_simulated, 1500u);
    EXPECT_EQ(v.checkpoints_verified, r.checkpoints.size());
    EXPECT_EQ(v.result.reason, r.outcome->reason);
}

TEST_F(ReplayTest, TamperedCommandIsCaughtAtTheNextCheckpoint) {
    Replay r = record_random_match(32);
    // Move the first build command one tile: the world diverges from there on.
    for (auto& e : r.command_log) {
        auto it = std::find_if(e.commands.begin(), e.commands.end(),
                               [](const PlayerCommand& c) { return c.type == CommandType::build_conveyor; });
        if (it != e.commands.end()) {
            it->direction = (it->direction == Direction::up) ? Direction::down : Direction::up;
            const ReplayVerification v = verify_replay(r, config);
            ASSERT_FALSE(v.ok);
            ASSERT_TRUE(v.desync_tick.has_value()) << v.message;
            EXPECT_GT(*v.desync_tick, e.tick);
            EXPECT_LE(*v.desync_tick, (e.tick / 100 + 1) * 100);
            EXPECT_NE(v.message.find("desync"), std::string::npos);
            return;
        }
    }
    FAIL() << "random match produced no conveyor command";
}

TEST_F(ReplayTest, TamperedCheckpointPinpointsTheTick) {
    Replay r = record_random_match(33, 300);
    ASSERT_GT(r.checkpoints.size(), 5u);
    r.checkpoints[4].state_hash ^= 1;
    const ReplayVerification v = verify_replay(r, config);
    EXPECT_FALSE(v.ok);
    ASSERT_TRUE(v.desync_tick.has_value());
    EXPECT_EQ(*v.desync_tick, r.checkpoints[4].tick);
    EXPECT_EQ(v.checkpoints_verified, 4u);
}

TEST_F(ReplayTest, RejectsWrongRulesSeedAndOutcome) {
    const Replay good = record_random_match(34, 200);
    ASSERT_TRUE(verify_replay(good, config).ok);

    GameConfig other_rules = config;
    other_rules.rules_hash ^= 0xFF;
    ReplayVerification v = verify_replay(good, other_rules);
    EXPECT_FALSE(v.ok);
    EXPECT_NE(v.message.find("rules mismatch"), std::string::npos) << v.message;

    Replay wrong_seed = good;
    wrong_seed.seed += 1;
    v = verify_replay(wrong_seed, config);
    EXPECT_FALSE(v.ok);
    EXPECT_NE(v.message.find("map mismatch"), std::string::npos) << v.message;

    Replay wrong_outcome = good;
    ASSERT_TRUE(wrong_outcome.outcome.has_value());
    wrong_outcome.outcome->winner_player_id = 1;
    wrong_outcome.outcome->reason = MatchEndReason::core_destroyed;
    v = verify_replay(wrong_outcome, config);
    EXPECT_FALSE(v.ok);
    EXPECT_NE(v.message.find("outcome mismatch"), std::string::npos) << v.message;
}

TEST_F(ReplayTest, UnfinishedReplayVerifiesUpToLastCheckpoint) {
    AgentEnv env(config, 35);
    env.start_recording({}, {});
    AgentAction rally{static_cast<uint8_t>(ActionType::set_rally), 40, 40, 0};
    for (int i = 0; i < 20; ++i) env.step(std::span(&rally, 1), {});
    ASSERT_FALSE(env.replay().outcome.has_value());
    const std::string text = replay_to_json(env.replay(), config);
    EXPECT_NE(text.find("\"unfinished\""), std::string::npos);
    const ReplayVerification v = verify_replay(replay_from_json(text, config), config);
    EXPECT_TRUE(v.ok) << v.message;
    EXPECT_EQ(v.checkpoints_verified, 4u); // ticks 0, 100, 200, 300
}

TEST_F(ReplayTest, MalformedInputThrows) {
    EXPECT_THROW((void)replay_from_json("{", config), ReplayError);
    EXPECT_THROW((void)replay_from_json(R"({"replay_version": 99})", config), ReplayError);
    Replay r;
    std::string text = replay_to_json(r, config);
    const auto pos = text.find("\"seed\"");
    ASSERT_NE(pos, std::string::npos);
    EXPECT_NO_THROW((void)replay_from_json(text, config));
    nlohmann::json j = nlohmann::json::parse(text);
    j["command_log"] = {{{"tick", 0}, {"player_id", 1}, {"commands", {{{"command_type", "teleport"}}}}}};
    EXPECT_THROW((void)replay_from_json(j.dump(), config), ReplayError);
    j["command_log"] = nlohmann::json::array();
    j["state_checkpoints"] = {{{"tick", 0}, {"state_hash_xxh64", "XYZ"}}};
    EXPECT_THROW((void)replay_from_json(j.dump(), config), ReplayError);
}

TEST_F(ReplayTest, RecordingMustStartAtTickZero) {
    AgentEnv env(config, 36);
    env.step({}, {});
    EXPECT_THROW(env.start_recording({}, {}), ReplayError);
    env.reset(36);
    EXPECT_NO_THROW(env.start_recording({}, {}));
}
