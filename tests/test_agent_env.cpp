#include <gtest/gtest.h>
#include "ai/agent_env.hpp"
#include "sim/prng.hpp"

#include "test_helpers.hpp"

#include <algorithm>
#include <memory>
#include <vector>

using namespace slop;
using namespace slop::ai;
using namespace slop::test;

namespace {

/// Observation + mask buffers for one player.
struct View {
    std::vector<float> spatial;
    std::vector<float> dense;
    std::vector<uint8_t> mask;

    explicit View(const AgentSpec& s)
        : spatial(static_cast<size_t>(s.spatial_channels) * s.map_width * s.map_height),
          dense(s.dense_size),
          mask(s.mask_size) {}

    void read(const AgentEnv& env, uint8_t player) {
        env.observe(player, spatial.data(), dense.data());
        env.action_mask(player, mask.data());
    }
};

AgentAction act(ActionType t, int x, int y, int param = 0) {
    return AgentAction{static_cast<uint8_t>(t), static_cast<uint8_t>(x), static_cast<uint8_t>(y), static_cast<uint8_t>(param)};
}

} // namespace

class AgentEnvTest : public ::testing::Test {
protected:
    void SetUp() override {
        env = std::make_unique<AgentEnv>(DataLoader::load_from_directory(TEST_DATA_DIR), 1337ULL);
    }

    const AgentSpec& spec() const { return env->spec(); }
    size_t hw() const { return static_cast<size_t>(spec().map_width) * spec().map_height; }
    uint8_t type_id(std::string_view b) const { return static_cast<uint8_t>(B(b).index()); }

    bool step1(AgentAction a1, AgentAction a2 = {}) {
        return env->step(std::span<const AgentAction>(&a1, 1), std::span<const AgentAction>(&a2, 1));
    }

    std::unique_ptr<AgentEnv> env;
};

// ---------------------------------------------------------------------------
// Spec and frames
// ---------------------------------------------------------------------------

TEST_F(AgentEnvTest, SpecMatchesConfig) {
    const AgentSpec& s = spec();
    EXPECT_EQ(s.map_width, 128u);
    EXPECT_EQ(s.map_height, 128u);
    EXPECT_EQ(s.num_building_types, 9u);
    EXPECT_EQ(s.spatial_channels, 10u + 9u);
    EXPECT_EQ(s.dense_size, 64u);
    EXPECT_EQ(s.num_action_types, 7u);
    EXPECT_EQ(s.max_actions_per_step, 4u);
    EXPECT_EQ(s.action_interval_ticks, 15u);
    EXPECT_EQ(s.param_size, 9u);

    // Mask blocks are contiguous and in order
    EXPECT_EQ(s.mask_action_type, 0u);
    EXPECT_EQ(s.mask_build, 7u);
    EXPECT_EQ(s.mask_conveyor, s.mask_build + 9u * hw());
    EXPECT_EQ(s.mask_demolish, s.mask_conveyor + hw());
    EXPECT_EQ(s.mask_recipe_tile, s.mask_demolish + hw());
    EXPECT_EQ(s.mask_recipe_param, s.mask_recipe_tile + hw());
    EXPECT_EQ(s.mask_produce_tile, s.mask_recipe_param + s.num_recipes);
    EXPECT_EQ(s.mask_unit_param, s.mask_produce_tile + hw());
    EXPECT_EQ(s.mask_rally, s.mask_unit_param + s.num_unit_types);
    EXPECT_EQ(s.mask_size, s.mask_rally + hw());
}

TEST(EgoFrameTest, RotationIsSelfInverseAndMapsCoresOntoEachOther) {
    EgoFrame p1(128, 128, 1), p2(128, 128, 2);
    EXPECT_EQ(p1.tile({5, 7}), (Vec2i{5, 7}));
    EXPECT_EQ(p2.tile({5, 7}), (Vec2i{122, 120}));
    EXPECT_EQ(p2.tile(p2.tile({5, 7})), (Vec2i{5, 7}));
    // Player 2's 4x4 core at (108,108) is at (16,16) in its own frame
    EXPECT_EQ(p2.footprint({108, 108}, 4, 4), (Vec2i{16, 16}));
    EXPECT_EQ(p2.footprint(p2.footprint({3, 9}, 3, 2), 3, 2), (Vec2i{3, 9}));
    EXPECT_EQ(p2.direction(Direction::up), Direction::down);
    EXPECT_EQ(p2.direction(Direction::left), Direction::right);
    EXPECT_EQ(p1.direction(Direction::left), Direction::left);
}

// ---------------------------------------------------------------------------
// Observations
// ---------------------------------------------------------------------------

TEST_F(AgentEnvTest, BothPlayersSeeTheSameWorldAtStart) {
    View v1(spec()), v2(spec());
    v1.read(*env, 1);
    v2.read(*env, 2);
    EXPECT_EQ(v1.spatial, v2.spatial) << "symmetric map + ego frame => identical observations";
    EXPECT_EQ(v1.dense, v2.dense);
    EXPECT_EQ(v1.mask, v2.mask);

    // Own core in the top-left corner, enemy core in the bottom-right, for both players
    auto cell = [&](const View& v, uint32_t ch, int x, int y) {
        return v.spatial[ch * hw() + static_cast<size_t>(y) * 128 + static_cast<size_t>(x)];
    };
    const uint32_t core_ch = channel::building_type_base + B("core").index();
    for (const View* v : {&v1, &v2}) {
        EXPECT_FLOAT_EQ(cell(*v, channel::friendly_buildings, 17, 17), 1.0f);
        EXPECT_FLOAT_EQ(cell(*v, channel::enemy_buildings, 110, 110), 1.0f);
        EXPECT_FLOAT_EQ(cell(*v, core_ch, 17, 17), 1.0f);
        EXPECT_FLOAT_EQ(cell(*v, core_ch, 110, 110), -1.0f);
        EXPECT_FLOAT_EQ(cell(*v, channel::friendly_buildings, 110, 110), 0.0f);
    }
}

TEST_F(AgentEnvTest, DenseFeaturesLayout) {
    View v(spec());
    v.read(*env, 1);
    const auto& d = v.dense;
    EXPECT_FLOAT_EQ(d[0], 0.0f);                    // progress
    EXPECT_FLOAT_EQ(d[1], 1.0f);                    // own core hp
    EXPECT_FLOAT_EQ(d[2], 1.0f);                    // enemy core hp
    const size_t items = 3;
    EXPECT_FLOAT_EQ(d[items + I("iron_plate").index()], 0.1f);  // 100 / 1000
    EXPECT_FLOAT_EQ(d[items + I("ammo_pack").index()], 0.02f);
    const size_t income = items + spec().num_items;
    EXPECT_FLOAT_EQ(d[income + I("iron_plate").index()], 0.0f);
    const size_t army = income + spec().num_items;
    EXPECT_FLOAT_EQ(d[army + 0], 0.0f);              // units / cap
    EXPECT_FLOAT_EQ(d[army + 1], 10.0f / 50.0f);     // cap / 50
    const size_t counts = army + 4;
    EXPECT_FLOAT_EQ(d[counts + B("core").index()], 1.0f / 50.0f);                       // own
    EXPECT_FLOAT_EQ(d[counts + spec().num_building_types + B("core").index()], 1.0f / 50.0f); // enemy
    const size_t scores = counts + 2 * spec().num_building_types;
    EXPECT_FLOAT_EQ(d[scores], 610.0f / 10000.0f);
    for (size_t i = scores + 3; i < d.size(); ++i) EXPECT_EQ(d[i], 0.0f) << "reserved slot " << i;

    // Income reflects spending: a wall costs 4 iron plates
    ASSERT_TRUE(step1(act(ActionType::build, 22, 22, type_id("wall"))));
    v.read(*env, 1);
    EXPECT_FLOAT_EQ(v.dense[income + I("iron_plate").index()], -4.0f / 100.0f);
    EXPECT_FLOAT_EQ(v.dense[0], 15.0f / 18000.0f);
}

TEST_F(AgentEnvTest, MirroredOrdersKeepObservationsIdentical) {
    // Both players issue the same ego-frame orders: walls, a turret, a conveyor line, a rally.
    const std::vector<AgentAction> script = {
        act(ActionType::build, 22, 22, type_id("wall")),
        act(ActionType::build, 24, 20, type_id("turret")),
        act(ActionType::build_conveyor, 21, 17, 1),
        act(ActionType::build_conveyor, 22, 17, 2),
        act(ActionType::set_rally, 40, 40),
    };
    for (const AgentAction& a : script) {
        step1(a, a);
        EXPECT_EQ(env->last_step().rejected[1], 0u);
        EXPECT_EQ(env->last_step().rejected[2], 0u);
    }
    // World positions are mirrored
    EXPECT_NE(env->sim().buildings().get_building_at({22, 22}), nullptr);
    EXPECT_NE(env->sim().buildings().get_building_at({105, 105}), nullptr);
    // Player 2's ego (21,17) "right" is world (106,110) "left"; ego (22,17) "down" is world (105,110) "up"
    const Building* conv_a = env->sim().buildings().get_building_at({106, 110});
    const Building* conv_b = env->sim().buildings().get_building_at({105, 110});
    ASSERT_NE(conv_a, nullptr);
    ASSERT_NE(conv_b, nullptr);
    EXPECT_EQ(conv_a->direction, Direction::left);
    EXPECT_EQ(conv_b->direction, Direction::up);

    View v1(spec()), v2(spec());
    v1.read(*env, 1);
    v2.read(*env, 2);
    EXPECT_EQ(v1.spatial, v2.spatial);
    EXPECT_EQ(v1.dense, v2.dense);
    EXPECT_EQ(v1.mask, v2.mask);
}

// ---------------------------------------------------------------------------
// Actions and masks
// ---------------------------------------------------------------------------

TEST_F(AgentEnvTest, StepAdvancesOneDecisionInterval) {
    EXPECT_TRUE(step1({}));
    EXPECT_EQ(env->sim().current_tick(), 15u);
    EXPECT_EQ(env->last_step().ticks_advanced, 15u);
}

TEST_F(AgentEnvTest, MalformedAndExcessActionsAreRejected) {
    const uint8_t wall = type_id("wall");
    std::vector<AgentAction> p1 = {
        act(ActionType::noop, 0, 0),                        // ignored, not rejected
        act(ActionType::build, 200, 5, wall),               // off-map
        AgentAction{9, 1, 1, 0},                             // unknown type
        act(ActionType::build, 30, 30, type_id("core")),    // pre-placed only
        act(ActionType::build_conveyor, 30, 30, 1),         // index 4: beyond K = 4
        act(ActionType::build, 22, 22, wall),               // index 5: beyond K = 4
    };
    env->step(p1, {});
    // Orders at index >= max_actions_per_step are rejected without executing
    EXPECT_EQ(env->last_step().rejected[1], 5u);
    EXPECT_EQ(env->sim().buildings().get_building_at({22, 22}), nullptr);
    EXPECT_EQ(env->sim().buildings().get_building_at({30, 30}), nullptr);

    // Building a conveyor through ACTION_BUILD is malformed (needs a direction)
    PlayerCommand cmd;
    EXPECT_FALSE(env->decode(1, act(ActionType::build, 30, 30, type_id("conveyor")), cmd));
    EXPECT_FALSE(env->decode(1, act(ActionType::set_recipe, 30, 30, 200), cmd));
    EXPECT_FALSE(env->decode(1, act(ActionType::produce_unit, 30, 30, 200), cmd));
}

TEST_F(AgentEnvTest, MaskedValidActionsAreAccepted) {
    // Random agents that only pick mask-valid orders must never be rejected.
    Rng rng(99);
    View v(spec());
    const auto& s = spec();
    const uint32_t W = s.map_width;

    // Give both players plenty of resources so every action type shows up.
    for (uint8_t p = 1; p <= 2; ++p) {
        Building* core = env->sim_mut().buildings_mut().get_core(p);
        for (size_t i = 0; i < env->config().items.size(); ++i) core->inventory.add(ItemId::from_index(i), 1000);
    }

    auto pick = [&](uint8_t player, uint32_t type_counts[]) -> AgentAction {
        v.read(*env, player);
        std::vector<uint8_t> types;
        for (uint8_t t = 1; t < s.num_action_types; ++t)
            if (v.mask[s.mask_action_type + t]) types.push_back(t);
        if (types.empty()) return {};
        const uint8_t t = types[rng.next_range(0, static_cast<uint32_t>(types.size() - 1))];
        ++type_counts[t];

        auto pick_tile = [&](uint32_t offset) {
            std::vector<uint32_t> cells;
            for (uint32_t i = 0; i < hw(); ++i) if (v.mask[offset + i]) cells.push_back(i);
            uint32_t c = cells[rng.next_range(0, static_cast<uint32_t>(cells.size() - 1))];
            return std::pair<uint8_t, uint8_t>(static_cast<uint8_t>(c % W), static_cast<uint8_t>(c / W));
        };
        auto pick_param = [&](uint32_t offset, uint32_t n) {
            std::vector<uint8_t> ok;
            for (uint32_t i = 0; i < n; ++i) if (v.mask[offset + i]) ok.push_back(static_cast<uint8_t>(i));
            return ok[rng.next_range(0, static_cast<uint32_t>(ok.size() - 1))];
        };

        switch (static_cast<ActionType>(t)) {
            case ActionType::build: {
                std::vector<uint8_t> btypes;
                for (uint32_t b = 0; b < s.num_building_types; ++b) {
                    const uint8_t* plane = v.mask.data() + s.mask_build + b * hw();
                    if (std::any_of(plane, plane + hw(), [](uint8_t m) { return m != 0; })) btypes.push_back(static_cast<uint8_t>(b));
                }
                const uint8_t b = btypes[rng.next_range(0, static_cast<uint32_t>(btypes.size() - 1))];
                auto [x, y] = pick_tile(s.mask_build + b * static_cast<uint32_t>(hw()));
                return act(ActionType::build, x, y, b);
            }
            case ActionType::build_conveyor: {
                auto [x, y] = pick_tile(s.mask_conveyor);
                return act(ActionType::build_conveyor, x, y, static_cast<int>(rng.next_range(0, 3)));
            }
            case ActionType::demolish: { auto [x, y] = pick_tile(s.mask_demolish); return act(ActionType::demolish, x, y); }
            case ActionType::set_recipe: {
                auto [x, y] = pick_tile(s.mask_recipe_tile);
                return act(ActionType::set_recipe, x, y, pick_param(s.mask_recipe_param, s.num_recipes));
            }
            case ActionType::produce_unit: {
                auto [x, y] = pick_tile(s.mask_produce_tile);
                return act(ActionType::produce_unit, x, y, pick_param(s.mask_unit_param, s.num_unit_types));
            }
            case ActionType::set_rally: { auto [x, y] = pick_tile(s.mask_rally); return act(ActionType::set_rally, x, y); }
            default: return {};
        }
    };

    uint32_t counts[2][8] = {};
    for (int i = 0; i < 300 && !env->sim().is_finished(); ++i) {
        // Bias toward building early on so factories exist for recipe / unit orders
        AgentAction a1 = pick(1, counts[0]);
        AgentAction a2 = pick(2, counts[1]);
        step1(a1, a2);
        ASSERT_EQ(env->last_step().rejected[1], 0u) << "step " << i << " type " << int(a1.action_type)
            << " at " << int(a1.tile_x) << "," << int(a1.tile_y) << " param " << int(a1.param);
        ASSERT_EQ(env->last_step().rejected[2], 0u) << "step " << i << " type " << int(a2.action_type)
            << " at " << int(a2.tile_x) << "," << int(a2.tile_y) << " param " << int(a2.param);
    }
    // Every action type was exercised by at least one player
    for (uint8_t t = 1; t < 7; ++t) {
        EXPECT_GT(counts[0][t] + counts[1][t], 0u) << "action type " << int(t) << " never sampled";
    }
}

TEST_F(AgentEnvTest, MaskExcludesObviouslyInvalidPlacements) {
    View v(spec());
    v.read(*env, 1);
    const auto& s = spec();
    const uint8_t* wall = v.mask.data() + s.mask_build + B("wall").index() * hw();
    const uint8_t* drill = v.mask.data() + s.mask_build + B("drill").index() * hw();
    const Map& map = env->sim().map();
    for (int32_t y = 0; y < 128; ++y) {
        for (int32_t x = 0; x < 128; ++x) {
            const size_t i = static_cast<size_t>(y) * 128 + static_cast<size_t>(x);
            if (map.at(x, y).type == TileType::rock_obstacle || map.at(x, y).building_id != 0) {
                EXPECT_EQ(wall[i], 0u) << x << "," << y;
            }
        }
    }
    // Pre-placed and conveyor types never appear in the build mask
    for (const char* t : {"core", "conveyor"}) {
        const uint8_t* plane = v.mask.data() + s.mask_build + B(t).index() * hw();
        EXPECT_TRUE(std::all_of(plane, plane + hw(), [](uint8_t m) { return m == 0; })) << t;
    }
    // Drills need ore somewhere under the footprint, and some placement exists near the base
    EXPECT_TRUE(std::any_of(drill, drill + hw(), [](uint8_t m) { return m != 0; }));
    // Nothing to demolish / produce yet
    EXPECT_EQ(v.mask[s.mask_action_type + static_cast<uint32_t>(ActionType::demolish)], 0u);
    EXPECT_EQ(v.mask[s.mask_action_type + static_cast<uint32_t>(ActionType::produce_unit)], 0u);
    EXPECT_EQ(v.mask[s.mask_action_type + static_cast<uint32_t>(ActionType::set_recipe)], 0u);
}

TEST_F(AgentEnvTest, FinishedMatchStopsStepping) {
    env->sim_mut().buildings_mut().get_core(2)->current_health = 0;
    EXPECT_FALSE(step1({}));
    EXPECT_TRUE(env->sim().is_finished());
    const uint32_t tick = env->sim().current_tick();
    EXPECT_EQ(tick, 1u) << "the match ends on the first tick of the macro-step";
    EXPECT_FALSE(step1({}));
    EXPECT_EQ(env->sim().current_tick(), tick);

    View v(spec());
    v.read(*env, 1);
    EXPECT_EQ(v.mask[spec().mask_action_type + static_cast<uint32_t>(ActionType::noop)], 1u);
    for (uint32_t t = 1; t < spec().num_action_types; ++t) EXPECT_EQ(v.mask[spec().mask_action_type + t], 0u);
}

TEST_F(AgentEnvTest, MirroredRandomPlayOnOwnHalvesStaysSymmetric) {
    // Both players issue identical ego-frame orders sampled from player 1's mask, restricted
    // to their own half of the map so the armies never interact. Every tie-break is done in
    // the acting player's frame (Q-021), so observations must stay identical all match long.
    const auto& s = spec();
    const uint32_t W = s.map_width;
    for (uint8_t p = 1; p <= 2; ++p) {
        Building* core = env->sim_mut().buildings_mut().get_core(p);
        for (size_t i = 0; i < env->config().items.size(); ++i) core->inventory.add(ItemId::from_index(i), 1000);
    }
    Rng rng(2024);
    View v1(spec()), v2(spec());
    std::vector<uint8_t> mask(s.mask_size);

    ASSERT_TRUE(step1(act(ActionType::set_rally, 30, 30), act(ActionType::set_rally, 30, 30)));
    uint32_t units_seen = 0;
    for (int i = 0; i < 500 && !env->sim().is_finished(); ++i) {
        env->action_mask(1, mask.data());
        AgentAction a{};
        const uint8_t t = static_cast<uint8_t>(1 + rng.next_range(0, 4)); // build .. produce_unit
        if (mask[s.mask_action_type + t]) {
            uint32_t off = 0;
            uint8_t param = 0;
            switch (static_cast<ActionType>(t)) {
                case ActionType::build: {
                    std::vector<uint8_t> types;
                    for (uint32_t b = 0; b < s.num_building_types; ++b) {
                        const uint8_t* plane = mask.data() + s.mask_build + b * hw();
                        if (std::any_of(plane, plane + hw(), [](uint8_t m) { return m != 0; })) types.push_back(static_cast<uint8_t>(b));
                    }
                    param = types[rng.next_range(0, static_cast<uint32_t>(types.size() - 1))];
                    off = s.mask_build + param * static_cast<uint32_t>(hw());
                    break;
                }
                case ActionType::build_conveyor: off = s.mask_conveyor; param = static_cast<uint8_t>(rng.next_range(0, 3)); break;
                case ActionType::demolish: off = s.mask_demolish; break;
                case ActionType::set_recipe: off = s.mask_recipe_tile; param = static_cast<uint8_t>(rng.next_range(0, s.num_recipes - 1)); break;
                case ActionType::produce_unit: off = s.mask_produce_tile; param = static_cast<uint8_t>(rng.next_range(0, s.num_unit_types - 1)); break;
                default: break;
            }
            std::vector<uint32_t> cells;
            for (uint32_t c = 0; c < hw(); ++c)
                if (mask[off + c] && c % W < 56 && c / W < 56) cells.push_back(c);
            if (!cells.empty()) {
                const uint32_t c = cells[rng.next_range(0, static_cast<uint32_t>(cells.size() - 1))];
                a = act(static_cast<ActionType>(t), static_cast<int>(c % W), static_cast<int>(c / W), param);
            }
        }
        step1(a, a);
        ASSERT_EQ(env->last_step().rejected[1], env->last_step().rejected[2]) << "step " << i;
        v1.read(*env, 1);
        v2.read(*env, 2);
        ASSERT_EQ(v1.spatial, v2.spatial) << "observations diverged at step " << i;
        ASSERT_EQ(v1.dense, v2.dense) << "dense features diverged at step " << i;
        units_seen = std::max(units_seen, env->sim().units().unit_count(1));
    }
    EXPECT_GT(units_seen, 0u) << "the scenario should exercise unit movement";
}
