// Exercises libslop_core.so strictly through the public C header.
#include <gtest/gtest.h>
#include "slop_c_api.h"

#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "data"
#endif

namespace {

struct SimDeleter {
    void operator()(SlopSimulation* s) const { slop_sim_destroy(s); }
};
using SimPtr = std::unique_ptr<SlopSimulation, SimDeleter>;

SimPtr make(uint64_t seed) { return SimPtr(slop_sim_create(TEST_DATA_DIR, seed)); }

} // namespace

TEST(CApiTest, CreateFailsCleanlyOnBadInput) {
    EXPECT_EQ(slop_sim_create("/definitely/not/here", 1), nullptr);
    EXPECT_NE(std::string(slop_last_error()).find("does not exist"), std::string::npos) << slop_last_error();
    EXPECT_EQ(slop_sim_create(nullptr, 1), nullptr);

    // Every entry point tolerates a null handle
    SlopSpec spec;
    EXPECT_FALSE(slop_sim_get_spec(nullptr, &spec));
    EXPECT_FALSE(slop_sim_step(nullptr, nullptr, 0, nullptr, 0));
    EXPECT_FALSE(slop_sim_reset(nullptr, 1));
    EXPECT_EQ(slop_sim_current_tick(nullptr), 0u);
    EXPECT_EQ(slop_sim_building_type_name(nullptr, 0), nullptr);
    slop_sim_destroy(nullptr);
}

TEST(CApiTest, SpecAndNames) {
    SimPtr sim = make(1337);
    ASSERT_NE(sim, nullptr) << slop_last_error();
    SlopSpec s{};
    ASSERT_TRUE(slop_sim_get_spec(sim.get(), &s));
    EXPECT_EQ(s.api_version, static_cast<uint32_t>(SLOP_API_VERSION));
    EXPECT_EQ(s.map_width, 128u);
    EXPECT_EQ(s.spatial_channels, 19u);
    EXPECT_EQ(s.dense_size, 64u);
    EXPECT_EQ(s.num_action_types, 7u);
    EXPECT_EQ(s.mask_size, s.mask_rally + s.map_width * s.map_height);

    EXPECT_STREQ(slop_sim_building_type_name(sim.get(), 0), "core");
    EXPECT_STREQ(slop_sim_unit_type_name(sim.get(), 0), "scout_unit");
    EXPECT_STREQ(slop_sim_recipe_name(sim.get(), 0), "recipe_iron_plate");
    EXPECT_STREQ(slop_sim_item_name(sim.get(), 0), "iron_ore");
    EXPECT_EQ(slop_sim_building_type_name(sim.get(), s.num_building_types), nullptr);
}

TEST(CApiTest, StepObserveMaskAndResult) {
    SimPtr sim = make(1337);
    ASSERT_NE(sim, nullptr);
    SlopSpec s{};
    ASSERT_TRUE(slop_sim_get_spec(sim.get(), &s));

    std::vector<float> spatial(static_cast<size_t>(s.spatial_channels) * s.map_width * s.map_height, -7.0f);
    std::vector<float> dense(s.dense_size, -7.0f);
    std::vector<uint8_t> mask(s.mask_size, 9);
    ASSERT_TRUE(slop_sim_get_observation(sim.get(), 2, spatial.data(), dense.data()));
    ASSERT_TRUE(slop_sim_get_action_mask(sim.get(), 2, mask.data()));
    EXPECT_FLOAT_EQ(dense[1], 1.0f);
    for (uint8_t m : mask) ASSERT_LE(m, 1u);
    EXPECT_FALSE(slop_sim_get_observation(sim.get(), 3, spatial.data(), dense.data()));
    EXPECT_FALSE(slop_sim_get_action_mask(sim.get(), 0, mask.data()));

    // Player 2 builds a wall at ego (22,22) = world (105,105)
    uint32_t wall = 0;
    while (std::strcmp(slop_sim_building_type_name(sim.get(), wall), "wall") != 0) ++wall;
    SlopAction a{SLOP_ACTION_BUILD, 22, 22, static_cast<uint8_t>(wall)};
    SlopAction bad{SLOP_ACTION_BUILD_CONVEYOR, 5, 5, 9};
    EXPECT_TRUE(slop_sim_step(sim.get(), &bad, 1, &a, 1));

    SlopStepInfo info{};
    ASSERT_TRUE(slop_sim_get_step_info(sim.get(), &info));
    EXPECT_EQ(info.ticks_advanced, s.action_interval_ticks);
    EXPECT_EQ(info.current_tick, s.action_interval_ticks);
    EXPECT_EQ(info.rejected_p1, 1u);
    EXPECT_EQ(info.rejected_p2, 0u);
    EXPECT_FALSE(info.finished);

    int32_t winner = -1, reason = -1;
    float s1 = 0, s2 = 0;
    ASSERT_TRUE(slop_sim_get_result(sim.get(), &winner, &reason, &s1, &s2));
    EXPECT_EQ(winner, 0);
    EXPECT_EQ(reason, SLOP_REASON_NONE);
    EXPECT_FLOAT_EQ(s1, 610.0f);
    EXPECT_FLOAT_EQ(s2, 610.0f); // building converts items into an equally valued wall
    EXPECT_EQ(slop_sim_get_score_milli(sim.get(), 2), 610000);
}

TEST(CApiTest, DeterministicAcrossInstancesAndReset) {
    SimPtr a = make(42), b = make(42), c = make(43);
    ASSERT_TRUE(a && b && c);
    EXPECT_EQ(slop_sim_state_hash(a.get()), slop_sim_state_hash(b.get()));
    EXPECT_NE(slop_sim_state_hash(a.get()), slop_sim_state_hash(c.get()));

    SlopAction rally{SLOP_ACTION_SET_RALLY, 60, 60, 0};
    for (int i = 0; i < 20; ++i) {
        slop_sim_step(a.get(), &rally, 1, nullptr, 0);
        slop_sim_step(b.get(), &rally, 1, nullptr, 0);
    }
    EXPECT_EQ(slop_sim_current_tick(a.get()), 300u);
    EXPECT_EQ(slop_sim_state_hash(a.get()), slop_sim_state_hash(b.get()));

    // reset() reproduces a fresh simulation with the new seed
    ASSERT_TRUE(slop_sim_reset(a.get(), 43));
    EXPECT_EQ(slop_sim_current_tick(a.get()), 0u);
    EXPECT_EQ(slop_sim_state_hash(a.get()), slop_sim_state_hash(c.get()));
}
