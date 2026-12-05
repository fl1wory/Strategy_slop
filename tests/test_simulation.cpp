#include <gtest/gtest.h>
#include "sim/simulation.hpp"
#include "sim/data_loader.hpp"

#include "test_helpers.hpp"

using namespace slop;
using namespace slop::test;

#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "data"
#endif

class SimulationTest : public ::testing::Test {
protected:
    void SetUp() override {
        config = DataLoader::load_from_directory(TEST_DATA_DIR);
    }

    GameConfig config;
};

// 1. Initial state and read-only access verification
TEST_F(SimulationTest, InitialStateAndReadOnlyAccess) {
    Simulation sim(config, 1337ULL);

    EXPECT_EQ(sim.current_tick(), 0u);

    // Cores placed at spawn locations
    const Building* core1 = sim.buildings().get_core(1);
    const Building* core2 = sim.buildings().get_core(2);
    ASSERT_NE(core1, nullptr);
    ASSERT_NE(core2, nullptr);

    EXPECT_EQ(core1->top_left, (Vec2i{16, 16}));
    EXPECT_EQ(core2->top_left, (Vec2i{108, 108}));
    EXPECT_EQ(core1->current_health, 10000u);
    EXPECT_EQ(core2->current_health, 10000u);

    // Initial resources per docs/06
    EXPECT_EQ(core1->inventory.get_count(I("iron_plate")), 100u);
    EXPECT_EQ(core1->inventory.get_count(I("copper_wire")), 50u);
    EXPECT_EQ(core1->inventory.get_count(I("ammo_pack")), 20u);
    EXPECT_EQ(core1->inventory.get_count(I("circuit")), 0u);

    // Read-only getters
    EXPECT_EQ(sim.map().width(), 128u);
    EXPECT_EQ(sim.map().height(), 128u);
    EXPECT_EQ(sim.conveyors().conveyor_count(), 0u);
    EXPECT_EQ(sim.config().simulation.ticks_per_second, 30u);
}

// 2. Deterministic 64-bit state hash verification
TEST_F(SimulationTest, DeterministicStateHash) {
    Simulation sim1(config, 42ULL);
    Simulation sim2(config, 42ULL);
    Simulation sim3(config, 999ULL);

    // Same seed -> identical initial state hash
    uint64_t hash1 = sim1.compute_state_hash();
    uint64_t hash2 = sim2.compute_state_hash();
    EXPECT_EQ(hash1, hash2);

    // Different seed -> different hash
    uint64_t hash3 = sim3.compute_state_hash();
    EXPECT_NE(hash1, hash3);

    // Stepping with identical commands yields identical hash
    std::vector<PlayerCommand> cmds = {
        PlayerCommand{
            .type = CommandType::build,
            .building_type = B("wall"),
            .pos = {20, 20},
            .direction = Direction::none,
            .recipe = {}
        }
    };

    sim1.step(cmds);
    sim2.step(cmds);

    EXPECT_EQ(sim1.current_tick(), 1u);
    EXPECT_EQ(sim2.current_tick(), 1u);
    EXPECT_EQ(sim1.compute_state_hash(), sim2.compute_state_hash());
    EXPECT_NE(sim1.compute_state_hash(), hash1); // Hash changes as state advances
}

// 3. Command execution and rejection handling
TEST_F(SimulationTest, CommandExecutionAndRejection) {
    Simulation sim(config, 1337ULL);

    // Valid build command
    PlayerCommand build_wall{
        .type = CommandType::build,
        .building_type = B("wall"),
        .pos = {20, 20},
        .direction = Direction::none,
        .recipe = {}
    };

    StepStats stats = sim.step({build_wall});
    EXPECT_EQ(stats.rejected_commands_p1, 0u);
    EXPECT_EQ(stats.rejected_commands_p2, 0u);

    const Building* wall = sim.buildings().get_building_at({20, 20});
    ASSERT_NE(wall, nullptr);
    EXPECT_EQ(wall->type, B("wall"));

    // Invalid build command (out of bounds)
    PlayerCommand oob_build{
        .type = CommandType::build,
        .building_type = B("wall"),
        .pos = {-1, 50},
        .direction = Direction::none,
        .recipe = {}
    };

    uint64_t hash_before = sim.compute_state_hash();
    stats = sim.step({oob_build});
    EXPECT_EQ(stats.rejected_commands_p1, 1u); // Rejected
    EXPECT_NE(sim.compute_state_hash(), hash_before); // Tick incremented
    EXPECT_EQ(sim.current_tick(), 2u);

    // Valid demolish command
    PlayerCommand demolish_wall{
        .type = CommandType::demolish,
        .building_type = {},
        .pos = {20, 20},
        .direction = Direction::none,
        .recipe = {}
    };

    stats = sim.step({demolish_wall});
    EXPECT_EQ(stats.rejected_commands_p1, 0u);
    EXPECT_EQ(sim.buildings().get_building_at({20, 20}), nullptr);
}

// 4. Integration test: "Fast Scout Opening" benchmark from docs/08 section 2.4
//
// Timeline:
// 1. Tick 1: Order resource_factory (build time: 90 ticks)
// 2. Tick 90: resource_factory active (progress: 90/90)
// 3. Tick 91: Set recipe_circuit, load inputs (10 iron_plate + 20 copper_wire)
//    Craft 10 circuits (10 * 60 ticks = 600 ticks, ticks 91 to 690)
// 4. Tick 690: 10th circuit finishes and exports into Core (Core has 10 circuits)
// 5. Tick 691: Order unit_factory (cost: 50 iron_plate, 10 circuit; build time: 150 ticks)
// 6. Tick 840: unit_factory finishes construction and is READY (active)!
// 7. Tick 841: Order scout_unit (build time: 90 ticks)
// 8. Tick 930: First unit spawns
TEST_F(SimulationTest, FastScoutOpeningBenchmarkTick930) {
    Simulation sim(config, 1337ULL);

    // Initial resources in Core 1
    const Building* core = sim.buildings().get_core(1);
    ASSERT_NE(core, nullptr);
    EXPECT_EQ(core->inventory.get_count(I("iron_plate")), 100u);
    EXPECT_EQ(core->inventory.get_count(I("copper_wire")), 50u);

    // Step 1 (Tick 1): Order resource_factory at (20, 16) directly adjacent to Core (16, 16, 4x4)
    // Cost: 25 iron_plate, 15 copper_wire. Build time: 90 ticks.
    PlayerCommand build_rf{
        .type = CommandType::build,
        .building_type = B("resource_factory"),
        .pos = {20, 16},
        .direction = Direction::none,
        .recipe = {}
    };

    StepStats stats = sim.step({build_rf});
    EXPECT_EQ(stats.rejected_commands_p1, 0u);
    EXPECT_EQ(sim.current_tick(), 1u);
    EXPECT_EQ(core->inventory.get_count(I("iron_plate")), 75u);
    EXPECT_EQ(core->inventory.get_count(I("copper_wire")), 35u);

    const Building* rf = sim.buildings().get_building_at({20, 16});
    ASSERT_NE(rf, nullptr);
    EXPECT_EQ(rf->state, BuildingState::under_construction);
    EXPECT_EQ(rf->build_progress_ticks, 1u);

    // Advance ticks 2 through 89
    for (uint32_t t = 2; t <= 89; ++t) {
        sim.step({});
        EXPECT_EQ(rf->state, BuildingState::under_construction);
    }

    // Step 90 (Tick 90): resource_factory completes construction!
    sim.step({});
    EXPECT_EQ(sim.current_tick(), 90u);
    EXPECT_EQ(rf->state, BuildingState::active);
    EXPECT_EQ(rf->build_progress_ticks, 90u);

    // Step 91 (Tick 91): Set recipe_circuit and supply inputs (10 iron_plate, 20 copper_wire)
    // Transfer inputs from Core to Factory per docs/08 macro allocation
    Building* core_mut = sim.buildings_mut().get_core(1);
    Building* rf_mut = sim.buildings_mut().get_building_at({20, 16});
    ASSERT_NE(core_mut, nullptr);
    ASSERT_NE(rf_mut, nullptr);

    ASSERT_TRUE(sim.buildings_mut().set_recipe(rf_mut, R("recipe_circuit")));

    core_mut->inventory.remove(I("iron_plate"), 10);
    core_mut->inventory.remove(I("copper_wire"), 20);
    uint32_t added_fe = rf_mut->inventory.add(I("iron_plate"), 10);
    uint32_t added_cu = rf_mut->inventory.add(I("copper_wire"), 20);
    EXPECT_EQ(added_fe, 10u);
    EXPECT_EQ(added_cu, 20u);

    // Run tick 91 (crafting begins on tick 91)
    stats = sim.step({});
    EXPECT_EQ(sim.current_tick(), 91u);

    // Advance 600 ticks of crafting: ticks 91 through 690
    // Factory produces 10 circuits (each 60 ticks), exported directly into adjacent Core
    for (uint32_t t = 92; t <= 690; ++t) {
        sim.step({});
    }

    EXPECT_EQ(sim.current_tick(), 690u);
    // At tick 690, all 10 circuits are crafted and safely in Core inventory!
    EXPECT_EQ(core->inventory.get_count(I("circuit")), 10u);
    EXPECT_EQ(core->inventory.get_count(I("iron_plate")), 65u);

    // Step 691 (Tick 691): Order unit_factory at (16, 20) adjacent to Core (3x3)
    // Cost: 50 iron_plate, 10 circuit. Build time: 150 ticks.
    PlayerCommand build_uf{
        .type = CommandType::build,
        .building_type = B("unit_factory"),
        .pos = {16, 20},
        .direction = Direction::none,
        .recipe = {}
    };

    stats = sim.step({build_uf});
    EXPECT_EQ(stats.rejected_commands_p1, 0u);
    EXPECT_EQ(sim.current_tick(), 691u);
    EXPECT_EQ(core->inventory.get_count(I("iron_plate")), 15u);
    EXPECT_EQ(core->inventory.get_count(I("circuit")), 0u);

    const Building* uf = sim.buildings().get_building_at({16, 20});
    ASSERT_NE(uf, nullptr);
    EXPECT_EQ(uf->state, BuildingState::under_construction);
    EXPECT_EQ(uf->build_progress_ticks, 1u);

    // Advance ticks 692 through 839 (148 more ticks, total 149 ticks of construction)
    for (uint32_t t = 692; t <= 839; ++t) {
        sim.step({});
        EXPECT_EQ(uf->state, BuildingState::under_construction);
    }

    EXPECT_EQ(sim.current_tick(), 839u);
    EXPECT_EQ(uf->build_progress_ticks, 149u);
    EXPECT_EQ(uf->state, BuildingState::under_construction);

    // Step 840 (Tick 840): unit_factory finishes construction (150/150) and is READY!
    sim.step({});
    EXPECT_EQ(sim.current_tick(), 840u);
    EXPECT_EQ(uf->build_progress_ticks, 150u);
    EXPECT_EQ(uf->state, BuildingState::active);

    // Step 841 (Tick 841): Order the first scout_unit (5 iron_plate + 4 copper_wire from Core).
    // The factory became active during tick 840 (after command execution), so 841 is the
    // first tick it can accept an order.
    PlayerCommand order_scout{
        .type = CommandType::produce_unit,
        .pos = {16, 20},
        .unit_type = U("scout_unit")
    };
    stats = sim.step({order_scout});
    EXPECT_EQ(stats.rejected_commands_p1, 0u);
    EXPECT_EQ(core->inventory.get_count(I("iron_plate")), 10u);
    EXPECT_EQ(core->inventory.get_count(I("copper_wire")), 11u);

    // Assembly takes 90 ticks (841..930)
    for (uint32_t t = 842; t <= 929; ++t) {
        sim.step({});
        EXPECT_EQ(sim.units().unit_count(1), 0u);
    }

    // Tick 930: first combat unit appears on the map (docs/08 §2.4: T_first_unit = 930)
    sim.step({});
    EXPECT_EQ(sim.current_tick(), 930u);
    EXPECT_EQ(sim.units().unit_count(1), 1u);
}
