#include <gtest/gtest.h>
#include "sim/building.hpp"
#include "sim/conveyor.hpp"
#include "sim/data_loader.hpp"

#include <vector>
#include <string>

#include "test_helpers.hpp"

using namespace slop;
using namespace slop::test;

#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "data"
#endif

class ProductionTest : public ::testing::Test {
protected:
    void SetUp() override {
        config = DataLoader::load_from_directory(TEST_DATA_DIR);
        map.generate(1337ULL, config.map_gen);
        building_sys = std::make_unique<BuildingSystem>(map, config);
        conveyor_sys = std::make_unique<ConveyorSystem>(map, *building_sys, config);
    }

    /// Helper to spawn an active building in pool
    Building* create_active_building(const std::string& type, Vec2i pos, uint32_t w, uint32_t h) {
        Handle handle = building_sys->pool().emplace();
        Building* b = building_sys->pool().get(handle);
        b->handle = handle;
        b->type = B(type);
        const BuildingConfig* cfg = config.building(b->type);
        b->kind = (cfg != nullptr) ? cfg->kind : BuildingKind::generic; // unknown name -> inert storage
        b->owner_player_id = 1;
        b->top_left = pos;
        b->width = w;
        b->height = h;
        b->direction = Direction::none;
        b->max_health = 1000;
        b->current_health = 1000;
        b->state = BuildingState::active;
        b->build_time_ticks = 0;
        b->build_progress_ticks = 0;

        uint32_t bid = handle.index + 1;
        for (uint32_t dy = 0; dy < h; ++dy) {
            for (uint32_t dx = 0; dx < w; ++dx) {
                map.at(pos.x + static_cast<int32_t>(dx), pos.y + static_cast<int32_t>(dy)).building_id = bid;
            }
        }
        return b;
    }

    GameConfig config;
    Map map;
    std::unique_ptr<BuildingSystem> building_sys;
    std::unique_ptr<ConveyorSystem> conveyor_sys;
};

// 1. Drill production rate test:
// On 4 ore tiles, produces exactly 2.67 ore/s (160 ore/min) into an unblocked queue
TEST_F(ProductionTest, DrillProductionRate4TilesMatchesAudit) {
    // Set 4 tiles of iron ore under 2x2 drill at (10, 10)
    for (int32_t y = 10; y <= 11; ++y) {
        for (int32_t x = 10; x <= 11; ++x) {
            map.at(x, y).type = TileType::ore_iron;
        }
    }

    Building* drill = create_active_building("drill", {10, 10}, 2, 2);
    drill->inventory.set_default_stack_limit(0);
    drill->inventory.set_stack_limit(I("iron_ore"), 10);

    // Create an adjacent storage building at (12, 10) with large capacity (unlimited queue)
    Building* storage = create_active_building("storage", {12, 10}, 2, 2);
    storage->inventory.set_default_stack_limit(10000);

    // Run for 1800 ticks (60.0 seconds / 1.0 minute at 30 Hz)
    for (uint32_t tick = 0; tick < 1800; ++tick) {
        building_sys->update_production(conveyor_sys.get());
        conveyor_sys->tick();
    }

    uint32_t total_mined = storage->inventory.get_count(I("iron_ore")) + drill->inventory.get_count(I("iron_ore"));

    // Per docs/08_consistency_review.md section 2.1:
    // Rate = 4 tiles * (30 ticks/s) / (45 ticks) = 120 / 45 = 8 / 3 ≈ 2.67 ore/s
    // Over 1800 ticks (60 s): exactly 40 batches of 4 = 160 ore (160 ore/min)!
    EXPECT_EQ(total_mined, 160u);

    // Verify rate in ore/second
    double ore_per_sec = static_cast<double>(total_mined) / 60.0;
    EXPECT_NEAR(ore_per_sec, 2.666667, 0.01);
}

// 1b. Drill production rate on 2 ore tiles:
// Produces exactly 1.33 ore/s (80 ore/min) as calculated in docs/08 section 2.1
TEST_F(ProductionTest, DrillProductionRate2TilesMatchesAudit) {
    // 2 tiles ore, 2 tiles floor under 2x2 drill at (10, 10)
    map.at(10, 10).type = TileType::ore_iron;
    map.at(11, 10).type = TileType::ore_iron;
    map.at(10, 11).type = TileType::floor;
    map.at(11, 11).type = TileType::floor;

    Building* drill = create_active_building("drill", {10, 10}, 2, 2);
    drill->inventory.set_default_stack_limit(0);
    drill->inventory.set_stack_limit(I("iron_ore"), 10);

    Building* storage = create_active_building("storage", {12, 10}, 2, 2);
    storage->inventory.set_default_stack_limit(10000);

    for (uint32_t tick = 0; tick < 1800; ++tick) {
        building_sys->update_production(conveyor_sys.get());
        conveyor_sys->tick();
    }

    uint32_t total_mined = storage->inventory.get_count(I("iron_ore")) + drill->inventory.get_count(I("iron_ore"));
    // 2 tiles * 30 / 45 * 60 s = 80 ore/min (docs/08 section 2.1)
    EXPECT_EQ(total_mined, 80u);

    double ore_per_sec = static_cast<double>(total_mined) / 60.0;
    EXPECT_NEAR(ore_per_sec, 1.333333, 0.01);
}

// 1c. Drill backpressure test: stops mining when output buffer (capacity 10) is full
TEST_F(ProductionTest, DrillStopsWhenBufferIsFull) {
    for (int32_t y = 10; y <= 11; ++y) {
        for (int32_t x = 10; x <= 11; ++x) {
            map.at(x, y).type = TileType::ore_iron;
        }
    }

    // Drill isolated with NO output ports
    Building* drill = create_active_building("drill", {10, 10}, 2, 2);
    drill->inventory.set_default_stack_limit(0);
    drill->inventory.set_stack_limit(I("iron_ore"), 10);

    // Run for 300 ticks (well past buffer capacity of 10)
    for (uint32_t tick = 0; tick < 300; ++tick) {
        building_sys->update_production(conveyor_sys.get());
        conveyor_sys->tick();
    }

    // Buffer is capped at 10, no items lost or overflowed
    EXPECT_EQ(drill->inventory.get_count(I("iron_ore")), 10u);
    EXPECT_EQ(drill->inventory.get_free_space(I("iron_ore")), 0u);
}

// 2. Circuit craft time test:
// recipe_circuit completes in exactly 60 ticks (2.0 s), 10 circuits in 600 ticks (20.0 s)
TEST_F(ProductionTest, RecipeCircuitCraftTimeMatchesConfig) {
    Building* factory = create_active_building("resource_factory", {10, 10}, 2, 2);
    ASSERT_TRUE(building_sys->set_recipe(factory, R("recipe_circuit")));

    // Provide inputs for 1 circuit: 1 iron_plate, 2 copper_wire
    factory->inventory.add(I("iron_plate"), 1);
    factory->inventory.add(I("copper_wire"), 2);

    // At tick 0, craft starts and inputs are consumed
    building_sys->update_production(conveyor_sys.get());
    EXPECT_EQ(factory->inventory.get_count(I("iron_plate")), 0u);
    EXPECT_EQ(factory->inventory.get_count(I("copper_wire")), 0u);
    EXPECT_EQ(factory->inventory.get_count(I("circuit")), 0u);
    EXPECT_EQ(factory->craft_progress_ticks, 1u);

    // Run 58 more ticks (total 59 ticks elapsed)
    for (uint32_t tick = 1; tick < 59; ++tick) {
        building_sys->update_production(conveyor_sys.get());
        EXPECT_EQ(factory->inventory.get_count(I("circuit")), 0u);
    }

    // On tick 60, craft finishes and exactly 1 circuit is added to output buffer
    building_sys->update_production(conveyor_sys.get());
    EXPECT_EQ(factory->inventory.get_count(I("circuit")), 1u);
    EXPECT_EQ(factory->craft_progress_ticks, 0u);

    // Now test 10 circuits in 600 ticks (docs/08 line 59: "10 * 60 ticks = 600 ticks = 20.0 s")
    factory->inventory.clear();
    factory->inventory.add(I("iron_plate"), 10);
    factory->inventory.add(I("copper_wire"), 20);

    for (uint32_t tick = 0; tick < 600; ++tick) {
        building_sys->update_production(conveyor_sys.get());
    }

    EXPECT_EQ(factory->inventory.get_count(I("circuit")), 10u);
    EXPECT_EQ(factory->inventory.get_count(I("iron_plate")), 0u);
    EXPECT_EQ(factory->inventory.get_count(I("copper_wire")), 0u);
}

// 3. Factory blocking and unblocking test:
// Blocks on lack of inputs or full output buffer, unblocks immediately when resolved
TEST_F(ProductionTest, FactoryBlockingAndUnblocking) {
    Building* factory = create_active_building("resource_factory", {10, 10}, 2, 2);
    ASSERT_TRUE(building_sys->set_recipe(factory, R("recipe_circuit")));

    // Scenario A: Lack of inputs (has 1 iron_plate, but only 1 copper_wire instead of 2)
    factory->inventory.add(I("iron_plate"), 1);
    factory->inventory.add(I("copper_wire"), 1);

    for (uint32_t tick = 0; tick < 100; ++tick) {
        building_sys->update_production(conveyor_sys.get());
    }
    // Blocked: cannot craft, inputs remain
    EXPECT_EQ(factory->inventory.get_count(I("circuit")), 0u);
    EXPECT_EQ(factory->inventory.get_count(I("iron_plate")), 1u);
    EXPECT_EQ(factory->inventory.get_count(I("copper_wire")), 1u);
    EXPECT_EQ(factory->craft_progress_ticks, 0u);

    // Unblock by adding the 2nd copper_wire
    factory->inventory.add(I("copper_wire"), 1);
    for (uint32_t tick = 0; tick < 60; ++tick) {
        building_sys->update_production(conveyor_sys.get());
    }
    EXPECT_EQ(factory->inventory.get_count(I("circuit")), 1u);

    // Scenario B: Full output buffer (output_slot_capacity = 20)
    factory->inventory.clear();
    factory->inventory.add(I("circuit"), 20); // Fill output buffer to capacity
    factory->inventory.add(I("iron_plate"), 10);
    factory->inventory.add(I("copper_wire"), 20);

    for (uint32_t tick = 0; tick < 100; ++tick) {
        building_sys->update_production(conveyor_sys.get());
    }
    // Blocked: cannot craft 21st circuit, inputs are untouched
    EXPECT_EQ(factory->inventory.get_count(I("circuit")), 20u);
    EXPECT_EQ(factory->inventory.get_count(I("iron_plate")), 10u);
    EXPECT_EQ(factory->inventory.get_count(I("copper_wire")), 20u);
    EXPECT_EQ(factory->craft_progress_ticks, 0u);

    // Unblock by removing 1 circuit (leaving 1 space in output buffer)
    factory->inventory.remove(I("circuit"), 1);
    EXPECT_EQ(factory->inventory.get_free_space(I("circuit")), 1u);

    for (uint32_t tick = 0; tick < 60; ++tick) {
        building_sys->update_production(conveyor_sys.get());
    }
    // Craft completed and buffer refilled to 20
    EXPECT_EQ(factory->inventory.get_count(I("circuit")), 20u);
    EXPECT_EQ(factory->inventory.get_count(I("iron_plate")), 9u);
    EXPECT_EQ(factory->inventory.get_count(I("copper_wire")), 18u);
}

// 4. Full supply chain test:
// drill -> conveyor -> factory -> conveyor -> core
// Runs for 3000 ticks and produces the exact expected number of items matching 08_consistency_review.md
TEST_F(ProductionTest, FullSupplyChainDrillToCore3000Ticks) {
    // 1. Drill at (10, 10), 2x2 on 4 iron ore tiles
    for (int32_t y = 10; y <= 11; ++y) {
        for (int32_t x = 10; x <= 11; ++x) {
            map.at(x, y).type = TileType::ore_iron;
        }
    }
    Building* drill = create_active_building("drill", {10, 10}, 2, 2);
    drill->inventory.set_default_stack_limit(0);
    drill->inventory.set_stack_limit(I("iron_ore"), 10);

    // 2. Conveyor 1: from (12, 10) to (14, 10) pointing right (3 tiles)
    for (int32_t x = 12; x <= 14; ++x) {
        conveyor_sys->register_conveyor({x, 10}, Direction::right, static_cast<uint32_t>(x));
    }

    // 3. Factory at (15, 10), 2x2 running recipe_iron_plate (2 iron_ore -> 1 iron_plate in 30 ticks)
    Building* factory = create_active_building("resource_factory", {15, 10}, 2, 2);
    ASSERT_TRUE(building_sys->set_recipe(factory, R("recipe_iron_plate")));

    // 4. Conveyor 2: from (17, 10) to (19, 10) pointing right (3 tiles)
    for (int32_t x = 17; x <= 19; ++x) {
        conveyor_sys->register_conveyor({x, 10}, Direction::right, static_cast<uint32_t>(100 + x));
    }

    // 5. Core at (20, 10), 4x4
    Building* core = create_active_building("core", {20, 10}, 4, 4);
    core->inventory.set_default_stack_limit(1000);
    core->inventory.set_stack_limit(I("iron_plate"), 1000);
    core->inventory.clear(); // Start with empty core inventory for clean measurement

    std::vector<uint32_t> core_delivery_ticks;

    // Run for 3000 ticks (100.0 seconds at 30 Hz)
    for (uint32_t tick = 0; tick < 3000; ++tick) {
        uint32_t count_before = core->inventory.get_count(I("iron_plate"));

        building_sys->update_production(conveyor_sys.get());
        conveyor_sys->tick();

        uint32_t count_after = core->inventory.get_count(I("iron_plate"));
        if (count_after > count_before) {
            core_delivery_ticks.push_back(tick);
        }
    }

    // Verify steady-state throughput:
    // Factory produces 1 iron_plate every 30 ticks (craft_time_ticks = 30)
    // Between any two consecutive deliveries in steady state, interval is exactly 30 ticks!
    ASSERT_GE(core_delivery_ticks.size(), 50u);
    for (size_t i = 1; i < core_delivery_ticks.size(); ++i) {
        EXPECT_EQ(core_delivery_ticks[i] - core_delivery_ticks[i - 1], 30u)
            << "Interval mismatch between delivery " << i - 1 << " and " << i;
    }

    // Rate in steady state: 1 plate every 30 ticks = 1.0 plate/sec = 60 plates/min
    uint32_t total_plates = core->inventory.get_count(I("iron_plate"));

    // Over 3000 ticks with 3-tile conveyor pipelines:
    // First delivery arrives at tick 173 (pipeline startup latency)
    // Subsequent 94 deliveries arrive every 30 ticks up to tick 2993:
    // Exactly 95 plates delivered into Core!
    EXPECT_EQ(total_plates, 95u);

    // Verify that the rate in steady-state corresponds precisely to 1.0 item/sec
    // (from first delivery at tick 173 to last at tick 2993: 94 intervals * 30 ticks = 2820 ticks = 94.0 s)
    // 94 items / 94.0 s = 1.0 item/s!
    double steady_rate = static_cast<double>(core_delivery_ticks.size() - 1) /
                         (static_cast<double>(core_delivery_ticks.back() - core_delivery_ticks.front()) / 30.0);
    EXPECT_NEAR(steady_rate, 1.0, 0.001);
}

