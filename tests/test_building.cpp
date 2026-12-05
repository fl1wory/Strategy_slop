#include <gtest/gtest.h>
#include "sim/building.hpp"
#include "sim/data_loader.hpp"

#include "test_helpers.hpp"

using namespace slop;
using namespace slop::test;

#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "data"
#endif

class BuildingTest : public ::testing::Test {
protected:
    void SetUp() override {
        config = DataLoader::load_from_directory(TEST_DATA_DIR);
        map.generate(1337ULL, config.map_gen);
        sys = std::make_unique<BuildingSystem>(map, config);
        sys->init_cores();
    }

    GameConfig config;
    Map map;
    std::unique_ptr<BuildingSystem> sys;
};

TEST(InventoryTest, BasicAddRemoveLimits) {
    Inventory inv;
    inv.set_stack_limit(I("iron_plate"), 50);

    EXPECT_EQ(inv.get_count(I("iron_plate")), 0u);
    EXPECT_EQ(inv.get_free_space(I("iron_plate")), 50u);

    // Add within limit
    uint32_t added = inv.add(I("iron_plate"), 30);
    EXPECT_EQ(added, 30u);
    EXPECT_EQ(inv.get_count(I("iron_plate")), 30u);
    EXPECT_EQ(inv.get_free_space(I("iron_plate")), 20u);

    // Add exceeding limit (should cap at 50)
    uint32_t added_overflow = inv.add(I("iron_plate"), 30);
    EXPECT_EQ(added_overflow, 20u);
    EXPECT_EQ(inv.get_count(I("iron_plate")), 50u);
    EXPECT_EQ(inv.get_free_space(I("iron_plate")), 0u);

    // Remove
    uint32_t removed = inv.remove(I("iron_plate"), 15);
    EXPECT_EQ(removed, 15u);
    EXPECT_EQ(inv.get_count(I("iron_plate")), 35u);

    // Clear
    inv.clear();
    EXPECT_EQ(inv.get_count(I("iron_plate")), 0u);
    EXPECT_TRUE(inv.empty());
}

TEST_F(BuildingTest, InitialCoresSetup) {
    Building* core1 = sys->get_core(1);
    ASSERT_NE(core1, nullptr);
    EXPECT_EQ(core1->type, B("core"));
    EXPECT_EQ(core1->kind, BuildingKind::core);
    EXPECT_EQ(core1->owner_player_id, 1u);
    EXPECT_EQ(core1->top_left.x, 16);
    EXPECT_EQ(core1->top_left.y, 16);
    EXPECT_EQ(core1->width, 4u);
    EXPECT_EQ(core1->height, 4u);
    EXPECT_EQ(core1->current_health, 10000u);
    EXPECT_EQ(core1->state, BuildingState::active);

    // Initial resources from docs/06
    EXPECT_EQ(core1->inventory.get_count(I("iron_plate")), 100u);
    EXPECT_EQ(core1->inventory.get_count(I("copper_wire")), 50u);
    EXPECT_EQ(core1->inventory.get_count(I("ammo_pack")), 20u);
    EXPECT_EQ(core1->inventory.get_count(I("circuit")), 0u);

    Building* core2 = sys->get_core(2);
    ASSERT_NE(core2, nullptr);
    EXPECT_EQ(core2->owner_player_id, 2u);
    EXPECT_EQ(core2->top_left.x, 108);
    EXPECT_EQ(core2->top_left.y, 108);
    EXPECT_EQ(core2->inventory.get_count(I("iron_plate")), 100u);

    // Check map tile occupancy
    for (int dy = 0; dy < 4; ++dy) {
        for (int dx = 0; dx < 4; ++dx) {
            EXPECT_NE(map.at(16 + dx, 16 + dy).building_id, 0u);
            EXPECT_NE(map.at(108 + dx, 108 + dy).building_id, 0u);
        }
    }
}

TEST_F(BuildingTest, BuildFootprintsAndOccupancy) {
    // 1x1 Wall at (21, 21)
    Handle h_wall;
    BuildResult r1 = sys->build(1, B("wall"), {21, 21}, &h_wall);
    EXPECT_EQ(r1, BuildResult::success);
    EXPECT_NE(map.at(21, 21).building_id, 0u);
    EXPECT_FALSE(map.at(21, 21).is_buildable());
    EXPECT_EQ(sys->get_building_at({21, 21}), sys->get_building(h_wall));

    // 2x2 Turret at (22, 22)
    Handle h_turret;
    BuildResult r2 = sys->build(1, B("turret"), {22, 22}, &h_turret);
    EXPECT_EQ(r2, BuildResult::success);
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            EXPECT_NE(map.at(22 + dx, 22 + dy).building_id, 0u);
            EXPECT_EQ(sys->get_building_at({22 + dx, 22 + dy}), sys->get_building(h_turret));
        }
    }

    // 3x3 Unit Factory at (25, 25)
    // Unit factory costs 50 iron_plate + 10 circuit. Give core circuits first.
    sys->get_core(1)->inventory.add(I("circuit"), 10);
    Handle h_uf;
    BuildResult r3 = sys->build(1, B("unit_factory"), {25, 25}, &h_uf);
    EXPECT_EQ(r3, BuildResult::success);
    for (int dy = 0; dy < 3; ++dy) {
        for (int dx = 0; dx < 3; ++dx) {
            EXPECT_NE(map.at(25 + dx, 25 + dy).building_id, 0u);
            EXPECT_EQ(sys->get_building_at({25 + dx, 25 + dy}), sys->get_building(h_uf));
        }
    }
}

TEST_F(BuildingTest, ConstructionTimerAndActivation) {
    // Wall has build_time_ticks = 15
    Handle h_wall;
    BuildResult r = sys->build(1, B("wall"), {20, 20}, &h_wall);
    ASSERT_EQ(r, BuildResult::success);

    Building* wall = sys->get_building(h_wall);
    ASSERT_NE(wall, nullptr);
    EXPECT_EQ(wall->state, BuildingState::under_construction);
    EXPECT_EQ(wall->build_progress_ticks, 0u);

    // Advance 14 ticks: should remain under construction
    sys->update_construction(14);
    EXPECT_EQ(wall->state, BuildingState::under_construction);
    EXPECT_EQ(wall->build_progress_ticks, 14u);

    // Advance 1 more tick: completes 15 ticks and becomes active!
    sys->update_construction(1);
    EXPECT_EQ(wall->state, BuildingState::active);
    EXPECT_EQ(wall->build_progress_ticks, 15u);
}

TEST_F(BuildingTest, DemolitionAndTileFreeingNoGhosts) {
    // Build 2x2 Turret at (22, 22)
    Handle h_turret;
    ASSERT_EQ(sys->build(1, B("turret"), {22, 22}, &h_turret), BuildResult::success);
    Building* turret = sys->get_building(h_turret);
    ASSERT_NE(turret, nullptr);

    // Place dummy internal ammo inside turret
    turret->inventory.add(I("ammo_pack"), 15);
    EXPECT_EQ(turret->inventory.get_count(I("ammo_pack")), 15u);

    uint32_t core_iron_before = sys->get_core(1)->inventory.get_count(I("iron_plate"));

    // Demolish building
    DemolishResult d_res = sys->demolish(1, {22, 22});
    EXPECT_EQ(d_res, DemolishResult::success);

    // 1. Building must be removed from pool
    EXPECT_EQ(sys->get_building(h_turret), nullptr);

    // 2. 50% refund added to player 1 core (turret costs 20 iron_plate -> refund 10)
    uint32_t core_iron_after = sys->get_core(1)->inventory.get_count(I("iron_plate"));
    EXPECT_EQ(core_iron_after, core_iron_before + 10u);

    // 3. NO GHOST TILES: All 4 tiles of the 2x2 footprint must be completely free
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            EXPECT_EQ(map.at(22 + dx, 22 + dy).building_id, 0u);
            EXPECT_TRUE(map.at(22 + dx, 22 + dy).is_buildable());
            EXPECT_EQ(sys->get_building_at({22 + dx, 22 + dy}), nullptr);
        }
    }

    // 4. Can immediately build on the exact same freed tiles
    EXPECT_EQ(sys->build(1, B("wall"), {22, 22}), BuildResult::success);
}

// =========================================================================
// Exhaustive tests verifying EVERY SINGLE BuildResult error code
// =========================================================================

TEST_F(BuildingTest, ErrorBuildOutOfBounds) {
    // Partially outside right border
    EXPECT_EQ(sys->build(1, B("turret"), {127, 20}), BuildResult::err_out_of_bounds);
    // Partially outside bottom border
    EXPECT_EQ(sys->build(1, B("turret"), {20, 127}), BuildResult::err_out_of_bounds);
    // Negative coordinates
    EXPECT_EQ(sys->build(1, B("wall"), {-1, 20}), BuildResult::err_out_of_bounds);
    EXPECT_EQ(sys->build(1, B("wall"), {20, -1}), BuildResult::err_out_of_bounds);
}

TEST_F(BuildingTest, ErrorBuildTileNotBuildable) {
    // Find an actual rock obstacle tile on map
    int rock_x = -1;
    int rock_y = -1;
    for (int y = 0; y < 128; ++y) {
        for (int x = 0; x < 128; ++x) {
            if (map.at(x, y).type == TileType::rock_obstacle) {
                rock_x = x;
                rock_y = y;
                break;
            }
        }
        if (rock_x != -1) break;
    }
    ASSERT_NE(rock_x, -1);

    EXPECT_EQ(sys->build(1, B("wall"), {rock_x, rock_y}), BuildResult::err_tile_not_buildable);
}

TEST_F(BuildingTest, ErrorBuildTileOccupied) {
    ASSERT_EQ(sys->build(1, B("wall"), {20, 20}), BuildResult::success);
    // Attempt to build wall at same occupied tile
    EXPECT_EQ(sys->build(1, B("wall"), {20, 20}), BuildResult::err_tile_occupied);
    // Attempt to overlap 2x2 turret on occupied tile
    EXPECT_EQ(sys->build(1, B("turret"), {19, 19}), BuildResult::err_tile_occupied);
}

TEST_F(BuildingTest, ErrorBuildInsufficientResources) {
    // Empty player 1 core
    sys->get_core(1)->inventory.clear();
    EXPECT_EQ(sys->build(1, B("wall"), {20, 20}), BuildResult::err_insufficient_resources);
}

TEST_F(BuildingTest, ErrorBuildDrillRequiresOre) {
    // Drill (2x2) requires at least 1 ore tile underneath.
    // Position (20, 20) in safe zone is pure floor without ore.
    EXPECT_EQ(sys->build(1, B("drill"), {20, 20}), BuildResult::err_drill_requires_ore);

    // Starter ore is at (25, 18). Building drill there must succeed!
    EXPECT_EQ(sys->build(1, B("drill"), {25, 18}), BuildResult::success);
}

TEST_F(BuildingTest, ErrorBuildInvalidBuildingType) {
    EXPECT_EQ(sys->build(1, B("mega_death_laser"), {20, 20}), BuildResult::err_invalid_building_type);
}

TEST_F(BuildingTest, ErrorBuildPrePlacedOnly) {
    // Cannot build "core" dynamically
    EXPECT_EQ(sys->build(1, B("core"), {20, 20}), BuildResult::err_pre_placed_only);
}

// =========================================================================
// Exhaustive tests verifying EVERY SINGLE DemolishResult error code
// =========================================================================

TEST_F(BuildingTest, ErrorDemolishOutOfBounds) {
    EXPECT_EQ(sys->demolish(1, {-5, 10}), DemolishResult::err_out_of_bounds);
    EXPECT_EQ(sys->demolish(1, {128, 10}), DemolishResult::err_out_of_bounds);
}

TEST_F(BuildingTest, ErrorDemolishNoBuildingAtTile) {
    // Tile (20, 20) is empty floor
    EXPECT_EQ(sys->demolish(1, {20, 20}), DemolishResult::err_no_building_at_tile);
}

TEST_F(BuildingTest, ErrorDemolishNotOwner) {
    // Core 2 at (108, 108) belongs to player 2. Player 1 cannot demolish it.
    EXPECT_EQ(sys->demolish(1, {108, 108}), DemolishResult::err_cannot_demolish_core);

    // Build a turret for Player 2
    ASSERT_EQ(sys->build(2, B("wall"), {100, 100}), BuildResult::success);
    // Player 1 attempts to demolish Player 2's wall
    EXPECT_EQ(sys->demolish(1, {100, 100}), DemolishResult::err_not_owner);
}

TEST_F(BuildingTest, ErrorDemolishCannotDemolishCore) {
    // Player 1 attempts to demolish own core at (16, 16)
    EXPECT_EQ(sys->demolish(1, {16, 16}), DemolishResult::err_cannot_demolish_core);
}

