#include <gtest/gtest.h>
#include "sim/data_loader.hpp"
#include <filesystem>

using namespace slop;

#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "data"
#endif

TEST(ConfigTest, LoadValidDataDirectory) {
    std::string data_path = TEST_DATA_DIR;
    ASSERT_TRUE(std::filesystem::exists(data_path))
        << "Data directory not found at: " << data_path;

    GameConfig config = DataLoader::load_from_directory(data_path);

    // Verify item counts and presence
    EXPECT_EQ(config.items.size(), 6u);
    EXPECT_NE(config.find_item("iron_ore"), nullptr);
    EXPECT_NE(config.find_item("copper_ore"), nullptr);
    EXPECT_NE(config.find_item("iron_plate"), nullptr);
    EXPECT_NE(config.find_item("copper_wire"), nullptr);
    EXPECT_NE(config.find_item("ammo_pack"), nullptr);
    EXPECT_NE(config.find_item("circuit"), nullptr);

    // Verify recipe counts and presence
    EXPECT_EQ(config.recipes.size(), 4u);
    const RecipeConfig* r_iron = config.find_recipe("recipe_iron_plate");
    ASSERT_NE(r_iron, nullptr);
    EXPECT_EQ(r_iron->building_id, "resource_factory");
    EXPECT_EQ(r_iron->craft_time_ticks, 30u);
    EXPECT_EQ(r_iron->inputs.size(), 1u);
    EXPECT_EQ(r_iron->inputs[0].item_id, "iron_ore");
    EXPECT_EQ(r_iron->inputs[0].count, 2u);
    EXPECT_EQ(r_iron->output.item_id, "iron_plate");
    EXPECT_EQ(r_iron->output.count, 1u);

    // Verify building counts and presence
    EXPECT_EQ(config.buildings.size(), 9u);
    const BuildingConfig* b_turret = config.find_building("turret");
    ASSERT_NE(b_turret, nullptr);
    EXPECT_EQ(b_turret->max_health, 500u);
    EXPECT_EQ(b_turret->width_tiles, 2u);
    EXPECT_EQ(b_turret->height_tiles, 2u);
    EXPECT_EQ(b_turret->specific_params.ammo_item_id, "ammo_pack");

    // Verify time and map constants
    EXPECT_EQ(config.simulation.ticks_per_second, 30u);
    EXPECT_EQ(config.simulation.max_match_ticks, 18000u);
    EXPECT_EQ(config.simulation.width_tiles, 128u);
    EXPECT_EQ(config.simulation.height_tiles, 128u);
    EXPECT_FLOAT_EQ(config.simulation.tile_size_pixels, 16.0f);
}

TEST(ConfigTest, CatchInvalidJsonSyntax) {
    GameConfig config;
    EXPECT_THROW({
        DataLoader::load_items_from_json(config, "{ this is not valid json }");
    }, ConfigValidationError);
}

TEST(ConfigTest, CatchInvalidItemFields) {
    // Missing id
    {
        GameConfig config;
        std::string bad_json = R"({"items": [{"name": "Foo", "stack_limit": 100}]})";
        EXPECT_THROW(DataLoader::load_items_from_json(config, bad_json), ConfigValidationError);
    }
    // Zero or negative stack_limit
    {
        GameConfig config;
        std::string bad_json = R"({"items": [{"id": "foo", "name": "Foo", "stack_limit": 0}]})";
        EXPECT_THROW(DataLoader::load_items_from_json(config, bad_json), ConfigValidationError);
    }
    // Duplicate id
    {
        GameConfig config;
        std::string bad_json = R"({"items": [
            {"id": "dup", "name": "One", "stack_limit": 10},
            {"id": "dup", "name": "Two", "stack_limit": 20}
        ]})";
        EXPECT_THROW(DataLoader::load_items_from_json(config, bad_json), ConfigValidationError);
    }
}

TEST(ConfigTest, CatchInvalidRecipeFields) {
    // Non-positive craft time
    {
        GameConfig config;
        std::string bad_json = R"({"recipes": [{
            "id": "r1", "building": "factory", "craft_time_ticks": 0,
            "inputs": [{"item": "ore", "count": 1}],
            "output": {"item": "plate", "count": 1}
        }]})";
        EXPECT_THROW(DataLoader::load_recipes_from_json(config, bad_json), ConfigValidationError);
    }
    // Empty inputs array
    {
        GameConfig config;
        std::string bad_json = R"({"recipes": [{
            "id": "r2", "building": "factory", "craft_time_ticks": 10,
            "inputs": [],
            "output": {"item": "plate", "count": 1}
        }]})";
        EXPECT_THROW(DataLoader::load_recipes_from_json(config, bad_json), ConfigValidationError);
    }
}

TEST(ConfigTest, CatchCrossReferenceErrors) {
    GameConfig config;
    // Add 1 valid item: iron_ore
    ItemConfig item_cfg{};
    item_cfg.id = "iron_ore";
    item_cfg.name = "Iron Ore";
    item_cfg.stack_limit = 100;
    config.items_by_id["iron_ore"] = item_cfg;

    BuildingConfig bld_cfg{};
    bld_cfg.id = "resource_factory";
    bld_cfg.name = "Factory";
    config.buildings_by_id["resource_factory"] = bld_cfg;

    // Recipe references unknown output item "gold_plate"
    config.recipes.push_back(RecipeConfig{
        .id = "bad_recipe",
        .name = "Bad",
        .building_id = "resource_factory",
        .craft_time_ticks = 10,
        .inputs = { ItemCost{"iron_ore", 1} },
        .output = ItemCost{"gold_plate", 1}
    });

    EXPECT_THROW(DataLoader::validate_cross_references(config), ConfigValidationError);
}

TEST(ConfigTest, CatchNonExistentDirectory) {
    EXPECT_THROW(DataLoader::load_from_directory("non_existent_dir_12345"), ConfigValidationError);
}
