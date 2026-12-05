#include <gtest/gtest.h>
#include "sim/data_loader.hpp"
#include "test_helpers.hpp"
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
    EXPECT_EQ(r_iron->inputs[0].item_name, "iron_ore");
    EXPECT_EQ(r_iron->inputs[0].count, 2u);
    EXPECT_EQ(r_iron->output.item_name, "iron_plate");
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
    const std::string items = R"({"items": [{"id": "iron_ore", "stack_limit": 100}]})";
    const std::string buildings = R"({"buildings": [{
        "id": "resource_factory", "size_tiles": {"width": 2, "height": 2}, "max_health": 100
    }]})";

    // Recipe references unknown output item "gold_plate"
    {
        GameConfig config;
        DataLoader::load_items_from_json(config, items);
        DataLoader::load_buildings_from_json(config, buildings);
        DataLoader::load_recipes_from_json(config, R"({"recipes": [{
            "id": "bad_recipe", "building": "resource_factory", "craft_time_ticks": 10,
            "inputs": [{"item": "iron_ore", "count": 1}],
            "output": {"item": "gold_plate", "count": 1}
        }]})");
        EXPECT_THROW(DataLoader::resolve_references(config), ConfigValidationError);
    }
    // Recipe references unknown building
    {
        GameConfig config;
        DataLoader::load_items_from_json(config, items);
        DataLoader::load_buildings_from_json(config, buildings);
        DataLoader::load_recipes_from_json(config, R"({"recipes": [{
            "id": "bad_recipe", "building": "smelter", "craft_time_ticks": 10,
            "inputs": [{"item": "iron_ore", "count": 1}],
            "output": {"item": "iron_ore", "count": 1}
        }]})");
        EXPECT_THROW(DataLoader::resolve_references(config), ConfigValidationError);
    }
    // Unit cost references unknown item
    {
        GameConfig config;
        DataLoader::load_items_from_json(config, items);
        DataLoader::load_units_from_json(config, R"({"units": [{
            "id": "u", "max_health": 10, "speed_tiles_per_sec": 1.0, "hitbox_radius_tiles": 0.3,
            "attack_range_tiles": 1.0, "detection_range_tiles": 2.0, "damage_per_shot": 1,
            "reload_ticks": 5, "delivery": "hitscan", "build_time_ticks": 10,
            "cost": [{"item": "unobtainium", "count": 1}]
        }]})");
        EXPECT_THROW(DataLoader::resolve_references(config), ConfigValidationError);
    }
}

TEST(ConfigTest, ResolvesTypedIds) {
    GameConfig config = DataLoader::load_from_directory(TEST_DATA_DIR);

    // Typed ids are dense indices into the definition tables
    ItemId plate = config.item_id("iron_plate");
    ASSERT_TRUE(plate.is_valid());
    EXPECT_EQ(config.item(plate)->id, "iron_plate");
    EXPECT_FALSE(config.item_id("no_such_item").is_valid());
    EXPECT_EQ(config.item(ItemId::invalid()), nullptr);

    // Recipe references are resolved
    const RecipeConfig* r = config.find_recipe("recipe_iron_plate");
    ASSERT_NE(r, nullptr);
    EXPECT_EQ(r->building, config.building_type_id("resource_factory"));
    EXPECT_EQ(r->inputs[0].item, config.item_id("iron_ore"));
    EXPECT_EQ(r->output.item, plate);

    // Building kinds are derived from ids
    EXPECT_EQ(config.find_building("core")->kind, BuildingKind::core);
    EXPECT_EQ(config.find_building("drill")->kind, BuildingKind::drill);
    EXPECT_EQ(config.find_building("unit_factory")->kind, BuildingKind::unit_factory);
    EXPECT_EQ(config.first_building_of_kind(BuildingKind::conveyor), config.building_type_id("conveyor"));

    // Core starting resources come from data, not code
    const auto& start = config.find_building("core")->specific_params.starting_resources;
    ASSERT_EQ(start.size(), 3u);
    EXPECT_EQ(start[0].item, plate);
    EXPECT_EQ(start[0].count, 100u);

    // Ore mapping
    EXPECT_EQ(config.ore_item_for(TileType::ore_iron), config.item_id("iron_ore"));
    EXPECT_EQ(config.ore_item_for(TileType::ore_copper), config.item_id("copper_ore"));
    EXPECT_FALSE(config.ore_item_for(TileType::floor).is_valid());

    // Units are loaded
    ASSERT_EQ(config.units.size(), 2u);
    const UnitConfig* scout = config.find_unit("scout_unit");
    ASSERT_NE(scout, nullptr);
    EXPECT_EQ(scout->max_health, 120u);
    EXPECT_EQ(scout->build_time_ticks, 90u);
    ASSERT_EQ(scout->cost.size(), 2u);
    EXPECT_EQ(scout->cost[0].item, plate);
}

TEST(ConfigTest, RejectsTooManyItemTypes) {
    std::string json = R"({"items": [)";
    for (size_t i = 0; i <= kMaxItemTypes; ++i) {
        if (i > 0) json += ",";
        json += R"({"id": "item_)" + std::to_string(i) + R"(", "stack_limit": 10})";
    }
    json += "]}";
    GameConfig config;
    EXPECT_THROW(DataLoader::load_items_from_json(config, json), ConfigValidationError);
}

TEST(ConfigTest, CatchNonExistentDirectory) {
    EXPECT_THROW(DataLoader::load_from_directory("non_existent_dir_12345"), ConfigValidationError);
}
