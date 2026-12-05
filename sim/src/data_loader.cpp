#include "sim/data_loader.hpp"
#include <nlohmann/json.hpp>

#include <fstream>
#include <sstream>
#include <filesystem>

namespace slop {

using json = nlohmann::json;

namespace {

std::string read_file_to_string(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        throw ConfigValidationError("Cannot open file: " + path);
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

json parse_json_safely(const std::string& json_str, const std::string& context_name) {
    try {
        return json::parse(json_str);
    } catch (const json::parse_error& e) {
        throw ConfigValidationError("JSON syntax error in [" + context_name + "]: " + e.what());
    }
}

} // namespace

void DataLoader::load_items_from_json(GameConfig& config, const std::string& json_str) {
    json root = parse_json_safely(json_str, "items.json");
    if (!root.contains("items") || !root["items"].is_array()) {
        throw ConfigValidationError("items.json: missing root array 'items'");
    }

    for (const auto& item_node : root["items"]) {
        if (!item_node.is_object()) {
            throw ConfigValidationError("items.json: item entry must be an object");
        }
        if (!item_node.contains("id") || !item_node["id"].is_string()) {
            throw ConfigValidationError("items.json: item missing required string field 'id'");
        }
        std::string id = item_node["id"].get<std::string>();
        if (id.empty()) {
            throw ConfigValidationError("items.json: item 'id' cannot be empty");
        }
        if (config.items_by_id.find(id) != config.items_by_id.end()) {
            throw ConfigValidationError("items.json: duplicate item id '" + id + "'");
        }

        std::string name = item_node.value("name", id);
        std::string desc = item_node.value("description", "");

        if (!item_node.contains("stack_limit") || !item_node["stack_limit"].is_number_integer()) {
            throw ConfigValidationError("items.json: item '" + id + "' missing integer field 'stack_limit'");
        }
        int64_t stack_limit = item_node["stack_limit"].get<int64_t>();
        if (stack_limit <= 0) {
            throw ConfigValidationError("items.json: item '" + id + "' stack_limit must be > 0, got " + std::to_string(stack_limit));
        }

        ItemConfig cfg{
            .id = id,
            .name = name,
            .description = desc,
            .stack_limit = static_cast<uint32_t>(stack_limit)
        };
        config.items.push_back(cfg);
        config.items_by_id[id] = cfg;
    }
}

void DataLoader::load_recipes_from_json(GameConfig& config, const std::string& json_str) {
    json root = parse_json_safely(json_str, "recipes.json");
    if (!root.contains("recipes") || !root["recipes"].is_array()) {
        throw ConfigValidationError("recipes.json: missing root array 'recipes'");
    }

    for (const auto& rec_node : root["recipes"]) {
        if (!rec_node.is_object()) {
            throw ConfigValidationError("recipes.json: recipe entry must be an object");
        }
        if (!rec_node.contains("id") || !rec_node["id"].is_string()) {
            throw ConfigValidationError("recipes.json: recipe missing string field 'id'");
        }
        std::string id = rec_node["id"].get<std::string>();
        if (id.empty()) {
            throw ConfigValidationError("recipes.json: recipe 'id' cannot be empty");
        }
        if (config.recipes_by_id.find(id) != config.recipes_by_id.end()) {
            throw ConfigValidationError("recipes.json: duplicate recipe id '" + id + "'");
        }

        std::string name = rec_node.value("name", id);

        if (!rec_node.contains("building") || !rec_node["building"].is_string()) {
            throw ConfigValidationError("recipes.json: recipe '" + id + "' missing string field 'building'");
        }
        std::string building_id = rec_node["building"].get<std::string>();

        if (!rec_node.contains("craft_time_ticks") || !rec_node["craft_time_ticks"].is_number_integer()) {
            throw ConfigValidationError("recipes.json: recipe '" + id + "' missing integer field 'craft_time_ticks'");
        }
        int64_t craft_time = rec_node["craft_time_ticks"].get<int64_t>();
        if (craft_time <= 0) {
            throw ConfigValidationError("recipes.json: recipe '" + id + "' craft_time_ticks must be > 0, got " + std::to_string(craft_time));
        }

        if (!rec_node.contains("inputs") || !rec_node["inputs"].is_array() || rec_node["inputs"].empty()) {
            throw ConfigValidationError("recipes.json: recipe '" + id + "' must have non-empty array 'inputs'");
        }

        std::vector<ItemCost> inputs;
        for (const auto& inp : rec_node["inputs"]) {
            if (!inp.contains("item") || !inp["item"].is_string()) {
                throw ConfigValidationError("recipes.json: recipe '" + id + "' input missing string field 'item'");
            }
            if (!inp.contains("count") || !inp["count"].is_number_integer()) {
                throw ConfigValidationError("recipes.json: recipe '" + id + "' input missing integer field 'count'");
            }
            int64_t count = inp["count"].get<int64_t>();
            if (count <= 0) {
                throw ConfigValidationError("recipes.json: recipe '" + id + "' input count must be > 0, got " + std::to_string(count));
            }
            inputs.push_back(ItemCost{inp["item"].get<std::string>(), static_cast<uint32_t>(count)});
        }

        if (!rec_node.contains("output") || !rec_node["output"].is_object()) {
            throw ConfigValidationError("recipes.json: recipe '" + id + "' missing object field 'output'");
        }
        const auto& out = rec_node["output"];
        if (!out.contains("item") || !out["item"].is_string()) {
            throw ConfigValidationError("recipes.json: recipe '" + id + "' output missing string field 'item'");
        }
        if (!out.contains("count") || !out["count"].is_number_integer()) {
            throw ConfigValidationError("recipes.json: recipe '" + id + "' output missing integer field 'count'");
        }
        int64_t out_count = out["count"].get<int64_t>();
        if (out_count <= 0) {
            throw ConfigValidationError("recipes.json: recipe '" + id + "' output count must be > 0, got " + std::to_string(out_count));
        }
        ItemCost output{out["item"].get<std::string>(), static_cast<uint32_t>(out_count)};

        RecipeConfig cfg{
            .id = id,
            .name = name,
            .building_id = building_id,
            .craft_time_ticks = static_cast<uint32_t>(craft_time),
            .inputs = std::move(inputs),
            .output = output
        };
        config.recipes.push_back(cfg);
        config.recipes_by_id[id] = cfg;
    }
}

void DataLoader::load_buildings_from_json(GameConfig& config, const std::string& json_str) {
    json root = parse_json_safely(json_str, "buildings.json");
    if (!root.contains("buildings") || !root["buildings"].is_array()) {
        throw ConfigValidationError("buildings.json: missing root array 'buildings'");
    }

    for (const auto& bld_node : root["buildings"]) {
        if (!bld_node.is_object()) {
            throw ConfigValidationError("buildings.json: building entry must be an object");
        }
        if (!bld_node.contains("id") || !bld_node["id"].is_string()) {
            throw ConfigValidationError("buildings.json: building missing string field 'id'");
        }
        std::string id = bld_node["id"].get<std::string>();
        if (id.empty()) {
            throw ConfigValidationError("buildings.json: building 'id' cannot be empty");
        }
        if (config.buildings_by_id.find(id) != config.buildings_by_id.end()) {
            throw ConfigValidationError("buildings.json: duplicate building id '" + id + "'");
        }

        std::string name = bld_node.value("name", id);

        if (!bld_node.contains("size_tiles") || !bld_node["size_tiles"].is_object()) {
            throw ConfigValidationError("buildings.json: building '" + id + "' missing object field 'size_tiles'");
        }
        int64_t w = bld_node["size_tiles"].value("width", 0);
        int64_t h = bld_node["size_tiles"].value("height", 0);
        if (w <= 0 || h <= 0) {
            throw ConfigValidationError("buildings.json: building '" + id + "' size_tiles dimensions must be > 0");
        }

        if (!bld_node.contains("max_health") || !bld_node["max_health"].is_number_integer()) {
            throw ConfigValidationError("buildings.json: building '" + id + "' missing integer field 'max_health'");
        }
        int64_t hp = bld_node["max_health"].get<int64_t>();
        if (hp <= 0) {
            throw ConfigValidationError("buildings.json: building '" + id + "' max_health must be > 0, got " + std::to_string(hp));
        }

        int64_t build_time = bld_node.value("build_time_ticks", 0);
        if (build_time < 0) {
            throw ConfigValidationError("buildings.json: building '" + id + "' build_time_ticks cannot be negative");
        }

        std::vector<ItemCost> cost;
        if (bld_node.contains("cost") && bld_node["cost"].is_array()) {
            for (const auto& c : bld_node["cost"]) {
                std::string item_id = c.value("item", "");
                int64_t count = c.value("count", 0);
                if (item_id.empty() || count <= 0) {
                    throw ConfigValidationError("buildings.json: building '" + id + "' has invalid cost entry");
                }
                cost.push_back(ItemCost{item_id, static_cast<uint32_t>(count)});
            }
        }

        PlacementRules rules{};
        if (bld_node.contains("placement_rules") && bld_node["placement_rules"].is_object()) {
            rules.pre_placed_only = bld_node["placement_rules"].value("pre_placed_only", false);
            rules.requires_ore = bld_node["placement_rules"].value("requires_ore", false);
        }

        BuildingSpecificParams spec{};
        if (bld_node.contains("specific_params") && bld_node["specific_params"].is_object()) {
            const auto& sp = bld_node["specific_params"];
            spec.is_core = sp.value("is_core", false);
            spec.storage_capacity_per_item = sp.value("storage_capacity_per_item", 0u);
            spec.base_unit_cap = sp.value("base_unit_cap", 0u);
            spec.mine_interval_ticks = sp.value("mine_interval_ticks", 0u);
            spec.output_buffer_capacity = sp.value("output_buffer_capacity", 0u);
            spec.speed_tiles_per_sec = sp.value("speed_tiles_per_sec", 0.0f);
            spec.ticks_per_tile = sp.value("ticks_per_tile", 0u);
            spec.capacity_items = sp.value("capacity_items", 0u);
            spec.input_slot_capacity = sp.value("input_slot_capacity", 0u);
            spec.output_slot_capacity = sp.value("output_slot_capacity", 0u);
            spec.spawn_queue_capacity = sp.value("spawn_queue_capacity", 0u);
            spec.unit_cap_bonus = sp.value("unit_cap_bonus", 0u);
            spec.attack_range_tiles = sp.value("attack_range_tiles", 0.0f);
            spec.reload_ticks = sp.value("reload_ticks", 0u);
            spec.damage_per_shot = sp.value("damage_per_shot", 0u);
            spec.ammo_item_id = sp.value("ammo_item_id", "");
            spec.ammo_capacity = sp.value("ammo_capacity", 0u);
            spec.is_obstacle = sp.value("is_obstacle", false);
            spec.shield_radius_tiles = sp.value("shield_radius_tiles", 0.0f);
            spec.shield_capacity = sp.value("shield_capacity", 0u);
            spec.recharge_rate_per_tick = sp.value("recharge_rate_per_tick", 0.0f);
            spec.recharge_delay_ticks = sp.value("recharge_delay_ticks", 0u);
        }

        BuildingConfig cfg{
            .id = id,
            .name = name,
            .width_tiles = static_cast<uint32_t>(w),
            .height_tiles = static_cast<uint32_t>(h),
            .max_health = static_cast<uint32_t>(hp),
            .cost = std::move(cost),
            .build_time_ticks = static_cast<uint32_t>(build_time),
            .placement_rules = rules,
            .specific_params = spec
        };
        config.buildings.push_back(cfg);
        config.buildings_by_id[id] = cfg;
    }
}

void DataLoader::load_simulation_config_from_json(GameConfig& config, const std::string& json_str) {
    json root = parse_json_safely(json_str, "map_gen.json");

    if (root.contains("simulation") && root["simulation"].is_object()) {
        const auto& sim = root["simulation"];
        int64_t tps = sim.value("ticks_per_second", 0);
        int64_t max_ticks = sim.value("max_match_ticks", 0);
        if (tps <= 0) {
            throw ConfigValidationError("map_gen.json: simulation.ticks_per_second must be > 0");
        }
        if (max_ticks <= 0) {
            throw ConfigValidationError("map_gen.json: simulation.max_match_ticks must be > 0");
        }
        config.simulation.ticks_per_second = static_cast<uint32_t>(tps);
        config.simulation.max_match_ticks = static_cast<uint32_t>(max_ticks);
    }

    if (root.contains("map_dimensions") && root["map_dimensions"].is_object()) {
        const auto& dims = root["map_dimensions"];
        int64_t w = dims.value("width_tiles", 0);
        int64_t h = dims.value("height_tiles", 0);
        float tile_px = dims.value("tile_size_pixels", 0.0f);
        if (w <= 0 || h <= 0) {
            throw ConfigValidationError("map_gen.json: map_dimensions must have positive width/height");
        }
        if (tile_px <= 0.0f) {
            throw ConfigValidationError("map_gen.json: tile_size_pixels must be > 0");
        }
        config.simulation.width_tiles = static_cast<uint32_t>(w);
        config.simulation.height_tiles = static_cast<uint32_t>(h);
        config.simulation.tile_size_pixels = tile_px;
    }

    if (root.contains("terrain_noise") && root["terrain_noise"].is_object()) {
        const auto& tn = root["terrain_noise"];
        config.map_gen.terrain_noise.algorithm = tn.value("algorithm", "simplex2d");
        config.map_gen.terrain_noise.octaves = tn.value("octaves", 2u);
        config.map_gen.terrain_noise.frequency = tn.value("frequency", 0.045f);
        config.map_gen.terrain_noise.rock_threshold = tn.value("rock_threshold", 0.58f);
    }

    if (root.contains("cores") && root["cores"].is_object()) {
        const auto& c = root["cores"];
        config.map_gen.cores.core_size_tiles = c.value("core_size_tiles", 4u);
        if (c.contains("player_1_top_left") && c["player_1_top_left"].is_object()) {
            config.map_gen.cores.player_1_top_left.x = c["player_1_top_left"].value("x", 16);
            config.map_gen.cores.player_1_top_left.y = c["player_1_top_left"].value("y", 16);
        }
        if (c.contains("player_2_top_left") && c["player_2_top_left"].is_object()) {
            config.map_gen.cores.player_2_top_left.x = c["player_2_top_left"].value("x", 108);
            config.map_gen.cores.player_2_top_left.y = c["player_2_top_left"].value("y", 108);
        }
        config.map_gen.cores.safe_zone_radius_tiles = c.value("safe_zone_radius_tiles", 12u);
    }

    if (root.contains("resources") && root["resources"].is_object()) {
        const auto& res = root["resources"];
        config.map_gen.is_infinite_resources = res.value("is_infinite", true);
        if (res.contains("starter_ore") && res["starter_ore"].is_object()) {
            const auto& so = res["starter_ore"];
            config.map_gen.starter_ore.distance_from_core_tiles = so.value("distance_from_core_tiles", 8u);
            config.map_gen.starter_ore.cluster_radius_tiles = so.value("cluster_radius_tiles", 3u);
            config.map_gen.starter_ore.iron_amount_per_tile = so.value("iron_amount_per_tile", 10000u);
            config.map_gen.starter_ore.copper_amount_per_tile = so.value("copper_amount_per_tile", 10000u);
        }
        if (res.contains("field_ore") && res["field_ore"].is_object()) {
            const auto& fo = res["field_ore"];
            config.map_gen.field_ore.clusters_per_half = fo.value("clusters_per_half", 4u);
            config.map_gen.field_ore.cluster_radius_tiles = fo.value("cluster_radius_tiles", 4u);
            config.map_gen.field_ore.iron_amount_per_tile = fo.value("iron_amount_per_tile", 25000u);
            config.map_gen.field_ore.copper_amount_per_tile = fo.value("copper_amount_per_tile", 25000u);
        }
    }

    if (root.contains("connectivity") && root["connectivity"].is_object()) {
        const auto& conn = root["connectivity"];
        config.map_gen.connectivity.enforce_reachability = conn.value("enforce_reachability", true);
        config.map_gen.connectivity.min_corridor_width_tiles = conn.value("min_corridor_width_tiles", 4u);
        config.map_gen.connectivity.max_retries_on_unreachable = conn.value("max_retries_on_unreachable", 10u);
    }

    if (root.contains("prng") && root["prng"].is_object()) {
        config.map_gen.default_seed = root["prng"].value("default_seed", 1337ULL);
    }
}

void DataLoader::validate_cross_references(const GameConfig& config) {
    // 1. Verify recipes
    for (const auto& rec : config.recipes) {
        if (config.buildings_by_id.find(rec.building_id) == config.buildings_by_id.end()) {
            throw ConfigValidationError("Cross-reference error: Recipe '" + rec.id +
                                        "' references unknown building '" + rec.building_id + "'");
        }
        for (const auto& inp : rec.inputs) {
            if (config.items_by_id.find(inp.item_id) == config.items_by_id.end()) {
                throw ConfigValidationError("Cross-reference error: Recipe '" + rec.id +
                                            "' references unknown input item '" + inp.item_id + "'");
            }
        }
        if (config.items_by_id.find(rec.output.item_id) == config.items_by_id.end()) {
            throw ConfigValidationError("Cross-reference error: Recipe '" + rec.id +
                                        "' references unknown output item '" + rec.output.item_id + "'");
        }
    }

    // 2. Verify buildings
    for (const auto& bld : config.buildings) {
        for (const auto& c : bld.cost) {
            if (config.items_by_id.find(c.item_id) == config.items_by_id.end()) {
                throw ConfigValidationError("Cross-reference error: Building '" + bld.id +
                                            "' references unknown cost item '" + c.item_id + "'");
            }
        }
        if (!bld.specific_params.ammo_item_id.empty()) {
            if (config.items_by_id.find(bld.specific_params.ammo_item_id) == config.items_by_id.end()) {
                throw ConfigValidationError("Cross-reference error: Building '" + bld.id +
                                            "' references unknown ammo item '" + bld.specific_params.ammo_item_id + "'");
            }
        }
    }
}

GameConfig DataLoader::load_from_directory(const std::string& data_dir) {
    namespace fs = std::filesystem;
    fs::path dir(data_dir);
    if (!fs::exists(dir) || !fs::is_directory(dir)) {
        throw ConfigValidationError("Data directory does not exist: " + data_dir);
    }

    GameConfig config;

    fs::path items_path = dir / "items.json";
    load_items_from_json(config, read_file_to_string(items_path.string()));

    fs::path buildings_path = dir / "buildings.json";
    load_buildings_from_json(config, read_file_to_string(buildings_path.string()));

    fs::path recipes_path = dir / "recipes.json";
    load_recipes_from_json(config, read_file_to_string(recipes_path.string()));

    fs::path map_gen_path = dir / "map_gen.json";
    if (fs::exists(map_gen_path)) {
        load_simulation_config_from_json(config, read_file_to_string(map_gen_path.string()));
    }

    validate_cross_references(config);

    return config;
}

} // namespace slop

