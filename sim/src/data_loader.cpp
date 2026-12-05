#include "sim/data_loader.hpp"
#include "sim/xxhash.hpp"
#include <nlohmann/json.hpp>

#include <fstream>
#include <sstream>
#include <filesystem>
#include <algorithm>
#include <cmath>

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

/// Parses an optional array of {"item": str, "count": int > 0} entries.
std::vector<ItemCost> parse_item_list(const json& node, const char* field, const std::string& context) {
    std::vector<ItemCost> out;
    if (!node.contains(field)) {
        return out;
    }
    if (!node[field].is_array()) {
        throw ConfigValidationError(context + ": '" + field + "' must be an array");
    }
    for (const auto& c : node[field]) {
        std::string item = c.value("item", "");
        int64_t count = c.value("count", 0);
        if (item.empty() || count <= 0) {
            throw ConfigValidationError(context + " has invalid item entry in '" + field + "'");
        }
        out.push_back(ItemCost{item, static_cast<uint32_t>(count), {}});
    }
    return out;
}

/// Behaviour category derived from the building id. Unknown ids are inert (generic).
BuildingKind kind_from_id(const std::string& id) {
    static const std::map<std::string, BuildingKind, std::less<>> kinds = {
        {"core", BuildingKind::core},
        {"drill", BuildingKind::drill},
        {"conveyor", BuildingKind::conveyor},
        {"resource_factory", BuildingKind::resource_factory},
        {"unit_factory", BuildingKind::unit_factory},
        {"command_center", BuildingKind::command_center},
        {"turret", BuildingKind::turret},
        {"wall", BuildingKind::wall},
        {"shield", BuildingKind::shield},
    };
    auto it = kinds.find(id);
    return (it != kinds.end()) ? it->second : BuildingKind::generic;
}

float require_positive_float(const json& node, const char* field, const std::string& context) {
    if (!node.contains(field) || !node[field].is_number()) {
        throw ConfigValidationError(context + " missing numeric field '" + field + "'");
    }
    double v = node[field].get<double>();
    if (!(v > 0.0)) {
        throw ConfigValidationError(context + " field '" + field + "' must be > 0");
    }
    return static_cast<float>(v);
}

int64_t require_int(const json& node, const char* field, const std::string& context, int64_t min_value) {
    if (!node.contains(field) || !node[field].is_number_integer()) {
        throw ConfigValidationError(context + " missing integer field '" + field + "'");
    }
    int64_t v = node[field].get<int64_t>();
    if (v < min_value) {
        throw ConfigValidationError(context + " field '" + field + "' must be >= " + std::to_string(min_value));
    }
    return v;
}

float optional_nonneg_float(const json& node, const char* field, const std::string& context) {
    if (!node.contains(field)) return 0.0f;
    if (!node[field].is_number()) {
        throw ConfigValidationError(context + " field '" + field + "' must be a number");
    }
    double v = node[field].get<double>();
    if (v < 0.0) {
        throw ConfigValidationError(context + " field '" + field + "' must be >= 0");
    }
    return static_cast<float>(v);
}

/// Parses the flat weapon fields shared by units.json entries and turret specific_params.
/// A node without damage_per_shot is unarmed.
WeaponConfig parse_weapon(const json& node, const std::string& context) {
    WeaponConfig w{};
    if (!node.contains("damage_per_shot")) {
        return w;
    }
    w.damage_per_shot = static_cast<uint32_t>(require_int(node, "damage_per_shot", context, 0));
    w.reload_ticks = static_cast<uint32_t>(require_int(node, "reload_ticks", context, 1));
    w.attack_range_tiles = require_positive_float(node, "attack_range_tiles", context);
    w.detection_range_tiles = optional_nonneg_float(node, "detection_range_tiles", context);
    if (w.detection_range_tiles == 0.0f) {
        w.detection_range_tiles = w.attack_range_tiles;
    }
    if (w.detection_range_tiles < w.attack_range_tiles) {
        throw ConfigValidationError(context + " detection_range_tiles must be >= attack_range_tiles");
    }
    w.damage_type = node.value("damage_type", "");

    const std::string delivery = node.value("delivery", "projectile");
    if (delivery == "projectile") {
        w.delivery = WeaponDelivery::projectile;
        w.projectile_speed_tiles_per_sec = require_positive_float(node, "projectile_speed_tiles_per_sec", context);
    } else if (delivery == "hitscan") {
        w.delivery = WeaponDelivery::hitscan;
    } else {
        throw ConfigValidationError(context + " has unknown delivery '" + delivery + "' (projectile|hitscan)");
    }

    if (node.contains("target_priorities")) {
        const auto& tp = node["target_priorities"];
        if (!tp.is_array()) {
            throw ConfigValidationError(context + " target_priorities must be an array of arrays");
        }
        for (const auto& group : tp) {
            if (!group.is_array()) {
                throw ConfigValidationError(context + " target_priorities must be an array of arrays");
            }
            std::vector<std::string> tokens;
            for (const auto& t : group) {
                if (!t.is_string()) {
                    throw ConfigValidationError(context + " target_priorities entries must be strings");
                }
                tokens.push_back(t.get<std::string>());
            }
            w.priorities.groups.push_back(std::move(tokens));
        }
        if (w.priorities.groups.size() >= TargetPriorities::kUnlisted) {
            throw ConfigValidationError(context + " has too many target priority groups");
        }
    }
    return w;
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
        if (config.item_index.find(id) != config.item_index.end()) {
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
            .stack_limit = static_cast<uint32_t>(stack_limit),
            .score_value = static_cast<uint32_t>(
                item_node.contains("score_value") ? require_int(item_node, "score_value", "items.json: item '" + id + "'", 0) : 0)
        };
        if (config.items.size() >= kMaxItemTypes) {
            throw ConfigValidationError("items.json: too many item types (max " + std::to_string(kMaxItemTypes) + ")");
        }
        config.item_index[id] = ItemId::from_index(config.items.size());
        config.items.push_back(std::move(cfg));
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
        if (config.recipe_index.find(id) != config.recipe_index.end()) {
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
            .output = output,
            .building = {}
        };
        config.recipe_index[id] = RecipeId::from_index(config.recipes.size());
        config.recipes.push_back(std::move(cfg));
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
        if (config.building_index.find(id) != config.building_index.end()) {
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

        std::vector<ItemCost> cost = parse_item_list(bld_node, "cost", "buildings.json: building '" + id + "'");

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
            spec.starting_resources = parse_item_list(sp, "starting_resources",
                                                      "buildings.json: building '" + id + "' starting_resources");
            spec.mine_interval_ticks = sp.value("mine_interval_ticks", 0u);
            spec.output_buffer_capacity = sp.value("output_buffer_capacity", 0u);
            spec.speed_tiles_per_sec = sp.value("speed_tiles_per_sec", 0.0f);
            spec.ticks_per_tile = sp.value("ticks_per_tile", 0u);
            spec.capacity_items = sp.value("capacity_items", 0u);
            spec.input_slot_capacity = sp.value("input_slot_capacity", 0u);
            spec.output_slot_capacity = sp.value("output_slot_capacity", 0u);
            spec.spawn_queue_capacity = sp.value("spawn_queue_capacity", 0u);
            spec.unit_cap_bonus = sp.value("unit_cap_bonus", 0u);
            spec.ammo_item_id = sp.value("ammo_item_id", "");
            spec.ammo_capacity = sp.value("ammo_capacity", 0u);
            spec.is_obstacle = sp.value("is_obstacle", false);
            spec.shield_radius_tiles = sp.value("shield_radius_tiles", 0.0f);
            spec.shield_capacity = sp.value("shield_capacity", 0u);
            spec.recharge_rate_per_tick = sp.value("recharge_rate_per_tick", 0.0f);
            spec.recharge_delay_ticks = sp.value("recharge_delay_ticks", 0u);
            spec.shield_reactivate_hp = sp.value("shield_reactivate_hp", 100u);
            spec.recharge_rate_milli_per_tick =
                static_cast<uint32_t>(std::llround(static_cast<double>(spec.recharge_rate_per_tick) * 1000.0));
        }

        WeaponConfig weapon{};
        if (bld_node.contains("specific_params") && bld_node["specific_params"].is_object()) {
            weapon = parse_weapon(bld_node["specific_params"], "buildings.json: building '" + id + "'");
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
            .specific_params = std::move(spec),
            .weapon = std::move(weapon),
            .armor_type = bld_node.value("armor_type", "structure_armor"),
            .armor = {},
            .kind = kind_from_id(id)
        };
        config.building_index[id] = BuildingTypeId::from_index(config.buildings.size());
        config.buildings.push_back(std::move(cfg));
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

    if (root.contains("agent") && root["agent"].is_object()) {
        const auto& ag = root["agent"];
        config.simulation.action_interval_ticks =
            static_cast<uint32_t>(require_int(ag, "action_interval_ticks", "map_gen.json: agent", 1));
        config.simulation.max_actions_per_step =
            static_cast<uint32_t>(require_int(ag, "max_actions_per_step", "map_gen.json: agent", 1));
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

void DataLoader::load_units_from_json(GameConfig& config, const std::string& json_str) {
    json root = parse_json_safely(json_str, "units.json");
    if (!root.contains("units") || !root["units"].is_array()) {
        throw ConfigValidationError("units.json: missing root array 'units'");
    }

    for (const auto& node : root["units"]) {
        if (!node.is_object() || !node.contains("id") || !node["id"].is_string()) {
            throw ConfigValidationError("units.json: unit entry must be an object with string 'id'");
        }
        std::string id = node["id"].get<std::string>();
        if (id.empty()) {
            throw ConfigValidationError("units.json: unit 'id' cannot be empty");
        }
        if (config.unit_index.find(id) != config.unit_index.end()) {
            throw ConfigValidationError("units.json: duplicate unit id '" + id + "'");
        }
        const std::string ctx = "units.json: unit '" + id + "'";

        UnitConfig cfg{};
        cfg.id = id;
        cfg.name = node.value("name", id);
        cfg.max_health = static_cast<uint32_t>(require_int(node, "max_health", ctx, 1));
        cfg.speed_tiles_per_sec = require_positive_float(node, "speed_tiles_per_sec", ctx);
        cfg.hitbox_radius_tiles = require_positive_float(node, "hitbox_radius_tiles", ctx);
        if (cfg.hitbox_radius_tiles >= 1.0f) {
            throw ConfigValidationError(ctx + " hitbox_radius_tiles must be < 1.0");
        }
        cfg.weapon = parse_weapon(node, ctx);
        if (!cfg.weapon.armed()) {
            throw ConfigValidationError(ctx + " must define a weapon (damage_per_shot, reload_ticks, attack_range_tiles)");
        }
        cfg.armor_type = node.value("armor_type", "");
        cfg.cost = parse_item_list(node, "cost", ctx);
        cfg.build_time_ticks = static_cast<uint32_t>(require_int(node, "build_time_ticks", ctx, 1));
        cfg.observation_weight = node.contains("observation_weight")
            ? require_positive_float(node, "observation_weight", ctx) : 1.0f;

        config.unit_index[id] = UnitTypeId::from_index(config.units.size());
        config.units.push_back(std::move(cfg));
    }
}

void DataLoader::load_damage_matrix_from_json(GameConfig& config, const std::string& json_str) {
    json root = parse_json_safely(json_str, "damage_matrix.json");
    auto read_names = [&](const char* field) {
        if (!root.contains(field) || !root[field].is_array() || root[field].empty()) {
            throw ConfigValidationError(std::string("damage_matrix.json: missing non-empty array '") + field + "'");
        }
        std::vector<std::string> names;
        for (const auto& n : root[field]) {
            if (!n.is_string()) {
                throw ConfigValidationError(std::string("damage_matrix.json: '") + field + "' entries must be strings");
            }
            names.push_back(n.get<std::string>());
        }
        return names;
    };
    config.damage_types = read_names("damage_types");
    config.armor_types = read_names("armor_types");

    if (!root.contains("multipliers") || !root["multipliers"].is_object()) {
        throw ConfigValidationError("damage_matrix.json: missing object 'multipliers'");
    }
    const auto& m = root["multipliers"];
    config.damage_multipliers_permille.assign(config.damage_types.size() * config.armor_types.size(), 1000u);
    for (size_t d = 0; d < config.damage_types.size(); ++d) {
        const std::string& dn = config.damage_types[d];
        if (!m.contains(dn) || !m[dn].is_object()) {
            throw ConfigValidationError("damage_matrix.json: missing multipliers for '" + dn + "'");
        }
        for (size_t a = 0; a < config.armor_types.size(); ++a) {
            const std::string& an = config.armor_types[a];
            if (!m[dn].contains(an) || !m[dn][an].is_number()) {
                throw ConfigValidationError("damage_matrix.json: missing multiplier " + dn + " x " + an);
            }
            double v = m[dn][an].get<double>();
            if (v < 0.0) {
                throw ConfigValidationError("damage_matrix.json: negative multiplier " + dn + " x " + an);
            }
            config.damage_multipliers_permille[d * config.armor_types.size() + a] =
                static_cast<uint32_t>(std::llround(v * 1000.0));
        }
    }
}

namespace {

void resolve_weapon(GameConfig& config, WeaponConfig& w, const std::string& owner) {
    if (!w.armed()) return;
    if (!w.damage_type.empty()) {
        w.damage = config.damage_type_id(w.damage_type);
        if (!w.damage.is_valid() && !config.damage_types.empty()) {
            throw ConfigValidationError("Cross-reference error: " + owner +
                                        " references unknown damage type '" + w.damage_type + "'");
        }
    }

    auto& tp = w.priorities;
    tp.unit_rank.assign(config.units.size(), TargetPriorities::kUnlisted);
    tp.building_rank.assign(config.buildings.size(), TargetPriorities::kUnlisted);
    for (size_t g = 0; g < tp.groups.size(); ++g) {
        const uint8_t rank = static_cast<uint8_t>(g);
        for (const std::string& token : tp.groups[g]) {
            auto set_min = [rank](uint8_t& slot) { slot = std::min(slot, rank); };
            if (token == "any_unit") {
                for (auto& r : tp.unit_rank) set_min(r);
            } else if (token == "any_building") {
                for (auto& r : tp.building_rank) set_min(r);
            } else if (UnitTypeId u = config.unit_type_id(token); u.is_valid()) {
                set_min(tp.unit_rank[u.index()]);
            } else if (BuildingTypeId b = config.building_type_id(token); b.is_valid()) {
                set_min(tp.building_rank[b.index()]);
            } else {
                throw ConfigValidationError("Cross-reference error: " + owner +
                                            " target_priorities references unknown '" + token + "'");
            }
        }
    }
}

ArmorTypeId resolve_armor(const GameConfig& config, const std::string& name, const std::string& owner) {
    if (name.empty() || config.armor_types.empty()) return ArmorTypeId::invalid();
    ArmorTypeId a = config.armor_type_id(name);
    if (!a.is_valid()) {
        throw ConfigValidationError("Cross-reference error: " + owner + " references unknown armor type '" + name + "'");
    }
    return a;
}

} // namespace

void DataLoader::resolve_references(GameConfig& config) {
    auto resolve_item = [&](ItemCost& c, const std::string& owner) {
        c.item = config.item_id(c.item_name);
        if (!c.item.is_valid()) {
            throw ConfigValidationError("Cross-reference error: " + owner +
                                        " references unknown item '" + c.item_name + "'");
        }
    };

    // 1. Recipes
    for (auto& rec : config.recipes) {
        const std::string owner = "Recipe '" + rec.id + "'";
        rec.building = config.building_type_id(rec.building_id);
        if (!rec.building.is_valid()) {
            throw ConfigValidationError("Cross-reference error: " + owner +
                                        " references unknown building '" + rec.building_id + "'");
        }
        for (auto& inp : rec.inputs) {
            resolve_item(inp, owner);
        }
        resolve_item(rec.output, owner);
    }

    // 2. Buildings
    for (auto& bld : config.buildings) {
        const std::string owner = "Building '" + bld.id + "'";
        for (auto& c : bld.cost) {
            resolve_item(c, owner);
        }
        for (auto& c : bld.specific_params.starting_resources) {
            resolve_item(c, owner);
        }
        auto& sp = bld.specific_params;
        if (!sp.ammo_item_id.empty()) {
            sp.ammo_item = config.item_id(sp.ammo_item_id);
            if (!sp.ammo_item.is_valid()) {
                throw ConfigValidationError("Cross-reference error: " + owner +
                                            " references unknown ammo item '" + sp.ammo_item_id + "'");
            }
        }
    }

    // 3. Units
    for (auto& unit : config.units) {
        const std::string owner = "Unit '" + unit.id + "'";
        for (auto& c : unit.cost) {
            resolve_item(c, owner);
        }
        unit.armor = resolve_armor(config, unit.armor_type, owner);
        resolve_weapon(config, unit.weapon, owner);
    }

    // 4. Building weapons and armor (after units, so priorities can name unit types)
    for (auto& bld : config.buildings) {
        const std::string owner = "Building '" + bld.id + "'";
        bld.armor = resolve_armor(config, bld.armor_type, owner);
        resolve_weapon(config, bld.weapon, owner);
    }

    // 5. Well-known ore items (optional: a config without them just has no mining)
    config.ore_item_iron = config.item_id("iron_ore");
    config.ore_item_copper = config.item_id("copper_ore");
}

GameConfig DataLoader::load_from_directory(const std::string& data_dir) {
    namespace fs = std::filesystem;
    fs::path dir(data_dir);
    if (!fs::exists(dir) || !fs::is_directory(dir)) {
        throw ConfigValidationError("Data directory does not exist: " + data_dir);
    }

    GameConfig config;

    // Rules fingerprint: every file that was read, in load order, with its name.
    std::string fingerprint;
    auto read = [&](const char* name) {
        std::string text = read_file_to_string((dir / name).string());
        fingerprint.append(name).push_back('\0');
        fingerprint.append(text).push_back('\0');
        return text;
    };
    auto exists = [&](const char* name) { return fs::exists(dir / name); };

    load_items_from_json(config, read("items.json"));
    load_buildings_from_json(config, read("buildings.json"));
    load_recipes_from_json(config, read("recipes.json"));
    if (exists("map_gen.json")) {
        load_simulation_config_from_json(config, read("map_gen.json"));
    }
    if (exists("damage_matrix.json")) {
        load_damage_matrix_from_json(config, read("damage_matrix.json"));
    }
    if (exists("units.json")) {
        load_units_from_json(config, read("units.json"));
    }
    config.rules_hash = XXH64::hash(fingerprint);

    resolve_references(config);

    return config;
}

} // namespace slop

