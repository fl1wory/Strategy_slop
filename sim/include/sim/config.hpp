#pragma once

#include "sim/types.hpp"
#include <string>
#include <vector>
#include <map>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace slop {

/// Exception thrown when configuration data fails validation.
class ConfigValidationError : public std::runtime_error {
public:
    explicit ConfigValidationError(const std::string& message)
        : std::runtime_error(message) {}
};

/// Item definition loaded from data/items.json.
struct ItemConfig {
    std::string id;
    std::string name;
    std::string description;
    uint32_t stack_limit{100};
};

/// Resource ingredient for recipes or building costs.
struct ItemCost {
    std::string item_id;
    uint32_t count{0};
};

/// Production recipe definition loaded from data/recipes.json.
struct RecipeConfig {
    std::string id;
    std::string name;
    std::string building_id;
    uint32_t craft_time_ticks{0};
    std::vector<ItemCost> inputs;
    ItemCost output;
};

/// Rules for building placement.
struct PlacementRules {
    bool pre_placed_only{false};
    bool requires_ore{false};
};

/// Specific parameters for specialized building subtypes.
struct BuildingSpecificParams {
    bool is_core{false};
    uint32_t storage_capacity_per_item{0};
    uint32_t base_unit_cap{0};

    uint32_t mine_interval_ticks{0};
    uint32_t output_buffer_capacity{0};

    float speed_tiles_per_sec{0.0f};
    uint32_t ticks_per_tile{0};
    uint32_t capacity_items{0};

    uint32_t input_slot_capacity{0};
    uint32_t output_slot_capacity{0};

    uint32_t spawn_queue_capacity{0};
    uint32_t unit_cap_bonus{0};

    float attack_range_tiles{0.0f};
    uint32_t reload_ticks{0};
    uint32_t damage_per_shot{0};
    std::string ammo_item_id;
    uint32_t ammo_capacity{0};

    bool is_obstacle{false};

    float shield_radius_tiles{0.0f};
    uint32_t shield_capacity{0};
    float recharge_rate_per_tick{0.0f};
    uint32_t recharge_delay_ticks{0};
};

/// Building definition loaded from data/buildings.json.
struct BuildingConfig {
    std::string id;
    std::string name;
    uint32_t width_tiles{1};
    uint32_t height_tiles{1};
    uint32_t max_health{100};
    std::vector<ItemCost> cost;
    uint32_t build_time_ticks{0};
    PlacementRules placement_rules;
    BuildingSpecificParams specific_params;
};

/// Time and world dimension constants loaded from data/map_gen.json.
struct SimulationConfig {
    uint32_t ticks_per_second{30};
    uint32_t max_match_ticks{18000};
    uint32_t width_tiles{128};
    uint32_t height_tiles{128};
    float tile_size_pixels{16.0f};
};

/// Parameters for procedural terrain noise from data/map_gen.json.
struct TerrainNoiseConfig {
    std::string algorithm{"simplex2d"};
    uint32_t octaves{2};
    float frequency{0.045f};
    float rock_threshold{0.58f};
};

/// Positions and safe radius for base cores.
struct CoresConfig {
    uint32_t core_size_tiles{4};
    Vec2i player_1_top_left{16, 16};
    Vec2i player_2_top_left{108, 108};
    uint32_t safe_zone_radius_tiles{12};
};

/// Ore clustering rules.
struct OreClusterConfig {
    uint32_t distance_from_core_tiles{8};
    uint32_t cluster_radius_tiles{3};
    uint32_t iron_amount_per_tile{10000};
    uint32_t copper_amount_per_tile{10000};
    uint32_t clusters_per_half{4};
};

/// Connectivity guarantees and corridor carving.
struct ConnectivityConfig {
    bool enforce_reachability{true};
    uint32_t min_corridor_width_tiles{4};
    uint32_t max_retries_on_unreachable{10};
};

/// Full map generation configuration container.
struct MapGenConfig {
    TerrainNoiseConfig terrain_noise;
    CoresConfig cores;
    bool is_infinite_resources{true};
    OreClusterConfig starter_ore;
    OreClusterConfig field_ore;
    ConnectivityConfig connectivity;
    uint64_t default_seed{1337};
};

/// Root game configuration container holding all validated data definitions.
class GameConfig {
public:
    SimulationConfig simulation;
    MapGenConfig map_gen;

    std::vector<ItemConfig> items;
    std::map<std::string, ItemConfig> items_by_id;

    std::vector<RecipeConfig> recipes;
    std::map<std::string, RecipeConfig> recipes_by_id;

    std::vector<BuildingConfig> buildings;
    std::map<std::string, BuildingConfig> buildings_by_id;

    [[nodiscard]] const ItemConfig* find_item(const std::string& id) const noexcept {
        auto it = items_by_id.find(id);
        return (it != items_by_id.end()) ? &it->second : nullptr;
    }

    [[nodiscard]] const RecipeConfig* find_recipe(const std::string& id) const noexcept {
        auto it = recipes_by_id.find(id);
        return (it != recipes_by_id.end()) ? &it->second : nullptr;
    }

    [[nodiscard]] const BuildingConfig* find_building(const std::string& id) const noexcept {
        auto it = buildings_by_id.find(id);
        return (it != buildings_by_id.end()) ? &it->second : nullptr;
    }
};

} // namespace slop

