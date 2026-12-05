#pragma once

#include "sim/types.hpp"
#include "sim/ids.hpp"
#include "sim/tile.hpp"

#include <string>
#include <string_view>
#include <vector>
#include <map>
#include <cstdint>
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

/// Resource ingredient for recipes or building/unit costs.
/// `item_name` is what the JSON says; `item` is resolved by DataLoader::resolve_references().
struct ItemCost {
    std::string item_name;
    uint32_t count{0};
    ItemId item{};
};

/// Production recipe definition loaded from data/recipes.json.
struct RecipeConfig {
    std::string id;
    std::string name;
    std::string building_id;
    uint32_t craft_time_ticks{0};
    std::vector<ItemCost> inputs;
    ItemCost output;
    BuildingTypeId building{}; // resolved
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
    std::vector<ItemCost> starting_resources;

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
    ItemId ammo_item{}; // resolved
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
    BuildingKind kind{BuildingKind::generic}; // derived from id at load time
};

/// Combat unit definition loaded from data/units.json.
struct UnitConfig {
    std::string id;
    std::string name;
    uint32_t max_health{100};
    float speed_tiles_per_sec{1.0f};
    float hitbox_radius_tiles{0.5f};
    float attack_range_tiles{0.0f};
    float detection_range_tiles{0.0f};
    uint32_t damage_per_shot{0};
    uint32_t reload_ticks{0};
    std::string damage_type;
    std::string armor_type;
    std::vector<ItemCost> cost;
    uint32_t build_time_ticks{0};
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
///
/// Each definition table is a vector whose index is the corresponding TypedId.
/// The *_index maps translate JSON string ids to typed ids and are meant for
/// load-time resolution, tools and tests — never for per-tick lookups.
class GameConfig {
public:
    SimulationConfig simulation;
    MapGenConfig map_gen;

    std::vector<ItemConfig> items;
    std::map<std::string, ItemId, std::less<>> item_index;

    std::vector<RecipeConfig> recipes;
    std::map<std::string, RecipeId, std::less<>> recipe_index;

    std::vector<BuildingConfig> buildings;
    std::map<std::string, BuildingTypeId, std::less<>> building_index;

    std::vector<UnitConfig> units;
    std::map<std::string, UnitTypeId, std::less<>> unit_index;

    /// Item produced by a drill standing on the given ore tile (invalid for non-ore tiles).
    ItemId ore_item_iron{};
    ItemId ore_item_copper{};

    // ---- string -> id (load time / tools / tests) ----
    [[nodiscard]] ItemId item_id(std::string_view s) const noexcept { return lookup(item_index, s); }
    [[nodiscard]] RecipeId recipe_id(std::string_view s) const noexcept { return lookup(recipe_index, s); }
    [[nodiscard]] BuildingTypeId building_type_id(std::string_view s) const noexcept { return lookup(building_index, s); }
    [[nodiscard]] UnitTypeId unit_type_id(std::string_view s) const noexcept { return lookup(unit_index, s); }

    // ---- id -> definition (O(1), safe for the tick) ----
    [[nodiscard]] const ItemConfig* item(ItemId id) const noexcept { return at(items, id); }
    [[nodiscard]] const RecipeConfig* recipe(RecipeId id) const noexcept { return at(recipes, id); }
    [[nodiscard]] const BuildingConfig* building(BuildingTypeId id) const noexcept { return at(buildings, id); }
    [[nodiscard]] const UnitConfig* unit(UnitTypeId id) const noexcept { return at(units, id); }

    // ---- string -> definition (convenience) ----
    [[nodiscard]] const ItemConfig* find_item(std::string_view s) const noexcept { return item(item_id(s)); }
    [[nodiscard]] const RecipeConfig* find_recipe(std::string_view s) const noexcept { return recipe(recipe_id(s)); }
    [[nodiscard]] const BuildingConfig* find_building(std::string_view s) const noexcept { return building(building_type_id(s)); }
    [[nodiscard]] const UnitConfig* find_unit(std::string_view s) const noexcept { return unit(unit_type_id(s)); }

    /// First building type of the given kind (invalid if none).
    [[nodiscard]] BuildingTypeId first_building_of_kind(BuildingKind kind) const noexcept {
        for (size_t i = 0; i < buildings.size(); ++i) {
            if (buildings[i].kind == kind) return BuildingTypeId::from_index(i);
        }
        return BuildingTypeId::invalid();
    }

    /// Item mined from a tile type (invalid if the tile is not ore).
    [[nodiscard]] ItemId ore_item_for(TileType t) const noexcept {
        switch (t) {
            case TileType::ore_iron:   return ore_item_iron;
            case TileType::ore_copper: return ore_item_copper;
            default:                   return ItemId::invalid();
        }
    }

private:
    template <typename Id>
    [[nodiscard]] static Id lookup(const std::map<std::string, Id, std::less<>>& m, std::string_view s) noexcept {
        auto it = m.find(s);
        return (it != m.end()) ? it->second : Id::invalid();
    }

    template <typename T, typename Id>
    [[nodiscard]] static const T* at(const std::vector<T>& v, Id id) noexcept {
        return (id.is_valid() && id.index() < v.size()) ? &v[id.index()] : nullptr;
    }
};

} // namespace slop
