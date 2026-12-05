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
    uint32_t score_value{0}; // ItemValue for the timeout net-worth score (docs/06 §2.3)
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

/// How a weapon delivers damage.
enum class WeaponDelivery : uint8_t {
    projectile = 0, // straight-flying projectile with travel time; can miss moving targets
    hitscan = 1     // instant ray (e.g. lasers); same collision rules, resolved within one tick
};

/// Target selection order (docs/05 §5.2). Each group is a priority level (0 = highest);
/// tokens are unit ids, building ids, or the wildcards "any_unit" / "any_building".
/// Enemies not mentioned in any group are still valid targets at the lowest priority.
struct TargetPriorities {
    static constexpr uint8_t kUnlisted = 254;

    std::vector<std::vector<std::string>> groups; // as written in JSON
    std::vector<uint8_t> unit_rank;               // resolved, index = UnitTypeId
    std::vector<uint8_t> building_rank;           // resolved, index = BuildingTypeId

    [[nodiscard]] uint8_t rank(UnitTypeId t) const noexcept {
        return t.index() < unit_rank.size() ? unit_rank[t.index()] : kUnlisted;
    }
    [[nodiscard]] uint8_t rank(BuildingTypeId t) const noexcept {
        return t.index() < building_rank.size() ? building_rank[t.index()] : kUnlisted;
    }
};

/// Weapon carried by a unit or a turret.
struct WeaponConfig {
    uint32_t damage_per_shot{0};
    uint32_t reload_ticks{0};
    float attack_range_tiles{0.0f};
    float detection_range_tiles{0.0f}; // defaults to attack range when not given
    std::string damage_type;
    DamageTypeId damage{}; // resolved
    WeaponDelivery delivery{WeaponDelivery::projectile};
    float projectile_speed_tiles_per_sec{0.0f};
    TargetPriorities priorities;

    [[nodiscard]] bool armed() const noexcept { return damage_per_shot > 0 && attack_range_tiles > 0.0f; }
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

    std::string ammo_item_id;
    ItemId ammo_item{}; // resolved
    uint32_t ammo_capacity{0};

    bool is_obstacle{false};

    float shield_radius_tiles{0.0f};
    uint32_t shield_capacity{0};
    float recharge_rate_per_tick{0.0f};
    uint32_t recharge_rate_milli_per_tick{0}; // resolved: round(recharge_rate_per_tick * 1000)
    uint32_t recharge_delay_ticks{0};
    uint32_t shield_reactivate_hp{100};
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
    WeaponConfig weapon;                      // turrets; unarmed otherwise
    std::string armor_type{"structure_armor"};
    ArmorTypeId armor{};                      // resolved
    BuildingKind kind{BuildingKind::generic}; // derived from id at load time
};

/// Combat unit definition loaded from data/units.json.
struct UnitConfig {
    std::string id;
    std::string name;
    uint32_t max_health{100};
    float speed_tiles_per_sec{1.0f};
    float hitbox_radius_tiles{0.5f};
    WeaponConfig weapon;
    std::string armor_type;
    ArmorTypeId armor{}; // resolved
    std::vector<ItemCost> cost;
    uint32_t build_time_ticks{0};
    float observation_weight{1.0f}; // contribution to the unit-density observation channels
};

/// Time and world dimension constants loaded from data/map_gen.json.
struct SimulationConfig {
    uint32_t ticks_per_second{30};
    uint32_t max_match_ticks{18000};
    uint32_t width_tiles{128};
    uint32_t height_tiles{128};
    float tile_size_pixels{16.0f};
    uint32_t action_interval_ticks{15}; // agent decision period (docs/06 Q-001)
    uint32_t max_actions_per_step{4};   // K commands per decision (docs/09 §3.1)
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

    /// Damage matrix (data/damage_matrix.json), multipliers in permille:
    /// damage_multipliers_permille[damage * armor_types.size() + armor].
    std::vector<std::string> damage_types;
    std::vector<std::string> armor_types;
    std::vector<uint32_t> damage_multipliers_permille;

    /// xxHash64 of the data files this config was loaded from (0 if built in code).
    /// Replays store it so that a match recorded under different rules is rejected.
    uint64_t rules_hash{0};

    /// Item produced by a drill standing on the given ore tile (invalid for non-ore tiles).
    ItemId ore_item_iron{};
    ItemId ore_item_copper{};

    // ---- string -> id (load time / tools / tests) ----
    [[nodiscard]] ItemId item_id(std::string_view s) const noexcept { return lookup(item_index, s); }
    [[nodiscard]] RecipeId recipe_id(std::string_view s) const noexcept { return lookup(recipe_index, s); }
    [[nodiscard]] BuildingTypeId building_type_id(std::string_view s) const noexcept { return lookup(building_index, s); }
    [[nodiscard]] UnitTypeId unit_type_id(std::string_view s) const noexcept { return lookup(unit_index, s); }
    [[nodiscard]] DamageTypeId damage_type_id(std::string_view s) const noexcept { return index_of<DamageTypeId>(damage_types, s); }
    [[nodiscard]] ArmorTypeId armor_type_id(std::string_view s) const noexcept { return index_of<ArmorTypeId>(armor_types, s); }

    /// Multiplier in permille for a (damage, armor) pair; 1000 if either is unknown.
    [[nodiscard]] uint32_t damage_multiplier_permille(DamageTypeId d, ArmorTypeId a) const noexcept {
        if (!d.is_valid() || !a.is_valid() || d.index() >= damage_types.size() || a.index() >= armor_types.size()) {
            return 1000u;
        }
        return damage_multipliers_permille[d.index() * armor_types.size() + a.index()];
    }

    /// Final damage per docs/05 §3: floor(base * M + 0.5), at least 1 for a non-zero hit.
    [[nodiscard]] uint32_t compute_damage(uint32_t base, DamageTypeId d, ArmorTypeId a) const noexcept {
        if (base == 0) return 0;
        const uint64_t scaled = (static_cast<uint64_t>(base) * damage_multiplier_permille(d, a) + 500u) / 1000u;
        return scaled == 0 ? 1u : static_cast<uint32_t>(scaled);
    }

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

    template <typename Id>
    [[nodiscard]] static Id index_of(const std::vector<std::string>& v, std::string_view s) noexcept {
        for (size_t i = 0; i < v.size(); ++i) {
            if (v[i] == s) return Id::from_index(i);
        }
        return Id::invalid();
    }

    template <typename T, typename Id>
    [[nodiscard]] static const T* at(const std::vector<T>& v, Id id) noexcept {
        return (id.is_valid() && id.index() < v.size()) ? &v[id.index()] : nullptr;
    }
};

} // namespace slop
