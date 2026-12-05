#pragma once

#include "sim/config.hpp"
#include <string>

namespace slop {

/// Loads, parses, and validates game configuration files from data/*.json.
class DataLoader {
public:
    /// Loads items, buildings, recipes, units and simulation constants from a folder,
    /// then resolves all string references to typed ids.
    /// Throws ConfigValidationError on any error.
    static GameConfig load_from_directory(const std::string& data_dir);

    /// Parses items from a raw JSON string into config.
    static void load_items_from_json(GameConfig& config, const std::string& json_str);

    /// Parses recipes from a raw JSON string into config.
    static void load_recipes_from_json(GameConfig& config, const std::string& json_str);

    /// Parses buildings from a raw JSON string into config.
    static void load_buildings_from_json(GameConfig& config, const std::string& json_str);

    /// Parses combat units from a raw JSON string into config.
    static void load_units_from_json(GameConfig& config, const std::string& json_str);

    /// Parses damage/armor types and the damage multiplier matrix.
    static void load_damage_matrix_from_json(GameConfig& config, const std::string& json_str);

    /// Parses simulation constants (ticks_per_second, max_ticks, dimensions) from map_gen.json.
    static void load_simulation_config_from_json(GameConfig& config, const std::string& json_str);

    /// Verifies cross-referential integrity across all loaded definitions and fills in
    /// every resolved typed id (ItemCost::item, RecipeConfig::building, ammo_item, ore items).
    /// Throws ConfigValidationError if any reference cannot be resolved.
    static void resolve_references(GameConfig& config);
};

} // namespace slop
