#pragma once

#include "sim/config.hpp"
#include <string>

namespace slop {

/// Loads, parses, and validates game configuration files from data/*.json.
class DataLoader {
public:
    /// Loads items, recipes, buildings, and simulation constants from a folder.
    /// Performs full referential integrity and numeric bounds validation.
    /// Throws ConfigValidationError on any error.
    static GameConfig load_from_directory(const std::string& data_dir);

    /// Parses items from a raw JSON string into config.
    static void load_items_from_json(GameConfig& config, const std::string& json_str);

    /// Parses recipes from a raw JSON string into config.
    static void load_recipes_from_json(GameConfig& config, const std::string& json_str);

    /// Parses buildings from a raw JSON string into config.
    static void load_buildings_from_json(GameConfig& config, const std::string& json_str);

    /// Parses simulation constants (ticks_per_second, max_ticks, dimensions) from map_gen.json.
    static void load_simulation_config_from_json(GameConfig& config, const std::string& json_str);

    /// Verifies cross-referential integrity across all loaded definitions.
    /// Throws ConfigValidationError if any reference cannot be resolved.
    static void validate_cross_references(const GameConfig& config);
};

} // namespace slop

