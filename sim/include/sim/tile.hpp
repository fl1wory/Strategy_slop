#pragma once

#include <cstdint>
#include <compare>

namespace slop {

/// Base surface types for tiles.
enum class TileType : uint8_t {
    floor = 0,
    rock_obstacle = 1,
    ore_iron = 2,
    ore_copper = 3
};

/// Data representation of a single tile in the 128x128 grid.
struct Tile {
    TileType type{TileType::floor};
    uint32_t ore_amount{0};
    uint32_t building_id{0}; // 0 = empty / no building
    uint32_t conveyor_payload_id{0};

    /// Whether units can navigate across this tile.
    [[nodiscard]] constexpr bool is_walkable() const noexcept {
        return type != TileType::rock_obstacle;
    }

    /// Whether buildings can be placed on this tile.
    [[nodiscard]] constexpr bool is_buildable() const noexcept {
        return type != TileType::rock_obstacle && building_id == 0;
    }

    /// Whether this tile contains an ore resource.
    [[nodiscard]] constexpr bool is_ore() const noexcept {
        return type == TileType::ore_iron || type == TileType::ore_copper;
    }

    constexpr auto operator<=>(const Tile&) const noexcept = default;
};

} // namespace slop
