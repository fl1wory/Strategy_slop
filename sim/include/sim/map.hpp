#pragma once

#include "sim/tile.hpp"
#include "sim/types.hpp"
#include "sim/config.hpp"

#include <vector>
#include <string>
#include <cstdint>

namespace slop {

/// 2D tile map representing the 128x128 game world grid.
/// Backed by a flat contiguous array for maximum performance and determinism.
class Map {
public:
    Map() = default;

    /// Initializes map grid dimensions.
    void init(uint32_t width, uint32_t height);

    /// Generates a centrally-symmetric map from seed according to MapGenConfig.
    /// Performs topological reachability and ore density verification.
    /// Returns true on success.
    bool generate(uint64_t seed, const MapGenConfig& config, uint32_t width = 128, uint32_t height = 128);

    /// Map grid width in tiles.
    [[nodiscard]] uint32_t width() const noexcept { return width_; }

    /// Map grid height in tiles.
    [[nodiscard]] uint32_t height() const noexcept { return height_; }

    /// Total tile count (width * height).
    [[nodiscard]] size_t size() const noexcept { return tiles_.size(); }

    /// Checks if tile coordinates are within map bounds.
    [[nodiscard]] bool in_bounds(int32_t x, int32_t y) const noexcept {
        return x >= 0 && x < static_cast<int32_t>(width_) &&
               y >= 0 && y < static_cast<int32_t>(height_);
    }

    [[nodiscard]] bool in_bounds(Vec2i pos) const noexcept {
        return in_bounds(pos.x, pos.y);
    }

    /// Access tile at (x, y) with bounds checking assertion.
    [[nodiscard]] Tile& at(int32_t x, int32_t y) noexcept {
        return tiles_[static_cast<size_t>(y) * width_ + static_cast<size_t>(x)];
    }

    [[nodiscard]] const Tile& at(int32_t x, int32_t y) const noexcept {
        return tiles_[static_cast<size_t>(y) * width_ + static_cast<size_t>(x)];
    }

    [[nodiscard]] Tile& at(Vec2i pos) noexcept {
        return at(pos.x, pos.y);
    }

    [[nodiscard]] const Tile& at(Vec2i pos) const noexcept {
        return at(pos.x, pos.y);
    }

    /// Whether units can step on tile (x, y).
    [[nodiscard]] bool is_walkable(int32_t x, int32_t y) const noexcept {
        return in_bounds(x, y) && at(x, y).is_walkable();
    }

    /// Whether a building can be constructed on tile (x, y).
    [[nodiscard]] bool is_buildable(int32_t x, int32_t y) const noexcept {
        return in_bounds(x, y) && at(x, y).is_buildable();
    }

    /// Verifies whether an open walkable path exists between start and goal (BFS).
    [[nodiscard]] bool check_path_exists(Vec2i start, Vec2i goal) const;

    /// Checks if required ore types exist within a given radius from center.
    [[nodiscard]] bool has_ore_near(Vec2i center, uint32_t radius_tiles, TileType ore_type, uint32_t min_count) const;

    /// Computes a 64-bit deterministic hash of all tiles in the map.
    [[nodiscard]] uint64_t compute_hash() const noexcept;

    /// Returns a compact ASCII art visualization of the map.
    /// step: sampling stride (e.g. 1 = full 128x128, 2 = 64x64).
    [[nodiscard]] std::string to_ascii_string(uint32_t step = 2) const;

    /// Direct const access to raw flat tile vector.
    [[nodiscard]] const std::vector<Tile>& tiles() const noexcept {
        return tiles_;
    }

private:
    uint32_t width_{128};
    uint32_t height_{128};
    std::vector<Tile> tiles_;
};

} // namespace slop

