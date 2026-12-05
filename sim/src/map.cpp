#include "sim/map.hpp"
#include "sim/noise.hpp"
#include "sim/prng.hpp"

#include <cmath>
#include <sstream>

namespace slop {

void Map::init(uint32_t width, uint32_t height) {
    width_ = width;
    height_ = height;
    tiles_.assign(static_cast<size_t>(width_) * height_, Tile{TileType::floor, 0, 0, 0});
}

bool Map::check_path_exists(Vec2i start, Vec2i goal) const {
    if (!is_walkable(start.x, start.y) || !is_walkable(goal.x, goal.y)) {
        return false;
    }
    if (start == goal) {
        return true;
    }

    std::vector<uint8_t> visited(static_cast<size_t>(width_) * height_, 0);
    std::vector<Vec2i> queue;
    queue.reserve(static_cast<size_t>(width_) * height_);

    queue.push_back(start);
    visited[static_cast<size_t>(start.y) * width_ + static_cast<size_t>(start.x)] = 1;

    size_t head = 0;
    constexpr int32_t DX[4] = { 0, 0, 1, -1 };
    constexpr int32_t DY[4] = { 1, -1, 0, 0 };

    while (head < queue.size()) {
        Vec2i curr = queue[head++];
        if (curr == goal) {
            return true;
        }

        for (int i = 0; i < 4; ++i) {
            int32_t nx = curr.x + DX[i];
            int32_t ny = curr.y + DY[i];
            if (in_bounds(nx, ny)) {
                size_t n_idx = static_cast<size_t>(ny) * width_ + static_cast<size_t>(nx);
                if (!visited[n_idx] && tiles_[n_idx].is_walkable()) {
                    visited[n_idx] = 1;
                    queue.push_back(Vec2i{nx, ny});
                }
            }
        }
    }

    return false;
}

bool Map::has_ore_near(Vec2i center, uint32_t radius_tiles, TileType ore_type, uint32_t min_count) const {
    uint32_t count = 0;
    int32_t r = static_cast<int32_t>(radius_tiles);
    int32_t r2 = r * r;

    for (int32_t dy = -r; dy <= r; ++dy) {
        for (int32_t dx = -r; dx <= r; ++dx) {
            if (dx * dx + dy * dy <= r2) {
                int32_t x = center.x + dx;
                int32_t y = center.y + dy;
                if (in_bounds(x, y) && at(x, y).type == ore_type) {
                    ++count;
                    if (count >= min_count) {
                        return true;
                    }
                }
            }
        }
    }

    return false;
}

bool Map::generate(uint64_t seed, const MapGenConfig& config, uint32_t width, uint32_t height) {
    init(width, height);

    const Vec2i core1_center{18, 18};
    const Vec2i core2_center{static_cast<int32_t>(width_ - 1 - 18), static_cast<int32_t>(height_ - 1 - 18)};
    const int32_t half_h = static_cast<int32_t>(height_ / 2);

    uint32_t max_attempts = config.connectivity.max_retries_on_unreachable;
    if (max_attempts == 0) {
        max_attempts = 1;
    }

    for (uint32_t attempt = 0; attempt < max_attempts; ++attempt) {
        uint64_t sub_seed = seed + static_cast<uint64_t>(attempt) * 104729ULL;
        SimplexNoise noise(sub_seed);

        // Step 1: Terrain noise on upper half, mirrored with 180° rotational symmetry
        for (int32_t y = 0; y < half_h; ++y) {
            for (int32_t x = 0; x < static_cast<int32_t>(width_); ++x) {
                float val = noise.fractal2d(
                    static_cast<float>(x),
                    static_cast<float>(y),
                    config.terrain_noise.octaves,
                    config.terrain_noise.frequency
                );

                TileType t_type = (val > config.terrain_noise.rock_threshold)
                    ? TileType::rock_obstacle
                    : TileType::floor;

                at(x, y) = Tile{t_type, 0, 0, 0};

                // Central symmetry: (sym_x, sym_y) = (W - 1 - x, H - 1 - y)
                int32_t sym_x = static_cast<int32_t>(width_ - 1 - x);
                int32_t sym_y = static_cast<int32_t>(height_ - 1 - y);
                at(sym_x, sym_y) = Tile{t_type, 0, 0, 0};
            }
        }

        // Step 2: Clear safe zone around both cores
        int32_t safe_r = static_cast<int32_t>(config.cores.safe_zone_radius_tiles);
        int32_t safe_r2 = safe_r * safe_r;
        for (int32_t dy = -safe_r; dy <= safe_r; ++dy) {
            for (int32_t dx = -safe_r; dx <= safe_r; ++dx) {
                if (dx * dx + dy * dy <= safe_r2) {
                    int32_t x1 = core1_center.x + dx;
                    int32_t y1 = core1_center.y + dy;
                    if (in_bounds(x1, y1)) {
                        at(x1, y1).type = TileType::floor;
                        int32_t sx = static_cast<int32_t>(width_ - 1 - x1);
                        int32_t sy = static_cast<int32_t>(height_ - 1 - y1);
                        at(sx, sy).type = TileType::floor;
                    }
                }
            }
        }

        // Step 3: Starter ore clusters near Core 1 (and mirrored to Core 2)
        int32_t start_r = static_cast<int32_t>(config.starter_ore.cluster_radius_tiles);
        int32_t start_r2 = start_r * start_r;
        Vec2i iron_start{core1_center.x + static_cast<int32_t>(config.starter_ore.distance_from_core_tiles), core1_center.y};
        Vec2i copper_start{core1_center.x, core1_center.y + static_cast<int32_t>(config.starter_ore.distance_from_core_tiles)};

        for (int32_t dy = -start_r; dy <= start_r; ++dy) {
            for (int32_t dx = -start_r; dx <= start_r; ++dx) {
                if (dx * dx + dy * dy <= start_r2) {
                    // Iron starter
                    int32_t ix = iron_start.x + dx;
                    int32_t iy = iron_start.y + dy;
                    if (in_bounds(ix, iy)) {
                        at(ix, iy) = Tile{TileType::ore_iron, config.starter_ore.iron_amount_per_tile, 0, 0};
                        at(width_ - 1 - ix, height_ - 1 - iy) = at(ix, iy);
                    }
                    // Copper starter
                    int32_t cx = copper_start.x + dx;
                    int32_t cy = copper_start.y + dy;
                    if (in_bounds(cx, cy)) {
                        at(cx, cy) = Tile{TileType::ore_copper, config.starter_ore.copper_amount_per_tile, 0, 0};
                        at(width_ - 1 - cx, height_ - 1 - cy) = at(cx, cy);
                    }
                }
            }
        }

        // Step 4: Field ore clusters in upper half
        Rng field_rng(sub_seed + 987654ULL, 33ULL);
        int32_t field_r = static_cast<int32_t>(config.field_ore.cluster_radius_tiles);
        int32_t field_r2 = field_r * field_r;

        for (uint32_t c = 0; c < config.field_ore.clusters_per_half; ++c) {
            int32_t cx = static_cast<int32_t>(field_rng.next_range(16, width_ - 16));
            int32_t cy = static_cast<int32_t>(field_rng.next_range(12, static_cast<uint32_t>(half_h - 4)));

            // Keep clear of core 1 safe zone
            int32_t d_core1 = (cx - core1_center.x) * (cx - core1_center.x) + (cy - core1_center.y) * (cy - core1_center.y);
            if (d_core1 <= (safe_r + 4) * (safe_r + 4)) {
                continue;
            }

            TileType o_type = (c % 2 == 0) ? TileType::ore_iron : TileType::ore_copper;
            uint32_t o_amt = (o_type == TileType::ore_iron)
                ? config.field_ore.iron_amount_per_tile
                : config.field_ore.copper_amount_per_tile;

            for (int32_t dy = -field_r; dy <= field_r; ++dy) {
                for (int32_t dx = -field_r; dx <= field_r; ++dx) {
                    if (dx * dx + dy * dy <= field_r2) {
                        int32_t px = cx + dx;
                        int32_t py = cy + dy;
                        if (in_bounds(px, py) && at(px, py).type == TileType::floor) {
                            at(px, py) = Tile{o_type, o_amt, 0, 0};
                            at(width_ - 1 - px, height_ - 1 - py) = at(px, py);
                        }
                    }
                }
            }
        }

        // Step 5: Verification of connectivity and ore presence
        bool path_ok = check_path_exists(core1_center, core2_center);
        bool ore_ok = has_ore_near(core1_center, 15, TileType::ore_iron, 10) &&
                      has_ore_near(core1_center, 15, TileType::ore_copper, 10);

        if (path_ok && ore_ok) {
            return true;
        }

        // If reachability enforcement is active and this is the final attempt, carve symmetric corridor
        if (config.connectivity.enforce_reachability && (attempt + 1 == max_attempts)) {
            // Carve symmetric diagonal corridor connecting the safe zones
            int32_t min_coord = core1_center.x;
            int32_t max_coord = core2_center.x;
            for (int32_t k = min_coord; k <= max_coord; ++k) {
                for (int32_t dy = -2; dy <= 2; ++dy) {
                    for (int32_t dx = -2; dx <= 2; ++dx) {
                        if (dx * dx + dy * dy <= 4) {
                            int32_t px = k + dx;
                            int32_t py = k + dy;
                            if (in_bounds(px, py) && at(px, py).type == TileType::rock_obstacle) {
                                at(px, py).type = TileType::floor;
                                at(width_ - 1 - px, height_ - 1 - py).type = TileType::floor;
                            }
                        }
                    }
                }
            }
            if (check_path_exists(core1_center, core2_center)) {
                return true;
            }
        }
    }

    return check_path_exists(core1_center, core2_center);
}

uint64_t Map::compute_hash() const noexcept {
    // 64-bit FNV-1a deterministic hash
    uint64_t hash = 14695981039346656037ULL;
    for (const auto& tile : tiles_) {
        uint64_t val = static_cast<uint64_t>(tile.type) |
                      (static_cast<uint64_t>(tile.ore_amount) << 8u) |
                      (static_cast<uint64_t>(tile.building_id) << 32u);
        hash ^= val;
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::string Map::to_ascii_string(uint32_t step) const {
    if (step == 0) {
        step = 1;
    }
    std::stringstream ss;
    for (uint32_t y = 0; y < height_; y += step) {
        for (uint32_t x = 0; x < width_; x += step) {
            // Check core centers
            if (x >= 16 && x <= 19 && y >= 16 && y <= 19) {
                ss << '1';
                continue;
            }
            if (x >= width_ - 20 && x <= width_ - 17 && y >= height_ - 20 && y <= height_ - 17) {
                ss << '2';
                continue;
            }

            const auto& t = at(static_cast<int32_t>(x), static_cast<int32_t>(y));
            switch (t.type) {
                case TileType::floor:
                    ss << '.';
                    break;
                case TileType::rock_obstacle:
                    ss << '#';
                    break;
                case TileType::ore_iron:
                    ss << 'I';
                    break;
                case TileType::ore_copper:
                    ss << 'C';
                    break;
            }
        }
        ss << '\n';
    }
    return ss.str();
}

} // namespace slop

