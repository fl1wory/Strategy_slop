#pragma once

#include "sim/types.hpp"

#include <array>
#include <vector>
#include <cstdint>
#include <utility>

namespace slop {

/// Integration + direction field over the tile grid toward a set of goal tiles
/// (docs/05 §6.1). Uses 8-connected Dijkstra with integer costs (10 orthogonal,
/// 14 diagonal); diagonal steps are only allowed when both adjacent orthogonal
/// tiles are passable, so units never cut corners of obstacles.
///
/// Fully deterministic: the priority queue breaks ties by tile index.
///
/// A field can be computed in a 180°-rotated frame (`rotated = true`, used for player 2):
/// the search and all tie-breaks then run in that player's own frame, so two players in
/// mirrored situations get exactly mirrored fields. Queries always take world tiles and
/// return world directions; only distances()/directions() expose the internal frame.
class FlowField {
public:
    static constexpr uint32_t kUnreachable = 0xFFFFFFFFu;
    static constexpr uint8_t kNoDir = 0xFF;
    static constexpr uint32_t kCostStraight = 10;
    static constexpr uint32_t kCostDiagonal = 14;

    /// Neighbour offsets, index = direction code stored in the field.
    /// Order: N, NE, E, SE, S, SW, W, NW.
    static constexpr std::array<Vec2i, 8> kOffsets{{
        { 0, -1}, { 1, -1}, { 1,  0}, { 1,  1},
        { 0,  1}, {-1,  1}, {-1,  0}, {-1, -1}
    }};

    void init(uint32_t width, uint32_t height);

    /// Recomputes the field. `passable` is a width*height grid (1 = units can walk).
    /// Goal tiles are seeded with distance 0 even when not passable (e.g. an enemy core),
    /// so units path to the tiles adjacent to them.
    void compute(const std::vector<uint8_t>& passable, const std::vector<Vec2i>& goals, bool rotated = false);

    /// Marks every tile unreachable (no goal).
    void clear();

    [[nodiscard]] uint32_t width() const noexcept { return width_; }
    [[nodiscard]] uint32_t height() const noexcept { return height_; }

    [[nodiscard]] bool in_bounds(Vec2i p) const noexcept {
        return p.x >= 0 && p.y >= 0 && p.x < static_cast<int32_t>(width_) && p.y < static_cast<int32_t>(height_);
    }

    /// Integrated path cost from world tile to the nearest goal (kUnreachable if none).
    [[nodiscard]] uint32_t distance(Vec2i p) const noexcept {
        return in_bounds(p) ? dist_[index(to_frame(p))] : kUnreachable;
    }

    /// World direction code (index into kOffsets) of the next tile toward the goal,
    /// or kNoDir on goal tiles and unreachable tiles.
    [[nodiscard]] uint8_t direction(Vec2i p) const noexcept {
        if (!in_bounds(p)) return kNoDir;
        const uint8_t d = dir_[index(to_frame(p))];
        return (rotated_ && d != kNoDir) ? static_cast<uint8_t>((d + 4) % 8) : d;
    }

    [[nodiscard]] bool rotated() const noexcept { return rotated_; }

    /// Raw arrays, indexed in the field's own frame (rotated by 180° if rotated()).
    [[nodiscard]] const std::vector<uint32_t>& distances() const noexcept { return dist_; }
    [[nodiscard]] const std::vector<uint8_t>& directions() const noexcept { return dir_; }

private:
    /// World tile <-> frame tile (self-inverse).
    [[nodiscard]] Vec2i to_frame(Vec2i p) const noexcept {
        return rotated_ ? Vec2i{static_cast<int32_t>(width_) - 1 - p.x, static_cast<int32_t>(height_) - 1 - p.y} : p;
    }

    [[nodiscard]] size_t index(Vec2i p) const noexcept {
        return static_cast<size_t>(p.y) * width_ + static_cast<size_t>(p.x);
    }

    uint32_t width_{0};
    uint32_t height_{0};
    std::vector<uint32_t> dist_;
    std::vector<uint8_t> dir_;
    std::vector<uint8_t> is_goal_;
    std::vector<std::pair<uint32_t, uint32_t>> heap_; // (distance, tile index), reused
    std::vector<uint8_t> frame_passable_;             // passable grid in the field's frame
    bool rotated_{false};
};

} // namespace slop
