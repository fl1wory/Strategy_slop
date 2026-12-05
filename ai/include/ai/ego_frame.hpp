#pragma once

#include "sim/types.hpp"
#include "sim/fixed.hpp"

#include <cstdint>

namespace slop::ai {

/// Player-relative ("egocentric") coordinate frame.
///
/// The map is centrally symmetric (180° rotation), so player 2 sees the world rotated by
/// 180°: every agent observes itself in the top-left corner and issues commands in that
/// same frame. One policy can therefore play either side, and both sides' experience is
/// interchangeable for self-play. Player 1's frame is the identity.
class EgoFrame {
public:
    EgoFrame(uint32_t width_tiles, uint32_t height_tiles, uint8_t player_id) noexcept
        : w_(static_cast<int32_t>(width_tiles)), h_(static_cast<int32_t>(height_tiles)), rotated_(player_id == 2) {}

    [[nodiscard]] bool rotated() const noexcept { return rotated_; }

    /// Single tile: ego <-> world (the transform is its own inverse).
    [[nodiscard]] Vec2i tile(Vec2i p) const noexcept {
        return rotated_ ? Vec2i{w_ - 1 - p.x, h_ - 1 - p.y} : p;
    }

    /// Top-left corner of a w x h footprint: ego <-> world (also self-inverse).
    [[nodiscard]] Vec2i footprint(Vec2i top_left, uint32_t w, uint32_t h) const noexcept {
        return rotated_ ? Vec2i{w_ - top_left.x - static_cast<int32_t>(w), h_ - top_left.y - static_cast<int32_t>(h)}
                        : top_left;
    }

    /// Direction: ego <-> world.
    [[nodiscard]] Direction direction(Direction d) const noexcept {
        return rotated_ ? opposite_direction(d) : d;
    }

    /// Flat index of a world tile in an ego-frame row-major grid.
    [[nodiscard]] size_t ego_index_of_world(Vec2i world) const noexcept {
        const Vec2i e = tile(world);
        return static_cast<size_t>(e.y) * static_cast<size_t>(w_) + static_cast<size_t>(e.x);
    }

private:
    int32_t w_;
    int32_t h_;
    bool rotated_;
};

} // namespace slop::ai
