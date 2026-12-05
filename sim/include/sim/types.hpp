#pragma once

#include <cstdint>
#include <compare>

namespace slop {

/// Generational handle for safe, deterministic referencing of pooled entities.
struct Handle {
    uint32_t index{0};
    uint32_t generation{0};

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return generation != 0;
    }

    constexpr auto operator<=>(const Handle&) const noexcept = default;
};

/// 2D integer vector (tiles, grid offsets).
struct Vec2i {
    int32_t x{0};
    int32_t y{0};

    constexpr auto operator<=>(const Vec2i&) const noexcept = default;

    constexpr Vec2i& operator+=(const Vec2i& o) noexcept {
        x += o.x;
        y += o.y;
        return *this;
    }

    constexpr Vec2i& operator-=(const Vec2i& o) noexcept {
        x -= o.x;
        y -= o.y;
        return *this;
    }
};

constexpr Vec2i operator+(Vec2i a, Vec2i b) noexcept {
    return {a.x + b.x, a.y + b.y};
}

constexpr Vec2i operator-(Vec2i a, Vec2i b) noexcept {
    return {a.x - b.x, a.y - b.y};
}

/// 2D floating-point vector (pixel positions, velocities).
struct Vec2f {
    float x{0.0f};
    float y{0.0f};

    constexpr auto operator<=>(const Vec2f&) const noexcept = default;
};

/// 4-way cardinal directions for conveyors, orientation, and movement.
enum class Direction : uint8_t {
    up = 0,
    right = 1,
    down = 2,
    left = 3,
    none = 4
};

/// Converts Direction enum to tile offset vector.
[[nodiscard]] constexpr Vec2i direction_to_vec(Direction dir) noexcept {
    switch (dir) {
        case Direction::up:    return Vec2i{ 0, -1};
        case Direction::right: return Vec2i{ 1,  0};
        case Direction::down:  return Vec2i{ 0,  1};
        case Direction::left:  return Vec2i{-1,  0};
        case Direction::none:  return Vec2i{ 0,  0};
    }
    return Vec2i{0, 0};
}

/// Returns the opposite cardinal direction.
[[nodiscard]] constexpr Direction opposite_direction(Direction dir) noexcept {
    switch (dir) {
        case Direction::up:    return Direction::down;
        case Direction::right: return Direction::left;
        case Direction::down:  return Direction::up;
        case Direction::left:  return Direction::right;
        case Direction::none:  return Direction::none;
    }
    return Direction::none;
}

} // namespace slop

