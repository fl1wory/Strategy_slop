#pragma once

#include <cstdint>
#include <cmath>
#include <compare>

namespace slop {

/// Deterministic integer square root: floor(sqrt(v)) for any uint64_t.
[[nodiscard]] constexpr uint64_t isqrt_u64(uint64_t v) noexcept {
    if (v < 2) return v;
    // Bit-by-bit method: exact, branch-predictable, no floating point.
    uint64_t res = 0;
    uint64_t bit = uint64_t{1} << 62;
    while (bit > v) bit >>= 2;
    while (bit != 0) {
        if (v >= res + bit) {
            v -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

/// Signed 16.16 fixed-point number. All simulation geometry for units uses this type
/// so that results are bit-identical across compilers, optimisation levels and CPUs.
///
/// Range: about +-32767. Unit positions are stored in pixels (0..2048), which leaves
/// ample headroom; products are computed in 64-bit.
struct Fixed {
    static constexpr int kFracBits = 16;
    static constexpr int32_t kOneRaw = int32_t{1} << kFracBits;

    int32_t raw{0};

    [[nodiscard]] static constexpr Fixed from_raw(int32_t r) noexcept { return Fixed{r}; }
    [[nodiscard]] static constexpr Fixed from_int(int32_t v) noexcept { return Fixed{v * kOneRaw}; }

    /// Load-time conversion from config values. Never call this inside the tick.
    [[nodiscard]] static Fixed from_double(double v) noexcept {
        return Fixed{static_cast<int32_t>(std::llround(v * static_cast<double>(kOneRaw)))};
    }

    /// For rendering / observations only.
    [[nodiscard]] constexpr double to_double() const noexcept {
        return static_cast<double>(raw) / static_cast<double>(kOneRaw);
    }
    [[nodiscard]] constexpr float to_float() const noexcept {
        return static_cast<float>(raw) / static_cast<float>(kOneRaw);
    }

    /// floor(value) as integer (arithmetic shift is well-defined in C++20).
    [[nodiscard]] constexpr int32_t floor_int() const noexcept { return raw >> kFracBits; }

    constexpr Fixed operator-() const noexcept { return Fixed{-raw}; }
    constexpr Fixed& operator+=(Fixed o) noexcept { raw += o.raw; return *this; }
    constexpr Fixed& operator-=(Fixed o) noexcept { raw -= o.raw; return *this; }

    friend constexpr Fixed operator+(Fixed a, Fixed b) noexcept { return Fixed{a.raw + b.raw}; }
    friend constexpr Fixed operator-(Fixed a, Fixed b) noexcept { return Fixed{a.raw - b.raw}; }
    friend constexpr Fixed operator*(Fixed a, Fixed b) noexcept {
        return Fixed{static_cast<int32_t>((static_cast<int64_t>(a.raw) * b.raw) >> kFracBits)};
    }
    friend constexpr Fixed operator/(Fixed a, Fixed b) noexcept {
        return Fixed{static_cast<int32_t>((static_cast<int64_t>(a.raw) * kOneRaw) / b.raw)};
    }
    friend constexpr Fixed operator*(Fixed a, int32_t k) noexcept { return Fixed{a.raw * k}; }
    friend constexpr Fixed operator/(Fixed a, int32_t k) noexcept { return Fixed{a.raw / k}; }

    constexpr auto operator<=>(const Fixed&) const noexcept = default;
};

/// 2D fixed-point vector (unit positions and velocities, in pixels / pixels-per-tick).
struct FixedVec2 {
    Fixed x{};
    Fixed y{};

    constexpr FixedVec2& operator+=(FixedVec2 o) noexcept { x += o.x; y += o.y; return *this; }
    constexpr FixedVec2& operator-=(FixedVec2 o) noexcept { x -= o.x; y -= o.y; return *this; }
    friend constexpr FixedVec2 operator+(FixedVec2 a, FixedVec2 b) noexcept { return {a.x + b.x, a.y + b.y}; }
    friend constexpr FixedVec2 operator-(FixedVec2 a, FixedVec2 b) noexcept { return {a.x - b.x, a.y - b.y}; }

    constexpr auto operator<=>(const FixedVec2&) const noexcept = default;

    /// Squared length in raw units (raw^2), exact in 64 bits for |components| < 2^31.
    [[nodiscard]] constexpr int64_t length_sq_raw() const noexcept {
        return static_cast<int64_t>(x.raw) * x.raw + static_cast<int64_t>(y.raw) * y.raw;
    }

    /// Euclidean length, floor-rounded to raw precision.
    [[nodiscard]] constexpr Fixed length() const noexcept {
        return Fixed::from_raw(static_cast<int32_t>(isqrt_u64(static_cast<uint64_t>(length_sq_raw()))));
    }

    /// Returns this vector rescaled to `len` (zero vector stays zero).
    [[nodiscard]] constexpr FixedVec2 with_length(Fixed len) const noexcept {
        Fixed cur = length();
        if (cur.raw == 0) return FixedVec2{};
        return FixedVec2{
            Fixed::from_raw(static_cast<int32_t>(static_cast<int64_t>(x.raw) * len.raw / cur.raw)),
            Fixed::from_raw(static_cast<int32_t>(static_cast<int64_t>(y.raw) * len.raw / cur.raw))
        };
    }
};

} // namespace slop
