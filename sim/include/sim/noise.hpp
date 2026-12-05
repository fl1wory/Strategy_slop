#pragma once

#include "sim/prng.hpp"
#include <array>
#include <cmath>
#include <algorithm>
#include <cstdint>

namespace slop {

/// Deterministic 2D Simplex Noise generator with fractal octaves.
/// Completely standalone, zero third-party dependencies.
class SimplexNoise {
public:
    explicit SimplexNoise(uint64_t seed = 0) noexcept {
        init(seed);
    }

    /// Re-initializes the permutation table deterministically from seed.
    void init(uint64_t seed) noexcept {
        Rng rng(seed, 101ULL);
        for (uint32_t i = 0; i < 256; ++i) {
            perm_base_[i] = static_cast<uint8_t>(i);
        }
        // Fisher-Yates shuffle
        for (uint32_t i = 255; i > 0; --i) {
            uint32_t j = rng.next_range(0, i);
            std::swap(perm_base_[i], perm_base_[j]);
        }
        // Duplicate into 512-entry table
        for (uint32_t i = 0; i < 256; ++i) {
            perm_[i] = perm_base_[i];
            perm_[i + 256] = perm_base_[i];
        }
    }

    /// Returns single-octave simplex noise value in range [-1.0f, 1.0f].
    [[nodiscard]] float sample2d(float xin, float yin) const noexcept {
        constexpr float F2 = 0.3660254037844386f; // 0.5 * (sqrt(3.0) - 1.0)
        constexpr float G2 = 0.21132486540518713f; // (3.0 - sqrt(3.0)) / 6.0

        float s = (xin + yin) * F2;
        int i = static_cast<int>(std::floor(xin + s));
        int j = static_cast<int>(std::floor(yin + s));

        float t = static_cast<float>(i + j) * G2;
        float x0 = xin - (static_cast<float>(i) - t);
        float y0 = yin - (static_cast<float>(j) - t);

        int i1 = 0;
        int j1 = 0;
        if (x0 > y0) {
            i1 = 1;
        } else {
            j1 = 1;
        }

        float x1 = x0 - static_cast<float>(i1) + G2;
        float y1 = y0 - static_cast<float>(j1) + G2;
        float x2 = x0 - 1.0f + 2.0f * G2;
        float y2 = y0 - 1.0f + 2.0f * G2;

        int ii = i & 255;
        int jj = j & 255;

        uint8_t gi0 = static_cast<uint8_t>(perm_[ii + perm_[jj]] & 7u);
        uint8_t gi1 = static_cast<uint8_t>(perm_[ii + i1 + perm_[jj + j1]] & 7u);
        uint8_t gi2 = static_cast<uint8_t>(perm_[ii + 1 + perm_[jj + 1]] & 7u);

        float n0 = 0.0f;
        float t0 = 0.5f - x0 * x0 - y0 * y0;
        if (t0 > 0.0f) {
            t0 *= t0;
            n0 = t0 * t0 * (GRAD2[gi0][0] * x0 + GRAD2[gi0][1] * y0);
        }

        float n1 = 0.0f;
        float t1 = 0.5f - x1 * x1 - y1 * y1;
        if (t1 > 0.0f) {
            t1 *= t1;
            n1 = t1 * t1 * (GRAD2[gi1][0] * x1 + GRAD2[gi1][1] * y1);
        }

        float n2 = 0.0f;
        float t2 = 0.5f - x2 * x2 - y2 * y2;
        if (t2 > 0.0f) {
            t2 *= t2;
            n2 = t2 * t2 * (GRAD2[gi2][0] * x2 + GRAD2[gi2][1] * y2);
        }

        return 70.0f * (n0 + n1 + n2);
    }

    /// Returns multi-octave fractal noise normalized to [0.0f, 1.0f].
    [[nodiscard]] float fractal2d(float x, float y, uint32_t octaves, float frequency, float persistence = 0.5f, float lacunarity = 2.0f) const noexcept {
        float total = 0.0f;
        float amp = 1.0f;
        float max_amp = 0.0f;
        float freq = frequency;

        for (uint32_t o = 0; o < octaves; ++o) {
            total += sample2d(x * freq, y * freq) * amp;
            max_amp += amp;
            amp *= persistence;
            freq *= lacunarity;
        }

        if (max_amp <= 0.0f) {
            return 0.5f;
        }
        float normalized = (total / max_amp + 1.0f) * 0.5f;
        return std::clamp(normalized, 0.0f, 1.0f);
    }

private:
    static constexpr std::array<std::array<float, 2>, 8> GRAD2{{
        { 1.0f,  0.0f}, {-1.0f,  0.0f}, { 0.0f,  1.0f}, { 0.0f, -1.0f},
        { 0.70710678f,  0.70710678f}, {-0.70710678f,  0.70710678f},
        { 0.70710678f, -0.70710678f}, {-0.70710678f, -0.70710678f}
    }};

    std::array<uint8_t, 256> perm_base_{};
    std::array<uint8_t, 512> perm_{};
};

} // namespace slop

