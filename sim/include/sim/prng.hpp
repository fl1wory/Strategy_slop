#pragma once

#include <cstdint>
#include <compare>

namespace slop {

/// Serialized state of the PCG32 generator.
struct RngState {
    uint64_t state{0};
    uint64_t inc{0};

    constexpr auto operator<=>(const RngState&) const noexcept = default;
};

/// 100% deterministic, platform-independent 32-bit PRNG based on PCG32.
/// Generates uniform pseudo-random sequences with 64-bit internal state.
class Rng {
public:
    /// Default constructor with standard PCG default constants.
    constexpr Rng() noexcept
        : state_(0x853c49e6748fea9bULL), inc_(0xda3e39cb94b95bdbULL | 1ULL) {}

    /// Constructor with initial seed and optional sequence selector.
    explicit Rng(uint64_t init_seed, uint64_t init_seq = 0) noexcept {
        seed(init_seed, init_seq);
    }

    /// Re-seeds the generator with a deterministic 2-step warm-up.
    void seed(uint64_t init_seed, uint64_t init_seq = 0) noexcept {
        state_ = 0U;
        inc_ = (init_seq << 1u) | 1u;
        static_cast<void>(next_u32());
        state_ += init_seed;
        static_cast<void>(next_u32());
    }

    /// Returns the next pseudo-random 32-bit unsigned integer.
    [[nodiscard]] uint32_t next_u32() noexcept {
        uint64_t oldstate = state_;
        state_ = oldstate * 6364136223846793005ULL + inc_;
        uint32_t xorshifted = static_cast<uint32_t>(((oldstate >> 18u) ^ oldstate) >> 27u);
        uint32_t rot = static_cast<uint32_t>(oldstate >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
    }

    /// Returns a uniform float in the half-open interval [0.0f, 1.0f).
    /// Uses 24-bit precision matching IEEE 754 float mantissa without division bias.
    [[nodiscard]] float next_float() noexcept {
        return static_cast<float>(next_u32() >> 8u) * (1.0f / 16777216.0f);
    }

    /// Returns a uniform integer in the closed interval [min_inclusive, max_inclusive].
    /// Employs rejection sampling (Lemire/PCG threshold) to eliminate modulo bias.
    [[nodiscard]] uint32_t next_range(uint32_t min_inclusive, uint32_t max_inclusive) noexcept {
        if (min_inclusive >= max_inclusive) {
            return min_inclusive;
        }
        uint32_t bound = max_inclusive - min_inclusive + 1u;
        uint32_t threshold = static_cast<uint32_t>(-bound) % bound;
        while (true) {
            uint32_t r = next_u32();
            if (r >= threshold) {
                return min_inclusive + (r % bound);
            }
        }
    }

    /// Returns current internal state for serialization/checkpoints.
    [[nodiscard]] constexpr RngState get_state() const noexcept {
        return {state_, inc_};
    }

    /// Restores internal state from a checkpoint.
    constexpr void set_state(const RngState& s) noexcept {
        state_ = s.state;
        inc_ = s.inc | 1ULL;
    }

private:
    uint64_t state_{0x853c49e6748fea9bULL};
    uint64_t inc_{0xda3e39cb94b95bdbULL | 1ULL};
};

} // namespace slop
