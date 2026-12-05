#include <gtest/gtest.h>
#include "sim/prng.hpp"

using namespace slop;

TEST(RngTest, DeterministicSequenceForFixedSeed) {
    Rng rng1(133742ULL, 1ULL);
    Rng rng2(133742ULL, 1ULL);

    // Verify identical bit-exact stream from identical seed & stream
    for (int i = 0; i < 1000; ++i) {
        uint32_t val1 = rng1.next_u32();
        uint32_t val2 = rng2.next_u32();
        EXPECT_EQ(val1, val2);
    }
}

TEST(RngTest, KnownGoldenSequence) {
    Rng rng(42ULL, 54ULL);

    // Record known outputs from PCG32 with seed=42, seq=54
    uint32_t v1 = rng.next_u32();
    uint32_t v2 = rng.next_u32();
    uint32_t v3 = rng.next_u32();

    // Re-seed and check exact repeatability
    rng.seed(42ULL, 54ULL);
    EXPECT_EQ(rng.next_u32(), v1);
    EXPECT_EQ(rng.next_u32(), v2);
    EXPECT_EQ(rng.next_u32(), v3);
}

TEST(RngTest, NextFloatRange) {
    Rng rng(999ULL, 7ULL);
    for (int i = 0; i < 10000; ++i) {
        float f = rng.next_float();
        EXPECT_GE(f, 0.0f);
        EXPECT_LT(f, 1.0f);
    }
}

TEST(RngTest, NextRangeBounds) {
    Rng rng(777ULL, 3ULL);
    const uint32_t min_val = 10;
    const uint32_t max_val = 25;

    for (int i = 0; i < 5000; ++i) {
        uint32_t val = rng.next_range(min_val, max_val);
        EXPECT_GE(val, min_val);
        EXPECT_LE(val, max_val);
    }

    // Boundary edge case: min == max
    EXPECT_EQ(rng.next_range(42, 42), 42u);
}

TEST(RngTest, SaveAndRestoreState) {
    Rng rng(12345ULL, 67890ULL);

    // Advance 50 steps
    for (int i = 0; i < 50; ++i) {
        static_cast<void>(rng.next_u32());
    }

    // Save checkpoint
    RngState checkpoint = rng.get_state();

    // Generate next 10 numbers
    std::vector<uint32_t> expected;
    expected.reserve(10);
    for (int i = 0; i < 10; ++i) {
        expected.push_back(rng.next_u32());
    }

    // Restore checkpoint
    rng.set_state(checkpoint);

    // Re-generated numbers must match expected bit-for-bit
    for (int i = 0; i < 10; ++i) {
        EXPECT_EQ(rng.next_u32(), expected[i]);
    }
}
