#include <gtest/gtest.h>
#include "sim/map.hpp"
#include "sim/data_loader.hpp"
#include <iostream>

using namespace slop;

#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "data"
#endif

class MapTest : public ::testing::Test {
protected:
    void SetUp() override {
        config = DataLoader::load_from_directory(TEST_DATA_DIR);
    }

    GameConfig config;
};

TEST_F(MapTest, SameSeedGivesIdenticalHash) {
    Map map1;
    Map map2;

    const uint64_t test_seed = 987654321ULL;
    ASSERT_TRUE(map1.generate(test_seed, config.map_gen));
    ASSERT_TRUE(map2.generate(test_seed, config.map_gen));

    EXPECT_EQ(map1.compute_hash(), map2.compute_hash());

    for (int32_t y = 0; y < 128; ++y) {
        for (int32_t x = 0; x < 128; ++x) {
            EXPECT_EQ(map1.at(x, y).type, map2.at(x, y).type);
            EXPECT_EQ(map1.at(x, y).ore_amount, map2.at(x, y).ore_amount);
        }
    }
}

TEST_F(MapTest, DifferentSeedsGiveDifferentMaps) {
    Map map1;
    Map map2;

    ASSERT_TRUE(map1.generate(11111ULL, config.map_gen));
    ASSERT_TRUE(map2.generate(99999ULL, config.map_gen));

    EXPECT_NE(map1.compute_hash(), map2.compute_hash());
}

TEST_F(MapTest, SymmetryHoldsForAllTiles) {
    Map map;
    const uint64_t seed = 1337ULL;
    ASSERT_TRUE(map.generate(seed, config.map_gen));

    for (int32_t y = 0; y < 128; ++y) {
        for (int32_t x = 0; x < 128; ++x) {
            int32_t sym_x = 127 - x;
            int32_t sym_y = 127 - y;

            const auto& t1 = map.at(x, y);
            const auto& t2 = map.at(sym_x, sym_y);

            EXPECT_EQ(t1.type, t2.type)
                << "Tile type mismatch at (" << x << ", " << y << ") vs symmetric (" << sym_x << ", " << sym_y << ")";
            EXPECT_EQ(t1.ore_amount, t2.ore_amount)
                << "Ore amount mismatch at (" << x << ", " << y << ") vs symmetric (" << sym_x << ", " << sym_y << ")";
        }
    }
}

TEST_F(MapTest, CoresAreConnected) {
    Map map;
    const uint64_t seed = 777ULL;
    ASSERT_TRUE(map.generate(seed, config.map_gen));

    Vec2i core1{18, 18};
    Vec2i core2{109, 109};

    EXPECT_TRUE(map.is_walkable(core1.x, core1.y));
    EXPECT_TRUE(map.is_walkable(core2.x, core2.y));
    EXPECT_TRUE(map.check_path_exists(core1, core2));
}

TEST_F(MapTest, OrePresentInSpecifiedRadius) {
    Map map;
    const uint64_t seed = 42ULL;
    ASSERT_TRUE(map.generate(seed, config.map_gen));

    Vec2i core1{18, 18};
    Vec2i core2{109, 109};

    // Both cores must have at least 10 tiles of iron and 10 tiles of copper within radius 15
    EXPECT_TRUE(map.has_ore_near(core1, 15, TileType::ore_iron, 10));
    EXPECT_TRUE(map.has_ore_near(core1, 15, TileType::ore_copper, 10));

    EXPECT_TRUE(map.has_ore_near(core2, 15, TileType::ore_iron, 10));
    EXPECT_TRUE(map.has_ore_near(core2, 15, TileType::ore_copper, 10));
}

TEST_F(MapTest, OneThousandSeedsWithoutFailure) {
    Map map;
    const Vec2i core1{18, 18};
    const Vec2i core2{109, 109};

    for (uint64_t s = 1; s <= 1000; ++s) {
        bool ok = map.generate(s, config.map_gen);
        ASSERT_TRUE(ok) << "Map generation failed for seed: " << s;

        // Verify connectivity
        ASSERT_TRUE(map.check_path_exists(core1, core2))
            << "Cores not connected for seed: " << s;

        // Verify starter ores near core 1
        ASSERT_TRUE(map.has_ore_near(core1, 15, TileType::ore_iron, 10))
            << "Missing iron ore near core 1 for seed: " << s;
        ASSERT_TRUE(map.has_ore_near(core1, 15, TileType::ore_copper, 10))
            << "Missing copper ore near core 1 for seed: " << s;

        // Verify symmetry at key test points
        EXPECT_EQ(map.at(10, 20).type, map.at(117, 107).type);
        EXPECT_EQ(map.at(50, 30).type, map.at(77, 97).type);
        EXPECT_EQ(map.at(63, 63).type, map.at(64, 64).type);
    }
}

TEST_F(MapTest, AsciiVisualization) {
    Map map;
    ASSERT_TRUE(map.generate(1337ULL, config.map_gen));

    // Stride 2 produces a 64x64 character preview
    std::string ascii = map.to_ascii_string(2);
    EXPECT_FALSE(ascii.empty());
    EXPECT_NE(ascii.find('1'), std::string::npos); // Core 1 marker
    EXPECT_NE(ascii.find('2'), std::string::npos); // Core 2 marker
    EXPECT_NE(ascii.find('I'), std::string::npos); // Iron ore
    EXPECT_NE(ascii.find('C'), std::string::npos); // Copper ore

    std::cout << "\n=== ASCII Map Preview (Seed 1337, 64x64 Stride 2) ===\n"
              << ascii << std::endl;
}
