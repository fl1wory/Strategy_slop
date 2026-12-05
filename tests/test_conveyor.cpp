#include <gtest/gtest.h>
#include "sim/conveyor.hpp"
#include "sim/building.hpp"
#include "sim/data_loader.hpp"
#include "sim/prng.hpp"

#include <vector>
#include <string>

#include "test_helpers.hpp"

using namespace slop;
using namespace slop::test;

#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "data"
#endif

class ConveyorTest : public ::testing::Test {
protected:
    void SetUp() override {
        config = DataLoader::load_from_directory(TEST_DATA_DIR);
        map.generate(1337ULL, config.map_gen);
        building_sys = std::make_unique<BuildingSystem>(map, config);
        conveyor_sys = std::make_unique<ConveyorSystem>(map, *building_sys, config);
    }

    /// Helper to spawn an active receiving building directly in pool
    Building* create_test_storage(Vec2i pos, uint32_t w = 2, uint32_t h = 2, uint32_t capacity = 1000) {
        Handle handle = building_sys->pool().emplace();
        Building* b = building_sys->pool().get(handle);
        b->handle = handle;
        b->kind = BuildingKind::generic;
        b->owner_player_id = 1;
        b->top_left = pos;
        b->width = w;
        b->height = h;
        b->direction = Direction::none;
        b->max_health = 1000;
        b->current_health = 1000;
        b->state = BuildingState::active;
        b->build_time_ticks = 0;
        b->build_progress_ticks = 0;

        b->inventory.set_stack_limit(I("iron_ore"), capacity);
        b->inventory.set_stack_limit(I("copper_ore"), capacity);
        b->inventory.set_stack_limit(I("iron_plate"), capacity);
        b->inventory.set_stack_limit(ItemId{10}, capacity);
        b->inventory.set_stack_limit(ItemId{11}, capacity);

        uint32_t bid = handle.index + 1;
        for (uint32_t dy = 0; dy < h; ++dy) {
            for (uint32_t dx = 0; dx < w; ++dx) {
                map.at(pos.x + static_cast<int32_t>(dx), pos.y + static_cast<int32_t>(dy)).building_id = bid;
            }
        }
        return b;
    }

    GameConfig config;
    Map map;
    std::unique_ptr<BuildingSystem> building_sys;
    std::unique_ptr<ConveyorSystem> conveyor_sys;
};

// 1. Throughput test: Exactly 2.0 items/sec (1 item every 15 ticks at 30 Hz)
TEST_F(ConveyorTest, ThroughputMatchesConfig) {
    EXPECT_EQ(conveyor_sys->ticks_per_tile(), 15u);

    // Create a receiving storage building at (20, 10)
    Building* storage = create_test_storage({20, 10}, 2, 2, 1000);

    // Conveyor line of 10 tiles: from (10, 10) to (19, 10), pointing right
    for (int32_t x = 10; x <= 19; ++x) {
        conveyor_sys->register_conveyor({x, 10}, Direction::right, static_cast<uint32_t>(x));
    }
    EXPECT_EQ(conveyor_sys->conveyor_count(), 10u);

    std::vector<uint32_t> delivery_ticks;

    // Run for 450 ticks (15 seconds at 30 Hz)
    // Continuous injection at (10, 10) whenever empty
    for (uint32_t tick = 0; tick < 450; ++tick) {
        if (!conveyor_sys->get_conveyor({10, 10})->has_item) {
            conveyor_sys->inject_item({10, 10}, I("iron_ore"));
        }

        uint32_t count_before = storage->inventory.get_count(I("iron_ore"));
        conveyor_sys->tick();
        uint32_t count_after = storage->inventory.get_count(I("iron_ore"));

        if (count_after > count_before) {
            delivery_ticks.push_back(tick);
        }
    }

    // Line length = 10 tiles. At 15 ticks/tile, first item arrives at tick 149 (10 * 15 - 1)
    ASSERT_FALSE(delivery_ticks.empty());
    EXPECT_EQ(delivery_ticks[0], 149u);

    // Verify constant interval: exactly 15 ticks between every single delivery
    for (size_t i = 1; i < delivery_ticks.size(); ++i) {
        EXPECT_EQ(delivery_ticks[i] - delivery_ticks[i - 1], 15u)
            << "Delivery at index " << i << " did not arrive at 15 ticks interval";
    }

    // In a steady 300-tick window (e.g. from tick 149 to tick 449 = 10 seconds),
    // exactly 20 items must be delivered (20 items / 10 s = 2.0 items/sec)
    uint32_t items_in_steady_window = 0;
    for (uint32_t t : delivery_ticks) {
        if (t >= 149u && t < 449u) {
            items_in_steady_window++;
        }
    }
    EXPECT_EQ(items_in_steady_window, 20u);
}

// 2. Backpressure test: Jam at the end blocks the conveyor line without losing any items
TEST_F(ConveyorTest, BackpressureBlocksLineWithoutItemLoss) {
    // 5-tile conveyor line from (10, 10) to (14, 10), pointing right
    // Tile (15, 10) has no conveyor or building initially (dead end)
    for (int32_t x = 10; x <= 14; ++x) {
        conveyor_sys->register_conveyor({x, 10}, Direction::right, static_cast<uint32_t>(x));
    }

    // Inject 5 items (one onto each conveyor tile)
    for (int32_t x = 10; x <= 14; ++x) {
        EXPECT_TRUE(conveyor_sys->inject_item({x, 10}, I("iron_ore")));
    }
    EXPECT_EQ(conveyor_sys->total_items_on_conveyors(), 5u);

    // Run for 150 ticks with blocked end
    for (uint32_t tick = 0; tick < 150; ++tick) {
        conveyor_sys->tick();
        // Total items strictly preserved
        EXPECT_EQ(conveyor_sys->total_items_on_conveyors(), 5u);
    }

    // Verify all 5 conveyors are backed up at full progress (14)
    for (int32_t x = 10; x <= 14; ++x) {
        const ConveyorTile* c = conveyor_sys->get_conveyor({x, 10});
        ASSERT_NE(c, nullptr);
        EXPECT_TRUE(c->has_item);
        EXPECT_EQ(c->item, I("iron_ore"));
        EXPECT_EQ(c->progress_ticks, 14u) << "Tile " << x << " not at maximum progress during jam";
    }

    // Now resolve the jam by creating an active storage building at (15, 10)
    Building* storage = create_test_storage({15, 10}, 2, 2, 100);

    // Run for 100 ticks to allow all items to drain into storage
    for (uint32_t tick = 0; tick < 100; ++tick) {
        conveyor_sys->tick();
    }

    // All 5 items successfully delivered into building
    EXPECT_EQ(storage->inventory.get_count(I("iron_ore")), 5u);
    // Conveyor line is now completely empty
    EXPECT_EQ(conveyor_sys->total_items_on_conveyors(), 0u);
}

// 3. Merge arbitration test: Fair round-robin clockwise and tie-break per docs/04
TEST_F(ConveyorTest, MergeArbitrationClockwiseRoundRobin) {
    // Layout:
    // UP: (10, 9) pointing DOWN into (10, 10). conveyor_id = 101
    // LEFT: (9, 10) pointing RIGHT into (10, 10). conveyor_id = 102
    // CENTER: (10, 10) pointing RIGHT into (11, 10). conveyor_id = 200
    // OUT: (11, 10) pointing RIGHT into storage building at (12, 10)
    conveyor_sys->register_conveyor({10, 9}, Direction::down, 101);
    conveyor_sys->register_conveyor({9, 10}, Direction::right, 102);
    conveyor_sys->register_conveyor({10, 10}, Direction::right, 200);
    conveyor_sys->register_conveyor({11, 10}, Direction::right, 201);

    Building* storage = create_test_storage({12, 10}, 2, 2, 1000);

    std::vector<ItemId> received_items;

    // Run for 600 ticks, continuously feeding UP with ItemId{10} and LEFT with ItemId{11}
    for (uint32_t tick = 0; tick < 600; ++tick) {
        if (!conveyor_sys->get_conveyor({10, 9})->has_item) {
            conveyor_sys->inject_item({10, 9}, ItemId{10});
        }
        if (!conveyor_sys->get_conveyor({9, 10})->has_item) {
            conveyor_sys->inject_item({9, 10}, ItemId{11});
        }

        uint32_t up_before = storage->inventory.get_count(ItemId{10});
        uint32_t left_before = storage->inventory.get_count(ItemId{11});

        conveyor_sys->tick();

        uint32_t up_after = storage->inventory.get_count(ItemId{10});
        uint32_t left_after = storage->inventory.get_count(ItemId{11});

        if (up_after > up_before) {
            received_items.push_back(ItemId{10});
        }
        if (left_after > left_before) {
            received_items.push_back(ItemId{11});
        }
    }

    ASSERT_GE(received_items.size(), 20u);

    // Initial tie-break check: conveyor_id 101 (UP) < 102 (LEFT), so first must be ItemId{10}
    EXPECT_EQ(received_items[0], ItemId{10});

    // Round-robin arbitration check: subsequent items must strictly alternate UP, LEFT, UP, LEFT...
    for (size_t i = 0; i < received_items.size(); ++i) {
        if (i % 2 == 0) {
            EXPECT_EQ(received_items[i], ItemId{10}) << "Mismatch at index " << i;
        } else {
            EXPECT_EQ(received_items[i], ItemId{11}) << "Mismatch at index " << i;
        }
    }

    // Fair 50/50 distribution check
    uint32_t total_up = storage->inventory.get_count(ItemId{10});
    uint32_t total_left = storage->inventory.get_count(ItemId{11});
    EXPECT_EQ(total_up, total_left);
}

// 3b. 3-branch merge test: Clockwise round-robin across UP, RIGHT, DOWN
TEST_F(ConveyorTest, ThreeBranchMergeArbitrationClockwise) {
    // 3 inputs merging into (10, 10) which points LEFT:
    // UP: (10, 9) pointing DOWN. conveyor_id = 10
    // RIGHT: (11, 10) pointing LEFT. conveyor_id = 20
    // DOWN: (10, 11) pointing UP. conveyor_id = 30
    // CENTER: (10, 10) pointing LEFT into (9, 10)
    // OUT: (9, 10) pointing LEFT into storage at (7, 9)
    conveyor_sys->register_conveyor({10, 9}, Direction::down, 10);
    conveyor_sys->register_conveyor({11, 10}, Direction::left, 20);
    conveyor_sys->register_conveyor({10, 11}, Direction::up, 30);
    conveyor_sys->register_conveyor({10, 10}, Direction::left, 40);
    conveyor_sys->register_conveyor({9, 10}, Direction::left, 50);

    Building* storage = create_test_storage({7, 9}, 2, 2, 1000);
    storage->inventory.set_stack_limit(ItemId{10}, 1000);
    storage->inventory.set_stack_limit(ItemId{12}, 1000);
    storage->inventory.set_stack_limit(ItemId{13}, 1000);

    std::vector<ItemId> received;

    for (uint32_t tick = 0; tick < 600; ++tick) {
        if (!conveyor_sys->get_conveyor({10, 9})->has_item) {
            conveyor_sys->inject_item({10, 9}, ItemId{10});
        }
        if (!conveyor_sys->get_conveyor({11, 10})->has_item) {
            conveyor_sys->inject_item({11, 10}, ItemId{12});
        }
        if (!conveyor_sys->get_conveyor({10, 11})->has_item) {
            conveyor_sys->inject_item({10, 11}, ItemId{13});
        }

        uint32_t u0 = storage->inventory.get_count(ItemId{10});
        uint32_t r0 = storage->inventory.get_count(ItemId{12});
        uint32_t d0 = storage->inventory.get_count(ItemId{13});

        conveyor_sys->tick();

        if (storage->inventory.get_count(ItemId{10}) > u0) received.push_back(ItemId{10});
        if (storage->inventory.get_count(ItemId{12}) > r0) received.push_back(ItemId{12});
        if (storage->inventory.get_count(ItemId{13}) > d0) received.push_back(ItemId{13});
    }

    ASSERT_GE(received.size(), 18u);

    // Initial tie-break: lowest ID is UP (10 < 20 < 30) -> ItemId{10}
    // Subsequent: clockwise from UP (0):
    // step 1: right (1) -> ItemId{12}
    // step 2: down (2) -> ItemId{13}
    // step 3: up (0) -> ItemId{10} ...
    for (size_t i = 0; i < received.size(); ++i) {
        if (i % 3 == 0) {
            EXPECT_EQ(received[i], ItemId{10}) << "Mismatch at index " << i;
        } else if (i % 3 == 1) {
            EXPECT_EQ(received[i], ItemId{12}) << "Mismatch at index " << i;
        } else {
            EXPECT_EQ(received[i], ItemId{13}) << "Mismatch at index " << i;
        }
    }
}

// 4. Turn and loop carousel test: Closed cycle moves synchronously without deadlock
TEST_F(ConveyorTest, TurnAndLoopCarouselWithoutDeadlock) {
    // 2x2 closed carousel loop:
    // (10, 10) right -> (11, 10) down -> (11, 11) left -> (10, 11) up -> (10, 10)
    conveyor_sys->register_conveyor({10, 10}, Direction::right, 1);
    conveyor_sys->register_conveyor({11, 10}, Direction::down, 2);
    conveyor_sys->register_conveyor({11, 11}, Direction::left, 3);
    conveyor_sys->register_conveyor({10, 11}, Direction::up, 4);

    // Fill all 4 slots with distinct items
    EXPECT_TRUE(conveyor_sys->inject_item({10, 10}, ItemId{10}));
    EXPECT_TRUE(conveyor_sys->inject_item({11, 10}, ItemId{11}));
    EXPECT_TRUE(conveyor_sys->inject_item({11, 11}, ItemId{12}));
    EXPECT_TRUE(conveyor_sys->inject_item({10, 11}, ItemId{13}));

    // Run for 300 ticks (20 full revolutions of the 4-tile ring)
    for (uint32_t tick = 0; tick < 300; ++tick) {
        conveyor_sys->tick();
        EXPECT_EQ(conveyor_sys->total_items_on_conveyors(), 4u);
    }

    // At tick 300 (multiple of 60 ticks per revolution), items return to starting tiles
    EXPECT_EQ(conveyor_sys->get_conveyor({10, 10})->item, ItemId{10});
    EXPECT_EQ(conveyor_sys->get_conveyor({11, 10})->item, ItemId{11});
    EXPECT_EQ(conveyor_sys->get_conveyor({11, 11})->item, ItemId{12});
    EXPECT_EQ(conveyor_sys->get_conveyor({10, 11})->item, ItemId{13});
}

// 5. Item conservation law test: 10,000 ticks in a complex randomized network
// Verifies strictly that NO items appear and NO items disappear!
TEST_F(ConveyorTest, ConservationLaw10kRandomScenario) {
    // Build an elaborate layout with loops, turns, dead-ends, and storages:
    // 1. Loop 1 (top loop, 4x4)
    for (int32_t x = 10; x < 14; ++x) conveyor_sys->register_conveyor({x, 10}, Direction::right);
    for (int32_t y = 10; y < 14; ++y) conveyor_sys->register_conveyor({14, y}, Direction::down);
    for (int32_t x = 14; x > 10; --x) conveyor_sys->register_conveyor({x, 14}, Direction::left);
    for (int32_t y = 14; y > 10; --y) conveyor_sys->register_conveyor({10, y}, Direction::up);

    // 2. Branch from (14, 12) extending right into a T-junction at (18, 12)
    for (int32_t x = 15; x <= 18; ++x) conveyor_sys->register_conveyor({x, 12}, Direction::right);

    // 3. Vertical feeder branch from (18, 8) down into (18, 12) (Merge at (18, 12))
    for (int32_t y = 8; y < 12; ++y) conveyor_sys->register_conveyor({18, y}, Direction::down);

    // 4. Branch continuing right from (18, 12) to (22, 12)
    for (int32_t x = 19; x <= 22; ++x) conveyor_sys->register_conveyor({x, 12}, Direction::right);

    // 5. Dead-end branch at (22, 13)
    conveyor_sys->register_conveyor({22, 13}, Direction::down);
    conveyor_sys->register_conveyor({22, 14}, Direction::down); // dead end!

    // 6. Branch from (22, 12) to storage building at (24, 12)
    conveyor_sys->register_conveyor({23, 12}, Direction::right);
    create_test_storage({24, 11}, 2, 2, 100);

    // Collect all registered conveyor positions
    std::vector<Vec2i> conveyor_positions;
    for (const auto& c : conveyor_sys->conveyors()) {
        conveyor_positions.push_back(c.pos);
    }
    ASSERT_FALSE(conveyor_positions.empty());

    // Inject K items onto conveyors at deterministic pseudo-random locations
    Rng rng(0x12345678ULL);
    const uint32_t K = 25; // 25 items total in the system
    uint32_t placed = 0;
    while (placed < K) {
        uint32_t idx = rng.next_range(0, static_cast<uint32_t>(conveyor_positions.size() - 1));
        Vec2i p = conveyor_positions[idx];
        if (!conveyor_sys->get_conveyor(p)->has_item) {
            ItemId item_type = (placed % 2 == 0) ? I("iron_ore") : I("copper_ore");
            conveyor_sys->inject_item(p, item_type);
            placed++;
        }
    }

    auto count_building_items = [&]() -> uint32_t {
        uint32_t total = 0;
        building_sys->pool().for_each([&](Handle, const Building& b) {
            total += b.inventory.total_count();
        });
        return total;
    };

    // Initial conservation check
    uint32_t initial_total = conveyor_sys->total_items_on_conveyors() + count_building_items();
    ASSERT_EQ(initial_total, K);

    // Run for 10,000 ticks: verify conservation law at EVERY single tick!
    for (uint32_t tick = 1; tick <= 10000; ++tick) {
        conveyor_sys->tick();

        uint32_t current_total = conveyor_sys->total_items_on_conveyors() + count_building_items();
        ASSERT_EQ(current_total, K)
            << "Conservation violated at tick " << tick
            << "! Expected: " << K << ", Got: " << current_total
            << " (conveyors: " << conveyor_sys->total_items_on_conveyors()
            << ", buildings: " << count_building_items() << ")";
    }
}
