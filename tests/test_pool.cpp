#include <gtest/gtest.h>
#include "sim/pool.hpp"
#include <string>
#include <vector>

using namespace slop;

struct TestEntity {
    std::string name;
    int value{0};
};

TEST(PoolTest, BasicAddGetRemove) {
    Pool<TestEntity> pool;
    EXPECT_TRUE(pool.empty());
    EXPECT_EQ(pool.size(), 0u);

    Handle h1 = pool.add(TestEntity{"alpha", 10});
    EXPECT_TRUE(h1.is_valid());
    EXPECT_EQ(pool.size(), 1u);
    EXPECT_FALSE(pool.empty());

    TestEntity* e1 = pool.get(h1);
    ASSERT_NE(e1, nullptr);
    EXPECT_EQ(e1->name, "alpha");
    EXPECT_EQ(e1->value, 10);

    // Removal
    EXPECT_TRUE(pool.remove(h1));
    EXPECT_EQ(pool.size(), 0u);
    EXPECT_EQ(pool.get(h1), nullptr);
    EXPECT_FALSE(pool.is_valid(h1));

    // Double remove fails
    EXPECT_FALSE(pool.remove(h1));
}

TEST(PoolTest, SlotReuseInvalidatesOldHandle) {
    Pool<TestEntity> pool;

    // Step 1: Add first entity at slot 0
    Handle h_first = pool.add(TestEntity{"initial_obj", 100});
    EXPECT_EQ(h_first.index, 0u);
    EXPECT_EQ(h_first.generation, 1u);
    EXPECT_TRUE(pool.is_valid(h_first));

    // Step 2: Remove first entity
    EXPECT_TRUE(pool.remove(h_first));
    EXPECT_FALSE(pool.is_valid(h_first));
    EXPECT_EQ(pool.get(h_first), nullptr);

    // Step 3: Add second entity (reuses slot 0 with generation 2)
    Handle h_second = pool.add(TestEntity{"reused_obj", 200});
    EXPECT_EQ(h_second.index, 0u);
    EXPECT_EQ(h_second.generation, 2u);

    // CRITICAL: Old handle h_first must NOT be valid even though slot 0 is now occupied!
    EXPECT_FALSE(pool.is_valid(h_first));
    EXPECT_EQ(pool.get(h_first), nullptr);

    // New handle h_second must be valid and access the new data
    EXPECT_TRUE(pool.is_valid(h_second));
    TestEntity* e_second = pool.get(h_second);
    ASSERT_NE(e_second, nullptr);
    EXPECT_EQ(e_second->name, "reused_obj");
    EXPECT_EQ(e_second->value, 200);

    // Step 4: Another cycle of reuse
    EXPECT_TRUE(pool.remove(h_second));
    Handle h_third = pool.add(TestEntity{"third_obj", 300});
    EXPECT_EQ(h_third.index, 0u);
    EXPECT_EQ(h_third.generation, 3u);

    EXPECT_FALSE(pool.is_valid(h_first));
    EXPECT_FALSE(pool.is_valid(h_second));
    EXPECT_TRUE(pool.is_valid(h_third));
    EXPECT_EQ(pool.get(h_third)->value, 300);
}

TEST(PoolTest, DeterministicAscendingIndexTraversal) {
    Pool<int> pool;

    // Add 10 items
    std::vector<Handle> handles;
    for (int i = 0; i < 10; ++i) {
        handles.push_back(pool.add(i * 10));
    }

    // Remove arbitrary items (e.g., indices 1, 4, 7, 8)
    pool.remove(handles[1]);
    pool.remove(handles[4]);
    pool.remove(handles[7]);
    pool.remove(handles[8]);

    // Add 2 new items (slots are recycled)
    pool.add(991);
    pool.add(992);

    // Collect handles during traversal
    std::vector<Handle> visited_handles;
    pool.for_each([&visited_handles](Handle h, int& val) {
        (void)val;
        visited_handles.push_back(h);
    });

    // Verification: indices must be strictly ascending (i_0 < i_1 < i_2 < ...)
    ASSERT_FALSE(visited_handles.empty());
    for (size_t i = 1; i < visited_handles.size(); ++i) {
        EXPECT_LT(visited_handles[i - 1].index, visited_handles[i].index)
            << "Traversal was not strictly ordered by ascending index at step " << i;
    }

    // Perform another round of deletions and insertions
    pool.remove(visited_handles[0]);
    pool.remove(visited_handles[visited_handles.size() - 1]);
    pool.add(777);

    std::vector<Handle> visited_again;
    pool.for_each([&visited_again](Handle h, const int& val) {
        (void)val;
        visited_again.push_back(h);
    });

    for (size_t i = 1; i < visited_again.size(); ++i) {
        EXPECT_LT(visited_again[i - 1].index, visited_again[i].index)
            << "Second traversal was not strictly ordered by ascending index at step " << i;
    }
}
