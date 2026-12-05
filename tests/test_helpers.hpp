#pragma once

#include "sim/config.hpp"
#include "sim/data_loader.hpp"

#include <gtest/gtest.h>
#include <ostream>
#include <string_view>

#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "data"
#endif

namespace slop {

/// Readable gtest output for typed ids.
template <typename Tag>
std::ostream& operator<<(std::ostream& os, TypedId<Tag> id) {
    if (!id.is_valid()) return os << "Id(invalid)";
    return os << "Id(" << id.value << ")";
}

namespace test {

/// Config loaded once from data/. Typed ids are deterministic for a given data directory,
/// so ids obtained here match any other GameConfig loaded from TEST_DATA_DIR.
inline const GameConfig& shared_config() {
    static const GameConfig cfg = DataLoader::load_from_directory(TEST_DATA_DIR);
    return cfg;
}

inline ItemId I(std::string_view s) {
    ItemId id = shared_config().item_id(s);
    EXPECT_TRUE(id.is_valid()) << "unknown item " << s;
    return id;
}

/// Building type id; unknown names intentionally yield an invalid id (used by negative tests).
inline BuildingTypeId B(std::string_view s) { return shared_config().building_type_id(s); }

inline RecipeId R(std::string_view s) {
    RecipeId id = shared_config().recipe_id(s);
    EXPECT_TRUE(id.is_valid()) << "unknown recipe " << s;
    return id;
}

inline UnitTypeId U(std::string_view s) {
    UnitTypeId id = shared_config().unit_type_id(s);
    EXPECT_TRUE(id.is_valid()) << "unknown unit " << s;
    return id;
}

} // namespace test
} // namespace slop
