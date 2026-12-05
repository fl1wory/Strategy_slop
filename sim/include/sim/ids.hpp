#pragma once

#include <cstdint>
#include <cstddef>
#include <compare>

namespace slop {

/// Strongly-typed dense index into a config table (items, buildings, recipes, units).
/// String identifiers from data/*.json are resolved to these once at load time;
/// the simulation tick never touches strings.
template <typename Tag>
struct TypedId {
    static constexpr uint16_t kInvalid = 0xFFFFu;

    uint16_t value{kInvalid};

    [[nodiscard]] constexpr bool is_valid() const noexcept { return value != kInvalid; }
    [[nodiscard]] constexpr size_t index() const noexcept { return value; }

    [[nodiscard]] static constexpr TypedId invalid() noexcept { return TypedId{}; }
    [[nodiscard]] static constexpr TypedId from_index(size_t i) noexcept {
        return TypedId{static_cast<uint16_t>(i)};
    }

    constexpr auto operator<=>(const TypedId&) const noexcept = default;
};

using ItemId         = TypedId<struct ItemIdTag>;
using BuildingTypeId = TypedId<struct BuildingTypeIdTag>;
using RecipeId       = TypedId<struct RecipeIdTag>;
using UnitTypeId     = TypedId<struct UnitTypeIdTag>;
using DamageTypeId   = TypedId<struct DamageTypeIdTag>;
using ArmorTypeId    = TypedId<struct ArmorTypeIdTag>;

/// Upper bound on distinct item types. Inventories are fixed-size arrays of this length.
inline constexpr size_t kMaxItemTypes = 16;

/// Behavioural category of a building. Dispatch in the tick uses this, never the id string.
enum class BuildingKind : uint8_t {
    generic = 0,
    core,
    drill,
    conveyor,
    resource_factory,
    unit_factory,
    command_center,
    turret,
    wall,
    shield
};

} // namespace slop
