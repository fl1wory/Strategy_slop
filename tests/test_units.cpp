#include <gtest/gtest.h>
#include "sim/fixed.hpp"
#include "sim/flow_field.hpp"
#include "sim/unit.hpp"
#include "sim/simulation.hpp"
#include "sim/prng.hpp"

#include "test_helpers.hpp"

#include <memory>

using namespace slop;
using namespace slop::test;

// ============================================================================
// Fixed-point math
// ============================================================================

TEST(FixedTest, IntegerSqrtIsExactFloor) {
    EXPECT_EQ(isqrt_u64(0), 0u);
    EXPECT_EQ(isqrt_u64(1), 1u);
    EXPECT_EQ(isqrt_u64(3), 1u);
    EXPECT_EQ(isqrt_u64(4), 2u);
    EXPECT_EQ(isqrt_u64(99), 9u);
    EXPECT_EQ(isqrt_u64(100), 10u);
    EXPECT_EQ(isqrt_u64(0xFFFFFFFFFFFFFFFFull), 0xFFFFFFFFull);
    for (uint64_t r : {12345ull, 65536ull, 3037000499ull}) {
        EXPECT_EQ(isqrt_u64(r * r), r);
        EXPECT_EQ(isqrt_u64(r * r - 1), r - 1);
        EXPECT_EQ(isqrt_u64(r * r + 2 * r), r); // (r+1)^2 - 1
    }
}

TEST(FixedTest, ArithmeticAndRounding) {
    Fixed a = Fixed::from_int(3);
    Fixed b = Fixed::from_double(0.5);
    EXPECT_EQ((a * b).raw, Fixed::from_double(1.5).raw);
    EXPECT_EQ((a / b).raw, Fixed::from_int(6).raw);
    EXPECT_EQ((a + b).floor_int(), 3);
    EXPECT_EQ((-b).floor_int(), -1); // floor, not truncation
    EXPECT_EQ(Fixed::from_double(-1.5).floor_int(), -2);

    FixedVec2 v{Fixed::from_int(3), Fixed::from_int(4)};
    EXPECT_EQ(v.length().raw, Fixed::from_int(5).raw);
    FixedVec2 n = v.with_length(Fixed::from_int(10));
    EXPECT_EQ(n.x.raw, Fixed::from_int(6).raw);
    EXPECT_EQ(n.y.raw, Fixed::from_int(8).raw);
    EXPECT_EQ(FixedVec2{}.with_length(Fixed::from_int(1)), FixedVec2{});
}

// ============================================================================
// Flow field
// ============================================================================

class FlowFieldTest : public ::testing::Test {
protected:
    static constexpr uint32_t W = 16;
    static constexpr uint32_t H = 16;

    void SetUp() override {
        passable.assign(W * H, 1);
        field.init(W, H);
    }

    void block(int32_t x, int32_t y) { passable[static_cast<size_t>(y) * W + static_cast<size_t>(x)] = 0; }

    /// Follows the direction field from `start`; returns the visited tiles (stops at a goal / dead end).
    std::vector<Vec2i> trace(Vec2i start, size_t max_steps = 256) const {
        std::vector<Vec2i> path{start};
        Vec2i p = start;
        for (size_t i = 0; i < max_steps; ++i) {
            uint8_t d = field.direction(p);
            if (d == FlowField::kNoDir) break;
            p = p + FlowField::kOffsets[d];
            path.push_back(p);
        }
        return path;
    }

    std::vector<uint8_t> passable;
    FlowField field;
};

TEST_F(FlowFieldTest, OpenGridDistancesAndDirections) {
    field.compute(passable, {Vec2i{5, 5}});

    EXPECT_EQ(field.distance({5, 5}), 0u);
    EXPECT_EQ(field.direction({5, 5}), FlowField::kNoDir);
    EXPECT_EQ(field.distance({6, 5}), 10u);
    EXPECT_EQ(field.distance({6, 6}), 14u);
    EXPECT_EQ(field.distance({0, 0}), 5u * 14u);      // pure diagonal
    EXPECT_EQ(field.distance({5, 15}), 10u * 10u);    // pure straight
    EXPECT_EQ(field.distance({8, 15}), 3u * 14u + 7u * 10u);

    // From (0,0) the best step is SE (index 3)
    EXPECT_EQ(field.direction({0, 0}), 3u);
    auto path = trace({0, 0});
    EXPECT_EQ(path.back(), (Vec2i{5, 5}));
    EXPECT_EQ(path.size(), 6u);
}

TEST_F(FlowFieldTest, RoutesAroundWallsWithoutCuttingCorners) {
    // Vertical wall at x = 8 for y = 0..12; the only gap is y >= 13.
    for (int32_t y = 0; y <= 12; ++y) block(8, y);
    field.compute(passable, {Vec2i{12, 2}});

    auto path = trace({3, 2});
    ASSERT_EQ(path.back(), (Vec2i{12, 2}));
    for (size_t i = 0; i < path.size(); ++i) {
        const Vec2i p = path[i];
        EXPECT_TRUE(passable[static_cast<size_t>(p.y) * W + static_cast<size_t>(p.x)]) << "path enters wall";
        if (i > 0) {
            // No diagonal step may squeeze past a blocked orthogonal corner tile.
            const Vec2i prev = path[i - 1];
            const Vec2i off = p - prev;
            if (off.x != 0 && off.y != 0) {
                EXPECT_TRUE(passable[static_cast<size_t>(prev.y) * W + static_cast<size_t>(prev.x + off.x)]);
                EXPECT_TRUE(passable[static_cast<size_t>(prev.y + off.y) * W + static_cast<size_t>(prev.x)]);
            }
        }
    }
    // The detour must pass below the wall.
    bool went_below = false;
    for (Vec2i p : path) went_below |= (p.x == 8 && p.y >= 13);
    EXPECT_TRUE(went_below);
}

TEST_F(FlowFieldTest, UnreachableRegionsHaveNoDirection) {
    // Enclose (2,2) completely.
    for (int32_t y = 1; y <= 3; ++y)
        for (int32_t x = 1; x <= 3; ++x)
            if (!(x == 2 && y == 2)) block(x, y);
    field.compute(passable, {Vec2i{10, 10}});

    EXPECT_EQ(field.distance({2, 2}), FlowField::kUnreachable);
    EXPECT_EQ(field.direction({2, 2}), FlowField::kNoDir);
    EXPECT_NE(field.distance({0, 0}), FlowField::kUnreachable);
}

TEST_F(FlowFieldTest, ImpassableGoalIsApproachedFromNeighbours) {
    // 2x2 impassable goal (like an enemy core footprint)
    std::vector<Vec2i> goals;
    for (int32_t y = 7; y <= 8; ++y)
        for (int32_t x = 7; x <= 8; ++x) {
            block(x, y);
            goals.push_back({x, y});
        }
    field.compute(passable, goals);
    EXPECT_EQ(field.distance({6, 7}), 10u);
    EXPECT_EQ(field.distance({0, 7}), 70u);
    auto path = trace({0, 7});
    EXPECT_EQ(path.back(), (Vec2i{7, 7}));
}

// ============================================================================
// UnitSystem on a controlled, empty map (no cores)
// ============================================================================

class UnitMovementTest : public ::testing::Test {
protected:
    void SetUp() override {
        config = DataLoader::load_from_directory(TEST_DATA_DIR);
        map.init(32, 32);
        buildings = std::make_unique<BuildingSystem>(map, config);
        units = std::make_unique<UnitSystem>(map, *buildings, config);
    }

    /// Asserts that no unit's hitbox penetrates a blocked tile by more than rounding noise.
    void expect_no_obstacle_penetration() const {
        const int64_t t = units->tile_size().raw;
        units->pool().for_each([&](Handle, const Unit& u) {
            const int64_t r = u.radius.raw;
            for (int32_t ty = 0; ty < static_cast<int32_t>(map.height()); ++ty) {
                for (int32_t tx = 0; tx < static_cast<int32_t>(map.width()); ++tx) {
                    if (units->tile_passable({tx, ty})) continue;
                    const int64_t cx = std::clamp<int64_t>(u.pos.x.raw, tx * t, tx * t + t);
                    const int64_t cy = std::clamp<int64_t>(u.pos.y.raw, ty * t, ty * t + t);
                    const int64_t dx = u.pos.x.raw - cx;
                    const int64_t dy = u.pos.y.raw - cy;
                    const int64_t d = static_cast<int64_t>(isqrt_u64(static_cast<uint64_t>(dx * dx + dy * dy)));
                    ASSERT_GE(d, r - 8) << "unit penetrates tile (" << tx << "," << ty << ")";
                }
            }
        });
    }

    GameConfig config;
    Map map;
    std::unique_ptr<BuildingSystem> buildings;
    std::unique_ptr<UnitSystem> units;
};

TEST_F(UnitMovementTest, UnitConfigConvertedToFixedPoint) {
    const UnitTypeParams& scout = units->params(U("scout_unit"));
    // 3.5 tiles/s * 16 px / 30 ticks = 1.8667 px/tick
    EXPECT_NEAR(scout.speed_per_tick.to_double(), 3.5 * 16.0 / 30.0, 1e-4);
    EXPECT_NEAR(scout.radius.to_double(), 0.35 * 16.0, 1e-4);
    EXPECT_NEAR(scout.attack_range.to_double(), 4.0 * 16.0, 1e-4);
}

TEST_F(UnitMovementTest, MovesToRallyPointAtConfiguredSpeed) {
    Handle h = units->spawn_unit(1, U("scout_unit"), units->tile_center({2, 5}));
    ASSERT_TRUE(h.is_valid());
    ASSERT_TRUE(units->set_rally_point(1, {20, 5}));

    units->update();
    const Unit* u = units->get_unit(h);
    ASSERT_NE(u, nullptr);
    // Straight line along +X at full speed
    EXPECT_EQ(u->vel.y.raw, 0);
    EXPECT_EQ(u->vel.x.raw, units->params(U("scout_unit")).speed_per_tick.raw);

    for (int i = 0; i < 300; ++i) units->update();
    Vec2i tile = units->tile_of(u->pos);
    EXPECT_LE(std::abs(tile.x - 20), 1);
    EXPECT_LE(std::abs(tile.y - 5), 1);
    EXPECT_EQ(u->vel, FixedVec2{}); // arrived and stopped
}

TEST_F(UnitMovementTest, SlidesAroundWallsAndNeverEntersThem) {
    // Rock wall at x = 10, y = 0..20 (gap below)
    for (int32_t y = 0; y <= 20; ++y) map.at(10, y).type = TileType::rock_obstacle;

    Handle a = units->spawn_unit(1, U("tank_unit"), units->tile_center({5, 5}));
    Handle b = units->spawn_unit(1, U("scout_unit"), units->tile_center({6, 3}));
    ASSERT_TRUE(units->set_rally_point(1, {15, 5}));

    bool reached = false;
    for (int i = 0; i < 1500 && !reached; ++i) {
        units->update();
        expect_no_obstacle_penetration();
        if (HasFatalFailure()) return;
        Vec2i ta = units->tile_of(units->get_unit(a)->pos);
        Vec2i tb = units->tile_of(units->get_unit(b)->pos);
        reached = std::abs(ta.x - 15) <= 2 && std::abs(ta.y - 5) <= 2 &&
                  std::abs(tb.x - 15) <= 2 && std::abs(tb.y - 5) <= 2;
    }
    EXPECT_TRUE(reached) << "units failed to path around the wall";
}

TEST_F(UnitMovementTest, SoftSeparationPushesOverlappingUnitsApart) {
    const FixedVec2 c = units->tile_center({10, 10});
    Handle a = units->spawn_unit(1, U("scout_unit"), c);
    Handle b = units->spawn_unit(2, U("scout_unit"), c); // exactly coincident
    // No goals for either player -> units only separate, they do not walk.
    for (int i = 0; i < 20; ++i) units->update();

    const Unit* ua = units->get_unit(a);
    const Unit* ub = units->get_unit(b);
    const int64_t min_dist = ua->radius.raw + ub->radius.raw;
    EXPECT_GE((ua->pos - ub->pos).length().raw, min_dist - 8);
    EXPECT_LT(ua->pos.x, ub->pos.x); // deterministic split: lower id goes left
    EXPECT_EQ(ua->pos.y, ub->pos.y);
}

TEST_F(UnitMovementTest, HardCapAndInvalidSpawnsAreRejected) {
    for (uint32_t i = 0; i < UnitSystem::kMaxUnitsHardCap; ++i) {
        ASSERT_TRUE(units->spawn_unit(1, U("scout_unit"), units->tile_center({1, 1})).is_valid());
    }
    EXPECT_FALSE(units->spawn_unit(1, U("scout_unit"), units->tile_center({1, 1})).is_valid());
    EXPECT_TRUE(units->spawn_unit(2, U("scout_unit"), units->tile_center({1, 1})).is_valid());
    EXPECT_FALSE(units->spawn_unit(3, U("scout_unit"), units->tile_center({1, 1})).is_valid());
    EXPECT_FALSE(units->spawn_unit(2, UnitTypeId::invalid(), units->tile_center({1, 1})).is_valid());
}

TEST_F(UnitMovementTest, DeadUnitsAreRemoved) {
    Handle a = units->spawn_unit(1, U("scout_unit"), units->tile_center({3, 3}));
    Handle b = units->spawn_unit(1, U("scout_unit"), units->tile_center({8, 8}));
    units->get_unit(a)->current_health = 0;
    EXPECT_EQ(units->remove_dead(), 1u);
    EXPECT_EQ(units->get_unit(a), nullptr);
    EXPECT_NE(units->get_unit(b), nullptr);
    EXPECT_EQ(units->unit_count(1), 1u);
}

// ============================================================================
// Full simulation: unit factory, commands, army limit, determinism
// ============================================================================

class UnitSimulationTest : public ::testing::Test {
protected:
    void SetUp() override {
        config = DataLoader::load_from_directory(TEST_DATA_DIR);
    }

    static PlayerCommand build_cmd(std::string_view type, Vec2i pos) {
        return PlayerCommand{.type = CommandType::build, .building_type = B(type), .pos = pos};
    }
    static PlayerCommand produce_cmd(std::string_view unit, Vec2i factory_pos) {
        return PlayerCommand{.type = CommandType::produce_unit, .pos = factory_pos, .unit_type = U(unit)};
    }
    static PlayerCommand rally_cmd(Vec2i pos) {
        return PlayerCommand{.type = CommandType::set_rally_point, .pos = pos};
    }

    /// Gives player 1 enough materials and builds an active unit_factory at (16, 20),
    /// directly below the core.
    static void setup_factory(Simulation& sim) {
        Building* core = sim.buildings_mut().get_core(1);
        core->inventory.add(I("circuit"), 50);
        core->inventory.add(I("iron_plate"), 500);
        core->inventory.add(I("copper_wire"), 200);
        StepStats st = sim.step({build_cmd("unit_factory", kFactoryPos)});
        ASSERT_EQ(st.rejected_commands_p1, 0u);
        for (int i = 0; i < 150; ++i) sim.step({});
        ASSERT_EQ(sim.buildings().get_building_at(kFactoryPos)->state, BuildingState::active);
    }

    static constexpr Vec2i kFactoryPos{16, 20};
    GameConfig config;
};

TEST_F(UnitSimulationTest, ProduceUnitPaysCostAndSpawnsAfterBuildTime) {
    Simulation sim(config, 1337ULL);
    setup_factory(sim);
    if (HasFatalFailure()) return;

    const Building* core = sim.buildings().get_core(1);
    const uint32_t plates = core->inventory.get_count(I("iron_plate"));
    const uint32_t wire = core->inventory.get_count(I("copper_wire"));

    // Order through any tile of the 3x3 factory
    StepStats st = sim.step({produce_cmd("scout_unit", {18, 22})});
    EXPECT_EQ(st.rejected_commands_p1, 0u);
    EXPECT_EQ(core->inventory.get_count(I("iron_plate")), plates - 5);
    EXPECT_EQ(core->inventory.get_count(I("copper_wire")), wire - 4);

    // Second order while the queue is busy is rejected and costs nothing
    st = sim.step({produce_cmd("scout_unit", kFactoryPos)});
    EXPECT_EQ(st.rejected_commands_p1, 1u);
    EXPECT_EQ(core->inventory.get_count(I("iron_plate")), plates - 5);

    // build_time_ticks = 90: ordered on tick N -> on the map at the end of tick N + 89
    for (int i = 0; i < 87; ++i) sim.step({});
    EXPECT_EQ(sim.units().unit_count(1), 0u);
    sim.step({});
    ASSERT_EQ(sim.units().unit_count(1), 1u);

    const Building* uf = sim.buildings().get_building_at(kFactoryPos);
    EXPECT_FALSE(uf->queued_unit.is_valid());

    // Spawned on a passable tile adjacent to the factory footprint
    sim.units().pool().for_each([&](Handle, const Unit& u) {
        EXPECT_EQ(u.owner_player_id, 1u);
        EXPECT_EQ(u.type, U("scout_unit"));
        EXPECT_EQ(u.current_health, 120u);
        Vec2i t = sim.units().tile_of(u.pos);
        EXPECT_TRUE(t.x >= 15 && t.x <= 19 && t.y >= 19 && t.y <= 23);
    });
}

TEST_F(UnitSimulationTest, ProduceUnitRejections) {
    Simulation sim(config, 1337ULL);
    setup_factory(sim);
    if (HasFatalFailure()) return;

    // Not a unit factory (the core)
    EXPECT_EQ(sim.step({produce_cmd("scout_unit", {16, 16})}).rejected_commands_p1, 1u);
    // Empty tile
    EXPECT_EQ(sim.step({produce_cmd("scout_unit", {60, 60})}).rejected_commands_p1, 1u);
    // Enemy cannot use player 1's factory
    EXPECT_EQ(sim.step({}, {produce_cmd("scout_unit", kFactoryPos)}).rejected_commands_p2, 1u);
    // Invalid unit type
    PlayerCommand bad{.type = CommandType::produce_unit, .pos = kFactoryPos, .unit_type = UnitTypeId::invalid()};
    EXPECT_EQ(sim.step({bad}).rejected_commands_p1, 1u);
    // Insufficient resources: drain circuits, tank needs 2
    sim.buildings_mut().get_core(1)->inventory.remove(I("circuit"), 1000);
    EXPECT_EQ(sim.step({produce_cmd("tank_unit", kFactoryPos)}).rejected_commands_p1, 1u);
    // Rally point out of bounds
    EXPECT_EQ(sim.step({rally_cmd({-1, 5})}).rejected_commands_p1, 1u);
    EXPECT_EQ(sim.step({rally_cmd({200, 5})}).rejected_commands_p1, 1u);
}

TEST_F(UnitSimulationTest, ArmyLimitBlocksFactoryUntilCommandCenterBuilt) {
    Simulation sim(config, 1337ULL);
    setup_factory(sim);
    if (HasFatalFailure()) return;

    EXPECT_EQ(sim.units().unit_cap(1), 10u);

    // Fill the army to the base cap with units parked far away
    for (int i = 0; i < 10; ++i) {
        ASSERT_TRUE(sim.units_mut().spawn_unit(1, U("scout_unit"), sim.units().tile_center({40 + i, 40})).is_valid());
    }
    sim.step({produce_cmd("scout_unit", kFactoryPos)});
    for (int i = 0; i < 120; ++i) sim.step({});

    const Building* uf = sim.buildings().get_building_at(kFactoryPos);
    EXPECT_TRUE(uf->queued_unit.is_valid()) << "factory must hold the finished unit while at cap";
    EXPECT_EQ(uf->unit_progress_ticks, 90u);
    EXPECT_EQ(sim.units().unit_count(1), 10u);

    // A command center adds +10 once active
    ASSERT_EQ(sim.step({build_cmd("command_center", {22, 16})}).rejected_commands_p1, 0u);
    // build_time 90: placed on tick M, active on tick M + 89
    for (int i = 0; i < 88; ++i) sim.step({});
    EXPECT_EQ(sim.units().unit_count(1), 10u);
    sim.step({});
    EXPECT_EQ(sim.units().unit_cap(1), 20u);
    EXPECT_EQ(sim.units().unit_count(1), 11u);
}

TEST_F(UnitSimulationTest, CannotBuildOnTopOfUnitsButConveyorsAreFine) {
    Simulation sim(config, 1337ULL);
    ASSERT_TRUE(sim.units_mut().spawn_unit(1, U("scout_unit"), sim.units().tile_center({24, 24})).is_valid());
    // Keep the unit in place
    sim.units_mut().set_rally_point(1, {24, 24});

    EXPECT_EQ(sim.step({build_cmd("wall", {24, 24})}).rejected_commands_p1, 1u);
    EXPECT_EQ(sim.step({build_cmd("turret", {23, 23})}).rejected_commands_p1, 1u);
    PlayerCommand conv{.type = CommandType::build_conveyor, .pos = {24, 24}, .direction = Direction::right};
    EXPECT_EQ(sim.step({conv}).rejected_commands_p1, 0u);
}

TEST_F(UnitSimulationTest, UnitsMarchTowardEnemyCoreByDefault) {
    Simulation sim(config, 1337ULL);
    Handle h = sim.units_mut().spawn_unit(1, U("scout_unit"), sim.units().tile_center({24, 24}));
    ASSERT_TRUE(h.is_valid());
    sim.step({});

    const FlowField& field = sim.units().flow_field(1);
    const uint32_t start_dist = field.distance(sim.units().tile_of(sim.units().get_unit(h)->pos));
    ASSERT_NE(start_dist, FlowField::kUnreachable) << "map must connect the two bases";
    for (int i = 0; i < 300; ++i) sim.step({});
    const uint32_t later_dist = field.distance(sim.units().tile_of(sim.units().get_unit(h)->pos));
    EXPECT_LT(later_dist, start_dist);
    // 300 ticks at 1.87 px/tick = ~35 tiles of travel; allow for detours
    EXPECT_LT(later_dist, start_dist - 200u);
}

TEST_F(UnitSimulationTest, DeterministicReplayWithUnits) {
    auto run = [&](Vec2i rally) {
        Simulation sim(config, 4242ULL);
        setup_factory(sim);
        std::vector<uint64_t> hashes;
        for (int t = 0; t < 900; ++t) {
            std::vector<PlayerCommand> cmds;
            if (t % 100 == 0) cmds.push_back(produce_cmd(t % 200 == 0 ? "scout_unit" : "tank_unit", kFactoryPos));
            if (t == 50) cmds.push_back(rally_cmd(rally));
            sim.step(cmds);
            if (t % 50 == 0) hashes.push_back(sim.compute_state_hash());
        }
        EXPECT_GT(sim.units().unit_count(1), 3u);
        return hashes;
    };

    auto a = run({40, 40});
    auto b = run({40, 40});
    auto c = run({30, 50});
    EXPECT_EQ(a, b);
    EXPECT_NE(a.back(), c.back());
}

// ============================================================================
// Mirror symmetry (Q-021): player 2's tie-breaks run in its own rotated frame
// ============================================================================

TEST(UnitSymmetryTest, MirroredClustersStayExactlyMirrored) {
    const GameConfig& cfg = shared_config();
    const int32_t W_RAW = 128 * 16 * Fixed::kOneRaw;
    for (int trial = 0; trial < 150; ++trial) {
        Map map;
        map.init(128, 128);
        Rng rng(static_cast<uint64_t>(trial));
        // Symmetric rocks around the cluster
        for (int k = 0; k < 40; ++k) {
            const int x = static_cast<int>(rng.next_range(20, 50)), y = static_cast<int>(rng.next_range(20, 50));
            map.at(x, y).type = TileType::rock_obstacle;
            map.at(127 - x, 127 - y).type = TileType::rock_obstacle;
        }
        BuildingSystem bs(map, cfg);
        UnitSystem us(map, bs, cfg);
        const int n = 2 + static_cast<int>(rng.next_range(0, 10));
        for (int k = 0; k < n; ++k) {
            const int32_t x = 30 * 16 * Fixed::kOneRaw + static_cast<int32_t>(rng.next_range(0, 64 * Fixed::kOneRaw));
            const int32_t y = 30 * 16 * Fixed::kOneRaw + static_cast<int32_t>(rng.next_range(0, 64 * Fixed::kOneRaw));
            const UnitTypeId t = UnitTypeId::from_index(rng.next_range(0, 1));
            us.spawn_unit(1, t, {Fixed::from_raw(x), Fixed::from_raw(y)});
            us.spawn_unit(2, t, {Fixed::from_raw(W_RAW - x), Fixed::from_raw(W_RAW - y)});
        }
        us.set_rally_point(1, {32, 32});
        us.set_rally_point(2, {95, 95});

        for (int tick = 0; tick < 60; ++tick) {
            us.update();
            std::vector<const Unit*> u1, u2;
            us.pool().for_each([&](Handle, const Unit& u) { (u.owner_player_id == 1 ? u1 : u2).push_back(&u); });
            ASSERT_EQ(u1.size(), u2.size());
            for (size_t k = 0; k < u1.size(); ++k) {
                ASSERT_EQ(u1[k]->pos.x.raw, W_RAW - u2[k]->pos.x.raw) << "trial " << trial << " tick " << tick << " unit " << k;
                ASSERT_EQ(u1[k]->pos.y.raw, W_RAW - u2[k]->pos.y.raw) << "trial " << trial << " tick " << tick << " unit " << k;
            }
        }
    }
}

TEST(UnitSymmetryTest, RotatedFlowFieldIsTheMirrorOfTheUnrotatedOne) {
    // Same symmetric obstacle layout; player 1's goal and player 2's mirrored goal.
    std::vector<uint8_t> passable(128 * 128, 1);
    Rng rng(5);
    for (int k = 0; k < 600; ++k) {
        const int x = static_cast<int>(rng.next_range(0, 127)), y = static_cast<int>(rng.next_range(0, 127));
        passable[static_cast<size_t>(y) * 128 + x] = 0;
        passable[static_cast<size_t>(127 - y) * 128 + (127 - x)] = 0;
    }
    FlowField f1, f2;
    f1.init(128, 128);
    f2.init(128, 128);
    f1.compute(passable, {Vec2i{100, 90}}, false);
    f2.compute(passable, {Vec2i{27, 37}}, true);
    for (int32_t y = 0; y < 128; ++y) {
        for (int32_t x = 0; x < 128; ++x) {
            const Vec2i m{127 - x, 127 - y};
            ASSERT_EQ(f1.distance({x, y}), f2.distance(m)) << x << "," << y;
            const uint8_t d1 = f1.direction({x, y}), d2 = f2.direction(m);
            ASSERT_EQ(d1 == FlowField::kNoDir ? d1 : static_cast<uint8_t>((d1 + 4) % 8), d2) << x << "," << y;
        }
    }
}
