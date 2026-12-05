#include <gtest/gtest.h>
#include "sim/combat.hpp"
#include "sim/simulation.hpp"

#include "test_helpers.hpp"

#include <memory>

using namespace slop;
using namespace slop::test;

// ============================================================================
// Config: damage matrix and target priorities
// ============================================================================

TEST(CombatConfigTest, DamageMatrixFollowsDocs) {
    const GameConfig& cfg = shared_config();
    const DamageTypeId kinetic = cfg.damage_type_id("kinetic_damage");
    const DamageTypeId explosive = cfg.damage_type_id("explosive_damage");
    const DamageTypeId energy = cfg.damage_type_id("energy_damage");
    const ArmorTypeId light = cfg.armor_type_id("light_armor");
    const ArmorTypeId heavy = cfg.armor_type_id("heavy_armor");
    const ArmorTypeId structure = cfg.armor_type_id("structure_armor");

    EXPECT_EQ(cfg.damage_multiplier_permille(explosive, structure), 2000u);
    EXPECT_EQ(cfg.compute_damage(8, kinetic, heavy), 4u);        // scout vs tank
    EXPECT_EQ(cfg.compute_damage(8, kinetic, structure), 2u);    // floor(2.4 + 0.5)
    EXPECT_EQ(cfg.compute_damage(60, explosive, structure), 120u);
    EXPECT_EQ(cfg.compute_damage(60, explosive, light), 42u);
    EXPECT_EQ(cfg.compute_damage(25, energy, light), 30u);       // turret vs scout
    EXPECT_EQ(cfg.compute_damage(1, kinetic, structure), 1u);    // minimum 1
    EXPECT_EQ(cfg.compute_damage(0, kinetic, structure), 0u);
    EXPECT_EQ(cfg.compute_damage(10, DamageTypeId::invalid(), light), 10u);

    // Armor resolved on definitions
    EXPECT_EQ(cfg.find_unit("scout_unit")->armor, light);
    EXPECT_EQ(cfg.find_unit("tank_unit")->armor, heavy);
    EXPECT_EQ(cfg.find_building("wall")->armor, structure);
    EXPECT_EQ(cfg.find_building("turret")->weapon.damage, energy);
}

TEST(CombatConfigTest, TargetPrioritiesResolved) {
    const GameConfig& cfg = shared_config();
    const auto& tank = cfg.find_unit("tank_unit")->weapon.priorities;
    EXPECT_EQ(tank.rank(B("turret")), 0u);
    EXPECT_EQ(tank.rank(B("shield")), 0u);
    EXPECT_EQ(tank.rank(B("wall")), 1u);
    EXPECT_EQ(tank.rank(B("core")), 2u);
    EXPECT_EQ(tank.rank(U("scout_unit")), 3u);
    EXPECT_EQ(tank.rank(B("drill")), TargetPriorities::kUnlisted);

    const auto& scout = cfg.find_unit("scout_unit")->weapon.priorities;
    EXPECT_EQ(scout.rank(U("tank_unit")), 0u);
    EXPECT_EQ(scout.rank(B("conveyor")), 1u);
    EXPECT_EQ(scout.rank(U("scout_unit")), 2u);
    EXPECT_EQ(scout.rank(B("core")), 3u);

    const auto& turret = cfg.find_building("turret")->weapon.priorities;
    EXPECT_EQ(turret.rank(U("tank_unit")), 0u);
    EXPECT_EQ(turret.rank(U("scout_unit")), 1u);
    EXPECT_EQ(turret.rank(B("wall")), 3u);
}

TEST(CombatConfigTest, RejectsBadWeaponDefinitions) {
    auto load_unit = [](const std::string& extra) {
        GameConfig config;
        DataLoader::load_units_from_json(config, R"({"units": [{
            "id": "u", "max_health": 10, "speed_tiles_per_sec": 1.0, "hitbox_radius_tiles": 0.3,
            "attack_range_tiles": 3.0, "damage_per_shot": 1, "reload_ticks": 5,
            "build_time_ticks": 10)" + extra + "}]}");
        return config;
    };
    EXPECT_THROW(load_unit(R"(, "delivery": "projectile")"), ConfigValidationError);  // no speed
    EXPECT_THROW(load_unit(R"(, "delivery": "teleport")"), ConfigValidationError);
    EXPECT_THROW(load_unit(R"(, "delivery": "hitscan", "detection_range_tiles": 1.0)"), ConfigValidationError);
    EXPECT_NO_THROW(load_unit(R"(, "delivery": "hitscan")"));

    GameConfig config = load_unit(R"(, "delivery": "hitscan", "target_priorities": [["mystery"]])");
    EXPECT_THROW(DataLoader::resolve_references(config), ConfigValidationError);
}

// ============================================================================
// Arena: empty 128x128 floor map with both cores, units and combat systems
// ============================================================================

class CombatArena : public ::testing::Test {
protected:
    void SetUp() override { init(DataLoader::load_from_directory(TEST_DATA_DIR)); }

    void init(GameConfig cfg) {
        config = std::make_unique<GameConfig>(std::move(cfg));
        map.init(128, 128);
        buildings = std::make_unique<BuildingSystem>(map, *config);
        buildings->init_cores();
        units = std::make_unique<UnitSystem>(map, *buildings, *config);
        combat = std::make_unique<CombatSystem>(map, *buildings, *units, *config);
    }

    /// Builds and instantly completes a building for `owner`.
    Building* place(std::string_view type, uint8_t owner, Vec2i pos) {
        Building* core = buildings->get_core(owner);
        for (const auto& c : config->find_building(type)->cost) core->inventory.add(c.item, c.count);
        Handle h{};
        EXPECT_EQ(buildings->build(owner, config->building_type_id(type), pos, &h), BuildResult::success)
            << type << " at " << pos.x << "," << pos.y;
        Building* b = buildings->get_building(h);
        if (b != nullptr) b->state = BuildingState::active;
        return b;
    }

    Handle spawn(std::string_view unit, uint8_t owner, Vec2i tile) {
        Handle h = units->spawn_unit(owner, config->unit_type_id(unit), units->tile_center(tile));
        EXPECT_TRUE(h.is_valid());
        return h;
    }

    /// Phases 5-7 of one tick.
    void step() {
        units->update();
        combat->update();
        units->remove_dead();
        std::vector<Handle> dead;
        buildings->pool().for_each([&](Handle h, const Building& b) {
            if (b.current_health == 0) dead.push_back(h);
        });
        for (Handle h : dead) buildings->destroy_building(h);
    }

    void run(int ticks) { for (int i = 0; i < ticks; ++i) step(); }

    std::unique_ptr<GameConfig> config;
    Map map;
    std::unique_ptr<BuildingSystem> buildings;
    std::unique_ptr<UnitSystem> units;
    std::unique_ptr<CombatSystem> combat;
};

TEST_F(CombatArena, TurretMagazineAcceptsOnlyAmmo) {
    Building* t = place("turret", 2, {60, 60});
    EXPECT_EQ(t->inventory.get_free_space(I("ammo_pack")), 30u);
    EXPECT_EQ(t->inventory.get_free_space(I("iron_plate")), 0u);
    Building* w = place("wall", 2, {70, 70});
    EXPECT_EQ(w->inventory.get_free_space(I("iron_ore")), 0u);
}

TEST_F(CombatArena, TurretShootsDownScoutAndSpendsAmmo) {
    Building* turret = place("turret", 2, {60, 60});
    turret->inventory.add(I("ammo_pack"), 30);
    Handle scout = spawn("scout_unit", 1, {60, 54}); // ~5.5 tiles from the turret centre
    units->set_rally_point(1, {60, 54});

    int ticks = 0;
    while (units->get_unit(scout) != nullptr && ticks < 300) {
        step();
        ++ticks;
    }
    EXPECT_EQ(units->get_unit(scout), nullptr) << "scout should be destroyed";
    // 120 HP / (25 energy x 1.2 vs light = 30) = 4 hits
    EXPECT_GE(combat->stats().unit_hits, 4u);
    const uint32_t ammo_used = 30u - turret->inventory.get_count(I("ammo_pack"));
    EXPECT_GE(ammo_used, 4u);
    EXPECT_LE(ammo_used, combat->stats().shots_fired); // the scout shoots back with its own gun
    EXPECT_GT(buildings->get_building(turret->handle)->current_health, 0u);
}

TEST_F(CombatArena, TurretWithoutAmmoIsSilent) {
    place("turret", 2, {60, 60});
    // Inside turret range (7.5 tiles to its centre), outside the scout's own detection (6.5 tiles)
    Handle scout = spawn("scout_unit", 1, {60, 53});
    units->set_rally_point(1, {60, 53});
    run(120);
    EXPECT_EQ(combat->stats().shots_fired, 0u);
    EXPECT_EQ(units->get_unit(scout)->current_health, 120u);
}

TEST_F(CombatArena, ReloadIntervalIsRespected) {
    Building* turret = place("turret", 2, {60, 60});
    turret->inventory.add(I("ammo_pack"), 30);
    // Tank has 450 HP: survives many hits, and stays out of its own detection of nothing else
    Handle tank = spawn("tank_unit", 1, {60, 53});
    units->set_rally_point(1, {60, 53});
    // Tank will shoot back (turret is its top priority); count only the turret's magazine.
    run(61);
    // Fires on ticks 1, 16, 31, 46, 61 -> 5 shots
    EXPECT_EQ(turret->inventory.get_count(I("ammo_pack")), 25u);
    ASSERT_NE(units->get_unit(tank), nullptr);
}

TEST_F(CombatArena, SlowShellsMissAFastCrossingScoutButHitAStationaryOne) {
    // Tank (P1) at (40,40) watches a lane 6.5 tiles north. The scout (P2) runs across it and
    // never notices the tank (scout detection = 6 tiles), so it does not stop.
    auto first_shell_resolved = [&] {
        const CombatStats& st = combat->stats();
        return st.unit_hits + st.building_hits + st.shield_hits + st.terrain_hits + st.expired > 0;
    };
    auto run_until_first_shell = [&] {
        for (int i = 0; i < 300 && !first_shell_resolved(); ++i) step();
        ASSERT_TRUE(first_shell_resolved());
    };

    spawn("tank_unit", 1, {40, 40});
    units->set_rally_point(1, {40, 40});
    const Fixed lane_y = units->tile_center({40, 40}).y - Fixed::from_int(104);
    Handle runner = units->spawn_unit(2, U("scout_unit"), FixedVec2{Fixed::from_int(33 * 16), lane_y});
    units->set_rally_point(2, {100, lane_y.floor_int() / 16});

    run_until_first_shell();
    if (HasFatalFailure()) return;
    EXPECT_EQ(combat->stats().shots_fired, 1u);
    EXPECT_EQ(combat->stats().unit_hits, 0u) << "a straight, non-homing shell should miss a crossing scout";
    EXPECT_EQ(units->get_unit(runner)->current_health, 120u);

    // Same distance, stationary scout directly north of the tank: hit (explosive x light = 42)
    init(DataLoader::load_from_directory(TEST_DATA_DIR));
    spawn("tank_unit", 1, {40, 40});
    units->set_rally_point(1, {40, 40});
    const FixedVec2 still_pos{units->tile_center({40, 40}).x, lane_y};
    Handle still = units->spawn_unit(2, U("scout_unit"), still_pos);
    units->set_rally_point(2, units->tile_of(still_pos));

    run_until_first_shell();
    if (HasFatalFailure()) return;
    EXPECT_EQ(combat->stats().unit_hits, 1u);
    EXPECT_EQ(units->get_unit(still)->current_health, 120u - 42u);
}

TEST_F(CombatArena, HitscanWeaponHitsInstantly) {
    GameConfig cfg = DataLoader::load_from_directory(TEST_DATA_DIR);
    cfg.units[U("tank_unit").index()].weapon.delivery = WeaponDelivery::hitscan;
    init(std::move(cfg));

    // Same crossing scenario that a slow shell misses
    spawn("tank_unit", 1, {40, 40});
    units->set_rally_point(1, {40, 40});
    const Fixed lane_y = units->tile_center({40, 40}).y - Fixed::from_int(104);
    Handle runner = units->spawn_unit(2, U("scout_unit"), FixedVec2{Fixed::from_int(33 * 16), lane_y});
    units->set_rally_point(2, {100, lane_y.floor_int() / 16});

    for (int i = 0; i < 300 && combat->stats().shots_fired == 0; ++i) step();
    ASSERT_EQ(combat->stats().shots_fired, 1u);
    EXPECT_EQ(combat->stats().unit_hits, 1u) << "hitscan lands in the tick it is fired";
    EXPECT_TRUE(combat->projectiles().empty());
    EXPECT_EQ(units->get_unit(runner)->current_health, 120u - 42u);
}

TEST_F(CombatArena, LineOfFireBlockedByRocksAndEnemyWallsOnly) {
    const FixedVec2 a = units->tile_center({40, 40});
    const FixedVec2 b = units->tile_center({46, 40});
    EXPECT_TRUE(combat->line_of_fire_clear(1, a, b, {}));

    Building* own_wall = place("wall", 1, {42, 40});
    EXPECT_TRUE(combat->line_of_fire_clear(1, a, b, {})) << "own walls let own shots through";
    EXPECT_FALSE(combat->line_of_fire_clear(2, b, a, {})) << "enemy walls block";
    EXPECT_TRUE(combat->line_of_fire_clear(2, b, units->building_center(*own_wall), own_wall->handle))
        << "the wall itself can be targeted";

    map.at(44, 40).type = TileType::rock_obstacle;
    EXPECT_FALSE(combat->line_of_fire_clear(1, a, b, {}));

    // Other buildings (e.g. a turret) do not block lines of fire
    place("turret", 2, {40, 50});
    EXPECT_TRUE(combat->line_of_fire_clear(1, units->tile_center({39, 51}), units->tile_center({43, 51}), {}));
}

TEST_F(CombatArena, EnemyHiddenBehindWallIsNotTargeted) {
    // A P1 scout prefers tanks above everything, but a P2 tank behind a P2 wall is out of its
    // line of fire, so it settles for the wall (unlisted = lowest priority for scouts).
    Building* wall = place("wall", 2, {43, 40});
    Handle enemy_tank = spawn("tank_unit", 2, {45, 40});
    units->set_rally_point(2, {45, 40});
    Handle scout = spawn("scout_unit", 1, {40, 40});
    units->set_rally_point(1, {40, 40});

    step();
    EXPECT_EQ(units->get_unit(scout)->target_building, wall->handle);
    EXPECT_FALSE(units->get_unit(scout)->target_unit.is_valid());

    // With the wall gone the tank becomes the target
    buildings->destroy_building(wall->handle);
    step();
    EXPECT_EQ(units->get_unit(scout)->target_unit, enemy_tank);
}

TEST_F(CombatArena, UnitClosesInAndHoldsAtAttackRange) {
    // Target 8.5 tiles away: inside tank detection (9) but outside attack range (7).
    Building* wall = place("wall", 2, {49, 40});
    Handle tank = spawn("tank_unit", 1, {40, 40});
    units->set_rally_point(1, {40, 40});

    const int64_t attack = units->params(U("tank_unit")).attack_range.raw;
    bool fired = false;
    for (int i = 0; i < 200 && !fired; ++i) {
        step();
        fired = combat->stats().shots_fired > 0;
    }
    ASSERT_TRUE(fired);
    const Unit* t = units->get_unit(tank);
    const int64_t d2 = units->dist_sq_to_building(t->pos, *wall);
    EXPECT_LE(d2, attack * attack);
    // It stopped as soon as it came into range instead of driving up to the wall
    const int64_t near = attack - units->params(U("tank_unit")).speed_per_tick.raw * 2;
    EXPECT_GT(d2, near * near);
    step();
    EXPECT_EQ(units->get_unit(tank)->vel, FixedVec2{});
}

TEST_F(CombatArena, ShieldAbsorbsShotsUntilCollapse) {
    Building* gen = place("shield", 2, {60, 60});
    gen->shield_hp_milli = 100'000; // 100 HP left
    Handle tank = spawn("tank_unit", 1, {60, 53}); // outside the 6-tile dome, generator within range 7
    units->set_rally_point(1, {60, 53});
    const uint32_t gen_hp = gen->current_health;

    // Tank shoots 60 base damage every 45 ticks; shell flight < 30 ticks
    run(40);
    EXPECT_EQ(combat->stats().shield_hits, 1u);
    EXPECT_EQ(gen->shield_hp_milli, 40'000u);
    EXPECT_FALSE(gen->shield_collapsed);
    EXPECT_EQ(gen->current_health, gen_hp);

    run(45); // second shot overflows the pool: absorbed completely, dome collapses
    EXPECT_EQ(combat->stats().shield_hits, 2u);
    EXPECT_TRUE(gen->shield_collapsed);
    EXPECT_EQ(gen->current_health, gen_hp);

    run(45); // third shot reaches the generator: explosive x structure = 120
    EXPECT_EQ(combat->stats().shield_hits, 2u);
    EXPECT_EQ(gen->current_health, gen_hp - 120u);
    (void)tank;
}

TEST_F(CombatArena, ShotsFromInsideTheDomeAreNotIntercepted) {
    Building* gen = place("shield", 2, {60, 60});
    spawn("tank_unit", 1, {60, 57}); // inside the dome
    units->set_rally_point(1, {60, 57});
    const uint32_t gen_hp = gen->current_health;
    run(40);
    EXPECT_EQ(combat->stats().shield_hits, 0u);
    EXPECT_EQ(gen->current_health, gen_hp - 120u);
    EXPECT_EQ(gen->shield_hp_milli, 1'500'000u);
}

TEST_F(CombatArena, ShieldRechargesAfterDelayAndReactivates) {
    Building* gen = place("shield", 2, {60, 60});
    gen->shield_hp_milli = 0;
    gen->shield_collapsed = true;
    gen->ticks_since_shield_hit = 0;

    run(89);
    EXPECT_EQ(gen->shield_hp_milli, 0u) << "no recharge during the 90-tick delay";
    run(1);
    EXPECT_EQ(gen->shield_hp_milli, 330u);
    // 100 HP needs ceil(100000 / 330) = 304 recharge ticks
    run(302);
    EXPECT_TRUE(gen->shield_collapsed);
    run(1);
    EXPECT_FALSE(gen->shield_collapsed);
    EXPECT_GE(gen->shield_hp_milli, 100'000u);
}

TEST_F(CombatArena, FriendlyUnitsAndBuildingsAreNeverHit) {
    // P1 tank shoots a P2 turret through a line of P1 scouts and past a P1 wall.
    Building* enemy_turret = place("turret", 2, {60, 46});
    place("wall", 1, {60, 43});
    Handle tank = spawn("tank_unit", 1, {60, 40});
    units->set_rally_point(1, {60, 40});
    Handle s1 = spawn("scout_unit", 1, {60, 42});
    Handle s2 = spawn("scout_unit", 1, {60, 44});
    units->set_rally_point(1, {60, 40});
    run(80);
    EXPECT_GE(combat->stats().building_hits, 1u);
    EXPECT_LT(enemy_turret->current_health, 500u);
    EXPECT_EQ(units->get_unit(s1)->current_health, 120u);
    EXPECT_EQ(units->get_unit(s2)->current_health, 120u);
    EXPECT_EQ(units->get_unit(tank)->current_health, 450u);
}

// ============================================================================
// Full simulation
// ============================================================================

TEST(CombatSimulationTest, ArmiesClashDeterministically) {
    const GameConfig& cfg = shared_config();
    auto run = [&]() {
        Simulation sim(cfg, 777ULL);
        for (int i = 0; i < 6; ++i) {
            const char* type = (i % 2 == 0) ? "scout_unit" : "tank_unit";
            sim.units_mut().spawn_unit(1, U(type), sim.units().tile_center({22 + i, 24}));
            sim.units_mut().spawn_unit(2, U(type), sim.units().tile_center({105 - i, 103}));
        }
        std::vector<uint64_t> hashes;
        for (int t = 0; t < 2400; ++t) {
            sim.step({});
            if (t % 200 == 0) hashes.push_back(sim.compute_state_hash());
        }
        const CombatStats& st = sim.combat().stats();
        EXPECT_GT(st.shots_fired, 0u);
        EXPECT_GT(st.unit_hits + st.building_hits, 0u);
        EXPECT_LT(sim.units().unit_count(1) + sim.units().unit_count(2), 12u) << "someone should have died";
        return hashes;
    };
    EXPECT_EQ(run(), run());
}
