#include "sim/combat.hpp"

#include <algorithm>
#include <tuple>

namespace slop {

namespace {

[[nodiscard]] WeaponParams make_weapon_params(const WeaponConfig& w, double tile_px, double tps) {
    WeaponParams p{};
    p.armed = w.armed();
    p.hitscan = (w.delivery == WeaponDelivery::hitscan);
    p.attack_range = Fixed::from_double(static_cast<double>(w.attack_range_tiles) * tile_px);
    p.detection_range = Fixed::from_double(static_cast<double>(w.detection_range_tiles) * tile_px);
    p.speed_per_tick = Fixed::from_double(static_cast<double>(w.projectile_speed_tiles_per_sec) * tile_px / tps);
    return p;
}

/// Point k/n of the way from `from` along `seg` (exact integer interpolation).
[[nodiscard]] FixedVec2 lerp_point(FixedVec2 from, FixedVec2 seg, int64_t k, int64_t n) noexcept {
    return FixedVec2{
        Fixed::from_raw(static_cast<int32_t>(from.x.raw + seg.x.raw * k / n)),
        Fixed::from_raw(static_cast<int32_t>(from.y.raw + seg.y.raw * k / n))
    };
}

/// Number of samples so that consecutive samples are at most `step_px` pixels apart.
[[nodiscard]] int64_t sample_count(FixedVec2 seg, int32_t step_px) noexcept {
    const int64_t step = static_cast<int64_t>(step_px) * Fixed::kOneRaw;
    const int64_t len = seg.length().raw;
    return std::max<int64_t>(1, (len + step - 1) / step);
}

[[nodiscard]] constexpr uint8_t enemy_of(uint8_t player) noexcept { return player == 1 ? 2 : 1; }

} // namespace

CombatSystem::CombatSystem(const Map& map, BuildingSystem& buildings, UnitSystem& units, const GameConfig& config)
    : map_(map), buildings_(buildings), units_(units), config_(config) {
    const double tile_px = static_cast<double>(config_.simulation.tile_size_pixels);
    const double tps = static_cast<double>(config_.simulation.ticks_per_second);

    for (const UnitConfig& u : config_.units) {
        unit_weapons_.push_back(make_weapon_params(u.weapon, tile_px, tps));
    }
    for (const BuildingConfig& b : config_.buildings) {
        building_weapons_.push_back(make_weapon_params(b.weapon, tile_px, tps));
        shield_radius_.push_back(b.kind == BuildingKind::shield
            ? Fixed::from_double(static_cast<double>(b.specific_params.shield_radius_tiles) * tile_px)
            : Fixed{});
    }

    projectiles_.reserve(kMaxProjectiles);
    candidates_.reserve(256);
    building_stamp_.reserve(1024);
    shields_.reserve(64);
    for (auto& v : live_units_) v.reserve(2 * UnitSystem::kMaxUnitsHardCap);
}

void CombatSystem::reset() {
    projectiles_.clear();
    stats_ = CombatStats{};
    std::fill(building_stamp_.begin(), building_stamp_.end(), 0u);
    stamp_ = 0;
}

void CombatSystem::update() {
    // Units do not move during phase 6, so the per-owner lists stay valid for the whole phase.
    for (auto& v : live_units_) v.clear();
    units_.pool().for_each([&](Handle h, const Unit& u) {
        if (u.current_health > 0 && u.owner_player_id <= 2) live_units_[u.owner_player_id].push_back(h);
    });

    tick_shields();
    collect_shields();
    fire_turrets();
    fire_units();
    advance_projectiles();
}

// ---------------------------------------------------------------------------
// Shields
// ---------------------------------------------------------------------------

void CombatSystem::tick_shields() {
    buildings_.pool().for_each([&](Handle, Building& b) {
        if (b.kind != BuildingKind::shield || b.state != BuildingState::active || b.current_health == 0) return;
        const BuildingConfig* cfg = config_.building(b.type);
        if (cfg == nullptr) return;
        const auto& sp = cfg->specific_params;
        const uint32_t cap = sp.shield_capacity * 1000u;

        if (b.ticks_since_shield_hit < sp.recharge_delay_ticks) {
            ++b.ticks_since_shield_hit;
        }
        if (b.ticks_since_shield_hit >= sp.recharge_delay_ticks && b.shield_hp_milli < cap) {
            b.shield_hp_milli = std::min(cap, b.shield_hp_milli + sp.recharge_rate_milli_per_tick);
        }
        if (b.shield_collapsed && b.shield_hp_milli >= sp.shield_reactivate_hp * 1000u) {
            b.shield_collapsed = false;
        }
    });
}

void CombatSystem::collect_shields() {
    shields_.clear();
    buildings_.pool().for_each([&](Handle h, const Building& b) {
        if (b.kind == BuildingKind::shield && b.state == BuildingState::active &&
            b.current_health > 0 && !b.shield_collapsed) {
            shields_.push_back(h);
        }
    });
}

bool CombatSystem::inside_shield(const Building& s, FixedVec2 pt) const noexcept {
    const int64_t r = shield_radius_[s.type.index()].raw;
    return (pt - units_.building_center(s)).length_sq_raw() <= r * r;
}

// ---------------------------------------------------------------------------
// Targeting
// ---------------------------------------------------------------------------

bool CombatSystem::line_of_fire_clear(uint8_t owner, FixedVec2 from, FixedVec2 to,
                                      Handle target_building) const noexcept {
    const FixedVec2 seg = to - from;
    const int64_t n = sample_count(seg, kLosStepPx);
    for (int64_t k = 1; k <= n; ++k) {
        const Vec2i tile = units_.tile_of(lerp_point(from, seg, k, n), owner);
        if (!map_.in_bounds(tile)) return false;
        const Tile& t = map_.at(tile);
        if (t.type == TileType::rock_obstacle) return false;
        if (t.building_id != 0) {
            const Building* b = buildings_.get_building_at(tile);
            if (b != nullptr && b->kind == BuildingKind::wall && b->owner_player_id != owner &&
                b->handle != target_building) {
                return false;
            }
        }
    }
    return true;
}

bool CombatSystem::select_target(uint8_t owner, FixedVec2 pos, Fixed detection_range,
                                 const TargetPriorities& priorities, Candidate& out) {
    candidates_.clear();
    const int64_t det = detection_range.raw;
    const int64_t det2 = det * det;

    // Enemy units
    for (Handle h : live_units_[enemy_of(owner)]) {
        const Unit* u = units_.get_unit(h);
        if (u == nullptr || u->current_health == 0) continue;
        const int64_t d2 = (u->pos - pos).length_sq_raw();
        if (d2 <= det2) {
            candidates_.push_back(Candidate{true, h, priorities.rank(u->type), d2, u->pos});
        }
    }

    // Enemy buildings: scan tiles around the shooter, each building once
    const size_t slots = buildings_.pool().slots().size();
    if (building_stamp_.size() < slots) building_stamp_.resize(slots, 0u);
    if (++stamp_ == 0) {
        std::fill(building_stamp_.begin(), building_stamp_.end(), 0u);
        stamp_ = 1;
    }
    const Vec2i c = units_.tile_of(pos);
    const int32_t r_tiles = static_cast<int32_t>(det / units_.tile_size().raw) + 1;
    const int32_t y0 = std::max(0, c.y - r_tiles);
    const int32_t y1 = std::min(static_cast<int32_t>(map_.height()) - 1, c.y + r_tiles);
    const int32_t x0 = std::max(0, c.x - r_tiles);
    const int32_t x1 = std::min(static_cast<int32_t>(map_.width()) - 1, c.x + r_tiles);
    for (int32_t ty = y0; ty <= y1; ++ty) {
        for (int32_t tx = x0; tx <= x1; ++tx) {
            const uint32_t bid = map_.at(tx, ty).building_id;
            if (bid == 0) continue;
            const uint32_t idx = bid - 1u;
            if (idx >= building_stamp_.size() || building_stamp_[idx] == stamp_) continue;
            building_stamp_[idx] = stamp_;
            const Building* b = buildings_.pool().get_by_index(idx);
            if (b == nullptr || b->owner_player_id == owner || b->current_health == 0) continue;
            const int64_t d2 = units_.dist_sq_to_building(pos, *b);
            if (d2 <= det2) {
                candidates_.push_back(Candidate{false, b->handle, priorities.rank(b->type), d2, units_.building_center(*b)});
            }
        }
    }

    // Priority, then distance, then entity id (units before buildings) — docs/05 §5.3
    std::sort(candidates_.begin(), candidates_.end(), [](const Candidate& a, const Candidate& b) {
        return std::tuple(a.rank, a.dist_sq, !a.is_unit, a.handle.index) <
               std::tuple(b.rank, b.dist_sq, !b.is_unit, b.handle.index);
    });

    for (const Candidate& cand : candidates_) {
        if (line_of_fire_clear(owner, pos, cand.aim, cand.is_unit ? Handle{} : cand.handle)) {
            out = cand;
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Firing
// ---------------------------------------------------------------------------

bool CombatSystem::fire(uint8_t owner, FixedVec2 from, const Candidate& target,
                        const WeaponConfig& weapon, const WeaponParams& wp) {
    if (!wp.hitscan && projectiles_.size() >= kMaxProjectiles) {
        return false; // projectile budget exhausted (docs/06 §4); weapon stays loaded
    }

    FixedVec2 dir = target.aim - from;
    Fixed dist = dir.length();
    if (dist.raw == 0) {
        dir = FixedVec2{Fixed::from_int(1), Fixed{}}; // degenerate: shooter on top of the aim point
    }
    // Overshoot by one tile: a dodged shot keeps flying briefly and may hit what is behind.
    const Fixed max_travel = dist + units_.tile_size();

    Projectile p{};
    p.owner_player_id = owner;
    p.pos = from;
    p.remaining = max_travel;
    p.base_damage = weapon.damage_per_shot;
    p.damage_type = weapon.damage;
    p.target_building = target.is_unit ? Handle{} : target.handle;
    ++stats_.shots_fired;

    if (wp.hitscan) {
        if (trace(p, from, from + dir.with_length(max_travel)) == TraceResult::none) {
            ++stats_.expired;
        }
        return true;
    }

    p.speed = wp.speed_per_tick;
    p.step = dir.with_length(p.speed);
    projectiles_.push_back(p);
    return true;
}

void CombatSystem::fire_turrets() {
    buildings_.pool().for_each([&](Handle, Building& b) {
        if (b.kind != BuildingKind::turret || b.state != BuildingState::active || b.current_health == 0) return;
        const BuildingConfig* cfg = config_.building(b.type);
        const WeaponParams& wp = building_weapons_[b.type.index()];
        if (cfg == nullptr || !wp.armed) return;

        if (b.reload_cooldown_ticks > 0) --b.reload_cooldown_ticks;
        if (b.reload_cooldown_ticks > 0) return;

        const ItemId ammo = cfg->specific_params.ammo_item;
        if (ammo.is_valid() && b.inventory.get_count(ammo) == 0) return;

        Candidate target{};
        const FixedVec2 center = units_.building_center(b);
        if (!select_target(b.owner_player_id, center, wp.detection_range, cfg->weapon.priorities, target)) return;
        const int64_t ar = wp.attack_range.raw;
        if (target.dist_sq > ar * ar) return;

        if (fire(b.owner_player_id, center, target, cfg->weapon, wp)) {
            if (ammo.is_valid()) b.inventory.remove(ammo, 1);
            b.reload_cooldown_ticks = cfg->weapon.reload_ticks;
        }
    });
}

void CombatSystem::fire_units() {
    units_.pool().for_each([&](Handle, Unit& u) {
        if (u.current_health == 0) return;
        if (u.reload_cooldown_ticks > 0) --u.reload_cooldown_ticks;

        u.target_unit = Handle{};
        u.target_building = Handle{};

        const UnitConfig* cfg = config_.unit(u.type);
        const WeaponParams& wp = unit_weapons_[u.type.index()];
        if (cfg == nullptr || !wp.armed) return;

        Candidate target{};
        if (!select_target(u.owner_player_id, u.pos, wp.detection_range, cfg->weapon.priorities, target)) return;
        if (target.is_unit) {
            u.target_unit = target.handle;
        } else {
            u.target_building = target.handle;
        }

        const int64_t ar = wp.attack_range.raw;
        if (u.reload_cooldown_ticks == 0 && target.dist_sq <= ar * ar) {
            if (fire(u.owner_player_id, u.pos, target, cfg->weapon, wp)) {
                u.reload_cooldown_ticks = cfg->weapon.reload_ticks;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Projectiles & damage
// ---------------------------------------------------------------------------

void CombatSystem::advance_projectiles() {
    for (Projectile& p : projectiles_) {
        const Fixed travel = std::min(p.speed, p.remaining);
        const FixedVec2 to = (travel == p.speed) ? p.pos + p.step : p.pos + p.step.with_length(travel);
        if (trace(p, p.pos, to) != TraceResult::none) {
            p.remaining = Fixed{};
            continue;
        }
        p.pos = to;
        p.remaining -= travel;
        if (p.remaining.raw <= 0) {
            ++stats_.expired;
        }
    }
    std::erase_if(projectiles_, [](const Projectile& p) { return p.remaining.raw <= 0; });
}

CombatSystem::TraceResult CombatSystem::trace(const Projectile& p, FixedVec2 from, FixedVec2 to) {
    const FixedVec2 seg = to - from;
    const int64_t n = sample_count(seg, kTraceStepPx);
    const uint8_t enemy = enemy_of(p.owner_player_id);
    FixedVec2 prev = from;

    for (int64_t k = 1; k <= n; ++k) {
        const FixedVec2 pt = lerp_point(from, seg, k, n);

        // 1. Enemy shield domes: intercepted when the path enters the dome from outside
        for (Handle h : shields_) {
            Building* s = buildings_.get_building(h);
            if (s == nullptr || s->shield_collapsed || s->current_health == 0 ||
                s->owner_player_id == p.owner_player_id) {
                continue;
            }
            if (inside_shield(*s, pt) && !inside_shield(*s, prev)) {
                damage_shield(*s, p);
                return TraceResult::shield;
            }
        }

        // 2. Enemy unit hitboxes (lowest id first)
        for (Handle h : live_units_[enemy]) {
            Unit* u = units_.get_unit(h);
            if (u == nullptr || u->current_health == 0) continue;
            const int64_t r = u->radius.raw;
            if ((pt - u->pos).length_sq_raw() <= r * r) {
                damage_unit(*u, p);
                return TraceResult::unit;
            }
        }

        // 3. Terrain and enemy buildings
        const Vec2i tile = units_.tile_of(pt, p.owner_player_id);
        if (!map_.in_bounds(tile) || map_.at(tile).type == TileType::rock_obstacle) {
            ++stats_.terrain_hits;
            return TraceResult::terrain;
        }
        if (map_.at(tile).building_id != 0) {
            Building* b = buildings_.get_building_at(tile);
            if (b != nullptr && b->current_health > 0 && b->owner_player_id != p.owner_player_id &&
                (b->kind != BuildingKind::conveyor || b->handle == p.target_building)) {
                damage_building(*b, p);
                return TraceResult::building;
            }
        }
        prev = pt;
    }
    return TraceResult::none;
}

void CombatSystem::damage_unit(Unit& u, const Projectile& p) {
    const UnitConfig* cfg = config_.unit(u.type);
    const uint32_t dmg = config_.compute_damage(p.base_damage, p.damage_type,
                                                cfg != nullptr ? cfg->armor : ArmorTypeId::invalid());
    const uint32_t applied = std::min(dmg, u.current_health);
    u.current_health -= applied;
    ++stats_.unit_hits;
    stats_.damage_to_units += applied;
}

void CombatSystem::damage_building(Building& b, const Projectile& p) {
    const BuildingConfig* cfg = config_.building(b.type);
    const uint32_t dmg = config_.compute_damage(p.base_damage, p.damage_type,
                                                cfg != nullptr ? cfg->armor : ArmorTypeId::invalid());
    const uint32_t applied = std::min(dmg, b.current_health);
    b.current_health -= applied;
    ++stats_.building_hits;
    stats_.damage_to_buildings += applied;
}

void CombatSystem::damage_shield(Building& s, const Projectile& p) {
    // The shield pool absorbs the raw shot damage; a shot larger than what is left is
    // still absorbed completely and collapses the dome (docs/05 §4.2).
    const uint64_t dmg_milli = static_cast<uint64_t>(p.base_damage) * 1000u;
    s.shield_hp_milli = (dmg_milli >= s.shield_hp_milli) ? 0u : s.shield_hp_milli - static_cast<uint32_t>(dmg_milli);
    s.ticks_since_shield_hit = 0;
    if (s.shield_hp_milli == 0) {
        s.shield_collapsed = true;
    }
    ++stats_.shield_hits;
    stats_.damage_to_shields += p.base_damage;
}

} // namespace slop
