#include "sim/unit.hpp"

#include <algorithm>
#include <array>
#include <tuple>

namespace slop {

namespace {

/// Floor division for signed 64-bit values (b > 0).
[[nodiscard]] constexpr int64_t floor_div(int64_t a, int64_t b) noexcept {
    int64_t q = a / b;
    return (a % b != 0 && a < 0) ? q - 1 : q;
}

[[nodiscard]] constexpr int32_t clamp_raw(int32_t v, int32_t lo, int32_t hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

/// Units stop once they are within one tile of their goal (flow-field cost <= one diagonal step).
constexpr uint32_t kArrivalDistance = FlowField::kCostDiagonal;

} // namespace

UnitSystem::UnitSystem(const Map& map, BuildingSystem& buildings, const GameConfig& config)
    : map_(map), buildings_(buildings), config_(config) {
    tile_size_ = Fixed::from_double(static_cast<double>(config_.simulation.tile_size_pixels));
    const double tile_px = static_cast<double>(config_.simulation.tile_size_pixels);
    const double tps = static_cast<double>(config_.simulation.ticks_per_second);

    params_.reserve(config_.units.size());
    for (const UnitConfig& u : config_.units) {
        params_.push_back(UnitTypeParams{
            .speed_per_tick = Fixed::from_double(static_cast<double>(u.speed_tiles_per_sec) * tile_px / tps),
            .radius = Fixed::from_double(static_cast<double>(u.hitbox_radius_tiles) * tile_px),
            .attack_range = Fixed::from_double(static_cast<double>(u.weapon.attack_range_tiles) * tile_px),
            .detection_range = Fixed::from_double(static_cast<double>(u.weapon.detection_range_tiles) * tile_px),
            .projectile_speed = Fixed::from_double(
                static_cast<double>(u.weapon.projectile_speed_tiles_per_sec) * tile_px / tps),
        });
    }

    units_.reserve(2 * kMaxUnitsHardCap);
    handles_scratch_.reserve(2 * kMaxUnitsHardCap);
    goals_scratch_.reserve(64);
    reset();
}

void UnitSystem::reset() {
    units_.clear();
    rally_ = {};
    for (auto& f : fields_) {
        f.init(map_.width(), map_.height());
    }
    field_dirty_ = {true, true, true};
    nav_initialized_ = false;
    passable_.assign(static_cast<size_t>(map_.width()) * map_.height(), 0);
}

void UnitSystem::invalidate_navigation() noexcept {
    nav_initialized_ = false;
}

bool UnitSystem::set_rally_point(uint8_t player_id, Vec2i tile) {
    if ((player_id != 1 && player_id != 2) || !map_.in_bounds(tile)) {
        return false;
    }
    if (rally_[player_id] != tile) {
        rally_[player_id] = tile;
        field_dirty_[player_id] = true;
    }
    return true;
}

void UnitSystem::clear_rally_point(uint8_t player_id) {
    if (player_id != 1 && player_id != 2) return;
    if (rally_[player_id].has_value()) {
        rally_[player_id].reset();
        field_dirty_[player_id] = true;
    }
}

std::optional<Vec2i> UnitSystem::rally_point(uint8_t player_id) const noexcept {
    if (player_id != 1 && player_id != 2) return std::nullopt;
    return rally_[player_id];
}

FixedVec2 UnitSystem::tile_center(Vec2i tile) const noexcept {
    const int32_t t = tile_size_.raw;
    return FixedVec2{
        Fixed::from_raw(tile.x * t + t / 2),
        Fixed::from_raw(tile.y * t + t / 2)
    };
}

FixedVec2 UnitSystem::building_center(const Building& b) const noexcept {
    const int32_t t = tile_size_.raw;
    return FixedVec2{
        Fixed::from_raw(b.top_left.x * t + static_cast<int32_t>(b.width) * t / 2),
        Fixed::from_raw(b.top_left.y * t + static_cast<int32_t>(b.height) * t / 2)
    };
}

int64_t UnitSystem::dist_sq_to_building(FixedVec2 p, const Building& b) const noexcept {
    const int32_t t = tile_size_.raw;
    const int32_t min_x = b.top_left.x * t;
    const int32_t min_y = b.top_left.y * t;
    const int32_t max_x = min_x + static_cast<int32_t>(b.width) * t;
    const int32_t max_y = min_y + static_cast<int32_t>(b.height) * t;
    const int64_t dx = p.x.raw - clamp_raw(p.x.raw, min_x, max_x);
    const int64_t dy = p.y.raw - clamp_raw(p.y.raw, min_y, max_y);
    return dx * dx + dy * dy;
}

bool UnitSystem::target_geometry(const Unit& u, FixedVec2& aim, int64_t& range_dist_sq) const noexcept {
    if (const Unit* t = units_.get(u.target_unit); t != nullptr && t->current_health > 0) {
        aim = t->pos;
        range_dist_sq = (t->pos - u.pos).length_sq_raw();
        return true;
    }
    if (const Building* b = buildings_.get_building(u.target_building); b != nullptr && b->current_health > 0) {
        aim = building_center(*b);
        range_dist_sq = dist_sq_to_building(u.pos, *b);
        return true;
    }
    return false;
}

Vec2i UnitSystem::tile_of(FixedVec2 pos) const noexcept {
    return Vec2i{
        static_cast<int32_t>(floor_div(pos.x.raw, tile_size_.raw)),
        static_cast<int32_t>(floor_div(pos.y.raw, tile_size_.raw))
    };
}

Vec2i UnitSystem::tile_of(FixedVec2 pos, uint8_t frame_player) const noexcept {
    if (frame_player != 2) return tile_of(pos);
    const int64_t t = tile_size_.raw;
    const int64_t w_raw = static_cast<int64_t>(map_.width()) * t;
    const int64_t h_raw = static_cast<int64_t>(map_.height()) * t;
    // floor in the rotated frame, then rotate the tile back
    const int64_t ex = floor_div(w_raw - pos.x.raw, t);
    const int64_t ey = floor_div(h_raw - pos.y.raw, t);
    return Vec2i{static_cast<int32_t>(map_.width()) - 1 - static_cast<int32_t>(ex),
                 static_cast<int32_t>(map_.height()) - 1 - static_cast<int32_t>(ey)};
}

bool UnitSystem::tile_passable(Vec2i tile) const noexcept {
    if (!map_.in_bounds(tile)) return false;
    const Tile& t = map_.at(tile);
    if (t.type == TileType::rock_obstacle) return false;
    if (t.building_id == 0) return true;
    const Building* b = buildings_.get_building_at(tile);
    return b != nullptr && b->kind == BuildingKind::conveyor; // units walk over conveyors (docs/05 §6.1)
}

bool UnitSystem::blocked_for_collision(int32_t tx, int32_t ty) const noexcept {
    // Uses the cached passability grid; out-of-bounds tiles act as walls.
    if (!map_.in_bounds(tx, ty)) return true;
    return passable_[static_cast<size_t>(ty) * map_.width() + static_cast<size_t>(tx)] == 0;
}

void UnitSystem::rebuild_passability() {
    for (int32_t y = 0; y < static_cast<int32_t>(map_.height()); ++y) {
        for (int32_t x = 0; x < static_cast<int32_t>(map_.width()); ++x) {
            passable_[static_cast<size_t>(y) * map_.width() + static_cast<size_t>(x)] =
                tile_passable(Vec2i{x, y}) ? 1 : 0;
        }
    }
}

void UnitSystem::compute_field(uint8_t player_id) {
    goals_scratch_.clear();
    if (rally_[player_id].has_value()) {
        goals_scratch_.push_back(*rally_[player_id]);
    } else {
        const uint8_t enemy = (player_id == 1) ? 2 : 1;
        const Building* core = buildings_.get_core(enemy);
        if (core != nullptr) {
            for (uint32_t dy = 0; dy < core->height; ++dy) {
                for (uint32_t dx = 0; dx < core->width; ++dx) {
                    goals_scratch_.push_back(core->top_left + Vec2i{static_cast<int32_t>(dx), static_cast<int32_t>(dy)});
                }
            }
        }
    }
    // Each player's field is searched in its own egocentric frame (fair tie-breaks).
    fields_[player_id].compute(passable_, goals_scratch_, /*rotated=*/player_id == 2);
    field_dirty_[player_id] = false;
}

void UnitSystem::refresh_navigation() {
    const uint32_t topo = buildings_.topology_version();
    if (!nav_initialized_ || topo != nav_topology_version_) {
        rebuild_passability();
        nav_topology_version_ = topo;
        nav_initialized_ = true;
        field_dirty_ = {true, true, true};
    }
    for (uint8_t p = 1; p <= 2; ++p) {
        if (field_dirty_[p]) {
            compute_field(p);
        }
    }
}

void UnitSystem::update() {
    // Navigation is only needed by existing units and by factories about to spawn one;
    // skipping it otherwise keeps the economy-only phase of a match cheap.
    bool need_navigation = !units_.empty();
    if (!need_navigation) {
        buildings_.pool().for_each([&](Handle, const Building& b) {
            need_navigation = need_navigation ||
                (b.kind == BuildingKind::unit_factory && b.state == BuildingState::active && buildings_.unit_ready(b));
        });
    }
    if (!need_navigation) return;

    refresh_navigation();
    spawn_from_factories();
    move_units();
    separate_units();
}

Handle UnitSystem::spawn_unit(uint8_t player_id, UnitTypeId type, FixedVec2 pos) {
    const UnitConfig* cfg = config_.unit(type);
    if (cfg == nullptr || (player_id != 1 && player_id != 2)) {
        return Handle{};
    }
    if (unit_count(player_id) >= kMaxUnitsHardCap) {
        return Handle{};
    }
    Handle h = units_.emplace();
    Unit* u = units_.get(h);
    u->handle = h;
    u->type = type;
    u->owner_player_id = player_id;
    u->pos = pos;
    u->vel = FixedVec2{};
    u->radius = params_[type.index()].radius;
    u->max_health = cfg->max_health;
    u->current_health = cfg->max_health;
    u->reload_cooldown_ticks = 0;
    return h;
}

uint32_t UnitSystem::remove_dead() {
    handles_scratch_.clear();
    units_.for_each([&](Handle h, const Unit& u) {
        if (u.current_health == 0) handles_scratch_.push_back(h);
    });
    for (Handle h : handles_scratch_) {
        units_.remove(h);
    }
    return static_cast<uint32_t>(handles_scratch_.size());
}

uint32_t UnitSystem::unit_count(uint8_t player_id) const noexcept {
    uint32_t n = 0;
    units_.for_each([&](Handle, const Unit& u) {
        if (u.owner_player_id == player_id) ++n;
    });
    return n;
}

uint32_t UnitSystem::unit_cap(uint8_t player_id) const noexcept {
    const Building* core = buildings_.get_core(player_id);
    if (core == nullptr) return 0;

    uint32_t cap = 0;
    if (const BuildingConfig* core_cfg = config_.building(core->type)) {
        cap += core_cfg->specific_params.base_unit_cap;
    }
    const BuildingTypeId cc_type = config_.first_building_of_kind(BuildingKind::command_center);
    if (const BuildingConfig* cc_cfg = config_.building(cc_type)) {
        cap += cc_cfg->specific_params.unit_cap_bonus *
               buildings_.count_active(player_id, BuildingKind::command_center);
    }
    return std::min(cap, kMaxUnitsHardCap);
}

bool UnitSystem::any_unit_overlaps(Vec2i top_left, uint32_t width, uint32_t height) const noexcept {
    const int32_t t = tile_size_.raw;
    const int32_t min_x = top_left.x * t;
    const int32_t min_y = top_left.y * t;
    const int32_t max_x = min_x + static_cast<int32_t>(width) * t;
    const int32_t max_y = min_y + static_cast<int32_t>(height) * t;

    bool hit = false;
    units_.for_each([&](Handle, const Unit& u) {
        if (hit) return;
        const int64_t cx = clamp_raw(u.pos.x.raw, min_x, max_x);
        const int64_t cy = clamp_raw(u.pos.y.raw, min_y, max_y);
        const int64_t dx = u.pos.x.raw - cx;
        const int64_t dy = u.pos.y.raw - cy;
        const int64_t r = u.radius.raw;
        if (dx * dx + dy * dy < r * r) hit = true;
    });
    return hit;
}

bool UnitSystem::find_spawn_tile(const Building& f, Fixed new_radius, Vec2i& out) const {
    const FlowField& field = fields_[f.owner_player_id];

    bool found = false;
    uint32_t best_dist = 0;

    auto consider = [&](Vec2i p) {
        if (!map_.in_bounds(p) || blocked_for_collision(p.x, p.y)) return;
        // Tile must not be occupied by another unit's hitbox around its centre.
        const FixedVec2 c = tile_center(p);
        bool occupied = false;
        units_.for_each([&](Handle, const Unit& u) {
            if (occupied) return;
            const FixedVec2 d = u.pos - c;
            const int64_t rr = static_cast<int64_t>(u.radius.raw) + new_radius.raw;
            if (d.length_sq_raw() < rr * rr) occupied = true;
        });
        if (occupied) return;

        // Prefer the exit closest to the player's navigation goal; ties keep perimeter order.
        const uint32_t dist = field.distance(p);
        if (!found || dist < best_dist) {
            found = true;
            best_dist = dist;
            out = p;
        }
    };

    // Clockwise perimeter walk from the owner's north edge, same order as export ports.
    for_each_perimeter_tile(f, consider);
    return found;
}

void UnitSystem::spawn_from_factories() {
    buildings_.pool().for_each([&](Handle, Building& f) {
        if (f.kind != BuildingKind::unit_factory || f.state != BuildingState::active) return;
        if (!buildings_.unit_ready(f)) return;

        const uint8_t owner = f.owner_player_id;
        if (unit_count(owner) >= unit_cap(owner)) return; // blocked: army limit

        Vec2i exit{};
        if (!find_spawn_tile(f, params_[f.queued_unit.index()].radius, exit)) return; // blocked: no exit

        if (spawn_unit(owner, f.queued_unit, tile_center(exit)).is_valid()) {
            f.queued_unit = UnitTypeId::invalid();
            f.unit_progress_ticks = 0;
        }
    });
}

void UnitSystem::move_units() {
    units_.for_each([&](Handle, Unit& u) {
        const UnitTypeParams& prm = params_[u.type.index()];

        // Combat target from the previous tick: hold in range, otherwise close in directly
        // (targets are only chosen with a clear line of fire, so the straight path is open).
        FixedVec2 aim{};
        int64_t range_d2 = 0;
        if (target_geometry(u, aim, range_d2)) {
            const int64_t ar = prm.attack_range.raw;
            if (range_d2 <= ar * ar) {
                u.vel = FixedVec2{};
                return;
            }
            const FixedVec2 delta = aim - u.pos;
            u.vel = (delta.length() <= prm.speed_per_tick) ? delta : delta.with_length(prm.speed_per_tick);
            u.pos += u.vel;
            resolve_obstacles(u);
            return;
        }

        const FlowField& field = fields_[u.owner_player_id];
        const Vec2i tile = tile_of(u.pos, u.owner_player_id);
        const uint32_t dist = field.distance(tile);
        const uint8_t dir = field.direction(tile);

        if (dist <= kArrivalDistance || dir == FlowField::kNoDir) {
            u.vel = FixedVec2{};
            return;
        }

        // Steer toward the centre of the next tile on the flow field.
        const Fixed speed = prm.speed_per_tick;
        const FixedVec2 delta = tile_center(tile + FlowField::kOffsets[dir]) - u.pos;
        u.vel = (delta.length() <= speed) ? delta : delta.with_length(speed);
        u.pos += u.vel;
        resolve_obstacles(u);
    });
}

void UnitSystem::resolve_obstacles(Unit& u) const {
    const int64_t t = tile_size_.raw;
    const int64_t r = u.radius.raw;

    // Two passes settle corner cases where pushing out of one tile touches another.
    for (int pass = 0; pass < 2; ++pass) {
        // One extra tile on every side: pushes inside the pass move the unit by < 1 tile
        // (radius < 1 tile), and the margin makes the scanned set independent of how a
        // position exactly on a tile edge rounds, keeping mirrored units mirrored.
        const int32_t tx0 = static_cast<int32_t>(floor_div(u.pos.x.raw - r, t)) - 1;
        const int32_t tx1 = static_cast<int32_t>(floor_div(u.pos.x.raw + r, t)) + 1;
        const int32_t ty0 = static_cast<int32_t>(floor_div(u.pos.y.raw - r, t)) - 1;
        const int32_t ty1 = static_cast<int32_t>(floor_div(u.pos.y.raw + r, t)) + 1;

        // Successive pushes do not commute, so visit tiles in the owner's own frame order
        // (row-major from the owner's top-left): mirrored units resolve identically.
        const bool rot = (u.owner_player_id == 2);
        const int32_t ny = ty1 - ty0 + 1, nx = tx1 - tx0 + 1;
        for (int32_t iy = 0; iy < ny; ++iy) {
            const int32_t ty = rot ? ty1 - iy : ty0 + iy;
            for (int32_t ix = 0; ix < nx; ++ix) {
                const int32_t tx = rot ? tx1 - ix : tx0 + ix;
                if (!blocked_for_collision(tx, ty)) continue;

                const int64_t min_x = tx * t;
                const int64_t min_y = ty * t;
                const int64_t max_x = min_x + t;
                const int64_t max_y = min_y + t;
                const int64_t px = u.pos.x.raw;
                const int64_t py = u.pos.y.raw;
                const int64_t cx = std::clamp(px, min_x, max_x);
                const int64_t cy = std::clamp(py, min_y, max_y);
                const int64_t dx = px - cx;
                const int64_t dy = py - cy;
                const int64_t d2 = dx * dx + dy * dy;
                if (d2 >= r * r) continue;

                if (d2 > 0) {
                    // Push out along the contact normal; the tangential component of the
                    // motion is preserved, which makes units slide along walls.
                    const int64_t d = static_cast<int64_t>(isqrt_u64(static_cast<uint64_t>(d2)));
                    const int64_t pen = r - d;
                    if (d > 0) {
                        u.pos.x.raw += static_cast<int32_t>(dx * pen / d);
                        u.pos.y.raw += static_cast<int32_t>(dy * pen / d);
                    }
                } else {
                    // Centre inside the tile: leave through the nearest edge. Ties are broken
                    // in the owner's frame (left, right, top, bottom as the owner sees them).
                    const int64_t to_left = px - min_x + r;
                    const int64_t to_right = max_x - px + r;
                    const int64_t to_top = py - min_y + r;
                    const int64_t to_bottom = max_y - py + r;
                    const bool rot = (u.owner_player_id == 2);
                    // Candidates in the owner's priority order: (distance, dx sign, dy sign)
                    const std::array<std::tuple<int64_t, int32_t, int32_t>, 4> order = rot
                        ? std::array<std::tuple<int64_t, int32_t, int32_t>, 4>{{
                              {to_right, +1, 0}, {to_left, -1, 0}, {to_bottom, 0, +1}, {to_top, 0, -1}}}
                        : std::array<std::tuple<int64_t, int32_t, int32_t>, 4>{{
                              {to_left, -1, 0}, {to_right, +1, 0}, {to_top, 0, -1}, {to_bottom, 0, +1}}};
                    size_t best = 0;
                    for (size_t c = 1; c < order.size(); ++c) {
                        if (std::get<0>(order[c]) < std::get<0>(order[best])) best = c;
                    }
                    const auto [dist, sx, sy] = order[best];
                    u.pos.x.raw += static_cast<int32_t>(sx * dist);
                    u.pos.y.raw += static_cast<int32_t>(sy * dist);
                }
            }
        }
    }
}

void UnitSystem::separate_units() {
    handles_scratch_.clear();
    units_.for_each([&](Handle h, const Unit&) { handles_scratch_.push_back(h); });
    const size_t n = handles_scratch_.size();
    if (n < 2) return;

    // Pairs in strictly ascending (id_A, id_B) order (docs/05 §6.2).
    for (size_t i = 0; i < n; ++i) {
        Unit& a = *units_.get(handles_scratch_[i]);
        for (size_t j = i + 1; j < n; ++j) {
            Unit& b = *units_.get(handles_scratch_[j]);
            const FixedVec2 d = a.pos - b.pos;
            const int64_t rr = static_cast<int64_t>(a.radius.raw) + b.radius.raw;
            const int64_t d2 = d.length_sq_raw();
            if (d2 >= rr * rr) continue;

            const int64_t dist = static_cast<int64_t>(isqrt_u64(static_cast<uint64_t>(d2)));
            const int64_t half_overlap = (rr - dist) / 2;
            if (dist > 0) {
                const int32_t sx = static_cast<int32_t>(d.x.raw * half_overlap / dist);
                const int32_t sy = static_cast<int32_t>(d.y.raw * half_overlap / dist);
                a.pos.x.raw += sx;
                a.pos.y.raw += sy;
                b.pos.x.raw -= sx;
                b.pos.y.raw -= sy;
            } else {
                // Exactly coincident: split along X, lower id goes to the owner's left
                // (world right for two player-2 units, so mirrored pairs split mirrored).
                const int32_t s = (a.owner_player_id == 2 && b.owner_player_id == 2) ? -1 : 1;
                a.pos.x.raw -= s * static_cast<int32_t>(half_overlap);
                b.pos.x.raw += s * static_cast<int32_t>(half_overlap);
            }
        }
    }

    // Separation must never push a unit into an obstacle.
    for (Handle h : handles_scratch_) {
        resolve_obstacles(*units_.get(h));
    }
}

} // namespace slop
