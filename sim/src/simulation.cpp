#include "sim/simulation.hpp"

namespace slop {

// FNV-1a helpers
namespace {

constexpr uint64_t FNV_OFFSET = 14695981039346656037ULL;
constexpr uint64_t FNV_PRIME  = 1099511628211ULL;

[[nodiscard]] uint64_t fnv_hash_bytes(uint64_t h, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= FNV_PRIME;
    }
    return h;
}

[[nodiscard]] uint64_t fnv_hash_u32(uint64_t h, uint32_t v) noexcept {
    return fnv_hash_bytes(h, &v, sizeof(v));
}

[[nodiscard]] uint64_t fnv_hash_u64(uint64_t h, uint64_t v) noexcept {
    return fnv_hash_bytes(h, &v, sizeof(v));
}


} // namespace

Simulation::Simulation(const GameConfig& config, uint64_t seed)
    : config_(config),
      conveyor_type_(config.first_building_of_kind(BuildingKind::conveyor)),
      rng_(seed), map_(), buildings_(map_, config), conveyors_(map_, buildings_, config),
      units_(map_, buildings_, config), combat_(map_, buildings_, units_, config) {
    scratch_destroyed_.reserve(64);
    map_.generate(seed, config_.map_gen);

    conveyors_.clear();
    buildings_.init_cores();
    units_.reset();
    combat_.reset();
}

StepStats Simulation::step(const std::vector<PlayerCommand>& commands_p1,
                           const std::vector<PlayerCommand>& commands_p2) {
    StepStats stats;
    if (result_.finished) {
        stats.match_finished = true;
        return stats;
    }

    // Phase 1: Increment tick
    ++current_tick_;

    // Phase 2: Execute player commands (P1 first, then P2 per docs/06)
    execute_commands(1, commands_p1, stats.rejected_commands_p1);
    execute_commands(2, commands_p2, stats.rejected_commands_p2);

    // Phase 2.5: Advance construction timers
    buildings_.update_construction(1);

    // Phase 3: Production (drills & factories)
    buildings_.update_production(&conveyors_);

    // Phase 4: Conveyor logistics
    conveyors_.tick();

    // Phase 5: Unit spawn & movement
    units_.update();

    // Phase 6: Combat & damage
    combat_.update();

    // Phase 7: Cleanup dead units and destroyed buildings
    units_.remove_dead();
    cleanup_destroyed();
    check_match_end();

    stats.match_finished = result_.finished;
    return stats;
}

void Simulation::execute_commands(uint8_t player_id,
                                   const std::vector<PlayerCommand>& commands,
                                   uint32_t& rejected_count) {
    rejected_count = 0;

    for (const auto& cmd : commands) {
        switch (cmd.type) {
        case CommandType::build: {
            if (footprint_blocked_by_units(cmd.building_type, cmd.pos)) {
                ++rejected_count;
                break;
            }
            BuildResult r = buildings_.build(player_id, cmd.building_type, cmd.pos, cmd.direction);
            if (r != BuildResult::success) {
                ++rejected_count;
            }
            break;
        }
        case CommandType::build_conveyor: {
            BuildResult r = buildings_.build(player_id, conveyor_type_, cmd.pos, cmd.direction);
            if (r == BuildResult::success) {
                conveyors_.register_conveyor(cmd.pos, cmd.direction);
            } else {
                ++rejected_count;
            }
            break;
        }
        case CommandType::demolish: {
            // Find which building occupies this tile and unregister conveyor if needed
            Building* b = buildings_.get_building_at(cmd.pos);
            bool was_conveyor = (b != nullptr && b->kind == BuildingKind::conveyor);
            DemolishResult r = buildings_.demolish(player_id, cmd.pos);
            if (r == DemolishResult::success) {
                if (was_conveyor) {
                    conveyors_.unregister_conveyor(cmd.pos);
                }
            } else {
                ++rejected_count;
            }
            break;
        }
        case CommandType::set_recipe: {
            Building* b = buildings_.get_building_at(cmd.pos);
            if (b == nullptr || b->owner_player_id != player_id) {
                ++rejected_count;
            } else {
                if (!buildings_.set_recipe(b, cmd.recipe)) {
                    ++rejected_count;
                }
            }
            break;
        }
        case CommandType::produce_unit: {
            if (buildings_.order_unit(player_id, cmd.pos, cmd.unit_type) != ProduceResult::success) {
                ++rejected_count;
            }
            break;
        }
        case CommandType::set_rally_point: {
            if (!units_.set_rally_point(player_id, cmd.pos)) {
                ++rejected_count;
            }
            break;
        }
        default:
            ++rejected_count;
            break;
        }
    }
}

int64_t Simulation::player_score_milli(uint8_t player_id) const noexcept {
    return compute_score_milli(player_id, config_, buildings_, conveyors_, units_);
}

void Simulation::check_match_end() {
    const Building* c1 = buildings_.get_core(1);
    const Building* c2 = buildings_.get_core(2);
    const std::array<bool, 3> alive{false, c1 != nullptr, c2 != nullptr};
    const uint32_t max_ticks = config_.simulation.max_match_ticks;

    if (alive[1] && alive[2] && current_tick_ < max_ticks) {
        return; // fast path: nothing to decide, skip the score computation
    }

    const std::array<uint32_t, 3> hp{0, c1 ? c1->current_health : 0u, c2 ? c2->current_health : 0u};
    const std::array<int64_t, 3> score{0, player_score_milli(1), player_score_milli(2)};
    result_ = evaluate_match(current_tick_, max_ticks, alive, hp, score);
}

bool Simulation::footprint_blocked_by_units(BuildingTypeId type, Vec2i pos) const {
    const BuildingConfig* cfg = config_.building(type);
    if (cfg == nullptr || cfg->kind == BuildingKind::conveyor) {
        return false; // unknown types are rejected by build(); conveyors are walkable
    }
    return units_.any_unit_overlaps(pos, cfg->width_tiles, cfg->height_tiles);
}

void Simulation::cleanup_destroyed() {
    // Collect handles of buildings with health == 0
    scratch_destroyed_.clear();
    buildings_.pool().for_each([&](Handle h, const Building& b) {
        if (b.current_health == 0) {
            scratch_destroyed_.push_back(h);
        }
    });

    for (Handle h : scratch_destroyed_) {
        const Building* b = buildings_.get_building(h);
        if (b != nullptr && b->kind == BuildingKind::conveyor) {
            conveyors_.unregister_conveyor(b->top_left);
        }
        buildings_.destroy_building(h);
    }
}

uint64_t Simulation::compute_state_hash() const noexcept {
    uint64_t h = FNV_OFFSET;

    // 1. Current tick
    h = fnv_hash_u32(h, current_tick_);

    // 2. RNG state
    RngState rs = rng_.get_state();
    h = fnv_hash_u64(h, rs.state);
    h = fnv_hash_u64(h, rs.inc);

    // 3. Map hash
    h = fnv_hash_u64(h, map_.compute_hash());

    // 4. Buildings (deterministic traversal in ascending index order)
    uint32_t building_count = 0;
    buildings_.pool().for_each([&](Handle handle, const Building& b) {
        h = fnv_hash_u32(h, handle.index);
        h = fnv_hash_u32(h, handle.generation);
        h = fnv_hash_u32(h, b.type.value);
        h = fnv_hash_u32(h, static_cast<uint32_t>(b.owner_player_id));
        h = fnv_hash_u32(h, static_cast<uint32_t>(b.top_left.x));
        h = fnv_hash_u32(h, static_cast<uint32_t>(b.top_left.y));
        h = fnv_hash_u32(h, b.current_health);
        h = fnv_hash_u32(h, static_cast<uint32_t>(b.state));
        h = fnv_hash_u32(h, b.build_progress_ticks);
        h = fnv_hash_u32(h, b.active_recipe.value);
        h = fnv_hash_u32(h, b.craft_progress_ticks);

        // Inventory contents (ascending ItemId)
        b.inventory.for_each_item([&](ItemId item, uint32_t count) {
            h = fnv_hash_u32(h, item.value);
            h = fnv_hash_u32(h, count);
        });
        ++building_count;
    });
    h = fnv_hash_u32(h, building_count);

    // 5. Conveyor items (sorted by conveyor index within vector)
    uint32_t conv_items = 0;
    for (const auto& c : conveyors_.conveyors()) {
        h = fnv_hash_u32(h, static_cast<uint32_t>(c.pos.x));
        h = fnv_hash_u32(h, static_cast<uint32_t>(c.pos.y));
        h = fnv_hash_u32(h, static_cast<uint32_t>(c.direction));
        h = fnv_hash_u32(h, c.has_item ? 1u : 0u);
        if (c.has_item) {
            h = fnv_hash_u32(h, c.item.value);
            h = fnv_hash_u32(h, c.progress_ticks);
            ++conv_items;
        }
    }
    h = fnv_hash_u32(h, conv_items);

    // 6. Units (ascending slot index) and per-player navigation goals
    uint32_t unit_count = 0;
    units_.pool().for_each([&](Handle handle, const Unit& u) {
        h = fnv_hash_u32(h, handle.index);
        h = fnv_hash_u32(h, handle.generation);
        h = fnv_hash_u32(h, u.type.value);
        h = fnv_hash_u32(h, u.owner_player_id);
        h = fnv_hash_u32(h, static_cast<uint32_t>(u.pos.x.raw));
        h = fnv_hash_u32(h, static_cast<uint32_t>(u.pos.y.raw));
        h = fnv_hash_u32(h, static_cast<uint32_t>(u.vel.x.raw));
        h = fnv_hash_u32(h, static_cast<uint32_t>(u.vel.y.raw));
        h = fnv_hash_u32(h, u.current_health);
        h = fnv_hash_u32(h, u.reload_cooldown_ticks);
        h = fnv_hash_u32(h, u.target_unit.index);
        h = fnv_hash_u32(h, u.target_unit.generation);
        h = fnv_hash_u32(h, u.target_building.index);
        h = fnv_hash_u32(h, u.target_building.generation);
        ++unit_count;
    });
    h = fnv_hash_u32(h, unit_count);
    for (uint8_t p = 1; p <= 2; ++p) {
        auto rally = units_.rally_point(p);
        h = fnv_hash_u32(h, rally.has_value() ? 1u : 0u);
        if (rally) {
            h = fnv_hash_u32(h, static_cast<uint32_t>(rally->x));
            h = fnv_hash_u32(h, static_cast<uint32_t>(rally->y));
        }
    }

    // 7. Unit factory queues, turret reloads, shields
    buildings_.pool().for_each([&](Handle, const Building& b) {
        if (b.kind == BuildingKind::unit_factory) {
            h = fnv_hash_u32(h, b.queued_unit.value);
            h = fnv_hash_u32(h, b.unit_progress_ticks);
        } else if (b.kind == BuildingKind::turret) {
            h = fnv_hash_u32(h, b.reload_cooldown_ticks);
        } else if (b.kind == BuildingKind::shield) {
            h = fnv_hash_u32(h, b.shield_hp_milli);
            h = fnv_hash_u32(h, b.ticks_since_shield_hit);
            h = fnv_hash_u32(h, b.shield_collapsed ? 1u : 0u);
        }
    });

    // 8. Match outcome
    h = fnv_hash_u32(h, result_.finished ? 1u : 0u);
    h = fnv_hash_u32(h, result_.winner_player_id);
    h = fnv_hash_u32(h, static_cast<uint32_t>(result_.reason));

    // 9. Projectiles in flight (creation order)
    const auto& projectiles = combat_.projectiles();
    h = fnv_hash_u32(h, static_cast<uint32_t>(projectiles.size()));
    for (const Projectile& p : projectiles) {
        h = fnv_hash_u32(h, p.owner_player_id);
        h = fnv_hash_u32(h, static_cast<uint32_t>(p.pos.x.raw));
        h = fnv_hash_u32(h, static_cast<uint32_t>(p.pos.y.raw));
        h = fnv_hash_u32(h, static_cast<uint32_t>(p.step.x.raw));
        h = fnv_hash_u32(h, static_cast<uint32_t>(p.step.y.raw));
        h = fnv_hash_u32(h, static_cast<uint32_t>(p.remaining.raw));
        h = fnv_hash_u32(h, p.base_damage);
        h = fnv_hash_u32(h, p.damage_type.value);
        h = fnv_hash_u32(h, p.target_building.index);
    }

    return h;
}

} // namespace slop

