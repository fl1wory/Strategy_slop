#include "sim/simulation.hpp"

namespace slop {


Simulation::Simulation(const GameConfig& config, uint64_t seed)
    : config_(config),
      conveyor_type_(config.first_building_of_kind(BuildingKind::conveyor)),
      seed_(seed),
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

void Simulation::serialize_state(ByteWriter& w) const {
    w.clear();
    w.u32(kStateFormatVersion);

    // 1. Current tick
    w.u32(current_tick_);

    // 2. RNG state
    RngState rs = rng_.get_state();
    w.u64(rs.state);
    w.u64(rs.inc);

    // 3. Map hash
    w.u64(map_.compute_hash());

    // 4. Buildings (deterministic traversal in ascending index order)
    uint32_t building_count = 0;
    buildings_.pool().for_each([&](Handle handle, const Building& b) {
        w.u32(handle.index);
        w.u32(handle.generation);
        w.u32(b.type.value);
        w.u32(static_cast<uint32_t>(b.owner_player_id));
        w.u32(static_cast<uint32_t>(b.top_left.x));
        w.u32(static_cast<uint32_t>(b.top_left.y));
        w.u32(b.current_health);
        w.u32(static_cast<uint32_t>(b.state));
        w.u32(b.build_progress_ticks);
        w.u32(b.active_recipe.value);
        w.u32(b.craft_progress_ticks);

        // Inventory contents (ascending ItemId)
        b.inventory.for_each_item([&](ItemId item, uint32_t count) {
            w.u32(item.value);
            w.u32(count);
        });
        ++building_count;
    });
    w.u32(building_count);

    // 5. Conveyor items (sorted by conveyor index within vector)
    uint32_t conv_items = 0;
    for (const auto& c : conveyors_.conveyors()) {
        w.u32(static_cast<uint32_t>(c.pos.x));
        w.u32(static_cast<uint32_t>(c.pos.y));
        w.u32(static_cast<uint32_t>(c.direction));
        w.u32(c.has_item ? 1u : 0u);
        if (c.has_item) {
            w.u32(c.item.value);
            w.u32(c.progress_ticks);
            ++conv_items;
        }
    }
    w.u32(conv_items);

    // 6. Units (ascending slot index) and per-player navigation goals
    uint32_t unit_count = 0;
    units_.pool().for_each([&](Handle handle, const Unit& u) {
        w.u32(handle.index);
        w.u32(handle.generation);
        w.u32(u.type.value);
        w.u32(u.owner_player_id);
        w.u32(static_cast<uint32_t>(u.pos.x.raw));
        w.u32(static_cast<uint32_t>(u.pos.y.raw));
        w.u32(static_cast<uint32_t>(u.vel.x.raw));
        w.u32(static_cast<uint32_t>(u.vel.y.raw));
        w.u32(u.current_health);
        w.u32(u.reload_cooldown_ticks);
        w.u32(u.target_unit.index);
        w.u32(u.target_unit.generation);
        w.u32(u.target_building.index);
        w.u32(u.target_building.generation);
        ++unit_count;
    });
    w.u32(unit_count);
    for (uint8_t p = 1; p <= 2; ++p) {
        auto rally = units_.rally_point(p);
        w.u32(rally.has_value() ? 1u : 0u);
        if (rally) {
            w.u32(static_cast<uint32_t>(rally->x));
            w.u32(static_cast<uint32_t>(rally->y));
        }
    }

    // 7. Unit factory queues, turret reloads, shields
    buildings_.pool().for_each([&](Handle, const Building& b) {
        if (b.kind == BuildingKind::unit_factory) {
            w.u32(b.queued_unit.value);
            w.u32(b.unit_progress_ticks);
        } else if (b.kind == BuildingKind::turret) {
            w.u32(b.reload_cooldown_ticks);
        } else if (b.kind == BuildingKind::shield) {
            w.u32(b.shield_hp_milli);
            w.u32(b.ticks_since_shield_hit);
            w.u32(b.shield_collapsed ? 1u : 0u);
        }
    });

    // 8. Match outcome
    w.u32(result_.finished ? 1u : 0u);
    w.u32(result_.winner_player_id);
    w.u32(static_cast<uint32_t>(result_.reason));

    // 9. Projectiles in flight (creation order)
    const auto& projectiles = combat_.projectiles();
    w.u32(static_cast<uint32_t>(projectiles.size()));
    for (const Projectile& p : projectiles) {
        w.u32(p.owner_player_id);
        w.u32(static_cast<uint32_t>(p.pos.x.raw));
        w.u32(static_cast<uint32_t>(p.pos.y.raw));
        w.u32(static_cast<uint32_t>(p.step.x.raw));
        w.u32(static_cast<uint32_t>(p.step.y.raw));
        w.u32(static_cast<uint32_t>(p.remaining.raw));
        w.u32(p.base_damage);
        w.u32(p.damage_type.value);
        w.u32(p.target_building.index);
    }

}

uint64_t Simulation::compute_state_hash() const {
    serialize_state(state_writer_);
    return state_writer_.xxh64();
}

} // namespace slop

