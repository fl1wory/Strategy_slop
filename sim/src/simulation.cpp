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

[[nodiscard]] uint64_t fnv_hash_string(uint64_t h, const std::string& s) noexcept {
    h = fnv_hash_u32(h, static_cast<uint32_t>(s.size()));
    return fnv_hash_bytes(h, s.data(), s.size());
}

} // namespace

Simulation::Simulation(const GameConfig& config, uint64_t seed)
    : config_(config), rng_(seed), map_(), buildings_(map_, config), conveyors_(map_, buildings_, config) {
    map_.generate(seed, config_.map_gen);

    conveyors_.clear();
    buildings_.init_cores();
}

StepStats Simulation::step(const std::vector<PlayerCommand>& commands_p1,
                           const std::vector<PlayerCommand>& commands_p2) {
    StepStats stats;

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

    // Phase 7: Cleanup destroyed buildings
    cleanup_destroyed();

    return stats;
}

void Simulation::execute_commands(uint8_t player_id,
                                   const std::vector<PlayerCommand>& commands,
                                   uint32_t& rejected_count) {
    rejected_count = 0;

    for (const auto& cmd : commands) {
        switch (cmd.type) {
        case CommandType::build: {
            BuildResult r = buildings_.build(player_id, cmd.building_type, cmd.pos, cmd.direction);
            if (r != BuildResult::success) {
                ++rejected_count;
            }
            break;
        }
        case CommandType::build_conveyor: {
            BuildResult r = buildings_.build(player_id, "conveyor", cmd.pos, cmd.direction);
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
            bool was_conveyor = (b != nullptr && b->config_id == "conveyor");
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
                if (!buildings_.set_recipe(b, cmd.recipe_id)) {
                    ++rejected_count;
                }
            }
            break;
        }
        }
    }
}

void Simulation::cleanup_destroyed() {
    // Collect handles of buildings with health <= 0
    std::vector<Handle> to_destroy;
    buildings_.pool().for_each([&](Handle h, const Building& b) {
        if (b.current_health <= 0) {
            to_destroy.push_back(h);
        }
    });

    for (Handle h : to_destroy) {
        const Building* b = buildings_.get_building(h);
        if (b != nullptr && b->config_id == "conveyor") {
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
        h = fnv_hash_string(h, b.config_id);
        h = fnv_hash_u32(h, static_cast<uint32_t>(b.owner_player_id));
        h = fnv_hash_u32(h, static_cast<uint32_t>(b.top_left.x));
        h = fnv_hash_u32(h, static_cast<uint32_t>(b.top_left.y));
        h = fnv_hash_u32(h, b.current_health);
        h = fnv_hash_u32(h, static_cast<uint32_t>(b.state));
        h = fnv_hash_u32(h, b.build_progress_ticks);
        h = fnv_hash_string(h, b.active_recipe_id);
        h = fnv_hash_u32(h, b.craft_progress_ticks);

        // Inventory contents (std::map traversal is deterministic by key)
        for (const auto& [item_id, count] : b.inventory.items()) {
            h = fnv_hash_string(h, item_id);
            h = fnv_hash_u32(h, count);
        }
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
            h = fnv_hash_string(h, c.item_id);
            h = fnv_hash_u32(h, c.progress_ticks);
            ++conv_items;
        }
    }
    h = fnv_hash_u32(h, conv_items);

    return h;
}

} // namespace slop

