#include "sim/building.hpp"
#include "sim/conveyor.hpp"

#include <algorithm>

namespace slop {

BuildingSystem::BuildingSystem(Map& map, const GameConfig& config)
    : map_(map), config_(config) {
    buildings_.reserve(1024);
    scratch_ports_.reserve(64);
}

void BuildingSystem::init_cores() {
    buildings_.clear();
    player_cores_[0] = Handle{};
    player_cores_[1] = Handle{};
    player_cores_[2] = Handle{};

    const BuildingTypeId core_type = config_.first_building_of_kind(BuildingKind::core);
    const BuildingConfig* core_cfg = config_.building(core_type);
    uint32_t max_hp = (core_cfg != nullptr) ? core_cfg->max_health : 10000u;
    uint32_t storage_lim = (core_cfg != nullptr)
        ? core_cfg->specific_params.storage_capacity_per_item
        : 1000u;
    uint32_t core_size = config_.map_gen.cores.core_size_tiles;

    auto setup_core = [&](uint8_t p_id, Vec2i pos) {
        Handle h = buildings_.emplace();
        Building* b = buildings_.get(h);
        b->handle = h;
        b->type = core_type;
        b->kind = BuildingKind::core;
        b->owner_player_id = p_id;
        b->top_left = pos;
        b->width = core_size;
        b->height = core_size;
        b->max_health = max_hp;
        b->current_health = max_hp;
        b->state = BuildingState::active;
        b->build_progress_ticks = 0;
        b->build_time_ticks = 0;

        // Core accepts every item up to storage_lim
        b->inventory.set_default_stack_limit(storage_lim);

        // Initial resources (docs/06 §1.3, data/buildings.json core.starting_resources)
        if (core_cfg != nullptr) {
            for (const auto& res : core_cfg->specific_params.starting_resources) {
                b->inventory.add(res.item, res.count);
            }
        }

        // Mark map occupancy
        uint32_t bid = h.index + 1u;
        for (int32_t dy = 0; dy < static_cast<int32_t>(core_size); ++dy) {
            for (int32_t dx = 0; dx < static_cast<int32_t>(core_size); ++dx) {
                map_.at(pos.x + dx, pos.y + dy).building_id = bid;
            }
        }
        player_cores_[p_id] = h;
        ++topology_version_;
    };

    setup_core(1, config_.map_gen.cores.player_1_top_left);
    setup_core(2, config_.map_gen.cores.player_2_top_left);
}

BuildResult BuildingSystem::build(uint8_t player_id, BuildingTypeId building_type, Vec2i pos, Direction direction, Handle* out_handle) {
    if (player_id != 1 && player_id != 2) {
        return BuildResult::err_invalid_building_type;
    }

    const BuildingConfig* b_cfg = config_.building(building_type);
    if (b_cfg == nullptr) {
        return BuildResult::err_invalid_building_type;
    }

    if (b_cfg->placement_rules.pre_placed_only) {
        return BuildResult::err_pre_placed_only;
    }

    if (count_player_buildings(player_id) >= 500u) {
        return BuildResult::err_building_limit_reached;
    }

    uint32_t w = b_cfg->width_tiles;
    uint32_t h = b_cfg->height_tiles;

    // Bounds check
    if (pos.x < 0 || pos.y < 0 ||
        pos.x + static_cast<int32_t>(w) > static_cast<int32_t>(map_.width()) ||
        pos.y + static_cast<int32_t>(h) > static_cast<int32_t>(map_.height())) {
        return BuildResult::err_out_of_bounds;
    }

    // Footprint check
    bool has_ore = false;
    for (uint32_t dy = 0; dy < h; ++dy) {
        for (uint32_t dx = 0; dx < w; ++dx) {
            int32_t tx = pos.x + static_cast<int32_t>(dx);
            int32_t ty = pos.y + static_cast<int32_t>(dy);

            const auto& tile = map_.at(tx, ty);
            if (tile.type == TileType::rock_obstacle) {
                return BuildResult::err_tile_not_buildable;
            }
            if (tile.building_id != 0) {
                return BuildResult::err_tile_occupied;
            }
            if (tile.is_ore()) {
                has_ore = true;
            }
        }
    }

    // Drill ore requirement
    if (b_cfg->placement_rules.requires_ore && !has_ore) {
        return BuildResult::err_drill_requires_ore;
    }

    // Cost affordability check
    Building* core = get_core(player_id);
    if (core == nullptr) {
        return BuildResult::err_insufficient_resources;
    }

    for (const auto& cost_item : b_cfg->cost) {
        if (core->inventory.get_count(cost_item.item) < cost_item.count) {
            return BuildResult::err_insufficient_resources;
        }
    }

    // Deduct cost
    for (const auto& cost_item : b_cfg->cost) {
        core->inventory.remove(cost_item.item, cost_item.count);
    }

    // Instantiate in pool
    Handle handle = buildings_.emplace();
    Building* b = buildings_.get(handle);
    b->handle = handle;
    b->type = building_type;
    b->kind = b_cfg->kind;
    b->owner_player_id = player_id;
    b->top_left = pos;
    b->width = w;
    b->height = h;
    b->direction = direction;
    b->max_health = b_cfg->max_health;
    b->current_health = b_cfg->max_health;
    b->build_time_ticks = b_cfg->build_time_ticks;
    b->build_progress_ticks = 0;
    b->state = (b_cfg->build_time_ticks == 0) ? BuildingState::active : BuildingState::under_construction;

    if (b->kind == BuildingKind::drill) {
        uint32_t cap = (b_cfg->specific_params.output_buffer_capacity > 0)
            ? b_cfg->specific_params.output_buffer_capacity : 10u;
        b->inventory.set_default_stack_limit(0);
        b->inventory.set_stack_limit(config_.ore_item_iron, cap);
        b->inventory.set_stack_limit(config_.ore_item_copper, cap);
    } else if (b->kind == BuildingKind::resource_factory) {
        b->inventory.set_default_stack_limit(0);
    } else if (b->kind == BuildingKind::turret) {
        // Magazine: accepts only its ammo item (from conveyors / adjacent exporters)
        b->inventory.set_default_stack_limit(0);
        b->inventory.set_stack_limit(b_cfg->specific_params.ammo_item, b_cfg->specific_params.ammo_capacity);
    } else if (b->kind == BuildingKind::shield) {
        b->shield_hp_milli = b_cfg->specific_params.shield_capacity * 1000u;
        b->inventory.set_default_stack_limit(0);
    } else if (b->kind == BuildingKind::wall || b->kind == BuildingKind::command_center ||
               b->kind == BuildingKind::unit_factory) {
        b->inventory.set_default_stack_limit(0); // no item buffers
    }

    // Mark map occupancy
    uint32_t bid = handle.index + 1u;
    for (uint32_t dy = 0; dy < h; ++dy) {
        for (uint32_t dx = 0; dx < w; ++dx) {
            map_.at(pos.x + static_cast<int32_t>(dx), pos.y + static_cast<int32_t>(dy)).building_id = bid;
        }
    }

    ++topology_version_;

    if (out_handle != nullptr) {
        *out_handle = handle;
    }

    return BuildResult::success;
}

DemolishResult BuildingSystem::demolish(uint8_t player_id, Vec2i pos) {
    if (!map_.in_bounds(pos)) {
        return DemolishResult::err_out_of_bounds;
    }

    uint32_t bid = map_.at(pos).building_id;
    if (bid == 0) {
        return DemolishResult::err_no_building_at_tile;
    }

    uint32_t slot_idx = bid - 1u;
    Building* b = buildings_.get_by_index(slot_idx);
    if (b == nullptr) {
        return DemolishResult::err_no_building_at_tile;
    }

    if (b->kind == BuildingKind::core) {
        return DemolishResult::err_cannot_demolish_core;
    }

    if (b->owner_player_id != player_id) {
        return DemolishResult::err_not_owner;
    }

    // 50% refund to core
    const BuildingConfig* b_cfg = config_.building(b->type);
    Building* core = get_core(player_id);
    if (core != nullptr && b_cfg != nullptr) {
        for (const auto& cost_item : b_cfg->cost) {
            uint32_t refund = cost_item.count / 2u;
            if (refund > 0) {
                core->inventory.add(cost_item.item, refund);
            }
        }
    }

    destroy_building(b->handle);
    return DemolishResult::success;
}

bool BuildingSystem::destroy_building(Handle handle) {
    Building* b = buildings_.get(handle);
    if (b == nullptr) {
        return false;
    }

    // Free occupied tiles
    for (uint32_t dy = 0; dy < b->height; ++dy) {
        for (uint32_t dx = 0; dx < b->width; ++dx) {
            int32_t tx = b->top_left.x + static_cast<int32_t>(dx);
            int32_t ty = b->top_left.y + static_cast<int32_t>(dy);
            if (map_.in_bounds(tx, ty)) {
                map_.at(tx, ty).building_id = 0;
            }
        }
    }

    // Empty inventory per rule in docs/04
    b->inventory.clear();

    buildings_.remove(handle);
    ++topology_version_;
    return true;
}

void BuildingSystem::update_construction(uint32_t delta_ticks) {
    buildings_.for_each([delta_ticks](Handle h, Building& b) {
        (void)h;
        if (b.state == BuildingState::under_construction) {
            b.build_progress_ticks += delta_ticks;
            if (b.build_progress_ticks >= b.build_time_ticks) {
                b.state = BuildingState::active;
            }
        }
    });
}

bool BuildingSystem::set_recipe(Handle handle, RecipeId recipe_id) {
    Building* b = get_building(handle);
    return set_recipe(b, recipe_id);
}

bool BuildingSystem::set_recipe(Building* b, RecipeId recipe_id) {
    if (b == nullptr) {
        return false;
    }
    if (b->kind != BuildingKind::resource_factory) {
        return false;
    }

    const RecipeConfig* recipe = config_.recipe(recipe_id);
    if (recipe == nullptr) {
        return false;
    }
    const BuildingConfig* recipe_bld = config_.building(recipe->building);
    if (recipe_bld == nullptr || recipe_bld->kind != BuildingKind::resource_factory) {
        return false;
    }

    const BuildingConfig* b_cfg = config_.building(b->type);
    uint32_t in_cap = (b_cfg != nullptr && b_cfg->specific_params.input_slot_capacity > 0)
        ? b_cfg->specific_params.input_slot_capacity : 20u;
    uint32_t out_cap = (b_cfg != nullptr && b_cfg->specific_params.output_slot_capacity > 0)
        ? b_cfg->specific_params.output_slot_capacity : 20u;

    b->active_recipe = recipe_id;
    b->craft_progress_ticks = 0;

    b->inventory.set_default_stack_limit(0);
    b->inventory.reset_stack_limits();
    for (const auto& in : recipe->inputs) {
        b->inventory.set_stack_limit(in.item, in_cap);
    }
    b->inventory.set_stack_limit(recipe->output.item, out_cap);

    return true;
}

void BuildingSystem::update_production(ConveyorSystem* conveyors) {
    buildings_.for_each([&](Handle, Building& b) {
        if (b.state != BuildingState::active) return;
        switch (b.kind) {
            case BuildingKind::drill:            tick_drill(b, conveyors); break;
            case BuildingKind::resource_factory: tick_factory(b, conveyors); break;
            case BuildingKind::unit_factory:     tick_unit_factory(b); break;
            default: break;
        }
    });
}

void BuildingSystem::tick_drill(Building& b, ConveyorSystem* conveyors) {
    const BuildingConfig* d_cfg = config_.building(b.type);
    uint32_t mine_interval = (d_cfg != nullptr && d_cfg->specific_params.mine_interval_ticks > 0)
        ? d_cfg->specific_params.mine_interval_ticks : 45u;

    // 1. Mine ore from each of the 4 sub-tiles under 2x2 drill
    const Vec2i offsets[4] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
    for (int k = 0; k < 4; ++k) {
        Vec2i pos = b.top_left + offsets[k];
        if (!map_.in_bounds(pos)) continue;

        ItemId ore_id = config_.ore_item_for(map_.at(pos).type);
        if (!ore_id.is_valid()) {
            continue; // Not an ore tile
        }

        // Buffer space check (output buffer capacity)
        if (b.inventory.get_free_space(ore_id) > 0) {
            b.mine_progress[k]++;
            if (b.mine_progress[k] >= mine_interval) {
                b.inventory.add(ore_id, 1);
                b.mine_progress[k] = 0;
            }
        }
        // If buffer is full, progress pauses (jam / backpressure)
    }

    // 2. Export produced ore
    ItemId export_item{};
    if (b.inventory.get_count(config_.ore_item_iron) > 0) {
        export_item = config_.ore_item_iron;
    } else if (b.inventory.get_count(config_.ore_item_copper) > 0) {
        export_item = config_.ore_item_copper;
    }

    if (export_item.is_valid()) {
        try_export_item(b, export_item, conveyors);
    }
}

void BuildingSystem::tick_factory(Building& b, ConveyorSystem* conveyors) {
    const RecipeConfig* recipe = config_.recipe(b.active_recipe);
    if (recipe == nullptr) return;

    // 1. Advance or start crafting
    if (b.craft_progress_ticks > 0) {
        b.craft_progress_ticks++;
        if (b.craft_progress_ticks >= recipe->craft_time_ticks) {
            b.inventory.add(recipe->output.item, recipe->output.count);
            b.craft_progress_ticks = 0;
        }
    } else {
        bool inputs_ok = true;
        for (const auto& in : recipe->inputs) {
            if (b.inventory.get_count(in.item) < in.count) {
                inputs_ok = false;
                break;
            }
        }
        bool output_ok = (b.inventory.get_free_space(recipe->output.item) >= recipe->output.count);

        if (inputs_ok && output_ok) {
            for (const auto& in : recipe->inputs) {
                b.inventory.remove(in.item, in.count);
            }
            b.craft_progress_ticks = 1;
        }
    }

    // 2. Export finished product
    if (b.inventory.get_count(recipe->output.item) > 0) {
        try_export_item(b, recipe->output.item, conveyors);
    }
}

ProduceResult BuildingSystem::order_unit(uint8_t player_id, Vec2i pos, UnitTypeId unit_type) {
    if (!map_.in_bounds(pos)) {
        return ProduceResult::err_out_of_bounds;
    }
    Building* b = get_building_at(pos);
    if (b == nullptr) {
        return ProduceResult::err_no_building_at_tile;
    }
    if (b->owner_player_id != player_id) {
        return ProduceResult::err_not_owner;
    }
    if (b->kind != BuildingKind::unit_factory) {
        return ProduceResult::err_not_unit_factory;
    }
    if (b->state != BuildingState::active) {
        return ProduceResult::err_not_active;
    }
    if (b->queued_unit.is_valid()) {
        return ProduceResult::err_queue_full;
    }
    const UnitConfig* u_cfg = config_.unit(unit_type);
    if (u_cfg == nullptr) {
        return ProduceResult::err_invalid_unit_type;
    }
    Building* core = get_core(player_id);
    if (core == nullptr) {
        return ProduceResult::err_insufficient_resources;
    }
    for (const auto& c : u_cfg->cost) {
        if (core->inventory.get_count(c.item) < c.count) {
            return ProduceResult::err_insufficient_resources;
        }
    }
    for (const auto& c : u_cfg->cost) {
        core->inventory.remove(c.item, c.count);
    }
    b->queued_unit = unit_type;
    b->unit_progress_ticks = 0;
    return ProduceResult::success;
}

bool BuildingSystem::unit_ready(const Building& b) const noexcept {
    const UnitConfig* u_cfg = config_.unit(b.queued_unit);
    return u_cfg != nullptr && b.unit_progress_ticks >= u_cfg->build_time_ticks;
}

void BuildingSystem::tick_unit_factory(Building& b) {
    const UnitConfig* u_cfg = config_.unit(b.queued_unit);
    if (u_cfg == nullptr) return;
    if (b.unit_progress_ticks < u_cfg->build_time_ticks) {
        ++b.unit_progress_ticks;
    }
    // When complete, the factory holds the unit (blocked) until UnitSystem spawns it.
}

bool BuildingSystem::try_export_item(Building& b, ItemId item_id, ConveyorSystem* conveyors) {
    if (b.inventory.get_count(item_id) == 0) return false;

    int32_t x = b.top_left.x;
    int32_t y = b.top_left.y;
    int32_t w = static_cast<int32_t>(b.width);
    int32_t h = static_cast<int32_t>(b.height);

    std::vector<ExportPort>& ports = scratch_ports_;
    ports.clear();

    auto check_tile = [&](Vec2i p) {
        if (!map_.in_bounds(p)) return;

        if (conveyors != nullptr && conveyors->has_conveyor(p)) {
            const ConveyorTile* c = conveyors->get_conveyor(p);
            Vec2i dest = p + direction_to_vec(c->direction);
            bool points_into_b = (dest.x >= x && dest.x < x + w && dest.y >= y && dest.y < y + h);
            if (!points_into_b) {
                ports.push_back(ExportPort{.is_conveyor = true, .pos = p, .bld_handle = {}});
            }
            return;
        }

        Building* adj = get_building_at(p);
        if (adj != nullptr && adj->handle != b.handle && adj->state == BuildingState::active) {
            bool seen = std::any_of(ports.begin(), ports.end(), [&](const ExportPort& p) {
                return !p.is_conveyor && p.bld_handle == adj->handle;
            });
            if (!seen) {
                ports.push_back(ExportPort{.is_conveyor = false, .pos = p, .bld_handle = adj->handle});
            }
        }
    };

    // North edge
    for (int32_t i = 0; i < w; ++i) check_tile(Vec2i{x + i, y - 1});
    // East edge
    for (int32_t j = 0; j < h; ++j) check_tile(Vec2i{x + w, y + j});
    // South edge
    for (int32_t i = 0; i < w; ++i) check_tile(Vec2i{x + w - 1 - i, y + h});
    // West edge
    for (int32_t j = 0; j < h; ++j) check_tile(Vec2i{x - 1, y + h - 1 - j});

    if (ports.empty()) return false;

    bool any_exported = false;
    const size_t num_ports = ports.size();

    // Round-robin pass over ports
    for (size_t step = 1; step <= num_ports; ++step) {
        if (b.inventory.get_count(item_id) == 0) break;

        size_t idx = (static_cast<size_t>(b.last_export_port_idx) + step) % num_ports;
        const auto& port = ports[idx];

        if (port.is_conveyor) {
            ConveyorTile* c = conveyors->get_conveyor(port.pos);
            if (c != nullptr && !c->has_item) {
                if (conveyors->inject_item(port.pos, item_id)) {
                    b.inventory.remove(item_id, 1);
                    b.last_export_port_idx = static_cast<uint32_t>(idx);
                    any_exported = true;
                }
            }
        } else {
            Building* adj = get_building(port.bld_handle);
            if (adj != nullptr && adj->state == BuildingState::active && adj->inventory.get_free_space(item_id) > 0) {
                uint32_t to_transfer = std::min(b.inventory.get_count(item_id), adj->inventory.get_free_space(item_id));
                if (to_transfer > 0) {
                    adj->inventory.add(item_id, to_transfer);
                    b.inventory.remove(item_id, to_transfer);
                    b.last_export_port_idx = static_cast<uint32_t>(idx);
                    any_exported = true;
                }
            }
        }
    }

    return any_exported;
}

Building* BuildingSystem::get_building(Handle handle) noexcept {
    return buildings_.get(handle);
}

const Building* BuildingSystem::get_building(Handle handle) const noexcept {
    return buildings_.get(handle);
}

Building* BuildingSystem::get_building_at(Vec2i pos) noexcept {
    if (!map_.in_bounds(pos)) {
        return nullptr;
    }
    uint32_t bid = map_.at(pos).building_id;
    if (bid == 0) {
        return nullptr;
    }
    return buildings_.get_by_index(bid - 1u);
}

const Building* BuildingSystem::get_building_at(Vec2i pos) const noexcept {
    if (!map_.in_bounds(pos)) {
        return nullptr;
    }
    uint32_t bid = map_.at(pos).building_id;
    if (bid == 0) {
        return nullptr;
    }
    return buildings_.get_by_index(bid - 1u);
}

Building* BuildingSystem::get_core(uint8_t player_id) noexcept {
    if (player_id != 1 && player_id != 2) {
        return nullptr;
    }
    return buildings_.get(player_cores_[player_id]);
}

const Building* BuildingSystem::get_core(uint8_t player_id) const noexcept {
    if (player_id != 1 && player_id != 2) {
        return nullptr;
    }
    return buildings_.get(player_cores_[player_id]);
}

uint32_t BuildingSystem::count_player_buildings(uint8_t player_id) const noexcept {
    uint32_t count = 0;
    buildings_.for_each([player_id, &count](Handle h, const Building& b) {
        (void)h;
        if (b.owner_player_id == player_id) {
            ++count;
        }
    });
    return count;
}

const char* BuildingSystem::to_string(BuildResult res) noexcept {
    switch (res) {
        case BuildResult::success: return "success";
        case BuildResult::err_out_of_bounds: return "err_out_of_bounds";
        case BuildResult::err_tile_not_buildable: return "err_tile_not_buildable";
        case BuildResult::err_tile_occupied: return "err_tile_occupied";
        case BuildResult::err_insufficient_resources: return "err_insufficient_resources";
        case BuildResult::err_drill_requires_ore: return "err_drill_requires_ore";
        case BuildResult::err_invalid_building_type: return "err_invalid_building_type";
        case BuildResult::err_pre_placed_only: return "err_pre_placed_only";
        case BuildResult::err_building_limit_reached: return "err_building_limit_reached";
    }
    return "unknown";
}

uint32_t BuildingSystem::count_active(uint8_t player_id, BuildingKind kind) const noexcept {
    uint32_t count = 0;
    buildings_.for_each([&](Handle, const Building& b) {
        if (b.owner_player_id == player_id && b.kind == kind && b.state == BuildingState::active) {
            ++count;
        }
    });
    return count;
}

const char* BuildingSystem::to_string(ProduceResult res) noexcept {
    switch (res) {
        case ProduceResult::success: return "success";
        case ProduceResult::err_out_of_bounds: return "err_out_of_bounds";
        case ProduceResult::err_no_building_at_tile: return "err_no_building_at_tile";
        case ProduceResult::err_not_owner: return "err_not_owner";
        case ProduceResult::err_not_unit_factory: return "err_not_unit_factory";
        case ProduceResult::err_not_active: return "err_not_active";
        case ProduceResult::err_queue_full: return "err_queue_full";
        case ProduceResult::err_invalid_unit_type: return "err_invalid_unit_type";
        case ProduceResult::err_insufficient_resources: return "err_insufficient_resources";
    }
    return "unknown";
}

const char* BuildingSystem::to_string(DemolishResult res) noexcept {
    switch (res) {
        case DemolishResult::success: return "success";
        case DemolishResult::err_out_of_bounds: return "err_out_of_bounds";
        case DemolishResult::err_no_building_at_tile: return "err_no_building_at_tile";
        case DemolishResult::err_not_owner: return "err_not_owner";
        case DemolishResult::err_cannot_demolish_core: return "err_cannot_demolish_core";
    }
    return "unknown";
}

} // namespace slop
