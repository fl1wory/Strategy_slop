#include "sim/conveyor.hpp"

#include <algorithm>
#include <tuple>

namespace slop {

namespace {

[[nodiscard]] Direction get_incoming_relative_dir(Vec2i src, Vec2i dst) noexcept {
    if (src.x == dst.x && src.y == dst.y - 1) return Direction::up;
    if (src.x == dst.x + 1 && src.y == dst.y) return Direction::right;
    if (src.x == dst.x && src.y == dst.y + 1) return Direction::down;
    if (src.x == dst.x - 1 && src.y == dst.y) return Direction::left;
    return Direction::none;
}

[[nodiscard]] uint8_t dir_to_clockwise_index(Direction d) noexcept {
    switch (d) {
        case Direction::up:    return 0;
        case Direction::right: return 1;
        case Direction::down:  return 2;
        case Direction::left:  return 3;
        case Direction::none:  return 255;
    }
    return 255;
}

[[nodiscard]] Direction clockwise_index_to_dir(uint8_t idx) noexcept {
    switch (idx) {
        case 0: return Direction::up;
        case 1: return Direction::right;
        case 2: return Direction::down;
        case 3: return Direction::left;
        default: return Direction::none;
    }
}

} // namespace

ConveyorSystem::ConveyorSystem(Map& map, BuildingSystem& buildings, const GameConfig& config)
    : map_(map), buildings_(buildings), config_(config) {
    const BuildingConfig* b_cfg = config_.building(config_.first_building_of_kind(BuildingKind::conveyor));
    if (b_cfg != nullptr && b_cfg->specific_params.ticks_per_tile > 0) {
        ticks_per_tile_ = b_cfg->specific_params.ticks_per_tile;
    } else {
        ticks_per_tile_ = 15;
    }

    grid_.assign(static_cast<size_t>(map_.width()) * map_.height(), -1);
    conveyors_.reserve(2048);
}

void ConveyorSystem::register_conveyor(Vec2i pos, Direction dir, uint32_t id) {
    if (!map_.in_bounds(pos)) {
        return;
    }
    size_t g_idx = static_cast<size_t>(pos.y) * map_.width() + static_cast<size_t>(pos.x);
    if (grid_[g_idx] >= 0) {
        // Update direction if already exists
        conveyors_[static_cast<size_t>(grid_[g_idx])].direction = dir;
        return;
    }

    // Monotonic ids: size()+1 would repeat after removals and make merge tie-breaks depend
    // on vector slots instead of placement order.
    uint32_t assigned_id = (id == 0) ? next_conveyor_id_++ : id;
    int32_t new_idx = static_cast<int32_t>(conveyors_.size());
    conveyors_.push_back(ConveyorTile{
        .pos = pos,
        .direction = dir,
        .has_item = false,
        .item = {},
        .progress_ticks = 0,
        .last_serviced_dir = Direction::none,
        .conveyor_id = assigned_id
    });
    grid_[g_idx] = new_idx;
}

bool ConveyorSystem::unregister_conveyor(Vec2i pos) {
    if (!map_.in_bounds(pos)) {
        return false;
    }
    size_t g_idx = static_cast<size_t>(pos.y) * map_.width() + static_cast<size_t>(pos.x);
    int32_t idx = grid_[g_idx];
    if (idx < 0) {
        return false;
    }

    size_t last = conveyors_.size() - 1;
    if (static_cast<size_t>(idx) != last) {
        conveyors_[static_cast<size_t>(idx)] = conveyors_[last];
        size_t moved_g_idx = static_cast<size_t>(conveyors_[static_cast<size_t>(idx)].pos.y) * map_.width() +
                             static_cast<size_t>(conveyors_[static_cast<size_t>(idx)].pos.x);
        grid_[moved_g_idx] = idx;
    }
    conveyors_.pop_back();
    grid_[g_idx] = -1;
    return true;
}

bool ConveyorSystem::inject_item(Vec2i pos, ItemId item) {
    ConveyorTile* c = get_conveyor(pos);
    if (c == nullptr || c->has_item) {
        return false;
    }
    c->has_item = true;
    c->item = item;
    c->progress_ticks = 0;
    return true;
}

bool ConveyorSystem::has_conveyor(Vec2i pos) const noexcept {
    if (!map_.in_bounds(pos)) return false;
    return grid_[static_cast<size_t>(pos.y) * map_.width() + static_cast<size_t>(pos.x)] >= 0;
}

ConveyorTile* ConveyorSystem::get_conveyor(Vec2i pos) noexcept {
    if (!map_.in_bounds(pos)) return nullptr;
    int32_t idx = grid_[static_cast<size_t>(pos.y) * map_.width() + static_cast<size_t>(pos.x)];
    return (idx >= 0) ? &conveyors_[static_cast<size_t>(idx)] : nullptr;
}

const ConveyorTile* ConveyorSystem::get_conveyor(Vec2i pos) const noexcept {
    if (!map_.in_bounds(pos)) return nullptr;
    int32_t idx = grid_[static_cast<size_t>(pos.y) * map_.width() + static_cast<size_t>(pos.x)];
    return (idx >= 0) ? &conveyors_[static_cast<size_t>(idx)] : nullptr;
}

uint32_t ConveyorSystem::total_items_on_conveyors() const noexcept {
    uint32_t count = 0;
    for (const auto& c : conveyors_) {
        if (c.has_item) {
            ++count;
        }
    }
    return count;
}

void ConveyorSystem::clear() noexcept {
    conveyors_.clear();
    next_conveyor_id_ = 1;
    grid_.assign(static_cast<size_t>(map_.width()) * map_.height(), -1);
}

void ConveyorSystem::tick() {
    const size_t n = conveyors_.size();
    if (n == 0) return;

    // Scratch buffers: assign() keeps capacity, so steady state performs no allocations.
    is_ready_.assign(n, 0);
    target_conv_.assign(n, -1);
    target_bld_.assign(n, nullptr);
    incoming_.assign(n, IncomingCandidates{});
    selected_pred_.assign(n, -1);
    will_move_.assign(n, 0);
    color_.assign(n, 0);
    next_states_.assign(n, NextState{});
    bld_deliveries_.clear();

    // 1. Identify which conveyors have an item ready to transfer out
    for (size_t i = 0; i < n; ++i) {
        const ConveyorTile& c = conveyors_[i];
        if (c.has_item && c.progress_ticks >= ticks_per_tile_ - 1) {
            is_ready_[i] = 1;
            Vec2i tpos = c.pos + direction_to_vec(c.direction);
            if (map_.in_bounds(tpos)) {
                int32_t c_idx = grid_[static_cast<size_t>(tpos.y) * map_.width() + static_cast<size_t>(tpos.x)];
                if (c_idx >= 0) {
                    target_conv_[i] = c_idx;
                } else {
                    Building* b = buildings_.get_building_at(tpos);
                    if (b != nullptr && b->state == BuildingState::active && b->inventory.get_free_space(c.item) > 0) {
                        target_bld_[i] = b;
                        bld_deliveries_.push_back(i);
                    }
                }
            }
        }
    }

    // 2. Group incoming candidates for each target conveyor (ascending i)
    for (size_t i = 0; i < n; ++i) {
        if (target_conv_[i] >= 0) {
            IncomingCandidates& in = incoming_[static_cast<size_t>(target_conv_[i])];
            if (in.count < in.idx.size()) {
                in.idx[in.count++] = static_cast<int32_t>(i);
            }
        }
    }

    // 3. Select winning predecessor for each target conveyor via Round-Robin / tie-break
    for (size_t j = 0; j < n; ++j) {
        const IncomingCandidates& in = incoming_[j];
        if (in.count == 0) continue;
        if (in.count == 1) {
            selected_pred_[j] = in.idx[0];
            continue;
        }

        // Multi-candidate merge arbitration
        const ConveyorTile& target_c = conveyors_[j];
        uint8_t last_idx = dir_to_clockwise_index(target_c.last_serviced_dir);

        if (last_idx == 255) {
            // Initial tie-break: pick lowest conveyor_id
            int32_t best = in.idx[0];
            for (uint8_t k = 1; k < in.count; ++k) {
                if (conveyors_[static_cast<size_t>(in.idx[k])].conveyor_id <
                    conveyors_[static_cast<size_t>(best)].conveyor_id) {
                    best = in.idx[k];
                }
            }
            selected_pred_[j] = best;
        } else {
            // Search clockwise starting after last_serviced_dir
            int32_t chosen = -1;
            for (uint8_t step = 1; step <= 4 && chosen < 0; ++step) {
                Direction want_dir = clockwise_index_to_dir(static_cast<uint8_t>((last_idx + step) % 4));
                for (uint8_t k = 0; k < in.count; ++k) {
                    size_t cand = static_cast<size_t>(in.idx[k]);
                    if (get_incoming_relative_dir(conveyors_[cand].pos, target_c.pos) == want_dir) {
                        chosen = in.idx[k];
                        break;
                    }
                }
            }
            selected_pred_[j] = (chosen >= 0) ? chosen : in.idx[0];
        }
    }

    // 4. Determine which conveyors can move (will_move_[i] = 1)

    // 4.1 Buildings acceptance: per building, in ascending conveyor_id order,
    //     reserve free space item by item.
    std::sort(bld_deliveries_.begin(), bld_deliveries_.end(), [&](size_t a, size_t b) {
        return std::tuple(target_bld_[a]->handle.index, conveyors_[a].conveyor_id, a) <
               std::tuple(target_bld_[b]->handle.index, conveyors_[b].conveyor_id, b);
    });
    std::array<uint32_t, kMaxItemTypes> reserved{};
    const Building* group_bld = nullptr;
    for (size_t c_idx : bld_deliveries_) {
        Building* bld = target_bld_[c_idx];
        if (bld != group_bld) {
            reserved.fill(0);
            group_bld = bld;
        }
        ItemId item = conveyors_[c_idx].item;
        if (item.index() >= kMaxItemTypes) continue;
        if (reserved[item.index()] < bld->inventory.get_free_space(item)) {
            will_move_[c_idx] = 1;
            ++reserved[item.index()];
        }
    }

    // 4.2 Empty conveyors accept their selected predecessor
    for (size_t j = 0; j < n; ++j) {
        if (!conveyors_[j].has_item && selected_pred_[j] >= 0) {
            will_move_[static_cast<size_t>(selected_pred_[j])] = 1;
        }
    }

    // 4.3 Backward propagation
    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t j = 0; j < n; ++j) {
            if (will_move_[j] && selected_pred_[j] >= 0) {
                size_t p = static_cast<size_t>(selected_pred_[j]);
                if (!will_move_[p]) {
                    will_move_[p] = 1;
                    changed = true;
                }
            }
        }
    }

    // 4.4 Closed cycles detection (e.g. rotating carousel loop)
    for (size_t i = 0; i < n; ++i) {
        if (color_[i] != 0 || will_move_[i]) continue;
        size_t curr = i;
        path_.clear();
        while (true) {
            if (target_conv_[curr] < 0 || !is_ready_[curr]) break;
            size_t next = static_cast<size_t>(target_conv_[curr]);
            if (selected_pred_[next] != static_cast<int32_t>(curr)) break;
            if (!is_ready_[next]) break;

            color_[curr] = 1;
            path_.push_back(curr);

            if (color_[next] == 1) {
                // Cycle detected! All members can advance
                auto it = std::find(path_.begin(), path_.end(), next);
                for (; it != path_.end(); ++it) {
                    will_move_[*it] = 1;
                }
                break;
            } else if (color_[next] == 2) {
                break;
            }
            curr = next;
        }
        for (size_t p : path_) {
            color_[p] = 2;
        }
    }

    // 5. Execute state transitions simultaneously (double-buffered)
    // 5.1 Deliver to buildings
    for (size_t i = 0; i < n; ++i) {
        if (will_move_[i] && target_bld_[i] != nullptr) {
            target_bld_[i]->inventory.add(conveyors_[i].item, 1);
        }
    }

    // 5.2 Compute new conveyor states
    for (size_t j = 0; j < n; ++j) {
        NextState& ns = next_states_[j];
        int32_t in_pred = selected_pred_[j];
        if (in_pred >= 0 && will_move_[static_cast<size_t>(in_pred)]) {
            // An item enters j from in_pred
            size_t p = static_cast<size_t>(in_pred);
            ns.has_item = true;
            ns.item = conveyors_[p].item;
            ns.progress_ticks = 0;
            ns.last_serviced_dir = get_incoming_relative_dir(conveyors_[p].pos, conveyors_[j].pos);
        } else if (conveyors_[j].has_item && !will_move_[j]) {
            // Existing item remains on j
            ns.has_item = true;
            ns.item = conveyors_[j].item;
            ns.progress_ticks = (conveyors_[j].progress_ticks < ticks_per_tile_ - 1)
                ? conveyors_[j].progress_ticks + 1
                : ticks_per_tile_ - 1; // Backpressure wait
            ns.last_serviced_dir = conveyors_[j].last_serviced_dir;
        } else {
            // Either j was empty, or its item moved out and no new item arrived
            ns.has_item = false;
            ns.item = ItemId::invalid();
            ns.progress_ticks = 0;
            ns.last_serviced_dir = conveyors_[j].last_serviced_dir;
        }
    }

    // Commit next state
    for (size_t i = 0; i < n; ++i) {
        conveyors_[i].has_item = next_states_[i].has_item;
        conveyors_[i].item = next_states_[i].item;
        conveyors_[i].progress_ticks = next_states_[i].progress_ticks;
        conveyors_[i].last_serviced_dir = next_states_[i].last_serviced_dir;
    }
}

} // namespace slop
