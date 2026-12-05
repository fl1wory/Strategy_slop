#include "sim/conveyor.hpp"

#include <algorithm>
#include <map>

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
    const BuildingConfig* b_cfg = config_.find_building("conveyor");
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

    uint32_t assigned_id = (id == 0) ? static_cast<uint32_t>(conveyors_.size() + 1) : id;
    int32_t new_idx = static_cast<int32_t>(conveyors_.size());
    conveyors_.push_back(ConveyorTile{
        .pos = pos,
        .direction = dir,
        .has_item = false,
        .item_id = "",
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

bool ConveyorSystem::inject_item(Vec2i pos, const std::string& item_id) {
    ConveyorTile* c = get_conveyor(pos);
    if (c == nullptr || c->has_item) {
        return false;
    }
    c->has_item = true;
    c->item_id = item_id;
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
    grid_.assign(static_cast<size_t>(map_.width()) * map_.height(), -1);
}

void ConveyorSystem::tick() {
    const size_t n = conveyors_.size();
    if (n == 0) return;

    // 1. Identify which conveyors have an item ready to transfer out
    std::vector<bool> is_ready(n, false);
    std::vector<int32_t> target_conv(n, -1);
    std::vector<Building*> target_bld(n, nullptr);

    for (size_t i = 0; i < n; ++i) {
        if (conveyors_[i].has_item && conveyors_[i].progress_ticks >= ticks_per_tile_ - 1) {
            is_ready[i] = true;
            Vec2i tpos = conveyors_[i].pos + direction_to_vec(conveyors_[i].direction);
            if (map_.in_bounds(tpos)) {
                int32_t c_idx = grid_[static_cast<size_t>(tpos.y) * map_.width() + static_cast<size_t>(tpos.x)];
                if (c_idx >= 0) {
                    target_conv[i] = c_idx;
                } else {
                    Building* b = buildings_.get_building_at(tpos);
                    if (b != nullptr && b->state == BuildingState::active && b->inventory.get_free_space(conveyors_[i].item_id) > 0) {
                        target_bld[i] = b;
                    }
                }
            }
        }
    }

    // 2. Group incoming candidates for each target conveyor
    std::vector<std::vector<size_t>> incoming_candidates(n);
    for (size_t i = 0; i < n; ++i) {
        if (target_conv[i] >= 0) {
            incoming_candidates[static_cast<size_t>(target_conv[i])].push_back(i);
        }
    }

    // 3. Select winning predecessor for each target conveyor via Round-Robin / tie-break
    std::vector<int32_t> selected_pred(n, -1);
    for (size_t j = 0; j < n; ++j) {
        const auto& cands = incoming_candidates[j];
        if (cands.empty()) continue;
        if (cands.size() == 1) {
            selected_pred[j] = static_cast<int32_t>(cands[0]);
        } else {
            // Multi-candidate merge arbitration
            const auto& target_c = conveyors_[j];
            uint8_t last_idx = dir_to_clockwise_index(target_c.last_serviced_dir);

            if (last_idx == 255) {
                // Initial tie-break: pick lowest conveyor_id
                size_t best_cand = cands[0];
                for (size_t k = 1; k < cands.size(); ++k) {
                    if (conveyors_[cands[k]].conveyor_id < conveyors_[best_cand].conveyor_id) {
                        best_cand = cands[k];
                    }
                }
                selected_pred[j] = static_cast<int32_t>(best_cand);
            } else {
                // Search clockwise starting after last_serviced_dir
                int32_t chosen = -1;
                for (uint8_t step = 1; step <= 4; ++step) {
                    Direction want_dir = clockwise_index_to_dir((last_idx + step) % 4);
                    for (size_t cand_idx : cands) {
                        Direction rel_dir = get_incoming_relative_dir(conveyors_[cand_idx].pos, target_c.pos);
                        if (rel_dir == want_dir) {
                            chosen = static_cast<int32_t>(cand_idx);
                            break;
                        }
                    }
                    if (chosen >= 0) break;
                }
                if (chosen < 0) {
                    chosen = static_cast<int32_t>(cands[0]);
                }
                selected_pred[j] = chosen;
            }
        }
    }

    // 4. Determine which conveyors can move (will_move[i] = true)
    std::vector<bool> will_move(n, false);

    // 4.1 Buildings acceptance
    std::map<std::pair<uint32_t, std::string>, uint32_t> reserved_bld_space;
    // Group candidates targeting buildings by building handle index
    std::map<uint32_t, std::vector<size_t>> bld_cands;
    for (size_t i = 0; i < n; ++i) {
        if (target_bld[i] != nullptr) {
            bld_cands[target_bld[i]->handle.index].push_back(i);
        }
    }
    for (auto& [bld_idx, cands] : bld_cands) {
        // Deterministic order by conveyor_id
        std::sort(cands.begin(), cands.end(), [&](size_t a, size_t b) {
            return conveyors_[a].conveyor_id < conveyors_[b].conveyor_id;
        });
        Building* bld = target_bld[cands[0]];
        for (size_t c_idx : cands) {
            const std::string& item = conveyors_[c_idx].item_id;
            uint32_t free_sp = bld->inventory.get_free_space(item);
            uint32_t reserved = reserved_bld_space[{bld_idx, item}];
            if (reserved < free_sp) {
                will_move[c_idx] = true;
                reserved_bld_space[{bld_idx, item}]++;
            }
        }
    }

    // 4.2 Empty conveyors accept their selected predecessor
    for (size_t j = 0; j < n; ++j) {
        if (!conveyors_[j].has_item && selected_pred[j] >= 0) {
            will_move[static_cast<size_t>(selected_pred[j])] = true;
        }
    }

    // 4.3 Backward propagation
    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t j = 0; j < n; ++j) {
            if (will_move[j] && selected_pred[j] >= 0) {
                size_t p = static_cast<size_t>(selected_pred[j]);
                if (!will_move[p]) {
                    will_move[p] = true;
                    changed = true;
                }
            }
        }
    }

    // 4.4 Closed cycles detection (e.g. rotating carousel loop)
    std::vector<uint8_t> color(n, 0); // 0=unvisited, 1=visiting, 2=visited
    for (size_t i = 0; i < n; ++i) {
        if (color[i] != 0 || will_move[i]) continue;
        size_t curr = i;
        std::vector<size_t> path;
        while (true) {
            if (target_conv[curr] < 0 || !is_ready[curr]) break;
            size_t next = static_cast<size_t>(target_conv[curr]);
            if (selected_pred[next] != static_cast<int32_t>(curr)) break;
            if (!is_ready[next]) break;

            color[curr] = 1;
            path.push_back(curr);

            if (color[next] == 1) {
                // Cycle detected! All members can advance
                auto it = std::find(path.begin(), path.end(), next);
                for (; it != path.end(); ++it) {
                    will_move[*it] = true;
                }
                break;
            } else if (color[next] == 2) {
                break;
            }
            curr = next;
        }
        for (size_t p : path) {
            color[p] = 2;
        }
    }

    // 5. Execute state transitions simultaneously (double-buffered)
    // 5.1 Deliver to buildings
    for (size_t i = 0; i < n; ++i) {
        if (will_move[i] && target_bld[i] != nullptr) {
            target_bld[i]->inventory.add(conveyors_[i].item_id, 1);
        }
    }

    // 5.2 Compute new conveyor states
    struct NextState {
        bool has_item{false};
        std::string item_id;
        uint32_t progress_ticks{0};
        Direction last_serviced_dir{Direction::none};
    };

    std::vector<NextState> next_states(n);
    for (size_t j = 0; j < n; ++j) {
        int32_t in_pred = selected_pred[j];
        if (in_pred >= 0 && will_move[static_cast<size_t>(in_pred)]) {
            // An item enters j from in_pred
            size_t p = static_cast<size_t>(in_pred);
            next_states[j].has_item = true;
            next_states[j].item_id = conveyors_[p].item_id;
            next_states[j].progress_ticks = 0;
            next_states[j].last_serviced_dir = get_incoming_relative_dir(conveyors_[p].pos, conveyors_[j].pos);
        } else if (conveyors_[j].has_item && !will_move[j]) {
            // Existing item remains on j
            next_states[j].has_item = true;
            next_states[j].item_id = conveyors_[j].item_id;
            if (conveyors_[j].progress_ticks < ticks_per_tile_ - 1) {
                next_states[j].progress_ticks = conveyors_[j].progress_ticks + 1;
            } else {
                next_states[j].progress_ticks = ticks_per_tile_ - 1; // Backpressure wait
            }
            next_states[j].last_serviced_dir = conveyors_[j].last_serviced_dir;
        } else {
            // Either j was empty, or its item moved out and no new item arrived
            next_states[j].has_item = false;
            next_states[j].item_id.clear();
            next_states[j].progress_ticks = 0;
            next_states[j].last_serviced_dir = conveyors_[j].last_serviced_dir;
        }
    }

    // Commit next_state
    for (size_t i = 0; i < n; ++i) {
        conveyors_[i].has_item = next_states[i].has_item;
        conveyors_[i].item_id = next_states[i].item_id;
        conveyors_[i].progress_ticks = next_states[i].progress_ticks;
        conveyors_[i].last_serviced_dir = next_states[i].last_serviced_dir;
    }
}

} // namespace slop
