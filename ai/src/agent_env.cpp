#include "ai/agent_env.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace slop::ai {

namespace {

constexpr float kItemScale = 1000.0f;   // core item counts
constexpr float kIncomeScale = 100.0f;  // net change over the income window
constexpr float kUnitScale = 50.0f;     // unit counts and caps (hard cap)
constexpr float kBuildingScale = 50.0f; // building counts per type
constexpr float kScoreScale = 10000.0f; // net-worth score (points)

[[nodiscard]] constexpr uint8_t enemy_of(uint8_t p) noexcept { return p == 1 ? 2 : 1; }

[[nodiscard]] float hp_fraction(uint32_t hp, uint32_t max_hp) noexcept {
    return max_hp == 0 ? 0.0f : static_cast<float>(hp) / static_cast<float>(max_hp);
}

/// 2D inclusive prefix sums over a W x H grid: P[(y+1)*(W+1) + (x+1)].
template <typename Pred>
void build_prefix(std::vector<int32_t>& p, uint32_t w, uint32_t h, Pred&& pred) {
    p.assign(static_cast<size_t>(w + 1) * (h + 1), 0);
    for (uint32_t y = 0; y < h; ++y) {
        int32_t row = 0;
        for (uint32_t x = 0; x < w; ++x) {
            row += pred(static_cast<int32_t>(x), static_cast<int32_t>(y)) ? 1 : 0;
            p[(y + 1) * (w + 1) + (x + 1)] = p[y * (w + 1) + (x + 1)] + row;
        }
    }
}

[[nodiscard]] int32_t rect_sum(const std::vector<int32_t>& p, uint32_t w, int32_t x, int32_t y,
                               int32_t rw, int32_t rh) noexcept {
    const size_t stride = w + 1;
    const size_t x0 = static_cast<size_t>(x), y0 = static_cast<size_t>(y);
    const size_t x1 = x0 + static_cast<size_t>(rw), y1 = y0 + static_cast<size_t>(rh);
    return p[y1 * stride + x1] - p[y0 * stride + x1] - p[y1 * stride + x0] + p[y0 * stride + x0];
}

} // namespace

AgentEnv::AgentEnv(GameConfig config, uint64_t seed) : config_(std::move(config)) {
    build_spec();
    for (auto& c : commands_) c.reserve(spec_.max_actions_per_step);
    reset(seed);
}

void AgentEnv::build_spec() {
    AgentSpec& s = spec_;
    s.map_width = config_.simulation.width_tiles;
    s.map_height = config_.simulation.height_tiles;
    if (s.map_width > 256 || s.map_height > 256) {
        throw std::invalid_argument("AgentEnv: map larger than 256x256 does not fit uint8 action coordinates");
    }
    s.num_building_types = static_cast<uint32_t>(config_.buildings.size());
    s.num_recipes = static_cast<uint32_t>(config_.recipes.size());
    s.num_unit_types = static_cast<uint32_t>(config_.units.size());
    s.num_items = static_cast<uint32_t>(config_.items.size());
    s.spatial_channels = channel::building_type_base + s.num_building_types;
    s.dense_size = kDenseSize;
    s.num_action_types = static_cast<uint32_t>(ActionType::count);
    s.max_actions_per_step = config_.simulation.max_actions_per_step;
    s.action_interval_ticks = config_.simulation.action_interval_ticks;
    s.max_match_ticks = config_.simulation.max_match_ticks;
    s.param_size = std::max({s.num_building_types, 4u, s.num_recipes, s.num_unit_types});
    if (s.param_size > 256) {
        throw std::invalid_argument("AgentEnv: more than 256 types do not fit the uint8 action param");
    }

    // Dense layout must fit (see encode_dense)
    const uint32_t dense_needed = 3 + 2 * s.num_items + 4 + 2 * s.num_building_types + 3;
    if (dense_needed > kDenseSize) {
        throw std::invalid_argument("AgentEnv: dense feature layout needs " + std::to_string(dense_needed) +
                                    " > " + std::to_string(kDenseSize) + " floats");
    }

    const uint32_t hw = s.map_width * s.map_height;
    uint32_t off = 0;
    s.mask_action_type = off;  off += s.num_action_types;
    s.mask_build = off;        off += s.num_building_types * hw;
    s.mask_conveyor = off;     off += hw;
    s.mask_demolish = off;     off += hw;
    s.mask_recipe_tile = off;  off += hw;
    s.mask_recipe_param = off; off += s.num_recipes;
    s.mask_produce_tile = off; off += hw;
    s.mask_unit_param = off;   off += s.num_unit_types;
    s.mask_rally = off;        off += hw;
    s.mask_size = off;
}

void AgentEnv::reset(uint64_t seed) {
    sim_ = std::make_unique<Simulation>(config_, seed);
    last_step_ = AgentStepInfo{};
    recorder_.stop();
    has_replay_ = false;
    for (auto& h : history_) h.assign(kIncomeWindowTicks + 1, std::array<uint32_t, kMaxItemTypes>{});
    history_head_ = 0;
    history_len_ = 0;
    record_history();
}

void AgentEnv::record_history() {
    history_head_ = (history_len_ == 0) ? 0 : (history_head_ + 1) % (kIncomeWindowTicks + 1);
    history_len_ = std::min(history_len_ + 1, kIncomeWindowTicks + 1);
    for (uint8_t p = 1; p <= 2; ++p) {
        const Building* core = sim_->buildings().get_core(p);
        history_[p][history_head_] = core ? core->inventory.counts() : std::array<uint32_t, kMaxItemTypes>{};
    }
}

void AgentEnv::start_recording(ReplayPlayer p1, ReplayPlayer p2) {
    recorder_.begin(*sim_, config_, std::move(p1), std::move(p2));
    has_replay_ = true;
}

bool AgentEnv::decode(uint8_t player_id, const AgentAction& a, PlayerCommand& out) const {
    if (a.action_type >= static_cast<uint8_t>(ActionType::count) || a.action_type == 0) return false;
    if (a.tile_x >= spec_.map_width || a.tile_y >= spec_.map_height) return false;

    const EgoFrame f = frame(player_id);
    const Vec2i ego{a.tile_x, a.tile_y};
    out = PlayerCommand{};

    switch (static_cast<ActionType>(a.action_type)) {
        case ActionType::build: {
            const BuildingTypeId type = BuildingTypeId::from_index(a.param);
            const BuildingConfig* cfg = config_.building(type);
            if (cfg == nullptr || cfg->kind == BuildingKind::conveyor || cfg->placement_rules.pre_placed_only) return false;
            out.type = CommandType::build;
            out.building_type = type;
            out.pos = f.footprint(ego, cfg->width_tiles, cfg->height_tiles);
            return true;
        }
        case ActionType::build_conveyor:
            if (a.param > 3) return false;
            out.type = CommandType::build_conveyor;
            out.pos = f.tile(ego);
            out.direction = f.direction(static_cast<Direction>(a.param));
            return true;
        case ActionType::demolish:
            out.type = CommandType::demolish;
            out.pos = f.tile(ego);
            return true;
        case ActionType::set_recipe:
            if (a.param >= spec_.num_recipes) return false;
            out.type = CommandType::set_recipe;
            out.pos = f.tile(ego);
            out.recipe = RecipeId::from_index(a.param);
            return true;
        case ActionType::produce_unit:
            if (a.param >= spec_.num_unit_types) return false;
            out.type = CommandType::produce_unit;
            out.pos = f.tile(ego);
            out.unit_type = UnitTypeId::from_index(a.param);
            return true;
        case ActionType::set_rally:
            out.type = CommandType::set_rally_point;
            out.pos = f.tile(ego);
            return true;
        default:
            return false;
    }
}

bool AgentEnv::step(std::span<const AgentAction> p1, std::span<const AgentAction> p2) {
    last_step_ = AgentStepInfo{};
    if (sim_->is_finished()) return false;

    const std::array<std::span<const AgentAction>, 3> in{std::span<const AgentAction>{}, p1, p2};
    for (uint8_t p = 1; p <= 2; ++p) {
        commands_[p].clear();
        for (size_t i = 0; i < in[p].size(); ++i) {
            const AgentAction& a = in[p][i];
            if (a.action_type == static_cast<uint8_t>(ActionType::noop)) continue;
            PlayerCommand cmd;
            if (i >= spec_.max_actions_per_step || !decode(p, a, cmd)) {
                ++last_step_.rejected[p];
                continue;
            }
            commands_[p].push_back(cmd);
        }
    }

    recorder_.record_commands(sim_->current_tick(), commands_[1], commands_[2]);
    StepStats st = sim_->step(commands_[1], commands_[2]);
    recorder_.after_step(*sim_);
    last_step_.rejected[1] += st.rejected_commands_p1;
    last_step_.rejected[2] += st.rejected_commands_p2;
    last_step_.ticks_advanced = 1;
    record_history();

    static const std::vector<PlayerCommand> kNone;
    while (last_step_.ticks_advanced < spec_.action_interval_ticks && !sim_->is_finished()) {
        sim_->step(kNone, kNone);
        recorder_.after_step(*sim_);
        ++last_step_.ticks_advanced;
        record_history();
    }
    return !sim_->is_finished();
}

// ---------------------------------------------------------------------------
// Observation
// ---------------------------------------------------------------------------

void AgentEnv::observe(uint8_t player_id, float* spatial, float* dense) const {
    const uint32_t W = spec_.map_width, H = spec_.map_height;
    const size_t plane = static_cast<size_t>(W) * H;
    const EgoFrame f = frame(player_id);
    const Map& map = sim_->map();
    const BuildingSystem& bs = sim_->buildings();
    const UnitSystem& us = sim_->units();

    std::fill(spatial, spatial + plane * spec_.spatial_channels, 0.0f);
    auto at = [&](uint32_t ch, Vec2i world) -> float& {
        return spatial[ch * plane + f.ego_index_of_world(world)];
    };

    // Terrain and ore
    for (int32_t y = 0; y < static_cast<int32_t>(H); ++y) {
        for (int32_t x = 0; x < static_cast<int32_t>(W); ++x) {
            switch (map.at(x, y).type) {
                case TileType::rock_obstacle: at(channel::terrain, {x, y}) = 1.0f; break;
                case TileType::ore_iron:      at(channel::ore_iron, {x, y}) = 1.0f; break;
                case TileType::ore_copper:    at(channel::ore_copper, {x, y}) = 1.0f; break;
                default: break;
            }
        }
    }

    // Buildings: ownership + per-type channels (signed by owner)
    bs.pool().for_each([&](Handle, const Building& b) {
        const bool own = (b.owner_player_id == player_id);
        const float hp = hp_fraction(b.current_health, b.max_health);
        const uint32_t own_ch = own ? channel::friendly_buildings : channel::enemy_buildings;
        const uint32_t type_ch = channel::building_type_base + static_cast<uint32_t>(b.type.index());
        for (uint32_t dy = 0; dy < b.height; ++dy) {
            for (uint32_t dx = 0; dx < b.width; ++dx) {
                const Vec2i t = b.top_left + Vec2i{static_cast<int32_t>(dx), static_cast<int32_t>(dy)};
                if (!map.in_bounds(t)) continue;
                at(own_ch, t) = hp;
                if (type_ch < spec_.spatial_channels) at(type_ch, t) = own ? hp : -hp;
            }
        }
    });

    // Own conveyor directions (in the ego frame)
    for (const ConveyorTile& c : sim_->conveyors().conveyors()) {
        const Building* b = bs.get_building_at(c.pos);
        if (b == nullptr || b->owner_player_id != player_id) continue;
        const Vec2i v = direction_to_vec(f.direction(c.direction));
        at(channel::conveyor_flow_x, c.pos) = static_cast<float>(v.x);
        at(channel::conveyor_flow_y, c.pos) = static_cast<float>(v.y);
    }

    // Unit density (sum of observation weights, clipped to 1)
    us.pool().for_each([&](Handle, const Unit& u) {
        const Vec2i t = us.tile_of(u.pos, player_id); // edge rounding in the observer's frame
        if (!map.in_bounds(t)) return;
        const UnitConfig* cfg = config_.unit(u.type);
        float& cell = at(u.owner_player_id == player_id ? channel::friendly_units : channel::enemy_units, t);
        cell = std::min(1.0f, cell + (cfg ? cfg->observation_weight : 1.0f));
    });

    // Active shield domes: +1 own, -1 enemy (summed, clipped)
    const int64_t T = us.tile_size().raw;
    bs.pool().for_each([&](Handle, const Building& b) {
        if (b.kind != BuildingKind::shield || b.state != BuildingState::active || b.shield_collapsed ||
            b.current_health == 0) {
            return;
        }
        const Fixed r = sim_->combat().shield_radius(b.type);
        const int64_t r2 = static_cast<int64_t>(r.raw) * r.raw;
        const FixedVec2 c = us.building_center(b);
        const int32_t rt = static_cast<int32_t>(r.raw / T) + 1;
        const Vec2i ct = us.tile_of(c, player_id);
        const float sign = (b.owner_player_id == player_id) ? 1.0f : -1.0f;
        for (int32_t y = ct.y - rt; y <= ct.y + rt; ++y) {
            for (int32_t x = ct.x - rt; x <= ct.x + rt; ++x) {
                if (!map.in_bounds(x, y)) continue;
                if ((us.tile_center({x, y}) - c).length_sq_raw() > r2) continue;
                float& cell = at(channel::shield_coverage, {x, y});
                cell = std::clamp(cell + sign, -1.0f, 1.0f);
            }
        }
    });

    encode_dense(player_id, dense);
}

void AgentEnv::encode_dense(uint8_t player_id, float* d) const {
    std::fill(d, d + spec_.dense_size, 0.0f);
    const uint8_t enemy = enemy_of(player_id);
    const BuildingSystem& bs = sim_->buildings();
    const UnitSystem& us = sim_->units();
    const Building* own_core = bs.get_core(player_id);
    const Building* enemy_core = bs.get_core(enemy);
    const uint32_t I = spec_.num_items, B = spec_.num_building_types;

    size_t i = 0;
    d[i++] = static_cast<float>(sim_->current_tick()) / static_cast<float>(std::max(1u, spec_.max_match_ticks));
    d[i++] = own_core ? hp_fraction(own_core->current_health, own_core->max_health) : 0.0f;
    d[i++] = enemy_core ? hp_fraction(enemy_core->current_health, enemy_core->max_health) : 0.0f;

    // Core stock per item
    for (uint32_t k = 0; k < I; ++k) {
        d[i++] = own_core ? static_cast<float>(own_core->inventory.get_count(ItemId::from_index(k))) / kItemScale : 0.0f;
    }
    // Net change of core stock over the last kIncomeWindowTicks ticks (or since reset)
    const uint32_t oldest = (history_head_ + (kIncomeWindowTicks + 1) - (history_len_ - 1)) % (kIncomeWindowTicks + 1);
    for (uint32_t k = 0; k < I; ++k) {
        const int64_t now = history_[player_id][history_head_][k];
        const int64_t then = history_[player_id][oldest][k];
        d[i++] = static_cast<float>(now - then) / kIncomeScale;
    }

    // Army
    const uint32_t own_units = us.unit_count(player_id);
    const uint32_t cap = us.unit_cap(player_id);
    d[i++] = cap ? static_cast<float>(own_units) / static_cast<float>(cap) : 1.0f;
    d[i++] = static_cast<float>(cap) / kUnitScale;
    d[i++] = static_cast<float>(own_units) / kUnitScale;
    d[i++] = static_cast<float>(us.unit_count(enemy)) / kUnitScale;

    // Building counts per type: own, then enemy
    const size_t own_base = i, enemy_base = i + B;
    bs.pool().for_each([&](Handle, const Building& b) {
        if (b.type.index() >= B) return;
        const size_t base = (b.owner_player_id == player_id) ? own_base : enemy_base;
        d[base + b.type.index()] += 1.0f / kBuildingScale;
    });
    i += 2 * B;

    // Scores and command feedback
    d[i++] = static_cast<float>(sim_->player_score_milli(player_id)) / (1000.0f * kScoreScale);
    d[i++] = static_cast<float>(sim_->player_score_milli(enemy)) / (1000.0f * kScoreScale);
    d[i++] = static_cast<float>(last_step_.rejected[player_id]) /
             static_cast<float>(std::max(1u, spec_.max_actions_per_step));
}

// ---------------------------------------------------------------------------
// Action mask
// ---------------------------------------------------------------------------

void AgentEnv::action_mask(uint8_t player_id, uint8_t* mask) const {
    std::memset(mask, 0, spec_.mask_size);
    const uint32_t W = spec_.map_width, H = spec_.map_height;
    const EgoFrame f = frame(player_id);
    const Map& map = sim_->map();
    const BuildingSystem& bs = sim_->buildings();
    const UnitSystem& us = sim_->units();
    const Building* core = bs.get_core(player_id);
    if (core == nullptr || sim_->is_finished()) {
        mask[spec_.mask_action_type + static_cast<uint32_t>(ActionType::noop)] = 1;
        return;
    }

    auto affordable = [&](const std::vector<ItemCost>& cost) {
        return std::all_of(cost.begin(), cost.end(),
                           [&](const ItemCost& c) { return core->inventory.get_count(c.item) >= c.count; });
    };

    // Tiles covered by any unit hitbox (bounding box: conservative vs the exact circle test)
    std::vector<uint8_t> unit_cover(static_cast<size_t>(W) * H, 0);
    us.pool().for_each([&](Handle, const Unit& u) {
        // Bounding box tiles, edge rounding in the observer's frame
        const FixedVec2 lo{u.pos.x - u.radius, u.pos.y - u.radius};
        const FixedVec2 hi{u.pos.x + u.radius, u.pos.y + u.radius};
        const Vec2i a = us.tile_of(lo, player_id), b = us.tile_of(hi, player_id);
        const int32_t x0 = std::min(a.x, b.x), x1 = std::max(a.x, b.x);
        const int32_t y0 = std::min(a.y, b.y), y1 = std::max(a.y, b.y);
        for (int32_t y = std::max(0, y0); y <= std::min<int32_t>(H - 1, y1); ++y)
            for (int32_t x = std::max(0, x0); x <= std::min<int32_t>(W - 1, x1); ++x)
                unit_cover[static_cast<size_t>(y) * W + static_cast<size_t>(x)] = 1;
    });

    build_prefix(prefix_blocked_, W, H, [&](int32_t x, int32_t y) {
        const Tile& t = map.at(x, y);
        return t.type == TileType::rock_obstacle || t.building_id != 0;
    });
    build_prefix(prefix_ore_, W, H, [&](int32_t x, int32_t y) { return map.at(x, y).is_ore(); });
    build_prefix(prefix_units_, W, H, [&](int32_t x, int32_t y) {
        return unit_cover[static_cast<size_t>(y) * W + static_cast<size_t>(x)] != 0;
    });

    const bool below_limit = bs.count_player_buildings(player_id) < 500u;
    const size_t hw = static_cast<size_t>(W) * H;

    // Build: per type, valid footprint top-left corners
    bool any_build = false;
    for (uint32_t b = 0; b < spec_.num_building_types && below_limit; ++b) {
        const BuildingConfig& cfg = config_.buildings[b];
        if (cfg.kind == BuildingKind::conveyor || cfg.placement_rules.pre_placed_only || !affordable(cfg.cost)) continue;
        const int32_t bw = static_cast<int32_t>(cfg.width_tiles), bh = static_cast<int32_t>(cfg.height_tiles);
        uint8_t* plane = mask + spec_.mask_build + b * hw;
        for (int32_t y = 0; y + bh <= static_cast<int32_t>(H); ++y) {
            for (int32_t x = 0; x + bw <= static_cast<int32_t>(W); ++x) {
                if (rect_sum(prefix_blocked_, W, x, y, bw, bh) != 0) continue;
                if (rect_sum(prefix_units_, W, x, y, bw, bh) != 0) continue;
                if (cfg.placement_rules.requires_ore && rect_sum(prefix_ore_, W, x, y, bw, bh) == 0) continue;
                const Vec2i e = f.footprint({x, y}, cfg.width_tiles, cfg.height_tiles);
                plane[static_cast<size_t>(e.y) * W + static_cast<size_t>(e.x)] = 1;
                any_build = true;
            }
        }
    }

    // Conveyor: any free non-rock tile (units may stand on it)
    bool any_conveyor = false;
    const BuildingConfig* conv_cfg = config_.building(config_.first_building_of_kind(BuildingKind::conveyor));
    if (conv_cfg != nullptr && below_limit && affordable(conv_cfg->cost)) {
        for (int32_t y = 0; y < static_cast<int32_t>(H); ++y) {
            for (int32_t x = 0; x < static_cast<int32_t>(W); ++x) {
                const Tile& t = map.at(x, y);
                if (t.type == TileType::rock_obstacle || t.building_id != 0) continue;
                mask[spec_.mask_conveyor + f.ego_index_of_world({x, y})] = 1;
                any_conveyor = true;
            }
        }
    }

    // Per-building tile masks: demolish, recipe, produce
    bool any_demolish = false, any_recipe_tile = false, any_produce_tile = false;
    bs.pool().for_each([&](Handle, const Building& b) {
        if (b.owner_player_id != player_id) return;
        const bool demolish = b.kind != BuildingKind::core;
        const bool recipe = b.kind == BuildingKind::resource_factory;
        const bool produce = b.kind == BuildingKind::unit_factory && b.state == BuildingState::active &&
                             !b.queued_unit.is_valid();
        any_demolish |= demolish;
        any_recipe_tile |= recipe;
        any_produce_tile |= produce;
        for (uint32_t dy = 0; dy < b.height; ++dy) {
            for (uint32_t dx = 0; dx < b.width; ++dx) {
                const Vec2i t = b.top_left + Vec2i{static_cast<int32_t>(dx), static_cast<int32_t>(dy)};
                if (!map.in_bounds(t)) continue;
                const size_t idx = f.ego_index_of_world(t);
                if (demolish) mask[spec_.mask_demolish + idx] = 1;
                if (recipe) mask[spec_.mask_recipe_tile + idx] = 1;
                if (produce) mask[spec_.mask_produce_tile + idx] = 1;
            }
        }
    });

    bool any_recipe = false;
    for (uint32_t r = 0; r < spec_.num_recipes; ++r) {
        const BuildingConfig* rb = config_.building(config_.recipes[r].building);
        if (rb != nullptr && rb->kind == BuildingKind::resource_factory) {
            mask[spec_.mask_recipe_param + r] = 1;
            any_recipe = true;
        }
    }
    bool any_unit = false;
    for (uint32_t u = 0; u < spec_.num_unit_types; ++u) {
        if (affordable(config_.units[u].cost)) {
            mask[spec_.mask_unit_param + u] = 1;
            any_unit = true;
        }
    }

    // Rally: any non-rock tile
    for (int32_t y = 0; y < static_cast<int32_t>(H); ++y)
        for (int32_t x = 0; x < static_cast<int32_t>(W); ++x)
            if (map.at(x, y).type != TileType::rock_obstacle)
                mask[spec_.mask_rally + f.ego_index_of_world({x, y})] = 1;

    uint8_t* types = mask + spec_.mask_action_type;
    types[static_cast<uint32_t>(ActionType::noop)] = 1;
    types[static_cast<uint32_t>(ActionType::build)] = any_build;
    types[static_cast<uint32_t>(ActionType::build_conveyor)] = any_conveyor;
    types[static_cast<uint32_t>(ActionType::demolish)] = any_demolish;
    types[static_cast<uint32_t>(ActionType::set_recipe)] = any_recipe_tile && any_recipe;
    types[static_cast<uint32_t>(ActionType::produce_unit)] = any_produce_tile && any_unit;
    types[static_cast<uint32_t>(ActionType::set_rally)] = 1;
}

} // namespace slop::ai
