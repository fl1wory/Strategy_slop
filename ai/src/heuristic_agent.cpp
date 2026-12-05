#include "ai/heuristic_agent.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <stdexcept>

namespace slop::ai {

// ===========================================================================
// Config
// ===========================================================================

HeuristicConfig HeuristicConfig::from_json(const std::string& text) {
    using json = nlohmann::json;
    json j;
    try {
        j = json::parse(text);
    } catch (const json::parse_error& e) {
        throw std::invalid_argument(std::string("heuristic config: invalid JSON: ") + e.what());
    }
    auto section = [&](const char* name) -> const json& {
        if (!j.contains(name) || !j[name].is_object()) {
            throw std::invalid_argument(std::string("heuristic config: missing object '") + name + "'");
        }
        return j[name];
    };
    auto uint_field = [](const json& o, const char* k, uint32_t min) {
        if (!o.contains(k) || !o[k].is_number_integer() || o[k].get<int64_t>() < static_cast<int64_t>(min)) {
            throw std::invalid_argument(std::string("heuristic config: '") + k + "' must be an integer >= " + std::to_string(min));
        }
        return o[k].get<uint32_t>();
    };
    auto num_field = [](const json& o, const char* k, double min, double max) {
        if (!o.contains(k) || !o[k].is_number() || o[k].get<double>() < min || o[k].get<double>() > max) {
            throw std::invalid_argument(std::string("heuristic config: '") + k + "' out of range");
        }
        return o[k].get<double>();
    };

    HeuristicConfig c;
    if (!j.contains("agent_name") || !j["agent_name"].is_string()) throw std::invalid_argument("heuristic config: missing 'agent_name'");
    if (!j.contains("version") || !j["version"].is_string()) throw std::invalid_argument("heuristic config: missing 'version'");
    c.agent_name = j["agent_name"].get<std::string>();
    c.version = j["version"].get<std::string>();

    const json& e = section("economic_thresholds");
    c.min_drills_per_ore_patch = uint_field(e, "min_drills_per_ore_patch", 1);
    c.reserve_iron_plates_for_defense = uint_field(e, "reserve_iron_plates_for_defense", 0);
    c.reserve_ammo_packs_before_attack = uint_field(e, "reserve_ammo_packs_before_attack", 0);
    c.factory_expansion_trigger_plates = uint_field(e, "factory_expansion_trigger_plates", 0);

    const json& w = section("utility_weights");
    c.weight_economy_expansion = num_field(w, "weight_economy_expansion", 0.0, 1e9);
    c.weight_base_defense = num_field(w, "weight_base_defense", 0.0, 1e9);
    c.weight_army_production = num_field(w, "weight_army_production", 0.0, 1e9);
    c.weight_attack_enemy_core = num_field(w, "weight_attack_enemy_core", 0.0, 1e9);

    const json& b = section("behavior_tree_params");
    c.army_attack_threshold_units = uint_field(b, "army_attack_threshold_units", 1);
    c.army_retreat_health_ratio = num_field(b, "army_retreat_health_ratio", 0.0, 1.0);
    c.scout_to_tank_ratio = num_field(b, "scout_to_tank_ratio", 0.0, 1e9);
    c.turret_density_radius = num_field(b, "turret_density_radius", 1.0, 1e9);
    return c;
}

// ===========================================================================
// Per-act working context: ego-frame view of the world, mask, budget, claims
// ===========================================================================

namespace {

constexpr Vec2i kOffsetP{4, 1};
constexpr Vec2i kOffsetC{4, 3};
constexpr Vec2i kOffsetW{2, 4};
constexpr Vec2i kOffsetA{6, 1};
constexpr std::array<Vec2i, 2> kTurretSlots{{{6, -1}, {6, 3}}};
constexpr std::array<Vec2i, 4> kExpansionSlots{{{0, -2}, {-2, 0}, {2, -2}, {-2, 2}}};
constexpr uint32_t kCircuitsPauseAt = 30;
constexpr uint32_t kCircuitsResumeAt = 15;
constexpr int kMaxPathLength = 70;

constexpr std::array<Vec2i, 4> kNeighbours{{{0, -1}, {1, 0}, {0, 1}, {-1, 0}}};

Direction dir_between(Vec2i from, Vec2i to) {
    const Vec2i d = to - from;
    if (d.x == 1) return Direction::right;
    if (d.x == -1) return Direction::left;
    if (d.y == 1) return Direction::down;
    return Direction::up;
}

bool in_rect(Vec2i p, Vec2i tl, int w, int h) {
    return p.x >= tl.x && p.y >= tl.y && p.x < tl.x + w && p.y < tl.y + h;
}

/// 4-adjacent to the rectangle (outside it).
bool touches_rect(Vec2i p, Vec2i tl, int w, int h) {
    if (in_rect(p, tl, w, h)) return false;
    for (Vec2i n : kNeighbours) {
        if (in_rect(p + n, tl, w, h)) return true;
    }
    return false;
}

} // namespace

class HeuristicAgent::Step {
public:
    Step(const AgentEnv& e, uint8_t player)
        : env(e), spec(e.spec()), cfg(e.config()), f(e.frame(player)), me(player),
          W(static_cast<int>(spec.map_width)), H(static_cast<int>(spec.map_height)) {
        mask.resize(spec.mask_size);
        env.action_mask(me, mask.data());
        const Building* core = env.sim().buildings().get_core(me);
        alive = core != nullptr && !env.sim().is_finished();
        if (!alive) return;
        core_tl = f.footprint(core->top_left, core->width, core->height);
        core_size = static_cast<int>(core->width);
        for (size_t i = 0; i < kMaxItemTypes; ++i) budget[i] = core->inventory.counts()[i];

        spot_p = core_tl + kOffsetP;
        spot_c = core_tl + kOffsetC;
        spot_w = core_tl + kOffsetW;
        spot_a = core_tl + kOffsetA;
        for (size_t i = 0; i < kTurretSlots.size(); ++i) turret_slots[i] = core_tl + kTurretSlots[i];
        for (size_t i = 0; i < kExpansionSlots.size(); ++i) expansion_slots[i] = core_tl + kExpansionSlots[i];

        const size_t n = static_cast<size_t>(W) * H;
        claimed.assign(n, 0);
        reserved.assign(n, 0);
        ring.assign(n, 0);
        exporter.assign(n, 0);
        conveyor.assign(n, 0);
        for (Vec2i t : turret_slots) {
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx)
                    if (in_bounds(t + Vec2i{dx, dy})) reserved[idx(t + Vec2i{dx, dy})] = 1;
        }
        std::vector<Vec2i> factories{spot_p, spot_c, spot_w, spot_a};
        factories.insert(factories.end(), expansion_slots.begin(), expansion_slots.end());
        for (Vec2i s : factories) {
            for (int dy = -1; dy <= 2; ++dy) {
                for (int dx = -1; dx <= 2; ++dx) {
                    const Vec2i t = s + Vec2i{dx, dy};
                    if (!in_bounds(t)) continue;
                    if (dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1) {
                        reserved[idx(t)] = 1;
                        exporter[idx(t)] = kFactoryTag; // future factories export into neighbours
                    } else if (((dx >= 0 && dx <= 1) || (dy >= 0 && dy <= 1)) && !reserved[idx(t)]) {
                        ring[idx(t)] = 1;     // edge-adjacent "port" tiles
                    }
                }
            }
        }
        // Existing exporters and conveyors. Drills are tagged with the ore they mine, so
        // lines and drills of the same ore may touch them (same item, nothing gets mixed).
        line_item.assign(n, 0);
        env.sim().buildings().pool().for_each([&](Handle, const Building& b) {
            uint8_t tag = 0;
            if (b.kind == BuildingKind::resource_factory) tag = kFactoryTag;
            if (b.kind == BuildingKind::drill) {
                ItemId mined{};
                for (uint32_t dy = 0; dy < b.height && !mined.is_valid(); ++dy)
                    for (uint32_t dx = 0; dx < b.width && !mined.is_valid(); ++dx)
                        mined = cfg.ore_item_for(env.sim().map().at(b.top_left + Vec2i{static_cast<int>(dx), static_cast<int>(dy)}).type);
                tag = mined.is_valid() ? static_cast<uint8_t>(kDrillTagBase + mined.value) : kFactoryTag;
            }
            const Vec2i tl = f.footprint(b.top_left, b.width, b.height);
            for (uint32_t dy = 0; dy < b.height; ++dy) {
                for (uint32_t dx = 0; dx < b.width; ++dx) {
                    const Vec2i t = tl + Vec2i{static_cast<int>(dx), static_cast<int>(dy)};
                    if (!in_bounds(t)) continue;
                    if (tag) exporter[idx(t)] = tag;
                    if (b.kind == BuildingKind::conveyor) conveyor[idx(t)] = 1;
                }
            }
        });
    }

    // ---- geometry ----
    [[nodiscard]] bool in_bounds(Vec2i e) const { return e.x >= 0 && e.y >= 0 && e.x < W && e.y < H; }
    [[nodiscard]] size_t idx(Vec2i e) const { return static_cast<size_t>(e.y) * W + static_cast<size_t>(e.x); }
    [[nodiscard]] const Tile& tile(Vec2i e) const { return env.sim().map().at(f.tile(e)); }
    [[nodiscard]] const Building* bld(Vec2i e) const {
        return in_bounds(e) ? env.sim().buildings().get_building_at(f.tile(e)) : nullptr;
    }
    [[nodiscard]] const Building* own(Vec2i e, BuildingKind kind) const {
        const Building* b = bld(e);
        return (b != nullptr && b->owner_player_id == me && b->kind == kind) ? b : nullptr;
    }
    [[nodiscard]] Vec2i ego_tl(const Building& b) const { return f.footprint(b.top_left, b.width, b.height); }
    [[nodiscard]] bool free(Vec2i e) const {
        return in_bounds(e) && tile(e).type != TileType::rock_obstacle && tile(e).building_id == 0 && !claimed[idx(e)];
    }
    [[nodiscard]] Vec2i core_center() const { return core_tl + Vec2i{core_size / 2, core_size / 2}; }

    // ---- economy ----
    [[nodiscard]] uint32_t count(std::string_view item) const {
        const ItemId id = cfg.item_id(item);
        return id.is_valid() ? static_cast<uint32_t>(std::max<int64_t>(0, budget[id.index()])) : 0;
    }
    [[nodiscard]] bool affordable(const std::vector<ItemCost>& cost, uint32_t keep_plates = 0) const {
        const ItemId plate = cfg.item_id("iron_plate");
        for (const ItemCost& c : cost) {
            const int64_t keep = (c.item == plate) ? keep_plates : 0;
            if (budget[c.item.index()] - static_cast<int64_t>(c.count) < keep) return false;
        }
        return true;
    }
    void pay(const std::vector<ItemCost>& cost) {
        for (const ItemCost& c : cost) budget[c.item.index()] -= c.count;
    }

    // ---- actions ----
    [[nodiscard]] bool full() const { return out.size() >= spec.max_actions_per_step; }

    bool build(std::string_view type, Vec2i tl, uint32_t keep_plates = 0) {
        const BuildingTypeId t = cfg.building_type_id(type);
        const BuildingConfig* bc = cfg.building(t);
        if (full() || bc == nullptr || !in_bounds(tl)) return false;
        if (!mask[spec.mask_build + t.index() * static_cast<size_t>(W) * H + idx(tl)]) return false;
        if (!affordable(bc->cost, keep_plates)) return false;
        const int w = static_cast<int>(bc->width_tiles), h = static_cast<int>(bc->height_tiles);
        for (int dy = 0; dy < h; ++dy)
            for (int dx = 0; dx < w; ++dx)
                if (claimed[idx(tl + Vec2i{dx, dy})]) return false;
        for (int dy = 0; dy < h; ++dy)
            for (int dx = 0; dx < w; ++dx) claimed[idx(tl + Vec2i{dx, dy})] = 1;
        pay(bc->cost);
        out.push_back({static_cast<uint8_t>(ActionType::build), static_cast<uint8_t>(tl.x), static_cast<uint8_t>(tl.y),
                       static_cast<uint8_t>(t.index())});
        return true;
    }

    bool conveyor_at(Vec2i e, Direction d) {
        const BuildingConfig* bc = cfg.building(cfg.first_building_of_kind(BuildingKind::conveyor));
        if (full() || bc == nullptr || !in_bounds(e) || claimed[idx(e)]) return false;
        if (!mask[spec.mask_conveyor + idx(e)] || !affordable(bc->cost)) return false;
        claimed[idx(e)] = 1;
        pay(bc->cost);
        out.push_back({static_cast<uint8_t>(ActionType::build_conveyor), static_cast<uint8_t>(e.x),
                       static_cast<uint8_t>(e.y), static_cast<uint8_t>(d)});
        return true;
    }

    bool recipe(Vec2i e, RecipeId r) {
        if (full() || !mask[spec.mask_recipe_tile + idx(e)] || !mask[spec.mask_recipe_param + r.index()]) return false;
        out.push_back({static_cast<uint8_t>(ActionType::set_recipe), static_cast<uint8_t>(e.x), static_cast<uint8_t>(e.y),
                       static_cast<uint8_t>(r.index())});
        return true;
    }

    bool produce(Vec2i e, UnitTypeId u, uint32_t keep_plates) {
        const UnitConfig* uc = cfg.unit(u);
        if (full() || uc == nullptr || !mask[spec.mask_produce_tile + idx(e)] || !affordable(uc->cost, keep_plates)) return false;
        pay(uc->cost);
        out.push_back({static_cast<uint8_t>(ActionType::produce_unit), static_cast<uint8_t>(e.x), static_cast<uint8_t>(e.y),
                       static_cast<uint8_t>(u.index())});
        return true;
    }

    bool rally(Vec2i e) {
        if (full() || !in_bounds(e) || !mask[spec.mask_rally + idx(e)]) return false;
        out.push_back({static_cast<uint8_t>(ActionType::set_rally), static_cast<uint8_t>(e.x), static_cast<uint8_t>(e.y), 0});
        return true;
    }

    const AgentEnv& env;
    const AgentSpec& spec;
    const GameConfig& cfg;
    EgoFrame f;
    uint8_t me;
    int W, H;
    bool alive{false};
    std::vector<uint8_t> mask;
    std::array<int64_t, kMaxItemTypes> budget{};
    std::vector<AgentAction> out;
    Vec2i core_tl{}, spot_p{}, spot_c{}, spot_w{}, spot_a{};
    std::array<Vec2i, kTurretSlots.size()> turret_slots{};
    std::array<Vec2i, kExpansionSlots.size()> expansion_slots{};
    int core_size{4};
    std::vector<uint8_t> claimed, reserved, ring, exporter, conveyor;
    std::vector<uint8_t> line_item; // 1 + ItemId of our planned/built line on that tile, 0 none

    static constexpr uint8_t kFactoryTag = 1;
    static constexpr uint8_t kDrillTagBase = 2; // + ore ItemId

    /// May a conveyor carrying `item` (or a drill mining it) sit next to this exporter tile?
    [[nodiscard]] bool compatible_exporter(Vec2i t, ItemId item) const {
        const uint8_t e = exporter[idx(t)];
        return e == 0 || (e >= kDrillTagBase && item.is_valid() && e == kDrillTagBase + item.value);
    }
};

// ===========================================================================
// Agent
// ===========================================================================

HeuristicAgent::HeuristicAgent(uint8_t player_id, HeuristicConfig config) : player_(player_id), cfg_(std::move(config)) {}

std::vector<AgentAction> HeuristicAgent::act(const AgentEnv& env) {
    Step s(env, player_);
    if (!s.alive) return {};

    // Drop lines that can no longer be completed (a tile was taken by something else).
    std::erase_if(lines_, [&](const Line& l) {
        for (size_t i = 0; i < l.tiles.size(); ++i) {
            const Vec2i t = l.tiles[i];
            if (!s.in_bounds(t) || s.tile(t).type == TileType::rock_obstacle) return true;
            const Building* b = s.bld(t);
            if (b == nullptr) continue;
            if (b->owner_player_id != player_ || b->kind != BuildingKind::conveyor) return true;
            const ConveyorTile* c = env.sim().conveyors().get_conveyor(s.f.tile(t));
            if (c == nullptr || c->direction != s.f.direction(l.dirs[i])) return true;
        }
        return false;
    });
    // Mark planned (not yet built) line tiles so nothing else is placed on them, and tag
    // every line tile with its item.
    for (const Line& l : lines_) {
        for (Vec2i t : l.tiles) {
            if (!s.in_bounds(t)) continue;
            if (s.free(t)) s.claimed[s.idx(t)] = 2;
            s.line_item[s.idx(t)] = static_cast<uint8_t>(1 + l.item.value);
        }
    }

    rally(s);

    // 1. Bootstrap: plate line, wire line, circuit mixer (in this order). Nothing else may
    //    spend resources before both raw lines run, or the bot can starve itself of wire.
    if (!bootstrap_and_economy(s, /*expansion=*/false)) return s.out;

    // 2. Utility-ordered goals.
    const BuildingTypeId turret_t = s.cfg.first_building_of_kind(BuildingKind::turret);
    uint32_t turrets = 0;
    env.sim().buildings().pool().for_each([&](Handle, const Building& b) {
        if (b.owner_player_id == player_ && b.type == turret_t) ++turrets;
    });
    (void)turrets;
    const bool defense_needed = !defense_done_;
    bool economy_below_minimum = false;
    const bool economy_needed = economy_expansion_needed(s, economy_below_minimum);

    struct Goal { double utility; int which; };
    std::array<Goal, 3> goals{{
        {cfg_.weight_base_defense * (defense_needed ? 1.0 : 0.0), 0},
        {cfg_.weight_army_production, 1},
        // Below the minimum number of factory lines the economy outranks everything
        {cfg_.weight_economy_expansion * (economy_below_minimum ? 2.0 : (economy_needed ? 1.0 : 0.0)), 2},
    }};
    std::stable_sort(goals.begin(), goals.end(), [](const Goal& a, const Goal& b) { return a.utility > b.utility; });
    for (const Goal& g : goals) {
        if (s.full()) break;
        if (g.utility <= 0.0) continue;
        if (g.which == 0) defense(s);
        else if (g.which == 1) army(s);
        else {
            bool unused = false;
            economy_expansion(s, unused);
        }
    }
    return s.out;
}

bool HeuristicAgent::bootstrap_and_economy(Step& s, bool /*expansion*/) {
    const ItemId iron = s.cfg.ore_item_iron, copper = s.cfg.ore_item_copper;
    if (!ensure_factory(s, s.spot_p, "resource_factory", "recipe_iron_plate")) return false;
    if (!ensure_drill_line(s, iron, s.spot_p, 1)) return false;
    if (!ensure_factory(s, s.spot_w, "resource_factory", "recipe_copper_wire")) return false;
    if (!ensure_drill_line(s, copper, s.spot_w, 1)) return false;
    // Reserve the wire feeder W -> A now (built later by the defense goal), so expansion
    // drills and lines cannot cut A off from wire.
    const bool feeder_planned = std::any_of(lines_.begin(), lines_.end(),
                                            [&](const Line& l) { return !l.from_drill && l.target == s.spot_a; });
    if (!feeder_planned) {
        if (auto line = plan_path(s, s.spot_w, 2, s.spot_a, s.cfg.item_id("copper_wire"), /*from_drill=*/false)) {
            lines_.push_back(*line);
            for (Vec2i t : line->tiles) {
                if (s.free(t)) s.claimed[s.idx(t)] = 2;
                s.line_item[s.idx(t)] = static_cast<uint8_t>(1 + line->item.value);
            }
        }
    }
    circuits(s);
    return true;
}

void HeuristicAgent::circuits(Step& s) {
    // Circuits are only needed in small amounts; while plentiful, C is switched to a recipe
    // whose inputs never reach it, so it stops eating plates (hysteresis 30 / 15).
    const uint32_t stock = s.count("circuit");
    if (!circuits_paused_ && stock >= kCircuitsPauseAt) circuits_paused_ = true;
    if (circuits_paused_ && stock <= kCircuitsResumeAt) circuits_paused_ = false;
    ensure_factory(s, s.spot_c, "resource_factory", circuits_paused_ ? "recipe_iron_plate" : "recipe_circuit");
}

bool HeuristicAgent::economy_expansion_needed(Step& s, bool& below_minimum) const {
    // Factory lines per ore type: the base P / W plus started expansions
    uint32_t iron = 1, copper = 1;
    bool unfinished = false;
    for (const auto& [slot, ore] : expansions_) {
        (ore == s.cfg.ore_item_iron ? iron : copper) += 1;
        bool complete = s.own(slot, BuildingKind::resource_factory) != nullptr;
        for (const Line& l : lines_) {
            if (l.target == slot) {
                for (Vec2i t : l.tiles) complete = complete && s.bld(t) != nullptr;
            }
        }
        unfinished = unfinished || !complete;
    }
    below_minimum = iron < cfg_.min_drills_per_ore_patch || copper < cfg_.min_drills_per_ore_patch;
    const bool slots_left = expansions_.size() < s.expansion_slots.size();
    return unfinished || (slots_left && (below_minimum || s.count("iron_plate") >= cfg_.factory_expansion_trigger_plates));
}

bool HeuristicAgent::economy_expansion(Step& s, bool& needed) {
    // Keep building started expansions
    bool all_complete = true;
    for (const auto& [slot, ore] : expansions_) {
        const char* recipe = (ore == s.cfg.ore_item_iron) ? "recipe_iron_plate" : "recipe_copper_wire";
        if (!ensure_factory(s, slot, "resource_factory", recipe)) { all_complete = false; continue; }
        if (!ensure_drill_line(s, ore, slot, 1)) all_complete = false;
    }
    bool below = false;
    needed = economy_expansion_needed(s, below);
    if (!all_complete || !needed || s.full()) return all_complete;

    // Start the next one: plates are the usual bottleneck, so iron unless wire is scarcer
    uint32_t iron = 1, copper = 1;
    for (const auto& e : expansions_) (e.second == s.cfg.ore_item_iron ? iron : copper) += 1;
    ItemId ore = s.cfg.ore_item_iron;
    if (copper < cfg_.min_drills_per_ore_patch && iron >= cfg_.min_drills_per_ore_patch) ore = s.cfg.ore_item_copper;
    else if (iron >= cfg_.min_drills_per_ore_patch && s.count("copper_wire") < s.count("iron_plate")) ore = s.cfg.ore_item_copper;

    // Commit to the free slot that admits the shortest drill line
    std::optional<Vec2i> best_slot;
    size_t best_len = SIZE_MAX;
    for (Vec2i slot : s.expansion_slots) {
        const bool used = std::any_of(expansions_.begin(), expansions_.end(), [&](const auto& e) { return e.first == slot; });
        if (used || s.bld(slot) != nullptr) continue;
        if (auto line = plan_drill_line(s, ore, slot); line && line->tiles.size() < best_len) {
            best_len = line->tiles.size();
            best_slot = slot;
        }
    }
    if (!best_slot) return all_complete;
    expansions_.emplace_back(*best_slot, ore);
    const char* recipe = (ore == s.cfg.ore_item_iron) ? "recipe_iron_plate" : "recipe_copper_wire";
    ensure_factory(s, *best_slot, "resource_factory", recipe);
    return false;
}

bool HeuristicAgent::ensure_factory(Step& s, Vec2i spot, const char* building, const char* recipe_name) {
    const RecipeId recipe = s.cfg.recipe_id(recipe_name);
    if (const Building* b = s.own(spot, BuildingKind::resource_factory); b != nullptr && s.ego_tl(*b) == spot) {
        if (b->active_recipe != recipe) s.recipe(spot, recipe);
        return true;
    }
    if (s.bld(spot) == nullptr) s.build(building, spot);
    return false;
}

bool HeuristicAgent::build_line(Step& s, Line& line) {
    bool complete = true;
    if (line.from_drill) {
        const Building* d = s.own(line.source, BuildingKind::drill);
        if (d == nullptr) {
            complete = false;
            s.build("drill", line.source);
        }
    }
    for (size_t i = 0; i < line.tiles.size(); ++i) {
        if (s.bld(line.tiles[i]) != nullptr) continue;
        complete = false;
        if (s.claimed[s.idx(line.tiles[i])] == 2) s.claimed[s.idx(line.tiles[i])] = 0; // our own plan
        s.conveyor_at(line.tiles[i], line.dirs[i]);
    }
    return complete;
}

bool HeuristicAgent::ensure_drill_line(Step& s, ItemId ore, Vec2i factory_spot, uint32_t wanted_lines) {
    if (!ore.is_valid()) return true;
    uint32_t have = 0;
    bool all_complete = true;
    for (Line& l : lines_) {
        if (!l.from_drill || l.target != factory_spot || l.item != ore) continue;
        ++have;
        if (!build_line(s, l)) all_complete = false;
    }
    if (!all_complete) return false;
    if (have >= wanted_lines) return true;
    if (s.full()) return false;
    if (auto line = plan_drill_line(s, ore, factory_spot)) {
        lines_.push_back(*line);
        build_line(s, lines_.back());
    }
    return false;
}

bool HeuristicAgent::ensure_feeder_line(Step& s) {
    const ItemId wire = s.cfg.item_id("copper_wire");
    for (Line& l : lines_) {
        if (!l.from_drill && l.target == s.spot_a) return build_line(s, l);
    }
    if (s.full() || !s.own(s.spot_w, BuildingKind::resource_factory)) return false;
    if (auto line = plan_path(s, s.spot_w, 2, s.spot_a, wire, /*from_drill=*/false)) {
        lines_.push_back(*line);
        build_line(s, lines_.back());
    }
    return false;
}

std::optional<HeuristicAgent::Line> HeuristicAgent::plan_drill_line(Step& s, ItemId ore, Vec2i factory_spot) {
    const BuildingTypeId drill_t = s.cfg.building_type_id("drill");
    if (!drill_t.is_valid()) return std::nullopt;
    const size_t plane = s.spec.mask_build + drill_t.index() * static_cast<size_t>(s.W) * s.H;

    struct Cand { int score; Vec2i tl; };
    std::vector<Cand> cands;
    const Vec2i target_center = factory_spot + Vec2i{1, 1};
    for (int y = 0; y + 1 < s.H; ++y) {
        for (int x = 0; x + 1 < s.W; ++x) {
            const Vec2i tl{x, y};
            if (!s.mask[plane + s.idx(tl)]) continue;
            int good = 0, bad = 0;
            bool blocked = false;
            for (int dy = 0; dy < 2 && !blocked; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const Vec2i t = tl + Vec2i{dx, dy};
                    if (s.claimed[s.idx(t)] || s.reserved[s.idx(t)] || s.ring[s.idx(t)]) { blocked = true; break; }
                    const ItemId mined = s.cfg.ore_item_for(s.tile(t).type);
                    if (mined == ore) ++good; else if (mined.is_valid()) ++bad;
                }
            }
            if (blocked || bad > 0 || good < 2) continue;
            // The drill must not touch other exporters or existing conveyors (it would feed them).
            bool touches = false;
            for (int dy = -1; dy <= 2 && !touches; ++dy) {
                for (int dx = -1; dx <= 2; ++dx) {
                    const Vec2i t = tl + Vec2i{dx, dy};
                    if (!s.in_bounds(t) || in_rect(t, tl, 2, 2)) continue;
                    if (!touches_rect(t, tl, 2, 2)) continue;
                    const size_t ti = s.idx(t);
                    const bool same_line = s.line_item[ti] == 1 + ore.value;
                    const bool foreign_conveyor = (s.conveyor[ti] || s.claimed[ti] == 2) && !same_line;
                    if (!s.compatible_exporter(t, ore) || foreign_conveyor || s.ring[ti]) {
                        touches = true;
                        break;
                    }
                }
            }
            if (touches) continue;
            const int dist = std::abs(x + 1 - target_center.x) + std::abs(y + 1 - target_center.y);
            cands.push_back({good * 1000 - dist, tl});
        }
    }
    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
    for (size_t i = 0; i < cands.size() && i < 16; ++i) {
        if (auto line = plan_path(s, cands[i].tl, 2, factory_spot, ore, /*from_drill=*/true)) return line;
    }
    return std::nullopt;
}

std::optional<HeuristicAgent::Line> HeuristicAgent::plan_path(Step& s, Vec2i src, uint32_t src_size, Vec2i dst, ItemId item,
                                                              bool from_drill) {
    const int ss = static_cast<int>(src_size);
    // A path tile may only touch exporters that are its own source (anywhere along the
    // line) or its target (last tile only, pointing into it).
    auto exporter_neighbour = [&](Vec2i t, bool allow_target) {
        for (Vec2i n : kNeighbours) {
            const Vec2i q = t + n;
            if (!s.in_bounds(q) || s.compatible_exporter(q, item)) continue;
            if (in_rect(q, src, ss, ss)) continue;
            if (allow_target && in_rect(q, dst, 2, 2)) continue;
            return true;
        }
        return false;
    };
    auto passable = [&](Vec2i t) {
        return s.free(t) && !s.reserved[s.idx(t)] && s.mask[s.spec.mask_conveyor + s.idx(t)];
    };
    auto is_goal = [&](Vec2i t) { return touches_rect(t, dst, 2, 2) && !exporter_neighbour(t, true); };

    std::vector<int32_t> prev(static_cast<size_t>(s.W) * s.H, -2);
    std::deque<Vec2i> q;
    for (int dy = -1; dy <= ss; ++dy) {
        for (int dx = -1; dx <= ss; ++dx) {
            const Vec2i t = src + Vec2i{dx, dy};
            if (!touches_rect(t, src, ss, ss) || !s.in_bounds(t) || !passable(t)) continue;
            if (s.ring[s.idx(t)] && !is_goal(t) && !(from_drill ? false : touches_rect(t, src, ss, ss))) continue;
            if (!is_goal(t) && exporter_neighbour(t, false)) continue;
            prev[s.idx(t)] = -1;
            q.push_back(t);
        }
    }
    std::optional<Vec2i> goal;
    while (!q.empty() && !goal) {
        const Vec2i t = q.front();
        q.pop_front();
        if (is_goal(t)) { goal = t; break; }
        for (Vec2i n : kNeighbours) {
            const Vec2i u = t + n;
            if (!s.in_bounds(u) || prev[s.idx(u)] != -2 || !passable(u)) continue;
            const bool goal_u = is_goal(u);
            if (!goal_u) {
                if (exporter_neighbour(u, false) || touches_rect(u, dst, 2, 2)) continue;
                // Keep factory "ports" free for other lines unless this is our own source port
                if (s.ring[s.idx(u)] && !touches_rect(u, src, ss, ss)) continue;
            }
            prev[s.idx(u)] = static_cast<int32_t>(s.idx(t));
            q.push_back(u);
        }
    }
    if (!goal) return std::nullopt;

    Line line;
    line.item = item;
    line.from_drill = from_drill;
    line.source = src;
    line.target = dst;
    for (Vec2i t = *goal;;) {
        line.tiles.push_back(t);
        const int32_t p = prev[s.idx(t)];
        if (p < 0) break;
        t = Vec2i{p % s.W, p / s.W};
    }
    std::reverse(line.tiles.begin(), line.tiles.end());
    if (line.tiles.size() > static_cast<size_t>(kMaxPathLength)) return std::nullopt;
    for (size_t i = 0; i + 1 < line.tiles.size(); ++i) line.dirs.push_back(dir_between(line.tiles[i], line.tiles[i + 1]));
    // Last conveyor points into the target footprint
    const Vec2i last = line.tiles.back();
    for (Vec2i n : kNeighbours) {
        if (in_rect(last + n, dst, 2, 2)) {
            line.dirs.push_back(dir_between(last, last + n));
            break;
        }
    }
    return line;
}

std::optional<Vec2i> HeuristicAgent::find_spot(Step& s, const char* building, Vec2i near, int max_radius,
                                                bool allow_reserved_ring) {
    const BuildingTypeId t = s.cfg.building_type_id(building);
    const BuildingConfig* bc = s.cfg.building(t);
    if (bc == nullptr) return std::nullopt;
    const int w = static_cast<int>(bc->width_tiles), h = static_cast<int>(bc->height_tiles);
    const size_t plane = s.spec.mask_build + t.index() * static_cast<size_t>(s.W) * s.H;
    for (int r = 0; r <= max_radius; ++r) {
        for (int dy = -r; dy <= r; ++dy) {
            for (int dx = -r; dx <= r; ++dx) {
                if (std::max(std::abs(dx), std::abs(dy)) != r) continue; // ring r only
                const Vec2i tl = near + Vec2i{dx, dy};
                if (!s.in_bounds(tl) || tl.x + w > s.W || tl.y + h > s.H || !s.mask[plane + s.idx(tl)]) continue;
                bool ok = true;
                for (int y = 0; y < h && ok; ++y) {
                    for (int x = 0; x < w; ++x) {
                        const Vec2i c = tl + Vec2i{x, y};
                        if (s.claimed[s.idx(c)] || s.reserved[s.idx(c)] || (!allow_reserved_ring && s.ring[s.idx(c)]) ||
                            s.cfg.ore_item_for(s.tile(c).type).is_valid()) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (ok) return tl;
            }
        }
    }
    return std::nullopt;
}

bool HeuristicAgent::defense(Step& s) {
    if (!ensure_factory(s, s.spot_a, "resource_factory", "recipe_ammo_pack")) return false;
    if (!ensure_feeder_line(s)) return false;

    // Turrets go into the fixed slots touching A (A reloads them); at most round(weight)
    // of them, and only slots within turret_density_radius of the core.
    const uint32_t wanted = std::min<uint32_t>(static_cast<uint32_t>(std::lround(cfg_.weight_base_defense)),
                                               static_cast<uint32_t>(s.turret_slots.size()));
    const Vec2i cc = s.core_center();
    const double r2 = cfg_.turret_density_radius * cfg_.turret_density_radius;
    const BuildingTypeId turret_t = s.cfg.building_type_id("turret");
    const size_t plane = s.spec.mask_build + turret_t.index() * static_cast<size_t>(s.W) * s.H;
    uint32_t have = 0, buildable = 0;
    for (size_t i = 0; i < s.turret_slots.size() && have + buildable < wanted + 1; ++i) {
        const Vec2i t = s.turret_slots[i];
        if (const Building* b = s.bld(t); b && b->owner_player_id == player_ && b->type == turret_t && s.ego_tl(*b) == t) {
            ++have;
            continue;
        }
        const double dx = t.x + 1 - cc.x, dy = t.y + 1 - cc.y;
        if (dx * dx + dy * dy > r2 || !s.in_bounds(t) || s.bld(t) != nullptr) continue;
        ++buildable;
        if (have < wanted) s.build("turret", t);
    }
    (void)plane;
    // Done when the wanted turrets stand or no further slot can ever be used
    defense_done_ = have >= wanted || buildable == 0;
    return defense_done_;
}

bool HeuristicAgent::army(Step& s) {
    const auto& units = s.env.sim().units();
    const BuildingTypeId uf_t = s.cfg.building_type_id("unit_factory");
    const BuildingTypeId turret_t = s.cfg.building_type_id("turret");

    // Plates the army must leave untouched while the defense is unfinished
    uint32_t turrets = 0;
    s.env.sim().buildings().pool().for_each([&](Handle, const Building& b) {
        if (b.owner_player_id == player_ && b.type == turret_t) ++turrets;
    });
    (void)turrets;
    const uint32_t keep = defense_done_ ? 0 : cfg_.reserve_iron_plates_for_defense;

    std::vector<const Building*> factories;
    s.env.sim().buildings().pool().for_each([&](Handle, const Building& b) {
        if (b.owner_player_id == player_ && b.type == uf_t) factories.push_back(&b);
    });
    if (factories.empty()) {
        if (auto spot = find_spot(s, "unit_factory", s.core_tl + Vec2i{-2, -6}, 14, false)) s.build("unit_factory", *spot, keep);
        return false;
    }

    const uint32_t count = units.unit_count(player_);
    const uint32_t cap = units.unit_cap(player_);
    const BuildingTypeId cc_t = s.cfg.building_type_id("command_center");
    if (count + 1 >= cap && cap < UnitSystem::kMaxUnitsHardCap) {
        bool cc_pending = false;
        s.env.sim().buildings().pool().for_each([&](Handle, const Building& b) {
            if (b.owner_player_id == player_ && b.type == cc_t && b.state != BuildingState::active) cc_pending = true;
        });
        if (!cc_pending) {
            if (auto spot = find_spot(s, "command_center", s.core_tl + Vec2i{-6, 0}, 16, false)) s.build("command_center", *spot, keep);
        }
    }

    // Produce: tanks keep the scout:tank ratio when affordable, otherwise scouts.
    uint32_t scouts = 0, tanks = 0, queued = 0;
    const UnitTypeId scout_t = s.cfg.unit_type_id("scout_unit"), tank_t = s.cfg.unit_type_id("tank_unit");
    units.pool().for_each([&](Handle, const Unit& u) {
        if (u.owner_player_id != player_) return;
        if (u.type == scout_t) ++scouts; else if (u.type == tank_t) ++tanks;
    });
    for (const Building* f : factories) {
        if (f->queued_unit.is_valid()) ++queued;
    }
    for (const Building* f : factories) {
        if (s.full() || f->state != BuildingState::active || f->queued_unit.is_valid()) continue;
        if (count + queued >= cap) break;
        const bool want_tank = tank_t.is_valid() && static_cast<double>(scouts) >= cfg_.scout_to_tank_ratio * (tanks + 1);
        const Vec2i tile = s.ego_tl(*f);
        if (want_tank && s.produce(tile, tank_t, keep)) { ++tanks; ++queued; continue; }
        if (scout_t.is_valid() && s.produce(tile, scout_t, keep)) { ++scouts; ++queued; }
    }
    return true;
}

void HeuristicAgent::rally(Step& s) {
    const auto& units = s.env.sim().units();
    uint32_t n = 0;
    uint64_t hp = 0, max_hp = 0;
    units.pool().for_each([&](Handle, const Unit& u) {
        if (u.owner_player_id != player_) return;
        ++n;
        hp += u.current_health;
        max_hp += u.max_health;
    });
    const double health = max_hp ? static_cast<double>(hp) / static_cast<double>(max_hp) : 1.0;
    const uint32_t threshold = static_cast<uint32_t>(
        std::ceil(cfg_.army_attack_threshold_units / std::max(0.05, cfg_.weight_attack_enemy_core)));

    // Turrets must hold enough ammo before the army leaves the base
    uint32_t ammo = 0, turrets = 0;
    const ItemId ammo_item = s.cfg.item_id("ammo_pack");
    s.env.sim().buildings().pool().for_each([&](Handle, const Building& b) {
        if (b.owner_player_id == player_ && b.kind == BuildingKind::turret) {
            ++turrets;
            ammo += b.inventory.get_count(ammo_item);
        }
    });
    const BuildingConfig* tc = s.cfg.building(s.cfg.building_type_id("turret"));
    const uint32_t ammo_cap = tc ? tc->specific_params.ammo_capacity * turrets : 0;
    const bool ammo_ok = turrets == 0 || ammo >= std::min(cfg_.reserve_ammo_packs_before_attack, ammo_cap);

    if (!attacking_ && n >= threshold && ammo_ok && health >= cfg_.army_retreat_health_ratio) attacking_ = true;
    if (attacking_ && (n < std::max(1u, threshold / 2) || health < cfg_.army_retreat_health_ratio)) attacking_ = false;

    Vec2i target;
    if (attacking_) {
        // A passable tile just outside the enemy core on our side: a goal inside the core
        // would leave the flow field with nowhere to start from.
        const Building* enemy = s.env.sim().buildings().get_core(player_ == 1 ? 2 : 1);
        target = Vec2i{s.W / 2, s.H / 2};
        if (enemy != nullptr) {
            const Vec2i etl = s.ego_tl(*enemy);
            for (int r = 1; r < 8; ++r) {
                const Vec2i t = etl - Vec2i{r, r};
                if (s.in_bounds(t) && s.mask[s.spec.mask_rally + s.idx(t)] && s.bld(t) == nullptr) { target = t; break; }
            }
        }
    } else {
        target = s.core_tl + Vec2i{9, 9}; // in front of the base, toward the enemy
        for (int r = 0; r < 6; ++r) {
            bool found = false;
            for (int dy = -r; dy <= r && !found; ++dy)
                for (int dx = -r; dx <= r && !found; ++dx) {
                    const Vec2i t = s.core_tl + Vec2i{9 + dx, 9 + dy};
                    if (s.in_bounds(t) && s.mask[s.spec.mask_rally + s.idx(t)] && !s.reserved[s.idx(t)]) { target = t; found = true; }
                }
            if (found) break;
        }
    }
    if (n == 0 && !last_rally_) return; // nothing to command yet
    if (last_rally_ != target && s.rally(target)) last_rally_ = target;
}

} // namespace slop::ai
