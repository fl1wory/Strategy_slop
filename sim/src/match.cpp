#include "sim/match.hpp"

namespace slop {

const char* to_string(MatchEndReason r) noexcept {
    switch (r) {
        case MatchEndReason::none: return "none";
        case MatchEndReason::core_destroyed: return "core_destroyed";
        case MatchEndReason::mutual_destruction: return "mutual_destruction";
        case MatchEndReason::timeout_core_hp: return "timeout_core_hp";
        case MatchEndReason::timeout_score: return "timeout_score";
        case MatchEndReason::draw: return "draw";
        case MatchEndReason::disqualification: return "disqualification";
    }
    return "unknown";
}

int64_t cost_value(const GameConfig& config, const std::vector<ItemCost>& cost) noexcept {
    int64_t v = 0;
    for (const ItemCost& c : cost) {
        if (const ItemConfig* item = config.item(c.item)) {
            v += static_cast<int64_t>(c.count) * item->score_value;
        }
    }
    return v;
}

namespace {

/// base × (0.5 + 0.5 × hp / max) in milli-points = base × 1000 × (max + hp) / (2 × max).
[[nodiscard]] int64_t health_scaled_milli(int64_t base, uint32_t hp, uint32_t max_hp) noexcept {
    if (max_hp == 0) return base * 1000;
    return base * 1000 * (static_cast<int64_t>(max_hp) + hp) / (2 * static_cast<int64_t>(max_hp));
}

[[nodiscard]] int64_t inventory_value_milli(const GameConfig& config, const Inventory& inv) noexcept {
    int64_t v = 0;
    inv.for_each_item([&](ItemId id, uint32_t count) {
        if (const ItemConfig* item = config.item(id)) {
            v += static_cast<int64_t>(count) * item->score_value * 1000;
        }
    });
    return v;
}

} // namespace

int64_t compute_score_milli(uint8_t player_id, const GameConfig& config,
                            const BuildingSystem& buildings, const ConveyorSystem& conveyors,
                            const UnitSystem& units) noexcept {
    int64_t score = 0;

    buildings.pool().for_each([&](Handle, const Building& b) {
        if (b.owner_player_id != player_id) return;
        if (const BuildingConfig* cfg = config.building(b.type)) {
            score += health_scaled_milli(cost_value(config, cfg->cost), b.current_health, b.max_health);
        }
        score += inventory_value_milli(config, b.inventory);
        if (const UnitConfig* queued = config.unit(b.queued_unit)) {
            score += cost_value(config, queued->cost) * 1000;
        }
    });

    for (const ConveyorTile& c : conveyors.conveyors()) {
        if (!c.has_item) continue;
        const Building* b = buildings.get_building_at(c.pos);
        if (b == nullptr || b->owner_player_id != player_id) continue;
        if (const ItemConfig* item = config.item(c.item)) {
            score += static_cast<int64_t>(item->score_value) * 1000;
        }
    }

    units.pool().for_each([&](Handle, const Unit& u) {
        if (u.owner_player_id != player_id) return;
        if (const UnitConfig* cfg = config.unit(u.type)) {
            score += health_scaled_milli(cost_value(config, cfg->cost), u.current_health, u.max_health);
        }
    });

    return score;
}

MatchResult evaluate_match(uint32_t tick, uint32_t max_ticks,
                           const std::array<bool, 3>& core_alive,
                           const std::array<uint32_t, 3>& core_hp,
                           const std::array<int64_t, 3>& score_milli) noexcept {
    MatchResult r{};
    r.score_milli = score_milli;

    auto decide_by_score = [&](MatchEndReason reason_if_decided) {
        if (score_milli[1] != score_milli[2]) {
            r.winner_player_id = (score_milli[1] > score_milli[2]) ? 1 : 2;
            r.reason = reason_if_decided;
        } else {
            r.winner_player_id = 0;
            r.reason = MatchEndReason::draw;
        }
    };

    const bool dead1 = !core_alive[1];
    const bool dead2 = !core_alive[2];

    if (dead1 || dead2) {
        r.finished = true;
        r.finish_tick = tick;
        if (dead1 && dead2) {
            decide_by_score(MatchEndReason::mutual_destruction);
        } else {
            r.winner_player_id = dead1 ? 2 : 1;
            r.reason = MatchEndReason::core_destroyed;
        }
        return r;
    }

    if (tick >= max_ticks) {
        r.finished = true;
        r.finish_tick = tick;
        if (core_hp[1] != core_hp[2]) {
            r.winner_player_id = (core_hp[1] > core_hp[2]) ? 1 : 2;
            r.reason = MatchEndReason::timeout_core_hp;
        } else {
            decide_by_score(MatchEndReason::timeout_score);
        }
    }
    return r;
}

} // namespace slop
