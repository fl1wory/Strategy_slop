#include "sim/replay.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <map>

namespace slop {

using json = nlohmann::json;

std::string hash_to_hex(uint64_t h) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llX", static_cast<unsigned long long>(h));
    return buf;
}

namespace {

uint64_t hex_to_hash(const std::string& s, const char* what) {
    if (s.size() != 16 || s.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) {
        throw ReplayError(std::string("replay: ") + what + " must be 16 hex digits, got '" + s + "'");
    }
    return std::stoull(s, nullptr, 16);
}

const char* direction_name(Direction d) {
    switch (d) {
        case Direction::up: return "dir_up";
        case Direction::right: return "dir_right";
        case Direction::down: return "dir_down";
        case Direction::left: return "dir_left";
        case Direction::none: return "none";
    }
    return "none";
}

Direction direction_from(const std::string& s) {
    if (s == "dir_up") return Direction::up;
    if (s == "dir_right") return Direction::right;
    if (s == "dir_down") return Direction::down;
    if (s == "dir_left") return Direction::left;
    if (s == "none" || s.empty()) return Direction::none;
    throw ReplayError("replay: unknown direction '" + s + "'");
}

template <typename Vec, typename Id>
std::string id_name(const Vec& table, Id id) {
    return (id.is_valid() && id.index() < table.size()) ? table[id.index()].id : std::string{};
}

json command_to_json(const PlayerCommand& c, const GameConfig& cfg) {
    json j;
    switch (c.type) {
        case CommandType::build:
            j["command_type"] = "build";
            j["building_type"] = id_name(cfg.buildings, c.building_type);
            j["tile_x"] = c.pos.x;
            j["tile_y"] = c.pos.y;
            if (c.direction != Direction::none) j["direction"] = direction_name(c.direction);
            break;
        case CommandType::build_conveyor:
            j["command_type"] = "build_conveyor";
            j["tile_x"] = c.pos.x;
            j["tile_y"] = c.pos.y;
            j["direction"] = direction_name(c.direction);
            break;
        case CommandType::demolish:
            j["command_type"] = "demolish";
            j["tile_x"] = c.pos.x;
            j["tile_y"] = c.pos.y;
            break;
        case CommandType::set_recipe:
            j["command_type"] = "set_recipe";
            j["building_tile_x"] = c.pos.x;
            j["building_tile_y"] = c.pos.y;
            j["recipe_id"] = id_name(cfg.recipes, c.recipe);
            break;
        case CommandType::produce_unit:
            j["command_type"] = "produce_unit";
            j["factory_tile_x"] = c.pos.x;
            j["factory_tile_y"] = c.pos.y;
            j["unit_id"] = id_name(cfg.units, c.unit_type);
            break;
        case CommandType::set_rally_point:
            j["command_type"] = "set_rally_point";
            j["target_tile_x"] = c.pos.x;
            j["target_tile_y"] = c.pos.y;
            break;
    }
    return j;
}

int32_t req_int(const json& j, const char* key) {
    if (!j.contains(key) || !j[key].is_number_integer()) {
        throw ReplayError(std::string("replay: command missing integer field '") + key + "'");
    }
    return j[key].get<int32_t>();
}

std::string opt_str(const json& j, const char* key) {
    if (!j.contains(key)) return {};
    if (!j[key].is_string()) throw ReplayError(std::string("replay: field '") + key + "' must be a string");
    return j[key].get<std::string>();
}

PlayerCommand command_from_json(const json& j, const GameConfig& cfg) {
    if (!j.is_object()) throw ReplayError("replay: command must be an object");
    const std::string type = opt_str(j, "command_type");
    PlayerCommand c{};
    if (type == "build") {
        c.type = CommandType::build;
        c.building_type = cfg.building_type_id(opt_str(j, "building_type"));
        c.pos = {req_int(j, "tile_x"), req_int(j, "tile_y")};
        c.direction = direction_from(opt_str(j, "direction"));
    } else if (type == "build_conveyor") {
        c.type = CommandType::build_conveyor;
        c.pos = {req_int(j, "tile_x"), req_int(j, "tile_y")};
        c.direction = direction_from(opt_str(j, "direction"));
    } else if (type == "demolish") {
        c.type = CommandType::demolish;
        c.pos = {req_int(j, "tile_x"), req_int(j, "tile_y")};
    } else if (type == "set_recipe") {
        c.type = CommandType::set_recipe;
        c.pos = {req_int(j, "building_tile_x"), req_int(j, "building_tile_y")};
        c.recipe = cfg.recipe_id(opt_str(j, "recipe_id"));
    } else if (type == "produce_unit") {
        c.type = CommandType::produce_unit;
        c.pos = {req_int(j, "factory_tile_x"), req_int(j, "factory_tile_y")};
        c.unit_type = cfg.unit_type_id(opt_str(j, "unit_id"));
    } else if (type == "set_rally_point") {
        c.type = CommandType::set_rally_point;
        c.pos = {req_int(j, "target_tile_x"), req_int(j, "target_tile_y")};
    } else {
        throw ReplayError("replay: unknown command_type '" + type + "'");
    }
    return c;
}

MatchEndReason reason_from(const std::string& s) {
    for (auto r : {MatchEndReason::core_destroyed, MatchEndReason::mutual_destruction, MatchEndReason::timeout_core_hp,
                   MatchEndReason::timeout_score, MatchEndReason::draw, MatchEndReason::disqualification}) {
        if (s == to_string(r)) return r;
    }
    throw ReplayError("replay: unknown match_outcome.reason '" + s + "'");
}

} // namespace

// ---------------------------------------------------------------------------
// Recorder
// ---------------------------------------------------------------------------

void ReplayRecorder::begin(const Simulation& sim, const GameConfig& config, ReplayPlayer p1, ReplayPlayer p2) {
    if (sim.current_tick() != 0) {
        throw ReplayError("replay: recording must start at tick 0");
    }
    replay_ = Replay{};
    replay_.seed = sim.seed();
    replay_.ticks_per_second = config.simulation.ticks_per_second;
    replay_.map_gen_hash = sim.map().compute_hash();
    replay_.rules_spec_hash = config.rules_hash;
    replay_.player_1 = std::move(p1);
    replay_.player_2 = std::move(p2);
    replay_.checkpoints.push_back({0, sim.compute_state_hash()});
    active_ = true;
}

void ReplayRecorder::record_commands(uint32_t tick_before, std::span<const PlayerCommand> c1,
                                     std::span<const PlayerCommand> c2) {
    if (!active_) return;
    if (!c1.empty()) replay_.command_log.push_back({tick_before, 1, {c1.begin(), c1.end()}});
    if (!c2.empty()) replay_.command_log.push_back({tick_before, 2, {c2.begin(), c2.end()}});
}

void ReplayRecorder::after_step(const Simulation& sim) {
    if (!active_) return;
    const uint32_t t = sim.current_tick();
    const bool periodic = (t % kCheckpointIntervalTicks == 0);
    const bool last = sim.is_finished();
    if ((periodic || last) && (replay_.checkpoints.empty() || replay_.checkpoints.back().tick != t)) {
        replay_.checkpoints.push_back({t, sim.compute_state_hash()});
    }
    if (last) {
        replay_.outcome = sim.result();
        active_ = false;
    }
}

// ---------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------

std::string replay_to_json(const Replay& r, const GameConfig& cfg, int indent) {
    json root;
    root["replay_version"] = r.version;
    root["match_header"] = {
        {"seed", r.seed},
        {"ticks_per_second", r.ticks_per_second},
        {"map_gen_hash", hash_to_hex(r.map_gen_hash)},
        {"rules_spec_hash", hash_to_hex(r.rules_spec_hash)},
        {"player_1", {{"id", 1}, {"name", r.player_1.name}, {"agent_type", r.player_1.agent_type}}},
        {"player_2", {{"id", 2}, {"name", r.player_2.name}, {"agent_type", r.player_2.agent_type}}},
    };
    json log = json::array();
    for (const auto& e : r.command_log) {
        json cmds = json::array();
        for (const auto& c : e.commands) cmds.push_back(command_to_json(c, cfg));
        log.push_back({{"tick", e.tick}, {"player_id", e.player_id}, {"commands", std::move(cmds)}});
    }
    root["command_log"] = std::move(log);
    json cps = json::array();
    for (const auto& c : r.checkpoints) cps.push_back({{"tick", c.tick}, {"state_hash_xxh64", hash_to_hex(c.state_hash)}});
    root["state_checkpoints"] = std::move(cps);

    if (r.outcome.has_value()) {
        const MatchResult& o = *r.outcome;
        root["match_outcome"] = {
            {"winner_player_id", o.winner_player_id},
            {"finish_tick", o.finish_tick},
            {"reason", to_string(o.reason)},
            {"final_scores", {{"player_1_score", o.score(1)}, {"player_2_score", o.score(2)}}},
        };
    } else {
        // Match not finished when saved: schema requires the object, "draw"/0 marks "no result".
        root["match_outcome"] = {{"winner_player_id", 0}, {"finish_tick", 0}, {"reason", "draw"},
                                 {"unfinished", true}};
    }
    return root.dump(indent);
}

Replay replay_from_json(const std::string& text, const GameConfig& cfg) {
    json root;
    try {
        root = json::parse(text);
    } catch (const json::parse_error& e) {
        throw ReplayError(std::string("replay: invalid JSON: ") + e.what());
    }
    try {
        Replay r;
        r.version = root.at("replay_version").get<uint32_t>();
        if (r.version != Replay::kVersion) {
            throw ReplayError("replay: unsupported replay_version " + std::to_string(r.version));
        }
        const json& h = root.at("match_header");
        r.seed = h.at("seed").get<uint64_t>();
        r.ticks_per_second = h.at("ticks_per_second").get<uint32_t>();
        r.map_gen_hash = hex_to_hash(h.at("map_gen_hash").get<std::string>(), "map_gen_hash");
        r.rules_spec_hash = hex_to_hash(h.at("rules_spec_hash").get<std::string>(), "rules_spec_hash");
        r.player_1 = {h.at("player_1").at("name").get<std::string>(), h.at("player_1").at("agent_type").get<std::string>()};
        r.player_2 = {h.at("player_2").at("name").get<std::string>(), h.at("player_2").at("agent_type").get<std::string>()};

        uint32_t last_tick = 0;
        for (const json& e : root.at("command_log")) {
            ReplayCommandEntry entry;
            entry.tick = e.at("tick").get<uint32_t>();
            entry.player_id = e.at("player_id").get<uint8_t>();
            if (entry.player_id != 1 && entry.player_id != 2) throw ReplayError("replay: player_id must be 1 or 2");
            if (entry.tick < last_tick) throw ReplayError("replay: command_log is not sorted by tick");
            last_tick = entry.tick;
            for (const json& c : e.at("commands")) entry.commands.push_back(command_from_json(c, cfg));
            r.command_log.push_back(std::move(entry));
        }
        for (const json& c : root.at("state_checkpoints")) {
            r.checkpoints.push_back({c.at("tick").get<uint32_t>(),
                                     hex_to_hash(c.at("state_hash_xxh64").get<std::string>(), "state_hash_xxh64")});
        }
        const json& o = root.at("match_outcome");
        if (!o.value("unfinished", false)) {
            MatchResult m{};
            m.finished = true;
            m.winner_player_id = o.at("winner_player_id").get<uint8_t>();
            m.finish_tick = o.at("finish_tick").get<uint32_t>();
            m.reason = reason_from(o.at("reason").get<std::string>());
            r.outcome = m;
        }
        return r;
    } catch (const json::exception& e) {
        throw ReplayError(std::string("replay: malformed content: ") + e.what());
    }
}

// ---------------------------------------------------------------------------
// Verification
// ---------------------------------------------------------------------------

ReplayVerification verify_replay(const Replay& r, const GameConfig& config) {
    ReplayVerification v;
    auto fail = [&](std::string msg) {
        v.ok = false;
        v.message = std::move(msg);
        return v;
    };

    if (r.rules_spec_hash != 0 && config.rules_hash != 0 && r.rules_spec_hash != config.rules_hash) {
        return fail("rules mismatch: replay recorded with rules " + hash_to_hex(r.rules_spec_hash) +
                    ", current data is " + hash_to_hex(config.rules_hash));
    }
    if (r.ticks_per_second != config.simulation.ticks_per_second) {
        return fail("ticks_per_second mismatch");
    }

    Simulation sim(config, r.seed);
    if (sim.map().compute_hash() != r.map_gen_hash) {
        return fail("map mismatch: seed " + std::to_string(r.seed) + " generates map " +
                    hash_to_hex(sim.map().compute_hash()) + ", replay expects " + hash_to_hex(r.map_gen_hash));
    }

    size_t cmd_i = 0, cp_i = 0;
    std::vector<PlayerCommand> c1, c2;

    auto check_checkpoints = [&]() -> bool {
        const uint32_t t = sim.current_tick();
        while (cp_i < r.checkpoints.size() && r.checkpoints[cp_i].tick <= t) {
            const ReplayCheckpoint& cp = r.checkpoints[cp_i];
            if (cp.tick == t) {
                const uint64_t actual = sim.compute_state_hash();
                if (actual != cp.state_hash) {
                    v.desync_tick = t;
                    v.expected_hash = cp.state_hash;
                    v.actual_hash = actual;
                    return false;
                }
                ++v.checkpoints_verified;
            }
            ++cp_i;
        }
        return true;
    };

    const uint32_t last_needed = std::max({
        r.checkpoints.empty() ? 0u : r.checkpoints.back().tick,
        r.command_log.empty() ? 0u : r.command_log.back().tick + 1,
        r.outcome ? r.outcome->finish_tick : 0u});

    if (!check_checkpoints()) {
        return fail("desync at tick 0 (initial state)");
    }
    while (!sim.is_finished() && sim.current_tick() < last_needed) {
        const uint32_t t = sim.current_tick();
        c1.clear();
        c2.clear();
        while (cmd_i < r.command_log.size() && r.command_log[cmd_i].tick == t) {
            auto& dst = (r.command_log[cmd_i].player_id == 1) ? c1 : c2;
            dst.insert(dst.end(), r.command_log[cmd_i].commands.begin(), r.command_log[cmd_i].commands.end());
            ++cmd_i;
        }
        if (cmd_i < r.command_log.size() && r.command_log[cmd_i].tick < t) {
            return fail("command_log entry at tick " + std::to_string(r.command_log[cmd_i].tick) + " was skipped");
        }
        sim.step(c1, c2);
        ++v.ticks_simulated;
        if (!check_checkpoints()) {
            return fail("desync at tick " + std::to_string(*v.desync_tick) + ": expected " +
                        hash_to_hex(v.expected_hash) + ", got " + hash_to_hex(v.actual_hash));
        }
    }

    v.result = sim.result();
    if (cmd_i < r.command_log.size()) {
        return fail("replay has commands after the match ended (tick " + std::to_string(r.command_log[cmd_i].tick) + ")");
    }
    if (cp_i < r.checkpoints.size()) {
        return fail("replay has checkpoints after the match ended (tick " + std::to_string(r.checkpoints[cp_i].tick) + ")");
    }
    if (r.outcome) {
        const MatchResult& o = *r.outcome;
        if (!v.result.finished || o.winner_player_id != v.result.winner_player_id || o.reason != v.result.reason ||
            o.finish_tick != v.result.finish_tick) {
            return fail(std::string("outcome mismatch: replay says ") + to_string(o.reason) + " winner " +
                        std::to_string(o.winner_player_id) + " at tick " + std::to_string(o.finish_tick) +
                        ", re-simulation gives " + to_string(v.result.reason) + " winner " +
                        std::to_string(v.result.winner_player_id) + " at tick " + std::to_string(v.result.finish_tick));
        }
    }
    v.ok = true;
    v.message = "ok: " + std::to_string(v.ticks_simulated) + " ticks, " + std::to_string(v.checkpoints_verified) +
                " checkpoints verified";
    return v;
}

} // namespace slop
