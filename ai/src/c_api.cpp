#include "slop_c_api.h"

#include "ai/agent_env.hpp"
#include "ai/heuristic_agent.hpp"
#include "sim/data_loader.hpp"

#include <cstring>
#include <exception>
#include <fstream>
#include <sstream>
#include <memory>
#include <string>

struct SlopSimulation {
    std::unique_ptr<slop::ai::AgentEnv> env;
};

struct SlopHeuristicAgent {
    uint8_t player{1};
    slop::ai::HeuristicConfig config;
    std::unique_ptr<slop::ai::HeuristicAgent> agent;
};

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) { g_last_error = msg; }

/// Runs `f`, converting any exception into slop_last_error() and `fallback`.
template <typename R, typename F>
R guarded(R fallback, F&& f) noexcept {
    try {
        g_last_error.clear();
        return f();
    } catch (const std::exception& e) {
        set_error(e.what());
    } catch (...) {
        set_error("unknown error");
    }
    return fallback;
}

bool valid(const SlopSimulation* sim) {
    if (sim == nullptr || !sim->env) {
        set_error("null simulation");
        return false;
    }
    return true;
}

bool valid_player(int32_t p) {
    if (p != 1 && p != 2) {
        set_error("player_id must be 1 or 2");
        return false;
    }
    return true;
}

static_assert(sizeof(SlopAction) == sizeof(slop::ai::AgentAction));

} // namespace

extern "C" {

const char* slop_last_error(void) { return g_last_error.c_str(); }

SlopSimulation* slop_sim_create(const char* data_dir, uint64_t seed) {
    return guarded<SlopSimulation*>(nullptr, [&]() -> SlopSimulation* {
        if (data_dir == nullptr) {
            set_error("data_dir is null");
            return nullptr;
        }
        auto sim = std::make_unique<SlopSimulation>();
        sim->env = std::make_unique<slop::ai::AgentEnv>(slop::DataLoader::load_from_directory(data_dir), seed);
        return sim.release();
    });
}

void slop_sim_destroy(SlopSimulation* sim) { delete sim; }

bool slop_sim_reset(SlopSimulation* sim, uint64_t new_seed) {
    return guarded(false, [&] {
        if (!valid(sim)) return false;
        sim->env->reset(new_seed);
        return true;
    });
}

bool slop_sim_get_spec(const SlopSimulation* sim, SlopSpec* out) {
    return guarded(false, [&] {
        if (!valid(sim) || out == nullptr) return false;
        const slop::ai::AgentSpec& s = sim->env->spec();
        *out = SlopSpec{
            SLOP_API_VERSION, s.map_width, s.map_height, s.spatial_channels, s.dense_size,
            s.num_action_types, s.max_actions_per_step, s.action_interval_ticks, s.max_match_ticks,
            s.num_building_types, s.num_recipes, s.num_unit_types, s.num_items, s.param_size,
            s.mask_action_type, s.mask_build, s.mask_conveyor, s.mask_demolish, s.mask_recipe_tile,
            s.mask_recipe_param, s.mask_produce_tile, s.mask_unit_param, s.mask_rally, s.mask_size};
        return true;
    });
}

bool slop_sim_step(SlopSimulation* sim, const SlopAction* p1, uint32_t n1, const SlopAction* p2, uint32_t n2) {
    return guarded(false, [&] {
        if (!valid(sim)) return false;
        using slop::ai::AgentAction;
        const auto* a1 = reinterpret_cast<const AgentAction*>(p1);
        const auto* a2 = reinterpret_cast<const AgentAction*>(p2);
        return sim->env->step(std::span<const AgentAction>(a1, p1 ? n1 : 0),
                              std::span<const AgentAction>(a2, p2 ? n2 : 0));
    });
}

bool slop_sim_get_step_info(const SlopSimulation* sim, SlopStepInfo* out) {
    return guarded(false, [&] {
        if (!valid(sim) || out == nullptr) return false;
        const auto& st = sim->env->last_step();
        *out = SlopStepInfo{st.ticks_advanced, st.rejected[1], st.rejected[2],
                            sim->env->sim().current_tick(), sim->env->sim().is_finished()};
        return true;
    });
}

bool slop_sim_get_observation(const SlopSimulation* sim, int32_t player_id, float* spatial, float* dense) {
    return guarded(false, [&] {
        if (!valid(sim) || !valid_player(player_id) || spatial == nullptr || dense == nullptr) return false;
        sim->env->observe(static_cast<uint8_t>(player_id), spatial, dense);
        return true;
    });
}

bool slop_sim_get_action_mask(const SlopSimulation* sim, int32_t player_id, uint8_t* mask) {
    return guarded(false, [&] {
        if (!valid(sim) || !valid_player(player_id) || mask == nullptr) return false;
        sim->env->action_mask(static_cast<uint8_t>(player_id), mask);
        return true;
    });
}

bool slop_sim_get_result(const SlopSimulation* sim, int32_t* winner, int32_t* reason, float* s1, float* s2) {
    return guarded(false, [&] {
        if (!valid(sim)) return false;
        const slop::Simulation& s = sim->env->sim();
        const slop::MatchResult& r = s.result();
        if (winner) *winner = r.winner_player_id;
        if (reason) *reason = static_cast<int32_t>(r.reason);
        // Final scores once finished, live scores while running
        const int64_t m1 = r.finished ? r.score_milli[1] : s.player_score_milli(1);
        const int64_t m2 = r.finished ? r.score_milli[2] : s.player_score_milli(2);
        if (s1) *s1 = static_cast<float>(static_cast<double>(m1) / 1000.0);
        if (s2) *s2 = static_cast<float>(static_cast<double>(m2) / 1000.0);
        return true;
    });
}

int64_t slop_sim_get_score_milli(const SlopSimulation* sim, int32_t player_id) {
    return guarded<int64_t>(0, [&]() -> int64_t {
        if (!valid(sim) || !valid_player(player_id)) return 0;
        return sim->env->sim().player_score_milli(static_cast<uint8_t>(player_id));
    });
}

uint32_t slop_sim_current_tick(const SlopSimulation* sim) {
    return guarded<uint32_t>(0, [&]() -> uint32_t { return valid(sim) ? sim->env->sim().current_tick() : 0u; });
}

uint64_t slop_sim_state_hash(const SlopSimulation* sim) {
    return guarded<uint64_t>(0, [&]() -> uint64_t { return valid(sim) ? sim->env->sim().compute_state_hash() : 0u; });
}

bool slop_sim_start_recording(SlopSimulation* sim, const char* n1, const char* t1, const char* n2, const char* t2) {
    return guarded(false, [&] {
        if (!valid(sim)) return false;
        auto s = [](const char* v) { return std::string(v ? v : "unknown"); };
        sim->env->start_recording({s(n1), s(t1)}, {s(n2), s(t2)});
        return true;
    });
}

bool slop_sim_save_replay(const SlopSimulation* sim, const char* path) {
    return guarded(false, [&] {
        if (!valid(sim) || path == nullptr) return false;
        if (!sim->env->has_replay()) {
            set_error("no replay: call slop_sim_start_recording() at tick 0");
            return false;
        }
        std::ofstream out(path);
        if (!out) {
            set_error(std::string("cannot open ") + path + " for writing");
            return false;
        }
        out << slop::replay_to_json(sim->env->replay(), sim->env->config());
        return static_cast<bool>(out);
    });
}

bool slop_replay_verify(const char* data_dir, const char* replay_path, SlopReplayReport* out) {
    return guarded(false, [&] {
        if (data_dir == nullptr || replay_path == nullptr || out == nullptr) {
            set_error("null argument");
            return false;
        }
        std::ifstream in(replay_path);
        if (!in) {
            set_error(std::string("cannot open ") + replay_path);
            return false;
        }
        std::stringstream text;
        text << in.rdbuf();
        const slop::GameConfig config = slop::DataLoader::load_from_directory(data_dir);
        const slop::Replay replay = slop::replay_from_json(text.str(), config);
        const slop::ReplayVerification v = slop::verify_replay(replay, config);

        *out = SlopReplayReport{};
        out->ok = v.ok;
        out->ticks_simulated = v.ticks_simulated;
        out->checkpoints_verified = v.checkpoints_verified;
        out->desync_tick = v.desync_tick ? static_cast<int64_t>(*v.desync_tick) : -1;
        out->expected_hash = v.expected_hash;
        out->actual_hash = v.actual_hash;
        out->winner = v.result.winner_player_id;
        out->reason = static_cast<int32_t>(v.result.reason);
        std::strncpy(out->message, v.message.c_str(), sizeof(out->message) - 1);
        return true;
    });
}

SlopHeuristicAgent* slop_heuristic_create(int32_t player_id, const char* config_json) {
    return guarded<SlopHeuristicAgent*>(nullptr, [&]() -> SlopHeuristicAgent* {
        if (!valid_player(player_id)) return nullptr;
        auto h = std::make_unique<SlopHeuristicAgent>();
        h->player = static_cast<uint8_t>(player_id);
        if (config_json != nullptr) h->config = slop::ai::HeuristicConfig::from_json(config_json);
        h->agent = std::make_unique<slop::ai::HeuristicAgent>(h->player, h->config);
        return h.release();
    });
}

void slop_heuristic_destroy(SlopHeuristicAgent* agent) { delete agent; }

bool slop_heuristic_reset(SlopHeuristicAgent* agent) {
    return guarded(false, [&] {
        if (agent == nullptr) {
            set_error("null agent");
            return false;
        }
        agent->agent = std::make_unique<slop::ai::HeuristicAgent>(agent->player, agent->config);
        return true;
    });
}

uint32_t slop_heuristic_act(SlopHeuristicAgent* agent, const SlopSimulation* sim, SlopAction* out, uint32_t capacity) {
    return guarded<uint32_t>(0, [&]() -> uint32_t {
        if (agent == nullptr || !valid(sim) || (out == nullptr && capacity > 0)) {
            if (agent == nullptr) set_error("null agent");
            return 0;
        }
        const std::vector<slop::ai::AgentAction> acts = agent->agent->act(*sim->env);
        const uint32_t n = std::min<uint32_t>(capacity, static_cast<uint32_t>(acts.size()));
        std::memcpy(out, acts.data(), n * sizeof(SlopAction));
        return n;
    });
}

const char* slop_sim_building_type_name(const SlopSimulation* sim, uint32_t i) {
    if (sim == nullptr || !sim->env || i >= sim->env->config().buildings.size()) return nullptr;
    return sim->env->config().buildings[i].id.c_str();
}

const char* slop_sim_recipe_name(const SlopSimulation* sim, uint32_t i) {
    if (sim == nullptr || !sim->env || i >= sim->env->config().recipes.size()) return nullptr;
    return sim->env->config().recipes[i].id.c_str();
}

const char* slop_sim_unit_type_name(const SlopSimulation* sim, uint32_t i) {
    if (sim == nullptr || !sim->env || i >= sim->env->config().units.size()) return nullptr;
    return sim->env->config().units[i].id.c_str();
}

const char* slop_sim_item_name(const SlopSimulation* sim, uint32_t i) {
    if (sim == nullptr || !sim->env || i >= sim->env->config().items.size()) return nullptr;
    return sim->env->config().items[i].id.c_str();
}

} // extern "C"
