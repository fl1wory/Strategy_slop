/*
 * Slop simulation core — C API (docs/09 §4).
 *
 * Shared library: libslop_core.so. All functions are safe to call with a NULL
 * simulation pointer (they fail gracefully) and never throw across the ABI.
 *
 * Coordinates in actions, observations and masks are EGOCENTRIC: player 2 sees
 * the map rotated by 180 degrees, so both players see their own core in the
 * top-left corner (docs/open_questions.md Q-020).
 */
#ifndef SLOP_C_API_H
#define SLOP_C_API_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SLOP_API_VERSION 1

#if defined(_WIN32)
#  define SLOP_API __declspec(dllexport)
#else
#  define SLOP_API __attribute__((visibility("default")))
#endif

/* Opaque simulation handle. */
typedef struct SlopSimulation SlopSimulation;

/* Opaque scripted-baseline agent (ai/include/ai/heuristic_agent.hpp). */
typedef struct SlopHeuristicAgent SlopHeuristicAgent;

/* Action types (SlopAction.action_type). */
enum {
    SLOP_ACTION_NOOP = 0,
    SLOP_ACTION_BUILD = 1,          /* param = building type id; tile = footprint top-left */
    SLOP_ACTION_BUILD_CONVEYOR = 2, /* param = direction: 0 up, 1 right, 2 down, 3 left */
    SLOP_ACTION_DEMOLISH = 3,       /* tile = any tile of the building */
    SLOP_ACTION_SET_RECIPE = 4,     /* param = recipe id; tile = any tile of a resource_factory */
    SLOP_ACTION_PRODUCE_UNIT = 5,   /* param = unit type id; tile = any tile of a unit_factory */
    SLOP_ACTION_SET_RALLY = 6       /* tile = rally point */
};

/* Match end reasons (slop_sim_get_result out_reason). */
enum {
    SLOP_REASON_NONE = 0,
    SLOP_REASON_CORE_DESTROYED = 1,
    SLOP_REASON_MUTUAL_DESTRUCTION = 2,
    SLOP_REASON_TIMEOUT_CORE_HP = 3,
    SLOP_REASON_TIMEOUT_SCORE = 4,
    SLOP_REASON_DRAW = 5,
    SLOP_REASON_DISQUALIFICATION = 6
};

/* One order. */
typedef struct {
    uint8_t action_type;
    uint8_t tile_x;
    uint8_t tile_y;
    uint8_t param;
} SlopAction;

/* Static interface description. Mask offsets are byte offsets into the mask buffer. */
typedef struct {
    uint32_t api_version;
    uint32_t map_width;
    uint32_t map_height;
    uint32_t spatial_channels;      /* spatial tensor: [spatial_channels][map_height][map_width] float32 */
    uint32_t dense_size;            /* dense vector: [dense_size] float32 */
    uint32_t num_action_types;
    uint32_t max_actions_per_step;
    uint32_t action_interval_ticks;
    uint32_t max_match_ticks;
    uint32_t num_building_types;
    uint32_t num_recipes;
    uint32_t num_unit_types;
    uint32_t num_items;
    uint32_t param_size;
    uint32_t mask_action_type;      /* [num_action_types] */
    uint32_t mask_build;            /* [num_building_types][H][W] */
    uint32_t mask_conveyor;         /* [H][W] */
    uint32_t mask_demolish;         /* [H][W] */
    uint32_t mask_recipe_tile;      /* [H][W] */
    uint32_t mask_recipe_param;     /* [num_recipes] */
    uint32_t mask_produce_tile;     /* [H][W] */
    uint32_t mask_unit_param;       /* [num_unit_types] */
    uint32_t mask_rally;            /* [H][W] */
    uint32_t mask_size;
} SlopSpec;

/* Per-macro-step feedback. */
typedef struct {
    uint32_t ticks_advanced;
    uint32_t rejected_p1;
    uint32_t rejected_p2;
    uint32_t current_tick;
    bool finished;
} SlopStepInfo;

/* Result of slop_replay_verify(). */
typedef struct {
    bool ok;                       /* every check passed */
    uint32_t ticks_simulated;
    uint32_t checkpoints_verified;
    int64_t desync_tick;           /* first mismatching checkpoint tick, -1 if none */
    uint64_t expected_hash;
    uint64_t actual_hash;
    int32_t winner;                /* re-simulated outcome */
    int32_t reason;                /* SLOP_REASON_* */
    char message[256];
} SlopReplayReport;

/* Message of the last error on this thread ("" if none). */
SLOP_API const char* slop_last_error(void);

/* Creates a simulation from the data directory (items.json, buildings.json, ...).
 * Returns NULL on error (see slop_last_error). */
SLOP_API SlopSimulation* slop_sim_create(const char* data_dir, uint64_t seed);
SLOP_API void slop_sim_destroy(SlopSimulation* sim);
/* Starts a new match. Returns false on error. */
SLOP_API bool slop_sim_reset(SlopSimulation* sim, uint64_t new_seed);

/* Fills *out_spec. Returns false on error. */
SLOP_API bool slop_sim_get_spec(const SlopSimulation* sim, SlopSpec* out_spec);

/* Executes one macro-step (action_interval_ticks ticks; orders apply on the first tick).
 * Returns true while the match continues, false once it has ended (or on error). */
SLOP_API bool slop_sim_step(SlopSimulation* sim,
                   const SlopAction* p1_actions, uint32_t p1_count,
                   const SlopAction* p2_actions, uint32_t p2_count);

SLOP_API bool slop_sim_get_step_info(const SlopSimulation* sim, SlopStepInfo* out_info);

/* player_id = 1 or 2. Buffers: spatial_channels*H*W and dense_size float32. */
SLOP_API bool slop_sim_get_observation(const SlopSimulation* sim, int32_t player_id,
                              float* out_spatial_tensor, float* out_dense_vector);

/* player_id = 1 or 2. Buffer: mask_size bytes, each 0 or 1. */
SLOP_API bool slop_sim_get_action_mask(const SlopSimulation* sim, int32_t player_id, uint8_t* out_mask);

/* out_winner: 0 = draw / running, 1 = P1, 2 = P2. Scores are net-worth points. */
SLOP_API bool slop_sim_get_result(const SlopSimulation* sim, int32_t* out_winner, int32_t* out_reason,
                         float* out_p1_score, float* out_p2_score);

/* Current net-worth score of a player, in milli-points. */
SLOP_API int64_t slop_sim_get_score_milli(const SlopSimulation* sim, int32_t player_id);

SLOP_API uint32_t slop_sim_current_tick(const SlopSimulation* sim);
SLOP_API uint64_t slop_sim_state_hash(const SlopSimulation* sim);

/* Replays (docs/07 §4). Recording must start at tick 0 (right after create/reset) and stops
 * by itself when the match ends; reset discards it. */
SLOP_API bool slop_sim_start_recording(SlopSimulation* sim, const char* p1_name, const char* p1_agent_type,
                                       const char* p2_name, const char* p2_agent_type);
/* Writes the replay recorded so far as JSON (data/schemas/match_replay.schema.json). */
SLOP_API bool slop_sim_save_replay(const SlopSimulation* sim, const char* path);
/* Re-simulates a replay file. Returns false only if it could not be run (unreadable file,
 * malformed JSON, bad data_dir); the verdict itself is out_report->ok. */
SLOP_API bool slop_replay_verify(const char* data_dir, const char* replay_path, SlopReplayReport* out_report);

/* Scripted baseline agent. config_json: contents of a heuristic agent config
 * (data/schemas/heuristic_agent_config.schema.json) or NULL for built-in defaults.
 * The agent keeps memory between calls: call slop_heuristic_reset after slop_sim_reset. */
SLOP_API SlopHeuristicAgent* slop_heuristic_create(int32_t player_id, const char* config_json);
SLOP_API void slop_heuristic_destroy(SlopHeuristicAgent* agent);
SLOP_API bool slop_heuristic_reset(SlopHeuristicAgent* agent);
/* Writes up to `capacity` orders for the agent's player (ego frame, ready for slop_sim_step).
 * Returns how many were written (0 is valid: nothing to do). */
SLOP_API uint32_t slop_heuristic_act(SlopHeuristicAgent* agent, const SlopSimulation* sim,
                                     SlopAction* out_actions, uint32_t capacity);

/* JSON ids of config entries (NULL if out of range). Valid for the lifetime of sim. */
SLOP_API const char* slop_sim_building_type_name(const SlopSimulation* sim, uint32_t index);
SLOP_API const char* slop_sim_recipe_name(const SlopSimulation* sim, uint32_t index);
SLOP_API const char* slop_sim_unit_type_name(const SlopSimulation* sim, uint32_t index);
SLOP_API const char* slop_sim_item_name(const SlopSimulation* sim, uint32_t index);

#ifdef __cplusplus
}
#endif

#endif /* SLOP_C_API_H */
