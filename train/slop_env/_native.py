"""ctypes bindings for libslop_core.so (ai/include/slop_c_api.h)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
API_VERSION = 1


class SlopAction(ctypes.Structure):
    _fields_ = [
        ("action_type", ctypes.c_uint8),
        ("tile_x", ctypes.c_uint8),
        ("tile_y", ctypes.c_uint8),
        ("param", ctypes.c_uint8),
    ]


class SlopSpec(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in (
        "api_version", "map_width", "map_height", "spatial_channels", "dense_size",
        "num_action_types", "max_actions_per_step", "action_interval_ticks", "max_match_ticks",
        "num_building_types", "num_recipes", "num_unit_types", "num_items", "param_size",
        "mask_action_type", "mask_build", "mask_conveyor", "mask_demolish", "mask_recipe_tile",
        "mask_recipe_param", "mask_produce_tile", "mask_unit_param", "mask_rally", "mask_size",
    )]


class SlopStepInfo(ctypes.Structure):
    _fields_ = [
        ("ticks_advanced", ctypes.c_uint32),
        ("rejected_p1", ctypes.c_uint32),
        ("rejected_p2", ctypes.c_uint32),
        ("current_tick", ctypes.c_uint32),
        ("finished", ctypes.c_bool),
    ]


class SlopReplayReport(ctypes.Structure):
    _fields_ = [
        ("ok", ctypes.c_bool),
        ("ticks_simulated", ctypes.c_uint32),
        ("checkpoints_verified", ctypes.c_uint32),
        ("desync_tick", ctypes.c_int64),
        ("expected_hash", ctypes.c_uint64),
        ("actual_hash", ctypes.c_uint64),
        ("winner", ctypes.c_int32),
        ("reason", ctypes.c_int32),
        ("message", ctypes.c_char * 256),
    ]


def _candidate_paths() -> list[Path]:
    env = os.environ.get("SLOP_CORE_LIB")
    paths = [Path(env)] if env else []
    paths += [REPO_ROOT / "build" / "ai" / "libslop_core.so"]
    return paths


def load_library() -> ctypes.CDLL:
    """Loads libslop_core.so from $SLOP_CORE_LIB or <repo>/build/ai/."""
    for path in _candidate_paths():
        if path.is_file():
            lib = ctypes.CDLL(str(path))
            _declare(lib)
            return lib
    tried = ", ".join(str(p) for p in _candidate_paths())
    raise OSError(f"libslop_core.so not found (tried: {tried}). Build it with: cmake --build build")


def _declare(lib: ctypes.CDLL) -> None:
    P = ctypes.c_void_p
    f32p = ctypes.POINTER(ctypes.c_float)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)
    actp = ctypes.POINTER(SlopAction)

    sigs = {
        "slop_last_error": ([], ctypes.c_char_p),
        "slop_sim_create": ([ctypes.c_char_p, ctypes.c_uint64], P),
        "slop_sim_destroy": ([P], None),
        "slop_sim_reset": ([P, ctypes.c_uint64], ctypes.c_bool),
        "slop_sim_get_spec": ([P, ctypes.POINTER(SlopSpec)], ctypes.c_bool),
        "slop_sim_step": ([P, actp, ctypes.c_uint32, actp, ctypes.c_uint32], ctypes.c_bool),
        "slop_sim_get_step_info": ([P, ctypes.POINTER(SlopStepInfo)], ctypes.c_bool),
        "slop_sim_get_observation": ([P, ctypes.c_int32, f32p, f32p], ctypes.c_bool),
        "slop_sim_get_action_mask": ([P, ctypes.c_int32, u8p], ctypes.c_bool),
        "slop_sim_get_result": ([P, i32p, i32p, f32p, f32p], ctypes.c_bool),
        "slop_sim_get_score_milli": ([P, ctypes.c_int32], ctypes.c_int64),
        "slop_sim_current_tick": ([P], ctypes.c_uint32),
        "slop_sim_state_hash": ([P], ctypes.c_uint64),
        "slop_sim_building_type_name": ([P, ctypes.c_uint32], ctypes.c_char_p),
        "slop_sim_recipe_name": ([P, ctypes.c_uint32], ctypes.c_char_p),
        "slop_sim_unit_type_name": ([P, ctypes.c_uint32], ctypes.c_char_p),
        "slop_sim_item_name": ([P, ctypes.c_uint32], ctypes.c_char_p),
        "slop_sim_start_recording": ([P, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p],
                                     ctypes.c_bool),
        "slop_sim_save_replay": ([P, ctypes.c_char_p], ctypes.c_bool),
        "slop_replay_verify": ([ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(SlopReplayReport)], ctypes.c_bool),
        "slop_heuristic_create": ([ctypes.c_int32, ctypes.c_char_p], P),
        "slop_heuristic_destroy": ([P], None),
        "slop_heuristic_reset": ([P], ctypes.c_bool),
        "slop_heuristic_act": ([P, P, actp, ctypes.c_uint32], ctypes.c_uint32),
    }
    for name, (args, res) in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = res
