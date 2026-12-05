"""Thin numpy-friendly wrapper over the C API."""

from __future__ import annotations

import ctypes
import enum
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._native import (API_VERSION, DEFAULT_DATA_DIR, SlopAction, SlopReplayReport, SlopSpec,
                      SlopStepInfo, load_library)

_lib: ctypes.CDLL | None = None


def lib() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        _lib = load_library()
    return _lib


class ActionType(enum.IntEnum):
    NOOP = 0
    BUILD = 1           # param = building type id, tile = footprint top-left
    BUILD_CONVEYOR = 2  # param = direction 0 up, 1 right, 2 down, 3 left
    DEMOLISH = 3
    SET_RECIPE = 4      # param = recipe id
    PRODUCE_UNIT = 5    # param = unit type id
    SET_RALLY = 6


class EndReason(enum.IntEnum):
    NONE = 0
    CORE_DESTROYED = 1
    MUTUAL_DESTRUCTION = 2
    TIMEOUT_CORE_HP = 3
    TIMEOUT_SCORE = 4
    DRAW = 5
    DISQUALIFICATION = 6


@dataclass(frozen=True)
class MatchResult:
    finished: bool
    winner: int          # 0 = draw / running, 1 or 2
    reason: EndReason
    scores: tuple[float, float]


class SlopError(RuntimeError):
    pass


def verify_replay(path: str | Path, data_dir: str | Path | None = None) -> dict:
    """Re-simulates a replay file and checks every state checkpoint and the outcome.
    Returns a dict with "ok", "message", "desync_tick" (None if none), counters and outcome."""
    report = SlopReplayReport()
    data = str(Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR).encode()
    if not lib().slop_replay_verify(data, str(path).encode(), ctypes.byref(report)):
        msg = lib().slop_last_error()
        raise SlopError(msg.decode() if msg else "replay verification could not run")
    return {
        "ok": bool(report.ok),
        "message": report.message.decode(),
        "ticks_simulated": report.ticks_simulated,
        "checkpoints_verified": report.checkpoints_verified,
        "desync_tick": None if report.desync_tick < 0 else int(report.desync_tick),
        "expected_hash": f"{report.expected_hash:016X}",
        "actual_hash": f"{report.actual_hash:016X}",
        "winner": report.winner,
        "reason": EndReason(report.reason),
    }


class SlopCore:
    """One simulation instance. Observations/masks are written into reusable buffers
    (the returned arrays are views that the next call overwrites; copy them if you keep them)."""

    def __init__(self, seed: int = 1337, data_dir: str | Path | None = None):
        self._lib = lib()
        data = str(Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR).encode()
        self._ptr = self._lib.slop_sim_create(data, ctypes.c_uint64(seed))
        if not self._ptr:
            raise SlopError(self._error())

        spec = SlopSpec()
        self._check(self._lib.slop_sim_get_spec(self._ptr, ctypes.byref(spec)))
        if spec.api_version != API_VERSION:
            raise SlopError(f"libslop_core API version {spec.api_version}, expected {API_VERSION}")
        self.spec = {name: getattr(spec, name) for name, _ in SlopSpec._fields_}

        s = self.spec
        self.spatial_shape = (s["spatial_channels"], s["map_height"], s["map_width"])
        self._spatial = {p: np.zeros(self.spatial_shape, dtype=np.float32) for p in (1, 2)}
        self._dense = {p: np.zeros(s["dense_size"], dtype=np.float32) for p in (1, 2)}
        self._mask = {p: np.zeros(s["mask_size"], dtype=np.uint8) for p in (1, 2)}
        self._actions = {p: (SlopAction * s["max_actions_per_step"])() for p in (1, 2)}

        self.building_types = self._names(self._lib.slop_sim_building_type_name, s["num_building_types"])
        self.recipes = self._names(self._lib.slop_sim_recipe_name, s["num_recipes"])
        self.unit_types = self._names(self._lib.slop_sim_unit_type_name, s["num_unit_types"])
        self.items = self._names(self._lib.slop_sim_item_name, s["num_items"])

    # -- lifecycle ---------------------------------------------------------------------------

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.slop_sim_destroy(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()

    def reset(self, seed: int) -> None:
        self._check(self._lib.slop_sim_reset(self._ptr, ctypes.c_uint64(seed)))

    # -- stepping ----------------------------------------------------------------------------

    def step(self, p1_actions=None, p2_actions=None) -> bool:
        """Runs one macro-step. Actions: array-like of shape (n, 4) uint8 rows
        (action_type, tile_x, tile_y, param), n <= max_actions_per_step (extra rows are
        passed through and counted as rejected by the core). Returns True while running."""
        n1, buf1 = self._pack(1, p1_actions)
        n2, buf2 = self._pack(2, p2_actions)
        return bool(self._lib.slop_sim_step(self._ptr, buf1, n1, buf2, n2))

    def _pack(self, player: int, actions):
        if actions is None:
            return 0, None
        arr = np.asarray(actions, dtype=np.uint8).reshape(-1, 4)
        if len(arr) == 0:
            return 0, None
        buf = self._actions[player] if len(arr) <= len(self._actions[player]) else (SlopAction * len(arr))()
        ctypes.memmove(buf, arr.ctypes.data, arr.nbytes)
        return len(arr), buf

    def step_info(self) -> dict:
        info = SlopStepInfo()
        self._check(self._lib.slop_sim_get_step_info(self._ptr, ctypes.byref(info)))
        return {name: getattr(info, name) for name, _ in SlopStepInfo._fields_}

    # -- observations ------------------------------------------------------------------------

    def observe(self, player: int) -> tuple[np.ndarray, np.ndarray]:
        sp, de = self._spatial[player], self._dense[player]
        self._check(self._lib.slop_sim_get_observation(
            self._ptr, player,
            sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            de.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))
        return sp, de

    def action_mask(self, player: int) -> np.ndarray:
        m = self._mask[player]
        self._check(self._lib.slop_sim_get_action_mask(
            self._ptr, player, m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))))
        return m

    def split_mask(self, flat: np.ndarray) -> dict[str, np.ndarray]:
        """Views of the flat mask as named, shaped blocks."""
        s = self.spec
        H, W = s["map_height"], s["map_width"]

        def block(offset: str, shape: tuple[int, ...]) -> np.ndarray:
            start = s[offset]
            return flat[start:start + int(np.prod(shape))].reshape(shape)

        return {
            "action_type": block("mask_action_type", (s["num_action_types"],)),
            "build": block("mask_build", (s["num_building_types"], H, W)),
            "conveyor": block("mask_conveyor", (H, W)),
            "demolish": block("mask_demolish", (H, W)),
            "recipe_tile": block("mask_recipe_tile", (H, W)),
            "recipe_param": block("mask_recipe_param", (s["num_recipes"],)),
            "produce_tile": block("mask_produce_tile", (H, W)),
            "unit_param": block("mask_unit_param", (s["num_unit_types"],)),
            "rally": block("mask_rally", (H, W)),
        }

    # -- state -------------------------------------------------------------------------------

    def result(self) -> MatchResult:
        w, r = ctypes.c_int32(), ctypes.c_int32()
        s1, s2 = ctypes.c_float(), ctypes.c_float()
        self._check(self._lib.slop_sim_get_result(self._ptr, ctypes.byref(w), ctypes.byref(r),
                                                  ctypes.byref(s1), ctypes.byref(s2)))
        reason = EndReason(r.value)
        return MatchResult(reason != EndReason.NONE, w.value, reason, (s1.value, s2.value))

    def score_milli(self, player: int) -> int:
        return int(self._lib.slop_sim_get_score_milli(self._ptr, player))

    @property
    def tick(self) -> int:
        return int(self._lib.slop_sim_current_tick(self._ptr))

    def state_hash(self) -> int:
        return int(self._lib.slop_sim_state_hash(self._ptr))

    # -- replays ----------------------------------------------------------------------------

    def start_recording(self, player_1: tuple[str, str] = ("player_1", "unknown"),
                        player_2: tuple[str, str] = ("player_2", "unknown")) -> None:
        """Starts recording a replay (must be called at tick 0, right after reset).
        Each player is (name, agent_type)."""
        self._check(self._lib.slop_sim_start_recording(
            self._ptr, player_1[0].encode(), player_1[1].encode(), player_2[0].encode(), player_2[1].encode()))

    def save_replay(self, path: str | Path) -> None:
        self._check(self._lib.slop_sim_save_replay(self._ptr, str(path).encode()))

    # -- helpers -----------------------------------------------------------------------------

    def _names(self, fn, n: int) -> list[str]:
        return [fn(self._ptr, i).decode() for i in range(n)]

    def _error(self) -> str:
        msg = self._lib.slop_last_error()
        return msg.decode() if msg else "unknown error"

    def _check(self, ok: bool) -> None:
        if not ok:
            raise SlopError(self._error())
