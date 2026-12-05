"""PettingZoo ParallelEnv over the Slop simulation core."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from .core import SlopCore

AGENTS = ("player_1", "player_2")
_PLAYER = {"player_1": 1, "player_2": 2}


class SlopParallelEnv(ParallelEnv):
    """Two-player simultaneous-move environment.

    Observation (per agent, egocentric — both agents see their own core top-left):
        {"spatial": float32 [C, H, W], "dense": float32 [64], "mask": uint8 [mask_size]}
    `mask` is the factored action mask (see SlopCore.split_mask); it is not in the flat
    `action_space.sample(mask=...)` format, hence not called "action_mask".
    Action (per agent): int array [K, 4] of (action_type, tile_x, tile_y, param), K = max actions
        per decision; rows with action_type 0 are no-ops.
    Reward: +1 win / -1 loss / 0 draw at the end of the match, plus optional shaping
        `score_shaping * Δ(own score - enemy score)` in net-worth points every step.
    One env step = `action_interval_ticks` simulation ticks (0.5 s by default).
    """

    metadata = {"name": "slop_v0", "render_modes": [], "is_parallelizable": True}

    def __init__(self, seed: int = 1337, data_dir: str | Path | None = None,
                 score_shaping: float = 0.0, copy_observations: bool = True,
                 replay_dir: str | Path | None = None,
                 player_names: tuple[tuple[str, str], tuple[str, str]] = (("player_1", "agent"), ("player_2", "agent"))):
        self.core = SlopCore(seed=seed, data_dir=data_dir)
        self._seed = seed
        self.score_shaping = float(score_shaping)
        self.copy_observations = copy_observations
        self.replay_dir = Path(replay_dir) if replay_dir is not None else None
        self.player_names = player_names
        self.last_replay_path: Path | None = None
        self._episode = 0
        self.possible_agents = list(AGENTS)
        self.agents: list[str] = []

        s = self.core.spec
        self._k = s["max_actions_per_step"]
        self._obs_space = spaces.Dict({
            "spatial": spaces.Box(-1.0, 1.0, shape=self.core.spatial_shape, dtype=np.float32),
            "dense": spaces.Box(-np.inf, np.inf, shape=(s["dense_size"],), dtype=np.float32),
            "mask": spaces.Box(0, 1, shape=(s["mask_size"],), dtype=np.uint8),
        })
        nvec = np.tile(np.array([s["num_action_types"], s["map_width"], s["map_height"], s["param_size"]],
                                dtype=np.int64), (self._k, 1))
        self._act_space = spaces.MultiDiscrete(nvec)
        self._last_diff = 0

    # PettingZoo API ------------------------------------------------------------------------

    def observation_space(self, agent: str) -> spaces.Space:
        return self._obs_space

    def action_space(self, agent: str) -> spaces.Space:
        return self._act_space

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._seed = int(seed)
        self.core.reset(self._seed)
        self._episode += 1
        if self.replay_dir is not None:
            self.core.start_recording(*self.player_names)
        self.agents = list(self.possible_agents)
        self._last_diff = self._score_diff(1)
        obs = {a: self._observe(a) for a in self.agents}
        infos = {a: self._info(a) for a in self.agents}
        return obs, infos

    def step(self, actions: dict):
        if not self.agents:
            raise RuntimeError("step() called on a finished episode; call reset()")
        p1 = self._rows(actions.get("player_1"))
        p2 = self._rows(actions.get("player_2"))
        running = self.core.step(p1, p2)

        rewards = {a: 0.0 for a in self.agents}
        if self.score_shaping:
            diff = self._score_diff(1)
            delta = (diff - self._last_diff) / 1000.0
            self._last_diff = diff
            rewards["player_1"] += self.score_shaping * delta
            rewards["player_2"] -= self.score_shaping * delta

        result = self.core.result()
        if not running:
            for a in self.agents:
                p = _PLAYER[a]
                rewards[a] += 0.0 if result.winner == 0 else (1.0 if result.winner == p else -1.0)

        obs = {a: self._observe(a) for a in self.agents}
        infos = {a: self._info(a) for a in self.agents}
        terminations = {a: not running for a in self.agents}
        truncations = {a: False for a in self.agents}
        if not running:
            self.agents = []
            if self.replay_dir is not None:
                self.replay_dir.mkdir(parents=True, exist_ok=True)
                self.last_replay_path = self.replay_dir / f"match_seed{self._seed}_ep{self._episode}.replay.json"
                self.core.save_replay(self.last_replay_path)
        return obs, rewards, terminations, truncations, infos

    def render(self):
        return None

    def close(self):
        self.core.close()

    def state(self) -> np.ndarray:
        """Global state: player 1's (world-frame) spatial observation."""
        spatial, _ = self.core.observe(1)
        return spatial.copy()

    # helpers -------------------------------------------------------------------------------

    def _rows(self, a) -> np.ndarray | None:
        if a is None:
            return None
        return np.asarray(a, dtype=np.int64).reshape(-1, 4).clip(0, 255).astype(np.uint8)

    def _observe(self, agent: str) -> dict:
        p = _PLAYER[agent]
        spatial, dense = self.core.observe(p)
        mask = self.core.action_mask(p)
        if self.copy_observations:
            spatial, dense, mask = spatial.copy(), dense.copy(), mask.copy()
        return {"spatial": spatial, "dense": dense, "mask": mask}

    def _score_diff(self, player: int) -> int:
        enemy = 2 if player == 1 else 1
        return self.core.score_milli(player) - self.core.score_milli(enemy)

    def _info(self, agent: str) -> dict:
        p = _PLAYER[agent]
        st = self.core.step_info()
        res = self.core.result()
        return {
            "tick": st["current_tick"],
            "rejected": st["rejected_p1"] if p == 1 else st["rejected_p2"],
            "score": res.scores[p - 1],
            "enemy_score": res.scores[2 - p],
            "winner": res.winner,
            "reason": res.reason.name.lower(),
        }


def parallel_env(**kwargs) -> SlopParallelEnv:
    return SlopParallelEnv(**kwargs)
