"""Parallel matches for experience collection.

Each slot runs one SlopCore match: the learner plays a random side against an opponent
drawn from a weighted pool ("heuristic", "random", "idle", "policy"). Matches restart
automatically with a fresh seed / opponent / side when they end. ctypes releases the GIL
during native calls, so stepping matches in a thread pool uses several cores.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from slop_env.agents import HeuristicAgent, RandomMaskedAgent
from slop_env.core import SlopCore

from .pcg32 import PCG32
from .spec import Layout

OPPONENT_KINDS = ("heuristic", "random", "idle", "policy")


@dataclass
class EpisodeStats:
    opponent: str
    learner: int
    winner: int
    reason: str
    length: int
    ret: float
    score: float
    enemy_score: float

    @property
    def outcome(self) -> float:
        """1 win, 0.5 draw, 0 loss (from the learner's point of view)."""
        return 0.5 if self.winner == 0 else (1.0 if self.winner == self.learner else 0.0)


@dataclass
class _Slot:
    core: SlopCore
    learner: int = 1
    opponent: str = "idle"
    heuristic: HeuristicAgent | None = None
    random_agent: RandomMaskedAgent | None = None
    seed: int = 0
    ret: float = 0.0
    length: int = 0
    prev_diff: int = 0
    finished: list = field(default_factory=list)


class VecMatches:
    def __init__(self, n: int, rng: PCG32, opponents: dict[str, float], score_shaping: float = 0.0,
                 data_dir: str | Path | None = None, threads: int = 8, heuristic_config=None):
        unknown = set(opponents) - set(OPPONENT_KINDS)
        if unknown:
            raise ValueError(f"unknown opponent kinds: {sorted(unknown)}")
        self.rng = rng
        self.kinds = list(opponents)
        self.weights = [float(opponents[k]) for k in self.kinds]
        self.score_shaping = score_shaping
        self.heuristic_config = heuristic_config
        self.slots = [_Slot(core=SlopCore(seed=0, data_dir=data_dir)) for _ in range(n)]
        self.layout = Layout.from_core(self.slots[0].core)
        lay = self.layout
        self.n = n
        self.spatial = np.zeros((n, lay.channels, lay.height, lay.width), dtype=np.float32)
        self.dense = np.zeros((n, lay.dense), dtype=np.float32)
        self.mask = np.zeros((n, lay.mask_size), dtype=np.uint8)
        # observations of "policy" opponents (filled only for those slots)
        self.opp_spatial = np.zeros_like(self.spatial)
        self.opp_dense = np.zeros_like(self.dense)
        self.opp_mask = np.zeros_like(self.mask)
        self.pool = ThreadPoolExecutor(max_workers=max(1, threads))
        for i in range(n):
            self._restart(i)

    # ---- lifecycle -----------------------------------------------------------------------------

    def _restart(self, i: int) -> None:
        s = self.slots[i]
        s.seed = self.rng.next_u32()
        s.learner = 1 + self.rng.randint(2)
        s.opponent = self.kinds[self.rng.choice_weighted(self.weights)]
        s.core.reset(s.seed)
        s.ret, s.length = 0.0, 0
        opp = 3 - s.learner
        if s.opponent == "heuristic":
            if s.heuristic is None or s.heuristic.player != opp:
                s.heuristic = HeuristicAgent(s.core, opp, self.heuristic_config)
            else:
                s.heuristic.reset()
        elif s.opponent == "random":
            s.random_agent = RandomMaskedAgent(s.core, seed=self.rng.next_u32(), noop_prob=0.5)
        s.prev_diff = self._diff(s)

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        for s in self.slots:
            s.core.close()

    @staticmethod
    def _diff(s: _Slot) -> int:
        return s.core.score_milli(s.learner) - s.core.score_milli(3 - s.learner)

    # ---- observation ---------------------------------------------------------------------------

    def policy_opponents(self) -> list[int]:
        return [i for i, s in enumerate(self.slots) if s.opponent == "policy"]

    def observe(self) -> None:
        """Fills spatial / dense / mask for every learner, and opp_* for policy opponents."""
        def one(i: int) -> None:
            s = self.slots[i]
            sp, de = s.core.observe(s.learner)
            self.spatial[i], self.dense[i] = sp, de
            self.mask[i] = s.core.action_mask(s.learner)
            if s.opponent == "policy":
                sp, de = s.core.observe(3 - s.learner)
                self.opp_spatial[i], self.opp_dense[i] = sp, de
                self.opp_mask[i] = s.core.action_mask(3 - s.learner)
        list(self.pool.map(one, range(self.n)))

    # ---- stepping ------------------------------------------------------------------------------

    def step(self, learner_rows: np.ndarray, opponent_rows: dict[int, np.ndarray] | None = None):
        """Advances every match by one decision. Returns (rewards [n], dones [n], finished
        EpisodeStats list). Finished matches restart; their next observation is a new match."""
        opponent_rows = opponent_rows or {}
        rewards = np.zeros(self.n, dtype=np.float32)
        dones = np.zeros(self.n, dtype=bool)

        def one(i: int):
            s = self.slots[i]
            mine = learner_rows[i:i + 1]
            if s.opponent == "heuristic":
                theirs = s.heuristic.act()
            elif s.opponent == "random":
                theirs = s.random_agent.act(s.core.action_mask(3 - s.learner))
            elif s.opponent == "policy":
                theirs = opponent_rows.get(i)
            else:
                theirs = None
            p1, p2 = (mine, theirs) if s.learner == 1 else (theirs, mine)
            running = s.core.step(p1, p2)
            r = 0.0
            if self.score_shaping:
                d = self._diff(s)
                r += self.score_shaping * (d - s.prev_diff) / 1_000_000.0  # milli-points -> thousands of points
                s.prev_diff = d
            stats = None
            if not running:
                res = s.core.result()
                r += 0.0 if res.winner == 0 else (1.0 if res.winner == s.learner else -1.0)
                s.ret += r
                s.length += 1
                stats = EpisodeStats(s.opponent, s.learner, res.winner, res.reason.name.lower(), s.length, s.ret,
                                     res.scores[s.learner - 1], res.scores[2 - s.learner])
            else:
                s.ret += r
                s.length += 1
            return i, r, not running, stats

        finished = []
        for i, r, done, stats in self.pool.map(one, range(self.n)):
            rewards[i], dones[i] = r, done
            if stats is not None:
                finished.append(stats)
                self._restart(i)  # rng use stays on the main thread -> deterministic order
        return rewards, dones, finished
