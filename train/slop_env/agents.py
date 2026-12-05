"""Baseline agents."""

from __future__ import annotations

import numpy as np

from .core import ActionType, SlopCore


class RandomMaskedAgent:
    """Issues up to `actions_per_step` random orders that are valid according to the mask.

    Useful as a smoke-test opponent and as a sanity baseline for training.
    `noop_prob` is the chance of skipping each order slot.
    """

    def __init__(self, core: SlopCore, seed: int = 0, actions_per_step: int = 1, noop_prob: float = 0.0):
        self.core = core
        self.rng = np.random.default_rng(seed)
        self.k = min(actions_per_step, core.spec["max_actions_per_step"])
        self.noop_prob = noop_prob

    def act(self, flat_mask: np.ndarray) -> np.ndarray:
        rows = np.zeros((self.k, 4), dtype=np.uint8)
        m = self.core.split_mask(flat_mask)
        for i in range(self.k):
            if self.rng.random() < self.noop_prob:
                continue
            rows[i] = self._sample(m)
        return rows

    def _sample(self, m: dict[str, np.ndarray]) -> tuple[int, int, int, int]:
        types = np.flatnonzero(m["action_type"][1:]) + 1
        if len(types) == 0:
            return (0, 0, 0, 0)
        t = ActionType(int(self.rng.choice(types)))

        def tile(plane: np.ndarray) -> tuple[int, int]:
            ys, xs = np.nonzero(plane)
            j = self.rng.integers(len(xs))
            return int(xs[j]), int(ys[j])

        def param(vec: np.ndarray) -> int:
            return int(self.rng.choice(np.flatnonzero(vec)))

        if t == ActionType.BUILD:
            btypes = np.flatnonzero(m["build"].reshape(len(m["build"]), -1).any(axis=1))
            b = int(self.rng.choice(btypes))
            return (t, *tile(m["build"][b]), b)
        if t == ActionType.BUILD_CONVEYOR:
            return (t, *tile(m["conveyor"]), int(self.rng.integers(4)))
        if t == ActionType.DEMOLISH:
            return (t, *tile(m["demolish"]), 0)
        if t == ActionType.SET_RECIPE:
            return (t, *tile(m["recipe_tile"]), param(m["recipe_param"]))
        if t == ActionType.PRODUCE_UNIT:
            return (t, *tile(m["produce_tile"]), param(m["unit_param"]))
        return (t, *tile(m["rally"]), 0)
