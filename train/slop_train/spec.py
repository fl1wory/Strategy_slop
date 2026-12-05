"""Action / observation layout helpers shared by the model, rollouts and checkpoints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from slop_env.core import ActionType, SlopCore

N_TYPES = 7
# Action types whose `param` is chosen by the policy
PARAM_TYPES = (ActionType.BUILD, ActionType.BUILD_CONVEYOR, ActionType.SET_RECIPE, ActionType.PRODUCE_UNIT)
# Action types that target a tile
LOC_TYPES = (ActionType.BUILD, ActionType.BUILD_CONVEYOR, ActionType.DEMOLISH, ActionType.SET_RECIPE,
             ActionType.PRODUCE_UNIT, ActionType.SET_RALLY)


@dataclass(frozen=True)
class Layout:
    """Shapes and mask offsets for one simulation config (from SlopCore.spec)."""
    channels: int
    height: int
    width: int
    dense: int
    param_size: int
    n_buildings: int
    n_recipes: int
    n_units: int
    mask_size: int
    off_type: int
    off_build: int
    off_conveyor: int
    off_demolish: int
    off_recipe_tile: int
    off_recipe_param: int
    off_produce_tile: int
    off_unit_param: int
    off_rally: int

    @classmethod
    def from_core(cls, core: SlopCore) -> "Layout":
        s = core.spec
        return cls(
            channels=s["spatial_channels"], height=s["map_height"], width=s["map_width"], dense=s["dense_size"],
            param_size=s["param_size"], n_buildings=s["num_building_types"], n_recipes=s["num_recipes"],
            n_units=s["num_unit_types"], mask_size=s["mask_size"], off_type=s["mask_action_type"],
            off_build=s["mask_build"], off_conveyor=s["mask_conveyor"], off_demolish=s["mask_demolish"],
            off_recipe_tile=s["mask_recipe_tile"], off_recipe_param=s["mask_recipe_param"],
            off_produce_tile=s["mask_produce_tile"], off_unit_param=s["mask_unit_param"], off_rally=s["mask_rally"],
        )

    @property
    def hw(self) -> int:
        return self.height * self.width

    # ---- mask decomposition (numpy, per env) ----------------------------------------------

    def param_masks(self, flat: np.ndarray) -> np.ndarray:
        """[N_TYPES, param_size] bool: which params are valid for each action type.
        Types without a param get a single valid dummy (index 0)."""
        hw = self.hw
        out = np.zeros((N_TYPES, self.param_size), dtype=bool)
        out[:, 0] = True
        planes = flat[self.off_build:self.off_build + self.n_buildings * hw].reshape(self.n_buildings, hw)
        out[ActionType.BUILD] = False
        out[ActionType.BUILD, :self.n_buildings] = planes.any(axis=1)
        out[ActionType.BUILD_CONVEYOR, :4] = True
        out[ActionType.SET_RECIPE] = False
        out[ActionType.SET_RECIPE, :self.n_recipes] = flat[self.off_recipe_param:self.off_recipe_param + self.n_recipes] != 0
        out[ActionType.PRODUCE_UNIT] = False
        out[ActionType.PRODUCE_UNIT, :self.n_units] = flat[self.off_unit_param:self.off_unit_param + self.n_units] != 0
        # Never leave a row empty (the type mask already rules such a type out)
        empty = ~out.any(axis=1)
        out[empty, 0] = True
        return out

    def plane_offset(self, action_type: int, param: int) -> int:
        """Byte offset of the tile plane for (type, param); -1 for no-op."""
        t = ActionType(action_type)
        if t == ActionType.BUILD:
            return self.off_build + param * self.hw
        return {
            ActionType.BUILD_CONVEYOR: self.off_conveyor,
            ActionType.DEMOLISH: self.off_demolish,
            ActionType.SET_RECIPE: self.off_recipe_tile,
            ActionType.PRODUCE_UNIT: self.off_produce_tile,
            ActionType.SET_RALLY: self.off_rally,
        }.get(t, -1)

    # ---- spec fingerprints (docs/07 §5.1) ---------------------------------------------------

    def obs_spec(self) -> dict:
        return {"spatial": [self.channels, self.height, self.width], "dense": self.dense, "frame": "egocentric",
                "dtype": "float32", "version": 1}

    def act_spec(self) -> dict:
        return {"types": N_TYPES, "param_size": self.param_size, "tiles": [self.height, self.width],
                "actions_per_step": 1, "mask_size": self.mask_size,
                "offsets": [self.off_type, self.off_build, self.off_conveyor, self.off_demolish,
                            self.off_recipe_tile, self.off_recipe_param, self.off_produce_tile,
                            self.off_unit_param, self.off_rally], "version": 1}

    def obs_spec_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.obs_spec(), sort_keys=True).encode()).hexdigest()

    def act_spec_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.act_spec(), sort_keys=True).encode()).hexdigest()


def needs_param(t: int) -> bool:
    return t in PARAM_TYPES


def needs_loc(t: int) -> bool:
    return t in LOC_TYPES
