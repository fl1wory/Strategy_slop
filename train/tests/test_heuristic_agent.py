"""Scripted baseline through Python."""

import json

import jsonschema
import pytest

from slop_env import SlopError, SlopParallelEnv
from slop_env._native import REPO_ROOT
from slop_env.agents import HeuristicAgent, RandomMaskedAgent

SCHEMA = json.loads((REPO_ROOT / "data" / "schemas" / "heuristic_agent_config.schema.json").read_text())


def test_default_config_matches_schema():
    jsonschema.validate(json.loads(HeuristicAgent.DEFAULT_CONFIG.read_text()), SCHEMA)


def test_bad_config_is_rejected():
    env = SlopParallelEnv(seed=1)
    with pytest.raises(SlopError, match="heuristic config"):
        HeuristicAgent(env.core, 1, {"agent_name": "x", "version": "1"})


def play(env, agents):
    obs, _ = env.reset()
    for a in agents.values():
        if isinstance(a, HeuristicAgent):
            a.reset()
    infos = {}
    while env.agents:
        actions = {name: agents[name].act(obs[name]["mask"]) if name in agents else None for name in env.agents}
        obs, _, _, _, infos = env.step(actions)
        for name in agents:
            if isinstance(agents[name], HeuristicAgent):
                assert infos[name]["rejected"] == 0
    return infos["player_1"]


def test_heuristic_beats_random_from_either_side():
    env = SlopParallelEnv(seed=5)
    bot = HeuristicAgent(env.core, 1, HeuristicAgent.DEFAULT_CONFIG)
    rnd = RandomMaskedAgent(env.core, seed=0, noop_prob=0.3)
    info = play(env, {"player_1": bot, "player_2": rnd})
    assert info["winner"] == 1 and info["reason"] == "core_destroyed"

    bot2 = HeuristicAgent(env.core, 2)
    rnd2 = RandomMaskedAgent(env.core, seed=1, noop_prob=0.3)
    info = play(env, {"player_1": rnd2, "player_2": bot2})
    assert info["winner"] == 2 and info["reason"] == "core_destroyed"


def test_reset_allows_reuse_across_episodes():
    env = SlopParallelEnv(seed=8)
    bot = HeuristicAgent(env.core, 1)
    first = play(env, {"player_1": bot})
    second = play(env, {"player_1": bot})
    assert first == second  # same seed, fresh plans -> identical match
