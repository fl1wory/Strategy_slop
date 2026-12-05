"""End-to-end tests of libslop_core.so through Python (ctypes + PettingZoo)."""

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from slop_env import ActionType, EndReason, SlopCore, SlopError, SlopParallelEnv
from slop_env.agents import RandomMaskedAgent


@pytest.fixture
def env():
    e = SlopParallelEnv(seed=1337)
    yield e
    e.close()


def test_bad_data_dir_raises():
    with pytest.raises(SlopError, match="does not exist"):
        SlopCore(data_dir="/no/such/dir")


def test_spec_and_names():
    core = SlopCore(seed=1)
    s = core.spec
    assert core.spatial_shape == (19, 128, 128)
    assert s["dense_size"] == 64
    assert s["action_interval_ticks"] == 15
    assert core.building_types[0] == "core"
    assert "turret" in core.building_types
    assert core.unit_types == ["scout_unit", "tank_unit"]
    masks = core.split_mask(core.action_mask(1))
    assert masks["build"].shape == (9, 128, 128)
    assert masks["action_type"][ActionType.NOOP] == 1


def test_reset_observations_are_symmetric(env):
    obs, infos = env.reset(seed=1337)
    assert set(obs) == {"player_1", "player_2"}
    o1, o2 = obs["player_1"], obs["player_2"]
    assert o1["spatial"].dtype == np.float32 and o1["spatial"].shape == (19, 128, 128)
    assert env.observation_space("player_1").contains(o1)
    np.testing.assert_array_equal(o1["spatial"], o2["spatial"])
    np.testing.assert_array_equal(o1["dense"], o2["dense"])
    np.testing.assert_array_equal(o1["mask"], o2["mask"])
    assert infos["player_1"]["tick"] == 0
    assert infos["player_1"]["score"] == pytest.approx(610.0)


def test_observations_are_copies(env):
    obs, _ = env.reset()
    before = obs["player_1"]["dense"].copy()
    env.step({"player_1": [[ActionType.SET_RALLY, 40, 40, 0]]})
    np.testing.assert_array_equal(obs["player_1"]["dense"], before)


def test_masked_random_play_is_never_rejected(env):
    env.reset(seed=7)
    agents = {a: RandomMaskedAgent(env.core, seed=i, actions_per_step=1) for i, a in enumerate(env.agents)}
    obs, _ = env.reset(seed=7)
    for _ in range(150):
        actions = {a: agents[a].act(obs[a]["mask"]) for a in env.agents}
        obs, rewards, terms, truncs, infos = env.step(actions)
        for a in infos:
            assert infos[a]["rejected"] == 0, (a, actions[a])
        if not env.agents:
            break


def test_deterministic_replay():
    def run():
        e = SlopParallelEnv(seed=99)
        obs, _ = e.reset()
        bots = {a: RandomMaskedAgent(e.core, seed=5 + i) for i, a in enumerate(e.agents)}
        for _ in range(60):
            obs, *_ = e.step({a: bots[a].act(obs[a]["mask"]) for a in e.agents})
        h = e.core.state_hash()
        e.close()
        return h

    assert run() == run()


def test_idle_match_times_out_as_draw():
    e = SlopParallelEnv(seed=3)
    e.reset()
    steps, total = 0, {"player_1": 0.0, "player_2": 0.0}
    while e.agents:
        obs, rewards, terms, truncs, infos = e.step({})
        for a, r in rewards.items():
            total[a] += r
        steps += 1
    assert steps == 18000 // 15
    assert infos["player_1"]["reason"] == "draw"
    assert terms["player_1"] and terms["player_2"]
    assert total == {"player_1": 0.0, "player_2": 0.0}
    assert e.core.result().reason == EndReason.DRAW
    with pytest.raises(RuntimeError):
        e.step({})


def test_score_shaping_is_zero_sum(env):
    env.score_shaping = 1.0
    env.reset()
    # Player 1 spends 4 plates on a wall: score unchanged (items -> building), so 0 reward
    wall = env.core.building_types.index("wall")
    _, rewards, *_ = env.step({"player_1": [[ActionType.BUILD, 22, 22, wall]]})
    assert rewards["player_1"] == pytest.approx(-rewards["player_2"])


def test_pettingzoo_parallel_api():
    e = SlopParallelEnv(seed=11)
    parallel_api_test(e, num_cycles=40)
    e.close()
