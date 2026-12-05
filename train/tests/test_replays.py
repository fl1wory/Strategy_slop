"""Replays: recording from Python, schema conformance, cross-process verification."""

import json
import subprocess
from pathlib import Path

import jsonschema
import pytest

from slop_env import SlopParallelEnv, verify_replay
from slop_env._native import REPO_ROOT
from slop_env.agents import RandomMaskedAgent

SCHEMA = json.loads((REPO_ROOT / "data" / "schemas" / "match_replay.schema.json").read_text())
CLI = REPO_ROOT / "build" / "tools" / "slop_replay"


def play_recorded_match(replay_dir: Path, seed: int) -> Path:
    env = SlopParallelEnv(seed=seed, replay_dir=replay_dir,
                          player_names=(("bot_a", "random_masked"), ("bot_b", "random_masked")))
    obs, _ = env.reset()
    bots = {a: RandomMaskedAgent(env.core, seed=seed + i, noop_prob=0.5) for i, a in enumerate(env.agents)}
    while env.agents:
        obs, *_ = env.step({a: bots[a].act(obs[a]["mask"]) for a in env.agents})
    path = env.last_replay_path
    env.close()
    assert path is not None and path.is_file()
    return path


@pytest.fixture(scope="module")
def replay_file(tmp_path_factory) -> Path:
    return play_recorded_match(tmp_path_factory.mktemp("replays"), seed=4242)


def test_replay_matches_schema(replay_file):
    doc = json.loads(replay_file.read_text())
    jsonschema.validate(doc, SCHEMA)
    header = doc["match_header"]
    assert header["seed"] == 4242
    assert header["player_1"]["name"] == "bot_a"
    assert doc["state_checkpoints"][0]["tick"] == 0
    assert doc["state_checkpoints"][-1]["tick"] == doc["match_outcome"]["finish_tick"]
    assert len(doc["command_log"]) > 100


def test_replay_verifies_in_process(replay_file):
    report = verify_replay(replay_file)
    assert report["ok"], report["message"]
    assert report["desync_tick"] is None
    doc = json.loads(replay_file.read_text())
    assert report["checkpoints_verified"] == len(doc["state_checkpoints"])
    assert report["winner"] == doc["match_outcome"]["winner_player_id"]


@pytest.mark.skipif(not CLI.is_file(), reason="slop_replay not built")
def test_replay_verifies_in_a_separate_process(replay_file):
    """Recorded through ctypes in this process, re-simulated by an independent binary."""
    out = subprocess.run([str(CLI), "verify", str(replay_file)], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.startswith("OK")

    info = subprocess.run([str(CLI), "info", str(replay_file)], capture_output=True, text=True)
    assert info.returncode == 0
    assert "bot_a (random_masked)" in info.stdout


@pytest.mark.skipif(not CLI.is_file(), reason="slop_replay not built")
def test_tampered_replay_is_rejected(replay_file, tmp_path):
    doc = json.loads(replay_file.read_text())
    # Move the first build (mask-valid, so it was accepted): the world must diverge.
    entry, cmd = next((e, c) for e in doc["command_log"] for c in e["commands"] if c["command_type"] == "build")
    cmd["tile_x"] = (cmd["tile_x"] + 1) % 128
    tampered_tick = entry["tick"]
    bad = tmp_path / "tampered.replay.json"
    bad.write_text(json.dumps(doc))

    out = subprocess.run([str(CLI), "verify", str(bad)], capture_output=True, text=True)
    assert out.returncode == 1, out.stdout
    assert "desync" in out.stdout
    report = verify_replay(bad)
    assert not report["ok"]
    assert report["desync_tick"] is not None and report["desync_tick"] > tampered_tick
    assert report["desync_tick"] <= (tampered_tick // 100 + 1) * 100


def test_recording_is_reproducible(tmp_path):
    a = play_recorded_match(tmp_path / "a", seed=77)
    b = play_recorded_match(tmp_path / "b", seed=77)
    assert a.read_bytes() == b.read_bytes()
