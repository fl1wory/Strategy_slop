"""Training pipeline: masked policy, rollouts, PPO update, behaviour cloning, checkpoints.
Small and on CPU so it runs anywhere; GPU training uses the same code paths."""

import json
import math

import jsonschema
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from slop_env._native import REPO_ROOT  # noqa: E402
from slop_env.core import ActionType, SlopCore  # noqa: E402
from slop_train.bc import collect_demos, train_bc  # noqa: E402
from slop_train.checkpoint import latest_model_file, load_policy  # noqa: E402
from slop_train.evaluate import evaluate  # noqa: E402
from slop_train.model import SlopPolicy  # noqa: E402
from slop_train.pcg32 import PCG32  # noqa: E402
from slop_train.ppo import PPOConfig, PPOTrainer  # noqa: E402
from slop_train.rollout import VecMatches  # noqa: E402
from slop_train.spec import Layout  # noqa: E402

SCHEMAS = REPO_ROOT / "data" / "schemas"


@pytest.fixture(scope="module")
def layout():
    core = SlopCore(seed=1)
    lay = Layout.from_core(core)
    core.close()
    return lay


def small_model(layout, seed=0):
    torch.manual_seed(seed)
    return SlopPolicy(layout, width=8, hidden=32)


def test_pcg32_matches_reference_and_roundtrips():
    # Reference: pcg32-global demo (seed 42, stream 54)
    r = PCG32(42, 54)
    assert [r.next_u32() for _ in range(3)] == [0xA15C02B7, 0x7B47F409, 0xBA1D3330]
    s = PCG32(7)
    for _ in range(5):
        s.next_u32()
    t = PCG32.from_state(s.state_dict())
    assert [s.next_u32() for _ in range(4)] == [t.next_u32() for _ in range(4)]
    assert all(0 <= s.randint(3) < 3 for _ in range(100))


def test_sampled_actions_respect_every_mask(layout):
    model = small_model(layout)
    core = SlopCore(seed=3)
    # Give the player resources so many action types are available
    bufs = []
    for p in (1, 2):
        sp, de = core.observe(p)
        bufs.append((sp.copy(), de.copy(), core.action_mask(p).copy()))
    sp = torch.from_numpy(np.stack([b[0] for b in bufs] * 8))
    de = torch.from_numpy(np.stack([b[1] for b in bufs] * 8))
    mk = torch.from_numpy(np.stack([b[2] for b in bufs] * 8))
    out = model.act(sp, de, mk)
    rows = model.to_rows(out).numpy()
    for i, row in enumerate(rows):
        flat = mk[i].numpy()
        t, x, y, p = (int(v) for v in row)
        assert flat[layout.off_type + t] == 1
        if t != ActionType.NOOP:
            off = layout.plane_offset(t, p)
            assert flat[off + y * layout.width + x] == 1, (t, x, y, p)

    # evaluate() reproduces act()'s log-probabilities
    logp, ent, v = model.evaluate(sp, de, out["type_mask"], out["param_mask"], out["tile_mask"],
                                  out["type"], out["param"], out["tile"])
    assert torch.allclose(logp, out["logp"], atol=1e-4)
    assert torch.all(ent >= -1e-5) and torch.isfinite(v).all()
    core.close()


def test_rollouts_are_never_rejected_and_reset_automatically(layout):
    env = VecMatches(3, PCG32(5), {"heuristic": 1, "random": 1, "idle": 1}, score_shaping=0.25, threads=3)
    model = small_model(layout)
    total_rejected = 0
    for _ in range(25):
        env.observe()
        out = model.act(torch.from_numpy(env.spatial), torch.from_numpy(env.dense), torch.from_numpy(env.mask))
        rewards, dones, finished = env.step(model.to_rows(out).numpy())
        for s in env.slots:
            info = s.core.step_info()
            total_rejected += info["rejected_p1"] if s.learner == 1 else info["rejected_p2"]
        assert np.isfinite(rewards).all()
    assert total_rejected == 0
    env.close()


def test_ppo_iteration_updates_the_policy(tmp_path):
    cfg = PPOConfig(n_envs=2, n_steps=6, epochs=1, minibatch=6, width=8, hidden=32, device="cpu", amp=False,
                    threads=2, opponents={"idle": 1.0, "policy": 1.0}, snapshot_every=1, checkpoint_every=1000)
    trainer = PPOTrainer(cfg, tmp_path / "run")
    before = [p.detach().clone() for p in trainer.model.parameters()]
    rows = trainer.train(2)
    assert len(rows) == 2
    assert any(k.startswith("score_") for k in rows[-1]) or rows[-1]["episodes"] == 0
    for k in ("policy_loss", "value_loss", "entropy", "approx_kl"):
        assert math.isfinite(rows[-1][k]), k
    assert any(not torch.equal(a, b) for a, b in zip(before, trainer.model.parameters()))
    assert trainer.counters["global_step"] == 2 * 2 * 6
    assert (tmp_path / "run" / "metrics.jsonl").read_text().count("\n") == 2

    # Checkpoint: schema-valid, resumable to identical weights and counters
    ckpt = trainer.save()
    doc = json.loads((ckpt / "checkpoint.json").read_text())
    jsonschema.validate(doc, json.loads((SCHEMAS / "training_checkpoint.schema.json").read_text()))
    meta = json.loads((ckpt / doc["models_manifest"][0]["metadata_file"]).read_text())
    jsonschema.validate(meta, json.loads((SCHEMAS / "model_metadata.schema.json").read_text()))
    assert len(doc["models_manifest"]) >= 2  # current policy + self-play snapshots

    other = PPOTrainer(cfg, tmp_path / "run2")
    other.resume(trainer.run_dir / "checkpoints" / "latest")
    assert other.counters == trainer.counters
    assert (other.rng.state, other.rng.inc) == (trainer.rng.state, trainer.rng.inc)
    for a, b in zip(trainer.model.state_dict().values(), other.model.state_dict().values()):
        assert torch.equal(a, b)
    trainer.close()
    other.close()


def test_load_policy_rejects_spec_mismatch(tmp_path, layout):
    cfg = PPOConfig(n_envs=1, n_steps=2, epochs=1, minibatch=2, width=8, hidden=32, device="cpu", amp=False,
                    threads=1, opponents={"idle": 1.0}, checkpoint_every=1000)
    trainer = PPOTrainer(cfg, tmp_path / "run")
    trainer.train(1)
    ckpt = trainer.save()
    trainer.close()
    weights = latest_model_file(ckpt)
    assert isinstance(load_policy(weights, layout), SlopPolicy)
    meta_file = weights.with_suffix(".json")
    meta = json.loads(meta_file.read_text())
    meta["obs_spec_hash"] = "0" * 64
    meta_file.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="ERR_OBSERVATION_SPEC_MISMATCH"):
        load_policy(weights, layout)


def test_behaviour_cloning_fits_the_teacher(layout):
    data = collect_demos(1, PCG32(3), keep_noop=0.05, opponents=("idle",), max_decisions=120)
    n = len(data["type"])
    assert n > 10
    assert (data["type"] != 0).sum() >= 8  # the teacher builds its economy early
    model = small_model(layout, seed=1)
    losses = train_bc(model, data, epochs=6, lr=2e-3, batch=16)
    assert losses[-1] < losses[0] * 0.8, losses


def test_evaluation_runs_both_sides(layout):
    model = small_model(layout)
    res = evaluate(model, "idle", games=2, seed=11)
    assert res["games"] == 2 and res["rejected"] == 0
    assert {r["learner"] for r in res["results"]} == {1, 2}


def test_value_warmup_freezes_policy_and_teacher_kl_anchors(tmp_path, layout):
    init = tmp_path / "init.pt"
    torch.save({"state_dict": small_model(layout, seed=4).state_dict()}, init)
    cfg = PPOConfig(n_envs=2, n_steps=6, epochs=1, minibatch=6, width=8, hidden=32, device="cpu", amp=False,
                    threads=2, opponents={"idle": 1.0}, checkpoint_every=1000,
                    value_warmup=1, teacher_kl=0.5, teacher_kl_decay=4)
    trainer = PPOTrainer(cfg, tmp_path / "run", init_weights=init)
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    row = trainer.train(1)[0]
    after = trainer.model.state_dict()
    assert row["value_warmup"] == 1.0 and "teacher_kl" not in row
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed and all(k.startswith("value_head.") for k in changed), changed

    row = trainer.train(1)[0]  # first real update: teacher KL active, policy starts to move
    assert row["value_warmup"] == 0.0 and row["teacher_kl_weight"] == 0.5
    assert trainer.teacher_kl_weight() == pytest.approx(0.5 * (1 - 1 / 4))
    assert math.isfinite(row["teacher_kl"]) and row["teacher_kl"] >= 0
    assert any(not torch.equal(before[k], trainer.model.state_dict()[k]) for k in before
               if not k.startswith("value_head."))
    trainer.close()


def test_dagger_round_labels_student_states_and_shards_roundtrip(tmp_path, layout):
    from slop_train.dagger import ShardSet, betas, collect_round, write_shard

    assert betas(5) == [1.0, 0.5, 0.25, 0.0, 0.0]
    student = small_model(layout, seed=2)
    buf, games = collect_round(student, games=2, beta=0.0, rng=PCG32(9), parallel=2, opponents=("idle",),
                               max_decisions=60)
    assert len(games) == 2 and all(g["student_share"] == 1.0 for g in games)
    n0 = write_shard(buf, tmp_path / "round_00")
    assert n0 > 0
    # every stored label is legal under the stored masks
    for t, p, tile, tm, pm, lm in zip(buf["type"], buf["param"], buf["tile"], buf["type_mask"],
                                      buf["param_mask"], buf["tile_mask"]):
        assert tm[t] and pm[p] and lm[tile]

    buf2, _ = collect_round(None, games=1, beta=1.0, rng=PCG32(10), parallel=1, opponents=("idle",),
                            max_decisions=40)
    n1 = write_shard(buf2, tmp_path / "round_01")
    data = ShardSet([tmp_path / "round_00", tmp_path / "round_01"])
    assert len(data) == n0 + n1
    idx = np.array([n0 + n1 - 1, 0, n0, 1])
    b = data.batch(idx)
    assert b["type"][0] == buf2["type"][-1] and b["type"][1] == buf["type"][0]
    assert np.array_equal(b["spatial"][2], buf2["spatial"][0])
    assert np.array_equal(b["tile_mask"][3], buf["tile_mask"][1])

    model = small_model(layout, seed=3)
    losses = train_bc(model, data, epochs=4, lr=2e-3, batch=16)
    assert all(math.isfinite(x) for x in losses) and losses[-1] < losses[0]


def test_detach_value_keeps_value_loss_out_of_the_torso(tmp_path):
    seen = []
    for detach in (True, False):
        cfg = PPOConfig(n_envs=2, n_steps=6, epochs=1, minibatch=6, width=8, hidden=32, device="cpu", amp=False,
                        threads=2, opponents={"idle": 1.0}, checkpoint_every=1000, detach_value=detach)
        trainer = PPOTrainer(cfg, tmp_path / f"run{detach}")
        trainer.collect()
        value = trainer.model.value
        trainer.model.value = lambda h, value=value: (seen.append((detach, h.requires_grad)), value(h))[1]
        trainer.update()
        trainer.close()
    assert (True, True) not in seen and (False, True) in seen
