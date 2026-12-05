"""Checkpoints in the docs/07 §1 / §3 layout.

<dir>/
  checkpoint.json        training_checkpoint.schema.json (counters, PCG32 state, manifest)
  optimizer.pt           optimizer state + torch / numpy RNG states + trainer extras
  <model_id>.pt          policy weights (torch state_dict)
  <model_id>.json        model_metadata.schema.json (spec hashes, architecture, stats)

Weights are stored as a torch state_dict rather than the SLOPNN01 .bin of docs/07 §1.1:
that format describes plain MLP layers, while the policy is convolutional. A .bin exporter
belongs to the C++ inference engine (nn/), which does not exist yet.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import subprocess
from pathlib import Path

import torch

from slop_env._native import REPO_ROOT

from .model import SlopPolicy
from .pcg32 import PCG32
from .spec import Layout

CHECKPOINT_VERSION = 1


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=5)
        return out.stdout.strip()[:16] or "unknown"
    except Exception:  # noqa: BLE001 - metadata only
        return "unknown"


def elo_from_win_rate(win_rate: float, reference: float = 1000.0) -> float:
    """Elo implied by a score against a reference opponent rated `reference` (clipped)."""
    w = min(max(win_rate, 0.01), 0.99)
    return reference + 400.0 * math.log10(w / (1.0 - w))


def model_metadata(model: SlopPolicy, model_id: str, stats: dict, seed: int, run_id: str) -> dict:
    lay = model.layout
    return {
        "model_name": model_id,
        "format_version": 1,
        "binary_file": f"{model_id}.pt",
        "obs_spec_hash": lay.obs_spec_hash(),
        "act_spec_hash": lay.act_spec_hash(),
        "architecture": {
            "type": "cnn_mlp",
            "input_size": lay.channels * lay.hw + lay.dense,
            "output_size": 7 + lay.param_size + lay.hw,
            "hidden_layers": [model.width, 2 * model.width, 4 * model.width, model.hidden],
            "activation": "gelu",
        },
        "training_stats": {
            "total_steps": int(stats.get("global_step", 0)),
            "total_episodes": int(stats.get("total_episodes", 0)),
            "win_rate": float(stats.get("win_rate", 0.0)),
            "elo_rating": float(stats.get("elo_rating", 1000.0)),
        },
        "metadata": {"created_at": _now(), "seed": int(seed), "git_commit": _git_commit(), "author_or_run_id": run_id},
    }


def save_checkpoint(path: Path, *, model: SlopPolicy, optimizer: torch.optim.Optimizer, rng: PCG32,
                    counters: dict, stats: dict, seed: int, run_id: str, extra: dict | None = None,
                    snapshots: list[tuple[str, dict, float]] | None = None, lr: float = 0.0) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    model_id = f"policy_step{counters['global_step']}"
    torch.save({"state_dict": model.state_dict(), "config": model.config()}, path / f"{model_id}.pt")
    (path / f"{model_id}.json").write_text(json.dumps(model_metadata(model, model_id, stats, seed, run_id), indent=2))

    manifest = [{"model_id": model_id, "metadata_file": f"{model_id}.json",
                 "binary_weights_file": f"{model_id}.pt", "fitness_score": float(stats.get("win_rate", 0.0))}]
    for sid, state, fitness in snapshots or []:
        torch.save({"state_dict": state, "config": model.config()}, path / f"{sid}.pt")
        (path / f"{sid}.json").write_text(json.dumps(model_metadata(model, sid, stats, seed, run_id), indent=2))
        manifest.append({"model_id": sid, "metadata_file": f"{sid}.json", "binary_weights_file": f"{sid}.pt",
                         "fitness_score": float(fitness)})

    torch.save({"optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "extra": extra or {}}, path / "optimizer.pt")
    doc = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "created_at": _now(),
        "iteration_counters": {k: int(counters[k]) for k in ("epoch", "generation", "global_step", "total_episodes")},
        "prng_state": rng.state_dict(),
        "optimizer_state": {"type": "adamw", "learning_rate": float(lr), "weight_decay": 0.0,
                            "state_binary_file": "optimizer.pt"},
        "models_manifest": manifest,
    }
    (path / "checkpoint.json").write_text(json.dumps(doc, indent=2))
    return path


def load_policy(weights_file: str | Path, layout: Layout, device: str = "cpu") -> SlopPolicy:
    """Loads a policy, refusing weights trained for a different observation / action spec."""
    weights_file = Path(weights_file)
    meta_file = weights_file.with_suffix(".json")
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text())
        if meta["obs_spec_hash"] != layout.obs_spec_hash():
            raise ValueError("ERR_OBSERVATION_SPEC_MISMATCH: model was trained on a different observation spec")
        if meta["act_spec_hash"] != layout.act_spec_hash():
            raise ValueError("ERR_ACTION_SPEC_MISMATCH: model was trained on a different action spec")
    blob = torch.load(weights_file, map_location=device, weights_only=False)
    model = SlopPolicy(layout, **blob.get("config", {})).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model


def latest_model_file(checkpoint_dir: str | Path) -> Path:
    doc = json.loads((Path(checkpoint_dir) / "checkpoint.json").read_text())
    return Path(checkpoint_dir) / doc["models_manifest"][0]["binary_weights_file"]
