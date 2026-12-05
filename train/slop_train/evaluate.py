"""Plays a policy against fixed opponents from both sides.

    python -m slop_train.evaluate --weights runs/ppo1/checkpoints/latest/policy_step...pt \\
        --opponent heuristic --games 10 [--replays runs/eval_replays]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from slop_env.agents import HeuristicAgent, RandomMaskedAgent
from slop_env.core import SlopCore

from .checkpoint import load_policy
from .model import SlopPolicy
from .spec import Layout


def play_game(model: SlopPolicy, core: SlopCore, seed: int, learner: int, opponent: str,
              deterministic: bool = False, replay: Path | None = None, device: str = "cpu") -> dict:
    core.reset(seed)
    if replay is not None:
        names = [("policy", "ppo"), (opponent, opponent)]
        core.start_recording(*(names if learner == 1 else names[::-1]))
    opp_player = 3 - learner
    opp = (HeuristicAgent(core, opp_player) if opponent == "heuristic" else
           RandomMaskedAgent(core, seed=seed, noop_prob=0.5) if opponent == "random" else None)
    d = torch.device(device)
    rejected = 0
    while True:
        sp, de = core.observe(learner)
        mask = core.action_mask(learner)
        with torch.no_grad():
            out = model.act(torch.from_numpy(sp)[None].to(d), torch.from_numpy(de)[None].to(d),
                            torch.from_numpy(mask.copy())[None].to(d), deterministic=deterministic)
        mine = model.to_rows(out).cpu().numpy()
        theirs = opp.act() if isinstance(opp, HeuristicAgent) else (
            opp.act(core.action_mask(opp_player)) if isinstance(opp, RandomMaskedAgent) else None)
        running = core.step(*((mine, theirs) if learner == 1 else (theirs, mine)))
        info = core.step_info()
        rejected += info["rejected_p1"] if learner == 1 else info["rejected_p2"]
        if not running:
            break
    if replay is not None:
        replay.parent.mkdir(parents=True, exist_ok=True)
        core.save_replay(replay)
    r = core.result()
    outcome = 0.5 if r.winner == 0 else (1.0 if r.winner == learner else 0.0)
    return {"seed": seed, "learner": learner, "winner": r.winner, "reason": r.reason.name.lower(),
            "outcome": outcome, "score": r.scores[learner - 1], "enemy_score": r.scores[2 - learner],
            "rejected": rejected}


def evaluate(model: SlopPolicy, opponent: str, games: int, seed: int = 1000, deterministic: bool = False,
             replay_dir: Path | None = None, device: str = "cpu") -> dict:
    core = SlopCore(seed=seed)
    model.eval()
    results = []
    for g in range(games):
        learner = 1 + (g % 2)  # alternate sides
        replay = replay_dir / f"{opponent}_g{g}.replay.json" if replay_dir else None
        results.append(play_game(model, core, seed + g // 2, learner, opponent, deterministic, replay, device))
    core.close()
    return {"opponent": opponent, "games": games, "win_rate": float(np.mean([r["outcome"] for r in results])),
            "mean_score": float(np.mean([r["score"] for r in results])),
            "mean_enemy_score": float(np.mean([r["enemy_score"] for r in results])),
            "rejected": int(sum(r["rejected"] for r in results)), "results": results}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--opponent", choices=["heuristic", "random", "idle"], default="heuristic")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--replays", type=Path)
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    core = SlopCore(seed=0)
    model = load_policy(args.weights, Layout.from_core(core), device)
    core.close()
    res = evaluate(model, args.opponent, args.games, args.seed, args.deterministic, args.replays, device)
    summary = {k: v for k, v in res.items() if k != "results"}
    print(json.dumps(summary, indent=2))
    for r in res["results"]:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
