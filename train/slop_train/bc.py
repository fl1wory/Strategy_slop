"""Behaviour cloning from the scripted baseline (warm start before PPO).

From-scratch PPO with a ±1 match reward would first have to discover drills, conveyor
lines and factories by chance. Imitating the heuristic bot — which wins against idle and
random opponents — gives the policy a working economy to start from.

The teacher runs with one order per decision (its first one), exactly like the policy;
it still wins in that setting. Steps without an order (most of them) are subsampled.

    python -m slop_train.bc --episodes 12 --epochs 4 --out runs/bc
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from slop_env.agents import HeuristicAgent, RandomMaskedAgent
from slop_env.core import ActionType, SlopCore

from .model import SlopPolicy
from .pcg32 import PCG32
from .spec import N_TYPES, Layout, needs_param

SPATIAL_SCALE = 127.0  # observations are in [-1, 1]; stored as int8 to keep the dataset small


def collect_demos(episodes: int, rng: PCG32, keep_noop: float = 0.15, data_dir=None,
                  opponents=("heuristic", "idle", "random"), max_decisions: int | None = None) -> dict:
    core = SlopCore(seed=0, data_dir=data_dir)
    lay = Layout.from_core(core)
    buf = {k: [] for k in ("spatial", "dense", "type_mask", "param_mask", "tile_mask", "type", "param", "tile")}
    for ep in range(episodes):
        core.reset(rng.next_u32())
        me = 1 + rng.randint(2)
        teacher = HeuristicAgent(core, me)
        kind = opponents[ep % len(opponents)]
        opp = (HeuristicAgent(core, 3 - me) if kind == "heuristic" else
               RandomMaskedAgent(core, seed=rng.next_u32(), noop_prob=0.5) if kind == "random" else None)
        decisions = 0
        while True:
            spatial, dense = core.observe(me)
            mask = core.action_mask(me)
            rows = teacher.act()
            row = rows[:1] if len(rows) else np.zeros((1, 4), dtype=np.uint8)
            t = int(row[0, 0])
            if t != ActionType.NOOP or rng.random() < keep_noop:
                p = int(row[0, 3]) if needs_param(t) else 0
                pm = lay.param_masks(mask)[t]
                off = lay.plane_offset(t, p)
                tile_mask = np.zeros(lay.hw, dtype=bool)
                if off >= 0:
                    tile_mask[:] = mask[off:off + lay.hw] != 0
                else:
                    tile_mask[0] = True
                buf["spatial"].append(np.round(spatial * SPATIAL_SCALE).astype(np.int8))
                buf["dense"].append(dense.copy())
                buf["type_mask"].append(mask[lay.off_type:lay.off_type + N_TYPES] != 0)
                buf["param_mask"].append(pm)
                buf["tile_mask"].append(tile_mask)
                buf["type"].append(t)
                buf["param"].append(p)
                buf["tile"].append(int(row[0, 2]) * lay.width + int(row[0, 1]) if off >= 0 else 0)
            theirs = None
            if isinstance(opp, HeuristicAgent):
                theirs = opp.act()[:1]
            elif isinstance(opp, RandomMaskedAgent):
                theirs = opp.act(core.action_mask(3 - me))
            p1, p2 = (row, theirs) if me == 1 else (theirs, row)
            decisions += 1
            if not core.step(p1, p2) or (max_decisions and decisions >= max_decisions):
                break
    core.close()
    return {k: np.stack(v) if k in ("spatial", "dense", "type_mask", "param_mask", "tile_mask") else np.asarray(v)
            for k, v in buf.items()}


def train_bc(model: SlopPolicy, data: dict, epochs: int = 4, lr: float = 3e-4, batch: int = 64,
             noop_weight: float = 0.3, device: str = "cpu", amp: bool = False) -> list[float]:
    """Maximises the log-likelihood of the teacher's orders; returns mean loss per epoch."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    d = torch.device(device)
    if isinstance(data, dict):  # in-memory arrays
        n = len(data["type"])
        get = lambda idx: {k: v[idx] for k, v in data.items()}  # noqa: E731
    else:  # anything with __len__ and batch(idx), e.g. dagger.ShardSet (memory-mapped)
        n = len(data)
        get = data.batch
    losses = []
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n).numpy()
        total, count = 0.0, 0
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            b = {k: torch.from_numpy(np.ascontiguousarray(v)).to(d) for k, v in get(idx).items()}
            sp = b["spatial"].float() / SPATIAL_SCALE
            types = b["type"].long()
            ctx = torch.autocast("cuda", dtype=torch.bfloat16) if amp and d.type == "cuda" else torch.autocast("cpu", enabled=False)
            with ctx:
                logp, _, _ = model.evaluate(sp, b["dense"], b["type_mask"], b["param_mask"], b["tile_mask"],
                                            types, b["param"].long(), b["tile"].long())
            w = torch.where(types == ActionType.NOOP, noop_weight, 1.0)
            loss = -(w * logp).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
            count += len(idx)
        losses.append(total / max(count, 1))
    return losses


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    t0 = time.time()
    data = collect_demos(args.episodes, PCG32(args.seed))
    print(f"collected {len(data['type'])} samples in {time.time() - t0:.0f}s "
          f"({(data['type'] != 0).mean():.0%} with an order)", flush=True)
    core = SlopCore(seed=0)
    model = SlopPolicy(Layout.from_core(core), args.width, args.hidden).to(device)
    losses = train_bc(model, data, args.epochs, args.lr, args.batch, device=device, amp=True)
    print("loss per epoch:", [round(x, 4) for x in losses], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": model.config()}, args.out / "policy.pt")
    (args.out / "bc.json").write_text(json.dumps({"samples": int(len(data["type"])), "losses": losses,
                                                   "episodes": args.episodes, "epochs": args.epochs}, indent=2))
    print("saved", args.out / "policy.pt")


if __name__ == "__main__":
    main()
