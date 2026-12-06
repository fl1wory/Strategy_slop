"""DAgger: behaviour cloning on the states the *student* reaches.

Plain behaviour cloning only sees states the heuristic bot visits. One misplaced conveyor
puts the cloned policy somewhere the bot never was, its next orders are guesses, and the
economy stalls (bc24: score frozen at ~715 vs the bot's ~4100 against an idle opponent).
DAgger fixes the distribution: the student plays (mixed with the teacher with probability
beta), the bot labels every visited state with the order it would give, and the student
is retrained on the aggregate of all rounds.

Each round is stored on disk as one shard of .npy files (spatial as int8) and read back
memory-mapped, so the dataset can outgrow RAM.

    python -m slop_train.dagger --out runs/dagger --init runs/bc24/policy.pt --rounds 6 --games 16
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

from .bc import SPATIAL_SCALE, train_bc
from .checkpoint import load_policy
from .model import SlopPolicy
from .pcg32 import PCG32
from .spec import N_TYPES, Layout, needs_param

FIELDS = ("spatial", "dense", "type_mask", "param_mask", "tile_mask", "type", "param", "tile")
OPPONENTS = ("idle", "heuristic", "random")


# ---- dataset -----------------------------------------------------------------------------------

class ShardSet:
    """Concatenation of memory-mapped shards; `batch(idx)` gathers rows across shards."""

    def __init__(self, shard_dirs: list[Path]):
        self.shards = [{k: np.load(d / f"{k}.npy", mmap_mode="r") for k in FIELDS} for d in shard_dirs]
        sizes = [len(s["type"]) for s in self.shards]
        self.starts = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)

    def __len__(self) -> int:
        return int(self.starts[-1])

    def column(self, key: str) -> np.ndarray:
        return np.concatenate([np.asarray(s[key]) for s in self.shards]) if self.shards else np.zeros(0)

    def batch(self, idx: np.ndarray) -> dict[str, np.ndarray]:
        idx = np.asarray(idx, dtype=np.int64)
        shard = np.searchsorted(self.starts, idx, side="right") - 1
        out = {}
        for k in FIELDS:
            rows = None
            for s in np.unique(shard):
                sel = np.nonzero(shard == s)[0]
                local = idx[sel] - self.starts[s]
                order = np.argsort(local)  # sorted reads are friendlier to the page cache
                vals = self.shards[s][k][local[order]]
                if rows is None:
                    rows = np.empty((len(idx),) + vals.shape[1:], dtype=vals.dtype)
                rows[sel[order]] = vals
            out[k] = rows
        return out


def write_shard(buf: dict[str, list], out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in FIELDS:
        np.save(out_dir / f"{k}.npy", np.stack(buf[k]) if k not in ("type", "param", "tile")
                else np.asarray(buf[k], dtype=np.int64))
    return len(buf["type"])


# ---- collection --------------------------------------------------------------------------------

class _Game:
    def __init__(self, data_dir=None):
        self.core = SlopCore(seed=0, data_dir=data_dir)
        self.me = 1
        self.teacher: HeuristicAgent | None = None
        self.opp = None
        self.kind = "idle"
        self.done = True


def _label(lay: Layout, mask: np.ndarray, row: np.ndarray, buf: dict, spatial, dense) -> None:
    t = int(row[0])
    p = int(row[3]) if needs_param(t) else 0
    off = lay.plane_offset(t, p)
    tile_mask = np.zeros(lay.hw, dtype=bool)
    if off >= 0:
        tile_mask[:] = mask[off:off + lay.hw] != 0
    else:
        tile_mask[0] = True
    buf["spatial"].append(np.round(spatial * SPATIAL_SCALE).astype(np.int8))
    buf["dense"].append(dense.copy())
    buf["type_mask"].append(mask[lay.off_type:lay.off_type + N_TYPES] != 0)
    buf["param_mask"].append(lay.param_masks(mask)[t])
    buf["tile_mask"].append(tile_mask)
    buf["type"].append(t)
    buf["param"].append(p)
    buf["tile"].append(int(row[2]) * lay.width + int(row[1]) if off >= 0 else 0)


def collect_round(student: SlopPolicy | None, games: int, beta: float, rng: PCG32, keep_noop: float = 0.15,
                  parallel: int = 8, device: str = "cpu", opponents=OPPONENTS, data_dir=None,
                  max_decisions: int | None = None) -> tuple[dict, list[dict]]:
    """Plays `games` matches; at each decision the executed order is the teacher's with
    probability beta, otherwise the student's sample. Every kept state gets the teacher's label.
    Returns (samples, per-game summaries)."""
    pool = [_Game(data_dir) for _ in range(min(parallel, games))]
    lay = Layout.from_core(pool[0].core)
    buf = {k: [] for k in FIELDS}
    summaries: list[dict] = []
    started = 0
    d = torch.device(device)

    def start(g: _Game) -> None:
        nonlocal started
        g.core.reset(rng.next_u32())
        g.me = 1 + rng.randint(2)
        g.teacher = HeuristicAgent(g.core, g.me)
        kind = opponents[started % len(opponents)]
        g.kind = kind
        g.opp = (HeuristicAgent(g.core, 3 - g.me) if kind == "heuristic" else
                 RandomMaskedAgent(g.core, seed=rng.next_u32(), noop_prob=0.5) if kind == "random" else None)
        g.decisions, g.student_steps, g.done = 0, 0, False
        started += 1

    for g in pool:
        start(g)
    if student is not None:
        student.eval()
    while any(not g.done for g in pool):
        live = [g for g in pool if not g.done]
        obs = [g.core.observe(g.me) for g in live]
        masks = [g.core.action_mask(g.me).copy() for g in live]
        student_rows = None
        if student is not None and beta < 1.0:
            with torch.no_grad():
                out = student.act(torch.from_numpy(np.stack([o[0] for o in obs])).to(d),
                                  torch.from_numpy(np.stack([o[1] for o in obs])).to(d),
                                  torch.from_numpy(np.stack(masks)).to(d))
            student_rows = student.to_rows(out).cpu().numpy()
        for j, g in enumerate(live):
            rows = g.teacher.act()  # always called: keeps the teacher's plan in step with the game
            label = rows[0] if len(rows) else np.zeros(4, dtype=np.uint8)
            if int(label[0]) != ActionType.NOOP or rng.random() < keep_noop:
                _label(lay, masks[j], label, buf, *obs[j])
            if student_rows is not None and rng.random() >= beta:
                mine = student_rows[j:j + 1]
                g.student_steps += 1
            else:
                mine = label[None]
            theirs = (g.opp.act()[:1] if isinstance(g.opp, HeuristicAgent) else
                      g.opp.act(g.core.action_mask(3 - g.me)) if isinstance(g.opp, RandomMaskedAgent) else None)
            p1, p2 = (mine, theirs) if g.me == 1 else (theirs, mine)
            g.decisions += 1
            if not g.core.step(p1, p2) or (max_decisions and g.decisions >= max_decisions):
                r = g.core.result()
                summaries.append({"opponent": g.kind, "learner": g.me, "winner": r.winner,
                                  "reason": r.reason.name.lower(), "tick": g.core.tick,
                                  "score": g.core.score_milli(g.me) / 1000.0,
                                  "student_share": g.student_steps / max(1, g.decisions)})
                if started < games:
                    start(g)
                else:
                    g.done = True
    for g in pool:
        g.core.close()
    return buf, summaries


# ---- driver ------------------------------------------------------------------------------------

def betas(rounds: int) -> list[float]:
    """Round 0 is the pure teacher; then 0.5, 0.25 and fully student-driven rounds."""
    return [1.0, 0.5, 0.25][:rounds] + [0.0] * max(0, rounds - 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", type=Path, help="starting student weights (default: train on round 0 first)")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--games", type=int, default=16, help="games per round")
    ap.add_argument("--epochs", type=int, default=3, help="passes over the aggregate after each round")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--collect-device", default="cpu", help="device of the acting student")
    ap.add_argument("--train-device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--collect-only", action="store_true", help="only collect the next round (no training)")
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=256)
    args = ap.parse_args()
    train_device = args.train_device or ("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "dagger.jsonl"
    state_file = args.out / "state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {"round": 0, "rng": None}
    rng = PCG32(args.seed) if state["rng"] is None else PCG32.from_state(state["rng"])
    torch.manual_seed(args.seed)

    core = SlopCore(seed=0)
    lay = Layout.from_core(core)
    core.close()
    weights = args.out / "policy.pt"
    if weights.exists():
        student = load_policy(weights, lay)
    elif args.init is not None:
        student = load_policy(args.init, lay)
    else:
        student = None

    schedule = betas(args.rounds)
    while state["round"] < args.rounds:
        r = state["round"]
        shard = args.out / f"round_{r:02d}"
        if not (shard / "type.npy").exists():
            beta = schedule[r] if student is not None else 1.0
            t0 = time.time()
            actor = student.to(args.collect_device) if student is not None else None
            buf, games = collect_round(actor, args.games, beta, rng, parallel=args.parallel,
                                       device=args.collect_device)
            n = write_shard(buf, shard)
            row = {"round": r, "beta": beta, "samples": n, "collect_s": round(time.time() - t0),
                   "games": games}
            with log.open("a") as f:
                f.write(json.dumps(row) + "\n")
            scores = [g["score"] for g in games if g["opponent"] == "idle"]
            print(f"round {r}: beta {beta} samples {n} in {row['collect_s']}s; "
                  f"score vs idle {np.round(scores, 0).tolist()}", flush=True)
            state["rng"] = rng.state_dict()
            state_file.write_text(json.dumps(state))
        if args.collect_only:
            return

        data = ShardSet(sorted(p for p in args.out.glob("round_*") if (p / "type.npy").exists()))
        if student is None:
            student = SlopPolicy(lay, args.width, args.hidden)
        student = student.to(train_device)
        t0 = time.time()
        losses = train_bc(student, data, args.epochs, args.lr, args.batch, device=train_device, amp=True)
        torch.save({"state_dict": student.state_dict(), "config": student.config()}, weights)
        torch.save({"state_dict": student.state_dict(), "config": student.config()},
                   args.out / f"policy_round{r:02d}.pt")
        with log.open("a") as f:
            f.write(json.dumps({"round": r, "trained_on": len(data), "losses": losses,
                                "train_s": round(time.time() - t0)}) + "\n")
        print(f"round {r}: trained on {len(data)} samples, loss {[round(x, 4) for x in losses]}", flush=True)
        state["round"] = r + 1
        state["rng"] = rng.state_dict()
        state_file.write_text(json.dumps(state))
        student = student.to("cpu")


if __name__ == "__main__":
    main()
