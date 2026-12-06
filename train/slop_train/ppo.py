"""PPO with self-play against a weighted opponent pool.

    python -m slop_train.ppo --config train/configs/ppo_default.json --run runs/ppo1 [--init runs/bc/policy.pt]
    python -m slop_train.ppo --run runs/ppo1 --resume runs/ppo1/checkpoints/latest
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .checkpoint import elo_from_win_rate, save_checkpoint
from .model import SlopPolicy, _entropy, masked_kl
from .pcg32 import PCG32
from .rollout import VecMatches


@dataclass
class PPOConfig:
    n_envs: int = 16
    n_steps: int = 64
    iterations: int = 1000
    gamma: float = 0.999                 # a match is ~1200 decisions; the horizon has to reach its end
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 2
    minibatch: int = 128
    micro_batch: int = 64                # gradient-accumulation chunk (0 = whole minibatch at once)
    lr: float = 2.5e-4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    detach_value: bool = False           # critic reads the shared torso but does not train it
    max_grad_norm: float = 0.5
    target_kl: float = 0.03              # stop the update epochs early once the policy moved this far
    value_warmup: int = 0                # first iterations train only the value head (policy frozen)
    teacher_kl: float = 0.0              # weight of KL(teacher || policy) towards the --init weights
    teacher_kl_decay: int = 0            # iterations over which teacher_kl decays linearly to 0 (0 = constant)
    score_shaping: float = 0.25          # reward per 1000 net-worth points gained relative to the enemy
    opponents: dict = field(default_factory=lambda: {"heuristic": 0.4, "random": 0.2, "idle": 0.1, "policy": 0.3})
    snapshot_every: int = 20             # iterations between self-play snapshots
    pool_size: int = 5                   # past snapshots kept for the "policy" opponent
    checkpoint_every: int = 50
    width: int = 32
    hidden: int = 256
    device: str = "cuda"
    amp: bool = True                     # bfloat16 autocast on CUDA
    threads: int = 8
    seed: int = 1

    @classmethod
    def from_json(cls, path: str | Path) -> "PPOConfig":
        data = json.loads(Path(path).read_text())
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown PPO config keys: {sorted(unknown)}")
        return cls(**data)


class PPOTrainer:
    def __init__(self, cfg: PPOConfig, run_dir: str | Path, init_weights: str | Path | None = None,
                 data_dir: str | Path | None = None):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.amp = cfg.amp and self.device.type == "cuda"
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed % (2**32))
        random.seed(cfg.seed)

        self.rng = PCG32(cfg.seed)
        self.env = VecMatches(cfg.n_envs, self.rng, cfg.opponents, cfg.score_shaping, data_dir, cfg.threads)
        self.layout = self.env.layout
        self.model = SlopPolicy(self.layout, cfg.width, cfg.hidden).to(self.device)
        if init_weights is not None:
            blob = torch.load(init_weights, map_location=self.device, weights_only=False)
            self.model.load_state_dict(blob["state_dict"])
        # Frozen copy of the initial (behaviour-cloned) policy: an anchor that keeps PPO from
        # discarding what the teacher showed before the value function can guide it.
        self.teacher = (copy.deepcopy(self.model).eval().requires_grad_(False)
                        if init_weights is not None and cfg.teacher_kl > 0 else None)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, eps=1e-5)
        self.opponent_model = copy.deepcopy(self.model).eval()
        self.snapshots: deque[tuple[str, dict]] = deque(maxlen=cfg.pool_size)

        self.counters = {"epoch": 0, "generation": 0, "global_step": 0, "total_episodes": 0}
        self.recent: dict[str, deque] = defaultdict(lambda: deque(maxlen=50))
        self.metrics_file = self.run_dir / "metrics.jsonl"
        self._alloc()

    # ---- buffers -------------------------------------------------------------------------------

    def _alloc(self) -> None:
        T, N, lay, d = self.cfg.n_steps, self.cfg.n_envs, self.layout, self.device
        self.b_spatial = torch.zeros(T, N, lay.channels, lay.height, lay.width, dtype=torch.float16, device=d)
        self.b_dense = torch.zeros(T, N, lay.dense, device=d)
        self.b_tmask = torch.zeros(T, N, 7, dtype=torch.bool, device=d)
        self.b_pmask = torch.zeros(T, N, lay.param_size, dtype=torch.bool, device=d)
        self.b_lmask = torch.zeros(T, N, lay.hw, dtype=torch.bool, device=d)
        self.b_type = torch.zeros(T, N, dtype=torch.long, device=d)
        self.b_param = torch.zeros(T, N, dtype=torch.long, device=d)
        self.b_tile = torch.zeros(T, N, dtype=torch.long, device=d)
        self.b_logp = torch.zeros(T, N, device=d)
        self.b_value = torch.zeros(T, N, device=d)
        self.b_reward = torch.zeros(T, N, device=d)
        self.b_done = torch.zeros(T, N, device=d)

    def _obs(self, opponent: bool = False):
        e, d = self.env, self.device
        sp, de, mk = (e.opp_spatial, e.opp_dense, e.opp_mask) if opponent else (e.spatial, e.dense, e.mask)
        return (torch.from_numpy(sp).to(d, non_blocking=True), torch.from_numpy(de).to(d, non_blocking=True),
                torch.from_numpy(mk).to(d, non_blocking=True))

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.amp else torch.autocast("cpu", enabled=False)

    # ---- collection ----------------------------------------------------------------------------

    def collect(self) -> list:
        finished_all = []
        self.model.eval()
        for t in range(self.cfg.n_steps):
            self.env.observe()
            spatial, dense, mask = self._obs()
            with self._autocast():
                out = self.model.act(spatial, dense, mask)
            opp_rows = {}
            opp_idx = self.env.policy_opponents()
            if opp_idx:
                osp, ode, omk = self._obs(opponent=True)
                sel = torch.tensor(opp_idx, device=self.device)
                with self._autocast():
                    o = self.opponent_model.act(osp[sel], ode[sel], omk[sel])
                rows = self.opponent_model.to_rows(o).cpu().numpy()
                opp_rows = {i: rows[k:k + 1] for k, i in enumerate(opp_idx)}
            rows = self.model.to_rows(out).cpu().numpy()
            rewards, dones, finished = self.env.step(rows, opp_rows)

            self.b_spatial[t] = spatial.half()
            self.b_dense[t] = dense
            self.b_tmask[t], self.b_pmask[t], self.b_lmask[t] = out["type_mask"], out["param_mask"], out["tile_mask"]
            self.b_type[t], self.b_param[t], self.b_tile[t] = out["type"], out["param"], out["tile"]
            self.b_logp[t], self.b_value[t] = out["logp"], out["value"]
            self.b_reward[t] = torch.from_numpy(rewards).to(self.device)
            self.b_done[t] = torch.from_numpy(dones.astype(np.float32)).to(self.device)
            finished_all.extend(finished)
        self.counters["global_step"] += self.cfg.n_steps * self.cfg.n_envs
        self.counters["total_episodes"] += len(finished_all)

        # Bootstrap value of the observation after the last step
        self.env.observe()
        spatial, dense, _ = self._obs()
        with torch.no_grad(), self._autocast():
            h, _ = self.model.encode(spatial, dense)
            self.last_value = self.model.value(h)
        return finished_all

    def advantages(self):
        T, cfg = self.cfg.n_steps, self.cfg
        adv = torch.zeros_like(self.b_reward)
        last = torch.zeros(self.cfg.n_envs, device=self.device)
        for t in reversed(range(T)):
            next_value = self.last_value if t == T - 1 else self.b_value[t + 1]
            nonterminal = 1.0 - self.b_done[t]
            delta = self.b_reward[t] + cfg.gamma * next_value * nonterminal - self.b_value[t]
            last = delta + cfg.gamma * cfg.gae_lambda * nonterminal * last
            adv[t] = last
        return adv, adv + self.b_value

    # ---- update --------------------------------------------------------------------------------

    def update(self) -> dict:
        cfg = self.cfg
        adv, ret = self.advantages()
        B = cfg.n_steps * cfg.n_envs
        flat = lambda x: x.reshape(B, *x.shape[2:])  # noqa: E731
        sp, de = flat(self.b_spatial), flat(self.b_dense)
        tm, pm, lm = flat(self.b_tmask), flat(self.b_pmask), flat(self.b_lmask)
        ty, pa, ti = flat(self.b_type), flat(self.b_param), flat(self.b_tile)
        old_logp, old_v, adv, ret = flat(self.b_logp), flat(self.b_value), flat(adv), flat(ret)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        self.model.train()
        stats = defaultdict(list)
        stopped = False
        warmup = self.counters["epoch"] < cfg.value_warmup
        kl_w = 0.0 if warmup else self.teacher_kl_weight()
        if kl_w > 0:
            # Teacher logits once per iteration, in chunks: a full-batch tile head does not fit next
            # to the training graph on an 8 GB card.
            t_tl, t_pl, t_ll = [], [], []
            with torch.no_grad(), self._autocast():
                for c in range(0, B, cfg.minibatch // 2 or 1):
                    j = slice(c, c + (cfg.minibatch // 2 or 1))
                    a, b_, l_, _ = self.teacher.branch_logits(sp[j].float(), de[j], tm[j], pm[j], lm[j], ty[j], pa[j])
                    t_tl.append(a)
                    t_pl.append(b_)
                    t_ll.append(l_.to(torch.bfloat16) if self.amp else l_)
            t_tl, t_pl, t_ll = torch.cat(t_tl), torch.cat(t_pl), torch.cat(t_ll)
        for _ in range(cfg.epochs):
            if stopped:
                break
            perm = torch.randperm(B, device=self.device)
            for start in range(0, B, cfg.minibatch):
                mb = perm[start:start + cfg.minibatch]
                self.opt.zero_grad(set_to_none=True)
                acc = defaultdict(float)
                micro = max(1, cfg.micro_batch or len(mb))
                for m0 in range(0, len(mb), micro):
                    # gradient accumulation: same update as the whole minibatch, a fraction of the memory
                    idx = mb[m0:m0 + micro]
                    frac = len(idx) / len(mb)
                    with self._autocast():
                        tl, pl, ll, h = self.model.branch_logits(sp[idx].float(), de[idx], tm[idx], pm[idx],
                                                                 lm[idx], ty[idx], pa[idx])
                        v = self.model.value(h.detach() if cfg.detach_value else h)
                    np_, nt = self.model.needs_param(ty[idx]), self.model.needs_tile(ty[idx])
                    logp = (F.log_softmax(tl, -1).gather(1, ty[idx, None]).squeeze(1)
                            + np_ * F.log_softmax(pl, -1).gather(1, pa[idx, None]).squeeze(1)
                            + nt * F.log_softmax(ll, -1).gather(1, ti[idx, None]).squeeze(1))
                    ent = _entropy(tl) + np_ * _entropy(pl) + nt * _entropy(ll)
                    ratio = (logp - old_logp[idx]).exp()
                    pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv[idx]).mean()
                    v_clipped = old_v[idx] + (v - old_v[idx]).clamp(-cfg.clip, cfg.clip)
                    vf = 0.5 * torch.max((v - ret[idx]) ** 2, (v_clipped - ret[idx]) ** 2).mean()
                    if warmup:
                        # only the value head learns; the shared torso stays as the teacher left it
                        loss = cfg.vf_coef * vf
                    else:
                        loss = pg + cfg.vf_coef * vf - cfg.ent_coef * ent.mean()
                    if kl_w > 0:
                        tkl = (masked_kl(t_tl[idx], tl) + np_ * masked_kl(t_pl[idx], pl)
                               + nt * masked_kl(t_ll[idx].float(), ll)).mean()
                        loss = loss + kl_w * tkl
                        acc["teacher_kl"] += frac * tkl.item()
                    (loss * frac).backward()
                    with torch.no_grad():
                        acc["policy_loss"] += frac * pg.item()
                        acc["value_loss"] += frac * vf.item()
                        acc["entropy"] += frac * ent.mean().item()
                        acc["approx_kl"] += frac * ((ratio - 1) - (logp - old_logp[idx])).mean().item()
                        acc["clip_frac"] += frac * ((ratio - 1).abs() > cfg.clip).float().mean().item()
                    del tl, pl, ll, h, v, logp, ent, ratio, loss
                if warmup:
                    for name, prm in self.model.named_parameters():
                        if not name.startswith("value_head.") and prm.grad is not None:
                            prm.grad = None
                gn = torch.nn.utils.clip_grad_norm_(
                    [q for q in self.model.parameters() if q.grad is not None], cfg.max_grad_norm)
                self.opt.step()
                for k, val in acc.items():
                    stats[k].append(val)
                stats["grad_norm"].append(float(gn))
                if cfg.target_kl and not warmup and np.mean(stats["approx_kl"][-4:]) > 1.5 * cfg.target_kl:
                    stopped = True
                    break
        stats["early_stop"].append(float(stopped))
        stats["value_warmup"].append(float(warmup))
        stats["teacher_kl_weight"].append(kl_w)
        self.counters["epoch"] += 1
        return {k: float(np.mean(v)) for k, v in stats.items()}

    def teacher_kl_weight(self) -> float:
        cfg = self.cfg
        if self.teacher is None or cfg.teacher_kl <= 0:
            return 0.0
        if cfg.teacher_kl_decay <= 0:
            return cfg.teacher_kl
        done = max(0, self.counters["epoch"] - cfg.value_warmup)
        return cfg.teacher_kl * max(0.0, 1.0 - done / cfg.teacher_kl_decay)

    # ---- self-play pool ------------------------------------------------------------------------

    def _refresh_opponent(self) -> None:
        state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        self.snapshots.append((f"snapshot_step{self.counters['global_step']}", state))
        self.counters["generation"] += 1
        _, chosen = self.snapshots[self.rng.randint(len(self.snapshots))]
        self.opponent_model.load_state_dict(chosen)

    # ---- main loop -----------------------------------------------------------------------------

    def train(self, iterations: int | None = None) -> list[dict]:
        history = []
        for it in range(iterations if iterations is not None else self.cfg.iterations):
            t0 = time.time()
            finished = self.collect()
            t1 = time.time()
            upd = self.update()
            t2 = time.time()
            for ep in finished:
                self.recent[ep.opponent].append(ep.outcome)
                self.recent[f"score:{ep.opponent}"].append(ep.score)
                self.recent["return"].append(ep.ret)
            row = {
                "iteration": self.counters["epoch"], "global_step": self.counters["global_step"],
                "episodes": self.counters["total_episodes"],
                "steps_per_s": self.cfg.n_steps * self.cfg.n_envs / max(t1 - t0, 1e-9),
                "collect_s": t1 - t0, "update_s": t2 - t1,
                "reward_mean": float(self.b_reward.mean()),
                **{f"win_{k}": float(np.mean(v)) for k, v in self.recent.items()
                   if k != "return" and not k.startswith("score:") and v},
                # mean final net worth of the learner: a policy can keep "winning" against idle on a
                # tiny score while its economy rots, so the win rate alone hides that
                **{f"score_{k[6:]}": float(np.mean(v)) for k, v in self.recent.items() if k.startswith("score:") and v},
                "episode_return": float(np.mean(self.recent["return"])) if self.recent["return"] else None,
                **upd,
            }
            with self.metrics_file.open("a") as f:
                f.write(json.dumps(row) + "\n")
            history.append(row)
            if self.counters["epoch"] % self.cfg.snapshot_every == 0:
                self._refresh_opponent()
            if self.counters["epoch"] % self.cfg.checkpoint_every == 0:
                self.save()
        return history

    def save(self) -> Path:
        win = self.recent.get("heuristic")
        win_rate = float(np.mean(win)) if win else 0.0
        stats = {**self.counters, "win_rate": win_rate, "elo_rating": elo_from_win_rate(win_rate)}
        path = self.run_dir / "checkpoints" / f"step_{self.counters['global_step']:010d}"
        save_checkpoint(path, model=self.model, optimizer=self.opt, rng=self.rng, counters=self.counters,
                        stats=stats, seed=self.cfg.seed, run_id=self.run_dir.name, lr=self.cfg.lr,
                        extra={"config": dataclasses.asdict(self.cfg)},
                        snapshots=[(sid, st, 0.0) for sid, st in self.snapshots])
        latest = self.run_dir / "checkpoints" / "latest"
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(path.name)
        return path

    def resume(self, checkpoint_dir: str | Path) -> None:
        """Restores weights, optimizer, counters, PCG32 state and the snapshot pool."""
        ckpt = Path(checkpoint_dir).resolve()
        doc = json.loads((ckpt / "checkpoint.json").read_text())
        manifest = doc["models_manifest"]
        blob = torch.load(ckpt / manifest[0]["binary_weights_file"], map_location=self.device, weights_only=False)
        self.model.load_state_dict(blob["state_dict"])
        opt = torch.load(ckpt / doc["optimizer_state"]["state_binary_file"], map_location=self.device, weights_only=False)
        self.opt.load_state_dict(opt["optimizer"])
        torch.set_rng_state(opt["torch_rng"])
        if opt.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(opt["cuda_rng"])
        self.counters = dict(doc["iteration_counters"])
        self.rng.state, self.rng.inc = PCG32.from_state(doc["prng_state"]).state, PCG32.from_state(doc["prng_state"]).inc
        self.snapshots.clear()
        for m in manifest[1:]:
            state = torch.load(ckpt / m["binary_weights_file"], map_location="cpu", weights_only=False)["state_dict"]
            self.snapshots.append((m["model_id"], state))
        if self.snapshots:
            self.opponent_model.load_state_dict(self.snapshots[-1][1])

    def close(self) -> None:
        self.env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--init", type=Path, help="initial policy weights (.pt), e.g. from behaviour cloning")
    ap.add_argument("--resume", type=Path, help="checkpoint directory to continue from")
    ap.add_argument("--iterations", type=int)
    args = ap.parse_args()
    cfg = PPOConfig.from_json(args.config) if args.config else PPOConfig()
    trainer = PPOTrainer(cfg, args.run, init_weights=args.init)
    if args.resume:
        trainer.resume(args.resume)
    try:
        for row in trainer.train(args.iterations):
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    finally:
        trainer.save()
        trainer.close()


if __name__ == "__main__":
    main()
