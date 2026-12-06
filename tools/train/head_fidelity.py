"""Per-head fidelity to the heuristic teacher on DAgger states (diagnostic for PPO drift).
    PYTHONPATH=train python tools/train/head_fidelity.py name=weights.pt ...
noop_p_on_order = P(NOOP) where the bot gives an order."""
import glob, numpy as np, torch, torch.nn.functional as F
from slop_env.core import SlopCore
from slop_train.checkpoint import load_policy
from slop_train.dagger import ShardSet
from slop_train.bc import SPATIAL_SCALE
from slop_train.model import _entropy
from slop_train.spec import Layout
torch.set_num_threads(4)
core = SlopCore(seed=0); lay = Layout.from_core(core); core.close()
data = ShardSet([__import__("pathlib").Path(__file__).resolve().parents[2] / "runs/dagger/round_09"])
rng = np.random.default_rng(0)
types_all = data.column("type")
idx = np.concatenate([rng.choice(np.nonzero(types_all != 0)[0], 600, replace=False), rng.choice(np.nonzero(types_all == 0)[0], 200, replace=False)])
b = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in data.batch(idx).items()}

import sys
names = dict(a.split("=", 1) for a in sys.argv[1:])
for name, w in names.items():
    m = load_policy(w, lay).eval()
    acc = {"type_nll": [], "param_nll": [], "tile_nll": [], "tile_ent": [], "type_ent": [], "tile_top1": [], "noop_p_on_order": []}
    with torch.no_grad():
        for s in range(0, len(idx), 50):
            j = slice(s, s + 50)
            ty, pa, ti = b["type"][j].long(), b["param"][j].long(), b["tile"][j].long()
            tl, pl, ll, h = m.branch_logits(b["spatial"][j].float() / SPATIAL_SCALE, b["dense"][j], b["type_mask"][j], b["param_mask"][j], b["tile_mask"][j], ty, pa)
            np_, nt = m.needs_param(ty).bool(), m.needs_tile(ty).bool()
            lt, lp, lt2 = F.log_softmax(tl, -1), F.log_softmax(pl, -1), F.log_softmax(ll, -1)
            acc["type_nll"] += (-lt.gather(1, ty[:, None]).squeeze(1)).tolist()
            acc["type_ent"] += _entropy(tl).tolist()
            acc["param_nll"] += (-lp.gather(1, pa[:, None]).squeeze(1))[np_].tolist()
            acc["tile_nll"] += (-lt2.gather(1, ti[:, None]).squeeze(1))[nt].tolist()
            acc["tile_ent"] += _entropy(ll)[nt].tolist()
            acc["tile_top1"] += (ll.argmax(-1) == ti)[nt].float().tolist()
            acc["noop_p_on_order"] += lt[:, 0].exp()[ty != 0].tolist()
    print(f"{name:7s}", "  ".join(f"{k}={np.mean(v):.3f}" for k, v in acc.items()))
