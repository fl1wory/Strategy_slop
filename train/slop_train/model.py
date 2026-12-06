"""Factored, fully masked policy for the Slop action space.

One decision = one order (action_type, param, tile), sampled autoregressively:
  1. type  ~ Cat(type_logits(h)                      masked by the type mask)
  2. param ~ Cat(param_logits(h, type)               masked by that type's param mask)
  3. tile  ~ Cat(tile_logits(feature maps, type, param) masked by that (type, param) plane)
Every step only samples among actions the simulation will accept, so no experience is
wasted on rejected orders. Params / tiles do not apply to some types (no-op has neither);
their log-probability terms are then zero.

Encoder: conv pyramid 128 -> 64 -> 32 -> 16 over the egocentric spatial tensor plus an MLP
over the dense vector. The tile head is a U-Net style decoder whose bottleneck is
FiLM-conditioned on the chosen (type, param), giving full-resolution tile logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from slop_env.core import ActionType

from .spec import N_TYPES, Layout

NEG_INF = -1e9


def _block(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1), nn.GroupNorm(8, cout), nn.GELU())


def _masked(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.float().masked_fill(~mask, NEG_INF)


def masked_kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per row for logits masked with the same mask (masked entries contribute 0)."""
    lp, lq = F.log_softmax(p_logits, -1), F.log_softmax(q_logits, -1)
    pp = lp.exp()
    return torch.where(pp > 0, pp * (lp - lq), torch.zeros_like(pp)).sum(-1)


def _entropy(masked_logits: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(masked_logits, dim=-1)
    return -(logp.exp() * logp).sum(-1)


class SlopPolicy(nn.Module):
    def __init__(self, layout: Layout, width: int = 32, hidden: int = 256):
        super().__init__()
        self.layout = layout
        self.width, self.hidden = width, hidden
        w, P = width, layout.param_size
        self.stem = nn.Sequential(_block(layout.channels, w), _block(w, w))            # 128
        self.down1 = nn.Sequential(_block(w, 2 * w, 2), _block(2 * w, 2 * w))          # 64
        self.down2 = nn.Sequential(_block(2 * w, 4 * w, 2), _block(4 * w, 4 * w))      # 32
        self.down3 = nn.Sequential(_block(4 * w, 4 * w, 2), _block(4 * w, 4 * w))      # 16
        self.dense_mlp = nn.Sequential(nn.Linear(layout.dense, 128), nn.GELU())
        self.torso = nn.Sequential(nn.Linear(8 * w + 128, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())

        self.type_head = nn.Linear(hidden, N_TYPES)
        self.type_emb = nn.Embedding(N_TYPES, 32)
        self.param_head = nn.Sequential(nn.Linear(hidden + 32, hidden), nn.GELU(), nn.Linear(hidden, P))
        self.cond_emb = nn.Embedding(N_TYPES * P, 64)
        self.film = nn.Linear(hidden + 64, 2 * 4 * w)
        self.up2 = _block(8 * w, 4 * w)   # 16->32, concat down2
        self.up1 = _block(6 * w, 2 * w)   # 32->64, concat down1
        self.up0 = _block(3 * w, w)       # 64->128, concat stem
        self.tile_out = nn.Conv2d(w, 1, 1)
        self.value_head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

        lay = layout
        self.register_buffer("arange_hw", torch.arange(lay.hw), persistent=False)

    def config(self) -> dict:
        return {"width": self.width, "hidden": self.hidden}

    # ---- encoder / heads --------------------------------------------------------------------

    def encode(self, spatial: torch.Tensor, dense: torch.Tensor):
        s0 = self.stem(spatial)
        s1 = self.down1(s0)
        s2 = self.down2(s1)
        s3 = self.down3(s2)
        pooled = torch.cat([s3.mean((2, 3)), s3.amax((2, 3))], dim=1)
        h = self.torso(torch.cat([pooled, self.dense_mlp(dense)], dim=1))
        return h, (s0, s1, s2, s3)

    def value(self, h: torch.Tensor) -> torch.Tensor:
        return self.value_head(h).squeeze(-1).float()

    def param_logits(self, h: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        return self.param_head(torch.cat([h, self.type_emb(types)], dim=1))

    def tile_logits(self, h, skips, types, params) -> torch.Tensor:
        s0, s1, s2, s3 = skips
        cond = self.cond_emb(types * self.layout.param_size + params)
        gamma, beta = self.film(torch.cat([h, cond], dim=1)).chunk(2, dim=1)
        x = s3 * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
        x = self.up2(torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), s2], 1))
        x = self.up1(torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), s1], 1))
        x = self.up0(torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), s0], 1))
        return self.tile_out(x).flatten(1)

    # ---- masks from the flat simulation mask (on device) -------------------------------------

    def type_mask(self, flat: torch.Tensor) -> torch.Tensor:
        o = self.layout.off_type
        return flat[:, o:o + N_TYPES] != 0

    def param_mask(self, flat: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        lay = self.layout
        B, P, hw = flat.shape[0], lay.param_size, lay.hw
        out = torch.zeros(B, P, dtype=torch.bool, device=flat.device)
        out[:, 0] = True
        build = flat[:, lay.off_build:lay.off_build + lay.n_buildings * hw].view(B, lay.n_buildings, hw).any(-1)
        recipe = flat[:, lay.off_recipe_param:lay.off_recipe_param + lay.n_recipes] != 0
        unit = flat[:, lay.off_unit_param:lay.off_unit_param + lay.n_units] != 0

        def rows(m: torch.Tensor) -> torch.Tensor:
            r = torch.zeros(B, P, dtype=torch.bool, device=flat.device)
            r[:, :m.shape[1]] = m
            return r

        conv = torch.zeros(B, P, dtype=torch.bool, device=flat.device)
        conv[:, :4] = True
        out = torch.where((types == ActionType.BUILD)[:, None], rows(build), out)
        out = torch.where((types == ActionType.BUILD_CONVEYOR)[:, None], conv, out)
        out = torch.where((types == ActionType.SET_RECIPE)[:, None], rows(recipe), out)
        out = torch.where((types == ActionType.PRODUCE_UNIT)[:, None], rows(unit), out)
        empty = ~out.any(-1)
        out[empty, 0] = True
        return out

    def tile_mask(self, flat: torch.Tensor, types: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        lay = self.layout
        off = torch.full_like(types, lay.off_rally)
        off = torch.where(types == ActionType.BUILD, lay.off_build + params * lay.hw, off)
        off = torch.where(types == ActionType.BUILD_CONVEYOR, torch.full_like(off, lay.off_conveyor), off)
        off = torch.where(types == ActionType.DEMOLISH, torch.full_like(off, lay.off_demolish), off)
        off = torch.where(types == ActionType.SET_RECIPE, torch.full_like(off, lay.off_recipe_tile), off)
        off = torch.where(types == ActionType.PRODUCE_UNIT, torch.full_like(off, lay.off_produce_tile), off)
        idx = off[:, None] + self.arange_hw[None, :]
        m = torch.gather(flat, 1, idx) != 0
        # No-op has no tile; keep the row non-empty so the distribution stays defined
        noop = types == ActionType.NOOP
        m[noop] = False
        m[noop, 0] = True
        return m

    @staticmethod
    def needs_param(types: torch.Tensor) -> torch.Tensor:
        return ((types == ActionType.BUILD) | (types == ActionType.BUILD_CONVEYOR) |
                (types == ActionType.SET_RECIPE) | (types == ActionType.PRODUCE_UNIT))

    @staticmethod
    def needs_tile(types: torch.Tensor) -> torch.Tensor:
        return types != ActionType.NOOP

    # ---- acting --------------------------------------------------------------------------------

    @torch.no_grad()
    def act(self, spatial, dense, flat_mask, deterministic: bool = False) -> dict:
        """Samples one order per row. Returns actions plus everything PPO needs to re-evaluate
        them later (the three masks of the sampled branch, log-prob, value)."""
        h, skips = self.encode(spatial, dense)

        def pick(masked):
            return masked.argmax(-1) if deterministic else torch.distributions.Categorical(logits=masked).sample()

        tmask = self.type_mask(flat_mask)
        tl = _masked(self.type_head(h), tmask)
        types = pick(tl)
        pmask = self.param_mask(flat_mask, types)
        pl = _masked(self.param_logits(h, types), pmask)
        params = pick(pl)
        params = torch.where(self.needs_param(types), params, torch.zeros_like(params))
        lmask = self.tile_mask(flat_mask, types, params)
        ll = _masked(self.tile_logits(h, skips, types, params), lmask)
        tiles = pick(ll)

        logp = (F.log_softmax(tl, -1).gather(1, types[:, None]).squeeze(1)
                + self.needs_param(types) * F.log_softmax(pl, -1).gather(1, params[:, None]).squeeze(1)
                + self.needs_tile(types) * F.log_softmax(ll, -1).gather(1, tiles[:, None]).squeeze(1))
        return {"type": types, "param": params, "tile": tiles, "logp": logp, "value": self.value(h),
                "type_mask": tmask, "param_mask": pmask, "tile_mask": lmask}

    def branch_logits(self, spatial, dense, type_mask, param_mask, tile_mask, types, params):
        """Masked logits of the three heads along the stored branch, plus the torso features."""
        h, skips = self.encode(spatial, dense)
        tl = _masked(self.type_head(h), type_mask)
        pl = _masked(self.param_logits(h, types), param_mask)
        ll = _masked(self.tile_logits(h, skips, types, params), tile_mask)
        return tl, pl, ll, h

    def evaluate(self, spatial, dense, type_mask, param_mask, tile_mask, types, params, tiles):
        """Log-prob, entropy and value of stored actions under the current parameters."""
        tl, pl, ll, h = self.branch_logits(spatial, dense, type_mask, param_mask, tile_mask, types, params)
        np_, nt = self.needs_param(types), self.needs_tile(types)
        logp = (F.log_softmax(tl, -1).gather(1, types[:, None]).squeeze(1)
                + np_ * F.log_softmax(pl, -1).gather(1, params[:, None]).squeeze(1)
                + nt * F.log_softmax(ll, -1).gather(1, tiles[:, None]).squeeze(1))
        entropy = _entropy(tl) + np_ * _entropy(pl) + nt * _entropy(ll)
        return logp, entropy, self.value(h)

    def to_rows(self, out: dict) -> torch.Tensor:
        """[B, 4] uint8 action rows (type, tile_x, tile_y, param) for SlopCore.step."""
        W = self.layout.width
        t, p, l = out["type"], out["param"], out["tile"]
        rows = torch.stack([t, l % W, l // W, p], dim=1)
        rows[t == ActionType.NOOP] = 0
        return rows.to(torch.uint8)
