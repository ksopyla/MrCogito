"""E41 (2026-12-06): a learned routing key per concept, trained against the exact member mass.

The scan of the top-down read (`nn/concept_tree.py` `tree_read_sparse`, `scan`) chooses whose tokens a query opens
by each concept's estimated attention mass, log n + q·μ/√d + |q|² σ² / 2d: the mean of its ~8 member keys, an
isotropic spread and the count. At 1M the planted number's later digits are missed because that estimate ranks the
concept holding the digit in the thousands while the digit's own token ranks about 9th of the row by its key (the
2026-12-06 diagnosis, docs/experiments_specs/ahead/E41_tree_concept_model.md): the mean hides the one member a query
wants, and deeper candidate lists or finer groups do not reach it.

`ConceptRouter` gives each concept a routing key and a log-mass bias computed from its members — RecSA's pooler
(arXiv 2611.07232): K = μ + g (p − μ) + σ m, p an attention pool of the member keys along a learned direction, m an
MLP of the normalized statistics [μ/ρ; (p − μ)/σ] — zero at initialisation, where it is the mean-key estimate
exactly. Only the scan uses it; the summaries read as entries keep their mean key, so the reader sees what it was
trained on. `router_kl` is its training signal: for sampled queries, the KL from the exact member mass (each
concept's log-sum-exp of its members' scores for the query, per head, normalized over the concepts the query may
open) to the routing estimate. Every input is detached: no gradient reaches the model (DeepSeek-V3.2's lightning
indexer is trained the same way, by a KL to the main attention with its input detached), so a frozen model's router
can be trained on rows as long as its forward fits, at no risk to what the model already does.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e30


class ConceptRouter(nn.Module):
    """Routing keys [B, C, d] and log-mass biases [B, C] for a reading-layer call's concepts, from their member keys.

    d: key width; hidden: the MLP's width; cap: members pooled per concept (concepts average 8)."""

    def __init__(self, d: int, hidden: int = 128, cap: int = 16):
        super().__init__()
        self.d, self.cap = int(d), int(cap)
        self.w = nn.Parameter(torch.randn(self.d) / math.sqrt(self.d))   # the pool's direction (|w| about 1)
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.1)))          # its temperature on cosines
        self.g = nn.Parameter(torch.zeros(()))                             # gate of the pooled key: 0 at start
        self.inp = nn.Linear(2 * self.d, int(hidden))
        self.out = nn.Linear(int(hidden), self.d + 1)                     # key correction (σ units) + log-mass bias
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, kt: torch.Tensor, mem: torch.Tensor, mu: torch.Tensor, var: torch.Tensor,
                n: torch.Tensor) -> tuple:
        """kt [B, S, d] token keys, mem [B, ≥C, F] member positions (−1 = none, `concept_tree.member_table`),
        mu [B, C, d] mean keys, var [B, C] per-dimension variances, n [B, C] counts → (key [B, C, d], bias [B, C])
        fp32. Concepts with no member get their mean key and no bias."""
        with torch.autocast(device_type=kt.device.type, enabled=False):
            B, C = mu.shape[:2]
            pos = mem[:, :C, :self.cap]
            ok = pos >= 0
            Fm = pos.shape[2]
            bi = torch.arange(B, device=kt.device)[:, None]
            km = kt[bi, pos.clamp_min(0).reshape(B, -1)].float().view(B, C, Fm, -1)  # [B, C, F, d]
            mu, var = mu.float(), var.float()
            a = (F.normalize(km, dim=-1) @ self.w.float()) / self.log_tau.exp()
            a = torch.softmax(a.masked_fill(~ok, NEG), dim=-1) * ok
            p = torch.einsum("bcf,bcfd->bcd", a, km)
            p = torch.where(ok.any(-1, keepdim=True), p, mu)
            sig = var.clamp_min(1e-8).sqrt()[..., None]
            rho = mu.pow(2).mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
            o = self.out(F.silu(self.inp(torch.cat([mu / rho, (p - mu) / sig], dim=-1))))
            key = mu + self.g * (p - mu) + sig * o[..., :-1]
            bias = o[..., -1] * (n > 0)
            return key, bias


def reading_layers(model: nn.Module) -> list:
    """The modules that read the concept tree (one per global layer)."""
    return [m for m in model.modules() if isinstance(getattr(m, "tree", None), dict) and hasattr(m, "tree_router")]


def attach_router(model: nn.Module, router: Optional[nn.Module] = None, path: Optional[str] = None,
                  **kw) -> ConceptRouter:
    """Give every reading layer of `model` the same router: `router`, or one loaded from `path` (a file written by
    scripts/e41_train_router.py: {"config": {...}, "state": state_dict}), or a fresh one (`kw`: hidden, cap)."""
    layers = reading_layers(model)
    if not layers:
        raise ValueError("the model has no concept-tree reading layer")
    if router is None:
        if path is not None:
            blob = torch.load(path, map_location="cpu", weights_only=True)
            router = ConceptRouter(**blob["config"])
            router.load_state_dict(blob["state"])
        else:
            router = ConceptRouter(int(layers[0].dh), **kw)
    dev = next(model.parameters()).device
    router = router.to(dev)
    for m in layers:
        m.tree_router = router
    return router


def estimate(q: torch.Tensor, key: torch.Tensor, bias: Optional[torch.Tensor], var: torch.Tensor, n: torch.Tensor,
             *, variance: bool = True) -> torch.Tensor:
    """A concept's estimated log attention mass for each query and head, as the scan scores it (plus the router's
    bias): log n + q·K/√d + |q|² σ² / 2d (+ b). q [B, Q, h, d], key [B, C, d] → [B, Q, h, C] fp32."""
    d = q.shape[-1]
    qf = q.float()
    lg = torch.einsum("bqhd,bcd->bqhc", qf, key.float()) / math.sqrt(d)
    lg = lg + torch.where(n > 0, n.clamp_min(1.0).log(), torch.zeros_like(n)).float()[:, None, None]
    if variance:
        lg = lg + ((qf ** 2).sum(-1, keepdim=True) / (2 * d)) * var.float()[:, None, None]
    if bias is not None:
        lg = lg + bias.float()[:, None, None]
    return lg


@torch.no_grad()
def member_mass(qs: torch.Tensor, kt: torch.Tensor, cid: torch.Tensor, tok_ok: torch.Tensor, C: int,
                chunk: int = 8) -> torch.Tensor:
    """The exact log attention mass of every concept for each query and head: the log-sum-exp of its members'
    scores q·k/√d. qs [B, Q, h, d], kt [B, S, d], cid [B, S] each token's concept, tok_ok [B, S] (a member) →
    [B, Q, h, C] fp32 (NEG: no member)."""
    B, Q, h, d = qs.shape
    out = []
    for a in range(0, Q, chunk):
        s = torch.einsum("bqhd,bsd->bqhs", qs[:, a:a + chunk].float(), kt.float()) / math.sqrt(d)
        s = s.masked_fill(~tok_ok[:, None, None, :], NEG)
        idx = cid[:, None, None, :].expand_as(s)
        m = torch.full((*s.shape[:3], C), NEG, device=s.device).scatter_reduce(3, idx, s, "amax")
        e = torch.exp(s - m.gather(3, idx)).masked_fill(~tok_ok[:, None, None, :], 0.0)
        z = torch.zeros_like(m).scatter_add_(3, idx, e)
        out.append(torch.where(z > 0, m + z.clamp_min(1e-30).log(), torch.full_like(m, NEG)))
    return torch.cat(out, dim=1)


def router_kl(q: torch.Tensor, kt: torch.Tensor, tree, key: torch.Tensor, bias: torch.Tensor, doc: torch.Tensor, *,
              queries: int, extra: Optional[torch.Tensor] = None, variance: bool = True,
              ks: tuple = (128, 512)) -> Optional[dict]:
    with torch.autocast(device_type=q.device.type, enabled=False):
        return _router_kl(q, kt, tree, key, bias, doc, queries=queries, extra=extra, variance=variance, ks=ks)


def _router_kl(q: torch.Tensor, kt: torch.Tensor, tree, key: torch.Tensor, bias: torch.Tensor, doc: torch.Tensor, *,
               queries: int, extra: Optional[torch.Tensor] = None, variance: bool = True,
               ks: tuple = (128, 512)) -> Optional[dict]:
    """The router's loss for one reading-layer call: KL(exact member mass ‖ routing estimate) over the concepts each
    sampled query may open, per head, averaged. q [B, S, h, d] and kt [B, S, d] detached; `tree` the call's
    TreeIndex; key / bias the router's output (with gradient); `queries` positions drawn uniformly among those
    with four closed blocks behind them, plus `extra` positions [n] (a planted number's answer queries). Returns
    {"loss", "n", and per k in `ks`: the share of the exact mass inside the k concepts the scan would choose
    (largest estimate over the heads), with the router ("recall@k") and with the mean keys ("recall0@k")}, or None
    when the row has no such query."""
    B, S, h, d = q.shape
    cidx = tree.cidx
    gi = cidx.groups
    blk = cidx.block
    C = tree.n_concepts
    lo = 4 * blk
    if S <= lo:
        return None
    dev = q.device
    qi = torch.randint(lo, S, (int(queries),), device=dev)
    if extra is not None and extra.numel():
        qi = torch.cat([qi, extra.to(dev).long()])
    qs = q[:, qi].detach()
    code = gi.codes[0]
    cid = torch.div(code, 512, rounding_mode="floor").clamp(0, C - 1).long()
    tok_ok = code >= 0
    n = tree.n[:, :C].detach()
    var = tree.var[:, :C].detach()
    vis = ((gi.g_close[:, None, :C] <= qi[None, :, None]) & (n[:, None, :] > 0)
           & (cidx.c_doc[:, None, :C] == doc[:, qi][..., None]))                       # [B, Q, C]
    T = member_mass(qs, kt, cid, tok_ok, C).masked_fill(~vis[:, :, None], NEG)
    logp = torch.log_softmax(T, dim=-1)
    p = logp.exp() * vis[:, :, None]
    est = estimate(qs, key, bias, var, n, variance=variance).masked_fill(~vis[:, :, None], NEG)
    logq = torch.log_softmax(est, dim=-1)
    kl = (p * (logp - logq)).masked_fill(~vis[:, :, None], 0.0).sum(-1)               # [B, Q, h]
    ok = vis.any(-1)                                                                   # [B, Q]
    loss = (kl * ok[..., None]).sum() / (ok.sum() * h).clamp_min(1)
    out = {"loss": loss, "n": int(ok.sum())}
    with torch.no_grad():
        est0 = estimate(qs, tree.key[:, :C].detach(), None, var, n, variance=variance)
        for k in ks:
            for name, e in (("recall", est.detach()), ("recall0", est0.masked_fill(~vis[:, :, None], NEG))):
                kk = min(int(k), C)
                top = e.amax(2).topk(kk, dim=-1).indices                               # [B, Q, k] the scan's choice
                got = p.gather(3, top[:, :, None, :].expand(B, top.shape[1], h, kk)).sum(-1)  # [B, Q, h]
                out[f"{name}@{k}"] = float((got * ok[..., None]).sum() / (ok.sum() * h).clamp_min(1))
    return out
