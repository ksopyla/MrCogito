"""How compressible are a trained model's far keys? One pass, no training (kernel review, §5.6 bets 1, 2, 3, 5).

The kernel review (docs/literature_review/kernel_methods_attention_and_generation.md, §5.6) reads one attention head
as a kernel smoother over the document's keys. This script measures, on real long documents, how many stored items
the far part of that smoother needs:

  Bet 1  compression exponent. For each head and each prefix, the far keys (all but the last `--local` tokens before
         a block of `--queries` query positions, and without the first `--sinks` tokens of each window, the attention
         sinks, which stay exact as in every compressed-attention design) are clustered (k-means++ seeding, best of
         `--restarts`, in the metric the head's own past queries induce on logit differences) and read back as C
         summaries. Order 0 stores per cluster its centre, the mean
         value and log(count); order 2 adds the key covariance and the value-key cross covariance (the Gaussian
         cumulant correction). Read error = ||O - O_hat||_F / ||O - mean(V)||_F over the query block (1 = no better
         than the plain average of the far values, which is what one cluster gives). C at 5 / 10 / 20 % error per
         prefix length gives the exponent alpha of C ~ N^alpha.
  Bet 3  logit spread and the degree split. Per query, the spread (std) of the far logits outside the top 64, and the
         read error of "exact exponential on the top 64, degree-2 (or 4) Taylor polynomial of exp on the rest"
         around the tilted centre (mean + variance of the bulk logits): the polynomial part is linear-time.
  Bet 5  per-head budgets. Reported per head: far attention share and C at 10 %; wide heads need few summaries.
  Bet 2  concepts as modes. Mean shift (von Mises-Fisher kernel, width beta) on mean-centred unit hidden states at
         two depths; distinct modes against prefix length.

Two key versions per head: "rope" (keys and queries as the model uses them, rotated by position) and "content"
(before rotation). A model whose native context is shorter than the span (SmolLM2: 8k) is run window by window;
then only "content" crosses windows (positions restart in each window), and "rope" is measured inside the first
window only. A layer the model runs without positions (SmolLM3: every fourth layer, NoPE) has only "content", which
is then its real read (rows carry model_rope=False). Rotations come from the model's own rotary table (Qwen3 and
SmolLM3 thetas, any rope scaling); Qwen3's keys are taken after its per-head norm. --per_head clusters for each query
head in its own metric instead of once per KV head (our 140M model shares one KV head among 14 query heads).

Capture check: for each measured layer the script recomputes the attention output of the query block from the
captured queries, keys and values and compares it with the module's own (relative error printed and stored;
the run stops above 3 %).

Usage (one GPU; spans from evaluation/long_context_compare.py prepare, the release long-document spans):
  CUDA_VISIBLE_DEVICES=0 uv run python analysis/kernel_key_measure.py --model Meridian21Lab/full-attention-140m-11.5bt \
      --spans Cache/e38_board/longctx/spans_64k.json.gz --docs_per_source 2 --out Cache/kernel_measure/fa140m.json
  CUDA_VISIBLE_DEVICES=1 uv run python analysis/kernel_key_measure.py --model HuggingFaceTB/SmolLM2-135M \
      --spans Cache/e38_board/longctx/spans_64k.json.gz --docs_per_source 2 --out Cache/kernel_measure/smollm2.json
Pipeline check on a laptop: --text_file README.md --span 4096 --device cpu (any long text file).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TARGETS = (0.05, 0.10, 0.20)


def log(*a):
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}]", *a, file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------ models + capture
def rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """x [S, H, dh] rotated at positions pos [S] (rotate-half layout: ours and Llama/SmolLM2 alike)."""
    dh = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, dh, 2, device=x.device, dtype=torch.float32) / dh))
    f = pos.float()[:, None] * inv
    emb = torch.cat([f, f], -1)
    cos, sin = emb.cos()[:, None, :], emb.sin()[:, None, :]
    x1, x2 = x[..., : dh // 2], x[..., dh // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


class Capture:
    """Forward hooks that keep the last call's q, k, v [S, heads, dh] of chosen layers (in the model's own dtype: a
    3B model's 13 layers at 64k in float32 would not fit a 24 GB card), the attention module's own output before its
    output projection (last `tail` positions only, for the capture check), and residual-stream inputs."""

    def __init__(self):
        self.store: dict = {}
        self.handles = []

    def hook_out(self, module, name, shape_fn=None):
        def fn(_m, _inp, out):
            t = out.detach()
            self.store[name] = (shape_fn(t) if shape_fn else t)[0]
        self.handles.append(module.register_forward_hook(fn))

    def hook_in(self, module, name, shape_fn=None, tail=None):
        def fn(_m, args, kwargs):
            t = (args[0] if args else next(iter(kwargs.values()))).detach()
            t = (shape_fn(t) if shape_fn else t)[0]
            self.store[name] = t[-tail:].clone() if tail else t
        self.handles.append(module.register_forward_pre_hook(fn, with_kwargs=True))

    def close(self):
        for h in self.handles:
            h.remove()


def load(name: str, device: str, dtype: torch.dtype):
    """(spec dict, tokenizer). spec: model, family, layers to measure, heads, theta, native length, lead tokens."""
    from transformers import AutoTokenizer

    folder = Path(name)
    if not folder.exists():
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(name))
    cfg = json.loads((folder / "config.json").read_text())
    tok = AutoTokenizer.from_pretrained(str(folder))
    if cfg.get("model_type") == "perceiver_ar":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from evaluation.lm_eval_perceiver_ar import load_perceiver_ar_for_eval

        backend = "flex" if device.startswith("cuda") else "sdpa"
        model = load_perceiver_ar_for_eval(str(folder), device=device, dtype=dtype, attn_backend=backend)
        c = model.config
        g = list(c.resolved_global_positions)  # the full-attention (reading) layer(s); the rest are 128-token windows
        theta = float(c.rope_theta)
        spec = dict(model=model, family="perceiver_ar", layers=g, H=c.num_attention_heads, G=c.num_kv_heads,
                    dh=c.head_dim, theta=theta, native=int(c.max_sequence_length),
                    lead=[int(c.eos_token_id)], hidden_layers=[g[0], len(model.layers) - 1], n_layers=len(model.layers),
                    rope_layers={i: bool(model.layers[i].attn.use_rope) for i in g},
                    rope=lambda x, p: rope(x, p, theta))
        return spec, tok
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(str(folder), dtype=dtype, attn_implementation="sdpa").to(device).eval()
    c = model.config
    H, G = c.num_attention_heads, getattr(c, "num_key_value_heads", c.num_attention_heads)
    dh = getattr(c, "head_dim", None) or c.hidden_size // H
    theta = getattr(c, "rope_theta", None) or (getattr(c, "rope_parameters", None) or {}).get("rope_theta", 10000.0)
    n = c.num_hidden_layers
    # SmolLM3: no_rope_layers[i] == 0 marks a layer that reads without positions (NoPE)
    nope = getattr(c, "no_rope_layers", None) or [1] * n
    rot = model.model.rotary_emb  # the model's own rotary table (Qwen3 / SmolLM3 thetas, any rope scaling)

    def hf_rope(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        cos, sin = rot(x, p[None].long())  # [1, S, dh]
        cos, sin = cos[0, :, None, :].float(), sin[0, :, None, :].float()
        x1, x2 = x[..., : dh // 2], x[..., dh // 2:]
        return x * cos + torch.cat([-x2, x1], -1) * sin

    spec = dict(model=model, family="hf_llama", layers=list(range(n)), H=H, G=G, dh=dh, theta=float(theta),
                native=int(c.max_position_embeddings), lead=[], hidden_layers=[n // 4, n - 1], n_layers=n,
                rope_layers={i: bool(nope[i]) for i in range(n)}, rope=hf_rope)
    return spec, tok


def attach(spec, cap: Capture):
    m, H, G, dh = spec["model"], spec["H"], spec["G"], spec["dh"]
    if spec["family"] == "perceiver_ar":
        for i in spec["layers"]:
            a = m.layers[i].attn
            cap.hook_out(a.q_norm, f"q{i}")                                       # [B,S,H,dh] after q_norm
            cap.hook_out(a.k_norm, f"k{i}")                                       # [B,S,G,dh] after k_norm
            cap.hook_out(a.wv, f"v{i}", lambda t: t.view(t.shape[0], t.shape[1], G, dh))
            cap.hook_in(a.wo, f"o{i}", lambda t: t.view(t.shape[0], t.shape[1], H, dh), tail=256)
        for i in spec["hidden_layers"]:
            cap.hook_in(m.layers[i], f"h{i}")
        return
    layers = m.model.layers
    for i in spec["layers"]:
        a = layers[i].self_attn
        if hasattr(a, "q_norm"):  # Qwen3: per-head RMS norm after the projection, before rotary
            cap.hook_out(a.q_norm, f"q{i}", lambda t: t.view(t.shape[0], t.shape[1], H, dh))
            cap.hook_out(a.k_norm, f"k{i}", lambda t: t.view(t.shape[0], t.shape[1], G, dh))
        else:
            cap.hook_out(a.q_proj, f"q{i}", lambda t: t.view(t.shape[0], t.shape[1], H, dh))
            cap.hook_out(a.k_proj, f"k{i}", lambda t: t.view(t.shape[0], t.shape[1], G, dh))
        cap.hook_out(a.v_proj, f"v{i}", lambda t: t.view(t.shape[0], t.shape[1], G, dh))
        cap.hook_in(a.o_proj, f"o{i}", lambda t: t.view(t.shape[0], t.shape[1], H, dh), tail=256)
    for i in spec["hidden_layers"]:
        cap.hook_in(layers[i], f"h{i}")


@torch.no_grad()
def forward_windows(spec, ids: list[int], device: str, keep_dtype=torch.bfloat16):
    """Run the model over ids (one row if it fits the native length, else consecutive windows, each starting with
    the model's lead token if it has one); return per layer q, k, v [S, heads, dh] (keep_dtype) over every position
    the model saw (lead tokens included: they are the attention sinks), the position inside its window, the window
    id, the token id of each position, and the attention outputs of each window's last 256 positions for the
    capture check."""
    m, W = spec["model"], spec["native"] - len(spec["lead"])
    out: dict = {}
    pos_all, win_all, tok_all, checks = [], [], [], []
    for w, s in enumerate(range(0, len(ids), W)):
        chunk = spec["lead"] + ids[s:s + W]
        x = torch.tensor([chunk], device=device)
        cap = Capture()
        attach(spec, cap)
        try:
            if spec["family"] == "perceiver_ar":
                m.hidden_states(x, doc_ids=torch.zeros_like(x))
            else:
                m.model(input_ids=x)
        finally:
            cap.close()
        for key, t in cap.store.items():
            if key[0] == "o":
                checks.append((w, key, t[-256:].to(keep_dtype)))
                continue
            out.setdefault(key, []).append(t.to(keep_dtype))
        pos_all.append(torch.arange(len(chunk)))
        win_all.append(torch.full((len(chunk),), w))
        tok_all += chunk
        del cap
    res = {k: torch.cat(v) for k, v in out.items()}
    return res, torch.cat(pos_all).to(device), torch.cat(win_all).to(device), tok_all, checks


def capture_check(spec, cap, pos, win, checks) -> dict:
    """Recompute each window's last 256 attention outputs from captured q, k, v (rotated by our own rope) and
    compare with the module's output: relative Frobenius error per layer (max over windows)."""
    H, G, dh = spec["H"], spec["G"], spec["dh"]
    errs = {}
    for w, key, o_ref in checks:
        i = int(key[1:])
        sel = torch.nonzero(win == w).flatten()
        q, k, v = (cap[f"{c}{i}"][sel].float() for c in "qkv")
        p = pos[sel]
        if spec["rope_layers"][i]:
            q, k = spec["rope"](q, p), spec["rope"](k, p)
        qb = q[-256:]
        S = k.shape[0]
        z = torch.einsum("thd,shd->hts", qb, k.repeat_interleave(H // G, dim=1)) / math.sqrt(dh)
        t_idx = torch.arange(S - qb.shape[0], S, device=z.device)
        mask = torch.arange(S, device=z.device)[None, :] <= t_idx[:, None]
        z = z.masked_fill(~mask[None], float("-inf"))
        o = torch.einsum("hts,shd->thd", z.softmax(-1), v.repeat_interleave(H // G, dim=1))
        ref = o_ref.float()
        e = float((o - ref).norm() / ref.norm().clamp_min(1e-9))
        errs[i] = max(errs.get(i, 0.0), e)
    return errs


# ---------------------------------------------------------------------------------------------------- bet 1: k-means
def seed_order(x: torch.Tensor, C_max: int, gen: torch.Generator) -> torch.Tensor:
    """k-means++ seeding in growing rounds: each round draws a sixteenth as many new centres as there already are (one
    at a time up to 16), each with probability proportional to its squared distance to the nearest centre so far.
    Returns point indices in draw order; every prefix is a seeding for that many centres (the ladder reuses one
    draw). Small rounds keep two new centres from landing in the same uncovered group (whole doubling rounds did:
    76 % purity on 16 planted clusters)."""
    N = x.shape[0]
    C_max = min(C_max, N)
    idx = [torch.randint(N, (1,), generator=gen, device=x.device)]
    d2 = ((x - x[idx[0]]) ** 2).sum(1)
    n = 1
    while n < C_max:
        m = min(max(1, n // 16), C_max - n)
        new = torch.multinomial(d2.clamp_min(0) + 1e-30, m, replacement=False, generator=gen)
        idx.append(new)
        c = x[new]
        cc = (c * c).sum(1)[None]
        for a in range(0, N, 8192):
            xa = x[a:a + 8192]
            d = ((xa * xa).sum(1, keepdim=True) - 2 * xa @ c.T + cc).min(1).values
            d2[a:a + 8192] = torch.minimum(d2[a:a + 8192], d)
        n += m
    return torch.cat(idx)


def kmeans(x: torch.Tensor, C: int, iters: int, gen: torch.Generator, seeds=None) -> torch.Tensor:
    """Lloyd's k-means on x [N, d] (float32) from k-means++ seeds. `seeds`: a list of seed_order draws (first C of
    each used); one run per draw, the labels of the lowest objective (mean squared distance to the centre, here the
    mean squared logit error over past queries) are returned."""
    if seeds is None:
        seeds = [seed_order(x, C, gen)]
    N = x.shape[0]
    xx = (x * x).sum(1, keepdim=True)
    best, best_obj = None, float("inf")
    for sd in seeds:
        cent = x[sd[:C]].clone()
        Cn = cent.shape[0]
        lab = None
        for it in range(iters + 1):
            labs, dmin = [], []
            for a in range(0, N, 8192):
                d = xx[a:a + 8192] - 2 * x[a:a + 8192] @ cent.T + (cent * cent).sum(1)[None]
                m = d.min(1)
                labs.append(m.indices)
                dmin.append(m.values)
            new = torch.cat(labs)
            obj = float(torch.cat(dmin).clamp_min(0).mean())
            if it == iters or (lab is not None and bool((new == lab).all())):
                lab = new
                break
            lab = new
            cnt = torch.bincount(lab, minlength=Cn).float()
            s = torch.zeros_like(cent).index_add_(0, lab, x)
            cent = torch.where((cnt == 0)[:, None], cent, s / cnt.clamp_min(1)[:, None])
        if obj < best_obj:
            best, best_obj = lab, obj
    return best


def summaries(k: torch.Tensor, v: torch.Tensor, lab: torch.Tensor, C: int, order2: bool):
    cnt = torch.bincount(lab, minlength=C).float()
    keep = cnt > 0
    mu = torch.zeros(C, k.shape[1], device=k.device).index_add_(0, lab, k) / cnt.clamp_min(1)[:, None]
    vb = torch.zeros(C, v.shape[1], device=k.device).index_add_(0, lab, v) / cnt.clamp_min(1)[:, None]
    out = dict(cnt=cnt[keep], mu=mu[keep], vb=vb[keep])
    if order2:
        dk, dv = k - mu[lab], v - vb[lab]
        Skk = torch.zeros(C, k.shape[1], k.shape[1], device=k.device).index_add_(0, lab, dk[:, :, None] * dk[:, None, :])
        Svk = torch.zeros(C, v.shape[1], k.shape[1], device=k.device).index_add_(0, lab, dv[:, :, None] * dk[:, None, :])
        out["Skk"] = (Skk / cnt.clamp_min(1)[:, None, None])[keep]
        out["Svk"] = (Svk / cnt.clamp_min(1)[:, None, None])[keep]
    return out


def read_summaries(q: torch.Tensor, s: dict, scale: float) -> torch.Tensor:
    """q [T, dh] → approximate far read [T, dv] from cluster summaries (order 0, or order 2 when present)."""
    z = scale * q @ s["mu"].T + s["cnt"].log()[None]
    if "Skk" in s:
        qs = scale * q
        z = z + 0.5 * torch.einsum("td,cde,te->tc", qs, s["Skk"], qs)
        w = z.softmax(-1)
        return w @ s["vb"] + torch.einsum("tc,cvd,td->tv", w, s["Svk"], qs)
    return z.softmax(-1) @ s["vb"]


def read_error(o: torch.Tensor, o_hat: torch.Tensor, vbar: torch.Tensor) -> float:
    return float((o - o_hat).norm() / (o - vbar[None]).norm().clamp_min(1e-12))


def c_at(curve: list[tuple[int, float]], target: float):
    """Smallest C reaching the error target, log-interpolated between ladder points (None if never reached)."""
    prev = None
    for C, e in curve:
        if e <= target:
            if prev is None or prev[1] <= e:
                return float(C)
            (c0, e0), (c1, e1) = prev, (C, e)
            t = (math.log(e0) - math.log(target)) / max(math.log(e0) - math.log(max(e1, 1e-12)), 1e-12)
            return float(math.exp(math.log(c0) + t * (math.log(c1) - math.log(c0))))
        prev = (C, e)
    return None


# ------------------------------------------------------------------------------------------- bet 3: degree split
def split_read(z: torch.Tensor, v: torch.Tensor, top: int, degree: int) -> torch.Tensor:
    """z [T, N] far logits, v [N, dv]: exact exp on each query's top `top` logits, Taylor polynomial of exp of
    `degree` on the rest, centred at the tilted mean of the bulk (mean + variance)."""
    T, N = z.shape
    top = min(top, N)
    tv, ti = z.topk(top, dim=1)
    bulk = torch.ones_like(z, dtype=torch.bool).scatter_(1, ti, False)
    zb = torch.where(bulk, z, torch.nan)
    mean = torch.nanmean(zb, 1, keepdim=True)
    var = torch.nanmean((zb - mean) ** 2, 1, keepdim=True)
    c = mean + var
    x = z - c
    poly = torch.ones_like(x)
    term = torch.ones_like(x)
    for p in range(1, degree + 1):
        term = term * x / p
        poly = poly + term
    w = torch.where(bulk, poly, torch.exp(x.clamp(max=80)))
    w = w / w.sum(1, keepdim=True)
    return w @ v


# --------------------------------------------------------------------------------------------- bet 1+3 per layer
def whiten(qp: torch.Tensor, kf: torch.Tensor, scale: float) -> torch.Tensor:
    """Keys mapped so that Euclidean distance² = mean squared logit difference over the past queries qp [n, dh]."""
    M = (scale ** 2) * (qp.T @ qp) / qp.shape[0]
    ev, U = torch.linalg.eigh(M)
    return kf @ (U * ev.clamp_min(0).sqrt()[None])


def ladder_curves(kw, kf, vf, heads, rungs, order2_max, iters, gen, restarts, scale, vbar):
    """Read error of each head in `heads` from C cluster summaries, for every C in rungs (one k-means per rung on the
    whitened keys kw, shared by those heads). Returns (order-0 curves, order-2 curves), one list per head."""
    c0 = [[] for _ in heads]
    c2 = [[] for _ in heads]
    seeds = [seed_order(kw, max(rungs), gen) for _ in range(restarts)] if rungs else None
    for C in rungs:
        lab = kmeans(kw, C, iters, gen, seeds)
        o2 = C <= order2_max
        s = summaries(kf, vf, lab, C, o2)
        s0 = {k_: s[k_] for k_ in ("cnt", "mu", "vb")}
        for j, hd in enumerate(heads):
            c0[j].append((C, read_error(hd["o"], read_summaries(hd["q"], s0, scale), vbar)))
            if o2:
                c2[j].append((C, read_error(hd["o"], read_summaries(hd["q"], s, scale), vbar)))
    return c0, c2


def measure_head_group(q_grp, k, v, sink, starts, local, Tq, dh, ladder, order2_max, iters, gen, restarts=2, top=64,
                       per_head=False):
    """One KV head and its query heads. q_grp [S, h_g, dh], k [S, dh], v [S, dv], sink [S] bool (the first tokens
    of each window, kept exact). For each query-block start P: far keys = [0, P - local) without the sinks, queries
    [P, P + Tq); the exact part is the sinks plus [P - local, P + Tq) (causal). By default clusters are shared by the
    group (the KV cache is per KV head) and the metric is the group's past queries' second moment; per_head=True
    clusters separately for each query head in its own metric (a per-head memory: h_g times the summaries)."""
    scale = 1.0 / math.sqrt(dh)
    rows = []
    for P in starts:
        Nf0 = P - local
        if Nf0 < 64:
            continue
        far = torch.nonzero(~sink[:Nf0]).flatten()
        snk = torch.nonzero(sink[:Nf0]).flatten()
        kf, vf = k[far], v[far]
        Nf = kf.shape[0]
        qb = q_grp[P:P + Tq]  # [Tq, h_g, dh]
        loc_k = k[Nf0:P + Tq]
        vbar = vf.mean(0)
        heads = []
        for j in range(qb.shape[1]):
            qj = qb[:, j]
            z = scale * qj @ kf.T
            o = z.softmax(-1) @ vf
            # far share of the attention mass; the exact part: sinks + local window (causal inside the block)
            zl = scale * qj @ loc_k.T
            tq = torch.arange(qb.shape[0], device=z.device)
            lpos = torch.arange(loc_k.shape[0], device=z.device)
            zl = zl.masked_fill(lpos[None] > (local + tq)[:, None], float("-inf"))
            if snk.numel():
                zl = torch.cat([scale * qj @ k[snk].T, zl], 1)
            lse_f, lse_l = torch.logsumexp(z, 1), torch.logsumexp(zl, 1)
            far_share = float(torch.sigmoid(lse_f - lse_l).median())
            tv = z.topk(min(top, Nf), dim=1).indices
            bulk = torch.ones_like(z, dtype=torch.bool).scatter_(1, tv, False)
            zb = torch.where(bulk, z, torch.nan)
            spread = torch.sqrt(torch.nanmean((zb - torch.nanmean(zb, 1, keepdim=True)) ** 2, 1))
            topshare = float((z.softmax(-1).gather(1, tv).sum(1)).median())
            heads.append(dict(o=o, q=qj, z=z, far_share=far_share, bulk_spread=float(spread.median()),
                              top64_share=topshare,
                              split2=read_error(o, split_read(z, vf, top, 2), vbar),
                              split4=read_error(o, split_read(z, vf, top, 4), vbar)))
        rungs = [C for C in ladder if C <= Nf // 2]
        if per_head:
            curves0, curves2 = [], []
            for j, hd in enumerate(heads):
                a0, a2 = ladder_curves(whiten(q_grp[:P, j], kf, scale), kf, vf, [hd], rungs, order2_max, iters, gen,
                                       restarts, scale, vbar)
                curves0.append(a0[0])
                curves2.append(a2[0])
        else:  # past queries of the whole group (available at write time)
            curves0, curves2 = ladder_curves(whiten(q_grp[:P].reshape(-1, dh), kf, scale), kf, vf, heads, rungs,
                                             order2_max, iters, gen, restarts, scale, vbar)
        for j, hd in enumerate(heads):
            r = dict(P=P, n_far=Nf, head_in_group=j, far_share=hd["far_share"], bulk_spread=hd["bulk_spread"],
                     top64_share=hd["top64_share"], split2_err=hd["split2"], split4_err=hd["split4"],
                     curve0=curves0[j], curve2=curves2[j])
            for t in TARGETS:
                r[f"C0_at_{int(t * 100)}"] = c_at(curves0[j], t)
                r[f"C2_at_{int(t * 100)}"] = c_at(curves2[j], t)
            rows.append(r)
    return rows


# ------------------------------------------------------------------------------------------------ bet 2: mean shift
@torch.no_grad()
def mean_shift_modes(x: torch.Tensor, beta: float, iters: int = 30, tol: float = 1e-4, chunk: int = 2048):
    """Non-blurring mean shift on the unit sphere, kernel exp(beta (cos - 1)); every point starts a walker.
    Returns (number of modes, label of each point)."""
    data = x.to(torch.bfloat16)
    y = x.clone()
    for _ in range(iters):
        new = torch.empty_like(y)
        for a in range(0, y.shape[0], chunk):
            w = torch.softmax(beta * (y[a:a + chunk].to(torch.bfloat16) @ data.T).float(), -1)
            new[a:a + chunk] = F.normalize((w.to(torch.bfloat16) @ data).float(), dim=-1)
        moved = float((new - y).norm(dim=-1).max())
        y = new
        if moved < tol:
            break
    # merge walkers that end within a small angle of each other (leader clustering)
    thr = 1 - 0.5 / beta
    lab = torch.full((y.shape[0],), -1, dtype=torch.long, device=y.device)
    n = 0
    while True:
        free = torch.nonzero(lab < 0).flatten()
        if free.numel() == 0:
            break
        lead = y[free[0]]
        near = (y[free] @ lead) >= thr
        lab[free[near]] = n
        n += 1
    return n, lab


# ------------------------------------------------------------------------------------------------------------ main
def load_docs(a, tok) -> list[dict]:
    if a.text_file:
        text = Path(a.text_file).read_text()
        ids = tok(text, add_special_tokens=False)["input_ids"]
        while len(ids) < a.span:
            ids = ids + ids
        return [dict(source="text_file", doc=0, ids=ids[: a.span])]
    with gzip.open(a.spans, "rt") as f:
        sp = json.load(f)
    docs = []
    for src, items in sp["sources"].items():
        for d in items[: a.docs_per_source]:
            ids = tok(d["text"], add_special_tokens=False)["input_ids"][: a.span]
            docs.append(dict(source=src, doc=d["doc"], ids=ids))
    return docs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--spans", default="", help="spans_64k.json.gz (evaluation/long_context_compare.py prepare)")
    ap.add_argument("--text_file", default="", help="pipeline check: any long text file instead of --spans")
    ap.add_argument("--docs_per_source", type=int, default=2)
    ap.add_argument("--span", type=int, default=65024, help="tokens per document (the model's lead token not counted)")
    ap.add_argument("--starts", default="2048,4096,7936,16384,32768,64768",
                    help="query-block starts (P); 7936 is the last that fits an 8k window with its queries")
    ap.add_argument("--local", type=int, default=1024, help="tokens before the query block kept exact (not far)")
    ap.add_argument("--queries", type=int, default=256, help="query positions per block")
    ap.add_argument("--ladder", default="1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384")
    ap.add_argument("--order2_max", type=int, default=2048, help="largest C with the order-2 summaries")
    ap.add_argument("--iters", type=int, default=10, help="k-means iterations")
    ap.add_argument("--restarts", type=int, default=2, help="k-means seedings per rung; the lowest objective is kept")
    ap.add_argument("--sinks", type=int, default=4, help="first positions of every window kept exact (sinks)")
    ap.add_argument("--per_head", action="store_true",
                    help="cluster for each query head in its own metric (default: one clustering per KV head, shared "
                         "by its query heads)")
    ap.add_argument("--betas", default="3,5,10,20",
                    help="mean-shift kernel widths (bet 2; laptop check: 3 gives 2-3 modes, 10 mostly singletons on "
                         "1k tokens); empty = skip")
    ap.add_argument("--ms_lengths", default="1024,4096,16384,65024")
    ap.add_argument("--layers", default="", help="comma list of layers to measure (default: all full-attention ones)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    t_start = time.time()
    # TF32 matmuls: logit error ~1e-3 relative, far below the 5-20 % read-error targets; k-means is the cost
    torch.backends.cuda.matmul.allow_tf32 = True
    dtype = getattr(torch, a.dtype) if a.device.startswith("cuda") else torch.float32
    spec, tok = load(a.model, a.device, dtype)
    if a.layers:
        spec["layers"] = [int(x) for x in a.layers.split(",")]
    gen = torch.Generator(device=a.device).manual_seed(a.seed)
    starts = [int(x) for x in a.starts.split(",")]
    ladder = [int(x) for x in a.ladder.split(",")]
    log(f"{a.model}: layers {spec['layers']}, heads {spec['H']}/{spec['G']}, head width {spec['dh']}, "
        f"native {spec['native']}, theta {spec['theta']}")
    docs = load_docs(a, tok)
    res = dict(model=a.model, args=vars(a), native=spec["native"], heads=spec["H"], kv_heads=spec["G"],
               head_dim=spec["dh"], layers=spec["layers"], started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               docs=[], keys=[], modes=[], capture_check={})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for di, d in enumerate(docs):
        t0 = time.time()
        cap, pos, win, ids, checks = forward_windows(spec, d["ids"], a.device)  # ids: every position, leads included
        errs = capture_check(spec, cap, pos, win, checks)
        res["capture_check"][f"{d['source']}:{d['doc']}"] = errs
        worst = max(errs.values()) if errs else 0.0
        log(f"doc {di + 1}/{len(docs)} {d['source']}:{d['doc']}: {len(ids)} tokens, "
            f"{int(win.max()) + 1} window(s), capture check worst {worst:.4f} ({time.time() - t0:.1f} s)")
        if worst > 0.03:
            raise SystemExit(f"capture check failed: {errs}")
        res["docs"].append(dict(source=d["source"], doc=d["doc"], tokens=len(ids), windows=int(win.max()) + 1))
        S = len(ids)
        sink = pos < a.sinks
        G, H, dh = spec["G"], spec["H"], spec["dh"]
        hg = H // G
        for i in spec["layers"]:
            q, k, v = (cap[f"{c}{i}"].float() for c in "qkv")
            versions = [("content", q, k, [P for P in starts if P + a.queries <= S])]
            if spec["rope_layers"][i]:
                # rotated keys only inside the first window (positions restart in each window)
                lim = int((win == 0).sum())
                qr = spec["rope"](q[:lim], pos[:lim])
                kr = spec["rope"](k[:lim], pos[:lim])
                versions.insert(0, ("rope", qr, kr, [P for P in starts if P + a.queries <= lim]))
            for vname, qq, kk, st in versions:
                for g in range(G):
                    rows = measure_head_group(qq[:, g * hg:(g + 1) * hg], kk[:, g], v[: kk.shape[0], g],
                                              sink[: kk.shape[0]], st, a.local, a.queries, dh, ladder, a.order2_max,
                                              a.iters, gen, a.restarts, per_head=a.per_head)
                    for r in rows:
                        # model_rope False: the layer reads without positions (SmolLM3 NoPE), so "content" is its read
                        r.update(source=d["source"], doc=d["doc"], layer=i, kv_head=g, head=g * hg + r["head_in_group"],
                                 keys=vname, model_rope=spec["rope_layers"][i])
                        res["keys"].append(r)
            log(f"  layer {i}: keys measured ({time.time() - t0:.1f} s)")
        betas = [float(b) for b in a.betas.split(",") if b]
        for i in spec["hidden_layers"] if betas else []:
            h = cap[f"h{i}"].float()
            for n_ms in (int(x) for x in a.ms_lengths.split(",")):
                if n_ms > S:
                    continue
                x = F.normalize(h[:n_ms] - h[:n_ms].mean(0, keepdim=True), dim=-1)
                for b in betas:
                    n_modes, lab = mean_shift_modes(x, b)
                    sizes = torch.bincount(lab).sort(descending=True).values
                    top = []
                    if n_ms == max(int(y) for y in a.ms_lengths.split(",") if int(y) <= S) and di == 0:
                        order = torch.bincount(lab).argsort(descending=True)[:12]
                        for m_ in order.tolist():
                            members = torch.nonzero(lab == m_).flatten()[:4000].tolist()
                            words = [ids[t] for t in members]
                            vals, cnts = np.unique(words, return_counts=True)
                            best = vals[np.argsort(-cnts)[:8]]
                            top.append(dict(size=len(members), tokens=[tok.decode([int(t)]) for t in best]))
                    res["modes"].append(dict(source=d["source"], doc=d["doc"], layer=i, n=n_ms, beta=b,
                                             modes=n_modes, largest=sizes[:5].tolist(),
                                             singletons=int((sizes == 1).sum()), top=top))
            log(f"  hidden {i}: modes counted ({time.time() - t0:.1f} s)")
        del cap
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
        res["seconds"] = round(time.time() - t_start, 1)
        out.write_text(json.dumps(res))
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out.write_text(json.dumps(res))
    log(f"wrote {out} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
