"""E41 oracle summaries (2026-11-30): how much could the tree's summaries carry for this reader, if the writer were
perfect? For one document at a time, free corrections are added to every summary entry (its key and value, and with
--heads a value per query head: the wide writer's format) and tuned by Adam on the summaries-only read's next-token
loss over the document's middle (predicted positions [--fit_from, L - target)). The last `target` tokens are never in
the loss and are the test, scored as the release tests score them (evaluation/long_context_use.py: the same
documents, nats per token over the last 4,096 tokens): through summaries only, and with the normal read, before
tuning and at a few steps. Every weight stays frozen; the model loads as the release tests load it.

An entry readable only by test positions gets no gradient (its first reader is past the fit range), so the tuned
summaries cannot hold the test tokens; what they gain on the test is what the document's earlier text says about it.

    uv run python scripts/e41_oracle_summaries.py --checkpoint CK --data D --cache C --sources gutenberg,arxiv \\
        --docs 1 --span 65536 --steps 40 --out out.json

Reading: tuned summaries-only well below the writer's (toward the normal read): the format can carry the text and
the writer is what falls short (train it harder, other objectives); barely below: the format or the reader is the
limit (more room per node, a reader trained with richer summaries)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))


def log(*a):
    print(*a, file=sys.stderr, flush=True)


class Oracle:
    """Per-entry corrections for one document, created at the first reading-layer call, in units of the entries'
    own spread (so one learning rate fits keys and values). `fn(tree)` is the reading layer's `tree_oracle` hook."""

    def __init__(self, heads: int = 0, head_dim: int = 0, per_head: bool = False):
        self.p, self.scale, self.frm = None, {}, None
        self.h, self.dh, self.per_head = int(heads), int(head_dim), bool(per_head)

    def __call__(self, tree):
        B, E, d = tree.key.shape
        if self.p is None:
            dev = tree.key.device
            self.scale = {"dk": float(tree.key.detach().float().std()), "dv": float(tree.val.detach().float().std())}
            self.p = {"dk": torch.zeros(B, E, d, device=dev, requires_grad=True),
                      "dv": torch.zeros(B, E, tree.val.shape[-1], device=dev, requires_grad=True)}
            if self.per_head:
                self.scale["dvh"] = self.scale["dv"]
                self.p["dvh"] = torch.zeros(B, E, self.h, self.dh, device=dev, requires_grad=True)
            self.frm = tree.frm.detach().clone()
        if self.p["dk"].shape[1] != E:
            raise RuntimeError(f"the tree changed between forwards ({self.p['dk'].shape[1]} → {E} entries)")
        live = (tree.n > 0)[..., None].to(tree.key.dtype)
        tree.key = tree.key + (self.p["dk"] * self.scale["dk"]).to(tree.key.dtype) * live
        tree.val = tree.val + (self.p["dv"] * self.scale["dv"]).to(tree.val.dtype) * live
        if self.per_head:
            vh = (self.p["dvh"] * self.scale["dvh"]).float() * live[..., None].float()
            tree.val_h = vh if tree.val_h is None else tree.val_h + vh

    def params(self):
        return list(self.p.values()) if self.p else []


def reading_attn(model):
    trees = [l.attn for l in model.layers if getattr(l.attn, "tree", None) is not None]
    if len(trees) != 1:
        raise ValueError(f"one tree reading layer expected, found {len(trees)}")
    return trees[0]


def fit_loss(model, ids: np.ndarray, lo: int, hi: int, device) -> torch.Tensor:
    """Mean next-token loss of the predictions per[lo:hi] (per[t] predicts ids[t + 1]), with its graph: the
    training loss path with every other label masked (the per-token path is gradient-free), no z-loss."""
    x = torch.from_numpy(ids)[None].to(device)
    lab = torch.full_like(x, -100)
    lab[:, lo + 1:hi + 1] = x[:, lo + 1:hi + 1]
    z = model.config.z_loss
    model.config.z_loss = 0.0
    try:
        return model(input_ids=x, labels=lab, doc_ids=torch.zeros_like(x)).loss.float()
    finally:
        model.config.z_loss = z


def final_states(model, ids: np.ndarray, device) -> torch.Tensor:
    """The forward's final hidden states [1, S, H], normed, with their graph (the labels path, so no full logits
    are built; its own loss is discarded)."""
    x = torch.from_numpy(ids)[None].to(device)
    seen = {}
    run = model._run_layers

    def spy(h, *a, **k):
        out = run(h, *a, **k)
        seen.setdefault("x", out)
        return out

    lab = torch.full_like(x, -100)
    lab[:, -1] = x[:, -1]
    model._run_layers = spy
    try:
        model(input_ids=x, labels=lab, doc_ids=torch.zeros_like(x))
    finally:
        model._run_layers = run
    return model.final_norm(seen["x"])


def head_logp(model, h: torch.Tensor) -> torch.Tensor:
    """Next-token log-probabilities from normed final states [..., H] (the model's head and soft cap), fp32."""
    import torch.nn.functional as F

    hw, hi = model._head_parts()
    lg = F.linear(hi(h), hw).float()
    if model.config.logit_softcap:
        lg = model.config.logit_softcap * torch.tanh(lg / model.config.logit_softcap)
    return F.log_softmax(lg, -1)


def kl_fit_loss(model, ids: np.ndarray, pos: torch.Tensor, teacher: torch.Tensor, device) -> torch.Tensor:
    """The KL summary objective (tree_kl_distill's form, Cartridges' per-corpus training): the summaries-only read's
    next-token distribution at `pos` pulled toward the normal read's (`teacher`, computed once without the
    corrections), 0.6 forward + 0.4 reverse KL. The teacher at a position knows only the document's prefix, so the
    corrections cannot learn the later words themselves, only what the normal read takes from the earlier text."""
    lps = head_logp(model, final_states(model, ids, device)[0, pos])
    fkl = (teacher.exp() * (teacher - lps)).sum(-1)
    rkl = (lps.exp() * (lps - teacher)).sum(-1)
    return (0.6 * fkl + 0.4 * rkl).mean()


def tune_doc(model, row: np.ndarray, *, target: int, fit_from: int, steps: int, lr: float, evals: list,
             per_head: bool, device, objective: str = "next", kl_positions: int = 2048) -> dict:
    """Tune one document's summary corrections; the test losses at the steps in `evals` (0 = the writer's).
    objective "next": the summaries-only read's next-token loss over the fit range; "kl": its distribution matched
    to the normal read's at `kl_positions` evenly spaced fit-range positions."""
    from evaluation.long_context_use import memory_mode, per_token

    if objective not in ("next", "kl"):
        raise ValueError(f"objective must be next | kl, got {objective!r}")
    att = reading_attn(model)
    T, n = target, len(row) - 1                      # per[t] predicts row[t + 1]; n predicted tokens
    lo, hi = fit_from, n - T
    teacher = pos = None
    if objective == "kl":
        att.tree_oracle = None
        pos = torch.linspace(lo, hi - 1, min(int(kl_positions), hi - lo), device=device).round().long().unique()
        with torch.no_grad(), memory_mode(model, "on"):
            teacher = head_logp(model, final_states(model, row, device)[0, pos])
    orc = Oracle(att.h, att.dh, per_head)
    att.tree_oracle = orc
    out = {"fit_range": [lo, hi], "steps": [], "per_head": per_head, "objective": objective}
    opt, t0 = None, time.time()
    try:
        for s in range(steps + 1):
            if s in evals:
                rec = {"step": s, "seconds": round(time.time() - t0, 1)}
                for mode in ("sumonly", "on"):
                    with memory_mode(model, mode):
                        per = per_token(model, row, device)
                    rec[mode] = float(per[-T:].mean())
                    rec[f"{mode}_fit"] = float(per[lo:hi].mean())
                out["steps"].append(rec)
                log(f"  step {s:3d} ({rec['seconds']:.0f}s): test summaries-only {rec['sumonly']:.4f} normal "
                    f"{rec['on']:.4f} | fit summaries-only {rec['sumonly_fit']:.4f}")
            if s == steps:
                break
            with memory_mode(model, "sumonly"):
                loss = (fit_loss(model, row, lo, hi, device) if objective == "next"
                        else kl_fit_loss(model, row, pos, teacher, device))
            if opt is None:
                opt = torch.optim.Adam(orc.params(), lr=lr)
                # causality check: entries first readable at or after the test's first predicted position
                frm = orc.frm[0]
                out["entries"] = int(frm.numel())
                out["entries_test_only"] = int((frm >= hi).sum())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if s == 0:
                g = orc.p["dk"].grad[0].abs().sum(-1) + orc.p["dv"].grad[0].abs().sum(-1)
                late = orc.frm[0] >= hi  # first readable by a test prediction (query position >= hi) or never
                out["grad_on_test_only_entries"] = float(g[late].sum()) if bool(late.any()) else 0.0
            for g_ in orc.params():
                if g_.grad is not None and not torch.isfinite(g_.grad).all():
                    raise FloatingPointError("non-finite gradient")
            for gr in opt.param_groups:
                gr["lr"] = lr * 0.5 * (1 + math.cos(math.pi * s / steps))
            opt.step()
            out.setdefault("fit_loss", []).append(round(float(loss.detach()), 4))
    finally:
        att.tree_oracle = None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", default="Cache/e38_board/longctx")
    ap.add_argument("--sources", default="gutenberg,arxiv,doab,usgpo,hansard")
    ap.add_argument("--docs", type=int, default=1, help="documents per source (the release tests' first ones)")
    ap.add_argument("--span", type=int, default=65536)
    ap.add_argument("--target", type=int, default=4096)
    ap.add_argument("--fit_from", type=int, default=8192, help="first predicted position in the tuning loss")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.1, help="Adam rate, in units of the entries' spread")
    ap.add_argument("--evals", default="0,5,10,20,40")
    ap.add_argument("--variants", default="kv,kvh", help="kv: key and value corrections; kvh: + a value per head")
    ap.add_argument("--objective", default="next", choices=["next", "kl"],
                    help="next: the summaries-only next-token loss; kl: matched to the normal read (no later words)")
    ap.add_argument("--kl_positions", type=int, default=2048)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    from evaluation.lm_eval_perceiver_ar import load_perceiver_ar_for_eval
    from evaluation.long_context_use import load_docs, memory_mode, per_token

    tok = AutoTokenizer.from_pretrained(a.checkpoint)
    model = load_perceiver_ar_for_eval(a.checkpoint, device=a.device, attn_backend="flex")
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable()
    model.checkpoint_in_eval = True
    eot = int(model.config.eos_token_id)
    evals = sorted({int(x) for x in a.evals.split(",") if x} | {0, a.steps})
    res = {"checkpoint": a.checkpoint, "args": vars(a), "docs": []}
    for src in (s for s in a.sources.split(",") if s):
        all_docs = load_docs(Path(a.data), src, tok, eot, 0, Path(a.cache))
        picked = [j for j, d in enumerate(all_docs) if len(d) >= a.span][: a.docs]
        for j in picked:
            row = all_docs[j][: a.span]
            rec = {"source": src, "doc": j}
            with memory_mode(model, "off"):
                rec["off"] = float(per_token(model, row, a.device)[-a.target:].mean())
            for v in (x for x in a.variants.split(",") if x):
                log(f"{src} doc {j} variant {v}")
                torch.cuda.empty_cache()
                try:
                    rec[v] = tune_doc(model, row, target=a.target, fit_from=a.fit_from, steps=a.steps, lr=a.lr,
                                      evals=evals, per_head=v == "kvh", device=a.device, objective=a.objective,
                                      kl_positions=a.kl_positions)
                except (torch.cuda.OutOfMemoryError, RuntimeError, FloatingPointError) as e:
                    torch.cuda.empty_cache()
                    rec[v] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
                    log(f"  {rec[v]['error']}")
            res["docs"].append(rec)
            Path(a.out).write_text(json.dumps(res, indent=1))  # after every document: a partial result survives
    log("done")


if __name__ == "__main__":
    main()
