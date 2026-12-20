"""E42 (2026-12-20): the trunk's detailed numbers for W&B, at every logging step, merged into the periodic log by the
trainer's `pop_flow` hook (training/concept_pretraining_trainer.py `log`).

Per part of the stack (prelude, memory loop, middle, thinking loop, coda; the token table, the loop's own pass
embeddings and gate), the gradient norm after clipping (the step's update direction, identical on every card after
DDP's all-reduce, so no collective) and the weight norm; the thinking loop's gate and pass-embedding sizes (how
much a later pass adds); the card's peak memory since the last log. Costs one pass over the parameters' norms on
logging steps only.
"""
from __future__ import annotations

import re

import torch
from transformers import TrainerCallback

_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _parts(model) -> dict[int, str]:
    """layer index -> part name, from the model's own layout."""
    cfg = model.config
    n = len(model.layers)
    g = int(getattr(cfg, "global_layer_index", -1)) if hasattr(cfg, "global_layer_index") else -1
    # the memory loop: the reading layer and the message_loop_span layers after it (when it loops)
    loop = (1 + (int(getattr(cfg, "message_loop_span", 1) or 0) if int(getattr(cfg, "message_loop_rounds", 1) or 1) > 1
                 else 0)) if g >= 0 else 0
    span = getattr(model, "think_span", None)
    span = span() if callable(span) else span
    out = {}
    for i in range(n):
        if g >= 0 and i < g:
            out[i] = "prelude"
        elif g >= 0 and i < g + loop:
            out[i] = "memory_loop"
        elif span is not None and span[0] <= i < span[1]:
            out[i] = "think_loop"
        elif span is not None and i >= span[1]:
            out[i] = "coda"
        else:
            out[i] = "middle"
    return out


class DetailCallback(TrainerCallback):
    def __init__(self):
        self._pending: dict[str, float] = {}
        self._parts = None

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        if model is None or args.logging_steps <= 0 or (state.global_step + 1) % int(args.logging_steps):
            return
        m = model.module if hasattr(model, "module") else model
        if not hasattr(m, "layers"):
            return
        if self._parts is None:
            self._parts = _parts(m)
        dev = next(m.parameters()).device
        g2: dict[str, torch.Tensor] = {}
        w2: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, p in m.named_parameters():
                mt = _LAYER.search(name)
                part = self._parts.get(int(mt.group(1)), "other") if mt else (
                    "think_params" if name.startswith("think_") else "embed" if "embed" in name else "other")
                w2[part] = w2.get(part, torch.zeros((), device=dev)) + p.detach().float().pow(2).sum()
                if p.grad is not None:
                    g2[part] = g2.get(part, torch.zeros((), device=dev)) + p.grad.detach().float().pow(2).sum()
            keys = sorted(w2)
            vals = torch.stack([w2[k] for k in keys] + [g2.get(k, torch.zeros((), device=dev)) for k in keys]).sqrt()
            vals = vals.tolist()
            out = {f"weights/{k}": v for k, v in zip(keys, vals[:len(keys)])}
            out.update({f"grads/{k}": v for k, v in zip(keys, vals[len(keys):])})
            gate = getattr(m, "think_gate", None)
            if gate is not None:
                out["think/gate_rms"] = float(gate.detach().float().pow(2).mean().sqrt())
                for t, row in enumerate(m.think_emb.detach().float()):
                    out[f"think/pass_emb_norm_{t + 1}"] = float(row.norm())
        if torch.cuda.is_available():
            out["mem/peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
            torch.cuda.reset_peak_memory_stats()
        self._pending = out

    def pop_flow(self) -> dict[str, float]:
        out, self._pending = self._pending, {}
        return out
