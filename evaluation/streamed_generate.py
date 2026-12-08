"""Greedy answers after a row too long for one forward (E41, 2026-12-08): the windowed read of the prompt is done once,
and each answer token reads the last window again with the tokens said so far.

Why. The far-read test (scripts/e41_long_needle.py) scores teacher-forced: the model's prediction at each answer
position given the true prefix. RULER scores what the model writes: it decodes an answer and counts the row as read when
the number appears in it. The two differ when the model starts its answer with other words (" the number for amber is
1234567"): teacher forcing counts the first position as a miss, RULER as read. Above ≈ 512k tokens the row is read
window by window (`PerceiverARLM.hidden_states_streamed`), and the cached decoder (nn/incremental.py), which reads the
whole row in one forward, cannot be used there. Here the windows before the last are read once and the reading layer's
memory of them (its keys and values, one pair per loop pass) is kept; the last window is then read again for every
answer token, with the tokens said so far appended. A step costs one window, not the row.

Exactness. The windows before the last are the streamed read's own (the same grid of `window` and `overlap`), so the
states of the last window are `hidden_states_streamed`'s, and a decoded token is the argmax of those states
(tests/test_streamed_generate.py).
"""
from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn.functional as F


def grid_starts(S: int, window: int, overlap: int) -> list[int]:
    """The streamed read's window starts for a row of S tokens: the first new position of each window (window k reads
    from max(0, start − overlap), its first `overlap` tokens as left context)."""
    out, a = [], 0
    while a < S:
        out.append(a)
        a = min(S, max(0, a - overlap) + window)
    return out


class StreamedPrefix:
    """The windowed read of ids[:, :upto], kept: `states(tail)` reads a tail that starts at max(0, upto − overlap)
    through that memory, as the streamed read's next window would; `greedy` decodes after a prompt tail."""

    @torch.no_grad()
    def __init__(self, model, ids: torch.Tensor, upto: int, *, window: int, overlap: int):
        att = model.layers[model.config.global_layer_index].attn
        if att.tree is None or att.tree_reasoner is not None or att.tree_writer is not None:
            raise NotImplementedError("streamed reading: a tree read without a reasoner or wide summaries")
        blk = int(att.concept["block"])
        if window % blk or overlap % blk or not 0 <= overlap < window:
            raise ValueError(f"window and overlap must be multiples of {blk}, overlap below window")
        if upto not in grid_starts(upto + 1, window, overlap):
            raise ValueError(f"{upto} is not a window start of the streamed read (window {window}, overlap {overlap})")
        self.model, self.att, self.upto, self.overlap = model, att, int(upto), int(overlap)
        self.lo = max(0, self.upto - self.overlap)
        doc = torch.zeros_like(ids)
        att.stream = {"overlap": int(overlap), "pass": 0, "mem": [], "doc": None, "len": 0, "doc_new": None}
        try:
            a = 0
            while a < self.upto:  # hidden_states_streamed's loop, the states themselves not kept
                lo = max(0, a - overlap)
                b = min(self.upto, lo + window)
                model.hidden_states(ids[:, lo:b], doc_ids=doc[:, lo:b])
                st = att.stream
                st["doc"], st["len"], st["pass"] = st["doc_new"][:, :b], b, 0
                st["mem"] = [(km[:, :b], vm[:, :b]) for km, vm in st["mem"]]
                a = b
            self.snap = att.stream
        finally:
            att.stream = None

    @torch.no_grad()
    def states(self, tail: torch.Tensor) -> torch.Tensor:
        """Final-norm states [B, T, d] of `tail` [B, T], the row's tokens from `self.lo` on. The kept memory is not
        changed (every call starts from it)."""
        self.att.stream = {**self.snap, "mem": list(self.snap["mem"]), "pass": 0}
        try:
            return self.model.hidden_states(tail, doc_ids=torch.zeros_like(tail))
        finally:
            self.att.stream = None

    @torch.no_grad()
    def greedy(self, prompt_tail: torch.Tensor, new: int, *, eos: int,
               stop: Optional[Callable[[list[int]], bool]] = None) -> list[int]:
        """Greedy decoding of up to `new` tokens after `prompt_tail` [1, T] (the prompt from `self.lo` on); stops
        after eos or when `stop(said)` is true. One read of the last window per token."""
        W = self.model.lm_head.weight
        said: list[int] = []
        for _ in range(int(new)):
            x = prompt_tail if not said else torch.cat(
                [prompt_tail, torch.tensor([said], dtype=prompt_tail.dtype, device=prompt_tail.device)], 1)
            h = self.states(x)[:, -1]
            nxt = int(F.linear(h.float(), W.float()).argmax(-1)[0])                    # a soft cap keeps the argmax
            said.append(nxt)
            if nxt == eos or (stop is not None and stop(said)):
                break
        return said


@torch.no_grad()
def recompute_greedy(model, prompt: torch.Tensor, new: int, *, eos: int,
                     stop: Optional[Callable[[list[int]], bool]] = None) -> list[int]:
    """Greedy decoding by a full forward per token (any model; slow): the reference for short rows."""
    W = model.lm_head.weight
    said: list[int] = []
    for _ in range(int(new)):
        x = prompt if not said else torch.cat(
            [prompt, torch.tensor([said], dtype=prompt.dtype, device=prompt.device)], 1)
        nxt = int(F.linear(model.hidden_states(x)[:, -1].float(), W.float()).argmax(-1)[0])
        said.append(nxt)
        if nxt == eos or (stop is not None and stop(said)):
            break
    return said
