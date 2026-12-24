"""The streamed read of one long document under several settings of the long-session switches, compared with the
first code's read (2026-12-22): do the exact changes leave the model's output where it was, on a real checkpoint?

For each setting: the final states of the document's last `--keep` positions (`hidden_states_streamed`), their
next-token logits, and against the reference setting (the first listed): the share of positions with the same
greedy token, the largest and the mean absolute logit difference, and the seconds the read took.

    uv run python evaluation/check_stream_parity.py CHECKPOINT --mix MIX --length 524288 --keep 8192 \
        --settings first,new,pre4 --out parity.jsonl

Settings: `first` (every window groups the whole row; the scan as first written), `reuse` (kept grouping only),
`scan` (fast scan only), `small` (both, chunks of queries as first sized), `new` (the defaults: both, larger
chunks), `pre4` (new + SCAN_PRE 4), `noscan` (tree_scan off: the walk down chooses; a different read, for its size
of effect), `first27` (the first code with chunks of half the size: nothing else changes, so its distance from
`first` is what the order of the float operations alone moves), `kern` / `kern16` / `kern3` (new with the scan as one
fused kernel: fp32, fp16 with a proved choice, tf32x3), `kernm` / `kernmi` (kern16 / kern with the re-rank as one
fused kernel too).

How to read the result. The model runs in bf16, where one step of rounding is 0.4-0.8 % of a value: two runs whose
float operations come in another order (other chunks, another product shape) differ by that much after a few
layers, and a next-token choice between two nearly equal logits flips. `--dtype fp32` runs the same comparison in
full precision, where the same reordering moves a value by 1e-7 of itself: there the settings that compute the
same thing agree closely, and a setting that computes something else still differs. Each setting is also compared
with the one listed before it (`prev_*`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nn.concept_tree as ct  # noqa: E402
from evaluation.bench_long_session import held_out_text, load  # noqa: E402

SETTINGS = {
    "first": dict(reuse=False, fast=False, pre=0, room=0.0, scan_elems=0),
    "reuse": dict(reuse=True, fast=False, pre=0, room=0.0, scan_elems=0),
    "scan": dict(reuse=False, fast=True, pre=0, room=0.0, scan_elems=0),
    "small": dict(reuse=True, fast=True, pre=0, room=0.0, scan_elems=0),   # both, with the chunks as first sized
    "new": dict(reuse=True, fast=True, pre=0),
    "pre4": dict(reuse=True, fast=True, pre=4),
    "pre2": dict(reuse=True, fast=True, pre=2),
    "noscan": dict(reuse=True, fast=True, pre=0, scan=False),
    "first27": dict(reuse=False, fast=False, pre=0, room=0.0, scan_elems=0, chunk=1 << 27),
    "kern": dict(reuse=True, fast=True, pre=0, kernel="ieee"),        # new + the fused fp32 scan kernel
    "kern16": dict(reuse=True, fast=True, pre=0, kernel="fp16"),      # new + the fused fp16 kernel, proved choice
    "kern3": dict(reuse=True, fast=True, pre=0, kernel="tf32x3"),
    "kernm": dict(reuse=True, fast=True, pre=0, kernel="fp16", member=True),   # kern16 + the fused re-rank
    "kernmi": dict(reuse=True, fast=True, pre=0, kernel="ieee", member=True),  # kern + the fused re-rank
    "kernall": dict(reuse=True, fast=True, pre=0, kernel="fp16", member=True, gather=True),  # + the fused gathers
    "gath": dict(reuse=True, fast=True, pre=0, gather=True),          # new + the fused gathers only
    "mix": dict(reuse=True, fast=True, pre=0, mix=True),              # new + the kept-apart softmax only
    "kernmix": dict(reuse=True, fast=True, pre=0, kernel="fp16", member=True, gather=True, mix=True),  # all four
    "open": dict(reuse=True, fast=True, pre=0, open=True),            # new + the opened tokens by one kernel
    "kern5": dict(reuse=True, fast=True, pre=0, kernel="fp16", member=True, gather=True, mix=True, open=True),
    "new27": dict(reuse=True, fast=True, pre=0, chunk=1 << 27),       # new with chunks of half the size: the yardstick
    # kern5 + the tree's kept grouping + the chunks on two threads (2026-12-24)
    "fast": dict(reuse=True, fast=True, pre=0, kernel="fp16", member=True, gather=True, mix=True, open=True,
                 tree_reuse=True, threads=2),
    "tree": dict(reuse=True, fast=True, pre=0, tree_reuse=True),      # new + the tree's kept grouping only
    # the yardstick since chunks take the card's room (2026-12-24: "new27" is "new" wherever memory allows
    # `chunk_max`): new with the largest chunk a quarter of the card's; fast with the old largest chunk (2^30)
    "newq": dict(reuse=True, fast=True, pre=0, cmax=-2),
    "fast30": dict(reuse=True, fast=True, pre=0, kernel="fp16", member=True, gather=True, mix=True, open=True,
                   tree_reuse=True, threads=2, cmax=30),
}
# "cmax": the largest chunk, log2 elements (negative: the card's divided by 2^-cmax); absent: the default
# a setting without "tree_reuse" groups every tree container in every window (as before 2026-12-24)


def against(logits: torch.Tensor, top: torch.Tensor, other: tuple) -> dict:
    """This run's logits [1, n, V] and greedy tokens [1, n] against another run's (kept on the host, compared a
    slice at a time): the share of the same tokens, the logit differences, and how close the two best logits were
    at the positions whose token differs (a choice between near-equal logits, or a real change)."""
    o_logits, o_top = other
    mx, sm, over, n = 0.0, 0.0, 0, 0
    for i in range(0, logits.shape[1], 1024):
        d = (logits[:, i:i + 1024] - o_logits[:, i:i + 1024].to(logits.device)).abs()
        mx, sm, n = max(mx, float(d.max())), sm + float(d.sum()), n + d.numel()
        over += int((d.amax(-1) > 0.01).sum())
    flip = top != o_top.to(top.device)
    differ = int(flip.sum())
    out = {"same_token": round(1 - differ / top.numel(), 6), "differ": differ, "max_logit_diff": round(mx, 5),
           "mean_logit_diff": round(sm / n, 7), "positions_over_0p01": over}
    if differ:
        two = logits.topk(2, -1).values
        gap = (two[..., 0] - two[..., 1])[flip].float()
        out.update(flipped_gap_median=round(float(gap.median()), 4), flipped_gap_max=round(float(gap.max()), 4))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--mix", required=True, type=Path)
    ap.add_argument("--sources", default="books,arxiv,doab,usgpo,hansard")
    ap.add_argument("--length", type=int, default=524288)
    ap.add_argument("--keep", type=int, default=8192)
    ap.add_argument("--window", type=int, default=65536)
    ap.add_argument("--overlap", type=int, default=8192)
    ap.add_argument("--settings", default="first,new")
    ap.add_argument("--attn", default="flex")
    ap.add_argument("--think", type=int, default=0)
    ap.add_argument("--carry", type=int, default=-1)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"],
                    help="the model's precision (fp32: the comparison without bf16's rounding)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    model, _ = load(a.checkpoint, False, a.attn, a.think, torch.bfloat16 if a.dtype == "bf16" else torch.float32)
    if a.carry >= 0:
        ct.set_tree_carry(model, a.carry)
    eot = int(model.config.eos_token_id if model.config.eos_token_id is not None else 0)
    ids = torch.from_numpy(held_out_text(a.mix, a.sources.split(","), a.length, eot)).cuda()[None]
    W = model.lm_head.weight
    trees = [m.tree for m in model.modules() if isinstance(getattr(m, "tree", None), dict)]
    scan0 = [t.get("scan") for t in trees]
    ref = prev = None
    room0, scan_elems0, chunk0, cmax0 = ct.CHUNK_ROOM, ct.SCAN_ELEMS, ct.CHUNK_ELEMS, ct.CHUNK_MAX
    with torch.no_grad():
        # the attention kernels of a full window and of the last one, before any timing
        # (two full windows: a window of another size is another kernel to compile)
        model.hidden_states_streamed(ids[:, :2 * a.window - a.overlap], window=a.window, overlap=a.overlap,
                                     keep_last=8)
        for name in a.settings.split(","):
            s = SETTINGS[name]
            ct.set_stream_reuse(model, s["reuse"])
            ct.SCAN_FAST, ct.SCAN_PRE = s["fast"], s["pre"]
            ct.CHUNK_ROOM, ct.SCAN_ELEMS = s.get("room", room0), s.get("scan_elems", scan_elems0)
            ct.CHUNK_ELEMS = s.get("chunk", chunk0)
            cm = s.get("cmax")
            ct.CHUNK_MAX = cmax0
            if cm is not None:
                ct.CHUNK_MAX = 1 << cm if cm >= 0 else ct.chunk_max(ids.device) >> -cm
            ct.SCAN_KERNEL = s.get("kernel", "")
            ct.MEMBER_KERNEL = bool(s.get("member", False))
            ct.GATHER_KERNEL = bool(s.get("gather", False))
            ct.MIX_KERNEL = bool(s.get("mix", False))
            ct.OPEN_KERNEL = bool(s.get("open", False))
            ct.TREE_REUSE = bool(s.get("tree_reuse", False))
            ct.READ_THREADS = int(s.get("threads", 1))
            for t, s0 in zip(trees, scan0):
                t["scan"] = s0 if s.get("scan", True) else False
            ct.SCAN_STATS.update(queries=0, again=0)
            kstats = None
            if s.get("kernel"):
                from nn import scan_triton
                kstats = scan_triton.STATS
                kstats.update(queries=0, wider=0, again=0)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            h = model.hidden_states_streamed(ids, window=a.window, overlap=a.overlap, keep_last=a.keep)
            torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            logits = torch.cat([F.linear(h[:, i:i + 1024].float(), W.float()) for i in range(0, h.shape[1], 1024)], 1)
            cap = model.config.logit_softcap
            if cap:
                logits = cap * torch.tanh(logits / cap)
            top = logits.argmax(-1)
            res = {"setting": name, "length": a.length, "kept": int(h.shape[1]), "seconds": round(sec, 1),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "dtype": a.dtype,
                   "chunk_max": ct.chunk_max(ids.device),
                   "scan_stats": dict(ct.SCAN_STATS), "checkpoint": a.checkpoint,
                   "kernel_stats": dict(kstats) if kstats is not None else None,
                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            gap = logits.topk(2, -1).values
            gap = (gap[..., 0] - gap[..., 1]).float().flatten()
            res.update(top2_gap_median=round(float(gap.median()), 4),
                       top2_gap_under_0p1=round(float((gap < 0.1).float().mean()), 5),
                       top2_gap_under_0p25=round(float((gap < 0.25).float().mean()), 5))
            if ref is not None:
                res.update(vs=a.settings.split(",")[0], **against(logits, top, ref))
                res.update(max_state_diff=round(float((h.float().cpu() - ref_h).abs().max()), 5))
                if prev is not None and prev[2] != a.settings.split(",")[0]:
                    res.update(prev=prev[2], **{"prev_" + k: v for k, v in against(logits, top, prev[:2]).items()})
            here = (logits.cpu(), top.cpu(), name)
            if ref is None:
                ref, ref_h = here[:2], h.float().cpu()
            prev = here
            print(json.dumps(res), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(res) + "\n")
            del logits, h
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
