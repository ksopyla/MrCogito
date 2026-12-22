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
of effect).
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
}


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
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    model, _ = load(a.checkpoint, False, a.attn, a.think)
    if a.carry >= 0:
        ct.set_tree_carry(model, a.carry)
    eot = int(model.config.eos_token_id if model.config.eos_token_id is not None else 0)
    ids = torch.from_numpy(held_out_text(a.mix, a.sources.split(","), a.length, eot)).cuda()[None]
    W = model.lm_head.weight
    trees = [m.tree for m in model.modules() if isinstance(getattr(m, "tree", None), dict)]
    scan0 = [t.get("scan") for t in trees]
    ref = None
    room0, scan_elems0 = ct.CHUNK_ROOM, ct.SCAN_ELEMS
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
            for t, s0 in zip(trees, scan0):
                t["scan"] = s0 if s.get("scan", True) else False
            ct.SCAN_STATS.update(queries=0, again=0)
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
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   "scan_stats": dict(ct.SCAN_STATS), "checkpoint": a.checkpoint,
                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            if ref is None:
                ref = (logits, top, h.float())
            else:
                d = (logits - ref[0]).abs()
                res.update(vs=a.settings.split(",")[0], same_token=round(float((top == ref[1]).float().mean()), 6),
                           differ=int((top != ref[1]).sum()), max_logit_diff=round(float(d.max()), 5),
                           mean_logit_diff=round(float(d.mean()), 7),
                           max_state_diff=round(float((h.float() - ref[2]).abs().max()), 5),
                           positions_over_0p01=int((d.amax(-1) > 0.01).sum()))
                del d
            print(json.dumps(res), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(res) + "\n")
            del logits, h
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
