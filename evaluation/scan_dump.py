"""Save what the scan of every closed concept sees at the end of a long streamed read (2026-12-24): the material for
studying other ways to the same choice (bounds that skip concepts, lower-precision products with a certificate,
queries that share work) without reading the document again.

The scan (nn/concept_tree.py `tree_read_sparse` `scan_top`) scores, for each query and each concept closed before
it, max over heads of [q_h · key/√d + |q_h|² var / 2d] + log n (+ a routing bias), and keeps the best `m_top` (512).
This tool reads one document with the default code and, through the `SCAN_DUMP` hook, keeps every scan call whose
queries reach the last `--last` positions of the row (the queries that see the most concepts), for every pass of the
reading loop: the queries ‖ their |q|² terms (qa), positions, the key matrix, the bias row, the closing positions
and the scan's own choice (values, ids). One file per call: dump_<pass>_<call>.pt, plus meta.json.

    uv run python evaluation/scan_dump.py CHECKPOINT --mix MIX --length 1048576 --last 2048 --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nn.concept_tree as ct  # noqa: E402
from evaluation.bench_long_session import held_out_text, load  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--mix", required=True, type=Path)
    ap.add_argument("--sources", default="books,arxiv,doab,usgpo,hansard")
    ap.add_argument("--length", type=int, default=1048576)
    ap.add_argument("--last", type=int, default=2048, help="keep the calls whose queries reach the row's last N")
    ap.add_argument("--window", type=int, default=65536)
    ap.add_argument("--overlap", type=int, default=8192)
    ap.add_argument("--carry", type=int, default=-1)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    model, _ = load(a.checkpoint, False, "flex", 0, torch.bfloat16)
    if a.carry >= 0:
        ct.set_tree_carry(model, a.carry)
    eot = int(model.config.eos_token_id if model.config.eos_token_id is not None else 0)
    ids = torch.from_numpy(held_out_text(a.mix, a.sources.split(","), a.length, eot)).cuda()[None]
    a.out.mkdir(parents=True, exist_ok=True)
    S = ids.shape[1]
    state = {"calls": 0, "kept": 0, "seen_end": {}}

    def hook(*, qa, qp, keys, bias, close, m_top, values, ids, cap):
        state["calls"] += 1
        if int(qp.max()) < S - a.last:
            return
        # the reading loop's passes are separate calls on the same positions: a position seen again = a new pass
        key = int(qp.min())
        p = state["seen_end"].get(key, -1) + 1
        state["seen_end"][key] = p
        n_hi = int(min(keys.shape[-1], max(int(torch.searchsorted(close, qp, right=True).max()), m_top)))
        torch.save({"qa": qa.float().cpu(), "qp": qp.cpu(), "keys": keys[:, :, :n_hi].float().cpu(),
                    "bias": bias[:, :n_hi].float().cpu(), "close": close[:n_hi].cpu(), "m_top": int(m_top),
                    "values": values.float().cpu(), "ids": ids.cpu(), "cap": cap.cpu()},
                   a.out / f"dump_p{p}_q{key}.pt")
        state["kept"] += 1

    ct.SCAN_DUMP = hook
    t0 = time.time()
    with torch.no_grad():
        model.hidden_states_streamed(ids, window=a.window, overlap=a.overlap, keep_last=8)
    ct.SCAN_DUMP = None
    meta = {"checkpoint": a.checkpoint, "length": S, "last": a.last, "calls": state["calls"], "kept": state["kept"],
            "seconds": round(time.time() - t0, 1), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "heads": int(model.config.num_attention_heads), "window": a.window, "overlap": a.overlap}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
