"""E33n evaluation 1–2 and 5: held-out long-document loss by token position, at several lengths, notebook on / off.

LSA (arXiv 2610.42147) compares long-context mechanisms by validation loss on held-out long documents; the far-context
value of a mechanism is where it differs from a window-only model, i.e. at positions beyond the local reach. Here a row
is one contiguous span of ONE held-out document (LongDocs-lite val shards, `rule="doc"`), and the per-token loss is
averaged in position buckets: 0–512 (inside every arm's raw window), 512–2k, 2k–8k, 8k–16k, 16k–32k, 32k–64k,
64k–128k, then 128k–256k, 256k–512k, 512k–1M (E33t stage C). Lengths past the training length are the
length-transfer test. For notebook models `--notes_off` adds
the same rows with the notebook switched off (message_override "none"): the notebook's value inside one model.

Usage: uv run python evaluation/long_doc_loss.py --checkpoint RUN/final --data DATA/longdocs_lite_gpt2 \
         --lengths 4096,16384,65536 --rows 16 --notes_off --out results.json
E33t stage C, 256k–1M: add `--open_impl list` (each query's choice kept as a list, memory linear in the length; the
[B, S, G] table is 17 GB at 256k and 275 GB at 1M).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

BUCKETS = (0, 512, 2048, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)


def bucket_names(S: int) -> list[str]:
    return [f"{a}-{b}" for a, b in zip(BUCKETS[:-1], BUCKETS[1:]) if a < S]


def doc_key(ds, i: int) -> str:
    """'shard:offset of the document's first token' for row i — rows cut from one document share it (a bootstrap over
    documents resamples them together)."""
    k, r = ds.index[i]
    src = ds.sources[int(k)]
    si, off = (int(x) for x in src.rows[int(r)])
    starts = np.flatnonzero(np.asarray(src.shards[si][: off + 1]) == ds.eot)
    return f"{si}:{int(starts[-1]) if len(starts) else 0}"


@torch.no_grad()
def score(model, ds, S: int, rows: int, device: str, per_row: bool = False) -> dict:
    sums = {b: 0.0 for b in bucket_names(S)}
    counts = {b: 0 for b in sums}
    detail = []
    n = min(rows, len(ds))
    t0 = time.time()
    for i in range(n):
        item = ds[i]
        ids = item["input_ids"][None].to(device)
        doc = item["doc_ids"][None].to(device)
        out, per, valid = model(input_ids=ids, labels=ids, doc_ids=doc, return_per_token_loss=True)
        per, valid = per[0].float(), valid[0]
        pos = torch.arange(1, per.shape[0] + 1, device=per.device)  # per[t] predicts token t+1
        row = {}
        for (a, b), name in zip(zip(BUCKETS[:-1], BUCKETS[1:]), sums):
            m = valid & (pos >= a) & (pos < b)
            s, c = float(per[m].sum()), int(m.sum())
            sums[name] += s
            counts[name] += c
            row[name] = [s, c]
        if per_row:
            detail.append({"doc": doc_key(ds, i), "buckets": row})
    out = {"rows": n, "seconds": round(time.time() - t0, 1),
           "loss": {b: (sums[b] / counts[b] if counts[b] else None) for b in sums},
           "tokens": counts,
           "all": sum(sums.values()) / max(1, sum(counts.values()))}
    if per_row:
        out["per_row"] = detail  # per row: document key and [loss sum, token count] per bucket
    return out


def score_source(model, ds, S: int, rows: int, device: str, notes_off: bool, per_row: bool = False,
                 open_off: bool = False, gist_off: bool = False, open_reuse: bool = False) -> dict:
    """Notebook on (the model's own setting) and, if asked, off. The context manager restores the model's own setting:
    forcing "real" afterwards (as before 2026-11-05) switched the notes ON for the window control — a model trained
    with them off — from its second source on. E33p: `open_off` (no opened tokens; LSA: sinks + window only) and
    `gist_off` (opened tokens + window, the notes masked). E33t: `open_reuse` (a loop pass may re-open the notes that
    earlier passes opened: the pass exclusion off)."""
    r = {"notes_on": score(model, ds, S, rows, device, per_row)}
    if notes_off:
        with model.message_override("none"):
            r["notes_off"] = score(model, ds, S, rows, device, per_row)
    if open_off:
        with model.open_override("off"):
            r["open_off"] = score(model, ds, S, rows, device, per_row)
    if gist_off:
        with model.open_override("gist_off"):
            r["gist_off"] = score(model, ds, S, rows, device, per_row)
    if open_reuse:
        with model.open_override("reuse"):
            r["open_reuse"] = score(model, ds, S, rows, device, per_row)
    return r


def opens(model) -> bool:
    """E33p: the model opens raw tokens (notes / pages arms, or the LSA-native read)."""
    c = model.config
    return str(getattr(c, "lm_open", "none")) != "none" or str(getattr(c, "par_global_read", "dense")) == "lsa"


def catalogue(model) -> bool:
    """E33t: the notes only choose what opens (no summaries in the read, so `gist_off` changes nothing)."""
    return str(getattr(model.config, "lm_note_read", "gist")) == "index"


def new_per_pass(model) -> bool:
    """E33t: each loop pass opens only notes the query has not opened before."""
    return bool(getattr(model.config, "lm_open_new_per_pass", False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True, help="LongDocs-lite dir with <source>_val_*.bin and manifest.json")
    ap.add_argument("--lengths", default="4096,16384,32768,65536")
    ap.add_argument("--rows", type=int, default=16, help="rows per source and length")
    ap.add_argument("--notes_off", action="store_true")
    ap.add_argument("--open_off", action="store_true", help="E33p: also score with the opened tokens off")
    ap.add_argument("--gist_off", action="store_true", help="E33p: also score with the notes masked (opened kept)")
    ap.add_argument("--open_reuse", action="store_true",
                    help="E33t: also score with the pass exclusion off (a pass may re-open earlier passes' notes)")
    ap.add_argument("--per_row", action="store_true",
                    help="also save every row's bucket sums with its document key (for a bootstrap over documents)")
    ap.add_argument("--two_level", type=int, default=0,
                    help="E33t stage C eval switch: a catalogue model keeps this many pages first, then chooses "
                         "among their notes (lm_open_levels=2; the page key is the mean of its tokens' keys)")
    ap.add_argument("--open_impl", default="table", choices=("table", "list"),
                    help="E33t stage C: 'list' reads without the [B, S, G] table (128k–1M)")
    ap.add_argument("--backend", default="flex")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--think_rounds", type=int, default=0,
                    help="E42: passes of the thinking loop at this test (0: the checkpoint's evaluation setting)")
    ap.add_argument("--concept_sum_len", type=int, default=-1,
                    help="E37 concept read: length scale of the summaries' weight past this row length (the training "
                         "length; 0 = off; default: the checkpoint's own setting)")
    ap.add_argument("--rope_theta", type=float, default=0.0,
                    help="eval-time RoPE base for every layer (0 = the checkpoint's own); E37's dense_rope control at "
                         "an NTK-style base past its 16k training length")
    ap.add_argument("--sources", default="", help="comma-separated <source> names (default: DATA/manifest.json's)")
    ap.add_argument("--eot", type=int, default=-1,
                    help="the token that starts every document (default: DATA/mix.json's eot, else GPT-2's 50256)")
    ap.add_argument("--tokenizer", default="",
                    help="also report UTF-8 bytes per token of the scored rows and bits per byte per bucket-free row "
                         "mean (to compare models trained with different tokenizers on the same documents)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from data.bin_token_dataset import BinRowDataset
    from evaluation.lm_eval_perceiver_ar import load_perceiver_ar_for_eval

    model = load_perceiver_ar_for_eval(a.checkpoint, device=a.device, attn_backend=a.backend)
    if a.two_level:
        if str(getattr(model.config, "lm_note_read", "gist")) != "index":
            raise SystemExit("--two_level is for catalogue models")
        model.config.lm_open_levels, model.config.lm_open_pages = 2, int(a.two_level)
    has_notes = getattr(model, "memory_writer", None) is not None and \
        str(getattr(model.config, "message_override", "real")) == "real"
    if a.sources:
        srcs = [x for x in a.sources.split(",") if x]
    else:
        srcs = sorted(json.loads((Path(a.data) / "manifest.json").read_text())["sources"])
    eot = a.eot
    if eot < 0:
        mixf = Path(a.data) / "mix.json"
        eot = int(json.loads(mixf.read_text())["eot"]) if mixf.exists() else 50256
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    res = {"checkpoint": a.checkpoint, "has_notebook": has_notes, "open_impl": a.open_impl, "two_level": a.two_level, "lengths": {}}
    if a.think_rounds > 0:
        if getattr(model, "think_span", None) is None:
            raise SystemExit("--think_rounds: the checkpoint has no thinking loop")
        model._think_rounds_override = int(a.think_rounds)
        res["think_rounds"] = int(a.think_rounds)
    if a.concept_sum_len >= 0:
        from nn.concept_memory import set_concept_sum_len

        if not set_concept_sum_len(model, a.concept_sum_len):
            raise SystemExit("--concept_sum_len: the checkpoint has no concept read")
        res["concept_sum_len"] = a.concept_sum_len
    if a.rope_theta > 0:  # read at every forward (rope_cos_sin(pos, head_dim, config.rope_theta, ...))
        res["rope_theta_trained"] = float(model.config.rope_theta)
        model.config.rope_theta = float(a.rope_theta)
        res["rope_theta"] = float(a.rope_theta)
    for S in (int(x) for x in a.lengths.split(",")):
        per_len = {}
        for src in srcs:
            try:
                ds = BinRowDataset([{"name": src, "files": [str(Path(a.data) / f"{src}_val_*.bin")]}], S, "doc",
                                   eot=eot, seed=7)
            except ValueError:
                per_len[src] = {"rows": 0}
                continue
            try:
                with model.open_impl(a.open_impl):
                    # notebook off / opened tokens off do not use the search: a two-level pass would repeat them
                    per_len[src] = score_source(
                        model, ds, S, a.rows, a.device, a.notes_off and has_notes and not a.two_level, a.per_row,
                        open_off=a.open_off and opens(model) and not a.two_level,
                        gist_off=a.gist_off and opens(model) and has_notes and not catalogue(model),
                        open_reuse=a.open_reuse and new_per_pass(model))
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:  # a length past what fits: record it, go on
                per_len[src] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            if tok is not None and isinstance(per_len[src].get("notes_on"), dict):
                # bytes of text per token over the scored rows; nats per token ÷ (ln 2 × bytes per token) = bits per
                # byte, comparable between tokenizers on the same documents ("all": every scored position)
                nb = nt = 0
                for i in range(min(a.rows, len(ds))):
                    ids = ds[i]["input_ids"].tolist()
                    nb += len(tok.decode(ids).encode("utf-8"))
                    nt += len(ids)
                bpt = nb / max(nt, 1)
                per_len[src]["bytes_per_token"] = round(bpt, 4)
                for k, v in per_len[src].items():
                    if isinstance(v, dict) and isinstance(v.get("all"), float):
                        v["bits_per_byte"] = round(v["all"] / (math.log(2) * bpt), 5)
            print(S, src, json.dumps({k: v.get("loss") if isinstance(v, dict) else v
                                      for k, v in per_len[src].items()}), flush=True)
        res["lengths"][S] = per_len
        Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
