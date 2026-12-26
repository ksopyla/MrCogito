"""The 🤗 `generate` path over one long document (2026-12-22): what a first call costs, what every later question
costs when each call starts fresh (the published code: the document is read again), and what it costs when the
cache of the first call is handed back (`past_key_values`: the long-session path, the document is read once).

    uv run python evaluation/bench_hub_generate.py CHECKPOINT --mix MIX --length 1049008 --out hub.jsonl
    ... --hub         the export's own code (AutoModelForCausalLM, trust_remote_code): no cache hand-over
    ... --fresh 1     how many of the questions are also asked by a fresh call (the comparison and the parity check)
    ... --fast_read [on|off|config]   the tree read's fast settings: on (`--fast_read` alone), off (the default
                      here), or config: the loaded folder's own `fast_read` (a tree export's default is on since
                      2026-12-26); the row records the value used and whether the read's kernels ran

Per question: seconds of the call, whether its tokens equal the fresh call's (where both ran).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.bench_long_session import held_out_text, load, peak_rss_gb  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--mix", required=True, type=Path)
    ap.add_argument("--sources", default="books,arxiv,doab,usgpo,hansard")
    ap.add_argument("--length", type=int, default=1049008)
    ap.add_argument("--questions", type=int, default=3)
    ap.add_argument("--questions_len", type=int, default=512)
    ap.add_argument("--answer", type=int, default=64)
    ap.add_argument("--fresh", type=int, default=1)
    ap.add_argument("--hub", action="store_true")
    ap.add_argument("--attn", default="flex")
    ap.add_argument("--feed_window_from", type=int, default=0)
    ap.add_argument("--fast_read", nargs="?", const="on", default="off", choices=("on", "off", "config"),
                    help="the tree read's fast settings (config.fast_read): on, off, or the folder's own value")
    ap.add_argument("--chunk_max_div", type=int, default=0,
                    help="the read's largest chunk the card's divided by this (the yardstick: the same read with "
                         "other chunks, which moves only the order of float operations)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.perf_counter()
    model, _ = load(a.checkpoint, a.hub, a.attn, 0)
    if a.fast_read != "config":
        model.config.fast_read = a.fast_read == "on"
    kern = sys.modules[type(model).__module__] if a.hub else __import__("nn.scan_triton", fromlist=["_"])
    stats = getattr(kern, "STATS", None)  # the read's kernel counters (queries through the Triton re-rank)
    if a.chunk_max_div:
        ct = sys.modules[type(model).__module__] if a.hub else __import__("nn.concept_tree", fromlist=["_"])
        ct.CHUNK_MAX = ct.chunk_max(torch.device("cuda")) // a.chunk_max_div
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    eot = int(model.config.eos_token_id if model.config.eos_token_id is not None else 0)
    text = held_out_text(a.mix, a.sources.split(","), a.length, eot)
    qtext = held_out_text(a.mix, a.sources.split(","), a.questions * a.questions_len + 16, eot, skip=a.length + 77)
    ids = torch.from_numpy(text).cuda()[None]
    qs = [torch.from_numpy(qtext[i * a.questions_len:(i + 1) * a.questions_len]).cuda()[None]
          for i in range(a.questions)]
    kw = dict(max_new_tokens=a.answer, min_new_tokens=a.answer, do_sample=False)

    def timed(**k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = model.generate(**k, **kw)
        torch.cuda.synchronize()
        return out, time.perf_counter() - t

    with torch.no_grad():
        timed(input_ids=ids[:, :70000])  # kernels and graphs, before any timing
        torch.cuda.reset_peak_memory_stats()
        q0 = stats.get("queries", 0) if stats is not None else None
        out, first_s = timed(input_ids=ids, return_dict_in_generate=True)
        kernel_queries = None if stats is None else stats.get("queries", 0) - q0
        cache = getattr(out, "past_key_values", None) or getattr(out, "cache", None)  # 🤗 4.x / 5.x
        res = {"checkpoint": a.checkpoint, "tag": a.tag, "hub_code": a.hub,
               "fast_read": bool(getattr(model.config, "fast_read", False)), "fast_read_from": a.fast_read,
               "kernel_queries": kernel_queries,
               "chunk_max_div": a.chunk_max_div,
               "gpu": torch.cuda.get_device_name(0), "length": a.length,
               "first_tokens": out.sequences[0, a.length:].tolist(),
               "load_s": round(load_s, 1), "first_call_s": round(first_s, 1), "answer": a.answer,
               "questions_len": a.questions_len, "feed_window_from": a.feed_window_from, "fresh_s": [],
               "cached_s": [], "same_tokens": []}
        fresh = {}
        for i, q in enumerate(qs[:a.fresh]):
            fresh[i], s = timed(input_ids=torch.cat([ids, q], 1))
            res["fresh_s"].append(round(s, 1))
        if not a.hub:
            extra = {"feed_window_from": a.feed_window_from} if a.feed_window_from else {}
            for i, q in enumerate(qs):
                got, s = timed(input_ids=torch.cat([ids, q], 1), past_key_values=cache, **extra)
                res["cached_s"].append(round(s, 2))
                if i in fresh:
                    res["same_tokens"].append(bool(torch.equal(got, fresh[i])))
        res.update(peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), host_peak_gb=round(peak_rss_gb(), 1),
                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    print(json.dumps(res), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
