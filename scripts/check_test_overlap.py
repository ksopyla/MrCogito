#!/usr/bin/env python
"""Test-set overlap in the token shards a model trained on: every N-token window of every shard of a mix phase is
looked up among the N-token windows of the test items (E42a, 2026-12-25: is the pilot's GSM8K jump from 7 % to 27 %
explained by test items in its training rows?).

This is a second check, independent of the build's: the build (scripts/build_m21_mix.py) drops a raw document that
shares a 13-WORD sequence with a test item, and only in sources marked "decontaminate" (web text is not checked).
Here the TOKENS the trainer reads are scanned, every source of the phase (checked or not), so a test item that got
through a source, a renderer or a template shows up. The teacher of the distillation arm writes no text: it gives
next-token probabilities on these same rows, so the rows are everything it saw.

Per test item and per document of the shards (a document starts at <|endoftext|>): how many of the item's distinct
N-grams that document holds. Reported per test set and source:
  items_any   items with at least one N-gram anywhere (a shared phrase is enough, so this over-counts);
  items_half  items with at least half of their N-grams in ONE document (the item, near verbatim, is in the data);
  items_full  items with all of them in one document;
  with_answer of items_half, those whose final answer also stands in that document's matched span (GSM8K's number
              after ####, MATH's \\boxed{} answer; MBPP's prompt has no answer to check).

Shards are read from a local folder or from S3 (each shard copied to --tmp, scanned and deleted; nothing is kept).

  uv run python scripts/check_test_overlap.py --recipe data/mix_recipes/m21_mix_v7.json --phase mid \\
    --shards s3://BUCKET/data/m21mix_v7 --out overlap_mid.json --workers 48
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import multiprocessing
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HEADER_INTS, MAGIC = 256, 20240520
BASE = np.uint64(0x100000001B3)  # odd multiplier of the rolling hash (mod 2**64)

# test sets: Hub dataset, files, the question field, the solution field, how to read the final answer
TESTS = {
    "gsm8k": {"repo": "openai/gsm8k", "files": "main/test-*.parquet", "question": "question", "solution": "answer",
              "answer": "gsm8k"},
    "math500": {"repo": "HuggingFaceH4/MATH-500", "files": "test.jsonl", "question": "problem", "solution": "solution",
                "answer": "boxed"},
    "math_test": {"repo": "EleutherAI/hendrycks_math", "files": "*/test-*.parquet", "question": "problem",
                  "solution": "solution", "answer": "boxed"},
    "mbpp": {"repo": "google-research-datasets/mbpp", "files": "full/test-*.parquet", "question": "text",
             "solution": "code", "answer": None},
}


def log(msg: str) -> None:
    print(f"[overlap {time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# hashing and scanning (pure numpy: the unit tests use these)
# ---------------------------------------------------------------------------------------------------------------
def window_hashes(tokens: np.ndarray, n: int) -> np.ndarray:
    """Rolling hash of every n-token window: [len - n + 1] uint64 (empty when shorter than n)."""
    t = np.asarray(tokens)
    m = len(t) - n + 1
    if m <= 0:
        return np.zeros(0, dtype=np.uint64)
    h = t[:m].astype(np.uint64)
    for k in range(1, n):
        h = h * BASE + t[k:k + m].astype(np.uint64)
    return h


def lookup(h: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Positions of h whose value is in the sorted array keys."""
    if not len(h) or not len(keys):
        return np.zeros(0, dtype=np.int64)
    idx = np.minimum(np.searchsorted(keys, h), len(keys) - 1)
    return np.flatnonzero(keys[idx] == h)


def scan_tokens(tokens: np.ndarray, keys: np.ndarray, n: int, eot: int, chunk: int = 1 << 24
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(hash, position, document start) of every window of `tokens` whose hash is in `keys`, in chunks of `chunk`
    windows (a window crossing a chunk border is scanned once). A document starts at an eot token; text before the
    first eot belongs to document -1."""
    tokens = np.asarray(tokens)
    out_h, out_p, out_d = [], [], []
    last_eot = -1
    total = len(tokens) - n + 1
    for a in range(0, max(0, total), chunk):
        b = min(total, a + chunk)
        seg = np.asarray(tokens[a:b + n - 1])
        h = window_hashes(seg, n)
        hit = lookup(h, keys)
        starts = np.flatnonzero(seg[: b - a] == eot) + a  # eots at window starts of this chunk
        if len(hit):
            pos = hit + a
            # document start: the last eot at or before the window start
            if len(starts):
                k = np.searchsorted(starts, pos, side="right") - 1
                doc = np.where(k >= 0, starts[np.maximum(k, 0)], last_eot)
            else:
                doc = np.full(len(pos), last_eot, dtype=np.int64)
            out_h.append(h[hit]); out_p.append(pos); out_d.append(doc)
        if len(starts):
            last_eot = int(starts[-1])
    if not out_h:
        z = np.zeros(0, dtype=np.int64)
        return np.zeros(0, dtype=np.uint64), z, z
    return np.concatenate(out_h), np.concatenate(out_p), np.concatenate(out_d)


# ---------------------------------------------------------------------------------------------------------------
# test items
# ---------------------------------------------------------------------------------------------------------------
def final_answer(kind: str | None, solution: str) -> str | None:
    if kind == "gsm8k":
        m = re.search(r"####\s*(.+)$", solution.strip())
        return m.group(1).strip().replace(",", "") if m else None
    if kind == "boxed":
        i = solution.rfind("\\boxed")
        if i < 0:
            return None
        j = solution.find("{", i)
        depth, k = 0, j
        while k < len(solution):
            depth += {"{": 1, "}": -1}.get(solution[k], 0)
            if depth == 0:
                return solution[j + 1:k].strip()
            k += 1
    return None


def answer_in(answer: str, text: str) -> bool:
    if not answer:
        return False
    if re.fullmatch(r"-?[\d.]+", answer):
        variants = {answer, f"{int(answer):,}"} if re.fullmatch(r"-?\d+", answer) else {answer}
        return any(re.search(rf"(?<![\d.]){re.escape(v)}(?![\d])", text) for v in variants)
    return answer in text


def read_test(name: str) -> list[dict]:
    from huggingface_hub import HfApi, hf_hub_download

    spec = TESTS[name]
    files = sorted(f for f in HfApi().list_repo_files(spec["repo"], repo_type="dataset")
                   if fnmatch.fnmatchcase(f, spec["files"]))
    if not files:
        raise FileNotFoundError(f"{name}: no file of {spec['repo']} matches {spec['files']}")
    rows = []
    for f in files:
        p = hf_hub_download(spec["repo"], f, repo_type="dataset")
        if f.endswith(".parquet"):
            import pyarrow.parquet as pq
            rows += pq.read_table(p).to_pylist()
        else:
            rows += [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
    items = []
    for r in rows:
        sol = r.get(spec["solution"]) or ""
        ans = r.get("answer") if name == "math500" and r.get("answer") else final_answer(spec["answer"], sol)
        items.append({"question": r[spec["question"]], "solution": sol, "answer": ans})
    log(f"{name}: {len(items):,} items from {spec['repo']} ({len(files)} files)")
    return items


def item_keys(tok, texts: list[str], n: int) -> np.ndarray:
    """Distinct n-gram hashes of a text, tokenized as it starts a line and after a space (its first token differs)."""
    hs = []
    for t in texts:
        for v in (t, " " + t, t.strip()):
            ids = np.asarray(tok.encode(v, add_special_tokens=False).ids, dtype=np.uint16)
            hs.append(window_hashes(ids, n))
    return np.unique(np.concatenate(hs)) if hs else np.zeros(0, dtype=np.uint64)


# ---------------------------------------------------------------------------------------------------------------
# the scan of one shard (a worker process; the key table arrives by fork)
# ---------------------------------------------------------------------------------------------------------------
_G: dict = {}


def open_shard(path: str) -> np.ndarray:
    header = np.fromfile(path, dtype=np.int32, count=HEADER_INTS)
    if int(header[0]) != MAGIC:
        raise ValueError(f"{path}: not a token shard (magic {header[0]})")
    return np.memmap(path, dtype=np.uint16, mode="r", offset=HEADER_INTS * 4, shape=(int(header[2]),))


def scan_shard(source: str, url: str) -> dict:
    g = _G
    local = url
    if url.startswith("s3://"):
        local = os.path.join(g["tmp"], f"{os.getpid()}_{os.path.basename(url)}")
        subprocess.run(["aws", "s3", "cp", "--only-show-errors", url, local], check=True)
    try:
        toks = open_shard(local)
        h, pos, doc = scan_tokens(toks, g["keys"], g["n"], g["eot"])
        # per (document, item): the distinct matched n-grams and the span they cover
        per: dict[tuple[int, int], dict] = {}
        for hv, p, d in zip(h.tolist(), pos.tolist(), doc.tolist()):
            for it in g["owners"][hv]:
                e = per.setdefault((d, it), {"h": set(), "lo": p, "hi": p})
                e["h"].add(hv); e["lo"] = min(e["lo"], p); e["hi"] = max(e["hi"], p)
        found = []
        for (d, it), e in per.items():
            frac = len(e["h"]) / g["size"][it]
            rec = {"item": it, "matched": len(e["h"]), "frac": round(frac, 4), "doc": d, "pos": e["lo"]}
            if frac >= 0.5:  # near verbatim: keep the matched span's text (and a little after it) to check the answer
                a, b = max(0, e["lo"] - 50), min(len(toks), e["hi"] + g["n"] + 600)
                rec["text"] = g["tok"].decode(np.asarray(toks[a:b]).tolist())
            found.append(rec)
        return {"source": source, "url": url, "tokens": int(len(toks)), "windows_hit": int(len(h)), "found": found}
    finally:
        if local != url and os.path.exists(local):
            os.remove(local)


def list_shards(recipe: dict, phase: str, shards: str) -> list[tuple[str, str]]:
    names = [t["name"] for t in recipe["phases"][phase]["train"]]
    if shards.startswith("s3://"):
        out = subprocess.run(["aws", "s3", "ls", shards.rstrip("/") + "/"], check=True, capture_output=True, text=True)
        files = [line.split()[-1] for line in out.stdout.splitlines() if line.strip().endswith(".bin")]
        base = shards.rstrip("/") + "/"
    else:
        files = sorted(os.listdir(shards)); base = shards.rstrip("/") + "/"
    got = []
    for nm in names:
        mine = sorted(f for f in files if re.fullmatch(rf"{re.escape(nm)}_train_\d+\.bin", f))
        if not mine:
            raise FileNotFoundError(f"source {nm}: no train shard under {shards}")
        got += [(nm, base + f) for f in mine]
    return got


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--phase", default="mid")
    ap.add_argument("--shards", required=True, help="local folder or s3:// prefix holding <source>_train_*.bin")
    ap.add_argument("--tests", default="gsm8k,math500,math_test,mbpp")
    ap.add_argument("--n", type=int, default=13)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--tmp", default="/dev/shm")
    ap.add_argument("--only", default="", help="comma list of sources to scan (default: every source of the phase)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from tokenizers import Tokenizer

    recipe = json.loads(Path(a.recipe).read_text(encoding="utf-8"))
    tok = Tokenizer.from_pretrained(recipe["tokenizer"])
    eot = int(recipe["eot"])

    # one key table for every test set and field: hash -> owners (item ids); item id -> (test, index, field)
    items, owners, size = [], defaultdict(list), []
    tests = [t for t in a.tests.split(",") if t]
    for name in tests:
        for i, it in enumerate(read_test(name)):
            for field in ("question", "solution"):
                ks = item_keys(tok, [it[field]], a.n) if it[field] else np.zeros(0, dtype=np.uint64)
                if not len(ks):
                    continue
                iid = len(items)
                items.append({"test": name, "index": i, "field": field, "answer": it["answer"],
                              "question": it["question"][:200]})
                size.append(len(ks))
                for hv in ks.tolist():
                    owners[hv].append(iid)
    keys = np.fromiter(owners.keys(), dtype=np.uint64, count=len(owners))
    keys.sort()
    log(f"{len(items):,} test texts ({', '.join(tests)}; questions and solutions), {len(keys):,} distinct "
        f"{a.n}-token windows")
    _G.update(keys=keys, owners=dict(owners), size=size, n=a.n, eot=eot, tok=tok, tmp=a.tmp)

    shards = list_shards(recipe, a.phase, a.shards)
    if a.only:
        keep = set(a.only.split(","))
        shards = [s for s in shards if s[0] in keep]
    log(f"phase {a.phase}: {len(shards):,} shards of {len({s for s, _ in shards})} sources, {a.workers} workers")

    results, t0, tok_total = [], time.time(), 0
    # fork: the workers inherit the key table (_G) instead of pickling it per task
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as ex:
        futs = [ex.submit(scan_shard, s, u) for s, u in shards]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results.append(r); tok_total += r["tokens"]
            if k % 50 == 0 or k == len(futs):
                log(f"{k}/{len(futs)} shards, {tok_total / 1e9:.1f}B tokens, {time.time() - t0:.0f} s")

    # per test, field and source: items with any n-gram, with half / all of them in one document, and the answer
    report: dict = {}
    best: dict[tuple[str, int], dict] = {}
    for r in results:
        for rec in r["found"]:
            it = items[rec["item"]]
            key = (r["source"], rec["item"])
            if key not in best or rec["frac"] > best[key]["frac"]:
                best[key] = {**rec, "url": r["url"]}
    examples = []
    for (source, iid), rec in best.items():
        it = items[iid]
        row = report.setdefault(it["test"], {}).setdefault(it["field"], {}).setdefault(
            source, {"items_any": 0, "items_half": 0, "items_full": 0, "with_answer": 0})
        row["items_any"] += 1
        if rec["frac"] >= 0.5:
            row["items_half"] += 1
            row["items_full"] += rec["frac"] >= 0.999
            ans = it["answer"]
            hit = bool(ans) and answer_in(str(ans), rec.get("text", ""))
            row["with_answer"] += hit
            if len(examples) < 200:
                examples.append({"test": it["test"], "field": it["field"], "index": it["index"], "source": source,
                                 "frac": rec["frac"], "answer": ans, "answer_in_span": hit,
                                 "question": it["question"], "span": rec.get("text", "")[:1500],
                                 "shard": rec["url"], "pos": rec["pos"]})
    # distinct items over all sources (one item found in two sources counts once)
    totals = {}
    for name in tests:
        for field in ("question", "solution"):
            ids = [i for i, it in enumerate(items) if it["test"] == name and it["field"] == field]
            anyh = {i for (s, i), r in best.items() if items[i]["test"] == name and items[i]["field"] == field}
            half = {i for (s, i), r in best.items() if i in anyh and r["frac"] >= 0.5}
            ans = {i for (s, i), r in best.items() if i in half and r["frac"] >= 0.5 and items[i]["answer"]
                   and answer_in(str(items[i]["answer"]), r.get("text", ""))}
            totals.setdefault(name, {})[field] = {"items": len(ids), "items_any": len(anyh), "items_half": len(half),
                                                  "with_answer": len(ans)}
    out = {"recipe": a.recipe, "phase": a.phase, "shards": a.shards, "n": a.n, "tests": tests,
           "scanned": {"shards": len(results), "tokens": tok_total,
                       "per_source_tokens": {s: sum(r["tokens"] for r in results if r["source"] == s)
                                             for s in sorted({r["source"] for r in results})}},
           "totals": totals, "per_source": report, "examples": examples,
           # every (item, source) with half or more of the item's n-grams in one document: score models on these
           # items apart from the rest (their per-question replies carry the item index as doc_id)
           "hits": sorted(({"test": items[i]["test"], "field": items[i]["field"], "index": items[i]["index"],
                            "source": s, "frac": r["frac"]} for (s, i), r in best.items() if r["frac"] >= 0.5),
                          key=lambda h: (h["test"], h["field"], h["index"], h["source"])),
           "utc": time.strftime("%FT%TZ", time.gmtime())}
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for name in tests:
        for field, t in totals[name].items():
            log(f"{name} {field}s: {t['items']:,} items; {t['items_any']:,} share a {a.n}-gram somewhere; "
                f"{t['items_half']:,} are half or more in one document")
    log(f"{tok_total / 1e9:.1f}B tokens in {time.time() - t0:.0f} s -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
