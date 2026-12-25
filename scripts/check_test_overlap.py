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


# ---------------------------------------------------------------------------------------------------------------
# --index: the mix builder's token index (every test set of the recipe), and --scrub_to (E42a main stage)
# ---------------------------------------------------------------------------------------------------------------
ROW_LENS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)
HIST = (4096, 16384, 65536, 131072)


def doc_matches(tdc, h: np.ndarray, doc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(document start, test text, its distinct windows in that document, the fraction of its windows that is) for
    every document and text sharing at least one window; h holds keys of tdc (scan_tokens' output)."""
    if not len(h):
        z = np.zeros(0, dtype=np.int64)
        return z, z, z, np.zeros(0)
    K = np.int64(len(tdc.keys))
    ki = np.searchsorted(tdc.keys, h).astype(np.int64)
    pair = np.unique((doc.astype(np.int64) + 1) * K + ki)  # distinct (document, window)
    d, k = pair // K - 1, pair % K
    its, at = tdc.owners_of(k)
    NI = np.int64(len(tdc.size))
    comb, counts = np.unique((d[at] + 1) * NI + its, return_counts=True)
    D, I = comb // NI - 1, comb % NI
    return D, I, counts, counts / np.maximum(tdc.size[I], 1)


def shard_stats(toks: np.ndarray, eot: int, row_lens=ROW_LENS) -> dict:
    """What a source's done.json records of a shard: tokens, documents, rows per row length (stream and doc rules),
    the length histogram (documents and tokens at >= these lengths, not counting the leading eot)."""
    starts = np.flatnonzero(toks == eot)
    lens = np.diff(np.append(starts, len(toks))) if len(starts) else np.zeros(0, dtype=np.int64)
    return {"tokens": int(len(toks)), "documents": int(len(starts)),
            "stream": {str(s): int(len(toks) // s) for s in row_lens},
            "doc": {str(s): int((lens // s).sum()) for s in row_lens},
            "hist": {str(t): [int((lens - 1 >= t).sum()), int((lens - 1)[lens - 1 >= t].sum())] for t in HIST}}


def put(local: str, dest: str) -> None:
    if dest.startswith("s3://"):
        subprocess.run(["aws", "s3", "cp", "--only-show-errors", local, dest], check=True)
    else:
        import shutil
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(local, dest)


def get(url: str, local: str) -> str:
    if url.startswith("s3://"):
        subprocess.run(["aws", "s3", "cp", "--only-show-errors", url, local], check=True)
        return local
    return url


def scan_shard_index(source: str, url: str) -> dict:
    """One shard against the token index: the best fraction per matched test text; with a scrub destination the
    shard without its flagged documents (or as it is) is written there, with its new counts."""
    g = _G
    tdc, eot = g["tdc"], g["eot"]
    local = get(url, os.path.join(g["tmp"], f"{os.getpid()}_{os.path.basename(url)}"))
    out_tmp = None
    try:
        toks = open_shard(local)
        h, _, doc = scan_tokens(toks, tdc.keys, tdc.n, eot)
        D, I, C, F = doc_matches(tdc, h, doc)
        flag = tdc.flag_mask(I, C)
        bad = np.unique(D[flag])
        per_test: dict[str, int] = {}
        if len(bad):  # the test sets that flag each dropped document (a document counts once per set)
            T = np.int64(len(tdc.names))
            pairs = np.unique((D[flag] + 1) * T + tdc.test[I[flag]].astype(np.int64))
            for t, k in zip(*np.unique(pairs % T, return_counts=True)):
                per_test[tdc.names[int(t)]] = int(k)
        best: dict[int, float] = {}
        for i, f in zip(I.tolist(), F.tolist()):
            if f > best.get(i, 0.0):
                best[i] = f
        rec = {"source": source, "url": url, "tokens_before": int(len(toks)), "windows_hit": int(len(h)),
               "dropped_documents": int(len(bad)), "dropped_per_test": per_test,
               "best": {i: round(f, 4) for i, f in best.items() if f >= g["list_frac"]},
               "items_any": sorted(best), "items_flagged": sorted(set(I[flag].tolist()))}
        dest = g.get("dest")
        if dest:
            name = os.path.basename(url)
            if len(bad):
                starts = np.flatnonzero(np.asarray(toks) == eot)
                keep = np.ones(len(toks), dtype=bool)
                for d in bad.tolist():
                    s = max(int(d), 0)
                    j = np.searchsorted(starts, s, side="right")
                    keep[s: int(starts[j]) if j < len(starts) else len(toks)] = False
                new = np.asarray(toks)[keep]
                header = np.zeros(HEADER_INTS, dtype=np.int32)
                header[0], header[1], header[2] = MAGIC, 1, len(new)
                out_tmp = os.path.join(g["tmp"], f"{os.getpid()}_scrub_{name}")
                with open(out_tmp, "wb") as f:
                    f.write(header.tobytes())
                    f.write(np.ascontiguousarray(new, dtype=np.uint16).tobytes())
                put(out_tmp, dest.rstrip("/") + "/" + name)
            else:
                new = np.asarray(toks)
                put(local, dest.rstrip("/") + "/" + name)
            rec.update(shard_stats(new, eot, g["row_lens"]), file=name, dropped_tokens=int(len(toks) - len(new)))
        return rec
    finally:
        for p in (out_tmp, local if local != url else None):
            if p and os.path.exists(p):
                os.remove(p)


def list_shard_sizes(shards: str, names: list[str]) -> dict[str, list[tuple[str, int]]]:
    """{source: [(url, tokens), ...]} of every <source>_train_*.bin under a local folder or s3:// prefix, sorted."""
    base = shards.rstrip("/") + "/"
    if shards.startswith("s3://"):
        out = subprocess.run(["aws", "s3", "ls", base], check=True, capture_output=True, text=True)
        files = {ln.split()[-1]: int(ln.split()[-2]) for ln in out.stdout.splitlines()
                 if ln.strip().endswith(".bin") and len(ln.split()) >= 4}
    else:
        files = {f: os.path.getsize(os.path.join(shards, f)) for f in os.listdir(shards) if f.endswith(".bin")}
    got = {}
    for nm in names:
        mine = sorted(f for f in files if re.fullmatch(rf"{re.escape(nm)}_train_\d+\.bin", f))
        if not mine:
            raise FileNotFoundError(f"source {nm}: no train shard under {shards}")
        got[nm] = [(base + f, (files[f] - HEADER_INTS * 4) // 2) for f in mine]
    return got


def val_urls(shards: str, name: str) -> list[str]:
    base = shards.rstrip("/") + "/"
    if shards.startswith("s3://"):
        out = subprocess.run(["aws", "s3", "ls", base + f"{name}_val_"], capture_output=True, text=True)
        return [base + ln.split()[-1] for ln in out.stdout.splitlines() if ln.strip().endswith(".bin")]
    return [base + f for f in sorted(os.listdir(shards)) if re.fullmatch(rf"{re.escape(name)}_val_\d+\.bin", f)]


def patched_done(done: dict, recs: list[dict], a, skipped: int, tdc, row_lens=ROW_LENS) -> dict:
    """The source's done.json for the scrubbed shards: train counts, rows and histogram recomputed from them."""
    recs = sorted(recs, key=lambda r: r["file"])
    tr = done.get("train", {})
    tokens = sum(r["tokens"] for r in recs)
    docs = sum(r["documents"] for r in recs)
    before = int(tr.get("tokens") or 0)
    text_bytes = int(round(int(tr.get("text_bytes") or 0) * (tokens / before))) if before else None
    tr = {**tr, "tokens": tokens, "documents": docs, "text_bytes": text_bytes,
          "shards": [{"file": r["file"], "tokens": r["tokens"], "documents": r["documents"]} for r in recs],
          "length_hist": {t: {"documents": sum(r["hist"][t][0] for r in recs),
                              "tokens": sum(r["hist"][t][1] for r in recs)} for t in map(str, HIST)},
          "rows": {"stream": {str(s): sum(r["stream"][str(s)] for r in recs) for s in row_lens},
                   "doc": {str(s): sum(r["doc"][str(s)] for r in recs) for s in row_lens}}}
    per_test: dict[str, int] = {}
    for r in recs:
        for t, k in r["dropped_per_test"].items():
            per_test[t] = per_test.get(t, 0) + k
    return {**done, "tokens": tokens, "documents": docs, "shards": [r["file"] for r in recs], "train": tr,
            "scrub": {"from": a.shards, "to": a.scrub_to, "rule": f"{tdc.frac} of one test text's {tdc.n}-token windows, at least min(its windows, {tdc.min_windows}), texts of {tdc.min_size}+ windows",
                      "tests": tdc.names, "shards_kept": len(recs), "shards_left_out": skipped,
                      "tokens_before": sum(r["tokens_before"] for r in recs),
                      "dropped_documents": sum(r["dropped_documents"] for r in recs),
                      "dropped_tokens": sum(r["dropped_tokens"] for r in recs), "dropped_per_test": per_test,
                      "utc": time.strftime("%FT%TZ", time.gmtime())}}


def main_index(a) -> int:
    """--index: scan (and with --scrub_to, scrub) a phase's shards against the builder's token index."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_m21_mix as m21

    recipe = json.loads(Path(a.recipe).read_text(encoding="utf-8"))
    cfg = recipe["decontamination"]
    n = int(cfg.get("token_ngram", 13))
    npz, js = m21.token_decontam_paths(Path(a.index), n)
    meta = json.loads(js.read_text(encoding="utf-8"))
    if meta.get("config") != cfg:
        raise ValueError(f"{js} was built from another test list than {a.recipe}'s: rebuild it (--decontam-only)")
    tdc = m21.open_token_decontam(npz, meta)
    if a.frac is not None:
        tdc.frac = float(a.frac)
    eot = int(recipe["eot"])
    phase = recipe["phases"][a.phase]
    entries = {e["name"]: e for e in phase["train"]}
    names = [nm for nm in entries if not a.only or nm in set(a.only.split(","))]
    sizes = list_shard_sizes(a.shards, names)
    wsum = float(sum(float(e.get("weight", 1.0)) for e in phase["train"])) or 1.0
    jobs, skipped = [], {}
    for nm in names:
        files = sizes[nm]
        if a.trim_margin:  # only as many shards (from the first) as the phase needs, times the margin
            need = float(entries[nm].get("weight", 1.0)) / wsum * float(phase["tokens"]) * a.trim_margin
            keep, got = [], 0
            for u, t in files:
                if got >= need:
                    break
                keep.append((u, t))
                got += t
            skipped[nm] = len(files) - len(keep)
            files = keep
        jobs += [(nm, u) for u, _ in files]
    log(f"phase {a.phase}: {len(jobs):,} shards of {len(names)} sources ({sum(skipped.values())} left out by the "
        f"trim), {len(tdc.size):,} test texts of {len(tdc.names)} sets, {len(tdc.keys):,} windows, rule: "
        f"{tdc.frac} of a text's windows in one document; {'scrub to ' + a.scrub_to if a.scrub_to else 'scan only'}")
    row_lens = tuple(sorted(set(ROW_LENS) | {int(p["seq_len"]) for p in recipe["phases"].values()}))
    _G.update(tdc=tdc, eot=eot, tmp=a.tmp, dest=a.scrub_to, list_frac=a.list_frac, row_lens=row_lens)
    results, t0, tok_total = [], time.time(), 0
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as ex:
        futs = [ex.submit(scan_shard_index, s, u) for s, u in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results.append(r)
            tok_total += r["tokens_before"]
            if k % 50 == 0 or k == len(futs):
                log(f"{k}/{len(futs)} shards, {tok_total / 1e9:.1f}B tokens, {time.time() - t0:.0f} s")
    by_src = defaultdict(list)
    for r in results:
        by_src[r["source"]].append(r)
    if a.scrub_to:
        for nm in names:
            src_done = f"{a.shards.rstrip('/')}/{nm}.done.json"
            loc = get(src_done, os.path.join(a.tmp, f"{nm}.done.json"))
            done = json.loads(Path(loc).read_text(encoding="utf-8"))
            new = patched_done(done, by_src[nm], a, skipped.get(nm, 0), tdc, row_lens)
            for v in val_urls(a.shards, nm):  # held-out shards as they are (never trained on)
                lv = get(v, os.path.join(a.tmp, os.path.basename(v)))
                put(lv, a.scrub_to.rstrip("/") + "/" + os.path.basename(v))
                if lv != v:
                    os.remove(lv)
            out_done = os.path.join(a.tmp, f"{nm}.done.json.new")
            Path(out_done).write_text(json.dumps(new, indent=1), encoding="utf-8")
            put(out_done, a.scrub_to.rstrip("/") + f"/{nm}.done.json")  # last: the source is complete
            s = new["scrub"]
            log(f"{nm}: {s['tokens_before'] / 1e9:.2f}B tokens in {s['shards_kept']} shards "
                f"({s['shards_left_out']} left out), {s['dropped_documents']:,} documents dropped "
                f"({s['dropped_tokens']:,} tokens): {s['dropped_per_test'] or 'none'}")
    # per test set: texts with any window in some document, texts with >= the rule's fraction in one document
    totals = {}
    best_all: dict[tuple[str, int], float] = {}
    any_all: dict[str, set] = defaultdict(set)
    flagged_all: set[int] = set()
    for r in results:
        for i, f in r["best"].items():
            best_all[(r["source"], int(i))] = max(best_all.get((r["source"], int(i)), 0.0), f)
        any_all[r["source"]].update(r["items_any"])
        flagged_all.update(r["items_flagged"])
    for ti, nm in enumerate(tdc.names):
        mine = tdc.test == ti
        anyset = {i for s in any_all.values() for i in s if tdc.test[i] == ti}
        half = {i for i in flagged_all if tdc.test[i] == ti}  # texts some document breaks the rule for
        totals[nm] = {"texts": int(mine.sum()), "texts_checkable": int((tdc.size[mine] > 0).sum()),
                      "texts_any": len(anyset), "texts_flagged": len(half),
                      "items_flagged": len({int(tdc.row[i]) for i in half})}
    hits = sorted(({"test": tdc.names[int(tdc.test[i])], "row": int(tdc.row[i]), "field": int(tdc.field[i]),
                    "source": s, "frac": f} for (s, i), f in best_all.items()),
                  key=lambda h: (h["test"], h["row"], h["field"], h["source"]))
    out = {"recipe": a.recipe, "phase": a.phase, "shards": a.shards, "scrub_to": a.scrub_to, "n": tdc.n,
           "frac": tdc.frac, "list_frac": a.list_frac, "tests": tdc.names,
           "scanned": {"shards": len(results), "tokens": tok_total,
                       "per_source_tokens": {s: sum(r["tokens_before"] for r in v) for s, v in sorted(by_src.items())},
                       "per_source_dropped": {s: sum(r["dropped_documents"] for r in v) for s, v in sorted(by_src.items())}},
           "totals": totals, "hits": hits, "utc": time.strftime("%FT%TZ", time.gmtime())}
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for nm, t in totals.items():
        log(f"{nm}: {t['texts']:,} texts ({t['texts_checkable']:,} of {tdc.n}+ tokens); {t['texts_any']:,} share a "
            f"window somewhere; {t['texts_flagged']:,} texts ({t['items_flagged']:,} items) break the rule in one "
            f"document")
    log(f"{tok_total / 1e9:.1f}B tokens in {time.time() - t0:.0f} s -> {a.out}")
    return 0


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
    ap.add_argument("--index", help="folder holding the mix builder's decontam_tok<n>.npz/.json for the recipe's test "
                                    "list (every test set; --tests and --n are then not used)")
    ap.add_argument("--frac", type=float, default=None, help="with --index: the rule's fraction (default the index's)")
    ap.add_argument("--list_frac", type=float, default=0.5,
                    help="with --index: list every (test text, source) at or above this fraction in one document")
    ap.add_argument("--scrub_to", help="with --index: write each shard without its flagged documents to this folder "
                                       "or s3:// prefix, with the held-out shards and a patched done.json per source")
    ap.add_argument("--trim_margin", type=float, default=0.0,
                    help="with --scrub_to: only the first shards of a source, as many as the phase needs x this")
    a = ap.parse_args()
    if a.index:
        return main_index(a)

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
