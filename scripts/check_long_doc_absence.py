"""Are the long-document texts (scripts/build_long_doc_texts.py) absent from the training data? (2026-12-28)

Every training mix of the published models reads every file of the Common Pile datasets these texts could come from
(common-pile/uk_hansard_filtered, usgpo_filtered, project_gutenberg_filtered; data/mix_recipes/*.json), so a text is
absent from training if it is absent from that dataset. (The mixes' web sources - Nemotron-CC v2, DCLM-Edu,
FineWeb-Edu, Dolma 3 - are crawls closed before 2026: the texts' publication dates, from mid-2026, settle those.)
Two checks, in one pass over the dataset's files:
  by id       each record's id and date against the text's own documents: Hansard day files (debates2026-07-01b),
              govinfo packages (CREC-2026-07-02), Gutenberg ebook numbers; and the newest date in the dataset
  by overlap  a seeded sample of word 13-grams of the text (lowercase letters and digits; each starting with a word of
              7+ letters, so not boilerplate's "the"), looked up in every record (a 64-bit rolling hash, every hit
              confirmed word by word); a control text known to be in the dataset, fetched through the same builder,
              shows what a present text scores
  uv run python scripts/check_long_doc_absence.py --texts T --controls C --pile PILE \\
      --pairs commons_2026h2:uk_hansard_filtered,control_commons_2024:uk_hansard_filtered,... --out absence.json
  ... --manifest evaluation/long_doc_texts.json [--reuse]   the public manifest (no local paths) from the texts'
      meta files and the check (--reuse: from an existing --out, without scanning again)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

GRAM = 13
WORD = re.compile(r"[a-z0-9]+")
MUL = np.uint64(1099511628211)


def norm_words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def word_hashes(ws: list[str], cache: dict) -> np.ndarray:
    if len(cache) > 4_000_000:  # numbers make the vocabulary of a large dataset unbounded
        cache.clear()
    get = cache.get

    def h(w: str) -> int:
        v = get(w)
        if v is None:
            v = cache[w] = zlib.crc32(w.encode()) * 2654435761 + len(w)
        return v
    return np.fromiter(map(h, ws), dtype=np.uint64, count=len(ws))


def gram_hashes(h: np.ndarray) -> np.ndarray:
    n = len(h) - GRAM + 1
    if n <= 0:
        return np.empty(0, dtype=np.uint64)
    g = np.zeros(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(GRAM):
            g = g * MUL + h[j:j + n]
    return g


def text_ids(meta: dict) -> set:
    """The text's own documents, as the dataset names them."""
    out = set()
    for r in meta.get("raw_files", []):
        f = r.get("file", "")
        if "theyworkforyou" in f:
            out.add(Path(f).stem)                                    # debates2026-07-01b
        elif "govinfo" in f:
            m = re.search(r"/pkg/(CREC-\d{4}-\d{2}-\d{2})/", f)
            if m:
                out.add(m.group(1))
        elif r.get("ebook") is not None:
            out.add(str(r["ebook"]))
    return out


def sample_grams(words: list[str], n: int, seed: int) -> list[tuple]:
    rng = random.Random(seed)
    starts = [i for i in range(len(words) - GRAM + 1) if len(words[i]) >= 7]
    picked = sorted(rng.sample(starts, min(n, len(starts))))
    return [tuple(words[i:i + GRAM]) for i in picked]


def scan_file(args) -> dict:
    path, grams, ids = args
    cache: dict = {}
    want = {}
    for tid, gs in grams.items():
        for g in gs:
            want.setdefault(int(gram_hashes(word_hashes(list(g), cache))[0]), []).append((tid, g))
    keys = np.fromiter(want.keys(), dtype=np.uint64)
    hits, id_hits = [], []
    docs, newest, years, kinds = 0, "", Counter(), Counter()
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            docs += 1
            did = str(d.get("id", ""))
            date = str(d.get("date") or d.get("metadata", {}).get("year") or "")
            newest = max(newest, date)
            years[date[:4]] += 1
            kinds[d.get("collection") or d.get("source") or ""] += 1
            stem = did if not did.startswith("CREC-") else did[:15]
            if did in ids or stem in ids:
                id_hits.append(did)
            ws = norm_words(d.get("text", ""))
            if len(ws) < GRAM:
                continue
            gh = gram_hashes(word_hashes(ws, cache))
            at = np.flatnonzero(np.isin(gh, keys))
            for i in at.tolist():
                for tid, g in want[int(gh[i])]:
                    if tuple(ws[i:i + GRAM]) == g:
                        hits.append((tid, " ".join(g), did))
    return {"file": Path(path).name, "docs": docs, "newest": newest, "years": dict(years), "kinds": dict(kinds),
            "hits": hits, "id_hits": id_hits}


def own_found(meta: dict, hits: list[str]) -> set:
    """The text's own documents among the dataset ids that matched (a govinfo granule id starts with its package)."""
    own, got = text_ids(meta), set()
    for h in hits:
        for x in (h, h[:15] if h.startswith("CREC-") else h):
            if x in own:
                got.add(x)
    return got


def write_manifest(a, out: dict) -> None:
    """One entry per text: what it is, where it came from, its licence and size, and the absence check."""
    texts = []
    for tid, info in out["texts"].items():
        if info["control"]:
            continue
        meta = json.loads((Path(a.texts) / f"{tid}.meta.json").read_text())
        raw = meta.get("raw_files", [])
        ds = info["dataset"]
        d = out["datasets"][ds]
        ctl = {k: {"found_rate": v.get("found_rate"), "sampled": v["sampled"],
                   "published": [v.get("published_from"), v.get("published_to")]}
               for k, v in out["texts"].items() if v["control"] and v["dataset"] == ds}
        texts.append({**{k: meta.get(k) for k in ("id", "title", "kind", "source", "publisher", "published_from",
                                                   "published_to", "licence", "characters", "words", "tokens",
                                                   "tokenizer", "text_sha256", "built_utc")},
                      "source_documents": len(raw), "first_source": raw[0]["file"] if raw else None,
                      "last_source": raw[-1]["file"] if raw else None,
                      "raw_files_sha256": hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest(),
                      "absence": {"dataset": f"common-pile/{ds}", "dataset_documents": d["docs"],
                                  "dataset_newest_date": d["newest"], "own_documents": info["own_ids"],
                                  "own_documents_found_by_id": len(own_found(meta, d["id_hits"])),
                                  "sampled_13grams": info["sampled"], "found": info.get("grams_found"),
                                  "found_rate": info.get("found_rate"), "examples": info.get("examples", [])[:5],
                                  "controls": ctl}})
    Path(a.manifest).write_text(json.dumps({
        "about": "Natural long texts for the long-document question test (evaluation/long_doc_questions.py), "
                 "SmolLM2 tokenizer; each published after every training source's snapshot, and checked against "
                 "the Common Pile dataset of its kind, which every training mix reads in full "
                 "(scripts/check_long_doc_absence.py: by id and date, and by a sample of word 13-grams).",
        "check": {"gram": out["gram"], "sampled_per_text": out["n"], "seed": out["seed"]},
        "texts": texts}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--controls", default="")
    ap.add_argument("--pile", required=True, help="folder of <dataset>/*.json.gz")
    ap.add_argument("--pairs", required=True, help="text_id:dataset,...")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--reuse", action="store_true", help="write the manifest from an existing --out")
    a = ap.parse_args()
    if a.reuse:
        write_manifest(a, json.loads(Path(a.out).read_text()))
        return
    by_ds: dict = {}
    info = {}
    for pair in a.pairs.split(","):
        tid, ds = pair.split(":")
        folder = Path(a.texts) if (Path(a.texts) / f"{tid}.txt").exists() else Path(a.controls)
        meta = json.loads((folder / f"{tid}.meta.json").read_text())
        ws = norm_words((folder / f"{tid}.txt").read_text())
        gs = sample_grams(ws, a.n, a.seed)
        by_ds.setdefault(ds, {"grams": {}, "ids": set()})
        by_ds[ds]["grams"][tid] = gs
        ids = text_ids(meta)
        by_ds[ds]["ids"] |= ids
        info[tid] = {"dataset": ds, "control": tid.startswith("control_"), "words": len(ws), "sampled": len(gs),
                     "own_ids": len(ids), "published_from": meta.get("published_from"),
                     "published_to": meta.get("published_to"), "text_sha256": meta.get("text_sha256")}
        print(f"{tid}: {len(ws):,} words, {len(gs)} 13-grams sampled, {len(ids)} own ids -> {ds}", file=sys.stderr)
    out = {"gram": GRAM, "n": a.n, "seed": a.seed, "texts": info, "datasets": {}}
    t0 = time.time()
    for ds, w in by_ds.items():
        files = sorted((Path(a.pile) / ds).glob("*.json.gz"))
        if not files:
            raise SystemExit(f"no files for {ds}")
        with ProcessPoolExecutor(a.workers) as ex:
            parts = list(ex.map(scan_file, [(str(f), w["grams"], w["ids"]) for f in files]))
        hits = [h for p in parts for h in p["hits"]]
        ids_hit = sorted({x for p in parts for x in p["id_hits"]})
        years, kinds = Counter(), Counter()
        for p in parts:
            years.update(p["years"])
            kinds.update(p["kinds"])
        out["datasets"][ds] = {"files": len(files), "docs": sum(p["docs"] for p in parts),
                               "newest": max(p["newest"] for p in parts), "years": dict(sorted(years.items())),
                               "kinds": dict(kinds.most_common(30)), "id_hits": ids_hit[:200],
                               "id_hit_count": len(ids_hit)}
        for tid in w["grams"]:
            mine = [h for h in hits if h[0] == tid]
            found = {h[1] for h in mine}
            info[tid]["grams_found"] = len(found)
            info[tid]["found_rate"] = round(len(found) / max(1, info[tid]["sampled"]), 4)
            info[tid]["examples"] = [{"gram": g, "doc": d} for _, g, d in mine[:12]]
            print(f"{tid}: {len(found)}/{info[tid]['sampled']} sampled 13-grams found in {ds}", file=sys.stderr)
        print(f"{ds}: {out['datasets'][ds]['docs']:,} docs, newest {out['datasets'][ds]['newest']}, "
              f"{len(ids_hit)} id hits, {time.time() - t0:.0f} s", file=sys.stderr)
    Path(a.out).write_text(json.dumps(out, indent=1))
    if a.manifest:
        write_manifest(a, out)


if __name__ == "__main__":
    main()
