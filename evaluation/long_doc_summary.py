"""Tables of the long-document question test (evaluation/long_doc_questions.py, 2026-12-28).

From the rows of `run` (our model), of evaluation/long_doc_opponents.py, of `parity` and of `multirow`:
  exact kinds x length   floor, ceiling, score (exact value right, %), the share of the short-range score kept
                         ((score - floor) / (ceiling - floor)) with a 95 % interval that resamples texts, and the two
                         opponents' scores (last window; BM25 passages)
  depth x length         the exact kinds pooled, by where the evidence sits
  gist                   next-passage choice (own far past, swapped far past, the last-window opponent) and the loss
                         of the 4,096 tokens after the read part (own, swapped: the gain from the far past)
  cost                   read time and peak memory per length, time per question window
  parity                 kept state against a fresh read (and the chunk-size yardstick)
  multirow               every question in one row against one question per window
  uv run python evaluation/long_doc_summary.py --rows 'ROWS/ours_*.jsonl' --opp 'ROWS/opp_*.jsonl' \\
      --parity 'ROWS/parity_*.jsonl' --multirow 'ROWS/multirow_*.jsonl' --out summary.md
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

KINDS = ("a_literal", "b_paraphrase", "c_several", "d_latest", "e_chain2", "e_chain3", "f_count")
NAMES = {"a_literal": "a. one fact, its own words", "b_paraphrase": "b. one fact, other words",
         "c_several": "c. three facts under one key", "d_latest": "d. a value changed 3 times",
         "e_chain2": "e. chain of 2 keys", "e_chain3": "e. chain of 3 keys", "f_count": "f. count (2-9 items)"}
GUESS = {"f_count": 12.5}  # the others: a 7-digit value, ~0 %


def read(pattern: str) -> list[dict]:
    out = []
    for f in sorted(glob.glob(pattern)) if pattern else []:
        out += [json.loads(x) for x in Path(f).read_text().splitlines() if x.strip()]
    return out


def L_name(L: int) -> str:
    return f"{L / 2 ** 20:.0f}M" if L >= 2 ** 20 - 2 ** 16 else f"{L // 1024}k"


def per_text(rows: list[dict], key: str = "value_right") -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["text"]].append(float(r[key]))
    return {t: float(np.mean(v)) for t, v in by.items()}


def boot(fn, texts: list[str], B: int = 2000, seed: int = 0) -> tuple:
    """A 95 % interval of fn(texts) over texts resampled with replacement (the text is the unit)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        v = fn(list(rng.choice(texts, len(texts))))
        if v is not None and np.isfinite(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def share_kept(fl: dict, ce: dict, sc: dict):
    texts = sorted(set(fl) & set(ce) & set(sc))
    if not texts:
        return None, (np.nan, np.nan), 0

    def f(ts):
        F, C, S = (np.mean([d[t] for t in ts]) for d in (fl, ce, sc))
        return (S - F) / (C - F) if C - F >= 0.05 else None
    return f(texts), boot(f, texts), len(texts)


def pct(x) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.0f}"


def cell_share(v, ci) -> str:
    if v is None:
        return "—"
    return f"{100 * v:.0f} [{pct(ci[0])}, {pct(ci[1])}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--opp", default="")
    ap.add_argument("--parity", default="")
    ap.add_argument("--multirow", default="")
    ap.add_argument("--natural_only", action="store_true", help="leave the joined-documents texts out of the tables")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = read(a.rows)
    if a.natural_only:
        rows = [r for r in rows if not r["text"].startswith("joined")]
    opp = read(a.opp)
    q = [r for r in rows if r.get("kind") in KINDS]
    lengths = sorted({r["length"] for r in q})
    lines = []
    w = lines.append

    # ---- exact kinds x length
    w("## Exact-fact questions: share right (exact value), %\n")
    w("Floor: the evidence removed. Ceiling: the evidence in the last 2k tokens. Score: the evidence far back. "
      "Kept: (score - floor) / (ceiling - floor), 95 % interval over texts. Opponents (SmolLM2-135M, 8k window): "
      "last = its last window only; search = the BM25 passages for the question.\n")
    w("| kind | length | texts | floor | ceiling | score | kept [95 %] | last window | search | search found all evidence |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for kind in KINDS:
        for L in lengths:
            sel = [r for r in q if r["kind"] == kind and r["length"] == L]
            if not sel:
                continue
            fl, ce, sc = (per_text([r for r in sel if r["ref"] == ref]) for ref in ("floor", "ceiling", "score"))
            v, ci, n = share_kept(fl, ce, sc)
            texts = sorted(sc)
            o = [r for r in opp if r["kind"] == kind and r["length"] == L and r["text"] in texts and r["ref"] == "score"]
            ol, ob = ([r for r in o if r["mode"] == m] for m in ("last", "bm25"))
            found = [int(r["evidence_retrieved"] == r["evidence_total"]) for r in ob if "evidence_retrieved" in r]
            mean = (lambda d: np.mean(list(d.values())) if d else None)
            w(f"| {NAMES[kind]} | {L_name(L)} | {len(texts)} | {pct(mean(fl))} | {pct(mean(ce))} | {pct(mean(sc))} | "
              f"{cell_share(v, ci)} | {pct(np.mean([r['value_right'] for r in ol]) if ol else None)} | "
              f"{pct(np.mean([r['value_right'] for r in ob]) if ob else None)} | "
              f"{pct(np.mean(found)) if found else '—'} |")
    w("")
    w("Guessing: a 7-digit value ~0 %; the count (f) 12.5 %.\n")

    # ---- depth x length, exact kinds pooled
    w("## By depth (exact kinds pooled): score, % (kept, %)\n")
    depths = sorted({r["depth"] for r in q})
    w("| length | " + " | ".join(f"depth {d:.0%}" for d in depths) + " |")
    w("|---|" + "---|" * len(depths))
    for L in lengths:
        cells = []
        for d in depths:
            sel = [r for r in q if r["length"] == L and r["depth"] == d]
            fl, ce, sc = (per_text([r for r in sel if r["ref"] == ref]) for ref in ("floor", "ceiling", "score"))
            v, ci, _ = share_kept(fl, ce, sc)
            back = np.median([r["farthest_back"] for r in sel if r["ref"] == "score"]) if sel else 0
            cells.append(f"{pct(np.mean(list(sc.values())) if sc else None)} ({cell_share(v, ci)}; "
                         f"~{back / 1e6:.2f}M back)")
        w(f"| {L_name(L)} | " + " | ".join(cells) + " |")
    w("")

    # ---- gist: a swapped row carries the questions' text (its read is another text's), so own and swapped pair on it
    g = [r for r in rows if r.get("kind") in ("g_next", "g_loss")]
    if g:
        w("## Gist questions (natural texts)\n")
        w("| length | texts | next passage, own far past % | swapped far past % | last-window opponent % | "
          "loss own (nats/token) | loss swapped | gain from far past [95 %] | opponent loss |")
        w("|---|---|---|---|---|---|---|---|---|")
        m = (lambda d: float(np.mean(list(d.values()))) if d else None)
        f4 = (lambda x: "—" if x is None else f"{x:.4f}")
        for L in sorted({r["length"] for r in g}):
            gn = [r for r in g if r["kind"] == "g_next" and r["length"] == L]
            own = per_text([r for r in gn if r["ref"] == "own"], "right")
            sw = per_text([r for r in gn if r["ref"] == "swapped"], "right")
            gl = [r for r in g if r["kind"] == "g_loss" and r["length"] == L]
            lo = per_text([r for r in gl if r["ref"] == "own"], "nll")
            ls = per_text([r for r in gl if r["ref"] == "swapped"], "nll")
            texts = sorted(set(lo) & set(ls))
            gain = float(np.mean([ls[t] - lo[t] for t in texts])) if texts else None
            ci = boot(lambda ts: float(np.mean([ls[t] - lo[t] for t in ts])), texts) if texts else (np.nan, np.nan)
            on = [r["right"] for r in opp if r["kind"] == "g_next" and r["length"] == L]
            ol = [r["nll"] for r in opp if r["kind"] == "g_loss" and r["length"] == L]
            w(f"| {L_name(L)} | {len(own)} | {pct(m(own))} | {pct(m(sw))} | {pct(np.mean(on) if on else None)} | "
              f"{f4(m(lo))} | {f4(m({t: ls[t] for t in texts}))} | "
              + (f"{gain:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]" if gain is not None else "—")
              + f" | {f4(float(np.mean(ol)) if ol else None)} |")
        w("\nGuessing: next passage 25 %. Gain: the swapped loss minus the own loss (positive: the far past helps).\n")

    # ---- cost
    reads = [r for r in rows if r.get("kind") == "read" and not r.get("loaded")]
    if reads or q:
        w("## Cost per length (one RTX 3090)\n")
        w("| length | reads timed | read s (median) | read peak GB | question window s (median, exact kinds) | "
          "windows per text | peak GB while asking |")
        w("|---|---|---|---|---|---|---|")
        for L in lengths:
            rd = [r for r in reads if r["length"] == L]
            ql = [r for r in q if r["length"] == L]
            per = defaultdict(int)
            for r in [x for x in rows if x["length"] == L and x.get("kind") not in ("read",)]:
                per[r["text"]] += 4 if r.get("kind") == "g_next" else 1
            w(f"| {L_name(L)} | {len(rd)} | {np.median([r['read_s'] for r in rd]):.0f} | "
              f"{max(r['peak_gb'] for r in rd):.1f} | " if rd else f"| {L_name(L)} | 0 | — | — | ")
            lines[-1] += (f"{np.median([r['q_s'] for r in ql]):.2f} | {int(np.median(list(per.values())))} | "
                          f"{max(r.get('peak_gb', 0) for r in ql):.1f} |" if ql else "— | — | — |")
        w("")

    # ---- parity
    par = read(a.parity)
    if par:
        w("## Kept state against a fresh read (512k)\n")
        w("| dtype | read | questions | answer tokens same, kept vs fresh | window positions same | "
          "largest state difference | yardstick: window positions same, fresh vs quarter chunks |")
        w("|---|---|---|---|---|---|---|")
        for dt in sorted({r["dtype"] for r in par}):
            p = [r for r in par if r["dtype"] == dt]
            at = sum(sum(int(x == y) for x, y in zip(r["answer_kept"]["pred"], r["answer_fresh"]["pred"])) for r in p)
            an = sum(len(r["answer_kept"]["pred"]) for r in p)
            ws = sum(r["window_kept_vs_fresh"]["same"] for r in p)
            wn = sum(r["window_kept_vs_fresh"]["positions"] for r in p)
            ys = [r["window_yardstick"] for r in p if "window_yardstick" in r]
            y = (f"{100 * sum(x['same'] for x in ys) / sum(x['positions'] for x in ys):.2f} %" if ys else "—")
            md = max(r.get("max_state_diff", float("nan")) for r in p)
            w(f"| {dt} | {'fast' if p[0].get('fast_read', True) else 'reference'} | {len(p)} | {at}/{an} | "
              f"{100 * ws / wn:.2f} % | {md:.3g} | {y} |")
        w("")

    # ---- multirow
    mr = read(a.multirow)
    if mr:
        w("## Every question in one row (the 10M design) against one question per window\n")
        w("| text | length | ref | questions | exact value right, one row % | one per window % | "
          "same verdict % |")
        w("|---|---|---|---|---|---|---|")
        one = {(r["text"], r["length"], r["qid"], r["ref"]): r for r in q}
        for key in sorted({(r["text"], r["length"], r["ref"]) for r in mr}):
            sel = [r for r in mr if (r["text"], r["length"], r["ref"]) == key]
            pair = [(r, one.get((r["text"], r["length"], r["qid"], r["ref"]))) for r in sel]
            pair = [(x, y) for x, y in pair if y is not None]
            if not pair:
                continue
            w(f"| {key[0]} | {L_name(key[1])} | {key[2]} | {len(pair)} | "
              f"{100 * np.mean([x['value_right'] for x, _ in pair]):.1f} | "
              f"{100 * np.mean([y['value_right'] for _, y in pair]):.1f} | "
              f"{100 * np.mean([int(x['value_right'] == y['value_right']) for x, y in pair]):.1f} |")
        w("")
    text = "\n".join(lines)
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
