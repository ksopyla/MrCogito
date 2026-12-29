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


def copy_flags(set_dir: Path, K: int = 32) -> dict:
    """Verbatim repeats in a natural text (the Congressional Record prints amendment text more than once): the share
    of the loss window's K-token pieces that occur earlier in the text, and the next-passage cuts whose true
    continuation has a K-token piece that occurs before the cut. Such items test copying from far back, not gist."""
    c = np.load(set_dir / "clean.npy")
    g = json.loads((set_dir / "gist.json").read_text())
    first: dict = {}
    for i in range(len(c) - K + 1):
        first.setdefault(c[i:i + K].tobytes(), i)
    lf = g["loss_from"]
    tgt = range(lf, lf + g["loss_len"] - K + 1, 16)
    loss_rep = float(np.mean([first.get(c[j:j + K].tobytes(), 1 << 62) + K <= lf for j in tgt]))
    nxt = {}
    for i, cut in enumerate(g["next"]):
        x = cut["cut"]
        nxt[f"g_next-{i:03d}"] = any(first.get(c[j:j + K].tobytes(), 1 << 62) + K <= x
                                     for j in range(x, x + cut["cand_len"] - K + 1))
    return {"loss_rep": loss_rep, "next_copy": nxt}


def value_starts(mask: list[int]) -> list[int]:
    """The first digit token of each value in an answer (a digit token after a non-digit one)."""
    return [i for i, m in enumerate(mask) if m and (i == 0 or not mask[i - 1])]


def add_first_digit(rows: list[dict], starts_of: dict) -> None:
    """`first_right`: every value's first digit right, teacher-forced (the token where the model picks the fact;
    given it, the other digits are copied). Starts from the set's answer masks, else position 1 (" " then digits)."""
    for r in rows:
        if "right" not in r or r.get("kind") not in KINDS:
            continue
        st = starts_of.get((r["text"], r["length"], r["qid"]), [1])
        r["first_right"] = int(all(r["right"][i] for i in st if i < len(r["right"])))


def code_firsts(it: dict) -> list[int] | None:
    """The token of each code's first digit for a d item (set, then each change; the last is asked), or None when
    two codes start with the same digit (then the pick is ambiguous). The digit tokens come from the answer."""
    st = value_starts(it["a_mask"])[0]
    off = it["a_ids"][st] - int(it["values"][-1][0])
    firsts = [off + int(v[0]) for v in it["values"]]
    return firsts if len(set(firsts)) == len(firsts) else None


def add_pick(rows: list[dict], firsts_of: dict) -> None:
    """`pick` for the d kind: whose first digit the model gives (teacher-forced), the latest code, an earlier code
    of the same vault, or none of them."""
    for r in rows:
        f = firsts_of.get((r.get("text"), r.get("length"), r.get("qid")))
        if f is None or r.get("kind") != "d_latest" or "pred" not in r:
            continue
        p = r["pred"][f[1]]
        r["pick"] = "latest" if p == f[0][-1] else ("earlier" if p in f[0][:-1] else "none")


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
    ap.add_argument("--sets", default="", help="the set folders' parent: flags verbatim repeats in the gist items")
    ap.add_argument("--natural_only", action="store_true", help="leave the joined-documents texts out of the tables")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = read(a.rows)
    if a.natural_only:
        rows = [r for r in rows if not r["text"].startswith("joined")]
    opp = read(a.opp)
    starts_of, firsts_of = {}, {}
    if a.sets:
        for t, L in sorted({(r["text"], r["length"]) for r in rows if r.get("kind") in KINDS}):
            f = Path(a.sets) / f"{t}_{L}" / "items.json"
            if f.exists():
                for it in json.loads(f.read_text()):
                    starts_of[(t, L, it["qid"])] = value_starts(it["a_mask"])
                    if it["kind"] == "d_latest" and code_firsts(it):
                        firsts_of[(t, L, it["qid"])] = (code_firsts(it), value_starts(it["a_mask"])[0])
    add_first_digit(rows, starts_of)
    add_first_digit(opp, starts_of)
    add_pick(rows, firsts_of)
    add_pick(opp, firsts_of)
    q = [r for r in rows if r.get("kind") in KINDS]
    lengths = sorted({r["length"] for r in q})
    lines = []
    w = lines.append

    # ---- exact kinds x length
    w("## Exact-fact questions: share right (exact value), %\n")
    w("Floor: the evidence removed. Ceiling: the evidence in the last 2k tokens. Score: the evidence far back. "
      "Kept: (score - floor) / (ceiling - floor), 95 % interval over texts. Opponents (SmolLM2-135M, 8k window): "
      "last = its last window only; search = the BM25 passages for the question, as many as fill its window, in text "
      "order; search, top 4 = the 4 best passages only, between the near text and the question, the best last.\n")
    w("| kind | length | texts | floor | ceiling | score | kept [95 %] | last window | search | search, top 4 | "
      "search found all evidence (top 4) |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for kind in KINDS:
        for L in lengths:
            sel = [r for r in q if r["kind"] == kind and r["length"] == L]
            if not sel:
                continue
            fl, ce, sc = (per_text([r for r in sel if r["ref"] == ref]) for ref in ("floor", "ceiling", "score"))
            v, ci, n = share_kept(fl, ce, sc)
            texts = sorted(sc)
            o = [r for r in opp if r["kind"] == kind and r["length"] == L and r["text"] in texts and r["ref"] == "score"]
            ol, ob, ot = ([r for r in o if r["mode"] == m] for m in ("last", "bm25", "bm25top4"))
            found = [int(r["evidence_retrieved"] == r["evidence_total"]) for r in ob if "evidence_retrieved" in r]
            found4 = [int(r["evidence_retrieved"] == r["evidence_total"]) for r in ot if "evidence_retrieved" in r]
            mean = (lambda d: np.mean(list(d.values())) if d else None)
            w(f"| {NAMES[kind]} | {L_name(L)} | {len(texts)} | {pct(mean(fl))} | {pct(mean(ce))} | {pct(mean(sc))} | "
              f"{cell_share(v, ci)} | {pct(np.mean([r['value_right'] for r in ol]) if ol else None)} | "
              f"{pct(np.mean([r['value_right'] for r in ob]) if ob else None)} | "
              f"{pct(np.mean([r['value_right'] for r in ot]) if ot else None)} | "
              f"{pct(np.mean(found)) if found else '—'} ({pct(np.mean(found4)) if found4 else '—'}) |")
    w("")
    w("Guessing: a 7-digit value ~0 %; the count (f) 12.5 %.\n")

    w("## The first digit of each value (where the model picks the fact), %\n")
    w("Teacher-forced, the digits after the first are mostly copied once the first is given; the first digit is the "
      "choice. Guessing: 11 % for one value (1-9), 0.1 % for three (c), 12.5 % for the count (f).\n")
    w("| kind | length | floor | ceiling | score | kept [95 %] | last window | search | search, top 4 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for kind in KINDS:
        for L in lengths:
            sel = [r for r in q if r["kind"] == kind and r["length"] == L]
            if not sel:
                continue
            fl, ce, sc = (per_text([r for r in sel if r["ref"] == ref], "first_right")
                          for ref in ("floor", "ceiling", "score"))
            v, ci, n = share_kept(fl, ce, sc)
            o = [r for r in opp if r["kind"] == kind and r["length"] == L and r["text"] in sc and r["ref"] == "score"]
            mean = (lambda d: np.mean(list(d.values())) if d else None)
            om = (lambda m: pct(np.mean([r["first_right"] for r in o if r["mode"] == m and "first_right" in r]))
                  if any(r["mode"] == m and "first_right" in r for r in o) else "—")
            w(f"| {NAMES[kind]} | {L_name(L)} | {pct(mean(fl))} | {pct(mean(ce))} | {pct(mean(sc))} | "
              f"{cell_share(v, ci)} | {om('last')} | {om('bm25')} | {om('bm25top4')} |")
    w("")

    # ---- d: which of the vault's codes the model gives
    if any("pick" in r for r in q):
        w("## d. a value changed 3 times: which code the model gives (first digit), %\n")
        w("Items whose four codes (set, then three changes) start with four different digits. Latest = the asked "
          "code; earlier = one of the three older codes of the same vault; none = neither. By chance with no "
          "evidence: latest 11 %, earlier 33 %. Picking among the four codes at random: latest 25 %, earlier 75 %.\n")
        w("| length | items | floor: latest / earlier / none | ceiling | score |")
        w("|---|---|---|---|---|")
        for L in lengths:
            def cell(sel):
                if not sel:
                    return "—"
                return " / ".join(f"{100 * np.mean([r['pick'] == k for r in sel]):.0f}"
                                  for k in ("latest", "earlier", "none"))
            mine = {ref: [r for r in q if r["length"] == L and r["ref"] == ref and "pick" in r]
                    for ref in ("floor", "ceiling", "score")}
            if not mine["score"]:
                continue
            # (the opponents' rows keep no predicted tokens, so their pick is not known)
            w(f"| {L_name(L)} | {len(mine['score'])} | {cell(mine['floor'])} | {cell(mine['ceiling'])} | "
              f"{cell(mine['score'])} |")
        w("")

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

    # ---- gist: a swapped row carries the questions' text (its read is another text's), so own and swapped pair on
    # it; items whose answer is printed verbatim earlier in the text (copyable) are pooled apart
    g = [r for r in rows if r.get("kind") in ("g_next", "g_loss")]
    if g:
        flags = {}
        if a.sets:
            for t, L in sorted({(r["text"], r["length"]) for r in g}):
                d = Path(a.sets) / f"{t}_{L}"
                if (d / "gist.json").exists():
                    flags[(t, L)] = copy_flags(d)
        copy_next = (lambda r: flags.get((r["text"], r["length"]), {}).get("next_copy", {}).get(r["qid"], False))
        loss_rep = (lambda t, L: flags.get((t, L), {}).get("loss_rep", 0.0))
        w("## Gist questions (natural texts)\n")
        w("Next passage: the true continuation among four passages of the same document (guessing 25 %), its own far "
          "past against another text's (swapped). Loss: next-token loss on the 4,096 tokens after the read part, with "
          "4,096 of their own context in the window; gain = swapped minus own (positive: the far past helps). "
          + ("Copy-free: items whose answer is not printed verbatim earlier in the text (32-token pieces); the "
             "Congressional Record repeats amendment text, so its copyable items test copying, not gist.\n"
             if flags else "\n"))
        w("| length | items | texts | next passage, own far past % | swapped % | last-window opponent % | "
          "loss own (nats/token) | loss swapped | gain from far past [95 %] | opponent loss |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        m = (lambda d: float(np.mean(list(d.values()))) if d else None)
        f4 = (lambda x: "—" if x is None else f"{x:.4f}")
        for L in sorted({r["length"] for r in g}):
            for part, keep_next, keep_loss in (
                    ("copy-free" if flags else "all", lambda r: not copy_next(r), lambda t: loss_rep(t, L) < 0.1),
                    ("copyable", copy_next, lambda t: loss_rep(t, L) >= 0.1)):
                if part == "copyable" and not flags:
                    continue
                gn = [r for r in g if r["kind"] == "g_next" and r["length"] == L and keep_next(r)]
                own = per_text([r for r in gn if r["ref"] == "own"], "right")
                sw = per_text([r for r in gn if r["ref"] == "swapped"], "right")
                gl = [r for r in g if r["kind"] == "g_loss" and r["length"] == L and keep_loss(r["text"])]
                lo = per_text([r for r in gl if r["ref"] == "own"], "nll")
                ls = per_text([r for r in gl if r["ref"] == "swapped"], "nll")
                texts = sorted(set(lo) & set(ls))
                gain = float(np.mean([ls[t] - lo[t] for t in texts])) if texts else None
                ci = boot(lambda ts: float(np.mean([ls[t] - lo[t] for t in ts])), texts) if texts else (np.nan,
                                                                                                         np.nan)
                ok = {(r["text"], r["qid"]) for r in gn}
                on = [r["right"] for r in opp if r["kind"] == "g_next" and r["length"] == L
                      and (r["text"], r["qid"]) in ok]
                ol = [r["nll"] for r in opp if r["kind"] == "g_loss" and r["length"] == L and keep_loss(r["text"])]
                if not gn and not gl:
                    continue
                w(f"| {L_name(L)} | {part} ({sum(1 for r in gn if r['ref'] == 'own')} next, {len(texts)} loss) | "
                  f"{len(own)} | {pct(m(own))} | {pct(m(sw))} | {pct(np.mean(on) if on else None)} | "
                  f"{f4(m({t: lo[t] for t in texts}))} | {f4(m({t: ls[t] for t in texts}))} | "
                  + (f"{gain:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]" if gain is not None else "—")
                  + f" | {f4(float(np.mean(ol)) if ol else None)} |")
        if flags:
            w("\nVerbatim share of each loss window: " + ", ".join(
                f"{t} {L_name(L)} {100 * f['loss_rep']:.0f} %" for (t, L), f in sorted(flags.items())) + ".")
            w("Copyable next-passage cuts: " + ", ".join(
                f"{t} {L_name(L)} {sum(f['next_copy'].values())}/{len(f['next_copy'])}"
                for (t, L), f in sorted(flags.items())) + ".\n")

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
        w("Exact value right, %: one row / one per window (same verdict, %). In one row the earlier questions and "
          "their answers sit before each question, so they also serve as worked examples of the answer format.\n")
        one = {(r["text"], r["length"], r["qid"], r["ref"]): r for r in q}
        mr_all, mr = mr, [r for r in mr if r.get("read_window", 65536) == 65536]
        for key in sorted({(r["text"], r["length"]) for r in mr
                           if (r["text"], r["length"], r["qid"], r["ref"]) in one}):
            refs = [x for x in ("floor", "ceiling", "score") if any(r["ref"] == x for r in mr
                                                                     if (r["text"], r["length"]) == key)]
            w(f"{key[0]}, {L_name(key[1])}:\n")
            w("| kind | " + " | ".join(refs) + " |")
            w("|---|" + "---|" * len(refs))
            for kind in KINDS + ("all",):
                cells = []
                for ref in refs:
                    sel = [r for r in mr if (r["text"], r["length"], r["ref"]) == (*key, ref)
                           and (kind == "all" or r["kind"] == kind)]
                    pair = [(r, one.get((r["text"], r["length"], r["qid"], r["ref"]))) for r in sel]
                    pair = [(x, y) for x, y in pair if y is not None]
                    cells.append(f"{100 * np.mean([x['value_right'] for x, _ in pair]):.0f} / "
                                 f"{100 * np.mean([y['value_right'] for _, y in pair]):.0f} "
                                 f"({100 * np.mean([int(x['value_right'] == y['value_right']) for x, y in pair]):.0f})"
                                 if pair else "—")
                w(f"| {NAMES.get(kind, 'all, pooled')} | " + " | ".join(cells) + " |")
            w("")

        # ---- the one-row ladder: the same text at every length it was read in one row (the 10M step)
        w("## The one-row ladder: floor / ceiling / score by length, exact value right, %\n")
        w("Every question in one row of one fresh read, per text; columns are lengths (read window in tokens if not "
          "65,536). Read = seconds for the score row; peak = the largest card memory of the text's rows at that "
          "length.\n")
        for text in sorted({r["text"] for r in mr_all}):
            cols = sorted({(r["length"], r.get("read_window", 65536)) for r in mr_all if r["text"] == text})
            name = lambda c: L_name(c[0]) + ("" if c[1] == 65536 else f" ({c[1] // 1024}k windows)")
            w(f"{text}:\n")
            w("| kind | " + " | ".join(name(c) for c in cols) + " |")
            w("|---|" + "---|" * len(cols))
            for kind in KINDS + ("all",):
                cells = []
                for c in cols:
                    sel = [r for r in mr_all if r["text"] == text and (r["length"], r.get("read_window", 65536)) == c
                           and (kind == "all" or r["kind"] == kind)]
                    by = {ref: [r["value_right"] for r in sel if r["ref"] == ref] for ref in ("floor", "ceiling", "score")}
                    cells.append(" / ".join(f"{100 * np.mean(v):.0f}" if v else "—" for v in by.values()))
                w(f"| {NAMES.get(kind, 'all, pooled')} | " + " | ".join(cells) + " |")
            reads, peaks = [], []
            for c in cols:
                sel = [r for r in mr_all if r["text"] == text and (r["length"], r.get("read_window", 65536)) == c]
                sc = [r["row_read_s"] for r in sel if r["ref"] == "score"]
                reads.append(f"{sc[0]:.0f} s" if sc else "—")
                pk = [r["row_peak_gb"] for r in sel if "row_peak_gb" in r]
                peaks.append(f"{max(pk):.1f} GB" if pk else "—")
            w("| read (score row) | " + " | ".join(reads) + " |")
            w("| card memory, peak | " + " | ".join(peaks) + " |")
            w("")
    text = "\n".join(lines)
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
