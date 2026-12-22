#!/usr/bin/env python
"""Print the comparison tier's tables from the results store and the list of reference models.

    python evaluation/compare_table.py                       # the three tables, markdown, to stdout
    python evaluation/compare_table.py --out comparison.md
    python evaluation/compare_table.py --ingest RUN_DIR ...  # first copy the rows of finished task files into the store
    python evaluation/compare_table.py --ingest_ruler MODEL ruler_64k_*.json   # RULER files -> one row per length
    python evaluation/compare_table.py --with_published_only # add columns for models we did not run (brackets only)

1. **Comparison**: measures as rows, models as columns, ours first; each cell is our measurement ± its standard
   error, and in brackets the number the model's authors publish for the same task and number of examples (a `†`
   marks a number published by a third party). The blind-guess score is its own column. A measure run at another
   number of examples than the tier's (a card's protocol) is its own row.
2. **Reproduced against published**: every published number that has a measurement under the same task and shots,
   the difference, and the difference in standard errors (a gap is more than 2).
3. **Cost**: card-minutes per model and task.

All numbers in %. Sources: `docs/2_Experiments_Registry/results/evaluations/comparison_tier/results.csv` (ours,
`evaluation/results_store.py`) and `evaluation/reference_models.yaml` (published, with source and date).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from evaluation import compare_tier, reference_models, results_store  # noqa: E402
from evaluation.results_store import number  # noqa: E402


def ingest(store: Path, folders: list[str]) -> int:
    """Copy the rows of every finished task file (`<task>.json`, written by the tier) under `folders` into the store."""
    rows, resumable = [], []
    for folder in folders:
        for f in sorted(Path(folder).rglob("*.json")):
            try:
                payload = json.loads(f.read_text())
            except (ValueError, OSError):
                continue
            if isinstance(payload, dict) and isinstance(payload.get("rows"), list) and payload.get("harness_task"):
                (resumable if payload.get("resumable") else rows).extend(payload["rows"] + second_readings(payload))
    if rows:
        results_store.upsert(store, rows)
    if resumable:                       # a resumable run's newest rows replace its earlier, smaller subsamples
        results_store.upsert(store, resumable, supersede=True)
    return len(rows) + len(resumable)


def second_readings(payload: dict) -> list[dict]:
    """Rows for the second readings a task defines now but its file does not hold (a run made before the reading was
    added), built from the harness results the file keeps: same run, same replies, no card time."""
    rows = payload.get("rows") or []
    task = compare_tier.TIER.get(payload.get("task")) or compare_tier.EXTRA.get(payload.get("task"))
    if not rows or not task or not isinstance(payload.get("results"), dict):
        return []
    res = {"results": payload["results"], "n-samples": payload.get("n_samples") or {}}
    have, out = {r.get("metric") for r in rows}, []
    for metric, suffix in task.also:
        if metric in have:
            continue
        val, se, n = compare_tier.metric_value(res, payload["harness_task"], metric)
        if val is None:
            continue
        out.append({**rows[0], "task": f"{task.key} ({suffix})", "metric": metric, "value": round(100 * val, 3),
                    "stderr": round(100 * se, 3) if se is not None else "", "n": n or rows[0].get("n"),
                    "minutes": ""})
    return out


RULER_TASKS = 13


def ruler_rows(model: str, precision: str, files: list, *, harness: str, date: str = "") -> list[dict]:
    """One row per length from RULER result files (`evaluation/run_lsa_suite.py --suite ruler`; a length may be split
    over several files, one group of tasks each): the mean of the 13 tasks' scores, as the RULER paper reports it.
    Scores are fractions of the hidden items found, so the standard error given, sqrt(p (1 - p) / n), is an upper
    bound. A length with fewer than 13 tasks is written as a subsample. The row's date is `date`, or the day the
    newest of the length's files was written (UTC), so results of an earlier run keep their own date."""
    from datetime import datetime, timezone

    per: dict = {}
    for f in files:
        d = json.loads(Path(f).read_text())
        if d.get("suite") != "ruler":
            continue
        lengths = list((d.get("results") or {}).keys())
        for L in lengths:
            slot = per.setdefault(int(L), {"scores": {}, "seconds": 0.0, "limit": d.get("limit") or 0, "mtime": 0.0})
            slot["mtime"] = max(slot["mtime"], Path(f).stat().st_mtime)
            slot["seconds"] += float(d.get("seconds") or 0.0) / max(len(lengths), 1)
            for task, r in d["results"][L].items():
                v = r.get(f"{L},none") if isinstance(r, dict) else None
                if isinstance(v, (int, float)) and v >= 0:
                    slot["scores"][task] = float(v)
    rows = []
    for L, slot in sorted(per.items()):
        k = len(slot["scores"])
        if not k:
            continue
        mean, n = sum(slot["scores"].values()) / k, k * int(slot["limit"] or 0)
        se = (mean * (1 - mean) / n) ** 0.5 if n else None
        rows.append({
            "model": model, "task": f"ruler_{L // 1024}k", "shots": 0, "limit": "" if k == RULER_TASKS else n,
            "protocol": f"RULER at {L:,} tokens, {slot['limit']} texts per task, each task's own answer length, "
                        f"mean of the tasks; SE an upper bound",
            "metric": "mean of tasks", "value": round(100 * mean, 3),
            "stderr": round(100 * se, 3) if se is not None else "", "n": n, "guess": 0.0, "harness": harness,
            "precision": precision, "date": date or datetime.fromtimestamp(slot["mtime"], timezone.utc).strftime("%Y-%m-%d"),
            "minutes": round(slot["seconds"] / 60, 1),
            "note": "" if k == RULER_TASKS else f"{k} of {RULER_TASKS} tasks: " + ", ".join(sorted(slot["scores"])),
        })
    return rows


# A task's second reading is stored as "<task> (<reading>)" (the same replies scored another way: GSM8K by the last
# number instead of the phrase "The answer is N.", MATH by another checker). The table shows it as its own row under
# the main one; the harness's own answer-only BBH number is kept in the store only (it counts no reply as right).
HIDDEN_READINGS = {"harness, space kept"}


# Published under a protocol the harness does not ship: shown with the published number only.
OTHER_LABELS = {"mmlu_cloze": "School and university subjects, cloze form (MMLU; not in the harness)"}


def _base(key: str) -> tuple[str, str]:
    """("gsm8k", "last number") for "gsm8k (last number)"; ("gsm8k", "") for "gsm8k"."""
    base, _, reading = key.partition(" (")
    return base, reading.rstrip(")")


def _label(key: str) -> str:
    base, reading = _base(key)
    t = compare_tier.TIER.get(base) or compare_tier.EXTRA.get(base)
    label = t.label if t else compare_tier.LONG_ROWS.get(base, OTHER_LABELS.get(base, base))
    return f"{label}, read as: {reading}" if reading else label


def _default_shots(key: str):
    key = _base(key)[0]
    t = compare_tier.TIER.get(key) or compare_tier.EXTRA.get(key)
    return t.shots if t else None


def _fmt(v: float) -> str:
    return f"{v:.1f}"


def _measured(rows: list[dict], include_limited: bool) -> dict:
    """{(model, task, shots): row}: the main-metric row, a whole-set run preferred over a subsample."""
    out: dict = {}
    for r in rows:
        if number(r.get("value")) is None or not r.get("shots", "").lstrip("-").isdigit():
            continue
        limited = bool(r.get("limit"))
        if limited and not include_limited:
            continue
        k = (r["model"], r["task"], int(r["shots"]))
        if k not in out or _rank(r) > _rank(out[k]):
            out[k] = r
    return out


def _rank(r: dict) -> tuple:
    """A whole-set run before any subsample, then the subsample with the most items."""
    return (not r.get("limit"), number(r.get("n")) or 0)


def _published(models: dict) -> dict:
    """{(model, task, shots): [entries]}"""
    out: dict = {}
    for name, m in models.items():
        for p in m["published"]:
            out.setdefault((name, p["task"], int(p["shots"])), []).append(p)
    return out


def _measure_rows(measured: dict, published: dict, shown: list[str]) -> list[tuple]:
    """The table's rows as (task key, shots): the tier at its own shots first, then every other protocol that has a
    measurement, or a published number of a shown model."""
    rows = [(t.key, t.shots) for t in compare_tier.FEWSHOT_TIER]
    extra = {(k[1], k[2]) for k in measured if k[0] in shown and " (" not in k[1]}
    extra |= {(k[1], k[2]) for k in published if k[0] in shown}
    order = [t.key for t in compare_tier.FEWSHOT_TIER] + [t.key for t in compare_tier.EXTRA_TASKS] \
        + list(compare_tier.LONG_ROWS)
    rank = lambda ks: (order.index(ks[0]) if ks[0] in order else len(order), ks[0], ks[1])  # noqa: E731
    main = rows + sorted(extra - set(rows), key=rank)
    readings = sorted({(k[1], k[2]) for k in measured if k[0] in shown and _base(k[1])[1]
                       and _base(k[1])[1] not in HIDDEN_READINGS})
    out = []
    for ks in main:                     # each second reading right under its main row
        out.append(ks)
        out += [r for r in readings if _base(r[0])[0] == ks[0] and r[1] == ks[1]]
    return out


def _guess(task: str, measured: dict) -> str:
    t = compare_tier.TIER.get(_base(task)[0]) or compare_tier.EXTRA.get(_base(task)[0])
    if t and t.guess is not None:
        return f"{t.guess:g}"
    for (_, k, _), r in measured.items():
        if k == task and r.get("guess") not in (None, ""):
            return str(r["guess"])
    return "—"


def comparison_table(rows: list[dict], models: dict, *, include_limited: bool = False,
                     with_published_only: bool = False, only: list[str] | None = None) -> str:
    measured, published = _measured(rows, include_limited), _published(models)
    ran = {k[0] for k in measured}
    names = [n for n in models if n in ran or (with_published_only and models[n]["published"])]
    names += sorted(ran - set(models))            # rows of a model that is not in the list (a tag): last
    if only:
        names = [n for n in names if n in only]
    if not names:
        return "No results in the store yet.\n"

    def head(n: str) -> str:
        m = models.get(n)
        if not m:
            return n
        size = f"{m['params_m']:g}M" if m["params_m"] < 1000 else f"{m['params_m'] / 1000:.1f}B"
        return f"{'**' + n + '**' if m.get('ours') else n} · {size}"

    lines = ["| Measure | Shots | Guess | " + " | ".join(head(n) for n in names) + " |",
             "|---|---:|---:|" + "---:|" * len(names)]
    notes: dict = {}
    limited_note = False
    for task, shots in _measure_rows(measured, published, names):
        cells = []
        for n in names:
            r, pubs = measured.get((n, task, shots)), published.get((n, task, shots), [])
            cell = "—"
            if r:
                se = number(r.get("stderr"))
                cell = _fmt(number(r["value"])) + (f" ± {_fmt(se)}" if se is not None else "")
                if r.get("limit"):
                    cell += " ᴸ"
                    limited_note = True
            if pubs:
                br = []
                for p in pubs:
                    mark = "†" if p.get("by") else ""
                    br.append(f"{p['value']:g}{mark}")
                    notes.setdefault((p.get("by") or "its authors", p["source"], str(p["read"])), set()).add(n)
                cell += " (" + "; ".join(br) + ")"
            cells.append(cell)
        if all(c == "—" for c in cells) and (task, shots) not in {(t.key, t.shots) for t in compare_tier.FEWSHOT_TIER}:
            continue
        lines.append(f"| {_label(task)} | {shots} | {_guess(task, measured)} | " + " | ".join(cells) + " |")
    out = "\n".join(lines) + "\n"
    foot = ["", "All numbers in %, higher is better. A cell is our measurement ± its standard error; in brackets the "
            "number published for that model under the same task and number of examples (†: published by a third "
            "party). — = not measured."]
    if limited_note:
        foot.append("ᴸ measured on a subsample (the first items of each sub-task; the row's note in the store says "
                    "how many).")
    for (by, source, read), who in sorted(notes.items()):
        foot.append(f"- Published ({by}): {source}, read {read} ({', '.join(sorted(who))}).")
    return out + "\n".join(foot) + "\n"


def reproduction_table(rows: list[dict], models: dict, *, include_limited: bool = False) -> str:
    measured, published = _measured(rows, include_limited), _published(models)
    lines = ["| Model | Measure | Shots | Measured here ± SE | Published | Difference | In SE | Published by | Verdict |",
             "|---|---|---:|---:|---:|---:|---:|---|---|"]
    missing = []
    for (name, task, shots), pubs in published.items():
        r = measured.get((name, task, shots))
        for p in pubs:
            if not r:
                if models[name].get("run", True):
                    missing.append(f"{name}: {_label(task)} at {shots} examples ({p['value']:g}, "
                                   f"{p.get('by') or 'its authors'})")
                continue
            v, se = number(r["value"]), number(r.get("stderr"))
            d = v - float(p["value"])
            z = d / se if se else None
            verdict = "no standard error" if z is None else ("within 2 SE" if abs(z) <= 2 else "gap")
            if verdict == "gap":        # the same replies under their second reading: said, never swapped in
                for (m2, t2, s2), r2 in measured.items():
                    v2, se2 = number(r2["value"]), number(r2.get("stderr"))
                    if (m2, s2) != (name, shots) or _base(t2)[0] != task or not _base(t2)[1] \
                            or _base(t2)[1] in HIDDEN_READINGS or not se2:
                        continue
                    d2 = v2 - float(p["value"])
                    if abs(d2) <= 2 * se2:
                        verdict += f"; within 2 SE read as: {_base(t2)[1]} ({_fmt(v2)} ± {_fmt(se2)})"
                    elif abs(d2) < abs(d):      # nearer, still outside: the distance is given, the gap stays a gap
                        verdict += f"; nearer read as: {_base(t2)[1]} ({_fmt(v2)} ± {_fmt(se2)}, {d2 / se2:+.1f} SE)"
            lines.append(f"| {name} | {_label(task)} | {shots} | {_fmt(v)}" + (f" ± {_fmt(se)}" if se else "")
                         + (" ᴸ" if r.get("limit") else "")
                         + f" | {p['value']:g} | {d:+.1f} | " + (f"{z:+.1f}" if z is not None else "—")
                         + f" | {p.get('by') or 'its authors'} ({p.get('protocol', '')}) | {verdict} |")
    out = "\n".join(lines) + "\n" if len(lines) > 2 else "No published number has a matching measurement yet.\n"
    if missing:
        out += "\nPublished numbers of the models we run that have no measurement under the same protocol yet:\n"
        out += "\n".join(f"- {m}" for m in missing) + "\n"
    return out


def cost_table(rows: list[dict], since: str = "") -> str:
    """Card-minutes per model, by task. `since` (YYYY-MM-DD) leaves out rows of earlier runs, so the table gives what
    one campaign cost when the store also holds results of older ones."""
    per: dict = {}
    for r in rows:
        m = number(r.get("minutes"))
        if m is None or r["task"] == "longbench2":      # the whole-set row repeats its buckets' minutes
            continue
        if since and str(r.get("date") or "") < since:
            continue
        key = r["task"] + (f"@{r['shots']}" if str(r.get("shots")) != str(_default_shots(r["task"])) else "") \
            + (f" (first {r['limit']})" if r.get("limit") else "")
        per.setdefault(r["model"], {})[key] = m
    if not per:
        return "No timings in the store yet.\n"
    lines = ["| Model | Card-minutes | By task |", "|---|---:|---|"]
    for model, d in per.items():
        lines.append(f"| {model} | {sum(d.values()):.0f} | "
                     + ", ".join(f"{k} {v:.0f}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", default=str(results_store.DEFAULT_STORE))
    ap.add_argument("--models_file", default=str(reference_models.DEFAULT_LIST))
    ap.add_argument("--ingest", nargs="*", default=[], help="folders with the tier's task files: add their rows first")
    ap.add_argument("--ingest_ruler", nargs="+", default=[], metavar=("MODEL", "FILE"),
                    help="a model name of the list, then its RULER result files: add one row per length first")
    ap.add_argument("--date", default="", help="with --ingest_ruler: the rows' date (default: when the files were written)")
    ap.add_argument("--cost_since", default="", metavar="YYYY-MM-DD", help="cost table: only runs from this day on")
    ap.add_argument("--models", default="", help="comma list: only these columns")
    ap.add_argument("--include_limited", action="store_true", help="show subsample runs where no whole-set run exists")
    ap.add_argument("--with_published_only", action="store_true", help="columns for models with published numbers only")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.ingest:
        print(f"ingested {ingest(Path(a.store), a.ingest)} rows into {a.store}", file=sys.stderr)
    models = reference_models.load_models(Path(a.models_file))
    if a.ingest_ruler:
        import lm_eval

        name, files = a.ingest_ruler[0], a.ingest_ruler[1:]
        new = ruler_rows(name, models[name]["precision"], files, harness=f"lm-eval {lm_eval.__version__}",
                         date=a.date)
        if new:
            results_store.upsert(Path(a.store), new, supersede=True)
        print(f"ingested {len(new)} RULER rows of {name} into {a.store}", file=sys.stderr)
    rows = results_store.load(Path(a.store))
    only = [m for m in a.models.split(",") if m] or None
    text = ("## Comparison\n\n"
            + comparison_table(rows, models, include_limited=a.include_limited,
                               with_published_only=a.with_published_only, only=only)
            + "\n## Reproduced against published\n\n"
            + reproduction_table(rows, models, include_limited=a.include_limited)
            + "\n## Cost" + (f" (runs from {a.cost_since} on)" if a.cost_since else "") + "\n\n"
            + cost_table(rows, a.cost_since))
    if a.out:
        Path(a.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
