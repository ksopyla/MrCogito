"""The comparison tier's results store: one row per result, in one committed CSV file (the registry takes `.csv`).

    docs/2_Experiments_Registry/results/evaluations/comparison_tier/results.csv

A row is one number measured by us: which model, which task, under which protocol, with which harness and precision,
on which day, the value and its standard error (both in %), the number of items, the blind-guess score, the
card-minutes the task took and a note (cut prompts, a subsample). Published numbers are not rows here: they live with
their source and date in `evaluation/reference_models.yaml`, and `evaluation/compare_table.py` puts the two side by
side.

A rerun of the same (model, task, shots, limit, metric) replaces its row; everything else is kept, in file order.
"""
from __future__ import annotations

import csv
from pathlib import Path

DEFAULT_STORE = (Path(__file__).resolve().parents[1]
                 / "docs/2_Experiments_Registry/results/evaluations/comparison_tier/results.csv")
FIELDS = ["model", "task", "shots", "limit", "protocol", "metric", "value", "stderr", "n", "guess", "harness",
          "precision", "date", "minutes", "note"]
KEY = ("model", "task", "shots", "limit", "metric")


def _key(row: dict) -> tuple:
    return tuple(str(row.get(k, "") if row.get(k) is not None else "") for k in KEY)


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v))
    return str(v).replace("\n", " ")


def load(path: Path = DEFAULT_STORE) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def upsert(path: Path, rows: list[dict], *, supersede: bool = False) -> list[dict]:
    """Write `rows` into the store, replacing rows with the same key. Returns the whole store. `supersede`: a new
    row also removes older rows of the same model, task, shots and metric at another `limit` (a resumable run
    whose earlier, smaller subsample is no longer of interest). Safe for several writers: the read-change-write is
    done under a lock file beside the store."""
    import fcntl
    import os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(path.suffix + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        have = load(path)
        clean_rows = [{k: _cell(r.get(k)) for k in FIELDS} for r in rows]
        if supersede:
            same = {(c["model"], c["task"], c["shots"], c["metric"]) for c in clean_rows}
            new_keys = {_key(c) for c in clean_rows}
            have = [r for r in have if (r.get("model"), r.get("task"), r.get("shots"), r.get("metric")) not in same
                    or _key(r) in new_keys]
        index = {_key(r): i for i, r in enumerate(have)}
        for clean in clean_rows:
            if _key(clean) in index:
                have[index[_key(clean)]] = clean
            else:
                index[_key(clean)] = len(have)
                have.append(clean)
        tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore")
            w.writeheader()
            w.writerows(have)
        tmp.replace(path)
    return have


def number(cell) -> float | None:
    try:
        return float(cell)
    except (TypeError, ValueError):
        return None
