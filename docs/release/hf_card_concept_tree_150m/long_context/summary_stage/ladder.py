"""The summary-stage table in EVALUATION.md: each recipe minus the model before the stage, on the held-out long
documents at 64k and 128k (rows of 131,072 tokens), the normal read and the summaries-only read (loss on each document's last part, nats per
token; 95 % bootstrap over documents, seed 0). Run from this folder: python ladder.py"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
rng = np.random.default_rng(0)
STEPS = [("a fifth of the rows summaries-only, 180 rows, old mix", "fifth_180"),
         ("two fifths, 180 rows, old mix", "twofifths_180"),
         ("three fifths, 180 rows, old mix", "threefifths_180"),
         ("two fifths, natural documents, 360 rows", "natural_360"),
         ("… 540 rows", "natural_540"),
         ("… 720 rows", "natural_720"),
         ("… 879 rows (half the natural pool)", "natural_879"),
         ("two runs of 879, averaged, blended 85 %", "natural_879x2_avg_blend85"),
         ("two fifths, mixed pool, 879 rows", "mixed_879"),
         ("… 1,500 rows (seed 42)", "mixed_1500_seed42"),
         ("… 1,500 rows (seed 43)", "mixed_1500_seed43"),
         ("**the two 1,500-row runs averaged: this model**", None)]


def read(path: Path, key: str | None = None) -> dict:
    d = json.load(open(path)); out = {}
    for src, s in d["sources"].items():
        if not s.get("rows") or "contexts" not in s:
            continue
        full = str(s["contexts"][-1])
        for r in s["rows"]:
            if "error" not in r and (key or full) in r["cut"]:
                out[(src, r["doc"])] = r["cut"][key or full] / d["target"]
    return out


def cell(a: dict, b: dict) -> str:
    ks = sorted(set(a) & set(b)); x = np.array([a[k] - b[k] for k in ks])
    m = x[rng.integers(0, len(x), (4000, len(x)))].mean(1); lo, hi = np.percentile(m, [2.5, 97.5])
    return f"{x.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"


print("| Recipe (from the model before the stage) | 64k normal | 64k summaries only | 128k normal | 128k summaries only |")
print("|---|---:|---:|---:|---:|")
for name, stem in STEPS:
    cells = []
    for L in ("64k", "128k"):
        for key in (None, "sumonly"):
            mine = HERE / f"{stem}_{L}.json" if stem else HERE.parent / f"real_docs_{L}.json"
            cells.append(cell(read(mine, key), read(HERE.parent / f"base_real_docs_{L}.json", key)))
    print(f"| {name} | " + " | ".join(cells) + " |")
