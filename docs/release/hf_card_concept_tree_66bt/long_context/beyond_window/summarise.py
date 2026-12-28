"""The planted-number table of the card from the raw result files in this folder (outputs of
scripts/e41_long_needle.py for our models and scripts/e41_long_needle_hf.py for the Qwen models).

    python summarise.py            (prints the table, writes far_rows.json for figures/make_figures.py)

File names: needle_* (64k-256k, 32 texts per length, one forward) and far_* (512k-4M, 8 texts per length, read window
by window, the length scale on), then the model (this_model, ct12 = concept-tree-140m-12.2bt, qwen35_08b, qwen3_06b),
"_carry" when the carry was on, "_partN" for a length split over several cards (their counts are added).
Digits right = later_tokens_right x later_tokens (the 7 digits after the answer's leading space, each given the right
ones before it); whole number = all_digits x rows (all 8 answer tokens right).
"""
import json
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = {"this_model_carry": "concept-tree-140m-66.1bt (this model), with the carry",
          "this_model": "concept-tree-140m-66.1bt (this model)",
          "ct12_carry": "concept-tree-140m-12.2bt, with the carry",
          "ct12": "concept-tree-140m-12.2bt",
          "qwen35_08b": "Qwen3.5-0.8B-Base (its last 262,144 tokens)",
          "qwen3_06b": "Qwen3-0.6B-Base (its last 32,768 tokens)"}
NAME = re.compile(r"^(needle|far)_(this_model|ct12|qwen35_08b|qwen3_06b)_.*?(_carry)?(_part\d+)?\.json$")


def main():
    rows = defaultdict(lambda: [0, 0, 0, 0, 0.0, 0])  # right, of, whole, texts, seconds, files
    for f in sorted(HERE.glob("*.json")):
        m = NAME.match(f.name)
        if not m:
            continue
        series = m.group(2) + ("_carry" if m.group(3) else "")
        for L, v in json.load(open(f))["lengths"].items():
            r = v.get("on") or v.get("window")
            a = rows[(series, int(L))]
            a[0] += round(r["later_tokens_right"] * r["later_tokens"])
            a[1] += r["later_tokens"]
            a[2] += round(r["all_digits"] * r["rows"])
            a[3] += r["rows"]
            a[4] += r.get("seconds_per_row", 0.0) * r["rows"]
            a[5] += 1
    lengths = sorted({L for _, L in rows})
    fmt = lambda L: f"{L // 1048576}M" if L >= 1048576 else f"{L // 1024}k"
    print("Digits right (whole number right) | " + " | ".join(fmt(L) for L in lengths))
    out = []
    for s, label in LABELS.items():
        cells = []
        for L in lengths:
            if (s, L) in rows:
                right, of, whole, n, sec, _ = rows[(s, L)]
                cells.append(f"{right}/{of} ({whole}/{n})")
                out.append(dict(series=s, label=label, length=L, right=right, of=of, whole=whole, texts=n,
                                seconds_per_text=round(sec / n, 1)))
            else:
                cells.append("—")
        print(f"{label} | " + " | ".join(cells))
    json.dump(out, open(HERE / "far_rows.json", "w"), indent=1)
    print(f"wrote far_rows.json ({len(out)} rows)")


if __name__ == "__main__":
    main()
