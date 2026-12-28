"""The planted-number table of the card from the raw result files in this folder (outputs of our needle script for
the concept-tree models and of its Hugging Face twin for the Qwen models).

    python summarise.py            (prints the table, writes far_rows.json for figures/make_figures.py)

File names: far_ then the model (this_model, ct66 = concept-tree-140m-66.1bt, qwen35_08b, qwen3_06b), the lengths,
"_carry" when concept-tree-140m-66.1bt had its carry switched on (this model carries by default: its config sets it),
"_partN" for a length split over several cards (their counts are added); olmicro810 = Olmicro-810M's stock weights
reading the whole text, "_scaled" with a test-time log-length scale (its own runner's format: digits_right of digits_of,
whole_numbers of rows). Every concept-tree read past 256k has the length scale on (queries of the reading layer
times log(length) / log(262,144); "q_scale_log" in each file); Olmicro-810M's scale is log(length) / log(65,536).
Digits right = later_tokens_right x later_tokens (the 7 digits after the answer's leading space, each given the right
ones before it); whole number = all_digits x rows (all 8 answer tokens right). The .log files next to the 10M parts
and the 512k-4M reads show the per-depth lines.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = {"this_model": "concept-tree-490m-126.9bt (this model): carry built in, length scale on",
          "ct66_carry": "concept-tree-140m-66.1bt, with the carry and the length scale",
          "ct66": "concept-tree-140m-66.1bt, length scale only",
          "qwen35_08b": "Qwen3.5-0.8B-Base (its last 262,144 tokens)",
          "qwen3_06b": "Qwen3-0.6B-Base (its last 32,768 tokens)",
          "olmicro810_scaled": "Olmicro-810M, with a test-time length scale (the whole text)",
          "olmicro810": "Olmicro-810M (the whole text)"}
NAME = re.compile(r"^far_(this_model|ct66|qwen35_08b|qwen3_06b|olmicro810)_.*?(_carry|_scaled)?(_part\d+)?\.json$")


def main():
    rows = defaultdict(lambda: [0, 0, 0, 0, 0.0, 0])  # right, of, whole, texts, seconds, files
    for f in sorted(HERE.glob("far_*.json")):
        m = NAME.match(f.name)
        if not m:
            continue
        series = m.group(1) + (m.group(2) or "")
        for L, v in json.load(open(f))["lengths"].items():
            a = rows[(series, int(L))]
            if "digits_right" in v:  # Olmicro-810M's runner
                a[0] += v["digits_right"]; a[1] += v["digits_of"]; a[2] += v["whole_numbers"]; a[3] += v["rows"]
                a[4] += v["seconds_per_row"] * v["rows"]; a[5] += 1
                continue
            r = v.get("on") or v.get("window")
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
