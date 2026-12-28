"""Prints the card's far-read tables from the result files in this folder.

Planted numbers (scripts/e41_long_needle.py for our models, scripts/e41_long_needle_hf.py for the Qwen models on the
same texts, each Qwen model given only its last window): per length, the rest of the number after its first digit,
the whole number, and for the Qwen models how many numbers fell inside their window. BABILong
(evaluation/babilong_eval.py): accuracy on qa1 / qa2 / qa3 per length (chance 1 in 6).

    python summarise.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
SHORT = {"65536": "64k", "131072": "128k", "262144": "256k", "524288": "512k", "1048576": "1M"}
MODELS = [("this_model", "concept-tree-140m-12.2bt (this model)"), ("base", "before the summary stage"),
          ("qwen3_06b", "Qwen3-0.6B-Base (last 32k)"), ("qwen35_08b", "Qwen3.5-0.8B-Base (window 262k)")]


def needle(tag):
    out = {}
    for f in sorted(HERE.glob(f"needle_{tag}_*.json")):
        for length, modes in json.loads(f.read_text())["lengths"].items():
            r = next(iter(modes.values()))
            n = r["rows"]
            cell = f"{round(r['digits_after_first'] * n)}/{n}, whole {round(r['all_digits'] * n)}/{n}"
            if "needle_inside_window" in r:
                cell += f", inside {r['needle_inside_window']}/{n}"
            out[length] = cell
    return out


def babilong(tag):
    out = {}
    for f in sorted(HERE.glob(f"babilong_{tag}_*.json")):
        for length, tasks in json.loads(f.read_text())["results"].items():
            out[length] = " / ".join(f"{tasks[q]['accuracy']:.2f}" for q in ("qa1", "qa2", "qa3")) + \
                f" (n {tasks['qa1']['n']})"
    return out


print("Planted numbers: rest after the first digit, whole number")
for tag, name in MODELS:
    rows = needle(tag)
    if rows:
        print(f"  {name}")
        for length in sorted(rows, key=int):
            print(f"    {SHORT.get(length, length):>5}  {rows[length]}")
print("\nBABILong qa1 / qa2 / qa3")
for tag, name in MODELS:
    rows = babilong(tag)
    if rows:
        print(f"  {name}")
        for length, cell in sorted(rows.items(), key=lambda kv: (len(kv[0]), kv[0]) if kv[0] != "1M" else (9, "")):
            print(f"    {length:>5}  {cell}")
