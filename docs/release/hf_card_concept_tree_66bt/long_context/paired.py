"""Paired differences between two runs of evaluation/long_context_use.py on the same documents.

    python paired.py real_docs_64k.json ct12_real_docs_64k.json

For each variant both files hold (the whole span, the context cuts, far read off, summaries off, summaries only,
another document's far past): the mean over documents of (first − second) in nats per token on the same target
tokens (− = the first model is better), a 95 % bootstrap interval over documents (10,000 resamples, seed 0) and the
share of documents where the first model is better.
"""
import json
import sys

import numpy as np


def rows(path):
    d = json.load(open(path))
    out = {}
    for src, s in d["sources"].items():
        for r in s.get("rows", []):
            if "error" not in r:
                out[(src, r["doc"])] = r
    return d, out


def main(a_path, b_path):
    da, ra = rows(a_path)
    db, rb = rows(b_path)
    T = da["target"]
    assert T == db["target"] and da["span"] == db["span"], "different spans or targets"
    common = sorted(set(ra) & set(rb))
    full = str(max(int(k) for k in next(iter(ra.values()))["cut"] if k.isdigit()))
    keys = [k for k in next(iter(ra.values()))["cut"] if k in next(iter(rb.values()))["cut"]] + ["swap"]
    rng = np.random.default_rng(0)
    print(f"{a_path} − {b_path}: span {da['span']}, {len(common)} documents in common, target {T} tokens")
    for k in keys:
        pairs = [(ra[c]["swap"] if k == "swap" else ra[c]["cut"][k], rb[c]["swap"] if k == "swap" else rb[c]["cut"][k])
                 for c in common if (k != "swap" or ("swap" in ra[c] and "swap" in rb[c]))]
        if not pairs:
            continue
        d = np.array([(x - y) / T for x, y in pairs])
        boot = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        name = "whole span" if k == full else k
        print(f"  {name:>10}: {d.mean():+.4f} nats/token [{lo:+.4f}, {hi:+.4f}], first better on "
              f"{100 * (d < 0).mean():.0f} % of {len(d)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
