"""E41: does the top-down tree read cost more on a row packed with many short documents than on one document?

One reading-layer call of `nn/concept_tree.py` `tree_read_sparse` (forward + backward), on random keys, values and
queries, at the read settings of the arm `tree_xl_scan_rr_testread40` (block 512, 64 concepts a block, 8 probes,
fan 8, follow 64, scan, re-rank 512, top_k 512, width 128, 14 query heads of 64). Two rows of the same length: one
document, and the same length packed with `--docs` short documents (lengths drawn log-normal, as web text). Prints the
roots per level (nodes that never get a parent: what every query scored, the cost that grew with the documents) and
the seconds per call; `--save` keeps the outputs and gradients to compare two versions of the read.

  uv run python scripts/e41_packed_rows_bench.py --length 65536 --docs 60 --device mps
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def packed_doc(S: int, n_docs: int, seed: int) -> torch.Tensor:
    """[1, S] long: `n_docs` contiguous documents of log-normal lengths (at least 32 tokens) filling the row."""
    g = torch.Generator().manual_seed(seed)
    w = torch.exp(torch.randn(n_docs, generator=g) * 0.8)
    lens = (w / w.sum() * (S - 32 * n_docs)).floor().long() + 32
    lens[-1] += S - int(lens.sum())
    return torch.repeat_interleave(torch.arange(n_docs), lens)[None]


def sync(dev: str) -> None:
    if dev == "cuda":
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--length", type=int, default=65536)
    ap.add_argument("--docs", type=int, default=60)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default=None, help="bf16 | fp32 (default: bf16 on cuda, else fp32)")
    ap.add_argument("--read", default="normal", help="normal (opens tokens) | sumonly (summaries only)")
    ap.add_argument("--no-scan", action="store_true", help="the walk down opens the tokens (no scan, no re-rank)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--save", default=None, help="torch.save the outputs and gradients here")
    ap.add_argument("--out", default=None, help="append the result as one JSON line")
    ap.add_argument("--module", default=None,
                    help="another copy of nn/concept_tree.py to time (e.g. `git show REV:nn/concept_tree.py > F`)")
    a = ap.parse_args()

    if a.module:
        import importlib.util

        spec = importlib.util.spec_from_file_location("concept_tree_under_test", a.module)
        ct = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = ct                                                      # for its dataclasses
        spec.loader.exec_module(ct)
    else:
        import nn.concept_tree as ct
    from nn.concept_memory import build_concepts
    from nn.exact_read import doc_starts

    dev, S = a.device, int(a.length)
    dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype or ("bf16" if dev == "cuda" else "fp32")]
    blk, per, probes, fan, h, d, sinks, top_k = 512, 64, 8, 8, 14, 64, 4, 512
    width, follow, rerank = 2 * top_k * per // blk, 64, 512
    scan = not a.no_scan
    g = torch.Generator().manual_seed(0)
    q0 = torch.randn(1, S, h, d, generator=g)
    k0, v0 = torch.randn(1, S, 1, d, generator=g), torch.randn(1, S, 1, d, generator=g)
    res = {"length": S, "device": dev, "dtype": str(dt), "read": a.read, "scan": scan, "module": a.module or "nn",
           "rows": {}}
    saved = {}
    for name, doc in (("one_doc", torch.zeros(1, S, dtype=torch.long)), ("packed", packed_doc(S, a.docs, 1))):
        doc = doc.to(dev)
        q, k, v = (t.to(dev) for t in (q0, k0, v0))
        ds = doc_starts(doc)
        sink = (torch.arange(S, device=dev)[None] - ds < sinks) & (doc >= 0)
        with torch.no_grad():
            ci = build_concepts(k, v, None, doc, sink, block=blk, per_block=per)
            tree = ct.build_tree(ci, probes=probes, fan=fan)
        # the read's own gradient only: the node keys and values are leaves here
        tree.key = tree.key.detach().to(dt).requires_grad_()
        tree.val = tree.val.detach().to(dt).requires_grad_()
        qg, kg, vg = (t.to(dt).requires_grad_() for t in (q, k, v))
        reads = ct.fixed_reads(1, tree.levels, follow=follow, top_k=top_k, device=dev)
        open_tok = a.read == "normal"
        if not open_tok:
            reads.cap = torch.zeros_like(reads.cap)
        ix = ct.sparse_index(tree)
        roots = {lv: (0 if r is None else int(r[0].shape[1])) for lv, r in ix["roots"].items()}
        blk_roots = None                                  # the largest share of one block of queries (this version)
        if getattr(ct, "ROOTS_BY_DOC", False) and "doc_roots" in ix:
            blk_roots = {lv: (0 if r is None else max(ct._root_blocks(r, tree.cidx.groups.doc_start, blk)[3]))
                         for lv, r in ix["doc_roots"].items()}
        kw = dict(tree=tree, reads=reads, doc=doc, ds=ds, n_sinks=sinks, key_valid=None, top_k=top_k, width=width,
                  open_tokens=open_tok, scan=scan, rerank=rerank if scan else 0)
        row = {"docs": int(doc.max()) + 1, "levels": tree.levels, "roots_per_level": roots,
               "roots_per_query_block": blk_roots, "seconds": []}
        for i in range(a.repeats + 1):
            sync(dev)
            t0 = time.time()
            with torch.autocast(device_type=dev, dtype=dt, enabled=dt != torch.float32):
                out = ct.tree_read_sparse(qg, kg, vg, **kw)
            grads = torch.autograd.grad(out.float().pow(2).mean(), [qg, kg, vg, tree.key, tree.val], allow_unused=True)
            sync(dev)
            if i:                                                                        # the first call warms up
                row["seconds"].append(round(time.time() - t0, 3))
        row["median_s"] = sorted(row["seconds"])[len(row["seconds"]) // 2]
        res["rows"][name] = row
        print(name, json.dumps(row), flush=True)
        if a.save:
            saved[name] = {"out": out.detach().float().cpu(),
                           "grads": [None if x is None else x.detach().float().cpu() for x in grads]}
    res["packed_over_one_doc"] = round(res["rows"]["packed"]["median_s"] / res["rows"]["one_doc"]["median_s"], 2)
    print("packed / one document:", res["packed_over_one_doc"])
    if a.save:
        torch.save(saved, a.save)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
