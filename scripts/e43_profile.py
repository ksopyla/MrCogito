"""E43: where a training step of the graft spends its time. One recurrent layer, one attention layer with the tree read
and the same layer read densely, the head and loss, each timed forward and forward + backward on one row (bf16
autocast over fp32 weights, as the trainer); then the kernel and launch counts of the tree layer (torch profiler).

  CUDA_VISIBLE_DEVICES=2 uv run --no-sync python scripts/e43_profile.py --base allenai/olmicro-450m-base --length 16384
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def timed(fn, reps: int = 3) -> float:
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.time()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.time() - t0)
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="allenai/olmicro-450m-base")
    ap.add_argument("--length", type=int, default=16384)
    ap.add_argument("--follow", type=int, default=16)
    ap.add_argument("--mix", default="0.0,1.0,0.0", help="tree_row_mix: 0,1,0 bounded; 0,0,1 summaries only")
    ap.add_argument("--trace", default="", help="write a chrome trace of the tree layer's forward + backward here")
    ap.add_argument("--chunk_log2", default="", help="also time the tree layer with these chunk budgets "
                    "(nn.concept_tree.SPARSE_CHUNK_ELEMS = 2^n), e.g. 28,29,30,31")
    ap.add_argument("--only_chunks", action="store_true", help="time only the tree layer at --chunk_log2")
    ap.add_argument("--kernels", action="store_true", help="the kernel and launch counts of the tree layer")
    ap.add_argument("--attrib", action="store_true", help="the tree layer's forward + backward split by the read's "
                    "functions (each wrapped in CUDA syncs: nested times are inside their callers')")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from nn.olmicro import E41_READ, build_olmicro_graft

    reader = {**E41_READ, "tree_row_mix": a.mix, "tree_train_follow": a.follow}
    model = build_olmicro_graft(a.base, read="tree", reader=reader, dtype=torch.float32, attn_backend="flex").cuda()
    model.train()
    cfg = model.config
    S, d = a.length, cfg.hidden_size
    for r in model.readers():
        r._tree_step, r._tree_progress, r._sparse_seen, r._tree_cut_rows = 1, 0.5, {}, None
    doc = torch.zeros(1, S, dtype=torch.long, device="cuda")
    ids = torch.randint(10, 100000, (1, S), device="cuda")
    x = torch.randn(1, S, d, device="cuda", requires_grad=True)
    lin = next(l for l in model.model.layers if l.kind == "linear_attention")
    att = next(l for l in model.model.layers if l.kind != "linear_attention")
    tree_reader = att.self_attn.reader

    def run(layer, grad: bool):
        def f():
            for r in model.readers():
                r._sparse_seen = {}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if grad:
                    y = layer(x, doc_ids=doc, ids=ids, block_masks={})
                    y.float().square().mean().backward()
                    x.grad = None
                    for p in layer.parameters():
                        p.grad = None
                else:
                    with torch.no_grad():
                        layer(x, doc_ids=doc, ids=ids, block_masks={})
        return f

    rows = {}
    if a.attrib:
        rows["tree layer by function (s)"] = attribute(run(att, True))
        print(json.dumps(rows, indent=1), flush=True)
    if a.chunk_log2:
        import nn.concept_tree as ct

        default = ct.SPARSE_CHUNK_ELEMS
        for n in [int(x) for x in a.chunk_log2.split(",")]:
            ct.SPARSE_CHUNK_ELEMS = 1 << n
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            m0 = torch.cuda.memory_allocated()
            try:
                r = {"fwd_s": timed(run(att, False)), "fwd_bwd_s": timed(run(att, True))}
            except torch.cuda.OutOfMemoryError as e:
                r = {"error": f"OOM: {str(e)[:120]}"}
            r["peak_gb_above_weights"] = (torch.cuda.max_memory_allocated() - m0) / 2 ** 30
            rows[f"attention layer, tree read, chunk 2^{n}"] = r
            print(json.dumps({f"chunk 2^{n}": r}), flush=True)
        ct.SPARSE_CHUNK_ELEMS = default
    if a.only_chunks:
        rows["setting"] = {"base": a.base, "length": S, "follow": a.follow, "mix": a.mix,
                           "gpu": torch.cuda.get_device_name()}
        print(json.dumps(rows, indent=1))
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(rows, indent=1))
        return
    for name, layer in (("recurrent layer", lin), ("attention layer, tree read", att)):
        rows[name] = {"fwd_s": timed(run(layer, False)), "fwd_bwd_s": timed(run(layer, True))}
    att.self_attn.reader = None
    rows["attention layer, dense read"] = {"fwd_s": timed(run(att, False)), "fwd_bwd_s": timed(run(att, True))}
    att.self_attn.reader = tree_reader

    h = torch.randn(1, S, d, device="cuda", requires_grad=True)

    def head(grad: bool):
        def f():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if grad:
                    _ce(model, h, ids).backward()
                    h.grad = None
                else:
                    with torch.no_grad():
                        _ce(model, h, ids)
        return f

    rows["head and loss"] = {"fwd_s": timed(head(False)), "fwd_bwd_s": timed(head(True))}
    n_lin = sum(l.kind == "linear_attention" for l in model.model.layers)
    n_att = len(model.model.layers) - n_lin
    for read in ("tree", "dense"):
        k = f"attention layer, {read} read"
        # gradient checkpointing: forward twice, backward once
        est = n_lin * (rows["recurrent layer"]["fwd_s"] + rows["recurrent layer"]["fwd_bwd_s"]) \
            + n_att * (rows[k]["fwd_s"] + rows[k]["fwd_bwd_s"]) + rows["head and loss"]["fwd_bwd_s"]
        rows[f"step estimate, {read} read (s)"] = est
        rows[f"tokens/s estimate, {read} read"] = S / est

    from torch.profiler import ProfilerActivity, profile

    if not a.kernels:
        rows["setting"] = {"base": a.base, "length": S, "follow": a.follow, "mix": a.mix,
                           "gpu": torch.cuda.get_device_name()}
        print(json.dumps(rows, indent=1))
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(rows, indent=1))
        return
    f = run(att, True)
    f()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        f()
        torch.cuda.synchronize()
    ka = prof.key_averages()
    cuda_total = sum(e.self_device_time_total for e in ka) / 1e6
    launches = sum(e.count for e in ka if e.key.startswith(("cudaLaunchKernel", "cuLaunchKernel")))
    rows["tree layer profile"] = {
        "gpu_busy_s": cuda_total, "kernel_launches": launches,
        "top_gpu_ops": [(e.key[:80], round(e.self_device_time_total / 1e6, 4), e.count)
                        for e in sorted(ka, key=lambda e: -e.self_device_time_total)[:15]],
        "top_cpu_ops": [(e.key[:80], round(e.self_cpu_time_total / 1e6, 4), e.count)
                        for e in sorted(ka, key=lambda e: -e.self_cpu_time_total)[:15]],
    }
    if a.trace:
        prof.export_chrome_trace(a.trace)
    rows["setting"] = {"base": a.base, "length": S, "follow": a.follow, "mix": a.mix, "gpu": torch.cuda.get_device_name()}
    print(json.dumps(rows, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=1))


def attribute(f) -> dict:
    """Seconds of one call of f inside each of the read's functions (synced wall time, calls counted)."""
    import nn.concept_memory as cm
    import nn.concept_tree as ct
    import nn.exact_read as er

    spent: dict = {}

    def wrap(owner, name, label):
        orig = getattr(owner, name)

        def w(*args, **kw):
            torch.cuda.synchronize()
            t0 = time.time()
            out = orig(*args, **kw)
            torch.cuda.synchronize()
            s, n = spent.get(label, (0.0, 0))
            spent[label] = (s + time.time() - t0, n + 1)
            return out
        setattr(owner, name, w)
        return owner, name, orig

    f()  # warm
    torch.cuda.synchronize()
    patched = [wrap(cm, "build_concepts", "concept build (k-means, groups)"),
               wrap(ct, "build_tree", "tree build (levels above)"),
               wrap(ct, "sparse_index", "sparse index"),
               wrap(ct, "member_best", "re-rank: member scores (gathers)"),
               wrap(er, "counts", "opening: counts"),
               wrap(er.ChoiceList, "add", "opening: ChoiceList.add"),
               wrap(er.ChoiceList, "opened", "opening: ChoiceList.opened"),
               wrap(ct, "_mix", "softmax and values (_mix)"),
               wrap(ct._SparseChunk, "forward", "chunks: forward"),
               wrap(ct._SparseChunk, "backward", "chunks: backward (recompute + grad)")]
    torch.cuda.synchronize()
    t0 = time.time()
    f()
    torch.cuda.synchronize()
    total = time.time() - t0
    for owner, name, orig in patched:
        setattr(owner, name, orig)
    out = {k: {"s": round(v[0], 3), "calls": v[1]} for k, v in sorted(spent.items(), key=lambda kv: -kv[1][0])}
    out["total (synced)"] = round(total, 3)
    return out


def _ce(model, h, ids):
    w = model.lm_head.weight
    tot = 0.0
    for s0 in range(0, h.shape[1], 4096):
        logits = (model.model.norm(h[:, s0:s0 + 4096]) @ w.t()).float()
        tot = tot + torch.nn.functional.cross_entropy(logits[0], ids[0, s0:s0 + 4096], reduction="sum")
    return tot / h.shape[1]


if __name__ == "__main__":
    main()
