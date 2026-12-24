"""The scan's speed and choice: the torch scan (nn/concept_tree.py `scan_top` → `exact`, as the read runs it) against
the fused kernel (nn/scan_triton.py) in each precision, on one GPU (2026-12-24).

Input: a dumped scan call (evaluation/scan_dump.py; its queries, keys, bias, positions) or random data of the
read's sizes; `--concepts N` widens a dump to N concepts by repeating its keys with a small jitter (the cost of a
longer read, not its choice). For each way: milliseconds per call (CUDA events, median of `--reps`), the
products' rate in TFLOPS (two per multiply-add), and against the torch scan: the share of queries with the same m
concepts and the largest score difference.

    uv run python evaluation/scan_kernel_bench.py --dump DIR/dump_p0_q....pt --queries 4096 --out k.jsonl
    uv run python evaluation/scan_kernel_bench.py --concepts 1250000 --queries 4096 --out k.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nn.concept_tree as ct  # noqa: E402
import nn.scan_triton as st  # noqa: E402

NEG = float("-inf")


def torch_scan(qa, keys, bias, nv, m, elems=ct.SCAN_ELEMS):
    """The read's fast scan for one row (B = 1, every head in one product, sliced by SCAN_ELEMS)."""
    c, h, D = qa.shape
    n = keys.shape[1]
    step = max(1, elems // max((h + 1) * n, 1))
    ar = torch.arange(n, device=qa.device)
    vals, ids = [], []
    for a in range(0, c, step):
        qs, nv_ = qa[a:a + step], nv[a:a + step]
        c_ = qs.shape[0]
        sh = torch.bmm(qs.reshape(1, c_ * h, D), keys[None])
        best = sh.view(1, c_, h, n).amax(2)
        best += bias[None, None, :]
        best.masked_fill_(ar[None, None, :] >= nv_[None, :, None], NEG)
        v, i = ct._top_grouped(best, m)
        vals.append(v[0])
        ids.append(i[0])
    return torch.cat(vals), torch.cat(ids)


def timed(fn, reps):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        out = fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2], out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", default="")
    ap.add_argument("--queries", type=int, default=4096)
    ap.add_argument("--concepts", type=int, default=0)
    ap.add_argument("--m", type=int, default=512)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--ways", default="torch,ieee,tf32x3,fp16c")
    ap.add_argument("--configs", default="32x128w4s3,64x64w4s3,64x128w8s2,32x64w4s3")
    ap.add_argument("--group", type=int, default=16, help="concepts per group maximum (the read's SCAN_KERNEL_GROUP)")
    ap.add_argument("--pool", type=float, default=1.25, help="fp16c: the pool rescored in fp32, x m")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.dump:
        d = torch.load(a.dump, weights_only=True)
        qa = d["qa"][0].to(dev)
        keys = d["keys"][0].to(dev)
        bias = d["bias"][0].to(dev)
        close = d["close"].to(dev)
        qp = d["qp"].to(dev)
        if qa.shape[0] > a.queries:
            sel = torch.linspace(0, qa.shape[0] - 1, a.queries).round().long().to(dev)
            qa, qp = qa[sel], qp[sel]
        nv = torch.searchsorted(close.contiguous(), qp, right=True).clamp(max=keys.shape[1])
        if a.concepts > keys.shape[1]:  # a longer read's cost: the keys repeated with jitter, every query sees all
            g = torch.Generator(device=dev).manual_seed(0)
            r = -(-a.concepts // keys.shape[1])
            fin = torch.isfinite(bias)
            kt = keys.t().repeat(r, 1)[:a.concepts]                    # [n, D]: the read's layout (concept-major)
            keys = (kt + 0.01 * kt.std() * torch.randn(kt.shape, device=dev, generator=g)).t()
            bias = bias.repeat(r)[:a.concepts]
            nv = torch.full_like(nv, a.concepts)
            del fin
    else:
        g = torch.Generator(device=dev).manual_seed(0)
        n = a.concepts or 131072
        qa = torch.randn(a.queries, 14, 65, device=dev, generator=g)
        keys = torch.randn(65, n, device=dev, generator=g) * 0.3
        bias = torch.randn(n, device=dev, generator=g) * 0.5 + 3.0
        nv = torch.full((a.queries,), n, device=dev, dtype=torch.long)
    c, h, D = qa.shape
    n = keys.shape[1]
    pairs = float(nv.clamp(min=1).sum())
    flops = 2.0 * pairs * h * D
    info = {"gpu": torch.cuda.get_device_name(0), "queries": c, "concepts": n, "heads": h, "dim": D, "m": a.m,
            "torch": torch.__version__, "triton": getattr(st.triton, "__version__", None),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    print(json.dumps(info), flush=True)
    rows = []
    ref = None
    for way in a.ways.split(","):
        cfgs = [None] if way == "torch" else a.configs.split(",")
        for cfg in cfgs:
            kw = {}
            if cfg:
                bq, rest = cfg.split("x")  # <queries>x<concepts>w<warps>s<stages>
                bn, rest = rest.split("w")
                w, s = rest.split("s")
                kw.update(bq=int(bq), bn=int(bn), warps=int(w), stages=int(s))
            try:
                if way == "torch":
                    fn = lambda: torch_scan(qa, keys, bias, nv, a.m)  # noqa: E731
                elif way == "fp16c":
                    def fn(kw=kw):
                        vs, is_ = [], []
                        for s0 in range(0, c, 1024):
                            v, i = st.fused_scan_top(qa[s0:s0 + 1024], keys, bias, nv[s0:s0 + 1024], a.m,
                                                     a.group, prec="fp16", certify=True, pool=a.pool, **kw)
                            vs.append(v)
                            is_.append(i)
                        return torch.cat(vs), torch.cat(is_)
                else:
                    fn = lambda kw=kw, way=way: st.fused_scan_top(qa, keys, bias, nv, a.m, a.group, prec=way,  # noqa: E731
                                                                  **kw)
                st.STATS.update(queries=0, wider=0, again=0)
                ms, (v, i) = timed(fn, a.reps)
            except Exception as e:  # a config the compiler or the card refuses
                r = {"way": way, "cfg": cfg, "error": repr(e)[:300]}
                print(json.dumps(r), flush=True)
                rows.append(r)
                continue
            r = {"way": way, "cfg": cfg, "ms": round(ms, 2), "tflops": round(flops / ms / 1e9, 2)}
            if way == "fp16c":
                r["again"] = st.STATS["again"] / max(st.STATS["queries"], 1)
                r["wider"] = st.STATS["wider"] / max(st.STATS["queries"], 1)
            if ref is None:
                ref = (v, i)
            else:
                same = sum(set(i[q].tolist()) == set(ref[1][q].tolist()) for q in range(c)) / c
                fin = torch.isfinite(ref[0]) & torch.isfinite(v)
                r.update(same_choice=round(same, 5), max_value_diff=float((v - ref[0])[fin].abs().max()),
                         max_rel_diff=float(((v - ref[0]).abs() / ref[0].abs().clamp(min=1e-6))[fin].max()))
            print(json.dumps(r), flush=True)
            rows.append(r)
    with open(a.out, "a") as f:
        f.write(json.dumps({"info": info, "rows": rows}) + "\n")


if __name__ == "__main__":
    main()
