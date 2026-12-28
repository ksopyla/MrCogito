"""Time and memory of a long session on one GPU (2026-12-22): one long document read once, then generated tokens
and follow-up questions, for the tree concept models (E41 141.5M, E42 0.5B).

Per document length it measures, through the cached decoder (`nn/incremental.py`, the path `generate` of the 🤗 model
takes):

1. the first read (`prefill`; window by window from `stream_prefill_from` tokens, as `generate` does): seconds,
   tokens per second, peak GPU memory, the cache's size once read, host memory; per window of a streamed read, its
   seconds (the growth with the row is the quadratic part);
2. each generated token after it: the median step, the first step, the step at a block end (every 512 new tokens a
   block closes and the reading layer's concepts and tree are rebuilt) and the one after it;
3. follow-up questions from the read document's snapshot (`snapshot` / `ask`): the snapshot's seconds and bytes, and
   each question's seconds (question tokens fed one step each, then a fixed number of answer tokens);
4. the session on disk (`save_session` / `load_session`, when the decoder has them): bytes per token, seconds.

`--profile` adds synchronised section timers (exclusive seconds per section: the tree build and its grouping, the scan
of the concepts, the re-rank, opening tokens, the read's products and softmax, the local layers as the rest), by
wrapping the repo's functions from outside; nothing in `nn/` is changed by it. Timers cost a few percent, so the
budget numbers come from runs without `--profile`.

  uv run python evaluation/bench_long_session.py CHECKPOINT_OR_EXPORT --mix DIR_WITH_VAL_SHARDS \
      --lengths 65456,262064,1049008 --out session.jsonl [--profile] [--carry 64] [--sparse_from N] [--hub]

The document is held-out text of a built mix (SmolLM2 tokens), several documents joined to the asked length. A length
L with L % 512 == 432 puts a block end 80 generated tokens after the document.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def rss_gb() -> float:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def held_out_text(mix: Path, sources: list[str], need: int, eot: int, skip: int = 0) -> np.ndarray:
    """`need` tokens of held-out text from the mix's val shards (document marks dropped), after `skip` tokens."""
    parts, have = [], 0
    files = [f for s in sources for f in sorted(glob.glob(str(mix / f"{s}_val_*.bin")))]
    if not files:
        raise SystemExit(f"no val shards for {sources} under {mix}")
    while have < need + skip:
        for f in files:
            tok = np.fromfile(f, dtype=np.uint16, offset=256 * 4)
            tok = tok[tok != eot]
            parts.append(tok)
            have += tok.size
            if have >= need + skip:
                break
    return np.concatenate(parts)[skip:skip + need].astype(np.int64)


class Prof:
    """Synchronised section timers, exclusive (a section's time without the sections it calls)."""

    def __init__(self):
        self.t: dict = {}
        self.n: dict = {}
        self.stack: list = []
        self.names: list = []
        self.on = False
        self.undo: list = []

    def wrap(self, fn, name):
        prof = self

        def run(*a, **k):
            if not prof.on:
                return fn(*a, **k)
            nm = name(prof, a, k) if callable(name) else name
            _sync()
            t0 = time.perf_counter()
            prof.stack.append(0.0)
            prof.names.append(nm)
            try:
                return fn(*a, **k)
            finally:
                _sync()
                dt = time.perf_counter() - t0
                child = prof.stack.pop()
                prof.names.pop()
                prof.t[nm] = prof.t.get(nm, 0.0) + dt - child
                prof.n[nm] = prof.n.get(nm, 0) + 1
                if prof.stack:
                    prof.stack[-1] += dt

        run.__wrapped__ = fn
        return run

    def patch(self, obj, attr: str, name) -> None:
        if not hasattr(obj, attr):
            return
        old = getattr(obj, attr)
        raw = vars(obj).get(attr) if isinstance(obj, type) else None
        if isinstance(raw, staticmethod):  # a class's static method stays one (a plain function would be bound)
            setattr(obj, attr, staticmethod(self.wrap(old, name)))
            old = raw
        else:
            setattr(obj, attr, self.wrap(old, name))
        self.undo.append((obj, attr, old))

    def remove(self) -> None:
        for obj, attr, old in reversed(self.undo):
            setattr(obj, attr, old)
        self.undo = []

    def take(self) -> dict:
        out = {k: round(v, 4) for k, v in sorted(self.t.items(), key=lambda kv: -kv[1])}
        calls = dict(self.n)
        self.t, self.n = {}, {}
        return {"seconds": out, "calls": calls}


def kernel_summary(kp, wall: float, nth: int, out: str) -> None:
    """One window under torch.profiler: how much of its wall time the GPU was busy with kernels (the rest is the
    host launching them, or waiting), how many kernels it launched, and the kernels that took the most GPU time.
    Written next to `--out` as <out>.kernels_w<nth>.txt and one JSON line on stdout."""
    ev = [e for e in kp.events() if e.device_type is not None and str(e.device_type).endswith("CUDA")
          and not e.name.startswith("part:")]                             # (--kprof_parts: GPU ranges, not kernels)
    busy = sum(e.device_time for e in ev) / 1e6 if ev else 0.0       # μs → s (overlapping streams count twice)
    by: dict = {}
    for e in ev:
        n, t = by.get(e.name, (0, 0.0))
        by[e.name] = (n + 1, t + e.device_time / 1e6)
    top = sorted(by.items(), key=lambda kv: -kv[1][1])[:40]
    lines = [f"window {nth}: wall {wall:.3f} s, kernel time {busy:.3f} s ({busy / wall:.1%}), kernels {len(ev)}",
             f"{'seconds':>9} {'share':>6} {'calls':>8}  kernel"]
    lines += [f"{t:9.3f} {t / max(busy, 1e-9):6.1%} {n:8d}  {name[:150]}" for name, (n, t) in top]
    # where the card waits: the gaps between one kernel's end and the next one's start (one stream), by the pair of
    # kernels around them (a gap after a host wait shows as the kernel before it, then the first one launched after)
    # (several streams: the card is busy while any kernel runs, so a gap is measured from the latest end so far,
    # charged to the kernel that ended last)
    spans = sorted((e.time_range.start, e.time_range.end, e.name) for e in ev)
    gaps: dict = {}
    idle, union, end, last = 0.0, 0.0, None, ""
    for s1, e1, n1 in spans:
        if end is None:
            union += (e1 - s1) / 1e6
            end, last = e1, n1
            continue
        gp = (s1 - end) / 1e6                                             # μs → s
        if gp > 20e-6:
            idle += gp
            k = (last[:60], n1[:60])
            c_, t_ = gaps.get(k, (0, 0.0))
            gaps[k] = (c_ + 1, t_ + gp)
        union += max(0.0, (e1 - max(s1, end)) / 1e6)
        if e1 > end:
            end, last = e1, n1
    lines[0] += f"; the card busy {union:.3f} s ({union / wall:.1%}: kernels of several streams counted once)"
    lines += ["", f"gaps over 20 us with no kernel running: {idle:.3f} s in all; the largest by the kernels around them",
              f"{'seconds':>9} {'count':>8}  before -> after"]
    lines += [f"{t_:9.3f} {c_:8d}  {a_} -> {b_}" for (a_, b_), (c_, t_) in sorted(gaps.items(), key=lambda kv: -kv[1][1])[:40]]
    Path(out + f".kernels_w{nth}.txt").write_text("\n".join(lines) + "\n")
    print(json.dumps({"kernel_window": nth, "wall_s": round(wall, 3), "kernel_s": round(busy, 3),
                      "gpu_busy": round(busy / wall, 3), "kernels": len(ev),
                      "top": [[name[:80], n, round(t, 3)] for name, (n, t) in top[:12]]}), flush=True)


def line_summary(kp, nth: int, out: str) -> None:
    """The same window's GPU time by the source line of nn/ that launched it (`--kprof_stack`): each operator's own
    kernels, charged to the innermost frame in nn/ on its Python stack. Written as <out>.lines_w<nth>.txt."""
    by: dict = {}
    for e in kp.key_averages(group_by_stack_n=12):
        if e.device_type is not None and str(e.device_type).endswith("CUDA"):
            continue  # a kernel's own row: its time is its operator's
        t = getattr(e, "self_device_time_total", 0.0) or 0.0
        if t <= 0:
            continue
        frames = [f for f in (e.stack or []) if f.startswith("nn/") or "/nn/" in f]
        where = ("nn/" + frames[0].split("nn/", 1)[-1]) if frames else "(outside nn/): " + " < ".join(
            (e.stack or ["?"])[:2])
        n0, t0, ops = by.get(where, (0, 0.0, {}))
        ops[e.key] = ops.get(e.key, 0.0) + t / 1e6
        by[where] = (n0 + e.count, t0 + t / 1e6, ops)
    total = sum(v[1] for v in by.values())
    lines = [f"window {nth}: GPU time by source line (total {total:.3f} s)",
             f"{'seconds':>9} {'share':>6} {'calls':>8}  line: its top operators"]
    for where, (n, t, ops) in sorted(by.items(), key=lambda kv: -kv[1][1])[:60]:
        top = ", ".join(f"{k} {v:.3f}" for k, v in sorted(ops.items(), key=lambda kv: -kv[1])[:4])
        lines.append(f"{t:9.3f} {t / max(total, 1e-9):6.1%} {n:8d}  {where}: {top}")
    Path(out + f".lines_w{nth}.txt").write_text("\n".join(lines) + "\n")


def _kernel_stats():
    """The scan kernel's counts (queries, those needing the wider pool, those scanned again in fp32), if it ran."""
    import sys as _sys
    st_ = _sys.modules.get("nn.scan_triton")
    return dict(st_.STATS) if st_ is not None else None


def parts_summary(kp, nth: int, out: str) -> None:
    """The same window's GPU time by part of the chunks' read (`--kprof_parts`, nn/concept_tree.py `PROF_PARTS`): the
    kernels launched inside each named range, summed over the window's chunks and calls. Written as
    <out>.parts_w<nth>.txt."""
    rows = []
    for e in kp.key_averages():
        if not e.key.startswith("part:") or (e.device_type is not None and str(e.device_type).endswith("CUDA")):
            continue
        t = (getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0.0) or 0.0) / 1e6
        rows.append((t, e.count, e.key[5:], e.cpu_time_total / 1e6))
    rows.sort(key=lambda r: -r[0])
    total = sum(r[0] for r in rows)
    lines = [f"window {nth}: GPU time by part of the read (total {total:.3f} s)",
             f"{'seconds':>9} {'share':>6} {'calls':>8} {'host s':>8}  part"]
    lines += [f"{t:9.3f} {t / max(total, 1e-9):6.1%} {n:8d} {c:8.3f}  {k}" for t, n, k, c in rows]
    Path(out + f".parts_w{nth}.txt").write_text("\n".join(lines) + "\n")


def install_profile(prof: Prof) -> None:
    """Wrap the reading layer's parts (module attributes, looked up at call time by the code that uses them)."""
    import nn.concept_memory as cm
    import nn.concept_tree as ct
    import nn.exact_read as er
    import nn.incremental as inc
    import nn.perceiver_ar_lm as lm

    def under(op):  # a primitive, named after the section that called it
        return lambda p, a, k: f"{p.names[-1] if p.names else 'outside'} > {op}"

    def topk_name(p, a, k):
        big = a[0].shape[-1] > 8192
        return f"{p.names[-1] if p.names else 'outside'} > topk {'over every concept' if big else 'small'}"

    def einsum_name(p, a, k):
        return f"{p.names[-1] if p.names else 'outside'} > einsum {a[0]}"

    prof.patch(lm.Attention, "_concept_read", "reading layer (rest)")
    prof.patch(cm, "build_concepts", "concepts: statistics and one-hots")
    prof.patch(cm, "build_concepts_sliced", "concepts: statistics and one-hots")
    prof.patch(cm, "concept_labels", "concepts: grouping (k-means)")
    prof.patch(cm, "groups_from_spans", "concepts: member links")
    prof.patch(cm, "groups_from_spans_sliced", "concepts: member links")
    prof.patch(ct, "concept_labels", "tree: grouping (k-means)")
    prof.patch(ct, "build_tree", "tree: levels above the concepts")
    prof.patch(ct, "sparse_index", "tree: children and roots index")
    prof.patch(ct, "member_table", "re-rank: member table")
    prof.patch(ct, "member_best", "re-rank: best member token")
    prof.patch(ct, "tree_read_sparse", "top-down read (rest: gathers, masks)")
    prof.patch(ct, "tree_read_stream", "streamed dense read")
    prof.patch(ct, "tree_choice", "dense choice (table)")
    prof.patch(ct, "choose_chunk", "dense choice (chunk)")
    prof.patch(ct, "attend_tree", "dense read (attention over the table)")
    prof.patch(ct, "_mix", "read: softmax and weighted values")
    prof.patch(er, "counts", "open: member counts")
    prof.patch(er.ChoiceList, "opened", "open: opened positions")
    prof.patch(er.ChoiceList, "members", "open: member table")
    prof.patch(er, "doc_starts", "document starts")
    prof.patch(torch, "bmm", under("bmm (scan product)"))
    prof.patch(torch, "einsum", einsum_name)
    prof.patch(torch.Tensor, "topk", topk_name)
    prof.patch(inc.IncrementalDecoder, "_build_concepts", "decoder: block-end rebuild (rest)")
    prof.patch(inc.IncrementalDecoder, "_regroup", "decoder: regroup one block")
    prof.patch(inc.IncrementalDecoder, "_dense_plan", "decoder: dense plan")


def install_layer_profile(prof: Prof, model) -> None:
    """Each layer's attention and MLP as sections: the reading layer's attention (its read's parts are its
    children), the local layers' attention, every MLP. What is left of a forward is embeddings, norms, the loops'
    own arithmetic."""
    gi = int(model.config.global_layer_index)
    for b in model.layers:
        reading = b.attn.layer_idx == gi
        b.attn.forward = prof.wrap(b.attn.forward, "reading layer: projections, norms" if reading
                                   else "local layers: attention")
        if hasattr(b, "mlp"):
            b.mlp.forward = prof.wrap(b.mlp.forward, "layers: MLP")


def load(path: str, hub: bool, attn: str, think: int, dtype=torch.bfloat16):
    from transformers import AutoTokenizer

    if hub:
        from transformers import AutoModelForCausalLM

        kw = {"attn_backend": attn} if attn else {}
        local = os.path.isdir(path)
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, token=False, local_files_only=local)
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, token=False,
                                                     local_files_only=local, dtype=dtype, **kw)
    else:
        from nn.perceiver_ar_hub import PerceiverARForCausalLM
        from nn.perceiver_ar_lm import PerceiverARConfig

        tok = AutoTokenizer.from_pretrained(path)
        cfg = PerceiverARConfig.from_pretrained(path)
        if attn:
            cfg.attn_backend = attn
        cfg.attn_pad_multiple = 1
        cfg.use_liger = False
        model = PerceiverARForCausalLM.from_pretrained(path, config=cfg).to(dtype)
    model = model.cuda().eval()
    if think:
        model._think_rounds_override = think
    return model, tok


def run_length(model, mods, text: np.ndarray, qtext: np.ndarray, L: int, a, prof: Prof | None,
               res: dict | None = None) -> dict:
    """One document of L tokens: the first read, steps, questions. `mods`: the modules of the model's code (the
    repo's, or the 🤗 export's single file)."""
    Dec, Cache = mods.IncrementalDecoder, mods.PerceiverARCache
    dev = next(model.parameters()).device
    res = {} if res is None else res  # the caller's dict: what was measured before an error is kept
    res.update(length=L, params_M=round(sum(p.numel() for p in model.parameters()) / 1e6, 1))
    ids = torch.from_numpy(text[:L]).to(dev)[None]
    room = a.steps + a.questions_len + a.answer + 64
    S = -(-(L + room) // 256) * 256
    buf, doc = model._row(ids, None, S)
    W = model.lm_head.weight

    def new_decoder():
        dec = Dec(model)
        dec.sparse_from = int(a.sparse_from if a.sparse_from >= 0 else model.decode_sparse_from)
        dec.graphs = bool(model.decode_graphs) if a.graphs == "model" else a.graphs == "on"
        return dec

    dec = new_decoder()
    cache = Cache()
    if a.stream_from >= 0:
        cache.opts["stream_prefill_from"] = a.stream_from
    if a.window:
        cache.opts["stream_prefill_window"] = a.window
    if a.overlap >= 0:
        cache.opts["stream_prefill_overlap"] = a.overlap
    stream = model._stream_for(L, dec, cache)
    res.update(row=S, streamed=stream is not None, stream=stream, sparse_from=dec.sparse_from, graphs=dec.graphs,
               passes=None, top_down_steps=None)
    # every window's seconds (a streamed read calls the model's forward once per window)
    wins: list = []
    wprof: list = []
    hs = model.hidden_states

    def timed_forward(x, **k):
        _sync()
        nth = len(wins)
        kp = None
        if nth == a.kprof_window:  # one window under the kernel profiler (the GPU's own times, launches)
            from torch.profiler import ProfilerActivity, profile
            extra = {}
            if a.kprof_stack:  # without the verbose setting the events carry no Python frames
                extra["experimental_config"] = torch._C._profiler._ExperimentalConfig(verbose=True)
            kp = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=a.kprof_stack, **extra)
            if a.kprof_parts:
                import nn.concept_tree as ct_
                ct_.PROF_PARTS = True
            kp.__enter__()
        if nth == a.nsys_window:  # one window for nsys / ncu (--capture-range=cudaProfilerApi)
            torch.cuda.cudart().cudaProfilerStart()
        t0 = time.perf_counter()
        out = hs(x, **k)
        _sync()
        if nth == a.nsys_window:
            torch.cuda.cudart().cudaProfilerStop()
        if kp is not None:
            wall = time.perf_counter() - t0
            kp.__exit__(None, None, None)
            kernel_summary(kp, wall, nth, a.out)
            if a.kprof_stack:
                line_summary(kp, nth, a.out)
            if a.kprof_parts:
                ct_.PROF_PARTS = False
                parts_summary(kp, nth, a.out)
        wins.append((int(x.shape[1]), round(time.perf_counter() - t0, 3),
                     round(torch.cuda.max_memory_allocated() / 2**30, 2)))
        if prof is not None:  # the sections' seconds so far, after each window
            wprof.append({k: round(v, 3) for k, v in prof.t.items()})
        return out

    with torch.no_grad():
        # warm-up: the attention kernels compile per shape. A streamed read has two shapes (a full window, the last
        # one): a short streamed read with both (not a plain forward of a window: a model whose forward reads its
        # tree densely builds a mask there that the streamed read never needs, and at 64k tokens that mask's sort
        # over 72 key blocks compiles for many minutes); a single forward has one (read twice: the first is the
        # cold time)
        t0 = time.perf_counter()
        if stream is not None:
            w, o = stream
            grid, x0 = [], 0
            while x0 < L:
                lo = max(0, x0 - o)
                b = min(L, lo + w)
                grid.append((lo, b))
                x0 = b
            last = grid[-1][1] - grid[-1][0]
            Lw = L if len(grid) == 1 else (w + last - o if last != w else 2 * w - o)
            bw, dw = model._row(ids[:, :Lw], None, -(-(Lw + 64) // 256) * 256)
            d0 = new_decoder()
            d0.prefill(bw, dw, Lw, stream=stream)
            del d0, bw, dw
        else:
            d0 = new_decoder()
            d0.prefill(buf, doc, L)
            del d0
        _sync()
        res["warmup_s"] = round(time.perf_counter() - t0, 2)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_gb = torch.cuda.memory_allocated() / 2**30
        if prof is not None:
            prof.take()
            prof.on = True
        model.hidden_states = timed_forward
        try:
            _sync()
            t0 = time.perf_counter()
            h = dec.prefill(buf, doc, L, stream=stream)
            _sync()
            pre = time.perf_counter() - t0
        finally:
            del model.hidden_states
        if prof is not None:
            prof.on = False
            res["profile_prefill"] = prof.take()
            res["window_profile"] = wprof if stream is not None else None
        res.update(prefill_s=round(pre, 2), prefill_tok_per_s=round(L / pre, 1),
                   prefill_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   model_gb=round(base_gb, 2),
                   cache_gb=round(torch.cuda.memory_allocated() / 2**30 - base_gb, 2),
                   host_rss_gb=round(rss_gb(), 2), host_peak_rss_gb=round(peak_rss_gb(), 2),
                   passes=int(dec.passes), windows=wins if stream is not None else None)
        gi = dec.gi
        res["cache_bytes_per_token"] = round(sum(
            (dec.K[k].numel() * dec.K[k].element_size() + dec.V[k].numel() * dec.V[k].element_size())
            for k in dec.K if k[0] == gi) / S, 1)
        res["top_down_steps"] = bool(getattr(dec, "ts", None) and dec.ts[0] is not None and L + 1 >= dec.sparse_from)
        print(json.dumps({k: v for k, v in res.items() if k not in ("windows", "profile_prefill", "window_profile")}), flush=True)

        # the snapshot of the read document (before any step changes the state)
        snap = None
        if a.questions:
            try:
                torch.cuda.reset_peak_memory_stats()
                _sync()
                t0 = time.perf_counter()
                snap = dec.mark() if a.ask == "mark" else dec.snapshot()
                _sync()
                res.update(snapshot_s=round(time.perf_counter() - t0, 3),
                           snapshot_gb=round(torch.cuda.memory_allocated() / 2**30 - base_gb - res["cache_gb"], 2))
            except torch.OutOfMemoryError:
                snap = None
                res["snapshot_error"] = "out of memory"
                torch.cuda.empty_cache()

        # generated tokens, one step each
        blk = 512
        lg = F.linear(h, W)
        tok = lg.argmax(-1)
        kept = [lg[0].float().cpu()] if a.dump else None  # the logits of the read's end and of every step
        times, ends = [], []
        said = [int(tok[0])]
        if prof is not None:
            prof.on = True
        torch.cuda.reset_peak_memory_stats()
        for i in range(a.steps):
            t_pos = int(dec.t)
            _sync()
            t0 = time.perf_counter()
            h = dec.step(tok)
            lg = F.linear(h, W)
            tok = lg.argmax(-1)
            _sync()
            times.append(1e3 * (time.perf_counter() - t0))
            said.append(int(tok[0]))
            if kept is not None:
                kept.append(lg[0].float().cpu())
            if t_pos % blk == 0 and t_pos > L:
                ends.append(i)
        if prof is not None:
            prof.on = False
            res["profile_steps"] = prof.take()
        if kept is not None:
            torch.save(torch.stack(kept), f"{a.dump}_{L}.pt")
        skip = {0, 1, 2}
        for e in ends:
            skip |= {e, e + 1, e + 2}
        plain = sorted(t for i, t in enumerate(times) if i not in skip)
        res.update(step_ms_median=round(plain[len(plain) // 2], 2), step_ms_mean=round(sum(plain) / len(plain), 2),
                   step_ms_p90=round(plain[int(0.9 * len(plain))], 2),
                   tok_per_s=round(1e3 / plain[len(plain) // 2], 1),
                   first_steps_ms=[round(t, 1) for t in times[:3]],
                   block_end_ms=[round(times[e], 1) for e in ends],
                   after_block_end_ms=[round(times[e + 1], 1) for e in ends if e + 1 < len(times)],
                   steps_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   graph_captures=getattr(dec, "_g_caps", 0), graph_replays=getattr(dec, "_g_steps", 0),
                   graph_off=getattr(dec, "_graph_off", None), said=said[:a.steps + 1])
        print(json.dumps({k: res[k] for k in ("length", "step_ms_median", "tok_per_s", "first_steps_ms",
                                               "block_end_ms", "after_block_end_ms", "steps_peak_gb")}), flush=True)

        # follow-up questions: each from the document's snapshot
        if snap is not None:
            torch.cuda.reset_peak_memory_stats()

            def ask_all(**kw):
                qs = []
                for j in range(a.questions):
                    q = torch.from_numpy(qtext[j * a.questions_len:(j + 1) * a.questions_len]).to(dev)[None]
                    try:
                        _sync()
                        t0 = time.perf_counter()
                        ans = dec.ask(snap, q, a.answer, eos=-1, **kw)
                        _sync()
                        qs.append({"seconds": round(time.perf_counter() - t0, 2), "answer": ans[0].tolist()})
                    except torch.OutOfMemoryError:
                        qs.append({"error": "out of memory"})
                        torch.cuda.empty_cache()
                        break
                return qs

            qs = ask_all()  # the question's tokens one step each
            res.update(question_tokens=a.questions_len, answer_tokens=a.answer, ask=a.ask, feed_window=a.feed_window,
                       question_s=[x.get("seconds") for x in qs], question_answers=[x.get("answer") for x in qs])
            if a.feed_window:  # the same questions again, each written in one forward
                qw = ask_all(window=a.feed_window)
                res.update(question_window_s=[x.get("seconds") for x in qw],
                           question_window_answers=[x.get("answer") for x in qw],
                           question_window_same=[x.get("answer") == y.get("answer") for x, y in zip(qw, qs)])
            res["questions_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            print(json.dumps({k: res.get(k) for k in ("length", "snapshot_s", "snapshot_gb", "question_s",
                                                       "question_window_s", "question_window_same",
                                                       "questions_peak_gb")}), flush=True)
        del snap

        # the session on disk
        if a.session_dir and hasattr(dec, "save_session"):
            path = os.path.join(a.session_dir, f"session_{L}.pt")
            _sync()
            t0 = time.perf_counter()
            dec.save_session(path)
            _sync()
            save_s = time.perf_counter() - t0
            size = os.path.getsize(path)
            d2 = new_decoder()
            _sync()
            t0 = time.perf_counter()
            d2.load_session(path)
            _sync()
            load_s = time.perf_counter() - t0
            res.update(session_bytes=size, session_bytes_per_token=round(size / int(dec.t), 1),
                       session_save_s=round(save_s, 2), session_load_s=round(load_s, 2))
            os.remove(path)
            # the restored session writes what the kept one writes: 16 greedy tokens from the same token
            same, worst, ta, tb = True, 0.0, tok, tok
            for _ in range(16):
                la, lb = F.linear(dec.step(ta), W).float(), F.linear(d2.step(tb), W).float()
                worst = max(worst, float((la - lb).abs().max()))
                ta, tb = la.argmax(-1), lb.argmax(-1)
                same = same and bool(torch.equal(ta, tb))
            res.update(session_same_tokens=same, session_max_logit_diff=round(worst, 5))
            print(json.dumps({k: res[k] for k in ("length", "session_bytes_per_token", "session_save_s",
                                                   "session_load_s", "session_same_tokens",
                                                   "session_max_logit_diff")}), flush=True)
            del d2
    del dec
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="a checkpoint folder, a 🤗 export folder or (with --hub) a Hub repo id")
    ap.add_argument("--mix", required=True, type=Path)
    ap.add_argument("--sources", default="books,arxiv,doab,usgpo,hansard")
    ap.add_argument("--lengths", default="65456,262064,1049008")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--questions", type=int, default=3)
    ap.add_argument("--questions_len", type=int, default=512)
    ap.add_argument("--answer", type=int, default=64)
    ap.add_argument("--hub", action="store_true", help="load with AutoModelForCausalLM (trust_remote_code)")
    ap.add_argument("--fast_read", action="store_true",
                    help="nn/concept_tree.py FAST_READ: the five kernels, the scan sliced at 2^30, two read threads")
    ap.add_argument("--attn", default="flex")
    ap.add_argument("--think", type=int, default=0)
    ap.add_argument("--carry", type=int, default=-1, help="set_tree_carry(model, N) (0: off; -1: the model's own)")
    ap.add_argument("--sparse_from", type=int, default=-1)
    ap.add_argument("--stream_from", type=int, default=-1)
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--overlap", type=int, default=-1)
    ap.add_argument("--graphs", default="model", choices=["model", "on", "off"])
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--scan_kernel", default="", choices=["", "ieee", "tf32x3", "fp16"],
                    help="SCAN_KERNEL: the scan as one fused Triton kernel (fp16: with a proved choice)")
    ap.add_argument("--scan_kernel_pool", type=float, default=1.5)
    ap.add_argument("--member_kernel", action="store_true", help="MEMBER_KERNEL: the re-rank as one fused kernel")
    ap.add_argument("--gather_kernel", action="store_true", help="GATHER_KERNEL: the read's per-query gathers fused")
    ap.add_argument("--mix_kernel", action="store_true", help="MIX_KERNEL: the read's softmax with its parts kept apart")
    ap.add_argument("--open_kernel", action="store_true", help="OPEN_KERNEL: the opened tokens placed by one kernel")
    ap.add_argument("--kprof_stack", action="store_true", help="with --kprof_window: also the GPU time by source "
                    "line of nn/ (<out>.lines_w<N>.txt; the profiler's stacks slow the host)")
    ap.add_argument("--kprof_parts", action="store_true", help="with --kprof_window: also the GPU time by part of the "
                    "read (the window, each level's roots, the choice, the opened tokens, the mix; <out>.parts_w<N>.txt)")
    ap.add_argument("--kprof_window", type=int, default=-1, help="this window of the timed read (0 = first) under "
                    "torch.profiler: GPU busy share, kernel launches, the top kernels (<out>.kernels_w<N>.txt)")
    ap.add_argument("--nsys_window", type=int, default=-1, help="cudaProfilerStart/Stop around this window, for "
                    "nsys / ncu with --capture-range=cudaProfilerApi")
    ap.add_argument("--reuse", type=int, default=-1, help="set_stream_reuse: 1 keeps each block's grouping from "
                    "window to window, 0 groups the whole row every window (the first code); -1: the default")
    ap.add_argument("--scan", default="", choices=["", "fast", "first"], help="the scan of every concept: "
                    "SCAN_FAST on / off (default: the module's)")
    ap.add_argument("--scan_heads", type=int, default=-1)
    ap.add_argument("--scan_group", type=int, default=-1)
    ap.add_argument("--scan_passes", type=int, default=-1, help="only the first N passes scan (0: all; changes "
                    "the read)")
    ap.add_argument("--tree_scan", type=int, default=-1, help="0: no scan at all, 1: scan (changes the read)")
    ap.add_argument("--chunk_room", type=float, default=-1, help="CHUNK_ROOM: the share of the card's free memory a "
                    "chunk of queries may take (0: the fixed size, as first written)")
    ap.add_argument("--chunk_elems", type=int, default=-1, help="CHUNK_ELEMS (log2): the fixed size")
    ap.add_argument("--chunk_max", type=int, default=-1, help="CHUNK_MAX (log2): the size used when memory allows")
    ap.add_argument("--stream_times", action="store_true", help="the streamed read's time by part (joining the "
                    "memory, document starts, concepts, tree, the read's setup and its chunks), each part closed by "
                    "a wait for the card")
    ap.add_argument("--read_threads", type=int, default=-1, help="READ_THREADS: the top-down read's chunks on n "
                    "host threads, each on its own CUDA stream (the same result)")
    ap.add_argument("--scan_elems", type=int, default=-1, help="SCAN_ELEMS (log2; 0: the scan sliced with its chunk)")
    ap.add_argument("--scan_pre", type=int, default=-1, help="SCAN_PRE: half-precision products choose n x the "
                    "candidates, fp32 scores decide (0 off)")
    ap.add_argument("--ask", default="snapshot", choices=["snapshot", "mark"], help="questions start from a full "
                    "copy of the read document (snapshot) or from a mark (no copy)")
    ap.add_argument("--feed_window", type=int, default=0, help="the question is written in one forward with this "
                    "overlap (0: one step per token)")
    ap.add_argument("--session_dir", default="")
    ap.add_argument("--dump", default="", help="save the logits of the read's end and of every step to "
                    "<this>_<length>.pt (to compare two versions of the code)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"],
                    help="the model's precision (fp32: to compare two ways of computing the same thing without "
                         "bf16's rounding; the speeds are not the model's)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    model, tok = load(a.checkpoint, a.hub, a.attn, a.think,
                      torch.bfloat16 if a.dtype == "bf16" else torch.float32)
    mods = sys.modules[type(model).__module__]
    if a.hub:  # the export's single file holds everything
        ct = mods
    else:  # imported here: the model's code imports it at its first read, after these switches are set
        import nn.concept_tree as ct
    if a.fast_read:
        ct.set_fast_read(True)
    if a.carry >= 0:
        ct.set_tree_carry(model, a.carry)
    if a.reuse >= 0:
        ct.set_stream_reuse(model, bool(a.reuse))
    if a.scan:
        ct.SCAN_FAST = a.scan == "fast"
    if a.scan_heads >= 0:
        ct.SCAN_HEADS = a.scan_heads
    if a.scan_group >= 0:
        ct.SCAN_GROUP = a.scan_group
    if a.scan_pre >= 0:
        ct.SCAN_PRE = a.scan_pre
    if a.scan_kernel:
        ct.SCAN_KERNEL, ct.SCAN_KERNEL_POOL = a.scan_kernel, a.scan_kernel_pool
    if a.member_kernel:
        ct.MEMBER_KERNEL = True
    if a.gather_kernel:
        ct.GATHER_KERNEL = True
    if a.mix_kernel:
        ct.MIX_KERNEL = True
    if a.open_kernel:
        ct.OPEN_KERNEL = True
    if a.chunk_room >= 0:
        ct.CHUNK_ROOM = a.chunk_room
    if a.chunk_elems >= 0:
        ct.CHUNK_ELEMS = 1 << a.chunk_elems
    if a.chunk_max >= 0:
        ct.CHUNK_MAX = 1 << a.chunk_max
    if a.read_threads >= 0:
        ct.READ_THREADS = a.read_threads
    if a.stream_times:
        ct.STREAM_TIMES = {}
    if a.scan_elems >= 0:
        ct.SCAN_ELEMS = (1 << a.scan_elems) if a.scan_elems else 0
    if a.scan_passes >= 0:
        ct.set_scan_passes(model, a.scan_passes)
    if a.tree_scan >= 0:  # 0: no pass scans (the walk down alone chooses); 1: every reading pass scans
        for mod in model.modules():
            if isinstance(getattr(mod, "tree", None), dict):
                mod.tree["scan"] = bool(a.tree_scan)
    eot = int(model.config.eos_token_id if model.config.eos_token_id is not None else 0)
    lengths = [int(x) for x in a.lengths.split(",")]
    text = held_out_text(a.mix, a.sources.split(","), max(lengths), eot)
    qtext = held_out_text(a.mix, a.sources.split(","), a.questions * a.questions_len + 16, eot, skip=max(lengths) + 77)
    prof = None
    if a.profile:
        if a.hub:
            raise SystemExit("--profile wraps the repo's modules: not with --hub")
        prof = Prof()
        install_profile(prof)
        install_layer_profile(prof, model)
    for L in lengths:
        res = {}
        try:
            run_length(model, mods, text, qtext, L, a, prof, res)
        except torch.OutOfMemoryError as e:
            res.update(length=L, error="out of memory", where=str(e)[:200],
                       peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            torch.cuda.empty_cache()
        res.update(checkpoint=a.checkpoint, tag=a.tag, dtype=a.dtype, hub=a.hub, carry=a.carry, think=a.think or None,
                   reuse=a.reuse, scan=[getattr(ct, n, None) for n in ("SCAN_FAST", "SCAN_HEADS", "SCAN_GROUP",
                                                                         "SCAN_PRE")],
                   scan_stats=dict(getattr(ct, "SCAN_STATS", {})), scan_passes=a.scan_passes,
                   kernel_stats=_kernel_stats(),
                   stream_times=({k_: round(v_, 2) for k_, v_ in ct.STREAM_TIMES.items()}
                                 if getattr(ct, "STREAM_TIMES", None) is not None else None),
                   chunks=[getattr(ct, n, None) for n in ("CHUNK_ELEMS", "CHUNK_ROOM", "SCAN_ELEMS")]
                   + [ct.chunk_max(torch.device("cuda")) if torch.cuda.is_available() else ct.CHUNK_MAX,
                      ct.READ_THREADS, ct.CHUNK_BYTES],
                   tree_scan=a.tree_scan,
                   profile=a.profile, gpu=torch.cuda.get_device_name(0),
                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")
        print(f"done {L}: " + json.dumps({k: res.get(k) for k in ("prefill_s", "prefill_peak_gb", "tok_per_s",
                                                                 "error")}), flush=True)


if __name__ == "__main__":
    main()
