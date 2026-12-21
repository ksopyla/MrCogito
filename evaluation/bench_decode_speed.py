"""Decode speed and memory on one GPU, the way a reader runs the model (2026-12-20, E42: consumer cards).

Loads a 🤗 export folder (scripts/export_hub_model.py) with `AutoModelForCausalLM.from_pretrained(...,
trust_remote_code=True)` and, per prompt length, times greedy `generate` twice on the same prompt: 1 new token (the
prefill: reading the prompt into the cache) and 1 + NEW tokens; the difference / NEW is the time per generated token
at that context. Prints one JSON line per length: prefill seconds, generated tokens per second, peak GPU memory.

  uv run python evaluation/bench_decode_speed.py EXPORT_DIR --lengths 1024,16384,65536,262144 --new 128 [--think 2]

The prompt is the tokenizer's encoding of repeated plain sentences (any text: speed does not depend on content).
`--think T` sets the thinking loop's passes for the run (E42 models; default: the model's own evaluation T).

`--graphs both` (2026-12-21) times the eager step and the CUDA-graph step (`decode_graphs`) one after the other and
compares their greedy tokens (the first differing position and the text around it).

`--profile N` (2026-12-21) also profiles N decode steps of the cached decoder at each length (torch.profiler, after
warm-up steps, no block end inside): per step the wall time, the CPU operators and GPU kernels launched, the GPU busy
time, and the reading layer's share (its per-token read, timed with synchronisation and counted in the profile).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F


def _profile(model, ids: torch.Tensor, steps: int, warm: int = 6) -> dict:
    """N greedy steps of the export's own `IncrementalDecoder` after a prefill of `ids` [1, L] (warm steps first):
    what one step costs and where."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile, record_function

    mod = sys.modules[type(model).__module__]
    dec = mod.IncrementalDecoder(model)
    dec.sparse_from = int(getattr(model, "decode_sparse_from", dec.sparse_from))
    if hasattr(dec, "graphs"):
        dec.graphs = bool(getattr(model, "decode_graphs", dec.graphs))
    L = ids.shape[1]
    S = -(-(L + warm + 2 * steps + 2) // 256) * 256
    buf, doc = model._row(ids, None, S)
    W = model.lm_head.weight
    reads = [n for n in ("_concept_read", "_lsa_read", "_living_read", "_notes_read", "_catalogue_read")
             if hasattr(dec, n)]
    acc = {"s": 0.0, "mode": "sync"}

    def wrap(name):
        orig = getattr(dec, name)

        def run(*a, **k):
            if acc["mode"] == "sync":
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = orig(*a, **k)
                torch.cuda.synchronize()
                acc["s"] += time.perf_counter() - t0
                return out
            with record_function("reading_layer_read"):
                return orig(*a, **k)
        setattr(dec, name, run)

    for n in reads:
        wrap(n)
    stream = model._stream_for(L, dec, mod.PerceiverARCache()) if hasattr(model, "_stream_for") else None
    with torch.no_grad():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        h = dec.prefill(buf, doc, L, stream=stream)  # as generate prefills (window by window from stream_prefill_from)
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        tok = F.linear(h, W).argmax(-1)
        firsts = []
        for _ in range(warm):  # the first step captures the graphs (graph step on)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            h = dec.step(tok)
            tok = F.linear(h, W).argmax(-1)
            torch.cuda.synchronize()
            firsts.append(round(1e3 * (time.perf_counter() - t0), 1))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):  # wall time with the reads synchronised (their share)
            h = dec.step(tok)
            tok = F.linear(h, W).argmax(-1)
        torch.cuda.synchronize()
        wall_sync = (time.perf_counter() - t0) / steps
        acc["mode"] = "plain"
        t0 = time.perf_counter()
        for _ in range(steps):  # plain wall time
            h = dec.step(tok)
            tok = F.linear(h, W).argmax(-1)
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) / steps
        acc["mode"] = "prof"
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(steps):
                h = dec.step(tok)
                tok = F.linear(h, W).argmax(-1)
            torch.cuda.synchronize()
    ev = prof.events()
    kern = [e for e in ev if e.device_type == DeviceType.CUDA and e.name != "reading_layer_read"]
    ops = [e for e in ev if e.device_type == DeviceType.CPU and e.name.startswith("aten::")
           and (e.cpu_parent is None or not e.cpu_parent.name.startswith("aten::"))]

    def below(e):
        out, todo = [], list(e.cpu_children)
        while todo:
            c = todo.pop()
            out.append(c)
            todo.extend(c.cpu_children)
        return out

    rk = rt = ro = 0
    for e in ev:
        if e.name == "reading_layer_read" and e.device_type == DeviceType.CPU:
            sub = below(e)
            rk += sum(len(c.kernels) for c in sub)
            rt += sum(k.duration for c in sub for k in c.kernels)
            ro += sum(1 for c in sub if c.name.startswith("aten::")
                      and (c.cpu_parent is None or not c.cpu_parent.name.startswith("aten::")))
    top = {}
    for e in kern:
        top[e.name[:60]] = top.get(e.name[:60], 0.0) + (e.time_range.end - e.time_range.start)
    return {"prefill_s": round(prefill_s, 2), "streamed": stream is not None,
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "first_steps_ms": firsts, "graph": getattr(dec, "_graph_off", None) or getattr(dec, "_g_caps", None),
            "step_ms": round(1e3 * wall, 2), "step_ms_reads_synced": round(1e3 * wall_sync, 2),
            "read_ms_synced": round(1e3 * acc["s"] / steps, 2),
            "kernels_per_step": round(len(kern) / steps, 1),
            "gpu_busy_ms": round(sum(e.time_range.end - e.time_range.start for e in kern) / 1e3 / steps, 2),
            "top_level_ops_per_step": round(len(ops) / steps, 1),
            "read_kernels_per_step": round(rk / steps, 1), "read_gpu_ms": round(rt / 1e3 / steps, 2),
            "read_ops_per_step": round(ro / steps, 1),
            "top_kernels_ms": {k: round(v / 1e3 / steps, 3)
                               for k, v in sorted(top.items(), key=lambda kv: -kv[1])[:8]}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("export_dir")
    ap.add_argument("--lengths", default="1024,16384,65536")
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--think", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--attn", default="", help="attn_backend override (flex for long prompts on CUDA)")
    ap.add_argument("--sparse_from", type=int, default=-1,
                    help="the decoder's per-token read: dense below this context, top-down from it (0: always "
                         "top-down; -1: the model's default)")
    ap.add_argument("--profile", type=int, default=0, help="also profile this many decode steps per length")
    ap.add_argument("--no_time", action="store_true", help="skip the generate timing (with --profile)")
    ap.add_argument("--text", default="", help="prompt text file (repeated to each length; default: one sentence)")
    ap.add_argument("--graphs", default="model", choices=["model", "on", "off", "both"],
                    help="CUDA-graph steps (decode_graphs): the model's default, on, off, or both (timed one after "
                         "the other, greedy tokens compared)")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList

    class _StopAt(StoppingCriteria):
        """Stops 🤗 generate once a row has `n` tokens (a 1-token call sized for the long one's row)."""

        def __init__(self, n: int):
            self.n = int(n)

        def __call__(self, input_ids, scores, **kw):
            return torch.full((input_ids.shape[0],), input_ids.shape[1] >= self.n, dtype=torch.bool,
                              device=input_ids.device)

    kw = {"attn_backend": a.attn} if a.attn else {}
    tok = AutoTokenizer.from_pretrained(a.export_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.export_dir, trust_remote_code=True, local_files_only=True,
                                                 dtype=getattr(torch, a.dtype), **kw).cuda().eval()
    if a.think:
        model._think_rounds_override = a.think
    if a.sparse_from >= 0:
        model.decode_sparse_from = a.sparse_from
    modes = {"model": [None], "on": [True], "off": [False], "both": [False, True]}[a.graphs]
    if a.graphs in ("on", "off"):
        model.decode_graphs = a.graphs == "on"
    n_params = sum(p.numel() for p in model.parameters())
    text = "The quick brown fox jumps over the lazy dog near the old river bank. "
    if a.text:  # any longer text: greedy continuations of real text have closer calls than a repeated sentence
        with open(a.text, encoding="utf-8") as f:
            text = f.read()
    unit = tok(text)["input_ids"]
    for L in (int(x) for x in a.lengths.split(",")):
        ids = torch.tensor([(unit * (L // len(unit) + 1))[:L]], device="cuda")
        res = {"length": L, "params_M": round(n_params / 1e6, 1), "think": a.think or None,
               "sparse_from": getattr(model, "decode_sparse_from", None)}
        try:
            if not a.no_time:
                outs = {}
                for g in modes:
                    if g is not None:
                        model.decode_graphs = g
                    sfx = "" if g is None else ("_graphs" if g else "_eager")
                    # every call sizes its row for 1 + NEW tokens (the row length is the prompt + max_new_tokens,
                    # rounded up), the 1-token call stopped after its first token: the two timed calls prefill the
                    # same row, and the untimed one before them compiles that row's attention kernels
                    with torch.no_grad():
                        model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=1 + a.new,
                                       min_new_tokens=1 + a.new, do_sample=False,
                                       stopping_criteria=StoppingCriteriaList([_StopAt(L + 2)]))
                    times = {}
                    for n in (1, 1 + a.new):
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        t0 = time.perf_counter()
                        with torch.no_grad():
                            gen = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=1 + a.new,
                                                 min_new_tokens=1 + a.new, do_sample=False,
                                                 return_dict_in_generate=True,
                                                 stopping_criteria=StoppingCriteriaList([_StopAt(L + n)]))
                        torch.cuda.synchronize()
                        times[n] = time.perf_counter() - t0
                        out = gen.sequences
                        assert out.shape[1] == L + n
                    outs[g] = out[0, L:].tolist()
                    dec = getattr(getattr(gen, "past_key_values", None), "dec", None)
                    if dec is not None and getattr(dec, "graphs", False):  # what the graph step did
                        res["graph_captures" + sfx] = getattr(dec, "_g_caps", 0)
                        res["graph_replays" + sfx] = getattr(dec, "_g_steps", 0)
                        if getattr(dec, "_graph_off", None):
                            res["graph_off" + sfx] = dec._graph_off
                    res.update({"prefill_s" + sfx: round(times[1], 3),
                                "decode_tok_per_s" + sfx: round(a.new / max(times[1 + a.new] - times[1], 1e-9), 1),
                                "peak_gb" + sfx: round(torch.cuda.max_memory_allocated() / 2**30, 2)})
                if len(outs) == 2:  # the greedy tokens of the two steps
                    x, y = outs[False], outs[True]
                    diff = [i for i, (u, v) in enumerate(zip(x, y)) if u != v]
                    res["same_tokens"] = not diff
                    if diff:
                        res["first_diff"] = diff[0]
                        res["tokens_eager"] = tok.decode(x[max(0, diff[0] - 4):diff[0] + 8])
                        res["tokens_graphs"] = tok.decode(y[max(0, diff[0] - 4):diff[0] + 8])
            if a.profile:
                res["profile"] = _profile(model, ids, a.profile)
        except torch.OutOfMemoryError:
            res["error"] = "out of memory"
            torch.cuda.empty_cache()
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
