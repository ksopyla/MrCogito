"""Decode speed and memory on one GPU, the way a reader runs the model (2026-12-20, E42: consumer cards).

Loads a 🤗 export folder (scripts/export_hub_model.py) with `AutoModelForCausalLM.from_pretrained(...,
trust_remote_code=True)` and, per prompt length, times greedy `generate` twice on the same prompt: 1 new token (the
prefill: reading the prompt into the cache) and 1 + NEW tokens; the difference / NEW is the time per generated token
at that context. Prints one JSON line per length: prefill seconds, generated tokens per second, peak GPU memory.

  uv run python evaluation/bench_decode_speed.py EXPORT_DIR --lengths 1024,16384,65536,262144 --new 128 [--think 2]

The prompt is the tokenizer's encoding of repeated plain sentences (any text: speed does not depend on content).
`--think T` sets the thinking loop's passes for the run (E42 models; default: the model's own evaluation T).
"""
from __future__ import annotations

import argparse
import json
import time

import torch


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
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    kw = {"attn_backend": a.attn} if a.attn else {}
    tok = AutoTokenizer.from_pretrained(a.export_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.export_dir, trust_remote_code=True, local_files_only=True,
                                                 dtype=getattr(torch, a.dtype), **kw).cuda().eval()
    if a.think:
        model._think_rounds_override = a.think
    if a.sparse_from >= 0:
        model.decode_sparse_from = a.sparse_from
    n_params = sum(p.numel() for p in model.parameters())
    unit = tok("The quick brown fox jumps over the lazy dog near the old river bank. ")["input_ids"]
    for L in (int(x) for x in a.lengths.split(",")):
        ids = torch.tensor([(unit * (L // len(unit) + 1))[:L]], device="cuda")
        res = {"length": L, "params_M": round(n_params / 1e6, 1), "think": a.think or None,
               "sparse_from": getattr(model, "decode_sparse_from", None)}
        try:
            with torch.no_grad():  # untimed: the first call at a length compiles its attention kernels
                model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=2, min_new_tokens=2,
                               do_sample=False)
            times = {}
            for n in (1, 1 + a.new):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                with torch.no_grad():
                    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n,
                                         min_new_tokens=n, do_sample=False)
                torch.cuda.synchronize()
                times[n] = time.perf_counter() - t0
                assert out.shape[1] == L + n
            res.update({"prefill_s": round(times[1], 3),
                        "decode_tok_per_s": round(a.new / max(times[1 + a.new] - times[1], 1e-9), 1),
                        "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
        except torch.OutOfMemoryError:
            res["error"] = "out of memory"
            torch.cuda.empty_cache()
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
