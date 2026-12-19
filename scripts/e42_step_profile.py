"""E42 (2026-12-19): where a training step's time goes, on one GPU, no data needed (random token rows).

The 0.5B (m490d, arm e42, the trunk's read as normal) ran at 142k tokens/s on eight H100s - about 7 % of their bf16
peak, while the big matrix products of a step need about a fifth of its time. This times one optimizer-free step
(forward + backward, bf16 autocast as the trainer) for variants and prints the top kernels of a profiled step.

  uv run python scripts/e42_step_profile.py --size m490d --arm e42 --micro 8 --variants base,nockpt,T1,T3,noloop \
      --profile base --out results.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

TRUNK_SET = {"tree_row_mix": "1.0,0.0,0.0", "tree_sparse": "false", "tree_scan": "false", "tree_rerank": 0}


def build(size: str, arm: str, extra: dict, device: str):
    import run_e33n as r
    from training.concept_pretraining_args import ModelArguments
    from training.concept_pretraining_factories import _build_perceiver_ar_model

    args, _ = r.fit(arm, size)
    args.update(TRUNK_SET)
    args.update(extra)
    fields = set(ModelArguments.__dataclass_fields__)
    conv = {}
    for k, v in args.items():
        if k not in fields:
            continue
        if isinstance(v, str) and v.lower() in ("true", "false"):
            v = v.lower() == "true"
        conv[k] = v
    ma = ModelArguments(**conv)
    ma.attn_backend, ma.use_liger = "flex", False
    vocab = int(r.SIZES[size].get("vocab", r.VOCAB))
    tok = type("T", (), {"pad_token_id": 0, "bos_token_id": 0, "eos_token_id": 0, "__len__": lambda self: vocab})()
    model, _, _ = _build_perceiver_ar_model(tok, ma, SimpleNamespace(max_seq_length=4096, tokenizer_name="x"))
    return model.to(device), vocab


def step(model, ids, ckpt: bool):
    model.gradient_checkpointing = ckpt
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(ids, labels=ids).loss
    loss.backward()
    return float(loss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="m490d")
    ap.add_argument("--arm", default="e42")
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--variants", default="base,nockpt,T1,T3,noloop")
    ap.add_argument("--profile", default="base", help="variant to profile ('' = none)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = "cuda"
    variants = {
        "base": ({}, True, None),          # T drawn 1-3 per step as in training
        "nockpt": ({}, False, None),
        "T1": ({}, True, 1), "T2": ({}, True, 2), "T3": ({}, True, 3),
        "noloop": ({"think_loop_layers": 0}, True, None),
        "nomemloop": ({"think_loop_layers": 0, "message_loop_rounds": 1}, True, None),
        "notree": ({"think_loop_layers": 0, "concept_tree": "false"}, True, None),
        "regional": ({}, True, None),     # base with the feed-forward and norms compiled in place
        "normcast": ({"norm_cast_weight": "true"}, True, None),
        "normcast_m16": ({"norm_cast_weight": "true"}, True, None),   # twice the rows per pass
        "m16": ({}, True, None),
    }
    res = {}
    for name in a.variants.split(","):
        extra, ckpt, T = variants[name]
        torch.manual_seed(0)
        model, vocab = build(a.size, a.arm, extra, dev)
        model.train()
        if name == "regional":
            model.compile_regions()
        model._think_rounds_override = T
        micro = 2 * a.micro if name.endswith("m16") else a.micro
        ids = torch.randint(3, vocab, (micro, a.seq), device=dev)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(2):  # warm-up (flex attention and the grouping compile here)
            step(model, ids, ckpt)
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(a.steps):
            step(model, ids, ckpt)
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / a.steps
        res[name] = {"s_per_micro": dt, "tokens_per_s": micro * a.seq / dt, "rows": micro,
                     "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
        print(name, json.dumps(res[name]), flush=True)
        if name == a.profile:
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                step(model, ids, ckpt)
                torch.cuda.synchronize()
            tab = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
            print(tab, flush=True)
            res[name]["profile_top"] = tab
        del model
        torch.cuda.empty_cache()
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
