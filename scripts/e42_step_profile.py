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
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

TRUNK_SET = {"tree_row_mix": "1.0,0.0,0.0", "tree_sparse": "false", "tree_scan": "false", "tree_rerank": 0}


def build(size: str, arm: str, extra: dict, device: str, liger: bool = False):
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
    ma.attn_backend, ma.use_liger = "flex", bool(liger)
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
    # E42 speed sprint (2026-12-20), the trunk as it runs (arm e42: fused norm, T drawn 1-3, layer recomputation) at
    # 16 rows a pass, against compiled layers (whole local layers, or only the feed-forward and norms), Liger's fused
    # linear cross-entropy, 32 rows, and no recomputation. NAME -> (extra config, recompute, T, rows, compile, liger)
    sprint = {
        "b16": ({}, True, None, 16, None, False),
        "reg16": ({}, True, None, 16, "regional", False),
        "blk16": ({}, True, None, 16, "blocks", False),
        "blkg16": ({}, True, None, 16, "blocks_global", False),
        "blk16_lig": ({}, True, None, 16, "blocks", True),
        "blk32_lig": ({}, True, None, 32, "blocks", True),
        "blk16_lig_nockpt": ({}, False, None, 16, "blocks", True),
        "blk8_lig_nockpt": ({}, False, None, 8, "blocks", True),
        "lig16": ({}, True, None, 16, None, True),
        # 2026-12-21: no recomputation for the single-pass layers (MC_CKPT_SKIP_LAYERS; pre layers 0-3, plain 6-29,
        # coda 38-39; the memory loop's 4-5 and the thinking loop's 30-37 always recompute). _T3: the deepest step
        "sk20": ({}, True, None, 16, "blocks", True, "0-3,6-21"),
        "sk24": ({}, True, None, 16, "blocks", True, "0-3,6-25"),
        "sk28": ({}, True, None, 16, "blocks", True, "0-3,6-29"),
        "sk30": ({}, True, None, 16, "blocks", True, "0-3,6-29,38-39"),
        "blk16_lig_T3": ({}, True, 3, 16, "blocks", True),
        "sk20_T3": ({}, True, 3, 16, "blocks", True, "0-3,6-21"),
        "sk24_T3": ({}, True, 3, 16, "blocks", True, "0-3,6-25"),
        "sk28_T3": ({}, True, 3, 16, "blocks", True, "0-3,6-29"),
        "sk30_T3": ({}, True, 3, 16, "blocks", True, "0-3,6-29,38-39"),
        # small-card checks (24 GB): the same comparisons at 4 rows
        "b4": ({}, True, None, 4, None, False),
        "reg4": ({}, True, None, 4, "regional", False),
        "blk4": ({}, True, None, 4, "blocks", False),
    }
    res = {}
    for name in a.variants.split(","):
        skip = ""
        if name in sprint:
            extra, ckpt, T, micro, comp, liger, *rest = sprint[name]
            skip = rest[0] if rest else ""
        else:
            (extra, ckpt, T), comp, liger = variants[name], ("regional" if name == "regional" else None), False
            micro = 2 * a.micro if name.endswith("m16") else a.micro
        torch.manual_seed(0)
        os.environ["MC_CKPT_SKIP_LAYERS"] = skip   # read when the model is built
        model, vocab = build(a.size, a.arm, extra, dev, liger=liger)
        model.train()
        if comp == "regional":
            model.compile_regions()
        elif comp in ("blocks", "blocks_global"):
            model.compile_blocks(include_global=comp == "blocks_global")
        model._think_rounds_override = T
        g = torch.Generator(device=dev).manual_seed(1)   # the same rows for every variant (the first loss compares)
        ids = torch.randint(3, vocab, (micro, a.seq), device=dev, generator=g)
        torch.cuda.reset_peak_memory_stats()
        try:
            losses = []
            t_c = time.perf_counter()
            for _ in range(2):  # warm-up (flex attention, the grouping and any compiled layers compile here)
                losses.append(step(model, ids, ckpt))
                model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            warm = time.perf_counter() - t_c
            t0 = time.perf_counter()
            for _ in range(a.steps):
                step(model, ids, ckpt)
                model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        except torch.OutOfMemoryError as e:
            res[name] = {"error": "out of memory", "rows": micro, "detail": str(e)[:200]}
            print(name, json.dumps(res[name]), flush=True)
            del model
            torch.cuda.empty_cache()
            continue
        dt = (time.perf_counter() - t0) / a.steps
        res[name] = {"s_per_micro": dt, "tokens_per_s": micro * a.seq / dt, "rows": micro,
                     "peak_gb": torch.cuda.max_memory_allocated() / 2**30, "first_loss": losses[0],
                     "warmup_s": warm}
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
