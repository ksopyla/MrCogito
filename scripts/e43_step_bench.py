"""E43: time and memory of one training step of the base (dense read) or the graft (E41's tree read) at a row length,
on random tokens (the cost does not depend on the text): forward, loss, backward, AdamW step, gradient
checkpointing, bf16 autocast over fp32 weights (the trainer's setting). For the cost of the paid stage and to pick
the smoke test's row length.

  uv run python scripts/e43_step_bench.py --base allenai/olmicro-450m-base --read tree --lengths 16384,32768,65536 \
      --steps 3 --out Cache/e43/bench_450m_tree.json
A row of the graft draws its read per step (`--draws bounded,cut`): bounded = follow 16, cut = summaries only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="allenai/olmicro-450m-base")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--read", choices=["dense", "tree"], default="tree")
    ap.add_argument("--lengths", default="16384,32768,65536")
    ap.add_argument("--draws", default="bounded,cut", help="tree: the row reads to time (bounded / cut)")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--docs", type=int, default=1, help="documents packed per row (equal lengths)")
    ap.add_argument("--ce_block", type=int, default=4096)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from nn.olmicro import E41_READ, build_olmicro_graft

    rows = []
    draws = a.draws.split(",") if a.read == "tree" else ["dense"]
    for draw in draws:
        reader = None
        if a.read == "tree":
            mix = {"bounded": "0.0,1.0,0.0", "cut": "0.0,0.0,1.0"}[draw]
            reader = {**E41_READ, "tree_row_mix": mix, "tree_train_follow": 16}
        model = build_olmicro_graft(a.base, a.revision, read=a.read, reader=reader, dtype=torch.float32,
                                    attn_backend="flex", chunked_ce_block_size=a.ce_block).cuda()
        model.train()
        model.gradient_checkpointing_enable()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-7, betas=(0.9, 0.95), weight_decay=0.1)
        for S in [int(x) for x in a.lengths.split(",")]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            ids = torch.randint(10, 100000, (1, S), device="cuda")
            doc = (torch.arange(S, device="cuda")[None] * a.docs // S).long()
            times, err = [], None
            for _ in range(a.steps):
                try:
                    torch.cuda.synchronize()
                    t0 = time.time()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = model(ids, labels=ids, doc_ids=doc).loss
                    loss.backward()
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    times.append(time.time() - t0)
                except torch.cuda.OutOfMemoryError as e:
                    err = f"OOM: {str(e)[:160]}"
                    opt.zero_grad(set_to_none=True)
                    break
            best = min(times) if times else None
            row = {"base": a.base, "read": a.read, "draw": draw, "length": S, "docs": a.docs, "seconds": times,
                   "best_s": best, "tokens_per_s": (S / best) if best else None,
                   "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30, "error": err,
                   "gpu": torch.cuda.get_device_name(), "lean_slice": __import__("nn.olmicro").olmicro.LEAN_SLICE,
                   "offload": __import__("nn.olmicro").olmicro.OFFLOAD_BOUNDARIES}
            rows.append(row)
            print(json.dumps(row), flush=True)
            if err:
                break
        del model, opt
        torch.cuda.empty_cache()
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
