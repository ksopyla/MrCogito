"""All-reduce bandwidth between the cards of a (multi-node) torchrun job (E42, 2026-12-20): is two nodes over TCP
fast enough for the 0.5B's data parallelism? A step all-reduces its gradients once (≈ 1.96 GB in float32, 0.98 GB
in bf16 for 490M weights).

  torchrun --nnodes 2 --node_rank R --master_addr A --master_port 29500 --nproc_per_node 8 scripts/nccl_bench.py

Prints, on rank 0, the time and bus bandwidth (NCCL's convention: 2 (n-1)/n x size / time) of each size and dtype.
"""
from __future__ import annotations

import json
import os
import time

import torch
import torch.distributed as dist


def main() -> None:
    dist.init_process_group("nccl")
    rank, n = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    out = {"world": n, "results": []}
    for dtype, numel in ((torch.float32, 490_000_000), (torch.bfloat16, 490_000_000), (torch.float32, 50_000_000)):
        x = torch.ones(numel, dtype=dtype, device="cuda")
        for _ in range(3):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        reps = 10
        t0 = time.perf_counter()
        for _ in range(reps):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / reps
        gb = numel * x.element_size() / 1e9
        out["results"].append({"dtype": str(dtype), "GB": round(gb, 3), "s": round(dt, 4),
                               "busbw_GBps": round(2 * (n - 1) / n * gb / dt, 2)})
        del x
    if rank == 0:
        print("NCCL_BENCH " + json.dumps(out), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
