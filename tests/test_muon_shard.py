"""Muon with the Newton-Schulz work split over processes (nn/muon.py `_shard`, 2026-12-21): the same parameters,
bit for bit, as every process computing every matrix. Two gloo processes on the CPU."""
from __future__ import annotations

import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _params():
    torch.manual_seed(0)
    return [torch.nn.Parameter(torch.randn(*s)) for s in ((64, 32), (32, 32), (16, 48), (48,), (7, 3), (40, 40))]


def _grads(step):
    g = torch.Generator().manual_seed(100 + step)
    return [torch.randn(*s, generator=g) for s in ((64, 32), (32, 32), (16, 48), (48,), (7, 3), (40, 40))]


def _run(shard: bool, steps: int = 3):
    from nn.muon import Muon

    ps = _params()
    opt = Muon(ps, lr=0.02, weight_decay=0.01, adamw_lr=1e-3)
    os.environ["MC_MUON_SHARD"] = "1" if shard else "0"
    for s in range(steps):
        for p, g in zip(ps, _grads(s)):
            p.grad = g.clone()
        opt.step()
    return [p.detach().clone() for p in ps]


def _worker(rank, world, init, out):
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    got = _run(shard=True)
    if rank == 0:
        torch.save(got, out)
    dist.barrier()
    dist.destroy_process_group()


def test_split_iteration_gives_the_same_parameters():
    ref = _run(shard=False)
    with tempfile.TemporaryDirectory() as d:
        init, out = f"file://{d}/rdv", f"{d}/out.pt"
        mp.spawn(_worker, args=(2, init, out), nprocs=2, join=True)
        got = torch.load(out)
    for a, b in zip(ref, got):
        assert torch.equal(a, b)
