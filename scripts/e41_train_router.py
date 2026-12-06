"""E41 (2026-12-06): train the scan's routing keys of a frozen model against its own exact member mass.

The published model misses later digits of a planted number at 1M because the scan's estimate of a concept's
attention mass (its mean key) ranks the concept holding the digit in the thousands while the digit's own token ranks
near the top of the row. `nn/concept_router.py` gives each concept a learned routing key and bias from its member
keys; this script fits it, every model weight frozen: rows of training text (the long mix's train shards, document
marks dropped, as the planted-number test builds its rows), one forward each through the model's own read (top-down,
scan, re-rank as the checkpoint), and at every pass of the reading layer a KL from the exact member mass to the
router's estimate on sampled queries (`router_kl`). A share of the rows carries a planted number and its question;
their answer queries join the sample. The router chooses in the forward that trains it (the passes after the first
see what it opened).

  uv run python scripts/e41_train_router.py --checkpoint CK --data DIR --sources books,arxiv \\
      --lengths 65536,131072 --steps 600 --queries 64 --planted 0.5 --out router.pt

Writes {"config", "state"} to --out (and every --save_every steps), and a log line every --log_every steps: the KL,
and the share of the exact mass inside the 128 and 512 concepts the scan would choose, with the router and with the
mean keys (the checkpoint's own choice).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True, type=Path, help="a mix folder with <source>_train_*.bin (SmolLM2)")
    ap.add_argument("--sources", default="books,arxiv")
    ap.add_argument("--lengths", default="65536,131072", help="row lengths, one drawn per step")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--queries", type=int, default=64, help="uniform queries per pass of the reading layer")
    ap.add_argument("--planted", type=float, default=0.5, help="share of rows with a planted number")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--cap", type=int, default=16)
    ap.add_argument("--list_from", type=int, default=131072)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    from e41_long_needle import WORDS, planted
    from nn.concept_router import ConceptRouter, attach_router, reading_layers
    from nn.perceiver_ar_lm import PerceiverARLM

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    tok = AutoTokenizer.from_pretrained(a.checkpoint)
    model = PerceiverARLM.from_pretrained(a.checkpoint).to(a.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    eot = int(model.config.eos_token_id if model.config.eos_token_id is not None else 0)
    for mod in model.modules():
        if isinstance(getattr(mod, "tree", None), dict):
            mod.tree["sparse"] = True
    layers = reading_layers(model)
    router = attach_router(model, ConceptRouter(int(layers[0].dh), hidden=a.hidden, cap=a.cap))
    for m in layers:
        m.tree_router_train = True
        m.tree_router_queries = a.queries
    opt = torch.optim.AdamW(router.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))

    files = [f for s in a.sources.split(",") for f in sorted(glob.glob(str(a.data / f"{s}_train_*.bin")))]
    if not files:
        raise SystemExit(f"no train shards for {a.sources} under {a.data}")
    maps = [np.memmap(f, dtype=np.uint16, mode="r", offset=256 * 4) for f in files]
    lengths = [int(x) for x in a.lengths.split(",")]

    def text(n: int) -> list[int]:
        m = maps[rng.randrange(len(maps))]
        off = rng.randrange(0, max(m.size - 2 * n, 1))
        t = np.asarray(m[off:off + int(n * 1.05) + 1024]).astype(np.int64)
        t = t[t != eot]
        return t[:n].tolist()

    def enc(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    cfg = {"d": router.d, "hidden": a.hidden, "cap": a.cap}
    hist: dict = {}
    t0 = time.time()

    def save(step: int) -> None:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": cfg, "state": {k: v.detach().cpu() for k, v in router.state_dict().items()},
                    "step": step, "args": vars(a) | {"data": str(a.data)}}, a.out)

    for step in range(1, a.steps + 1):
        S = rng.choice(lengths)
        extra = None
        if rng.random() < a.planted:
            needle, ask, ans = (enc(t) for t in planted(rng, rng.choice(WORDS), "number"))
            body = S - 1 - len(needle) - len(ask) - len(ans)
            fill = text(body)
            at = rng.randrange(0, body)
            ids = [eot] + fill[:at] + needle + fill[at:] + ask + ans
            n = len(ans)
            extra = torch.arange(S - n - 1, S - 1)                    # the queries that predict the answer
        else:
            ids = [eot] + text(S - 1)
        x = torch.tensor(ids[:S], device=a.device)[None]
        for m in layers:
            m._router_out = []
            m.tree_router_extra = extra
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device.startswith("cuda")):
            with model.open_impl("list" if S >= a.list_from else None):
                model.hidden_states(x)
        outs = [r for m in layers for r in m._router_out]
        if not outs:
            continue
        loss = sum(r["loss"] for r in outs) / len(outs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
        opt.step()
        sched.step()
        for r in outs:
            for k, v in r.items():
                if k != "n":
                    hist.setdefault(k, []).append(float(v))
        if step % a.log_every == 0 or step == a.steps:
            row = {k: round(sum(v) / len(v), 4) for k, v in hist.items()}
            print(json.dumps({"step": step, "S": S, "min": round((time.time() - t0) / 60, 1), "g": round(float(router.g), 4),
                              **row}), flush=True)
            hist = {}
        if step % a.save_every == 0:
            save(step)
    save(a.steps)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
