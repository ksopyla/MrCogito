"""E42 pre-flight P0: our PyTorch Olmicro (nn/olmicro.py, dense read) against Ai2's own Hugging Face code on the same
text. Ai2's code needs Transformers ≥ 5.12, our environment pins < 5, so the check runs in two processes:

    # 1. Ai2's code in a throwaway environment: logits of the text -> a .pt file
    uv run --no-project --with "transformers>=5.12,<5.16" --with torch==2.11.0 --with safetensors \
        --with huggingface_hub --with tokenizers python scripts/e42_check_olmicro.py hf --repo allenai/olmicro-450m-base \
        --out Cache/e42/p0_hf_450m.pt [--tokens 1024] [--device cpu]
    # 2. ours, in the project environment, compared with it
    uv run python scripts/e42_check_olmicro.py ours --repo allenai/olmicro-450m-base --ref Cache/e42/p0_hf_450m.pt

The text is fixed (a public-domain passage repeated with variations, `TEXT`), so both sides see the same ids. Pass marks
(spec, P0): next-token loss within 1e-3 nats and top-1 agreement ≥ 99.5 %. Prints one JSON line.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

TEXT = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of "
    "a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, "
    "this truth is so well fixed in the minds of the surrounding families, that he is considered the rightful "
    "property of some one or other of their daughters. The year was 1813 and the number 4,827,193 was written on "
    "the first page of the ledger, beside a list of names: Bennet, Lucas, Long, Bingley, Darcy and Collins. "
)


def _ids(tok, n: int) -> list[int]:
    ids: list[int] = []
    i = 0
    while len(ids) < n:
        ids += tok(TEXT.replace("1813", str(1813 + i)), add_special_tokens=False)["input_ids"]
        i += 1
    return ids[:n]


def side_hf(a) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.repo, revision=a.revision, token=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.repo, revision=a.revision, token=False, trust_remote_code=True,
                                                 dtype=getattr(torch, a.dtype)).to(a.device).eval()
    ids = _ids(tok, a.tokens)
    x = torch.tensor([ids], device=a.device)
    t0 = time.time()
    with torch.no_grad():
        logits = model(input_ids=x).logits.float().cpu()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": ids, "logits": logits, "repo": a.repo, "revision": a.revision, "dtype": a.dtype,
                "seconds": time.time() - t0}, a.out)
    print(json.dumps({"side": "hf", "tokens": len(ids), "seconds": round(time.time() - t0, 2), "out": a.out}))


def side_ours(a) -> None:
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from nn.olmicro import build_olmicro_graft

    ref = torch.load(a.ref, weights_only=True)
    model = build_olmicro_graft(a.repo, a.revision, read="dense", dtype=getattr(torch, ref["dtype"]),
                                attn_backend="sdpa").to(a.device).eval()
    x = torch.tensor([ref["ids"]], device=a.device)
    t0 = time.time()
    with torch.no_grad():
        logits = model(input_ids=x).logits.float().cpu()
    hf = ref["logits"]
    tgt = x[0, 1:].cpu()
    nll_o = float(F.cross_entropy(logits[0, :-1], tgt))
    nll_h = float(F.cross_entropy(hf[0, :-1], tgt))
    top1 = float((logits[0].argmax(-1) == hf[0].argmax(-1)).float().mean())
    rep = {"side": "ours", "repo": a.repo, "revision": a.revision, "dtype": ref["dtype"], "tokens": len(ref["ids"]),
           "loss_ours": round(nll_o, 6), "loss_hf": round(nll_h, 6), "loss_diff": round(abs(nll_o - nll_h), 6),
           "top1_agree": round(top1, 5), "max_abs_logit_diff": round(float((logits - hf).abs().max()), 5),
           "seconds": round(time.time() - t0, 2)}
    rep["pass"] = rep["loss_diff"] <= 1e-3 and top1 >= 0.995
    print(json.dumps(rep))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("side", choices=["hf", "ours"])
    p.add_argument("--repo", default="allenai/olmicro-450m-base")
    p.add_argument("--revision", default="main")
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--out", default="Cache/e42/p0_hf.pt")
    p.add_argument("--ref", default="Cache/e42/p0_hf.pt")
    a = p.parse_args()
    side_hf(a) if a.side == "hf" else side_ours(a)


if __name__ == "__main__":
    main()
