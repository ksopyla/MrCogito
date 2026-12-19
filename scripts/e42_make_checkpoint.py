"""E42: a local checkpoint folder of the base (dense read) or the untrained graft (tree read) from Ai2's weights, so
every evaluation script loads the base and the graft through the same code (nn/olmicro.py, `model_type`
olmicro_graft) and the same tokenizer files.

    uv run python scripts/e42_make_checkpoint.py --base allenai/olmicro-810m-base --read tree \
        --out Cache/e42/ckpt/810m_tree_step0 [--revision main] [--log_scale_ref 0]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="allenai/olmicro-810m-base")
    p.add_argument("--revision", default="main")
    p.add_argument("--read", choices=["dense", "tree"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--log_scale_ref", type=int, default=0)
    p.add_argument("--reader_json", default="", help="override E41_READ keys, e.g. '{\"tree_follow\": 16}'")
    a = p.parse_args()
    import torch
    from nn.olmicro import E41_READ, build_olmicro_graft, load_olmicro_tokenizer

    reader = {**E41_READ, **(json.loads(a.reader_json) if a.reader_json else {})} if a.read == "tree" else None
    model = build_olmicro_graft(a.base, a.revision, read=a.read, reader=reader, dtype=torch.bfloat16,
                                log_scale_ref=a.log_scale_ref)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok = load_olmicro_tokenizer(a.base, a.revision)
    tok.save_pretrained(out)
    print(json.dumps({"out": str(out), "read": a.read, "base": a.base, "revision": a.revision,
                      "params": sum(p.numel() for p in model.parameters())}))


if __name__ == "__main__":
    main()
