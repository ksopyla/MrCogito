"""E42: load an `olmicro_graft` checkpoint folder (nn/olmicro.py: the base with its dense read, or the graft with
E41's tree read) for the evaluation scripts. `is_graft(folder)` tells the scripts which loader to use."""
from __future__ import annotations

import json
from pathlib import Path

import torch


def is_graft(path: str) -> bool:
    cfg = Path(path) / "config.json"
    return cfg.exists() and json.loads(cfg.read_text()).get("model_type") == "olmicro_graft"


def load_graft_for_eval(path: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                        attn_backend: str | None = None, log_scale_ref: int | None = None):
    from nn.olmicro import OlmicroGraftLM

    kw = {}
    if attn_backend is not None:
        kw["attn_backend"] = attn_backend
    if log_scale_ref is not None:
        kw["log_scale_ref"] = int(log_scale_ref)
    model = OlmicroGraftLM.from_pretrained(path, torch_dtype=dtype, **kw)
    return model.to(device).eval()
