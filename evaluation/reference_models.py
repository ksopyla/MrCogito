"""The list of models the comparison tier knows (`evaluation/reference_models.yaml`) and how each one is loaded.

One entry per model says how it must be run (precision, context, how an input starts, the environment) and what its
authors publish. `build_lm` turns an entry into an lm-evaluation-harness model: our checkpoints through our adapter,
everything else through the harness's stock `hf` model, so a reference is scored by the code its own numbers came from.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

sys.path.append(str(Path(__file__).resolve().parents[1]))

DEFAULT_LIST = Path(__file__).with_name("reference_models.yaml")
REQUIRED = ("hub_id", "kind", "params_m", "precision", "context", "start", "env", "licence", "gated",
            "training_tokens", "published")
PUBLISHED_REQUIRED = ("task", "shots", "value", "source", "read")
PRECISIONS = ("bfloat16", "float16", "float32")
STARTS = {"tokenizer_default": None, "bos": True, "none": False}


class ModelSkipped(Exception):
    """A model that cannot run here, with the reason to print."""


def load_list(path: Path = DEFAULT_LIST) -> dict:
    """The whole file, validated: {'harness', 'envs', 'models'} with the models in file order."""
    import yaml

    data = yaml.safe_load(Path(path).read_text())
    models, envs = data.get("models") or {}, data.get("envs") or {}
    if not models:
        raise ValueError(f"{path}: no models")
    for name, m in models.items():
        miss = [k for k in REQUIRED if k not in m]
        if miss:
            raise ValueError(f"{path}: {name} lacks {', '.join(miss)}")
        if m["precision"] not in PRECISIONS:
            raise ValueError(f"{path}: {name}: precision {m['precision']!r} (one of {PRECISIONS})")
        if m["start"] not in STARTS:
            raise ValueError(f"{path}: {name}: start {m['start']!r} (one of {tuple(STARTS)})")
        if m["env"] not in envs:
            raise ValueError(f"{path}: {name}: environment {m['env']!r} is not under `envs`")
        if m["kind"] not in ("base", "chat"):
            raise ValueError(f"{path}: {name}: kind {m['kind']!r} (base or chat)")
        for p in m["published"] or []:
            miss = [k for k in PUBLISHED_REQUIRED if k not in p]
            if miss:
                raise ValueError(f"{path}: {name}: a published number lacks {', '.join(miss)}: {p}")
        m["published"] = list(m["published"] or [])
        m["name"] = name
    return data


def load_models(path: Path = DEFAULT_LIST) -> dict:
    """{name: entry}: ours first, then the rest in file order."""
    models = load_list(path)["models"]
    return dict(sorted(models.items(), key=lambda kv: not kv[1].get("ours", False)))


def get_model(name: str, path: Path = DEFAULT_LIST) -> dict:
    models = load_models(path)
    if name not in models:
        raise KeyError(f"{name!r} is not in {Path(path).name}; it lists: {', '.join(models)}")
    return models[name]


def check_env(entry: dict, path: Path = DEFAULT_LIST) -> None:
    """Refuse, with the way out, when this interpreter is not the environment the model needs."""
    import transformers
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    env = load_list(path)["envs"][entry["env"]]
    spec = SpecifierSet(env["transformers"])
    have = Version(transformers.__version__)
    if not spec.contains(have, prereleases=True):
        raise ModelSkipped(
            f"{entry['name']}: needs the '{entry['env']}' environment (transformers {env['transformers']}); this "
            f"interpreter has transformers {have}. {' '.join(str(env.get('about', '')).split())}")


def local_snapshot(hub_id: str) -> Optional[str]:
    """The folder of a model already in this machine's Hub cache (None when it is not there)."""
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(hub_id, local_files_only=True, token=False)
    except Exception:
        return None


def build_lm(entry: dict, *, checkpoint: Optional[str] = None, device: str = "cuda", batch_size="auto",
             max_length: int = 2048, attn_backend: str = "sdpa", use_hf_token: bool = False,
             dtype: Optional[str] = None, models_file: Path = DEFAULT_LIST, cls=None):
    """An lm-eval model for a list entry. `checkpoint`: the local folder of one of ours. `cls`: another HFLM subclass
    for the stock path (the long-document scorer passes its own)."""
    check_env(entry, models_file)
    precision = dtype or entry["precision"]
    if entry.get("loader") == "perceiver_ar":
        if not checkpoint:
            raise ModelSkipped(f"{entry['name']}: one of ours; give its checkpoint folder with --checkpoint")
        import evaluation.lm_eval_perceiver_ar as adapter

        return (cls or adapter.PerceiverARLMEval)(
            pretrained=checkpoint, attn_backend=attn_backend, max_length=max_length, batch_size=batch_size,
            device=device, dtype=precision, add_bos_token=STARTS[entry["start"]])
    from lm_eval.models.huggingface import HFLM

    pretrained = checkpoint or entry["hub_id"]
    if entry.get("gated") and not use_hf_token and not checkpoint:
        local = local_snapshot(entry["hub_id"])
        if not local:
            raise ModelSkipped(
                f"{entry['name']}: skipped. {entry['hub_id']} is gated on the Hub (licence: {entry['licence']}), this "
                f"run has no token and the model is not in this machine's cache. Accept its licence on an account, "
                f"log in with a valid token and rerun with --use_hf_token.")
        pretrained = local               # the copy fetched earlier, read without contacting the Hub
    return (cls or HFLM)(
        pretrained=pretrained, max_length=max_length, batch_size=batch_size, device=device, dtype=precision,
        trust_remote_code=bool(entry.get("trust_remote_code", False)), add_bos_token=STARTS[entry["start"]])


def anonymous_hub(use_hf_token: bool) -> None:
    """Without --use_hf_token every Hub read is anonymous: a stored token that has expired makes even public
    downloads fail with 401. Must run before the first Hub import."""
    if not use_hf_token:
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
