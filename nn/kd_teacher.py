"""A frozen teacher for next-token distillation (E42a proposal, 2026-12-24).

The student (nn/perceiver_ar_lm.py, `kd_weight` > 0) pulls its next-token distribution toward a teacher's at
`kd_positions` positions per row. The teacher must use the student's tokenizer: ids are passed as they are, and the
two output vocabularies are compared entry by entry. The intended teacher is ByteDance's Ouro-1.4B
(https://huggingface.co/ByteDance/Ouro-1.4B, Apache-2.0, arXiv 2510.25741): its vocabulary is SmolLM2's, the same
49,152 entries and merges (only ids 3 and 4 are renamed <think> / </think>; checked 2026-12-24), and it is a looped
model, a 24-layer stack run `total_ut_steps` times, with the language-model head applied after every pass.

`teacher_exits` returns one final-normed hidden state per exit: one per loop pass for Ouro, the last hidden state
for any other causal LM. With `kd_loop_matched` the student's thinking loop, run T times in a training forward, is
pulled toward the teacher's exit after T passes (the last exit when T is larger): each depth of the student imitates
the same depth of the teacher, so early passes are not asked to match the teacher's full depth (the capacity gap of
Mirzadeh et al., arXiv 1902.03393, and Busbridge et al., arXiv 2502.08606).

The teacher is loaded once per process on the student's device, in bfloat16, in evaluation mode, with no gradient,
and kept outside the student's module tree, so it is neither trained nor saved with the student's checkpoints.
Ouro's modelling code comes from its Hub repository (trust_remote_code). Only code that was read may run. A repo
listed in REVIEWED_REMOTE_CODE is fetched at the commit that was read; a local folder must hold exactly a listed
repo's code files. Either way the teacher is loaded from a fresh folder holding only: those code files, copied and
then checked against the hashes taken at review; config.json, whose auto_map must equal the reviewed one; and the
safetensors weights. Nothing else in the source folder (an adapter_config.json, other code, nested files, pickled
weights) can reach the loader. Any other teacher loads with trust_remote_code off and safetensors only. Ouro's code
was read on 2026-12-24: plain PyTorch and transformers, no network, process or file calls.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Optional

import torch

# repo -> the commit whose code was read, the sha256 of each code file at that commit, and its config's auto_map
REVIEWED_REMOTE_CODE = {
    "ByteDance/Ouro-1.4B": {
        "revision": "574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
        "files": {"modeling_ouro.py": "c5c68fbb368ce2909c257ae2afc50719be8c91539333d3295e19312c4316f413",
                  "configuration_ouro.py": "950443e32929047aa08d02abad2e1888bc1914b3db988d3d675f70787f65dafb"},
        "auto_map": {"AutoConfig": "configuration_ouro.OuroConfig", "AutoModel": "modeling_ouro.OuroModel",
                     "AutoModelForCausalLM": "modeling_ouro.OuroForCausalLM"},
    },
}
_WEIGHT_FILES = ("*.safetensors", "model.safetensors.index.json", "generation_config.json")


def reviewed_spec(folder) -> Optional[dict]:
    """The REVIEWED_REMOTE_CODE entry whose code files the folder holds (names only; hashes are checked on copy),
    None for a folder with no code (a plain model). Code of no reviewed repo, an adapter_config.json or a config
    auto_map for a folder without reviewed code is refused."""
    folder = Path(folder)
    if (folder / "adapter_config.json").exists():
        raise ValueError(f"{folder}: adapter_config.json would redirect the loader; not allowed for a teacher")
    code = {str(f.relative_to(folder)) for f in folder.rglob("*.py")}
    cfg_path = folder / "config.json"
    auto_map = json.loads(cfg_path.read_text()).get("auto_map") if cfg_path.exists() else None
    if not code and not auto_map:
        return None
    for spec in REVIEWED_REMOTE_CODE.values():
        if code == set(spec["files"]):
            return spec
    raise ValueError(f"{folder}: its model code ({', '.join(sorted(code)) or 'an auto_map'}) matches no reviewed "
                     f"teacher in nn/kd_teacher.py REVIEWED_REMOTE_CODE; read the code, then add its commit, hashes "
                     f"and auto_map there")


def clean_teacher_dir(folder, spec: dict) -> str:
    """A fresh folder with only the reviewed code (copied, then hashed: the bytes checked are the bytes loaded),
    config.json (its auto_map must equal the reviewed one) and the safetensors weights (linked)."""
    folder = Path(folder)
    out = Path(tempfile.mkdtemp(prefix="kd_teacher_"))
    for name, digest in spec["files"].items():
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{folder / name}: differs from the reviewed file (sha256 {digest[:12]}...)")
        (out / name).write_bytes(data)
    cfg = json.loads((folder / "config.json").read_text())
    if cfg.get("auto_map") != spec["auto_map"]:
        raise ValueError(f"{folder}: config.json auto_map {cfg.get('auto_map')} is not the reviewed {spec['auto_map']}")
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    for pattern in _WEIGHT_FILES:
        for w in folder.glob(pattern):
            (out / w.name).symlink_to(w.resolve())
    return str(out)


def resolve_teacher(name_or_path: str) -> tuple[str, bool]:
    """(folder or Hub id to load, trust_remote_code)."""
    if Path(name_or_path).is_dir():
        spec = reviewed_spec(name_or_path)
        return (clean_teacher_dir(name_or_path, spec), True) if spec else (str(name_or_path), False)
    spec = REVIEWED_REMOTE_CODE.get(name_or_path)
    if spec is None:
        return name_or_path, False
    from huggingface_hub import snapshot_download

    folder = snapshot_download(name_or_path, revision=spec["revision"])
    if reviewed_spec(folder) is not spec:
        raise ValueError(f"{name_or_path}@{spec['revision']}: its code files are not the reviewed ones")
    return clean_teacher_dir(folder, spec), True


def load_kd_teacher(name_or_path: str, device, loops: int = 0, dtype=torch.bfloat16):
    """The frozen teacher: a Hub id or a local folder. `loops` > 0 sets a looped teacher's passes (Ouro's
    total_ut_steps); 0 keeps its own."""
    from transformers import AutoConfig, AutoModelForCausalLM

    src, trust = resolve_teacher(name_or_path)
    cfg = AutoConfig.from_pretrained(src, trust_remote_code=trust)
    if loops:
        if not hasattr(cfg, "total_ut_steps"):
            raise ValueError(f"kd_teacher_loops={loops}, but {name_or_path} is not a looped model (no total_ut_steps)")
        cfg.total_ut_steps = int(loops)
    m = AutoModelForCausalLM.from_pretrained(src, config=cfg, torch_dtype=dtype, trust_remote_code=trust,
                                             use_safetensors=True)
    return m.to(device).eval().requires_grad_(False)


def is_looped(teacher) -> bool:
    inner = getattr(teacher, "model", None)
    return inner is not None and hasattr(inner, "total_ut_steps") and hasattr(inner, "early_exit_gate")


def teacher_passes(teacher) -> int:
    """Exits a full forward of the teacher gives: its loop passes, 1 for a plain causal LM."""
    return int(teacher.model.total_ut_steps) if is_looped(teacher) else 1


@torch.no_grad()
def teacher_exits(teacher, input_ids: torch.Tensor, passes: Optional[int] = None) -> list[torch.Tensor]:
    """[B, S, D_teacher] final-normed hidden states, one per exit (in loop order for a looped teacher). `passes`
    runs a looped teacher only that far: the exit after pass t depends on the first t passes alone, so a student
    forward of T passes, matched to exit T, needs T teacher passes, not all of them."""
    if is_looped(teacher):
        inner = teacher.model
        full = int(inner.total_ut_steps)
        inner.total_ut_steps = max(1, min(int(passes or full), full))
        try:
            _, hidden, _ = inner(input_ids=input_ids, use_cache=False)
        finally:
            inner.total_ut_steps = full
        return list(hidden)
    out = teacher(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    return [out.hidden_states[-1]]


def exit_index(n_exits: int, student_rounds: Optional[int], loop_matched: bool, offset: int = 0) -> int:
    """Which exit the student is pulled toward: the last one, or with `loop_matched` the exit after T + `offset`
    teacher passes when the student's thinking loop ran T passes in this forward (capped at the last). An offset of 1
    suits E42's student: its one pass is already 40 layers and beats Ouro's first exit (24 layers) on text
    (cross-entropy 1.98 against 2.68 nats a token on web text, 1.14 against 1.31 on worked sums; Odra 2026-12-24),
    so T = 1, 2, 3 are pulled toward exits 2, 3, 4."""
    if not loop_matched or not student_rounds:
        return n_exits - 1
    return max(0, min(int(student_rounds) + int(offset), n_exits) - 1)
