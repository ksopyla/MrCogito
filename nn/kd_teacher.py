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
Ouro's modelling code comes from its Hub repository (trust_remote_code). Only code that was read may run: a repo
listed in REVIEWED_REMOTE_CODE is fetched at the commit that was read and its code files are checked against the
hashes taken then; a local folder runs its code only if its code files carry the hashes of a listed repo. Any other
teacher loads with trust_remote_code off (a plain transformers model). Ouro's code was read on 2026-12-24: plain
PyTorch and transformers, no network, process or file calls.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import torch

# repo -> the commit whose code was read, and the sha256 of each of its code files at that commit
REVIEWED_REMOTE_CODE = {
    "ByteDance/Ouro-1.4B": {
        "revision": "574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
        "files": {"modeling_ouro.py": "c5c68fbb368ce2909c257ae2afc50719be8c91539333d3295e19312c4316f413",
                  "configuration_ouro.py": "950443e32929047aa08d02abad2e1888bc1914b3db988d3d675f70787f65dafb"},
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_teacher_code(folder) -> bool:
    """Whether the teacher folder's own code may run. No code files: False (a plain model). Code files with the
    hashes of a reviewed repo, and a config whose auto_map names no other repo: True. Anything else: refused."""
    folder = Path(folder)
    code = {f.name for f in folder.glob("*.py")}
    if not code:
        return False
    cfg_path = folder / "config.json"
    auto_map = json.loads(cfg_path.read_text()).get("auto_map", {}) if cfg_path.exists() else {}
    refs = [v for v in auto_map.values() for v in (v if isinstance(v, list) else [v]) if v]
    if any("--" in r for r in refs):
        raise ValueError(f"{folder}: config.json auto_map loads code from another repo ({refs}); not allowed")
    for repo, spec in REVIEWED_REMOTE_CODE.items():
        if code == set(spec["files"]) and all(_sha256(folder / f) == h for f, h in spec["files"].items()):
            return True
    raise ValueError(f"{folder}: its model code ({', '.join(sorted(code))}) matches no reviewed teacher in "
                     f"nn/kd_teacher.py REVIEWED_REMOTE_CODE; read the code, then add its commit and hashes there")


def resolve_teacher(name_or_path: str) -> tuple[str, bool]:
    """(folder or Hub id to load, trust_remote_code). A reviewed repo is fetched at its reviewed commit."""
    if Path(name_or_path).is_dir():
        return str(name_or_path), check_teacher_code(name_or_path)
    spec = REVIEWED_REMOTE_CODE.get(name_or_path)
    if spec is None:
        return name_or_path, False
    from huggingface_hub import snapshot_download

    folder = snapshot_download(name_or_path, revision=spec["revision"])
    return folder, check_teacher_code(folder)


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
    m = AutoModelForCausalLM.from_pretrained(src, config=cfg, torch_dtype=dtype, trust_remote_code=trust)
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


def exit_index(n_exits: int, student_rounds: Optional[int], loop_matched: bool) -> int:
    """Which exit the student is pulled toward: the last one, or with `loop_matched` the exit after as many teacher
    passes as the student's thinking loop ran in this forward (capped at the last)."""
    if not loop_matched or not student_rounds:
        return n_exits - 1
    return min(int(student_rounds), n_exits) - 1
