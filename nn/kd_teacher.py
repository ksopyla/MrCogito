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
Ouro's code comes from its Hub repository (trust_remote_code); it was read before first use on 2026-12-24 (plain
PyTorch and transformers, no network, process or file calls).
"""
from __future__ import annotations

from typing import Optional

import torch


def load_kd_teacher(name_or_path: str, device, loops: int = 0, dtype=torch.bfloat16):
    """The frozen teacher: a Hub id or a local folder. `loops` > 0 sets a looped teacher's passes (Ouro's
    total_ut_steps); 0 keeps its own."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(name_or_path, trust_remote_code=True)
    if loops:
        if not hasattr(cfg, "total_ut_steps"):
            raise ValueError(f"kd_teacher_loops={loops}, but {name_or_path} is not a looped model (no total_ut_steps)")
        cfg.total_ut_steps = int(loops)
    m = AutoModelForCausalLM.from_pretrained(name_or_path, config=cfg, torch_dtype=dtype, trust_remote_code=True)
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
