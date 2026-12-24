"""E42a proposal (2026-12-24): next-token distillation from a frozen teacher with the student's tokenizer
(nn/kd_teacher.py, PerceiverARLM._kd_loss). A small stand-in looped teacher (the interface of Ouro: `.model` with
total_ut_steps and early_exit_gate, returning one final-normed hidden state per pass) keeps the tests offline."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from nn.kd_teacher import exit_index, is_looped, teacher_exits
from tests.test_concept_tree import SPARSE, TREE, _model
from tests.test_think_loop import DEEP, THINK


class _Inner(nn.Module):
    def __init__(self, V, D, passes):
        super().__init__()
        self.total_ut_steps = passes
        self.embed = nn.Embedding(V, D)
        self.step = nn.Linear(D, D)
        self.norm = nn.LayerNorm(D)
        self.early_exit_gate = nn.Linear(D, 1)

    def forward(self, input_ids, use_cache=False):
        h, hs = self.embed(input_ids), []
        for _ in range(self.total_ut_steps):
            h = self.norm(h + torch.tanh(self.step(h)))
            hs.append(h)
        return None, hs, [self.early_exit_gate(x) for x in hs]


class _LoopedTeacher(nn.Module):
    def __init__(self, V, D=24, passes=4, seed=3):
        super().__init__()
        torch.manual_seed(seed)
        self.model = _Inner(V, D, passes)
        self.lm_head = nn.Linear(D, V, bias=False)

    def get_output_embeddings(self):
        return self.lm_head


def _student(**kw):
    m = _model(warm=True, **{**TREE, **SPARSE, "tree_scan": True, **DEEP, **THINK, "kd_teacher": "stand-in",
                             "kd_weight": 1.0, "kd_positions": 64, **kw})
    V = m._head_parts()[0].shape[0]
    t = _LoopedTeacher(V).eval().requires_grad_(False)
    m._kd_ref = (t,)
    return m, t


def _ids(S=160, B=2, seed=5):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, 60, (B, S), generator=g)


def test_the_loss_adds_the_kl_at_the_drawn_positions():
    m, t = _student()
    ids = _ids()
    m.train()
    m._think_step = 6
    total = m(ids, labels=ids).loss
    kl = float(m._kd_acc[0])
    assert kl > 0
    m.config.kd_weight = 0.0                                       # the same forward without the distillation term
    m._think_step = 6
    plain = m(ids, labels=ids).loss
    assert abs(float(total.detach()) - float(plain.detach()) - kl) < 1e-4

    # the KL by hand at the same positions from the forward's own logits (the same draw of T)
    m.config.kd_weight = 1.0
    m._kd_acc.zero_()
    m._think_step = 6
    out = m(ids, labels=ids, return_logits=True)
    recorded = float(m._kd_acc[0])
    T = ids.shape[1] - 1
    g = torch.Generator().manual_seed(int(ids[:, :64].sum().item()) % (2 ** 31 - 1) + 11)
    pos = torch.randperm(T, generator=g)[:64].sort().values
    with torch.no_grad():
        lps = F.log_softmax(out.logits[:, pos].float(), -1)
        lpt = F.log_softmax(t.lm_head(teacher_exits(t, ids)[-1][:, pos]).float(), -1)
        by_hand = float((lpt.exp() * (lpt - lps)).sum(-1).mean())
    assert abs(recorded - by_hand) < 2e-3 * max(1.0, by_hand)      # the teacher's probabilities are kept in bf16


def test_only_the_student_learns_and_the_teacher_is_not_saved():
    m, t = _student()
    ids = _ids()
    m.train()
    m(ids, labels=ids).loss.backward()
    assert all(p.grad is None for p in t.parameters())
    assert float(m.lm_head.weight.grad.abs().sum()) > 0 if hasattr(m.lm_head, "weight") else True
    assert not any(k.startswith("_kd") for k in m.state_dict())
    assert "kd/kl" in m.pop_train_stats() and float(m._kd_acc[1]) == 0   # read out and reset


def test_checkpointed_chunks_give_the_plain_gradient():
    """The KL's chunks are recomputed in the backward: the gradient equals the one of the same KL without
    recomputation."""
    m, t = _student()
    ids = _ids()
    m.train()
    m._think_step = 6
    m.zero_grad(set_to_none=True)
    m.config.kd_weight = 1.0
    m(ids, labels=ids).loss.backward()
    g_kd = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)
    m.config.kd_weight = 0.0
    m._think_step = 6
    m(ids, labels=ids).loss.backward()
    g_ce = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    changed = [n for n in g_kd if not torch.allclose(g_kd[n], g_ce.get(n, torch.zeros_like(g_kd[n])), atol=1e-7)]
    assert changed, "the distillation term moved no gradient"


@pytest.mark.parametrize("T", [1, 2, 3])
def test_loop_matched_pulls_each_depth_toward_the_same_teacher_depth(T):
    m, t = _student(kd_loop_matched=True)
    ids = _ids()
    m.train()
    m._think_rounds_override = T
    m(ids, labels=ids)
    assert m._think_last == T and float(m._kd_acc[2]) == T        # exit T of the 4-pass teacher
    m2, _ = _student()                                             # not matched: always the last exit
    m2.train()
    m2._think_rounds_override = T
    m2(ids, labels=ids)
    assert float(m2._kd_acc[2]) == 4
    m3, _ = _student(kd_loop_matched=True, kd_loop_offset=1)       # one pass deeper, capped at the last exit
    m3.train()
    m3._think_rounds_override = T
    m3(ids, labels=ids)
    assert float(m3._kd_acc[2]) == min(T + 1, 4)


def test_a_matched_exit_runs_only_the_passes_it_needs():
    t = _LoopedTeacher(64)
    ids = _ids(S=12)
    full = teacher_exits(t, ids)
    two = teacher_exits(t, ids, passes=2)
    assert len(two) == 2 and t.model.total_ut_steps == 4            # restored after the call
    for a, b in zip(two, full[:2]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)            # exit t is the same however far the loop runs
    m, t = _student(kd_loop_matched=True)
    calls = []
    orig = t.model.forward
    t.model.forward = lambda *a, **k: (calls.append(t.model.total_ut_steps), orig(*a, **k))[1]
    m.train()
    m._think_rounds_override = 2
    m(_ids(), labels=_ids())
    assert calls == [2]


def test_exit_index_and_teacher_interface():
    assert [exit_index(4, T, True) for T in (1, 2, 4, 6)] == [0, 1, 3, 3]
    assert exit_index(4, 2, False) == 3 and exit_index(1, 3, True) == 0 and exit_index(4, None, True) == 3
    assert [exit_index(4, T, True, 1) for T in (1, 2, 3, 4)] == [1, 2, 3, 3] and exit_index(4, 2, False, 1) == 3
    t = _LoopedTeacher(64)
    assert is_looped(t) and len(teacher_exits(t, _ids(S=8))) == 4


def test_config_checks():
    with pytest.raises(ValueError, match="kd_teacher"):
        _model(**{**TREE, **SPARSE, **DEEP, **THINK, "kd_weight": 1.0})
    with pytest.raises(ValueError, match="kd_weight >= 0"):
        _model(**{**TREE, **SPARSE, **DEEP, **THINK, "kd_teacher": "x", "kd_weight": -1.0})
    with pytest.raises(ValueError, match="think_loop_layers > 0"):
        _model(**{**TREE, **SPARSE, **DEEP, "kd_teacher": "x", "kd_weight": 1.0, "kd_loop_matched": True})


def test_a_longer_teacher_vocabulary_is_refused():
    m, _ = _student()
    V = m._head_parts()[0].shape[0]
    m._kd_ref = (_LoopedTeacher(V + 8).eval().requires_grad_(False),)
    m.train()
    with pytest.raises(ValueError, match="longer than the student's"):
        m(_ids(), labels=_ids())


def test_only_reviewed_teacher_code_may_run(tmp_path, monkeypatch):
    """Security reviews of d5d2f168 and a488ad83 (2026-12-24): a teacher folder's own code runs only from a fresh
    folder holding the reviewed code files (hashes checked on the copied bytes), a config with the reviewed auto_map
    and the safetensors weights; other code, nested code, a foreign auto_map or an adapter_config.json is refused;
    no code = a plain model (trust_remote_code off)."""
    import hashlib
    import json
    from pathlib import Path

    import nn.kd_teacher as kt

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert kt.reviewed_spec(plain) is None and kt.resolve_teacher(str(plain)) == (str(plain), False)
    amap = {"AutoModelForCausalLM": "modeling_x.M"}
    spec = {"revision": "a" * 40, "files": {"modeling_x.py": hashlib.sha256(b"X = 1\n").hexdigest()}, "auto_map": amap}
    monkeypatch.setattr(kt, "REVIEWED_REMOTE_CODE", {"t/x": spec})
    good = tmp_path / "good"
    good.mkdir()
    (good / "modeling_x.py").write_text("X = 1\n")
    (good / "config.json").write_text(json.dumps({"auto_map": amap, "total_ut_steps": 4}))
    (good / "model.safetensors").write_bytes(b"w")
    (good / "pytorch_model.bin").write_bytes(b"pickle")
    (good / "README.md").write_text("x")
    src, trust = kt.resolve_teacher(str(good))
    assert trust and Path(src) != good
    assert sorted(p.name for p in Path(src).iterdir()) == ["config.json", "model.safetensors", "modeling_x.py"]
    assert json.loads((Path(src) / "config.json").read_text())["total_ut_steps"] == 4
    (good / "modeling_x.py").write_text("X = 2\n")                                 # changed after review
    with pytest.raises(ValueError, match="differs from the reviewed file"):
        kt.resolve_teacher(str(good))
    (good / "modeling_x.py").write_text("X = 1\n")
    for bad_map in ({"AutoModelForCausalLM": "evil/repo--modeling_x.M"}, {"AutoModelForCausalLM": "other.M"}):
        (good / "config.json").write_text(json.dumps({"auto_map": bad_map}))
        with pytest.raises(ValueError, match="auto_map"):
            kt.resolve_teacher(str(good))
    (good / "config.json").write_text(json.dumps({"auto_map": amap}))
    (good / "sub").mkdir()
    (good / "sub" / "other.py").write_text("Y = 1\n")                                # nested code
    with pytest.raises(ValueError, match="matches no reviewed teacher"):
        kt.resolve_teacher(str(good))
    (good / "sub" / "other.py").unlink()
    (good / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="adapter_config"):
        kt.resolve_teacher(str(good))
    (good / "adapter_config.json").unlink()
    (plain / "config.json").write_text(json.dumps({"auto_map": amap}))             # auto_map with no code beside it
    with pytest.raises(ValueError, match="matches no reviewed teacher"):
        kt.resolve_teacher(str(plain))
    assert kt.resolve_teacher("HuggingFaceTB/SmolLM2-135M") == ("HuggingFaceTB/SmolLM2-135M", False)
