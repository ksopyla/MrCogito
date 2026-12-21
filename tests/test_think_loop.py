"""E42 (2026-12-19): the thinking loop (the upper block run T times with tied weights, T drawn per training forward)
and the trained carry (each memory-loop pass reads the first n tokens every earlier pass opened, with gradient,
through a pass-indexed store that a recomputation replays). docs/experiments_specs/ahead/E42_plan.md section 7."""
from __future__ import annotations

import copy

import pytest
import torch

from nn.concept_tree import set_tree_carry, tree_read_sparse
from tests.test_concept_tree import SPARSE, TREE, _ids, _inputs, _model, _reads, _tree

DEEP = dict(stack_layers=6)                                       # 8 layers: memory loop [1, 3), thinking loop [4, 6)
THINK = dict(think_loop_layers=2, think_loop_rounds=3, think_loop_draw="uniform", think_loop_eval_rounds=2)


def _pair(scan=True, **kw):
    """A model with the thinking loop and the same model without it (same weights)."""
    base = {**TREE, **SPARSE, "tree_scan": scan, **DEEP, **kw}
    plain = _model(warm=True, **base)
    m = _model(warm=True, **base, **THINK)
    missing, unexpected = m.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and sorted(missing) == ["think_emb", "think_gate"]
    return m, plain


def test_the_loop_sits_where_the_config_says():
    m, _ = _pair()
    assert m.think_span == (4, 6) and m.config.global_layer_index == 1
    assert m.think_emb.shape == (4, m.config.hidden_size) and float(m.think_emb.abs().sum()) == 0
    with pytest.raises(ValueError):                               # the loop must stay above the memory loop
        _model(**{**TREE, **SPARSE, **DEEP, **THINK, "think_loop_start": 2})


def test_one_pass_is_the_plain_stack():
    """K4: T = 1 with zero-initialised pass embeddings and gate is the plain stack, in evaluation and in training."""
    m, plain = _pair()
    ids = _ids(S=224, B=2)
    with torch.no_grad():
        m._think_rounds_override = 1
        torch.testing.assert_close(m(ids).logits, plain(ids).logits, atol=0, rtol=0)
    m.train(), plain.train()
    lm, lp = m(ids, labels=ids).loss, plain(ids, labels=ids).loss
    assert abs(float(lm) - float(lp)) < 1e-6
    lm.backward()
    assert m.think_gate.grad is not None and float(m.think_gate.grad.abs().sum()) == 0   # in the graph (DDP), unused


@pytest.mark.parametrize("T", [2, 3])
def test_more_passes_change_the_result_and_train_the_loop(T):
    m, plain = _pair()
    ids = _ids(S=224, B=2)
    with torch.no_grad():
        m._think_rounds_override = T
        assert not torch.allclose(m(ids).logits, plain(ids).logits, atol=1e-4)
    m.train()
    with torch.no_grad():
        m.think_gate.normal_(0, 0.1)
    m(ids, labels=ids).loss.backward()
    assert float(m.think_emb.grad[:T].abs().sum()) > 0 and float(m.think_emb.grad[T:].abs().sum()) == 0
    assert float(m.think_gate.grad.abs().sum()) > 0


def test_the_draw_is_a_function_of_the_forward_count():
    m, _ = _pair()
    m.train()
    draws = []
    for step in range(1, 61):
        m._think_step = step
        draws.append(m._think_rounds())
    assert set(draws) == {1, 2, 3}
    m2 = copy.deepcopy(m)
    for step in range(1, 61):                                      # another card: the same sequence
        m2._think_step = step
        assert m2._think_rounds() == draws[step - 1]
    ids = _ids(S=96, B=1)
    m._think_step = 0
    m(ids, labels=ids)
    assert m._think_step == 1 and m._think_last == draws[0]
    m.eval()
    assert m._think_rounds() == 2                                  # think_loop_eval_rounds


def _loss_and_grads(m, ids, ckpt):
    m.train()
    m.zero_grad(set_to_none=True)
    m.gradient_checkpointing = ckpt
    m._think_step = 6                                              # the same draw both times
    loss = m(ids, labels=ids).loss
    loss.backward()
    g = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
    m.gradient_checkpointing = False
    return float(loss), g


@pytest.mark.parametrize("carry", [0, 8])
def test_checkpointing_changes_nothing(carry):
    """Layer checkpointing recomputes every block in the backward (the thinking block T times, the reading layer once
    per memory-loop pass): the loss and every gradient are those without it. With the trained carry the store is
    pass-indexed, so a recomputed pass reads what its forward read."""
    m, _ = _pair(tree_carry=carry)
    ids = _ids(S=224, B=2)
    l0, g0 = _loss_and_grads(m, ids, False)
    l1, g1 = _loss_and_grads(m, ids, True)
    assert abs(l0 - l1) < 1e-6
    assert g0.keys() == g1.keys()
    for n in g0:
        torch.testing.assert_close(g1[n], g0[n], atol=2e-5, rtol=1e-4, msg=n)


def test_the_trained_carry_is_the_test_time_carry_and_trains():
    """keep 0 is the model (K4); the configured carry reads what set_tree_carry reads on the same weights (forward);
    with gradients on it runs (the test-time carry refuses them) and differs from the model without it."""
    plain = _model(warm=True, **{**TREE, **SPARSE, "tree_scan": True, **DEEP})
    m = _model(warm=True, **{**TREE, **SPARSE, "tree_scan": True, **DEEP, "tree_carry": 8})
    m.load_state_dict(plain.state_dict())
    ids = _ids(S=592, B=1)
    with torch.no_grad():
        ref = plain.hidden_states(ids)
        set_tree_carry(plain, 8)
        tt = plain.hidden_states(ids)
        set_tree_carry(plain, 0)
        out = m.hidden_states(ids)
        set_tree_carry(m, 0)
        torch.testing.assert_close(m.hidden_states(ids), ref, atol=0, rtol=0)
        set_tree_carry(m, 8)
    torch.testing.assert_close(out, tt, atol=0, rtol=0)
    assert not torch.allclose(out, ref, atol=1e-4)
    m.train(), plain.train()
    lm, lp = m(ids, labels=ids).loss, plain(ids, labels=ids).loss
    lm.backward()
    assert abs(float(lm) - float(lp)) > 1e-6


def test_a_later_pass_does_not_change_an_earlier_pass_gradient():
    """The replay-safe store: pass 1's gradient is the same whether or not pass 2 ran (and wrote its picks) before
    pass 1's backward - the recomputation in the backward reads only the passes below it."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=31, docs=True)
    B, S = doc.shape
    tree = _tree(k, v, x, doc, sink)
    kw = dict(tree=tree, reads=_reads(tree, B, "two", 24), doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24,
              width=12, scan=True)
    g = torch.Generator().manual_seed(3)
    qs = [q + 0.7 * torch.randn(q.shape, generator=g) for _ in range(3)]

    def grads(run_third):
        store: dict = {}
        kk, vv = k.clone().requires_grad_(), v.clone().requires_grad_()
        with torch.no_grad():
            tree_read_sparse(qs[0], kk, vv, carry={"keep": 8, "store": store, "pass": 0}, **kw)
        out = tree_read_sparse(qs[1], kk, vv, carry={"keep": 8, "store": store, "pass": 1}, **kw)
        if run_third:
            with torch.no_grad():
                tree_read_sparse(qs[2], kk, vv, carry={"keep": 8, "store": store, "pass": 2}, **kw)
        out.square().sum().backward()
        return out.detach(), kk.grad, vv.grad

    o0, gk0, gv0 = grads(False)
    o1, gk1, gv1 = grads(True)
    torch.testing.assert_close(o1, o0, atol=0, rtol=0)
    torch.testing.assert_close(gk1, gk0, atol=0, rtol=0)
    torch.testing.assert_close(gv1, gv0, atol=0, rtol=0)
    store: dict = {}
    plain_k = k.clone().requires_grad_()
    tree_read_sparse(qs[1], plain_k, v, **kw).square().sum().backward()
    assert not torch.allclose(plain_k.grad, gk0, atol=1e-6)        # the carried places took a gradient


def test_cached_decoding_runs_the_thinking_loop():
    from nn.incremental import IncrementalDecoder

    m, _ = _pair()
    with torch.no_grad():
        m.think_gate.normal_(0, 0.2)
        m.think_emb.normal_(0, 0.2)
    ids = _ids(S=224, B=2)
    L0, S = 200, 224
    buf = torch.zeros(2, S, dtype=torch.long)
    buf[:, :L0] = ids[:, :L0]
    doc = torch.full((2, S), -1, dtype=torch.long)
    doc[:, :L0] = 0
    with torch.no_grad():
        for T in (1, 3):
            m._think_rounds_override = T
            dec = IncrementalDecoder(m)
            b, d = buf.clone(), doc.clone()
            dec.prefill(b.clone(), d.clone(), L0)
            for t in range(L0, S):
                h = dec.step(ids[:, t])
                b[:, t], d[:, t] = ids[:, t], 0
                ref = m.hidden_states(b, doc_ids=d)[:, t]
                h = h[:, -1] if h.dim() == 3 else h
                assert float((h - ref).abs().max()) < 2e-4, (T, t)


def test_layers_without_recomputation_change_nothing(monkeypatch):
    """E42 (2026-12-21) MC_CKPT_SKIP_LAYERS: the named single-pass layers keep their activations, the others recompute;
    the loss and gradients are those without checkpointing. Loop layers in the list are refused."""
    monkeypatch.setenv("MC_CKPT_SKIP_LAYERS", "0,3,6-7")         # outside the memory loop [1, 3) and thinking [4, 6)
    m, _ = _pair()
    assert m.ckpt_skip_layers == {0, 3, 6, 7}
    ids = _ids(S=224, B=2)
    l0, g0 = _loss_and_grads(m, ids, False)
    l1, g1 = _loss_and_grads(m, ids, True)
    assert abs(l0 - l1) < 1e-6 and g0.keys() == g1.keys()
    for n in g0:
        torch.testing.assert_close(g1[n], g0[n], atol=2e-5, rtol=1e-4, msg=n)
    monkeypatch.setenv("MC_CKPT_SKIP_LAYERS", "3-4")             # 4 is in the thinking loop
    with pytest.raises(ValueError):
        _pair()
