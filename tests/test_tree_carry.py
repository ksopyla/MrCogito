"""nn/concept_tree.py set_tree_carry / tree_read_sparse `carry` (test time, 2026-12-08): the later passes of a looped
reading layer also read the tokens the earlier passes of the same forward opened first."""
from __future__ import annotations

import pytest
import torch

import nn.concept_tree as ct
from evaluation.streamed_generate import StreamedPrefix, grid_starts
from nn.concept_tree import set_tree_carry, tree_read_sparse
from tests.test_concept_tree import SPARSE, TREE, _ids, _inputs, _model, _reads, _tree


def _watch_all(S: int) -> dict:
    return {"q0": 0, "pos": torch.arange(S), "log": []}


@pytest.mark.parametrize("scan", [False, True])
def test_a_pass_with_the_same_queries_adds_nothing_and_new_queries_keep_the_old_places(scan):
    """Two passes through one store. The same queries again open the same tokens: every carried one is a duplicate,
    and the read is the plain read. Other queries read their own opened tokens plus the first pass's (all of them,
    with `keep` at the cap): their opened set holds the first pass's, and it is no read the plain one gives."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=31, docs=True)
    B, S = doc.shape
    tree = _tree(k, v, x, doc, sink)
    kw = dict(tree=tree, reads=_reads(tree, B, "two", 24), doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24,
              width=12, scan=scan)
    plain = tree_read_sparse(q, k, v, **kw)
    store: dict = {}
    first = tree_read_sparse(q, k, v, carry={"keep": 24, "store": store}, **kw)
    torch.testing.assert_close(first, plain, atol=0, rtol=0)                              # nothing carried yet
    assert store
    again = tree_read_sparse(q, k, v, carry={"keep": 24, "store": dict(store)}, **kw)
    torch.testing.assert_close(again, plain, atol=1e-6, rtol=1e-6)
    q2 = q + 0.7 * torch.randn(q.shape, generator=torch.Generator().manual_seed(3))
    try:
        ct.WATCH = _watch_all(S)
        tree_read_sparse(q, k, v, **kw)
        own1 = ct.WATCH["log"]
        ct.WATCH = _watch_all(S)
        tree_read_sparse(q2, k, v, **kw)
        own2 = ct.WATCH["log"]
        ct.WATCH = _watch_all(S)
        out2 = tree_read_sparse(q2, k, v, carry={"keep": 24, "store": dict(store)}, **kw)
        both = ct.WATCH["log"]
    finally:
        ct.WATCH = None
    assert len(both) == len(own1) == len(own2) > 0
    grew = 0
    for (qa, h1, n1), (qb, h2, n2), (qc, hb, nb) in zip(own1, own2, both):
        assert torch.equal(qa, qb) and torch.equal(qa, qc)
        assert torch.equal(hb, h1 | h2)                       # this pass's tokens and the first pass's, each once
        assert torch.equal(nb, (h1 | h2).sum(-1))
        grew += int((hb & ~h2).sum())
    assert grew > 0
    assert not torch.allclose(out2, tree_read_sparse(q2, k, v, **kw), atol=1e-4)
    # a query still reads nothing after it: later values do not reach earlier queries
    for t in (200, 400):
        v2 = v.clone()
        v2[:, t:] += 5.0
        o = tree_read_sparse(q2, k, v2, carry={"keep": 24, "store": dict(store)}, **kw)
        assert float((o - out2)[:, :t].abs().max()) < 1e-4


def test_the_carry_refuses_gradients():
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=31, docs=True)
    tree = _tree(k, v, x, doc, sink)
    kw = dict(tree=tree, reads=_reads(tree, doc.shape[0], "two", 24), doc=doc, ds=ds, n_sinks=2, key_valid=None,
              top_k=24, width=12, scan=True)
    with pytest.raises(ValueError):
        tree_read_sparse(q.clone().requires_grad_(), k, v, carry={"keep": 8, "store": {}}, **kw)


@pytest.mark.parametrize("scan", [False, True])
def test_the_model_switch(scan):
    """Off is the model; on, a looped model's later passes read more and the result changes; the store is emptied
    at every forward (two forwards agree); one pass has nothing to carry; the cached decoder refuses it."""
    from nn.incremental import IncrementalDecoder

    m = _model(warm=True, **{**TREE, **SPARSE, "tree_scan": scan})
    assert int(m.config.message_loop_rounds) >= 2
    ids = _ids(S=592, B=2)
    with torch.no_grad():
        ref = m.hidden_states(ids)
        set_tree_carry(m, 8)
        a = m.hidden_states(ids)
        b = m.hidden_states(ids)
        with pytest.raises(NotImplementedError):
            IncrementalDecoder(m)
        set_tree_carry(m, 0)
        torch.testing.assert_close(m.hidden_states(ids), ref, atol=0, rtol=0)
        assert m._tree_carry_stores is None
        m._loop_rounds_override = 1
        one = m.hidden_states(ids)
        set_tree_carry(m, 8)
        torch.testing.assert_close(m.hidden_states(ids), one, atol=0, rtol=0)
        set_tree_carry(m, 0)
        m._loop_rounds_override = None
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert not torch.allclose(a, ref, atol=1e-4)


@pytest.mark.parametrize("scan", [False, True])
@pytest.mark.parametrize("window,overlap", [(128, 64), (160, 96)])
def test_streamed_reading_carries_as_the_single_forward(window, overlap, scan):
    """Window by window the passes carry per window's forward, and each query chooses as in the single forward, so
    the states agree with the single forward's under the carry (to the streamed read's own near-tie tolerance), and
    the last window read again (StreamedPrefix) is hidden_states_streamed's tail."""
    m = _model(warm=True, **{**TREE, **SPARSE, "tree_scan": scan})
    ids = _ids(S=592, B=1)
    S = ids.shape[1]
    with torch.no_grad():
        set_tree_carry(m, 8)
        ref = m.hidden_states(ids)
        out = m.hidden_states_streamed(ids, window=window, overlap=overlap)
        d = (out - ref).abs()
        assert float((d > 3e-4).float().mean()) < 2e-3 and float(d.max()) < 0.05, (float(d.max()), int((d > 3e-4).sum()))
        upto = grid_starts(S, window, overlap)[-1]
        tail = m.hidden_states_streamed(ids, window=window, overlap=overlap, keep_last=S - upto)
        pre = StreamedPrefix(m, ids, upto, window=window, overlap=overlap)
        torch.testing.assert_close(pre.states(ids[:, pre.lo:])[:, upto - pre.lo:], tail, atol=1e-5, rtol=1e-5)
        set_tree_carry(m, 0)
