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
    at every forward (two forwards agree); one pass has nothing to carry."""
    m = _model(warm=True, **{**TREE, **SPARSE, "tree_scan": scan})
    assert int(m.config.message_loop_rounds) >= 2
    ids = _ids(S=592, B=2)
    with torch.no_grad():
        ref = m.hidden_states(ids)
        set_tree_carry(m, 8)
        a = m.hidden_states(ids)
        b = m.hidden_states(ids)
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


@pytest.mark.parametrize("scan", [False, True])
def test_replace_reads_only_the_first_passes_places(scan):
    """"replace" (2026-12-09): the first `upto` passes read their own choice (the plain read) and fill the store;
    every later pass reads exactly the stored places (the earlier passes' opened tokens, each once), not its own."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=31, docs=True)
    B, S = doc.shape
    tree = _tree(k, v, x, doc, sink)
    kw = dict(tree=tree, reads=_reads(tree, B, "two", 24), doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24,
              width=12, scan=scan)
    g = torch.Generator().manual_seed(3)
    q2 = q + 0.7 * torch.randn(q.shape, generator=g)
    q3 = q + 0.7 * torch.randn(q.shape, generator=g)
    logs = []
    try:
        for qq in (q, q2, q3):
            ct.WATCH = _watch_all(S)
            tree_read_sparse(qq, k, v, **kw)
            logs.append(ct.WATCH["log"])
        for upto in (1, 2):
            store: dict = {}
            c = {"keep": 24, "store": store, "mode": "replace", "upto": upto}
            seen = []
            for i, qq in enumerate((q, q2, q3)):
                ct.WATCH = _watch_all(S)
                out = tree_read_sparse(qq, k, v, carry=c, **kw)
                seen.append(ct.WATCH["log"])
                ct.WATCH = None                                 # the plain reads below are not recorded
                if i < upto:                                    # a choosing pass: the plain read
                    torch.testing.assert_close(out, tree_read_sparse(qq, k, v, **kw), atol=0, rtol=0)
                else:
                    assert not torch.allclose(out, tree_read_sparse(qq, k, v, **kw), atol=1e-4)
            for j in range(len(seen[2])):
                own = [logs[p][j][1] for p in range(upto)]
                want = own[0] if upto == 1 else own[0] | own[1]
                assert torch.equal(seen[2][j][1], want)          # the third pass reads the choosing passes' places
                assert torch.equal(seen[2][j][2], want.sum(-1))
                if upto == 1:
                    assert torch.equal(seen[1][j][1], want)
    finally:
        ct.WATCH = None


def test_replace_switch_on_the_model():
    """With `upto` at the number of passes nothing is replaced (the model); with 2 the later passes read the first
    two passes' places: it differs from the model and from "add", two forwards agree, and window by window it
    agrees with the single forward."""
    m = _model(warm=True, **{**TREE, **SPARSE, "tree_scan": True})
    rounds = int(m.config.message_loop_rounds)
    ids = _ids(S=592, B=1)
    with torch.no_grad():
        ref = m.hidden_states(ids)
        set_tree_carry(m, 24, mode="replace", upto=rounds)
        torch.testing.assert_close(m.hidden_states(ids), ref, atol=0, rtol=0)
        set_tree_carry(m, 8)
        add = m.hidden_states(ids)
        set_tree_carry(m, 24, mode="replace", upto=min(2, rounds - 1))
        a = m.hidden_states(ids)
        b = m.hidden_states(ids)
        out = m.hidden_states_streamed(ids, window=128, overlap=64)
        set_tree_carry(m, 0)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert not torch.allclose(a, ref, atol=1e-4) and not torch.allclose(a, add, atol=1e-4)
    d = (out - a).abs()
    assert float((d > 3e-4).float().mean()) < 2e-3 and float(d.max()) < 0.05, (float(d.max()), int((d > 3e-4).sum()))
    with pytest.raises(ValueError):
        set_tree_carry(m, 8, mode="keep")


@pytest.mark.parametrize("scan", [False, True])
@pytest.mark.parametrize("mode", ["add", "replace"])
def test_cached_decoding_carries_as_the_forward(scan, mode):
    """The cached decoder (one query at a time) writes the forward's states with the carry: each memory-loop pass of a
    position reads the first `keep` tokens the earlier passes opened for it ("add"), or only those of the choosing
    passes ("replace"); the store is per position, as the forward's is per forward. The carry changes the states."""
    from nn.incremental import IncrementalDecoder

    from nn.perceiver_ar_lm import PerceiverARLM
    from tests.test_concept_memory import CONCEPT
    from tests.test_latent_memory import cfg

    torch.manual_seed(0)  # as `_model(warm=True)`, with three memory-loop passes
    m = PerceiverARLM(cfg(**{**CONCEPT, **TREE, **SPARSE, "tree_scan": scan, "message_loop_rounds": 3})).eval()
    for layer in m.layers:
        layer.attn.wo.weight.data.normal_(0, 0.2)
        layer.mlp.down.weight.data.normal_(0, 0.2)
    ids = _ids(S=224, B=2)
    L0, S = 200, 224
    buf = torch.zeros(2, S, dtype=torch.long)
    buf[:, :L0] = ids[:, :L0]
    doc = torch.full((2, S), -1, dtype=torch.long)
    doc[:, :L0] = 0
    with torch.no_grad():
        plain = m.hidden_states(ids)
        set_tree_carry(m, 4, mode=mode, upto=2)
        assert not torch.allclose(m.hidden_states(ids), plain, atol=1e-4)
        dec = IncrementalDecoder(m)
        dec.prefill(buf.clone(), doc.clone(), L0)
        for t in range(L0, S):
            h = dec.step(ids[:, t])
            buf[:, t], doc[:, t] = ids[:, t], 0
            ref = m.hidden_states(buf, doc_ids=doc)[:, t]
            assert float((h - ref).abs().max()) < 2e-4, t
        set_tree_carry(m, 0)
