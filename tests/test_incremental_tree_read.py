"""The cached decoder's top-down tree read (nn/incremental.py `IncrementalDecoder._tree_read`, 2026-12-20).

For a tree model read top-down (`tree_sparse`, a bound by a node's own estimate at every level) the decoder reads one
query through the forward's own `tree_read_sparse` (at q_offset t), gathering only the keys and values the query
reads, instead of masks and gathers over every earlier position. What must hold, per written token:
  * its hidden state is the dense per-token read's (the decoder's earlier path, still used for other reads and when a
    probe's trace is armed) to float rounding, for the read, wide summaries, the scan with and without the re-rank,
    the reasoner with token updates, the trained carry (add / replace) and the thinking loop;
  * and the forward's over the same row (tree_span, which only the top-down read has, against the forward alone).
"""
from __future__ import annotations

import collections

import pytest
import torch

import nn.incremental as inc
from nn.concept_tree import set_tree_carry
from nn.incremental import IncrementalDecoder
from nn.perceiver_ar_lm import PerceiverARLM
from tests.test_concept_memory import CONCEPT
from tests.test_concept_tree import REASON, SPARSE, TREE, WIDE, _ids, _warm_writer
from tests.test_latent_memory import cfg

DEEP_THINK = dict(stack_layers=6, think_loop_layers=2, think_loop_rounds=3, think_loop_draw="uniform",
                  think_loop_eval_rounds=2)
CASES = {
    "read": {},
    "wide": WIDE,
    "scan": {"tree_scan": True},
    "rerank": {"tree_scan": True, "tree_rerank": 16},
    "reasoner": {**REASON, "tree_token_update": True},
    "carry": {"tree_scan": True, "tree_rerank": 16, "tree_carry": 4},
    "replace": {"tree_carry": 4, "tree_carry_mode": "replace", "tree_carry_upto": 1},
    "think": {"tree_scan": True, "tree_rerank": 16, "tree_carry": 8, **DEEP_THINK},
}


def _model(rounds: int = 3, **kw) -> PerceiverARLM:
    torch.manual_seed(0)
    m = PerceiverARLM(cfg(**{**CONCEPT, **TREE, **SPARSE, "message_loop_rounds": rounds, **kw})).eval()
    for layer in m.layers:
        layer.attn.wo.weight.data.normal_(0, 0.2)
        layer.mlp.down.weight.data.normal_(0, 0.2)
    att = m.layers[m.config.global_layer_index].attn
    rs = att.tree_reasoner
    if rs is not None:  # nonzero corrections and plan
        for lin in (rs.out_k, rs.out_v, rs.out_k1, rs.out_v1, rs.plan):
            if lin is not None:
                lin.weight.data.normal_(0, 0.2)
    if att.tree_writer is not None:
        _warm_writer(m)
    if m.think_gate is not None:
        with torch.no_grad():
            m.think_gate.normal_(0, 0.2)
            m.think_emb.normal_(0, 0.2)
    return m


def _row(L0: int, S: int, B: int = 2):
    ids = _ids(S=S, B=B)
    buf = torch.zeros(B, S, dtype=torch.long)
    buf[:, :L0] = ids[:, :L0]
    doc = torch.full((B, S), -1, dtype=torch.long)
    doc[:, :L0] = 0
    return ids, buf, doc


@pytest.mark.parametrize("case", list(CASES))
def test_the_top_down_decoder_read_is_the_dense_one_and_the_forward(case, monkeypatch):
    """Two decoders over the same answer, one reading each query top-down, one through the dense per-token read (a
    no-op trace routes it there): equal states at every token (the answer crosses three block ends of 16), both the
    forward's, and the top-down read is the one taken."""
    m = _model(**CASES[case])
    L0, S = 200, 248
    ids, buf, doc = _row(L0, S)
    calls = collections.Counter()
    sparse_read = inc.IncrementalDecoder._tree_read

    def counted(self, *a, **k):
        calls[id(self)] += 1
        return sparse_read(self, *a, **k)

    monkeypatch.setattr(inc.IncrementalDecoder, "_tree_read", counted)
    with torch.no_grad():
        top, dense = IncrementalDecoder(m), IncrementalDecoder(m)
        top.sparse_from = 0                                              # top-down at every length
        dense.trace = lambda *a: None
        top.prefill(buf.clone(), doc.clone(), L0)
        dense.prefill(buf.clone(), doc.clone(), L0)
        for t in range(L0, S):
            a, b = top.step(ids[:, t]), dense.step(ids[:, t])
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5, msg=f"t={t}")
            buf[:, t], doc[:, t] = ids[:, t], 0
            if t % 8 == 0 or t == S - 1:
                ref = m.hidden_states(buf, doc_ids=doc)[:, t]
                assert float((a - ref).abs().max()) < 2e-4, t
    passes = int(m.config.message_loop_rounds)
    assert calls[id(top)] == (S - L0) * passes and calls[id(dense)] == 0


@pytest.mark.parametrize("scan", [False, True])
def test_spans_after_opened_tokens_decode_as_the_forward(scan):
    """tree_span (an opened token brings the tokens after it) exists only in the top-down read: the decoder now reads
    it there, and its states are the forward's; a probe's trace (the dense read, which has no spans) is refused."""
    m = _model(rounds=2, tree_scan=scan, tree_span=2)
    L0, S = 200, 232
    ids, buf, doc = _row(L0, S)
    with torch.no_grad():
        dec = IncrementalDecoder(m)
        dec.sparse_from = 0
        dec.prefill(buf.clone(), doc.clone(), L0)
        for t in range(L0, S):
            h = dec.step(ids[:, t])
            buf[:, t], doc[:, t] = ids[:, t], 0
            ref = m.hidden_states(buf, doc_ids=doc)[:, t]
            assert float((h - ref).abs().max()) < 2e-4, t
        probe = IncrementalDecoder(m)
        probe.sparse_from = 0
        probe.trace = lambda *a: None
        probe.prefill(buf.clone(), doc.clone(), L0)
        with pytest.raises(NotImplementedError):
            probe.step(ids[:, L0])


def test_the_test_time_carry_decodes_as_the_forward():
    """set_tree_carry (test time) on a model trained without the carry: the decoder reads the store it sets."""
    m = _model(rounds=3, tree_scan=True)
    L0, S = 200, 224
    ids, buf, doc = _row(L0, S)
    with torch.no_grad():
        set_tree_carry(m, 6)
        dec = IncrementalDecoder(m)
        dec.prefill(buf.clone(), doc.clone(), L0)
        for t in range(L0, S):
            h = dec.step(ids[:, t])
            buf[:, t], doc[:, t] = ids[:, t], 0
            ref = m.hidden_states(buf, doc_ids=doc)[:, t]
            assert float((h - ref).abs().max()) < 2e-4, t
        set_tree_carry(m, 0)


@pytest.mark.parametrize("case", ["carry", "think", "replace"])
def test_the_read_switches_to_top_down_at_the_threshold(case, monkeypatch):
    """`sparse_from`: below it each query is read densely, from it on top-down (2026-12-21). A decoding that crosses
    it mid-answer gives the forward's states on both sides and the states of the decoders that read one way only;
    the top-down read is taken exactly for the positions at or past the threshold."""
    m = _model(**CASES[case])
    L0, S, at = 200, 248, 225
    ids, buf, doc = _row(L0, S)
    taken = []
    sparse_read = inc.IncrementalDecoder._tree_read

    def counted(self, q, K, V, r, t, *a, **k):
        taken.append((id(self), t))
        return sparse_read(self, q, K, V, r, t, *a, **k)

    monkeypatch.setattr(inc.IncrementalDecoder, "_tree_read", counted)
    with torch.no_grad():
        both, top, dense = IncrementalDecoder(m), IncrementalDecoder(m), IncrementalDecoder(m)
        assert dense.sparse_from > S                                     # the default: dense on short rows
        both.sparse_from, top.sparse_from = at, 0
        for dec in (both, top, dense):
            dec.prefill(buf.clone(), doc.clone(), L0)
        for t in range(L0, S):
            a, b, c = both.step(ids[:, t]), top.step(ids[:, t]), dense.step(ids[:, t])
            if t + 1 < at:  # the dense read itself; past it, the top-down read over states the dense read wrote
                torch.testing.assert_close(a, c, atol=0, rtol=0, msg=f"t={t}")
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5, msg=f"t={t}")
            torch.testing.assert_close(b, c, atol=1e-5, rtol=1e-5, msg=f"t={t}")
            buf[:, t], doc[:, t] = ids[:, t], 0
            if t % 6 == 0 or t in (at - 2, at - 1, at):
                ref = m.hidden_states(buf, doc_ids=doc)[:, t]
                assert float((a - ref).abs().max()) < 2e-4, t
    mine = sorted({t for d, t in taken if d == id(both)})
    assert mine == list(range(at - 1, S)) and not [t for d, t in taken if d == id(dense)]


@pytest.mark.parametrize("case", ["read", "reasoner", "carry"])
def test_a_block_end_groups_only_the_closed_block(case, monkeypatch):
    """At a block end the step groups the closed block's keys only and rebuilds the rest from the kept labels
    (2026-12-21): after every block end of a long answer the labels, statistics and tree equal a full rebuild's, and
    each rebuild groups one block (of every pass) where a full one groups every block."""
    import nn.concept_memory as cm

    m = _model(**CASES[case])
    L0, S = 200, 296                                                     # block ends at 208, 224, …, 288
    ids, buf, doc = _row(L0, S)
    sizes = []
    real = cm.concept_labels

    def spy(keys, *a, **k):
        sizes.append(int(keys.shape[0]))
        return real(keys, *a, **k)

    with torch.no_grad():
        dec = IncrementalDecoder(m)
        dec.prefill(buf.clone(), doc.clone(), L0)
        monkeypatch.setattr(cm, "concept_labels", spy)
        for t in range(L0, S):
            end = t % 16 == 0 and t > L0
            if end:  # the state the step rebuilds from (position t not yet written), rebuilt in full
                monkeypatch.setattr(cm, "concept_labels", real)
                ref = IncrementalDecoder(m)
                ref.restore(dec.snapshot())
                ref._build_concepts()
                monkeypatch.setattr(cm, "concept_labels", spy)
            sizes.clear()
            dec.step(ids[:, t])
            if end:
                B = ids.shape[0]
                nb = dec.cc[0][0].labels.shape[1]
                # each pass groups the closed block's rows (B), never every block's; a block past the row's
                # concept blocks (no query two blocks later) is not grouped at all
                want = dec.passes if t // 16 - 1 < nb else 0
                assert sizes.count(B * nb) == 0 and sizes.count(B) == want, (t, sizes)
                inc_cc, inc_tt = dec.cc, dec.tt
                for r in range(dec.passes):
                    a, b = inc_cc[r][0], ref.cc[r][0]
                    assert torch.equal(a.labels, b.labels), (t, r)
                    for name in ("n", "mu_k", "var", "mu_v", "c_doc"):
                        torch.testing.assert_close(getattr(a, name), getattr(b, name), atol=0, rtol=0)
                    torch.testing.assert_close(a.groups.codes, b.groups.codes, atol=0, rtol=0)
                    ta, tb = inc_tt[r][0], ref.tt[r][0]
                    for name in ("n", "key", "var", "val", "frm", "pfrm", "par", "doc"):
                        torch.testing.assert_close(getattr(ta, name), getattr(tb, name), atol=0, rtol=0)
