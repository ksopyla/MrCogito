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
        dec.prefill(buf.clone(), doc.clone(), L0)
        for t in range(L0, S):
            h = dec.step(ids[:, t])
            buf[:, t], doc[:, t] = ids[:, t], 0
            ref = m.hidden_states(buf, doc_ids=doc)[:, t]
            assert float((h - ref).abs().max()) < 2e-4, t
        probe = IncrementalDecoder(m)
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
