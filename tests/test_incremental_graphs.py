"""The cached decoder's graph step (nn/incremental.py `IncrementalDecoder._graph_step`, 2026-12-21).

On a CUDA card each step is replayed from CUDA graphs: the step body with every position-dependent index on the device
(`_body` with a `_Static`), the tree read at a fixed length (`_concept_read_static`) with the top-down choice's host
syncs decided once per build (`_choose_static`); reads without such a form run eagerly between the graphs. What must
hold:
  * the device-indexed body run eagerly (graphs="uncaptured", any device) gives the eager step's state at every token,
    bit for bit, for every read the decoder covers, across block ends, and takes the fixed-shape read where it should
    (the tree read densely, without a plan);
  * `_choose_static` returns choose_chunk's ids, places and followed nodes exactly;
  * on CUDA: the captured graphs replay the eager step's states bit for bit and its greedy tokens, across block ends
    (new captures) and a snapshot's questions.
"""
from __future__ import annotations

import collections

import pytest
import torch

import nn.incremental as inc
from nn.concept_tree import ALL, RowReads, choose_chunk
from nn.incremental import IncrementalDecoder
from tests.test_incremental_decode import ARMS, _model, _prompt
from tests.test_incremental_tree_read import CASES
from tests.test_incremental_tree_read import _model as _tree_model
from tests.test_incremental_tree_read import _row

TREE_CASES = {**CASES,
              "lookahead": {"tree_route": "lookahead"},
              "dense_carry": {"tree_sparse": False, "tree_carry": 4}}   # the E42 0.5B: a dense tree with the carry


def _tree(case):
    return _tree_model(**TREE_CASES[case])


def _arm_row(m, L0, S):
    """The harness row of `_prompt` (left-padded second row), eos after the prompt."""
    ids, attn = _prompt(L0=L0)
    B = ids.shape[0]
    buf = torch.zeros(B, S, dtype=torch.long)
    buf[:, :L0] = ids
    doc = torch.full((B, S), -1, dtype=torch.long)
    doc[:, :L0] = torch.where(attn.bool(), 0, -1)
    return buf, doc


def _pair_steps(m, buf, doc, L0, toks, *, a_kw=None, b_kw=None):
    """Two decoders over the same row and tokens, one stepping eagerly, one through the device-indexed body: the same
    state at every token, bit for bit (the same operations on the same numbers)."""
    a, b = IncrementalDecoder(m), IncrementalDecoder(m)
    b.graphs = "uncaptured"
    for d, kw in ((a, a_kw), (b, b_kw)):
        for k, v in (kw or {}).items():
            setattr(d, k, v)
    with torch.no_grad():
        a.prefill(buf.clone(), doc.clone(), L0)
        b.prefill(buf.clone(), doc.clone(), L0)
        for j in range(toks.shape[1]):
            ha, hb = a.step(toks[:, j]), b.step(toks[:, j])
            assert torch.equal(hb, ha), (L0 + j, float((hb - ha).abs().max()))
    return a, b


@pytest.mark.parametrize("arm", ARMS)
def test_the_device_indexed_body_steps_as_the_eager_step(arm):
    """Every read the decoder covers (dense, LSA, catalogue, notes, E37 concepts, E39, the E41 tree with its plan;
    E40 depth mixes step eagerly): 12 tokens after a 150-token prompt cross a block end."""
    m = _model(arm)
    L0, new = 150, 12
    buf, doc = _arm_row(m, L0, 176)  # the harness row: a multiple of 16
    toks = torch.randint(3, 60, (buf.shape[0], new), generator=torch.Generator().manual_seed(1))
    _pair_steps(m, buf, doc, L0, toks)


@pytest.mark.parametrize("case", list(TREE_CASES))
@pytest.mark.parametrize("top_down", [False, True], ids=["dense", "top_down"])
def test_the_tree_read_runs_at_a_fixed_length(case, top_down, monkeypatch):
    """The E41 / E42 tree read: below sparse_from (and on a tree not read top-down) the body reads at a fixed length
    in the graph (`_concept_read_static`) unless the tree reasoner's plan is on; from sparse_from on it hands the read
    to the eager top-down read. States equal the eager step's across three block ends."""
    m = _tree(case)
    L0, S = 200, 248
    ids, buf, doc = _row(L0, S)
    calls = collections.Counter()
    static = inc.IncrementalDecoder._concept_read_static

    def counted(self, *a, **k):
        calls[id(self)] += 1
        return static(self, *a, **k)

    monkeypatch.setattr(inc.IncrementalDecoder, "_concept_read_static", counted)
    kw = {"sparse_from": 0} if top_down else None
    _, b = _pair_steps(m, buf, doc, L0, ids[:, L0:S], a_kw=kw, b_kw=kw)
    sparse = b.ts[0] is not None                        # the forward reads this tree top-down
    inline = not (top_down and sparse) and not bool(getattr(m.config, "tree_plan", False))
    passes = int(m.config.message_loop_rounds)
    assert calls[id(b)] == ((S - L0) * passes if inline else 0)


@pytest.mark.parametrize("case", list(TREE_CASES))
def test_the_sync_free_choice_is_choose_chunk(case):
    """`_choose_static` with the budget's checks decided per build returns choose_chunk's ids, places and followed
    nodes exactly, for each pass's tree, at the row's budgets and at others (one node a level, every node, a token
    budget below top_k)."""
    m = _tree(case)
    L0, S = 200, 248
    _, buf, doc = _row(L0, S)
    dec = IncrementalDecoder(m)
    att = m.layers[m.config.global_layer_index].attn
    c, tc = att.concept, att.tree
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        dec.prefill(buf.clone(), doc.clone(), L0)
        B = buf.shape[0]
        for r in range(dec.passes):
            tree, pre = dec.tt[r][0], dec.tp[r]
            base = pre["reads"]
            budgets = {"row": base,
                       "one": RowReads(follow=torch.ones_like(base.follow), cap=base.cap),
                       "all": RowReads(follow=torch.full_like(base.follow, ALL), cap=base.cap),
                       "cap": RowReads(follow=base.follow, cap=torch.tensor([int(c["top_k"]), 3]))}
            for name, reads in budgets.items():
                pre["reads"] = reads
                pre.pop("static", None)
                k = dec._static_consts(r, att)
                for t in (L0 - 1, L0 - 40):
                    q = torch.randn(B, 1, att.h, att.dh, generator=g)
                    qd, qp = doc[:, t:t + 1], torch.tensor([t])
                    kt = dec.K[(dec.gi, r)][:, :t + 1, 0]
                    args = dict(top_k=int(c["top_k"]), width=int(c["width"]), variance=bool(c["variance"]),
                                open_tokens=bool(c.get("open", True)), need_x=not reads.flat(int(c["top_k"])),
                                scan=bool(tc.get("scan")), rerank=int(tc.get("rerank", 0) or 0), kt=kt)
                    want = choose_chunk(q, qd, qp, tree, reads, route=str(tc["route"]), **args)
                    got = dec._choose_static(q, qd, qp, tree, reads, k, **args)
                    for x, y in zip(got, want):
                        assert (x is None) == (y is None), (case, name, r, t)
                        if x is not None:
                            assert torch.equal(x, y), (case, name, r, t)
            pre["reads"] = base
            pre.pop("static", None)


def test_snapshots_and_questions_through_the_body():
    """Read once, answer many with the device-indexed body: each question's answer is the eager decoder's."""
    m = _tree("carry")
    L0, S = 200, 248
    ids, buf, doc = _row(L0, S)
    q1, q2 = ids[:, L0:L0 + 5], ids[:, L0 + 5:L0 + 9]
    out = {}
    with torch.no_grad():
        for mode in (False, "uncaptured"):
            dec = IncrementalDecoder(m)
            dec.graphs = mode
            dec.prefill(buf.clone(), doc.clone(), L0)
            snap = dec.snapshot()
            out[mode] = [dec.ask(snap, q, 20, eos=2) for q in (q1, q2, q1)]
    for a, b in zip(out[False], out["uncaptured"]):
        assert torch.equal(a, b)
    assert torch.equal(out[False][0], out[False][2])


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a CUDA card")


@cuda
@pytest.mark.parametrize("case", ["read", "rerank", "think", "dense_carry", "reasoner"])
def test_graphs_replay_the_body(case):
    """On CUDA (fp32): the captured graphs replay the device-indexed body's kernels, so greedy decoding writes its
    tokens exactly, across three block ends (a new capture after each; with the plan the read runs eagerly between
    graphs); and the states of teacher-forced steps are the eager step's bit for bit."""
    m = _tree(case).cuda()
    L0, S = 200, 248
    ids, buf, doc = _row(L0, S)
    outs, decs = {}, {}
    with torch.no_grad():
        for mode in ("uncaptured", True):
            dec = IncrementalDecoder(m)
            dec.graphs = mode
            outs[mode] = dec.greedy(buf.cuda(), doc.cuda(), L0, S - L0, eos=-1)
            decs[mode] = dec
    assert torch.equal(outs[True], outs["uncaptured"])
    g = decs[True]
    caps = 1 if case == "reasoner" else 4  # a read in the graph: captured again at each of the 3 block ends
    assert g._graph_off is None and g._g_caps == caps and g._g_steps > 0, (g._graph_off, g._g_caps)
    _pair_steps(m, buf.cuda(), doc.cuda(), L0, ids[:, L0:S].cuda(), b_kw={"graphs": True})


@cuda
def test_graph_questions_after_a_snapshot():
    m = _tree("carry").cuda()
    L0, S = 200, 248
    ids, buf, doc = _row(L0, S)
    q = ids[:, L0:L0 + 5].cuda()
    out = {}
    with torch.no_grad():
        for mode in ("uncaptured", True):
            dec = IncrementalDecoder(m)
            dec.graphs = mode
            dec.prefill(buf.cuda(), doc.cuda(), L0)
            snap = dec.snapshot()
            out[mode] = [dec.ask(snap, q, 20, eos=-1) for _ in range(2)]
    assert all(torch.equal(a, b) for a, b in zip(out[True], out["uncaptured"]))
    assert torch.equal(out[True][0], out[True][1])


def test_generate_takes_the_switch(monkeypatch):
    """🤗 generate: `decode_graphs` per call (or on the model) reaches the decoder; the device-indexed body writes the
    eager step's tokens and the uncached path's."""
    from nn.perceiver_ar_hub import PerceiverARForCausalLM
    from tests.test_hub_export import _prompt, _tiny

    model = _tiny("tree_think", cls=PerceiverARForCausalLM)
    ids = _prompt(200, B=2)
    kw = dict(max_new_tokens=24, min_new_tokens=24, do_sample=False)
    calls = []
    real = inc.IncrementalDecoder._graph_step

    def spy(self, t):
        calls.append(t)
        return real(self, t)

    monkeypatch.setattr(inc.IncrementalDecoder, "_graph_step", spy)
    eager = model.generate(input_ids=ids, decode_graphs=False, **kw)
    assert not calls
    body = model.generate(input_ids=ids, decode_graphs="uncaptured", **kw)
    assert len(calls) == 23
    assert torch.equal(body, eager) and torch.equal(eager, model.generate(input_ids=ids, use_cache=False, **kw))
    calls.clear()
    model.decode_graphs = "uncaptured"
    assert torch.equal(model.generate(input_ids=ids, **kw), eager) and len(calls) == 23
