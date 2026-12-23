"""Long sessions (2026-12-22): the streamed read keeps each block's grouping from window to window.

`build_concepts_sliced(known=...)` must return `build_concepts`'s index field for field when the first blocks' labels
come from an earlier, shorter state of the row; the streamed read with the reuse on must give the states of the
whole-row build (`set_stream_reuse(model, False)`), grouping each block once per pass instead of once per window and
pass; and a kept prefix (`StreamedPrefix`) read with two different tails must not carry one tail's blocks into the
other's read. CPU."""
import pytest
import torch

import nn.concept_memory as cm
from evaluation.streamed_generate import StreamedPrefix, grid_starts
from nn.concept_memory import build_concepts, build_concepts_sliced
from nn.concept_tree import set_stream_reuse
from nn.exact_read import ChoiceList, counts
from tests.test_concept_tree import SPARSE, TREE, _ids, _model
from tests.test_sliced_build import BLOCK, K, _row, _same


@pytest.mark.parametrize("B,n_short,n_long,docs,pad,chunk,dtype", [
    (1, 9, 23, [], 0, 7, torch.int8),              # one document, a chunk that does not divide either part
    (2, 6, 18, [3000, 7001], 0, 4, torch.int8),    # several documents (sinks at each start), two rows
    (1, 12, 20, [], 700, 256, torch.long),         # a padded tail, one chunk per part
    (1, 30, 20, [], 0, 5, torch.int8),             # more known blocks than the row has: the extra ones are ignored
])
def test_known_labels_give_the_whole_row_build(B, n_short, n_long, docs, pad, chunk, dtype):
    S = n_long * BLOCK + 37
    k, v, doc, sink = _row(B, S, docs, pad, seed=n_long + chunk)
    whole = build_concepts(k, v, None, doc, sink, block=BLOCK, per_block=K, iters=3, tau=0.05)
    if n_short <= n_long:  # the labels of the row when it ended after `n_short` closed blocks (+ the two open ones)
        S0 = (n_short + 2) * BLOCK + 1
        first = build_concepts(k[:, :S0], v[:, :S0], None, doc[:, :S0], sink[:, :S0], block=BLOCK, per_block=K,
                               iters=3, tau=0.05)
        known = first.labels[:, :min(n_short, (S - pad) // BLOCK)].to(dtype)
    else:
        known = torch.cat([whole.labels, whole.labels[:, :n_short - whole.labels.shape[1]]], 1).to(dtype)
    calls = []
    real = cm.concept_labels

    def spy(keys, *a, **kw):
        calls.append(int(keys.shape[0]))
        return real(keys, *a, **kw)

    cm.concept_labels = spy
    try:
        part = build_concepts_sliced(k, v, doc, sink, block=BLOCK, per_block=K, iters=3, tau=0.05, chunk=chunk,
                                     known=known)
    finally:
        cm.concept_labels = real
    nb = whole.labels.shape[1]
    assert sum(calls) == B * (nb - min(int(known.shape[1]), nb)), "only the blocks without a kept label are grouped"
    for f in ("centroid", "n", "mu_k", "var", "mu_v", "block_of", "c_doc", "labels", "block", "per_block"):
        _same(getattr(whole, f), getattr(part, f), f)
    for f in ("span_start", "span_len", "per_span", "codes", "doc_start", "g_close", "g_doc", "g_minpos", "g_kb",
              "any_doc"):
        _same(getattr(whole.groups, f), getattr(part.groups, f), f"groups.{f}")
    _same(whole.groups.prefix, part.groups.prefix.to(whole.groups.prefix.dtype), "groups.prefix")
    g = torch.Generator().manual_seed(1)
    gid = torch.randint(0, whole.groups.n_groups, (B, 40), generator=g)
    lo = torch.randint(0, S, (B, 40), generator=g)
    hi = lo + torch.randint(0, 4 * BLOCK, (B, 40), generator=g)
    _same(counts(whole.groups, gid, lo, hi), counts(part.groups, gid, lo, hi), "counts")
    _same(ChoiceList(whole.groups, S, 1, cap=1, m=1).members(), ChoiceList(part.groups, S, 1, cap=1, m=1).members(),
          "members")


def test_known_labels_of_another_shape_are_refused():
    k, v, doc, sink = _row(1, 6 * BLOCK, [], 0, seed=3)
    with pytest.raises(ValueError):
        build_concepts_sliced(k, v, doc, sink, block=BLOCK, per_block=K, known=torch.zeros(1, 2, BLOCK - 1).long())


def _grouped(fn):
    """fn()'s result and the number of blocks grouped at level 1 while it ran (rows of `concept_labels` calls made by
    the concept builds; the tree's own grouping of a block's concepts goes through nn.concept_tree's import)."""
    rows = []
    real = cm.concept_labels

    def spy(keys, *a, **kw):
        rows.append(int(keys.shape[0]))
        return real(keys, *a, **kw)

    cm.concept_labels = spy
    try:
        return fn(), sum(rows)
    finally:
        cm.concept_labels = real


@pytest.mark.parametrize("scan", [False, True])
@pytest.mark.parametrize("window,overlap", [(128, 64), (160, 96)])
def test_the_streamed_read_with_kept_labels_is_the_whole_row_builds(window, overlap, scan):
    m = _model(warm=True, **{**TREE, **SPARSE, "tree_scan": scan})
    ids = _ids(S=592, B=2)
    att = m.layers[m.config.global_layer_index].attn
    assert att.tree.get("stream_reuse", True), "the reuse is the default"
    with torch.no_grad():
        set_stream_reuse(m, False)
        ref, n_ref = _grouped(lambda: m.hidden_states_streamed(ids, window=window, overlap=overlap))
        set_stream_reuse(m, True)
        got, n_got = _grouped(lambda: m.hidden_states_streamed(ids, window=window, overlap=overlap))
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)
    blk = int(att.concept["block"])
    passes = max(1, int(getattr(m.config, "message_loop_rounds", 1) or 1))
    nb = (ids.shape[1] - 1) // blk - 1
    assert n_got < n_ref, f"{n_got} blocks grouped with the reuse, {n_ref} without"
    # each block once per pass and row, plus the blocks that were not yet wholly inside the memory when first built
    assert n_got <= ids.shape[0] * passes * (nb + 2 * len(grid_starts(ids.shape[1], window, overlap)))
    assert att.stream is None


def test_the_streamed_read_runs_the_passes_the_override_asks_for():
    """`_loop_rounds_override` (fewer passes of the reading loop: an option that changes the output) holds in the
    streamed read as in a plain forward: with the model's own count it changes nothing, with fewer it is the
    streamed read of that many passes, with or without the kept grouping."""
    m = _model(warm=True, **{**TREE, **SPARSE, "tree_scan": True})
    rounds = int(m.loop_rounds)
    assert rounds >= 2
    ids = _ids(S=592, B=2)
    with torch.no_grad():
        full = m.hidden_states_streamed(ids, window=128, overlap=64)
        try:
            m._loop_rounds_override = rounds
            torch.testing.assert_close(m.hidden_states_streamed(ids, window=128, overlap=64), full)
            m._loop_rounds_override = rounds - 1
            set_stream_reuse(m, False)
            ref = m.hidden_states_streamed(ids, window=128, overlap=64)
            set_stream_reuse(m, True)
            got = m.hidden_states_streamed(ids, window=128, overlap=64)
            short = m.hidden_states(ids[:, :128])                      # one window: the plain forward's passes
            first = m.hidden_states_streamed(ids[:, :128], window=128, overlap=64)
        finally:
            m._loop_rounds_override = None
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(first, short, atol=1e-5, rtol=1e-5)
    assert float((got - full).abs().max()) > 1e-4, "a pass fewer is another output"


def test_a_kept_prefix_read_with_two_tails_keeps_only_its_own_blocks():
    """`StreamedPrefix.states` shares the kept memory between calls: the labels a tail's read adds must not be used
    by the next tail's read (only blocks wholly inside the kept memory are)."""
    window, overlap = 128, 64
    m = _model(warm=True, **{**TREE, **SPARSE, "tree_scan": True})
    ids = _ids(S=592, B=1)
    other = _ids(S=592, B=1).flip(1)
    upto = grid_starts(ids.shape[1], window, overlap)[-1]
    with torch.no_grad():
        set_stream_reuse(m, False)
        pre = StreamedPrefix(m, ids, upto, window=window, overlap=overlap)
        tail_a = ids[:, pre.lo:]
        tail_b = torch.cat([ids[:, pre.lo:upto], other[:, upto:]], 1)
        ref_a, ref_b = pre.states(tail_a), pre.states(tail_b)
        set_stream_reuse(m, True)
        pre = StreamedPrefix(m, ids, upto, window=window, overlap=overlap)
        for tail, ref in ((tail_a, ref_a), (tail_b, ref_b), (tail_a, ref_a)):
            torch.testing.assert_close(pre.states(tail), ref, atol=1e-6, rtol=1e-6)
