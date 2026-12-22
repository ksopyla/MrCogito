"""The scan of every closed concept, reorganised (2026-12-22, `nn.concept_tree.SCAN_FAST`): the same choice.

The fast scan multiplies only the concepts a chunk of queries can see, takes the heads in one product, adds one bias
row instead of masking per chunk, and finds the best concepts group by group. It must open the tokens the scan as
first written opens (`SCAN_FAST = False`): the same read for whole rows, parts of rows, several documents, with and
without the re-rank, whatever the chunking, the heads per product and the group size. CPU."""
import pytest
import torch

import nn.concept_tree as ctm
from nn.concept_tree import _top_grouped, sparse_index, tree_read_sparse
from tests.test_concept_tree import _inputs, _reads, _sink, _tree


@pytest.fixture
def knobs():
    saved = (ctm.SCAN_FAST, ctm.SCAN_HEADS, ctm.SCAN_GROUP)
    yield
    ctm.SCAN_FAST, ctm.SCAN_HEADS, ctm.SCAN_GROUP = saved


@pytest.mark.parametrize("n,m,g,n_inf", [(1000, 6, 4, 0), (1003, 6, 4, 0), (1003, 6, 4, 400), (4096, 16, 8, 4000),
                                         (4099, 16, 8, 4090), (100, 6, 4, 0), (1003, 6, 0, 0)])
def test_the_grouped_top_k_is_the_top_k(knobs, n, m, g, n_inf):
    """Distinct scores: the same values and ids, best first; −inf entries (masked concepts), a row with fewer real
    entries than m (the real ones are the same, the rest are −inf), a last incomplete group, a row too short for
    groups, groups off."""
    ctm.SCAN_GROUP = g
    gen = torch.Generator().manual_seed(n + m)
    score = torch.randn(2, 5, n, generator=gen)
    if n_inf:
        for b in range(2):
            for c in range(5):
                score[b, c, torch.randperm(n, generator=gen)[:n_inf]] = float("-inf")
    ref = score.topk(m, dim=-1)
    val, ids = _top_grouped(score, m)
    assert val.shape == ref.values.shape and ids.dtype == torch.long
    assert torch.equal(val, ref.values)
    real = ref.values > float("-inf")
    assert torch.equal(ids[real], ref.indices[real])
    assert torch.equal(score.gather(2, ids), val)


@pytest.mark.parametrize("docs", [False, True])
@pytest.mark.parametrize("rerank", [0, 16, 10 ** 6])
@pytest.mark.parametrize("kind,cap,width", [("two", 24, 12), ("one", 24, 12), ("rows", 24, 12), ("two", 6, 3),
                                            ("two", 0, 12)])
def test_the_fast_scan_reads_what_the_first_scan_reads(knobs, docs, rerank, kind, cap, width):
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=21, docs=docs)
    B, S = doc.shape
    if docs:
        doc[1, 200:420] = 1
        doc[1, 420:] = 2
        sink, ds = _sink(doc)
    tree = _tree(k, v, x, doc, sink)
    reads = _reads(tree, B, kind, cap)
    kw = dict(tree=tree, reads=reads, doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24, width=width, scan=True,
              rerank=min(rerank, tree.n_concepts))
    with torch.no_grad():
        ctm.SCAN_FAST = False
        ref = tree_read_sparse(q, k, v, **kw)
        ref_part = tree_read_sparse(q[:, 300:411], k, v, q_offset=300, index=sparse_index(tree), **kw)
        ctm.SCAN_FAST = True
        for heads, group in ((0, 64), (1, 64), (2, 0), (3, 2)):
            ctm.SCAN_HEADS, ctm.SCAN_GROUP = heads, group
            torch.testing.assert_close(tree_read_sparse(q, k, v, **kw), ref, atol=1e-6, rtol=1e-6)
            for ch in (5, 16, 100):  # part of a block, one block, six and a bit: chunks that straddle block ends
                torch.testing.assert_close(tree_read_sparse(q, k, v, chunk=ch, **kw), ref, atol=2e-5, rtol=1e-4)
            part = tree_read_sparse(q[:, 300:411], k, v, q_offset=300, index=sparse_index(tree), **kw)
            torch.testing.assert_close(part, ref_part, atol=1e-6, rtol=1e-6)


def test_the_fast_scan_keeps_the_gradients(knobs):
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=5, docs=True)
    B = doc.shape[0]
    q, k, v = q.requires_grad_(), k.requires_grad_(), v.requires_grad_()
    tree = _tree(k, v, x, doc, sink)
    kw = dict(tree=tree, reads=_reads(tree, B, "two", 24), doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24,
              width=12, scan=True, rerank=16)
    grads = []
    for fast in (False, True):
        ctm.SCAN_FAST = fast
        out = tree_read_sparse(q, k, v, **kw)
        grads.append(torch.autograd.grad(out.pow(2).sum(), [q, k, v], allow_unused=True, retain_graph=True))
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
