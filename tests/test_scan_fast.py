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
    names = ("SCAN_FAST", "SCAN_HEADS", "SCAN_GROUP", "SCAN_PRE", "SCAN_PRE_FROM", "SCAN_PRE_GAMMA", "CHUNK_ELEMS",
             "CHUNK_ROOM", "SCAN_ELEMS", "CHUNK_MAX", "CHUNK_BYTES")
    saved = [getattr(ctm, n) for n in names]
    yield
    for n, v in zip(names, saved):
        setattr(ctm, n, v)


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


@pytest.mark.parametrize("docs", [False, True])
@pytest.mark.parametrize("rerank,width", [(0, 3), (0, 12), (16, 3)])
def test_the_half_precision_pre_scan_chooses_as_the_fp32_scan(knobs, docs, rerank, width):
    """`SCAN_PRE`: candidates by half-precision products, their fp32 scores decide, and a query whose margin is not
    safe is scanned in fp32: the read of the fp32 scan. With a bound no query passes, every query is scanned again
    and the read is still the same."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=11, docs=docs)
    B = doc.shape[0]
    if docs:
        doc[1, 200:420] = 1
        doc[1, 420:] = 2
        sink, ds = _sink(doc)
    tree = _tree(k, v, x, doc, sink)
    kw = dict(tree=tree, reads=_reads(tree, B, "two", 24), doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24,
              width=width, scan=True, rerank=rerank)
    with torch.no_grad():
        ctm.SCAN_PRE = 0
        ref = tree_read_sparse(q, k, v, **kw)
        ctm.SCAN_PRE, ctm.SCAN_PRE_FROM = 2, 0
        for gamma, all_again in ((ctm.SCAN_PRE_GAMMA, False), (1e9, True)):
            ctm.SCAN_PRE_GAMMA = gamma
            ctm.SCAN_STATS.update(queries=0, again=0)
            torch.testing.assert_close(tree_read_sparse(q, k, v, **kw), ref, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(tree_read_sparse(q, k, v, chunk=100, **kw), ref, atol=2e-5, rtol=1e-4)
            n, again = ctm.SCAN_STATS["queries"], ctm.SCAN_STATS["again"]
            assert n > 0, "no query went through the pre-scan"
            # tiny rows: few candidates and narrow margins, so the check sends many queries to the fp32 scan; with
            # a bound nothing passes, every query that has more concepts than candidates goes there
            assert again > 0 if all_again else again <= n


@pytest.mark.parametrize("n", [1, 2])
def test_scan_passes_is_the_same_option_in_the_forward_and_both_decoder_reads(n):
    """`set_scan_passes` (off by default): only the first passes scan. It changes the read, and the forward, the
    decoder's top-down step and its dense step read alike under it; 0 and a count past the loop are the default."""
    from nn.concept_tree import set_scan_passes
    from nn.incremental import IncrementalDecoder
    from tests.test_incremental_tree_read import _model, _row

    m = _model(tree_scan=True, tree_rerank=16)
    L0, S = 200, 232
    ids, buf, doc = _row(L0, S)
    full = buf.clone()
    full[:, L0:] = ids[:, L0:]
    docf = torch.zeros_like(doc)
    with torch.no_grad():
        ref = m.hidden_states(full, doc_ids=docf)
        assert set_scan_passes(m, 9) == 1
        torch.testing.assert_close(m.hidden_states(full, doc_ids=docf), ref)
        set_scan_passes(m, n)
        opt = m.hidden_states(full, doc_ids=docf)
        assert float((opt - ref).abs().max()) > 1e-4, "the option changed nothing"
        top, dense = IncrementalDecoder(m), IncrementalDecoder(m)
        top.sparse_from = 0
        dense.trace = lambda *a: None
        top.prefill(buf.clone(), doc.clone(), L0)
        dense.prefill(buf.clone(), doc.clone(), L0)
        for t in range(L0, S):
            a, b = top.step(ids[:, t]), dense.step(ids[:, t])
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5, msg=f"t={t}")
            assert float((a - opt[:, t]).abs().max()) < 2e-4, t
        set_scan_passes(m, 0)
        torch.testing.assert_close(m.hidden_states(full, doc_ids=docf), ref)


@pytest.mark.parametrize("rerank", [0, 16])
@pytest.mark.parametrize("docs", [False, True])
def test_the_size_of_the_chunks_and_of_the_scans_products_leaves_the_read(knobs, docs, rerank):
    """`CHUNK_ELEMS` (queries per chunk) and `SCAN_ELEMS` (queries per product of the scan, counted apart from the
    chunk): a query's read does not depend on either. Whole rows in one chunk, chunks of 8 queries, products of one
    query, and the scan sliced with its chunk as first written all read alike."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=5, docs=docs)
    B = doc.shape[0]
    if docs:
        doc[1, 200:420] = 1
        doc[1, 420:] = 2
        sink, ds = _sink(doc)
    tree = _tree(k, v, x, doc, sink)
    kw = dict(tree=tree, reads=_reads(tree, B, "two", 24), doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24,
              width=6, scan=True, rerank=rerank)
    with torch.no_grad():
        ref = tree_read_sparse(q, k, v, **kw)
        for chunk, scan in ((1 << 10, ctm.SCAN_ELEMS), (1 << 40, 1), (1 << 40, 0), (1 << 10, 0), (1 << 14, 1 << 9)):
            ctm.CHUNK_ELEMS, ctm.SCAN_ELEMS = chunk, scan
            torch.testing.assert_close(tree_read_sparse(q, k, v, **kw), ref, atol=2e-5, rtol=1e-4,
                                       msg=f"chunk {chunk} scan {scan}")


def test_a_chunk_takes_the_cards_free_memory_only_without_a_graph(knobs):
    ctm.CHUNK_ROOM = 0.5
    assert ctm.chunk_elems(torch.device("cpu"), False) == ctm.CHUNK_ELEMS
    assert ctm.chunk_elems(torch.device("cpu"), True) == ctm.CHUNK_ELEMS
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        assert ctm.chunk_elems(dev, True) == ctm.CHUNK_ELEMS
        assert ctm.CHUNK_ELEMS <= ctm.chunk_elems(dev, False) <= ctm.chunk_max(dev)
        ctm.CHUNK_ROOM = 0
        assert ctm.chunk_elems(dev, False) == ctm.CHUNK_ELEMS


def test_a_chunk_has_one_size_wherever_memory_allows(knobs):
    """Two runs of one document cut their queries alike on any card with room: the size is `CHUNK_MAX` from the
    free memory that holds it on, shrinks with the free memory below that, and never falls under the first size."""
    cpu = torch.device("cpu")
    ctm.CHUNK_ELEMS, ctm.CHUNK_MAX, ctm.CHUNK_ROOM, ctm.CHUNK_BYTES = 1 << 28, 1 << 30, 0.4, 4
    gb = 1 << 30
    assert ctm.chunk_elems(cpu, False, free=11 * gb) == ctm.chunk_elems(cpu, False, free=48 * gb) == 1 << 30
    assert ctm.chunk_elems(cpu, False, free=5 * gb) == int(0.4 * 5 * gb / 4)
    assert ctm.chunk_elems(cpu, False, free=1 * gb) == 1 << 28
    assert ctm.chunk_elems(cpu, True, free=48 * gb) == 1 << 28          # under a gradient: as first written
    ctm.CHUNK_ROOM = 0
    assert ctm.chunk_elems(cpu, False, free=48 * gb) == 1 << 28


def test_the_largest_chunk_is_the_cards_unless_set(knobs):
    """`CHUNK_MAX` 0: 2^30 elements off CUDA and on a card under 40 GB, 2^32 on a larger one; a number: that."""
    ctm.CHUNK_MAX = 0
    assert ctm.chunk_max(torch.device("cpu")) == 1 << 30
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        big_card = torch.cuda.get_device_properties(dev).total_memory >= 40 * (1 << 30)
        assert ctm.chunk_max(dev) == (1 << 32 if big_card else 1 << 30)
    ctm.CHUNK_MAX = 1 << 29
    assert ctm.chunk_max(torch.device("cpu")) == 1 << 29
    ctm.CHUNK_ROOM, ctm.CHUNK_BYTES = 0.4, 1
    assert ctm.chunk_elems(torch.device("cpu"), False, free=48 * (1 << 30)) == 1 << 29
