"""E41 — the concept tree (nn/concept_tree.py): levels of summaries, the top-down read, the reasoner.

What must hold:
  T1  every node's statistics (n, key, spread, value, state) equal brute-force sums over its member tokens, and its
      first readable position is its container's last block + 2 blocks;
  T2  with every node followed the read is the concept read, exactly;
  T3  every past token is counted once for any budgets: the visible summaries' members + the opened tokens;
  T4  no read looks ahead: changing later tokens leaves earlier outputs unchanged (bounded and cut reads, both routes);
  T5  with pure nodes (identical member keys and values) a read cut at level 2 equals full causal attention;
  T6  gradients: a cut read reaches the far tokens' keys and values through the upper levels' summaries;
  T7  the bounded choice follows the nodes with the largest summed concept mass (lookahead), `follow` per query;
  T8  the rows' draw: fixed per row, the shares asked for, a cut row reads nothing below its level.
"""
from __future__ import annotations

import copy
import dataclasses
import math

import pytest
import torch
import torch.nn.functional as F

import nn.concept_tree as ct
from nn.concept_memory import attend_concepts, build_concepts, concept_open_table
from nn.concept_tree import ALL, BIG, RowReads, attend_tree, build_tree, fixed_reads, row_reads, tree_choice
from nn.exact_read import dense_open, doc_starts

BLK, PER, P, FAN = 16, 4, 2, 2


def _sink(doc, n=2):
    ds = doc_starts(doc)
    pos = torch.arange(doc.shape[1])[None]
    return (pos - ds < n) & (doc >= 0), ds


def _inputs(B=2, S=288, d=8, h=3, H=12, seed=0, docs=False):
    torch.manual_seed(seed)
    q, k, v = torch.randn(B, S, h, d), torch.randn(B, S, 1, d), torch.randn(B, S, 1, d)
    x = torch.randn(B, S, H)
    doc = torch.zeros(B, S, dtype=torch.long)
    if docs:
        doc[0, 100:] = 1
    sink, ds = _sink(doc)
    return q, k, v, x, doc, sink, ds


def _tree(k, v, x, doc, sink):
    ci = build_concepts(k, v, x, doc, sink, block=BLK, per_block=PER)
    return build_tree(ci, probes=P, fan=FAN)


def _members(tree, b):
    """For row b: [E, S] bool, the member tokens of every entry (through the parent links)."""
    ci = tree.cidx
    C1, E = tree.n_concepts, tree.n_entries
    nb = C1 // PER
    S = nb * BLK
    mem = torch.zeros(E, S, dtype=torch.bool)
    lab = ci.labels[b]                                                                   # [nb, BLK]
    for blk in range(nb):
        for o in range(BLK):
            if lab[blk, o] >= 0:
                mem[blk * PER + int(lab[blk, o]), blk * BLK + o] = True
    for lv in range(1, tree.levels):
        lo, hi = tree.span(lv)
        for e in range(lo, hi):
            if tree.pfrm[b, e] < BIG:
                mem[int(tree.par[b, e])] |= mem[e]
    return mem


# ------------------------------------------------------------------ T1 statistics
@pytest.mark.parametrize("docs", [False, True])
def test_nodes_are_exact_sums_of_their_members(docs):
    q, k, v, x, doc, sink, ds = _inputs(seed=1, docs=docs)
    tree = _tree(k, v, x, doc, sink)
    nb = tree.n_concepts // PER
    assert tree.levels == ct.tree_levels(nb, FAN) == 6
    assert [tree.span(lv)[1] - tree.span(lv)[0] for lv in range(1, 7)] == [64, 32, 16, 8, 4, 2]
    for b in range(k.shape[0]):
        mem = _members(tree, b)
        for lv in range(2, tree.levels + 1):
            lo, hi = tree.span(lv)
            cb = FAN ** (lv - 2)
            for e in range(lo, hi):
                m = mem[e].nonzero().squeeze(-1)
                assert tree.n[b, e] == len(m), (lv, e)
                cont = (e - lo) // P
                if len(m) == 0 or tree.doc[b, e] < 0:
                    assert tree.frm[b, e] == BIG
                    continue
                assert tree.frm[b, e] == (cont * cb + cb + 1) * BLK
                assert (m // BLK >= cont * cb).all() and (m // BLK < (cont + 1) * cb).all()
                assert (doc[b, m] == tree.doc[b, e]).all()
                torch.testing.assert_close(tree.key[b, e], k[b, m, 0].mean(0), atol=1e-5, rtol=1e-4)
                torch.testing.assert_close(tree.val[b, e], v[b, m, 0].mean(0), atol=1e-5, rtol=1e-4)
                torch.testing.assert_close(tree.var[b, e], k[b, m, 0].var(0, unbiased=False).mean(), atol=1e-5,
                                           rtol=1e-3)
                torch.testing.assert_close(tree.z[b, e], x[b, m].mean(0), atol=1e-5, rtol=1e-4)
        # a container with two documents is never built: its children stay roots
        if docs and b == 0:
            lo, hi = tree.span(2)
            mixed = 100 // BLK                                                           # the block holding the cut
            assert (tree.frm[b, lo + mixed * P: lo + (mixed + 1) * P] == BIG).all()
            lo3, _ = tree.span(3)
            assert (tree.frm[b, lo3 + (mixed // FAN) * P: lo3 + (mixed // FAN + 1) * P] == BIG).all()


# ------------------------------------------------------------------ T2 flat = the concept read
@pytest.mark.parametrize("docs", [False, True])
def test_every_node_followed_is_the_concept_read(docs):
    q, k, v, x, doc, sink, ds = _inputs(seed=2, docs=docs)
    B, S = doc.shape
    ci = build_concepts(k, v, None, doc, sink, block=BLK, per_block=PER)
    opened = concept_open_table(q, ci, top_k=24, width=12)
    ref = attend_concepts(q, k, v, cidx=ci, dv=None, doc=doc, key_valid=None, backend="sdpa", opened=opened,
                          sink=sink, ds=ds, n_sinks=2)
    tree = build_tree(ci, probes=P, fan=FAN)
    reads = fixed_reads(B, tree.levels, follow=0, top_k=24, device=doc.device)
    assert reads.flat(24)
    tab, X = tree_choice(q, tree, doc, reads, top_k=24, width=12)
    assert X is None and torch.equal(tab.T, opened.T)
    out = attend_tree(q, k, v, tree=tree, X=X, opened=tab, doc=doc, sink=sink, ds=ds, n_sinks=2, key_valid=None,
                      backend="sdpa")
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-5)
    # the same with the followed table spelled out (every readable node followed)
    f = reads.follow.clone()
    f[:, 2:] = 10_000
    tab2, X2 = tree_choice(q, tree, doc, RowReads(follow=f, cap=reads.cap), top_k=24, width=12)
    out2 = attend_tree(q, k, v, tree=tree, X=X2, opened=tab2, doc=doc, sink=sink, ds=ds, n_sinks=2, key_valid=None,
                       backend="sdpa")
    # a row of one document: the same choice and the same read. A row that packs two documents differs on purpose:
    # the concept read ranks other documents' concepts too (they open nothing but take places among `width`);
    # the tree's choice only ranks nodes of the query's document.
    rows = slice(1, 2) if docs else slice(0, B)
    assert X2 is not None and torch.equal(tab2.T[rows], opened.T[rows])
    torch.testing.assert_close(out2[rows], ref[rows], atol=1e-5, rtol=1e-4)


# ------------------------------------------------------------------ T3 counted once
@pytest.mark.parametrize("route", ["lookahead", "descent"])
@pytest.mark.parametrize("follow,cap", [(1, 0), (2, 0), (3, 4096), (ALL, 0), (0, 0)])
def test_every_past_token_is_counted_once(route, follow, cap):
    q, k, v, x, doc, sink, ds = _inputs(seed=3)
    B, S = doc.shape
    tree = _tree(k, v, None, doc, sink)
    L = tree.levels
    f = torch.full((B, L + 1), follow, dtype=torch.long)
    if follow == 0:                                                                      # a cut at level 3
        f[:, 4:] = ALL
    reads = RowReads(follow=f, cap=torch.full((B,), cap, dtype=torch.long))
    top_k = 4096
    tab, X = tree_choice(q, tree, doc, reads, top_k=top_k, width=64, route=route)
    qs = torch.arange(S)
    vis = ct._visible(tree, X, tab, doc, qs)                                             # [B, S, E]
    summ = (vis.float() * tree.n[:, None, :]).sum(-1)
    op = torch.zeros(B, S)
    if tab is not None:
        op = dense_open(tab.T, tab.index.codes, cap=tab.cap, raw_window=BLK, doc=doc).sum(-1).float()
    far = ((qs // BLK - 1) * BLK).clamp_min(0)                                           # tokens before the window
    want = torch.stack([(~sink[b, :]).cumsum(0)[(far - 1).clamp_min(0)] * (far > 0) for b in range(B)]).float()
    torch.testing.assert_close(summ + op, want)
    if follow == 0:                                                                      # nothing below level 3 read
        lo3, _ = tree.span(3)
        # an entry below the cut is read only while its parent cannot be read yet (a root for that query)
        assert not (vis[:, :, :lo3] & (qs[None, :, None] >= tree.pfrm[:, None, :lo3])).any()
        lo2, _ = tree.span(2)
        assert not vis[:, :, :lo2].any()                                                 # a concept's parent closes with it


# ------------------------------------------------------------------ T4 no look-ahead
@pytest.mark.parametrize("route", ["lookahead", "descent"])
def test_reads_never_look_ahead(route):
    q, k, v, x, doc, sink, ds = _inputs(seed=4, docs=True)
    B, S = doc.shape
    t = 200

    def run(q, k, v):
        tree = _tree(k, v, None, doc, sink)
        f = torch.full((B, tree.levels + 1), 2, dtype=torch.long)
        f[1, 2:4] = 0                                                                    # row 1: cut at level 3
        reads = RowReads(follow=f, cap=torch.tensor([24, 0]))
        tab, X = tree_choice(q, tree, doc, reads, top_k=24, width=12, route=route)
        return attend_tree(q, k, v, tree=tree, X=X, opened=tab, doc=doc, sink=sink, ds=ds, n_sinks=2,
                           key_valid=None, backend="sdpa")

    a = run(q, k, v)
    q2, k2, v2 = q.clone(), k.clone(), v.clone()
    torch.manual_seed(99)
    q2[:, t:], k2[:, t:], v2[:, t:] = torch.randn_like(q[:, t:]), torch.randn_like(k[:, t:]), torch.randn_like(v[:, t:])
    b = run(q2, k2, v2)
    torch.testing.assert_close(a[:, :t], b[:, :t], atol=1e-6, rtol=1e-5)
    assert not torch.allclose(a[:, t:], b[:, t:])


# ------------------------------------------------------------------ T5 pure nodes
def test_pure_nodes_cut_at_level_two_is_full_attention():
    torch.manual_seed(5)
    B, S, d, h = 1, 192, 8, 3
    doc = torch.zeros(B, S, dtype=torch.long)
    sink, ds = _sink(doc)
    blk = torch.arange(S) // BLK
    half = (torch.arange(S) % 2)                                                         # two keys per block
    pk, pv = F.normalize(torch.randn(S // BLK, 2, d), dim=-1) * 3, torch.randn(S // BLK, 2, d)
    k, v = pk[blk, half][None, :, None].clone(), pv[blk, half][None, :, None].clone()
    q = torch.randn(B, S, h, d)
    tree = _tree(k, v, None, doc, sink)
    lo, hi = tree.span(2)
    assert float(tree.var[:, lo:hi][tree.n[:, lo:hi] > 0].max()) < 1e-6                  # level-2 nodes are pure
    f = torch.full((B, tree.levels + 1), ALL, dtype=torch.long)
    f[:, 2] = 0
    tab, X = tree_choice(q, tree, doc, RowReads(follow=f, cap=torch.zeros(B, dtype=torch.long)), top_k=8, width=4)
    assert tab is None
    out = attend_tree(q, k, v, tree=tree, X=X, opened=None, doc=doc, sink=sink, ds=ds, n_sinks=2, key_valid=None,
                      backend="sdpa")
    qt = q.transpose(1, 2)
    kt, vt = k.transpose(1, 2).expand(B, h, S, d), v.transpose(1, 2).expand(B, h, S, d)
    causal = torch.tril(torch.ones(S, S, dtype=torch.bool))
    ref = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=causal[None, None]).transpose(1, 2)
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=1e-4)


# ------------------------------------------------------------------ T6 gradients
def test_a_cut_read_reaches_far_keys_and_values():
    q, k, v, x, doc, sink, ds = _inputs(seed=6)
    B, S = doc.shape
    k, v = k.requires_grad_(), v.requires_grad_()
    tree = _tree(k, v, None, doc, sink)
    f = torch.full((B, tree.levels + 1), ALL, dtype=torch.long)
    f[:, 2:4] = 0                                                                        # cut at level 3
    tab, X = tree_choice(q, tree, doc, RowReads(follow=f, cap=torch.zeros(B, dtype=torch.long)), top_k=8, width=4)
    out = attend_tree(q, k, v, tree=tree, X=X, opened=None, doc=doc, sink=sink, ds=ds, n_sinks=2, key_valid=None,
                      backend="sdpa")
    out[:, -BLK:].pow(2).sum().backward()                                                # the last block's queries
    far = slice(2, S - 3 * BLK)                                                          # outside their window
    assert float(k.grad[:, far].abs().sum()) > 0 and float(v.grad[:, far].abs().sum()) > 0
    assert torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()


# ------------------------------------------------------------------ T7 the bounded choice
def test_lookahead_follows_the_largest_summed_mass():
    q, k, v, x, doc, sink, ds = _inputs(seed=7)
    B, S = doc.shape
    tree = _tree(k, v, None, doc, sink)
    L, C1 = tree.levels, tree.n_concepts
    reads = fixed_reads(B, L, follow=2, top_k=24, device=doc.device)
    tab, X = tree_choice(q, tree, doc, reads, top_k=24, width=12, route="lookahead")
    qi = S - 1
    sc1 = ct.node_logit(q[:, qi:qi + 1], tree, 0, C1).amax(2)[:, 0]                      # [B, C1]
    for b in range(B):
        mem = _members(tree, b)
        lo, hi = tree.span(L)
        cmem = torch.stack([(mem[e][None] & mem[:C1]).any(-1) for e in range(lo, hi)])   # [n_top, C1]
        mass = torch.stack([torch.logsumexp(sc1[b][m], 0) if m.any() else torch.tensor(-math.inf) for m in cmem])
        got = X[b, qi, lo - C1:hi - C1]
        assert int(got.sum()) == min(2, int(torch.isfinite(mass).sum()))
        assert set(got.nonzero().squeeze(-1).tolist()) == set(mass.topk(int(got.sum())).indices.tolist())
        for lv in range(2, L):                                                           # at most `follow` per level
            lo, hi = tree.span(lv)
            assert int(X[b, qi, lo - C1:hi - C1].sum()) <= 2


# ------------------------------------------------------------------ T9 the streamed read
@pytest.mark.parametrize("docs", [False, True])
@pytest.mark.parametrize("follow,cap,route", [(ALL, 24, "lookahead"), (2, 24, "lookahead"), (1, 24, "descent"),
                                              (2, 0, "lookahead"), (0, 0, "lookahead")])
def test_the_streamed_read_equals_the_table_read(docs, follow, cap, route):
    """Long rows read chunk by chunk without the [B, S, ·] tables: the same output, also for part of the queries,
    with token updates, a cut, and gradients."""
    from nn.concept_tree import tree_read_stream

    q, k, v, x, doc, sink, ds = _inputs(seed=11, docs=docs)
    B, S = doc.shape
    k, v = k.requires_grad_(), v.requires_grad_()
    tree = _tree(k, v, None, doc, sink)
    f = torch.full((B, tree.levels + 1), follow, dtype=torch.long)
    if follow == 0:
        f[:, 4:] = ALL                                                                   # a cut at level 3
    reads = RowReads(follow=f, cap=torch.full((B,), cap, dtype=torch.long))
    dv_tok = 0.3 * torch.randn(B, S, 1, k.shape[-1])
    tab, X = tree_choice(q, tree, doc, reads, top_k=24, width=12, route=route)
    ref = attend_tree(q, k, v, tree=tree, X=X, opened=tab, doc=doc, sink=sink, ds=ds, n_sinks=2, key_valid=None,
                      backend="sdpa", dv_tok=dv_tok)
    kw = dict(tree=tree, reads=reads, doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24, width=12, route=route,
              dv_tok=dv_tok)
    out = tree_read_stream(q, k, v, chunk=7, **kw)
    if docs and follow != ALL and cap > 0:
        rows = slice(1, 2)  # a packed row: the table read's flat choice ranks other documents' concepts (see T2)
    else:
        rows = slice(0, B)
    if not (docs and follow == ALL):                                                     # T2's note again
        torch.testing.assert_close(out[rows], ref[rows], atol=2e-5, rtol=1e-4)
    part = tree_read_stream(q[:, 100:150], k, v, q_offset=100, **kw)
    torch.testing.assert_close(part, out[:, 100:150], atol=2e-5, rtol=1e-4)
    g_ref = torch.autograd.grad(ref[rows].pow(2).sum(), [k, v], retain_graph=True)
    g_out = torch.autograd.grad(out[rows].pow(2).sum(), [k, v])
    if not (docs and follow == ALL):
        for a, b in zip(g_out, g_ref):
            torch.testing.assert_close(a, b, atol=5e-4, rtol=5e-3)


# ------------------------------------------------------------------ T8 the rows' draw
def test_row_reads_are_fixed_per_row_and_follow_the_mix():
    torch.manual_seed(8)
    ids = torch.randint(0, 5000, (4000, 64))
    L = 5
    r1 = row_reads(ids, L, mix=(0.4, 0.2, 0.4), follow=16, top_k=512)
    r2 = row_reads(ids, L, mix=(0.4, 0.2, 0.4), follow=16, top_k=512)
    assert torch.equal(r1.follow, r2.follow) and torch.equal(r1.cap, r2.cap)
    normal = (r1.follow[:, 2:] == ALL).all(-1) & (r1.cap == 512)
    bounded = (r1.follow[:, 2:] > 0).all(-1) & (r1.cap == 512)
    assert set(r1.follow[bounded, 2].tolist()) == {4, 8, 16, 64}                         # the budget is drawn
    assert (r1.follow[bounded, 2:] == r1.follow[bounded, 2:3]).all()                     # the same at every level
    assert 0.3 < float(r1.descent[bounded].float().mean()) < 0.7 and not r1.descent[~bounded].any()
    cut = ~normal & ~bounded
    assert abs(float(normal.float().mean()) - 0.4) < 0.04 and abs(float(bounded.float().mean()) - 0.2) < 0.04
    assert (r1.cap[cut] <= 64).all()
    f = r1.follow[cut]
    for row in f[:200]:
        zero = (row[2:] == 0).nonzero().squeeze(-1)
        if len(zero):                                                                    # zeros are the lowest levels
            assert zero.tolist() == list(range(len(zero)))
        assert (row[2 + len(zero):] == ALL).all()
    assert (r1.cap[cut & (r1.follow[:, 2] == 0)] == 0).all()                             # a cut above level 1: closed


# =================================================================== the model
#   M1  a tree model with every new part at its starting value is the concept-memory model (same weights), in
#       evaluation and in training with all rows read as normal;
#   M2  no look-ahead through the whole model: bounded reads, cut rows in training mode, the reasoner with nonzero
#       outputs, the plan, token updates;
#   M3  the reasoner learns from zero (its outputs get gradient, its inputs none yet), the auxiliary losses are
#       finite and reach the predictor; gradient checkpointing gives the same loss and gradients;
#   M4  the codebooks move only between forwards, and a short training run lowers the next-concept loss;
#   M5  short rows (no closed block) run, and every reasoner parameter stays in the graph.
from nn.perceiver_ar_lm import PerceiverARLM  # noqa: E402
from tests.test_latent_memory import cfg  # noqa: E402

CONCEPT = dict(message_boundary_token_id=-1, message_loop_rounds=2, global_nope=True, num_kv_heads=1,
               par_global_read="concept", concept_block=BLK, concept_per_block=PER, concept_sinks=2,
               concept_top_k=8, concept_iters=3)
# ------------------------------------------------------------------ T10 the top-down read
def _reads(tree, B, kind, cap):
    f = torch.full((B, tree.levels + 1), 2, dtype=torch.long)
    if kind == "one":
        f[:] = 1
    elif kind == "wide":
        f[:] = 5
    elif kind == "rows":                                                                 # each row its own bound
        f[0], f[1] = 1, 3
    elif kind.startswith("cut"):                                                         # nothing below level m
        f[:, 2:int(kind[3:]) + 1] = 0
    return RowReads(follow=f, cap=torch.full((B,), cap, dtype=torch.long), descent=torch.ones(B, dtype=torch.bool))


@pytest.mark.parametrize("docs", [False, True])
@pytest.mark.parametrize("scan", [False, True])
@pytest.mark.parametrize("kind,cap", [("two", 24), ("one", 24), ("wide", 24), ("rows", 24), ("two", 0), ("cut2", 0),
                                      ("cut3", 0), ("cut4", 0), ("two", 6)])
def test_the_top_down_read_equals_the_streamed_read(docs, kind, cap, scan):
    """A query that scores only the children of the nodes it followed reads what the dense bounded read reads: the
    same output for every query, for part of the queries, with token updates and wide summaries, and the same
    gradients (each chunk of queries its own gradient checkpoint)."""
    from nn.concept_tree import reads_top_down, sparse_index, tree_read_sparse, tree_read_stream

    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=21, docs=docs)                       # 37 blocks: levels 1 … 7
    B, S = doc.shape
    if docs:
        doc[1, 200:420] = 1                                                              # three documents in row 1
        doc[1, 420:] = 2
        sink, ds = _sink(doc)
    q, k, v = q.requires_grad_(), k.requires_grad_(), v.requires_grad_()
    tree = _tree(k, v, x, doc, sink)
    assert tree.levels >= 6
    vh = (0.5 * torch.randn(B, tree.n_entries, q.shape[2], q.shape[3])).requires_grad_() \
        if kind in ("two", "rows") else None                                # wide summaries, with their gradient
    tree.val_h = vh
    reads = _reads(tree, B, kind, cap)
    assert reads_top_down(reads, "lookahead")
    dv_tok = 0.3 * torch.randn(B, S, 1, k.shape[-1])
    kw = dict(tree=tree, reads=reads, doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24, width=12, dv_tok=dv_tok,
              scan=scan)                                                # scan: every concept scored for opening
    ref = tree_read_stream(q, k, v, route="descent", **kw)
    out = tree_read_sparse(q, k, v, **kw)
    torch.testing.assert_close(out, ref, atol=3e-5, rtol=1e-4)
    if scan and cap > 0 and kind in ("one", "two"):                     # it opens other tokens than the walk down
        other = tree_read_sparse(q, k, v, **{**kw, "scan": False})
        assert not torch.allclose(other, out, atol=1e-3)
    for ch in (5, 16, 48, 100):                                      # part of a block, one block, three, six and a bit
        torch.testing.assert_close(tree_read_sparse(q, k, v, chunk=ch, **kw), out, atol=2e-5, rtol=1e-4)
    part = tree_read_sparse(q[:, 300:411], k, v, q_offset=300, index=sparse_index(tree), **kw)
    torch.testing.assert_close(part, out[:, 300:411], atol=2e-5, rtol=1e-4)
    wrt = [q, k, v] + ([vh] if vh is not None and cap + int(kind.startswith("cut")) >= 0 else [])
    g_ref = torch.autograd.grad(ref.pow(2).sum(), wrt, retain_graph=True, allow_unused=True)
    g_out = torch.autograd.grad(out.pow(2).sum(), wrt, retain_graph=True, allow_unused=True)
    for a, b in zip(g_out, g_ref):
        assert (a is None) == (b is None)
        if a is not None:
            torch.testing.assert_close(a, b, atol=5e-4, rtol=5e-3)
    for ch in (48, 100):                                              # several blocks a chunk: the same gradients
        g_ch = torch.autograd.grad(tree_read_sparse(q, k, v, chunk=ch, **kw).pow(2).sum(), wrt, retain_graph=True,
                                   allow_unused=True)
        for a, b in zip(g_ch, g_ref):
            if a is not None:
                torch.testing.assert_close(a, b, atol=5e-4, rtol=5e-3)
    with torch.no_grad():                                                                # no gradient: no checkpoints
        torch.testing.assert_close(tree_read_sparse(q, k, v, **kw), out, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("pool", ["norm", "mass"])
@pytest.mark.parametrize("scan", [False, True])
def test_another_pooling_over_the_heads_keeps_the_two_reads_equal(pool, scan, monkeypatch):
    """`ROUTE_HEADS` (2026-12-27, test time): another pooling of a node's estimates over the heads follows other
    nodes, alike in the dense bounded read and the top-down read; with one head every pooling ranks alike."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=21)
    tree = _tree(k, v, x, doc, sink)
    B = doc.shape[0]
    kw = dict(tree=tree, reads=_reads(tree, B, "two", 24), doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24,
              width=12, scan=scan)
    with torch.no_grad():
        base = ct.tree_read_sparse(q, k, v, **kw)
        monkeypatch.setattr(ct, "ROUTE_HEADS", pool)
        ref = ct.tree_read_stream(q, k, v, route="descent", **kw)
        out = ct.tree_read_sparse(q, k, v, **kw)
    torch.testing.assert_close(out, ref, atol=3e-5, rtol=1e-4)
    assert not torch.allclose(out, base, atol=1e-3)                                      # it follows other nodes
    lg = torch.randn(2, 5, 1, 30)
    cand = torch.rand(2, 5, 30) > 0.3
    pooled = ct._pool_heads(lg, cand).masked_fill(~cand, -math.inf)
    assert torch.equal(pooled.argsort(dim=-1, descending=True, stable=True),
                       lg[:, :, 0].masked_fill(~cand, -math.inf).argsort(dim=-1, descending=True, stable=True))


@pytest.mark.parametrize("pool", ["max", "mass"])
@pytest.mark.parametrize("scan", [False, True])
def test_the_exact_ranking_follows_by_the_mass_a_nodes_concepts_hold(pool, scan, monkeypatch):
    """`ROUTE_EXACT` (2026-12-27, test time): each node's mass, summed up the tree from its concepts' own estimates,
    equals the direct sum over its member concepts (pooled over the heads); following by it changes the read, and
    with every node followed the read is as before."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=21)
    tree = _tree(k, v, x, doc, sink)
    B, S, h, d = q.shape
    C1, E = tree.n_concepts, tree.n_entries
    qp = torch.arange(S)
    qa = torch.cat([q, (q ** 2).sum(-1, keepdim=True) / (2 * d)], -1)
    keys1 = torch.cat([tree.key[:, :C1].float() / math.sqrt(d), tree.var[:, :C1, None]], -1).transpose(1, 2)
    logn = torch.where(tree.n > 0, tree.n.clamp_min(1.0).log(), torch.zeros_like(tree.n))
    monkeypatch.setattr(ct, "EXACT_ELEMS", 3 * C1)                                       # several query slices
    tab = ct.exact_node_mass(qa, qp, doc, tree, keys1, logn, pool)                       # [B, S, E − C1]
    # directly: each node's member concepts, through the parent links
    lg1 = ct.node_logit(q, tree, 0, C1)                                                  # [B, S, h, C1]
    ref = torch.full_like(tab, -math.inf)
    for b in range(B):
        anc = torch.full((C1, E), False)
        for c in range(C1):
            e = c
            while int(tree.pfrm[b, e]) < BIG:
                e = int(tree.par[b, e])
                anc[c, e] = True
        may = ((tree.frm[b, C1:][None] <= qp[:, None]) & (tree.n[b, C1:][None] > 0)
               & (tree.doc[b, C1:][None] == doc[b][:, None]))                            # [S, E − C1]
        per_h = torch.logsumexp(lg1[b][..., :, None].masked_fill(~anc[None, None, :, C1:], -math.inf), -2)
        per_h = per_h.masked_fill(~may[:, None, :], -math.inf)                           # [S, h, E − C1]
        if pool == "max":
            ref[b] = per_h.amax(1)
        else:
            sh = torch.empty_like(per_h)
            for lv in range(2, tree.levels + 1):
                lo, hi = (o - C1 for o in tree.span(lv))
                z = torch.logsumexp(per_h[..., lo:hi], -1, keepdim=True)
                sh[..., lo:hi] = per_h[..., lo:hi] - torch.where(torch.isfinite(z), z, torch.zeros_like(z))
            ref[b] = torch.logsumexp(sh, 1)
    fin = torch.isfinite(ref)
    assert torch.equal(fin, torch.isfinite(tab))
    torch.testing.assert_close(tab[fin], ref[fin], atol=1e-4, rtol=1e-4)
    kw = dict(tree=tree, reads=_reads(tree, B, "two", 24), doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24,
              width=12, scan=scan)
    every = RowReads(follow=torch.full((B, tree.levels + 1), 100, dtype=torch.long),
                     cap=torch.full((B,), 24, dtype=torch.long), descent=torch.ones(B, dtype=torch.bool))
    with torch.no_grad():
        base = ct.tree_read_sparse(q, k, v, **kw)
        base_all = ct.tree_read_sparse(q, k, v, **dict(kw, reads=every))
        monkeypatch.setattr(ct, "ROUTE_HEADS", pool)
        monkeypatch.setattr(ct, "ROUTE_EXACT", True)
        out = ct.tree_read_sparse(q, k, v, **kw)
        out_all = ct.tree_read_sparse(q, k, v, **dict(kw, reads=every))
        with pytest.raises(NotImplementedError):
            ct.tree_read_stream(q, k, v, route="descent", **kw)
    assert not torch.allclose(out, base, atol=1e-3)                                      # it follows other nodes
    torch.testing.assert_close(out_all, base_all, atol=3e-5, rtol=1e-4)


@pytest.mark.parametrize("pool", ["max", "mass"])
@pytest.mark.parametrize("scan", [False, True])
@pytest.mark.parametrize("depth", [1, 2])
def test_the_lookahead_ranking_follows_by_the_mass_a_nodes_children_hold(pool, scan, depth, monkeypatch):
    """`ROUTE_LOOK` (2026-12-27, test time): each node's score is the log-sum-exp of its descendants' own estimates
    `depth` levels down (the concepts' where that reaches them, so it equals the exact ranking there), pooled over
    the heads; following by it changes the read, with every node followed the read is as before, and it refuses to
    run with ROUTE_EXACT."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=21)
    tree = _tree(k, v, x, doc, sink)
    B, S, h, d = q.shape
    C1, E = tree.n_concepts, tree.n_entries
    assert tree.levels >= depth + 2                                                      # a level it changes
    qp = torch.arange(S)
    qa = torch.cat([q, (q ** 2).sum(-1, keepdim=True) / (2 * d)], -1)
    keys1 = torch.cat([tree.key[:, :C1].float() / math.sqrt(d), tree.var[:, :C1, None]], -1).transpose(1, 2)
    keysn = torch.cat([tree.key[:, C1:].float() / math.sqrt(d), tree.var[:, C1:, None]], -1).transpose(1, 2)
    logn = torch.where(tree.n > 0, tree.n.clamp_min(1.0).log(), torch.zeros_like(tree.n))
    monkeypatch.setattr(ct, "EXACT_ELEMS", 3 * C1)                                       # several query slices
    tab = ct.exact_node_mass(qa, qp, doc, tree, keys1, logn, pool, keys_nodes=keysn, depth=depth)
    exact = ct.exact_node_mass(qa, qp, doc, tree, keys1, logn, pool)
    # directly: each node's descendants `depth` levels down (or its concepts), through the parent links, each
    # scored by its own estimate
    lg = ct.node_logit(q, tree, 0, E)                                                    # [B, S, h, E]
    offs = [int(o) for o in tree.off]
    level = torch.zeros(E, dtype=torch.long)
    for lv in range(1, tree.levels + 1):
        level[offs[lv - 1]:offs[lv]] = lv
    ref = torch.full_like(tab, -math.inf)
    for b in range(B):
        may = ((tree.frm[b][None] <= qp[:, None]) & (tree.n[b][None] > 0)
               & (tree.doc[b][None] == doc[b][:, None]))                                 # [S, E]
        anc = torch.full((E, E), False)                                                  # [descendant, ancestor]
        for e in range(E):
            a = e
            while int(tree.pfrm[b, a]) < BIG:
                a = int(tree.par[b, a])
                anc[e, a] = True
        member = anc & (level[:, None] == (level[None, :] - depth).clamp_min(1))         # [member, node]
        own = lg[b].masked_fill(~may[:, None, :], -math.inf)                             # [S, h, E]
        per_h = torch.logsumexp(own[..., :, None].masked_fill(~member[None, None], -math.inf), -2)[..., C1:]
        per_h = per_h.masked_fill(~may[:, None, C1:], -math.inf)                         # [S, h, E − C1]
        if pool == "max":
            ref[b] = per_h.amax(1)
        else:
            sh = torch.empty_like(per_h)
            for lv in range(2, tree.levels + 1):
                lo, hi = (o - C1 for o in tree.span(lv))
                z = torch.logsumexp(per_h[..., lo:hi], -1, keepdim=True)
                sh[..., lo:hi] = per_h[..., lo:hi] - torch.where(torch.isfinite(z), z, torch.zeros_like(z))
            ref[b] = torch.logsumexp(sh, 1)
    fin = torch.isfinite(ref)
    assert torch.equal(fin, torch.isfinite(tab))
    torch.testing.assert_close(tab[fin], ref[fin], atol=1e-4, rtol=1e-4)
    lo2, hi2 = (o - C1 for o in tree.span(2))
    _, hi_x = (o - C1 for o in tree.span(depth + 1))
    torch.testing.assert_close(tab[..., lo2:hi_x], exact[..., lo2:hi_x])                 # down to the concepts: exact
    assert not torch.allclose(tab[..., hi_x:].nan_to_num(neginf=0.0), exact[..., hi_x:].nan_to_num(neginf=0.0))
    kw = dict(tree=tree, reads=_reads(tree, B, "two", 24), doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24,
              width=12, scan=scan)
    every = RowReads(follow=torch.full((B, tree.levels + 1), 100, dtype=torch.long),
                     cap=torch.full((B,), 24, dtype=torch.long), descent=torch.ones(B, dtype=torch.bool))
    with torch.no_grad():
        base_all = ct.tree_read_sparse(q, k, v, **dict(kw, reads=every))
        monkeypatch.setattr(ct, "ROUTE_HEADS", pool)
        monkeypatch.setattr(ct, "ROUTE_EXACT", True)
        out_ex = ct.tree_read_sparse(q, k, v, **kw)
        monkeypatch.setattr(ct, "ROUTE_LOOK", depth)
        with pytest.raises(ValueError):
            ct.tree_read_sparse(q, k, v, **kw)
        monkeypatch.setattr(ct, "ROUTE_EXACT", False)
        out = ct.tree_read_sparse(q, k, v, **kw)
        out_all = ct.tree_read_sparse(q, k, v, **dict(kw, reads=every))
        with pytest.raises(NotImplementedError):
            ct.tree_read_stream(q, k, v, route="descent", **kw)
    assert torch.isfinite(out).all()
    assert not torch.allclose(out, out_ex, atol=1e-3)                                    # not the exact ranking
    torch.testing.assert_close(out_all, base_all, atol=3e-5, rtol=1e-4)


@pytest.mark.parametrize("pool", ["max", "mass"])
@pytest.mark.parametrize("scan", [False, True])
def test_the_box_ranking_bounds_a_nodes_best_concept(pool, scan, monkeypatch):
    """`ROUTE_BOX` (2026-12-27, test time): each node's lo / hi are the least / largest key dimension over the
    non-empty concepts under it, its score Σ_i max(q_i lo_i, q_i hi_i) is at least its best concept's q·key and equals
    that sum computed directly; following by it changes the read, with every node followed the read is as before,
    and it refuses to run beside another ranking."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=21)
    tree = _tree(k, v, x, doc, sink)
    B, S, h, d = q.shape
    C1, E = tree.n_concepts, tree.n_entries
    qp = torch.arange(S)
    kc = tree.key[:, :C1].float() / math.sqrt(d)
    lo, hi = ct.box_bounds(tree, kc)                                                     # [B, E − C1, d]
    monkeypatch.setattr(ct, "EXACT_ELEMS", 3 * (E - C1))                                 # several query slices
    tab_h = []
    for hh in range(h):                                                                  # per head, pooled "max"
        tab_h.append(ct.box_node_score(q[:, :, hh:hh + 1], qp, doc, tree, lo, hi, "max"))
    for b in range(B):
        anc = torch.full((C1, E), False)
        for c in range(C1):
            e = c
            while int(tree.pfrm[b, e]) < BIG:
                e = int(tree.par[b, e])
                anc[c, e] = True
        anc &= (tree.n[b, :C1] > 0)[:, None]
        may = ((tree.frm[b, C1:][None] <= qp[:, None]) & (tree.n[b, C1:][None] > 0)
               & (tree.doc[b, C1:][None] == doc[b][:, None]))                            # [S, E − C1]
        for j in range(E - C1):
            mem = anc[:, C1 + j]
            if not bool(mem.any()):
                continue
            torch.testing.assert_close(lo[b, j], kc[b, mem].amin(0))
            torch.testing.assert_close(hi[b, j], kc[b, mem].amax(0))
        for hh in range(h):
            qh = q[b, :, hh].float()                                                     # [S, d]
            direct = (torch.maximum(qh[:, None, :] * lo[b][None], qh[:, None, :] * hi[b][None])).sum(-1)
            best = torch.where(anc[None, :, C1:], (qh @ kc[b].T)[:, :, None], torch.tensor(-math.inf)).amax(1)
            got = tab_h[hh][b]
            fin = torch.isfinite(got)
            assert torch.equal(fin, may & anc[:, C1:].any(0)[None])
            torch.testing.assert_close(got[fin], direct[fin], atol=1e-4, rtol=1e-4)
            assert bool((got[fin] >= best[fin] - 1e-4).all())                            # a bound on the best
    kw = dict(tree=tree, reads=_reads(tree, B, "two", 24), doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24,
              width=12, scan=scan)
    every = RowReads(follow=torch.full((B, tree.levels + 1), 100, dtype=torch.long),
                     cap=torch.full((B,), 24, dtype=torch.long), descent=torch.ones(B, dtype=torch.bool))
    with torch.no_grad():
        base = ct.tree_read_sparse(q, k, v, **kw)
        base_all = ct.tree_read_sparse(q, k, v, **dict(kw, reads=every))
        monkeypatch.setattr(ct, "ROUTE_HEADS", pool)
        monkeypatch.setattr(ct, "ROUTE_BOX", True)
        out = ct.tree_read_sparse(q, k, v, **kw)
        out_all = ct.tree_read_sparse(q, k, v, **dict(kw, reads=every))
        with pytest.raises(NotImplementedError):
            ct.tree_read_stream(q, k, v, route="descent", **kw)
        monkeypatch.setattr(ct, "ROUTE_LOOK", True)
        with pytest.raises(ValueError):
            ct.tree_read_sparse(q, k, v, **kw)
    assert torch.isfinite(out).all()
    assert not torch.allclose(out, base, atol=1e-3)                                      # it follows other nodes
    torch.testing.assert_close(out_all, base_all, atol=3e-5, rtol=1e-4)


@pytest.mark.parametrize("scan", [False, True])
def test_a_width_that_grows_with_the_position_reads_as_each_fixed_width(scan, monkeypatch):
    """`ROUTE_WIDTH` (2026-12-27, test time): with (1, ref) and a read bound of 2, the queries before 2·ref read as
    with one node followed a level, the later ones as with two; the streamed chooser refuses the switch."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=21)
    tree = _tree(k, v, x, doc, sink)
    B, S = doc.shape
    kw = dict(tree=tree, doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24, width=12, scan=scan)
    ref = 160
    with torch.no_grad():
        one = ct.tree_read_sparse(q, k, v, reads=_reads(tree, B, "one", 24), **kw)
        two = ct.tree_read_sparse(q, k, v, reads=_reads(tree, B, "two", 24), **kw)
        monkeypatch.setattr(ct, "ROUTE_WIDTH", (1, ref))
        out = ct.tree_read_sparse(q, k, v, reads=_reads(tree, B, "two", 24), **kw)
        with pytest.raises(NotImplementedError):
            ct.tree_read_stream(q, k, v, reads=_reads(tree, B, "two", 24), route="descent", **kw)
    torch.testing.assert_close(out[:, :2 * ref], one[:, :2 * ref], atol=3e-5, rtol=1e-4)
    torch.testing.assert_close(out[:, 2 * ref:], two[:, 2 * ref:], atol=3e-5, rtol=1e-4)
    assert not torch.allclose(one[:, 2 * ref:], two[:, 2 * ref:], atol=1e-3)           # the two widths differ there


def test_the_top_down_index_lists_children_and_roots():
    from nn.concept_tree import sparse_index

    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=3, docs=True)
    tree = _tree(k, v, None, doc, sink)
    ix = sparse_index(tree)
    for b in range(doc.shape[0]):
        for lv in range(1, tree.levels + 1):
            lo, hi = tree.span(lv)
            live = tree.frm[b, lo:hi] < BIG
            never = (live & (tree.pfrm[b, lo:hi] >= BIG)).nonzero().squeeze(-1) + lo
            got = ix["roots"][lv]
            assert sorted(never.tolist()) == sorted(got[0][b][got[1][b]].tolist() if got is not None else [])
            if lv == tree.levels:
                assert never.numel() == int(live.sum())                                  # the top: every node a root
                continue
            plo, phi = tree.span(lv + 1)
            order, start, count = (t[b] for t in ix["kids"][lv])
            for p in range(plo, phi):
                mine = ((tree.par[b, lo:hi] == p) & live & (tree.pfrm[b, lo:hi] < BIG)).nonzero().squeeze(-1) + lo
                s0, n = int(start[p - plo]), int(count[p - plo])
                assert sorted(mine.tolist()) == sorted(order[s0:s0 + n].tolist())


def _packed(B, S, seed, lo=6, hi=60):
    """[B, S] long: each row packed with short documents of lo … hi − 1 tokens (web text in a long row); row 1 ends
    in padding."""
    g = torch.Generator().manual_seed(seed)
    doc = torch.empty(B, S, dtype=torch.long)
    for b in range(B):
        p, d = 0, 0
        while p < S:
            n = int(torch.randint(lo, hi, (1,), generator=g))
            doc[b, p:p + n] = d
            p, d = p + n, d + 1
    doc[1, -20:] = -1
    return doc


@pytest.mark.parametrize("S", [592, 601])                                  # whole blocks, and a part block at the end
def test_a_block_of_queries_gets_every_root_its_queries_may_read(S):
    """`_root_blocks` (2026-12-17): each block of queries' range of the document-sorted roots holds every root any of
    its queries may follow or read (its document's, readable at its position) and no other document's."""
    from nn.concept_tree import _root_blocks, sparse_index

    q, k, v, x, doc, sink, ds = _inputs(S=S, seed=3)
    doc = _packed(*doc.shape, seed=7)
    sink, ds = _sink(doc)
    tree = _tree(k, v, None, doc, sink)
    ix = sparse_index(tree)
    B, S = doc.shape
    T = -(-S // BLK)
    n_all = n_blk = 0
    for lv in range(1, tree.levels + 1):
        if ix["roots"][lv] is None:
            assert ix["doc_roots"][lv] is None
            continue
        rid, rok = ix["roots"][lv]
        n_all += rid.shape[1]
        if ix["doc_roots"][lv] is None:                                  # only roots no query may read
            assert not bool((tree.doc.gather(1, rid) >= 0)[rok].any())
            continue
        frm = ix["doc_roots"][lv][1]
        assert bool((frm[:, 1:] >= frm[:, :-1]).all())                   # the range search's order: readable later
        ids, start, cnt, cmax = _root_blocks(ix["doc_roots"][lv], tree.cidx.groups.doc_start, BLK)
        assert len(cmax) == T and cmax == cnt.amax(0).tolist()
        n_blk += max(cmax)
        for b in range(B):
            row = rid[b][rok[b]]
            for t in range(T):
                mine = ids[b, int(start[b, t]):int(start[b, t]) + int(cnt[b, t])]
                docs = set(doc[b, t * BLK:(t + 1) * BLK].tolist()) - {-1}
                assert set(tree.doc[b, mine].tolist()) <= docs                           # its documents' only
                for p in range(t * BLK, min((t + 1) * BLK, S)):
                    if doc[b, p] < 0:
                        continue
                    need = row[(tree.doc[b, row] == doc[b, p]) & (tree.frm[b, row] <= p)]
                    assert set(need.tolist()) <= set(mine.tolist())
    assert n_blk * 3 < n_all                     # a block of queries scores a small share of the row's roots


@pytest.mark.parametrize("scan,rerank", [(False, 0), (True, 0), (True, 40)])
@pytest.mark.parametrize("kind,cap", [("two", 24), ("wide", 24), ("two", 0), ("cut2", 0), ("two", 6)])
def test_a_packed_row_reads_as_before_with_only_its_documents_roots(monkeypatch, scan, rerank, kind, cap):
    """A row packed with short documents (2026-12-17): scoring each block of queries against its own documents'
    roots only gives the read of every root of the row (`ROOTS_BY_DOC = False`, the read before) and the streamed
    read: the same outputs, for any chunk of queries, and the same gradients."""
    from nn.concept_tree import sparse_index, tree_read_sparse, tree_read_stream

    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=31)
    B, S = doc.shape
    doc = _packed(B, S, seed=5)
    sink, ds = _sink(doc)
    q, k, v = q.requires_grad_(), k.requires_grad_(), v.requires_grad_()
    tree = _tree(k, v, x, doc, sink)
    vh = (0.5 * torch.randn(B, tree.n_entries, q.shape[2], q.shape[3])).requires_grad_() if kind == "two" else None
    tree.val_h = vh
    reads = _reads(tree, B, kind, cap)
    dv_tok = 0.3 * torch.randn(B, S, 1, k.shape[-1])
    kw = dict(tree=tree, reads=reads, doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24, width=12, dv_tok=dv_tok,
              scan=scan)
    out = tree_read_sparse(q, k, v, rerank=rerank, **kw)
    monkeypatch.setattr(ct, "ROOTS_BY_DOC", False)
    ref = tree_read_sparse(q, k, v, rerank=rerank, **kw)
    monkeypatch.setattr(ct, "ROOTS_BY_DOC", True)
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=1e-4)
    if rerank == 0:
        torch.testing.assert_close(out, tree_read_stream(q, k, v, route="descent", **kw), atol=3e-5, rtol=1e-4)
    for ch in (5, 48, 100):
        torch.testing.assert_close(tree_read_sparse(q, k, v, rerank=rerank, chunk=ch, **kw), out, atol=2e-5,
                                   rtol=1e-4)
    part = tree_read_sparse(q[:, 300:411], k, v, rerank=rerank, q_offset=300, index=sparse_index(tree), **kw)
    torch.testing.assert_close(part, out[:, 300:411], atol=2e-5, rtol=1e-4)
    wrt = [q, k, v] + ([vh] if vh is not None else [])
    g_out = torch.autograd.grad(out.pow(2).sum(), wrt, retain_graph=True, allow_unused=True)
    g_ref = torch.autograd.grad(ref.pow(2).sum(), wrt, retain_graph=True, allow_unused=True)
    for a, b in zip(g_out, g_ref):
        assert (a is None) == (b is None)
        if a is not None:
            torch.testing.assert_close(a, b, atol=5e-4, rtol=5e-3)


def test_top_down_rows_are_all_bounded_and_by_descent():
    ids = torch.randint(3, 50, (64, 300))
    for step in (None, 7):
        r = row_reads(ids, 5, mix=(0.3, 0.4, 0.3), follow=8, top_k=32, block=16, step=step, top_down=True)
        assert bool(r.descent.all()) and not bool((r.follow[:, 2:] == ALL).any())
        assert set(r.follow[:, 5].tolist()) <= {0, 2, 4, 8, 32}
    r = row_reads(ids, 5, mix=(0.3, 0.4, 0.3), follow=8, top_k=32, block=16, top_down=True)
    old = row_reads(ids, 5, mix=(0.3, 0.4, 0.3), follow=8, top_k=32, block=16)
    assert torch.equal(r.cap, old.cap)                                                   # the same rows open nothing
    normal = (old.follow[:, 2:] == ALL).all(1) & (old.cap == 32)                         # not a closed book
    assert bool((r.follow[normal, 2:] == 32).all())                                      # as normal: 4 × follow
    cut = old.cap < 32
    assert torch.equal((r.follow[cut] == 0), (old.follow[cut] == 0))                     # the same levels cut


TREE = dict(concept_tree=True, tree_probes=P, tree_fan=FAN)
REASON = dict(tree_reasoner_layers=1, tree_reasoner_dim=16, tree_reasoner_heads=2, tree_plan=True)
AUX = dict(tree_next_concept=0.1, tree_route_loss=0.1, tree_codes_coarse=8, tree_codes_fine=16, tree_code_dim=8,
           tree_route_queries=16)


def _model(seed=0, warm=False, **kw):
    torch.manual_seed(seed)
    m = PerceiverARLM(cfg(**CONCEPT, **kw)).eval()
    for layer in m.layers:
        layer.attn.wo.weight.data.normal_(0, 0.2)
        layer.mlp.down.weight.data.normal_(0, 0.2)
    rs = m.layers[m.config.global_layer_index].attn.tree_reasoner
    if rs is not None and warm:                                                          # nonzero corrections and plan
        for lin in (rs.out_k, rs.out_v, rs.out_k1, rs.out_v1, rs.plan):
            if lin is not None:
                lin.weight.data.normal_(0, 0.2)
    return m


def _ids(S=192, B=2, seed=5):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, 60, (B, S), generator=g)


@pytest.mark.parametrize("kw", [TREE, {**TREE, **REASON}, {**TREE, **REASON, **AUX, "tree_token_update": True}],
                         ids=["read", "reasoner", "all"])
def test_a_fresh_tree_model_is_the_concept_model(kw):
    base = _model()
    m = _model(**kw)
    missing, unexpected = m.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all("tree_reasoner" in k for k in missing)
    ids = _ids()
    with torch.no_grad():
        torch.testing.assert_close(m(ids).logits, base(ids).logits, atol=1e-5, rtol=1e-4)
    m.train(), base.train()
    lm = m(ids, labels=ids).loss
    lb = base(ids, labels=ids).loss
    if "tree_next_concept" in kw:                                                        # the extra losses are added
        st = m.pop_train_stats()
        torch.testing.assert_close(torch.tensor(st["tree/next_word_loss"]), lb.detach().cpu(), atol=1e-5, rtol=1e-5)
        assert float(lm) > float(lb)
    else:
        torch.testing.assert_close(lm, lb, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kw", [
    {**TREE, "tree_follow": 2},
    {**TREE, "tree_follow": 1, "tree_route": "descent"},
    {**TREE, **REASON, "tree_follow": 2, "tree_token_update": True},
    {**TREE, **REASON, **AUX, "tree_row_mix": "0.2,0.3,0.5", "tree_train_follow": 2},
], ids=["bounded", "descent", "reasoner_bounded", "training_rows"])
def test_the_tree_model_never_reads_ahead(kw):
    m = _model(warm=True, **kw)
    if "tree_row_mix" in kw:
        m.train()                                                                        # the rows' draws are active
    ids = _ids(S=224, B=3)
    with torch.no_grad():
        base = m(ids).logits
        for t in range(40, 224, 23):
            ids2 = ids.clone()
            ids2[:, t:] = (ids2[:, t:] + 7) % 57 + 3
            d = (base - m(ids2).logits)[:, :t].abs().amax(-1)
            assert (d < 1e-4).all(), (t, d.nonzero()[:5].tolist())


def test_a_draw_per_step_is_the_same_for_every_row_and_changes_with_the_step():
    ids = _ids(S=224, B=6)
    seen = set()
    for step in range(1, 200):
        r = row_reads(ids, 5, mix=(0.4, 0.2, 0.4), follow=16, top_k=512, block=BLK, step=step)
        assert (r.follow == r.follow[:1]).all() and (r.cap == r.cap[:1]).all()
        seen.add((tuple(r.follow[0].tolist()), int(r.cap[0])))
    assert len(seen) >= 8                                                                # normal, 4 budgets, cuts
    normal = sum(1 for f, c in seen if all(x == ALL for x in f[2:]) and c == 512)
    assert normal == 1
    m = _model(**{**TREE, **REASON, **AUX, "tree_row_mix": "0.4,0.2,0.4", "tree_row_draw": "step"})
    att = m.layers[m.config.global_layer_index].attn
    m.train()
    m(ids, labels=ids).loss.backward()
    m(ids, labels=ids).loss.backward()
    assert att._tree_step == 2
    m.eval()
    m(ids)
    assert att._tree_step == 2                                                           # evaluation does not count


def test_the_scheduled_mix_moves_linearly_and_the_model_draws_from_it():
    from nn.concept_tree import scheduled_mix
    start, end = (0.0, 0.0, 1.0), (0.0, 0.8, 0.2)
    assert scheduled_mix(start, None, 0.5) == start and scheduled_mix(start, end, None) == start
    for p, want in ((0.0, start), (0.5, (0.0, 0.4, 0.6)), (1.0, end), (2.0, end)):
        assert all(abs(a - b) < 1e-9 for a, b in zip(scheduled_mix(start, end, p), want))
    with pytest.raises(ValueError):
        _model(**{**TREE, "tree_row_mix_end": "0.0,0.8,0.2"})                          # an end needs a start
    ids = _ids(S=224, B=4)
    m = _model(**{**TREE, **REASON, **AUX, "tree_row_mix": "0.0,0.0,1.0", "tree_row_mix_end": "0.0,1.0,0.0",
                  "tree_row_draw": "step"})
    att = m.layers[m.config.global_layer_index].attn
    m.train()
    cut_kinds = []
    for prog in (0.0, 1.0):
        m._train_progress = prog
        m(ids, labels=ids).loss.backward()
        assert att._tree_progress == prog
        cut_kinds.append(scheduled_mix(att.tree["row_mix"], att.tree["row_mix_end"], prog))
    assert cut_kinds == [(0.0, 0.0, 1.0), (0.0, 1.0, 0.0)]


def test_training_rows_draw_depends_on_the_row_only():
    """The draw must not change between a forward and its recomputation, nor between loop passes."""
    ids = _ids(S=224, B=6)
    a = row_reads(ids, 5, mix=(0.2, 0.3, 0.5), follow=2, top_k=8, block=BLK)
    ids2 = ids.clone()
    ids2[:, 2 * BLK:] = 3                                                                # only the first two blocks count
    b = row_reads(ids2, 5, mix=(0.2, 0.3, 0.5), follow=2, top_k=8, block=BLK)
    assert torch.equal(a.follow, b.follow) and torch.equal(a.cap, b.cap)
    assert len({tuple(r.tolist()) for r in a.follow}) > 1                                # rows differ


def test_the_reasoner_learns_from_zero_and_checkpointing_agrees():
    kw = {**TREE, **REASON, **AUX, "tree_row_mix": "0.4,0.2,0.4", "tree_train_follow": 2}
    import copy

    m = _model(**kw)
    att = m.layers[m.config.global_layer_index].attn
    rs = att.tree_reasoner
    ids = _ids(S=224, B=3)
    m.train()
    m2 = copy.deepcopy(m)                                                                # the same state, recomputed
    out = m(ids, labels=ids)
    out.loss.backward()
    st = m.pop_train_stats()
    assert all(math.isfinite(v) for v in st.values()) and st["tree/next_concept_fine"] > 0
    for lin in (rs.out_k, rs.out_v, rs.out_k1, rs.out_v1, rs.plan, rs.head_c, rs.head_f):
        assert lin.weight.grad is not None and float(lin.weight.grad.abs().sum()) > 0, lin
    assert float(rs.inp.weight.grad.abs().sum()) > 0                                     # through the predictor
    assert att.wk.weight.grad is not None and float(att.wk.weight.grad.abs().sum()) > 0
    g_ref = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    loss_ref = float(out.loss)
    m2.gradient_checkpointing_enable()
    out2 = m2(ids, labels=ids)
    out2.loss.backward()
    assert abs(float(out2.loss) - loss_ref) < 1e-5
    worst = 0.0
    for n, p in m2.named_parameters():
        if n in g_ref:
            assert p.grad is not None, n
            worst = max(worst, float((p.grad - g_ref[n]).abs().max() / g_ref[n].abs().max().clamp_min(1e-8)))
    assert worst < 2e-3, worst


def test_codebooks_move_between_forwards_and_the_prediction_improves():
    kw = {**TREE, **REASON, **AUX}
    m = _model(**kw)
    rs = m.layers[m.config.global_layer_index].attn.tree_reasoner
    ids = _ids(S=224, B=4)
    m.train()
    book0 = rs.book_f.clone()
    m(ids, labels=ids)
    assert torch.equal(rs.book_f, book0) and float(rs.pend_f.abs().sum()) > 0            # kept for the next forward
    m(ids, labels=ids)
    assert not torch.equal(rs.book_f, book0)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = last = None
    for step in range(30):
        opt.zero_grad()
        m(ids, labels=ids).loss.backward()
        opt.step()
        st = m.pop_train_stats()
        nc = st["tree/next_concept_coarse"] + st["tree/next_concept_fine"]
        first = nc if first is None else first
        last = nc
    assert last < first - 0.05, (first, last)
    m.eval()
    with torch.no_grad():
        assert torch.isfinite(m(ids).logits).all()
    book1 = rs.book_f.clone()
    m(ids)                                                                               # evaluation moves nothing
    assert torch.equal(rs.book_f, book1)


def test_memory_modes_switch_the_tree_read_and_put_it_back():
    from evaluation.long_context_use import memory_mode

    m = _model(warm=True, **{**TREE, **REASON})
    att = m.layers[m.config.global_layer_index].attn
    ids = _ids(S=224, B=2)
    with torch.no_grad():
        on = m(ids).logits
        outs = {}
        for mode in ("tree1", "descent1", "cut1", "cut3", "sumonly"):
            with memory_mode(m, mode):
                outs[mode] = m(ids).logits
            assert (att.tree["follow"], att.tree["route"], att.tree["cut"]) == (0, "lookahead", 0)
            assert not torch.allclose(outs[mode][:, 64:], on[:, 64:], atol=1e-4), mode
        torch.testing.assert_close(outs["cut1"], outs["sumonly"], atol=1e-5, rtol=1e-4)   # the closed book
        torch.testing.assert_close(m(ids).logits, on)
    with pytest.raises(ValueError, match="tree read"):
        with memory_mode(_model(), "tree4"):
            pass


@pytest.mark.parametrize("kw", [{}, {"tree_follow": 2}, {"tree_follow": 1, "tree_route": "descent"}],
                         ids=["flat", "bounded", "descent"])
def test_the_list_switch_reads_the_same(kw):
    m = _model(warm=True, **{**TREE, **REASON, "tree_token_update": True, **kw})
    ids = _ids(S=224, B=2)
    with torch.no_grad():
        want = m(ids).logits
        with m.open_impl("list"):
            got = m(ids).logits
    torch.testing.assert_close(got, want, atol=2e-4, rtol=1e-3)


def test_a_model_cast_to_another_float_type_still_reads_and_decodes():
    """Generation casts the model (bf16 on a GPU); buffers and fp32 intermediates must not clash. Here: fp64."""
    from nn.incremental import IncrementalDecoder

    m = _model(warm=True, **{**TREE, **REASON, **AUX, "tree_follow": 2, "tree_token_update": True}).double()
    ids = _ids(S=224, B=2)
    with torch.no_grad():
        out = m(ids).logits
        assert torch.isfinite(out).all()
        dec = IncrementalDecoder(m)
        buf = torch.zeros(2, 232, dtype=torch.long)
        buf[:, :224] = ids
        doc = torch.full((2, 232), -1, dtype=torch.long)
        doc[:, :224] = 0
        dec.prefill(buf, doc, 224)
        h = dec.step(torch.tensor([5, 9]))
        assert torch.isfinite(h).all()
    m.train()                                                                            # and it still trains
    loss = m(ids, labels=ids).loss
    loss.backward()
    assert torch.isfinite(loss)


def test_the_plan_from_the_predictor_trains_it_and_never_reads_ahead():
    kw = {**TREE, **REASON, "tree_reasoner_keys": False, "tree_plan_from": "pred", "tree_predict_ahead": 2,
          "tree_next_concept": 0.1, "tree_aux_detach": True, "tree_codes_coarse": 8, "tree_codes_fine": 16,
          "tree_code_dim": 8}
    m = _model(warm=True, **kw)
    rs = m.layers[m.config.global_layer_index].attn.tree_reasoner
    rs.pred.weight.data.normal_(0, 0.2)
    ids = _ids(S=224, B=2)
    with torch.no_grad():                                                                # no look-ahead
        base = m(ids).logits
        for t in range(40, 224, 31):
            ids2 = ids.clone()
            ids2[:, t:] = (ids2[:, t:] + 7) % 57 + 3
            assert ((base - m(ids2).logits)[:, :t].abs().amax(-1) < 1e-4).all(), t
    m.train()
    m(ids, labels=ids).loss.backward()
    assert float(rs.pred.weight.grad.abs().sum()) > 0 and float(rs.plan.weight.grad.abs().sum()) > 0
    assert rs.out_k.weight.grad is None or float(rs.out_k.weight.grad.abs().sum()) == 0   # no key corrections
    st = m.pop_train_stats()
    assert st["tree/next_concept_fine"] > 0


# ------------------------------------------------------------------ wide summaries
WIDE = dict(tree_wide=True)


def _warm_writer(m, std=0.3):
    wr = m.layers[m.config.global_layer_index].attn.tree_writer
    wr.weight.data.normal_(0, std)
    return wr


def test_wide_summaries_start_as_the_concept_model_and_learn():
    base = _model()
    m = _model(**{**TREE, **WIDE})
    missing, unexpected = m.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all("tree_writer" in k for k in missing)
    ids = _ids()
    with torch.no_grad():
        torch.testing.assert_close(m(ids).logits, base(ids).logits, atol=1e-5, rtol=1e-4)
    wr = m.layers[m.config.global_layer_index].attn.tree_writer
    m.train()
    m(ids, labels=ids).loss.backward()
    assert float(wr.weight.grad.abs().sum()) > 0                                         # learns from zero
    _warm_writer(m)
    m.eval()
    with torch.no_grad():
        assert not torch.allclose(m(ids).logits[:, 64:], base(ids).logits[:, 64:], atol=1e-3)


@pytest.mark.parametrize("kw", [{}, {"tree_follow": 2}, {"tree_follow": 1, "tree_route": "descent"},
                                {**REASON, "tree_follow": 2}], ids=["flat", "bounded", "descent", "reasoner"])
def test_wide_summaries_never_read_ahead_and_the_three_reads_agree(kw):
    from nn.incremental import IncrementalDecoder

    m = _model(warm=True, **{**TREE, **WIDE, **kw})
    _warm_writer(m)
    ids = _ids(S=224, B=2)
    with torch.no_grad():
        base = m(ids).logits
        for t in range(40, 224, 37):
            ids2 = ids.clone()
            ids2[:, t:] = (ids2[:, t:] + 7) % 57 + 3
            assert ((base - m(ids2).logits)[:, :t].abs().amax(-1) < 1e-4).all(), t
        with m.open_impl("list"):                                                        # the streamed read
            torch.testing.assert_close(m(ids).logits, base, atol=2e-4, rtol=1e-3)
        # the cached decoder: each step is the full forward's state
        L0, S = 200, 224
        buf = torch.zeros(2, S, dtype=torch.long)
        buf[:, :L0] = ids[:, :L0]
        doc = torch.full((2, S), -1, dtype=torch.long)
        doc[:, :L0] = 0
        dec = IncrementalDecoder(m)
        dec.prefill(buf.clone(), doc.clone(), L0)
        for t in range(L0, S):
            h = dec.step(ids[:, t])
            buf[:, t], doc[:, t] = ids[:, t], 0
            ref = m.hidden_states(buf, doc_ids=doc)[:, t]
            h = h[:, -1] if h.dim() == 3 else h
            assert float((h - ref).abs().max()) < 2e-4, t


# ------------------------------------------------------------------ the top-down read in the model
SPARSE = dict(tree_sparse=True, tree_follow=2, tree_route="descent")


@pytest.mark.parametrize("kw", [{}, WIDE, REASON, {"tree_follow": 1}, {"tree_scan": True},
                                {"tree_scan": True, "tree_follow": 1}],
                         ids=["read", "wide", "reasoner", "one", "scan", "scan_one"])
def test_a_top_down_model_reads_what_the_bounded_model_reads(kw):
    """tree_sparse changes how a bounded read by descent is computed, not what it reads; it never reads ahead; a
    read the top-down path cannot make (every node followed) is still the concept read."""
    cfg_kw = {**TREE, **SPARSE, **kw}
    dense = _model(warm=True, **{**cfg_kw, "tree_sparse": False})
    m = _model(warm=True, **cfg_kw)
    m.load_state_dict(dense.state_dict())
    if "tree_wide" in kw:
        for mm in (m, dense):
            _warm_writer(mm)
        m.load_state_dict(dense.state_dict())
    ids = _ids(S=224, B=2)
    with torch.no_grad():
        base = m(ids).logits
        torch.testing.assert_close(base, dense(ids).logits, atol=2e-4, rtol=1e-3)
        for t in range(40, 224, 37):
            ids2 = ids.clone()
            ids2[:, t:] = (ids2[:, t:] + 7) % 57 + 3
            assert ((base - m(ids2).logits)[:, :t].abs().amax(-1) < 1e-4).all(), t
        att = m.layers[m.config.global_layer_index].attn
        att.tree["follow"], att.tree["route"] = 0, "lookahead"                           # every node followed
        datt = dense.layers[dense.config.global_layer_index].attn
        datt.tree["follow"], datt.tree["route"] = 0, "lookahead"
        torch.testing.assert_close(m(ids).logits, dense(ids).logits, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("kw", [{}, WIDE, {"tree_follow": 1}, {"tree_scan": True}], ids=["read", "wide", "one", "scan"])
def test_cached_decoding_of_a_top_down_model(kw):
    """The cached decoder (one query at a time, its own read) writes the top-down forward's states."""
    from nn.incremental import IncrementalDecoder

    m = _model(warm=True, **{**TREE, **SPARSE, **kw})
    if "tree_wide" in kw:
        _warm_writer(m)
    ids = _ids(S=224, B=2)
    L0, S = 200, 224
    buf = torch.zeros(2, S, dtype=torch.long)
    buf[:, :L0] = ids[:, :L0]
    doc = torch.full((2, S), -1, dtype=torch.long)
    doc[:, :L0] = 0
    with torch.no_grad():
        dec = IncrementalDecoder(m)
        dec.prefill(buf.clone(), doc.clone(), L0)
        for t in range(L0, S):
            h = dec.step(ids[:, t])
            buf[:, t], doc[:, t] = ids[:, t], 0
            ref = m.hidden_states(buf, doc_ids=doc)[:, t]
            h = h[:, -1] if h.dim() == 3 else h
            assert float((h - ref).abs().max()) < 2e-4, t


@pytest.mark.parametrize("scan", [False, True])
@pytest.mark.parametrize("window,overlap", [(128, 64), (160, 96), (96, 48)])
def test_streamed_reading_gives_the_single_forward_states(window, overlap, scan):
    """A long row read window by window, the reading layer's keys and values carried along: the states of the single
    forward (the local layers' reach is inside the overlap), for every position and for the last ones only."""
    m = _model(warm=True, **{**TREE, **SPARSE, "tree_scan": scan})
    ids = _ids(S=592, B=2)
    with torch.no_grad():
        ref = m.hidden_states(ids)
        out = m.hidden_states_streamed(ids, window=window, overlap=overlap)
        assert out.shape == ref.shape
        # a choice among many candidates can sit on a near tie, which a rounding difference of the carried keys
        # flips for a query: a handful of numbers may differ a little (seen with the scan: 12 of 37,888 by 0.002)
        d = (out - ref).abs()
        assert float((d > 3e-4).float().mean()) < 2e-3 and float(d.max()) < 0.05, (float(d.max()), int((d > 3e-4).sum()))
        last = m.hidden_states_streamed(ids, window=window, overlap=overlap, keep_last=40)
        assert float((last - out[:, -40:]).abs().max()) < 1e-5
        assert m.layers[m.config.global_layer_index].attn.stream is None
        torch.testing.assert_close(m.hidden_states(ids), ref, atol=1e-6, rtol=1e-6)      # nothing left behind
    with pytest.raises(ValueError):
        m.hidden_states_streamed(ids, window=100, overlap=48)


@pytest.mark.parametrize("scan", [False, True])
def test_spans_after_opened_tokens_stay_causal_and_inside_the_cap(scan):
    """tree_span: an opened token brings the tokens after it. The read stays causal, differs from the plain one, and
    with a span of 0 it is the plain one."""
    from nn.concept_tree import tree_read_sparse

    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=31, docs=True)
    B, S = doc.shape
    tree = _tree(k, v, x, doc, sink)
    reads = _reads(tree, B, "two", 24)
    kw = dict(tree=tree, reads=reads, doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24, width=12, scan=scan)
    plain = tree_read_sparse(q, k, v, **kw)
    torch.testing.assert_close(tree_read_sparse(q, k, v, span=0, **kw), plain)
    out = tree_read_sparse(q, k, v, span=3, **kw)
    assert not torch.allclose(out, plain, atol=1e-3)
    for ch in (5, 48):
        torch.testing.assert_close(tree_read_sparse(q, k, v, span=3, chunk=ch, **kw), out, atol=2e-5, rtol=1e-4)
    # values of positions a query may not read (its own window is read raw; nothing after it) do not reach it
    for t in (200, 400):
        v2 = v.clone()
        v2[:, t:] += 5.0
        out2 = tree_read_sparse(q, k, v2, span=3, **kw)
        assert float((out2 - out)[:, :t].abs().max()) < 1e-4


def test_the_rerank_opens_by_the_best_member_token():
    """tree_rerank: the scan's candidates are put in the order of their best member token's own score. With a budget
    that opens every candidate anyway the read is unchanged; with a small one it differs, stays causal, does not
    depend on the chunking, and the token that scores best for a query is always among its opened tokens."""
    import nn.concept_tree as ctm
    from nn.concept_tree import tree_read_sparse

    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=31, docs=True)
    B, S = doc.shape
    tree = _tree(k, v, x, doc, sink)
    C1 = tree.n_concepts
    base = dict(tree=tree, doc=doc, ds=ds, n_sinks=2, key_valid=None, scan=True)
    big = dict(reads=_reads(tree, B, "two", 4096), top_k=4096, width=C1, **base)
    torch.testing.assert_close(tree_read_sparse(q, k, v, rerank=C1, **big), tree_read_sparse(q, k, v, **big),
                               atol=2e-5, rtol=1e-4)
    kw = dict(reads=_reads(tree, B, "two", 24), top_k=24, width=6, **base)
    plain = tree_read_sparse(q, k, v, **kw)
    torch.testing.assert_close(tree_read_sparse(q, k, v, rerank=0, **kw), plain)
    out = tree_read_sparse(q, k, v, rerank=C1, **kw)
    assert not torch.allclose(out, plain, atol=1e-3)
    for ch in (5, 48):
        torch.testing.assert_close(tree_read_sparse(q, k, v, rerank=C1, chunk=ch, **kw), out, atol=2e-5, rtol=1e-4)
    for t in (200, 400):
        v2 = v.clone()
        v2[:, t:] += 5.0
        assert float((tree_read_sparse(q, k, v2, rerank=C1, **kw) - out)[:, :t].abs().max()) < 1e-4
    # the last queries: the token of their document, before their window, that scores best (any head) is opened
    n = 6
    qp = torch.arange(S - n, S)
    sc = torch.einsum("bnhd,bsd->bnhs", q[:, S - n:], k[:, :, 0]).amax(2)                 # [B, n, S]
    at = torch.arange(S)
    may = ((at[None, None, :] <= (qp - BLK)[None, :, None]) & (doc[:, None, :] == doc[:, qp][..., None])
           & ~sink[:, None, :])
    best = sc.masked_fill(~may, float("-inf")).argmax(-1)                                # [B, n]
    for b in range(B):
        for i in range(n):
            ctm.WATCH = {"q0": S - n + i, "pos": best[b, i:i + 1], "log": []}
            try:
                tree_read_sparse(q, k, v, rerank=C1, **kw)
                (wq, hit, _), = [e for e in ctm.WATCH["log"]][-1:]
            finally:
                ctm.WATCH = None
            assert bool(hit[b, 0, 0]), (b, i)


def test_cached_decoding_and_streaming_with_the_rerank():
    """The cached decoder and the streamed read make the re-ranked choice of the single forward."""
    from nn.incremental import IncrementalDecoder

    m = _model(warm=True, **{**TREE, **SPARSE, "tree_scan": True, "tree_rerank": 16})
    plain = _model(warm=True, **{**TREE, **SPARSE, "tree_scan": True})
    plain.load_state_dict(m.state_dict())
    ids = _ids(S=224, B=2)
    L0, S = 200, 224
    buf = torch.zeros(2, S, dtype=torch.long)
    buf[:, :L0] = ids[:, :L0]
    doc = torch.full((2, S), -1, dtype=torch.long)
    doc[:, :L0] = 0
    with torch.no_grad():
        assert not torch.allclose(m.hidden_states(ids), plain.hidden_states(ids), atol=1e-4)
        dec = IncrementalDecoder(m)
        dec.prefill(buf.clone(), doc.clone(), L0)
        for t in range(L0, S):
            h = dec.step(ids[:, t])
            buf[:, t], doc[:, t] = ids[:, t], 0
            ref = m.hidden_states(buf, doc_ids=doc)[:, t]
            h = h[:, -1] if h.dim() == 3 else h
            assert float((h - ref).abs().max()) < 2e-4, t
        long = _ids(S=592, B=2)
        ref = m.hidden_states(long)
        d = (m.hidden_states_streamed(long, window=128, overlap=64) - ref).abs()
        assert float((d > 3e-4).float().mean()) < 2e-3 and float(d.max()) < 0.05, (float(d.max()), int((d > 3e-4).sum()))


def test_a_top_down_model_trains_and_checkpointing_agrees():
    cfg_kw = {**TREE, **SPARSE, **WIDE, "tree_row_mix": "0.3,0.4,0.3", "tree_train_follow": 2}
    m = _model(warm=True, **cfg_kw).train()
    _warm_writer(m)
    twin = copy.deepcopy(m)
    twin.gradient_checkpointing_enable()
    ids = _ids(S=224, B=3)
    a, b = m(ids, labels=ids), twin(ids, labels=ids)
    torch.testing.assert_close(a.loss, b.loss, atol=1e-5, rtol=1e-5)
    a.loss.backward()
    b.loss.backward()
    n = 0
    for (name, p), (_, p2) in zip(m.named_parameters(), twin.named_parameters()):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, p2.grad, atol=1e-5, rtol=2e-3, msg=name)
            n += int(p.grad.abs().sum() > 0)
    assert n > 10 and float(m.layers[m.config.global_layer_index].attn.tree_writer.weight.grad.abs().sum()) > 0
    # the recomputation took every read's output from the forward pass; without checkpointing nothing was taken
    g = m.config.global_layer_index
    assert len(twin.layers[g].attn._sparse_seen) == 0 and len(m.layers[g].attn._sparse_seen) >= 1


def test_short_rows_run_and_keep_the_reasoner_in_the_graph():
    m = _model(**{**TREE, **REASON, **AUX})
    rs = m.layers[m.config.global_layer_index].attn.tree_reasoner
    ids = _ids(S=40, B=2)                                                                # no closed block
    m.train()
    out = m(ids, labels=ids)
    out.loss.backward()
    assert math.isfinite(float(out.loss))
    assert all(p.grad is not None for p in rs.parameters())


def test_run10_learned_summaries_train_on_the_top_down_read():
    """Run 10 (2026-11-29): run 8's read (top-down, every concept scored for opening, re-ranked, every row a bounded
    read) with the reasoner's corrections and the next-concept and route losses, no plan, the next-concept loss off
    the reasoned states (aux_detach). A fresh model is run 8's model; training reaches the reasoner's outputs and the
    prediction heads; gradient checkpointing gives the same loss."""
    import copy

    base_kw = {**TREE, **SPARSE, "tree_scan": True, "tree_rerank": 16, "tree_row_mix": "0.0,1.0,0.0",
               "tree_train_follow": 2}
    kw = {**base_kw, **REASON, **AUX, "tree_plan": False, "tree_aux_detach": True}
    base = _model(**base_kw)
    m = _model(**kw)
    missing, unexpected = m.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all("tree_reasoner" in k for k in missing)
    ids = _ids(S=224, B=3)
    with torch.no_grad():
        torch.testing.assert_close(m(ids).logits, base(ids).logits, atol=1e-5, rtol=1e-4)
    rs = m.layers[m.config.global_layer_index].attn.tree_reasoner
    m.train()
    m2 = copy.deepcopy(m)
    out = m(ids, labels=ids)
    out.loss.backward()
    st = m.pop_train_stats()
    assert all(math.isfinite(v) for v in st.values()) and st["tree/next_concept_fine"] > 0
    for lin in (rs.out_k, rs.out_v, rs.out_k1, rs.out_v1, rs.head_c, rs.head_f):
        assert lin.weight.grad is not None and float(lin.weight.grad.abs().sum()) > 0, lin
    m2.gradient_checkpointing_enable()
    out2 = m2(ids, labels=ids)
    out2.loss.backward()
    assert abs(float(out2.loss) - float(out.loss)) < 1e-5


@pytest.mark.parametrize("wide", [True, False], ids=["wide", "nowide"])
def test_the_summary_stage_trains_only_the_writer(wide):
    """The summary stage (2026-11-29): run 8's read, half the rows cut at a drawn level (summaries only), the reasoner
    (and the wide writer) the only weights that train. Every frozen weight gets no gradient; the writer's outputs do."""
    from training.train_concept_pretraining import freeze_all_but

    kw = {**TREE, **SPARSE, "tree_scan": True, "tree_rerank": 16, "tree_row_mix": "0.0,0.5,0.5",
          "tree_train_follow": 2, **REASON, **AUX, "tree_plan": False, "tree_aux_detach": True}
    if wide:
        kw.update(WIDE)
    m = _model(**kw)
    g = m.config.global_layer_index
    keep = f"layers.{g}.attn.tree_reasoner." + (f",layers.{g}.attn.tree_writer." if wide else "")
    freeze_all_but(m, keep)
    m.train()
    ids = _ids(S=224, B=4)
    m(ids, labels=ids).loss.backward()
    att = m.layers[g].attn
    for n, p in m.named_parameters():
        if not any(n.startswith(t) for t in keep.split(",")):
            assert p.grad is None, n
    rs = att.tree_reasoner
    for lin in (rs.out_k, rs.out_v, rs.out_k1, rs.out_v1):
        assert lin.weight.grad is not None and float(lin.weight.grad.abs().sum()) > 0, lin
    if wide:
        assert att.tree_writer.weight.grad is not None and float(att.tree_writer.weight.grad.abs().sum()) > 0


@pytest.mark.parametrize("ckpt", [False, True], ids=["plain", "checkpointed"])
def test_summary_distillation_trains_the_writer_toward_the_full_read(ckpt):
    """tree_sum_distill (2026-11-29): every training row is also read through summaries only (cut at a drawn level,
    no token opened); that read's output regresses the normal read's (stop-gradient). With the body frozen only the
    writer learns; the loss is logged; evaluation is unchanged; the loss falls when the writer trains on it alone;
    gradient checkpointing gives the same loss."""
    import copy

    from training.train_concept_pretraining import freeze_all_but

    kw = {**TREE, **SPARSE, "tree_scan": True, "tree_rerank": 16, "tree_row_mix": "0.0,1.0,0.0",
          "tree_train_follow": 2, **REASON, **AUX, "tree_plan": False, "tree_aux_detach": True, **WIDE,
          "tree_sum_distill": 1.0}
    base = _model(**{k: v for k, v in kw.items() if k != "tree_sum_distill"})
    m = _model(**kw)
    m.load_state_dict(base.state_dict())
    ids = _ids(S=224, B=4)
    with torch.no_grad():
        torch.testing.assert_close(m(ids).logits, base(ids).logits, atol=1e-5, rtol=1e-4)
    g = m.config.global_layer_index
    freeze_all_but(m, f"layers.{g}.attn.tree_reasoner.,layers.{g}.attn.tree_writer.")
    if ckpt:
        m.gradient_checkpointing_enable()
    m.train()
    m2 = copy.deepcopy(m)
    out = m(ids, labels=ids)
    out.loss.backward()
    st = m.pop_train_stats()
    assert math.isfinite(st["tree/sum_distill"]) and st["tree/sum_distill"] > 0
    att = m.layers[g].attn
    assert float(att.tree_writer.weight.grad.abs().sum()) > 0
    assert float(att.tree_reasoner.out_v.weight.grad.abs().sum()) > 0
    for n, p in m.named_parameters():
        if "tree_reasoner" not in n and "tree_writer" not in n:
            assert p.grad is None, n
    # the writer alone on the distillation loss: the summaries-only read moves toward the full read
    att2 = m2.layers[g].attn
    att2.tree["next_concept"], att2.tree["route_loss"] = 0.0, 0.0
    m2.config.tree_next_concept, m2.config.tree_route_loss = 0.0, 0.0
    opt = torch.optim.Adam([p for p in m2.parameters() if p.requires_grad], lr=3e-3)
    first = last = None
    for _ in range(25):
        opt.zero_grad()
        m2(ids, labels=ids).loss.backward()
        opt.step()
        sd = m2.pop_train_stats()["tree/sum_distill"]
        first = sd if first is None else first
        last = sd
    assert last < first * 0.95, (first, last)                                         # 0.083 → 0.077 here


def test_kl_distillation_trains_the_writer_and_checkpointing_recomputes_the_closed_read():
    """tree_kl_distill (2026-11-29): a second forward with every tree read summaries-only; its next-token
    distribution at sampled positions is pulled toward the normal forward's. Only the writer learns with the body
    frozen; the loss and the writer's gradients are the same with gradient checkpointing (each layer is recomputed
    from the arguments it was called with, so the recomputation reads summaries-only too); the KL falls when the
    writer trains."""
    import copy

    from training.train_concept_pretraining import freeze_all_but

    kw = {**TREE, **SPARSE, "tree_scan": True, "tree_rerank": 16, "tree_row_mix": "0.0,1.0,0.0",
          "tree_train_follow": 2, **REASON, "tree_plan": False, **WIDE, "tree_kl_distill": 1.0,
          "tree_kl_positions": 64}
    m = _model(**kw)
    g = m.config.global_layer_index
    keep = f"layers.{g}.attn.tree_reasoner.,layers.{g}.attn.tree_writer."
    freeze_all_but(m, keep)
    _warm_writer(m)
    rs = m.layers[g].attn.tree_reasoner
    for lin in (rs.out_k, rs.out_v, rs.out_k1, rs.out_v1):
        lin.weight.data.normal_(0, 0.05)
    ids = _ids(S=224, B=3)
    m.train()
    m2 = copy.deepcopy(m)
    out = m(ids, labels=ids)
    out.loss.backward()
    st = m.pop_train_stats()
    assert math.isfinite(st["tree/kl_distill"]) and st["tree/kl_distill"] > 0
    for n, p in m.named_parameters():
        if not any(n.startswith(t) for t in keep.split(",")):
            assert p.grad is None, n
    g_ref = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m2.gradient_checkpointing_enable()
    out2 = m2(ids, labels=ids)
    out2.loss.backward()
    assert abs(float(out2.loss) - float(out.loss)) < 1e-5
    worst = max(float((p.grad - g_ref[n]).abs().max() / g_ref[n].abs().max().clamp_min(1e-8))
                for n, p in m2.named_parameters() if n in g_ref)
    assert worst < 2e-3, worst
    m3 = copy.deepcopy(m)
    m3.config.tree_kl_distill = 3000.0                                                  # the KL dominates the step (it is ~2e-4 here)
    opt = torch.optim.Adam([p for p in m3.parameters() if p.requires_grad], lr=3e-3)
    first = last = None
    for _ in range(25):
        opt.zero_grad()
        m3(ids, labels=ids).loss.backward()
        opt.step()
        kl = m3.pop_train_stats()["tree/kl_distill"]
        first = kl if first is None else first
        last = kl
    assert last < first, (first, last)
    m3.eval()
    with torch.no_grad():
        assert torch.isfinite(m3(ids).logits).all()


def test_closed_read_sumonly_trains_the_read_the_release_tests_score():
    """tree_closed_read "sumonly" (2026-11-30): the KL student pass reads as long_context_use.memory_mode('sumonly')
    does (every level, tree_follow nodes, nothing opened), so its next-token distribution in training equals the
    release tests' summaries-only read on the same rows; "drawn" (a cut level per row, its bound tied to it) does
    not. The KL still trains only the writer and still falls."""
    import copy

    import torch.nn.functional as F

    from evaluation.long_context_use import memory_mode
    from training.train_concept_pretraining import freeze_all_but

    kw = {**TREE, **SPARSE, "tree_scan": True, "tree_rerank": 16, "tree_row_mix": "0.0,1.0,0.0",
          "tree_train_follow": 2, **REASON, "tree_plan": False, **WIDE, "tree_kl_distill": 1.0,
          "tree_kl_positions": 64, "tree_follow": 3}
    ids = _ids(S=448, B=3)

    def student_logits(m):
        seen = {}
        run = m._run_layers

        def spy(x, *a, **k):
            out = run(x, *a, **k)
            if getattr(x, "_tree_closed", False):
                seen["x"] = out
            return out

        m._run_layers = spy
        try:
            with torch.no_grad():
                m(ids, labels=ids)
        finally:
            m._run_layers = run
        hw, hi = m._head_parts()
        lg = F.linear(hi(m.final_norm(seen["x"])), hw).float()
        if m.config.logit_softcap:
            lg = m.config.logit_softcap * torch.tanh(lg / m.config.logit_softcap)
        return lg

    gaps = {}
    for mode in ("sumonly", "drawn"):
        m = _model(**{**kw, "tree_closed_read": mode})
        _warm_writer(m)
        m.train()
        ls = student_logits(m)
        m.eval()
        with torch.no_grad(), memory_mode(m, "sumonly"):
            le = m(ids).logits.float()
        far = slice(2 * m.config.concept_block, None)
        gaps[mode] = float((ls[:, far] - le[:, far]).abs().max().detach())
    print("student vs the tests' summaries-only logits, largest gap:", gaps)
    assert gaps["sumonly"] < 1e-4, gaps
    assert gaps["drawn"] > 1e-3, gaps
    m = _model(**{**kw, "tree_closed_read": "sumonly"})
    g = m.config.global_layer_index
    keep = f"layers.{g}.attn.tree_reasoner.,layers.{g}.attn.tree_writer."
    freeze_all_but(m, keep)
    _warm_writer(m)
    rs = m.layers[g].attn.tree_reasoner
    for lin in (rs.out_k, rs.out_v, rs.out_k1, rs.out_v1):
        lin.weight.data.normal_(0, 0.05)
    m.train()
    m2 = copy.deepcopy(m)
    m(ids, labels=ids).loss.backward()
    g_ref = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m2.gradient_checkpointing_enable()
    m2(ids, labels=ids).loss.backward()
    worst = max(float((p.grad - g_ref[n]).abs().max() / g_ref[n].abs().max().clamp_min(1e-8))
                for n, p in m2.named_parameters() if n in g_ref)
    assert worst < 2e-3, worst
    m.config.tree_kl_distill = 3000.0
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=3e-3)
    first = last = None
    for _ in range(25):
        opt.zero_grad()
        m(ids, labels=ids).loss.backward()
        for n, p in m.named_parameters():
            if not any(n.startswith(t) for t in keep.split(",")):
                assert p.grad is None, n
        opt.step()
        kl = m.pop_train_stats()["tree/kl_distill"]
        first = kl if first is None else first
        last = kl
    assert last < first, (first, last)
    with pytest.raises(ValueError, match="tree_closed_read"):
        _model(**{**kw, "tree_closed_read": "cut"})


def test_closed_read_sumonly_makes_the_cut_rows_the_tests_summaries_only_read():
    """tree_closed_read "sumonly" (2026-11-30) also sets the training batch's cut rows (tree_row_mix's third share,
    the end-to-end closed-book rows): every level, tree_follow nodes, no token opened, row by row in a batch that
    holds bounded rows too. A cut row's logits then equal the release tests' summaries-only read of that row
    (long_context_use.memory_mode 'sumonly'); with "drawn" (a cut level drawn per row, its bound tied to it) they
    do not. The bounded rows' reads are unchanged by the switch."""
    import torch.nn.functional as F

    from evaluation.long_context_use import memory_mode
    from nn.concept_tree import _row_uniform

    kw = {**TREE, **SPARSE, "tree_scan": True, "tree_rerank": 16, "tree_row_mix": "0.0,0.5,0.5",
          "tree_train_follow": 2, **REASON, "tree_plan": False, **WIDE, "tree_follow": 3}
    ids = _ids(S=448, B=6, seed=11)

    def train_logits(m):
        seen = {}
        run = m._run_layers

        def spy(x, *a, **k):
            out = run(x, *a, **k)
            seen.setdefault("x", out)
            return out

        m._run_layers = spy
        try:
            with torch.no_grad():
                m(ids, labels=ids)
        finally:
            m._run_layers = run
        hw, hi = m._head_parts()
        lg = F.linear(hi(m.final_norm(seen["x"])), hw).float()
        if m.config.logit_softcap:
            lg = m.config.logit_softcap * torch.tanh(lg / m.config.logit_softcap)
        return lg

    out = {}
    for mode in ("sumonly", "drawn"):
        m = _model(**{**kw, "tree_closed_read": mode})
        _warm_writer(m)
        m.train()
        lt = train_logits(m)
        m.eval()
        with torch.no_grad(), memory_mode(m, "sumonly"):
            le = m(ids).logits.float()
        out[mode] = (lt, le)
    # which rows are cut: row_reads' draw, a function of the row's first tokens (the same in both modes)
    cut = (_row_uniform(ids, 1, min(256, 2 * int(m.config.concept_block))) >= 0.5).cpu()
    assert bool(cut.any()) and bool((~cut).any()), cut
    far = slice(2 * m.config.concept_block, None)
    gaps = {mode: float((lt[cut][:, far] - le[cut][:, far]).abs().max()) for mode, (lt, le) in out.items()}
    bounded = float((out["sumonly"][0][~cut] - out["drawn"][0][~cut]).abs().max())
    print("cut rows vs the tests' summaries-only logits, largest gap:", gaps, "| bounded rows, sumonly vs drawn:",
          bounded)
    assert gaps["sumonly"] < 1e-4, gaps
    assert gaps["drawn"] > 1e-3, gaps
    assert bounded < 1e-5, bounded


def test_gap_weight_reweights_the_cut_rows_by_the_normal_reads_gap():
    """tree_gap_weight (2026-12-02): on a forward whose rows read summaries-only, each target's loss is weighted by
    min(exp(gap), cap), gap = its summaries-only loss minus the tests' normal read's loss of the same row (a no-grad
    second pass), the weights scaled to mean 1. A forward with no cut row is the plain loss and runs no second
    pass. The second pass leaves the read's step count alone, so the backward's recomputation (gradient
    checkpointing) draws the same read and the gradients agree."""
    from evaluation.long_context_use import memory_mode

    kw = {**TREE, **SPARSE, "tree_scan": True, "tree_rerank": 16, "tree_row_mix": "0.0,0.0,1.0",
          "tree_train_follow": 2, **REASON, "tree_plan": False, "tree_follow": 3, "tree_closed_read": "sumonly",
          "tree_row_draw": "step"}
    ids = _ids(S=448, B=2, seed=11)
    cap = 5.0
    m = _model(**{**kw, "tree_gap_weight": cap})
    att = m.layers[m.config.global_layer_index].attn
    m.eval()
    with torch.no_grad():
        with memory_mode(m, "sumonly"):
            _, c_s, _ = m(ids, labels=ids, return_per_token_loss=True)
        _, c_t, _ = m(ids, labels=ids, return_per_token_loss=True)
    gap = c_s - c_t
    assert float(gap.abs().max()) > 1e-3                                                 # the two reads differ
    w = gap.clamp(max=math.log(cap)).exp()
    w = w * w.numel() / w.sum()
    m.train()
    m2 = copy.deepcopy(m)
    calls = []
    run = m._run_layers

    def spy(*a, **k):
        calls.append(k.get("second_pass", False))
        return run(*a, **k)

    m._run_layers = spy
    step0 = att._tree_step
    out = m(ids, labels=ids)
    m._run_layers = run
    assert calls == [False, True] and att._tree_step == step0 + 1
    out.loss.backward()
    st = m.pop_train_stats()
    assert abs(st["tree/gap_mean"] - float(gap.mean())) < 1e-4, (st, float(gap.mean()))
    want = float((w * c_s).sum() / c_s.numel())
    assert abs(float(out.loss) - want) < 1e-4, (float(out.loss), want, float(c_s.mean()))
    g_ref = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m2.gradient_checkpointing_enable()
    out2 = m2(ids, labels=ids)
    out2.loss.backward()
    assert abs(float(out2.loss) - float(out.loss)) < 1e-5
    worst = max(float((p.grad - g_ref[n]).abs().max() / g_ref[n].abs().max().clamp_min(1e-8))
                for n, p in m2.named_parameters() if n in g_ref)
    assert worst < 2e-3, worst
    # no cut row: the plain loss, no second pass
    m3 = _model(**{**kw, "tree_row_mix": "0.0,1.0,0.0", "tree_gap_weight": cap})
    m4 = copy.deepcopy(m3)
    m4.config.tree_gap_weight = 0.0
    m3.train()
    m4.train()
    calls.clear()
    run3 = m3._run_layers

    def spy3(*a, **k):
        calls.append(k.get("second_pass", False))
        return run3(*a, **k)

    m3._run_layers = spy3
    l3 = float(m3(ids, labels=ids).loss)
    m3._run_layers = run3
    assert calls == [False] and abs(l3 - float(m4(ids, labels=ids).loss)) < 1e-6
    for bad in ({"tree_gap_weight": 0.5}, {"tree_gap_weight": cap, "tree_closed_read": "drawn"}):
        with pytest.raises(ValueError, match="tree_gap_weight"):
            _model(**{**kw, **bad})


def test_anchor_kl_holds_the_uncut_rows_to_the_frozen_start():
    """tree_anchor_kl (2026-12-02): rows not read summaries-only add KL(start || model) of the next-token
    distributions, the start being a frozen copy made at the first training forward and read the tests' normal way.
    Before any step that KL is the one between the training read and the tests' normal read of the same weights; the
    copy is outside the module tree (not trained, not saved) and stays put while the model moves; a forward whose
    rows are all cut adds nothing; gradient checkpointing gives the same gradients."""
    import copy

    kw = {**TREE, **SPARSE, "tree_scan": True, "tree_rerank": 16, "tree_row_mix": "0.0,1.0,0.0",
          "tree_train_follow": 2, **REASON, "tree_plan": False, "tree_follow": 3, "tree_closed_read": "sumonly",
          "tree_row_draw": "step", "tree_anchor_positions": 10 ** 6}
    ids = _ids(S=448, B=2, seed=11)
    m = _model(**{**kw, "tree_anchor_kl": 1.0})
    w0 = {n: p.detach().clone() for n, p in m.named_parameters()}
    m.train()
    m(ids, labels=ids)                                                       # the first training forward: the copy
    ref = m._anchor_ref[0]
    assert all(torch.equal(p, w0[n]) for n, p in ref.named_parameters())
    assert not any(n.startswith("_anchor") for n in m.state_dict())
    assert {id(p) for p in ref.parameters()}.isdisjoint({id(p) for p in m.parameters()})
    assert not ref.training and not any(p.requires_grad for p in ref.parameters())
    torch.manual_seed(3)
    with torch.no_grad():                                                    # the model moves away from its start
        for p in m.parameters():
            p.add_(0.02 * torch.randn_like(p))
    plain = copy.deepcopy(m)
    plain.config = copy.deepcopy(m.config)
    plain.config.tree_anchor_kl = 0.0
    m2 = copy.deepcopy(m)
    m.pop_train_stats()                                                      # clears the first forward's
    with torch.no_grad():
        lt = ref(ids).logits[:, :-1].float()                                 # the start, the tests' normal read
    out = m(ids, labels=ids, return_logits=True)
    base = plain(ids, labels=ids)
    with torch.no_grad():
        lpt, lps = F.log_softmax(lt, -1), F.log_softmax(out.logits[:, :-1].float(), -1)
        want = float((lpt.exp() * (lpt - lps)).sum(-1).mean())
    assert want > 1e-4, want
    assert abs(float(out.loss) - float(base.loss) - want) < 1e-4, (float(out.loss), float(base.loss), want)
    out.loss.backward()
    st = m.pop_train_stats()
    assert abs(st["tree/anchor_kl"] - want) < 1e-4
    g_ref = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m2.gradient_checkpointing_enable()
    out2 = m2(ids, labels=ids)
    out2.loss.backward()
    assert abs(float(out2.loss) - float(out.loss)) < 1e-5
    worst = max(float((p.grad - g_ref[n]).abs().max() / g_ref[n].abs().max().clamp_min(1e-8))
                for n, p in m2.named_parameters() if n in g_ref)
    assert worst < 2e-3, worst
    before = {n: p.detach().clone() for n, p in ref.named_parameters()}
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.01 * torch.randn_like(p))
    m(ids, labels=ids)
    assert m._anchor_ref[0] is ref and all(torch.equal(p, before[n]) for n, p in ref.named_parameters())
    # every row cut: nothing added
    c = _model(**{**kw, "tree_row_mix": "0.0,0.0,1.0", "tree_anchor_kl": 1.0})
    c0 = copy.deepcopy(c)
    c0.config.tree_anchor_kl = 0.0
    c.train()
    c0.train()
    assert abs(float(c(ids, labels=ids).loss) - float(c0(ids, labels=ids).loss)) < 1e-6
    with pytest.raises(ValueError, match="tree_anchor_kl"):
        _model(**{**kw, "tree_anchor_kl": -1.0})


def test_kl_distillation_with_reads_drawn_per_step_recomputes_the_first_pass():
    """2026-11-29 (the home KL screen, tree_row_draw "step"): the student pass ran the layers a second time inside
    the step, which counted as a forward - the tree read's step count moved on and its store of outputs was
    emptied - so the backward's recomputation of the FIRST pass drew another bounded read (512 tokens opened, then
    105: torch's CheckpointError). With `second_pass` the bookkeeping is left alone: several steps with gradient
    checkpointing give the losses and gradients of the same steps without it."""
    import copy

    from training.train_concept_pretraining import freeze_all_but

    kw = {**TREE, **SPARSE, "tree_scan": True, "tree_rerank": 16, "tree_row_mix": "0.0,1.0,0.0",
          "tree_row_draw": "step", "tree_train_follow": 2, **REASON, "tree_plan": False, **WIDE,
          "tree_kl_distill": 1.0, "tree_kl_positions": 64}
    m = _model(**kw)
    g = m.config.global_layer_index
    keep = f"layers.{g}.attn.tree_reasoner.,layers.{g}.attn.tree_writer."
    freeze_all_but(m, keep)
    _warm_writer(m)
    rs = m.layers[g].attn.tree_reasoner
    for lin in (rs.out_k, rs.out_v, rs.out_k1, rs.out_v1):
        lin.weight.data.normal_(0, 0.05)
    ids = _ids(S=224, B=3)
    m.train()
    m2 = copy.deepcopy(m)
    m2.gradient_checkpointing_enable()
    for step in range(6):
        for mm in (m, m2):
            for p in mm.parameters():
                p.grad = None
        out, out2 = m(ids, labels=ids), m2(ids, labels=ids)
        out.loss.backward()
        out2.loss.backward()                                    # raised CheckpointError before the fix
        assert m.layers[g].attn._tree_step == m2.layers[g].attn._tree_step == step + 1
        assert abs(float(out2.loss) - float(out.loss)) < 1e-5, step
        worst = max(float((p2.grad - p.grad).abs().max() / p.grad.abs().max().clamp_min(1e-8))
                    for (n, p), (_, p2) in zip(m.named_parameters(), m2.named_parameters()) if p.grad is not None)
        assert worst < 2e-3, (step, worst)


def test_the_oracle_hook_adds_tuned_corrections_and_checkpoints_in_eval():
    """E41 oracle summaries (scripts/e41_oracle_summaries.py): `tree_oracle` adds corrections to the summaries at
    test time; zero corrections change nothing; with `checkpoint_in_eval` the eval-mode loss has a gradient for them,
    the same as without checkpointing; an entry first readable past the last labelled prediction gets none."""
    from evaluation.long_context_use import memory_mode

    m = _model(**TREE, **SPARSE, tree_scan=True, tree_rerank=16)
    for p in m.parameters():
        p.requires_grad_(False)
    att = m.layers[m.config.global_layer_index].attn
    x = _ids(S=448, B=1)
    lab = torch.full_like(x, -100)
    lab[:, 65:381] = x[:, 65:381]
    dk = {}

    def hook(tree):
        if "p" not in dk:
            dk["p"] = torch.zeros_like(tree.key, requires_grad=True)
            dk["frm"] = tree.frm.clone()
        tree.key = tree.key + dk["p"]

    with memory_mode(m, "sumonly"):
        base = m(input_ids=x, labels=lab, doc_ids=torch.zeros_like(x)).loss
        grads = []
        for ckpt in (False, True):
            m.gradient_checkpointing = ckpt
            m.checkpoint_in_eval = ckpt
            dk.clear()
            att.tree_oracle = hook
            loss = m(input_ids=x, labels=lab, doc_ids=torch.zeros_like(x)).loss
            assert abs(float(loss) - float(base)) < 1e-6
            loss.backward()
            grads.append(dk["p"].grad.clone())
            att.tree_oracle = None
    assert float(grads[0].abs().sum()) > 0
    assert torch.allclose(grads[0], grads[1], rtol=1e-4, atol=1e-7)
    late = dk["frm"][0] >= 380
    assert bool(late.any()) and float(grads[0][0][late].abs().sum()) == 0.0


def test_kl_split_matches_the_joint_kl_with_every_weight_training():
    """tree_kl_split (2026-12-01): the normal forward keeps only the teacher's logits at the scored positions and the
    summaries-only student pass runs and backpropagates after the normal backward (the trainer's second backward),
    so the passes' activations never coexist. With every weight training (the end-to-end KL arm), the summed
    gradients equal the joint loss's, with and without gradient checkpointing, and nothing is left pending."""
    import copy

    kw = {**TREE, **SPARSE, "tree_scan": True, "tree_rerank": 16, "tree_row_mix": "0.0,1.0,0.0",
          "tree_train_follow": 2, **REASON, "tree_plan": False, **WIDE, "tree_kl_distill": 1.0,
          "tree_kl_positions": 64, "tree_closed_read": "sumonly", "tree_follow": 3}
    m = _model(**kw)
    _warm_writer(m)
    ids = _ids(S=224, B=3)
    m.train()
    m_split, m_ck = copy.deepcopy(m), copy.deepcopy(m)
    out = m(ids, labels=ids)
    out.loss.backward()
    assert m._tree_kl_pending is None
    g_ref = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    assert len(g_ref) > 10
    for mm, ck in ((m_split, False), (m_ck, True)):
        mm.config.tree_kl_split = True
        if ck:
            mm.gradient_checkpointing_enable()
        o = mm(ids, labels=ids)
        assert mm._tree_kl_pending is not None
        o.loss.backward()
        kl = mm.tree_kl_pending_loss()
        assert mm._tree_kl_pending is None and float(kl) > 0
        kl.backward()
        assert abs(float(o.loss) + float(kl) - float(out.loss)) < 1e-4
        worst = max(float((p.grad - g_ref[n]).abs().max() / g_ref[n].abs().max().clamp_min(1e-8))
                    for n, p in mm.named_parameters() if n in g_ref)
        assert worst < 2e-3, (ck, worst)
    m_split.eval()
    with torch.no_grad():
        m_split(ids, labels=ids)
    assert m_split._tree_kl_pending is None


def test_route_switches_from_environment():
    """A training process sets the routing switches from its environment (TREE_ROUTE_LOOK, TREE_ROUTE_HEADS,
    TREE_ROUTE_SHARE), says
    so on stderr, and refuses a value the read does not know; with neither set the switches stay as released."""
    import os
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = "import nn.concept_tree as ct; print(ct.ROUTE_LOOK, ct.ROUTE_HEADS, ct.ROUTE_SHARE)"

    def run(env):
        e = {k: v for k, v in os.environ.items() if not k.startswith("TREE_ROUTE_")}
        e.update(env)
        return subprocess.run([sys.executable, "-c", code], cwd=root, env=e, capture_output=True, text=True)

    r = run({"TREE_ROUTE_LOOK": "2", "TREE_ROUTE_HEADS": "mass"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["2", "mass", "level"]
    assert "ROUTE_LOOK = 2, ROUTE_HEADS = mass, ROUTE_SHARE = level (from the environment)" in r.stderr
    r = run({"TREE_ROUTE_LOOK": "2", "TREE_ROUTE_HEADS": "mass", "TREE_ROUTE_SHARE": "cand"})
    assert r.returncode == 0 and r.stdout.split() == ["2", "mass", "cand"]
    r = run({"TREE_ROUTE_LOOK": "2", "TREE_ROUTE_HEADS": "mass", "TREE_ROUTE_SHARE": "seen"})
    assert r.returncode == 0 and r.stdout.split() == ["2", "mass", "seen"]
    r = run({})
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["False", "max", "level"]
    assert "from the environment" not in r.stderr
    r = run({"TREE_ROUTE_LOOK": "0"})
    assert r.returncode == 0 and r.stdout.split() == ["False", "max", "level"]
    assert run({"TREE_ROUTE_HEADS": "sum"}).returncode != 0
    assert run({"TREE_ROUTE_SHARE": "row"}).returncode != 0
    assert run({"TREE_ROUTE_LOOK": "-1"}).returncode != 0
    code = "import nn.concept_tree as ct; print(ct.ROUTE_LOCAL, ct.LOCAL_MODE)"
    r = run({"TREE_ROUTE_LOCAL": "1"})
    assert r.returncode == 0 and r.stdout.split() == ["True", "group"] and "ROUTE_LOCAL = group" in r.stderr
    r = run({"TREE_ROUTE_LOCAL": "anchor"})
    assert r.returncode == 0 and r.stdout.split() == ["True", "anchor"] and "ROUTE_LOCAL = anchor" in r.stderr
    assert run({}).stdout.split() == ["False", "group"]
    code = "import nn.concept_tree as ct; print(ct.ROUTE_FOLLOW)"
    r = run({"TREE_ROUTE_FOLLOW": "5:4096,6:4096"})
    assert r.returncode == 0 and r.stdout.strip() == "{5: 4096, 6: 4096}" and "ROUTE_FOLLOW = " in r.stderr
    assert run({}).stdout.strip() == "None"
    assert run({"TREE_ROUTE_FOLLOW": "5"}).returncode != 0
    assert run({"TREE_ROUTE_FOLLOW": "1:64"}).returncode != 0


def test_wider_chosen_levels(monkeypatch):
    """`ROUTE_FOLLOW` (2026-12-28, test time): {level: n} widens the walk at those levels only — the read of a row
    whose own bound is n there; another read than the bound's."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=21)
    tree = _tree(k, v, x, doc, sink)
    B = doc.shape[0]
    reads = _reads(tree, B, "two", 24)
    kw = dict(tree=tree, doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24, width=12, scan=False)
    with torch.no_grad():
        base = ct.tree_read_sparse(q, k, v, reads=reads, **kw)
        for lv in (2, tree.levels - 1):                                                  # the top: ≤ 2 nodes
            f = reads.follow.clone()
            f[:, lv] = 9
            ref = ct.tree_read_sparse(q, k, v, reads=RowReads(follow=f, cap=reads.cap, descent=reads.descent), **kw)
            monkeypatch.setattr(ct, "ROUTE_FOLLOW", {lv: 9, tree.levels + 3: 9})
            out = ct.tree_read_sparse(q, k, v, reads=reads, **kw)
            monkeypatch.setattr(ct, "ROUTE_FOLLOW", None)
            torch.testing.assert_close(out, ref)
            assert not torch.allclose(out, base, atol=1e-3)


def _exact_inputs(seed=21):
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=seed)
    tree = _tree(k, v, x, doc, sink)
    B, S, h, d = q.shape
    C1 = tree.n_concepts
    qa = torch.cat([q, (q ** 2).sum(-1, keepdim=True) / (2 * d)], -1)
    keys1 = torch.cat([tree.key[:, :C1].float() / math.sqrt(d), tree.var[:, :C1, None]], -1).transpose(1, 2)
    keysn = torch.cat([tree.key[:, C1:].float() / math.sqrt(d), tree.var[:, C1:, None]], -1).transpose(1, 2)
    logn = torch.where(tree.n > 0, tree.n.clamp_min(1.0).log(), torch.zeros_like(tree.n))
    return qa, torch.arange(S), doc, tree, keys1, keysn, logn


@pytest.mark.parametrize("pool", ["max", "mass"])
@pytest.mark.parametrize("depth", [0, 2])
def test_the_fused_concept_sums_give_the_eager_table(pool, depth, monkeypatch):
    """`EXACT_COMPILE` (2026-12-28): the path that hands each head's concept scores and first sums to one function
    (`_concept_sums`, compiled on CUDA) gives the eager table; here run eagerly on the CPU, the plumbing only."""
    qa, qp, doc, tree, keys1, keysn, logn = _exact_inputs()
    kw = dict(keys_nodes=keysn, depth=depth) if depth else {}
    monkeypatch.setattr(ct, "EXACT_ELEMS", 3 * tree.n_concepts)                          # several query slices
    ref = ct.exact_node_mass(qa, qp, doc, tree, keys1, logn, pool, **kw)
    monkeypatch.setattr(ct, "_fused_exact", lambda t: True)
    monkeypatch.setattr(ct, "_concept_sums_compiled", lambda: ct._concept_sums)
    out = ct.exact_node_mass(qa, qp, doc, tree, keys1, logn, pool, **kw)
    assert torch.equal(torch.isfinite(out), torch.isfinite(ref))
    fin = torch.isfinite(ref)
    torch.testing.assert_close(out[fin], ref[fin], atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="torch.compile of the concept sums runs on CUDA")
@pytest.mark.parametrize("pool", ["max", "mass"])
def test_the_compiled_concept_sums_give_the_eager_table_on_cuda(pool, monkeypatch):
    qa, qp, doc, tree, keys1, keysn, logn = (t.cuda() if torch.is_tensor(t) else t for t in _exact_inputs())
    tree = dataclasses.replace(tree, **{f.name: getattr(tree, f.name).cuda() for f in dataclasses.fields(tree)
                                        if torch.is_tensor(getattr(tree, f.name))})
    kw = dict(keys_nodes=keysn, depth=2)
    monkeypatch.setattr(ct, "EXACT_COMPILE", False)
    ref = ct.exact_node_mass(qa, qp, doc, tree, keys1, logn, pool, **kw)
    monkeypatch.setattr(ct, "EXACT_COMPILE", True)
    out = ct.exact_node_mass(qa, qp, doc, tree, keys1, logn, pool, **kw)
    assert torch.equal(torch.isfinite(out), torch.isfinite(ref))
    fin = torch.isfinite(ref)
    torch.testing.assert_close(out[fin], ref[fin], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("scan", [False, True])
def test_the_walks_table_by_windows_gives_the_read_chunk_by_chunk(scan, monkeypatch):
    """`ex_rows` (2026-12-28): the walk's scoring table computed a window of queries at a time, windows that cut the
    chunks anywhere, gives the read and its gradients the per-chunk table gave, with the walk on (ROUTE_LOOK 2, mass)."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=21)
    q, k, v = q.requires_grad_(), k.requires_grad_(), v.requires_grad_()
    tree = _tree(k, v, x, doc, sink)
    B = doc.shape[0]
    kw = dict(tree=tree, reads=_reads(tree, B, "two", 24), doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24,
              width=12, scan=scan)
    monkeypatch.setattr(ct, "ROUTE_LOOK", 2)
    monkeypatch.setattr(ct, "ROUTE_HEADS", "mass")
    monkeypatch.setattr(ct, "EXACT_ELEMS", 3 * tree.n_concepts)                          # several query slices
    base = ct.tree_read_sparse(q, k, v, **kw)
    g_base = torch.autograd.grad(base.pow(2).sum(), [q, k, v], retain_graph=True, allow_unused=True)
    for win, ch in ((37, 48), (37, 16), (100000, 48), (5, 100)):                         # windows across chunks
        monkeypatch.setattr(ct, "EXACT_WINDOW", win)
        out = ct.tree_read_sparse(q, k, v, chunk=ch, **kw)
        torch.testing.assert_close(out, base, atol=2e-5, rtol=1e-4)
        g = torch.autograd.grad(out.pow(2).sum(), [q, k, v], retain_graph=True, allow_unused=True)
        for a, b in zip(g, g_base):
            assert (a is None) == (b is None)
            if a is not None:
                torch.testing.assert_close(a, b, atol=5e-4, rtol=5e-3)
    monkeypatch.setattr(ct, "ROUTE_LOOK", False)
    assert not torch.allclose(ct.tree_read_sparse(q, k, v, **kw), base, atol=1e-3)       # the walk changes the read


@pytest.mark.parametrize("scan", [False, True])
def test_each_heads_share_over_the_candidates(scan, monkeypatch):
    """`ROUTE_SHARE` "cand" (2026-12-28, test time): with the walk (ROUTE_LOOK 2, heads by mass) each head's share is
    taken over the query's candidates at the level, not every node of it: another read; the same read when every node
    is followed; with one head the same ranking as the level's share (a constant per query and level)."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=21)
    tree = _tree(k, v, x, doc, sink)
    B = doc.shape[0]
    kw = dict(tree=tree, reads=_reads(tree, B, "two", 24), doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24,
              width=12, scan=scan)
    every = RowReads(follow=torch.full((B, tree.levels + 1), 100, dtype=torch.long),
                     cap=torch.full((B,), 24, dtype=torch.long), descent=torch.ones(B, dtype=torch.bool))
    monkeypatch.setattr(ct, "ROUTE_LOOK", 2)
    monkeypatch.setattr(ct, "ROUTE_HEADS", "mass")
    with torch.no_grad():
        level = ct.tree_read_sparse(q, k, v, **kw)
        level_all = ct.tree_read_sparse(q, k, v, **dict(kw, reads=every))
        level_1 = ct.tree_read_sparse(q[:, :, :1], k, v, **kw)
        monkeypatch.setattr(ct, "ROUTE_SHARE", "cand")
        cand = ct.tree_read_sparse(q, k, v, **kw)
        cand_all = ct.tree_read_sparse(q, k, v, **dict(kw, reads=every))
        cand_1 = ct.tree_read_sparse(q[:, :, :1], k, v, **kw)
        for win, ch in ((37, 48), (100000, 0)):                                          # windows across chunks
            monkeypatch.setattr(ct, "EXACT_WINDOW", win)
            torch.testing.assert_close(ct.tree_read_sparse(q, k, v, chunk=ch, **kw), cand, atol=2e-5, rtol=1e-4)
    assert not torch.allclose(cand, level, atol=1e-3)                                    # it follows other nodes
    torch.testing.assert_close(cand_all, level_all, atol=3e-5, rtol=1e-4)
    torch.testing.assert_close(cand_1, level_1, atol=3e-5, rtol=1e-4)


@pytest.mark.parametrize("scan", [False, True])
def test_each_heads_share_over_what_the_walk_has_seen(scan, monkeypatch):
    """`ROUTE_SHARE` "seen" (2026-12-28, test time): each head's total is its candidates' mass plus the mass of the
    nodes the walk set aside above. With exact masses (the lookahead reaching the concepts) that is the level's total,
    so it reads as the level's share, from the table and scored at the candidates only (`ROUTE_LOCAL`), where the
    candidates' share alone reads otherwise; two levels down it is a read of its own."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=21)
    tree = _tree(k, v, x, doc, sink)
    B = doc.shape[0]
    kw = dict(tree=tree, reads=_reads(tree, B, "two", 24), doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24,
              width=12, scan=scan)
    monkeypatch.setattr(ct, "ROUTE_HEADS", "mass")
    monkeypatch.setattr(ct, "ROUTE_LOOK", tree.levels)
    reads = {}
    with torch.no_grad():
        for share in ("level", "cand", "seen"):
            monkeypatch.setattr(ct, "ROUTE_SHARE", share)
            for look in (tree.levels, 2):
                monkeypatch.setattr(ct, "ROUTE_LOOK", look)
                reads[share, look] = ct.tree_read_sparse(q, k, v, **kw)
        monkeypatch.setattr(ct, "ROUTE_LOCAL", True)
        for mode in ("group", "anchor"):
            monkeypatch.setattr(ct, "LOCAL_MODE", mode)
            for look in (tree.levels, 2):
                monkeypatch.setattr(ct, "ROUTE_LOOK", look)
                torch.testing.assert_close(ct.tree_read_sparse(q, k, v, **kw), reads["seen", look], atol=2e-5,
                                           rtol=1e-4)
    torch.testing.assert_close(reads["seen", tree.levels], reads["level", tree.levels], atol=2e-5, rtol=1e-4)
    assert not torch.allclose(reads["cand", tree.levels], reads["level", tree.levels], atol=1e-3)
    assert not torch.allclose(reads["seen", 2], reads["cand", 2], atol=1e-3)


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("mode,elems,group", [("group", 1 << 26, 256), ("group", 40, 256), ("group", 1 << 26, 7),
                                              ("anchor", 1 << 26, 32), ("anchor", 40, 3), ("anchor", 1 << 26, 1)])
def test_the_local_scores_are_the_tables_at_the_candidates(depth, mode, elems, group, monkeypatch):
    """`local_node_mass` (2026-12-28, `ROUTE_LOCAL`): each head's lookahead mass computed over the union of the
    candidates' subtrees equals `exact_node_mass`'s table (pool "none") at the candidates, −inf where the query may
    not read a candidate or it is not one; also when the queries are split (a tiny `LOCAL_ELEMS`)."""
    qa, qp, doc, tree, keys1, keysn, logn = _exact_inputs()
    monkeypatch.setattr(ct, "LOCAL_ELEMS", elems)
    monkeypatch.setattr(ct, "LOCAL_GROUP", group)
    monkeypatch.setattr(ct, "LOCAL_ROWS", group)  # "anchor": queries a unit
    monkeypatch.setattr(ct, "LOCAL_MODE", mode)
    B, S, h = qa.shape[:3]
    C1 = tree.n_concepts
    ref = ct.exact_node_mass(qa, qp, doc, tree, keys1, logn, "none", keys_nodes=keysn, depth=depth)
    kids = ct.sparse_index(tree)["kids"]
    g = torch.Generator().manual_seed(3)
    seen = 0
    for lv in range(2, tree.levels + 1):
        lo, hi = tree.span(lv)
        if hi <= lo:
            continue
        ids = lo + torch.randint(0, hi - lo, (B, S, 12), generator=g)
        ok = torch.rand(B, S, 12, generator=g) < 0.7
        out = ct.local_node_mass(qa, qp, doc, tree, keys1, keysn, logn, kids, ids, ok, lv, depth)
        exp = ref.gather(3, (ids - C1)[:, :, None, :].expand(-1, -1, h, -1)).masked_fill(~ok[:, :, None, :], -math.inf)
        assert torch.equal(torch.isfinite(out), torch.isfinite(exp)), lv
        fin = torch.isfinite(exp)
        torch.testing.assert_close(out[fin], exp[fin], atol=2e-5, rtol=1e-5)
        seen += int(fin.sum() > 0)
    assert seen >= 2
    # a chunk's levels top down with one cache: each level's candidates partly the children of the last level's
    cache, prev = {}, None
    for lv in range(tree.levels, 1, -1):
        lo, hi = tree.span(lv)
        ids = lo + torch.randint(0, hi - lo, (B, S, 12), generator=g)
        if prev is not None:  # half of them the children of the last level's candidates
            for bi in range(B):
                kid, _ = ct._kids_of(kids, tree, bi, torch.unique(prev[bi]), lv + 1)
                if kid.numel():
                    pick = kid[torch.randint(0, kid.numel(), (S, 6), generator=g)]
                    ids[bi, :, :6] = pick
        ok = torch.rand(B, S, 12, generator=g) < 0.8
        out = ct.local_node_mass(qa, qp, doc, tree, keys1, keysn, logn, kids, ids, ok, lv, depth, cache=cache)
        exp = ref.gather(3, (ids - C1)[:, :, None, :].expand(-1, -1, h, -1)).masked_fill(~ok[:, :, None, :], -math.inf)
        assert torch.equal(torch.isfinite(out), torch.isfinite(exp)), lv
        fin = torch.isfinite(exp)
        torch.testing.assert_close(out[fin], exp[fin], atol=2e-5, rtol=1e-5)
        prev = ids


@pytest.mark.parametrize("heads", ["max", "mass"])
@pytest.mark.parametrize("scan", [False, True])
@pytest.mark.parametrize("mode", ["group", "anchor"])
def test_the_local_walk_reads_as_the_table(heads, scan, mode, monkeypatch):
    """`ROUTE_LOCAL` (2026-12-28): the walk scored at each level's candidates reads as the walk scored from the table
    over every node, heads by max or by mass with `ROUTE_SHARE` "cand"; across chunks and with split products; and
    refuses the level's share, which needs a pass over every node."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=21)
    tree = _tree(k, v, x, doc, sink)
    B = doc.shape[0]
    kw = dict(tree=tree, reads=_reads(tree, B, "two", 24), doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24,
              width=12, scan=scan)
    monkeypatch.setattr(ct, "ROUTE_LOOK", 2)
    monkeypatch.setattr(ct, "ROUTE_HEADS", heads)
    monkeypatch.setattr(ct, "ROUTE_SHARE", "cand")
    with torch.no_grad():
        ref = ct.tree_read_sparse(q, k, v, **kw)
        monkeypatch.setattr(ct, "ROUTE_LOCAL", True)
        monkeypatch.setattr(ct, "LOCAL_MODE", mode)
        for ch, elems in ((None, 1 << 26), (48, 1 << 26), (None, 64)):
            monkeypatch.setattr(ct, "LOCAL_ELEMS", elems)
            out = ct.tree_read_sparse(q, k, v, **(kw if ch is None else dict(kw, chunk=ch)))
            torch.testing.assert_close(out, ref, atol=2e-5, rtol=1e-4)
        if heads == "mass":
            monkeypatch.setattr(ct, "ROUTE_SHARE", "level")
            with pytest.raises(ValueError, match="ROUTE_LOCAL"):
                ct.tree_read_sparse(q, k, v, **kw)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the compiled concept sums run on CUDA")
@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("mode", ["group", "anchor"])
def test_the_local_scores_are_the_tables_on_cuda(depth, mode, monkeypatch):
    """`local_node_mass` on CUDA (its products through the compiled concept sums) against the table, top down with a
    cache, as the walk calls it."""
    monkeypatch.setattr(ct, "LOCAL_MODE", mode)
    qa, qp, doc, tree, keys1, keysn, logn = (t.cuda() if torch.is_tensor(t) else t for t in _exact_inputs())
    tree = dataclasses.replace(tree, **{f.name: getattr(tree, f.name).cuda() for f in dataclasses.fields(tree)
                                        if torch.is_tensor(getattr(tree, f.name))})
    B, S, h = qa.shape[:3]
    C1 = tree.n_concepts
    ref = ct.exact_node_mass(qa, qp, doc, tree, keys1, logn, "none", keys_nodes=keysn, depth=depth)
    kids = ct.sparse_index(tree)["kids"]
    g = torch.Generator().manual_seed(3)
    cache, prev = {}, None
    for lv in range(tree.levels, 1, -1):
        lo, hi = tree.span(lv)
        ids = lo + torch.randint(0, hi - lo, (B, S, 12), generator=g)
        if prev is not None:
            for bi in range(B):
                kid, _ = ct._kids_of(kids, tree, bi, torch.unique(prev[bi]).cuda(), lv + 1)
                if kid.numel():
                    ids[bi, :, :6] = kid.cpu()[torch.randint(0, kid.numel(), (S, 6), generator=g)]
        ok = torch.rand(B, S, 12, generator=g) < 0.8
        ids, ok = ids.cuda(), ok.cuda()
        out = ct.local_node_mass(qa, qp, doc, tree, keys1, keysn, logn, kids, ids, ok, lv, depth, cache=cache)
        exp = ref.gather(3, (ids - C1)[:, :, None, :].expand(-1, -1, h, -1)).masked_fill(~ok[:, :, None, :], -math.inf)
        assert torch.equal(torch.isfinite(out), torch.isfinite(exp)), lv
        fin = torch.isfinite(exp)
        torch.testing.assert_close(out[fin], exp[fin], atol=1e-4, rtol=1e-4)
        prev = ids.cpu()


@pytest.mark.parametrize("walk", ["plain", "look2_anchor"])
def test_the_walk_recorder_says_where_a_position_is_dropped(walk, monkeypatch):
    """WATCH["walk"] (2026-12-28, evaluation only): at each level of the walk down, the node that holds each watched
    source position, whether it was a candidate and followed, and its rank. Recording changes nothing; the node holds
    the position; a followed node ranks within the level's bound; a followed node's child that holds the position is
    a candidate one level down; and with every level followed in full, every candidate holding it is followed."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=21)
    tree = _tree(k, v, x, doc, sink)
    B, S = doc.shape
    reads = _reads(tree, B, "two", 24)
    kw = dict(tree=tree, doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24, width=12, scan=False)
    if walk == "look2_anchor":
        monkeypatch.setattr(ct, "ROUTE_LOOK", 2)
        monkeypatch.setattr(ct, "ROUTE_HEADS", "mass")
        monkeypatch.setattr(ct, "ROUTE_SHARE", "cand")
        monkeypatch.setattr(ct, "ROUTE_LOCAL", True)
        monkeypatch.setattr(ct, "LOCAL_MODE", "anchor")
    pos = torch.tensor([20, 70, 150, 260, 333])
    q0 = S - 4

    def recorded():
        ct.WATCH = {"q0": q0, "pos": pos, "walk": [], "log": []}
        try:
            with torch.no_grad():
                out = ct.tree_read_sparse(q, k, v, reads=reads, **kw)
            return out, ct.WATCH["walk"]
        finally:
            ct.WATCH = None

    with torch.no_grad():
        plain = ct.tree_read_sparse(q, k, v, reads=reads, **kw)
    out, rec = recorded()
    torch.testing.assert_close(out, plain)
    assert rec and {r[0] for r in rec} == set(range(2, tree.levels + 1))
    mem = [_members(tree, b) for b in range(B)]
    seen_follow = False
    for i, (lv, qs, anc, is_c, is_f, rank, n_c, n_f) in enumerate(rec):
        lo, hi = tree.span(lv)
        assert bool((is_f <= is_c).all()) and bool(((rank >= 0) == is_c).all())
        assert bool((rank < n_c[..., None].clamp_min(1)).all())
        assert bool((rank[is_f] < 2).all())                                              # "two": two followed a level
        for b in range(B):
            for t, p in enumerate(pos.tolist()):
                a_ = int(anc[b, t])
                if a_ >= 0:
                    assert lo <= a_ < hi and bool(mem[b][a_, p]), (lv, b, p, a_)
        # the next record of the same call is one level down for the same queries
        if i + 1 < len(rec) and rec[i + 1][0] == lv - 1 and torch.equal(rec[i + 1][1], qs):
            seen_follow = seen_follow or bool(is_f.any())
            assert bool((rec[i + 1][3] | ~is_f).all()), lv                               # followed ⇒ candidate below
    assert seen_follow
    monkeypatch.setattr(ct, "ROUTE_FOLLOW", {lv: 4096 for lv in range(2, tree.levels + 1)})
    _, wide = recorded()
    assert all(bool((r[4] == r[3]).all()) for r in wide)                                  # every candidate followed
    assert any(bool(r[3].any()) for r in wide)


def test_narrower_walk_at_every_level(monkeypatch):
    """`ROUTE_FOLLOW` narrows as well as widens (2026-12-28, test time): {every level: 1} reads as a row whose own
    bound is 1 everywhere — the walk that emulates a longer text's cuts on a shorter one (a text 8× shorter read 8×
    narrower meets the same cuts, level by level)."""
    q, k, v, x, doc, sink, ds = _inputs(S=592, seed=21)
    tree = _tree(k, v, x, doc, sink)
    B = doc.shape[0]
    kw = dict(tree=tree, doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24, width=12, scan=False)
    with torch.no_grad():
        ref = ct.tree_read_sparse(q, k, v, reads=_reads(tree, B, "one", 24), **kw)
        base = ct.tree_read_sparse(q, k, v, reads=_reads(tree, B, "two", 24), **kw)
        monkeypatch.setattr(ct, "ROUTE_FOLLOW", {lv: 1 for lv in range(2, tree.levels + 1)})
        out = ct.tree_read_sparse(q, k, v, reads=_reads(tree, B, "two", 24), **kw)
    torch.testing.assert_close(out, ref)
    assert not torch.allclose(out, base, atol=1e-3)
