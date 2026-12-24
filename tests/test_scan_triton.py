"""nn/scan_triton.py, the scan as one fused kernel (2026-12-24): the same choice as the torch scan. CUDA + Triton.

The kernel's fp32 products add in another order than cuBLAS, so scores agree to float rounding and the chosen sets
are the same wherever the scores at the cut differ by more than that; the fp16 path must give exactly the fp32
choice where it claims a proof, and scan the rest again. Then the whole top-down read with `SCAN_KERNEL` on."""
import pytest
import torch

import nn.concept_tree as ctm
import nn.scan_triton as st
from evaluation.scan_kernel_bench import torch_scan

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or st.triton is None, reason="CUDA and Triton")


def _data(c=300, n=20000, h=14, D=65, seed=0, masked=True):
    g = torch.Generator(device="cuda").manual_seed(seed)
    qa = torch.randn(c, h, D, device="cuda", generator=g)
    keys = torch.randn(D, n, device="cuda", generator=g) * 0.3
    bias = torch.randn(n, device="cuda", generator=g) * 0.5 + 3.0
    bias[torch.randperm(n, device="cuda", generator=g)[:50]] = float("-inf")       # empty concepts
    nv = (torch.randint(n // 2, n + 1, (c,), device="cuda", generator=g) if masked
          else torch.full((c,), n, device="cuda", dtype=torch.long))
    return qa, keys, bias, nv


def _same_sets(i1, i2, v1):
    real = torch.isfinite(v1)
    return all(set(i1[q][real[q]].tolist()) == set(i2[q][real[q]].tolist()) for q in range(i1.shape[0]))


def _same_sets_up_to_ties(i1, ri, rv, wi, wv, tol=2e-4):
    """The chosen sets are the reference's except for concepts tied with its last chosen one to within `tol`: each
    concept chosen that the reference left out is among its next best (`wi` / `wv`, a wider reference top) with a
    score at most `tol` below the reference's cut. A card that adds the products in another order (a T4) breaks such
    near ties for the other concept; the chosen scores are still the reference's."""
    real = torch.isfinite(rv)
    for q in range(i1.shape[0]):
        extra = set(i1[q][real[q]].tolist()) - set(ri[q][real[q]].tolist())
        if not extra:
            continue
        score = dict(zip(wi[q].tolist(), wv[q].tolist()))
        cut = float(rv[q][real[q]][-1])
        if not all(e in score and score[e] >= cut - tol for e in extra):
            return False
    return True


@pytest.mark.parametrize("prec", ["ieee", "tf32x3"])
@pytest.mark.parametrize("n,D,m", [(20000, 65, 64), (20011, 65, 64), (5000, 64, 512), (300, 65, 256)])
def test_fused_scan_chooses_what_the_torch_scan_chooses(prec, n, D, m):
    qa, keys, bias, nv = _data(n=n, D=D)
    nv = nv.clamp(min=m)
    rv, ri = torch_scan(qa, keys, bias, nv, m)
    for cfg in ({}, dict(bq=32, bn=64, warps=4, stages=3), dict(bq=64, bn=64, warps=4, stages=3)):
        v, i = st.fused_scan_top(qa, keys, bias, nv, m, prec=prec, **cfg)
        fin = torch.isfinite(rv)
        assert torch.equal(fin, torch.isfinite(v))
        torch.testing.assert_close(v[fin], rv[fin], atol=1e-4 if prec == "ieee" else 2e-3, rtol=1e-5)
        if prec == "ieee":
            assert _same_sets(i, ri, rv)


def test_fp16_with_proof_is_the_fp32_choice():
    qa, keys, bias, nv = _data(c=256, n=40000)
    rv, ri = torch_scan(qa, keys, bias, nv, 128)
    st.STATS.update(queries=0, wider=0, again=0)
    for kw in ({}, dict(bq=64, bn=64, warps=4, stages=3)):
        v, i = st.fused_scan_top(qa, keys, bias, nv, 128, prec="fp16", certify=True, pool=2, **kw)
        torch.testing.assert_close(v, rv, atol=1e-4, rtol=1e-5)
        assert _same_sets(i, ri, rv)
    assert st.STATS["queries"] == 512


def test_a_transposed_matrix_with_room_past_the_concepts_in_use():
    """The read's case: keys a transposed view of [capacity, D + 1] (concept-major), the first n in use, n not a
    multiple of the group; a tight pool that needs the wider pool for some queries."""
    qa, keys, bias, nv = _data(c=200, n=30011)
    cap = 36000
    store = torch.zeros(cap, keys.shape[0], device="cuda")
    store[:30011] = keys.t()
    kt_view = store.t()                                                     # [D + 1, cap], stride (1, D + 1)
    bias_all = torch.full((cap,), float("-inf"), device="cuda")
    bias_all[:30011] = bias
    rv, ri = torch_scan(qa, keys, bias, nv, 128)
    wv, wi = torch_scan(qa, keys, bias, nv, 160)
    for prec, pool in (("ieee", 1.25), ("fp16", 1.25), ("fp16", 1.01)):
        st.STATS.update(queries=0, wider=0, again=0)
        v, i = st.fused_scan_top(qa, kt_view, bias_all, nv, 128, prec=prec, certify=prec == "fp16", pool=pool,
                                 n=30011)
        torch.testing.assert_close(v, rv, atol=1e-4, rtol=1e-5)
        assert _same_sets_up_to_ties(i, ri, rv, wi, wv), prec
        assert int(i.max()) < 30011


def test_the_read_with_the_kernel_is_the_read_without():
    from nn.concept_tree import RowReads
    from nn.exact_read import doc_starts
    from tests.test_concept_tree import _inputs, _tree
    q, k, v, x, doc, sink, ds = _inputs(B=1, S=4096, d=64, h=4, seed=3)
    q, k, v, x, doc = (t.cuda() for t in (q, k, v, x, doc))
    ds = doc_starts(doc)
    sink = (torch.arange(doc.shape[1], device="cuda")[None] - ds < 2) & (doc >= 0)
    tree = _tree(k, v, x, doc, sink)
    reads = RowReads(follow=torch.full((1, tree.levels + 1), 2, dtype=torch.long, device="cuda"),
                     cap=torch.full((1,), 24, dtype=torch.long, device="cuda"),
                     descent=torch.ones(1, dtype=torch.bool, device="cuda"))
    kw = dict(tree=tree, reads=reads, doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24, width=12, scan=True,
              rerank=16)
    saved = ctm.SCAN_KERNEL
    try:
        with torch.no_grad():
            ctm.SCAN_KERNEL = ""
            ref = ctm.tree_read_sparse(q, k, v, **kw)
            for prec in ("ieee", "fp16"):
                ctm.SCAN_KERNEL = prec
                torch.testing.assert_close(ctm.tree_read_sparse(q, k, v, **kw), ref, atol=1e-4, rtol=1e-4)
    finally:
        ctm.SCAN_KERNEL = saved


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("kv", [False, True])
def test_the_fused_re_rank_is_member_best(dtype, kv):
    """nn/concept_tree.py `member_best` with MEMBER_KERNEL on and off: the same best-member scores (bf16 products
    rounded as torch rounds them; members −1, outside [lo, hi], invalid candidates, masked keys)."""
    from nn.concept_tree import member_best
    g = torch.Generator(device="cuda").manual_seed(4)
    B, ch, h, d, S, G, F, m = 2, 40, 14, 64, 3000, 400, 20, 96
    q = torch.randn(B, ch, h, d, device="cuda", generator=g).to(dtype)
    kt = torch.randn(B, S, d, device="cuda", generator=g).to(dtype)
    mem = torch.randint(0, S, (B, G, F), device="cuda", generator=g)
    mem[torch.rand(B, G, F, device="cuda", generator=g) < 0.4] = -1
    gids = torch.randint(0, G, (B, ch, m), device="cuda", generator=g)
    valid = torch.rand(B, ch, m, device="cuda", generator=g) < 0.9
    lo = torch.randint(0, 500, (B, ch), device="cuda", generator=g)
    hi = torch.randint(1500, S, (1, ch), device="cuda", generator=g)
    key_valid = (torch.rand(B, S, device="cuda", generator=g) < 0.8) if kv else None
    saved = ctm.MEMBER_KERNEL
    try:
        with torch.no_grad():
            ctm.MEMBER_KERNEL = False
            ref = member_best(q, kt, mem, gids, valid, lo, hi, key_valid)
            ctm.MEMBER_KERNEL = True
            out = member_best(q, kt, mem, gids, valid, lo, hi, key_valid)
    finally:
        ctm.MEMBER_KERNEL = saved
    assert torch.equal(torch.isfinite(ref), torch.isfinite(out))
    fin = torch.isfinite(ref)
    tol = 0.13 if dtype == torch.bfloat16 else 1e-4      # one bf16 step at these scores, where sums round apart
    assert float((out[fin] - ref[fin]).abs().max()) <= tol
    assert float((out[fin] != ref[fin]).float().mean()) < (0.01 if dtype == torch.bfloat16 else 1.0)


@pytest.mark.parametrize("layout", ["concept_major", "row_major"])
def test_the_rescoring_kernel_is_the_einsum(layout):
    """nn/scan_triton.py `rescore` against the torch einsum it replaces: candidates with padding past n and −inf."""
    qa, keys, bias, _ = _data(c=64, n=5003)
    if layout == "concept_major":
        keys = keys.t().contiguous().t()                                    # the read's transposed view
    g = torch.Generator(device="cuda").manual_seed(1)
    ai = torch.randint(0, 5008, (64, 300), device="cuda", generator=g)
    av = torch.randn(64, 300, device="cuda", generator=g)
    av[ai >= 5003] = float("-inf")
    av[:, 290:] = float("-inf")
    ac = ai.clamp(max=5002)
    ref = (torch.einsum("chd,cpd->chp", qa, keys.t()[ac]).amax(1) + bias[ac]).masked_fill(av == float("-inf"),
                                                                                         float("-inf"))
    out = st.rescore(qa, keys, bias, ai, av)
    assert torch.equal(torch.isfinite(out), torch.isfinite(ref))
    fin = torch.isfinite(ref)
    torch.testing.assert_close(out[fin], ref[fin], atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_the_gather_kernels_are_the_einsums(dtype):
    """nn/scan_triton.py `gathered_scores` / `gathered_wsum` against the gathered copies and einsums they replace."""
    g = torch.Generator(device="cuda").manual_seed(5)
    B, ch, h, d, E, W = 2, 37, 14, 64, 900, 75
    q = torch.randn(B, ch, h, d, device="cuda", generator=g).to(dtype)
    tab = torch.randn(B, E, d, device="cuda", generator=g).to(dtype)
    ids = torch.randint(0, E, (B, ch, W), device="cuda", generator=g)
    add = torch.randn(B, E, device="cuda", generator=g)
    var = torch.rand(B, E, device="cuda", generator=g)
    qq = torch.rand(B, ch, h, device="cuda", generator=g)
    from nn.concept_tree import _pick
    sc = d ** -0.5
    ref = torch.einsum("bqhd,bqnd->bqhn", q, _pick(tab, ids)).float() * sc + _pick(add, ids)[:, :, None, :]
    ref = ref + qq[..., None] * _pick(var, ids)[:, :, None, :]
    out = st.gathered_scores(q, tab, ids, sc, add=add, qq=qq, var=var)
    step = 0.13 if dtype == torch.bfloat16 else 1e-4                      # one bf16 step where sums round apart
    assert float((out - ref).abs().max()) <= step
    # beyond float rounding of the added terms (the kernel may fuse a multiply and an add): under 1 % of entries
    assert float(((out - ref).abs() > 1e-5 * (ref.abs() + 1)).float().mean()) < 0.01
    # the best head of each row, made with the logits: exactly their largest over the heads
    out2, top = st.gathered_scores(q, tab, ids, sc, add=add, qq=qq, var=var, best=True)
    assert torch.equal(out2, out) and torch.equal(top, out.amax(2))
    w = torch.softmax(torch.randn(B, ch, h, W, device="cuda", generator=g), -1).to(dtype)
    refv = torch.einsum("bqhp,bqpd->bqhd", w, _pick(tab, ids))
    outv = st.gathered_wsum(w, tab, ids)
    assert outv.dtype == refv.dtype
    torch.testing.assert_close(outv.float(), refv.float(), atol=2e-2 if dtype == torch.bfloat16 else 1e-5,
                               rtol=2e-2 if dtype == torch.bfloat16 else 1e-5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_the_read_with_the_gather_kernels_is_the_read_without(dtype):
    from nn.concept_tree import RowReads
    from nn.exact_read import doc_starts
    from tests.test_concept_tree import _inputs, _tree
    q, k, v, x, doc, sink, ds = _inputs(B=1, S=4096, d=64, h=4, seed=3)
    q, k, v, x, doc = (t.cuda() for t in (q, k, v, x, doc))
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    ds = doc_starts(doc)
    sink = (torch.arange(doc.shape[1], device="cuda")[None] - ds < 2) & (doc >= 0)
    tree = _tree(k.float(), v.float(), x, doc, sink)
    reads = RowReads(follow=torch.full((1, tree.levels + 1), 2, dtype=torch.long, device="cuda"),
                     cap=torch.full((1,), 24, dtype=torch.long, device="cuda"),
                     descent=torch.ones(1, dtype=torch.bool, device="cuda"))
    kw = dict(tree=tree, reads=reads, doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24, width=12, scan=True,
              rerank=16)
    saved = ctm.GATHER_KERNEL
    try:
        with torch.no_grad():
            ctm.GATHER_KERNEL = False
            ref = ctm.tree_read_sparse(q, k, v, **kw)
            ctm.GATHER_KERNEL = True
            out = ctm.tree_read_sparse(q, k, v, **kw)
    finally:
        ctm.GATHER_KERNEL = saved
    if dtype == torch.float32:
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
    else:  # bf16: the same products, sums in another order
        assert float((out.float() - ref.float()).abs().max()) < 0.05
        assert float((out.float() - ref.float()).abs().mean()) < 2e-3


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_the_kept_apart_softmax_is_the_joined_one(dtype):
    """nn/concept_tree.py `_mix_parts` (MIX_KERNEL) against `_mix` on parts with masks, a summary scale, fully
    masked rows and every kind of values."""
    from nn.concept_tree import _Logits, _Rows, _mix, NEG
    g = torch.Generator(device="cuda").manual_seed(9)
    B, ch, h, d, E = 1, 40, 14, 64, 700
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    rho = r(B, ch) * 0.3
    keep_all = torch.rand(B, ch, 1, device="cuda", generator=g) > 0.1            # some rows see nothing at all
    spec = []
    for n, kind in ((300, "shared"), (5, "own"), (64, "rows"), (130, "block"), (90, "rows")):
        x = r(B, ch, h, n) * 3
        keep = (torch.rand(B, ch, n, device="cuda", generator=g) > 0.3) & keep_all
        rh = rho if kind in ("block", "rows") and n == 130 or n == 90 else None
        if kind == "shared":
            val = r(B, n, d).to(dtype)
        elif kind == "own":
            val = r(B, ch, n, d).to(dtype)
        elif kind == "block":
            val = r(B, 4, n, d).to(dtype)
        else:
            tab = r(B, E, d).to(dtype)
            ids = torch.randint(0, E, (B, ch, n), device="cuda", generator=g)
            val = ("rows", tab, ids)
        spec.append((x, rh, keep, kind, val))
    ref_l, ref_v, new_l, new_v = [], [], [], []
    from nn.concept_tree import _pick
    for x, rh, keep, kind, val in spec:
        full = (x if rh is None else x + rh[:, :, None, None]).masked_fill(~keep[:, :, None, :], NEG)
        ref_l.append(full)
        new_l.append(_Logits(x, rh, keep))
        if kind == "rows":
            ref_v.append(("own", _pick(val[1], val[2])))
            new_v.append(("own", _Rows(val[1], val[2])))
        else:
            ref_v.append((kind, val))
            new_v.append((kind, val))
    with torch.no_grad():
        ref = _mix(ref_l, ref_v)
        out = _mix(new_l, new_v)
    assert out.dtype == ref.dtype and out.shape == ref.shape
    dead = ~keep_all[..., 0]
    assert float(out[dead].abs().max()) == 0.0                                    # nothing seen: zero, as nan_to_num
    if dtype == torch.float32:
        torch.testing.assert_close(out, ref, atol=2e-5, rtol=2e-5)
    else:  # bf16 weights rounded at the same place; sums in another order
        assert float((out.float() - ref.float()).abs().max()) < 0.03
        assert float((out.float() - ref.float()).abs().mean()) < 1e-3


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_the_read_with_the_mixing_kernel_is_the_read_without(dtype):
    from nn.concept_tree import RowReads
    from nn.exact_read import doc_starts
    from tests.test_concept_tree import _inputs, _tree
    q, k, v, x, doc, sink, ds = _inputs(B=1, S=4096, d=64, h=4, seed=3)
    q, k, v, x, doc = (t.cuda() for t in (q, k, v, x, doc))
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    ds = doc_starts(doc)
    sink = (torch.arange(doc.shape[1], device="cuda")[None] - ds < 2) & (doc >= 0)
    tree = _tree(k.float(), v.float(), x, doc, sink)
    reads = RowReads(follow=torch.full((1, tree.levels + 1), 2, dtype=torch.long, device="cuda"),
                     cap=torch.full((1,), 24, dtype=torch.long, device="cuda"),
                     descent=torch.ones(1, dtype=torch.bool, device="cuda"))
    kw = dict(tree=tree, reads=reads, doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24, width=12, scan=True,
              rerank=16)
    saved = (ctm.MIX_KERNEL, ctm.GATHER_KERNEL)
    try:
        with torch.no_grad():
            ctm.MIX_KERNEL, ctm.GATHER_KERNEL = False, False
            ref = ctm.tree_read_sparse(q, k, v, **kw)
            ctm.MIX_KERNEL, ctm.GATHER_KERNEL = True, True
            out = ctm.tree_read_sparse(q, k, v, **kw)
    finally:
        ctm.MIX_KERNEL, ctm.GATHER_KERNEL = saved
    if dtype == torch.float32:
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
    else:
        assert float((out.float() - ref.float()).abs().max()) < 0.05
        assert float((out.float() - ref.float()).abs().mean()) < 2e-3


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("top_k", [24, 7])
def test_the_opened_tokens_kernel_gives_the_same_read(dtype, top_k):
    """OPEN_KERNEL places the same positions: the read is the same to the bit."""
    from nn.concept_tree import RowReads
    from nn.exact_read import doc_starts
    from tests.test_concept_tree import _inputs, _tree
    q, k, v, x, doc, sink, ds = _inputs(B=1, S=4096, d=64, h=4, seed=5)
    q, k, v, x, doc = (t.cuda() for t in (q, k, v, x, doc))
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    ds = doc_starts(doc)
    sink = (torch.arange(doc.shape[1], device="cuda")[None] - ds < 2) & (doc >= 0)
    tree = _tree(k.float(), v.float(), x, doc, sink)
    reads = RowReads(follow=torch.full((1, tree.levels + 1), 2, dtype=torch.long, device="cuda"),
                     cap=torch.full((1,), top_k, dtype=torch.long, device="cuda"),
                     descent=torch.ones(1, dtype=torch.bool, device="cuda"))
    kw = dict(tree=tree, reads=reads, doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=top_k, width=12, scan=True,
              rerank=16)
    saved = ctm.OPEN_KERNEL
    try:
        with torch.no_grad():
            ctm.OPEN_KERNEL = False
            ref = ctm.tree_read_sparse(q, k, v, **kw)
            ctm.OPEN_KERNEL = True
            out = ctm.tree_read_sparse(q, k, v, **kw)
    finally:
        ctm.OPEN_KERNEL = saved
    assert torch.equal(out, ref)


def test_each_thread_keeps_its_own_key_copies():
    """The fp16 key copies are made and read per host thread (each read thread on its own stream): another thread
    asking for the same matrix makes its own copy and never sees this thread's (2026-12-25)."""
    import threading
    keys = torch.randn(65, 5000, device="cuda")
    mine = st._key_part(keys, 64, "k16")
    assert st._key_part(keys, 64, "k16") is mine                                # kept on this thread
    seen = {}

    def other():
        with torch.cuda.stream(torch.cuda.Stream()):
            seen["k16"] = st._key_part(keys, 64, "k16")
            torch.cuda.current_stream().synchronize()

    t = threading.Thread(target=other)
    t.start()
    t.join()
    assert seen["k16"] is not mine and torch.equal(seen["k16"], mine)
    assert st._key_part(keys, 64, "k16") is mine


def test_the_re_rank_fits_the_cards_shared_memory():
    """fp32 with 16 candidates of 16 members a program needs 68 KB of shared memory; a T4 has 64 KB: the launcher
    takes fewer candidates a program there (the same result, any card)."""
    from nn.concept_tree import member_best
    g = torch.Generator(device="cuda").manual_seed(9)
    B, ch, h, d, S, G, F, m = 1, 8, 14, 64, 2000, 200, 16, 64
    q = torch.randn(B, ch, h, d, device="cuda", generator=g)
    kt = torch.randn(B, S, d, device="cuda", generator=g)
    mem = torch.randint(0, S, (B, G, F), device="cuda", generator=g)
    gids = torch.randint(0, G, (B, ch, m), device="cuda", generator=g)
    valid = torch.ones(B, ch, m, dtype=torch.bool, device="cuda")
    lo = torch.zeros(B, ch, dtype=torch.long, device="cuda")
    hi = torch.full((B, ch), S, dtype=torch.long, device="cuda")
    saved = dict(st._SMEM)
    try:
        st._SMEM[q.device] = 65536                                                # a T4's
        got = st.member_best_fused(q, kt, mem, gids, valid, lo, hi, cap=16)
    finally:
        st._SMEM.clear()
        st._SMEM.update(saved)
    ref = st.member_best_fused(q, kt, mem, gids, valid, lo, hi, cap=16, bc=1)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-6)
    del member_best


def test_new_keys_at_a_freed_tensors_address_are_not_mistaken_for_it():
    """The fp16 copies are kept while the same key tensor is passed: a new tensor of the same shape that the
    allocator places where a freed one was must get its own copies (2026-12-24: a pass read the previous pass's)."""
    g = torch.Generator(device="cuda").manual_seed(11)
    c, h, n, m = 64, 14, 5000, 64
    qa = torch.randn(c, h, 65, device="cuda", generator=g)
    bias = torch.zeros(n, device="cuda")
    nv = torch.full((c,), n, device="cuda", dtype=torch.long)
    ptrs = []
    for trial in range(3):
        kt = torch.randn(n, 65, device="cuda", generator=g)                       # concept-major, as the read
        keys = kt.t()
        ptrs.append(keys.data_ptr())
        v, i = st.fused_scan_top(qa, keys, bias, nv, m, prec="fp16", certify=True)
        ex = torch.einsum("chd,dn->chn", qa, keys).amax(1).topk(m, -1)
        same = (torch.sort(i, -1).values == torch.sort(ex.indices, -1).values).all(-1).float().mean()
        assert float(same) > 0.97, (trial, float(same))
        del kt, keys, v, i
    assert len(ptrs) == 3



@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("kernels", [False, True])
def test_the_read_on_several_threads_is_the_read_on_one(dtype, kernels):
    """READ_THREADS: the chunks dealt to threads, each on its own stream, give the one-thread read to the bit (the
    same chunks, the same operations), with and without the kernels, under autocast too."""
    from nn.concept_tree import RowReads
    from nn.exact_read import doc_starts
    from tests.test_concept_tree import _inputs, _tree
    q, k, v, x, doc, sink, ds = _inputs(B=1, S=8192, d=64, h=4, seed=7)
    q, k, v, x, doc = (t.cuda() for t in (q, k, v, x, doc))
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    ds = doc_starts(doc)
    sink = (torch.arange(doc.shape[1], device="cuda")[None] - ds < 2) & (doc >= 0)
    tree = _tree(k.float(), v.float(), x, doc, sink)
    reads = RowReads(follow=torch.full((1, tree.levels + 1), 2, dtype=torch.long, device="cuda"),
                     cap=torch.full((1,), 24, dtype=torch.long, device="cuda"),
                     descent=torch.ones(1, dtype=torch.bool, device="cuda"))
    kw = dict(tree=tree, reads=reads, doc=doc, ds=ds, n_sinks=2, key_valid=None, top_k=24, width=12, scan=True,
              rerank=16, chunk=256)                                                  # 32 chunks
    names = ("READ_THREADS", "SCAN_KERNEL", "MEMBER_KERNEL", "GATHER_KERNEL", "MIX_KERNEL", "OPEN_KERNEL")
    saved = {n: getattr(ctm, n) for n in names}
    try:
        if kernels:
            ctm.SCAN_KERNEL, ctm.MEMBER_KERNEL, ctm.GATHER_KERNEL, ctm.MIX_KERNEL, ctm.OPEN_KERNEL = (
                "fp16", True, True, True, True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
            ctm.READ_THREADS = 1
            ref = ctm.tree_read_sparse(q, k, v, **kw)
            for n in (2, 3):
                ctm.READ_THREADS = n
                for _ in range(2):
                    assert torch.equal(ctm.tree_read_sparse(q, k, v, **kw), ref), n
    finally:
        for n_, v_ in saved.items():
            setattr(ctm, n_, v_)
