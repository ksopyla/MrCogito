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
    for prec, pool in (("ieee", 1.25), ("fp16", 1.25), ("fp16", 1.01)):
        st.STATS.update(queries=0, wider=0, again=0)
        v, i = st.fused_scan_top(qa, kt_view, bias_all, nv, 128, prec=prec, certify=prec == "fp16", pool=pool,
                                 n=30011)
        torch.testing.assert_close(v, rv, atol=1e-4, rtol=1e-5)
        assert _same_sets(i, ri, rv)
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
