"""The fast read's edge cases (2026-12-24): nn/concept_tree.py `FAST_READ` (the five Triton kernels of
nn/scan_triton.py, the scan sliced at 2^30 elements, two read threads) against the reference read.

On a CUDA card with Triton, where the kernels engage (head size 64): two rows; several documents in a row; a padded
tail; masked keys; documents shorter than one block; chunks that do not divide the queries; more threads than
chunks; a pool too small for the proof (queries proved by the wider pool or scanned again in fp32); bf16 under
autocast; the same read twice to the bit; exactly tied concepts (a row whose second half repeats its first: the
fused scan's choice scores as the torch scan's, though a tie may be broken for the other concept, so the read is
checked for that, not for equal states); the whole
model's streamed read at window edges and an odd length; the Hub export loaded with `fast_read`. In fp32 the fast
read must give the reference's states to float rounding (a proved fp16 choice is the fp32 choice); in bf16 it must
stay within bf16 rounding of the reference.

On any machine: `read_settings` restores what it set and refuses unknown names; `set_fast_read` goes both ways."""
from __future__ import annotations

import pytest
import torch

import nn.concept_tree as ctm

try:
    import nn.scan_triton as st
    _TRITON = st.triton is not None
except Exception:  # pragma: no cover
    st, _TRITON = None, False

cuda = pytest.mark.skipif(not torch.cuda.is_available() or not _TRITON, reason="CUDA and Triton")


# ---------------------------------------------------------------------------------------------- any machine
def test_read_settings_restore_what_they_set():
    names = list(ctm.FAST_READ)
    before = {n: getattr(ctm, n) for n in names}
    with ctm.read_settings(ctm.FAST_READ):
        assert {n: getattr(ctm, n) for n in names} == ctm.FAST_READ
    assert {n: getattr(ctm, n) for n in names} == before
    with pytest.raises(RuntimeError):
        with ctm.read_settings({"SCAN_KERNEL": "fp16"}):
            raise RuntimeError("inside")
    assert ctm.SCAN_KERNEL == before["SCAN_KERNEL"], "restored after an error too"
    with ctm.read_settings(None), ctm.read_settings({}):
        assert {n: getattr(ctm, n) for n in names} == before
    for bad in ({"SCAN_KERNELS": "fp16"}, {"tree_read_sparse": None}):
        with pytest.raises(KeyError):
            with ctm.read_settings(bad):
                pass


def test_set_fast_read_both_ways():
    names = list(ctm.FAST_READ)
    before = {n: getattr(ctm, n) for n in names}
    try:
        old = ctm.set_fast_read(True)
        assert old == before and {n: getattr(ctm, n) for n in names} == ctm.FAST_READ
        ctm.set_fast_read(False)
        assert {n: getattr(ctm, n) for n in names} == ctm._REFERENCE_READ
    finally:
        for n, v in before.items():
            setattr(ctm, n, v)


def test_the_fast_settings_fall_back_on_the_cpu():
    """No CUDA: every switch takes the torch read, so the fast settings give the reference read to the bit."""
    ref, fast = _read_pair(_case("docs_pad", device="cpu"), torch.float32)
    assert torch.equal(fast, ref)


# ---------------------------------------------------------------------------------------------- the read alone
def _case(name: str, device: str = "cuda", seed: int = 11):
    """q, k, v, x, doc, key_valid, chunk for one edge case (head size 64, 4 query heads)."""
    from tests.test_concept_tree import _inputs
    B, S, chunk = 2, 4096, 0
    q, k, v, x, doc, _, _ = _inputs(B=B, S=S, d=64, h=4, seed=seed)
    kv = None
    if name in ("docs_pad", "chunk_97", "threads_gt_chunks", "small_pool", "masked"):
        doc[0, 1300:] = 1                    # row 0: three documents
        doc[0, 2900:] = 2
        doc[1, 3001:] = -1                   # row 1: one document, then a padded tail (not on a block edge)
    if name == "short_docs":
        doc[:] = torch.arange(S)[None] // 11  # documents of 11 tokens, shorter than one block (16)
    if name == "ties":                        # the second half repeats the first: concepts tied exactly
        h = S // 2
        for t in (q, k, v, x):
            t[:, h:] = t[:, :h]
    if name == "masked":
        g = torch.Generator().manual_seed(seed)
        kv = torch.rand(B, S, generator=g) < 0.8
    if name == "chunk_97":
        chunk = 97                            # does not divide the 4096 queries
    if name == "threads_gt_chunks":
        chunk = 4096                          # one chunk per row, two threads
    q, k, v, x, doc = (t.to(device) for t in (q, k, v, x, doc))
    kv = kv.to(device) if kv is not None else None
    return q, k, v, x, doc, kv, chunk


def _read_pair(case, dtype, fast_extra: dict | None = None, repeat: int = 1):
    """The reference read and the fast read of one case (the fast one `repeat` times, checked equal to the bit)."""
    from nn.concept_tree import RowReads
    from nn.exact_read import doc_starts
    from tests.test_concept_tree import _tree
    q, k, v, x, doc, kv, chunk = case
    dev = q.device
    ds = doc_starts(doc)
    sink = (torch.arange(doc.shape[1], device=dev)[None] - ds < 2) & (doc >= 0)
    tree = _tree(k, v, x, doc, sink)
    B = q.shape[0]
    reads = RowReads(follow=torch.full((B, tree.levels + 1), 2, dtype=torch.long, device=dev),
                     cap=torch.full((B,), 24, dtype=torch.long, device=dev),
                     descent=torch.ones(B, dtype=torch.bool, device=dev))
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    kw = dict(tree=tree, reads=reads, doc=doc, ds=ds, n_sinks=2, key_valid=kv, top_k=24, width=12, scan=True,
              rerank=16, chunk=chunk)
    auto = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16)
    with torch.no_grad(), torch.autocast(**auto):
        with ctm.read_settings(ctm._REFERENCE_READ):
            ref = ctm.tree_read_sparse(q, k, v, **kw)
        with ctm.read_settings({**ctm.FAST_READ, **(fast_extra or {})}):
            fast = ctm.tree_read_sparse(q, k, v, **kw)
            for _ in range(repeat - 1):
                assert torch.equal(ctm.tree_read_sparse(q, k, v, **kw), fast), "the same read twice, to the bit"
    return ref, fast


def _close(fast, ref, dtype):
    assert fast.shape == ref.shape and bool(torch.isfinite(fast).all())
    d = (fast.float() - ref.float()).abs()
    if dtype == torch.float32:
        # float rounding; a choice at a near tie may flip for a query (a few numbers, a little)
        assert float((d > 2e-4).float().mean()) < 1e-3 and float(d.max()) < 0.05, (float(d.max()), int((d > 2e-4).sum()))
    else:
        scale = float(ref.float().abs().mean())
        assert float(d.mean()) < 0.02 * scale, (float(d.mean()), scale)


CASES = ["docs_pad", "masked", "short_docs", "chunk_97", "threads_gt_chunks", "small_pool"]


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("name", CASES)
def test_the_fast_read_is_the_reference_read(name, dtype):
    extra = {"SCAN_KERNEL_POOL": 1.0} if name == "small_pool" else None
    before = dict(st.STATS)
    ref, fast = _read_pair(_case(name), dtype, extra, repeat=2)
    _close(fast, ref, dtype)
    n = st.STATS["queries"] - before.get("queries", 0)
    assert n > 0, "the fused scan ran"
    if name == "small_pool":
        assert st.STATS["wider"] - before.get("wider", 0) > 0, "a pool of exactly the wanted concepts needs the wider one"


@cuda
@pytest.mark.parametrize("prec", ["ieee", "fp16"])
def test_tied_concepts_are_chosen_as_well_as_torch_chooses(prec):
    """Concepts tied exactly (the second half of the keys and biases repeats the first): the fused scan's best scores
    are the torch scan's (to fp32 rounding) for every query, so where they differ the two broke a tie between equal
    concepts, not a choice, and no query is left without m distinct visible concepts. (The fp16 pool is rescored in
    fp32, so a tie inside it is broken by the exact top-k; the proof fails only where the pool's edge comes near the
    m-th score, which depends on the keys, and torch draws other keys from the same seed on a card with another
    count of processors: 2026-12-25, the L4 and the T4 widened no query here, the others did.)"""
    from evaluation.scan_kernel_bench import torch_scan
    g = torch.Generator(device="cuda").manual_seed(2)
    c, h, D, n, m = 256, 14, 65, 8000, 128
    qa = torch.randn(c, h, D, device="cuda", generator=g)
    keys = torch.randn(D, n, device="cuda", generator=g) * 0.3
    bias = torch.randn(n, device="cuda", generator=g) * 0.5 + 3.0
    keys[:, n // 2:], bias[n // 2:] = keys[:, :n // 2], bias[:n // 2]
    nv = torch.randint(n // 2 + m, n + 1, (c,), device="cuda", generator=g)      # both copies visible to most
    rv, _ = torch_scan(qa, keys, bias, nv, m)
    v, i = st.fused_scan_top(qa, keys, bias, nv, m, prec=prec, certify=prec == "fp16", pool=1.5)
    torch.testing.assert_close(v, rv, atol=1e-4, rtol=1e-5)
    assert bool((i < nv[:, None]).all()) and all(len(set(r.tolist())) == m for r in i), "m distinct visible concepts"


@cuda
def test_the_fast_read_of_a_repeated_row_breaks_ties_only():
    """The whole read on a row whose second half repeats its first, in fp32: deterministic, finite, and the same as
    the reference except where tied concepts were broken the other way (a few queries; their states stay of the
    reference's size)."""
    ref, fast = _read_pair(_case("ties"), torch.float32, repeat=2)
    assert bool(torch.isfinite(fast).all())
    d = (fast - ref).abs()
    differ = (d > 2e-4).flatten(2).any(-1).float().mean()                  # share of (row, query) with a change
    assert float(differ) < 0.05 and float(d.max()) < 0.1 * float(ref.abs().max()), (float(differ), float(d.max()))


# ---------------------------------------------------------------------------------------------- the whole model
def _model64(**kw):
    """The tiny tree model with head size 64 (where the kernels engage), the scan and the re-rank on."""
    from tests.test_concept_tree import SPARSE, TREE, _model
    return _model(warm=True, **{**TREE, **SPARSE, "tree_scan": True, "tree_rerank": 16, "head_dim": 64,
                                "num_attention_heads": 4, "hidden_size": 256, "intermediate_size": 512, **kw})


@cuda
@pytest.mark.parametrize("S,window,overlap", [(592, 128, 64), (601, 160, 96), (1024, 256, 128)])
def test_the_streamed_model_read_with_the_fast_settings(S, window, overlap):
    from tests.test_concept_tree import _ids
    m = _model64().cuda()
    ids = _ids(S=S, B=2).cuda()
    before = st.STATS["queries"]
    with torch.no_grad():
        with ctm.read_settings(ctm._REFERENCE_READ):
            ref = m.hidden_states_streamed(ids, window=window, overlap=overlap)
        with ctm.read_settings(ctm.FAST_READ):
            fast = m.hidden_states_streamed(ids, window=window, overlap=overlap)
            again = m.hidden_states_streamed(ids, window=window, overlap=overlap)
    assert st.STATS["queries"] > before, "the fused scan ran"
    assert torch.equal(fast, again), "the same streamed read twice, to the bit"
    _close(fast, ref, torch.float32)


@cuda
def test_the_hub_export_reads_fast_when_asked(tmp_path):
    """The exported tree model (the kernels in the flat file): `fast_read` on by default (2026-12-26), through the
    kernels, gives the logits of `from_pretrained(..., fast_read=False)` to float rounding on the card, and leaves
    the module's settings as they were."""
    from transformers import AutoModelForCausalLM

    from nn.perceiver_ar_lm import PerceiverARLM
    from tests.test_hub_export import ARMS, _exporter, _prompt
    from tests.test_latent_memory import cfg as base_cfg
    torch.manual_seed(3)
    m = PerceiverARLM(base_cfg(**dict(ARMS["tree"], head_dim=64, num_attention_heads=4, hidden_size=256,
                                      intermediate_size=512))).eval()
    for layer in m.layers:
        layer.attn.wo.weight.data.normal_(0, 0.2)
        layer.mlp.down.weight.data.normal_(0, 0.2)
    m.save_pretrained(tmp_path / "ckpt")
    man = _exporter().export(tmp_path / "ckpt", tmp_path / "export")
    assert "nn/scan_triton.py" in man["vendored_modules"]
    ids = _prompt(600, B=2).cuda()
    out = {}
    for fast in (False, True):
        hub = AutoModelForCausalLM.from_pretrained(str(tmp_path / "export"), trust_remote_code=True,
                                                   local_files_only=True, dtype=torch.float32,
                                                   **({} if fast else {"fast_read": False})).cuda().eval()
        assert bool(hub.config.fast_read) is fast
        mod = __import__(type(hub).__module__, fromlist=["_"])
        before = (mod.SCAN_KERNEL, mod.READ_THREADS, dict(mod.STATS))
        with torch.no_grad():
            out[fast] = hub(ids).logits
        assert (mod.SCAN_KERNEL, mod.READ_THREADS) == before[:2], "the settings come back after the forward"
        ran = mod.STATS["queries"] - before[2].get("queries", 0)
        assert (ran > 0) is fast, ran
    _close(out[True], out[False], torch.float32)


@cuda
def test_steps_and_a_session_with_the_fast_settings():
    """The cached decoder's top-down steps (a read of one query: one chunk, two threads) and a session's mark,
    rollback and scored continuations, with the fast settings: the reference's states and log-probabilities to float
    rounding; the replay after a rollback is the first pass to the bit."""
    from nn.incremental import IncrementalDecoder
    from tests.test_concept_tree import _ids
    m = _model64().cuda()
    L0, S = 400, 448
    ids = _ids(S=S, B=2).cuda()
    out = {}
    for name, settings in (("ref", ctm._REFERENCE_READ), ("fast", ctm.FAST_READ)):
        buf = torch.zeros_like(ids)
        buf[:, :L0] = ids[:, :L0]
        doc = torch.full_like(ids, -1)
        doc[:, :L0] = 0
        with torch.no_grad(), ctm.read_settings(settings):
            dec = IncrementalDecoder(m)
            dec.sparse_from = 0                                                   # top-down at every length
            dec.prefill(buf, doc, L0)
            first = [dec.step(ids[:, t]).reshape(2, -1) for t in range(L0, L0 + 16)]
            mk = dec.mark()
            tail = [dec.step(ids[:, t]).reshape(2, -1) for t in range(L0 + 16, L0 + 24)]
            dec.rollback(mk)
            again = [dec.step(ids[:, t]).reshape(2, -1) for t in range(L0 + 16, L0 + 24)]
            assert torch.equal(torch.stack(again), torch.stack(tail)), "a rollback replays the steps to the bit"
            dec.rollback(mk)
            conts = [ids[0, L0 + 16:L0 + 16 + n] for n in (1, 3, 9)]
            logp = dec.score_continuations(first[-1], conts)[0]
        out[name] = torch.stack(first + tail), logp
    _close(out["fast"][0], out["ref"][0], torch.float32)
    torch.testing.assert_close(out["fast"][1], out["ref"][1], atol=2e-3, rtol=1e-4)
