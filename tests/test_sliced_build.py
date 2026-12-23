"""The sliced concept build (2026-12-19, the streamed read at 10M on a 24 GB card) gives the whole-row build's index.

`build_concepts_sliced` / `groups_from_spans_sliced` must return the same ConceptIndex and GroupIndex as
`build_concepts` / `groups_from_spans`, field for field: one document, several documents with sinks, and a padded
tail, chunk sizes that do and do not divide the block count. CPU, random keys at the reading layer's shape
(k, v [B, S, 1, 64], blocks of 512 keys, 64 concepts a block, as the 141.5M tree model)."""
import pytest
import torch

from nn.concept_memory import build_concepts, build_concepts_sliced
from nn.exact_read import ChoiceList, counts, doc_starts

BLOCK, K, D = 512, 64, 64


def _row(B: int, S: int, docs: list[int], pad: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(B, S, 1, D, generator=g).to(torch.bfloat16)
    v = torch.randn(B, S, 1, D, generator=g).to(torch.bfloat16)
    doc = torch.zeros(B, S, dtype=torch.long)
    for i, at in enumerate(docs):
        doc[:, at:] = i + 1
    if pad:
        doc[:, S - pad:] = -1
    ds = doc_starts(doc)
    sink = (torch.arange(S)[None] - ds < 4) & (doc >= 0)
    return k, v, doc, sink


def _same(a, b, name):
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape, f"{name}: {a.dtype}{tuple(a.shape)} vs {b.dtype}{tuple(b.shape)}"
        if a.is_floating_point():
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6, msg=name)
        else:
            assert torch.equal(a, b), f"{name}: {(a != b).sum().item()} entries differ"
    else:
        assert a == b, f"{name}: {a} vs {b}"


@pytest.mark.parametrize("B,n_blocks,docs,pad,chunk", [
    (1, 23, [], 0, 7),            # one document, chunk not dividing the blocks
    (1, 23, [], 0, 256),          # one chunk: falls through to the same arithmetic
    (2, 18, [3000, 7001], 0, 4),  # several documents (sinks at each start), two rows
    (1, 20, [], 700, 6),          # a padded tail
])
def test_sliced_build_equals_whole_row(B, n_blocks, docs, pad, chunk):
    S = n_blocks * BLOCK + 37
    k, v, doc, sink = _row(B, S, docs, pad, seed=n_blocks + chunk)
    whole = build_concepts(k, v, None, doc, sink, block=BLOCK, per_block=K, iters=3, tau=0.05)
    part = build_concepts_sliced(k, v, doc, sink, block=BLOCK, per_block=K, iters=3, tau=0.05, chunk=chunk)
    for f in ("centroid", "n", "mu_k", "var", "mu_v", "block_of", "c_doc", "labels", "block", "per_block"):
        _same(getattr(whole, f), getattr(part, f), f)
    assert part.z is None and whole.z is None
    for f in ("span_start", "span_len", "per_span", "codes", "doc_start", "g_close", "g_doc", "g_minpos", "g_kb",
              "any_doc"):
        _same(getattr(whole.groups, f), getattr(part.groups, f), f"groups.{f}")
    # the prefix counts: int16 in the sliced build (several chunks), the same values
    wp, pp = whole.groups.prefix, part.groups.prefix
    assert pp.dtype == (torch.int16 if part.groups.span_start.numel() > chunk else wp.dtype)
    _same(wp, pp.to(wp.dtype), "groups.prefix")
    # what the read takes from them: member counts in position ranges and the member table, value and type
    g = torch.Generator().manual_seed(1)
    G = whole.groups.n_groups
    gid = torch.randint(0, G, (B, 40), generator=g)
    lo = torch.randint(0, S, (B, 40), generator=g)
    hi = lo + torch.randint(0, 4 * BLOCK, (B, 40), generator=g)
    _same(counts(whole.groups, gid, lo, hi), counts(part.groups, gid, lo, hi), "counts")
    _same(ChoiceList(whole.groups, S, 1, cap=1, m=1).members(), ChoiceList(part.groups, S, 1, cap=1, m=1).members(),
          "members")


def test_too_short_row_is_none():
    k, v, doc, sink = _row(1, 2 * BLOCK, [], 0, seed=0)
    assert build_concepts_sliced(k, v, doc, sink, block=BLOCK, per_block=K, chunk=4) is None
