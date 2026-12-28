"""The compiled build of a block mask with its sort outside the compiled part (`compiled_block_mask`,
MASK_SORT_EAGER): the same BlockMask as the eager build, whatever the route."""
import pytest
import torch

import nn.perceiver_ar_lm as lm


def _fields(bm):
    return (bm.kv_num_blocks, bm.kv_indices, bm.full_kv_num_blocks, bm.full_kv_indices)


def _pred(B, Q, dev):
    doc = torch.zeros(2, Q, dtype=torch.int32, device=dev)
    doc[1, 700:] = 1

    def pred(b, h, q, kv):
        band = (kv <= q) & (q - kv < 300)
        return band if B is None else band & (doc[b, q] == doc[b, kv])

    return pred


@pytest.mark.parametrize("B", [None, 2])
@pytest.mark.parametrize("sort_eager", [True, False])
def test_compiled_block_mask_equals_the_eager_build(B, sort_eager, monkeypatch):
    from torch.nn.attention.flex_attention import create_block_mask

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Q, KV = 1536, 1024
    pred = _pred(B, Q, dev)
    monkeypatch.setattr(lm, "MASK_SORT_EAGER", sort_eager)
    with torch.no_grad():
        got = lm.compiled_block_mask(pred, B=B, Q_LEN=Q, KV_LEN=KV, device=dev)
    ref = create_block_mask(pred, B=B, H=None, Q_LEN=Q, KV_LEN=KV, device=dev)
    for a, b in zip(_fields(got), _fields(ref)):
        assert (a is None) == (b is None)
        if a is not None:
            assert a.shape == b.shape and torch.equal(a, b)
    assert got.seq_lengths == ref.seq_lengths and got.BLOCK_SIZE == ref.BLOCK_SIZE


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the compiled mask build is CUDA's")
def test_under_a_gradient_the_mask_is_built_as_first_written(monkeypatch):
    import torch.nn.attention.flex_attention as fa

    seen = []
    real = fa.create_block_mask

    def spy(*a, **k):
        seen.append(k.get("_compile", False))
        return real(*a, **{**k, "_compile": False})

    monkeypatch.setattr(fa, "create_block_mask", spy)
    dev = torch.device("cuda")
    with torch.enable_grad():
        lm.compiled_block_mask(_pred(None, 512, dev), B=None, Q_LEN=512, KV_LEN=512, device=dev)
    assert seen == [True]
    with torch.no_grad():
        lm.compiled_block_mask(_pred(None, 512, dev), B=None, Q_LEN=512, KV_LEN=512, device=dev)
    assert seen == [True]  # no gradient: the grids compiled, the sort in ordinary code
