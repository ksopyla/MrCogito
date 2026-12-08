"""evaluation/streamed_generate.py: the kept windowed read of a prompt, its last window read again per answer token."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from evaluation.streamed_generate import StreamedPrefix, grid_starts, recompute_greedy
from tests.test_concept_tree import SPARSE, TREE, _ids, _model


def test_grid_starts_are_the_streamed_reads_windows():
    assert grid_starts(592, 128, 64) == [0, 128, 192, 256, 320, 384, 448, 512, 576]
    assert grid_starts(100, 128, 64) == [0]
    S, W, O = 10485760, 65536, 8192
    g = grid_starts(S, W, O)
    assert g[1] == W and all(b - a == W - O for a, b in zip(g[1:-1], g[2:])) and S - (g[-1] - O) <= W


@pytest.mark.parametrize("scan", [False, True])
@pytest.mark.parametrize("window,overlap", [(128, 64), (160, 96)])
def test_the_last_window_read_again_is_the_streamed_read(window, overlap, scan):
    """Teacher-forced: the tail's states through the kept memory are hidden_states_streamed's last states, and reading
    the tail twice gives the same states (the memory is not changed by a read)."""
    m = _model(warm=True, **{**TREE, **SPARSE, "tree_scan": scan})
    ids = _ids(S=592, B=1)
    S = ids.shape[1]
    upto = grid_starts(S, window, overlap)[-1]
    with torch.no_grad():
        ref = m.hidden_states_streamed(ids, window=window, overlap=overlap, keep_last=S - upto)
        pre = StreamedPrefix(m, ids, upto, window=window, overlap=overlap)
        h = pre.states(ids[:, pre.lo:])[:, upto - pre.lo:]
        torch.testing.assert_close(h, ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pre.states(ids[:, pre.lo:])[:, upto - pre.lo:], ref, atol=1e-6, rtol=1e-6)
        assert m.layers[m.config.global_layer_index].attn.stream is None


def test_greedy_reads_its_own_tokens_and_stops():
    """Each decoded token is the argmax after the prompt and the tokens said before it, read through the kept memory;
    the states are the single forward's (as close as the streamed read is); `stop` and eos end the answer."""
    m = _model(warm=True, **{**TREE, **SPARSE, "tree_scan": True})
    ids = _ids(S=560, B=1)
    window, overlap = 128, 64
    upto = grid_starts(ids.shape[1], window, overlap)[-1]
    W = m.lm_head.weight
    with torch.no_grad():
        pre = StreamedPrefix(m, ids, upto, window=window, overlap=overlap)
        said = pre.greedy(ids[:, pre.lo:], 6, eos=-1)
        assert len(said) == 6
        row = torch.cat([ids, torch.tensor([said])], 1)
        for i, t in enumerate(said):  # the argmax of the tail read with the tokens before it
            x = row[:, pre.lo:ids.shape[1] + i]
            assert int(F.linear(pre.states(x)[:, -1], W).argmax(-1)) == t
        full = m.hidden_states(row[:, :-1])[:, ids.shape[1] - 1:]
        mine = pre.states(row[:, pre.lo:-1])[:, ids.shape[1] - 1 - pre.lo:]
        d = (full - mine).abs()
        assert float((d > 3e-4).float().mean()) < 2e-3 and float(d.max()) < 0.05
        assert pre.greedy(ids[:, pre.lo:], 6, eos=-1, stop=lambda s: len(s) == 2) == said[:2]
        assert pre.greedy(ids[:, pre.lo:], 6, eos=said[0]) == said[:1]
        # with no prefix (the row shorter than a window) it is the plain decoding by a full forward per token
        short = ids[:, :120]
        one = StreamedPrefix(m, short, 0, window=window, overlap=overlap)
        assert one.lo == 0 and one.greedy(short, 4, eos=-1) == recompute_greedy(m, short, 4, eos=-1)


def test_a_start_off_the_grid_is_refused():
    m = _model(warm=True, **{**TREE, **SPARSE})
    with pytest.raises(ValueError):
        StreamedPrefix(m, _ids(S=592, B=1), 150, window=128, overlap=64)
