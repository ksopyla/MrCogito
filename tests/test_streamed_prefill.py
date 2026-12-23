"""The streamed prefill (nn/incremental.py `IncrementalDecoder.prefill(stream=...)`, 2026-12-20): a prompt too long for
one forward is read window by window, as `PerceiverARLM.hidden_states_streamed` reads a row, and the cache keeps the
reading layer's keys and values of the whole prompt and each local layer's last window (a ring).

What must hold (tiny tree models, windows of 128 with an overlap of 64, which holds the local layers' reach):
  * no forward is longer than a window, and the cache holds what the one-forward prefill holds: the reading layer's
    keys and values of every prompt position, each local layer's ring, the state at the prompt's last position;
  * the steps after it give the forward's states over the same row;
  * 🤗 generate prefills long prompts that way (per call or on the model) and writes the tokens of the one-forward
    cache and of the uncached path; a read the streamed reading does not cover is prefilled in one forward.
"""
from __future__ import annotations

import pytest
import torch

import nn.incremental as inc
from nn.incremental import IncrementalDecoder
from nn.perceiver_ar_hub import PerceiverARForCausalLM
from tests.test_hub_export import _prompt, _tiny

W, OV = 128, 64


def _row(L0: int, S: int, B: int = 2):
    ids = _prompt(S, B=B)
    buf = torch.zeros(B, S, dtype=torch.long)
    buf[:, :L0] = ids[:, :L0]
    doc = torch.full((B, S), -1, dtype=torch.long)
    doc[:, :L0] = 0
    return ids, buf, doc


# E42's 0.5B trunk: the thinking loop and a configured carry over a tree the forward reads densely (tree_sparse off,
# no scan): its read has no carry, and the windows read it top-down without one (2026-12-21)
TRUNK = dict(tree_sparse=False, tree_scan=False, tree_rerank=0)


def _arm(arm, cls=None):
    kw = {} if cls is None else {"cls": cls}
    return _tiny("tree_think", **kw, **TRUNK) if arm == "trunk" else _tiny(arm, **kw)


@pytest.mark.parametrize("arm", ["tree", "tree_think", "trunk"])
def test_the_streamed_prefill_keeps_the_one_forward_cache_and_steps_as_the_forward(arm, monkeypatch):
    m = _arm(arm)
    L0, S = 400, 448
    ids, buf, doc = _row(L0, S)
    lengths = []
    real = type(m).hidden_states

    def spy(self, input_ids, *a, **k):
        lengths.append(int(input_ids.shape[1]))
        return real(self, input_ids, *a, **k)

    with torch.no_grad():
        one = IncrementalDecoder(m)
        h1 = one.prefill(buf.clone(), doc.clone(), L0)
        monkeypatch.setattr(type(m), "hidden_states", spy)
        win = IncrementalDecoder(m)
        hw = win.prefill(buf.clone(), doc.clone(), L0, stream=(W, OV))
        monkeypatch.undo()
        assert len(lengths) == 6 and max(lengths) <= W                  # windows from 0, 64, 128, 192, 256, 320
        torch.testing.assert_close(hw, h1, atol=1e-5, rtol=1e-5)
        assert win.K.keys() == one.K.keys() and win.passes == one.passes
        gi = m.config.global_layer_index
        for key, K in one.K.items():
            Kw, Vw, V = win.K[key], win.V[key], one.V[key]
            assert Kw.shape == K.shape
            n = L0 if key[0] == gi else K.shape[1]                       # the reading layer: the prompt's positions
            if key[0] != gi:
                assert K.shape[1] < S                                    # a local layer: its ring
            torch.testing.assert_close(Kw[:, :n], K[:, :n], atol=1e-5, rtol=1e-5, msg=str(key))
            torch.testing.assert_close(Vw[:, :n], V[:, :n], atol=1e-5, rtol=1e-5, msg=str(key))
        for t in range(L0, S):
            a, b = win.step(ids[:, t]), one.step(ids[:, t])
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5, msg=f"t={t}")
            buf[:, t], doc[:, t] = ids[:, t], 0
            if t % 8 == 0:
                ref = m.hidden_states(buf, doc_ids=doc)[:, t]
                assert float((a - ref).abs().max()) < 2e-4, t


def test_the_streamed_prefill_refuses_what_it_does_not_cover():
    with torch.no_grad():
        m = _tiny("concept")                                             # no tree: no streamed reading
        dec = IncrementalDecoder(m)
        assert dec.stream_refusal() is not None
        _, buf, doc = _row(400, 448)
        with pytest.raises(NotImplementedError):
            dec.prefill(buf, doc, 400, stream=(W, OV))
        m = _tiny("tree", tree_follow=0)                                 # every node followed: no descent bound
        assert IncrementalDecoder(m).stream_refusal() is not None
        m = _tiny("tree")
        dec = IncrementalDecoder(m)
        assert dec.stream_refusal() is None
        with pytest.raises(NotImplementedError):                        # the last window (2 tokens) holds no ring
            dec.prefill(buf.clone(), doc.clone(), 386, stream=(W, 0))
        with pytest.raises(ValueError):                                 # not a multiple of the concept block
            dec.prefill(buf.clone(), doc.clone(), 400, stream=(100, 50))


@pytest.mark.parametrize("arm", ["tree", "tree_think", "trunk"])
def test_generate_streams_long_prompts(arm, monkeypatch):
    model = _arm(arm, cls=PerceiverARForCausalLM)
    ids = _prompt(400, B=2)
    kw = dict(max_new_tokens=24, min_new_tokens=24, do_sample=False)
    calls = []
    real = inc.IncrementalDecoder._prefill_streamed

    def spy(self, *a, **k):
        calls.append(a)
        return real(self, *a, **k)

    monkeypatch.setattr(inc.IncrementalDecoder, "_prefill_streamed", spy)
    one = model.generate(input_ids=ids, stream_prefill_from=0, **kw)
    assert not calls
    win = model.generate(input_ids=ids, stream_prefill_from=256, stream_prefill_window=W,
                         stream_prefill_overlap=OV, **kw)
    assert calls == [(W, OV, False)]
    plain = model.generate(input_ids=ids, use_cache=False, **kw)
    assert torch.equal(win, one) and torch.equal(win, plain)
    # on the model: the same; a prompt shorter than the threshold reads in one forward
    model.stream_prefill_from, model.stream_prefill_window, model.stream_prefill_overlap = 256, W, OV
    calls.clear()
    assert torch.equal(model.generate(input_ids=ids, **kw), win) and len(calls) == 1
    calls.clear()
    model.generate(input_ids=ids[:, :200], **kw)
    assert not calls


def test_generate_prefills_an_uncovered_read_in_one_forward():
    model = _tiny("concept", cls=PerceiverARForCausalLM)
    ids = _prompt(400, B=1)
    kw = dict(max_new_tokens=12, min_new_tokens=12, do_sample=False)
    a = model.generate(input_ids=ids, stream_prefill_from=256, stream_prefill_window=W, stream_prefill_overlap=OV,
                       **kw)
    assert torch.equal(a, model.generate(input_ids=ids, use_cache=False, **kw))
