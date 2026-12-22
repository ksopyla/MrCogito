"""Long sessions with the cached decoder (2026-12-22): one read of a document, many questions.

  * `feed_window` writes a run of tokens in one forward and leaves the row as a streamed prefill whose last window
    began at the same position leaves it: the same keys and values, rings, final state and later steps;
  * against one step per token (`feed`) it differs only as the streamed read differs from a single forward;
  * `mark` / `rollback` (no copy of the document) answer questions as `snapshot` / `restore` do;
  * `save_session` / `load_session`: a file of tensors and numbers that `torch.load(weights_only=True)` reads, and a
    decoder loaded from it steps as the one that saved it.
Tiny tree models (the released tree model's read; the 0.5B's thinking loop; its dense trunk read), CPU."""
from __future__ import annotations

import pytest
import torch

from nn.incremental import IncrementalDecoder
from tests.test_hub_export import _tiny
from tests.test_streamed_prefill import OV, TRUNK, W, _row

ARMS = ["tree", "tree_think", "trunk"]


def _arm(arm):
    return _tiny("tree_think", **TRUNK) if arm == "trunk" else _tiny(arm)


def _same_cache(a: IncrementalDecoder, b: IncrementalDecoder, n: int, tol: float) -> None:
    gi = a.gi
    assert a.K.keys() == b.K.keys() and a.passes == b.passes and a.t == b.t
    for key in a.K:
        m = n if key[0] == gi else a.K[key].shape[1]
        torch.testing.assert_close(a.K[key][:, :m], b.K[key][:, :m], atol=tol, rtol=tol, msg=f"K{key}")
        torch.testing.assert_close(a.V[key][:, :m], b.V[key][:, :m], atol=tol, rtol=tol, msg=f"V{key}")
    for r in range(a.passes):
        ca, cb = a.cc[r], b.cc[r]
        assert (ca is None) == (cb is None)
        if ca is not None:  # the closed blocks (the open one is grouped at its end, and not read before)
            nb, K = a.t // ca[0].block, ca[0].per_block
            assert torch.equal(ca[0].labels[:, :nb], cb[0].labels[:, :nb]), f"pass {r}: the grouping differs"
            torch.testing.assert_close(ca[0].mu_k[:, :nb * K], cb[0].mu_k[:, :nb * K], atol=tol, rtol=tol)


@pytest.mark.parametrize("arm", ARMS)
def test_a_window_fed_is_the_streamed_prefills_next_window(arm):
    m = _arm(arm)
    L0, L1, S = 320, 384, 448                      # 320 is a window start of the streamed read of 384 tokens
    ids, buf, doc = _row(L1, S)
    with torch.no_grad():
        ref = IncrementalDecoder(m)
        h_ref = ref.prefill(buf.clone(), doc.clone(), L1, stream=(W, OV))
        dec = IncrementalDecoder(m)
        b0, d0 = buf.clone(), doc.clone()
        b0[:, L0:], d0[:, L0:] = 0, -1
        dec.prefill(b0, d0, L0, stream=(W, OV))
        h = dec.feed_window(ids[:, L0:L1], overlap=OV)
        torch.testing.assert_close(h, h_ref, atol=1e-6, rtol=1e-6)
        assert torch.equal(dec.buf[:, :L1], ref.buf[:, :L1]) and torch.equal(dec.doc, ref.doc)
        _same_cache(dec, ref, L1, 1e-6)
        for t in range(L1, S):                     # later steps, across block ends
            torch.testing.assert_close(dec.step(ids[:, t]), ref.step(ids[:, t]), atol=1e-5, rtol=1e-5, msg=f"t={t}")


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("stream", [True, False])
def test_a_window_fed_is_close_to_a_step_per_token(arm, stream):
    """After a streamed prefill or a one-forward one, and from a position that is not a block start: the states of
    the fed window's last token and of the steps after it are the per-token steps' as closely as the streamed read
    is the single forward's (the local layers reach beyond the overlap by a hair)."""
    m = _arm(arm)
    L0, n, S = 331, 53, 448
    ids, buf, doc = _row(L0, S)
    with torch.no_grad():
        a, b = IncrementalDecoder(m), IncrementalDecoder(m)
        for dec in (a, b):
            dec.prefill(buf.clone(), doc.clone(), L0, stream=(W, OV) if stream else None)
        ha = a.feed(ids[:, L0:L0 + n])
        hb = b.feed_window(ids[:, L0:L0 + n], overlap=OV)
        assert b.t == a.t == L0 + n and b.L0 == L0 + n
        assert float((ha - hb).abs().max()) < 2e-3
        worst = 0.0
        for t in range(L0 + n, S):
            worst = max(worst, float((a.step(ids[:, t]) - b.step(ids[:, t])).abs().max()))
        assert worst < 2e-3, worst


@pytest.mark.parametrize("arm", ARMS)
def test_a_mark_answers_as_a_snapshot(arm):
    m = _arm(arm)
    L0, S = 331, 448
    ids, buf, doc = _row(L0, S)
    q1, q2 = ids[:, 400:431], ids[:, 380:399].flip(1)
    with torch.no_grad():
        ref = IncrementalDecoder(m)
        ref.prefill(buf.clone(), doc.clone(), L0, stream=(W, OV))
        snap = ref.snapshot()
        dec = IncrementalDecoder(m)
        dec.prefill(buf.clone(), doc.clone(), L0, stream=(W, OV))
        mark = dec.mark()
        assert sum(x.numel() for pair in mark["rings"].values() for x in pair) < sum(
            x.numel() for x in snap["K"].values()), "the mark holds no copy of the document's keys"
        for q, new in ((q1, 40), (q2, 70), (q1, 40)):                # answers that cross block ends, then the first again
            want = ref.ask(snap, q, new, eos=-1)
            got = dec.ask(mark, q, new, eos=-1)
            assert torch.equal(got, want)
            torch.testing.assert_close(dec.step(ids[:, 5]), ref.step(ids[:, 5]), atol=1e-6, rtol=1e-6)
        # the fed window from a mark: the same question twice gives the same answer
        one = dec.ask(mark, q1, 40, eos=-1, window=OV)
        assert torch.equal(dec.ask(mark, q1, 40, eos=-1, window=OV), one)
        with pytest.raises(ValueError):
            ref.rollback(mark)                                       # a mark of another decoder's row


@pytest.mark.parametrize("arm", ARMS)
def test_a_saved_session_loads_and_steps_as_the_one_saved(arm, tmp_path):
    m = _arm(arm)
    L0, S = 331, 448
    ids, buf, doc = _row(L0, S)
    path = str(tmp_path / "session.pt")
    with torch.no_grad():
        dec = IncrementalDecoder(m)
        dec.prefill(buf.clone(), doc.clone(), L0, stream=(W, OV))
        for t in range(L0, L0 + 9):                                   # a few written tokens belong to the session too
            dec.step(ids[:, t])
        dec.save_session(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert state["t"] == L0 + 9 and state["format"] == 1
        new = IncrementalDecoder(m)
        new.load_session(path, room=S - (L0 + 9))
        assert new.S == dec.S and new.t == dec.t
        _same_cache(new, dec, L0 + 9, 1e-6)
        for t in range(L0 + 9, S):
            torch.testing.assert_close(new.step(ids[:, t]), dec.step(ids[:, t]), atol=1e-5, rtol=1e-5, msg=f"t={t}")
        state["hidden"] += 1                                          # a file of another model is refused
        torch.save(state, path)
        with pytest.raises(ValueError):
            IncrementalDecoder(m).load_session(path)
