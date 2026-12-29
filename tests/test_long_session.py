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


# ------------------------------------------------------------------ the 🤗 generate path
@pytest.mark.parametrize("arm", ARMS)
def test_generate_with_a_cache_reads_the_document_once(arm, monkeypatch):
    """A cache returned by `generate` and handed to later calls over the same document: other questions (not a
    continuation of what the cache last wrote), a question longer than the slots the first call left (the row grows),
    and a plain continuation write the tokens of a fresh call, and the document is prefilled once."""
    import nn.incremental as inc
    from nn.perceiver_ar_hub import PerceiverARForCausalLM
    from tests.test_hub_export import _prompt

    model = _tiny("tree_think", cls=PerceiverARForCausalLM, **TRUNK) if arm == "trunk" else _tiny(
        arm, cls=PerceiverARForCausalLM)
    model.stream_prefill_from, model.stream_prefill_window, model.stream_prefill_overlap = 256, W, OV
    ids = _prompt(700, B=1)
    doc_ids, q1, q2, q3 = ids[:, :331], ids[:, 400:431], ids[:, 500:519], ids[:, 331:700]
    kw = dict(max_new_tokens=24, min_new_tokens=24, do_sample=False)
    fresh = {name: model.generate(input_ids=torch.cat([doc_ids, q], 1), **kw)
             for name, q in (("q1", q1), ("q2", q2), ("q3", q3))}
    prefills = []
    real = inc.IncrementalDecoder.prefill

    def spy(self, *a, **k):
        prefills.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(inc.IncrementalDecoder, "prefill", spy)
    out = model.generate(input_ids=doc_ids, return_dict_in_generate=True, **kw)
    cache = out.past_key_values
    assert len(prefills) == 1 and cache.mark is not None
    for name, q in (("q1", q1), ("q2", q2), ("q3", q3), ("q1", q1)):   # q3 does not fit the first row: it grows
        got = model.generate(input_ids=torch.cat([doc_ids, q], 1), past_key_values=cache, **kw)
        assert torch.equal(got, fresh[name]), name
    # a continuation of the last answer (prompt + question + answer + more) steps on from the cache
    more = torch.cat([fresh["q1"], q2], 1)
    got = model.generate(input_ids=more, past_key_values=cache, **kw)
    assert len(prefills) == 1, "the document was read again"
    monkeypatch.undo()
    assert torch.equal(got, model.generate(input_ids=more, **kw))
    # a row that does not begin with the cached prompt is read from its start
    other = torch.cat([doc_ids.flip(1), q1], 1)
    assert torch.equal(model.generate(input_ids=other, past_key_values=cache, **kw), model.generate(input_ids=other, **kw))


def test_generate_writes_a_long_question_in_one_forward_when_asked(monkeypatch):
    import nn.incremental as inc
    from nn.perceiver_ar_hub import PerceiverARForCausalLM
    from tests.test_hub_export import _prompt

    model = _tiny("tree", cls=PerceiverARForCausalLM)
    model.stream_prefill_from, model.stream_prefill_window, model.stream_prefill_overlap = 256, W, OV
    ids = _prompt(500, B=1)
    doc_ids, q = ids[:, :331], ids[:, 400:453]
    kw = dict(max_new_tokens=16, min_new_tokens=16, do_sample=False)
    cache = model.generate(input_ids=doc_ids, return_dict_in_generate=True, **kw).past_key_values
    fed = []
    real = inc.IncrementalDecoder.feed_window

    def spy(self, tokens, **k):
        fed.append(int(tokens.shape[1]))
        return real(self, tokens, **k)

    monkeypatch.setattr(inc.IncrementalDecoder, "feed_window", spy)
    row = torch.cat([doc_ids, q], 1)
    stepped = model.generate(input_ids=row, past_key_values=cache, **kw)
    assert not fed
    windowed = model.generate(input_ids=row, past_key_values=cache, feed_window_from=8, **kw)
    assert fed == [q.shape[1]]
    assert windowed.shape == stepped.shape and torch.equal(windowed[:, :row.shape[1]], row)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("stream", [True, False])
def test_continuations_are_scored_after_one_read(arm, stream):
    """`score_continuations`: several candidate continuations of one read document, each scored a step per token
    from a mark and rolled back. Read in one forward, each sum is the model's own forward over the row with that
    continuation written after the prompt; read in windows, it is what a decoder restored from a snapshot and
    stepped by hand gives. The decoder is left where it was, and the model's own greedy answer scores as greedy."""
    m = _arm(arm)
    L0, S, B = 331, 448, 2
    ids, buf, doc = _row(L0, S)
    how = (W, OV) if stream else None
    with torch.no_grad():
        own = IncrementalDecoder(m).greedy(buf.clone(), doc.clone(), L0, 5, eos=-1)[:, L0:L0 + 5]  # per row
        conts = [ids[:, 400:401],          # one token: no step at all
                 ids[:, 380:437],          # 57 tokens, across block ends
                 ids[0, 100:117],          # one row of ids for both batch rows
                 own]                      # the model's first choices, a different row each
        dec = IncrementalDecoder(m)
        h = dec.prefill(buf.clone(), doc.clone(), L0, stream=how)
        logp, greedy = dec.score_continuations(h, conts)
        assert logp.shape == (4, B) and greedy.shape == (4, B) and greedy.dtype == torch.bool
        assert int(dec.t) == L0 and torch.equal(dec.buf, buf) and bool(greedy[3].all()) and not bool(greedy[1].any())
        again = dec.score_continuations(h, conts)
        torch.testing.assert_close(again[0], logp, atol=1e-6, rtol=1e-6)
        assert torch.equal(again[1], greedy)

        ref = IncrementalDecoder(m)
        h_ref = ref.prefill(buf.clone(), doc.clone(), L0, stream=how)
        snap = ref.snapshot()
        for i, c in enumerate(conts):
            c = c[None].expand(B, -1) if c.dim() == 1 else c
            n = c.shape[1]
            if stream:                     # by hand from a snapshot: restore, step, the forward's head
                ref.restore(snap)
                hs = [h_ref] + [ref.step(c[:, j]) for j in range(n - 1)]
                lg = torch.nn.functional.linear(torch.stack(hs, 1), m.lm_head.weight).float()
                cap = m.config.logit_softcap
                lg = cap * torch.tanh(lg / cap) if cap else lg
            else:                          # the model's forward over prompt + continuation
                row, d = buf.clone(), doc.clone()
                row[:, L0:L0 + n], d[:, L0:L0 + n] = c, 0
                lg = m(row, doc_ids=d).logits[:, L0 - 1:L0 - 1 + n]
            lsm = torch.log_softmax(lg, -1)
            want = lsm.gather(2, c[..., None]).squeeze(2).sum(1)
            torch.testing.assert_close(logp[i], want, atol=2e-4, rtol=2e-4, msg=f"continuation {i}")
            assert torch.equal(greedy[i], (lsm.argmax(-1) == c).all(1)), f"continuation {i}: greedy"
        ref.restore(snap)                  # the scored decoder steps on as one that never scored
        for t in range(L0, L0 + 40):
            torch.testing.assert_close(dec.step(ids[:, t]), ref.step(ids[:, t]), atol=1e-6, rtol=1e-6, msg=f"t={t}")
        with pytest.raises(ValueError):
            dec.score_continuations(h, [ids[0, :S]])      # longer than the row's free slots


# ------------------------------------------------------------------ read once, ask many: the public API (2026-12-29)
def _hub_arm(arm):
    from nn.perceiver_ar_hub import PerceiverARForCausalLM

    model = _tiny("tree_think", cls=PerceiverARForCausalLM, **TRUNK) if arm == "trunk" else _tiny(
        arm, cls=PerceiverARForCausalLM)
    model.stream_prefill_from, model.stream_prefill_window, model.stream_prefill_overlap = 256, W, OV
    return model


@pytest.mark.parametrize("arm", ARMS)
def test_read_once_ask_many_save_and_load(arm, tmp_path, monkeypatch):
    """`read` a document once, `ask` several questions (one longer than the room left: the row grows): each answer is
    the tokens a fresh `generate` over document + question writes. `save_document` / `load_document` answer the same
    without reading the document again."""
    import nn.incremental as inc
    from tests.test_hub_export import _prompt

    model = _hub_arm(arm)
    ids = _prompt(700, B=1)
    doc_ids = ids[:, :331]
    qs = {"q1": ids[:, 400:431], "q2": ids[:, 500:519], "q3": ids[:, 331:700]}
    kw = dict(max_new_tokens=24, min_new_tokens=24, do_sample=False)
    fresh = {}
    for name, q in qs.items():
        row = torch.cat([doc_ids, q], 1)
        fresh[name] = model.generate(input_ids=row, **kw)[:, row.shape[1]:]
    prefills = []
    real = inc.IncrementalDecoder.prefill
    monkeypatch.setattr(inc.IncrementalDecoder, "prefill", lambda self, *a, **k: prefills.append(1) or real(self, *a, **k))
    cache = model.read(doc_ids[0], room=64)
    assert len(prefills) == 1 and cache.q_scale == 1.0
    for name in ("q1", "q2", "q3", "q1"):                               # q3 needs more than the 64 free slots
        assert torch.equal(model.ask(cache, qs[name], **kw), fresh[name]), name
    path = tmp_path / "doc.pt"
    model.save_document(cache, str(path))
    assert torch.load(path, map_location="cpu", weights_only=True)["t"] == 331   # the document only
    loaded = model.load_document(str(path), room=64)
    for name in ("q2", "q1", "q3"):
        assert torch.equal(model.ask(loaded, qs[name], **kw), fresh[name]), name
    assert torch.equal(model.ask(cache, qs["q2"], **kw), fresh["q2"])   # the saved cache still answers
    assert len(prefills) == 1, "the document was read again"
    with pytest.raises(ValueError):
        model.ask(None, qs["q1"])


def test_read_scales_a_long_documents_queries_and_restores_the_weights():
    """Past `length_scale_from` tokens, `read`'s cache multiplies the reading layer's queries by ln N / ln that length
    in each of its calls (the answers of a model scaled by hand), and the loaded weights are unchanged after each."""
    import copy
    import math

    from tests.test_hub_export import _prompt

    model = _hub_arm("tree")
    model.length_scale_from = 128
    ids = _prompt(700, B=1)
    doc_ids, q = ids[:, :331], ids[:, 400:431]
    kw = dict(max_new_tokens=24, min_new_tokens=24, do_sample=False)
    w = model.layers[model.config.global_layer_index].attn.q_norm.weight
    w0 = w.detach().clone()
    cache = model.read(doc_ids, room=64)
    f = math.log(331) / math.log(128)
    assert cache.q_scale == pytest.approx(f) and torch.equal(w, w0)
    got = model.ask(cache, q, **kw)
    assert torch.equal(w, w0)
    ref = copy.deepcopy(model)
    ref.length_scale_from = 0
    with torch.no_grad():
        ref.layers[ref.config.global_layer_index].attn.q_norm.weight.copy_((w0.float() * f).to(w0.dtype))
    row = torch.cat([doc_ids, q], 1)
    assert torch.equal(got, ref.generate(input_ids=row, **kw)[:, row.shape[1]:])
    plain = copy.deepcopy(model)
    plain.length_scale_from = 0
    with torch.no_grad():                                               # the scale changes what the model computes
        assert not torch.allclose(ref(input_ids=row).logits, plain(input_ids=row).logits)
