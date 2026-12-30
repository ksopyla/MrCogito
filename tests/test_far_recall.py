"""E42c: question windows trained against a kept memory (`IncrementalDecoder.window_states`, the reading layer's
`stream["grad"]`, the stream replayed under gradient checkpointing). CPU, the tiny tree model."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from evaluation import long_doc_questions as ldq
from tests.test_hub_export import _tiny

L0, WINDOW, OVERLAP = 320, 128, 64


def _session(carry: int = 0):
    import nn.concept_tree as ct

    m = _tiny("tree")
    if carry:
        ct.set_tree_carry(m, carry)
    torch.manual_seed(0)
    V = m.config.vocab_size
    ids = torch.randint(3, V, (420,)).numpy().astype(np.uint16)
    sess = ldq.Session(m, ids[:L0], 128, None, window=WINDOW, overlap=OVERLAP)
    return m, sess, torch.tensor(ids[L0:L0 + 60].astype(np.int64))


def _loss_grads(m, sess, win, ckpt: bool):
    m.gradient_checkpointing = ckpt
    m.checkpoint_in_eval = ckpt
    m.zero_grad(set_to_none=True)
    h = sess.dec.window_states(win[None], overlap=OVERLAP, grad=True)[0]
    loss = F.cross_entropy(F.linear(h, m.lm_head.weight)[:-1].float(), win[1:])
    loss.backward()
    m.gradient_checkpointing = m.checkpoint_in_eval = False
    return h.detach(), {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}


def test_window_states_equal_the_question_window_and_leave_the_row():
    m, sess, win = _session()
    ref = sess.ask(win.tolist()).detach().clone()   # feed_window from the mark (the test's path)
    dec = sess.dec
    dec.rollback(sess.mark)
    t, K = int(dec.t), {k: v.clone() for k, v in dec.K.items()}
    with torch.no_grad():
        h = dec.window_states(win[None], overlap=OVERLAP)[0]
    assert float((h - ref).abs().max()) == 0.0
    assert int(dec.t) == t and all(torch.equal(K[k], dec.K[k]) for k in K)  # the row is unchanged


@pytest.mark.parametrize("carry", [0, 4])
def test_gradient_reaches_the_reading_layer_and_checkpointing_agrees(carry):
    m, sess, win = _session(carry)
    sess.dec.rollback(sess.mark)
    with torch.no_grad():
        h0 = sess.dec.window_states(win[None], overlap=OVERLAP)[0]
    h1, g1 = _loss_grads(m, sess, win, ckpt=False)
    assert float((h1 - h0).abs().max()) == 0.0  # the gradient does not change the read
    gi = m.config.global_layer_index
    for part in ("wq", "wk", "wv", "wo", "q_norm", "k_norm"):
        names = [n for n in g1 if n.startswith(f"layers.{gi}.attn.{part}")]
        assert names and all(float(g1[n].norm()) > 0 for n in names), part
    assert any(n.startswith("layers.0.") and float(g.norm()) > 0 for n, g in g1.items())
    h2, g2 = _loss_grads(m, sess, win, ckpt=True)  # layers recomputed in the backward, the stream replayed
    assert float((h2 - h0).abs().max()) == 0.0
    assert set(g1) == set(g2)
    for n in g1:
        assert torch.allclose(g1[n], g2[n], rtol=1e-4, atol=1e-6), n


def test_train_step_sums_window_gradients_and_steps():
    """scripts/train_far_recall.py: one step over a QA window and a plain window against a kept memory."""
    import random as _r

    from nn.muon import Muon
    from scripts import train_far_recall as tfr

    m, sess, win = _session()
    for p in m.parameters():
        p.requires_grad_(True)
    m.gradient_checkpointing = m.checkpoint_in_eval = True
    V = m.config.vocab_size
    qa = win[:40].numpy().astype(np.uint16)
    mask = np.zeros(40, np.uint8)
    mask[30:34] = 1      # one answer
    mask[36:39] = 1      # a second answer
    plain = win[:24].numpy().astype(np.uint16)
    d = {"win_off": np.asarray([0, 40, 64]), "win_ids": np.concatenate([qa, plain]),
         "win_mask": np.concatenate([mask, np.r_[0, np.ones(23, np.uint8)]]), "win_kind": np.asarray([0, 2], np.int8)}
    meta = {"windows": [{"kind": "far", "q": [{"kind": "single", "near": False}, {"kind": "chain2", "near": False}]},
                        {"kind": "plain"}]}
    master = tfr.Master(m)
    before = [p.detach().clone() for p in master.params]
    st = tfr.train_step(m, sess.dec, d, meta, master, OVERLAP, 0.25, _r.Random(0))
    assert st["qa_tokens"] == 7 and st["plain_tokens"] == 23
    assert np.isfinite(st["qa_loss"]) and np.isfinite(st["plain_loss"])
    assert sum(c[1] for c in st["by_kind"].values()) == 2
    assert all(p.grad is None for p in master.params)                 # moved to the fp32 sums
    assert sum(float(a.abs().sum()) for a in master.acc) > 0
    opt = Muon(master.master, lr=1e-3, adamw_lr=1e-4)
    assert np.isfinite(master.to_master_grads())
    opt.step()
    master.push()
    assert any(not torch.equal(b, p) for b, p in zip(before, master.params))
    assert tfr.answer_runs(mask) == [(30, 34), (36, 39)]
    assert V > 0


def test_builder_document_plants_every_fact_and_keeps_the_test_words_out():
    """scripts/build_far_recall_rows.py with a byte-level stand-in tokenizer."""
    from scripts import build_far_recall_rows as fr

    def enc(s: str) -> list[int]:
        return list(s.encode())

    ends = np.zeros(256, bool)
    ends[[ord("."), ord("\n")]] = True
    text = ("The committee resumed its sitting at half past two. Members debated the bill at length. " * 4000).encode()
    L = 262144
    clean = np.frombuffer(text, np.uint8).astype(np.uint16)[:L + fr.CONT]
    d = fr.build_doc(clean, L, 11, enc, ends)
    assert len(d["row"]) == L and d["P"] < L
    row = bytes(d["row"].astype(np.uint8).tolist()).decode()
    assert fr.test_word_in(row.replace("The committee resumed its sitting at half past two. Members debated the bill "
                                       "at length.", "")) is None
    off, ids, mask, kinds = d["win_off"], d["win_ids"], d["win_mask"], d["win_kind"]
    assert len(kinds) == fr.FAR_WINDOWS + fr.NEAR_WINDOWS + 1 and kinds[-1] == 2
    for w, meta in enumerate(d["windows"][:-1]):
        a, b = off[w], off[w + 1]
        sup = [bytes(ids[a:b][r0:r1].astype(np.uint8).tolist()).decode()
               for r0, r1 in __import__("scripts.train_far_recall", fromlist=["x"]).answer_runs(mask[a:b])]
        assert sup == [q["answer"] for q in meta["q"]]          # the masks are exactly the answers, in order
        text_w = bytes(ids[a:b].astype(np.uint8).tolist()).decode()
        assert fr.test_word_in(text_w.replace("The committee resumed its sitting at half past two. Members debated "
                                              "the bill at length.", "")) is None
    for it in d["items"]:
        if it["kind"] != "missing" and it["kind"].startswith("chain"):
            assert it["answer"].strip().endswith(".")


@pytest.mark.parametrize("carry", [0, 4])
def test_padding_after_the_window_changes_nothing_before_it(carry):
    """scripts/train_far_recall.py pads each window at the end to a multiple of 512 (few row lengths, so flex
    attention keeps its compiled kernels). Nothing flows back from the pad: two pads of the same length with other
    tokens give the same states before them, exactly, with and without a gradient; against no pad only the float
    rounding of other matrix shapes differs."""
    from scripts import train_far_recall as tfr

    m, sess, win = _session(carry)
    n = len(win)
    V = m.config.vocab_size
    g = torch.Generator().manual_seed(1)
    other = win.tolist() + torch.randint(3, V, (64 - n,), generator=g).tolist()
    for grad in (False, True):
        h = sess.dec.window_states(win[None], overlap=OVERLAP, grad=grad)[0]
        hp = sess.dec.window_states(torch.tensor(tfr.padded(win.tolist(), 32))[None], overlap=OVERLAP, grad=grad)[0]
        ho = sess.dec.window_states(torch.tensor(other)[None], overlap=OVERLAP, grad=grad)[0]
        assert hp.shape[0] == 64 and ho.shape[0] == 64
        assert torch.equal(hp[:n], ho[:n]), grad
        assert torch.allclose(hp[:n], h, rtol=1e-5, atol=1e-5), grad
    assert tfr.padded([1, 2, 3], 4) == [1, 2, 3, 0] and tfr.padded([1, 2, 3, 4], 4) == [1, 2, 3, 4]
