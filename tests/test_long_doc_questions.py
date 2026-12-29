"""The long-document question test (evaluation/long_doc_questions.py, 2026-12-28), on the CPU:

  * the builder: seeded, unique keys, the paraphrase kind shares no content word with its fact, the planted row is
    exactly L tokens with every sentence where it says, the near window carries the evidence in order;
  * the runner's shortcut: a question asked from the kept state of a read (`Session.ask`: a mark, then one window)
    gives the states a fresh streamed read of the whole row with the question at its end gives, in fp32, when the
    text's length is a window start of the read; the same after other questions and after the session is saved and
    loaded; the answer scorer reads the right positions;
  * the 10M design's row (every question and answer after the text) points at each answer;
  * BM25 finds the passage with the question's key.
Tiny tree model (tests/test_hub_export.py) and a character tokenizer."""
from __future__ import annotations

import re

import numpy as np
import pytest
import torch

from evaluation import long_doc_qbuild as qb
from evaluation import long_doc_questions as ldq
from evaluation.long_doc_opponents import BM25, words
from tests.test_hub_export import _tiny
from tests.test_streamed_prefill import OV, W

VOCAB = 300


def enc(s: str) -> list[int]:
    return [3 + (ord(c) % (VOCAB - 3)) for c in s]


def dec(ids) -> str:
    return "".join(chr(int(t) - 3) if 35 <= t < 158 else "?" for t in ids)


def natural(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sent = enc(" Some words of the text go on here.")
    reps = n // len(sent) + 2
    out = np.concatenate([np.asarray(sent) for _ in range(reps)])[:n].copy()
    out[rng.random(n) < 0.05] = 3 + ord("x")
    out[0] = 0                                               # <|endoftext|> first
    return out.astype(np.uint16)


def ends() -> np.ndarray:
    e = np.zeros(VOCAB, dtype=bool)
    e[enc(".")[0]] = True
    return e


def test_items_are_seeded_unique_and_paraphrases_share_no_content_word():
    a, b = qb.make_items(7, 6), qb.make_items(7, 6)
    assert [x.question for x in a] == [x.question for x in b]
    assert [x.question for x in qb.make_items(8, 6)] != [x.question for x in a]
    assert {x.kind for x in a} == set(qb.KINDS) and len(a) == 6 * len(qb.KINDS)
    keys = [x.key for x in a if x.kind not in ("b_paraphrase",)]
    assert len(keys) == len(set(keys))
    stop = {"the", "a", "of", "is", "was", "to", "which"}
    for x in a:
        assert x.answer.startswith(" ") and x.question.rstrip().endswith(("is", "are"))
        assert sorted(x.where) == x.where or x.kind.startswith("e_")
        assert all(abs(w - x.depth) <= qb.HALF_WIDTH + 1e-9 for w in x.where)
        if x.kind == "b_paraphrase":
            fact = set(re.findall(r"[a-z]+", x.evidence[0].lower())) - stop
            ask = set(re.findall(r"[a-z]+", x.question.lower())) - stop
            assert not fact & ask, (fact & ask)
        if x.kind == "d_latest":
            assert x.answer == " " + x.values[-1] and len(x.values) == 4
        if x.kind == "f_count":
            assert len(x.evidence) == int(x.answer)
        if x.kind.startswith("e_chain"):
            hops = int(x.kind[-1])
            assert len(x.evidence) == hops and x.key in x.question and x.values[0] in "".join(x.evidence)


def test_planting_makes_a_row_of_exactly_L_with_every_sentence_in_place():
    items = qb.make_items(3, 3)
    clean = natural(30000)
    L = 20000
    row, P = qb.plant(clean, L, items, enc, ends(), 1536, 3)
    assert len(row) == L and P == L - sum(len(e) for it in items for e in it.ev_ids)
    for it in items:
        for at, ids in zip(it.ev_at, it.ev_ids):
            assert row[at:at + len(ids)].tolist() == ids
        assert it.ev_at == sorted(it.ev_at)                    # text order (a value's changes, a list's order)
    # the clean text survives between the sentences
    mask = np.ones(L, dtype=bool)
    for it in items:
        for at, ids in zip(it.ev_at, it.ev_ids):
            mask[at:at + len(ids)] = False
    assert np.array_equal(row[mask], clean[:P])
    it = next(x for x in items if x.kind == "d_latest")
    w, n = qb.near_window(clean, P, 1536, it, evidence=True)
    flat = " ".join(map(str, w))
    assert all(" ".join(map(str, e)) in flat for e in it.ev_ids)
    w0, n0 = qb.near_window(clean, P, 1536, it, evidence=False)
    assert n == n0 == len(it.a_ids) and w0 == clean[P:P + 1536].tolist() + it.q_ids + it.a_ids


def test_next_passage_cuts():
    clean = natural(60000)
    cuts = qb.gist_cuts(clean, 1000, 10, 256, 32, 1)
    for c in cuts:
        assert c["cands"][c["right"]] == c["cut"] and c["cut"] - c["ctx_from"] == 256
        assert c["ctx_from"] >= 1000 + 8192 and len(set(c["cands"])) == 4
        assert all(abs(x - c["cut"]) >= 32 for x in c["cands"] if x != c["cut"])


@pytest.fixture(scope="module")
def tiny():
    return _tiny("tree")


def test_a_question_from_the_kept_state_is_a_fresh_read_with_the_question_at_its_end(tiny, tmp_path):
    torch.manual_seed(0)
    V = tiny.config.vocab_size
    ids = torch.randint(3, V, (420,)).numpy().astype(np.uint16)
    L0 = 320                                                  # a window start of the (W, OV) streamed read
    assert L0 in {ldq.grid_start(k, W, OV) for k in range(8)}
    sess = ldq.Session(tiny, ids[:L0], 128, tmp_path / "s.pt", window=W, overlap=OV)
    q1, q2 = ids[L0:L0 + 45].tolist(), ids[L0 + 50:L0 + 90].tolist()
    for q in (q1, q2, q1):                                   # other questions in between leave no trace
        hk = sess.ask(q)
        hf = ldq.fresh_states(tiny, np.concatenate([ids[:L0], np.asarray(q, np.uint16)]), len(q), W, OV)
        torch.testing.assert_close(hk, hf, atol=1e-5, rtol=1e-5)
    again = ldq.Session(tiny, ids[:L0], 128, tmp_path / "s.pt", window=W, overlap=OV)
    assert again.loaded and not sess.loaded
    torch.testing.assert_close(again.ask(q2), sess.ask(q2), atol=1e-6, rtol=1e-6)
    # the scorer: the state before each answer token predicts it (a forward of the same window, read directly)
    sc = ldq.score_answer(tiny, hk, q1, 5)
    lg = ldq.logits_of(tiny, hk)
    assert sc["pred"] == lg[len(q1) - 6:len(q1) - 1].argmax(-1).tolist()
    assert sc["right"] == [int(p == t) for p, t in zip(sc["pred"], q1[-5:])]


def test_every_question_in_one_row_points_at_its_answers():
    clean = natural(30000)
    items = qb.make_items(4, 2)
    row, P = qb.plant(clean, 20000, items, enc, ends(), 512, 4)
    js = qb.as_json(items)
    for r in js:
        r["a_mask"] = [1] * len(r["a_ids"])
    s = {"meta": {"P": P, "near": 512}, "clean": clean, "items": js}
    for ref in ("score", "ceiling"):
        tail, spans = ldq.multirow_layout(s, ref, js, 1)
        by = {r["qid"]: r for r in js}
        assert len(spans) == len(js)
        for qid, st, n, _ in spans:
            assert tail[st:st + n] == by[qid]["a_ids"] and tail[st - len(by[qid]["q_ids"]):st] == by[qid]["q_ids"]
            if ref == "ceiling":
                k = st - len(by[qid]["q_ids"])
                ev = [t for e in by[qid]["ev_ids"] for t in e]
                assert tail[k - len(ev):k] == ev


def test_bm25_finds_the_key():
    passages = ["the house met at noon and debated the budget", "Locker Varnok holds parcel number 1234567.",
                "the access code for vault Telumi was changed", "prayers were said"] * 3
    passages[5] = "nothing to see"
    bm = BM25(passages)
    top = bm.top("List every parcel number held in locker Varnok.", 2)
    assert passages[top[0]].startswith("Locker Varnok")
    assert "the" not in words("The house")


def test_a_rerun_finds_the_gist_rows_it_already_wrote():
    s = {"meta": {"text": "a", "length": 8}, "gist": {"next": [{}, {}]}}
    ps = {"meta": {"text": "b", "length": 8}, "gist": {"next": [{}]}}
    own, swapped = ("a", 8, "g_loss", "own", "a"), ("b", 8, "g_loss", "swapped", "a")
    kinds = {"g_next", "g_loss"}
    assert not ldq.gist_done(set(), s, ps, kinds)
    assert not ldq.gist_done({own}, s, ps, kinds)
    assert ldq.gist_done({own, swapped}, s, ps, kinds)
    assert ldq.gist_done({own}, s, None, kinds)
    assert ldq.gist_done({("a", 8, "g_next-001", "own", "a")}, s, None, {"g_next"})
