"""Chains written step by step (evaluation/long_doc_chain_steps.py, 2026-12-30), on the CPU: the written chain uses the
planted sentences' own tokens, each model part sits where the scorer reads it, and the value part is scored exactly as
the question test scores its answer. Tiny tree model and the question test's character tokenizer."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from evaluation import long_doc_chain_steps as cs
from evaluation import long_doc_qbuild as qb
from evaluation import long_doc_questions as ldq
from tests.test_hub_export import _tiny
from tests.test_long_doc_questions import dec, ends, enc, natural


def chain_items():
    clean = natural(30000)
    items = [it for it in qb.make_items(5, 3) if it.kind in cs.CHAIN_KINDS]
    qb.plant(clean, 20000, items, enc, ends(), 512, 4)
    js = qb.as_json(items)
    for r in js:
        r["a_mask"] = [0] + [1] * (len(r["a_ids"]) - 1)
    return js


def test_the_written_chain_uses_the_planted_sentences_and_marks_each_model_part():
    for it in chain_items():
        ks, v = cs.chain_of(it)
        assert len(ks) == int(it["kind"][-1]) and v in it["answer"]
        near = list(range(3, 40))
        ids, parts, same = cs.steps_window(near, it, enc)
        assert same and ids[:len(near)] == near
        assert [p["part"] for p in parts] == [f"link{j}" for j in range(1, len(ks))] + ["value"]
        for p, want in zip(parts, [f" {k}." for k in ks[1:]] + [it["answer"]]):
            assert dec(ids[p["start"]:p["start"] + p["n"]]) == want
        assert parts[-1]["mask"] == it["a_mask"] and ids[-len(it["a_ids"]):] == it["a_ids"]
        text = dec(ids[len(near) + 1:])                      # the character decoder has no newline
        assert ids[len(near)] == enc("\n")[0] and text.startswith(f"Start at box {ks[0]} and follow the clues.")
        assert f" Box {ks[-1]} contains the number{it['answer']}" in text


@pytest.fixture(scope="module")
def tiny():
    return _tiny("tree")


def test_the_value_part_scores_like_the_question_tests_answer(tiny):
    torch.manual_seed(0)
    it = chain_items()[0]
    V = tiny.config.vocab_size
    ids, parts, _ = cs.steps_window(torch.randint(3, V, (30,)).tolist(), it, enc)
    ids = [t % V for t in ids]                                # the tiny model's vocabulary is smaller
    with torch.no_grad():
        h = ldq.fresh_states(tiny, np.asarray(ids, np.uint16), len(ids), 256, 64)
    got = cs.score_parts(tiny, h, ids, parts)
    ref = ldq.score_answer(tiny, h, ids, len(it["a_ids"]), it["a_mask"])
    assert got[-1]["right"] == ref["value_right"] and got[-1]["logp"] == pytest.approx(ref["logp"], abs=1e-3)
    lg = ldq.logits_of(tiny, h)
    for p, g in zip(parts, got):
        pred = lg[p["start"] - 1:p["start"] - 1 + p["n"]].argmax(-1).tolist()
        tgt = ids[p["start"]:p["start"] + p["n"]]
        right = [int(a == b) for a, b in zip(pred, tgt)]
        assert g["tokens_right"] == sum(r for r, k in zip(right, p["mask"]) if k)
