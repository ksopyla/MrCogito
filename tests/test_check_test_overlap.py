"""scripts/check_test_overlap.py: the token-window scan finds a planted test item where it is, across chunk borders,
with the right document start, and reads final answers the way the report checks them."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("cto", Path(__file__).resolve().parents[1] / "scripts/check_test_overlap.py")
cto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cto)


def test_window_hashes_match_any_slice():
    rng = np.random.default_rng(0)
    t = rng.integers(1, 49152, 200).astype(np.uint16)
    h = cto.window_hashes(t, 13)
    assert len(h) == 188
    assert h[57] == cto.window_hashes(t[57:70], 13)[0]
    assert len(cto.window_hashes(t[:12], 13)) == 0


def test_scan_finds_planted_item_across_chunks_with_its_document():
    rng = np.random.default_rng(1)
    eot, n = 0, 13
    item = rng.integers(1, 49152, 40).astype(np.uint16)
    keys = np.unique(cto.window_hashes(item, n))
    toks = rng.integers(1, 49152, 5000).astype(np.uint16)
    toks[[0, 1000, 2990]] = eot           # three documents start here
    toks[3000:3040] = item                # the item inside the third document, across a chunk border
    h, pos, doc = cto.scan_tokens(toks, keys, n, eot, chunk=3010)
    assert sorted(set(pos.tolist())) == list(range(3000, 3028))   # every window of the item, each once
    assert set(doc.tolist()) == {2990}
    assert set(h.tolist()) <= set(keys.tolist())


def test_text_before_the_first_eot_is_document_minus_one():
    rng = np.random.default_rng(2)
    item = rng.integers(1, 49152, 20).astype(np.uint16)
    toks = np.concatenate([item, np.zeros(1, np.uint16), rng.integers(1, 49152, 50).astype(np.uint16)])
    _, pos, doc = cto.scan_tokens(toks, np.unique(cto.window_hashes(item, 13)), 13, 0)
    assert pos.min() == 0 and set(doc.tolist()) == {-1}


def test_final_answers_and_their_check():
    assert cto.final_answer("gsm8k", "She has 3 + 4 = 7.\n#### 1,200") == "1200"
    assert cto.final_answer("boxed", r"so $x = \boxed{\frac{1}{2}}$.") == r"\frac{1}{2}"
    assert cto.answer_in("1200", "the total is 1,200 dollars")
    assert cto.answer_in("18", "so she makes 18 dollars")
    assert not cto.answer_in("18", "she made 180 dollars and 2.18 more")
    assert cto.answer_in(r"\frac{1}{2}", r"hence \frac{1}{2} is the answer")
