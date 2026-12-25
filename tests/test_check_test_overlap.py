"""scripts/check_test_overlap.py: the token-window scan finds a planted test item where it is, across chunk borders,
with the right document start, and reads final answers the way the report checks them."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("cto", Path(__file__).resolve().parents[1] / "scripts/check_test_overlap.py")
cto = importlib.util.module_from_spec(spec)
sys.modules["cto"] = cto  # the scan's worker processes find their function by module name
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


def test_scrub_with_the_builders_token_index_then_rescan_finds_nothing(tmp_path, monkeypatch):
    """E42a main stage (m21mix_v8): a reused source (built without a test filter) is scanned against the builder's
    token index; --scrub_to writes it without the documents holding half of a test text's windows, with its held-out
    shard and a done.json whose counts match the new shards; a rescan of the result finds no item."""
    import json
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_build_m21_mix import FakeTok, build, write_parquet, text_of, done_of, split_texts
    import scripts.build_m21_mix as m21

    item = "Natalia sold clips to forty eight of her friends in April and then she sold half as many clips in May."
    write_parquet(tmp_path / "tests" / "g" / "test-0.parquet", [{"question": item, "answer": "72"}])
    rows = [{"id": f"d{i}", "text": text_of(i, 120)} for i in range(60)]
    rows[5]["text"] = "Quiz! " + item + " How many altogether?"
    rows[33]["text"] = "Also: " + item
    write_parquet(tmp_path / "raw" / "web" / "a.parquet", rows)
    dec = {"ngram": 13, "token_ngram": 13, "token_frac": 0.5,
           "tests": [{"name": "gsm8k", "local": str(tmp_path / "tests" / "g"), "files": "test-*.parquet",
                      "fields": ["question"]}]}
    src = [{"name": "web", "kind": "docs", "local": str(tmp_path / "raw" / "web"), "files": "*.parquet",
            "id_column": "id", "target_tokens": 10 ** 9, "val_fraction": 0.05}]
    phases = {"main": {"seq_len": 16, "tokens": 2000, "train": [{"name": "web", "weight": 1.0}]}}
    rc, out, _ = build(tmp_path, src, phases=phases, decontamination=dec, shard_tokens=2500)
    assert rc == 0
    recipe = json.loads((tmp_path / "out_recipe.json").read_text())
    rp = tmp_path / "recipe.json"
    rp.write_text(json.dumps(recipe))
    m21.load_token_decontam(dec, out, m21.Raw(out / "_raw"), FakeTok())   # the index, as --decontam-only writes it
    before = done_of(out, "web")
    texts_before = split_texts(out, "web", "train")
    assert sum(item in t for t in texts_before) >= 1
    scrubbed = tmp_path / "v8"
    argv = ["x", "--recipe", str(rp), "--phase", "main", "--shards", str(out), "--index", str(out),
            "--scrub_to", str(scrubbed), "--tmp", str(tmp_path), "--workers", "2", "--out", str(tmp_path / "r1.json")]
    monkeypatch.setattr(sys, "argv", argv)
    assert cto.main() == 0
    r1 = json.loads((tmp_path / "r1.json").read_text())
    after = json.loads((scrubbed / "web.done.json").read_text())
    texts_after = split_texts(scrubbed, "web", "train")
    assert not any(item in t for t in texts_after)
    assert len(texts_after) == len(texts_before) - sum(item in t for t in texts_before)
    assert after["scrub"]["dropped_documents"] == before["documents"] - after["documents"]
    assert after["scrub"]["dropped_per_test"] == {"gsm8k": after["scrub"]["dropped_documents"]}
    assert after["tokens"] == sum(s["tokens"] for s in after["train"]["shards"])
    toks = sum(len(np.asarray(cto.open_shard(str(p)))) for p in sorted(scrubbed.glob("web_train_*.bin")))
    assert after["tokens"] == toks and after["train"]["rows"]["stream"]["16"] == sum(
        len(np.asarray(cto.open_shard(str(p)))) // 16 for p in sorted(scrubbed.glob("web_train_*.bin")))
    assert sorted(p.name for p in scrubbed.glob("web_val_*.bin")) == sorted(p.name for p in out.glob("web_val_*.bin"))
    assert r1["totals"]["gsm8k"]["items_flagged"] == 1
    # the rescan of the scrubbed folder: nothing
    argv2 = ["x", "--recipe", str(rp), "--phase", "main", "--shards", str(scrubbed), "--index", str(out),
             "--tmp", str(tmp_path), "--workers", "2", "--out", str(tmp_path / "r2.json")]
    monkeypatch.setattr(sys, "argv", argv2)
    assert cto.main() == 0
    r2 = json.loads((tmp_path / "r2.json").read_text())
    assert r2["totals"]["gsm8k"]["texts_flagged"] == 0 and r2["scanned"]["tokens"] == toks
