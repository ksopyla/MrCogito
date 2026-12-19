"""32-bit token shards (E43, 2026-12-19: Olmicro's dolma2 vocabulary has 100,278 ids) and scripts/retokenize_mix.py.

Header slot 3 holds the bytes per id (0 = every older shard, uint16; 4 = uint32). Old uint16 shards must read exactly
as before; uint32 shards must carry ids above 65,535 through data.bin_token_dataset (the trainer's reader) and the
shared causal-LM collator. The retokenize test builds a tiny mix with the builder's own code and the SmolLM2 tokenizer
and converts it to Olmicro's tokenizer (both from the Hub, anonymously): skipped when the Hub cannot be reached."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

import scripts.build_m21_mix as m21
from data.bin_token_dataset import (HEADER_INTS, MAGIC, TOKEN_BYTES_SLOT, BinRowDataset, load_bin_manifest,
                                    open_shard, read_header, token_dtype, write_shard)
from data.data_collators import DataCollatorForCausalLM

EOT32 = 100257  # dolma2 <|endoftext|>
V32 = 100352    # Olmicro's embedding rows


def _docs(lengths, eot, hi, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for n in lengths:
        body = rng.integers(0, hi, n - 1)
        body[body == eot] = eot - 1
        out += [eot] + body.tolist()
    return out


def _legacy_shard(path, toks):
    """A shard exactly as every writer wrote it before 2026-12-19 (slot 3 zero, uint16 ids)."""
    header = np.zeros(HEADER_INTS, dtype=np.int32)
    header[0], header[1], header[2] = MAGIC, 1, len(toks)
    Path(path).write_bytes(header.tobytes() + np.asarray(toks, dtype=np.uint16).tobytes())


# ------------------------------------------------------------------------------------------------------------
# reader / writer
# ------------------------------------------------------------------------------------------------------------
def test_uint32_shard_round_trip_keeps_ids_above_65535(tmp_path):
    toks = _docs([7, 300, 5], EOT32, V32)
    toks[3], toks[4] = 65536, V32 - 1  # ids that would wrap in uint16
    write_shard(tmp_path / "a.bin", toks)
    header = np.fromfile(tmp_path / "a.bin", dtype=np.int32, count=HEADER_INTS)
    assert header[:4].tolist() == [MAGIC, 1, len(toks), 4]
    assert (tmp_path / "a.bin").stat().st_size == HEADER_INTS * 4 + 4 * len(toks)
    sh = open_shard(str(tmp_path / "a.bin"))
    assert sh.dtype == np.uint32 and sh.tolist() == toks
    assert read_header(tmp_path / "a.bin") == (len(toks), np.dtype(np.uint32))


def test_explicit_uint32_even_when_ids_are_small(tmp_path):
    write_shard(tmp_path / "a.bin", [5, 1, 2], dtype=np.uint32)
    assert open_shard(str(tmp_path / "a.bin")).dtype == np.uint32
    with pytest.raises(ValueError):
        write_shard(tmp_path / "b.bin", [70000], dtype=np.uint16)
    assert token_dtype(49152) == np.uint16 and token_dtype(65536) == np.uint16 and token_dtype(65537) == np.uint32


def test_old_uint16_shards_unchanged(tmp_path):
    toks = _docs([5, 9, 3], 50256, 50257)
    _legacy_shard(tmp_path / "old.bin", toks)
    sh = open_shard(str(tmp_path / "old.bin"))
    assert sh.dtype == np.uint16 and sh.tolist() == toks
    # write_shard of uint16-sized ids is byte-identical to the old layout (slot 3 stays 0)
    write_shard(tmp_path / "new.bin", toks)
    assert (tmp_path / "new.bin").read_bytes() == (tmp_path / "old.bin").read_bytes()
    write_shard(tmp_path / "u16.bin", np.asarray(toks, dtype=np.uint16))
    assert (tmp_path / "u16.bin").read_bytes() == (tmp_path / "old.bin").read_bytes()


def test_32bit_payload_without_the_slot_is_refused(tmp_path):
    header = np.zeros(HEADER_INTS, dtype=np.int32)
    header[0], header[1], header[2] = MAGIC, 1, 6
    (tmp_path / "bad.bin").write_bytes(header.tobytes() + np.arange(6, dtype=np.uint32).tobytes())
    with pytest.raises(ValueError, match="slot 3"):
        open_shard(str(tmp_path / "bad.bin"))
    header[TOKEN_BYTES_SLOT] = 3
    (tmp_path / "odd.bin").write_bytes(header.tobytes() + np.arange(6, dtype=np.uint32).tobytes())
    with pytest.raises(ValueError, match="unknown token width"):
        open_shard(str(tmp_path / "odd.bin"))


@pytest.mark.parametrize("rule", ["stream", "doc"])
def test_rows_and_doc_ids_over_uint32_and_uint16_shards(tmp_path, rule):
    big = _docs([40, 30, 50], EOT32, V32, seed=1)
    write_shard(tmp_path / "big.bin", big)
    S = 16
    ds = BinRowDataset([{"name": "b", "files": [str(tmp_path / "big.bin")]}], seq_len=S, rule=rule, eot=EOT32, seed=0)
    assert len(ds) == (len(big) // S if rule == "stream" else sum(n // S for n in (40, 30, 50)))
    seen = set()
    for i in range(len(ds)):
        it = ds[i]
        ids, doc = it["input_ids"], it["doc_ids"]
        assert ids.dtype == torch.int64 and len(ids) == S
        ref = torch.cumsum((ids == EOT32).long(), 0)
        assert torch.equal(doc, ref - ref[0])
        seen.add(tuple(ids.tolist()))
    assert max(max(r) for r in seen) > 65535
    # a manifest mixing an old uint16 source and a uint32 one reads both (ids as they are)
    _legacy_shard(tmp_path / "old.bin", _docs([64], 7, 1000, seed=2))
    man = {"seq_len": S, "rule": rule, "eot": EOT32, "seed": 3,
           "train": [{"name": "b", "files": [str(tmp_path / "big.bin")]},
                     {"name": "o", "files": [str(tmp_path / "old.bin")], "rule": "stream"}]}
    (tmp_path / "m.json").write_text(json.dumps(man))
    tr, _, _ = load_bin_manifest(str(tmp_path / "m.json"))
    assert set(tr.rows_per_source) == {"b", "o"} and all(n > 0 for n in tr.rows_per_source.values())


def test_collator_keeps_100k_ids(tmp_path):
    toks = _docs([6, 10], EOT32, V32, seed=4)
    toks[2] = V32 - 1
    write_shard(tmp_path / "a.bin", toks)
    ds = BinRowDataset([{"name": "a", "files": [str(tmp_path / "a.bin")]}], seq_len=16, rule="stream", eot=EOT32)
    tok = type("T", (), {"pad_token_id": 100277, "unk_token_id": EOT32, "__len__": lambda self: 100278})()
    batch = DataCollatorForCausalLM(tok, max_length=16, model_vocab_size=V32)([ds[0]])
    assert torch.equal(batch["input_ids"][0], torch.tensor(toks))  # nothing clamped
    assert batch["doc_ids"][0].tolist() == [0] * 6 + [1] * 10
    assert batch["labels"][0, 6].item() == -100 and batch["labels"][0, 2].item() == V32 - 1


def test_builder_writes_uint32_for_wide_ids(tmp_path):
    assert m21.TOKEN_BYTES_SLOT == TOKEN_BYTES_SLOT and m21.MAGIC == MAGIC
    doc = m21.make_doc(np.asarray([70000, 5, 100000], dtype=np.uint32), EOT32)
    assert doc.dtype == np.uint32 and doc.tolist() == [EOT32, 70000, 5, 100000]
    m21.write_shard(tmp_path / "w.bin", np.concatenate([doc, doc]))
    assert open_shard(str(tmp_path / "w.bin")).tolist() == doc.tolist() * 2
    assert m21.shard_tokens(tmp_path / "w.bin").dtype == np.uint32
    assert m21.count_rows([tmp_path / "w.bin"], "doc", 4, EOT32) == 2
    # the builder's uint16 path is unchanged, byte for byte
    small = m21.make_doc(np.asarray([3, 4], dtype=np.uint16), 0)
    assert small.dtype == np.uint16
    m21.write_shard(tmp_path / "s.bin", small)
    _legacy_shard(tmp_path / "s_old.bin", small)
    assert (tmp_path / "s.bin").read_bytes() == (tmp_path / "s_old.bin").read_bytes()


# ------------------------------------------------------------------------------------------------------------
# scripts/retokenize_mix.py
# ------------------------------------------------------------------------------------------------------------
SRC_TOK, TGT_TOK = "HuggingFaceTB/SmolLM2-135M", "allenai/olmicro-810m-base"
TEXTS = {
    "train": [
        "The quick brown fox jumps over the lazy dog. " * 40,
        "Zażółć gęślą jaźń — naïve café, 東京, emoji 🙂 and math ∑ x² ≤ ∞.\n\n  indented line\ttab",
        "A web page that writes <|endoftext|> literally, twice: <|endoftext|>. It is text, not a document start.",
        "def f(x):\n    return x * 2  # code\n\nclass A:\n    pass\n" * 30,
    ],
    "val": ["Held-out document number one. " * 25, "Short."],
}


@pytest.fixture(scope="module")
def tiny_mix(tmp_path_factory):
    """A two-shard source (train) + a val shard, built with build_m21_mix's Tok / make_doc / write_shard."""
    try:
        tok = m21.Tok(SRC_TOK)
        from scripts.retokenize_mix import load_hf_tokenizer
        load_hf_tokenizer(TGT_TOK)
    except Exception as e:  # no network / Hub down
        pytest.skip(f"Hugging Face Hub unreachable for {SRC_TOK} / {TGT_TOK}: {type(e).__name__}: {e}")
    d = tmp_path_factory.mktemp("mix")
    tok.save(d / "tokenizer")
    docs = {s: [m21.make_doc(ids, tok.eot) for ids in tok.encode_batch(t)] for s, t in TEXTS.items()}
    # a chat document: <|im_start|> / <|im_end|> as single special ids (decoded as their text)
    chat = tok.encode_batch([tok.render_chat([{"role": "user", "content": "hi"}])], special=True)[0]
    docs["train"].append(m21.make_doc(chat, tok.eot))
    shards = {"web_train_000000.bin": docs["train"][:2], "web_train_000001.bin": docs["train"][2:],
              "web_val_000000.bin": docs["val"]}
    rep = {}
    for f, ds in shards.items():
        m21.write_shard(d / f, np.concatenate(ds))
        rep[f] = {"file": f, "tokens": int(sum(len(x) for x in ds)), "documents": len(ds)}
    src = {"name": "web", "kind": "docs", "tokens": rep["web_train_000000.bin"]["tokens"] + rep["web_train_000001.bin"]
           ["tokens"], "documents": 5, "shards": ["web_train_000000.bin", "web_train_000001.bin"],
           "val_shards": ["web_val_000000.bin"], "target_tokens": 900, "tokenizer": SRC_TOK, "eot": 0,
           "train": {"tokens": 0, "documents": 5, "text_bytes": 1,
                     "shards": [rep["web_train_000000.bin"], rep["web_train_000001.bin"]]},
           "val": {"tokens": rep["web_val_000000.bin"]["tokens"], "documents": 2, "text_bytes": 1,
                   "shards": [rep["web_val_000000.bin"]]}}
    src["train"]["tokens"] = src["tokens"]
    rows = {"name": "rowset", "kind": "lookup", "seq_len": 64, "tokens": 64, "shards": ["rowset_train_000000.bin"],
            "val_shards": [], "train": {"tokens": 64, "shards": [{"file": "rowset_train_000000.bin", "tokens": 64}]}}
    m21.write_shard(d / "rowset_train_000000.bin", np.zeros(64, dtype=np.uint16))
    mix = {"name": "tiny", "tokenizer": "tokenizer", "tokenizer_source": SRC_TOK, "vocab_size": 49152, "eot": 0,
           "scale": 1.0, "description": "a tiny test mix", "sources": {"web": src, "rowset": rows},
           "phases": {"long": {"seq_len": 32, "rule": "stream", "seed": 1, "tokens": 1000.0,
                               "train": [{"name": "web", "weight": 1.0, "rule": "stream"}],
                               "eval": [{"name": "web", "rows": 2}]}}}
    (d / "mix.json").write_text(json.dumps(mix))
    return d, tok


def _src_texts(path, tok):
    ids = np.asarray(open_shard(str(path)))
    st = np.flatnonzero(ids == tok.eot).tolist() + [len(ids)]
    return [tok.decode(ids[a + 1: b]) for a, b in zip(st[:-1], st[1:])]


def _run(argv):
    from scripts.retokenize_mix import main
    return main(argv)


def test_retokenize_tiny_mix(tiny_mix, tmp_path):
    from transformers import AutoTokenizer

    d, tok = tiny_mix
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="whole-row"):  # the row source is present: refused
        _run(["--mix", str(d), "--target", TGT_TOK, "--out", str(out), "--procs", "1"])
    assert _run(["--mix", str(d), "--target", TGT_TOK, "--out", str(out), "--procs", "1", "--shards", "web_*",
                 "--check_docs", "100", "--batch_tokens", "50", "--name", "tiny_dolma2"]) == 0
    tgt = AutoTokenizer.from_pretrained(str(out / "tokenizer"))
    assert len(tgt) == 100278 and tgt.eos_token_id == EOT32 == tgt.convert_tokens_to_ids("<|endoftext|>")
    total_src = total_tgt = 0
    for f in ("web_train_000000.bin", "web_train_000001.bin", "web_val_000000.bin"):
        sh = open_shard(str(out / f))
        assert sh.dtype == np.uint32 and sh[0] == EOT32
        st = np.flatnonzero(np.asarray(sh) == EOT32).tolist() + [len(sh)]
        got = [tgt.decode(sh[a + 1: b].tolist(), clean_up_tokenization_spaces=False) for a, b in zip(st[:-1], st[1:])]
        assert got == _src_texts(d / f, tok)  # same documents, same order, same text
        total_src += len(open_shard(str(d / f)))
        total_tgt += len(sh)
    assert any("<|endoftext|>" in t for t in _src_texts(d / "web_train_000001.bin", tok))  # stayed text
    mix = json.loads((out / "mix.json").read_text())
    assert (mix["name"], mix["tokenizer_source"], mix["vocab_size"], mix["eot"], mix["token_dtype"]) == \
        ("tiny_dolma2", TGT_TOK, 100278, EOT32, "uint32")
    r = mix["token_ratio"]["web"]
    assert r == pytest.approx(total_tgt / total_src, rel=1e-5)
    ph = mix["phases"]["long"]
    assert ph["tokens_before_retokenize"] == 1000.0 and ph["tokens"] == pytest.approx(1000.0 * r, abs=1)
    web = mix["sources"]["web"]
    assert web["retokenized"]["exact"] and web["tokenizer"] == TGT_TOK and web["eot"] == EOT32
    assert web["train"]["tokens"] == sum(len(open_shard(str(out / f))) for f in web["shards"])
    assert web["val"]["rows"]["stream"]["32"] == len(open_shard(str(out / "web_val_000000.bin"))) // 32
    rt = mix["retokenize"]
    assert rt["round_trip"]["documents"] == 7 and rt["round_trip"]["target_round_trip_exact"] == 7
    assert rt["round_trip"]["source_round_trip_exact"] == 6  # the chat document's special ids come back as text
    assert web["retokenized"]["source_special_tokens"] > 0 and rt["not_converted"] == {"rowset": "not converted yet"}
    assert not rt["complete"] and "rowset" in mix["missing"] and mix["description"] == "a tiny test mix"
    # the trainer's reader takes the new mix
    ds = BinRowDataset([{"name": "web", "files": [str(out / "web_train_*.bin")]}], seq_len=32, rule="stream",
                       eot=EOT32, seed=0)
    assert len(ds) == web["train"]["rows"]["stream"]["32"]
    # resume: nothing converted again
    before = {f: os.path.getmtime(out / f) for f in web["shards"]}
    assert _run(["--mix", str(d), "--target", TGT_TOK, "--out", str(out), "--procs", "1", "--shards", "web_*"]) == 0
    assert before == {f: os.path.getmtime(out / f) for f in web["shards"]}


def test_retokenize_subset_and_processes(tiny_mix, tmp_path):
    d, tok = tiny_mix
    out = tmp_path / "out"
    assert _run(["--mix", str(d), "--target", TGT_TOK, "--out", str(out), "--procs", "1", "--shards", "web_*",
                 "--max_shards", "1"]) == 0
    assert sorted(p.name for p in out.glob("*.bin")) == ["web_train_000000.bin"]
    web = json.loads((out / "web.done.json").read_text())
    assert not web["retokenized"]["exact"] and web["train"]["estimated"]
    assert [s.get("estimated", False) for s in web["train"]["shards"]] == [False, True]
    # the rest in two processes (spawned workers), the row source converted on request
    assert _run(["--mix", str(d), "--target", TGT_TOK, "--out", str(out), "--procs", "2",
                 "--allow_row_sources"]) == 0
    mix = json.loads((out / "mix.json").read_text())
    assert mix["retokenize"]["complete"] and mix["retokenize"]["shards_converted"] == 4
    assert mix["sources"]["web"]["retokenized"]["exact"] and mix["sources"]["rowset"]["retokenized"]["row_alignment_lost"]
    one = tmp_path / "one"
    _run(["--mix", str(d), "--target", TGT_TOK, "--out", str(one), "--procs", "1", "--shards", "web_*"])
    for f in ("web_train_000000.bin", "web_train_000001.bin", "web_val_000000.bin"):  # same bytes either way
        assert (out / f).read_bytes() == (one / f).read_bytes()
