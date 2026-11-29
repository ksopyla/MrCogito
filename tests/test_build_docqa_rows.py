"""scripts/build_docqa_rows.py: document-QA rows (questions about a long document's own content, asked after it).

No model and no network: a word-level stand-in tokenizer, generated books and a stand-in generator that answers
with a word of the passage it is shown.
"""
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_docqa_rows as dq  # noqa: E402
import build_reasoning_rows as rr  # noqa: E402

WORDS = ("river stone garden window market harbour candle winter morning letter captain village meadow bridge "
         "silver quiet journey kitchen ladder orchard shadow thunder velvet whisper yellow anchor basket copper "
         "donkey engine feather goblin hammer island jacket kettle lemon mirror needle orange pebble quarrel ribbon "
         "saddle timber umbrella valley wagon").split()


class FakeTok:
    """Word-level: where a non-space character is followed by white space there is always a token boundary."""

    _RE = re.compile(re.escape(rr.EOT_TOKEN) + r"| ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]|\s")
    words, index = [rr.EOT_TOKEN], {rr.EOT_TOKEN: 0}

    def __init__(self):
        self.eot, self.name, self.vocab = 0, "fake", 65536

    def _id(self, w):
        if w not in self.index:
            self.index[w] = len(self.words)
            self.words.append(w)
        return self.index[w]

    def encode(self, text):
        return [self._id(m.group()) for m in self._RE.finditer(text)]

    def encode_batch(self, texts):
        return [self.encode(t) for t in texts]

    def encode_offsets(self, texts):
        return [([self._id(m.group()) for m in self._RE.finditer(t)], [m.span() for m in self._RE.finditer(t)])
                for t in texts]

    def decode(self, ids):
        return "".join(self.words[int(i)] for i in ids)


def book_text(seed, words=3000):
    rng, paras, n = random.Random(seed), [], 0
    while n < words:
        sents = []
        for _ in range(rng.randint(2, 6)):
            k = rng.randint(6, 14)
            sents.append(" ".join(rng.choice(WORDS) for _ in range(k)).capitalize() + ".")
            n += k
        paras.append(" ".join(sents))
    return "\n\n".join(paras) + "\n"


def ids_in(bucket_range, n, start=0, held_out=False):
    """n document ids whose bucket is in [lo, hi) (and, with held_out, that the mix's hash rule holds out)."""
    out, i = [], start
    while len(out) < n:
        d = f"d{i}"
        if bucket_range[0] <= rr.book_bucket(d) < bucket_range[1] and rr.book_held_out(d, "") == held_out:
            out.append(d)
        i += 1
    return out


class FakeSource:
    source, allowed = "fake", ("public domain",)

    def __init__(self, books, mix_val=()):
        self.items, self.mix_val, self.cleaned = books, set(mix_val), False

    def books(self):
        for doc_id, title, lic, text in self.items:
            yield doc_id, title, lic, text, doc_id in self.mix_val

    def describe(self):
        return {"source": "fake"}

    def cleanup(self):
        self.cleaned = True


class FakeGen:
    """Answers a question request with a word of its passage (the 3rd word of five letters or more); a summary
    request with a fixed sentence. Every `bad`-th question request gets a reply that is not JSON."""

    def __init__(self, bad=0):
        self.bad, self.calls, self.n = bad, 0, 0

    def generate(self, reqs):
        self.calls += 1
        out = []
        for r in reqs:
            user = r.messages[-1]["content"]
            if r.kind == "qa":
                self.n += 1
                passage = user.split("<passage>\n", 1)[1].split("\n</passage>", 1)[0]
                w = [x for x in re.findall(r"[a-z]+", passage.lower()) if len(x) >= 5][2]
                text = "sorry" if self.bad and self.n % self.bad == 0 else \
                    json.dumps({"question": "Which word did the stand-in generator choose here?", "answer": w})
            else:
                part = re.search(r"part (\d+) of", user).group(1)
                text = json.dumps({"summary": f"Part {part} tells of rivers, stones and gardens near the old "
                                              f"market, and of a captain who keeps a ledger."})
            out.append((text, len(user.split()), len(text.split())))
        return out


class NoGen:
    def generate(self, reqs):
        raise AssertionError("a request that should have come from the cache")


TINY = {"docqa_2k": {"seq_len": 2048, "tokens": 2048 * 6, "val_rows": 2, "spans_per_book": 1}}


def args_for(out, *extra):
    return dq.parse_args(["--out", str(out), "--only", "docqa_2k", "--chunk_tokens", "128", "--section_tokens", "512",
                          "--qa_share", "0.25", "--summary_only_share", "0", "--model", "fake/model",
                          "--batch_requests", "40", *extra])


def books_for(n_val=4, n_train=14):
    ids = ids_in((0, 4), n_val) + ids_in((4, 100), n_train)
    random.Random(1).shuffle(ids)
    return [(d, f"Book {d}", "Public Domain", book_text(i)) for i, d in enumerate(ids)]


# ----------------------------------------------------------------------------------------------------------------
# Chunks, sections, order
# ----------------------------------------------------------------------------------------------------------------
def test_pick_chunks_is_a_deterministic_tenth():
    a = dq.pick_chunks(63, 0.10, "0|doc7|0")
    assert a == dq.pick_chunks(63, 0.10, "0|doc7|0") and a == sorted(set(a)) and len(a) == 6
    assert all(0 <= c < 63 for c in a)
    assert a != dq.pick_chunks(63, 0.10, "0|doc8|0")
    assert len(dq.pick_chunks(252, 0.10, "k")) == 25 and len(dq.pick_chunks(3, 0.10, "k")) == 1
    assert dq.pick_chunks(0, 0.10, "k") == [] and dq.pick_chunks(10, 0.0, "k") == []


def test_section_bounds_cover_the_span_in_equal_parts():
    for n, sec in [(64445, 8192), (257841, 8192), (7597, 2048), (100, 8192)]:
        b = dq.section_bounds(n, sec)
        assert b[0][0] == 0 and b[-1][1] == n and all(x[1] == y[0] for x, y in zip(b, b[1:]))
        assert len(b) == max(1, round(n / sec)) and max(y - x for x, y in b) - min(y - x for x, y in b) <= 1


def test_questions_are_ordered_top_down_within_halves():
    qas = [(c, f"q{c}", f"a{c}") for c in (40, 3, 17, 9, 25, 31, 1)]
    out = dq.order_questions(qas, "k")
    assert sorted(out) == sorted(qas) and out == dq.order_questions(list(reversed(qas)), "k")
    first, second = out[:4], out[4:]
    assert max(c for c, _, _ in first) < min(c for c, _, _ in second)


# ----------------------------------------------------------------------------------------------------------------
# Validation of the replies
# ----------------------------------------------------------------------------------------------------------------
CHUNK = ("In the spring of 1847 Captain Elias Thorne sailed the brig Marigold from Bristol to Lisbon with a cargo of "
         "twelve barrels of salted cod, and his first mate, Joseph Lane, kept the ship's ledgers in a green tin box.")


def qa(q, a):
    return json.dumps({"question": q, "answer": a})


@pytest.mark.parametrize("reply,why", [
    (qa("Which ship did Captain Elias Thorne sail from Bristol?", "the brig Marigold"), ""),
    (qa("Where did Joseph Lane keep the records of the Marigold?", "in a green tin box"), ""),
    (qa("Where was the record of the Marigold kept?", "in a green tin box"), "banned"),  # a bAbI question form
    (qa("In what container did Joseph Lane keep the ledgers?", "green tin boxes"), ""),   # key words, stemmed
    ("```json\n" + qa("How many barrels of cod did the Marigold carry?", "twelve") + "\n```", ""),
    ("<think>\n\n</think>\n" + qa("Who was the first mate of the Marigold?", "Joseph Lane"), ""),
    ("The question is about the ship.", "parse"),
    (json.dumps({"question": "Who sailed?"}), "parse"),
    (qa("", "Joseph Lane"), "empty"),
    (qa("Name the first mate of the Marigold.", "Joseph Lane"), "question_form"),
    (qa("Who is the first mate in the passage?", "Joseph Lane"), "meta"),
    (qa("According to the text, who kept the ledgers?", "Joseph Lane"), "meta"),
    (qa("Who kept the ledgers of the Marigold?", " ".join(["word"] * 21)), "answer_long"),
    (qa("Did Captain Elias Thorne sail to Lisbon?", "Yes."), "yes_no"),
    (qa("What is the magic number of the Marigold's cargo?", "twelve"), "banned"),
    (qa("Who was the cook of the Marigold?", "Samuel Brown"), "answer_not_in_chunk"),
    (qa("Which brig, the Marigold, did Captain Thorne sail?", "the Marigold"), "answer_in_question"),
    (qa("Who sailed the brig Marigold from Bristol to Lisbon with a cargo?", "Captain Elias Thorne"), "copied"),
    (qa("Who kept the ledgers <|endoftext|>?", "Joseph Lane"), "special"),
    (qa("Who kept the ledgers of the brig?", "the"), "answer_trivial"),
])
def test_check_qa(reply, why):
    q, a, got = dq.check_qa(reply, CHUNK)
    assert got == why
    assert bool(q and a) == (why == "")


def test_check_summary():
    good = json.dumps({"summary": "Captain Elias Thorne sails the Marigold from Bristol to Lisbon in 1847. His mate "
                                  "Joseph Lane keeps the ledgers."})
    assert dq.check_summary(good)[1] == "" and dq.check_summary(good)[0].startswith("Captain Elias")
    assert dq.check_summary("no json here")[1] == "parse"
    assert dq.check_summary(json.dumps({"summary": "Too short."}))[1] == "length"
    assert dq.check_summary(json.dumps({"summary": " ".join(["word"] * 121)}))[1] == "length"
    assert dq.check_summary(json.dumps({"summary": "This passage tells how Captain Thorne sails the Marigold "
                                                   "to Lisbon with a cargo of cod."}))[1] == "meta"
    assert dq.check_summary(json.dumps({"summary": "Captain Thorne hides the special magic number in the hold of "
                                                   "the Marigold before Lisbon."}))[1] == "banned"


# ----------------------------------------------------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------------------------------------------------
def test_cache_keys_model_prompt_and_a_cut_last_line(tmp_path):
    path = tmp_path / "c.jsonl"
    r = dq.Request("src:d1@0|qa|3", "qa", dq.qa_messages("Some passage.", "T"), 128)
    c = dq.LLMCache(path, "m1")
    assert c.get(r) is None
    c.put(r, "reply", 10, 2)
    c.close()
    with open(path, "a") as f:
        f.write('{"key": "cut')                        # an interruption in the middle of a line
    c2 = dq.LLMCache(path, "m1")
    assert c2.get(r)["text"] == "reply"
    other = dq.Request(r.key, "qa", dq.qa_messages("Another passage.", "T"), 128)
    assert c2.get(other) is None                       # same key, another prompt
    c2.put(other, "reply 2", 11, 3)
    c2.close()
    assert dq.LLMCache(path, "m1").get(other)["text"] == "reply 2"
    assert dq.LLMCache(path, "m2").get(r) is None      # another model
    assert dq.LLMCache(path, "m1", "docqa-v0").get(r) is None
    assert all(json.loads(x) for x in path.read_text().splitlines()[-1:])


# ----------------------------------------------------------------------------------------------------------------
# Rows
# ----------------------------------------------------------------------------------------------------------------
def _plans(args, text, tok, S=2048, doc="d1", split="train"):
    ids, offs = tok.encode_offsets([text])[0]
    return dq.plan_rows("fake", doc, "Book", text, ids, offs, tok, {"seq_len": S, "spans_per_book": 1}, args, split,
                        tok.encode("\n\n"))


def _replies(gen, plans):
    reqs = [r for p in plans for r in p.requests]
    return {r.key: t for r, (t, _, _) in zip(reqs, gen.generate(reqs))}


def check_row(row, meta, tok, S):
    assert row.ids.dtype == np.uint16 and len(row.ids) == S and row.ids[0] == tok.eot
    body = row.ids[1: row.n].tolist()
    assert tok.eot not in body and (row.ids[row.n:] == tok.eot).all()
    assert tok.encode(row.text) == body and tok.decode(body) == row.text
    block = row.text[row.q_char:]
    assert block.startswith("\n\nSummary of part ") or block.startswith("\n\nQuestion: ")
    assert row.text.endswith("\n\n") and "Question:" not in row.text[: row.q_char]
    assert "Summary of part" not in row.text[: row.q_char]
    if "Question:" in block and "Summary of part" in block:
        assert block.rindex("Summary of part") < block.index("Question:")   # summaries first
    assert meta["block_start"] == 1 + meta["span_tokens"]
    for q in row.qa:
        a, b = q["chunk_tokens"]
        assert b <= meta["block_start"]                                      # the chunk is in the span
        ans = tok.decode(row.ids[q["answer_pos"]: q["answer_pos"] + len(tok.encode(" " + q["answer"]))])
        assert ans == " " + q["answer"]
        assert q["answer"] in tok.decode(row.ids[a:b]).lower()               # the answer is in its chunk
        assert q["distance"] == q["answer_pos"] - b > 0
    chunks = [q["chunk"] for q in row.qa]
    half = (len(chunks) + 1) // 2
    if 0 < half < len(chunks):
        assert max(chunks[:half]) < min(chunks[half:])


def test_row_assembly_fills_the_row_and_keeps_answers_in_their_chunks():
    tok, S = FakeTok(), 2048
    args = args_for("unused")
    plans = _plans(args, book_text(3, 4000), tok, S)
    assert len(plans) == 1
    p = plans[0]
    assert p.picked == dq.pick_chunks(p.n_chunks, 0.25, "0|d1|0") and len(p.picked) == round(0.25 * p.n_chunks)
    assert len(p.sections) == round(p.L0 / 512) and len(p.requests) == len(p.picked) + len(p.sections)
    assert p.piece(0, p.max_len).startswith(p.head)
    row, meta, cnt = dq.assemble(p, _replies(FakeGen(), plans), tok, S, tok.encode("\n\n"))
    check_row(row, meta, tok, S)
    assert row.n >= S - 80                                  # the span is cut to fill the row (a sentence end)
    assert cnt["qa_kept"] == len(row.qa) == len(p.picked) and cnt["summary_kept"] == len(p.sections)
    assert [s["part"] for s in meta["summaries"]] == list(range(1, len(p.sections) + 1))
    again, _, _ = dq.assemble(p, _replies(FakeGen(), plans), tok, S, tok.encode("\n\n"))
    assert (again.ids == row.ids).all()


def test_a_block_longer_than_planned_trims_the_span_and_what_it_held(monkeypatch):
    monkeypatch.setattr(dq, "SUMMARY_EST", 1)
    monkeypatch.setattr(dq, "QA_EST", 1)
    tok, S = FakeTok(), 2048
    args = args_for("unused", "--qa_share", "0.5")
    plans = _plans(args, book_text(4, 4000), tok, S)
    p = plans[0]
    p.picked = sorted(set(p.picked) | {p.n_chunks - 1})     # a question about the last planned chunk
    p.requests = [r for r in p.requests if r.kind == "summary"] + [
        dq.Request(f"{p.key}|qa|{c}", "qa", dq.qa_messages(p.piece(*p.chunk(c)), "Book"), 128) for c in p.picked]
    row, meta, cnt = dq.assemble(p, _replies(FakeGen(), [p]), tok, S, tok.encode("\n\n"))
    check_row(row, meta, tok, S)
    assert cnt["qa_dropped_trimmed"] >= 1 and p.n_chunks - 1 not in [q["chunk"] for q in row.qa]
    assert all(q["chunk_tokens"][1] <= meta["block_start"] for q in row.qa)


def test_summary_only_rows_have_no_questions():
    tok, S = FakeTok(), 2048
    args = args_for("unused", "--summary_only_share", "1")
    p = _plans(args, book_text(5, 4000), tok, S)[0]
    assert p.summary_only and not p.picked and all(r.kind == "summary" for r in p.requests)
    row, meta, _ = dq.assemble(p, _replies(FakeGen(), [p]), tok, S, tok.encode("\n\n"))
    check_row(row, meta, tok, S)
    assert row.qa == [] and "Question:" not in row.text and row.info["summary_only_rows"] == 1


# ----------------------------------------------------------------------------------------------------------------
# The build: shards, done.json, hold-out rules, resume
# ----------------------------------------------------------------------------------------------------------------
def test_build_writes_shards_done_json_and_respects_the_hold_out_rules(tmp_path):
    tok, S = FakeTok(), 2048
    books = books_for()
    mix_val = [books[0][0], books[5][0]]                             # the mix's longdocs_lite rule
    hashed = [(d, "Hashed", "Public Domain", book_text(90 + i)) for i, d in enumerate(ids_in((0, 100), 2,
                                                                                              held_out=True))]
    other = [(ids_in((4, 100), 1, start=5000)[0], "Copyrighted", "Copyrighted", book_text(99))]
    short = [(ids_in((4, 100), 1, start=6000)[0], "Short", "Public Domain", book_text(98, 200))]
    src = FakeSource(hashed + other + short + books, mix_val)
    gen = FakeGen(bad=4)
    res = dq.run(args_for(tmp_path), sources=[src], tok=tok, gen=gen, sets=TINY)
    assert res["built"] == ["docqa_2k"] and src.cleaned
    done = json.loads((tmp_path / "docqa_2k.done.json").read_text())
    assert done["rows"] == 6 and done["tokens"] == 6 * S and done["rule"] == "stream" and done["seq_len"] == S
    assert done["train"]["rows"] == {"stream": {"2048": 6}} and done["val"]["rows"] == {"stream": {"2048": 2}}
    assert done["val_shards"] == ["docqa_2k_val_000000.bin"] and done["joint_check"] == {"rows": 8, "mismatched": 0}
    assert done["generator"]["model"] == "fake/model" and done["generator"]["prompt_version"] == dq.PROMPT_VERSION
    assert done["docs"]["qa_dropped_parse"] >= 1 and done["docs"]["docs_held_out_longdocs_rule"] == 2
    seen = (hashed + other + short + books)[: done["docs"]["docs_seen"]]
    assert done["docs"]["docs_held_out_hash_rule"] == sum(d not in mix_val and rr.book_held_out(d, t)
                                                          for d, _, _, t in seen) >= 2   # on the id or the text
    assert done["docs"]["docs_other_licence"] == 1 and done["docs"]["docs_under_seq_len"] == 1
    used = set(done["train"]["doc_ids"]) | set(done["val"]["doc_ids"])
    never = set(mix_val) | {d for d, *_ in hashed + other + short}
    assert used and not used & never
    assert all(rr.book_bucket(d) < 4 for d in done["val"]["doc_ids"])
    assert all(rr.book_bucket(d) >= 4 for d in done["train"]["doc_ids"])
    metas = [json.loads(x) for x in (tmp_path / "docqa_2k.rows.jsonl").read_text().splitlines()]
    assert len(metas) == 8
    for split, n in (("train", 6), ("val", 2)):
        names = done["shards"] if split == "train" else done["val_shards"]
        flat = []
        for f in names:
            header = np.fromfile(tmp_path / f, dtype=np.int32, count=256)
            assert header[0] == 20240520 and header[1] == 1 and header[2] % S == 0
            data = np.fromfile(tmp_path / f, dtype=np.uint16, offset=256 * 4)
            assert len(data) == header[2] and (tmp_path / f).stat().st_size == 1024 + 2 * header[2]
            flat.append(data)
        rows = np.concatenate(flat).reshape(-1, S)
        ms = [m for m in metas if m["split"] == split]
        assert len(rows) == len(ms) == n
        for r, m in zip(rows, ms):
            assert r[0] == tok.eot and r[m["block_start"] - 1] != tok.eot
            blk = tok.decode(r[m["block_start"]:])
            assert blk.startswith("\n\nSummary of part 1: ") and blk.rstrip(rr.EOT_TOKEN).endswith("\n\n")
            for q in m["qa"]:
                a, b = q["chunk_tokens"]
                assert q["answer"] in tok.decode(r[a:b]).lower()
                assert f"Question: {q['question']}\nAnswer: {q['answer']}" in blk

    # resume: a set with done.json is skipped; without it, it is rebuilt from the cache alone, the same
    shard = (tmp_path / "docqa_2k_train_000000.bin").read_bytes()
    assert dq.run(args_for(tmp_path), sources=[FakeSource(books)], tok=tok, gen=NoGen(), sets=TINY)["built"] == []
    (tmp_path / "docqa_2k.done.json").unlink()
    dq.run(args_for(tmp_path), sources=[FakeSource(hashed + other + short + books, mix_val)], tok=tok, gen=NoGen(),
           sets=TINY)
    assert (tmp_path / "docqa_2k_train_000000.bin").read_bytes() == shard
    done2 = json.loads((tmp_path / "docqa_2k.done.json").read_text())
    assert done2["llm"]["cached"] == done2["llm"]["requests"] and done2["llm"].get("generated", 0) == 0


def test_named_lengths_and_estimate():
    args = dq.parse_args(["--out", "x", "--only", "docqa_32k", "--tokens", "1e6"])
    cfg = dq.set_config("docqa_32k", args)
    assert cfg["seq_len"] == 32768 and dq.target_rows(cfg) == 31
    with pytest.raises(SystemExit):
        dq.set_config("docqa_32k", dq.parse_args(["--out", "x"]))
    e = dq.estimate_requests(dq.SETS["docqa_64k"], dq.parse_args(["--out", "x"]))
    assert e["sections_per_row"] == 8 and e["questions_per_row"] == 6 and e["rows"] == 763 + 16
