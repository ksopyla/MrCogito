#!/usr/bin/env python
"""E42c rows (2026-12-30): long documents with invented facts planted far back, and question windows to train the
reader against a kept memory of each document (scripts/train_far_recall.py; spec
docs/experiments_specs/done_success/E42c_far_recall_written_steps.md).

A training document is L tokens (262,144 / 524,288 / 1,048,576) of public text from Common Pile (Project Gutenberg
books joined, UK Hansard, US government documents, each joined to length with blank lines), with about 100 invented
facts planted at sentence ends ("far items"), then its continuation: the near text (the first 1,536 tokens after the
read part, as in the long-document question test) and a tail for a plain window. Per document:

  row     [L] uint16       the read part with the planted sentences (exactly L tokens: P clean tokens + the planted)
  cont    [4,096] uint16   the clean continuation after the read part
  windows                  each written after the read part, as the test writes a question window:
            far    the near text, then 16-24 questions about far items, each "\\n" + question + " " + stem and the
                   answer (loss on the answer only); chains are answered by restating each planted link in order and
                   "So the answer is V."
            near   the near text with 2-3 near-only items' sentences inserted at sentence ends (they are not planted
                   far), then their questions and 10-14 far questions
            plain  the continuation, loss on every token after the first

Item kinds: single facts (the lookup builder's nine kinds and templates, about 15 % revised once), facts asked in
other words (own synonym pairs, none of the test's), several values of one key ("a, b and c"), a value revised 1-3
times (the latest asked), counts (2-9 sentences, the number asked), 2- and 3-link chains in five wordings with a
look-alike decoy link and decoy end each, and questions about something never planted ("not stated in the text").

The question test's own words never appear in a planted sentence or a question (TEST_WORDS: its templates' phrases
and every word of its synonym pairs; RULER's needle words through the lookup builder's BANNED); its texts (2026
records, and the Gutenberg ebooks of its two books) are not Common Pile documents, and those ebook ids are skipped.

Validation (--val): held-out Common Pile records (hash rule, never in a training document) joined to 524,288 tokens,
planted with the question test's own builder and templates (evaluation/long_doc_qbuild.py: all seven kinds, 40 each,
as the test plants them), written as the test's set folders (clean.npy, planted.npy, items.json, gist.json, meta.json), so the
trainer measures the kill marks on the test's wording without touching the test's texts.

  uv run python scripts/build_far_recall_rows.py --pile ~/dev/longdoc_data/common_pile --tokenizer CK \\
      --out ~/dev/far_recall_rows --docs 330 --val 2
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation import long_doc_qbuild as qb  # noqa: E402
from scripts import build_reasoning_rows as br  # noqa: E402

NEAR, CONT = 1536, 4096
LENGTHS = {262144: 0.3, 524288: 0.4, 1048576: 0.3}
SOURCES = {"gutenberg": 0.5, "hansard": 0.25, "usgpo": 0.25}
SOURCE_DIRS = {"gutenberg": "project_gutenberg_filtered", "hansard": "uk_hansard_filtered",
               "usgpo": "usgpo_filtered"}
# the question test's two books (Gutenberg ebooks) and the presence control: never read
SKIP_EBOOKS = {76599, 78332, 78336, 78360, 78361, 78377, 78937, 78939, 78940, 78941, 7281}
N_FAR = 100
# 2026-12-30 probe: a window costs its ≈ 10k tokens of context (8,192 overlap + the near text), not its questions
# (16 s a window at 1M with the gradient), so the questions are packed into few windows: 7 far windows of 16-24
# questions and 3 near windows of 10-14 far questions plus 2-3 near items (21 windows of 6-12 before)
FAR_WINDOWS, NEAR_WINDOWS = 7, 3
FAR_Q, NEAR_FAR_Q = (16, 24), (10, 14)
KIND_SHARES = {"single": 0.40, "synonym": 0.14, "several": 0.08, "latest": 0.10, "count": 0.08, "chain2": 0.12,
               "chain3": 0.08}
P_MISSING = 0.10      # share of questions about something never planted
P_CLUSTER = 0.5       # share of multi-sentence items planted within +-2 % of one depth (else anywhere)
NOT_STATED = br.NOT_STATED

# ---------------------------------------------------------------- the test's words, kept out
TEST_PHRASES = ["clue", "points to box", "follow the clues", "trail", "locker", "parcel number", "vault",
                "access code", "lantern", "hall", "serial code", "identifier", "special magic", "box"]
TEST_WORDS = sorted({w for pair in qb.ADJ + qb.NOUN for w in pair})
# whole words, plurals included ("clues", "boxes", "cars")
_TEST_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in sorted(TEST_PHRASES + TEST_WORDS, key=len, reverse=True))
                      + r")(?:s|es)?\b", re.I)


def test_word_in(text: str) -> str | None:
    """A word or phrase of the question test (or RULER's needle) in `text`, else None."""
    m = _TEST_RE.search(text)
    return m.group(1) if m else br.banned_in(text)


def _scrub_pools() -> None:
    """The lookup builder's word pools and templates without the test's words (a draw from them is then clean
    unless an invented name happens to be one)."""
    for name in ("_OBJECTS", "_COLOURS", "_MATERIALS", "_KEY_WORDS", "_STATES", "_ADJ", "_NOUNS", "_VERBS",
                 "_PLACE_KINDS", "_GROUPS"):
        setattr(br, name, [w for w in getattr(br, name) if not test_word_in(w)])
    br._THINGS = [t for t in br._THINGS if not any(test_word_in(x) for x in t)]
    for fams in (br.FAMILIES, br.LIST_FAMILIES):
        for fam in fams.values():
            if "attrs" in fam:
                fam["attrs"] = [a for a in fam["attrs"] if not test_word_in(a)]
            for key in ("statements", "questions"):
                fam[key] = [t for t in fam[key] if not test_word_in(re.sub(r"\{\w+\}", "", t))]
    br.REVISIONS[:] = [t for t in br.REVISIONS if not test_word_in(re.sub(r"\{\w+\}", "", t))]


_scrub_pools()

# ---------------------------------------------------------------- own kinds
# facts asked in other words: (fact says a1 n1, question says a2 n2); none of the test's pairs or words
SYN_ADJ = [("fierce", "savage"), ("gloomy", "dismal"), ("calm", "tranquil"), ("loud", "noisy"), ("sturdy", "robust"),
           ("feeble", "frail"), ("slender", "slim"), ("hungry", "famished"), ("polite", "courteous"),
           ("lazy", "sluggish"), ("glad", "joyful"), ("sad", "sorrowful"), ("famous", "renowned"),
           ("honest", "truthful"), ("eager", "keen"), ("foolish", "silly"), ("rapid", "speedy"),
           ("hard", "difficult"), ("pretty", "lovely"), ("cold", "chilly"), ("loyal", "faithful"),
           ("sleepy", "drowsy"), ("cruel", "heartless"), ("rough", "coarse"), ("crooked", "bent")]
SYN_NOUN = [("lamp", "light"), ("chair", "seat"), ("hound", "dog"), ("cottage", "hut"), ("valley", "dale"),
            ("river", "stream"), ("garden", "yard"), ("shirt", "tunic"), ("pond", "pool"), ("hen", "chicken"),
            ("mill", "factory"), ("cart", "wagon"), ("pony", "colt"), ("ox", "bullock"), ("goose", "gander"),
            ("purse", "wallet"), ("cellar", "basement"), ("lake", "loch"), ("bucket", "pail"),
            ("barber", "hairdresser"), ("farmer", "grower"), ("soldier", "trooper"), ("tavern", "inn"),
            ("ditch", "trench"), ("cloak", "cape"), ("pistol", "handgun"), ("baker", "breadmaker"),
            ("crow", "raven"), ("gate", "doorway"), ("bridge", "crossing")]
SYN_TEMPLATES = [  # (statement with a1 n1, question with a2 n2, the answer's stem)
    ("The {a1} {n1} was marked with the number {v}.", "Which number marks the {a2} {n2}?",
     "The number marking the {a2} {n2} is"),
    ("Everyone knew the {a1} {n1} by the tally {v}.", "By what tally was the {a2} {n2} known?",
     "The tally of the {a2} {n2} is"),
    ("The {a1} {n1} bore the stamp {v}.", "What stamp does the {a2} {n2} bear?", "The stamp on the {a2} {n2} is"),
    ("In the ledger, the {a1} {n1} is entered as {v}.", "How is the {a2} {n2} entered in the ledger?",
     "The ledger entry for the {a2} {n2} is"),
    ("The {a1} {n1} was registered under {v}.", "Under what was the {a2} {n2} registered?",
     "The registration of the {a2} {n2} is"),
]
COUNT_TEMPLATES = [  # (one sentence per counted thing, question, stem); {c} a colour, {k} the key
    ("A {c} goose was counted at pond {k}.", "How many geese were counted at pond {k}?",
     "The number of geese counted at pond {k} is"),
    ("A {c} barrel was rolled into cellar {k}.", "How many barrels were rolled into cellar {k}?",
     "The number of barrels rolled into cellar {k} is"),
    ("A {c} letter arrived at cottage {k}.", "How many letters arrived at cottage {k}?",
     "The number of letters that arrived at cottage {k} is"),
    ("A {c} sapling was planted in orchard {k}.", "How many saplings were planted in orchard {k}?",
     "The number of saplings planted in orchard {k} is"),
    ("A {c} flag was raised over fort {k}.", "How many flags were raised over fort {k}?",
     "The number of flags raised over fort {k} is"),
]
CHAIN_FAMILIES = [  # first link, later links, the end, the question (the answer is written step by step)
    {"first": "The key to door {x} is kept in room {y}.", "mid": "The key to room {x} is kept in room {y}.",
     "end": "Room {x} holds the code {v}.",
     "q": "Starting from door {x}, go from key to key and give the code at the end."},
    {"first": "The letter for {x} was sent on to {y}.", "mid": "The letter for {x} was sent on to {y}.",
     "end": "{x} sealed the letter with the number {v}.",
     "q": "Trace the letter for {x} to its last holder and give the number it was sealed with."},
    {"first": "The barge {x} unloaded its cargo at the port of {y}.",
     "mid": "From the port of {x} the cargo went on to the port of {y}.",
     "end": "The port of {x} logged the cargo as {v}.",
     "q": "Track the cargo of the barge {x} port by port and give the entry it was logged as."},
    {"first": "Account {x} pays into account {y}.", "mid": "Account {x} pays into account {y}.",
     "end": "Account {x} holds the balance {v}.",
     "q": "Follow the payments from account {x} and give the final balance."},
    {"first": "{x} handed the map to {y}.", "mid": "{x} handed the map to {y}.",
     "end": "{x} buried the map beside marker {v}.",
     "q": "Follow the map from {x} to its last holder and give the marker it was buried beside."},
]
LATEST_STEMS = ["{L} is", "The latest {l} is", "As things stand, {l} is"]


def value7(rng: random.Random) -> str:
    return str(rng.randint(1, 9)) + "".join(rng.choice("0123456789") for _ in range(rng.choice((5, 6, 6, 7, 8))))


# ---------------------------------------------------------------- items
class Item(dict):
    """kind, evidence [sentences], question, stem, answer (the supervised text after the stem), clustered."""


def _clean(*texts: str) -> bool:
    return not any(test_word_in(t) for t in texts)


def _fact_item(rng, names, revised: bool) -> Item:
    while True:
        f = br.make_fact(rng, names, revised=revised)
        label = br.FAMILIES[f.kind]["label"].format(**f.fields)
        shown = f'"{f.answer}"' if f.kind == "phrase" else f.answer
        it = Item(kind="single", sub=f.kind, evidence=[" " + s for s in f.statements], question=f.question,
                  stem=f"{br._cap(label)} is", answer=f" {shown}")
        if _clean(*f.statements, f.question, it["stem"]):
            return it


def _latest_item(rng, names) -> Item:
    while True:
        kind = rng.choice([k for k in br.KINDS if k not in ("owner",)])
        fam = br.FAMILIES[kind]
        f, _ = br._subject(kind, rng, names)
        if fam.get("attrs"):
            f["a"] = rng.choice(fam["attrs"])
        vals = []
        while len(vals) < rng.randint(3, 4):
            v = br._value(kind, rng, names)
            if v not in vals:
                vals.append(v)
        label = fam["label"].format(**f)
        shown = [f'"{v}"' if kind == "phrase" else v for v in vals]
        ev = [br._render(rng.choice(fam["statements"]), f, kind, vals[0])]
        ev += [rng.choice(br.REVISIONS).format(l=label, L=br._cap(label), v=s) for s in shown[1:]]
        stem = rng.choice(LATEST_STEMS).format(l=label, L=br._cap(label))
        q = rng.choice(fam["questions"]).format(**f)
        if _clean(*ev, q, stem):
            return Item(kind="latest", sub=kind, evidence=[" " + s for s in ev], question=q, stem=stem,
                        answer=f" {shown[-1]}")


def _synonym_item(rng) -> Item:
    while True:
        (a1, a2), (n1, n2) = rng.choice(SYN_ADJ), rng.choice(SYN_NOUN)
        st, q, stem = rng.choice(SYN_TEMPLATES)
        if rng.random() < 0.3:      # sometimes asked in the fact's own words
            a2, n2 = a1, n1
        v = value7(rng) if rng.random() < 0.7 else br._value("identifier", rng, None)
        ev = st.format(a1=a1, n1=n1, v=v)
        q, stem = q.format(a2=a2, n2=n2), stem.format(a2=a2, n2=n2)
        if _clean(ev, q, stem):
            return Item(kind="synonym", sub="own" if (a2, n2) == (a1, n1) else "other", evidence=[" " + ev],
                        question=q, stem=stem, answer=f" {v}", key=f"{a1} {n1}")


def _several_item(rng, names) -> Item:
    while True:
        fam_kind = rng.choice(["numbers", "codes"])
        fam = br.LIST_FAMILIES[fam_kind]
        e = names.person()
        a = rng.choice(fam["attrs"])
        vals = []
        while len(vals) < rng.randint(2, 4):
            v = br._list_value(fam_kind, rng, names)
            if v not in vals:
                vals.append(v)
        f = {"e": e, "E": e, "a": a}
        ev = [rng.choice(fam["statements"]).format(**f, v=v) for v in vals]
        q = rng.choice(fam["questions"]).format(**f)
        stem = f"The {a}s of {e} are"
        ans = " " + (", ".join(vals[:-1]) + " and " + vals[-1])
        if _clean(*ev, q, stem):
            return Item(kind="several", sub=fam_kind, evidence=[" " + s for s in ev], question=q, stem=stem,
                        answer=ans)


def _count_item(rng, names) -> Item:
    while True:
        st, q, stem = rng.choice(COUNT_TEMPLATES)
        k, n = names.word(), rng.randint(2, 9)
        ev = [st.format(c=rng.choice(br._COLOURS), k=k) for _ in range(n)]
        q, stem = q.format(k=k), stem.format(k=k)
        if _clean(*ev, q, stem):
            return Item(kind="count", sub=str(n), evidence=[" " + s for s in ev], question=q, stem=stem,
                        answer=f" {n}")


def _chain_item(rng, names, hops: int) -> Item:
    while True:
        fam = rng.choice(CHAIN_FAMILIES)
        ks = [names.word() for _ in range(hops)]
        v = value7(rng)
        links = [(fam["first"] if j == 0 else fam["mid"]).format(x=ks[j], y=ks[j + 1]) for j in range(hops - 1)]
        end = fam["end"].format(x=ks[-1], v=v)
        decoys = [fam["first"].format(x=names.word(), y=ks[1]), fam["end"].format(x=names.word(), v=value7(rng))]
        q = fam["q"].format(x=ks[0])
        written = " " + " ".join(links + [end]) + f" So the answer is {v}."
        if _clean(*links, end, *decoys, q):
            return Item(kind=f"chain{hops}", sub=fam["first"][:12], evidence=[" " + s for s in links + [end]],
                        decoys=[" " + s for s in decoys], question=q, stem="", answer=written)


def _missing_item(rng, names, singles: list) -> Item:
    while True:
        f = br.make_missing(rng, names, singles)
        label = br.FAMILIES[f.kind]["label"].format(**f.fields)
        it = Item(kind="missing", sub=f.kind, evidence=[], question=f.question, stem=f"{br._cap(label)} is",
                  answer=f" {NOT_STATED}")
        if _clean(f.question, it["stem"]):
            return it


def make_items(rng: random.Random, names, n: int) -> list[Item]:
    kinds = list(KIND_SHARES)
    out = []
    for i in range(n):
        k = rng.choices(kinds, weights=[KIND_SHARES[x] for x in kinds])[0]
        if k == "single":
            out.append(_fact_item(rng, names, revised=rng.random() < 0.15))
        elif k == "latest":
            out.append(_latest_item(rng, names))
        elif k == "synonym":
            out.append(_synonym_item(rng))
        elif k == "several":
            out.append(_several_item(rng, names))
        elif k == "count":
            out.append(_count_item(rng, names))
        else:
            out.append(_chain_item(rng, names, 2 if k == "chain2" else 3))
    return out


def qa_ids(it: Item, enc) -> tuple[list[int], list[int]]:
    """(question ids, answer ids): "\\n" + question (+ " " + stem) and the answer."""
    q = "\n" + it["question"] + ((" " + it["stem"]) if it["stem"] else "")
    return enc(q), enc(it["answer"])


# ---------------------------------------------------------------- planting
def plant(clean: np.ndarray, L: int, sents: list[tuple[float, list[int]]], ends: np.ndarray) -> tuple[np.ndarray, int]:
    """The row of exactly L tokens: the first P = L − (planted tokens) of `clean` with each sentence inserted after
    the first sentence end at or after its fraction of P (qb._snap). Returns (row, P)."""
    n_plant = sum(len(s) for _, s in sents)
    P = L - n_plant
    body = clean[:P]
    bounds = np.flatnonzero(ends[body]) + 1
    ins = sorted(((qb._snap(bounds, 1 + int(f * (P - 2)), P), j, ids) for j, (f, ids) in enumerate(sents)),
                 key=lambda x: (x[0], x[1]))
    parts, prev = [], 0
    for at, _, ids in ins:
        parts += [body[prev:at], np.asarray(ids, dtype=body.dtype)]
        prev = at
    parts.append(body[prev:])
    row = np.concatenate(parts)
    assert len(row) == L, (len(row), L)
    return row, P


def insert_near(near: np.ndarray, sents: list[list[int]], ends: np.ndarray, rng: random.Random) -> list[int]:
    nb = np.flatnonzero(ends[near]) + 1
    spots = sorted((qb._snap(nb, rng.randrange(0, len(near)), len(near)), j) for j in range(len(sents)))
    out, prev = [], 0
    for at, j in spots:
        out += near[prev:at].tolist() + list(sents[j])
        prev = at
    return out + near[prev:].tolist()


def build_doc(clean: np.ndarray, L: int, seed: int, enc, ends: np.ndarray) -> dict:
    """One training document from `clean` (at least L + CONT tokens): the row, the continuation, the windows."""
    rng = random.Random(seed)
    names = br._Names(rng)
    far = make_items(rng, names, N_FAR)
    sents = []
    for it in far:
        ev = [enc(s) for s in it["evidence"]] + [enc(s) for s in it.get("decoys", [])]
        if len(ev) > 1 and rng.random() < P_CLUSTER:
            d = rng.uniform(0.02, 0.98)
            fr = [rng.uniform(d - qb.HALF_WIDTH, d + qb.HALF_WIDTH) for _ in ev]
        else:
            fr = [rng.uniform(0.005, 0.995) for _ in ev]
        if it["kind"] in ("several", "latest", "count"):   # their order in the text is the answer's order
            fr = sorted(fr[:len(it["evidence"])]) + fr[len(it["evidence"]):]
        for f, ids in zip(fr, ev):
            sents.append((f, ids))
        it["depth"] = round(min(fr[:len(it["evidence"])] or [1.0]), 4)
    # order-dependent kinds: sentences sorted by fraction keep their text order (plant sorts by place, then index)
    row, P = plant(clean, L, sents, ends)
    near = clean[P:P + NEAR]
    cont = clean[P:P + CONT]
    asked = list(range(len(far))) * 2
    rng.shuffle(asked)
    wins, meta = [], []

    def qa_block(items: list[Item]) -> tuple[list[int], list[int]]:
        ids, mask = [], []
        for it in items:
            q, a = qa_ids(it, enc)
            ids += q + a
            mask += [0] * len(q) + [1] * len(a)
        return ids, mask

    for w in range(FAR_WINDOWS + NEAR_WINDOWS):
        is_near = w >= FAR_WINDOWS
        n_far_q = rng.randint(*NEAR_FAR_Q) if is_near else rng.randint(*FAR_Q)
        picked: list = []
        while asked and len(picked) < n_far_q:  # each item at most once a window
            j = next((x for x in range(len(asked) - 1, -1, -1) if asked[x] not in picked), None)
            if j is None:
                break
            picked.append(asked.pop(j))
        qs = [far[j] for j in picked]
        # questions about something never planted: fresh subjects (make_missing with no planted facts)
        qs += [_missing_item(rng, names, []) for _ in range(sum(rng.random() < P_MISSING for _ in qs))]
        near_ids = near.tolist()
        near_items = []
        if is_near:
            near_items = make_items(rng, names, rng.randint(2, 3))
            ev = [enc(s) for it in near_items for s in it["evidence"] + it.get("decoys", [])]
            near_ids = insert_near(near, ev, ends, rng)
            qs += near_items
        rng.shuffle(qs)
        ids, mask = qa_block(qs)
        wins.append((near_ids + ids, [0] * len(near_ids) + mask, 1 if is_near else 0))
        meta.append({"kind": "near" if is_near else "far",
                     "q": [{"kind": it["kind"], "sub": it.get("sub"), "near": it in near_items,
                            "depth": it.get("depth"), "answer": it["answer"]} for it in qs]})
    wins.append((cont.tolist(), [0] + [1] * (len(cont) - 1), 2))
    meta.append({"kind": "plain"})
    off = np.cumsum([0] + [len(w[0]) for w in wins]).astype(np.int64)
    return {"row": row.astype(np.uint16), "cont": cont.astype(np.uint16), "P": int(P),
            "win_ids": np.concatenate([np.asarray(w[0], np.uint16) for w in wins]),
            "win_mask": np.concatenate([np.asarray(w[1], np.uint8) for w in wins]),
            "win_off": off, "win_kind": np.asarray([w[2] for w in wins], np.int8),
            "items": [{k: v for k, v in it.items() if k != "evidence"} | {"n_ev": len(it["evidence"])} for it in far],
            "windows": meta}


# ---------------------------------------------------------------- haystack
def _val_record(rid: str) -> bool:
    return int(hashlib.sha256(rid.encode()).hexdigest()[:8], 16) % 40 == 0


def records(pile: Path, source: str, rng: random.Random, val: bool):
    """Texts of one Common Pile source, files in a seeded order, the training or the held-out records."""
    files = sorted((pile / SOURCE_DIRS[source]).glob("*.json.gz"))
    rng.shuffle(files)
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                rid = str(r.get("id", ""))
                if _val_record(f"{source}:{rid}") != val:
                    continue
                md = r.get("metadata") or {}
                if source == "gutenberg":
                    if md.get("license") != "Public Domain":
                        continue
                    m = re.search(r"ebooks/(\d+)", str(md.get("url", "")))
                    if m and int(m.group(1)) in SKIP_EBOOKS:
                        continue
                text = r.get("text") or ""
                if len(text) < 2000:
                    continue
                yield text


def joined_texts(pile: Path, source: str, seed: int, val: bool, chars_per_tok: float = 4.3):
    """An endless supply of joined texts: (text, a first guess of its tokens); the caller asks for a size."""
    rng = random.Random(seed)
    it = records(pile, source, rng, val)
    need = yield None
    while True:
        parts, have = [], 0
        while have < need * chars_per_tok * 1.35:
            try:
                t = next(it)
            except StopIteration:
                it = records(pile, source, random.Random(rng.random()), val)
                t = next(it)
            if rng.random() < 0.3 and source != "gutenberg":  # skip ahead a little: other days, other documents
                continue
            parts.append(t.strip())
            have += len(parts[-1])
        need = yield "\n\n".join(parts)


# ---------------------------------------------------------------- workers
_W: dict = {}


def _init(tokenizer: str) -> None:
    tok = br.load_tokenizer(tokenizer)
    _W["tok"] = tok
    _W["ends"] = qb.sentence_ends(lambda ids: tok.decode(ids), tok.vocab)


def _work(job: dict) -> dict:
    tok, ends = _W["tok"], _W["ends"]
    ids = np.asarray([tok.eot] + tok.encode(job["text"]), dtype=np.uint16)
    need = job["L"] + CONT
    if len(ids) < need:
        return {"i": job["i"], "short": len(ids)}
    d = build_doc(ids[:need], job["L"], job["seed"], tok.encode, ends)
    out = Path(job["out"])
    np.savez(out / f"doc_{job['i']:05d}.npz", row=d["row"], cont=d["cont"], win_ids=d["win_ids"],
             win_mask=d["win_mask"], win_off=d["win_off"], win_kind=d["win_kind"])
    meta = {"i": job["i"], "source": job["source"], "L": job["L"], "P": d["P"], "seed": job["seed"],
            "planted_tokens": job["L"] - d["P"], "windows": d["windows"], "items": d["items"],
            "supervised": int(d["win_mask"].sum()), "window_tokens": int(len(d["win_ids"]))}
    (out / f"doc_{job['i']:05d}.json").write_text(json.dumps(meta))
    return {"i": job["i"], "L": job["L"], "source": job["source"], "tokens_read": int(len(ids))}


def build_val(a, tok, ends) -> None:
    """The test's own items and templates on held-out records, 524,288 tokens: all seven kinds, 40 each, as the test
    plants them (fewer planted items means fewer look-alike sentences and easier chains: with two kinds of 12 the
    far name was copied whole 46 % of the time at step 0, against 10 % in the test)."""
    L = 524288
    srcs = ["gutenberg", "hansard", "usgpo"]
    digit = np.asarray([any(ch.isdigit() for ch in tok.decode([t])) for t in range(tok.vocab)])
    for j in range(a.val):
        src = srcs[j % len(srcs)]
        d = Path(a.out) / "val" / f"val{j}_{src}_{L}"
        if (d / "meta.json").exists():
            continue
        gen = joined_texts(Path(a.pile).expanduser(), src, a.seed + 1000 + j, val=True)
        next(gen)
        text = gen.send(L + 16384)
        clean = np.asarray([tok.eot] + tok.encode(text), dtype=np.uint16)[:L + 16384]
        seed = a.seed + 5000 + j
        items = qb.make_items(seed, a.val_per_kind, qb.KINDS)  # all seven, as the test plants them (look-alikes)
        row, P = qb.plant(clean, L, items, tok.encode, ends, NEAR, seed)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "clean.npy", clean)
        np.save(d / "planted.npy", row.astype(np.uint16))
        rows = qb.as_json(items)
        for r in rows:
            r["a_mask"] = [int(digit[t]) for t in r["a_ids"]]
            r["farthest_back"] = int(L - min(r["ev_at"]))
            r["nearest_back"] = int(L - max(r["ev_at"]))
        (d / "items.json").write_text(json.dumps(rows))
        (d / "gist.json").write_text(json.dumps({"next": [], "loss_ctx": 4096, "loss_from": P + 4096,
                                                 "loss_len": 4096}))
        (d / "meta.json").write_text(json.dumps({"text": f"val{j}_{src}", "length": L, "P": int(P), "near": NEAR,
                                                 "seed": seed, "n_per_kind": a.val_per_kind,
                                                 "planted_tokens": int(L - P), "natural": False,
                                                 "text_meta": {"source": f"Common Pile {SOURCE_DIRS[src]}, "
                                                                         "held-out records"}}))
        print(f"val {d.name}: P={P:,}, {len(items)} items", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pile", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", type=int, default=330)
    ap.add_argument("--val", type=int, default=2)
    ap.add_argument("--val_per_kind", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    (out / "train").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tok = br.load_tokenizer(a.tokenizer)
    ends = qb.sentence_ends(lambda ids: tok.decode(ids), tok.vocab)
    if a.val:
        build_val(a, tok, ends)
    rng = random.Random(a.seed)
    plan = [(rng.choices(list(LENGTHS), weights=list(LENGTHS.values()))[0],
             rng.choices(list(SOURCES), weights=list(SOURCES.values()))[0]) for _ in range(a.docs)]
    gens = {}
    for s in SOURCES:
        g = joined_texts(Path(a.pile).expanduser(), s, a.seed + 101 * (1 + list(SOURCES).index(s)), val=False)
        next(g)
        gens[s] = g

    def jobs():
        for i, (L, src) in enumerate(plan):
            if (out / "train" / f"doc_{i:05d}.json").exists():
                continue
            yield {"i": i, "L": L, "source": src, "seed": a.seed * 7 + i, "out": str(out / "train"),
                   "text": gens[src].send(L + CONT)}

    done = []
    with mp.get_context("fork").Pool(a.workers, initializer=_init, initargs=(a.tokenizer,)) as pool:
        for r in pool.imap_unordered(_work, jobs(), chunksize=1):
            if "short" in r:
                print(f"doc {r['i']}: only {r['short']:,} tokens, skipped", flush=True)
                continue
            done.append(r)
            if len(done) % 10 == 0:
                print(f"{len(done)} docs, {time.time() - t0:.0f} s", flush=True)
    idx = [json.loads(p.read_text()) | {"file": p.with_suffix(".npz").name}
           for p in (out / "train").glob("doc_*.json")]
    index = [{k: m[k] for k in ("i", "source", "L", "P", "supervised", "window_tokens", "file")} for m in
             sorted(idx, key=lambda m: m["i"])]
    (out / "train" / "index.json").write_text(json.dumps(index))
    print(f"built {len(index)} documents in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
