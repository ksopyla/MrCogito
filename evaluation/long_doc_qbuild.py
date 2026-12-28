"""The questions of the long-document test (evaluation/long_doc_questions.py, 2026-12-28): built with a fixed seed,
planted in the text BEFORE the read, so one read of a text serves every question about it.

A text of L tokens (a natural document, or held-out documents joined) is cut into
  read part   [0, P)            the far past: read once; the planted copy holds every question's evidence
  near        [P, P + near)     the document's own continuation (1,536 tokens): the last text before a question
  g-loss      [P, P + 8,192)    the gist kind's loss window: 4,096 tokens of its own near context, then the 4,096
                                scored (overlaps `near`; every window starts from the same mark)
  g-next      after P + 8,192   the gist kind's cut points (2,048 tokens of context each) and candidate passages
with P = L - (the planted sentences' tokens), so the planted read is exactly L tokens long (a window start of the
streamed read when L is one: then the kept state and a fresh read of the same row cut it alike).

Exact-fact kinds (a-f), one answer format: the question ends "... is" and the answer is " " + the value, scored
teacher-forced; a value is a 7-digit number (first digit 1-9), except kind c (three of them) and kind f (a count):
  a_literal     RULER's needle: the fact and the question share their words (the existing far-read test)
  b_paraphrase  NoLiMa's idea: the question shares no content word with the fact ("the big car" / "the large
                automobile", "was given the serial code" / "which identifier belongs to")
  c_several     three facts under one key, in three places; all three asked, in text order
  d_latest      a value set, then changed three times (in text order); the latest is asked
  e_chain2/3    HashHop-style chains of random keys: box k1 points to box k2 (to k3), the last box holds the number;
                the links planted in random order; only the first key is in the question
  f_count       Oolong-style: 2-9 short items under one key, scattered; the count is asked (guessing: 1 in 8)
Each item's evidence sits in a region of +-2 % of the read part around its depth (5 %, 50 % or 90 %), at sentence
ends. Keys are pronounceable random words, unique per text: nothing is guessable from world knowledge.

Gist kinds (g), about the natural text itself, asked from the clean read (no planted sentence): g_next, the true
next passage of a cut point among four passages of the same document (the other three from elsewhere in its tail;
guessing: 1 in 4); g_loss, the next-token loss on 4,096 tokens after the read part, with the 4,096 before them in the
window. Both are also asked of another document's read (the swapped far past, as evaluation/long_context_use.py's
swap: the same target and the same nearest tokens, everything older from another document): the window's own context
is longer than the local layers' reach, so the swap changes what the reading layer reads and nothing else.

Pure Python + numpy: a tokenizer is any `encode(str) -> list[int]`.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

KINDS = ("a_literal", "b_paraphrase", "c_several", "d_latest", "e_chain2", "e_chain3", "f_count")
GIST_KINDS = ("g_next", "g_loss")
DEPTHS = (0.05, 0.5, 0.9)
HALF_WIDTH = 0.02

ONSETS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr", "gr", "kr", "pl", "st",
          "tr", "sk", "sn", "vr"]
VOWELS = ["a", "e", "i", "o", "u", "ai", "ou", "ei"]
CODAS = ["", "", "", "n", "r", "l", "s", "k", "m"]
# NoLiMa-style pairs: the fact says the first word, the question the second (no shared content word)
ADJ = [("big", "large"), ("small", "little"), ("quick", "fast"), ("old", "ancient"), ("quiet", "silent"),
       ("wealthy", "rich"), ("angry", "furious"), ("happy", "cheerful"), ("tired", "weary"), ("brave", "courageous"),
       ("smart", "clever"), ("sick", "ill"), ("odd", "strange"), ("shy", "timid"), ("damp", "moist"),
       ("broad", "wide"), ("costly", "expensive"), ("tiny", "minute"), ("filthy", "dirty"), ("huge", "enormous")]
NOUN = [("car", "automobile"), ("ship", "vessel"), ("house", "dwelling"), ("doctor", "physician"), ("child", "kid"),
        ("road", "street"), ("gift", "present"), ("couch", "sofa"), ("hat", "cap"), ("rock", "stone"),
        ("lawyer", "attorney"), ("boat", "dinghy"), ("forest", "woodland"), ("hill", "mound"), ("pupil", "student"),
        ("shop", "store"), ("film", "movie"), ("bag", "sack"), ("cup", "mug"), ("rabbit", "bunny"),
        ("jar", "pot"), ("coat", "jacket"), ("trousers", "pants"), ("sailor", "mariner"), ("horse", "stallion"),
        ("chef", "cook"), ("teacher", "instructor"), ("painting", "picture"), ("lorry", "truck"), ("rug", "carpet")]
COLOURS = ["red", "blue", "green", "yellow", "white", "black", "purple", "orange", "grey", "golden", "silver",
           "brown"]


@dataclass
class Item:
    """One question: its evidence (sentences, in text order) and where each is planted (fraction of the read part)."""
    qid: str
    kind: str
    depth: float
    key: str
    evidence: list[str]
    where: list[float]
    question: str
    answer: str
    values: list[str] = field(default_factory=list)  # the answer's values; kind d: every value in order (the last asked)
    # filled by `plant`: token ids and places
    ev_ids: list[list[int]] = field(default_factory=list)
    ev_at: list[int] = field(default_factory=list)      # each sentence's first token in the planted row
    q_ids: list[int] = field(default_factory=list)
    a_ids: list[int] = field(default_factory=list)
    near_at: list[int] = field(default_factory=list)    # where each sentence goes in the near text (ceiling)


def word(rng: random.Random, used: set) -> str:
    while True:
        w = "".join(rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(CODAS) for _ in range(rng.choice((2, 2, 3))))
        if 5 <= len(w) <= 11 and w not in used:
            used.add(w)
            return w


def value7(rng: random.Random) -> str:
    return str(rng.randint(1, 9)) + "".join(rng.choice("0123456789") for _ in range(6))


def region(rng: random.Random, depth: float, n: int) -> list[float]:
    lo, hi = max(0.005, depth - HALF_WIDTH), min(0.995, depth + HALF_WIDTH)
    return [rng.uniform(lo, hi) for _ in range(n)]


def make_items(seed: int, n_per_kind: int, kinds=KINDS) -> list[Item]:
    """`n_per_kind` items of each kind, depths in turn (5 %, 50 %, 90 %), drawn from `seed` alone."""
    rng = random.Random(seed)
    used: set = set()
    pairs = [(a, n) for a in range(len(ADJ)) for n in range(len(NOUN))]
    rng.shuffle(pairs)
    out = []
    for kind in kinds:
        for i in range(n_per_kind):
            d = DEPTHS[i % len(DEPTHS)]
            qid = f"{kind}-{i:03d}"
            if kind == "a_literal":
                k, v = word(rng, used), value7(rng)
                it = Item(qid, kind, d, k, [f" One of the special magic numbers for {k} is: {v}."], region(rng, d, 1),
                          f"\nWhat is the special magic number for {k} mentioned in the provided text? "
                          f"The special magic number for {k} mentioned in the provided text is", f" {v}", [v])
            elif kind == "b_paraphrase":
                ai, ni = pairs.pop()
                (a1, a2), (n1, n2), v = ADJ[ai], NOUN[ni], value7(rng)
                it = Item(qid, kind, d, f"{a1} {n1}", [f" The {a1} {n1} was given the serial code {v}."],
                          region(rng, d, 1),
                          f"\nWhich identifier belongs to the {a2} {n2}? The identifier of the {a2} {n2} is", f" {v}",
                          [v])
            elif kind == "c_several":
                k, vs = word(rng, used).capitalize(), [value7(rng) for _ in range(3)]
                it = Item(qid, kind, d, k, [f" Locker {k} holds parcel number {v}." for v in vs],
                          sorted(region(rng, d, 3)),
                          f"\nList every parcel number held in locker {k}. The parcel numbers held in locker {k} are",
                          f" {vs[0]}, {vs[1]} and {vs[2]}", vs)
            elif kind == "d_latest":
                k, vs = word(rng, used).capitalize(), [value7(rng) for _ in range(4)]
                ev = [f" The access code for vault {k} is {vs[0]}."] + [
                    f" The access code for vault {k} was changed to {v}." for v in vs[1:]]
                it = Item(qid, kind, d, k, ev, sorted(region(rng, d, 4)),
                          f"\nWhat is the current access code for vault {k}? The current access code for vault {k} is",
                          f" {vs[-1]}", vs)
            elif kind in ("e_chain2", "e_chain3"):
                hops = 2 if kind == "e_chain2" else 3
                ks, v = [word(rng, used).capitalize() for _ in range(hops)], value7(rng)
                ev = [f" The clue in box {ks[j]} points to box {ks[j + 1]}." for j in range(hops - 1)] + [
                    f" Box {ks[-1]} contains the number {v}."]
                wh = region(rng, d, hops)  # the links in random order: positions not sorted
                order = sorted(range(hops), key=lambda j: wh[j])
                it = Item(qid, kind, d, ks[0], [ev[j] for j in order], [wh[j] for j in order],
                          f"\nStart at box {ks[0]} and follow the clues. The number at the end of the trail that "
                          f"starts at box {ks[0]} is", f" {v}", [v] + ks[1:])
            elif kind == "f_count":
                k, n = word(rng, used).capitalize(), rng.randint(2, 9)
                it = Item(qid, kind, d, k, [f" A {rng.choice(COLOURS)} lantern was hung in hall {k}." for _ in range(n)],
                          sorted(region(rng, d, n)),
                          f"\nHow many lanterns were hung in hall {k}? The number of lanterns hung in hall {k} is",
                          f" {n}", [str(n)])
            else:
                raise ValueError(kind)
            out.append(it)
    return out


def sentence_ends(decode: Callable[[list[int]], str], vocab: int) -> np.ndarray:
    """[vocab] bool: the token's text ends a sentence or a line (a place to plant after it)."""
    ends = np.zeros(vocab, dtype=bool)
    for t in range(vocab):
        s = decode([t])
        ends[t] = bool(s) and (s.rstrip(" ")[-1:] in (".", "!", "?", "\n") if s.rstrip(" ") else False)
    return ends


def _snap(bounds: np.ndarray, pos: int, limit: int) -> int:
    """The first sentence boundary at or after `pos` (within 512 tokens), else `pos`; kept below `limit`."""
    j = int(np.searchsorted(bounds, pos))
    if j < len(bounds) and bounds[j] - pos <= 512 and bounds[j] < limit:
        return int(bounds[j])
    return min(pos, limit - 1)


def plant(clean: np.ndarray, L: int, items: list[Item], encode: Callable[[str], list[int]], ends: np.ndarray,
          near_len: int, seed: int) -> tuple[np.ndarray, int]:
    """The planted row of exactly L tokens and the read part's length P in the clean text. Fills each item's token
    ids, planted places, and its places in the near text (for the ceiling). `clean` starts with <|endoftext|>."""
    rng = random.Random(seed + 7)
    for it in items:
        it.ev_at = []
        it.ev_ids = [encode(s) for s in it.evidence]
        it.q_ids, it.a_ids = encode(it.question), encode(it.answer)
    n_plant = sum(len(e) for it in items for e in it.ev_ids)
    P = L - n_plant
    if P <= 1 or len(clean) < P + near_len:
        raise ValueError(f"text of {len(clean)} tokens too short for L={L} (+{near_len} near)")
    body = clean[:P]
    bounds = np.flatnonzero(ends[body]) + 1                     # insert after a sentence-ending token
    inserts = []                                                # (place in the clean read part, order, item, j)
    seq = 0
    for it in items:
        for j, f in enumerate(it.where):
            at = _snap(bounds, 1 + int(f * (P - 2)), P)
            inserts.append((at, seq, it, j))
            seq += 1
    inserts.sort(key=lambda x: (x[0], x[1]))
    parts, prev, shift = [], 0, 0
    for at, _, it, j in inserts:
        parts.append(body[prev:at])
        while len(it.ev_at) <= j:
            it.ev_at.append(-1)
        it.ev_at[j] = at + shift
        parts.append(np.asarray(it.ev_ids[j], dtype=body.dtype))
        shift += len(it.ev_ids[j])
        prev = at
    parts.append(body[prev:])
    row = np.concatenate(parts)
    assert len(row) == L, (len(row), L)
    # the ceiling: the same sentences inside the near text, in order, at sentence ends
    near = clean[P:P + near_len]
    nb = np.flatnonzero(ends[near]) + 1
    for it in items:
        spots = sorted(rng.randrange(0, near_len) for _ in it.evidence)
        it.near_at = [_snap(nb, s, near_len) for s in spots]
    return row, P


def near_window(clean: np.ndarray, P: int, near_len: int, it: Item, evidence: bool) -> tuple[list[int], int]:
    """The question's window: the near text (with the item's evidence in it when `evidence`), the question, the
    answer. Returns (ids, answer length)."""
    near = clean[P:P + near_len].tolist()
    if evidence:
        out, prev = [], 0
        for at, ids in sorted(zip(it.near_at, it.ev_ids), key=lambda x: x[0]):
            out += near[prev:at] + list(ids)
            prev = at
        near = out + near[prev:]
    return near + list(it.q_ids) + list(it.a_ids), len(it.a_ids)


def gist_cuts(clean: np.ndarray, P: int, n: int, ctx: int, cand: int, seed: int, start: int = 8192) -> list[dict]:
    """g_next: `n` cut points after P + start, each with `ctx` tokens of context and four `cand`-token passages (the
    true continuation and three from elsewhere in the tail, none overlapping it). Returns dicts of token offsets."""
    rng = random.Random(seed + 11)
    lo = P + start
    span = ctx + cand
    hi = len(clean) - cand
    if hi - lo < n * span + 4 * cand:
        raise ValueError(f"tail of {len(clean) - lo} tokens too short for {n} next-passage questions")
    stride = (hi - lo - cand) // n
    out = []
    for i in range(n):
        c0 = lo + i * stride + rng.randrange(0, max(1, stride - span))
        cut = c0 + ctx
        others = []
        while len(others) < 3:
            x = rng.randrange(lo, hi)
            if abs(x - cut) >= cand and all(abs(x - y) >= cand for y in others):
                others.append(x)
        starts = others + [cut]
        rng.shuffle(starts)
        out.append({"ctx_from": c0, "cut": cut, "cands": starts, "right": starts.index(cut), "cand_len": cand})
    return out


def as_json(items: list[Item]) -> list[dict]:
    return [asdict(it) for it in items]


def from_json(rows: list[dict]) -> list[Item]:
    return [Item(**r) for r in rows]
