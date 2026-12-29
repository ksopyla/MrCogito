"""Real questions of a 2-10M-token text (2026-12-28): read each text once, ask many questions from the kept state.

"Reads 10M tokens" has meant finding one planted number (scripts/e41_long_needle.py). This test asks a ladder of
question kinds of long texts (evaluation/long_doc_qbuild.py: one fact asked in its own words, the same fact asked in
other words, several facts under one key, a value that changes, chains of two and three keys, a count, and two
questions about the natural text itself) with three reference points per question:
  floor    the clean read (the evidence removed from the text): what guessing and world knowledge give
  ceiling  the clean read, the evidence placed inside the last 2k tokens before the question: what the model does
           when nothing is far
  score    the planted read: the evidence 2-10M tokens back
Each text is read twice (clean, planted) with the cached decoder (nn/incremental.py: a streamed prefill, `mark`,
then per question `rollback` + `feed_window`, which writes the question window in one forward); each read is saved
to disk (`save_session`), so a second run reads nothing. Every question costs one window: the document's continuation
(the near text), the question and the answer, scored teacher-forced from the window's states. The gist kinds are
asked of the clean read and of another text's clean read (the swapped far past).

  build   texts -> question sets: DIR/<text>_<L>/{clean.npy, planted.npy, items.json, gist.json, meta.json}
  run     our model over sets: one JSON row per question (and per gist question) in --out
  parity  kept state against a fresh streamed read with the question at its end (and the yardstick: the fresh read
          with quarter-size chunks), per answer token and over every position of the question windows
  multirow  every question and its answer inside one row after the text, scored during one read (the 10M design),
          against the per-question answers of `run`

  uv run python evaluation/long_doc_questions.py build --texts TEXTS --ids commons_2026h2,... \\
      --lengths 524288,1040384 --tokenizer CK --out SETS
  uv run python evaluation/long_doc_questions.py run --checkpoint CK --sets SETS/commons_2026h2_524288 \\
      --partner SETS/lords_2026h2_524288 --sessions SESS --out rows.jsonl
The read settings default to the published model's past 256k: the length scale (q_norm x max(1, log L / log 262144)),
the carry (64), the fast read (nn.concept_tree.FAST_READ; --reference_read for the reference), windows of 65,536
with 8,192 of overlap, bf16 weights.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

# asking from a 4M kept state peaks at ~20 GB of a 24 GB card; without growable segments the allocator's
# fragmentation (3.2 GB reserved, unused) ran one 4M run out of memory. Set before torch is imported.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation import long_doc_qbuild as qb  # noqa: E402

READ_WINDOW, READ_OVERLAP = 65536, 8192


def log(*a) -> None:
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC]", *a, file=sys.stderr, flush=True)


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _peak_gb(reset: bool = False) -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    if reset:
        torch.cuda.reset_peak_memory_stats()
    return torch.cuda.max_memory_allocated() / 2 ** 30


def grid_start(k: int, window: int = READ_WINDOW, overlap: int = READ_OVERLAP) -> int:
    """The k-th window start of the streamed read (0, w, w + (w - o), ...): a row of this length ends a window."""
    return 0 if k == 0 else window + (k - 1) * (window - overlap)


def text_seed(base: int, text_id: str, L: int) -> int:
    return base + int(hashlib.sha256(f"{text_id}:{L}".encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- build
def joined_text(mix: Path, sources: list[str], need: int, eot: int, seed: int) -> np.ndarray:
    """The second kind of text: held-out documents of the training mix's sources joined (document marks dropped, as
    scripts/e41_long_needle.py joins them), in an order drawn from `seed`."""
    docs = []
    for s in sources:
        for f in sorted(mix.glob(f"{s}_val_*.bin")):
            tok = np.fromfile(f, dtype=np.uint16, offset=256 * 4)
            cuts = np.flatnonzero(tok == eot)
            docs += [d[d != eot] for d in np.split(tok, cuts) if (d != eot).sum() > 0]
    random.Random(seed).shuffle(docs)
    out, have = [], 0
    for d in docs:
        out.append(d)
        have += len(d)
        if have >= need:
            break
    if have < need:
        raise ValueError(f"the joined documents hold {have} tokens, {need} needed")
    return np.concatenate([np.asarray([eot], np.uint16)] + out)[:need]


def cmd_build(a) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    eot = tok.convert_tokens_to_ids("<|endoftext|>")

    def enc(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    ends = qb.sentence_ends(lambda ids: tok.decode(ids), len(tok))
    digit = np.asarray([any(ch.isdigit() for ch in tok.decode([t])) for t in range(len(tok))])
    reserve = 8192 + a.g_n * (a.g_ctx + a.g_cand) * 3 // 2 + 4 * a.g_cand + 1024
    out = Path(a.out)
    texts = []
    for tid in [x for x in a.ids.split(",") if x]:
        meta = json.loads((Path(a.texts) / f"{tid}.meta.json").read_text())
        texts.append((tid, np.load(Path(a.texts) / f"{tid}.npy", mmap_mode="r"), meta, True))
    for j in range(a.joined):
        texts.append((f"joined{j}", None, {"id": f"joined{j}", "kind": "joined held-out documents",
                                           "source": f"training mix held-out shards ({a.sources})"}, False))
    for L in [int(x) for x in a.lengths.split(",")]:
        for tid, ids, meta, natural in texts:
            d = out / f"{tid}_{L}"
            if (d / "meta.json").exists() and not a.force:
                continue
            seed = text_seed(a.seed, tid, L)
            items = qb.make_items(seed, a.n_per_kind, qb.KINDS)
            need = L + reserve
            if ids is None:
                clean = joined_text(Path(a.mix), a.sources.split(","), need, eot, seed)
            else:
                if len(ids) < need:
                    log(f"{tid}: {len(ids):,} tokens, {need:,} needed for L={L:,}: skipped")
                    continue
                clean = np.asarray(ids[:need], dtype=np.uint16)
            row, P = qb.plant(clean, L, items, enc, ends, a.near, seed)
            gist = qb.gist_cuts(clean, P, a.g_n, a.g_ctx, a.g_cand, seed) if natural and a.g_n else []
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "clean.npy", clean.astype(np.uint16))      # all L + reserve: the gist cuts reach its end
            np.save(d / "planted.npy", row.astype(np.uint16))
            rows = qb.as_json(items)
            for r in rows:
                r["a_mask"] = [int(digit[t]) for t in r["a_ids"]]
                r["farthest_back"] = int(L - min(r["ev_at"]))      # tokens from the farthest evidence to the text's end
                r["nearest_back"] = int(L - max(r["ev_at"]))
            (d / "items.json").write_text(json.dumps(rows))
            (d / "gist.json").write_text(json.dumps({"next": gist, "loss_ctx": 4096, "loss_from": P + 4096,
                                                     "loss_len": 4096}))
            m = {"text": tid, "length": L, "P": int(P), "near": a.near, "seed": seed, "n_per_kind": a.n_per_kind,
                 "planted_tokens": int(L - P), "natural": natural, "text_meta": {k: v for k, v in meta.items()
                                                                                 if k != "raw_files"},
                 "grid_start": L in {grid_start(k) for k in range(1, 400)},
                 "planted_sha256": hashlib.sha256(row.astype(np.uint16).tobytes()).hexdigest()}
            (d / "meta.json").write_text(json.dumps(m, indent=1))
            log(f"{tid} L={L:,}: P={P:,}, {len(items)} items, {L - P:,} planted tokens, {len(gist)} next-passage cuts")


# ---------------------------------------------------------------- the model
def load_model(ck: str, dtype: str, carry: int, q_scale_ref: int, length: int, fast: bool):
    """Our checkpoint with the release read settings past 256k: the length scale for a text of `length` tokens (on
    the fp32 weights, then cast), the carry, the fast read."""
    import torch

    import nn.concept_tree as ct
    from nn.perceiver_ar_lm import PerceiverARLM

    model = PerceiverARLM.from_pretrained(ck).eval()
    reader = model.layers[model.config.global_layer_index].attn
    f = max(1.0, math.log(length) / math.log(q_scale_ref)) if q_scale_ref > 0 else 1.0
    with torch.no_grad():
        reader.q_norm.weight.mul_(f)
    if carry:
        ct.set_tree_carry(model, carry)
    ct.set_fast_read(fast)
    model = model.to(torch.bfloat16 if dtype == "bf16" else torch.float32).cuda().eval()
    return model, f


class Session:
    """One read text in the cached decoder, marked; `ask` writes a window from the mark and returns the states of
    every window position."""

    def __init__(self, model, ids: np.ndarray, room: int, path: Path | None, window: int = READ_WINDOW,
                 overlap: int = READ_OVERLAP):
        import torch

        from nn.incremental import IncrementalDecoder

        self.m, self.overlap = model, overlap
        dev = next(model.parameters()).device
        L0 = int(len(ids))
        self.dec = IncrementalDecoder(model)
        _sync()
        _peak_gb(reset=True)
        t0 = time.time()
        if path is not None and path.exists():
            self.dec.load_session(str(path), room=room)
            self.loaded = True
        else:
            S = -(-(L0 + room) // 256) * 256
            buf = torch.zeros((1, S), dtype=torch.long, device=dev)
            buf[0, :L0] = torch.from_numpy(ids.astype(np.int64)).to(dev)
            doc = torch.full((1, S), -1, dtype=torch.long, device=dev)
            doc[:, :L0] = 0
            with torch.no_grad(), model.open_impl("list"):
                self.dec.prefill(buf, doc, L0, stream=(window, overlap))
            self.loaded = False
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                self.dec.save_session(str(path) + ".part")
                Path(str(path) + ".part").rename(path)
        _sync()
        self.read_s = time.time() - t0
        self.read_peak_gb = _peak_gb()
        self.mark = self.dec.mark()
        self.L0 = L0

    def ask(self, ids: list[int]):
        """Rollback to the mark, write `ids` as one window; the final-norm states of the window's positions [n, d]
        (position i predicts ids[i + 1])."""
        import torch

        dec, m = self.dec, self.m
        dec.rollback(self.mark)
        got = {}
        orig = m.hidden_states

        def hs(*args, **kw):
            h = orig(*args, **kw)
            got["h"] = h
            return h

        m.hidden_states = hs
        try:
            with torch.no_grad(), m.open_impl("list"):
                dec.feed_window(torch.tensor(ids, dtype=torch.long, device=dec.buf.device)[None], overlap=self.overlap)
        finally:
            del m.hidden_states
        t0 = int(self.mark["t"])
        lo = max(0, t0 - self.overlap)
        return got["h"][0, t0 - lo:t0 - lo + len(ids)]


def logits_of(model, h):
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        lg = F.linear(h.float(), model.lm_head.weight.float())
        cap = model.config.logit_softcap
        return cap * torch.tanh(lg / cap) if cap else lg


def score_answer(model, h, ids: list[int], n: int, mask: list[int] | None = None) -> dict:
    """Teacher-forced: the states before each of the last n tokens of `ids` predict them."""
    import torch

    tgt = torch.tensor(ids[-n:], device=h.device)
    lg = logits_of(model, h[len(ids) - n - 1:len(ids) - 1])
    lp = torch.log_softmax(lg, -1)
    pred = lg.argmax(-1)
    right = (pred == tgt).tolist()
    mask = mask if mask is not None else [1] * n
    vals = [r for r, k in zip(right, mask) if k]
    top2 = lg.topk(2, -1).values
    return {"right": [int(r) for r in right], "exact": int(all(right)), "value_right": int(all(vals)) if vals else 0,
            "value_tokens_right": int(sum(vals)), "value_tokens": len(vals),
            "logp": round(float(lp.gather(1, tgt[:, None]).sum()), 4), "pred": pred.tolist(),
            "gap": [round(float(x), 4) for x in (top2[:, 0] - top2[:, 1]).tolist()]}


def load_set(d: Path) -> dict:
    return {"dir": d, "meta": json.loads((d / "meta.json").read_text()),
            "clean": np.load(d / "clean.npy"), "planted": np.load(d / "planted.npy"),
            "items": json.loads((d / "items.json").read_text()), "gist": json.loads((d / "gist.json").read_text())}


def gist_rows(model, sess: Session, s: dict, ref: str, kinds: set) -> list[dict]:
    """g_next (four candidates, each a window from the mark) and g_loss of set `s`, asked of `sess`."""
    import torch

    out, clean, g = [], s["clean"], s["gist"]
    base = {"text": s["meta"]["text"], "length": s["meta"]["length"], "ref": ref, "session_of": sess.text_id}
    if "g_next" in kinds:
        for i, c in enumerate(g["next"]):
            ctx = clean[c["ctx_from"]:c["cut"]].tolist()
            t0 = time.time()
            lps = []
            for st in c["cands"]:
                cand = clean[st:st + c["cand_len"]].tolist()
                h = sess.ask(ctx + cand)
                lps.append(score_answer(model, h, ctx + cand, len(cand))["logp"])
            pick = int(np.argmax(lps))
            out.append({**base, "kind": "g_next", "qid": f"g_next-{i:03d}", "right": int(pick == c["right"]),
                        "logps": lps, "true": c["right"], "q_s": round(time.time() - t0, 2)})
    if "g_loss" in kinds:  # the scored 4,096 tokens after 4,096 of their own context, all in one window
        c0 = g["loss_from"] - g["loss_ctx"]
        ids = clean[c0:g["loss_from"] + g["loss_len"]].tolist()
        t0 = time.time()
        h = sess.ask(ids)
        lg = logits_of(model, h[g["loss_ctx"] - 1:-1])
        nll = torch.nn.functional.cross_entropy(lg, torch.tensor(ids[g["loss_ctx"]:], device=lg.device),
                                                reduction="none")
        out.append({**base, "kind": "g_loss", "qid": "g_loss", "nll": round(float(nll.mean()), 5),
                    "nll_last_half": round(float(nll[len(nll) // 2:].mean()), 5), "tokens": int(nll.numel()),
                    "q_s": round(time.time() - t0, 2)})
    return out


def gist_done(done: set, s: dict, ps: dict | None, kinds: set) -> bool:
    """True when a rerun already holds the gist rows of `s` (own) and of its partner (swapped): each set's
    last gist row (g_loss, else its last g_next) is in `done`."""
    def last(x: dict) -> str:
        return "g_loss" if "g_loss" in kinds else f"g_next-{len(x['gist']['next']) - 1:03d}"

    t, L = s["meta"]["text"], s["meta"]["length"]
    ok = (t, L, last(s), "own", t) in done
    if ps is not None:
        ok = ok and (ps["meta"]["text"], L, last(ps), "swapped", t) in done
    return ok


def cmd_run(a) -> None:
    import torch

    sets = [Path(x) for x in a.sets.split(",") if x]
    partner = Path(a.partner) if a.partner else None
    kinds = set(a.kinds.split(","))
    refs = a.refs.split(",")
    L = json.loads((sets[0] / "meta.json").read_text())["length"]
    model, f = load_model(a.checkpoint, a.dtype, a.carry, a.q_scale_log, L, not a.reference_read)
    log(f"model loaded: {a.dtype}, length scale x{f:.4f}, carry {a.carry}, fast read {not a.reference_read}")
    room = 8704  # the longest window (g_loss: 8,192) and a margin
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if outp.exists():
        for line in outp.read_text().splitlines():
            r = json.loads(line)
            done.add((r["text"], r["length"], r["qid"], r.get("ref", ""), r.get("session_of", "")))

    def emit(r: dict) -> None:
        with outp.open("a") as fh:
            fh.write(json.dumps(r) + "\n")

    sess_dir = Path(a.sessions) if a.sessions else None
    for sd in sets:
        s = load_set(sd)
        meta = s["meta"]
        if meta["length"] != L:
            raise SystemExit("one length per process (the length scale is set once)")
        items = [it for it in s["items"] if it["kind"] in kinds][:a.limit or None]
        P, near = meta["P"], meta["near"]
        tag = f"{meta['text']}_{L}_{a.dtype}{'' if not a.reference_read else '_ref'}"
        for phase in ("clean", "planted"):
            want = [r for r in refs if (r in ("floor", "ceiling")) == (phase == "clean")]
            gist_here = phase == "clean" and any(k in kinds for k in qb.GIST_KINDS) and not gist_done(
                done, s, load_set(partner) if partner is not None else None, kinds)
            want = [r for r in want if any((meta["text"], L, it["qid"], r, meta["text"]) not in done for it in items)]
            if not want and not gist_here:  # a rerun: nothing left for this phase, so no read
                continue
            ids = s["clean"][:P] if phase == "clean" else s["planted"]
            sess = Session(model, ids, room, sess_dir / f"{tag}_{phase}.pt" if sess_dir else None)
            sess.text_id = meta["text"]
            log(f"{meta['text']} L={L:,} {phase}: {'loaded' if sess.loaded else 'read'} in {sess.read_s:.1f} s, "
                f"peak {sess.read_peak_gb:.1f} GB")
            emit({"text": meta["text"], "length": L, "qid": f"read-{phase}", "kind": "read", "ref": phase,
                  "session_of": meta["text"], "read_s": round(sess.read_s, 2), "loaded": sess.loaded,
                  "peak_gb": round(sess.read_peak_gb, 2), "tokens": int(len(ids)), "dtype": a.dtype,
                  "fast_read": not a.reference_read, "length_scale": f, "carry": a.carry})
            _peak_gb(reset=True)
            for ref in want:
                for it in items:
                    key = (meta["text"], L, it["qid"], ref, meta["text"])
                    if key in done:
                        continue
                    w, n = qb.near_window(s["clean"], P, near, qb.Item(**{k: v for k, v in it.items()
                                                                          if k in qb.Item.__dataclass_fields__}),
                                          evidence=(ref == "ceiling"))
                    t0 = time.time()
                    h = sess.ask(w)
                    sc = score_answer(model, h, w, n, it["a_mask"])
                    _sync()
                    emit({"text": meta["text"], "length": L, "qid": it["qid"], "kind": it["kind"],
                          "depth": it["depth"], "ref": ref, "session_of": meta["text"],
                          "farthest_back": it["farthest_back"], "nearest_back": it["nearest_back"],
                          **sc, "q_s": round(time.time() - t0, 3), "window": len(w),
                          "peak_gb": round(_peak_gb(), 2)})
                log(f"{meta['text']} L={L:,} {ref}: {len(items)} questions done")
            if gist_here:
                for r in gist_rows(model, sess, s, "own", kinds):
                    emit(r)
                if partner is not None:
                    ps = load_set(partner)
                    for r in gist_rows(model, sess, ps, "swapped", kinds):
                        emit(r)
                log(f"{meta['text']} L={L:,}: gist questions done")
            del sess
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ---------------------------------------------------------------- parity: kept state against a fresh read
def fresh_states(model, row: np.ndarray, keep: int, window: int = READ_WINDOW, overlap: int = READ_OVERLAP):
    """A fresh streamed read of the whole row: the final-norm states of its last `keep` positions [keep, d]."""
    import torch

    x = torch.from_numpy(row.astype(np.int64)).to(next(model.parameters()).device)[None]
    with torch.no_grad(), model.open_impl("list"):
        return model.hidden_states_streamed(x, window=window, overlap=overlap, keep_last=keep)[0]


def compare(model, ha, hb, ids: list[int]) -> dict:
    """Next-token agreement of two state runs over the same window positions (each predicts ids[i + 1])."""
    import torch

    la, lb = logits_of(model, ha[:-1]), logits_of(model, hb[:-1])
    pa, pb = la.argmax(-1), lb.argmax(-1)
    diff = (la - lb).abs()
    top2 = la.topk(2, -1).values
    gap = (top2[:, 0] - top2[:, 1])[pa != pb]
    per = diff.max(-1).values
    return {"positions": int(pa.numel()), "same": int((pa == pb).sum()), "max_logit_diff": round(float(diff.max()), 4),
            "worst_position": int(per.argmax()), "positions_over_0.01": int((per > 0.01).sum()),
            "over_0.01_at": (per > 0.01).nonzero().flatten()[:20].tolist(),
            "mean_logit_diff": round(float(diff.mean()), 5),
            "median_gap_where_differ": round(float(gap.median()), 4) if gap.numel() else None}


def cmd_parity(a) -> None:
    import torch

    import nn.concept_tree as ct

    s = load_set(Path(a.set))
    meta = s["meta"]
    L, P, near = meta["length"], meta["P"], meta["near"]
    if not meta["grid_start"]:
        log("warning: the text length is not a window start of the streamed read; the fresh read cuts it otherwise")
    model, f = load_model(a.checkpoint, a.dtype, a.carry, a.q_scale_log, L, not a.reference_read)
    rng = random.Random(5)
    by_kind: dict = {}
    for it in s["items"]:
        by_kind.setdefault(it["kind"], []).append(it)
    chosen = [x for k in qb.KINDS if k in by_kind for x in rng.sample(by_kind[k], min(a.per_kind, len(by_kind[k])))]
    chosen = chosen[:a.max_items or None]
    sess = Session(model, s["planted"], 8192, None)
    log(f"kept read {sess.read_s:.1f} s")
    outp = Path(a.out)
    small = ct.chunk_max(torch.device("cuda")) >> 2
    for it in chosen:
        w, n = qb.near_window(s["clean"], P, near, qb.Item(**{k: v for k, v in it.items()
                                                             if k in qb.Item.__dataclass_fields__}), evidence=False)
        hk = sess.ask(w).clone()
        row = np.concatenate([s["planted"], np.asarray(w, dtype=np.uint16)])
        t0 = time.time()
        hf = fresh_states(model, row, len(w))
        fresh_s = time.time() - t0
        r = {"qid": it["qid"], "kind": it["kind"], "dtype": a.dtype, "length": L, "fresh_s": round(fresh_s, 1),
             "fast_read": not a.reference_read, "answer_kept": score_answer(model, hk, w, n, it["a_mask"]),
             "answer_fresh": score_answer(model, hf, w, n, it["a_mask"]),
             "window_kept_vs_fresh": compare(model, hf, hk, w),
             "max_state_diff": round(float((hk.float() - hf.float()).abs().max()), 6)}
        if not a.no_yardstick:
            with ct.read_settings({"CHUNK_MAX": small}):
                hy = fresh_states(model, row, len(w))
            r["answer_yardstick"] = score_answer(model, hy, w, n, it["a_mask"])
            r["window_yardstick"] = compare(model, hf, hy, w)
        with outp.open("a") as fh:
            fh.write(json.dumps(r) + "\n")
        log(f"{it['qid']}: kept/fresh answer tokens same "
            f"{sum(int(x == y) for x, y in zip(r['answer_kept']['pred'], r['answer_fresh']['pred']))}/{n}, window "
            f"{r['window_kept_vs_fresh']['same']}/{r['window_kept_vs_fresh']['positions']}, max state diff "
            f"{r['max_state_diff']} (yardstick {r.get('window_yardstick', {}).get('same')})")


# ---------------------------------------------------------------- every question inside one row (the 10M design)
def multirow_layout(s: dict, ref: str, items: list[dict], seed: int) -> tuple[list[int], list[tuple]]:
    """After the read part: the near text once, then each question and its answer in turn (the ceiling: each item's
    evidence right before its question). Returns (the tokens after the read part, [(qid, start, n, mask)] with the
    start of each answer in those tokens)."""
    order = list(items)
    random.Random(seed).shuffle(order)
    P, near = s["meta"]["P"], s["meta"]["near"]
    tail = s["clean"][P:P + near].tolist()
    spans = []
    for it in order:
        if ref == "ceiling":
            for e in it["ev_ids"]:
                tail += e
        tail += it["q_ids"]
        spans.append((it["qid"], len(tail), len(it["a_ids"]), it["a_mask"]))
        tail += it["a_ids"]
    return tail, spans


def cmd_multirow(a) -> None:
    s = load_set(Path(a.set))
    meta = s["meta"]
    L, P = meta["length"], meta["P"]
    model, f = load_model(a.checkpoint, a.dtype, a.carry, a.q_scale_log, L, not a.reference_read)
    items = [it for it in s["items"] if it["kind"] in set(a.kinds.split(","))]
    outp = Path(a.out)
    done = set()  # a rerun skips the reference points whose rows (this read window) are all written
    if outp.exists():
        for line in outp.read_text().splitlines():
            r = json.loads(line)
            done.add((r["text"], r["length"], r["ref"], r.get("read_window", READ_WINDOW), r["qid"]))
    for ref in a.refs.split(","):
        tail, spans = multirow_layout(s, ref, items, meta["seed"])
        if all((meta["text"], L, ref, a.read_window, qid) in done for qid, *_ in spans):
            log(f"{meta['text']} L={L:,} {ref}: rows already written, skipped")
            continue
        head = s["planted"] if ref == "score" else s["clean"][:P]
        row = np.concatenate([head, np.asarray(tail, dtype=np.uint16)])
        t0 = time.time()
        _peak_gb(reset=True)
        h = fresh_states(model, row, len(tail), window=a.read_window)
        _sync()
        read_s, peak = time.time() - t0, _peak_gb()
        for qid, st, n, mask in spans:
            ids = tail[:st + n]
            sc = score_answer(model, h[:st + n], ids, n, mask)
            with outp.open("a") as fh:
                fh.write(json.dumps({"text": meta["text"], "length": L, "qid": qid, "kind": qid.rsplit("-", 1)[0],
                                     "ref": ref, "layout": "multirow", **sc, "row_read_s": round(read_s, 1),
                                     "row_peak_gb": round(peak, 2), "tail_tokens": len(tail),
                                     "read_window": a.read_window}) + "\n")
        log(f"{meta['text']} L={L:,} {ref}: one row of {len(row):,} tokens, {len(spans)} questions, {read_s:.0f} s, "
            f"peak {peak:.1f} GB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--texts", default="", help="folder of <id>.npy + <id>.meta.json (scripts/build_long_doc_texts.py)")
    b.add_argument("--ids", default="")
    b.add_argument("--joined", type=int, default=0, help="also N texts of joined held-out documents (--mix)")
    b.add_argument("--mix", default="", help="a built mix folder with <source>_val_*.bin")
    b.add_argument("--sources", default="books,arxiv,doab,usgpo,hansard")
    b.add_argument("--lengths", required=True)
    b.add_argument("--tokenizer", required=True)
    b.add_argument("--n_per_kind", type=int, default=40)
    b.add_argument("--near", type=int, default=1536)
    b.add_argument("--g_n", type=int, default=40)
    b.add_argument("--g_ctx", type=int, default=2048, help="own context before a cut (longer than the local reach)")
    b.add_argument("--g_cand", type=int, default=64)
    b.add_argument("--seed", type=int, default=20261228)
    b.add_argument("--force", action="store_true")
    b.add_argument("--out", required=True)
    for name in ("run", "parity", "multirow"):
        p = sub.add_parser(name)
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
        p.add_argument("--carry", type=int, default=64)
        p.add_argument("--q_scale_log", type=int, default=262144)
        p.add_argument("--reference_read", action="store_true", help="the reference read instead of FAST_READ")
        p.add_argument("--out", required=True)
    r = sub.choices["run"]
    r.add_argument("--sets", required=True, help="comma-separated set folders of one length")
    r.add_argument("--partner", default="", help="a set of another text at the same length: its gist questions are "
                                                "also asked of these reads (the swapped far past)")
    r.add_argument("--kinds", default=",".join(qb.KINDS + qb.GIST_KINDS))
    r.add_argument("--refs", default="floor,ceiling,score")
    r.add_argument("--sessions", default="", help="folder for the read sessions (saved, and loaded when present)")
    r.add_argument("--limit", type=int, default=0, help="first N items only (a smoke test)")
    p = sub.choices["parity"]
    p.add_argument("--set", required=True)
    p.add_argument("--per_kind", type=int, default=2)
    p.add_argument("--max_items", type=int, default=0)
    p.add_argument("--no_yardstick", action="store_true", help="skip the quarter-chunk read (fp32: exact is the bar)")
    m = sub.choices["multirow"]
    m.add_argument("--set", required=True)
    m.add_argument("--kinds", default=",".join(qb.KINDS))
    m.add_argument("--refs", default="score,floor")
    m.add_argument("--read_window", type=int, default=READ_WINDOW,
                   help="tokens per streamed read window (overlap 8,192); smaller needs less card memory")
    a = ap.parse_args()
    {"build": cmd_build, "run": cmd_run, "parity": cmd_parity, "multirow": cmd_multirow}[a.cmd](a)


if __name__ == "__main__":
    main()
