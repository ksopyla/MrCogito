"""Opponents at the same length for the long-document questions (evaluation/long_doc_questions.py, 2026-12-28).

An outside causal LM of our size (default SmolLM2-135M, which shares our tokenizer; any Hugging Face model works,
the text is then re-tokenized, as scripts/e41_long_needle_hf.py does) answers the same questions two ways:
  last     it sees only its last window (8,192 tokens for SmolLM2) before the answer: the end of the text, the near
           text, the question. A full-attention model that reads the text window by window holds nothing else.
  bm25     the same model given the passages a plain word-match search (Okapi BM25 over 128-token passages of the
           text, the question as the query) ranks highest, in text order, as many as fit its window beside the near
           text and the question: the honest rival at 10M, since search costs nothing per token of text.
  bm25top4 the usual retrieval setup: only the 4 best passages (512 tokens), placed after the near text, right
           before the question, the best last (the layout most generous to search). Filling
           the window (bm25) also brings in every planted line that shares the question's template words (38 of
           the 40 "special magic number" lines for a literal question at 512k): the right passage ranks first,
           and the reader must then pick it among look-alikes. --top sets the 4.
Each with the three reference points of our model (floor: the clean text; ceiling: the evidence in the near text;
score: the planted text), scored teacher-forced in the opponent's own tokens. The gist kinds (g_next, g_loss) are
asked with the last window only (search has no query for them): the contiguous tokens before each passage, all of
them the document's own; a swapped far past is out of its reach.
Runs without our model code (numpy, torch, transformers).

  python evaluation/long_doc_opponents.py --model HuggingFaceTB/SmolLM2-135M --sets SETS/a_524288,SETS/b_524288 \\
      --smol_tokenizer CK --out opp.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch, as in the runner
import torch  # noqa: E402

STOP = set("""a an the and or of to in on at by for from with as is are was were be been being it its this that these
those which who whom what when where why how there here i you he she we they them his her our your their my me us do does
did not no so if then than but into out over under up down about after before again further once all any both each few
more most other some such only own same too very can will just should now""".split())


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    """Okapi BM25 (k1 1.2, b 0.75) over passages."""

    def __init__(self, passages: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.post: dict = defaultdict(list)
        self.dl = np.zeros(len(passages))
        for i, p in enumerate(passages):
            ws = words(p)
            self.dl[i] = len(ws)
            for w, tf in Counter(ws).items():
                self.post[w].append((i, tf))
        self.avg = float(self.dl.mean()) if len(passages) else 1.0
        self.n = len(passages)

    def top(self, query: str, k: int) -> list[int]:
        sc = np.zeros(self.n)
        for w in set(words(query)):
            post = self.post.get(w)
            if not post:
                continue
            idf = math.log(1 + (self.n - len(post) + 0.5) / (len(post) + 0.5))
            idx = np.fromiter((i for i, _ in post), dtype=np.int64, count=len(post))
            tf = np.fromiter((t for _, t in post), dtype=np.float64, count=len(post))
            sc[idx] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.dl[idx] / self.avg))
        k = min(k, self.n)
        best = np.argpartition(-sc, k - 1)[:k]
        return [int(i) for i in best[np.argsort(-sc[best])] if sc[i] > 0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--smol_tokenizer", required=True, help="the SmolLM2 tokenizer the sets are in (our checkpoint)")
    ap.add_argument("--sets", required=True, help="comma-separated set folders (evaluation/long_doc_questions.py build)")
    ap.add_argument("--window", type=int, default=0, help="tokens the model may see (0: its max_position_embeddings)")
    ap.add_argument("--passage", type=int, default=128)
    ap.add_argument("--modes", default="last,bm25,bm25top", help="bm25top: the --top best passages only")
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--refs", default="floor,ceiling,score")
    ap.add_argument("--gist", action="store_true", help="also the gist kinds (its last window)")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from evaluation import long_doc_qbuild as qb

    smol = AutoTokenizer.from_pretrained(a.smol_tokenizer)
    tok = AutoTokenizer.from_pretrained(a.model, token=False)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype), token=False).to(a.device).eval()
    W = a.window or int(getattr(model.config, "max_position_embeddings", 8192))
    same = tok.get_vocab() == smol.get_vocab()

    def ids_of(smol_ids) -> list[int]:
        """Our token ids as the opponent's: the same when it shares the tokenizer, else the text re-encoded."""
        smol_ids = [int(x) for x in smol_ids]
        return smol_ids if same else tok(smol.decode(smol_ids), add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def states_logits(ctx: list[int], tail: list[int]):
        ids = torch.tensor(ctx + tail, device=a.device)[None]
        out = model(input_ids=ids, logits_to_keep=len(tail) + 1)
        return out.logits[0].float()                          # predicts tail[i] at row i (row 0: from ctx's end)

    def score(ctx: list[int], ans: list[int], mask: list[int]) -> dict:
        lg = states_logits(ctx, ans)[:-1]
        pred = lg.argmax(-1).tolist()
        right = [int(p == t) for p, t in zip(pred, ans)]
        vals = [r for r, m in zip(right, mask) if m]
        lp = torch.log_softmax(lg, -1)[torch.arange(len(ans)), torch.tensor(ans, device=lg.device)].sum()
        return {"right": right, "exact": int(all(right)), "value_right": int(all(vals)) if vals else 0,
                "value_tokens_right": int(sum(vals)), "value_tokens": len(vals), "logp": round(float(lp), 4)}

    sets = [Path(x) for x in a.sets.split(",") if x]
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    loaded = {}

    def get(d: Path) -> dict:
        if d not in loaded:
            loaded[d] = {"meta": json.loads((d / "meta.json").read_text()), "clean": np.load(d / "clean.npy"),
                         "planted": np.load(d / "planted.npy"), "items": json.loads((d / "items.json").read_text()),
                         "gist": json.loads((d / "gist.json").read_text())}
        return loaded[d]

    for si, d in enumerate(sets):
        s = get(d)
        meta = s["meta"]
        L, P, near_len = meta["length"], meta["P"], meta["near"]
        heads = {"floor": s["clean"][:P], "ceiling": s["clean"][:P], "score": s["planted"]}
        index = {}
        if "bm25" in a.modes:
            t0 = time.time()
            for name, row in (("clean", s["clean"][:P]), ("planted", s["planted"])):
                cut = [row[i:i + a.passage] for i in range(0, len(row), a.passage)]
                index[name] = (cut, BM25([smol.decode(c.tolist()) for c in cut]))
            print(f"{meta['text']} L={L:,}: BM25 over {len(index['planted'][0]):,} passages in {time.time() - t0:.0f} s",
                  file=sys.stderr, flush=True)
        items = s["items"][:a.limit or None]
        rows = []
        for it in items:
            item = qb.Item(**{k: v for k, v in it.items() if k in qb.Item.__dataclass_fields__})
            question_text = it["question"]
            for ref in a.refs.split(","):
                w, n = qb.near_window(s["clean"], P, near_len, item, evidence=(ref == "ceiling"))
                near_q = ids_of(w[:-n])
                ans = ids_of(w[-n:])
                mask = [int(any(ch.isdigit() for ch in tok.decode([t]))) for t in ans]
                for mode in a.modes.split(","):
                    t0 = time.time()
                    name = f"bm25top{a.top}" if mode == "bm25top" else mode
                    room = W - len(near_q) - len(ans) - 1
                    if mode == "last":
                        head = heads[ref]
                        ctx = ids_of(head[-room:]) if same else ids_of(head[-2 * room:])
                        ctx = ctx[-room:] + near_q
                    else:
                        cut, bm = index["planted" if ref == "score" else "clean"]
                        picked, used = [], 0
                        for i in bm.top(question_text, a.top if mode == "bm25top" else 4 * room // a.passage + 8):
                            if used + len(cut[i]) > room:
                                break
                            picked.append(i)
                            used += len(cut[i])
                        ctx = []
                        # bm25: in text order, before the near text; bm25top: by rank, the best last, between the
                        # near text and the question
                        for i in (picked[::-1] if mode == "bm25top" else sorted(picked)):
                            ctx += ids_of(cut[i])
                        if mode == "bm25top":
                            nq = len(ids_of(it["q_ids"]))
                            ctx = near_q[:-nq] + ctx[-room:] + near_q[-nq:]
                        else:
                            ctx = ctx[-room:] + near_q
                        found = sum(1 for at, ev in zip(it["ev_at"], it["ev_ids"])
                                    if any(i * a.passage <= at < (i + 1) * a.passage for i in picked)) \
                            if ref == "score" else None
                    sc = score(ctx, ans, mask)
                    r = {"text": meta["text"], "length": L, "qid": it["qid"], "kind": it["kind"], "depth": it["depth"],
                         "ref": ref, "model": a.model, "mode": name, "seen": len(ctx) + len(ans), **sc,
                         "q_s": round(time.time() - t0, 3)}
                    if mode != "last" and ref == "score":
                        r["evidence_retrieved"] = found
                        r["evidence_total"] = len(it["ev_ids"])
                    rows.append(r)
        if a.gist and meta["natural"]:
            # its last window, contiguous, before each scored token: everything older is out of its reach, so a
            # swapped far past would change nothing (one row each, ref "own")
            g = s["gist"]
            tgt = ids_of(s["clean"][g["loss_from"]:g["loss_from"] + g["loss_len"]])
            room = W - len(tgt) - 1
            ctx = ids_of(s["clean"][max(0, g["loss_from"] - room):g["loss_from"]])[-room:]
            lg = states_logits(ctx, tgt)[:-1]
            nll = torch.nn.functional.cross_entropy(lg, torch.tensor(tgt, device=lg.device), reduction="none")
            rows.append({"text": meta["text"], "length": L, "qid": "g_loss", "kind": "g_loss", "ref": "own",
                         "model": a.model, "mode": "last", "nll": round(float(nll.mean()), 5),
                         "nll_last_half": round(float(nll[len(nll) // 2:].mean()), 5), "seen": len(ctx) + len(tgt)})
            for i, c in enumerate(g["next"]):
                lps = []
                for st in c["cands"]:
                    cand = ids_of(s["clean"][st:st + c["cand_len"]])
                    room = W - len(cand) - 1
                    cx = ids_of(s["clean"][max(0, c["cut"] - room):c["cut"]])[-room:]
                    lg = states_logits(cx, cand)[:-1]
                    lps.append(float(torch.log_softmax(lg, -1)[torch.arange(len(cand)),
                                                                 torch.tensor(cand, device=lg.device)].sum()))
                rows.append({"text": meta["text"], "length": L, "qid": f"g_next-{i:03d}", "kind": "g_next",
                             "ref": "own", "model": a.model, "mode": "last",
                             "right": int(int(np.argmax(lps)) == c["right"])})
        with outp.open("a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(f"{meta['text']} L={L:,}: {len(rows)} rows", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
