"""Chains written step by step (2026-12-30): does a chain of facts far back work when the model writes each link?

The long-document question test (evaluation/long_doc_questions.py) asks a chain in one question ("Start at box K1
and follow the clues. The number at the end of the trail that starts at box K1 is"). The second link is keyed by a
name the question never says, and concept-tree-490m-126.9bt scores 0 % on chains 512k-2M tokens back while it finds
61-74 % of single facts there. Here the answer is written out, one sentence per link, in the planted evidence's own
words:

  "\\nStart at box K1 and follow the clues. The clue in box K1 points to box K2. The clue in box K2 points to box K3.
   Box K3 contains the number V"

The model's parts are each name after "points to box" (with its full stop) and the value; the rest is a fixed
scaffold, which supplies the step sentences and the number of links (training would have to teach the model to write
them itself). Scored teacher-forced: a chain is right when every token of every model part is the argmax, which is
exactly when greedy decoding with the scaffold writes the true chain. Each step's own score is "right given the true
earlier steps". The value part uses the test's own answer tokens and mask.

Arms per item: `steps` at the test's reference points (floor: the evidence removed; ceiling: the evidence in the last
2k tokens; score: the evidence far back) and `direct` (the test's own question) at score, which must reproduce the
test's rows. The reads are the test's saved sessions (--sessions), so nothing is read again.

  uv run python evaluation/long_doc_chain_steps.py --checkpoint CK --sets SETS/commons_2026h2_524288,... \\
      --sessions SESS --out rows.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation import long_doc_qbuild as qb  # noqa: E402
from evaluation import long_doc_questions as ldq  # noqa: E402

CHAIN_KINDS = ("e_chain2", "e_chain3")


def chain_of(it: dict) -> tuple[list[str], str]:
    """The keys in chain order and the value (the builder stores the value first, then the keys after the first)."""
    return [it["key"]] + list(it["values"][1:]), it["values"][0]


def steps_window(near: list[int], it: dict, enc: Callable[[str], list[int]]) -> tuple[list[int], list[dict], bool]:
    """The near text, then the chain written step by step. Returns (ids, the model's parts as {part, start, n, mask},
    whether every link sentence tokenizes exactly as its planted evidence)."""
    ks, _ = chain_of(it)
    ids, parts = list(near), []
    ids += enc(f"\nStart at box {ks[0]} and follow the clues.")
    same = True
    planted = {tuple(e) for e in it["ev_ids"]}
    for j in range(len(ks) - 1):
        head, name = enc(f" The clue in box {ks[j]} points to box"), enc(f" {ks[j + 1]}.")
        same &= tuple(head + name) in planted
        ids += head
        parts.append({"part": f"link{j + 1}", "start": len(ids), "n": len(name), "mask": [1] * len(name)})
        ids += name
    ids += enc(f" Box {ks[-1]} contains the number")
    parts.append({"part": "value", "start": len(ids), "n": len(it["a_ids"]), "mask": list(it["a_mask"])})
    ids += list(it["a_ids"])
    return ids, parts, bool(same)


def score_parts(model, h, ids: list[int], parts: list[dict]) -> list[dict]:
    """Teacher-forced: the state before each token of a part predicts it."""
    import torch

    out = []
    for p in parts:
        s, n = p["start"], p["n"]
        lg = ldq.logits_of(model, h[s - 1:s - 1 + n])
        tgt = torch.tensor(ids[s:s + n], device=h.device)
        right = (lg.argmax(-1) == tgt).tolist()
        vals = [r for r, k in zip(right, p["mask"]) if k]
        lp = torch.log_softmax(lg, -1).gather(1, tgt[:, None]).sum()
        out.append({"part": p["part"], "right": int(all(vals)), "tokens_right": int(sum(vals)), "tokens": len(vals),
                    "logp": round(float(lp), 4)})
    return out


def main() -> None:
    import torch
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", default="", help="default: the checkpoint folder")
    ap.add_argument("--sets", required=True, help="comma-separated set folders of one length")
    ap.add_argument("--sessions", required=True, help="the question test's saved reads")
    ap.add_argument("--kinds", default=",".join(CHAIN_KINDS))
    ap.add_argument("--refs", default="floor,ceiling,score")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--carry", type=int, default=64)
    ap.add_argument("--q_scale_log", type=int, default=262144)
    ap.add_argument("--limit", type=int, default=0, help="first N items of each kind (a smoke test)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.checkpoint)

    def enc(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    sets = [Path(x) for x in a.sets.split(",") if x]
    L = json.loads((sets[0] / "meta.json").read_text())["length"]
    model, f = ldq.load_model(a.checkpoint, a.dtype, a.carry, a.q_scale_log, L, True)
    ldq.log(f"model loaded: {a.dtype}, length scale x{f:.4f}, carry {a.carry}")
    kinds, refs = a.kinds.split(","), a.refs.split(",")
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if outp.exists():
        for line in outp.read_text().splitlines():
            r = json.loads(line)
            done.add((r["text"], r["length"], r["qid"], r["arm"], r["ref"]))

    def emit(r: dict) -> None:
        with outp.open("a") as fh:
            fh.write(json.dumps(r) + "\n")

    for sd in sets:
        s = ldq.load_set(sd)
        meta = s["meta"]
        if meta["length"] != L:
            raise SystemExit("one length per process (the length scale is set once)")
        P, near_len, text = meta["P"], meta["near"], meta["text"]
        items = [it for k in kinds for it in [x for x in s["items"] if x["kind"] == k][:a.limit or None]]
        tag = f"{text}_{L}_{a.dtype}"
        for phase in ("clean", "planted"):
            want = [r for r in refs if (r in ("floor", "ceiling")) == (phase == "clean")]
            jobs = [(it, "steps", r) for r in want for it in items]
            if phase == "planted":
                jobs += [(it, "direct", "score") for it in items]
            jobs = [j for j in jobs if (text, L, j[0]["qid"], j[1], j[2]) not in done]
            if not jobs:
                continue
            path = Path(a.sessions) / f"{tag}_{phase}.pt"
            if not path.exists():
                raise SystemExit(f"no saved read {path}: run the question test first")
            ids = s["clean"][:P] if phase == "clean" else s["planted"]
            sess = ldq.Session(model, ids, 8704, path)
            ldq.log(f"{text} L={L:,} {phase}: loaded in {sess.read_s:.1f} s")
            for it, arm, ref in jobs:
                item = qb.Item(**{k: v for k, v in it.items() if k in qb.Item.__dataclass_fields__})
                w, n = qb.near_window(s["clean"], P, near_len, item, evidence=(ref == "ceiling"))
                t0 = time.time()
                if arm == "direct":
                    h = sess.ask(w)
                    sc = ldq.score_answer(model, h, w, n, it["a_mask"])
                    parts, chain, same = [{"part": "value", "right": sc["value_right"], "logp": sc["logp"]}], \
                        sc["value_right"], True
                else:
                    near = w[:len(w) - len(it["q_ids"]) - len(it["a_ids"])]
                    ids_w, spans, same = steps_window(near, it, enc)
                    h = sess.ask(ids_w)
                    parts = score_parts(model, h, ids_w, spans)
                    chain = int(all(p["right"] for p in parts))
                ldq._sync()
                emit({"text": text, "length": L, "qid": it["qid"], "kind": it["kind"], "depth": it["depth"],
                      "arm": arm, "ref": ref, "farthest_back": it["farthest_back"],
                      "nearest_back": it["nearest_back"], "chain_right": chain, "parts": parts,
                      "split_same_as_planted": same, "q_s": round(time.time() - t0, 3)})
            ldq.log(f"{text} L={L:,} {phase}: {len(jobs)} rows")
            del sess
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
