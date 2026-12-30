"""Chains in the model's own written steps (2026-12-31): the E42c success mark S3, greedy, scored on the final value.

The long-document question test (evaluation/long_doc_questions.py) asks a chain in one question and scores the
number it forces after "... is". evaluation/long_doc_chain_steps.py writes the steps for the model (a fixed scaffold,
teacher-forced). Here the model writes them itself: the question test's chain question is cut before its answer stem

  "\\nStart at box K1 and follow the clues."

and the model decodes greedily from there (at most --new tokens; it stops at a new line, the end token, or once it
has written "answer is <number>" and a token after it). E42c's training rows answer a chain by restating each link
and ending "So the answer is V." in other wordings (scripts/build_far_recall_rows.py, CHAIN_FAMILIES): this test's
box-and-clue wording is never trained on.

Scores per item: `value_right` the final number (after the last "answer is", else the last number written) equals
the planted value; `any_value` the value appears anywhere; `links_right` every planted name after the first is
written, in order. References: `score` (the planted text's saved read, the evidence far back) and `ceiling` (the
clean read, the evidence in the near window); `floor` (the clean read, no evidence) shows what is written without it.
The reads are the question test's saved sessions (--sessions), so nothing is read again.

  uv run python evaluation/long_doc_written_chains.py --checkpoint CK --sets SETS/commons_2026h2_524288,... \\
      --sessions SESS --out rows.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation import long_doc_qbuild as qb  # noqa: E402
from evaluation import long_doc_questions as ldq  # noqa: E402

CHAIN_KINDS = ("e_chain2", "e_chain3")
STEM = " The number at the end of the trail"
_DONE = re.compile(r"answer is\s*(\d+)\D")
_NUM = re.compile(r"\d+")


def question_only(it: dict) -> str:
    """The chain question without its answer stem: '\\nStart at box K1 and follow the clues.'"""
    q = it["question"]
    if STEM not in q:
        raise ValueError(f"not a chain question of the test: {q!r}")
    return q[:q.index(STEM)]


def finished(text: str) -> bool:
    """Stop decoding: a new line after some text, or 'answer is <number>' followed by any other character."""
    return ("\n" in text.lstrip("\n") and text.strip() != "") or _DONE.search(text) is not None


def final_value(text: str) -> str | None:
    """The number after the last 'answer is', else the last number written."""
    m = list(re.finditer(r"answer is\s*(\d+)", text))
    if m:
        return m[-1].group(1)
    nums = _NUM.findall(text)
    return nums[-1] if nums else None


def links_in_order(text: str, names: list[str]) -> bool:
    """Every name written as a whole word, each after the previous one."""
    at = 0
    for n in names:
        m = re.compile(rf"\b{re.escape(n)}\b").search(text, at)
        if m is None:
            return False
        at = m.end()
    return True


def score(text: str, value: str, names: list[str]) -> dict:
    return {"value_right": int(final_value(text) == value), "any_value": int(value in _NUM.findall(text)),
            "links_right": int(links_in_order(text, names))}


def write_answer(model, sess, prompt: list[int], new: int, eos: int, decode) -> tuple[list[int], str]:
    """Greedy decoding after the saved read: the prompt in one forward from the mark, then a step per token."""
    import torch

    dec = sess.dec
    dec.rollback(sess.mark)
    out: list[int] = []
    text = ""
    with torch.no_grad(), model.open_impl("list"):
        h = dec.feed_window(torch.tensor(prompt, dtype=torch.long, device=dec.buf.device)[None],
                            overlap=sess.overlap)
        for _ in range(new):
            nxt = int(dec._logits(h).argmax(-1)[0])
            if nxt == eos:
                break
            out.append(nxt)
            text = decode(out)
            if finished(text):
                break
            h = dec.step(torch.tensor([nxt], dtype=torch.long, device=dec.buf.device))
    return out, text


def main() -> None:
    import torch
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", default="", help="default: the checkpoint folder")
    ap.add_argument("--sets", required=True, help="comma-separated set folders of one length")
    ap.add_argument("--sessions", required=True, help="the question test's saved reads")
    ap.add_argument("--kinds", default=",".join(CHAIN_KINDS))
    ap.add_argument("--refs", default="ceiling,score")
    ap.add_argument("--new", type=int, default=96, help="most tokens written per answer")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--carry", type=int, default=64)
    ap.add_argument("--q_scale_log", type=int, default=262144)
    ap.add_argument("--limit", type=int, default=0, help="first N items of each kind (a smoke test)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.checkpoint)

    def enc(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    def decode(ids: list[int]) -> str:
        return tok.decode(ids, skip_special_tokens=False)

    eos = tok.eos_token_id if tok.eos_token_id is not None else -1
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
            done.add((r["text"], r["length"], r["qid"], r["ref"]))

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
            jobs = [(it, r) for r in want for it in items if (text, L, it["qid"], r) not in done]
            if not jobs:
                continue
            path = Path(a.sessions) / f"{tag}_{phase}.pt"
            if not path.exists():
                raise SystemExit(f"no saved read {path}: run the question test first")
            ids = s["clean"][:P] if phase == "clean" else s["planted"]
            sess = ldq.Session(model, ids, 8704, path)
            ldq.log(f"{text} L={L:,} {phase}: loaded in {sess.read_s:.1f} s")
            for it, ref in jobs:
                item = qb.Item(**{k: v for k, v in it.items() if k in qb.Item.__dataclass_fields__})
                w, n = qb.near_window(s["clean"], P, near_len, item, evidence=(ref == "ceiling"))
                near = w[:len(w) - len(item.q_ids) - n]
                value, names = it["values"][0], list(it["values"][1:])
                t0 = time.time()
                out, gen = write_answer(model, sess, near + enc(question_only(it)), a.new, eos, decode)
                ldq._sync()
                emit({"text": text, "length": L, "qid": it["qid"], "kind": it["kind"], "depth": it["depth"],
                      "ref": ref, "farthest_back": it["farthest_back"], "nearest_back": it["nearest_back"],
                      "value": value, "names": names, "written": gen, "tokens": len(out),
                      **score(gen, value, names), "q_s": round(time.time() - t0, 3)})
            ldq.log(f"{text} L={L:,} {phase}: {len(jobs)} answers written")
            del sess
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
