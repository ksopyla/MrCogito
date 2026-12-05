"""Does the model keep track of facts that change? Score a state set's held-out rows (E41, 2026-12-06).

The rows are scripts/build_reasoning_rows.py state rows (state_16k / state_64k / state_128k): a book span with a small
invented cast moving between towns and passing objects, the events in time order through the span, and at the end
`Question: ...\\nAnswer: <name>` blocks about the final state. Their val shard comes from books that no training row
reads. For every answer: is the model's most likely next token, right after `Answer:`, the answer's first token
(first-token accuracy), and its probability; per question kind (person / holder / object / before, matched from the
question's wording) and per memory mode of evaluation/long_context_use.py:
  on       the model as trained
  sumonly  nothing opened: every old concept read as its summary (what the summaries carry)
  off      sinks and the 512-token window only (the answer's facts are out of reach: the floor)
A row is read once per mode, as one document; the question block's earlier answers are in the context of later
questions (as in training). Floor: about one in eight (four to ten towns or people in a row).

Usage (one GPU):
  uv run python evaluation/state_rows_eval.py --checkpoint <folder> --rows Cache/e41/state_rows \\
      --set state_128k --limit 32 --modes on,sumonly,off --out results.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

HEADER_INTS = 256


def read_rows(rows_dir: str, name: str, seq_len: int, limit: int) -> list[np.ndarray]:
    out = []
    for f in sorted(glob.glob(f"{rows_dir}/{name}_val_*.bin")):
        data = np.fromfile(f, dtype=np.uint16, offset=HEADER_INTS * 4)
        out += [data[i: i + seq_len] for i in range(0, len(data) - seq_len + 1, seq_len)]
    return out[:limit]


def kind_of(question: str) -> str:
    sys.path.insert(0, "scripts")
    import build_reasoning_rows as b  # noqa: E402

    for k, tpls in b.STATE_QUESTIONS.items():
        for t in tpls:
            pat = "^" + re.escape(t).replace(re.escape("{p}"), r"\S+").replace(re.escape("{P}"), r"\S+").replace(
                re.escape("{o}"), r"[a-z]+") + "$"
            if re.match(pat, question):
                return k
    return "other"


def answers(ids: np.ndarray, tok, eot: int) -> list[dict]:
    """Every `Answer:` of the row: the position of its colon, the answer's tokens, the question text."""
    n = len(ids)
    while n > 1 and ids[n - 1] == eot:
        n -= 1
    text_ids = ids[1:n].tolist()
    # at the start of a line both words are their own tokens (no leading space), whatever the newline merged with
    colon = tok("Answer:", add_special_tokens=False)["input_ids"]
    qmark = tok("Question:", add_special_tokens=False)["input_ids"]
    out, L = [], len(colon)
    for i in range(len(text_ids) - L):
        if text_ids[i: i + L] == colon:
            j = i + L
            k = j
            while k < len(text_ids) and tok.decode(text_ids[j: k + 1]).find("\n") < 0:
                k += 1
            ans = text_ids[j:k]
            q0 = max(s for s in range(i) if text_ids[s: s + len(qmark)] == qmark) + len(qmark)
            q = tok.decode(text_ids[q0:i]).strip()
            out.append({"pos": 1 + j - 1, "answer_ids": ans, "answer": tok.decode(ans).strip(), "question": q,
                        "kind": kind_of(q)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--rows", required=True, help="folder of the state set's shards")
    ap.add_argument("--set", default="state_128k")
    ap.add_argument("--seq_len", type=int, default=131072)
    ap.add_argument("--limit", type=int, default=32)
    ap.add_argument("--modes", default="on,sumonly,off")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    sys.path.insert(0, str(Path.cwd()))
    from transformers import AutoTokenizer

    from evaluation.lm_eval_perceiver_ar import load_perceiver_ar_for_eval
    from evaluation.long_context_use import memory_mode

    tok = AutoTokenizer.from_pretrained(a.checkpoint)
    model = load_perceiver_ar_for_eval(a.checkpoint, device="cuda", attn_backend="flex")
    eot = int(model.config.eos_token_id if model.config.eos_token_id is not None else 0)
    rows = read_rows(a.rows, a.set, a.seq_len, a.limit)
    found = [answers(r, tok, eot) for r in rows]
    res = {"checkpoint": a.checkpoint, "set": a.set, "rows": len(rows), "questions": sum(map(len, found)),
           "args": vars(a), "modes": {}}
    for mode in a.modes.split(","):
        t0, per = time.time(), collections.defaultdict(list)
        for r, qs in zip(rows, found):
            n = len(r)
            while n > 1 and r[n - 1] == eot:
                n -= 1
            x = torch.from_numpy(r[:n].astype(np.int64))[None].cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16), memory_mode(model, mode):
                with model.open_impl("list"):
                    h = model.hidden_states(x, doc_ids=torch.zeros_like(x))[0]          # [S, d], final norm
            # every answer token's position (teacher-forced): the first token is often only the name's capital
            at = [(qi, q["pos"] + t) for qi, q in enumerate(qs) for t in range(len(q["answer_ids"]))]
            pos = torch.tensor([p_ for _, p_ in at], device="cuda")
            logits = torch.nn.functional.linear(h[pos].float(), model.lm_head.weight.float())
            pred, lp = logits.argmax(-1).tolist(), logits.log_softmax(-1)
            k = 0
            for qi, q in enumerate(qs):
                L, ans = len(q["answer_ids"]), q["answer_ids"]
                first_hit = float(pred[k] == ans[0])
                whole = float(all(pred[k + t] == ans[t] for t in range(L)))
                p_first = float(lp[k, ans[0]].exp())
                nats = float(-sum(lp[k + t, ans[t]] for t in range(L)))
                for key in (q["kind"], "all"):
                    per[key].append((first_hit, whole, p_first, nats))
                k += L
        res["modes"][mode] = {key: {"n": len(v),
                                    "first_token_accuracy": round(float(np.mean([x[0] for x in v])), 4),
                                    "whole_answer_accuracy": round(float(np.mean([x[1] for x in v])), 4),
                                    "p_first_token": round(float(np.mean([x[2] for x in v])), 4),
                                    "answer_nats": round(float(np.mean([x[3] for x in v])), 3)}
                              for key, v in sorted(per.items())}
        res["modes"][mode]["seconds"] = round(time.time() - t0, 1)
        print(mode, json.dumps(res["modes"][mode]), flush=True)
    res["example"] = found[0][:4] if found else []
    for q in res["example"]:
        q["answer_ids"] = list(map(int, q["answer_ids"]))
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
