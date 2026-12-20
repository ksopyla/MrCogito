"""E42 reasoning probes for the thinking loop (docs/experiments_specs/ahead/E42_concept_tree_05b.md, 2026-12-20):
does running the upper block more times (T) help the model COMPUTE, which next-token loss on text does not show?

Three probes, each scored as the loss (nats, summed over the answer's tokens) and exact match (every answer token
the argmax under teacher forcing) of the tokens the model must compute, at each T:
  sums       arithmetic answered without steps, 8-shot lines "a + b = c" in one document: two- and three-digit sums,
             two-digit differences, two-digit times one-digit, and a + b - c (generated, fixed seed)
  gsm_direct GSM8K test questions answered without steps, 4-shot "Question:\n...\n\nAnswer:\n<n>" (the trunk's
             trace format with the reasoning left out); the final number
  gsm_steps  GSM8K test gold solutions in the trunk's trace format ("Question:" / "Reasoning:" / "Answer:", the
             calculator marks <<...>> removed), zero-shot: every number right after "= " in the reasoning (the
             result of a computation the line just stated), and the final answer separately (mostly a copy)
Paired over items, every T is compared with T = 1 (mean difference and its standard error), the noise floor the
40B switch-off rule uses (the loop stays if T = 2 or 3 beats T = 1 by more than two standard errors on sums/all or
gsm_steps/computed). A model without the loop is scored once (T = 0).

Usage: uv run python evaluation/think_probe.py --checkpoint RUN/checkpoint-N --tokenizer DATA/tokenizer \
         --rounds 1,2,3,4 --out probe.json [--gsm8k_jsonl test.jsonl --gsm8k_shots_jsonl train.jsonl] [--limit 400]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch

SHOTS = 8


def sum_items(n: int, seed: int = 11) -> list[dict]:
    """n items of each kind; each a document of SHOTS solved lines and the query line."""
    rng = random.Random(seed)
    kinds = {
        "add2": lambda: (f"{(a := rng.randint(10, 99))} + {(b := rng.randint(10, 99))}", a + b),
        "add3": lambda: (f"{(a := rng.randint(100, 999))} + {(b := rng.randint(100, 999))}", a + b),
        "sub2": lambda: (f"{(a := rng.randint(50, 99))} - {(b := rng.randint(10, a))}", a - b),
        "mul21": lambda: (f"{(a := rng.randint(12, 99))} * {(b := rng.randint(2, 9))}", a * b),
        "chain": lambda: (f"{(a := rng.randint(10, 99))} + {(b := rng.randint(10, 99))} - {(c := rng.randint(10, 99))}",
                          a + b - c),
    }
    out = []
    for kind, make in kinds.items():
        for _ in range(n):
            lines = [make() for _ in range(SHOTS + 1)]
            ctx = "".join(f"{q} = {r}\n" for q, r in lines[:SHOTS])
            q, r = lines[SHOTS]
            text = ctx + f"{q} = "
            a = len(text)
            text += f"{r}\n"
            out.append({"probe": "sums", "kind": kind, "text": text, "spans": [(a, a + len(str(r)))]})
    return out


def _clean_solution(sol: str) -> tuple[str, str]:
    """GSM8K 'answer' field -> (reasoning without <<...>> marks, final answer)."""
    body, _, final = sol.partition("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return body, final.strip().replace(",", "")


def gsm_items(rows: list[dict], shots: list[dict], limit: int) -> list[dict]:
    pre = "".join(f"Question:\n{s['question'].strip()}\n\nAnswer:\n{_clean_solution(s['answer'])[1]}\n\n"
                  for s in shots)
    out = []
    for r in rows[:limit]:
        q = r["question"].strip()
        reasoning, final = _clean_solution(r["answer"])
        text = pre + f"Question:\n{q}\n\nAnswer:\n"
        a = len(text)
        out.append({"probe": "gsm_direct", "kind": "final", "text": text + final, "spans": [(a, a + len(final))]})
        head = f"Question:\n{q}\n\nReasoning:\n"
        # the number right after "=" ("= 24", "=24", "= $1,200", "= 0.5"), not a sentence's closing period
        steps = [(len(head) + m.start(1), len(head) + m.end(1))
                 for m in re.finditer(r"= ?\$?(-?\d[\d,]*(?:\.\d+)?)", reasoning)]
        doc = head + reasoning + "\n\nAnswer:\n"
        b = len(doc)
        doc += final
        if steps:
            out.append({"probe": "gsm_steps", "kind": "computed", "text": doc, "spans": steps})
        out.append({"probe": "gsm_steps", "kind": "final", "text": doc, "spans": [(b, b + len(final))]})
    return out


@torch.no_grad()
def score_item(model, tok, item: dict, device: str) -> tuple[float, int, int]:
    """(nll summed over the spans' tokens, tokens scored, 1 if every one is the argmax else 0)."""
    enc = tok(item["text"], return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    x = torch.tensor([ids], device=device)
    logits = model(input_ids=x, doc_ids=torch.zeros_like(x)).logits[0].float()
    logp = torch.log_softmax(logits, dim=-1)
    nll, n, ok = 0.0, 0, 1
    for a, b in item["spans"]:
        for j in range(1, len(ids)):
            s, e = offs[j]
            if e > s and s >= a and e <= b:
                nll -= float(logp[j - 1, ids[j]])
                n += 1
                ok &= int(int(logp[j - 1].argmax()) == ids[j])
    return nll, n, (ok if n else 0)


def summarise(per: list[tuple[float, int, int]]) -> dict:
    k = len(per)
    nll = [p[0] for p in per]
    m = sum(nll) / max(k, 1)
    sd = math.sqrt(sum((v - m) ** 2 for v in nll) / max(k - 1, 1))
    return {"items": k, "nll_per_item": m, "se": sd / math.sqrt(max(k, 1)),
            "nll_per_token": sum(nll) / max(sum(p[1] for p in per), 1), "exact": sum(p[2] for p in per) / max(k, 1)}


def paired(a: list[tuple[float, int, int]], b: list[tuple[float, int, int]]) -> dict:
    """b - a per item (negative: b computes better)."""
    d = [y[0] - x[0] for x, y in zip(a, b)]
    m = sum(d) / max(len(d), 1)
    sd = math.sqrt(sum((v - m) ** 2 for v in d) / max(len(d) - 1, 1))
    return {"mean_diff": m, "se": sd / math.sqrt(max(len(d), 1))}


def load_gsm(a) -> tuple[list[dict], list[dict]]:
    if a.gsm8k_jsonl:
        rows = [json.loads(l) for l in Path(a.gsm8k_jsonl).read_text().splitlines() if l.strip()]
        shots = [json.loads(l) for l in Path(a.gsm8k_shots_jsonl or a.gsm8k_jsonl).read_text().splitlines()
                 if l.strip()][:4]
        if not a.gsm8k_shots_jsonl:
            rows = rows[4:]
        return rows, shots
    from datasets import load_dataset

    test = load_dataset("openai/gsm8k", "main", split="test")
    train = load_dataset("openai/gsm8k", "main", split="train")
    return [dict(r) for r in test], [dict(train[i]) for i in range(4)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--rounds", default="1,2,3,4", help="T values for a model with the thinking loop")
    ap.add_argument("--sums", type=int, default=200, help="items of each arithmetic kind")
    ap.add_argument("--limit", type=int, default=1319, help="GSM8K test questions")
    ap.add_argument("--gsm8k_jsonl", help="offline: GSM8K-format rows (question, answer with '####')")
    ap.add_argument("--gsm8k_shots_jsonl", help="offline: rows for the 4 shots (default: the first 4 of --gsm8k_jsonl)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--backend", default="sdpa")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from transformers import AutoTokenizer

    from evaluation.lm_eval_perceiver_ar import load_perceiver_ar_for_eval

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    model = load_perceiver_ar_for_eval(a.checkpoint, device=a.device, attn_backend=a.backend,
                                       dtype=torch.bfloat16 if a.device.startswith("cuda") else None)
    span = getattr(model, "think_span", None)
    looped = (span() if callable(span) else span) is not None
    rounds = [int(t) for t in a.rounds.split(",")] if looped else [0]
    rows, shots = load_gsm(a)
    items = sum_items(a.sums) + gsm_items(rows, shots, a.limit)
    groups = sorted({(it["probe"], it["kind"]) for it in items}) + [("sums", "all")]   # "all": the five kinds pooled

    def sel(per, p, k):
        return [s for s, it in zip(per, items) if it["probe"] == p and k in ("all", it["kind"])]
    res = {"checkpoint": a.checkpoint, "looped": looped, "rounds": rounds, "by_T": {}, "vs_T1": {}}
    raw = {}
    for T in rounds:
        if T:
            model._think_rounds_override = T
        t0 = time.time()
        per = [score_item(model, tok, it, a.device) for it in items]
        raw[T] = per
        res["by_T"][str(T)] = {f"{p}/{k}": summarise(sel(per, p, k)) for p, k in groups}
        res["by_T"][str(T)]["seconds"] = round(time.time() - t0, 1)
        print(f"T={T}: " + "  ".join(f"{g} {v['nll_per_item']:.3f} ({v['exact']:.3f})"
                                     for g, v in res["by_T"][str(T)].items() if g != "seconds"), flush=True)
    if 1 in raw:
        for T in rounds:
            if T != 1:
                res["vs_T1"][str(T)] = {f"{p}/{k}": paired(sel(raw[1], p, k), sel(raw[T], p, k)) for p, k in groups}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
