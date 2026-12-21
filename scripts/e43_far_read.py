"""E43: the planted-number battery for the base and the graft (`olmicro_graft` folders, nn/olmicro.py), on exactly
the texts of our battery and of the rivals' runs.

The rows are those of scripts/e41_long_needle.py / e41_long_needle_hf.py (same mix, sources, seed and lengths, so the
same filler, words, numbers and depths; built in SmolLM2 tokens, decoded to text, re-encoded with the base's
tokenizer). The whole row is read window by window (`hidden_states_streamed`: the recurrent layers carry their state,
the attention layers keep every earlier key; the dense read is exact, the tree read is E41's streamed read), or with
`--last W` only its last W tokens (what a model that cannot read past its window holds). The answer is scored
teacher-forced in the base's tokens:
- `digits_right` of 7 per row, per digit: Ai2's tokenizer groups up to three digits in a token (" 4827193" is
  " ", "482", "719", "3"), so each predicted token's characters are compared one by one with the true token's digits.
  For a tokenizer with one digit per token this is our `later_tokens_right` × 7 (the rivals' "later digits of 56"
  over 8 rows).
- `all_digits`: every answer token right (a whole number); `first_token`.

  uv run python scripts/e43_far_read.py --model Cache/e43/ckpt/810m_tree --smol_tokenizer DIR \
      --mix ~/dev/MrCogito-tree/Cache/e41/far/mix_xl1 --lengths 524288,1048576,2097152 --depths 8 \
      [--log_scale_ref 262144] [--last 65536] --out far.json
Lengths are in SmolLM2 tokens (the battery's); the row in the base's tokens is about 15 % shorter and is reported.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.e41_long_needle import WORDS, filler, planted  # noqa: E402  (same text builder as our battery)


def digits_right(pred: list[str], target: list[str]) -> int:
    """Digit characters of the target matched at the same place by the predicted tokens' text (teacher-forced)."""
    n = 0
    for p, t in zip(pred, target):
        n += sum(1 for i, ch in enumerate(t) if ch.isdigit() and i < len(p) and p[i] == ch)
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="an olmicro_graft checkpoint folder (base or graft)")
    ap.add_argument("--smol_tokenizer", required=True, help="folder with the SmolLM2 tokenizer of the battery's rows")
    ap.add_argument("--mix", required=True, type=Path, help="the battery's filler folder (<source>_val_*.bin, SmolLM2)")
    ap.add_argument("--sources", default="books,arxiv,doab,usgpo,hansard")
    ap.add_argument("--lengths", default="524288,1048576,2097152")
    ap.add_argument("--depths", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--eot", type=int, default=0, help="the SmolLM2 end-of-text id the battery drops")
    ap.add_argument("--window", type=int, default=65536, help="tokens per streamed window")
    ap.add_argument("--last", type=int, default=0, help="read only the last N tokens before the answer (0: all)")
    ap.add_argument("--log_scale_ref", type=int, default=-1, help="test-time query scale ref (-1: the folder's own)")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--compute", default="",
                    help="(2026-12-21) the lengths actually read, comma-separated (default: all of --lengths). The "
                         "others' rows are still drawn, so e.g. --lengths 524288,...,4194304 --compute 4194304 reads "
                         "exactly the 4M rows of a 512k-4M run")
    ap.add_argument("--part", default="", help="i/n: read only the depths d with d %% n == i (rows drawn as usual)")
    ap.add_argument("--slice_blocks", type=int, default=0,
                    help="(2026-12-21) the tree read's streamed form builds each window's concepts this many blocks "
                         "at a time (nn/concept_tree.py set_stream_slice: the same concepts, a fraction of the peak "
                         "memory; the whole-row build ran out of a 96 GB card at 4M). 0: the whole-row build")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    from evaluation.graft_loader import load_graft_for_eval
    from nn.olmicro import load_olmicro_tokenizer

    smol = AutoTokenizer.from_pretrained(a.smol_tokenizer)
    tok = load_olmicro_tokenizer(a.model)
    model = load_graft_for_eval(a.model, device="cuda", dtype=getattr(torch, a.dtype),
                                log_scale_ref=None if a.log_scale_ref < 0 else a.log_scale_ref)
    if a.slice_blocks:
        from nn.concept_tree import set_stream_slice
        print(f"sliced concept build ({a.slice_blocks} blocks a chunk) in {set_stream_slice(model, a.slice_blocks)} "
              f"tree reads", flush=True)
    eos = int(model.config.eos_token_id)
    blk = 512

    def senc(s: str) -> list[int]:
        return smol(s, add_special_tokens=False)["input_ids"]

    def henc(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    rng = random.Random(a.seed)
    lengths = [int(x) for x in a.lengths.split(",")]
    compute = {int(x) for x in a.compute.split(",")} if a.compute else set(lengths)
    part_i, part_n = (int(x) for x in a.part.split("/")) if a.part else (0, 1)
    text = filler(a.mix, a.sources.split(","), max(lengths) + 4096, a.eot)
    out = {"model": a.model, "read": model.config.read, "log_scale_ref": model.config.log_scale_ref,
           "last": a.last, "window": a.window, "lengths": {}, "depths": a.depths, "seed": a.seed, "mix": str(a.mix),
           "sources": a.sources, "compute": sorted(compute), "part": a.part, "slice_blocks": a.slice_blocks}
    def record(S: int, r: dict) -> None:  # written after every row: a node stopped mid-length keeps its rows
        out["lengths"][str(S)] = {
            "whole_numbers": r["all"], "first_token": r["first"], "digits_right": r["digits"],
            "digits_of": r["digits_of"], "rows": r["n"], "mean_tokens": r["tokens"] / max(r["n"], 1),
            "said_first_instead": r["said"], "seconds_per_row": r["seconds"] / max(r["n"], 1), "per_row": r["rows"]}
        out["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))

    for S in lengths:
        r = {"all": 0, "first": 0, "digits": 0, "digits_of": 0, "n": 0, "seconds": 0.0, "tokens": 0, "said": {},
             "rows": []}
        for d in range(a.depths):
            word = rng.choice(WORDS)  # the battery's draws, in its order: identical rows
            p_needle, p_ask, p_ans = planted(rng, word, "number")
            needle, ask, ans = senc(p_needle), senc(p_ask), senc(p_ans)
            body = S - 1 - len(needle) - len(ask) - len(ans)
            off = rng.randrange(0, max(len(text) - body, 1))
            if S not in compute or d % part_n != part_i:  # drawn (the next rows stay the battery's), not read
                continue
            fill = text[off:off + body].tolist()
            at = int((d + 0.5) / a.depths * body)
            ctx = henc(smol.decode(fill[:at])) + henc(p_needle) + henc(smol.decode(fill[at:]) + p_ask)
            target = henc(p_ans)
            n = len(target)
            if a.last:
                ctx = ctx[-(a.last - n - 1):]
            ids = torch.tensor([[eos] + ctx + target], device="cuda")
            L = ids.shape[1]
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if L > a.window:
                    win = a.window - a.window % blk
                    h = model.hidden_states_streamed(ids, window=win, keep_last=n + 1)[0][:-1]
                else:
                    h = model.hidden_states(ids)[0][L - n - 1:L - 1]
                pred = torch.nn.functional.linear(h.float(), model.lm_head.weight.float()).argmax(-1).tolist()
            torch.cuda.synchronize()
            r["seconds"] += time.time() - t0
            ps, ts = [tok.decode([p]) for p in pred], [tok.decode([t]) for t in target]
            dr = digits_right(ps, ts)
            r["n"] += 1
            r["tokens"] += L
            r["all"] += int(pred == target)
            r["first"] += int(pred[0] == target[0])
            r["digits"] += dr
            r["digits_of"] += sum(ch.isdigit() for t in ts for ch in t)
            if pred[0] != target[0]:
                r["said"][ps[0]] = r["said"].get(ps[0], 0) + 1
            r["rows"].append({"depth": d, "target": ts, "said": ps, "digits_right": dr, "tokens": L})
            print(f"L={S} depth {d + 1}/{a.depths}: whole {r['all']}/{r['n']}  digits {r['digits']}/{r['digits_of']}  "
                  f"({r['seconds'] / r['n']:.0f}s a row, {L} tokens, peak "
                  f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True)
            record(S, r)
    print(json.dumps({k: {kk: v[kk] for kk in ("whole_numbers", "digits_right", "digits_of", "mean_tokens")}
                      for k, v in out["lengths"].items()}))


if __name__ == "__main__":
    main()
