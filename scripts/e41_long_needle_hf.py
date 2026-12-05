"""E41: the planted-number battery for an outside causal LM (Hugging Face), on the same texts as our battery.

scripts/e41_long_needle.py builds each row from held-out documents of a built mix (SmolLM2 tokens), plants RULER's
number needle at a depth and asks for it at the end. This script rebuilds exactly those rows (same mix, sources, seed
and lengths, so the same filler, words, numbers and depths), decodes them to text, retokenizes them with the outside
model's tokenizer and gives the model only its last `--window` tokens before the answer: what a full-attention model
that reads a long text window by window still holds at the end (nothing from before its window). The answer is
scored teacher-forced in the model's own tokens, as ours is: all answer tokens right, the first right, and every token
after the first right given the first (`digits_after_first`, the comparison page's measure). Each row also records
whether its needle fell inside the window.

Runs without this repo's model code (numpy, torch, transformers), so it works from another environment (Qwen3.5 needs
transformers 5 and the flash-linear-attention kernels). Long windows are read in chunks with the model's cache.

  python scripts/e41_long_needle_hf.py --model Qwen/Qwen3-0.6B-Base --window 32768 \
      --smol_tokenizer DIR --mix DIR_WITH_VAL_SHARDS --lengths 65536,131072,262144 --depths 32 --out q3.json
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a Hugging Face causal LM id or folder")
    ap.add_argument("--window", type=int, required=True, help="tokens the model may see before the answer (its limit)")
    ap.add_argument("--smol_tokenizer", required=True, help="folder with the SmolLM2 tokenizer the battery's rows use")
    ap.add_argument("--mix", required=True, type=Path, help="the battery's built mix folder (<source>_val_*.bin)")
    ap.add_argument("--sources", default="books,arxiv,doab,usgpo,hansard")
    ap.add_argument("--lengths", default="65536,131072,262144", help="the battery's row lengths, in SmolLM2 tokens")
    ap.add_argument("--depths", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--value", default="number", choices=("number", "uuid"))
    ap.add_argument("--eot", type=int, default=0, help="the SmolLM2 end-of-text id the battery drops and starts rows with")
    ap.add_argument("--chunk", type=int, default=32768, help="tokens per forward when reading the window with the cache")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda", help="cuda, or cpu for a quick check")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    smol = AutoTokenizer.from_pretrained(a.smol_tokenizer)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).to(a.device).eval()
    cuda = a.device.startswith("cuda")

    def senc(s: str) -> list[int]:
        return smol(s, add_special_tokens=False)["input_ids"]

    def henc(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    rng = random.Random(a.seed)
    lengths = [int(x) for x in a.lengths.split(",")]
    text = filler(a.mix, a.sources.split(","), max(lengths) + 4096, a.eot)
    out = {"model": a.model, "window": a.window, "lengths": {}, "depths": a.depths, "seed": a.seed,
           "mix": str(a.mix), "sources": a.sources}
    for S in lengths:
        r = {"all": 0, "first": 0, "rest": 0, "tok": 0, "toks": 0, "n": 0, "inside": 0, "rest_inside": 0,
             "seconds": 0.0, "said": {}}
        for d in range(a.depths):
            # the battery's draws, in its order (word, needle, offset): identical rows
            word = rng.choice(WORDS)
            p_needle, p_ask, p_ans = planted(rng, word, a.value)
            needle, ask, ans = senc(p_needle), senc(p_ask), senc(p_ans)
            body = S - 1 - len(needle) - len(ask) - len(ans)
            off = rng.randrange(0, max(len(text) - body, 1))
            fill = text[off:off + body].tolist()
            at = int((d + 0.5) / a.depths * body)
            before = smol.decode(fill[:at])
            after = smol.decode(fill[at:])
            # the same row as text, retokenized; the needle's place in the model's tokens marks whether it is inside
            ctx_after = henc(after + p_ask)
            ctx_needle = henc(p_needle)
            ctx_before = henc(before)
            ctx = ctx_before + ctx_needle + ctx_after
            target = henc(p_ans)
            n = len(target)
            keep = max(a.window - n, 1)
            inside = len(ctx_after) + len(ctx_needle) <= keep
            ctx = ctx[-keep:]
            ids = torch.tensor(ctx + target, device=a.device)[None]
            if cuda:
                torch.cuda.synchronize()
            t0 = time.time()
            with torch.no_grad():
                L = ids.shape[1]
                head = L - (n + 1)  # read the context up to the token before the answer's first predictor
                past = None
                for s in range(0, head, a.chunk):
                    o = model(input_ids=ids[:, s:min(s + a.chunk, head)], past_key_values=past, use_cache=True,
                              logits_to_keep=1)
                    past = o.past_key_values
                o = model(input_ids=ids[:, head:], past_key_values=past, use_cache=True, logits_to_keep=n + 1)
                pred = o.logits[0, :n].float().argmax(-1).tolist()
            if cuda:
                torch.cuda.synchronize()
            r["seconds"] += time.time() - t0
            r["n"] += 1
            r["inside"] += int(inside)
            r["all"] += int(pred == target)
            r["first"] += int(pred[0] == target[0])
            ok_rest = pred[1:] == target[1:]
            r["rest"] += int(ok_rest)
            r["rest_inside"] += int(ok_rest and inside)
            r["tok"] += sum(int(p == t) for p, t in zip(pred[1:], target[1:]))
            r["toks"] += n - 1
            if pred[0] != target[0]:
                w = tok.decode([pred[0]])
                r["said"][w] = r["said"].get(w, 0) + 1
            del past, o
            if cuda:
                torch.cuda.empty_cache()
            print(f"L={S} depth {d + 1}/{a.depths}: all {r['all']}/{r['n']}  rest {r['rest']}/{r['n']}  inside "
                  f"{r['inside']}/{r['n']}  ({r['seconds'] / r['n']:.0f}s, {len(ctx)} tokens seen)", flush=True)
        out["lengths"][str(S)] = {"window": {
            "all_digits": r["all"] / r["n"], "first_token": r["first"] / r["n"], "digits_after_first": r["rest"] / r["n"],
            "later_tokens_right": r["tok"] / max(r["toks"], 1), "later_tokens": r["toks"], "rows": r["n"],
            "needle_inside_window": r["inside"], "found_inside_window": r["rest_inside"],
            "said_first_instead": r["said"], "seconds_per_row": r["seconds"] / r["n"]}}
        out["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0.0
        Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out["lengths"], indent=1))


if __name__ == "__main__":
    main()
