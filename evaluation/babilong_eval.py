"""BABILong (arXiv 2406.10149) tasks qa1–qa3 for our tree concept model and for outside Hugging Face models, scored
the same way: which of the six rooms does the model find likeliest as the next word after the question.

BABILong hides bAbI facts ("Mary went to the bathroom.") in book text of 0 to 1M tokens and asks where someone is:
qa1 needs one fact, qa2 two, qa3 three. Every answer is one of six rooms, so instead of asking a small base model to
generate in a fixed format we compare its next-token scores for the six rooms' first tokens (distinct in our
tokenizer and in Qwen's) after "Question: <q>\nAnswer: The answer is" — one forward per question, chance 1 in 6.

Our model reads the whole text: in one forward up to `--stream_from` tokens, window by window past it (the tree
notebook carries the far past), with the table-free read past `--list_from`. An outside model sees only its last
`--window` tokens (what a full-attention model reading window by window holds at the end), read in chunks with its
cache. Lengths are BABILong's configs (counted in its own tokenizer; the rows run a few percent longer in ours).

  uv run python evaluation/babilong_eval.py --backend ours --checkpoint CK --lengths 0k,16k,64k,128k \
      --tasks qa1,qa2,qa3 --limit 50 --out ours.json
  python evaluation/babilong_eval.py --backend hf --model Qwen/Qwen3-0.6B-Base --window 32768 ... --out q3.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOMS = ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"]


def prompt(row: dict) -> str:
    return f"{row['input'].strip()}\n\nQuestion: {row['question'].strip()}\nAnswer: The answer is"


class Ours:
    def __init__(self, a):
        from transformers import AutoTokenizer

        from nn.perceiver_ar_lm import PerceiverARLM

        self.a = a
        self.tok = AutoTokenizer.from_pretrained(a.checkpoint)
        self.model = PerceiverARLM.from_pretrained(a.checkpoint).cuda().eval()
        for mod in self.model.modules():
            if isinstance(getattr(mod, "tree", None), dict) and a.top_down:
                mod.tree["sparse"] = True
        self.eot = int(self.model.config.eos_token_id if self.model.config.eos_token_id is not None else 0)

    def encode(self, text: str) -> list[int]:
        return [self.eot] + self.tok(text, add_special_tokens=False)["input_ids"]

    def first_ids(self) -> list[int]:
        return [self.tok(" " + r, add_special_tokens=False)["input_ids"][0] for r in ROOMS]

    def last_logits(self, ids: list[int], pad: int = 0) -> torch.Tensor:
        a, m = self.a, self.model
        x = torch.tensor(ids, device="cuda")[None]
        S = x.shape[1]
        # the left padding is its own document (0) and the question's text another (1): the read does not cross
        doc = None
        if pad:
            doc = torch.ones_like(x)
            doc[:, :pad] = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            with m.open_impl("list" if S >= a.list_from else None):
                if a.stream_from and S >= a.stream_from:
                    h = m.hidden_states_streamed(x, window=a.stream_window, overlap=a.overlap, keep_last=1,
                                                 doc_ids=doc)[0][-1]
                else:
                    h = m.hidden_states(x, doc_ids=doc)[0][-1]
        return torch.nn.functional.linear(h.float(), m.lm_head.weight.float())

    def seen(self, n: int) -> int:
        return n


class HF:
    def __init__(self, a):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.a = a
        self.tok = AutoTokenizer.from_pretrained(a.model)
        self.model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).to(a.device).eval()

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def first_ids(self) -> list[int]:
        return [self.tok(" " + r, add_special_tokens=False)["input_ids"][0] for r in ROOMS]

    def last_logits(self, ids: list[int], pad: int = 0) -> torch.Tensor:
        ids = ids[-self.a.window:]
        x = torch.tensor(ids, device=self.a.device)[None]
        past, o = None, None
        with torch.no_grad():
            for s in range(0, x.shape[1], self.a.chunk):
                o = self.model(input_ids=x[:, s:s + self.a.chunk], past_key_values=past, use_cache=True,
                               logits_to_keep=1)
                past = o.past_key_values
        out = o.logits[0, -1].float()
        del past, o
        if self.a.device.startswith("cuda"):
            torch.cuda.empty_cache()
        return out

    def seen(self, n: int) -> int:
        return min(n, self.a.window)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", required=True, choices=("ours", "hf"))
    ap.add_argument("--checkpoint", help="ours: the model folder")
    ap.add_argument("--model", help="hf: a Hugging Face causal LM id or folder")
    ap.add_argument("--window", type=int, default=32768, help="hf: tokens the model may see (its limit)")
    ap.add_argument("--chunk", type=int, default=32768, help="hf: tokens per forward with the cache")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda", help="hf: cuda, or cpu for a quick check")
    ap.add_argument("--top_down", action="store_true", help="ours: the tree's sparse top-down read (the battery's)")
    ap.add_argument("--list_from", type=int, default=131072, help="ours: rows this long or longer read without tables")
    ap.add_argument("--stream_from", type=int, default=524288, help="ours: rows this long or longer read window by window")
    ap.add_argument("--stream_window", type=int, default=65536)
    ap.add_argument("--overlap", type=int, default=8192)
    ap.add_argument("--dataset", default="RMT-team/babilong")
    ap.add_argument("--lengths", default="0k,4k,16k,64k,128k")
    ap.add_argument("--tasks", default="qa1,qa2,qa3")
    ap.add_argument("--limit", type=int, default=50, help="questions per task and length (the first N of 100)")
    ap.add_argument("--pad_to", type=int, default=1024,
                    help="ours: left-pad every row of a group to one length, a multiple of this (0 = off)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from datasets import load_dataset

    m = Ours(a) if a.backend == "ours" else HF(a)
    cand = m.first_ids()
    assert len(set(cand)) == len(cand), "the rooms' first tokens collide"
    out = {"backend": a.backend, "model": a.checkpoint or a.model, "window": a.window if a.backend == "hf" else None,
           "scoring": "argmax over the six rooms' first tokens after 'Answer: The answer is'", "results": {}}
    for L in a.lengths.split(","):
        for t in a.tasks.split(","):
            ds = load_dataset(a.dataset, L, split=t)
            n = min(a.limit, len(ds))
            rows = [ds[i] for i in range(n)]
            enc = [m.encode(prompt(row)) for row in rows]
            if a.backend == "ours" and a.pad_to > 0:
                # one length per group: the compiled attention is rebuilt for every new length and falls back, after a
                # few rebuilds, to a form that materialises the scores (out of memory at 16k). Left padding with the
                # end-of-text id: empty documents the read does not cross into.
                P = -(-max(len(e) for e in enc) // a.pad_to) * a.pad_to
                pad_id = m.encode("")[0]
                pads = [P - len(e) for e in enc]
                enc = [[pad_id] * p + e for p, e in zip(pads, enc)]
            else:
                pads = [0] * n
            right, toks, seen, t0 = 0, 0, 0, time.time()
            for i in range(n):
                row, ids = rows[i], enc[i]
                lg = m.last_logits(ids, pads[i])
                pick = ROOMS[int(torch.stack([lg[c] for c in cand]).argmax())]
                right += int(pick == row["target"].strip().lower())
                toks += len(ids) - pads[i]
                seen += m.seen(len(ids) - pads[i])
            out["results"].setdefault(L, {})[t] = {"accuracy": right / n, "n": n, "mean_tokens": toks / n,
                                                  "mean_tokens_seen": seen / n,
                                                  "seconds_per_row": (time.time() - t0) / n}
            print(f"{L} {t}: {right}/{n} right ({right / n:.2f}), {toks / n:.0f} tokens, "
                  f"{seen / n:.0f} seen, {(time.time() - t0) / n:.1f}s/row", flush=True)
            Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out["results"], indent=1))


if __name__ == "__main__":
    main()
