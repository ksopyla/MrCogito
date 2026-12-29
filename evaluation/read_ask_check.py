"""Read once, ask many through the public model code (2026-12-29): `read` / `ask` / `save_document` / `load_document`
of the Hub interface (nn/perceiver_ar_hub.py), on one GPU, a natural long text and planted numbers.

One read of an N-token text with K planted numbers at evenly spaced depths (RULER's needle sentence and question, as
scripts/e41_long_needle.py plants them); the K questions asked from that one read; the same questions after
`save_document` + `load_document`; the first F questions also as a fresh `generate` over text + question, which reads
the text again with the same long-text setting (the length scale on a cache of its own), so the kept-state answer can
be compared token by token. One JSON line per length: the read's seconds and peak memory, each answer with its
seconds and whether the number came back, the file's size and the load's seconds, the fresh answers and whether they
equal the kept-state ones, and whether the model's weights are as loaded after every call.

  uv run python evaluation/read_ask_check.py EXPORT_DIR --text TEXT.npy --lengths 1048576,2072576 \\
      --questions 4 --fresh 2 --save_dir DIR --out read_ask.jsonl

EXPORT_DIR: a folder of scripts/export_hub_model.py (or a Hub id); TEXT.npy: SmolLM2 token ids of a long text
(scripts/build_long_doc_texts.py writes them).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

WORDS = ["amber", "cobalt", "willow", "granite", "saffron", "harbor", "lantern", "meadow", "quartz", "falcon"]


def gb() -> float:
    return torch.cuda.max_memory_allocated() / 2 ** 30


def sync() -> None:
    torch.cuda.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--text", required=True)
    ap.add_argument("--lengths", default="1048576")
    ap.add_argument("--questions", type=int, default=4)
    ap.add_argument("--fresh", type=int, default=2, help="questions also asked as a fresh generate (a second read)")
    ap.add_argument("--answer", type=int, default=12, help="greedy answer tokens")
    ap.add_argument("--room", type=int, default=512)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    local = os.path.isdir(a.model)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True, local_files_only=local)
    model = AutoModelForCausalLM.from_pretrained(a.model, trust_remote_code=True, local_files_only=local,
                                                 dtype=torch.bfloat16, attn_backend="flex").cuda().eval()
    Cache = sys.modules[type(model).__module__].PerceiverARCache
    w = model.layers[model.config.global_layer_index].attn.q_norm.weight
    w0 = w.detach().clone()
    text = np.load(a.text, mmap_mode="r")
    eot = tok.convert_tokens_to_ids("<|endoftext|>")

    def enc(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    Path(a.save_dir).mkdir(parents=True, exist_ok=True)
    for L in [int(x) for x in a.lengths.split(",")]:
        rng = random.Random(a.seed + L)
        words = rng.sample(WORDS, a.questions)
        values = [str(rng.randrange(1_000_000, 10_000_000)) for _ in words]
        facts = [enc(f" One of the special magic numbers for {wd} is: {v}.") for wd, v in zip(words, values)]
        body = L - 1 - sum(len(f) for f in facts)
        filler = np.asarray(text[:body], dtype=np.int64).tolist()
        ids, last = [eot], 0
        for k, f in enumerate(facts):                          # depths (k + 0.5) / K of the text
            at = int((k + 0.5) / len(facts) * body)
            ids += filler[last:at] + f
            last = at
        ids += filler[last:]
        doc = torch.tensor(ids, dtype=torch.long, device="cuda")[None]
        questions = [enc(f"\nWhat is the special magic number for {wd} mentioned in the provided text? "
                         f"The special magic number for {wd} mentioned in the provided text is") for wd in words]
        res = {"length": int(doc.shape[1]), "questions": a.questions, "depths": [(k + 0.5) / a.questions
                                                                                for k in range(a.questions)],
               "length_scale": round(model.length_scale(int(doc.shape[1])), 4)}

        def ask_all(cache):
            out = []
            for wd, v, q in zip(words, values, questions):
                sync()
                t0 = time.perf_counter()
                ans = model.ask(cache, torch.tensor(q, device="cuda"), max_new_tokens=a.answer, do_sample=False)
                sync()
                said = tok.decode(ans[0], skip_special_tokens=True)
                out.append({"word": wd, "number": v, "said": said, "found": v in said,
                            "tokens": ans[0].tolist(), "seconds": round(time.perf_counter() - t0, 2)})
            return out

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        sync()
        t0 = time.perf_counter()
        cache = model.read(doc, room=a.room)
        sync()
        res.update(read_s=round(time.perf_counter() - t0, 1), read_peak_gb=round(gb(), 2),
                   kept_gb=round(torch.cuda.memory_allocated() / 2 ** 30, 2))
        torch.cuda.reset_peak_memory_stats()
        res["asked"] = ask_all(cache)
        res["ask_peak_gb"] = round(gb(), 2)
        res["weights_as_loaded"] = bool(torch.equal(w, w0))
        path = Path(a.save_dir) / f"doc_{L}.pt"
        sync()
        t0 = time.perf_counter()
        model.save_document(cache, str(path))
        res.update(save_s=round(time.perf_counter() - t0, 1), file_gb=round(path.stat().st_size / 2 ** 30, 2))
        del cache
        torch.cuda.empty_cache()
        sync()
        t0 = time.perf_counter()
        loaded = model.load_document(str(path))
        sync()
        res["load_s"] = round(time.perf_counter() - t0, 1)
        again = ask_all(loaded)
        res["after_load_same"] = [x["tokens"] == y["tokens"] for x, y in zip(again, res["asked"])]
        del loaded
        torch.cuda.empty_cache()
        fresh = []
        for k in range(min(a.fresh, a.questions)):
            row = torch.cat([doc, torch.tensor(questions[k], device="cuda")[None]], 1)
            c = Cache(headroom=a.answer)
            c.q_scale = model.length_scale(int(doc.shape[1]))
            sync()
            t0 = time.perf_counter()
            out = model.generate(input_ids=row, attention_mask=torch.ones_like(row), past_key_values=c,
                                 max_new_tokens=a.answer, do_sample=False)
            sync()
            toks = out[0, row.shape[1]:].tolist()
            fresh.append({"seconds": round(time.perf_counter() - t0, 1), "tokens": toks,
                          "said": tok.decode(toks, skip_special_tokens=True),
                          "same_as_kept": toks == res["asked"][k]["tokens"]})
            del c, out
            torch.cuda.empty_cache()
        res["fresh"] = fresh
        res["weights_as_loaded_end"] = bool(torch.equal(w, w0))
        path.unlink()
        print(json.dumps({k: v for k, v in res.items() if k not in ("asked", "fresh")}), flush=True)
        for x in res["asked"]:
            print(f"  {x['word']}: {x['said']!r} found={x['found']} {x['seconds']} s", flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
