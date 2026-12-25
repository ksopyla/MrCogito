"""Outside models of our size on long documents, served by vLLM (2026-12-25): what one read costs, a follow-up
question on the cached document, each generated token, the memory the cache needs, and two planted numbers.

The counterpart of evaluation/bench_long_session.py (the tree concept models' long sessions), on the same text: the
held-out text of a built mix (the val shards, SmolLM2 tokens) decoded and tokenized again by the model's own
tokenizer, each asked length counted in the model's own tokens. Two of RULER's number needles (the sentence of
scripts/e41_long_needle.py) sit a quarter and three quarters of the way in.

Per length, through one vLLM engine with prefix caching (greedy, bf16, one request at a time):

1. read: the document and the question on the first number, 16 tokens answered, the prefix cache emptied first:
   seconds (the reply's 16 decoding steps are taken off with the step of point 3);
2. follow-up: the cached document and 512 new tokens (the text that follows it, then the question on the second
   number), 64 tokens answered: seconds (bench_long_session's question: 512 new tokens, a 64-token answer);
3. step: the follow-up's prompt again, all of it cached, answered with 1 and with 129 tokens: (t129 - t1) / 128;
4. the memory this length's cache needs, from the config: a full-attention layer keeps 2 x kv_heads x head_dim
   values a token, a sliding-window layer at most its window, a linear-attention layer a state of fixed size.

Past the model's window vLLM's rotary table ends (it is built to max_position_embeddings) and later positions read
outside it, so by default (--positions extend) the table is built to the longest length: plain RoPE past the
window, the model as it is. --positions yarn stretches the positions with YaRN instead (position_overrides).

A length the card's memory cannot hold makes vLLM refuse to start: the row says so with vLLM's message, and the
exit code is 3 (the driver tries again with the lengths below it). Runs in its own environment with vllm
installed, not the repo's (it imports nothing from the repo):

  python evaluation/bench_long_baselines.py Qwen/Qwen2.5-0.5B --mix DIR --lengths 262144,524288,1048576 --out x.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

SMOLLM2 = "HuggingFaceTB/SmolLM2-135M"  # the mix's tokenizer
WORDS = ["amber", "willow", "copper", "falcon", "harbor", "meadow", "quartz", "saffron", "thistle", "velvet",
         "juniper", "lantern", "marble", "nectar", "orchid", "pebble"]
DEPTHS = (0.25, 0.75)


def needle(rng: random.Random, word: str) -> tuple[str, str, str]:
    """RULER's number needle as scripts/e41_long_needle.py plants it: the sentence, the question, the value."""
    value = "".join(rng.choice("0123456789") for _ in range(7))
    return (f" One of the special magic numbers for {word} is: {value}.",
            f"\nWhat is the special magic number for {word} mentioned in the provided text? "
            f"The special magic number for {word} mentioned in the provided text is", value)


def held_out_tokens(mix: Path, sources: list[str], need: int, eot: int = 0) -> np.ndarray:
    """`need` SmolLM2 tokens of the mix's val shards, the sources in turn, document marks dropped (as
    scripts/e41_long_needle.py's filler)."""
    parts, have = [], 0
    files = [f for s in sources for f in sorted(glob.glob(str(mix / f"{s}_val_*.bin")))]
    if not files:
        raise SystemExit(f"no val shards for {sources} under {mix}")
    while have < need:
        for f in files:
            tok = np.fromfile(f, dtype=np.uint16, offset=256 * 4)
            tok = tok[tok != eot]
            parts.append(tok)
            have += tok.size
            if have >= need:
                break
    return np.concatenate(parts)[:need].astype(np.int64)


def build_document(text_ids: list[int], length: int, needles: list[list[int]], depths=DEPTHS) -> tuple[list, list]:
    """`length` tokens: the text with each needle's tokens put in at its depth (a share of `length`), the text cut
    so the whole is exactly `length`. Returns the document and where each needle starts."""
    body = length - sum(len(n) for n in needles)
    if body <= 0 or len(text_ids) < body:
        raise ValueError(f"need {body} text tokens for a {length}-token document, have {len(text_ids)}")
    doc, starts, at = [], [], 0
    for n, d in sorted(zip(needles, depths), key=lambda x: x[1]):
        cut = int(d * length) - len(doc) + at  # text tokens before this needle so it starts at d * length
        cut = max(at, min(body, cut))
        doc += text_ids[at:cut]
        at = cut
        starts.append(len(doc))
        doc += n
    doc += text_ids[at:body]
    assert len(doc) == length, (len(doc), length)
    return doc, starts


def cache_bytes_per_token(cfg) -> dict:
    """Bytes of bf16 cache a token adds, by kind of layer; sliding-window layers count up to their window,
    linear-attention layers keep a state of fixed size (`fixed_bytes`)."""
    c = getattr(cfg, "text_config", None) or cfg
    n = c.num_hidden_layers
    kvh = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    types = list(getattr(c, "layer_types", None) or [])
    if not types and getattr(c, "sliding_window_pattern", None):
        p = c.sliding_window_pattern
        types = ["full_attention" if (i + 1) % p == 0 else "sliding_attention" for i in range(n)]
    if not types:
        types = ["full_attention"] * n
    per = 2 * kvh * hd * 2
    out = {"full_layers": sum(t == "full_attention" for t in types),
           "sliding_layers": sum(t == "sliding_attention" for t in types),
           "linear_layers": sum(t not in ("full_attention", "sliding_attention") for t in types),
           "bytes_per_token_full": per, "window": getattr(c, "sliding_window", None), "kv_heads": kvh,
           "head_dim": hd}
    if out["linear_layers"]:  # Gated DeltaNet / Mamba-style layers: a fixed state, if the config says its shape
        kh = getattr(c, "linear_num_key_heads", None)
        vh = getattr(c, "linear_num_value_heads", None)
        kd = getattr(c, "linear_key_head_dim", None)
        vd = getattr(c, "linear_value_head_dim", None)
        if all(x is not None for x in (vh, kd, vd)):
            out["fixed_bytes"] = out["linear_layers"] * vh * kd * vd * 4  # fp32 state
            out["linear_heads"] = [kh, vh, kd, vd]
    return out


def cache_gb(per: dict, length: int) -> float:
    b = per["full_layers"] * per["bytes_per_token_full"] * length
    if per["sliding_layers"]:
        b += per["sliding_layers"] * per["bytes_per_token_full"] * min(length, per["window"] or length)
    return round((b + per.get("fixed_bytes", 0)) / 2**30, 3)


def position_overrides(cfg, max_len: int, mode: str) -> dict:
    """vLLM hf_overrides for positions up to max_len past the model's window ({} inside it, or with mode 'table').
    vLLM builds a model's rotary table from max_position_embeddings (YaRN: original x factor), and a position past
    the table reads outside it; a model with a text_config (Qwen3.5) takes the change there."""
    sub = getattr(cfg, "text_config", None)
    text_cfg = sub or cfg
    window = getattr(text_cfg, "max_position_embeddings", None)
    if mode == "table" or not window or max_len <= window:
        return {}
    if mode == "extend":
        part = {"max_position_embeddings": max_len}
    else:
        factor = float(np.ceil(max_len / window * 100) / 100)
        rp = getattr(text_cfg, "rope_parameters", None)
        if isinstance(rp, dict) and "rope_type" in rp:  # transformers 5: the whole dict, every other key kept
            part = {"rope_parameters": dict(rp, rope_type="yarn", factor=factor,
                                            original_max_position_embeddings=window)}
        else:
            part = {"rope_scaling": {"rope_type": "yarn", "factor": factor, "original_max_position_embeddings": window}}
    return {"text_config": part} if sub is not None else part


def _card() -> tuple:
    """The first card's name and memory (GB) from nvidia-smi; (None, None) without one."""
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
        name, mib = out.rsplit(",", 1)
        return name.strip(), int(mib) / 1024
    except (OSError, subprocess.CalledProcessError, IndexError, ValueError):
        return None, None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("--mix", required=True, type=Path, help="a built mix folder with <source>_val_*.bin (SmolLM2)")
    ap.add_argument("--sources", default="books,arxiv,doab,usgpo,hansard")
    ap.add_argument("--lengths", default="262144,524288,1048576,2097152")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--gpu_mem", type=float, default=0.92, help="vLLM's gpu_memory_utilization")
    ap.add_argument("--chunk", type=int, default=16384, help="vLLM's max_num_batched_tokens (the prefill's chunk)")
    ap.add_argument("--positions", choices=("extend", "yarn", "table"), default="extend",
                    help="positions past the model's window (its max_position_embeddings). extend: vLLM's rotary "
                    "table is built to the longest length (plain RoPE past the window). yarn: YaRN with factor = "
                    "longest / window rounded up to 0.01, the extension some cards document. table: vLLM's own table, "
                    "which ends at the window: positions past it read outside it (a CUDA assert on some models, "
                    "values from outside the table on others), so past the window only the times mean anything")
    ap.add_argument("--name", default=None, help="the model's name in the rows (default: MODEL), for a local copy")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    lengths = sorted(int(x) for x in a.lengths.split(","))
    os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")

    from transformers import AutoConfig, AutoTokenizer

    cfg = AutoConfig.from_pretrained(a.model)
    tok = AutoTokenizer.from_pretrained(a.model)
    per = cache_bytes_per_token(cfg)
    text_cfg = getattr(cfg, "text_config", None) or cfg
    window = getattr(text_cfg, "max_position_embeddings", None)

    # the text: SmolLM2 tokens of the mix decoded, then the model's own tokens; 1.4 SmolLM2 tokens a model token
    # leaves room for any tokenizer of this size
    t0 = time.perf_counter()
    smol = AutoTokenizer.from_pretrained(SMOLLM2)
    need = int(lengths[-1] * 1.4) + 4096
    text = smol.decode(held_out_tokens(a.mix, a.sources.split(","), need).tolist())
    text_ids = tok(text, add_special_tokens=False).input_ids
    print(f"text: {len(text):,} characters, {len(text_ids):,} {a.model} tokens "
          f"({len(text_ids) / need:.3f} a SmolLM2 token), {time.perf_counter() - t0:.1f} s", flush=True)

    from vllm import LLM, SamplingParams, __version__ as vllm_version
    from vllm.inputs import TokensPrompt

    max_len = lengths[-1] + 1024
    kw = dict(model=a.model, dtype="bfloat16", max_model_len=max_len, enable_prefix_caching=True,
              gpu_memory_utilization=a.gpu_mem, max_num_seqs=1, max_num_batched_tokens=a.chunk, seed=0)
    if any("ConditionalGeneration" in x for x in getattr(cfg, "architectures", None) or []):
        kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}  # text only: no room kept for the vision encoder
    over = position_overrides(cfg, max_len, a.positions)
    if over:
        kw["hf_overrides"] = over
    part = over.get("text_config", over)
    rope = part.get("rope_parameters") or part.get("rope_scaling")
    # the card from nvidia-smi: CUDA stays unopened in this process, vLLM's engine owns the card
    gpu, card_gb = _card()
    base = {"model": a.name or a.model, "vllm": vllm_version, "gpu": gpu, "window": window, "rope": rope,
            "positions": a.positions, "hf_overrides": over or None,
            "max_model_len": max_len, "cache_per_token": per, "chunk": a.chunk, "gpu_mem": a.gpu_mem}
    if card_gb and cache_gb(per, max_len) > a.gpu_mem * card_gb:  # vLLM would refuse after loading: skip the start
        row = dict(base, lengths=lengths, cache_gb_needed=cache_gb(per, max_len), card_gb=round(card_gb, 1),
                   error=f"the cache of {max_len:,} tokens needs {cache_gb(per, max_len)} GB; the card has "
                         f"{card_gb:.1f} GB ({a.gpu_mem} of it for vLLM)")
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("DOES NOT FIT", row["error"], flush=True)
        return 3
    try:
        t0 = time.perf_counter()
        llm = LLM(**kw)
        base["engine_start_s"] = round(time.perf_counter() - t0, 1)
    except Exception as e:  # the card's memory cannot hold this length's cache (or the engine failed)
        row = dict(base, lengths=lengths, error=f"{type(e).__name__}: {str(e)[-1500:]}",
                   cache_gb_needed=cache_gb(per, max_len))
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("ENGINE FAILED", row["error"][-400:], flush=True)
        return 3

    def run(prompt, n):
        sp = SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)
        t = time.perf_counter()
        out = llm.generate([TokensPrompt(prompt_token_ids=prompt)], sp, use_tqdm=False)[0]
        return time.perf_counter() - t, out.outputs[0]

    for L in lengths:
        rng = random.Random(a.seed + L)
        w1, w2 = rng.sample(WORDS, 2)
        (s1, q1, v1), (s2, q2, v2) = needle(rng, w1), needle(rng, w2)
        n1, n2 = (tok(s, add_special_tokens=False).input_ids for s in (s1, s2))
        q1_ids, q2_ids = (tok(q, add_special_tokens=False).input_ids for q in (q1, q2))
        doc, starts = build_document(text_ids, L, [n1, n2])
        bos = [tok.bos_token_id] if tok.bos_token_id is not None and tok("a").input_ids[:1] == [tok.bos_token_id] \
            else []
        doc = bos + doc[:L - len(bos)]  # the model's own start of text, when its tokenizer adds one
        starts = [s + len(bos) for s in starts]
        follow = text_ids[L:L + 512 - len(q2_ids)] + q2_ids  # 512 new tokens: the text after, then question 2
        llm.reset_prefix_cache()
        row = dict(base, length=L, needles={"depths": DEPTHS, "starts": starts, "values": [v1, v2]})
        t_read, o1 = run(doc + q1_ids, 16)
        t_follow, o2 = run(doc + follow, 64)
        reuse = t_follow < 0.5 * t_read  # the document's cache served the follow-up (not so for every layer kind)
        if reuse:
            t_one, _ = run(doc + follow, 1)
            t_129, _ = run(doc + follow, 129)
            step = (t_129 - t_one) / 128
        else:  # every request reads the document again: the step from the read's prompt with 129 tokens
            t_one = None
            t_129, _ = run(doc + q1_ids, 129)
            step = (t_129 - t_read) / 113
        r1, r2 = o1.text, tok.decode(o2.token_ids[:16])
        row.update(read_s=round(t_read - 16 * step, 2), read_with_answer_s=round(t_read, 2),
                   read_tok_s=round(L / max(t_read - 16 * step, 1e-9)), followup_s=round(t_follow, 2),
                   step_ms=round(1000 * step, 2), prefix_reuse=reuse,
                   cached_one_token_s=None if t_one is None else round(t_one, 3),
                   cache_gb_needed=cache_gb(per, L), replies=[r1, r2], found=[v1 in r1, v2 in r2])
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{a.name or a.model} {L:,}: read {row['read_s']} s ({row['read_tok_s']:,} tok/s), follow-up {t_follow:.2f} s, "
              f"step {row['step_ms']} ms, cache {row['cache_gb_needed']} GB, found {row['found']} "
              f"{[r1[:40], r2[:40]]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
