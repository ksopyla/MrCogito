"""E41: one number hidden in a very long text (64k to 1M tokens and beyond), read through the tree.

The card protocol stops at 128k (no held-out document is longer, and the concept read's per-query table is 4 GB
there). The tree read has a path without tables (`open_impl list`, automatic past the table's limit), so this
script measures what the vision asks for: does a reader that holds about a thousand entries still find one fact
in a text of a million tokens?

A row: held-out documents of a built mix (SmolLM2 tokens), joined into one text of the asked length (no document
of the test set is 1M tokens long, so the filler is several books in a row: fine for a lookup, not a measure of
book understanding); RULER's number needle ("One of the special magic numbers for <word> is: <7 digits>.") planted
at a depth; RULER's question at the end. The answer is scored teacher-forced: the model's greedy prediction at
each answer position given the true prefix (all digits right; first token right). With --generate N (2026-12-08) it
is also scored as RULER scores it: the model decodes up to the answer's tokens + N, and the row is read when the
number appears in what it said (a model that starts " the number is ..." is a miss teacher-forced, read here).

  uv run python scripts/e41_long_needle.py --checkpoint CK --mix DIR_WITH_VAL_SHARDS --lengths 65536,262144,1048576 \
      --depths 8 --modes on,tree64,tree16,descent16 --out needle.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WORDS = ["amber", "willow", "copper", "falcon", "harbor", "meadow", "quartz", "saffron", "thistle", "velvet",
         "juniper", "lantern", "marble", "nectar", "orchid", "pebble"]


def planted(rng, word: str, kind: str) -> tuple[str, str, str]:
    """The planted sentence, the question and the answer text. `number`: 7 digits; `uuid`: a version-4 UUID (36
    characters, RULER's niah_single_3 value: about 20 tokens that also occur all over ordinary text)."""
    import uuid

    if kind == "uuid":
        value, noun = str(uuid.UUID(int=rng.getrandbits(128), version=4)), "uuid"
    else:
        value, noun = "".join(rng.choice("0123456789") for _ in range(7)), "number"
    return (f" One of the special magic {noun}s for {word} is: {value}.",
            f"\nWhat is the special magic {noun} for {word} mentioned in the provided text? "
            f"The special magic {noun} for {word} mentioned in the provided text is", f" {value}")


def token_margins(logits: torch.Tensor, want: list[int], cap: float | None) -> list[dict]:
    """How sure the model was at each answer position (2026-12-24): `logits` [n, V] before the cap, as the scorer
    takes its argmax; `want` the answer's n tokens. Per position: `said` (the argmax, the scored prediction), `gap`
    (the right token's logit minus the best other token's, after the cap as the model's forward gives them:
    positive = right by that much, negative = wrong by that much; the units of check_stream_parity's top-2 gap,
    where reordered float ops alone flip tokens with gaps of 0.03-0.06 in bf16), `rank` of the right token (0 =
    the first choice), and the natural-log probabilities of the right token and of the one said."""
    lg = logits.float()
    said = lg.argmax(-1)
    lg = cap * torch.tanh(lg / cap) if cap else lg
    lp = torch.log_softmax(lg, -1)
    out = []
    for i, w in enumerate(want):
        row = lg[i]
        others = row.clone()
        others[w] = float("-inf")
        out.append({"want": int(w), "said": int(said[i]), "gap": round(float(row[w] - others.max()), 4),
                    "rank": int((row > row[w]).sum()), "logp_want": round(float(lp[i, w]), 4),
                    "logp_said": round(float(lp[i, said[i]]), 4)})
    return out


def filler(mix: Path, sources: list[str], need: int, eot: int) -> np.ndarray:
    """`need` tokens of held-out text: the sources' val shards in turn, document marks dropped."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--mix", required=True, type=Path, help="a built mix folder with <source>_val_*.bin (SmolLM2)")
    ap.add_argument("--sources", default="books,arxiv,doab,usgpo,hansard")
    ap.add_argument("--lengths", default="65536,262144")
    ap.add_argument("--depths", type=int, default=8)
    ap.add_argument("--modes", default="on,tree64,tree16,descent16")
    ap.add_argument("--list_from", type=int, default=131072, help="rows this long or longer read without tables")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--stream_from", type=int, default=0,
                    help="rows this long or longer are read window by window (hidden_states_streamed: the far "
                         "read's keys and values carried along), so a 1M row fits a 24 GB card; 0 = never. Needs "
                         "bounded reads by descent (modes descent<N>, or a top-down model's own read)")
    ap.add_argument("--window", type=int, default=65536)
    ap.add_argument("--overlap", type=int, default=8192)
    ap.add_argument("--scan", action="store_true",
                    help="tokens are opened from the best concepts of the whole row (tree_scan) whatever the "
                         "checkpoint's config says; the followed nodes bound the summaries")
    ap.add_argument("--span", type=int, default=-1,
                    help="an opened token brings this many tokens after it (tree_span; top-down read); default: "
                         "the checkpoint's own")
    ap.add_argument("--top_down", action="store_true",
                    help="bounded reads by descent go through the top-down path (tree_sparse) whatever the "
                         "checkpoint's config says")
    ap.add_argument("--top_k", type=int, default=0, help="tokens a query may open (0: the checkpoint's own, 512)")
    ap.add_argument("--width", type=int, default=0, help="concepts a query ranks for opening (0: the checkpoint's own)")
    ap.add_argument("--rerank", type=int, default=-1,
                    help="the scan's best n concepts are re-ranked by their best member token (tree_rerank); "
                         "default: the checkpoint's own")
    ap.add_argument("--value", default="number", choices=("number", "uuid"),
                    help="what is planted: a 7-digit number, or a UUID (a long value to copy)")
    ap.add_argument("--q_scale", type=float, default=1.0,
                    help="the reading layer's queries multiplied by this (its q_norm weight): every logit of the "
                         "tree read sharper by the factor; a test-time check against dilution as the row grows "
                         "(e.g. log(n) / log(262144) = 1.11 at 1M)")
    ap.add_argument("--q_scale_log", type=int, default=0,
                    help="REF > 0: the reading layer's queries also multiplied, per row length N, by max(1, log N / "
                         "log REF) - SSMax's length scale, 1 inside the training length (REF = 262144: 1.055 at 512k, "
                         "1.11 at 1M, 1.17 at 2M); on top of --q_scale")
    ap.add_argument("--per_block", type=int, default=0,
                    help="concepts per block of the reading layer (concept_per_block; 0: the checkpoint's own, 64 "
                         "per 512 tokens = 8 tokens a concept). The grouping and the summaries are statistics of the "
                         "keys, so a finer grouping (sharper summaries, a longer scan) needs no training")
    ap.add_argument("--router", default="",
                    help="a routing-key file from scripts/e41_train_router.py: the scan chooses by it (nn/concept_router.py)")
    ap.add_argument("--part", default="",
                    help="I/N: read only the texts d with d %% N == I (every text is still drawn, so the parts of one "
                         "call's lengths and seed are the same texts as a whole run, split across cards)")
    ap.add_argument("--generate", type=int, default=0,
                    help="N > 0: also score the answer as RULER does - greedy decoding of up to (the answer's tokens "
                         "+ N) tokens after the question, stopped at the end of text or as soon as the number "
                         "appears; the row counts as read when the number appears in what was said. Rows read window "
                         "by window decode by reading the last window again per token "
                         "(evaluation/streamed_generate.py); shorter rows use the cached decoder (nn/incremental.py)")
    ap.add_argument("--carry", type=int, default=0,
                    help="N > 0 (2026-12-08): each later pass of the reading layer also reads the first N tokens every "
                         "earlier pass opened for the same query (nn/concept_tree.py set_tree_carry; test time only). "
                         "At 10M the published model opens a planted number on its first passes and drops it later")
    ap.add_argument("--carry_mode", default="add", choices=["add", "replace"],
                    help="(2026-12-09) add: beside each later pass's own choice; replace: the first --carry_upto "
                         "passes choose, every later pass reads only their places")
    ap.add_argument("--carry_upto", type=int, default=2)
    ap.add_argument("--slice_blocks", type=int, default=0,
                    help="(2026-12-19) streamed rows: build each window's concepts and member links this many "
                         "blocks at a time (nn/concept_tree.py set_stream_slice; the same read, a fraction of the "
                         "peak memory, so 10M fits a 24 GB card). 0: the whole-row build")
    ap.add_argument("--scan_passes", type=int, default=0,
                    help="2026-12-22, changes the read: only the first N passes of the reading loop scan every "
                         "closed concept (nn.concept_tree.set_scan_passes); 0: every pass")
    ap.add_argument("--no_scan", action="store_true",
                    help="2026-12-22, changes the read: no pass scans (the walk down the tree alone chooses)")
    ap.add_argument("--loop_rounds", type=int, default=0,
                    help="2026-12-22, changes the model's output: run only the first N passes of the reading loop "
                         "(the model's `_loop_rounds_override`: what a pass costs and what it buys); 0: all")
    ap.add_argument("--scan_kernel", default="", choices=["", "ieee", "tf32x3", "fp16"],
                    help="SCAN_KERNEL: the scan as one fused Triton kernel (fp16: with a proved choice)")
    ap.add_argument("--member_kernel", action="store_true", help="MEMBER_KERNEL: the re-rank as one fused kernel")
    ap.add_argument("--gather_kernel", action="store_true", help="GATHER_KERNEL: the read's per-query gathers fused")
    ap.add_argument("--mix_kernel", action="store_true", help="MIX_KERNEL: the read's softmax with its parts kept apart")
    ap.add_argument("--open_kernel", action="store_true", help="OPEN_KERNEL: the opened tokens placed by one kernel")
    ap.add_argument("--scan_pre", type=int, default=0,
                    help="2026-12-22: nn.concept_tree.SCAN_PRE (half-precision products choose N x the candidates, "
                         "fp32 scores decide, an unsafe margin is scanned in fp32); 0: off")
    ap.add_argument("--first_code", action="store_true",
                    help="2026-12-22: the streamed read and the scan as first written (every window groups the "
                         "whole row again, a product per head): the reference of the long-session changes")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    part_i, part_n = (int(x) for x in a.part.split("/")) if a.part else (0, 1)

    from transformers import AutoTokenizer

    from contextlib import nullcontext

    from evaluation.long_context_use import memory_mode
    from evaluation.streamed_generate import StreamedPrefix, grid_starts, recompute_greedy
    from nn.perceiver_ar_lm import PerceiverARLM

    tok = AutoTokenizer.from_pretrained(a.checkpoint)
    model = PerceiverARLM.from_pretrained(a.checkpoint).cuda().eval()
    eot = int(model.config.eos_token_id if model.config.eos_token_id is not None else 0)
    for mod in model.modules():
        c_ = getattr(mod, "concept", None)
        if isinstance(c_, dict) and "top_k" in c_:
            if a.top_k:
                c_["top_k"] = a.top_k
            if a.width:
                c_["width"] = a.width
            if a.per_block:
                c_["per_block"] = a.per_block
        if isinstance(getattr(mod, "tree", None), dict):
            if a.top_down:
                mod.tree["sparse"] = True
            if a.rerank >= 0:
                mod.tree["rerank"] = a.rerank
            if a.scan:
                mod.tree["scan"] = True
            if a.span >= 0:
                mod.tree["span"] = a.span
    if a.router:
        from nn.concept_router import attach_router
        attach_router(model, path=a.router)
    if a.carry:
        from nn.concept_tree import set_tree_carry
        set_tree_carry(model, a.carry, mode=a.carry_mode, upto=a.carry_upto)
    if a.slice_blocks:
        from nn.concept_tree import set_stream_slice
        set_stream_slice(model, a.slice_blocks)
    import nn.concept_tree as tree_mod
    if a.loop_rounds:
        model._loop_rounds_override = int(a.loop_rounds)
    if a.scan_passes:
        tree_mod.set_scan_passes(model, a.scan_passes)
    if a.no_scan:
        for mod in model.modules():
            if isinstance(getattr(mod, "tree", None), dict):
                mod.tree["scan"] = False
    if a.scan_pre:
        tree_mod.SCAN_PRE = a.scan_pre
    if a.scan_kernel:
        tree_mod.SCAN_KERNEL = a.scan_kernel
    if a.member_kernel:
        tree_mod.MEMBER_KERNEL = True
    if a.gather_kernel:
        tree_mod.GATHER_KERNEL = True
    if a.mix_kernel:
        tree_mod.MIX_KERNEL = True
    if a.open_kernel:
        tree_mod.OPEN_KERNEL = True
    if a.first_code:
        tree_mod.set_stream_reuse(model, False)
        tree_mod.SCAN_FAST = False
        tree_mod.CHUNK_ROOM, tree_mod.SCAN_ELEMS = 0.0, 0
    # the reading layer (the global layer: the tree, the concept memory, the topic index, full attention): the
    # test-time scales multiply its queries (q_norm's weight), so every logit of the far read is sharper by the factor
    reader = model.layers[model.config.global_layer_index].attn
    if a.q_scale != 1.0:
        with torch.no_grad():
            reader.q_norm.weight.mul_(a.q_scale)
    rng = random.Random(a.seed)
    lengths = [int(x) for x in a.lengths.split(",")]
    text = filler(a.mix, a.sources.split(","), max(lengths) + 4096, eot)
    distinct = sum(int((np.fromfile(f, dtype=np.uint16, offset=256 * 4) != eot).sum()) for s in a.sources.split(",")
                   for f in glob.glob(str(a.mix / f"{s}_val_*.bin")))
    print(f"filler: {distinct} distinct tokens for rows up to {max(lengths)} "
          f"({'no repeats' if distinct >= max(lengths) else f'repeated x{max(lengths) / distinct:.1f}'})", flush=True)
    out = {"checkpoint": a.checkpoint, "lengths": {}, "modes": a.modes.split(","), "depths": a.depths,
           "q_scale": a.q_scale, "q_scale_log": a.q_scale_log, "per_block": a.per_block, "router": a.router,
           "part": a.part, "mix": str(a.mix), "filler_distinct_tokens": distinct, "generate": a.generate,
           "carry": a.carry, "carry_mode": a.carry_mode, "carry_upto": a.carry_upto,
           "slice_blocks": a.slice_blocks, "scan_passes": a.scan_passes, "no_scan": a.no_scan,
           "scan_pre": a.scan_pre, "scan_kernel": a.scan_kernel, "member_kernel": a.member_kernel, "gather_kernel": a.gather_kernel, "mix_kernel": a.mix_kernel, "open_kernel": a.open_kernel, "first_code": a.first_code, "loop_rounds": a.loop_rounds}

    def enc(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    def answer(pre, prompt: torch.Tensor, new: int, value: str) -> list[int]:
        """RULER's scoring: greedy decoding after the question, stopped at the end of text or once the number is
        said. A long row: its kept windowed read (`pre`); a shorter one: the cached decoder, or a full forward per
        token for a read the cache does not reproduce."""
        def stop(said: list[int]) -> bool:
            return value in tok.decode(said)

        if pre is not None:
            return pre.greedy(prompt[:, pre.lo:], new, eos=eot, stop=stop), "window"
        from nn.incremental import IncrementalDecoder
        try:
            dec = IncrementalDecoder(model)
        except NotImplementedError:
            return recompute_greedy(model, prompt, new, eos=eot, stop=stop), "recompute"
        L0 = prompt.shape[1]
        buf = torch.full((1, L0 + new), eot, dtype=prompt.dtype, device=prompt.device)
        buf[:, :L0] = prompt
        doc = torch.full_like(buf, -1)
        doc[:, :L0] = 0
        return dec.greedy(buf, doc, L0, new, eos=eot,
                          check=lambda o, t, done: done | stop(o[0, L0:t].tolist()))[0, L0:].tolist(), "cached"

    qn = [(reader.q_norm, reader.q_norm.weight.detach().clone())] if a.q_scale_log > 0 else []
    for S in lengths:
        if qn:
            f = max(1.0, math.log(S) / math.log(a.q_scale_log))
            with torch.no_grad():
                for norm, w0 in qn:
                    norm.weight.copy_(w0 * f)
            print(f"L={S}: queries x{f:.4f} (log length scale, ref {a.q_scale_log})", flush=True)
        res = {m: {"all": 0, "first": 0, "rest": 0, "said": {}, "seconds": 0.0, "n": 0, "tok": 0, "toks": 0,
                   "gen": 0, "gen_first": 0, "gen_seconds": 0.0, "replies": [], "margins": []} for m in out["modes"]}
        for d in range(a.depths):
            word = rng.choice(WORDS)
            needle_t, ask_t, ans_t = planted(rng, word, a.value)
            needle, ask, ans = enc(needle_t), enc(ask_t), enc(ans_t)
            value = ans_t.strip()
            body = S - 1 - len(needle) - len(ask) - len(ans)
            off = rng.randrange(0, max(len(text) - body, 1))
            fill = text[off:off + body].tolist()
            at = int((d + 0.5) / a.depths * body)
            if d % part_n != part_i:
                continue
            ids = [eot] + fill[:at] + needle + fill[at:] + ask + ans
            x = torch.tensor(ids, device="cuda")[None]
            n = len(ans)
            streamed = bool(a.stream_from and S >= a.stream_from)
            for m in out["modes"]:
                torch.cuda.synchronize()
                t0 = time.time()
                pre = None

                def states():  # the states that predict the answer's tokens: positions S − n − 1 … S − 2
                    if pre is not None:  # the kept read of the windows before the last, then the last window
                        return pre.states(x[:, pre.lo:])[0][S - n - 1 - pre.lo:S - 1 - pre.lo]
                    if streamed:
                        return model.hidden_states_streamed(x, window=a.window, overlap=a.overlap,
                                                            keep_last=n + 1)[0][:-1]
                    return model.hidden_states(x)[0][S - n - 1:S - 1]

                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    with model.open_impl("list" if S >= a.list_from else None), \
                            (nullcontext() if m == "on" else memory_mode(model, m)):
                        if a.generate and streamed:  # the streamed read's grid: its last window start before the answer
                            upto = [s for s in grid_starts(S, a.window, a.overlap) if s <= S - n][-1]
                            pre = StreamedPrefix(model, x, upto, window=a.window, overlap=a.overlap)
                        h = states()
                        logits = torch.nn.functional.linear(h.float(), model.lm_head.weight.float())
                        pred = logits.argmax(-1).tolist()
                        margins = token_margins(logits, ans, model.config.logit_softcap)
                        torch.cuda.synchronize()
                        t1 = time.time()
                        if a.generate:
                            said, how = answer(pre, x[:, :S - n], n + a.generate, value)
                torch.cuda.synchronize()
                r = res[m]
                if a.generate:
                    reply = tok.decode([t for t in said if t != eot])
                    r["gen"] += int(value in reply)
                    r["gen_first"] += int(said[:1] == pred[:1])
                    r["gen_seconds"] += time.time() - t1
                    r["replies"].append({"depth": d, "said": reply, "read": value in reply, "tokens": len(said), "decoder": how,
                                         "number": value})
                    t0 += time.time() - t1                                   # `seconds`: the teacher-forced read
                r["all"] += int(pred == ans)
                r["first"] += int(pred[0] == ans[0])
                # `rest`: every token after the first right (the first one given). The planted sentence reads
                # "... is: 1234567." and the question ends "... is": a reader that copies the sentence says ":"
                # first and then the digits, which `all` counts as a miss although the number was found and read
                # (RULER, which generates and looks for the number in the output, counts it as read). `said`:
                # what was said first when it was not the number's first token.
                r["rest"] += int(pred[1:] == ans[1:])
                r["tok"] += sum(int(p == t) for p, t in zip(pred[1:], ans[1:]))
                r["toks"] += len(ans) - 1
                if pred[0] != ans[0]:
                    w = tok.decode([pred[0]])
                    r["said"][w] = r["said"].get(w, 0) + 1
                r["seconds"] += time.time() - t0
                r["n"] += 1
                r["margins"].append({"depth": d, "number": value, "tokens": [
                    {**t, "want_text": tok.decode([t["want"]]), "said_text": tok.decode([t["said"]])} for t in margins]})
            print(f"L={S} depth {d + 1}/{a.depths}: " + "  ".join(
                f"{m} {res[m]['all']}/{res[m]['n']} ({res[m]['seconds'] / res[m]['n']:.0f}s)" for m in out["modes"])
                + "   after the first: " + " ".join(f"{res[m]['rest']}" for m in out["modes"])
                + "   later tokens right: " + " ".join(f"{res[m]['tok']}/{res[m]['toks']}" for m in out["modes"])
                + ("   said the number: " + " ".join(f"{res[m]['gen']}/{res[m]['n']} "
                                                     f"({res[m]['gen_seconds'] / res[m]['n']:.0f}s)"
                                                     for m in out["modes"]) if a.generate else ""),
                flush=True)
        out["lengths"][str(S)] = {m: {"all_digits": r["all"] / max(r["n"], 1), "first_token": r["first"] / max(r["n"], 1),
                                      "digits_after_first": r["rest"] / max(r["n"], 1), "said_first_instead": r["said"],
                                      "later_tokens_right": r["tok"] / max(r["toks"], 1), "later_tokens": r["toks"],
                                      "seconds_per_row": r["seconds"] / max(r["n"], 1), "rows": r["n"],
                                      "per_token": r["margins"],
                                      **({"said_the_number": r["gen"] / max(r["n"], 1),
                                          "said_first_is_the_teacher_forced_first": r["gen_first"] / max(r["n"], 1),
                                          "decode_seconds_per_row": r["gen_seconds"] / max(r["n"], 1),
                                          "replies": r["replies"]} if a.generate else {})}
                                  for m, r in res.items()}
        out["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out["lengths"], indent=1))


if __name__ == "__main__":
    main()
