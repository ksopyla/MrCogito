"""E41: why a planted number is missed at long range - was its place opened, or opened and not used?

The planted-number test (scripts/e41_long_needle.py, the same texts by the same seed) scores a number as read when
every one of its tokens is predicted. At 128k and beyond the first token is right in nearly every text and a later
one is wrong in a third of them. Each answer token is predicted by its own query, and each query chooses for
itself which tokens of the row it opens. This script records, for every answer token and each of the reading
layer's passes, whether the read opened the two source positions that carry it: the planted token itself and the
one before it (whose context matches the query's). Then:

  place opened, token right   the read works
  place opened, token wrong   the reader has the token and does not use it
  place not opened            the choice of what to open missed (routing)

  uv run python scripts/e41_needle_why.py --checkpoint CK --mix MIX --lengths 131072,262144 --depths 32 --out X.json

One forward per text (a 256k row needs about 9 GB). The model's own read; `--scan` / `--top_down` as in the test.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--mix", required=True, type=Path)
    ap.add_argument("--sources", default="books,arxiv,doab,usgpo,hansard")
    ap.add_argument("--lengths", default="131072,262144")
    ap.add_argument("--depths", type=int, default=32)
    ap.add_argument("--list_from", type=int, default=131072)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--top_down", action="store_true")
    ap.add_argument("--top_k", type=int, default=0, help="tokens a query may open (0: the checkpoint's own, 512)")
    ap.add_argument("--width", type=int, default=0, help="concepts a query ranks for opening (0: the checkpoint's own)")
    ap.add_argument("--rerank", type=int, default=-1,
                    help="the scan's best n concepts are re-ranked by their best member token (tree_rerank); "
                         "default: the checkpoint's own")
    ap.add_argument("--value", default="number", choices=("number", "uuid"),
                    help="what is planted: a 7-digit number, or a UUID (a long value to copy)")
    ap.add_argument("--router", default="",
                    help="a routing-key file from scripts/e41_train_router.py: the scan chooses by it (nn/concept_router.py)")
    ap.add_argument("--oracle", action="store_true",
                    help="a ceiling: the answer queries choose the concepts whose best member token scores highest "
                         "for them by its own key, among every concept they may open (nn/concept_tree.py WATCH)")
    ap.add_argument("--carry", type=int, default=0,
                    help="each later pass of the reading layer also reads the first N tokens every earlier pass "
                         "opened (the model's tree_carry, test time only; 0: off)")
    # 2026-12-07, for rows past 1M (as scripts/e41_long_needle.py reads them): the same texts, the same read
    ap.add_argument("--part", default="",
                    help="I/N: only the texts d with d %% N == I (every text is still drawn: the same texts as the test)")
    ap.add_argument("--stream_from", type=int, default=0,
                    help="rows this long or longer are read window by window (hidden_states_streamed)")
    ap.add_argument("--window", type=int, default=65536)
    ap.add_argument("--overlap", type=int, default=8192)
    ap.add_argument("--q_scale_log", type=int, default=0,
                    help="the reading layer's queries x max(1, ln N / ln REF) for a row of N tokens (0: off)")
    ap.add_argument("--tok_rank_upto", type=int, default=0,
                    help="record each source token's rank among every token only for rows up to this length "
                         "(it scores the whole row per watched query: about 5 GB at 10M); 0: every row")
    ap.add_argument("--walk", action="store_true",
                    help="(2026-12-28) record the walk down per level: whether the node that holds each source "
                         "token was a candidate, was followed, and its rank (nn/concept_tree.py WATCH['walk']); per "
                         "token 'dropped_at': the highest level where its node was a candidate and not followed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    part_i, part_n = (int(x) for x in a.part.split("/")) if a.part else (0, 1)

    from transformers import AutoTokenizer

    import nn.concept_tree as ct
    from e41_long_needle import WORDS, filler, planted
    from nn.concept_tree import set_tree_carry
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
        if isinstance(getattr(mod, "tree", None), dict):
            if a.top_down:
                mod.tree["sparse"] = True
            if a.rerank >= 0:
                mod.tree["rerank"] = a.rerank
            if a.scan:
                mod.tree["scan"] = True
    if a.router:
        from nn.concept_router import attach_router
        attach_router(model, path=a.router)
    reader = model.layers[model.config.global_layer_index].attn
    q_w0 = reader.q_norm.weight.detach().clone() if a.q_scale_log > 0 else None
    if a.carry:
        set_tree_carry(model, a.carry)
    rng = random.Random(a.seed)
    lengths = [int(x) for x in a.lengths.split(",")]
    text = filler(a.mix, a.sources.split(","), max(lengths) + 4096, eot)

    def enc(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    out = {"checkpoint": a.checkpoint, "depths": a.depths, "oracle": a.oracle, "lengths": {}, "router": a.router,
           "part": a.part, "mix": str(a.mix), "q_scale_log": a.q_scale_log, "stream_from": a.stream_from,
           "carry": a.carry}
    for S in lengths:
        if q_w0 is not None:
            f = max(1.0, math.log(S) / math.log(a.q_scale_log))
            with torch.no_grad():
                reader.q_norm.weight.copy_(q_w0 * f)
            print(f"L={S}: queries x{f:.4f} (log length scale, ref {a.q_scale_log})", flush=True)
        rows = []
        for d in range(a.depths):
            word = rng.choice(WORDS)
            needle, ask, ans = (enc(t) for t in planted(rng, word, a.value))
            body = S - 1 - len(needle) - len(ask) - len(ans)
            off = rng.randrange(0, max(len(text) - body, 1))
            fill = text[off:off + body].tolist()
            at = int((d + 0.5) / a.depths * body)
            if d % part_n != part_i:
                continue
            ids = [eot] + fill[:at] + needle + fill[at:] + ask + ans
            n = len(ans)
            k = next((i for i in range(len(needle) - n + 1) if needle[i:i + n] == ans), None)
            if k is None:  # the number splits differently inside the sentence: no token-by-token source
                continue
            p0 = 1 + at + k                                     # the row position of the number's first token
            x = torch.tensor(ids, device="cuda")[None]
            ct.WATCH = {"q0": S - n - 1, "pos": torch.arange(p0 - 1, p0 + n), "log": [], "mass": [], "rank": [],
                        "oracle": a.oracle, "top": True}
            if not a.tok_rank_upto or S <= a.tok_rank_upto:
                ct.WATCH["tok_rank"] = []
            if a.walk:
                ct.WATCH["walk"] = []
            try:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    with model.open_impl("list" if S >= a.list_from else None):
                        if a.stream_from and S >= a.stream_from:
                            h = model.hidden_states_streamed(x, window=a.window, overlap=a.overlap,
                                                             keep_last=n + 1)[0][:-1]
                        else:
                            h = model.hidden_states(x)[0][S - n - 1:S - 1]
                    pred = torch.nn.functional.linear(h.float(), model.lm_head.weight.float()).argmax(-1).tolist()
                log, mass, ranks = ct.WATCH["log"], ct.WATCH["mass"], ct.WATCH["rank"]
                tranks = ct.WATCH.get("tok_rank", [])
                walk = ct.WATCH.get("walk", [])
            finally:
                ct.WATCH = None
            # per pass of the reading layer: [n answer queries, n + 1 source positions]
            passes, opened_n = [], []
            for qp, hit, cnt in log:
                m = torch.zeros(n, n + 1, dtype=torch.bool)
                c = torch.zeros(n, dtype=torch.long)
                for i, q in enumerate(qp.tolist()):
                    j = q - (S - n - 1)
                    if 0 <= j < n:
                        m[j] = hit[0, i]
                        c[j] = cnt[0, i]
                passes.append(m)
                opened_n.append(c)
            # where each answer query's attention went, per pass: {part: [n, h]}, "tgt": [n, h, n + 1]
            att = []
            for qp, rec in mass:
                m = {k: torch.zeros(n, *v.shape[2:]) for k, v in rec.items()}
                for i, q in enumerate(qp.tolist()):
                    j = q - (S - n - 1)
                    if 0 <= j < n:
                        for k, v in rec.items():
                            m[k][j] = v[0, i]
                att.append(m)
            # the scan rank of the concept that holds each answer token's source, per pass (-1: not scored)
            rk = []
            for qp, r_ in ranks:
                m = torch.full((n,), -1, dtype=torch.long)
                for i, q in enumerate(qp.tolist()):
                    j = q - (S - n - 1)
                    if 0 <= j < n:
                        m[j] = r_[0, i, j + 1]
                rk.append(m)
            # the same for the source token itself among every token the query may open (an exact choice's rank)
            trk = []
            for qp, r_ in tranks:
                m = torch.full((n,), -1, dtype=torch.long)
                for i, q in enumerate(qp.tolist()):
                    j = q - (S - n - 1)
                    if 0 <= j < n:
                        m[j] = r_[0, i, j + 1]
                trk.append(m)
            def tops(j: int) -> list:
                """Per pass, the copying head's (most attention on the token to copy) best opened tokens: position,
                share, token id, and where it is (the token itself, the one before, elsewhere in the number, or
                outside it with the predicted id / the answer's id / another id); and its largest summary share."""
                res = []
                for m in att:
                    if "top_w" not in m:
                        res.append(None)
                        continue
                    hb = int(m["tgt"][j, :, j + 1].argmax())
                    lst = []
                    for w_, ps in zip(m["top_w"][j, hb].tolist(), m["top_pos"][j, hb].round().long().tolist()):
                        tid = ids[ps] if 0 <= ps < len(ids) else -1
                        where = ("token" if ps == p0 + j else "before" if ps == p0 + j - 1 else
                                 "number" if p0 - 1 <= ps < p0 + n else
                                 "pred_id" if tid == pred[j] else "ans_id" if tid == ans[j] else "other")
                        lst.append([ps, round(w_, 4), tid, where])
                    res.append({"head": hb, "top": lst, "sum_max": round(float(m["sum_max"][j, hb]), 4)})
                return res

            # the walk down, per answer query and pass: {level: [candidate, followed, rank, candidates, followed
            # nodes]} for the node that holds the token to copy (source column j + 1). A pass is a run of records
            # with falling levels (one chunk of one call of the reading layer)
            wk = [[] for _ in range(n)]
            prev, cur = None, None
            for lv, qs, _anc, is_c, is_f, rank_, n_c, n_f in walk:
                if prev is None or lv >= prev:
                    cur = {}
                    for i, q in enumerate(qs.tolist()):
                        j = q - (S - n - 1)
                        if 0 <= j < n:
                            cur.setdefault(j, {})
                            if not wk[j] or wk[j][-1] is not cur[j]:
                                wk[j].append(cur[j])
                prev = lv
                for i, q in enumerate(qs.tolist()):
                    j = q - (S - n - 1)
                    if 0 <= j < n and j in cur:
                        cur[j][lv] = [bool(is_c[0, i, j + 1]), bool(is_f[0, i, j + 1]), int(rank_[0, i, j + 1]),
                                      int(n_c[0, i]), int(n_f[0, i])]

            def dropped(levels: dict):
                """The highest level where the token's node was a candidate and not followed; "kept" if followed
                at every level it was a candidate; "absent" if never a candidate."""
                if not any(v[0] for v in levels.values()):
                    return "absent"
                for lv in sorted(levels, reverse=True):
                    if levels[lv][0] and not levels[lv][1]:
                        return lv
                return "kept"

            toks = []
            for j in range(n):
                # the source of answer token j: positions p0 + j - 1 (context) and p0 + j (the token) = columns j, j + 1
                toks.append({"right": pred[j] == ans[j], "pred": pred[j], "ans": ans[j], "tops": tops(j),
                             "token_opened": [bool(m[j, j + 1]) for m in passes],
                             "before_opened": [bool(m[j, j]) for m in passes],
                             "any_of_number_opened": [bool(m[j].any()) for m in passes],
                             "opened": [int(c[j]) for c in opened_n],
                             "scan_rank": [int(m[j]) for m in rk],
                             "token_rank": [int(m[j]) for m in trk],
                             # per pass: the best head's share on the token to copy, on the one before it, on
                             # the whole number; and the heads' mean share by part
                             "on_token": [round(float(m["tgt"][j, :, j + 1].max()), 4) for m in att],
                             "on_before": [round(float(m["tgt"][j, :, j].max()), 4) for m in att],
                             "on_number": [round(float(m["tgt"][j].sum(-1).max()), 4) for m in att],
                             "on_other_digit": [round(float((m["tgt"][j].sum(-1) - m["tgt"][j, :, j + 1]
                                                             - m["tgt"][j, :, j]).max()), 4) for m in att],
                             "parts": [{k: round(float(m[k][j].mean()), 4) for k in ("win", "sink", "open", "sum")}
                                       for m in att],
                             "walk": [{str(k): v for k, v in sorted(p_.items(), reverse=True)} for p_ in wk[j]],
                             "dropped_at": [dropped(p_) for p_ in wk[j]]})
            rows.append({"depth": d, "at": at, "n": n, "tokens": toks, "all": pred == ans})
            print(f"L={S} depth {d + 1}/{a.depths}: " + " ".join(
                ("+" if t["right"] else "-") + ("o" if any(t["token_opened"]) else ".")
                + (str(t["dropped_at"][-1])[0] if t["dropped_at"] else "") for t in toks), flush=True)

        def frac(xs):
            xs = list(xs)
            return [sum(xs), len(xs)]

        summ = {"texts": len(rows), "all_digits": sum(r["all"] for r in rows), "passes": len(rows[0]["tokens"][0]["opened"]) if rows else 0}
        every = [(j, t) for r in rows for j, t in enumerate(r["tokens"])]
        for name, sel in (("first", [t for j, t in every if j == 0]), ("later", [t for j, t in every if j > 0])):
            op = [t for t in sel if any(t["token_opened"])]
            no = [t for t in sel if not any(t["token_opened"])]
            summ[name] = {"right": frac(t["right"] for t in sel),
                          "token_opened_any_pass": frac(any(t["token_opened"]) for t in sel),
                          "token_opened_last_pass": frac(t["token_opened"][-1] for t in sel if t["token_opened"]),
                          "before_opened_any_pass": frac(any(t["before_opened"]) for t in sel),
                          "right_when_opened": frac(t["right"] for t in op),
                          "right_when_not_opened": frac(t["right"] for t in no),
                          "mean_tokens_opened": round(sum(sum(t["opened"]) / max(len(t["opened"]), 1) for t in sel)
                                                      / max(len(sel), 1), 1)}
            if a.walk:  # the last pass: where the walk dropped each token's node, and how often it was right then
                dr = {}
                for t in sel:
                    key = str(t["dropped_at"][-1]) if t["dropped_at"] else "none"
                    dr.setdefault(key, [0, 0])
                    dr[key][0] += int(t["right"])
                    dr[key][1] += 1
                summ[name]["dropped_at_last_pass_right_of"] = dr
            for lab, grp in (("right", [t for t in sel if t["right"]]), ("wrong", [t for t in sel if not t["right"]])):
                if grp and grp[0].get("on_token"):
                    mean = lambda f: round(sum(f(t) for t in grp) / len(grp), 4)
                    summ[name][f"attention_when_{lab}"] = {
                        "n": len(grp),
                        "best_head_on_token_max_over_passes": mean(lambda t: max(t["on_token"])),
                        "best_head_on_before_max_over_passes": mean(lambda t: max(t["on_before"])),
                        "best_head_on_other_digit_max_over_passes": mean(lambda t: max(t["on_other_digit"])),
                        "last_pass_parts": {k: mean(lambda t, k=k: t["parts"][-1][k]) for k in ("win", "sink", "open", "sum")}}
        out["lengths"][str(S)] = {"summary": summ, "rows": rows}
        print(f"L={S}: {json.dumps(summ)}", flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
