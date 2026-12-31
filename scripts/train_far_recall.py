#!/usr/bin/env python
"""E42c (2026-12-30): train the reader where it reads. Question windows trained against a kept memory of a long
document (spec docs/experiments_specs/done_success/E42c_far_recall_written_steps.md, plan E42c_plan.md).

One step = one document of scripts/build_far_recall_rows.py (L = 256k / 512k / 1M tokens):
  1. the read part is read once without a gradient, exactly as the long-document question test reads a text (the
     cached decoder's streamed prefill: windows of 65,536 with 8,192 of overlap, bf16 weights, the fast read, carry 64,
     the length scale q_norm x max(1, ln L / ln 262,144));
  2. each window (near text + questions and answers, or the plain continuation) is written after it in one forward
     with a gradient (`IncrementalDecoder.window_states(grad=True)`: the reading layer reads the kept keys and values
     as constants, the window's own queries, keys and values carry the gradient; every layer recomputed in the
     backward); next-token loss on the answers (QA windows, averaged over the step's answer tokens) plus
     --plain_weight x the loss on the plain window (averaged over its tokens); the gradients summed in fp32;
  3. one optimizer step on fp32 master weights (Muon for matrices, AdamW for the rest, clip 1.0), copied back to the
     bf16 model.
The model runs in eval mode throughout (the test's loop rounds; no training-only losses).

Validation (step 0 and every --val_every steps): the builder's held-out sets (the test's own templates on held-out
Common Pile text, 524,288 tokens): far literal value right (the test's a_literal), and the chain written step by
step (evaluation/long_doc_chain_steps.py: the far link's name copied whole, the whole chain).

  uv run python scripts/train_far_recall.py --checkpoint CK --rows ~/dev/far_recall_rows --out Cache/e42c/run1 \\
      --steps 300 --wandb
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import math
import os
import random
import signal
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# flex attention compiles one kernel per row length; past the cache limit it falls back to its dense form, which
# holds the whole score table (6.7 GB at 10.6k tokens: the first run's out-of-memory at step 14, 2026-12-30). The
# windows are padded to a few lengths (PAD) and the limit raised as a guard.
os.environ.setdefault("MC_DYNAMO_CACHE_LIMIT", "512")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

READ_WINDOW, READ_OVERLAP = 65536, 8192
PAD = 512  # windows padded at the end to a multiple of this (no loss there; the read is causal, see the tests)


def padded(ids: list[int], to: int = PAD, tok: int = 0) -> list[int]:
    return list(ids) + [tok] * (-len(ids) % to) if to else list(ids)


def log(*a) -> None:
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *a, flush=True)


_BEAT = [time.time()]


def beat() -> None:
    """Progress: a window, a validation question, a read done."""
    _BEAT[0] = time.time()


def watchdog(limit_s: float) -> None:
    """Every thread's stack to the log and exit 3 if nothing moved for `limit_s` seconds (a hang: the first run sat
    on a lock with the card idle after its start-of-run validation, 2026-12-30 08:47 UTC); `kill -USR1` dumps the
    stacks on demand. Resume with --start and --checkpoint at the last saved step."""
    faulthandler.register(signal.SIGUSR1, all_threads=True)

    def run() -> None:
        while True:
            time.sleep(30)
            if time.time() - _BEAT[0] > limit_s:
                log(f"watchdog: no progress for {time.time() - _BEAT[0]:.0f} s; stacks:")
                faulthandler.dump_traceback(all_threads=True)
                sys.stderr.flush()
                os._exit(3)

    threading.Thread(target=run, daemon=True, name="watchdog").start()


def softcapped(model, h: torch.Tensor) -> torch.Tensor:
    lg = F.linear(h, model.lm_head.weight).float()
    cap = model.config.logit_softcap
    return cap * torch.tanh(lg / cap) if cap else lg


class QScale:
    """The length scale as a forward hook on the reading layer's query norm (× f), so the trained weight stays the
    unscaled one; the test multiplies the weight itself, the same numbers."""

    def __init__(self, model):
        self.f = 1.0
        reader = model.layers[model.config.global_layer_index].attn
        reader.q_norm.register_forward_hook(lambda mod, inp, out: out * self.f if self.f != 1.0 else out)

    def set(self, L: int, ref: int = 262144) -> None:
        self.f = max(1.0, math.log(L) / math.log(ref)) if ref > 0 else 1.0


def load_model(ck: str, carry: int, fast: bool, device: str):
    import nn.concept_tree as ct
    from nn.perceiver_ar_lm import PerceiverARLM

    model = PerceiverARLM.from_pretrained(ck).eval()
    if carry:
        ct.set_tree_carry(model, carry)
    ct.set_fast_read(fast)
    model = model.to(torch.bfloat16).to(device).eval()
    model.gradient_checkpointing = True
    model.checkpoint_in_eval = True
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def read_doc(model, row: np.ndarray, room: int = 256, window: int = READ_WINDOW, overlap: int = READ_OVERLAP):
    """The streamed prefill of `row` (the test's read), without a gradient. Returns the decoder."""
    from nn.incremental import IncrementalDecoder

    dev = next(model.parameters()).device
    L0 = int(len(row))
    S = -(-(L0 + room) // 256) * 256
    buf = torch.zeros((1, S), dtype=torch.long, device=dev)
    buf[0, :L0] = torch.from_numpy(row.astype(np.int64)).to(dev)
    doc = torch.full((1, S), -1, dtype=torch.long, device=dev)
    doc[:, :L0] = 0
    dec = IncrementalDecoder(model)
    with torch.no_grad(), model.open_impl("list"):
        dec.prefill(buf, doc, L0, stream=(window, overlap))
    beat()
    return dec


def answer_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous supervised runs [a, b) of a window's mask (one per answer, in order)."""
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


class Master:
    """fp32 master weights and fp32 gradient sums for a bf16 model."""

    def __init__(self, model):
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.master = [torch.nn.Parameter(p.detach().float().clone()) for p in self.params]
        self.acc = [torch.zeros_like(m) for m in self.master]

    def gather(self) -> None:
        """Add the model's gradients (bf16) to the fp32 sums and free them."""
        for p, a in zip(self.params, self.acc):
            if p.grad is not None:
                a.add_(p.grad.float())
                p.grad = None

    def to_master_grads(self) -> float:
        for m, a in zip(self.master, self.acc):
            m.grad = a
        return float(torch.nn.utils.clip_grad_norm_(self.master, 1.0))

    def push(self) -> None:
        with torch.no_grad():
            for p, m in zip(self.params, self.master):
                p.copy_(m.to(p.dtype))
        for a in self.acc:
            a.zero_()
        for m in self.master:
            m.grad = None


def lr_at(step: int, steps: int, warmup: int, decay_frac: float) -> float:
    """× the peak: linear warm-up, constant, then linear to a tenth over the last `decay_frac` of the steps."""
    if step < warmup:
        return (step + 1) / warmup
    d0 = int(steps * (1 - decay_frac))
    if step < d0:
        return 1.0
    return 1.0 - 0.9 * (step - d0) / max(1, steps - d0)


def train_step(model, dec, d: np.lib.npyio.NpzFile, meta: dict, master: Master, overlap: int,
               plain_weight: float, rng: random.Random, verbose: bool = False) -> dict:
    off, ids_all, mask_all, kinds = d["win_off"], d["win_ids"], d["win_mask"], d["win_kind"]
    dev = next(model.parameters()).device
    n_qa = sum(int(mask_all[off[w]:off[w + 1]].sum()) for w in range(len(kinds)) if kinds[w] < 2)
    n_plain = sum(int(mask_all[off[w]:off[w + 1]].sum()) for w in range(len(kinds)) if kinds[w] == 2)
    _BEAT[1:] = [time.time()]
    order = list(range(len(kinds)))
    rng.shuffle(order)
    st = {"qa_loss": 0.0, "plain_loss": 0.0, "qa_tokens": n_qa, "plain_tokens": n_plain, "by_kind": {}}
    for w in order:
        a, b = int(off[w]), int(off[w + 1])
        ids = torch.tensor(padded(ids_all[a:b].astype(np.int64).tolist()), device=dev)
        mask = np.concatenate([mask_all[a:b], np.zeros(len(ids) - (b - a), mask_all.dtype)])
        pos = np.flatnonzero(mask[1:])                     # state i predicts token i + 1
        if len(pos) == 0:
            continue
        with model.open_impl("list"):
            h = dec.window_states(ids[None], overlap=overlap, grad=True)[0]
        pt = torch.from_numpy(pos).to(dev)
        lg = softcapped(model, h[pt])
        tgt = ids[pt + 1]
        ce = F.cross_entropy(lg, tgt, reduction="none")
        if kinds[w] == 2:
            loss = plain_weight * ce.sum() / max(1, n_plain)
            st["plain_loss"] += float(ce.detach().sum()) / max(1, n_plain)
        else:
            loss = ce.sum() / max(1, n_qa)
            st["qa_loss"] += float(ce.detach().sum()) / max(1, n_qa)
        loss.backward()
        master.gather()
        if kinds[w] < 2:  # exact answers by kind, teacher-forced (argmax right on every answer token)
            right = (lg.argmax(-1) == tgt).cpu().numpy()
            at = {p: i for i, p in enumerate(pos.tolist())}
            qs = meta["windows"][w]["q"]
            runs = answer_runs(mask)
            for q, (r0, r1) in zip(qs, runs):
                ok = all(right[at[p - 1]] for p in range(r0, r1) if (p - 1) in at)
                key = f"{q['kind']}_{'near' if q['near'] else 'far'}"
                c = st["by_kind"].setdefault(key, [0, 0])
                c[0] += int(ok)
                c[1] += 1
        del h, lg, ce, loss
        beat()
        if verbose:
            log(f"  window {w} kind {int(kinds[w])}: {b - a} tokens, {len(pos)} supervised, "
                f"{time.time() - _BEAT[1]:.1f} s")
        _BEAT[1:] = [time.time()]
    return st


def validate(model, qscale: QScale, sets: list[Path], enc, limit: int) -> dict:
    """Far literal (the test's a_literal) and chains written step by step (the far link's name whole, the chain),
    value right teacher-forced, on the builder's held-out sets."""
    from evaluation import long_doc_chain_steps as lcs
    from evaluation import long_doc_questions as ldq
    from evaluation import long_doc_qbuild as qb

    out = {"literal": [0, 0], "name_whole": [0, 0], "chain_steps": [0, 0], "value_after_link": [0, 0]}
    t0 = time.time()
    for sd in sets:
        s = ldq.load_set(sd)
        P, near_len, L = s["meta"]["P"], s["meta"]["near"], s["meta"]["length"]
        qscale.set(L)
        sess = ldq.Session(model, s["planted"], 4096, None)
        near = s["clean"][P:P + near_len].tolist()
        lits = [it for it in s["items"] if it["kind"] == "a_literal"][:limit]
        chains = [it for it in s["items"] if it["kind"] == "e_chain2"][:limit]
        for it in lits:
            ids, n = qb.near_window(s["clean"], P, near_len,
                                    qb.Item(**{k: v for k, v in it.items() if k in qb.Item.__dataclass_fields__}),
                                    evidence=False)
            r = ldq.score_answer(model, sess.ask(padded(ids)), ids, n, it["a_mask"])
            beat()
            out["literal"][0] += r["value_right"]
            out["literal"][1] += 1
        for it in chains:
            ids, parts, _ = lcs.steps_window(near, it, enc)
            r = lcs.score_parts(model, sess.ask(padded(ids)), ids, parts)
            beat()
            out["name_whole"][0] += r[0]["right"]
            out["name_whole"][1] += 1
            out["chain_steps"][0] += int(all(p["right"] for p in r))
            out["chain_steps"][1] += 1
            if r[0]["right"]:
                out["value_after_link"][0] += r[-1]["right"]
                out["value_after_link"][1] += 1
        del sess
        torch.cuda.empty_cache()
    res = {k: round(100.0 * v[0] / v[1], 2) if v[1] else None for k, v in out.items()}
    res["n"] = {k: v[1] for k, v in out.items()}
    res["seconds"] = round(time.time() - t0, 1)
    return res


def save(model, master: Master, opt, out: Path, step: int, tok_dir: str) -> None:
    import shutil

    d = out / f"step{step:04d}.part"     # renamed when whole: --resume takes only finished steps
    d.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():  # the fp32 master weights, saved as the model's own checkpoint (bf16 on load as the test)
        for p, m in zip(master.params, master.master):
            p.data = m.data.to(torch.float32)
        model.save_pretrained(str(d), safe_serialization=True)
        for p, m in zip(master.params, master.master):
            p.data = m.data.to(torch.bfloat16)
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"):
        if (Path(tok_dir) / f).exists():
            shutil.copy(Path(tok_dir) / f, d / f)
    torch.save({"opt": opt.state_dict(), "step": step}, out / "optimizer_last.pt.part")
    (out / "optimizer_last.pt.part").rename(out / "optimizer_last.pt")
    d.rename(out / f"step{step:04d}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--start", type=int, default=0, help="first document index (resume: the step to start at)")
    ap.add_argument("--resume", action="store_true", help="start from the newest saved step in --out, if any")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--adamw_lr", type=float, default=4.5e-6)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--decay_frac", type=float, default=0.3)
    ap.add_argument("--plain_weight", type=float, default=0.25)
    ap.add_argument("--overlap", type=int, default=READ_OVERLAP)
    ap.add_argument("--carry", type=int, default=64)
    ap.add_argument("--reference_read", action="store_true")
    ap.add_argument("--max_windows", type=int, default=0, help="probe: at most this many windows a step (0 = all)")
    ap.add_argument("--lengths", default="", help="probe: only documents of these lengths (comma list)")
    ap.add_argument("--val_every", type=int, default=25)
    ap.add_argument("--val_limit", type=int, default=30)
    ap.add_argument("--no_val", action="store_true")
    ap.add_argument("--save_every", type=int, default=50, help="0: never (a probe)")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--run_name", default="")
    ap.add_argument("--watchdog", type=float, default=900, help="seconds without progress before dumping stacks "
                    "and exiting (0: off)")
    ap.add_argument("--verbose_steps", type=int, default=2, help="log each window's time for the first N steps")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    import nn.perceiver_ar_lm as pal
    from nn.muon import Muon

    pal.MASK_SORT_EAGER_GRAD = True

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = Path(a.rows).expanduser()
    index = json.loads((rows / "train" / "index.json").read_text())
    if a.lengths:
        keep = {int(x) for x in a.lengths.split(",")}
        index = [r for r in index if r["L"] in keep]
    val_sets = sorted((rows / "val").glob("*/meta.json")) if not a.no_val else []
    val_sets = [p.parent for p in val_sets]
    base_ck = a.checkpoint
    if a.resume:  # the newest saved step: its weights, the optimizer saved with it, the same W&B run
        saved = sorted(out.glob("step[0-9][0-9][0-9][0-9]"))
        if saved and (out / "optimizer_last.pt").exists():
            a.checkpoint, a.start = str(saved[-1]), int(saved[-1].name[4:])
            log(f"resume from {saved[-1].name}")
    if a.start >= a.steps:
        log(f"done already ({a.start} of {a.steps} steps)")
        return
    dev = "cuda"
    model = load_model(a.checkpoint, a.carry, not a.reference_read, dev)
    qscale = QScale(model)
    tok = AutoTokenizer.from_pretrained(a.checkpoint)

    def enc(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    if a.watchdog:
        watchdog(a.watchdog)
    master = Master(model)
    opt = Muon(master.master, lr=a.lr, adamw_lr=a.adamw_lr, weight_decay=0.0, follow_schedule=True)
    for g in opt.param_groups:
        g["initial_lr"] = a.lr
    if a.start and (out / "optimizer_last.pt").exists():
        opt.load_state_dict(torch.load(out / "optimizer_last.pt", map_location=dev, weights_only=True)["opt"])
    run = None
    if a.wandb:
        try:
            import wandb

            wid = out / "wandb_id.txt"
            if not wid.exists():
                wid.write_text(wandb.util.generate_id())
            run = wandb.init(project="MrCogito", entity="ksopyla", name=a.run_name or out.name, group="E42c",
                             id=wid.read_text().strip(), resume="allow",
                             job_type="finetune", tags=["e42c", "concept-tree-490m-126.9bt", "far-recall"],
                             settings=wandb.Settings(console="off"),  # no stream wrapping (the first run hung)
                             config={k: (Path(v).name if k in ("checkpoint", "rows", "out") else v)
                                     for k, v in vars(a).items()}     # the project is public: no server paths
                             | {"documents": len(index), "model": "concept-tree-490m-126.9bt"})
        except Exception as e:  # noqa: BLE001 — training goes on without the dashboard
            log(f"wandb off: {e}")
    hist = out / "history.jsonl"
    n_params = sum(p.numel() for p in master.params)
    log(f"E42c: {n_params / 1e6:.1f}M parameters trained, {len(index)} documents, {len(val_sets)} validation sets")

    def emit(rec: dict) -> None:
        with hist.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if run is not None:
            flat = {k: v for k, v in rec.items() if isinstance(v, (int, float))}
            for k, v in (rec.get("val") or {}).items():
                if isinstance(v, (int, float)):
                    flat[f"val/{k}"] = v
            for k, v in (rec.get("exact") or {}).items():
                flat[f"exact/{k}"] = v
            run.log(flat, step=int(rec["step"]))

    if val_sets and a.start == 0 and not (out / "val0.done").exists():
        model.gradient_checkpointing = False
        v = validate(model, qscale, val_sets, enc, a.val_limit)
        model.gradient_checkpointing = True
        log(f"validation step 0: {v}")
        emit({"step": 0, "val": v, "time": time.time()})
        (out / "val0.done").write_text("ok")
    rng = random.Random(1234)
    for step in range(a.start, a.steps):
        r = index[step % len(index)]
        d = np.load(rows / "train" / r["file"])
        meta = json.loads((rows / "train" / r["file"].replace(".npz", ".json")).read_text())
        if a.max_windows:
            keep = list(range(min(a.max_windows - 1, len(d["win_kind"]) - 1))) + [len(d["win_kind"]) - 1]
            off = d["win_off"]
            d = {"win_off": np.asarray([0] + list(np.cumsum([off[w + 1] - off[w] for w in keep]))),
                 "win_ids": np.concatenate([d["win_ids"][off[w]:off[w + 1]] for w in keep]),
                 "win_mask": np.concatenate([d["win_mask"][off[w]:off[w + 1]] for w in keep]),
                 "win_kind": d["win_kind"][keep], "row": d["row"]}
            meta = dict(meta, windows=[meta["windows"][w] for w in keep])
        f_lr = lr_at(step, a.steps, a.warmup, a.decay_frac)
        for g in opt.param_groups:
            g["lr"] = a.lr * f_lr
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        qscale.set(int(r["L"]))
        dec = read_doc(model, d["row"])
        t_read = time.time() - t0
        st = train_step(model, dec, d, meta, master, a.overlap, a.plain_weight, rng,
                        verbose=step < a.start + a.verbose_steps)
        del dec
        t_win = time.time() - t0 - t_read
        gnorm = master.to_master_grads()
        opt.step()
        master.push()
        torch.cuda.empty_cache()
        exact = {k: round(100.0 * c[0] / c[1], 1) for k, c in st["by_kind"].items()}
        far = [c for k, c in st["by_kind"].items() if k.endswith("_far")]
        exact["all_far"] = round(100.0 * sum(c[0] for c in far) / max(1, sum(c[1] for c in far)), 1)
        rec = {"step": step + 1, "doc": r["i"], "L": r["L"], "source": r["source"], "lr": a.lr * f_lr,
               "qa_loss": round(st["qa_loss"], 4), "plain_loss": round(st["plain_loss"], 4),
               "grad_norm": round(gnorm, 3), "read_s": round(t_read, 1), "windows_s": round(t_win, 1),
               "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "exact": exact, "time": time.time()}
        log(f"step {step + 1}/{a.steps} L={r['L']:,} {r['source']}: qa {rec['qa_loss']:.3f} plain "
            f"{rec['plain_loss']:.3f} | far exact {exact['all_far']} % | read {t_read:.0f} s, windows {t_win:.0f} s, "
            f"peak {rec['peak_gb']} GB, grad {gnorm:.2f}")
        if val_sets and (step + 1) % a.val_every == 0:
            model.gradient_checkpointing = False
            rec["val"] = validate(model, qscale, val_sets, enc, a.val_limit)
            model.gradient_checkpointing = True
            log(f"validation step {step + 1}: {rec['val']}")
        emit(rec)
        if a.save_every and ((step + 1) % a.save_every == 0 or step + 1 == a.steps):
            save(model, master, opt, out, step + 1, base_ck)
            log(f"saved step {step + 1}")
    log("done")
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
