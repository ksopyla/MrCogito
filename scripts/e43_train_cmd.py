"""E43: the training command of the graft (E41's tree read in Olmicro's attention layers) or of the matched dense
control (the same rows, steps and optimizer, the base's own dense read), on a built mix re-tokenized for the base
(scripts/retokenize_mix.py). Prints the command (one line); the manifests go under --out.

  uv run python scripts/e43_train_cmd.py --arm graft --base allenai/olmicro-810m-base \
      --mix Cache/e43/m21mix_xl1_natrep_dolma2 --out runs/e43/graft_810m --tokens 600000000 --rows_per_step 4 \
      --gpus 4 --lr 5e-5 [--seq 262144] [--wandb]

Every weight trains: AdamW (β 0.9 / 0.95, WD 0.1, clip 1.0), linear warm-up over 5 % of the steps and linear decay to
0 (Ai2's own stage shape), bf16, gradient checkpointing. The graft's read: `nn/olmicro.py` E41_READ (the arm of E41's
256k stage): each step draws one read for all its rows, bounded on three fifths, summaries-only on two fifths.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def tree_flags(read: dict) -> list[str]:
    out = []
    for k, v in read.items():
        out += [f"--{k}", str(v) if not isinstance(v, bool) else ("True" if v else "False")]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["graft", "control"], required=True)
    ap.add_argument("--base", default="allenai/olmicro-810m-base")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--mix", required=True, help="the re-tokenized mix folder (mix.json, tokenizer/, shards)")
    ap.add_argument("--phase", default="long")
    ap.add_argument("--seq", type=int, default=0, help="row length (0: the phase's own, 262,144)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=float, default=6e8, help="training tokens in the base's tokens")
    ap.add_argument("--rows_per_step", type=int, default=4)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=float, default=0.05, help="share of the steps")
    ap.add_argument("--eval_every", type=int, default=0, help="steps (0: a quarter of the stage)")
    ap.add_argument("--save_every", type=int, default=0, help="steps (0: a quarter of the stage)")
    ap.add_argument("--eval_rows", type=int, default=0, help="cap each source's held-out rows (0: the mix's own)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ce_block", type=int, default=4096)
    ap.add_argument("--read_json", default="", help="override E41_READ keys (JSON)")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--lenient", action="store_true", help="leave out sources with no row at this length")
    a = ap.parse_args()

    from nn.olmicro import E41_READ
    from scripts.run_e33n import mix_manifests

    out = Path(a.out)
    man, mx = mix_manifests(Path(a.mix), out, lenient=a.lenient)
    if a.phase not in man:
        raise SystemExit(f"mix {a.mix} has no phase {a.phase!r}")
    mpath = man[a.phase]
    m = json.loads(mpath.read_text())
    if a.seq:  # a shorter row for the home smoke test: the same sources and rules
        m["seq_len"] = int(a.seq)
    if a.eval_rows:
        for e in m.get("eval", []):
            e["rows"] = min(int(e.get("rows", a.eval_rows)), a.eval_rows)
    mpath.write_text(json.dumps(m, indent=2))
    seq = int(m["seq_len"])
    gpus = max(1, a.gpus)
    accum = max(1, a.rows_per_step // gpus)
    steps = max(1, int(round(a.tokens / (accum * gpus * seq))))
    warm = max(1, int(round(a.warmup * steps)))
    q = max(1, steps // 4)
    launch = ["torchrun", "--standalone", f"--nproc_per_node={gpus}"] if gpus > 1 else ["python"]
    cmd = ["uv", "run", "--no-sync", *launch, "training/train_concept_pretraining.py",
           "--model_family", "graft", "--objective_variant", "causal_lm", "--decoder_type", "causal_ar",
           "--graft_base", a.base, "--graft_revision", a.revision,
           "--graft_read", "tree" if a.arm == "graft" else "dense"]
    if a.arm == "graft":
        read = {**E41_READ, **(json.loads(a.read_json) if a.read_json else {})}
        cmd += tree_flags(read)
    cmd += [
        "--attn_backend", "flex", "--attn_pad_multiple", "1", "--use_liger", "False",
        "--bin_manifest", str(mpath), "--tokenizer_name", str(Path(a.mix) / mx.get("tokenizer", "tokenizer")),
        "--max_seq_length", str(seq), "--batch_packing_mode", "none",
        "--per_device_train_batch_size", "1", "--per_device_eval_batch_size", "1",
        "--gradient_accumulation_steps", str(accum), "--learning_rate", str(a.lr), "--max_steps", str(steps),
        "--lr_scheduler_type", "linear", "--warmup_steps", str(warm),
        "--weight_decay", "0.1", "--adam_beta1", "0.9", "--adam_beta2", "0.95", "--max_grad_norm", "1.0",
        "--optimizer", "adam", "--optim", "adamw_torch_fused", "--bf16", "True", "--logging_steps", "5",
        "--eval_strategy", "steps", "--eval_steps", str(a.eval_every or q), "--eval_on_start", "True",
        "--save_strategy", "steps", "--save_steps", str(a.save_every or q), "--save_total_limit", "2",
        "--output_dir", str(out / a.phase), "--seed", str(a.seed), "--report_to", "wandb" if a.wandb else "none",
        "--overwrite_output_dir", "True", "--disable_tqdm", "True", "--dataloader_num_workers", str(a.workers),
        "--prediction_loss_only", "True", "--chunked_ce_block_size", str(a.ce_block),
        "--gradient_checkpointing", "True", "--z_loss", "0.0",
    ]
    print(json.dumps({"arm": a.arm, "seq": seq, "steps": steps, "rows_per_step": accum * gpus,
                      "tokens": steps * accum * gpus * seq, "warmup": warm, "manifest": str(mpath)}), file=sys.stderr)
    print(" ".join(shlex.quote(c) for c in cmd))


if __name__ == "__main__":
    main()
