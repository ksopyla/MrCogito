#!/bin/bash
# E42 trunk (docs/experiments_specs/ahead/E42_concept_tree_05b.md; author 2026-12-19: "Go, cap $4,000"): the 0.5B
# concept tree from scratch on m21mix_v6 (the v5 trunk's sources at 85 % + reasoning traces at 15 %), rows of 4,096,
# 524,288 tokens a step, Muon at the peak chosen in pre-flight P2 (held after a 1 % warm-up; the decay stage decays).
# The trunk's rows read as normal (every node followed; the bounded top-down read and the trained carry are the
# decay and long stages' read), the thinking loop's T drawn per step from {1, 2, 3}. Checkpoints every 954 steps
# (0.5B tokens) go to S3 (a relaunched spot node resumes); trunk_done.json marks the end (E33N_STOP_AFTER=trunk), and
# the decay and long stages follow from the final weights in their own launch.
# Usage (launch.sh JOB words): infra/aws/jobs/e42_trunk.sh SIZE ARM MUON_PEAK [TOKENS]
#   MC_SPOT=1 MC_BUDGET_USD=4000 MC_SPEND_NAME_PREFIX=e42 bash infra/aws/keep_running.sh e42-trunk 40 \
#     "infra/aws/jobs/e42_trunk.sh m490d e42 0.01" claude/tree-05b-8ec331 p5.48xlarge \
#     runs/e42/e33n_m490d_e42_muon0.01-trunk_tok1.5e11_seed42/trunk_done.json
# Results: s3://BUCKET/runs/e42/e33n_<SIZE>_<ARM>_muon<PEAK>-trunk_tok<TOKENS>_seed42/
set -uo pipefail
SIZE="${1:?size (m490d or m505w)}"; ARM="${2:?arm (e42 or e42_carry)}"; PEAK="${3:?Muon peak}"; TOK="${4:-1.5e11}"
export E38_SIZE="$SIZE" E38_MIX="${E42_MIX:-m21mix_v6}" E38_OPT="muon:$PEAK" E38_EXPERIMENT=E42 E38_TRUNK_TOKENS="$TOK" \
  E38_TAG=trunk E38_PLAIN_NOTE="from scratch, reasoning traces 15 %"
# (2026-12-19 profile: 16 rows a pass +11 % tokens/s over 8 on one H100, 48 GB with layer recomputation)
# 16 rows of 4,096 a card, one pass a step on one 8-card node (128 rows, 524,288 tokens a step). Two nodes over TCP
# (2026-12-20, MC_NODES=2) took 4.26 s a step against 2.63 s on one node; those steps had 256 rows (see below), so TCP
# gave 1.24x one node's tokens/s.
# 2026-12-21 (author: "Yes, set up EFA"): two nodes with the p5's EFA attached (launch.sh MC_EFA=1, NCCL over the OFI
# plugin). The EFA pairs (11:58 - 13:45 UTC) ran 2.25 s a step, but each card ran 16 rows, not the 8 they were given:
# HF's resume takes the per-device batch from the checkpoint's trainer_state.json, so those steps (and the TCP pair's
# on 2026-12-20) were 256 rows (1,048,576 tokens): 461k tokens/s, 1.93x one node; all-reduce of the fp32 gradients
# 8 ms (scripts/nccl_bench.py). The resumes also skipped to the wrong rows (training/rows_progress.py has the fix).
# Author 2026-12-21 ("Please optimize the batch size and maximize the number of tokens processed in time unit"):
# 16 rows a card on every node, so two nodes are 256 rows (1M tokens) a step, one node 128; a checkpoint every 0.5B
# tokens either way. Each checkpoint now carries mc_progress.json (rows trained, data cursor); the checkpoints
# written before it take MC_PROGRESS_LEGACY: 3,297,024 rows trained by step 21942 (1-node stretches 128 rows a step,
# the TCP pair and both EFA pairs 256), 128 a step after it on one node, and the next row to read 5,617,152 (past
# every row the earlier stretches read; the rows they skipped stay unread, 2.0B tokens were read twice).
NODES="${MC_NODES:-1}"
# E42_SAVE_EVERY (E42a main stage): steps between checkpoints instead of 954 / nodes (0.5B tokens at 128 rows a
# node; at 256 rows on one node that is 1B tokens)
export E33N_STOP_AFTER=trunk E38_MICRO_TRUNK=16 E38_SAVE_EVERY=${E42_SAVE_EVERY:-$((954 / NODES))}
export MC_PROGRESS_LEGACY="21942:3297024:128:5617152"
# Author 2026-12-22: "Relaunch the trunk to reach 80B tokens". The trunk ends at 80B tokens trained (19,531,250 rows of
# 4,096; training/rows_progress.py MC_ROWS_STOP): same run folder and constant rate, final weights and trunk_done.json
# at the stop. E42_TRUNK_STOP_ROWS=0 runs to the launch's own budget (1.5e11).
[ "${E42_TRUNK_STOP_ROWS:-19531250}" = 0 ] || export MC_ROWS_STOP="${E42_TRUNK_STOP_ROWS:-19531250}"
# E42_STAGE=cool (infra/aws/jobs/e42_cool.sh; author 2026-12-23: "Yes, plan it"): the cool-down after the 80B trunk —
# E42_COOL_TOKENS (default 3B) of the trunk's own rows of 4,096 from its data cursor (rows it never read), the
# decay's schedule (3 % warm-up to the peak, then 1-sqrt to a tenth of it), from the trunk's final weights with a
# fresh optimizer, the trunk's read and rows a step; same run folder, cool_done.json at the end (e33n_run.sh).
if [ "${E42_STAGE:-trunk}" = cool ]; then
  export E33N_STOP_AFTER=cool E33N_COOL_TOKENS="${E42_COOL_TOKENS:-3e9}"
  unset MC_ROWS_STOP MC_PROGRESS_LEGACY
fi
ROWS_SET=""; [ "$NODES" -gt 1 ] && ROWS_SET="--rows $((128 * NODES))"
# E42_ROWS (E42a's pilot, 2026-12-24): rows a step on any number of nodes (one node at 256: two passes a step)
[ -n "${E42_ROWS:-}" ] && ROWS_SET="--rows $E42_ROWS"
# On a multi-node launch: time the all-reduce between all cards first (its NCCL_BENCH line in the job log)
if [ "$NODES" -gt 1 ]; then
  uv run torchrun --nnodes="$MC_NODES" --node_rank="$MC_NODE_RANK" --master_addr="$MC_MASTER_ADDR" \
    --master_port="${MC_MASTER_PORT:-29500}" --nproc_per_node=8 scripts/nccl_bench.py 2>&1 | grep -E "NCCL_BENCH|Error" || true
fi
# 2026-12-20 speed sprint (one H100, 16 rows): the feed-forward and norms compiled in place 27.9k tokens/s against
# 25.6k as built, the same first loss; whole compiled layers ran out of memory (flex attention's backward fell back
# to its dense form inside the compiled layer). W&B: per-part norms, loss by thinking passes, tokens seen, memory.
# 2026-12-21, real trainer on one 8-H100 node, 120 steps each: 196k tokens/s as built with the feed-forward and norms
# compiled; whole local layers compiled (the flex call kept out) + Liger's fused cross-entropy 216k (+10 %, the same
# 18 GB peak); without recomputation (8 rows, two passes) out of memory. Muon's iteration on TF32 (nn/muon.py).
export MC_DETAIL_LOG=1
# Per-layer recomputation (2026-12-21; MC_CKPT_SKIP_LAYERS, nn/perceiver_ar_lm.py): at 16 rows a card the trunk peaks
# at 18 GB of 80 with every layer recomputed. Before each launch, three cards of this node time the deepest step
# (thinking loop T = 3, 16 rows) as the trunk runs and with 20 or 24 single-pass layers keeping their activations
# (scripts/e42_step_profile.py, ~4 min); the trunk takes the most layers whose peak stays under 64 GB (the trainer
# adds ~4 GB: optimizer, DDP buckets) and that is faster than recomputing all. E42_CKSKIP=off: recompute all.
if [ "${E42_CKSKIP:-auto}" = auto ]; then
  source /etc/mrcogito.env
  P="$MC_DISK/ckskip"; mkdir -p "$P"
  for v in blk16_lig_T3:0 sk20_T3:1 sk24_T3:2; do
    CUDA_VISIBLE_DEVICES=${v#*:} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python scripts/e42_step_profile.py \
      --size m490d --arm e42 --steps 4 --variants "${v%:*}" --profile "" --out "$P/${v%:*}.json" > "$P/${v%:*}.log" 2>&1 &
  done
  wait
  # E42_CKSKIP_MAX_GB (default 64): the peak a kept layer set may reach; E42a's teacher arm leaves room for the teacher
  SKIP=$(python3 - "$P" "${E42_CKSKIP_MAX_GB:-64}" <<'PY'
import json, sys, pathlib
P = pathlib.Path(sys.argv[1]); MAXGB = float(sys.argv[2])
r = {}
for n in ("blk16_lig_T3", "sk20_T3", "sk24_T3"):
    try:
        r[n] = json.loads((P / f"{n}.json").read_text())[n]
    except Exception as e:
        r[n] = {"error": repr(e)[:80]}
base = r["blk16_lig_T3"].get("s_per_micro")
pick = ""
for n, spec in (("sk24_T3", "0-3,6-25"), ("sk20_T3", "0-3,6-21")):
    x = r[n]
    if base and x.get("s_per_micro") and x["peak_gb"] <= MAXGB and x["s_per_micro"] < 0.98 * base:
        pick = spec
        break
print(pick)
print("[e42_trunk] recompute check (T = 3, 16 rows, one H100): " + "; ".join(
    f"{n} " + (f"{x['s_per_micro']:.2f} s, {x['peak_gb']:.1f} GB" if "s_per_micro" in x else x.get("error", "?"))
    for n, x in r.items()) + f" -> skip '{pick}'", file=sys.stderr)
PY
)
  export MC_CKPT_SKIP_LAYERS="$SKIP"
fi
# E42_EXTRA_SET (E42a's teacher arm, 2026-12-24): more `scripts/run_e33n.py cmd` words, e.g. the --set kd_* settings
# --grad_ckpt: layer recomputation, as the P2 timing ran (e33n_run.sh gives it only to the long phase; without it the
# 0.5B runs out of memory at 8 rows on 80 GB, and at 16 the first three launches died in the first step, 2026-12-20)
export E33N_TRUNK_SET="--set tree_row_mix=1.0,0.0,0.0 --set tree_sparse=false --set tree_scan=false --set tree_rerank=0 --grad_ckpt --compile blocks --liger $ROWS_SET${E42_EXTRA_SET:+ $E42_EXTRA_SET}"
exec bash "$(cd "$(dirname "$0")" && pwd)/e38_full.sh" 42 "$ARM"
