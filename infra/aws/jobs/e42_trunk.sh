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
export E38_SIZE="$SIZE" E38_MIX=m21mix_v6 E38_OPT="muon:$PEAK" E38_EXPERIMENT=E42 E38_TRUNK_TOKENS="$TOK" \
  E38_SAVE_EVERY=954 E38_TAG=trunk E38_PLAIN_NOTE="from scratch, reasoning traces 15 %"
# (2026-12-19 profile: 16 rows a pass +11 % tokens/s over 8 on one H100, 48 GB with layer recomputation)
# 16 rows of 4,096 a card, one pass a step on one 8-card node (128 rows, 524,288 tokens a step). Two nodes over TCP
# (2026-12-20, MC_NODES=2, 8 rows a card) took 4.26 s a step against 2.63 s on one node: the gradients crossing the
# nodes every step cost more than the second node adds, so the trunk runs on one node (EFA would be needed).
# 2026-12-21 (author: "Yes, set up EFA"): two nodes again, with the p5's EFA attached (launch.sh MC_EFA=1, NCCL over
# the OFI plugin): the same 128 rows a step, 8 a card on 16 cards (no change to the schedule or the data order).
export E33N_STOP_AFTER=trunk E38_MICRO_TRUNK=$((16 / ${MC_NODES:-1}))
# Two nodes over EFA at 8 rows a card took 2.26 s a step (12:00 - 12:35 UTC), against an expected ~1.3 s (one H100 at
# 8 rows ≈ 1.0 s): ~1 s a step lost between the nodes. On a multi-node launch: time the all-reduce between all cards
# first (scripts/nccl_bench.py, its NCCL_BENCH line in the job log), and send the gradients in bf16 in 100 MB buckets.
if [ "${MC_NODES:-1}" -gt 1 ]; then
  export MC_DDP_BF16=1 MC_DDP_BUCKET_MB=100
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
# --grad_ckpt: layer recomputation, as the P2 timing ran (e33n_run.sh gives it only to the long phase; without it the
# 0.5B runs out of memory at 8 rows on 80 GB, and at 16 the first three launches died in the first step, 2026-12-20)
export E33N_TRUNK_SET="--set tree_row_mix=1.0,0.0,0.0 --set tree_sparse=false --set tree_scan=false --set tree_rerank=0 --grad_ckpt --compile blocks --liger"
exec bash "$(cd "$(dirname "$0")" && pwd)/e38_full.sh" 42 "$ARM"
