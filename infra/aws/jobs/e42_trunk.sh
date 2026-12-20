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
  E38_SAVE_EVERY=477 E38_TAG=trunk E38_PLAIN_NOTE="from scratch, reasoning traces 15 %"
# 16 rows of 4,096 per pass and card (one pass per step on 8 cards): +11 % tokens/s over 8 rows on one H100
# (2026-12-19 profile; 48 GB at 16 rows with layer recomputation)
# From checkpoint 2862 on (2026-12-20, two nodes): 256 rows of 4,096 a step (1,048,576 tokens), 16 a card - one
# pass a step on 16 cards, two on 8. Two nodes at 128 rows (8 a card) ran 1.35x one node for 2x the price: the
# gradients cross the nodes over TCP every step. Twice the rows a step halves those exchanges per token and gives
# each card its efficient 16 rows; the gradients go between the nodes in bf16 (MC_DDP_BF16) in 100 MB buckets.
# Muon's peak stays 0.01 (past the warm-up); checkpoints every 477 steps (0.5B tokens, as before).
export E33N_STOP_AFTER=trunk E38_MICRO_TRUNK=16 MC_DDP_BF16=1 MC_DDP_BUCKET_MB=100
# 2026-12-20 speed sprint (one H100, 16 rows): the feed-forward and norms compiled in place 27.9k tokens/s against
# 25.6k as built, the same first loss; whole compiled layers ran out of memory (flex attention's backward fell back
# to its dense form inside the compiled layer). W&B: per-part norms, loss by thinking passes, tokens seen, memory.
export MC_DETAIL_LOG=1
# --grad_ckpt: layer recomputation, as the P2 timing ran (e33n_run.sh gives it only to the long phase; without it the
# 0.5B runs out of memory at 8 rows on 80 GB, and at 16 the first three launches died in the first step, 2026-12-20)
export E33N_TRUNK_SET="--set tree_row_mix=1.0,0.0,0.0 --set tree_sparse=false --set tree_scan=false --set tree_rerank=0 --grad_ckpt --compile regional --rows 256"
exec bash "$(cd "$(dirname "$0")" && pwd)/e38_full.sh" 42 "$ARM"
