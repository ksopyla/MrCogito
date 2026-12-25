#!/bin/bash
# E42a main stage (docs/experiments_specs/ahead/E42a_plan.md; author 2026-12-25: "Yes plan the main stage, add more
# code to increase the coding and agentic work", then "Build and launch"): 45B tokens of m21mix_v8's phase `main`
# (m21mix_v7's reasoning-dense sources, code 24 %, tool use and coding agents 5 %, every source checked against 18
# test sets by 13-token windows) from E42's 80B trunk weights, a fresh optimizer, no teacher (the pilot's teacher arm
# lost at equal dollars). Schedule: warmup-stable-decay at the trunk's Muon peak 0.01 — 430 warm-up steps (1 %), the
# peak held to 80 % of the steps, then 1-sqrt to a hundredth of it over the last 20 % (E33N_COOL_DECAY_FRAC 0.2).
# 256 rows of 4,096 a step (1,048,576 tokens; 42,915 steps), the thinking loop's T from {1, 2, 3} as in the trunk.
# A checkpoint every 477 steps (0.5B tokens) on any number of nodes; checkpoints stay in S3 (a relaunched spot node
# resumes, and the 12B-token checkpoint-11448 is the kill check's: GSM8K first 400, MBPP, BFCL simple, core-7).
# Folder main/ in the trunk's run folder, marker main_done.json.
# Usage (launch.sh JOB words): infra/aws/jobs/e42a_main.sh SIZE E42ARM MUON_PEAK
#   MC_SPOT=1 MC_NODES=2 MC_EFA=1 MC_BUDGET_USD=6000 MC_SPEND_NAME_PREFIX=e42 bash infra/aws/keep_running.sh \
#     e42a-main 30 "infra/aws/jobs/e42a_main.sh m490d e42 0.01" claude/tree-05b-8ec331 p5.48xlarge \
#     runs/e42/e33n_m490d_e42_muon0.01-trunk_tok1.5e11_seed42/main_done.json
#   (one node: the same without MC_NODES / MC_EFA; two passes a step, about 45 h against 23 h)
# Results: s3://BUCKET/runs/e42/e33n_m490d_e42_muon0.01-trunk_tok1.5e11_seed42/main/
set -uo pipefail
TOK="${E42A_MAIN_TOKENS:-45e9}"
STEPS=$(python3 -c "print(int(float('$TOK') / (256 * 4096)))")
export E42_STAGE=cool E42_MIX=m21mix_v8 E42_ROWS=256 E33N_COOL_ROWS_PHASE=main E33N_COOL_FLOOR=0.01
export E33N_COOL_NAME=main E42_COOL_TOKENS="$TOK" E33N_COOL_DECAY_FRAC=0.2 E33N_COOL_WARMUP=$((STEPS / 100))
export E42_SAVE_EVERY="${E42A_SAVE_EVERY:-477}"
export E33N_COOL_NOTE="E42a main stage, 45B tokens, code 24 % + agents 5 %"
exec bash "$(cd "$(dirname "$0")" && pwd)/e42_trunk.sh" "$@"
