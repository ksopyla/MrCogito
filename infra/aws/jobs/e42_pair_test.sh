#!/bin/bash
# E42 (2026-12-20): can one 0.5B run use two 8-H100 nodes? On a pair launched with MC_NODES=2 (launch.sh; node_run.sh
# pairs them and sets MC_NODE_RANK / MC_MASTER_ADDR): (1) the all-reduce bandwidth between all 16 cards over TCP
# (scripts/nccl_bench.py), (2) 60 steps of the trunk's real launcher chain on 16 cards (the trunk's rows per step,
# 8 rows a card), tokens per second against the single node's ≈ 199k. No checkpoints, nothing kept but the logs.
#   MC_NODES=2 MC_SPOT=1 bash infra/aws/launch.sh e42-pair 1 infra/aws/jobs/e42_pair_test.sh claude/tree-05b-8ec331 p5.48xlarge
# Results: s3://BUCKET/evals/e42_pair_test/ (rank 0 only).
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline PYTHONUNBUFFERED=1
S3R="s3://$MC_BUCKET/evals/e42_pair_test"; W="$MC_DISK/e42/pair"; mkdir -p "$W"
say() { echo "[e42 pair r${MC_NODE_RANK:-?}] $(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$W/events.log"
        [ "${MC_NODE_RANK:-0}" = 0 ] && aws s3 cp --only-show-errors "$W/events.log" "$S3R/events.log"; true; }
say "start: node ${MC_NODE_RANK:-?} of ${MC_NODES:-1}, rendezvous ${MC_MASTER_ADDR:-?}"
TR=(uv run torchrun --nnodes="$MC_NODES" --node_rank="$MC_NODE_RANK" --master_addr="$MC_MASTER_ADDR"
    --master_port="${MC_MASTER_PORT:-29500}" --nproc_per_node=8)
"${TR[@]}" scripts/nccl_bench.py > "$W/nccl.log" 2>&1
say "nccl: $(grep NCCL_BENCH "$W/nccl.log" | cut -c12-)"
D="$MC_DISK/data/m21mix_v6"
aws s3 sync --only-show-errors "s3://$MC_BUCKET/data/m21mix_v6/" "$D/"
R="$W/run"; mkdir -p "$R"
cmd=$(uv run python scripts/run_e33n.py cmd --arm e42 --size m490d --phase trunk --data "$R" --out "$R" --mix "$D" \
      --mix_lenient --tokens 3.2e7 --micro 8 --gpus 8 --grad_ckpt --seed 42 --optimizer muon --muon_peak 0.01 --fast \
      --workers 4 --eval_every 0 --save_every 1000000 --set tree_row_mix=1.0,0.0,0.0 --set tree_sparse=false \
      --set tree_scan=false --set tree_rerank=0 2>> "$W/cmd.err") || { say "command failed: $(tail -3 "$W/cmd.err")"; }
echo "$cmd" > "$W/train.cmd"
bash "$W/train.cmd" > "$W/train.log" 2>&1
say "train exit $?; $(grep -o "'perf/real_tokens_per_second': [0-9.]*" "$W/train.log" | tail -5 | awk -F': ' '{s+=$2; c++} END {if (c) printf "%.0f tokens/s on all 16 cards (mean of the last %d logs)", s/c, c}')"
[ "${MC_NODE_RANK:-0}" = 0 ] && aws s3 cp --only-show-errors "$W/train.log" "$S3R/train_r0.log"
say "done"
sudo shutdown -h now
