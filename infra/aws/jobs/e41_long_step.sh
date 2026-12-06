#!/bin/bash
# E41 (2026-12-06): does a 512k training row fit one 48 GB card? The 1M read misses one digit in seven and no
# test-time setting fixes it (re-rank 4096 = 512), so a 512k training stage is the lever for the 2M goal. This job
# times a real training step (forward, loss, backward, gradient checkpointing, bf16, AdamW) of the published model
# through its own tree read (top-down, scan, row mix 0/0.6/0.4, 16 nodes followed) on random tokens, at the given row
# lengths; the 256k figure calibrates against the stage that trained (a 256k row did not fit 24 GB; it trained on
# 48 GB cards).
#   launch.sh JOB words: infra/aws/jobs/e41_long_step.sh LENGTHS   (LENGTHS joined by '+')
#   MC_SPOT=0 bash infra/aws/launch.sh e41-step 2 "infra/aws/jobs/e41_long_step.sh 262144+524288" tree-concept g6e.xlarge
# Inputs: the far-read job's model (s3://BUCKET/evals/e41_far_read/model.tar). Results: results/step_<tag>.json/.log
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
[ -f scripts/e41_long_step.py ] || { echo "[step] not at the repo root: $PWD"; exit 1; }
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S3="s3://$MC_BUCKET/evals/e41_far_read"
W="$MC_DISK/far"
mkdir -p "$W/out"
aws s3 cp --only-show-errors "$S3/model.tar" "$W/model.tar" && tar -C "$W" -xf "$W/model.tar"
CK="$W/soup_mixdocs40_3000x2_10"
[ -f "$CK/config.json" ] || { echo "[step] no model at $CK"; exit 1; }
LENS="${1:-262144+524288}"
tag="step_L${LENS}"
echo "[step] $(date -u +%Y-%m-%dT%H:%M:%SZ) $tag"
uv run python scripts/e41_long_step.py --checkpoint "$CK" --lengths "${LENS//+/,}" --mixes 0,0.6,0.4 --follow 16 \
  --top_down --scan --steps 3 --out "$W/out/$tag.json" > "$W/out/$tag.log" 2>&1
echo "[step] $(date -u +%Y-%m-%dT%H:%M:%SZ) $tag exit $?"
nvidia-smi --query-gpu=name,memory.total --format=csv >> "$W/out/$tag.log" 2>&1
aws s3 cp --only-show-errors "$W/out/$tag.json" "$S3/results/$tag.json" || true
aws s3 cp --only-show-errors "$W/out/$tag.log" "$S3/results/$tag.log" || true
echo "[step] $(date -u +%Y-%m-%dT%H:%M:%SZ) done"
