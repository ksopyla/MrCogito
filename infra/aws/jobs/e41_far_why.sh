#!/bin/bash
# E41 (2026-12-06): why the published model misses a planted number at 1M - was the number's place opened by the
# read, or opened and not used? A deeper candidate list for the member-token re-rank (4096 instead of 512) left the
# 1M read where it was (2 of 8 texts, 43 of 56 later digits right), so the misses are not a too-short list. This job
# runs scripts/e41_needle_why.py on the home battery's texts (the same mix, seed, lengths and depths, so the same
# rows), one forward per text, the checkpoint's own read (scan, re-rank 512), and records for every answer token
# whether the read opened the token to copy and the one before it, the scan rank of their concept, and where the
# attention went.
#   launch.sh JOB words: infra/aws/jobs/e41_far_why.sh LENGTHS DEPTHS [oracle]   (LENGTHS joined by '+')
# `oracle` (2026-12-06, branch tree-summary): the answer queries choose their concepts by the best member token's
# own score instead of the summaries' estimate (the choice perfect summaries would make): a ceiling for training
# the summaries.
#   MC_SPOT=0 bash infra/aws/launch.sh e41-why 6 "infra/aws/jobs/e41_far_why.sh 524288+1048576 8" tree-concept g6e.xlarge
# Inputs: the far-read job's (s3://BUCKET/evals/e41_far_read/model.tar and mix/). Results: results/why_<tag>.json/.log
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
[ -f scripts/e41_needle_why.py ] || { echo "[why] not at the repo root: $PWD"; exit 1; }
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S3="s3://$MC_BUCKET/evals/e41_far_read"
W="$MC_DISK/far"
mkdir -p "$W/mix" "$W/out"
aws s3 cp --only-show-errors "$S3/model.tar" "$W/model.tar" && tar -C "$W" -xf "$W/model.tar"
aws s3 sync --only-show-errors "$S3/mix/" "$W/mix/"
CK="$W/soup_mixdocs40_3000x2_10"
[ -f "$CK/config.json" ] || { echo "[why] no model at $CK"; exit 1; }
LENS="${1:-524288+1048576}"; D="${2:-8}"; ORC="${3:-}"
tag="why_L${LENS}_d${D}"
extra=()
# the third word is a label for the tag; one containing "oracle" turns the ceiling on
[ -n "$ORC" ] && tag="${tag}_${ORC}"
case "$ORC" in *oracle*) extra=(--oracle) ;; esac
echo "[why] $(date -u +%Y-%m-%dT%H:%M:%SZ) $tag"
uv run python scripts/e41_needle_why.py --checkpoint "$CK" --mix "$W/mix" --lengths "${LENS//+/,}" --depths "$D" \
  --top_down "${extra[@]}" --out "$W/out/$tag.json" > "$W/out/$tag.log" 2>&1
echo "[why] $(date -u +%Y-%m-%dT%H:%M:%SZ) $tag exit $?"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv >> "$W/out/$tag.log" 2>&1
aws s3 cp --only-show-errors "$W/out/$tag.json" "$S3/results/$tag.json" || true
aws s3 cp --only-show-errors "$W/out/$tag.log" "$S3/results/$tag.log" || true
echo "[why] $(date -u +%Y-%m-%dT%H:%M:%SZ) done"
