#!/bin/bash
# E41 transfer (2026-12-06): does the tree model's test-time length scale help our other released 150M models past
# their training length? The tree model reads 2M with its reading layer's queries x max(1, log N / log 256k) (later
# digits 55 of 56 against 30). The released concept memory and topic index trained on rows of 64k (and the
# concept memory falls behind past 64k on documents); this job reads the planted-number battery (the tree battery's
# texts: mix/ of e41_far_read, seed 1234) at 64k, 128k and 256k with and without the scale at their own training
# length (QSCALE log65536: x1.0625 at 128k, x1.125 at 256k). No training.
#   launch.sh JOB words: infra/aws/jobs/e41_transfer_read.sh ITEM...   ITEM = GPU:MODEL:LENGTHS:DEPTHS:QSCALE
#   MODEL cm (concept-memory-140m-11.5bt) | ti (topic-index-140m-11.5bt); LENGTHS joined by '+'; QSCALE 1.0 or logREF.
#   A GPU's items run in turn, the GPUs at once. Results: s3://BUCKET/evals/e41_transfer/results/<tag>.json
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
[ -f scripts/e41_long_needle.py ] || { echo "[transfer] not at the repo root: $PWD"; exit 1; }
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S3="s3://$MC_BUCKET/evals/e41_transfer"
W="$MC_DISK/transfer"
mkdir -p "$W/mix" "$W/out"
aws s3 sync --only-show-errors "s3://$MC_BUCKET/evals/e41_far_read/mix/" "$W/mix/"
declare -A SRC=(
  [cm]="runs/e38/e33n_m120t_e37a_muon0.01_tok8.0e9_seed42/long/perceiver_ar_perceiver_H896L3g1s9N128_20261116_155301_e37a_m120t_long/final"
  [ti]="runs/e38/e33n_m120t_lsa_muon0.01_tok8.0e9_seed42/long/perceiver_ar_perceiver_H896L3g1s9N128_20261118_083324_lsa_m120t_long/final"
)
for m in $(printf '%s\n' "$@" | cut -d: -f2 | sort -u); do
  aws s3 sync --only-show-errors "s3://$MC_BUCKET/${SRC[$m]}/" "$W/$m/"
  [ -f "$W/$m/config.json" ] || { echo "[transfer] no model $m"; exit 1; }
done

one() {  # GPU MODEL LENGTHS DEPTHS QSCALE
  local g=$1 m=$2 lens=${3//+/,} d=$4 qs=$5 qa=()
  local tag="${m}_L${3}_d${d}"
  [ "$qs" != "1.0" ] && tag="${tag}_q${qs}"
  case "$qs" in log*) qa=(--q_scale_log "${qs#log}") ;; *) qa=(--q_scale "$qs") ;; esac
  echo "[transfer] $(date -u +%Y-%m-%dT%H:%M:%SZ) gpu $g: $tag"
  CUDA_VISIBLE_DEVICES=$g uv run python scripts/e41_long_needle.py --checkpoint "$W/$m" --mix "$W/mix" \
    --lengths "$lens" --depths "$d" --modes on "${qa[@]}" --out "$W/out/$tag.json" > "$W/out/$tag.log" 2>&1
  echo "[transfer] $(date -u +%Y-%m-%dT%H:%M:%SZ) gpu $g: $tag exit $?"
  aws s3 cp --only-show-errors "$W/out/$tag.json" "$S3/results/$tag.json" || true
  aws s3 cp --only-show-errors "$W/out/$tag.log" "$S3/results/$tag.log" || true
}

for g in $(printf '%s\n' "$@" | cut -d: -f1 | sort -u); do
  (
    for it in "$@"; do
      IFS=: read -r gg m lens d qs <<< "$it"
      [ "$gg" = "$g" ] && one "$gg" "$m" "$lens" "$d" "${qs:-1.0}"
    done
  ) &
done
wait
echo "[transfer] $(date -u +%Y-%m-%dT%H:%M:%SZ) done"
