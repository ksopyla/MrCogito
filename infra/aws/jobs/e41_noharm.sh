#!/bin/bash
# E41 (2026-12-07): language no-harm for the longer-rows screen's finals. 160 rows of recall_256k on top of the
# published model read the repeat-free 1M planted numbers at 55 of 56 later digits (published 40); recall rows are
# books with planted facts and questions, so before any protocol claim each final is scored on ordinary language
# next to the published model on the same node: the release's real-document test at 64k (16 documents a source,
# context 1k / 4k / 16k / full, memory off, a swapped far past) and at 128k (8 documents, 4k / 16k / 60k / full),
# and the seven core lm-eval tasks (LAMBADA included). No training.
#   launch.sh JOB words: infra/aws/jobs/e41_noharm.sh MODEL...
#   MODEL published (evals/e41_far_read/model.tar) | <name> (a screen final, evals/e41_long512/<name>/final/)
#   --kinds K,K,... first (default real64,real128,core7): also sum64 / sum128, the same documents read through the
#   summaries alone (modes sumonly, no swap: stage S's deciding measure).
# One shared queue over the node's GPUs, longest jobs first. Results: s3://BUCKET/evals/e41_noharm/results/
#   <model>_real64.json / <model>_real128.json (long_context_use.py's layout), <model>_core7/ (lm-eval suite files).
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
[ -f evaluation/long_context_use.py ] || { echo "[noharm] not at the repo root: $PWD"; exit 1; }
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S3="s3://$MC_BUCKET/evals/e41_noharm"
W="$MC_DISK/noharm"
mkdir -p "$W/out" "$W/claim" "$W/longctx" "$W/models"
say() {
  echo "[noharm] $(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$W/events.log"
  aws s3 cp --only-show-errors "$W/events.log" "$S3/events.log" || true
}
KINDS="real64 real128 core7"
if [ "${1:-}" = "--kinds" ]; then KINDS=${2//,/ }; shift 2; fi  # comma-joined (launch.sh passes plain words)
aws s3 sync --only-show-errors "s3://$MC_BUCKET/data/longctx_release/" "$W/longctx/"
[ -f "$W/longctx/spans_64k.json.gz" ] || { say "no document cache"; exit 1; }
for m in "$@"; do
  case "$m" in
    published) aws s3 cp --only-show-errors "s3://$MC_BUCKET/evals/e41_far_read/model.tar" "$W/model.tar" \
                 && tar -C "$W" -xf "$W/model.tar" && rm -rf "$W/models/published" \
                 && mv "$W/soup_mixdocs40_3000x2_10" "$W/models/published" ;;
    *) aws s3 sync --only-show-errors "s3://$MC_BUCKET/evals/e41_long512/$m/final/" "$W/models/$m/" ;;
  esac
  [ -f "$W/models/$m/config.json" ] || { say "no model $m"; exit 1; }
done
say "start: $*; $(nvidia-smi -L | wc -l) GPUs"

ITEMS=()
for k in $KINDS; do for m in "$@"; do ITEMS+=("$m:$k"); done; done
SRC=gutenberg,arxiv,doab,usgpo,hansard

run() {  # GPU MODEL:KIND
  local g=$1 m=${2%%:*} k=${2#*:}
  local ck="$W/models/$m" o="$W/out/${m}_${k}"
  local use=(uv run python evaluation/long_context_use.py --checkpoint "$ck" --data "$W/no_raw_data" --cache "$W/longctx"
             --swap --modes off --sources "$SRC")
  local sum=(uv run python evaluation/long_context_use.py --checkpoint "$ck" --data "$W/no_raw_data" --cache "$W/longctx"
             --modes sumonly --sources "$SRC")
  case "$k" in
    real64) CUDA_VISIBLE_DEVICES=$g "${use[@]}" --span 65536 --contexts 1024,4096,16384 --docs 16 \
              > "$o.json.part" 2> "$o.log" && mv "$o.json.part" "$o.json" ;;
    real128) CUDA_VISIBLE_DEVICES=$g "${use[@]}" --span 131072 --contexts 4096,16384,61440 --docs 8 \
               > "$o.json.part" 2> "$o.log" && mv "$o.json.part" "$o.json" ;;
    sum64) CUDA_VISIBLE_DEVICES=$g "${sum[@]}" --span 65536 --contexts 16384 --docs 16 \
             > "$o.json.part" 2> "$o.log" && mv "$o.json.part" "$o.json" ;;
    sum128) CUDA_VISIBLE_DEVICES=$g "${sum[@]}" --span 131072 --contexts 61440 --docs 8 \
              > "$o.json.part" 2> "$o.log" && mv "$o.json.part" "$o.json" ;;
    core7) CUDA_VISIBLE_DEVICES=$g uv run python evaluation/run_lm_eval_suite.py --checkpoint "$ck" --tag "${m}_core7" \
             --tasks arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,sciq,winogrande,wikitext \
             --out_dir "$o" > "$o.log" 2>&1 ;;
  esac
}
lane() {  # GPU
  local g=$1 it s
  for it in "${ITEMS[@]}"; do
    mkdir "$W/claim/${it/:/_}" 2> /dev/null || continue  # another GPU took it
    say "gpu $g: $it"; s=$(date -u +%s)
    if run "$g" "$it"; then say "gpu $g: $it done in $(( $(date -u +%s) - s )) s"
    else say "gpu $g: $it FAILED: $(tail -2 "$W/out/${it/:/_}.log" | tr '\n' ' ')"; fi
    aws s3 sync --only-show-errors "$W/out/" "$S3/results/" --exclude "*.part" || true
  done
}
NG=$(nvidia-smi -L | wc -l)
for g in $(seq 0 $(( NG - 1 ))); do lane "$g" & done
wait
say "done"
