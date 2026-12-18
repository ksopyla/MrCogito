#!/bin/bash
# E41 longer-rows screen (2026-12-06). Past its 256k training rows the tree's read spreads its attention: on
# repeat-free text the published model reads 1M at 29 of 56 later digits (40 with the test-time length scale), 2M at
# 15 (42), 4M at 24 of 56 with the scale; the sharpness screen showed 160 more summary-stage rows of 256k lift 1M as
# much as the scale (44 -> 50, repeated filler) while a trained scale adds nothing. This job trains ONE arm from the
# published model on rows of one length, then reads it:
#   recall rows (several public-domain books joined into one text, planted facts and a question block at the end;
#   scripts/build_reasoning_rows.py), the normal top-down read on every row (arm tree_xl_scan_rr_open, stage 4's),
#   Muon 3e-4 / AdamW 2e-5 decaying, one card, the same tokens for every arm (80 rows of 512k = 160 of 256k);
#   then the repeat-free planted numbers at 512k / 1M / 2M (8 texts, the test-time scale at the arm's own row length)
#   and the home texts at 64k / 128k / 256k (32 texts). The final model goes to S3.
#   launch.sh JOB words: infra/aws/jobs/e41_long512_screen.sh NAME SEQ ROWS SET S3_SOURCE_FOLDER
#   e.g. rec512 524288 80 recall_512k data/rec512 (g7e.2xlarge, 96 GB) | rec256 262144 160 recall_256k data/m21mix_xl1
#   2026-12-18: optional 6th word INIT_KEY, an S3 folder under the bucket holding a model (model.safetensors and
#   config.json), e.g. a continued pre-training checkpoint after its long stages: the job starts from it instead of
#   the published model (stage R of the training protocol on any checkpoint).
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
[ -f scripts/run_e33n.py ] || { echo "[long512] not at the repo root: $PWD"; exit 1; }
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline PYTHONUNBUFFERED=1
NAME=$1 SEQ=$2 ROWS=$3 SET=$4 SRC=$5 INIT_KEY=${6:-}
S3E="s3://$MC_BUCKET/evals/e41_far_read"
S3R="s3://$MC_BUCKET/evals/e41_long512"
W="$MC_DISK/long512"
MIX="$W/mix_$NAME"
mkdir -p "$W/needle_mix" "$W/mix_xl1" "$W/results" "$MIX/tokenizer"
say() { echo "[long512] $(date -u +%Y-%m-%dT%H:%M:%SZ) $NAME: $*" | tee -a "$W/events.log"; aws s3 cp --only-show-errors "$W/events.log" "$S3R/events_$NAME.log" || true; }
aws s3 cp --only-show-errors "$S3E/model.tar" "$W/model.tar" && tar -C "$W" -xf "$W/model.tar"
aws s3 sync --only-show-errors "$S3E/mix/" "$W/needle_mix/"
for s in books arxiv doab usgpo hansard; do
  aws s3 cp --only-show-errors "s3://$MC_BUCKET/data/m21mix_xl1/${s}_val_000000.bin" "$W/mix_xl1/"
done
aws s3 sync --only-show-errors "s3://$MC_BUCKET/data/m21mix_xl1/tokenizer/" "$MIX/tokenizer/"
aws s3 sync --only-show-errors "s3://$MC_BUCKET/$SRC/" "$MIX/" --exclude "*" --include "${SET}_train_*.bin" --include "${SET}_val_*.bin"
ls "$MIX/${SET}"_train_*.bin > /dev/null 2>&1 || { say "no ${SET} shards from $SRC"; exit 1; }
TOK=$(( ROWS * SEQ ))
cat > "$MIX/mix.json" << EOF
{"name": "e41_$NAME", "tokenizer": "tokenizer", "tokenizer_source": "HuggingFaceTB/SmolLM2-135M", "vocab_size": 49152,
 "eot": 0, "phases": {"long": {"seq_len": $SEQ, "rule": "stream", "seed": 4042, "tokens": $TOK,
 "train": [{"name": "$SET", "weight": 1.0, "rule": "stream"}], "eval": [{"name": "$SET", "rows": 4, "rule": "stream"}]}}}
EOF
INIT="$W/soup_mixdocs40_3000x2_10"
if [ -n "$INIT_KEY" ]; then
  INIT="$W/init_$NAME"
  mkdir -p "$INIT"
  aws s3 sync --only-show-errors "s3://$MC_BUCKET/$INIT_KEY/" "$INIT/" --exclude "optimizer*" --exclude "rng_state*" \
    --exclude "scheduler*" --exclude "training_args.bin" --exclude "trainer_state.json"
fi
[ -f "$INIT/model.safetensors" ] || { say "no model at $INIT"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$W/events.log"
say "start: $ROWS rows of $SEQ ($TOK tokens) of $SET, init ${INIT_KEY:-the published model}"

out="$W/$NAME"
mkdir -p "$out"
cmd=$(uv run python scripts/run_e33n.py cmd --arm tree_xl_scan_rr_open --size m120t --phase long \
      --data "$out" --out "$out" --init "$INIT" --mix "$MIX" --mix_lenient --tokens "$TOK" --rows 1 --micro 1 \
      --gpus 1 --grad_ckpt --seed 42 --optimizer muon --lr 3e-4 --muon_adamw_lr 2e-5 \
      --eval_every $(( ROWS / 4 )) --save_every $(( ROWS / 4 )) --fast --workers 2 2>> "$out/cmd.err") \
  || { say "the command failed: $(tail -3 "$out/cmd.err")"; exit 1; }
echo "$cmd" > "$out/long.cmd"
say "training"
bash "$out/long.cmd" > "$out/long.log" 2>&1
rc=$?
aws s3 cp --only-show-errors "$out/long.log" "$S3R/$NAME/long.log" || true
aws s3 cp --only-show-errors "$out/long.cmd" "$S3R/$NAME/long.cmd" || true
CK=$(ls -d "$out"/long/*/final 2>/dev/null | tail -1)
say "training exit $rc, final ${CK:-none}"
[ -n "$CK" ] || exit 1
aws s3 sync --only-show-errors "$CK/" "$S3R/$NAME/final/" --exclude "optimizer*" --exclude "rng_state*" --exclude "scheduler*" \
  && say "final model in $S3R/$NAME/final/"

battery() {  # LABEL MIXDIR LENGTHS DEPTHS [extra args...]
  local lab=$1 mx=$2 lens=$3 d=$4; shift 4
  local tag="${NAME}_L${lens//,/+}_d${d}_${lab}" stream=()
  [ "${lens##*,}" -ge 524288 ] && stream=(--stream_from 524288)
  say "battery $tag"
  uv run python scripts/e41_long_needle.py --checkpoint "$CK" --mix "$mx" --lengths "$lens" --depths "$d" --modes on \
    --top_down "${stream[@]}" --rerank 512 "$@" --out "$W/results/$tag.json" > "$W/results/$tag.log" 2>&1
  aws s3 cp --only-show-errors "$W/results/$tag.json" "$S3R/results/$tag.json" || true
  aws s3 cp --only-show-errors "$W/results/$tag.log" "$S3R/results/$tag.log" || true
  say "battery $tag done: $(grep -c '^L=' "$W/results/$tag.log") rows"
}
battery home "$W/needle_mix" 65536,131072,262144 32
battery xl1_qlog "$W/mix_xl1" 524288,1048576,2097152 8 --q_scale_log "$SEQ"
say "done"
