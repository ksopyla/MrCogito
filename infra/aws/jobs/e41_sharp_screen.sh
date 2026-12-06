#!/bin/bash
# E41 (2026-12-06, branch tree-summary): does a trained length scale of the read carry the published model past 256k?
# At test time the reading layer's queries ×1.1 read 512k whole (56 of 56 later digits) and 1M at 50 of 56 (from 44):
# a missed digit's attention is flat, and a sharper read restores its margin. Here the scale is trained in:
# `global_logit_scale "log_floor"` (queries × max(1, s·log n), s = e^rel / log ref, rel learned from 0; the read
# unchanged up to the reference length). Four arms from the published model (soup_mixdocs40_3000x2_10), its own
# recipe (arm tree_xl_scan_rr_testread40: two fifths of the rows read through the summaries alone, the tests' read;
# Muon 3e-4, AdamW 2e-5, decaying), ROWS rows of 262,144 from the natural long mix (m21mix_xl1_nat), one card each:
#   ref64k   log_floor, reference 65,536 (×1.12 at 256k at the start)
#   ref16k   log_floor, reference 16,384 (×1.29 at 256k at the start)
#   ctrl     the same rows, no scale (seed 42, as the two above)
#   ctrl_s2  no scale, seed 43 (how far two runs of one recipe land apart)
# Then the planted-number battery on each final (512k + 1M window by window, re-rank 512; the home texts), the
# controls also with the test-time scale (--q_scale_log 262144), and 64k–256k (32 depths) on ref64k, ref16k, ctrl.
#   launch.sh JOB words: infra/aws/jobs/e41_sharp_screen.sh ROWS
#   MC_SPOT=0 bash infra/aws/launch.sh e41-sharp 8 "infra/aws/jobs/e41_sharp_screen.sh 160" tree-summary g6e.12xlarge
# Inputs: s3://BUCKET/evals/e41_far_read/{model.tar,mix/}, s3://BUCKET/data/m21mix_xl1_nat/.
# Results: s3://BUCKET/evals/e41_sharp/<arm>/ (logs, events, the final weights) and results/*.json.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
[ -f scripts/run_e33n.py ] || { echo "[sharp] not at the repo root: $PWD"; exit 1; }
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline PYTHONUNBUFFERED=1
S3E="s3://$MC_BUCKET/evals/e41_far_read"
S3R="s3://$MC_BUCKET/evals/e41_sharp"
W="$MC_DISK/sharp"
MIX="$MC_DISK/data/m21mix_xl1_nat"
mkdir -p "$W/needle_mix" "$W/results" "$MIX"
say() { echo "[sharp] $(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$W/events.log"; aws s3 cp --only-show-errors "$W/events.log" "$S3R/events.log" || true; }
aws s3 cp --only-show-errors "$S3E/model.tar" "$W/model.tar" && tar -C "$W" -xf "$W/model.tar"
aws s3 sync --only-show-errors "$S3E/mix/" "$W/needle_mix/"
aws s3 sync --only-show-errors "s3://$MC_BUCKET/data/m21mix_xl1_nat/" "$MIX/"
INIT="$W/soup_mixdocs40_3000x2_10"
[ -f "$INIT/model.safetensors" ] || { say "no model at $INIT"; exit 1; }
ROWS="${1:-160}"
TOK=$(( ROWS * 262144 ))
EV=$(( ROWS / 4 ))
say "start: $ROWS rows a arm ($TOK tokens), init $INIT"

train() {  # NAME GPU SEED [--set KEY=VALUE ...]
  local n=$1 g=$2 sd=$3; shift 3
  local out="$W/$n" cmd rc
  mkdir -p "$out"
  cmd=$(uv run python scripts/run_e33n.py cmd --arm tree_xl_scan_rr_testread40 --size m120t --phase long \
        --data "$out" --out "$out" --init "$INIT" --mix "$MIX" --mix_lenient --tokens "$TOK" --rows 1 --micro 1 \
        --gpus 1 --grad_ckpt --seed "$sd" --optimizer muon --lr 3e-4 --muon_adamw_lr 2e-5 \
        --eval_every "$EV" --save_every "$EV" --fast --workers 2 "$@" 2>> "$out/cmd.err") \
    || { say "$n: the command failed: $(tail -3 "$out/cmd.err")"; return 1; }
  echo "$cmd" > "$out/long.cmd"
  say "$n: training on GPU $g (seed $sd) $*"
  CUDA_VISIBLE_DEVICES=$g bash "$out/long.cmd" > "$out/long.log" 2>&1
  rc=$?
  aws s3 cp --only-show-errors "$out/long.log" "$S3R/$n/long.log" || true
  aws s3 cp --only-show-errors "$out/long.cmd" "$S3R/$n/long.cmd" || true
  say "$n: training exit $rc, final $(ls -d "$out"/long/*/final 2>/dev/null | tail -1)"
}
final_of() { ls -d "$W/$1"/long/*/final 2>/dev/null | tail -1; }
battery() {  # NAME GPU LENGTHS DEPTHS LABEL [extra args...]   (LABEL "-": none)
  local n=$1 g=$2 lens=$3 d=$4 lab=$5; shift 5
  local ck tag stream=()
  ck=$(final_of "$n")
  [ -n "$ck" ] || { say "$n: no final for the battery"; return 1; }
  tag="${n}_L${lens//,/+}_d${d}"
  [ "$lab" != "-" ] && tag="${tag}_${lab}"
  [ "${lens##*,}" -ge 524288 ] && stream=(--stream_from 524288)
  say "$n: battery $tag on GPU $g"
  CUDA_VISIBLE_DEVICES=$g uv run python scripts/e41_long_needle.py --checkpoint "$ck" --mix "$W/needle_mix" \
    --lengths "$lens" --depths "$d" --modes on --top_down "${stream[@]}" --rerank 512 "$@" \
    --out "$W/results/$tag.json" > "$W/results/$tag.log" 2>&1
  aws s3 cp --only-show-errors "$W/results/$tag.json" "$S3R/results/$tag.json" || true
  aws s3 cp --only-show-errors "$W/results/$tag.log" "$S3R/results/$tag.log" || true
  say "$n: battery $tag done: $(grep -c '^L=' "$W/results/$tag.log") rows"
}

train ref64k 0 42 --set par_global_logit_scale=log_floor --set par_global_scale_ref=65536 &
train ref16k 1 42 --set par_global_logit_scale=log_floor --set par_global_scale_ref=16384 &
train ctrl 2 42 &
train ctrl_s2 3 43 &
wait
say "training done"
# the far battery, the controls also with the test-time scale; then no harm inside the training length
( battery ref64k 0 524288,1048576 8 -; battery ref64k 0 65536,131072,262144 32 - ) &
( battery ref16k 1 524288,1048576 8 -; battery ref16k 1 65536,131072,262144 32 - ) &
( battery ctrl 2 524288,1048576 8 -; battery ctrl 2 524288,1048576 8 qlog --q_scale_log 262144 ) &
( battery ctrl_s2 3 524288,1048576 8 -; battery ctrl 3 65536,131072,262144 32 - ) &
wait
for n in ref64k ref16k ctrl ctrl_s2; do
  ck=$(final_of "$n")
  [ -n "$ck" ] && aws s3 sync --only-show-errors "$ck/" "$S3R/$n/final/" || true
done
say "done"
