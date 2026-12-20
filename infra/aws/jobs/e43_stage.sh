#!/bin/bash
# E43 paid stage (docs/experiments_specs/ahead/E43_memory_graft.md): ONE arm on one multi-GPU node, then its tests.
#   graft    Olmicro-810M (Ai2's final weights) with E41's tree read in its three attention layers, every weight trained
#   control  the same model, rows, steps and optimizer with its own dense attention (the matched dense control)
# Data: m21mix_xl1_natrep (our 256k stage's mix) re-tokenized for the base; the first job to run converts it from
# S3 (scripts/retokenize_mix.py on the node's CPUs) and uploads it to data/m21mix_xl1_natrep_dolma2/ for the other.
# Training: rows of SEQ (131,072), 4 rows a step (one per card), 0.6B tokens of the base's tokenizer, AdamW 5e-5 linear
# warm-up 5 % and decay to 0, bf16, gradient checkpointing; checkpoints to S3 every SAVE steps, and a relaunched spot
# node resumes from the newest one. Then, one test per card: the planted-number battery at 512k-4M (repeat-free
# filler, the test-time scale at the row length), the release documents (64k spans), the 7 core tasks; the control job also
# reads the BASE (Ai2's final model, dense) on the same battery with its scale at 65,536, and the 2M / 4M rows no
# 24 GB card holds.
#   launch.sh words: infra/aws/jobs/e43_stage.sh ARM [TOKENS] [LR] [SAVE] [SEQ] [TESTS]
#   TESTS: which tests to run, of far,spans,core (default all). A node launched once the final model is in S3 only
#   tests (e.g. "control 600000000 5e-5 50 131072" reruns the control's and the base's tests; events in events_tests.log).
#   e.g. MC_SPOT=1 bash infra/aws/launch.sh e43-graft 40 "infra/aws/jobs/e43_stage.sh graft" claude/memory-graft-1e4c3e g7e.24xlarge
#   A node with fewer than 4 cards (the control on one card) accumulates the 4 rows and runs the tests one by one.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
[ -f scripts/e43_train_cmd.py ] || { echo "[e43] not at the repo root: $PWD"; exit 1; }
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
export MC_SPARSE_CHUNK_LOG2=${MC_SPARSE_CHUNK_LOG2:-30}  # the tree read in larger chunks (Odra profile: 17 % faster, 96 GB cards)
ARM=$1 TOKENS=${2:-600000000} LR=${3:-5e-5} SAVE=${4:-50} SEQ=${5:-131072} TESTS=${6:-far,spans,core}
want() { [[ ",$TESTS," == *",$1,"* ]]; }
# (rows of 131,072: a 262k row of the 810M graft needs ≈ 88-91 GB by Odra's measures to 32k on 2026-12-19, too close
# to a 96 GB card; 131k ≈ 50 GB)
BASE=allenai/olmicro-810m-base
S3D="s3://$MC_BUCKET/data"
S3R="s3://$MC_BUCKET/runs/e43/$ARM"
W="$MC_DISK/e43"
MIX="$W/m21mix_xl1_natrep_dolma2"
R="$W/$ARM"
mkdir -p "$W" "$R" "$W/results"
EVK=events.log  # a tests-only node (final model already in S3) keeps its own log: events_tests.log
aws s3 ls "$S3R/final/model.safetensors" > /dev/null 2>&1 && EVK=events_tests.log
say() { echo "[e43] $(date -u +%Y-%m-%dT%H:%M:%SZ) $ARM: $*" | tee -a "$W/events.log"; aws s3 cp --only-show-errors "$W/events.log" "$S3R/$EVK" || true; }
G=$(nvidia-smi -L | wc -l)
say "node: $G x $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1), $(nproc) CPUs"
uv pip install --quiet flash-linear-attention==0.5.2 || { say "fla install failed"; exit 1; }
uv run --no-sync python -c "import fla, torch; print('fla', fla.__version__, 'torch', torch.__version__)" | tee -a "$W/events.log"

# -- data -------------------------------------------------------------------------------------------------------
# The converted mix counts only with its DONE marker (written after every shard and mix.json); a node that finds
# another node's converting marker (younger than 4 h) waits for DONE instead of converting on paid GPU time again.
D2="$S3D/m21mix_xl1_natrep_dolma2"
waited=0
while ! aws s3 ls "$D2/DONE" > /dev/null 2>&1; do
  lock=$(aws s3 ls "$D2/CONVERTING" 2>/dev/null | awk '{print $1" "$2}')
  if [ -n "$lock" ] && [ $(( $(date +%s) - $(date -d "$lock" +%s) )) -lt 14400 ]; then
    [ "$waited" = 0 ] && say "another node is converting the mix (since $lock UTC): waiting for it"
    waited=1; sleep 120; continue
  fi
  say "converting the mix (no complete dolma2 copy in S3)"
  echo "$MC_NAME $(date -u +%FT%TZ)" | aws s3 cp - "$D2/CONVERTING"
  aws s3 sync --only-show-errors "$S3D/m21mix_xl1_natrep/" "$W/m21mix_xl1_natrep/"
  uv run --no-sync python scripts/retokenize_mix.py --mix "$W/m21mix_xl1_natrep" --target "$BASE" --out "$MIX" \
    --procs "$(( $(nproc) - 4 ))" --check_docs 8 --name m21mix_xl1_natrep_dolma2 > "$W/retok.log" 2>&1 \
    || { say "conversion failed: $(tail -2 "$W/retok.log")"; exit 1; }
  aws s3 sync --only-show-errors "$MIX/" "$D2/" --exclude "mix.json" \
    && aws s3 cp --only-show-errors "$MIX/mix.json" "$D2/mix.json" \
    && echo "$MC_NAME $(date -u +%FT%TZ)" | aws s3 cp - "$D2/DONE" \
    && aws s3 rm --only-show-errors "$D2/CONVERTING" \
    && say "mix converted and uploaded ($(du -sh "$MIX" | cut -f1))"
done
if [ ! -f "$MIX/mix.json" ] && ! aws s3 ls "$S3R/final/model.safetensors" > /dev/null 2>&1; then
  aws s3 sync --only-show-errors "$D2/" "$MIX/" --exclude "DONE" --exclude "CONVERTING"
  say "mix from S3: $(du -sh "$MIX" | cut -f1)"
fi
for s in books arxiv doab usgpo hansard; do   # the battery's repeat-free filler (SmolLM2 tokens) and its tokenizer
  aws s3 cp --only-show-errors "$S3D/m21mix_xl1/${s}_val_000000.bin" "$W/filler/${s}_val_000000.bin"
done
aws s3 sync --only-show-errors "$S3D/m21mix_xl1/tokenizer/" "$W/smol_tokenizer/"
aws s3 cp --only-show-errors "$S3D/longctx_release/spans_64k.json.gz" "$W/spans_64k.json.gz"

# -- training (resumes from the newest complete checkpoint in S3; skipped when S3 holds the final model) ----------
if aws s3 ls "$S3R/final/model.safetensors" > /dev/null 2>&1; then
  FINAL="$R/final_s3"
  aws s3 sync --only-show-errors "$S3R/final/" "$FINAL/"
  say "final model already in S3: tests only"
else
  aws s3 sync --only-show-errors "$S3R/train/" "$R/" --exclude "*/final/*" || true
  cmd=$(uv run --no-sync python scripts/e43_train_cmd.py --arm "$ARM" --base "$BASE" --mix "$MIX" --out "$R" \
        --tokens "$TOKENS" --seq "$SEQ" --rows_per_step 4 --gpus "$G" --lr "$LR" --eval_rows 4 --save_every "$SAVE" --wandb --lenient \
        2> "$R/cmd.err") || { say "command failed: $(tail -2 "$R/cmd.err")"; exit 1; }
  CKPT=""
  for c in $(ls -d "$R"/long/*/checkpoint-* 2>/dev/null | awk -F'checkpoint-' '{print $NF" "$0}' | sort -rn | cut -d' ' -f2); do
    # complete = the trainer's state, the optimizer and every card's random state (a sync cut short leaves less)
    if [ -f "$c/trainer_state.json" ] && [ -f "$c/optimizer.pt" ] && [ -f "$c/model.safetensors" ] \
       && [ "$(ls "$c"/rng_state*.pth 2>/dev/null | wc -l)" -ge "$G" ]; then CKPT=$c; break; fi
    say "skipping incomplete ${c##*/}"
  done
  [ -n "$CKPT" ] && cmd="$cmd --resume_from_checkpoint $CKPT"
  echo "$cmd" > "$R/train.cmd"
  say "training: $(tail -1 "$R/cmd.err")${CKPT:+, resuming from ${CKPT##*/}}"
  ( while sleep 600; do  # checkpoints to S3 while it trains (a spot node may go at any time)
      aws s3 sync --only-show-errors "$R/" "$S3R/train/" --exclude "*/final/*" --exclude "*.cmd" > /dev/null 2>&1
    done ) &
  SYNC=$!
  bash "$R/train.cmd" > "$R/train.log" 2>&1
  rc=$?
  kill "$SYNC" 2>/dev/null
  aws s3 cp --only-show-errors "$R/train.log" "$S3R/train.log" || true
  FINAL=$(ls -d "$R"/long/*/final 2>/dev/null | tail -1)
  say "training exit $rc, final ${FINAL:-none}; held-out: $(grep -o "'eval_loss': [0-9.]*" "$R/train.log" | awk '{print $2}' | tr '\n' ' ')"
  [ -n "$FINAL" ] || exit 1
  aws s3 sync --only-show-errors "$FINAL/" "$S3R/final/" --exclude "training_args.bin" --exclude "model.safetensors" \
    && aws s3 cp --only-show-errors "$FINAL/model.safetensors" "$S3R/final/model.safetensors" \
    && say "final model in $S3R/final/"
fi

# -- tests, one per card ------------------------------------------------------------------------------------------
far() {  # GPU MODEL TAG LENGTHS SCALE_REF
  want far || return 0
  CUDA_VISIBLE_DEVICES=$1 uv run --no-sync python scripts/e43_far_read.py --model "$2" --smol_tokenizer "$W/smol_tokenizer" \
    --mix "$W/filler" --lengths "$4" --depths 8 --log_scale_ref "$5" --out "$W/results/far_$3.json" \
    > "$W/results/far_$3.log" 2>&1
  local rc=$?
  aws s3 cp --only-show-errors "$W/results/far_$3.json" "$S3R/results/" || true
  aws s3 cp --only-show-errors "$W/results/far_$3.log" "$S3R/results/" || true
  say "far $3 exit $rc: $(tail -1 "$W/results/far_$3.log" | cut -c1-400)"
}
spans() {  # GPU MODEL TAG
  want spans || return 0
  CUDA_VISIBLE_DEVICES=$1 uv run --no-sync python evaluation/long_context_compare.py score --spans "$W/spans_64k.json.gz" \
    --model "$2" --swap > "$W/results/spans64k_$3.json" 2> "$W/results/spans64k_$3.log"
  local rc=$?
  aws s3 cp --only-show-errors "$W/results/spans64k_$3.json" "$S3R/results/" || true
  aws s3 cp --only-show-errors "$W/results/spans64k_$3.log" "$S3R/results/" || true
  say "spans $3 exit $rc"
}
core() {  # GPU MODEL TAG
  want core || return 0
  CUDA_VISIBLE_DEVICES=$1 uv run --no-sync python evaluation/run_lm_eval_suite.py --hf_model "$2" --dtype bfloat16 \
    --tag "e43_$3_core7" --tasks arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,sciq,winogrande,wikitext \
    --out_dir "$W/results/core7_$3" > "$W/results/core7_$3.log" 2>&1
  local rc=$?
  aws s3 sync --only-show-errors "$W/results/core7_$3/" "$S3R/results/core7_$3/" || true
  aws s3 cp --only-show-errors "$W/results/core7_$3.log" "$S3R/results/" || true
  say "core7 $3 exit $rc"
}
F="$FINAL"
export MC_DYNAMO_CACHE_LIMIT=${MC_DYNAMO_CACHE_LIMIT:-2048}  # tests compile a flex graph per document length (the
# default 128 ran out after ~20 of the 64k documents on 2026-12-20, then the eager fallback needed 53 GB)
if [ "$ARM" = control ]; then  # the base itself (Ai2's final model, dense) is read on the same tests
  uv run --no-sync python scripts/e43_make_checkpoint.py --base "$BASE" --read dense --out "$W/base_810m" > "$W/base.log" 2>&1
fi
c() { echo $(( $1 % G )); }
if [ "$G" -ge 4 ]; then  # one test per card
  far "$(c 0)" "$F" "${ARM}_scaled" 524288,1048576,2097152,4194304 "$SEQ" &
  far "$(c 1)" "$F" "${ARM}_plain" 524288,1048576,2097152 0 &
  spans "$(c 2)" "$F" "$ARM" &
  core "$(c 3)" "$F" "$ARM" &
  wait
  if [ "$ARM" = control ]; then
    far "$(c 0)" "$W/base_810m" base_scaled 524288,1048576,2097152,4194304 65536 &
    far "$(c 1)" "$W/base_810m" base_plain 524288,1048576,2097152 0 &
    spans "$(c 2)" "$W/base_810m" base &
    core "$(c 3)" "$W/base_810m" base &
    wait
  fi
else  # one model's tests one after another on a card; the base's on the second card, or after them on a one-card node
  chain() {  # GPU MODEL TAG SCALE_REF (the short tests first: they show early whether the card runs every kernel)
    core "$1" "$2" "$3"
    spans "$1" "$2" "$3"
    far "$1" "$2" "${3}_plain" 524288,1048576,2097152 0
    far "$1" "$2" "${3}_scaled" 524288,1048576,2097152,4194304 "$4"
  }
  chain "$(c 0)" "$F" "$ARM" "$SEQ" &
  [ "$G" -ge 2 ] || wait
  [ "$ARM" = control ] && chain "$(c 1)" "$W/base_810m" base 65536 &
  wait
fi
say "done"
