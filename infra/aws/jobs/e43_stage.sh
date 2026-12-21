#!/bin/bash
# E43 paid stage (docs/experiments_specs/done_failed/E43_memory_graft.md): ONE arm on one multi-GPU node, then its tests.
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
#   launch.sh words: infra/aws/jobs/e43_stage.sh ARM [TOKENS] [LR] [SAVE] [SEQ] [TESTS] [ALSO] [PICK]
#   TESTS: which tests to run, of far,spans,core,spans128,ruler,far4m,thresh (default far,spans,core). far4m: the ARM's
#   model on the 4M rows, plain and scaled, split over the cards (sliced concept build). spans128: the 15 held-out
#   documents of 128k+ (data/longctx_release/spans_128k.json.gz, built 2026-12-20 by long_context_compare.py prepare
#   --span 131072, the 64k set's recipe; the 64k rebuild matched the stored one byte for byte); ruler: RULER's 13 tasks
#   at 4k-32k, E43_RULER_LIMIT documents each (default 50). A node launched once the final model is in S3 only tests
#   (e.g. "control 600000000 5e-5 50 131072" reruns the control's and the base's tests; events in events_tests.log).
#   ALSO: more models to test on the same node, comma-separated: base (Ai2's final model, dense) or another arm whose
#   final model is in S3 (e.g. "graft ... 131072 core,spans128,ruler control,base": one chain per model, a card each;
#   every result lands in this ARM's results/ folder, named by the model's tag). "-" for none.
#   PICK (far4m only, 2026-12-21): one MODE:I/P, e.g. scaled:0/2 (the depths d with d % P == I, with or without the
#   test-time scale), for a one-card node; the other parts on other nodes, each with its own events log.
#   e.g. MC_SPOT=1 bash infra/aws/launch.sh e43-graft 40 "infra/aws/jobs/e43_stage.sh graft" claude/memory-graft-1e4c3e g7e.24xlarge
#   A node with fewer than 4 cards (the control on one card) accumulates the 4 rows and runs the tests one by one.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
[ -f scripts/e43_train_cmd.py ] || { echo "[e43] not at the repo root: $PWD"; exit 1; }
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
export MC_SPARSE_CHUNK_LOG2=${MC_SPARSE_CHUNK_LOG2:-30}  # the tree read in larger chunks (Odra profile: 17 % faster, 96 GB cards)
ARM=$1 TOKENS=${2:-600000000} LR=${3:-5e-5} SAVE=${4:-50} SEQ=${5:-131072} TESTS=${6:-far,spans,core} ALSO=${7:-} PICK=${8:-}
[ "$ALSO" = - ] && ALSO=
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
want far4m && EVK=events_far4m${PICK:+_${PICK//[:\/]/_}}.log # own logs (another node may write events_tests.log)
want thresh && EVK=events_thresh.log
say() { echo "[e43] $(date -u +%Y-%m-%dT%H:%M:%SZ) $ARM: $*" | tee -a "$W/events.log"; aws s3 cp --only-show-errors "$W/events.log" "$S3R/$EVK" || true; }
G=$(nvidia-smi -L | wc -l)
say "node: $G x $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1), $(nproc) CPUs"
uv pip install --quiet flash-linear-attention==0.5.2 || { say "fla install failed"; exit 1; }
want ruler && { uv pip install --quiet wonderwords || say "wonderwords install failed: RULER will fail"; }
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
aws s3 cp --only-show-errors "$S3D/longctx_release/spans_128k.json.gz" "$W/spans_128k.json.gz"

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
spans() {  # GPU MODEL TAG [64k|128k]
  local k=${4:-64k}
  if [ "$k" = 64k ]; then want spans || return 0; else want spans128 || return 0; fi
  CUDA_VISIBLE_DEVICES=$1 uv run --no-sync python evaluation/long_context_compare.py score --spans "$W/spans_$k.json.gz" \
    --model "$2" --swap > "$W/results/spans${k}_$3.json" 2> "$W/results/spans${k}_$3.log"
  local rc=$?
  aws s3 cp --only-show-errors "$W/results/spans${k}_$3.json" "$S3R/results/" || true
  aws s3 cp --only-show-errors "$W/results/spans${k}_$3.log" "$S3R/results/" || true
  say "spans$k $3 exit $rc"
}
ruler() {  # GPU MODEL TAG (the model's own tokenizer sizes the prompts; greedy answers through its streamed state)
  want ruler || return 0
  CUDA_VISIBLE_DEVICES=$1 uv run --no-sync python evaluation/run_lsa_suite.py --hf_model "$2" --tokenizer "$2" \
    --suite ruler --lengths 4096,8192,16384,32768 --limit "${E43_RULER_LIMIT:-50}" --batch 8 \
    --answers_out "$W/results/ruler_$3_answers.jsonl" --out "$W/results/ruler_$3.json" > "$W/results/ruler_$3.log" 2>&1
  local rc=$?
  for f in "ruler_$3.json" "ruler_$3_answers.jsonl" "ruler_$3.log"; do
    aws s3 cp --only-show-errors "$W/results/$f" "$S3R/results/" || true
  done
  say "ruler $3 exit $rc: $(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('mean'))" "$W/results/ruler_$3.json" 2>/dev/null)"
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
models=("$ARM|$F|$SEQ")  # TAG|FOLDER|SCALE_REF (the far read's test-time scale: the row length it trained at)
[ "$ARM" = control ] && models+=("base||65536")  # the base itself (Ai2's final model, dense) on the same tests
for m in ${ALSO//,/ }; do
  case "$m" in
    base) [[ " ${models[*]} " == *" base|"* ]] || models+=("base||65536") ;;
    *) if aws s3 ls "s3://$MC_BUCKET/runs/e43/$m/final/model.safetensors" > /dev/null 2>&1 \
          && aws s3 sync --only-show-errors "s3://$MC_BUCKET/runs/e43/$m/final/" "$W/${m}_final/"; then
         models+=("$m|$W/${m}_final|$SEQ")
       else say "no final model of $m in S3: skipped"; fi ;;
  esac
done
if [[ " ${models[*]} " == *" base|"* ]]; then
  uv run --no-sync python scripts/e43_make_checkpoint.py --base "$BASE" --read dense --out "$W/base_810m" > "$W/base.log" 2>&1
fi
c() { echo $(( $1 % G )); }
chain() {  # GPU MODEL TAG SCALE_REF (the short tests first: they show early whether the card runs every kernel)
  core "$1" "$2" "$3"
  spans "$1" "$2" "$3" 64k
  spans "$1" "$2" "$3" 128k
  ruler "$1" "$2" "$3"
  far "$1" "$2" "${3}_plain" 524288,1048576,2097152 0
  far "$1" "$2" "${3}_scaled" 524288,1048576,2097152,4194304 "$4"
}
# far4m (2026-12-21): the ARM's model on the 4M rows only (the battery's 512k-4M draws, so the texts the control read
# at 4M), with and without the test-time scale, the concepts built E43_SLICE blocks at a time (the whole-row build ran
# out of a 96 GB card at 4M); the 16 rows split over the cards, a card reading its parts one after another.
if want far4m; then
  if [ -n "$PICK" ]; then  # one part of one set on this node
    pm=${PICK%%:*} pp=${PICK#*:}
    P=${pp##*/}
    jobs4m=("$pm|$([ "$pm" = scaled ] && echo "$SEQ" || echo 0)|${pp%%/*}")
  else
    P=$(( G >= 2 ? G / 2 : 1 ))
    jobs4m=()
    for set in "plain|0" "scaled|$SEQ"; do
      for (( i = 0; i < P; i++ )); do jobs4m+=("${set%%|*}|${set##*|}|$i"); done
    done
  fi
  for k in $(seq 0 $(( (${#jobs4m[@]} < G ? ${#jobs4m[@]} : G) - 1 ))); do
    ( for (( j = k; j < ${#jobs4m[@]}; j += G )); do
        IFS='|' read -r mode ref i <<< "${jobs4m[$j]}"
        tag="${ARM}_${mode}_4m_p${i}of${P}"
        ( while sleep 600; do  # each row's result to S3 as it lands (a row takes an hour or more at 4M)
            aws s3 cp --only-show-errors "$W/results/far_$tag.log" "$S3R/results/" || true
            aws s3 cp --only-show-errors "$W/results/far_$tag.json" "$S3R/results/" 2>/dev/null || true
          done ) &
        up=$!
        CUDA_VISIBLE_DEVICES=$(c "$k") uv run --no-sync python scripts/e43_far_read.py --model "$F" \
          --smol_tokenizer "$W/smol_tokenizer" --mix "$W/filler" --lengths 524288,1048576,2097152,4194304 \
          --compute 4194304 --part "$i/$P" --depths 8 --log_scale_ref "$ref" --slice_blocks "${E43_SLICE:-256}" \
          --out "$W/results/far_$tag.json" > "$W/results/far_$tag.log" 2>&1
        rc=$?
        kill "$up" 2>/dev/null
        aws s3 cp --only-show-errors "$W/results/far_$tag.json" "$S3R/results/" || true
        aws s3 cp --only-show-errors "$W/results/far_$tag.log" "$S3R/results/" || true
        say "far $tag exit $rc: $(tail -1 "$W/results/far_$tag.log" | cut -c1-300)"
      done ) &
  done
  wait
fi
# thresh (2026-12-21, diagnosis): the graft read nothing at 4M (0 of 21 digits, generic answers even near the start)
# where it read 42 of 56 at 2M. The 4M row's kept keys hold 8 x 4.0M x 128 = 4.1e9 numbers, past 2^31; the 2M row's
# 2.04e9, just under. Same text, needle and question read twice: the whole 2.24M row (past 2^31) and only its last
# 2.05M tokens (under it, the needle still inside): a collapse in the first alone is a size bug, not the model.
if want thresh; then
  for run in "full|0" "last|2050000"; do
    IFS='|' read -r tag last <<< "$run"
    CUDA_VISIBLE_DEVICES=$(c 0) uv run --no-sync python scripts/e43_far_read.py --model "$F" \
      --smol_tokenizer "$W/smol_tokenizer" --mix "$W/filler" --lengths 2359296 --depths 8 --part 1/4 \
      --log_scale_ref 0 --last "$last" --slice_blocks "${E43_SLICE:-256}" \
      --out "$W/results/far_${ARM}_thresh_$tag.json" > "$W/results/far_${ARM}_thresh_$tag.log" 2>&1
    rc=$?
    aws s3 cp --only-show-errors "$W/results/far_${ARM}_thresh_$tag.json" "$S3R/results/" || true
    aws s3 cp --only-show-errors "$W/results/far_${ARM}_thresh_$tag.log" "$S3R/results/" || true
    say "far thresh $tag exit $rc: $(tail -1 "$W/results/far_${ARM}_thresh_$tag.log" | cut -c1-300)"
  done
fi
n=${#models[@]}
if [ "$n" = 1 ] && [ "$G" -ge 4 ]; then  # one model on a 4-card node: one test per card
  far "$(c 0)" "$F" "${ARM}_scaled" 524288,1048576,2097152,4194304 "$SEQ" &
  far "$(c 1)" "$F" "${ARM}_plain" 524288,1048576,2097152 0 &
  { spans "$(c 2)" "$F" "$ARM" 64k; spans "$(c 2)" "$F" "$ARM" 128k; } &
  { core "$(c 3)" "$F" "$ARM"; ruler "$(c 3)" "$F" "$ARM"; } &
  wait
else  # a chain per model, a card each; with more models than cards, a card runs its chains one after another
  for k in $(seq 0 $(( (n < G ? n : G) - 1 ))); do
    ( for (( i = k; i < n; i += G )); do
        IFS='|' read -r tag dir ref <<< "${models[$i]}"
        chain "$k" "${dir:-$W/base_810m}" "$tag" "$ref"
      done ) &
  done
  wait
fi
say "done"
