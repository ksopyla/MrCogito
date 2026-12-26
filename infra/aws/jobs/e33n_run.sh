#!/bin/bash
# E33n, one arm × size end to end on one GPU (spec docs/experiments_specs/done_failed/E33n_lsa_testbed_topk_notes.md):
#   1. trunk  — FineWeb-Edu GPT-2 shards, rows of 4,096, warmup then constant learning rate
#   2. decay  — from the trunk's final weights, fresh optimizer, LongDocs-lite rows of 16,384, 1−sqrt decay
#   3. evals  — long-document loss by position at 4k–128k (notebook on / off), RULER (13 tasks, 4k–32k), core benchmarks
#
# AWS node (a launch.sh job; data from S3, results to s3://BUCKET/runs/e33n/<run>/, W&B offline):
#     infra/aws/jobs/e33n_run.sh ARM SIZE [LR] [TRUNK_TOKENS]
# Home server (Odra / Polonez, in tmux; data from data_build.sh, W&B as the server is set up):
#     E33N_DATA=DIR E33N_RUNS=DIR CUDA_VISIBLE_DEVICES=0 bash infra/aws/jobs/e33n_run.sh ARM SIZE [LR] [TRUNK_TOKENS]
#   E33N_BURST_H=5.5 E33N_COOL_MIN=20: train in bursts of at most 5.5 h with a 20 min cooldown between them
#   (Polonez heat rule); each burst ends with a checkpoint and the next resumes from it.
# E33N_MICRO_TRUNK / E33N_MICRO_DECAY: micro-batch per GPU (default: the driver's, sized for an 80 GB H100).
# E33N_CORE_BATCH (default 32) / E33N_RULER_BATCH (default 8): eval batch; on a 24 GB GPU use core 8 (batch 32 ×
#   2,048 tokens × the 50k vocabulary needs a 12 GB log-softmax).
# E33N_CORE_BACKEND (default sdpa): the core benchmarks' many short, ragged batches made flex attention's compiler
#   fail on Polonez (ptxas segfault, then "PassManager::run failed", 2026-11-05); SDPA needs no compile.
# E33N_RULER_LENGTHS (default 4096,8192,16384,32768): RULER lengths, 100 documents each (uncached decoding: the cost
#   grows with length; 4096 is LSA's headline column).
# A rerun skips the phases that already have a final model.
# Smoke tests: E33N_CMD_EXTRA="--local" (laptop trainer settings), E33N_SKIP_EVAL=1 (stop after the decay).
# E33p: E33N_EXPERIMENT=E33p (W&B / run id, S3 prefix runs/e33p/), E33N_FLOW=1 (instrumentation + weight
#   snapshots, plan §8). E33N_SEED=N: trainer seed N (default 42), run folder gets _seedN.
# E33N_DECAY_TOKENS: tokens of the long decay (default: the size's, scripts/run_e33n.py SIZES).
# E33N_GPUS=N: one model on N GPUs (data parallel, torchrun; same rows per optimizer step), and the three evals run
#   side by side on separate GPUs. On a home server pair it with CUDA_VISIBLE_DEVICES=0,1,2.
# E33N_LONG=1 (E33t stage C): after the decay, a 64k phase (LongDocs-lite rows of 65,536, 0.1B tokens at s30, from the
#   decay's final weights; trainer seed E33N_LONG_SEED, default 1 for every arm, so all arms see the same rows), then
#   the evals of that model as eval_*_long.json (the decay's own evals are kept). A run whose decay is already done
#   starts at the 64k phase. E33N_MICRO_LONG (default 1), E33N_GRAD_CKPT=1 (recompute layers: 24 GB cards).
#   E33N_LONG_TOKENS: tokens of the 64k phase (default: the size's, scripts/run_e33n.py SIZES; m100 at 1e8 repeats
#   the 30M stage's 0.1B tokens, E33t stage D+).
# E33N_LONGDOC_LENGTHS (default 4096,16384,32768,65536,131072): lengths of the long-document loss.
# E33N_MIX=NAME (E38): train on the built data mix s3://BUCKET/data/NAME/ (home: E33N_DATA/NAME) instead of the GPT-2
#   FineWeb-Edu / LongDocs-lite shards: its tokenizer, sources, row lengths and tokens per phase (run_e33n.py --mix).
# E33N_CKPT_S3=1 (AWS spot nodes): checkpoints go to S3 with the rest, and a relaunched node first pulls the run
#   folder back, so an interrupted run resumes from its newest checkpoint instead of starting over.
# E33N_LONG_STAGE (e.g. "stage 4"): the long phase's name on W&B when the run continues a finished model.
# E33N_TRUNK_INIT (E41 continued pre-training, 2026-12-05): a local model folder the trunk phase starts from (its
#   weights; a fresh optimizer and schedule) instead of a new model; unset = a new model, as before.
# E33N_STOP_AFTER=trunk (E42): write trunk_done.json after the trunk and stop (no decay, long phase or tests).
# E33N_COOL_TOKENS (E42): a cool-down on the trunk's unread rows before the decay (see the cool-down below);
#   E33N_STOP_AFTER=cool stops after it (cool_done.json). E42's second cool-down (2026-12-24): E33N_COOL_NAME (its
#   folder, log and NAME_done.json; default cool), E33N_COOL_WEIGHTS (the trunk's sources with new weights, a fresh
#   draw of rows with manifest seed E33N_COOL_DATA_SEED, default 2042, read from its start: no data cursor),
#   E33N_COOL_FLOOR (the decay's end, a fraction of the peak; default 0.1), E33N_COOL_NOTE (added to its W&B name).
#   E42a (2026-12-24): E33N_COOL_ROWS_PHASE reads another phase of the mix (m21mix_v7's mid), from its start.
#   E42a main stage (2026-12-25): E33N_COOL_DECAY_FRAC (the share of steps the decay takes; default 0.97, no stable
#   part) and E33N_COOL_WARMUP (warm-up steps; default 3 % of the phase) make the cool-down a warmup-stable-decay run.
# E33N_TRUNK_SET (E41 continued pre-training, 2026-12-05): extra `scripts/run_e33n.py cmd` words for the trunk phase
#   only, e.g. "--set tree_row_mix=1.0,0.0,0.0 --set tree_sparse=false" (the arm's settings changed in the trunk).
# E33N_LATE_NOTE (e.g. "with recall questions"): added to the W&B name of stages 2 and 3 only, for a run whose
#   later stages read another mix than its stage 1 did (E39, 2026-11-24).
set -uo pipefail
ARM="$1"; SIZE="$2"; LR="${3:-}"; TT="${4:-}"
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_PROJECT=MrCogito EXPERIMENT_ID=${E33N_EXPERIMENT:-E33n}
if [ -f /etc/mrcogito.env ]; then
  source /etc/mrcogito.env
  D="$MC_DISK/data"; RUNS="$MC_DISK/runs"
  source "$(dirname "${BASH_SOURCE[0]}")/wandb_env.sh"   # online with the key from Secrets Manager, else offline
else
  D="${E33N_DATA:?set E33N_DATA}"; RUNS="${E33N_RUNS:?set E33N_RUNS}"; MC_BUCKET=""
fi
# E33N_TAG: an extra word in the run name (e.g. muon0.01), so two recipes of one arm and size keep apart
RUN="e33n_${SIZE}_${ARM}${E33N_TAG:+_$E33N_TAG}${LR:+_lr$LR}${TT:+_tok$TT}${E33N_SEED:+_seed$E33N_SEED}"
EXP=$(echo "$EXPERIMENT_ID" | tr "[:upper:]" "[:lower:]")
R="$RUNS/$RUN"; S3R="${MC_BUCKET:+s3://$MC_BUCKET/runs/$EXP/$RUN}"
export WANDB_DIR="$R/wandb"
mkdir -p "$R" "$WANDB_DIR"
log() { echo "[e33n $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$R/events.log"; }
sync_up() {
  [ -n "$S3R" ] || return 0
  [ "${MC_NODE_RANK:-0}" = 0 ] || return 0   # a multi-node job: the first node keeps the run folder in S3
  if [ -n "${E33N_CKPT_S3:-}" ]; then
    aws s3 sync --only-show-errors "$R/" "$S3R/" || true
  else
    aws s3 sync --only-show-errors "$R/" "$S3R/" --exclude "*/checkpoint-*" --exclude "*optimizer.pt" \
      --exclude "*rng_state*" --exclude "*.pth" || true
  fi
}
if [ -n "$S3R" ] && [ -n "${E33N_CKPT_S3:-}" ]; then   # a relaunched spot node: take the run folder back first
  aws s3 sync --only-show-errors "$S3R/" "$R/" || true
fi
G="${E33N_GPUS:-1}"
IFS=, read -ra GL <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((G - 1)))}"   # the GPUs this run may use
SYNC=""
if [ -n "$S3R" ]; then ( while sleep 900; do sync_up; done ) & SYNC=$!; fi
finish() { [ -n "$SYNC" ] && kill "$SYNC" 2>/dev/null; sync_up; }

# a multi-node job (E42 long stages, 2026-12-26): only the first node's process writes a phase's final weights, so the
# next phase on the other nodes would start from nothing. The first node marks the phase in S3 once its run folder is
# there (NAME_final.json); the others wait for the mark (up to 40 min) and take the phase's folder, checkpoints left out.
mark_final() {   # only once the phase's final weights are in S3; the mark names the exact folder
  [ -n "$S3R" ] && [ "${MC_NODE_RANK:-0}" = 0 ] && [ "${MC_NODES:-1}" -gt 1 ] || return 0
  local f rel
  f=$(ls -d "$R/$1"/*/final 2>/dev/null | tail -1); rel="${f#$R/}"
  [ -n "$f" ] && aws s3 ls "$S3R/$rel/model.safetensors" >/dev/null 2>&1 \
    || { log "$1: final weights ${rel:-(none)} not in S3 after the sync: no mark"; return 1; }
  echo "{\"phase\": \"$1\", \"final\": \"$rel\", \"done\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" > "$R/${1}_final.json"
  aws s3 cp --only-show-errors "$R/${1}_final.json" "$S3R/${1}_final.json"
}
await_final() {  # fails when the mark never comes or its weights do not arrive (the job then ends; the keeper relaunches)
  [ -n "$S3R" ] && [ "${MC_NODE_RANK:-0}" != 0 ] || return 0
  local i rel=""
  for i in $(seq 1 240); do
    aws s3 cp --only-show-errors "$S3R/${1}_final.json" "$R/${1}_final.json" 2>/dev/null && break; sleep 10
  done
  [ -f "$R/${1}_final.json" ] || { log "$1: no final mark from the first node in 40 min"; return 1; }
  rel=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['final'])" "$R/${1}_final.json") \
    || { log "$1: unreadable final mark"; return 1; }
  case "$rel" in "$1"/*/final) ;; *) log "$1: final mark names '$rel', not a folder of this phase"; return 1;; esac
  aws s3 sync --only-show-errors "$S3R/$1/" "$R/$1/" --exclude "*/checkpoint-*" || { log "$1: sync of the final weights failed"; return 1; }
  [ -f "$R/$rel/model.safetensors" ] && [ "$(ls -d "$R/$1"/*/final | tail -1)" = "$R/$rel" ] \
    || { log "$1: the marked weights $rel are not the newest final here"; return 1; }
  log "$1: final weights taken from S3 ($rel)"
}

# newest complete checkpoint of a phase (trainer_state.json is written last; a half-copied one from S3 has none)
newest_ck() {
  local d
  for d in $(ls -d "$R/$1"/*/checkpoint-* 2>/dev/null | awk -F'checkpoint-' '{print $NF" "$0}' | sort -rn | cut -d' ' -f2); do
    [ -f "$d/trainer_state.json" ] && { echo "$d"; return; }
  done
}
# the last invocation stopped on its wall-clock budget, even if exit code 3 was lost at shutdown
# (Polonez dense arm, 2026-11-06 15:00 UTC: budget line logged and checkpoint saved, yet rc != 3)
budget_hit() { awk '/STARTING TRAINING/{f=0} /Wall-clock budget of/{f=1} END{exit !f}' "$R/$1.log"; }

# phase NAME CMD: run a training phase; with E33N_BURST_H, in bursts that resume from the newest checkpoint.
# A relaunch after a failure also continues from this phase's newest checkpoint instead of starting over.
phase() {
  local name=$1 cmd=$2 ck rc
  # an empty command (scripts/run_e33n.py cmd failed; its error is on the job's stdout) is a failure, not a phase
  # that ran: 2026-11-29 run 11 logged "long done:" with no model twelve times (a mix.json whose shared sources
  # had no rows_available) and the keeper relaunched it every 10 minutes
  [ -n "${cmd// /}" ] || { log "$name: no command (scripts/run_e33n.py cmd failed)"; return 1; }
  ck=$(newest_ck "$name")
  [ -n "$ck" ] && log "$name restarts from ${ck##*/}"
  while true; do
    ( export RUN_ID_SUFFIX="${ARM}_${SIZE}_${name}"   # arms launched in the same second get distinct W&B runs
      # E33N_PLAIN (e.g. "150M concept memory, Muon"): the W&B display name in plain words, plus the stage
      if [ -n "${E33N_PLAIN:-}" ]; then
        late="${E33N_LATE_NOTE:+, $E33N_LATE_NOTE}"
        # E33N_LONG_STAGE (e41_long.sh: "stage 4"): what the long phase is called when it is not the third stage
        case "$name" in trunk) st="stage 1 of 3";; cool*) st="cool-down${E33N_COOL_NOTE:+, $E33N_COOL_NOTE}";;
          decay) st="stage 2 of 3$late";;
          long) st="${E33N_LONG_STAGE:-stage 3 of 3}$late";; *) st="$name";; esac
        export MC_WANDB_NAME="$E33N_PLAIN, $st"
      fi
      eval "$cmd${E33N_BURST_H:+ --max_train_hours $E33N_BURST_H}${ck:+ --resume_from_checkpoint $ck}" ) \
      >> "$R/$name.log" 2>&1
    rc=$?
    [ "$rc" = 0 ] && return 0
    [ "$rc" = 3 ] || budget_hit "$name" || return "$rc"
    ck=$(newest_ck "$name")
    log "$name burst ended at ${ck##*/}; cooldown ${E33N_COOL_MIN:-20} min"
    sync_up
    sleep $(( ${E33N_COOL_MIN:-20} * 60 ))
    log "$name resumes from ${ck##*/}"
  done
}

log "start $RUN on ${MC_IID:-$(hostname)} GPU ${CUDA_VISIBLE_DEVICES:-all} ($G per model)"
if [ -n "$MC_BUCKET" ] && [ -n "${E33N_MIX:-}" ]; then
  # E38: a built data mix (scripts/build_m21_mix.py), copied whole; scripts/run_e33n.py --mix reads its phases
  aws s3 sync --only-show-errors "s3://$MC_BUCKET/data/$E33N_MIX/" "$D/$E33N_MIX/"
  log "data: mix $E33N_MIX, $(ls "$D/$E33N_MIX"/*_train_*.bin | wc -l) train shards, $(du -sh "$D/$E33N_MIX" | cut -f1)"
elif [ -n "$MC_BUCKET" ]; then
  mkdir -p "$D/fineweb_edu_gpt2"
  NSH=$(uv run python -c "import sys; sys.path.insert(0, '.'); from scripts.run_e33n import SIZES; print(int(float('${TT:-0}') or SIZES['$SIZE']['trunk']) // 100_000_000 + 2)")
  aws s3 cp --only-show-errors "s3://$MC_BUCKET/data/fineweb_edu_gpt2/finewebedu_val_000000.bin" "$D/fineweb_edu_gpt2/"
  for i in $(seq 1 "$NSH"); do
    f=$(printf "finewebedu_train_%06d.bin" "$i")
    aws s3 cp --only-show-errors "s3://$MC_BUCKET/data/fineweb_edu_gpt2/$f" "$D/fineweb_edu_gpt2/" || true
  done
  aws s3 sync --only-show-errors "s3://$MC_BUCKET/data/tokenizer_gpt2/" "$D/tokenizer_gpt2/"
  aws s3 sync --only-show-errors "s3://$MC_BUCKET/data/longdocs_lite_gpt2/" "$D/longdocs_lite_gpt2/"
fi
[ -n "${E33N_MIX:-}" ] || log "data: $(ls "$D"/fineweb_edu_gpt2/finewebedu_train_*.bin | wc -l) FineWeb shards, $(ls "$D"/longdocs_lite_gpt2/*_train_*.bin | wc -l) LongDocs-lite shards"
[ -n "${E33N_MIX:-}" ] && E33N_CMD_EXTRA="${E33N_CMD_EXTRA:-} --mix $D/$E33N_MIX"

TRUNK=$(ls -d "$R"/trunk/*/final 2>/dev/null | tail -1)
if [ -z "$TRUNK" ]; then
  CMD=$(uv run python scripts/run_e33n.py cmd --arm "$ARM" --size "$SIZE" --phase trunk --data "$D" --out "$R" \
        ${LR:+--lr $LR} ${TT:+--tokens $TT} ${E33N_MICRO_TRUNK:+--micro $E33N_MICRO_TRUNK} ${E33N_TRUNK_INIT:+--init $E33N_TRUNK_INIT} --eval_every 500 --wandb ${E33N_FLOW:+--flow} ${E33N_SEED:+--seed $E33N_SEED} --gpus "$G" ${E33N_CMD_EXTRA:-} ${E33N_TRUNK_SET:-})
  echo "$CMD" > "$R/trunk.cmd"
  log "trunk start"
  phase trunk "$CMD" || { log "trunk FAILED"; tail -40 "$R/trunk.log"; finish; exit 1; }
  TRUNK=$(ls -d "$R"/trunk/*/final | tail -1)
fi
log "trunk done: $TRUNK"
sync_up
# E33N_STOP_AFTER=trunk (E42, 2026-12-19): the trunk is its own stage (its own keeper and done-marker
# trunk_done.json); the decay and long stages follow from its final weights in a later launch
if [ "${E33N_STOP_AFTER:-}" = trunk ]; then
  echo "{\"trunk\": \"$TRUNK\", \"done\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" > "$R/trunk_done.json"
  sync_up
  log "stopping after the trunk (E33N_STOP_AFTER)"; finish; exit 0
fi

# E33N_COOL_TOKENS (E42, 2026-12-23; author: "Yes, plan it"): a cool-down before the decay — a short decay at the
# trunk's row length on the trunk's own rows, read from its data cursor (rows it never read: MC_START_CURSOR,
# training/rows_progress.py), from the trunk's final weights (scripts/run_e33n.py --phase cool); the decay then starts
# from the cool-down's final weights. E33N_STOP_AFTER=cool: write cool_done.json after it and stop.
if [ -n "${E33N_COOL_TOKENS:-}" ]; then
  CN="${E33N_COOL_NAME:-cool}"   # the cool-down's folder, log, command file and NAME_done.json
  COOL=$(ls -d "$R/$CN"/*/final 2>/dev/null | tail -1)
  if [ -z "$COOL" ]; then
    if [ -n "${E33N_COOL_ROWS_PHASE:-}" ]; then
      # E42a's pilot (2026-12-24): another phase of the mix (m21mix_v7's mid: its own sources, weights and rows),
      # read from the start of its draw (the manifest's seed, or E33N_COOL_DATA_SEED; E33N_COOL_WEIGHTS reweights it)
      START=""; CX="--rows_phase $E33N_COOL_ROWS_PHASE${E33N_COOL_DATA_SEED:+ --data_seed $E33N_COOL_DATA_SEED}"
      [ -n "${E33N_COOL_WEIGHTS:-}" ] && CX="$CX --weights $E33N_COOL_WEIGHTS"
      WHY="the mix's phase $E33N_COOL_ROWS_PHASE${E33N_COOL_WEIGHTS:+ with weights $E33N_COOL_WEIGHTS}"
    elif [ -n "${E33N_COOL_WEIGHTS:-}" ]; then
      # E42's second cool-down (2026-12-24): the trunk's sources and files with new weights, its own draw of rows
      # (manifest seed), read from the start of that draw (no cursor: about 60 % of its rows are ones the trunk read)
      START=""; CX="--weights $E33N_COOL_WEIGHTS --data_seed ${E33N_COOL_DATA_SEED:-2042}"
      WHY="the trunk's sources with weights $E33N_COOL_WEIGHTS, rows drawn with seed ${E33N_COOL_DATA_SEED:-2042}"
    else
      # the trunk's last checkpoint (its final step) holds the data cursor
      TCK=$(ls -d "$(dirname "$TRUNK")"/checkpoint-* 2>/dev/null | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
      CUR=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['data_cursor_rows'])" "$TCK/mc_progress.json" 2>/dev/null)
      [ -n "$CUR" ] || { log "$CN: no data cursor in ${TCK:-the trunk folder}/mc_progress.json"; finish; exit 1; }
      # the cursor goes into a command line that phase() evals: digits only
      case "$CUR" in *[!0-9]*) log "$CN: data cursor '$CUR' is not a row count"; finish; exit 1;; esac
      START="MC_START_CURSOR=$CUR "; CX=""
      WHY="the trunk's rows from its data cursor $CUR (${TCK##*/})"
    fi
    CMD=$(uv run python scripts/run_e33n.py cmd --arm "$ARM" --size "$SIZE" --phase cool --name "$CN" $CX \
          ${E33N_COOL_FLOOR:+--lr_floor $E33N_COOL_FLOOR} ${E33N_COOL_DECAY_FRAC:+--decay_frac $E33N_COOL_DECAY_FRAC} \
          ${E33N_COOL_WARMUP:+--warmup $E33N_COOL_WARMUP} --data "$D" --out "$R" \
          ${LR:+--lr $LR} --tokens "$E33N_COOL_TOKENS" ${E33N_MICRO_TRUNK:+--micro $E33N_MICRO_TRUNK} --init "$TRUNK" --eval_every 200 --wandb ${E33N_SEED:+--seed $E33N_SEED} --gpus "$G" ${E33N_CMD_EXTRA:-} ${E33N_TRUNK_SET:-})
    echo "$START$CMD" > "$R/$CN.cmd"
    log "$CN start: $E33N_COOL_TOKENS tokens, $WHY, the rate to ${E33N_COOL_FLOOR:-0.1} of the peak${E33N_COOL_DECAY_FRAC:+ over the last $E33N_COOL_DECAY_FRAC of the steps}"
    phase "$CN" "${CMD:+$START$CMD}" || { log "$CN FAILED"; tail -40 "$R/$CN.log"; finish; exit 1; }
    COOL=$(ls -d "$R/$CN"/*/final | tail -1)
  fi
  log "$CN done: $COOL"
  sync_up
  TRUNK="$COOL"
  if [ "${E33N_STOP_AFTER:-}" = cool ]; then
    echo "{\"cool\": \"$COOL\", \"done\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" > "$R/${CN}_done.json"
    sync_up
    log "stopping after the cool-down $CN (E33N_STOP_AFTER)"; finish; exit 0
  fi
fi

DECAY=$(ls -d "$R"/decay/*/final 2>/dev/null | tail -1)
if [ -z "$DECAY" ]; then
  CMD=$(uv run python scripts/run_e33n.py cmd --arm "$ARM" --size "$SIZE" --phase decay --data "$D" --out "$R" \
        ${LR:+--lr $LR} ${E33N_DECAY_TOKENS:+--tokens $E33N_DECAY_TOKENS} ${E33N_MICRO_DECAY:+--micro $E33N_MICRO_DECAY} --init "$TRUNK" --eval_every 200 --wandb ${E33N_FLOW:+--flow} ${E33N_SEED:+--seed $E33N_SEED} --gpus "$G" ${E33N_CMD_EXTRA:-})
  echo "$CMD" > "$R/decay.cmd"
  log "decay start"
  phase decay "$CMD" || { log "decay FAILED"; tail -40 "$R/decay.log"; finish; exit 1; }
  sync_up; { mark_final decay && await_final decay; } || { log "decay: handoff between nodes FAILED"; finish; exit 1; }
  DECAY=$(ls -d "$R"/decay/*/final | tail -1)
fi
log "decay done: $DECAY"
sync_up
MODEL="$DECAY"; SFX=""
if [ -n "${E33N_LONG:-}" ]; then
  LONG=$(ls -d "$R"/long/*/final 2>/dev/null | tail -1)
  if [ -z "$LONG" ]; then
    CMD=$(uv run python scripts/run_e33n.py cmd --arm "$ARM" --size "$SIZE" --phase long --data "$D" --out "$R" \
          ${E33N_LONG_TOKENS:+--tokens $E33N_LONG_TOKENS} ${E33N_MICRO_LONG:+--micro $E33N_MICRO_LONG} --init "$DECAY" --eval_every 100 --wandb ${E33N_FLOW:+--flow} --seed "${E33N_LONG_SEED:-1}" --gpus "$G" ${E33N_GRAD_CKPT:+--grad_ckpt} ${E33N_CMD_EXTRA:-})
    echo "$CMD" > "$R/long.cmd"
    log "long start"
    phase long "$CMD" || { log "long FAILED"; tail -40 "$R/long.log"; finish; exit 1; }
    sync_up; { mark_final long && await_final long; } || { log "long: handoff between nodes FAILED"; finish; exit 1; }
    LONG=$(ls -d "$R"/long/*/final | tail -1)
  fi
  log "long done: $LONG"
  sync_up
  MODEL="$LONG"; SFX="_long"
fi
[ -n "${E33N_SKIP_EVAL:-}" ] && { log "evals skipped"; finish; exit 0; }

ev_longdoc() {
  log "eval long-document loss${SFX:+ ($SFX)}"
  uv run python evaluation/long_doc_loss.py --checkpoint "$MODEL" --data "$D/longdocs_lite_gpt2" \
    --lengths "${E33N_LONGDOC_LENGTHS:-4096,16384,32768,65536,131072}" --rows 8 --notes_off --open_off --gist_off --open_reuse --out "$R/eval_longdoc$SFX.json" > "$R/eval_longdoc$SFX.log" 2>&1 \
    || log "long-document eval FAILED (see eval_longdoc$SFX.log)"
  sync_up
}
ev_ruler() {
  log "eval RULER${SFX:+ ($SFX)}"
  uv run --with wonderwords python evaluation/run_lsa_suite.py --checkpoint "$MODEL" --tokenizer "$D/tokenizer_gpt2" \
    --suite ruler --lengths "${E33N_RULER_LENGTHS:-4096,8192,16384,32768}" --limit 100 --batch "${E33N_RULER_BATCH:-8}" --out "$R/eval_ruler$SFX.json" > "$R/eval_ruler$SFX.log" 2>&1 \
    || log "RULER FAILED (see eval_ruler$SFX.log)"
  sync_up
}
ev_core() {
  log "eval core${SFX:+ ($SFX)}"
  uv run python evaluation/run_lsa_suite.py --checkpoint "$MODEL" --tokenizer "$D/tokenizer_gpt2" --suite core \
    --limit 0 --batch "${E33N_CORE_BATCH:-32}" --backend "${E33N_CORE_BACKEND:-sdpa}" --out "$R/eval_core$SFX.json" > "$R/eval_core$SFX.log" 2>&1 || log "core FAILED (see eval_core$SFX.log)"
}
n=${#GL[@]}
if [ "$G" -gt 1 ] && [ "$n" -gt 2 ]; then   # one eval per GPU, side by side
  ( export CUDA_VISIBLE_DEVICES="${GL[0]}"; ev_longdoc ) & P1=$!
  ( export CUDA_VISIBLE_DEVICES="${GL[1]}"; ev_ruler ) & P2=$!
  ( export CUDA_VISIBLE_DEVICES="${GL[2]}"; ev_core ) & P3=$!
  wait "$P1" "$P2" "$P3"   # not a bare wait: the S3 sync loop runs in the background until finish
elif [ "$G" -gt 1 ] && [ "$n" -eq 2 ]; then   # the long-document loss keeps a card to itself (128k: ~19 GB of 24)
  ( export CUDA_VISIBLE_DEVICES="${GL[0]}"; ev_longdoc ) & P1=$!
  ( export CUDA_VISIBLE_DEVICES="${GL[1]}"; ev_ruler; ev_core ) & P2=$!
  wait "$P1" "$P2"
else
  ev_longdoc; ev_ruler; ev_core
fi
log "done"
finish
