#!/bin/bash
# E43 on Odra (free work before any paid run), from ~/dev/MrCogito-graft. Every job takes its card through the shared
# lock (~/dev/MrCogito-tree/Cache/e41/card<G>.lock, flock on fd 9, held until the job ends), so it waits for whatever
# holds the card and nothing else starts on it meanwhile. Cards 0 and 2 only (card 1 is another session's).
#   setsid nohup bash scripts/e43_odra.sh JOB GPU [args...] > /dev/null 2>&1 < /dev/null &
# Jobs:
#   bench GPU BASE READ LENGTHS [TAG]  one training step by row length (scripts/e43_step_bench.py); TAG names the run
#   smoke GPU ARM BASE SEQ ROWS        P3: ARM (graft | control) trained on ROWS rows of SEQ tokens of the re-tokenized
#                                      256k-stage mix, 4 rows a step, AdamW LR (env, 5e-5) linear warm-up 5 % and decay,
#                                      held-out loss at the start and every 25 steps
#   ckpt GPU BASE READ NAME            a local checkpoint folder of the base (dense) or the untrained graft (tree)
#   spans GPU NAME [MAX_DOCS]          P1/P2: the release documents (64k spans, bits per byte at every context budget)
#   far GPU NAME LENGTHS [EXTRA...]    the planted-number battery (scripts/e43_far_read.py) on the repeat-free filler
# Log: Cache/e43/events.log (UTC); outputs under Cache/e43/.
set -uo pipefail
cd ~/dev/MrCogito-graft || exit 1
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
T=~/dev/MrCogito-tree
E=Cache/e43
mkdir -p "$E"/{smoke,bench,ckpt,evals}
JOB=$1 G=$2
shift 2
say() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $JOB card $G: $*" >> "$E/events.log"; }
case $G in 0|2) ;; *) say "refused: card $G (only 0 and 2)"; exit 1 ;; esac
if [ "$JOB" = smoke ]; then  # the re-tokenized mix must be complete (both arms read the same rows), before the card
  until grep -q "retokenize: exit 0" "$E/m21mix_xl1_natrep_dolma2.log" 2>/dev/null; do
    grep -q "retokenize: exit [1-9]" "$E/m21mix_xl1_natrep_dolma2.log" 2>/dev/null \
      && { say "the mix conversion failed"; exit 1; }
    sleep 60
  done
fi
exec 9> "$T/Cache/e41/card$G.lock"
say "waiting for the card lock"
flock 9
say "card taken ($(nvidia-smi -i "$G" --query-gpu=temperature.gpu,memory.used --format=csv,noheader))"
PY=(uv run --no-sync python)
rc=0
case $JOB in
  bench)
    BASE=$1 READ=$2 LENS=$3
    tag="$(basename "$BASE")_${READ}${4:+_$4}"
    CUDA_VISIBLE_DEVICES=$G "${PY[@]}" scripts/e43_step_bench.py --base "$BASE" --read "$READ" --lengths "$LENS" --draws "${DRAWS:-bounded,cut}" \
      --steps 3 --out "$E/bench/$tag.json" > "$E/bench/$tag.log" 2>&1 || rc=$?
    say "bench $tag exit $rc"
    ;;
  smoke)
    ARM=$1 BASE=$2 SEQ=$3 ROWS=$4
    out="$E/smoke/${ARM}_$(basename "$BASE")_L$SEQ"
    mkdir -p "$out"
    cmd=$("${PY[@]}" scripts/e43_train_cmd.py --arm "$ARM" --base "$BASE" --mix "$E/m21mix_xl1_natrep_dolma2" \
          --out "$out" --tokens $(( ROWS * SEQ )) --rows_per_step 4 --seq "$SEQ" --lr "${LR:-5e-5}" --eval_rows 4 \
          --eval_every 25 --save_every 125 --workers 2 --lenient 2> "$out/cmd.err") \
      || { say "smoke $ARM: command failed: $(tail -2 "$out/cmd.err")"; exit 1; }
    echo "$cmd" > "$out/train.cmd"
    say "smoke $ARM $(basename "$BASE") L$SEQ: $ROWS rows ($(tail -1 "$out/cmd.err"))"
    CUDA_VISIBLE_DEVICES=$G bash "$out/train.cmd" > "$out/train.log" 2>&1 || rc=$?
    say "smoke $ARM exit $rc; held-out: $(grep -o "'eval_loss': [0-9.]*" "$out/train.log" | awk '{print $2}' | tr '\n' ' ')"
    ;;
  ckpt)
    BASE=$1 READ=$2 NAME=$3
    CUDA_VISIBLE_DEVICES=$G "${PY[@]}" scripts/e43_make_checkpoint.py --base "$BASE" --read "$READ" \
      --out "$E/ckpt/$NAME" > "$E/ckpt/$NAME.log" 2>&1 || rc=$?
    say "ckpt $NAME exit $rc"
    ;;
  spans)
    NAME=$1 MAXD=${2:-0}
    CUDA_VISIBLE_DEVICES=$G "${PY[@]}" evaluation/long_context_compare.py score \
      --spans "$T/Cache/e38_board/longctx/spans_64k.json.gz" --model "$E/ckpt/$NAME" --max_docs "$MAXD" \
      > "$E/evals/spans64k_$NAME.json" 2> "$E/evals/spans64k_$NAME.log" || rc=$?
    say "spans $NAME exit $rc"
    ;;
  far)
    NAME=$1 LENS=$2
    shift 2
    tag="far_${NAME}_L${LENS//,/+}${*:+_$(echo "$*" | tr -c 'a-z0-9' '_')}"
    CUDA_VISIBLE_DEVICES=$G "${PY[@]}" scripts/e43_far_read.py --model "$E/ckpt/$NAME" \
      --smol_tokenizer "$E/m21mix_xl1_natrep/tokenizer" --mix "$T/Cache/e41/far/mix_xl1" --lengths "$LENS" --draws "${DRAWS:-bounded,cut}" \
      --depths 8 "$@" --out "$E/evals/$tag.json" > "$E/evals/$tag.log" 2>&1 || rc=$?
    say "far $tag exit $rc: $(tail -1 "$E/evals/$tag.log" | cut -c1-300)"
    ;;
  *) say "unknown job $JOB"; exit 1 ;;
esac
exit $rc
