#!/usr/bin/env bash
# Queue for analysis/kernel_key_measure.py on a shared home server: runs the given models one after another on ONE
# card, and starts only when a card has had no compute process for IDLE_MIN consecutive minutes, so it never takes
# the gap between two jobs of another session's queue. If the card is taken between two models, it waits again.
# Events with UTC stamps in <out_dir>/events.log; each model writes <out_dir>/<name>.json (+ .log, .out).
#
# Usage, from this checkout (Odra: cards 0,1,2):
#   setsid nohup bash analysis/kernel_key_measure_queue.sh <out_dir> <spans_64k.json.gz> <model> [<model> ...] \
#       > /dev/null 2>&1 < /dev/null &
# A model may carry its own arguments and output name: "<model>::<args>" or "<model>::<args>::<name>", e.g.
#   "Qwen/Qwen3-0.6B-Base::--layers 0,4,8 --starts 2048,32256::qwen3_06b".
# Env: PY (python with torch + transformers; default the main checkout's .venv), GPUS (default 0,1,2), IDLE_MIN
# (default 10), EXTRA (extra arguments for every model, e.g. "--docs_per_source 1").
set -uo pipefail
OUT=$1; SPANS=$2; shift 2
PY=${PY:-/home/ksopyla/dev/MrCogito/.venv/bin/python}
GPUS=${GPUS:-0,1,2}
IDLE_MIN=${IDLE_MIN:-10}
EXTRA=${EXTRA:-}
export HF_HOME=${HF_HOME:-/home/ksopyla/dev/hf_home}
export TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
EV=$OUT/events.log
stamp() { echo "[$(date -u +%FT%TZ)] $*" >> "$EV"; }
idle() { [[ -z $(timeout 20 nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; }
pick_card() {  # prints the first card idle for IDLE_MIN consecutive one-minute checks
  local -A since=()
  local g
  while :; do
    for g in ${GPUS//,/ }; do
      if idle "$g"; then since[$g]=$(( ${since[$g]:-0} + 1 )); else since[$g]=0; fi
      if (( since[$g] >= IDLE_MIN )); then echo "$g"; return; fi
    done
    sleep 60
  done
}
stamp "queued on $(hostname): $*; waiting for a card idle for $IDLE_MIN min (cards $GPUS); pid $$"
G=$(pick_card)
stamp "card $G idle for $IDLE_MIN min: starting"
for SPEC in "$@"; do
  IFS='|' read -r M MARGS tag <<< "${SPEC//::/|}"
  [[ -n $tag ]] || tag=$(basename "$M")
  if ! idle "$G"; then
    stamp "card $G taken meanwhile; waiting again"
    G=$(pick_card)
    stamp "card $G idle for $IDLE_MIN min: resuming"
  fi
  stamp "card $G: $tag start ($M $MARGS)"
  t0=$SECONDS
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$G "$PY" analysis/kernel_key_measure.py --model "$M" --spans "$SPANS" $EXTRA $MARGS \
      --out "$OUT/$tag.json" > "$OUT/$tag.out" 2> "$OUT/$tag.log"
  rc=$?
  if (( rc == 0 )); then stamp "card $G: $tag done in $((SECONDS - t0)) s"
  else stamp "card $G: $tag FAILED (exit $rc) after $((SECONDS - t0)) s"; fi
done
stamp "all done"
