#!/usr/bin/env bash
# Run ONE GPU job under a card's lock file, on a server whose cards are shared by several sessions.
#
#   scripts/card_job.sh <lock file> <gpu index> <log file> <command ...>
#   scripts/card_job.sh <lock A>,<lock B> <gpu A>,<gpu B> <log file> <command ...>   # whichever card is free first
#
# - The lock is an flock on <lock file>, the file every session that uses this card locks. It is taken before
#   anything touches the GPU and held until the command ends, so jobs on a card run one after another. The job
#   waits for the lock as long as it takes.
# - A hot card is not used: once the lock is held, the card must read under MAX_TEMP °C (default 80); it is checked
#   once a minute for COOL_WAIT_MIN minutes (default 20), then the job gives up (exit 75) and frees the lock.
# - MAX_MIN=<minutes> (default 0 = no limit) stops a command that runs longer (TERM, then KILL after 30 s): a guard
#   for the other sessions, not a way to plan: size each job to its slot.
# - The command runs with CUDA_VISIBLE_DEVICES=<gpu index>, WAIT_GPU=0 (scripts/release_evals.sh then does not wait
#   for an idle card: this job owns it), HF_HUB_DISABLE_IMPLICIT_TOKEN=1 (anonymous Hub access; export it as 0 to
#   send the machine's token) and TOKENIZERS_PARALLELISM=false.
# - <log file> gets one UTC-stamped line per event (waiting, lock taken, start, done in N s / FAILED exit N); the
#   command's own output goes to <log file>.out.
#
# Start it detached and wait on the log line, never on the process list:
#   setsid nohup bash scripts/card_job.sh LOCK 0 Cache/logs/smoke.log scripts/compare_tier.sh smollm2-135m --limit 20 \
#       > /dev/null 2>&1 < /dev/null &
set -uo pipefail
[[ $# -ge 4 ]] || { sed -n '2,23p' "$0"; exit 2; }
LOCK=$1; GPU=$2; LOG=$3; shift 3
mkdir -p "$(dirname "$LOG")"
stamp() { echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_IMPLICIT_TOKEN=${HF_HUB_DISABLE_IMPLICIT_TOKEN:-1}

command -v flock > /dev/null || { stamp "no flock on this machine: not started"; exit 76; }
if [[ $LOCK == *,* ]]; then      # several cards: the first whose lock is free, asked every 20 s
  IFS=, read -r -a LOCKS <<< "$LOCK"; IFS=, read -r -a GPUS <<< "$GPU"
  (( ${#LOCKS[@]} == ${#GPUS[@]} )) || { stamp "as many lock files as GPUs, please: not started"; exit 76; }
  stamp "pid $$: waiting for the lock of GPU ${GPU//,/ or }: $*"
  GPU=
  while [[ -z $GPU ]]; do
    for i in "${!LOCKS[@]}"; do
      exec 9> "${LOCKS[$i]}" || { stamp "cannot open ${LOCKS[$i]}: not started"; exit 76; }
      if flock -n 9; then GPU=${GPUS[$i]}; break; fi
      exec 9>&-
    done
    [[ -z $GPU ]] && sleep 20
  done
else
  stamp "pid $$: waiting for the lock of GPU $GPU: $*"
  exec 9> "$LOCK" || { stamp "cannot open $LOCK: not started"; exit 76; }
  flock 9 || { stamp "cannot lock $LOCK: not started"; exit 76; }
fi
stamp "lock taken (GPU $GPU)"

temp() { nvidia-smi -i "$GPU" --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' '; }
waited=0
while t=$(temp); [[ -n $t && $t -ge ${MAX_TEMP:-80} ]]; do
  if (( waited >= ${COOL_WAIT_MIN:-20} )); then
    stamp "GPU $GPU at $t °C after $waited min: not started (exit 75)"
    exit 75
  fi
  (( waited == 0 )) && stamp "GPU $GPU at $t °C: waiting for it to cool below ${MAX_TEMP:-80}"
  sleep 60
  waited=$((waited + 1))
done

export CUDA_VISIBLE_DEVICES=$GPU WAIT_GPU=0
stamp "start (GPU $GPU at ${t:-?} °C)"
t0=$SECONDS
if (( ${MAX_MIN:-0} > 0 )); then
  timeout --kill-after=30 "$((MAX_MIN * 60))" "$@" >> "$LOG.out" 2>&1
else
  "$@" >> "$LOG.out" 2>&1
fi
rc=$?
if (( rc == 0 )); then stamp "done in $((SECONDS - t0)) s (GPU $GPU at $(temp) °C)"
elif (( rc == 124 || rc == 137 )); then stamp "STOPPED after ${MAX_MIN} min (exit $rc)"
else stamp "FAILED (exit $rc) after $((SECONDS - t0)) s"; fi
exit $rc
