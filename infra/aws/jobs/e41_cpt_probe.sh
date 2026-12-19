#!/bin/bash
# E41 (2026-12-09): a cool-down probe of the continued pre-training. The run's schedule is warm-up-stable-decay, so a
# kept trunk checkpoint can be decayed early to see where the run would end: the checkpoint (s3://BUCKET/runs/e41/
# cpt_keep/ckpt_<TAG>/, the laptop watcher's copies) goes through a shortened decay (rows of 16,384) and long phase
# (rows of 65,536) of the same mix (m21mix_v5), arm, optimizer, rate and schedule shape as e41_cpt.sh's own, with the
# same code (branch tree-concept, whose nn/ and training/ stay frozen while the run trains). Why: the 30B checkpoint,
# tested at home, beat the published model on the short tasks (7 core tasks 47.86 % against 45.34 %) and lost on the
# long documents at every position (books, arxiv, doab, usgpo, hansard: none of them in the trunk's mix, which is web,
# code and maths) and on RULER 16k (0.198 against 0.443): does a decay on the run's decay mix bring them back?
# No tests on the node: the long phase's final is tested at home with the checkpoint tests (Cache/e41/cpt_eval_one.sh).
# 2026-12-09 12:40 UTC: an optional ARM for the decay and long phases (the trunk checkpoint's weights are the same
# for every arm; the arm only sets how training rows are read). The first probe (arm tree_xl_scan_rr_open, every row
# read normally) left the summaries-only read weaker than the published model's (+0.253 nats over the normal read at
# 64k, against +0.189); tree_xl_scan_rr_testread40 is the published model's summary recipe (two fifths of the rows
# read through the summaries alone, with the release tests' summaries-only read).
# 2026-12-09 13:50 UTC: an optional PATCH (a repo JSON, e.g. infra/aws/jobs/e41_decay_anneal.json) replaces some
# phases' training sources of m21mix_v5 for this probe only: the node syncs m21mix_v5 as usual, then trains on a
# sibling folder m21mix_v5p (links to the same shards, the patched mix.json); the shared S3 mix is never touched. The
# run name gets the patch's name (cptprobe<TAG>-<patch>), so it never resumes another probe's files.
# 2026-12-09 22:00 UTC: the author's interim model is the 50B checkpoint with the full cool-down (3B decay, 0.5B long):
# an optional WORD names the run (default cptprobe; the interim uses cptcool), PATCH "-" means none, and a finished
# run writes cooldown_done.txt to its S3 folder, so a keeper (infra/aws/keep_running.sh) can relaunch an interrupted
# spot node until it is there (the decay and long phases resume from their S3 checkpoints).
# Usage (launch.sh JOB words): infra/aws/jobs/e41_cpt_probe.sh TAG [DECAY_TOKENS] [LONG_TOKENS] [ARM] [PATCH|-] [WORD]
# Results: s3://BUCKET/runs/e41/e33n_m120t_<ARM>_muon0.003-<WORD><TAG>[-<patch>]_tok1.0e11_seed42/
set -uo pipefail
source /etc/mrcogito.env
TAG="${1:?a kept checkpoint tag, e.g. 30B}"; DT="${2:-3.0e8}"; LT="${3:-5.0e7}"; PATCH="${5:-}"; WORD="${6:-cptprobe}"
[ "$PATCH" = "-" ] && PATCH=""
HERE="$(cd "$(dirname "$0")" && pwd)"
MIX=m21mix_v5; SUF=""
if [ -n "$PATCH" ]; then
  [ -f "$PATCH" ] || { echo "[probe] no patch file $PATCH"; exit 3; }
  SUF="-$(basename "$PATCH" .json | sed 's/^e41_decay_//')"
  aws s3 sync --only-show-errors "s3://$MC_BUCKET/data/$MIX/" "$MC_DISK/data/$MIX/"
  mkdir -p "$MC_DISK/data/${MIX}p"
  for f in "$MC_DISK/data/$MIX"/*; do [ "$(basename "$f")" = mix.json ] || ln -sfn "$f" "$MC_DISK/data/${MIX}p/"; done
  uv run python "$HERE/e41_mix_patch.py" "$MC_DISK/data/$MIX/mix.json" "$PATCH" "$MC_DISK/data/${MIX}p/mix.json" \
    || { echo "[probe] patch failed"; exit 3; }
  MIX="${MIX}p"
  echo "[probe] $(date -u +%Y-%m-%dT%H:%M:%SZ) mix patched: $PATCH -> $MC_DISK/data/$MIX"
fi
ARM="${4:-tree_xl_scan_rr_open}"; SIZE=m120t; TT=1.0e11; SEED=42; PTAG="muon0.003-$WORD$TAG$SUF"
RUN="e33n_${SIZE}_${ARM}_${PTAG}_tok${TT}_seed${SEED}"
F="$MC_DISK/runs/$RUN/trunk/cpt_$TAG/final"   # the runner skips a trunk whose final is there and decays from it
mkdir -p "$F"
aws s3 sync --only-show-errors "s3://$MC_BUCKET/runs/e41/cpt_keep/ckpt_$TAG/" "$F/" --exclude "trainer_state.json"
[ -f "$F/model.safetensors" ] && [ -f "$F/config.json" ] || { echo "[probe] no kept checkpoint $TAG"; exit 3; }
echo "[probe] $(date -u +%Y-%m-%dT%H:%M:%SZ) decay $DT and long $LT tokens from the trunk checkpoint $TAG"
G=$(nvidia-smi -L | wc -l)
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "${MEM:-0}" -ge 70000 ]; then MT=8; MD=2; else MT=4; MD=1; fi
# e38_full.sh's settings for this run (e41_cpt.sh -> e38_board.sh -> e38_full.sh), the tests left out
export E33N_EXPERIMENT=E41 E33N_SEED="$SEED" E33N_GPUS="$G" E33N_CKPT_S3=1 E33N_SKIP_EVAL=1 E33N_MIX="$MIX" \
  E33N_LONG=1 E33N_GRAD_CKPT=1 E33N_MICRO_TRUNK="$MT" E33N_MICRO_DECAY="$MD" E33N_MICRO_LONG=1 \
  E33N_CMD_EXTRA="--fast --save_every 954 --optimizer muon --muon_peak 0.003" E33N_TAG="$PTAG" \
  E33N_DECAY_TOKENS="$DT" E33N_LONG_TOKENS="$LT"
unset E33N_FLOW
export E33N_PLAIN="150M tree concept model, continued pre-training, cool-down ($WORD) from $TAG, Muon"
export MC_WANDB_TAGS="E41,$SIZE,$MIX,$ARM,opt-muon:0.003,seed$SEED,cooldown-$WORD"
export MC_WANDB_NOTES="Cool-down ($WORD) of the continued pre-training from its $TAG trunk checkpoint: decay $DT, long $LT tokens. Run $RUN."
bash "$HERE/e33n_run.sh" "$ARM" "$SIZE" "" "$TT"; RC=$?
echo "[probe] $(date -u +%Y-%m-%dT%H:%M:%SZ) done, exit $RC"
# the keeper's done-marker: only when the long phase's final is there (an interrupted node leaves none)
if [ "$RC" = 0 ] && ls "$MC_DISK/runs/$RUN"/long/*/final/model.safetensors > /dev/null 2>&1; then
  date -u +%Y-%m-%dT%H:%M:%SZ | aws s3 cp - "s3://$MC_BUCKET/runs/e41/$RUN/cooldown_done.txt" \
    && echo "[probe] done-marker written"
fi
