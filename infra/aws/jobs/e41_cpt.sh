#!/bin/bash
# E41 continued pre-training of the tree concept model (docs/1_Strategy_and_Plans/training_protocol.md, stage C; author
# 2026-12-05: "I'm accepting the 3000$ costs", evaluate a checkpoint after each 10B tokens from 30B). The summary-
# trained tree model (weights uploaded beforehand to s3://BUCKET/runs/e41/cpt_init/<INIT>/) continues on m21mix_v5:
# a trunk of 100B new tokens in rows of 4,096 (Muon peak 0.003, a third of the from-scratch rate, held after a 1 %
# warm-up), then m21mix_v4's decay (3B in rows of 16,384, 1-sqrt decay) and long phase (0.5B in rows of 65,536, a
# tenth of the rate). Trunk rows read as normal; decay and long rows a bounded read (run 8's arm). The summary stage (stage S) follows at home.
# Checkpoints every 954 steps (524,288 tokens a step, so each 10B tokens lands on a multiple of 19,080 steps); the
# runner keeps the newest two, Cache/keepers/e41-cpt-evals.sh copies the 10B ones aside and tests them at home.
# Usage (launch.sh JOB words): infra/aws/jobs/e41_cpt.sh [INIT] [TOKENS] [smoke]
#   INIT   folder name under runs/e41/cpt_init/ (default soup_mixdocs40_3000x2_85)
#   TOKENS trunk tokens (default 1.0e11)
#   smoke  a pipeline check on m21mix_v4: tiny trunk, decay and long phases, its own run folder
# Results: s3://BUCKET/runs/e41/e33n_m120t_tree_xl_scan_rr_open_muon0.003-cpt[smoke]_tok<TOKENS>_seed42/
set -uo pipefail
source /etc/mrcogito.env
INIT="${1:-soup_mixdocs40_3000x2_85}"; TOK="${2:-1.0e11}"; MODE="${3:-}"
SRC="s3://$MC_BUCKET/runs/e41/cpt_init/$INIT"
LOCAL="$MC_DISK/cpt_init/$INIT"
mkdir -p "$LOCAL"
aws s3 sync --only-show-errors "$SRC/" "$LOCAL/" || true
[ -f "$LOCAL/model.safetensors" ] && [ -f "$LOCAL/config.json" ] || { echo "[e41_cpt] no weights in $SRC"; exit 3; }
echo "[e41_cpt] $(date -u +%Y-%m-%dT%H:%M:%SZ) the trunk starts from $SRC"
export E33N_TRUNK_INIT="$LOCAL" E38_EXPERIMENT=E41 E38_TRUNK_TOKENS="$TOK" E38_SAVE_EVERY=954
# the end-of-run tests as e41_long.sh runs them: without the old decoding loop's 4k check (hours for a top-down model;
# the node check reached its cap inside the tests), and with the release tests' 64k documents read summaries-only
export E37_EVAL_NO_OLDLOOP=1 E37_EVAL_REALDOCS=1
# the trunk's rows of 4,096 read as normal (every node followed, no top-down path): the bounded top-down read ran the
# trunk at 31k tokens/s on four L40S (2026-12-05 15:03-16:10 UTC) against 100-120k for the base model's own read; on
# Odra with the soup's weights, two 4k rows: bounded 3.6k tokens/s, as normal 6.8k, the tree switched off 7.1k, the
# same loss to 0.0006 (Cache/ops/speed_reads.py). The base model was trained this way at 4k; the decay and long
# phases keep the arm's bounded top-down read (the release tests' read), and the checkpoint tests set that read.
export E33N_TRUNK_SET="--set tree_row_mix=1.0,0.0,0.0 --set tree_sparse=false --set tree_scan=false --set tree_rerank=0"
if [ "$MODE" = smoke ]; then
  export E38_MIX=m21mix_v4 E38_TAG=cptsmoke E38_PLAIN_NOTE="continued pre-training, pipeline check" \
    E33N_DECAY_TOKENS=2.0e7 E33N_LONG_TOKENS=1.0e7 E38_SAVE_EVERY=20
else
  export E38_MIX=m21mix_v5 E38_TAG=cpt E38_PLAIN_NOTE="continued pre-training on 100B new tokens"
fi
# A pause step (2026-12-11; author: up-train and evaluate the 50B and 75B checkpoints before training further, while
# the laptop's AWS login may lapse): if s3://BUCKET/runs/e41/<RUN>/pause_at_step.txt holds a step N, the node waits
# until the runner has uploaded checkpoint-N (weights and trainer state; the same file count on two listings 5 min
# apart), writes trunk_paused.txt there (the keeper's done-marker while paused) and powers off (= terminate). The run
# resumes from checkpoint-N once the file is removed and the keeper restarted with the run's own done-marker. Uses the
# node's own role, so it needs no login on the laptop.
DST="s3://$MC_BUCKET/runs/e41/e33n_m120t_tree_xl_scan_rr_open_muon0.003-${E38_TAG}_tok${TOK}_seed42"
pause_loop() {
  local n l c prev=""
  while :; do
    n=$(aws s3 cp --only-show-errors "$DST/pause_at_step.txt" - 2>/dev/null | tr -dc '0-9')
    if [ -n "$n" ]; then
      l=$(aws s3 ls "$DST/trunk/" --recursive 2>/dev/null | grep "/checkpoint-$n/")
      if echo "$l" | grep -q "/checkpoint-$n/model.safetensors$" && echo "$l" | grep -q "/checkpoint-$n/trainer_state.json$"; then
        c=$(echo "$l" | wc -l | tr -d ' ')
        if [ "$c" = "$prev" ]; then
          echo "trunk paused at checkpoint-$n $(date -u +%Y-%m-%dT%H:%M:%SZ)" | aws s3 cp --only-show-errors - "$DST/trunk_paused.txt"
          echo "[e41_cpt] $(date -u +%Y-%m-%dT%H:%M:%SZ) paused at checkpoint-$n ($c files in S3); powering off"
          sudo shutdown -h now
          return
        fi
        prev=$c
      fi
    fi
    sleep 300
  done
}
[ "$MODE" = smoke ] || pause_loop &
exec bash "$(cd "$(dirname "$0")" && pwd)/e38_board.sh" 42 muon:0.003 tree_xl_scan_rr_open
