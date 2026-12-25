#!/bin/bash
# E42a pilot (docs/experiments_specs/ahead/E42a_looped_teacher_reasoning_midtraining.md; author 2026-12-24: "Commit and
# run two arm test"): two short cool-downs from E42's 80B trunk weights on m21mix_v7's reasoning-dense phase `mid`, one
# arm per node, launched at the same time:
#   data — the new data alone, 3.4B tokens (2026-12-25 00:23 UTC: 2.4B as first launched; the first steps measured
#          277k tokens/s here against 123k for the teacher arm, so 3.4B costs what the teacher arm's 1.5B costs);
#   kd   — the new data + a loop-matched teacher (ByteDance/Ouro-1.4B, pinned, loaded from a clean folder by
#          nn/kd_teacher.py): KL(teacher || student) at 1,024 positions a row, weight 1.0; the student's T passes pulled
#          toward the teacher's exit after T + 1 passes; 1.5B tokens (E42A_KD_TOKENS); the teacher (on average 3
#          of its 4 passes over 16 rows of 4,096) makes a step 2.25x as long, so both arms cost about $88.
# Both: 256 rows of 4,096 a step (one node, two passes a step), the second cool-down's schedule (3 % warm-up to the
# trunk's peak 0.01, 1-sqrt to a hundredth), T from {1, 2, 3}; folders pilot_data/ and pilot_kd/ in the trunk's run
# folder, markers pilot_data_done.json / pilot_kd_done.json. The teacher arm keeps more layers recomputed (kept-layer
# peak at most 56 GB of 80, against 64) to leave room for the teacher.
# Usage (launch.sh JOB words): infra/aws/jobs/e42a_pilot.sh ARM SIZE E42ARM MUON_PEAK  (ARM: data or kd)
#   MC_SPOT=1 MC_BUDGET_USD=6000 MC_SPEND_NAME_PREFIX=e42 bash infra/aws/keep_running.sh e42a-data 4 \
#     "infra/aws/jobs/e42a_pilot.sh data m490d e42 0.01" claude/tree-05b-8ec331 p5.48xlarge \
#     runs/e42/e33n_m490d_e42_muon0.01-trunk_tok1.5e11_seed42/pilot_data_done.json
#   (the same with kd / e42a-kd / pilot_kd_done.json)
# Results: s3://BUCKET/runs/e42/e33n_m490d_e42_muon0.01-trunk_tok1.5e11_seed42/pilot_{data,kd}/
set -uo pipefail
PILOT="${1:?arm: data or kd}"; shift
export E42_STAGE=cool E42_MIX=m21mix_v7 E42_ROWS=256 E33N_COOL_ROWS_PHASE=mid E33N_COOL_FLOOR=0.01
export E33N_COOL_NAME="pilot_$PILOT"
case "$PILOT" in
  data)
    export E42_COOL_TOKENS="${E42A_DATA_TOKENS:-3.4e9}" E33N_COOL_NOTE="E42a pilot, new data only" ;;
  kd)
    export E42_COOL_TOKENS="${E42A_KD_TOKENS:-1.5e9}" E33N_COOL_NOTE="E42a pilot, new data + looped teacher"
    export E42_CKSKIP_MAX_GB="${E42_CKSKIP_MAX_GB:-56}"
    export E42_EXTRA_SET="--set kd_teacher=ByteDance/Ouro-1.4B --set kd_weight=1.0 --set kd_positions=1024 --set kd_loop_matched=true --set kd_loop_offset=1" ;;
  *) echo "[e42a_pilot] unknown arm $PILOT (data or kd)"; exit 2 ;;
esac
exec bash "$(cd "$(dirname "$0")" && pwd)/e42_trunk.sh" "$@"
