#!/bin/bash
# mc: no-sync
# E42a (2026-12-25): test-set overlap in every shard m21mix_v7's phase "mid" reads (25 sources, 154B tokens), the
# rows both pilot arms trained on: scripts/check_test_overlap.py looks up every 13-token window among the windows of
# the GSM8K, MATH-500, MATH (full test) and MBPP test questions and solutions. Shards stream through /dev/shm (nothing
# is kept). The report goes next to the E42 runs in S3; the node then powers off. Arguments: the test sets
# (default gsm8k,math500,math_test,mbpp) and the report's tag (default mid: e42a_overlap_mid.json).
#   bash infra/aws/launch.sh e42a-overlap 2 "infra/aws/jobs/e42a_overlap_check.sh gsm8k,math500,mbpp items" \
#     claude/tree-05b-8ec331 c7i.16xlarge
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
RUN="s3://$MC_BUCKET/runs/e42/e33n_m490d_e42_muon0.01-trunk_tok1.5e11_seed42"
TESTS="${1:-gsm8k,math500,math_test,mbpp}"; TAG="${2:-mid}"; OUT="$MC_DISK/e42a_overlap_$TAG.json"; LOG="$MC_DISK/e42a_overlap_$TAG.log"
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
echo "[overlap] $(now) start on $(nproc) cores, $(free -g | awk '/Mem/ {print $2}') GB"
uv run --no-project --python 3.12 --with "numpy>=2,<3" --with "pyarrow>=18" --with "tokenizers>=0.21,<0.23" \
  --with "huggingface_hub>=0.34,<1" python scripts/check_test_overlap.py --recipe data/mix_recipes/m21_mix_v7.json \
  --phase mid --shards "s3://$MC_BUCKET/data/m21mix_v7" --workers "${OVERLAP_WORKERS:-48}" --tests "$TESTS" --out "$OUT" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
echo "[overlap] $(now) exit $rc"
[ -f "$OUT" ] && aws s3 cp --only-show-errors "$OUT" "$RUN/e42a_overlap_$TAG.json"
aws s3 cp --only-show-errors "$LOG" "$RUN/e42a_overlap_$TAG.log"
sudo shutdown -h now
