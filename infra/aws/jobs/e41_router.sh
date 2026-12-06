#!/bin/bash
# E41 (2026-12-06, branch tree-summary): train the scan's routing keys of the frozen published model, then read the
# planted-number battery with them. At 1M the scan's estimate of a concept's attention mass (its mean key) ranks
# the concept holding a missed digit in the thousands while the digit's own token ranks near the top of the row;
# deeper re-ranks and finer groups do not reach it. nn/concept_router.py gives each concept a learned routing key
# and bias from its member keys (RecSA's pooler, zero at start), fitted by scripts/e41_train_router.py to the model's
# own exact member mass on training rows (every model weight frozen). Then the home battery's texts with the router:
# 512k + 1M window by window (as the far-read job reads them, re-rank 512; without it: the rest of the number 6 and 2
# of 8, later digits 52 and 44 of 56), and 64k-256k in one forward, 32 depths (without: the rest 31 / 25 / 24 of 32).
#   launch.sh JOB words: infra/aws/jobs/e41_router.sh TAG STEPS LENGTHS   (LENGTHS joined by '+')
#   MC_SPOT=0 bash infra/aws/launch.sh e41-router 7 "infra/aws/jobs/e41_router.sh r1 600 65536+131072+262144" \
#     tree-summary g6e.2xlarge
# Inputs: the far-read job's model and mix (s3://BUCKET/evals/e41_far_read/), the long mix's books and arxiv train
# shard 0 (s3://BUCKET/data/m21mix_xl1/). Results: results/router_<TAG>.pt/.log and the battery's json/log.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
[ -f scripts/e41_train_router.py ] || { echo "[router] not at the repo root: $PWD"; exit 1; }
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S3="s3://$MC_BUCKET/evals/e41_far_read"
W="$MC_DISK/far"
mkdir -p "$W/mix" "$W/out" "$W/data"
aws s3 cp --only-show-errors "$S3/model.tar" "$W/model.tar" && tar -C "$W" -xf "$W/model.tar"
aws s3 sync --only-show-errors "$S3/mix/" "$W/mix/"
for s in books arxiv; do
  aws s3 cp --only-show-errors "s3://$MC_BUCKET/data/m21mix_xl1/${s}_train_000000.bin" "$W/data/"
done
CK="$W/soup_mixdocs40_3000x2_10"
[ -f "$CK/config.json" ] || { echo "[router] no model at $CK"; exit 1; }
TAG="${1:-r1}"; STEPS="${2:-600}"; LENS="${3:-65536+131072+262144}"
R="$W/out/router_$TAG.pt"
up() { for f in "$@"; do aws s3 cp --only-show-errors "$W/out/$f" "$S3/results/$f" || true; done; }

echo "[router] $(date -u +%Y-%m-%dT%H:%M:%SZ) train $TAG: $STEPS steps on ${LENS//+/,}"
uv run python scripts/e41_train_router.py --checkpoint "$CK" --data "$W/data" --sources books,arxiv \
  --lengths "${LENS//+/,}" --steps "$STEPS" --queries 64 --planted 0.5 --lr 2e-3 --out "$R" \
  > "$W/out/router_$TAG.log" 2>&1
echo "[router] $(date -u +%Y-%m-%dT%H:%M:%SZ) train exit $?"
up "router_$TAG.pt" "router_$TAG.log"
[ -f "$R" ] || { echo "[router] no router written"; exit 1; }

tag="L524288+1048576_d8_rr512_router_$TAG"
echo "[router] $(date -u +%Y-%m-%dT%H:%M:%SZ) $tag"
uv run python scripts/e41_long_needle.py --checkpoint "$CK" --mix "$W/mix" --lengths 524288,1048576 --depths 8 \
  --modes on --top_down --stream_from 524288 --rerank 512 --router "$R" --out "$W/out/$tag.json" \
  > "$W/out/$tag.log" 2>&1
echo "[router] $(date -u +%Y-%m-%dT%H:%M:%SZ) $tag exit $?"
up "$tag.json" "$tag.log"

tag="L65536+131072+262144_d32_router_$TAG"
echo "[router] $(date -u +%Y-%m-%dT%H:%M:%SZ) $tag"
uv run python scripts/e41_long_needle.py --checkpoint "$CK" --mix "$W/mix" --lengths 65536,131072,262144 \
  --depths 32 --modes on --top_down --router "$R" --out "$W/out/$tag.json" > "$W/out/$tag.log" 2>&1
echo "[router] $(date -u +%Y-%m-%dT%H:%M:%SZ) $tag exit $?"
up "$tag.json" "$tag.log"
echo "[router] $(date -u +%Y-%m-%dT%H:%M:%SZ) done"
