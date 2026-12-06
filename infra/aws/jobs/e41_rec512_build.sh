#!/bin/bash
# mc: no-sync
# E41 longer-rows screen (2026-12-06): recall_512k on a CPU node - planted-fact recall rows of 524,288 tokens over
# several public-domain books joined into one text (scripts/build_reasoning_rows.py --only recall_512k; SmolLM2
# tokenizer, anonymous Hub access), shards and done.json to s3://BUCKET/data/rec512/.
#   bash infra/aws/launch.sh e41-rec512 3 infra/aws/jobs/e41_rec512_build.sh tree-summary c7i.8xlarge
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH"
S3="s3://$MC_BUCKET/data/rec512"
D="$MC_DISK/data/rec512"
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p "$D/_logs"
echo "[rec512] $(now) building recall_512k into $D"
(
  export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
  uv run --no-project --python 3.12 --with "numpy>=2,<3" --with "pyarrow>=18" --with "tokenizers>=0.21,<0.23" \
    --with "huggingface_hub>=0.34,<1" --with "tiktoken==0.12.0" --with "requests>=2.31" \
    python scripts/build_reasoning_rows.py --out "$D" --only recall_512k --val_rows 8 2>&1 | tee -a "$D/_logs/rows.log"
  exit "${PIPESTATUS[0]}"
) || { echo "[rec512] $(now) !! the build failed"; aws s3 cp --only-show-errors "$D/_logs/rows.log" "$S3/_logs/rows.log"; exit 1; }
for f in "$D"/recall_512k_train_*.bin "$D"/recall_512k_val_*.bin; do
  [ -f "$f" ] || continue
  aws s3 cp --only-show-errors "$f" "$S3/$(basename "$f")" || { echo "[rec512] $(now) !! copy of $f failed"; exit 3; }
done
aws s3 cp --only-show-errors "$D/_logs/rows.log" "$S3/_logs/rows.log" || true
aws s3 cp --only-show-errors "$D/recall_512k.done.json" "$S3/recall_512k.done.json" || { echo "[rec512] $(now) !! done.json"; exit 3; }
echo "[rec512] $(now) done: $(ls "$D"/recall_512k_train_*.bin | wc -l) train shard(s) in $S3"
