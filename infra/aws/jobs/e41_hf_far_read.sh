#!/bin/bash
# E41 (2026-12-06): the Qwen references on the repeat-free far texts. The tree model's 512k / 1M / 2M planted numbers
# were re-read on filler with no repeats (the val shards of data/m21mix_xl1, 13.4M distinct tokens); the Qwen models'
# past-their-window figures on its card are from the earlier filler (about 430k distinct tokens, repeated). This job
# rebuilds exactly the tree model's rows (same mix, sources, seed and length list, so the same filler and needles) and
# gives each model its last window before the answer (scripts/e41_long_needle_hf.py). No training.
#   launch.sh JOB words: infra/aws/jobs/e41_hf_far_read.sh ITEM...
#   ITEM = MODEL_ID:WINDOW, e.g. Qwen/Qwen3.5-0.8B-Base:262144 Qwen/Qwen3-0.6B-Base:32768 (run in turn on GPU 0)
# Inputs: s3://BUCKET/evals/e41_far_read/model.tar (only its SmolLM2 tokenizer files are used: the rows' tokens),
# data/m21mix_xl1/<source>_val_000000.bin. Results: s3://BUCKET/evals/e41_far_read/results/hf_<model>_xl1.json.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
[ -f scripts/e41_long_needle_hf.py ] || { echo "[hf-far] not at the repo root: $PWD"; exit 1; }
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S3="s3://$MC_BUCKET/evals/e41_far_read"
W="$MC_DISK/hffar"
mkdir -p "$W/mix_xl1" "$W/out"
aws s3 cp --only-show-errors "$S3/model.tar" "$W/model.tar" && tar -C "$W" -xf "$W/model.tar"
for s in books arxiv doab usgpo hansard; do
  aws s3 cp --only-show-errors "s3://$MC_BUCKET/data/m21mix_xl1/${s}_val_000000.bin" "$W/mix_xl1/"
done
TOKDIR="$W/soup_mixdocs40_3000x2_10"
[ -f "$TOKDIR/tokenizer.json" ] || { echo "[hf-far] no SmolLM2 tokenizer at $TOKDIR"; exit 1; }
for it in "$@"; do
  model=${it%:*} win=${it##*:}
  tag="hf_$(echo "${model#*/}" | tr 'A-Z.' 'a-z_')_L524288+1048576+2097152_d8_xl1"
  echo "[hf-far] $(date -u +%Y-%m-%dT%H:%M:%SZ) $model window $win: $tag"
  # Qwen3.5 (model type qwen3_5) needs transformers 5 and the Gated DeltaNet kernels; the project pins transformers 4,
  # so layer them over the project environment for that model only (2026-12-07: the first run failed to load it).
  WITH=()
  # Its 262k window read 32k at a time asks for a 16 GB mask (32k x 262k) on top of 31 GB (out of memory on a 44 GB
  # card, 2026-12-07); 8k at a time makes it 4 GB.
  EXTRA=()
  case "$model" in *Qwen3.5*) WITH=(--with "transformers==5.24.1" --with "flash-linear-attention==0.6.0")
                              EXTRA=(--chunk 8192) ;; esac
  CUDA_VISIBLE_DEVICES=0 uv run "${WITH[@]}" python scripts/e41_long_needle_hf.py "${EXTRA[@]}" --model "$model" --window "$win" \
    --smol_tokenizer "$TOKDIR" --mix "$W/mix_xl1" --lengths 524288,1048576,2097152 --depths 8 \
    --out "$W/out/$tag.json" > "$W/out/$tag.log" 2>&1
  echo "[hf-far] $(date -u +%Y-%m-%dT%H:%M:%SZ) $tag exit $?"
  aws s3 cp --only-show-errors "$W/out/$tag.json" "$S3/results/$tag.json" || true
  aws s3 cp --only-show-errors "$W/out/$tag.log" "$S3/results/$tag.log" || true
done
echo "[hf-far] $(date -u +%Y-%m-%dT%H:%M:%SZ) done"
