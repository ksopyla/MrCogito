#!/bin/bash
# mc: no-sync
# Document-QA rows (GPU node, one L40S 48 GB): questions about a long document's own content asked after it, plus
# section summaries (scripts/build_docqa_rows.py; Gutenberg books, SmolLM2 tokenizer, Qwen/Qwen3-8B in non-thinking
# mode through vLLM). Sets docqa_64k and docqa_256k land in s3://$MC_BUCKET/data/docqa_v1/ as each one completes
# (shards first, then rows.jsonl and the LLM cache, done.json last); a set whose done.json is already in S3 is
# skipped. The LLM cache (_cache/<set>.jsonl) is copied to S3 every 5 minutes while a set builds and pulled back
# before it starts, so after a spot interruption the same launch command regenerates at most ~5 minutes of replies.
# scripts/build_m21_mix.py lists the sets as "external" sources once their done.json is in the mix folder.
#
#   AWS node:     MC_SPOT=1 bash infra/aws/launch.sh docqa 10 infra/aws/jobs/docqa_build.sh BRANCH g6e.xlarge
#   home server:  DOCQA_DATA=/data/docqa_v1 bash infra/aws/jobs/docqa_build.sh            (a folder, no S3)
#   smaller:      bash infra/aws/jobs/docqa_build.sh 0.1        (every token target x 0.1, its own folder)
#
# Arguments: [SCALE] [SETS]   SCALE multiplies the token targets (default 1); SETS comma-separated (both by default).
# Environment (all optional): DOCQA_DATA (folder; no S3 unless DOCQA_S3 names one), DOCQA_S3, DOCQA_MODEL
#   (default Qwen/Qwen3-8B; Qwen/Qwen3-8B-FP8 roughly halves the prompt time on an L40S), DOCQA_VLLM (vllm version,
#   default 0.11.0), DOCQA_SOURCES (default gutenberg; also usgpo, doab), DOCQA_ARGS (more builder flags).
#
# Size and cost (default targets, `build_docqa_rows.py --out X --estimate`; before any reply is dropped):
#   docqa_64k    779 rows (763 train + 16 val): 8 summaries + 6 questions per row -> 6,232 summary + 4,207 question
#                requests, 56.9M prompt tokens, 0.75M reply tokens
#   docqa_256k   199 rows (191 + 8): 31 summaries + 25 questions per row -> 6,169 summary + 4,478 question requests,
#                58.3M prompt tokens, 0.76M reply tokens
#   together     21.1k requests; 115M prompt tokens (90 % of them the 8,192-token sections the summaries read);
#                1.5M reply tokens at ~60 per question and ~80 per summary (the smoke test's Qwen3-0.6B wrote ~29 and
#                ~60-70: the reply side is a ceiling). Qwen3 tokens ~= SmolLM2 tokens on this text (smoke: 0.95-1.0).
#   assumed      vLLM, Qwen3-8B bf16 on one L40S (362 dense bf16 TFLOPS, ~18 GFLOP per prompt token): 7-10k prompt
#                tokens/s at 35-50 % use -> 3.2-4.6 h; replies at 1.5-3k tokens/s -> at most 0.3 h more (vLLM mixes
#                them into the prompt batches); model download/load, book reading and tokenizing ~0.3 h.
#   estimate     ~3.5-5 GPU-hours. g6e.xlarge (1 x L40S, 4 vCPU, 32 GB) $1.861/h on demand -> ~$7-10; spot about
#                half. If the first `[llm] ... prompt tokens/s` lines show under 5k/s it is ~7 h: MAX_HOURS 10 caps
#                the node at ~$19.
# Exit code: 0 when every set is built (or already in S3); non-zero otherwise.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
SCALE="${1:-1}"
SETS="${2:-docqa_64k,docqa_256k}"
[ -f /etc/mrcogito.env ] && source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN   # public data and an ungated model: no token is sent
SUFFIX=""; [ "$SCALE" != 1 ] && SUFFIX="_scale$SCALE"
if [ -n "${DOCQA_DATA:-}" ]; then
  D="$DOCQA_DATA"; S3="${DOCQA_S3:-}"; DISK="${MC_DISK:-$D}"
elif [ -n "${MC_DISK:-}" ] && [ -n "${MC_BUCKET:-}" ]; then
  D="$MC_DISK/data/docqa_v1$SUFFIX"; S3="${DOCQA_S3:-s3://$MC_BUCKET/data/docqa_v1$SUFFIX}"; DISK="$MC_DISK"
else
  echo "[docqa] set DOCQA_DATA=DIR, or run on a node that has /etc/mrcogito.env"; exit 2
fi
MODEL="${DOCQA_MODEL:-Qwen/Qwen3-8B}"
VLLM_VERSION="${DOCQA_VLLM:-0.11.0}"
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p "$D/_logs" "$D/_docqa_cache"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "[docqa] no GPU"; exit 2; }

# vLLM in an environment of its own (the project's environment pins another torch)
VENV="$DISK/vllm-env"
if [ ! -x "$VENV/bin/python" ] || ! "$VENV/bin/python" -c "import vllm" 2>/dev/null; then
  echo "[docqa] $(now) installing vllm==$VLLM_VERSION into $VENV"
  uv venv --python 3.12 "$VENV" || exit 2
  # transformers below 5: vllm 0.11's tokenizer cache reads `all_special_tokens_extended`, which 5.x removed
  # (2026-11-29 10:30 UTC, the first launch: AttributeError on Qwen2Tokenizer)
  uv pip install --python "$VENV/bin/python" --torch-backend=auto "vllm==$VLLM_VERSION" "transformers>=4.56,<5" \
    "tiktoken>=0.7" "requests>=2.31" || { echo "[docqa] !! vllm install FAILED"; exit 2; }
fi
"$VENV/bin/python" -c "import transformers, sys; sys.exit(0 if int(transformers.__version__.split('.')[0]) < 5 else 1)" \
  || { echo "[docqa] !! transformers >= 5 in $VENV (vllm 0.11 needs < 5)"; exit 2; }
PY="$VENV/bin/python"
"$PY" -c "import vllm, torch; print('[docqa] vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
BUILD=("$PY" scripts/build_docqa_rows.py --out "$D" --backend vllm --model "$MODEL"
       --sources "${DOCQA_SOURCES:-gutenberg}")
# shellcheck disable=SC2206
[ -n "${DOCQA_ARGS:-}" ] && BUILD+=($DOCQA_ARGS)
echo "[docqa] $(now) sets $SETS at scale $SCALE into $D (S3 ${S3:-none}), model $MODEL"
"${BUILD[@]}" --only "$SETS" --estimate | tee -a "$D/_logs/estimate.log"   # (the full targets, whatever SCALE)

rc=0
for n in ${SETS//,/ }; do
  if [ -n "$S3" ] && [ ! -f "$D/$n.done.json" ] \
     && aws s3 cp --only-show-errors "$S3/$n.done.json" "$D/$n.done.json" 2>/dev/null; then
    echo "[docqa] $(now) $n: complete in $S3 - skipped"; continue
  fi
  [ -f "$D/$n.done.json" ] && { echo "[docqa] $(now) $n: done.json here - skipped"; continue; }
  CACHE="$D/_docqa_cache/$n.jsonl"
  SYNC=""
  if [ -n "$S3" ]; then
    aws s3 cp --only-show-errors "$S3/_cache/$n.jsonl" "$CACHE" 2>/dev/null \
      && echo "[docqa] $(now) $n: LLM cache pulled ($(wc -l < "$CACHE") replies)"
    ( while sleep 300; do [ -f "$CACHE" ] && aws s3 cp --only-show-errors "$CACHE" "$S3/_cache/$n.jsonl"; done ) &
    SYNC=$!
  fi
  EXTRA=()
  if [ "$SCALE" != 1 ]; then   # a scaled build: each set's own target times SCALE
    T=$("$PY" -c "import sys; sys.path.insert(0, 'scripts'); import build_docqa_rows as d; print(d.SETS['$n']['tokens'] * $SCALE)")
    EXTRA=(--tokens "$T")
  fi
  echo "[docqa] $(now) $n: building"
  "${BUILD[@]}" --only "$n" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee -a "$D/_logs/$n.log"
  brc=${PIPESTATUS[0]}
  [ -n "$SYNC" ] && kill "$SYNC" 2>/dev/null
  if [ -n "$S3" ] && [ -f "$CACHE" ]; then
    aws s3 cp --only-show-errors "$CACHE" "$S3/_cache/$n.jsonl" || true
  fi
  if [ "$brc" != 0 ]; then
    echo "[docqa] $(now) $n: !! FAILED (exit $brc), log $D/_logs/$n.log"; rc=1; continue
  fi
  if [ -n "$S3" ]; then
    ok=1   # file by file (no folder walk, see m21_data_build.sh); done.json last
    for f in "$D/${n}"_train_*.bin "$D/${n}"_val_*.bin "$D/$n.rows.jsonl"; do
      [ -f "$f" ] || continue
      aws s3 cp --only-show-errors "$f" "$S3/$(basename "$f")" || ok=0
    done
    if [ "$ok" = 1 ] && aws s3 cp --only-show-errors "$D/$n.done.json" "$S3/$n.done.json"; then
      echo "[docqa] $(now) $n: copied to $S3"
    else
      echo "[docqa] $(now) $n: !! built, but the copy to $S3 FAILED"; rc=3
    fi
    aws s3 cp --only-show-errors "$D/_logs/$n.log" "$S3/_logs/$n.log" || true
  fi
done
du -sh "$D" | sed "s/^/[docqa] folder size: /"
[ "$rc" = 0 ] && echo "[docqa] $(now) docqa rows done" || echo "[docqa] $(now) !! NOT COMPLETE (exit $rc); the same command continues"
exit "$rc"
