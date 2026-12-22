#!/usr/bin/env bash
# The model-release evaluation protocol (.cursor/skills/model-release, 2026-11-18) for ONE perceiver_ar checkpoint,
# on three GPUs: the Tiny-ML board tier (BLiMP 67 sets, ARC-Easy, WikiText-2), the 7 core lm-eval tasks, sampled
# text, the cross-model long-document test (our row), our own long-context tests at 16k / 64k / 128k, and RULER
# 4k–32k with each task's own answer length and every reply saved. Same settings as the 150M concept-memory card
# (docs/release/hf_card_concept_memory_150m); reference models are scored separately (they need no rerun).
#
# Usage, from a MrCogito checkout with a synced .venv (uv sync --frozen):
#   setsid nohup bash scripts/release_evals.sh <checkpoint> <out_dir> <longdocs_lite_dir> [gpus=0,1,2] \
#       [memory_modes=off] [tag=model] > /dev/null 2>&1 < /dev/null &
# memory_modes: what long_context_use.py switches off on the full span: "off,nosum" for the concept read,
# "off" for the LSA read (it has no summaries). Progress: <out_dir>/logs/events.log (UTC stamps).
# Every job waits until its GPU runs no compute process (other sessions' jobs included), checking once a minute.
# LONGCTX=<dir> reuses an existing retokenised-document cache + spans (default Cache/e38_board/longctx).
# HF_EXPORT=<dir> (a scripts/export_hub_model.py folder) adds the board tier through lm-eval's stock `hf` model on the
# from_pretrained export: the same tests the way a reader (and every reference model) runs them.
#
# Long-context additions (2026-12-22), not in the default queue because they cost hours of one card:
#   EXTENDED=1 adds RULER at 64k (5 jobs) and LongBench v2 for texts under 128k tokens (2 jobs) to the queue;
#   ONLY="ruler_128k_niah_single_1 ..." runs RULER at 128k (one job per task) and ONLY="longbench2_128k_512k ..."
#   the longer LongBench v2 buckets (512k_1m, 1m_2m, over_2m). RULER 64k / 128k use the same script and settings as
#   4k–32k, one text at a time: about 15 min per task at 64k and 30 min at 128k for a 150M model on one RTX 3090
#   (13 tasks: ≈3.3 h and ≈6.5 h). LongBench v2 (evaluation/run_longbench2.py) reads the whole text, stops starting
#   work after LB_BUDGET_MIN minutes (default 45) and continues where it stopped when the job is run again; MODEL_KEY
#   names the row (default: the tag).
# WAIT_GPU=0: do not wait for an idle card (the caller already holds the card, e.g. under a lock file).
set -euo pipefail
CK=$1; OUT=$2; DATA=$3; GPUS=${4:-}; MODES=${5:-off}; TAG=${6:-model}
# no GPU list given: all three cards, or, when the caller holds one card (WAIT_GPU=0), that card only
if [[ -z $GPUS ]]; then
  if [[ ${WAIT_GPU:-1} == 0 && -n ${CUDA_VISIBLE_DEVICES:-} ]]; then GPUS=$CUDA_VISIBLE_DEVICES; else GPUS=0,1,2; fi
fi
IFS=, read -r G0 G1 G2 <<< "$GPUS"
export PATH="$HOME/.local/bin:$PATH"
PY=(.venv/bin/python)
RULER=(uv run --no-sync --with wonderwords python evaluation/run_lsa_suite.py --checkpoint "$CK" --tokenizer "$CK"
       --suite ruler)
LONGCTX=${LONGCTX:-Cache/e38_board/longctx}  # retokenised documents + the 55 spans (document text: never published)
SPANS=$LONGCTX/spans_64k.json.gz
SOURCES=gutenberg,arxiv,doab,usgpo,hansard
mkdir -p "$OUT"/{eval_results,long_context,ruler,samples,logs,longbench2} "$LONGCTX"
EV="$OUT/logs/events.log"

stamp() { echo "[$(date -u +%FT%TZ)] $*" >> "$EV"; }
wait_gpu() {  # until GPU $1 runs no compute process
  [[ ${WAIT_GPU:-1} == 0 ]] && return 0
  local said=0
  while [[ -n $(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do
    (( said )) || { stamp "GPU $1: busy with another job, waiting"; said=1; }
    sleep 60
  done
}
job() {  # job <gpu> <name> <stdout file or -> <command...>
  local g=$1 n=$2 so=$3; shift 3
  [[ $so == - ]] && so="$OUT/logs/$n.out"
  wait_gpu "$g"
  stamp "GPU $g: $n start"
  local t0=$SECONDS rc=0
  CUDA_VISIBLE_DEVICES=$g "$@" > "$so" 2> "$OUT/logs/$n.log" || rc=$?
  if (( rc == 0 )); then stamp "GPU $g: $n done in $((SECONDS - t0)) s"
  else stamp "GPU $g: $n FAILED (exit $rc) after $((SECONDS - t0)) s"; fi
}

stamp "start: $TAG, checkpoint $CK, GPUs $GPUS, memory modes $MODES"
# Spans first (CPU; it builds the retokenised cache once, so the workers never race on writing it). Not needed when
# ONLY names no real-document job.
NEED_SPANS=1
if [[ -n ${ONLY:-} ]]; then
  NEED_SPANS=0
  for n in $ONLY; do [[ $n == real_docs_* || $n == compare ]] && NEED_SPANS=1; done
fi
if (( NEED_SPANS )) && [[ ! -f $SPANS ]]; then
  stamp "spans_prepare start"
  CUDA_VISIBLE_DEVICES= "${PY[@]}" evaluation/long_context_compare.py prepare --tokenizer "$CK" --data "$DATA" \
      --cache "$LONGCTX" --sources "$SOURCES" --out "$SPANS" > "$OUT/logs/spans_prepare.out" 2> "$OUT/logs/spans_prepare.log" \
      && stamp "spans_prepare done" || { stamp "spans_prepare FAILED: no spans, stopping"; exit 1; }
fi

# One shared queue: each GPU's worker takes the next job when its card is idle; longest jobs first so the cards
# finish together (minutes on one RTX 3090 for the 150M models in brackets). ONLY="name ..." runs just those jobs.
USE=("${PY[@]}" evaluation/long_context_use.py --checkpoint "$CK" --data "$DATA" --cache "$LONGCTX" --swap --modes "$MODES")
run_real_docs_64k() { job "$1" real_docs_64k "$OUT/long_context/real_docs_64k.json" "${USE[@]}" --sources "$SOURCES" \
                          --span 65536 --contexts 1024,4096,16384 --docs 16; }
run_real_docs_16k() { job "$1" real_docs_16k "$OUT/long_context/real_docs_16k.json" "${USE[@]}" --sources "$SOURCES" \
                          --span 16384 --contexts 1024,4096 --docs 24; }
run_real_docs_128k() { job "$1" real_docs_128k "$OUT/long_context/real_docs_128k.json" "${USE[@]}" --sources "$SOURCES" \
                           --span 131072 --contexts 4096,16384,61440 --docs 8; }
run_ruler_4k_8k() { job "$1" ruler_4k_8k - "${RULER[@]}" --lengths 4096,8192 --batch 8 \
                        --answers_out "$OUT/ruler/ruler_4k_8k_answers.jsonl" --out "$OUT/ruler/ruler_4k_8k.json"; }
run_ruler_16k() { job "$1" ruler_16k - "${RULER[@]}" --lengths 16384 --batch 4 \
                      --answers_out "$OUT/ruler/ruler_16k_answers.jsonl" --out "$OUT/ruler/ruler_16k.json"; }
run_ruler_32k_a() { job "$1" ruler_32k_a - "${RULER[@]}" --lengths 32768 --batch 2 \
                        --tasks niah_multikey_1,niah_multikey_2,niah_single_1,niah_single_2,niah_single_3 \
                        --answers_out "$OUT/ruler/ruler_32k_a_answers.jsonl" --out "$OUT/ruler/ruler_32k_a.json"; }
run_ruler_32k_b() { job "$1" ruler_32k_b - "${RULER[@]}" --lengths 32768 --batch 2 \
                        --tasks niah_multikey_3,niah_multiquery,niah_multivalue,ruler_vt \
                        --answers_out "$OUT/ruler/ruler_32k_b_answers.jsonl" --out "$OUT/ruler/ruler_32k_b.json"; }
run_ruler_32k_c() { job "$1" ruler_32k_c - "${RULER[@]}" --lengths 32768 --batch 2 \
                        --tasks ruler_cwe,ruler_fwe,ruler_qa_hotpot,ruler_qa_squad \
                        --answers_out "$OUT/ruler/ruler_32k_c_answers.jsonl" --out "$OUT/ruler/ruler_32k_c.json"; }
# RULER at 64k and 128k: batch 1, the 13 tasks split so that no job runs much longer than half an hour to an hour.
ruler_long() {  # ruler_long <gpu> <job name> <length> <tasks>
  job "$1" "$2" - "${RULER[@]}" --lengths "$3" --batch 1 --tasks "$4" \
      --answers_out "$OUT/ruler/$2_answers.jsonl" --out "$OUT/ruler/$2.json"
}
RULER_64K=(a:niah_single_1,niah_single_2,niah_single_3 b:niah_multikey_1,niah_multikey_2,niah_multikey_3
           c:niah_multiquery,niah_multivalue,ruler_vt d:ruler_cwe,ruler_fwe e:ruler_qa_hotpot,ruler_qa_squad)
for grp in "${RULER_64K[@]}"; do
  eval "run_ruler_64k_${grp%%:*}() { ruler_long \"\$1\" ruler_64k_${grp%%:*} 65536 ${grp#*:}; }"
done
RULER_TASKS=(niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multiquery
             niah_multivalue ruler_vt ruler_cwe ruler_fwe ruler_qa_hotpot ruler_qa_squad)
for t in "${RULER_TASKS[@]}"; do
  eval "run_ruler_128k_$t() { ruler_long \"\$1\" ruler_128k_$t 131072 $t; }"
done
# LongBench v2 by length bucket (the whole text read; resumable, see evaluation/run_longbench2.py)
LB=("${PY[@]}" evaluation/run_longbench2.py --model "${MODEL_KEY:-$TAG}" --checkpoint "$CK" --out_dir "$OUT/longbench2"
    --store "$OUT/longbench2/results.csv" --budget_min "${LB_BUDGET_MIN:-45}")
for b in under_32k 32k_128k 128k_512k 512k_1m 1m_2m over_2m; do
  eval "run_longbench2_$b() { job \"\$1\" longbench2_$b - \"\${LB[@]}\" --buckets $b; }"
done
run_compare() { job "$1" compare "$OUT/long_context/compare_ours.json" "${PY[@]}" evaluation/long_context_compare.py \
                    score --spans "$SPANS" --swap --model "$CK"; }
run_core7() { job "$1" core7 - "${PY[@]}" evaluation/run_lm_eval_suite.py --checkpoint "$CK" --tag "${TAG}_core7" \
                  --tasks arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,sciq,winogrande,wikitext \
                  --out_dir "$OUT/eval_results"; }
run_board() { job "$1" board - "${PY[@]}" evaluation/run_lm_eval_suite.py --checkpoint "$CK" --tag "${TAG}_final" \
                  --tier leaderboard --out_dir "$OUT/eval_results"; }
run_board_hf() { job "$1" board_hf - "${PY[@]}" evaluation/run_lm_eval_suite.py --hf_model "$HF_EXPORT" \
                     --dtype bfloat16 --tag "${TAG}_final_hf" --tier leaderboard --out_dir "$OUT/eval_results"; }
run_samples() { job "$1" samples - "${PY[@]}" evaluation/sample_text.py --model "$CK" \
                    --out "$OUT/samples/samples_ours.json"; }

# the real-document test first (it checks the memory switch early), then by length: RULER 16k (40), 32k a (37),
# 4k+8k (31), 32k b (28), 32k c (27), 128k, 64k-span compare, 16k, core 7 (4), board (6), samples (2)
QUEUE=(real_docs_64k ruler_16k ruler_32k_a ruler_4k_8k ruler_32k_b ruler_32k_c real_docs_128k compare real_docs_16k
       core7 board samples)
[[ -n ${HF_EXPORT:-} ]] && QUEUE+=(board_hf)
[[ -n ${EXTENDED:-} ]] && QUEUE+=(ruler_64k_a ruler_64k_b ruler_64k_c ruler_64k_d ruler_64k_e
                                  longbench2_under_32k longbench2_32k_128k)
[[ -n ${ONLY:-} ]] && read -r -a QUEUE <<< "$ONLY"
rm -f "$OUT/logs/.next"
next_job() {  # the next queued job's name (empty when the queue is done), under a lock shared by the workers
  ( flock 9
    local i; i=$(cat "$OUT/logs/.next" 2>/dev/null || echo 0)
    if (( i < ${#QUEUE[@]} )); then echo "${QUEUE[$i]}"; echo $((i + 1)) > "$OUT/logs/.next"; fi
  ) 9> "$OUT/logs/.lock"
}
worker() {
  local g=$1 n
  while :; do
    wait_gpu "$g"
    n=$(next_job)
    [[ -z $n ]] && break
    "run_$n" "$g"
  done
}

stamp "queue: ${QUEUE[*]}"
for g in $G0 $G1 $G2; do worker "$g" & done
wait
stamp "all jobs done"
