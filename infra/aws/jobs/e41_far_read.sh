#!/bin/bash
# E41 (2026-12-06): does a wider re-rank fix the published model's read past its training length?
# At 1M the published model (soup_mixdocs40_3000x2_10) reads the rest of a planted number in 2 of 8 texts, yet 78 %
# of the later digits are right: each answer token routes on its own, and one digit in seven misses. On run 5 the
# misses were places never opened while the token itself ranked near the top of the row: the summary of its concept
# ranked in the hundreds, so only a member-token re-rank of a deep enough candidate list can recover it. The
# published model re-ranks the summaries' best 512 (tree_rerank); a 1M row has four times the concepts of the 256k
# rows it trained on. This job reads the home battery's texts (the same mix, seed and lengths, so the same rows)
# with deeper re-ranks, one setting per item, no training.
#   launch.sh JOB words: infra/aws/jobs/e41_far_read.sh ITEM...
#   ITEM = GPU:LENGTHS:DEPTHS:RERANK[:QSCALE[:PERBLOCK[:MODE[:MIX[:PART[:GEN[:CARRY]]]]]]]
#   (QSCALE, optional: the reading layer's queries multiplied by it, `--q_scale`; the tag then ends in _q<QSCALE>;
#   logREF instead: per row length N by max(1, log N / log REF), `--q_scale_log REF`;
#   PERBLOCK, optional: concepts per 512-token block, `--per_block`, tag _pb<PERBLOCK>; 0 = the checkpoint's 64;
#   MODE, optional: the memory mode, `--modes` (on | nosum: opened tokens, no summaries), tag _<MODE> when not on;
#   MIX, optional: the filler pool - e40 (default: mix/, about 430k distinct tokens, so rows past it repeat the text)
#   or xl1 (the five sources' val shards of data/m21mix_xl1, 13.4M distinct tokens: no repeats up to 10M), tag _xl1;
#   PART, optional: I/N reads the texts d with d % N == I (`--part`; the same texts as the whole run), tag _p<I>of<N>;
#   GEN, optional (2026-12-08): N > 0 also decodes the answer and scores it as RULER does, up to the answer's tokens
#   + N, stopped once the number is said (`--generate N`), tag _gen<N>; PART all reads every text;
#   CARRY, optional (2026-12-08, branch tree-summary): N > 0 has each later pass of the reading layer also read the
#   first N tokens every earlier pass opened (`--carry N`, test time only), tag _carry<N>; GEN 0 when not decoding;
#   2026-12-09: N r P, e.g. 512r2, the first P passes choose and every later pass reads only their places, replacing
#   its own choice: `--carry N --carry_mode replace --carry_upto P`, tag _carry<N>r<P>)
#   LENGTHS joined by '+', read as the battery reads them (rows from 524,288 on window by window); a GPU's items run
#   in turn, the GPUs at once. e.g.
#   MC_SPOT=0 bash infra/aws/launch.sh e41-far 8 "infra/aws/jobs/e41_far_read.sh 0:524288+1048576:8:4096 \
#     1:524288+1048576:8:2048" tree-concept g6e.12xlarge
# --model NAME first (2026-12-07): read a screen final (s3://BUCKET/evals/e41_long512/NAME/final/) instead of the
#   published model; its tags start NAME_.
# Inputs (uploaded from the home server before the launch): s3://BUCKET/evals/e41_far_read/model.tar (the model
# folder), mix/ (the five sources' val shards of m21v2_e40, the battery's NEEDLE_MIX). Results: results/<tag>.json.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
[ -f scripts/e41_long_needle.py ] || { echo "[far] not at the repo root: $PWD"; exit 1; }
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false
# a 10M row keeps about 40 GB on a 45 GB card (3.7 GB a million tokens): no room for the allocator's fragments
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S3="s3://$MC_BUCKET/evals/e41_far_read"
W="$MC_DISK/far"
mkdir -p "$W/mix" "$W/out"
PRE=""
if [ "${1:-}" = "--model" ]; then
  PRE="${2}_"; CK="$W/$2"
  aws s3 sync --only-show-errors "s3://$MC_BUCKET/evals/e41_long512/$2/final/" "$CK/"
  shift 2
else
  aws s3 cp --only-show-errors "$S3/model.tar" "$W/model.tar" && tar -C "$W" -xf "$W/model.tar"
fi
aws s3 sync --only-show-errors "$S3/mix/" "$W/mix/"
if printf '%s\n' "$@" | grep -q ':xl1'; then  # the 13.4M-token filler pool, straight from the mix's val shards
  mkdir -p "$W/mix_xl1"
  for s in books arxiv doab usgpo hansard; do
    aws s3 cp --only-show-errors "s3://$MC_BUCKET/data/m21mix_xl1/${s}_val_000000.bin" "$W/mix_xl1/"
  done
fi
CK="${CK:-$W/soup_mixdocs40_3000x2_10}"
[ -f "$CK/config.json" ] || { echo "[far] no model at $CK"; exit 1; }

one() {  # GPU LENGTHS DEPTHS RERANK [QSCALE [PERBLOCK [MODE [MIX [PART [GEN [CARRY]]]]]]]
  local g=$1 lens=${2//+/,} d=$3 rr=$4 qs=${5:-1.0} pb=${6:-0} md=${7:-on} mx=${8:-e40} pt=${9:-all} gen=${10:-0}
  local cy=${11:-0}
  local stream=() qa=()
  local tag="${PRE}L${2}_d${d}_rr${rr}" mixdir="$W/mix" pa=()
  [ "$qs" != "1.0" ] && tag="${tag}_q${qs}"
  [ "$pb" != "0" ] && tag="${tag}_pb${pb}"
  [ "$md" != "on" ] && tag="${tag}_${md}"
  [ "$mx" != "e40" ] && { tag="${tag}_${mx}"; mixdir="$W/mix_${mx}"; }
  [ "$pt" != "all" ] && { tag="${tag}_p${pt%/*}of${pt#*/}"; pa=(--part "$pt"); }
  [ "$gen" != "0" ] && { tag="${tag}_gen${gen}"; pa+=(--generate "$gen"); }
  case "$cy" in
    0) ;;
    *r*) tag="${tag}_carry${cy}"; pa+=(--carry "${cy%r*}" --carry_mode replace --carry_upto "${cy#*r}") ;;
    *) tag="${tag}_carry${cy}"; pa+=(--carry "$cy") ;;
  esac
  [ "${lens##*,}" -ge 524288 ] && stream=(--stream_from 524288)
  case "$qs" in log*) qa=(--q_scale_log "${qs#log}") ;; *) qa=(--q_scale "$qs") ;; esac
  echo "[far] $(date -u +%Y-%m-%dT%H:%M:%SZ) gpu $g: $tag"
  CUDA_VISIBLE_DEVICES=$g uv run python scripts/e41_long_needle.py --checkpoint "$CK" --mix "$mixdir" \
    --lengths "$lens" --depths "$d" --modes "$md" --top_down "${stream[@]}" --rerank "$rr" "${qa[@]}" --per_block "$pb" \
    "${pa[@]}" --out "$W/out/$tag.json" > "$W/out/$tag.log" 2>&1
  echo "[far] $(date -u +%Y-%m-%dT%H:%M:%SZ) gpu $g: $tag exit $?"
  aws s3 cp --only-show-errors "$W/out/$tag.json" "$S3/results/$tag.json" || true
  aws s3 cp --only-show-errors "$W/out/$tag.log" "$S3/results/$tag.log" || true
}

for g in $(printf '%s\n' "$@" | cut -d: -f1 | sort -u); do
  (
    for it in "$@"; do
      IFS=: read -r gg lens d rr qs pb md mx pt gen cy <<< "$it"
      [ "$gg" = "$g" ] && one "$gg" "$lens" "$d" "$rr" "${qs:-1.0}" "${pb:-0}" "${md:-on}" "${mx:-e40}" "${pt:-all}" \
        "${gen:-0}" "${cy:-0}"
    done
  ) &
done
wait
echo "[far] $(date -u +%Y-%m-%dT%H:%M:%SZ) done"
