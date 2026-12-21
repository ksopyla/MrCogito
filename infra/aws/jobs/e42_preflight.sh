#!/bin/bash
# E42 pre-flight on one 8-card H100 node (docs/experiments_specs/ahead/E42_concept_tree_05b.md, pre-flight P1 and P2;
# author 2026-12-19: "Go, cap $4,000"). Two modes:
#   timing  (P2) the 0.5B shapes on all 8 cards, the trunk's rows of 4,096 read as normal (the trunk's read, as E41's
#           continued pre-training: the bounded top-down read is for the long stages): tokens per second of m490d with
#           the thinking loop (T drawn 1-3) and of m505w, then three Muon peaks x 0.2B tokens on m490d (held-out loss
#           of the trunk validation rows at the end). Data: m21mix_v5 (the v6 trunk's web sources).
#   screen  (P1) the shape and thinking-loop screen at the 141.5M size on m21mix_v6 (the trunk with 15 % traces), two
#           cards per arm, four arms at once: ours (m120t, 13 x 896, 384-wide table) 0.6B; deep and thin (s138d,
#           32 x 576) 0.6B; deep and thin with the thinking loop 0.5B (equal compute: T averages 2 over 8 of 32 layers);
#           deep and thin, seed 43, 0.6B (how far two runs of one recipe land apart). Then each final's loss per source
#           at 4,096 (bits per byte), and the loop's model at T = 1, 2, 3, 4.
#   side    (2026-12-20, the loop judged on reasoning) deep and thin with and without the thinking loop, the same tokens
#           (1.2B), four cards each, weights kept; then loss per source and the reasoning probes, the loop at T = 1 - 4.
#   profile one GPU, no data: time per training micro-step of the 0.5B for variants (checkpointing off, T fixed,
#           no thinking loop, no memory loop, no tree, the feed-forward and norms compiled) and its top kernels.
# Usage (launch.sh JOB words; the node needs the mix on its NVMe disk):
#   MC_SPOT=1 bash infra/aws/launch.sh e42-p2 3 "infra/aws/jobs/e42_preflight.sh timing" claude/tree-05b-8ec331 p5.48xlarge
#   MC_SPOT=1 bash infra/aws/launch.sh e42-p1 5 "infra/aws/jobs/e42_preflight.sh screen" claude/tree-05b-8ec331 p5.48xlarge
#   MC_SPOT=1 bash infra/aws/launch.sh e42-sprint 2 "infra/aws/jobs/e42_preflight.sh sprint" claude/tree-05b-8ec331 p5.48xlarge
#   MC_SPOT=1 bash infra/aws/launch.sh e42-side 5 "infra/aws/jobs/e42_preflight.sh side" claude/tree-05b-8ec331 p5.48xlarge
#   bash infra/aws/launch.sh e42-ckskip 2 "infra/aws/jobs/e42_preflight.sh profile ckskip" claude/tree-05b-8ec331 p5.4xlarge
# Results: s3://BUCKET/evals/e42_preflight/<mode>/ (events.log, each run's log and command, results/*.json); the
# done-marker is results/done.json.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
[ -f scripts/run_e33n.py ] || { echo "[e42] not at the repo root: $PWD"; exit 1; }
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline PYTHONUNBUFFERED=1
MODE="${1:?timing or screen}"
[ "${2:-}" = real3 ] && export E42_SPRINT_REAL=3   # sprint real3: the three real-trainer runs only (no profiles)
# profile ckskip (2026-12-21, one H100): 16 rows a pass with recomputation skipped for 20-30 single-pass layers
[ "${2:-}" = ckskip ] && export E42_PROFILE_VARIANTS="blk16_lig,sk20,sk24,sk28,sk30,blk16_lig_T3,sk24_T3,sk28_T3,sk30_T3"
S3R="s3://$MC_BUCKET/evals/e42_preflight/$MODE"
W="$MC_DISK/e42/$MODE"
mkdir -p "$W/results"
say() { echo "[e42 $MODE] $(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$W/events.log"; aws s3 cp --only-show-errors "$W/events.log" "$S3R/events.log" || true; }
if [ "$MODE" = profile ] || [ "$MODE" = sprint ]; then  # one GPU per variant, no data: where a 0.5B step's time goes
  say "start on $(nvidia-smi -L | wc -l) card(s) ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1))"
  # one variant per card, all at once (an 8-card node: no card idle); the kernel table of "base" (profile) or of the
  # trunk as it runs and the compiled one (sprint, 2026-12-20: compiled layers, Liger, rows, recomputation)
  sz=m490d; g=0; NG=$(nvidia-smi -L | wc -l)
  if [ "$MODE" = sprint ] && [ "${E42_SPRINT_REAL:-}" = 3 ]; then VL="${E42_PROFILE_VARIANTS:-}"; PROF=""   # real runs only
  elif [ "$MODE" = sprint ]; then VL="b16,reg16,blk16,blkg16,blk16_lig,blk32_lig,blk16_lig_nockpt,blk8_lig_nockpt"; PROF="b16 blk16_lig"
  else VL="base,normcast,m16,normcast_m16,nockpt,T1,T3,noloop,nomemloop,notree"; PROF="base"; fi
  for v in $(echo "${E42_PROFILE_VARIANTS:-$VL}" | tr ',' ' '); do
    CUDA_VISIBLE_DEVICES=$g uv run python scripts/e42_step_profile.py --size "$sz" --arm e42 --micro 8 --variants "$v" \
      --profile "$(echo " $PROF " | grep -q " $v " && echo "$v")" --out "$W/results/profile_${sz}_$v.json" \
      > "$W/results/profile_${sz}_$v.log" 2>&1 &
    g=$((g + 1)); if [ "$g" -ge "$NG" ]; then wait; g=0; fi
  done
  wait
  say "$sz: $(cat "$W"/results/profile_${sz}_*.log | grep -E '^[a-zA-Z0-9_]+ \{' | sed 's/"s_per_micro"[^,]*, //' | tr '\n' ';')"
  aws s3 sync --only-show-errors "$W/results/" "$S3R/results/" || true
  if [ "$MODE" = profile ]; then
    echo "{\"done\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" > "$W/results/done.json"
    aws s3 cp --only-show-errors "$W/results/done.json" "$S3R/results/done.json" || true
    say "done"; sudo shutdown -h now; exit 0
  fi
fi
case "$MODE" in timing) MIX=m21mix_v5 ;; screen|side|sprint) MIX=m21mix_v6 ;; *) echo "[e42] mode timing | screen | side | sprint | profile"; exit 2 ;; esac
D="$MC_DISK/data/$MIX"
say "start on $(nvidia-smi -L | wc -l) cards ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)); syncing $MIX"
aws s3 sync --only-show-errors "s3://$MC_BUCKET/data/$MIX/" "$D/"
[ -f "$D/mix.json" ] || { say "no mix.json in s3://$MC_BUCKET/data/$MIX/"; exit 3; }
say "data: $(ls "$D"/*_train_*.bin | wc -l) train shards, $(du -sh "$D" | cut -f1)"
# the trunk's read: every row as normal, every node followed (E41 continued pre-training, 2026-12-05: the bounded
# top-down read ran a 4k trunk at a third of the speed, for the same loss)
TRUNK_SET=(--set tree_row_mix=1.0,0.0,0.0 --set tree_sparse=false --set tree_scan=false --set tree_rerank=0)

train() {  # NAME CARDS SIZE ARM TOKENS MUON_PEAK SEED EVAL_EVERY [extra run_e33n.py cmd args...]
  local n=$1 g=$2 size=$3 arm=$4 tok=$5 lr=$6 sd=$7 ev=$8; shift 8
  local out="$W/$n" k cmd rc
  k=$(echo "$g" | tr ',' '\n' | wc -l)
  mkdir -p "$out"
  cmd=$(uv run python scripts/run_e33n.py cmd --arm "$arm" --size "$size" --phase trunk --data "$out" --out "$out" \
        --mix "$D" --mix_lenient --tokens "$tok" --micro "${E42_MICRO:-8}" --gpus "$k" $([ "${E42_NO_CKPT:-0}" = 1 ] || echo --grad_ckpt) --seed "$sd" --optimizer muon \
        --muon_peak "$lr" --fast --workers 4 --eval_every "$ev" --save_every 1000000 "${TRUNK_SET[@]}" "$@" \
        2>> "$out/cmd.err") || { say "$n: the command failed: $(tail -3 "$out/cmd.err")"; return 1; }
  echo "$cmd" > "$out/trunk.cmd"
  say "$n: $size $arm on cards $g, $tok tokens, Muon $lr, seed $sd"
  CUDA_VISIBLE_DEVICES=$g bash "$out/trunk.cmd" > "$out/trunk.log" 2>&1
  rc=$?
  for f in trunk.log trunk.cmd cmd.err; do aws s3 cp --only-show-errors "$out/$f" "$S3R/$n/$f" || true; done
  say "$n: exit $rc; $(grep -o "'perf/real_tokens_per_second': [0-9.]*" "$out/trunk.log" | tail -5 | awk -F': ' '{s+=$2; c++} END {if (c) printf "%.0f tokens/s (mean of the last %d logs)", s/c, c}'); last eval loss $(grep -o "'eval_loss': [0-9.]*" "$out/trunk.log" | tail -1 | cut -d' ' -f2)"
  return $rc
}
final_of() { ls -d "$W/$1"/trunk/*/final 2>/dev/null | tail -1; }

if [ "$MODE" = sprint ]; then
  # the real trainer path on all eight cards, 80 steps of 524,288 tokens: compiled local layers, Liger's fused
  # cross-entropy, 16 rows a pass with recomputation, and the detailed W&B numbers (MC_DETAIL_LOG) - tokens per second
  # of the whole launcher chain, against the trunk's 199k
  export MC_DETAIL_LOG=1 E42_MICRO=16
  if [ "${E42_SPRINT_REAL:-}" = 3 ]; then
    # (2026-12-21) the real chain, 120 steps each, true step time from the trainer log: the trunk as it runs
    # (feed-forward and norms compiled, 16 rows, recomputation), whole layers + Liger (16 rows, recomputation), and
    # whole layers + Liger without recomputation (8 rows, two passes a step: the same 128 rows a step)
    train real_reg16 0,1,2,3,4,5,6,7 m490d e42 6.3e7 0.01 42 0 --compile regional
    train real_blk16_lig 0,1,2,3,4,5,6,7 m490d e42 6.3e7 0.01 42 0 --compile blocks --liger
    E42_MICRO=8 E42_NO_CKPT=1 train real_blk8_lig_nockpt 0,1,2,3,4,5,6,7 m490d e42 6.3e7 0.01 42 0 --compile blocks --liger
  else
    train sprint_real_blk_lig 0,1,2,3,4,5,6,7 m490d e42 4.2e7 0.01 42 0 --compile blocks --liger
  fi
elif [ "$MODE" = timing ]; then
  # 1. speed: 80 steps of 524,288 tokens each on all eight cards
  train speed_m490d_e42 0,1,2,3,4,5,6,7 m490d e42 4.2e7 0.01 42 0
  train speed_m505w 0,1,2,3,4,5,6,7 m505w tree_xl_scan_rr_open 4.2e7 0.01 42 0
  # 2. three Muon peaks, 0.2B tokens each (382 steps), the held-out trunk loss at the end and at the middle
  for lr in 0.005 0.01 0.02; do
    train "lr${lr}_m490d_e42" 0,1,2,3,4,5,6,7 m490d e42 2.0e8 "$lr" 42 191
  done
  python3 - "$W" > "$W/results/timing.json" <<'PY'
import json, pathlib, re, sys
w = pathlib.Path(sys.argv[1])
out = {}
for d in sorted(p for p in w.iterdir() if p.is_dir() and (p / "trunk.log").exists()):
    t = (d / "trunk.log").read_text(errors="replace")
    tps = [float(x) for x in re.findall(r"'perf/real_tokens_per_second': ([0-9.]+)", t)]
    ev = [float(x) for x in re.findall(r"'eval_loss': ([0-9.]+)", t)]
    loss = [float(x) for x in re.findall(r"\{'loss': ([0-9.]+)", t)]
    out[d.name] = {"tokens_per_s_last5": sum(tps[-5:]) / max(1, len(tps[-5:])) if tps else None,
                   "eval_loss": ev, "train_loss_last": loss[-1] if loss else None}
print(json.dumps(out, indent=1))
PY
elif [ "$MODE" = side ]; then
  # the loop judged on reasoning: deep and thin with and without the thinking loop, the same tokens (E42_SIDE_TOKENS,
  # default 1.2B = 2,289 steps), four cards each; the weights kept in S3 this time; then each final's loss per source
  # and the reasoning probes (evaluation/think_probe.py: sums and GSM8K answers without steps, the computed numbers
  # inside GSM8K worked solutions), the loop's model at T = 1 - 4
  export E42_MICRO=16
  TOK="${E42_SIDE_TOKENS:-1.2e9}"
  train side_plain 0,1,2,3 s138d e42_plain "$TOK" 0.01 42 1144 &
  train side_loop 4,5,6,7 s138d e42_think "$TOK" 0.01 42 1144 &
  wait
  SRC=$(python3 -c "import json;m=json.load(open('$D/mix.json'));print(','.join(s['name'] for s in m['phases']['trunk']['eval']))")
  g=0
  for n in side_plain side_loop; do
    f=$(final_of "$n"); [ -n "$f" ] || { say "$n: no final checkpoint"; continue; }
    aws s3 sync --only-show-errors "$f/" "$S3R/$n/final/" && say "$n: weights in $S3R/$n/final/"
    ( CUDA_VISIBLE_DEVICES=$g uv run python evaluation/think_probe.py --checkpoint "$f" --tokenizer "$D/tokenizer" \
        --rounds 1,2,3,4 --out "$W/results/probe_${n}.json" > "$W/results/probe_${n}.log" 2>&1
      aws s3 cp --only-show-errors "$W/results/probe_${n}.json" "$S3R/results/" || true ) &
    g=$((g + 1))
    for T in $([ "$n" = side_loop ] && echo "1 2 3 4" || echo 0); do
      ( CUDA_VISIBLE_DEVICES=$g uv run python evaluation/long_doc_loss.py --checkpoint "$f" --data "$D" --lengths 4096 \
          --rows 64 --sources "$SRC" --eot 0 --tokenizer "$D/tokenizer" $([ "$T" != 0 ] && echo "--think_rounds $T") \
          --out "$W/results/loss_${n}_T${T}.json" > "$W/results/loss_${n}_T${T}.log" 2>&1
        aws s3 cp --only-show-errors "$W/results/loss_${n}_T${T}.json" "$S3R/results/" || true ) &
      g=$(( (g + 1) % 8 ))
    done
  done
  wait
  for n in side_plain side_loop; do say "$n probes: $(grep '^T=' "$W/results/probe_${n}.log" | tr '\n' ';')"; done
else
  export E42_MICRO=16
  # the screen: four arms at once, two cards each; 0.6B tokens = 1,144 steps of 524,288 (0.5B = 954)
  # every arm with the fused norm (e42_plain = tree_xl_scan_rr_open + norm_cast_weight), 16 rows per pass
  train ours_m120t 0,1 m120t e42_plain 6.0e8 0.01 42 286 &
  train thin_s138d 2,3 s138d e42_plain 6.0e8 0.01 42 286 &
  train thin_loop_s138d 4,5 s138d e42_think 5.0e8 0.01 42 238 &
  train thin_s138d_seed43 6,7 s138d e42_plain 6.0e8 0.01 43 286 &
  wait
  # each final's loss per source at 4,096 tokens (bits per byte), the loop's model at T = 1 - 4
  SRC=$(python3 -c "import json;m=json.load(open('$D/mix.json'));print(','.join(s['name'] for s in m['phases']['trunk']['eval']))")
  g=0
  for n in ours_m120t thin_s138d thin_s138d_seed43 thin_loop_s138d; do
    f=$(final_of "$n"); [ -n "$f" ] || { say "$n: no final checkpoint"; continue; }
    for T in $([ "$n" = thin_loop_s138d ] && echo "1 2 3 4" || echo 0); do
      ( CUDA_VISIBLE_DEVICES=$g uv run python evaluation/long_doc_loss.py --checkpoint "$f" --data "$D" --lengths 4096 \
          --rows 64 --sources "$SRC" --eot 0 --tokenizer "$D/tokenizer" $([ "$T" != 0 ] && echo "--think_rounds $T") \
          --out "$W/results/loss_${n}_T${T}.json" > "$W/results/loss_${n}_T${T}.log" 2>&1
        aws s3 cp --only-show-errors "$W/results/loss_${n}_T${T}.json" "$S3R/results/" || true ) &
      g=$(( (g + 1) % 8 ))
    done
  done
  wait
fi
aws s3 sync --only-show-errors "$W/results/" "$S3R/results/" || true
echo "{\"done\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" > "$W/results/done.json"
aws s3 cp --only-show-errors "$W/results/done.json" "$S3R/results/done.json" || true
say "done"
sudo shutdown -h now
