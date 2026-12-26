#!/bin/bash
# E42 long stages (docs/experiments_specs/ahead/E42_concept_tree_05b.md "Decay" and "Long stage"; author 2026-12-26:
# "Build and launch"; hard stop $650 on top of the $4,592 spent), from the E42a main stage's final weights
# (checkpoint-42915, 125B tokens in all), on the EFA pair of p5.48xlarge as the main stage ran. Only the first node's
# process writes a stage's final weights; e33n_run.sh's other node waits for them in S3 (NAME_final.json) before the
# next stage, so the three stages chain on both nodes.
# Re-sized 2026-12-26 22:05 UTC to fit the $650 hard stop: the first launch measured ≈ 109k tokens/s on the pair at
# 16k rows (4.8 s a step; the main stage's 4k rows ran ≈ 500k: the top-down read costs ≈ 4.5× a token at 16k, as the
# 141.5M's 4.4×), so 3B / 1B / 0.5B would take ≈ 13 h. Now 1.2B / 0.4B / 0.25B, ≈ 6 h.
#   1. rows of 16,384, 1.2B tokens (m21mix_v9 phase decay: half long documents and long-context tasks, half the main
#      stage's maths / code / traces / questions packed, plus test-shaped single tool calls and When2Call once);
#   2. rows of 65,536, 0.4B tokens (phase long: three quarters long documents and tasks, a quarter packed short text);
#   3. rows of 262,144, 0.25B tokens (m21mix_v9_256k: three quarters books, US government documents, open-access books,
#      pdfs, code repositories, arXiv; a quarter short web text; the 141.5M model's interim 256k recipe, scrubbed by
#      the main stage's test filter), in a second run folder seeded on the node with stage 2's final weights.
# Arm e42_testread40: the trunk's model and loops with the bounded top-down read, the re-ranked opening, the trained
# carry, and two fifths of the rows read through summaries only (the summary recipe). Muon peak 0.001 (a tenth of the
# trunk's: the main stage ended at 1e-4, so stage 1 warms to 1e-3 and falls to 1e-4, stages 2 and 3 from 1e-4 to
# 1e-5); the AdamW part at a tenth of the size's rate likewise. Every layer recomputed in the backward; no node tests
# (they run on Odra). Marker long_done.json in stage 1's run folder (written also when stage 3 fails, with its status,
# so a failed 256k stage does not relaunch the node).
# The run folder must hold trunk/main125b/final (seeded from the laptop: the node role may not copy between S3 folders).
#   MC_NODES=2 MC_EFA=1 MC_SPOT=1 MC_BUDGET_USD=5250 MC_SPEND_NAME_PREFIX=e42 bash Cache/keepers/e42-long.sh e42-long 12 \
#     "infra/aws/jobs/e42_long.sh" claude/tree-05b-8ec331 p5.48xlarge \
#     runs/e42/e33n_m490d_e42_testread40_muon0.001-long_tok1.25e11_seed42/long_done.json
set -uo pipefail
source /etc/mrcogito.env
HERE="$(cd "$(dirname "$0")" && pwd)"
PEAK=0.001; ARM=e42_testread40
RUN1="e33n_m490d_${ARM}_muon${PEAK}-long_tok1.25e11_seed42"; RUN2="e33n_m490d_${ARM}_muon${PEAK}-long256_tok1.25e11_seed42"
S1="s3://$MC_BUCKET/runs/e42/$RUN1"; S2="s3://$MC_BUCKET/runs/e42/$RUN2"
R1="$MC_DISK/runs/$RUN1"; R2="$MC_DISK/runs/$RUN2"
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
case "$(aws s3 ls --recursive "$S1/trunk/" 2>/dev/null)" in
  *final/model.safetensors*) echo "[e42-long] $(ts) the main stage's weights are in $S1/trunk/" ;;
  *) echo "[e42-long] no weights under $S1/trunk/ (seed the folder from the laptop first)"; exit 3 ;;
esac
for m in m21mix_v9 m21mix_v9_256k; do   # fail closed: a mix trains only with its rescan's pass mark (m21v9_data_build.sh)
  aws s3 ls "s3://$MC_BUCKET/data/$m/_rescan_pass.json" >/dev/null 2>&1 \
    || { echo "[e42-long] $(ts) $m has no rescan pass mark: not training on it"; exit 3; }
done
export MC_DETAIL_LOG=1 E38_SIZE=m490d E38_OPT="muon:$PEAK" E38_EXPERIMENT=E42 E38_TRUNK_TOKENS=1.25e11 E38_NO_TESTS=1 \
  E38_EXTRA_FLAGS="--grad_ckpt --liger --muon_adamw_lr 4.5e-5" E38_MICRO_DECAY=2
# stages 1 and 2
export E38_MIX=m21mix_v9 E38_TAG=long E38_SAVE_EVERY=1000 E33N_DECAY_TOKENS=1.2e9 E33N_LONG_TOKENS=4e8 \
  E38_PLAIN_NOTE="after the main stage (125B tokens), rows of 16k then 64k" E33N_LONG_STAGE="64k stage"
bash "$HERE/e38_full.sh" 42 "$ARM"
L64=$(ls -d "$R1"/long/*/final 2>/dev/null | tail -1)
[ -n "$L64" ] || { echo "[e42-long] $(ts) stage 2 has no final weights; the keeper relaunches"; exit 1; }
# stage 3: a second run folder whose trunk and decay are stage 2's final weights (the runner then starts at `long`)
aws s3 sync --only-show-errors "$S2/" "$R2/" 2>/dev/null || true
if ! ls -d "$R2"/long/*/final >/dev/null 2>&1; then
  for ph in trunk decay; do
    [ -f "$R2/$ph/seed64k/final/model.safetensors" ] || { mkdir -p "$R2/$ph/seed64k"; cp -r "$L64" "$R2/$ph/seed64k/final"; }
  done
  export E38_MIX=m21mix_v9_256k E38_TAG=long256 E38_SAVE_EVERY=40 E33N_LONG_TOKENS=2.5e8 E33N_LONG_STAGE="256k stage" \
    E38_PLAIN_NOTE="after the main stage (125B tokens), rows of 256k"
  bash "$HERE/e38_full.sh" 42 "$ARM"
fi
L256=$(ls -d "$R2"/long/*/final 2>/dev/null | tail -1)
[ "${MC_NODE_RANK:-0}" = 0 ] || { echo "[e42-long] $(ts) node ${MC_NODE_RANK} done"; exit 0; }   # the first node marks
echo "{\"long64k\": \"$L64\", \"long256k\": \"${L256:-FAILED}\", \"done\": \"$(ts)\"}" > "$R1/long_done.json"
aws s3 cp --only-show-errors "$R1/long_done.json" "$S1/long_done.json"
echo "[e42-long] $(ts) done: 64k $L64; 256k ${L256:-FAILED (see $S2)}"
