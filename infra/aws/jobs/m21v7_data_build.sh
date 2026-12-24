#!/bin/bash
# mc: no-sync
# m21mix_v7 (2026-12-24, E42a pilot; docs/experiments_specs/ahead/E42a_looped_teacher_reasoning_midtraining.md; author:
# "Commit and run two arm test") on a CPU node: builds ONLY the ten new sources of data/mix_recipes/m21_mix_v7.json
# (eight Dolmino document sets, each document checked against 15 test sets by 13-grams, plus OpenMathInstruct-2's
# short solutions and SYNTH's English questions as traces; about 31B SmolLM2 tokens) and writes mix.json. Every other
# source is m21mix_v6's, reused as built ("built_in": "m21mix_v6", kind "external"): its shards, done.json files and
# the tokenizer must be in the v7 folder. The node role cannot copy between S3 folders well (no s3:GetObjectTagging),
# so copy them FROM THE LAPTOP FIRST (server side, nothing passes through the laptop):
#   aws --profile m21-research s3 sync --only-show-errors --copy-props none \
#     s3://mrcogito-train-093337158062/data/m21mix_v6/ s3://mrcogito-train-093337158062/data/m21mix_v7/ \
#     --exclude "mix.json" --exclude "_logs/*" --exclude "_raw*" --exclude "decontam_13gram.*"
# Here the same copy only fills in what is missing; the job stops before building when a reused source's done.json is
# still absent. The decontamination n-grams (15 test sets, v6 had 9) are built once up front and copied to S3. Then
# m21_data_build.sh builds every new source whose done.json is not in S3 yet (all at once, each copied to S3 when
# complete; a relaunch continues) and writes mix.json. Expect 1.5 - 2 h (v6's 12B-token trace set took 86 min).
#   MC_ROOT_GB=400 bash infra/aws/launch.sh e42a-data 8 infra/aws/jobs/m21v7_data_build.sh claude/tree-05b-8ec331 c7i.16xlarge
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
RECIPE=data/mix_recipes/m21_mix_v7.json
V6="s3://$MC_BUCKET/data/m21mix_v6"; V7="s3://$MC_BUCKET/data/m21mix_v7"; D="$MC_DISK/data/m21mix_v7"
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p "$D/_logs"
PY=(uv run --no-project --python 3.12 --with "numpy>=2,<3" --with "pyarrow>=18" --with "zstandard>=0.23"
    --with "tokenizers>=0.21,<0.23" --with "transformers>=4.57,<5" --with "huggingface_hub>=0.34,<1"
    --with "tiktoken==0.12.0" --with "jinja2>=3.1")
BUILD=("${PY[@]}" python scripts/build_m21_mix.py --recipe "$RECIPE" --out "$D")

REUSED=$("${BUILD[@]}" --names external) || { echo "[m21v7] $(now) the recipe could not be read"; exit 2; }
echo "[m21v7] $(now) filling in what $V7 still lacks of the v6 sources (server side): $(echo $REUSED)"
aws s3 sync --only-show-errors --copy-props none "$V6/" "$V7/" --exclude "mix.json" --exclude "_logs/*" \
  --exclude "_raw*" --exclude "decontam_13gram.*" || echo "[m21v7] $(now) !! the copy reported errors (see above); checking what is there"
MISSING=""
for n in $REUSED; do aws s3 ls "$V7/$n.done.json" >/dev/null 2>&1 || MISSING="$MISSING $n"; done
if [ -n "$MISSING" ]; then
  echo "[m21v7] $(now) !! not in $V7:$MISSING — run the laptop copy in this script's header, then relaunch"
  exit 2
fi

# the decontamination n-grams: from S3 when an earlier launch built them (the builder rebuilds them if the recipe's
# test list changed), else built here; copied to S3 for the record
aws s3 cp --only-show-errors "$V7/decontam_13gram.npz" "$D/" 2>/dev/null
aws s3 cp --only-show-errors "$V7/decontam_13gram.json" "$D/" 2>/dev/null
"${BUILD[@]}" --decontam-only 2>&1 | tee -a "$D/_logs/decontam.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "[m21v7] $(now) !! the decontamination set could not be built"; exit 2; }
aws s3 cp --only-show-errors "$D/decontam_13gram.npz" "$V7/decontam_13gram.npz"
aws s3 cp --only-show-errors "$D/decontam_13gram.json" "$V7/decontam_13gram.json"

echo "[m21v7] $(now) building the new sources and writing mix.json"
source infra/aws/jobs/hf_env.sh   # every trace set is public (2026-12-19); the token serves a set marked "gated" later
# ten sources at once on 64 cores, 6 tokenizer threads each (each process also renders and checks its documents)
export M21_WORKERS="${M21_WORKERS:-6}"
export M21_GATED_OK=1 M21_RECIPE="$RECIPE" M21_DATA="$D" M21_S3="$V7"
exec bash infra/aws/jobs/m21_data_build.sh 1
