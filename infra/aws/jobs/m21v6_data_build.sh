#!/bin/bash
# mc: no-sync
# m21mix_v6 (2026-12-19, E42 trunk; data/mix_recipes/m21_mix_v6.json) on a CPU node: builds ONLY the seven reasoning-
# trace sources (kind "trace": public Hub sets, one Question / Reasoning / Answer document per problem, decontaminated
# against the reported tests by 13-grams; the trunk reads 22.5B SmolLM2 tokens of them, about 28B are built because
# the stem set is built large enough to take the weight of sets that hold less than planned: "fill" in the recipe)
# and writes mix.json (final weights there; mix.log shows each move). Expect 2-3 h (the stem set is the longest).
# Every other source is
# m21mix_v5's, reused as built ("built_in": "m21mix_v5" in the recipe, kind "external"): its shards, done.json and the
# tokenizer must be in the v6 folder. The node role cannot copy between S3 folders well (no s3:GetObjectTagging), so
# copy them FROM THE LAPTOP FIRST (server side, about 223 GB, nothing passes through the laptop):
#   aws --profile m21-research s3 sync --only-show-errors --copy-props none \
#     s3://mrcogito-train-093337158062/data/m21mix_v5/ s3://mrcogito-train-093337158062/data/m21mix_v6/ \
#     --exclude "mix.json" --exclude "_logs/*" --exclude "_raw*"
# Here the same copy (--copy-props none) only fills in what is missing; the job stops before building when a reused
# source's done.json is still absent. mix.json counts the reused sources' rows from their done.json files (m21_data_build
# pulls those), so no v5 shard is downloaded to the node. The decontamination n-grams are built once up front
# (DIR/decontam_13gram.npz, copied to S3). Then m21_data_build.sh builds every trace source whose done.json is not in S3
# yet (all at once, each copied to S3 when complete; a relaunch continues) and writes mix.json.
#   MC_ROOT_GB=300 bash infra/aws/launch.sh e42-data 8 infra/aws/jobs/m21v6_data_build.sh claude/tree-05b-8ec331 c7i.16xlarge
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
RECIPE=data/mix_recipes/m21_mix_v6.json
V5="s3://$MC_BUCKET/data/m21mix_v5"; V6="s3://$MC_BUCKET/data/m21mix_v6"; D="$MC_DISK/data/m21mix_v6"
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p "$D/_logs"
PY=(uv run --no-project --python 3.12 --with "numpy>=2,<3" --with "pyarrow>=18" --with "zstandard>=0.23"
    --with "tokenizers>=0.21,<0.23" --with "transformers>=4.57,<5" --with "huggingface_hub>=0.34,<1"
    --with "tiktoken==0.12.0" --with "jinja2>=3.1")
BUILD=("${PY[@]}" python scripts/build_m21_mix.py --recipe "$RECIPE" --out "$D")

REUSED=$("${BUILD[@]}" --names external) || { echo "[m21v6] $(now) the recipe could not be read"; exit 2; }
echo "[m21v6] $(now) filling in what $V6 still lacks of the v5 sources (server side): $(echo $REUSED)"
aws s3 sync --only-show-errors --copy-props none "$V5/" "$V6/" --exclude "mix.json" --exclude "_logs/*" \
  --exclude "_raw*" || echo "[m21v6] $(now) !! the copy reported errors (see above); checking what is there"
MISSING=""
for n in $REUSED; do aws s3 ls "$V6/$n.done.json" >/dev/null 2>&1 || MISSING="$MISSING $n"; done
if [ -n "$MISSING" ]; then
  echo "[m21v6] $(now) !! not in $V6:$MISSING — run the laptop copy in this script's header, then relaunch"
  exit 2
fi

# the decontamination n-grams: from S3 when an earlier launch built them (the builder rebuilds them if the recipe's
# test list changed), else built here; copied to S3 for the record
aws s3 cp --only-show-errors "$V6/decontam_13gram.npz" "$D/" 2>/dev/null
aws s3 cp --only-show-errors "$V6/decontam_13gram.json" "$D/" 2>/dev/null
"${BUILD[@]}" --decontam-only 2>&1 | tee -a "$D/_logs/decontam.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "[m21v6] $(now) !! the decontamination set could not be built"; exit 2; }
aws s3 cp --only-show-errors "$D/decontam_13gram.npz" "$V6/decontam_13gram.npz"
aws s3 cp --only-show-errors "$D/decontam_13gram.json" "$V6/decontam_13gram.json"

echo "[m21v6] $(now) building the trace sources and writing mix.json"
source infra/aws/jobs/hf_env.sh   # every trace set is public (2026-12-19); the token serves a set marked "gated" later
# seven sources at once on 64 cores, 8 tokenizer threads each (each process also renders and checks its documents)
export M21_WORKERS="${M21_WORKERS:-8}"
export M21_GATED_OK=1 M21_RECIPE="$RECIPE" M21_DATA="$D" M21_S3="$V6"
exec bash infra/aws/jobs/m21_data_build.sh 1
