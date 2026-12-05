#!/bin/bash
# mc: no-sync
# m21mix_v5 (2026-12-05, E41 continued pre-training; data/mix_recipes/m21_mix_v5.json) on a CPU node: the trunk's nine
# sources built new (about 107B tokens from files the base model never read; Nemotron-CC sources are gated, built with
# the Hugging Face token from Secrets Manager), and the decay and long phases' own sources copied from m21mix_v4. Copy
# those from the laptop first (the node's role may not copy between S3 folders; the same command with the admin
# profile, see M21_COPY_ONLY below); here the copy only fills in what is missing. Then m21_data_build.sh builds every
# source without a done.json (several at once, each copied to S3 when complete; a relaunch continues) and writes
# mix.json.
#   MC_ROOT_GB=800 bash infra/aws/launch.sh m21v5-data 10 infra/aws/jobs/m21v5_data_build.sh BRANCH c7i.16xlarge
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH"
V4="s3://$MC_BUCKET/data/m21mix_v4"; V5="s3://$MC_BUCKET/data/m21mix_v5"; D="$MC_DISK/data/m21mix_v5"
COPY="pdfs books arxiv doab usgpo hansard code_repos infinibyte multihop_16k lookup_16k recall_16k chat multihop_64k lookup_64k recall_64k"
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p "$D/_logs"
INC=(--exclude "*" --include "tokenizer/*")
for n in $COPY; do INC+=(--include "${n}_train_*.bin" --include "${n}_val_*.bin" --include "$n.done.json"); done
echo "[m21v5] $(now) filling in what $V5 still lacks of the v4 sources (server side): $COPY"
aws s3 sync --only-show-errors --copy-props none "$V4/" "$V5/" "${INC[@]}" \
  || echo "[m21v5] $(now) !! the copy reported errors (see above); continuing"
echo "[m21v5] $(now) building the trunk sources and writing mix.json"
source infra/aws/jobs/hf_env.sh
# nine sources at once on 64 cores: 7 tokenizer threads each (the largest, 36B tokens, sets the build time)
export M21_WORKERS="${M21_WORKERS:-7}"
export M21_GATED_OK=1 M21_PULL=1 M21_RECIPE=data/mix_recipes/m21_mix_v5.json M21_DATA="$D" M21_S3="$V5"
exec bash infra/aws/jobs/m21_data_build.sh 1
