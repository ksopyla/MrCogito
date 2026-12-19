#!/bin/bash
# E43 data, laptop side (2026-12-19): print presigned download links for a built mix in S3, one "name url" per line,
# for scripts/e43_fetch_retok.sh on Odra (which has no AWS credentials). name is the object's path inside the mix
# folder (usgpo_val_000000.bin, mix.json, tokenizer/tokenizer.json, ...). GLOB (bash pattern, default every shard)
# selects the .bin shards; mix.json, the *.done.json files and tokenizer/* are always listed (the re-tokenizer needs
# them). Links last 12 h (E43_EXPIRES seconds), signed with the m21-research profile: keep the output out of git.
#
# Usage:  bash scripts/e43_presign.sh MIX [GLOB] > natrep.urls
#         bash scripts/e43_presign.sh m21mix_xl1_natrep 'usgpo_*' | ssh odra 'cd ~/dev/MrCogito && \
#             E43_DETACH=1 bash scripts/e43_fetch_retok.sh - Cache/e43/m21mix_xl1_natrep'
set -euo pipefail
MIX="${1:?usage: bash scripts/e43_presign.sh MIX [GLOB]}"
GLOB="${2:-*}"
ROOT="${E43_S3_ROOT:-s3://mrcogito-train-093337158062/data}"
EXPIRES="${E43_EXPIRES:-43200}"
export AWS_PROFILE="${AWS_PROFILE:-m21-research}"

bucket_path="${ROOT#s3://}"
bucket="${bucket_path%%/*}"
prefix="${bucket_path#"$bucket"}"
prefix="${prefix#/}"
key_prefix="${prefix:+$prefix/}$MIX/"

n=0
while IFS= read -r key; do
  [ -n "$key" ] || continue
  name="${key#"$key_prefix"}"
  case "$name" in
    mix.json|*.done.json|tokenizer/*) ;;
    *.bin) [[ "$name" == $GLOB ]] || continue ;;  # unquoted: GLOB is a pattern
    *) continue ;;
  esac
  url="$(aws s3 presign "s3://$bucket/$key" --expires-in "$EXPIRES")"
  printf '%s %s\n' "$name" "$url"
  n=$((n + 1))
done < <(aws s3 ls --recursive "s3://$bucket/$key_prefix" | awk '{ $1 = $2 = $3 = ""; sub(/^ +/, ""); print }')
[ "$n" -gt 0 ] || { echo "no object under s3://$bucket/$key_prefix" >&2; exit 1; }
echo "$n links, valid $((EXPIRES / 3600)) h from $(date -u +%FT%TZ)" >&2
