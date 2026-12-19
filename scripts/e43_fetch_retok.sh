#!/bin/bash
# E43 data, Odra side (2026-12-19): download a built mix through presigned links (no AWS credentials here) and
# re-tokenize it for Olmicro (scripts/retokenize_mix.py: SmolLM2 shards -> dolma2, uint32 shards, same documents).
# URLS is a file of "name url" lines from scripts/e43_presign.sh on the laptop, or "-" to read them from stdin (saved
# as DIR/presigned.urls, mode 600). Downloads go to DIR/<name> through DIR/<name>.part (a file already in DIR is not
# fetched again: resume); then the re-tokenizer writes OUT with E43_PROCS processes (default 16) and skips shards it
# finished before. Extra arguments go to retokenize_mix.py (--shards GLOB, --max_shards N, --check_docs N, --name).
# E43_DETACH=1: detach (setsid nohup) after saving the links; the log is OUT.log.
#
# Usage (Odra, repo root):
#   bash scripts/e43_presign.sh m21mix_xl1_natrep | ssh odra 'cd ~/dev/MrCogito && \
#       E43_DETACH=1 bash scripts/e43_fetch_retok.sh - Cache/e43/m21mix_xl1_natrep'          # on the laptop
#   bash scripts/e43_fetch_retok.sh URLS DIR [OUT] [-- retokenize args...]
# Env: E43_TARGET (default allenai/olmicro-810m-base), E43_PROCS (16), E43_DL_JOBS (parallel downloads, 4),
#      E43_NAME (the new mix's name, default <MIX>_dolma2).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
URLS="${1:?usage: bash scripts/e43_fetch_retok.sh URLS|- DIR [OUT] [-- retokenize args]}"
DIR="${2:?usage: bash scripts/e43_fetch_retok.sh URLS|- DIR [OUT] [-- retokenize args]}"
shift 2
OUT="${DIR%/}_dolma2"
if [ $# -gt 0 ] && [ "$1" != "--" ]; then OUT="$1"; shift; fi
[ "${1:-}" = "--" ] && shift
TARGET="${E43_TARGET:-allenai/olmicro-810m-base}"
PROCS="${E43_PROCS:-16}"
JOBS="${E43_DL_JOBS:-4}"
NAME="${E43_NAME:-$(basename "${DIR%/}")_dolma2}"
LOG="${OUT%/}.log"
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_IMPLICIT_TOKEN=1
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }

mkdir -p "$DIR" "$(dirname "$OUT")"
if [ "$URLS" = "-" ]; then
  URLS="$DIR/presigned.urls"
  (umask 077 && cat > "$URLS")
fi
[ -s "$URLS" ] || { echo "no links in $URLS" >&2; exit 2; }
if [ -n "${E43_DETACH:-}" ]; then
  E43_DETACH="" setsid nohup bash "$0" "$URLS" "$DIR" "$OUT" -- "$@" > "$LOG" 2>&1 < /dev/null &
  echo "detached: pid $!, log $LOG"
  exit 0
fi

fetch_one() {  # NAME URL -> DIR/NAME (through .part; skipped when present)
  local name="$1" url="$2" dest
  case "$name" in /*|*..*) echo "refused path: $name" >&2; return 1 ;; esac
  dest="$DIR/$name"
  [ -s "$dest" ] && return 0
  mkdir -p "$(dirname "$dest")"
  if curl -sS -f --retry 5 --retry-delay 10 --retry-all-errors -o "$dest.part" "$url"; then
    mv "$dest.part" "$dest"
  else
    rm -f "$dest.part"
    echo "download failed: $name" >&2
    return 1
  fi
}
export -f fetch_one
export DIR

stamp "fetch: $(grep -c . "$URLS") link(s) from $URLS into $DIR, $JOBS at a time"
t0=$(date +%s)
awk 'NF == 2 && $1 !~ /^#/' "$URLS" | xargs -P "$JOBS" -n 2 bash -c 'fetch_one "$0" "$1"'
rc=$?
stamp "fetch: exit $rc, $(du -sh "$DIR" | cut -f1) in $DIR, $(( $(date +%s) - t0 )) s"
[ "$rc" -eq 0 ] || { stamp "fetch failed (links expire after 12 h: presign again and rerun; done files are kept)"; exit "$rc"; }

PY=(.venv/bin/python)
[ -x "${PY[0]}" ] || PY=(uv run python)
stamp "retokenize: $DIR -> $OUT, target $TARGET, $PROCS processes"
"${PY[@]}" scripts/retokenize_mix.py --mix "$DIR" --target "$TARGET" --out "$OUT" --procs "$PROCS" --name "$NAME" "$@"
rc=$?
stamp "retokenize: exit $rc ($(du -sh "$OUT" 2>/dev/null | cut -f1) in $OUT)"
exit "$rc"
