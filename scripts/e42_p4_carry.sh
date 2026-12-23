#!/bin/bash
# E42 pre-flight P4 (docs/experiments_specs/ahead/E42_concept_tree_05b.md): does the trained carry train? On Odra, one
# card per arm, from the interim 141.5M model (C2rep50: 50B trunk, cool-down, the 128k replay long stage), 300 rows of
# 131,072 tokens of the home replay mix (the long stage's recipe: two fifths of the rows summaries-only), Muon 1e-4 /
# AdamW 6e-6 after a 3 % warm-up, falling to a tenth (scripts/e40_train.sh SCHED=decay):
#   ARM tree_testread40_carry64   each memory-loop pass also reads, with gradient, the first 64 tokens every earlier
#                                 pass opened (the trained carry)
#   ARM tree_xl_scan_rr_testread40  the same rows without it (the control: what 300 more rows do alone)
# Then the planted-number far read of the final weights at 512k / 1M / 2M and at 4M, with the carry at 64 (the
# test-time switch, which is the trained carry's forward; tests/test_think_loop.py), as the interim model's
# 56 / 50 / 50 and 48 of 56 (Cache/e41/odra_farmid_carry.sh, odra_far4m_carry.sh). Mark: the trained carry at 4M
# >= 48 of 56, 512k - 2M within 3 of 56 / 50 / 50.
# Holds the card's lock (~/dev/MrCogito-tree/Cache/e41/cardG.lock, shared with the E41 sessions) for the whole job.
#   setsid nohup bash scripts/e42_p4_carry.sh ARM GPU > /dev/null 2>&1 < /dev/null &
#   P4_STEPS (default 600 = 300 rows; e40_train.sh counts 65,536-token half rows), P4_FAR=0: training only,
#   P4_DIR: the output folder (default Cache/e42/p4)
# Events: Cache/e42/p4/events.log; runs Cache/e42/p4/<ARM>/; far reads Cache/e42/p4/far/.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
ARM="$1"; G="$2"
T=~/dev/MrCogito-tree
P="${P4_DIR:-$PWD/Cache/e42/p4}"; mkdir -p "$P/far"   # P4_DIR: another folder (pipeline checks)
EV="$P/events.log"
say() { echo "[$(date -u +%FT%TZ)] p4 $ARM card $G: $*" >> "$EV"; }
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
INIT="$T/Cache/e41/cpt_ckpt/ckpt_C2rep50"; MIX="$T/Cache/e41/m21xl128_mixreplay_home"; X="$T/Cache/e41/far/mix_xl1"
[ -f "$INIT/model.safetensors" ] && [ -d "$MIX" ] && [ -s "$X/books_val_000000.bin" ] || { say "missing input"; exit 1; }
exec 9> "$T/Cache/e41/card$G.lock"
say "waiting for the card lock"; flock 9; say "lock held"
R="$P/$ARM"
if ! ls -d "$R"/long/*/final >/dev/null 2>&1; then
  INIT="$INIT" MIX="$MIX" ONLY_PART=long LONG_STEPS="${P4_STEPS:-600}" LONG_EVAL="${P4_EVAL:-150}" SCHED=decay \
    bash scripts/e40_train.sh "$ARM" "$G" "$R"
  say "training exit $?"
fi
F=$(ls -d "$R"/long/*/final 2>/dev/null | tail -1)
[ -n "$F" ] || { say "no final weights"; exit 1; }
say "final weights $F"
[ "${P4_FAR:-1}" = 1 ] || exit 0
far() {  # TAG LENGTHS: the whole planted-number set (no parts) with the carry at 64
  local tag="$1" L="$2" rc
  say "far read $tag start"
  CUDA_VISIBLE_DEVICES=$G uv run python scripts/e41_long_needle.py --checkpoint "$F" --mix "$X" --lengths "$L" \
    --depths 8 --modes on --top_down --stream_from 524288 --rerank 512 --q_scale_log 262144 --per_block 0 \
    --carry 64 --out "$P/far/${ARM}_$tag.json" > "$P/far/${ARM}_$tag.log" 2>&1
  rc=$?
  say "far read $tag exit $rc ($(grep -o '"later_tokens_right": [0-9.]*' "$P/far/${ARM}_$tag.json" 2>/dev/null | tr '\n' ' '))"
}
far mid 524288,1048576,2097152
far 4M 4194304
say "done"
