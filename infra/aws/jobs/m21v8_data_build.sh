#!/bin/bash
# mc: no-sync
# m21mix_v8 (2026-12-25, E42a main stage; docs/experiments_specs/ahead/E42a_plan.md; author: "Yes plan the main stage,
# add more code to increase the coding and agentic work", then "Build and launch") on a CPU node:
#   1. the test-set index: every 13-token window of 18 test sets (v7's 15 + BFCL, When2Call's test, CRUXEval's code),
#      each text tokenized three ways (scripts/build_m21_mix.py --decontam-only); copied to S3;
#   2. the reused sources (25 of m21mix_v7, kind "external", "built_in": "m21mix_v7"): each shard read from the v7
#      folder, the documents that hold half of one test text's windows (at least min(its windows, 6)) removed, written
#      to the v8 folder with the held-out shards and a done.json counted from the new shards — only the first shards,
#      as many as the phase needs x 1.5 (scripts/check_test_overlap.py --index --scrub_to --trim_margin);
#   3. the 14 new sources (5 code, 9 tool use and coding agents), each document checked by the same rule as it is
#      built (m21_data_build.sh: in parallel, each copied to S3 when complete; a relaunch continues), and mix.json;
#   4. a rescan of every train shard the phase reads, by the same rule (the pass mark: no test text broken anywhere).
# Reports go to the v8 folder's _logs/ and next to the E42 runs; the node then powers off. The node role reads v7 and
# writes v8 (no S3-to-S3 copy: each shard passes through /dev/shm). Expect about 2 h; on spot, a relaunch redoes the
# scrub only for sources whose done.json is not in v8 yet.
#   MC_ROOT_GB=400 bash infra/aws/launch.sh e42a-v8data 6 infra/aws/jobs/m21v8_data_build.sh claude/tree-05b-8ec331 c7i.16xlarge
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
RECIPE=data/mix_recipes/m21_mix_v8.json
V7="s3://$MC_BUCKET/data/m21mix_v7"; V8="s3://$MC_BUCKET/data/m21mix_v8"; D="$MC_DISK/data/m21mix_v8"
RUN="s3://$MC_BUCKET/runs/e42/e33n_m490d_e42_muon0.01-trunk_tok1.5e11_seed42"
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p "$D/_logs"
PY=(uv run --no-project --python 3.12 --with "numpy>=2,<3" --with "pyarrow>=18" --with "zstandard>=0.23"
    --with "tokenizers>=0.21,<0.23" --with "transformers>=4.57,<5" --with "huggingface_hub>=0.34,<1"
    --with "tiktoken==0.12.0" --with "jinja2>=3.1")
BUILD=("${PY[@]}" python scripts/build_m21_mix.py --recipe "$RECIPE" --out "$D")
done_logs() { aws s3 sync --only-show-errors "$D/_logs/" "$V8/_logs/" || true; }
fail() { echo "[m21v8] $(now) !! $*"; done_logs; sudo shutdown -h now; exit 2; }
echo "[m21v8] $(now) start on $(nproc) cores, $(free -g | awk '/Mem/ {print $2}') GB"

# 1. the test-set index (from S3 when an earlier launch built it; the builder rebuilds it if the test list changed)
for f in decontam_tok13.npz decontam_tok13.json decontam_13gram.npz decontam_13gram.json; do
  aws s3 cp --only-show-errors "$V8/$f" "$D/" 2>/dev/null
done
"${BUILD[@]}" --decontam-only 2>&1 | tee -a "$D/_logs/decontam.log"
[ "${PIPESTATUS[0]}" = 0 ] || fail "the test-set index could not be built"
for f in decontam_tok13.npz decontam_tok13.json decontam_13gram.npz decontam_13gram.json; do
  aws s3 cp --only-show-errors "$D/$f" "$V8/$f"
done

# 2. the reused sources, scrubbed from v7 into v8 (those whose done.json is not in v8 yet)
REUSED=$("${BUILD[@]}" --names external) || fail "the recipe could not be read"
TODO=""
for n in $REUSED; do aws s3 ls "$V8/$n.done.json" >/dev/null 2>&1 || TODO="$TODO,$n"; done
TODO="${TODO#,}"
if [ -n "$TODO" ]; then
  echo "[m21v8] $(now) scrubbing from v7 into v8: $TODO"
  "${PY[@]}" python scripts/check_test_overlap.py --recipe "$RECIPE" --phase main --shards "$V7" --index "$D" \
    --only "$TODO" --scrub_to "$V8" --trim_margin 1.5 --workers "${SCRUB_WORKERS:-48}" --tmp /dev/shm \
    --out "$D/_logs/scrub_v7_to_v8.json" 2>&1 | tee -a "$D/_logs/scrub.log"
  [ "${PIPESTATUS[0]}" = 0 ] || fail "the scrub failed (see _logs/scrub.log)"
fi
MISSING=""
for n in $REUSED; do aws s3 ls "$V8/$n.done.json" >/dev/null 2>&1 || MISSING="$MISSING $n"; done
[ -z "$MISSING" ] || fail "not scrubbed into v8:$MISSING"

# 3. the new sources and mix.json (m21_data_build.sh fetches the reused sources' done.json files from v8)
echo "[m21v8] $(now) building the new sources and writing mix.json"
source infra/aws/jobs/hf_env.sh   # every source is public; the token serves a set marked "gated" later
export M21_WORKERS="${M21_WORKERS:-6}" M21_GATED_OK=1 M21_RECIPE="$RECIPE" M21_DATA="$D" M21_S3="$V8"
bash infra/aws/jobs/m21_data_build.sh 1 2>&1 | tee -a "$D/_logs/build.log"
[ "${PIPESTATUS[0]}" = 0 ] || fail "a source failed or is missing (see _logs/build.log); the same launch continues"

# 4. the rescan of every train shard of the phase (the pass mark: no test text breaks the rule in any document)
echo "[m21v8] $(now) rescanning every train shard of the phase main"
"${PY[@]}" python scripts/check_test_overlap.py --recipe "$RECIPE" --phase main --shards "$V8" --index "$D" \
  --list_frac 0.25 --workers "${SCRUB_WORKERS:-48}" --tmp /dev/shm --out "$D/_logs/rescan_v8_main.json" 2>&1 \
  | tee -a "$D/_logs/rescan.log"
rc=${PIPESTATUS[0]}
python3 - "$D/_logs/rescan_v8_main.json" <<'PY' 2>&1 | tee -a "$D/_logs/rescan.log"
import json, sys
r = json.load(open(sys.argv[1]))
bad = {k: v["texts_flagged"] for k, v in r["totals"].items() if v["texts_flagged"]}
print(f"[m21v8] rescan: {r['scanned']['tokens'] / 1e9:.1f}B tokens in {r['scanned']['shards']} shards; "
      + ("PASS: no test text breaks the rule" if not bad else f"!! texts still breaking the rule: {bad}"))
PY
aws s3 cp --only-show-errors "$D/_logs/rescan_v8_main.json" "$RUN/e42a_overlap_v8_main.json" || true
[ -f "$D/_logs/scrub_v7_to_v8.json" ] && aws s3 cp --only-show-errors "$D/_logs/scrub_v7_to_v8.json" "$RUN/e42a_scrub_v7_to_v8.json"
done_logs
echo "[m21v8] $(now) done (rescan exit $rc)"
sudo shutdown -h now
