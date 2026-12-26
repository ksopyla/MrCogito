#!/bin/bash
# mc: no-sync
# m21mix_v9 (2026-12-26, E42's long stages; author: "Build and launch"; recipe data/mix_recipes/m21_mix_v9.json) on a
# CPU node, the way m21mix_v8 was built (infra/aws/jobs/m21v8_data_build.sh):
#   1. the test-set index (v8's 18 test sets, 13-token windows; copied from v8, the builder checks it is current);
#   2. the reused sources scrubbed into v9: m21mix_v6's long documents and long-context tasks (every shard; phases
#      decay and long), m21mix_v8's short sources (only the shards the phase decay needs x 3, so the 64k phase finds
#      its own shards at the end);
#   3. the two new sources (the main stage's agent conversations in the tool renderer's first_call mode, ~30M tokens
#      each), checked by the same rule as they are built, and mix.json;
#   4. a rescan of every train shard both phases read (the pass mark: no test text breaks the rule anywhere).
#   5. the 256k stage's folder m21mix_v9_256k (recipe m21_mix_v9_256k.json): m21mix_xl1_natrep's shards scrubbed alike.
# Reports go to v9's _logs/ and next to the E42 runs; the node then powers off. Expect about 1.5 h.
#   MC_ROOT_GB=400 bash infra/aws/launch.sh e42-v9data 5 infra/aws/jobs/m21v9_data_build.sh claude/tree-05b-8ec331 c7i.16xlarge
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
RECIPE=data/mix_recipes/m21_mix_v9.json
V6="s3://$MC_BUCKET/data/m21mix_v6"; V8="s3://$MC_BUCKET/data/m21mix_v8"; V9="s3://$MC_BUCKET/data/m21mix_v9"
D="$MC_DISK/data/m21mix_v9"; RUN="s3://$MC_BUCKET/runs/e42/e33n_m490d_e42_muon0.01-trunk_tok1.5e11_seed42"
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p "$D/_logs"
PY=(uv run --no-project --python 3.12 --with "numpy>=2,<3" --with "pyarrow>=18" --with "zstandard>=0.23"
    --with "tokenizers>=0.21,<0.23" --with "transformers>=4.57,<5" --with "huggingface_hub>=0.34,<1"
    --with "tiktoken==0.12.0" --with "jinja2>=3.1")
BUILD=("${PY[@]}" python scripts/build_m21_mix.py --recipe "$RECIPE" --out "$D")
done_logs() { aws s3 sync --only-show-errors "$D/_logs/" "$V9/_logs/" || true; }
fail() { echo "[m21v9] $(now) !! $*"; done_logs; sudo shutdown -h now; exit 2; }
echo "[m21v9] $(now) start on $(nproc) cores, $(free -g | awk '/Mem/ {print $2}') GB"

# a rebuild starts without pass marks: a folder gets its mark again only from this launch's rescan (step 4)
aws s3 rm --only-show-errors "$V9/_rescan_pass.json" 2>/dev/null || true
aws s3 rm --only-show-errors "s3://$MC_BUCKET/data/m21mix_v9_256k/_rescan_pass.json" 2>/dev/null || true

# 1. the test-set index
for f in decontam_tok13.npz decontam_tok13.json decontam_13gram.npz decontam_13gram.json; do
  aws s3 cp --only-show-errors "$V9/$f" "$D/" 2>/dev/null || aws s3 cp --only-show-errors "$V8/$f" "$D/" 2>/dev/null
done
"${BUILD[@]}" --decontam-only 2>&1 | tee -a "$D/_logs/decontam.log"
[ "${PIPESTATUS[0]}" = 0 ] || fail "the test-set index could not be built"
for f in decontam_tok13.npz decontam_tok13.json decontam_13gram.npz decontam_13gram.json; do
  aws s3 cp --only-show-errors "$D/$f" "$V9/$f"
done

# 2. the reused sources (those whose done.json is not in the destination yet): scrub FROM into the destination for
#    PHASE of RECIPE, trim margin MARGIN (empty: every shard)
scrub_into() {  # scrub_into RECIPE DEST_S3 FROM_S3 PHASE MARGIN NAMES...
  local rec=$1 dest=$2 from=$3 ph=$4 margin=$5 todo="" n; shift 5
  for n in "$@"; do aws s3 ls "$dest/$n.done.json" >/dev/null 2>&1 || todo="$todo,$n"; done
  todo="${todo#,}"; [ -n "$todo" ] || return 0
  echo "[m21v9] $(now) scrubbing from ${from##*/} into ${dest##*/} (phase $ph, margin ${margin:-all shards}): $todo"
  "${PY[@]}" python scripts/check_test_overlap.py --recipe "$rec" --phase "$ph" --shards "$from" --index "$D" \
    --only "$todo" --scrub_to "$dest" ${margin:+--trim_margin $margin} --workers "${SCRUB_WORKERS:-48}" --tmp /dev/shm \
    --out "$D/_logs/scrub_${from##*/}_to_${dest##*/}_$ph.json" 2>&1 | tee -a "$D/_logs/scrub.log"
  [ "${PIPESTATUS[0]}" = 0 ] || fail "the scrub from ${from##*/} failed (see _logs/scrub.log)"
}
scrub() { scrub_into "$RECIPE" "$V9" "$@"; }
scrub "$V6" decay "" pdfs books arxiv doab usgpo hansard code_repos multihop_16k lookup_16k recall_16k
scrub "$V6" long "" multihop_64k lookup_64k recall_64k
scrub "$V8" decay 3 dm_tinygsm_mind nemotron_cc_math dm_mathcoder2 trace_omi2 math_textbooks swallow_code code_concepts \
  code_files trace_omr trace_ot3_math trace_stem trace_ln_code rqa dm_flan nemotron_cc_dqa wiki_rewrite dm_stackexchange \
  nemotron_cc_hq dclm_edu tc_nemo_v4 tc_when2call
NAMES=$("${BUILD[@]}" --names external) && [ -n "$NAMES" ] || fail "could not list v9's reused sources"
MISSING=""
for n in $NAMES; do aws s3 ls "$V9/$n.done.json" >/dev/null 2>&1 || MISSING="$MISSING $n"; done
[ -z "$MISSING" ] || fail "not scrubbed into v9:$MISSING"

# 3. the new sources and mix.json (m21_data_build.sh fetches the reused sources' done.json files from v9)
echo "[m21v9] $(now) building the new sources and writing mix.json"
source infra/aws/jobs/hf_env.sh
export M21_WORKERS="${M21_WORKERS:-6}" M21_GATED_OK=1 M21_RECIPE="$RECIPE" M21_DATA="$D" M21_S3="$V9"
bash infra/aws/jobs/m21_data_build.sh 1 2>&1 | tee -a "$D/_logs/build.log"
[ "${PIPESTATUS[0]}" = 0 ] || fail "a source failed or is missing (see _logs/build.log); the same launch continues"

# 3b. the 256k stage's folder: m21mix_xl1_natrep's shards scrubbed by the same rule, then its mix.json
R256=data/mix_recipes/m21_mix_v9_256k.json; V256="s3://$MC_BUCKET/data/m21mix_v9_256k"; D256="$MC_DISK/data/m21mix_v9_256k"
mkdir -p "$D256/_logs"; cp "$D"/decontam_tok13.* "$D"/decontam_13gram.* "$D256/" 2>/dev/null || true
scrub_into "$R256" "$V256" "s3://$MC_BUCKET/data/m21mix_xl1_natrep" long "" books usgpo doab pdfs code_repos arxiv \
  dclm_edu nemotron_cc_hq
NAMES=$("${PY[@]}" python scripts/build_m21_mix.py --recipe "$R256" --out "$D256" --names external) && [ -n "$NAMES" ] \
  || fail "could not list v9_256k's sources"
MISSING=""
for n in $NAMES; do
  aws s3 ls "$V256/$n.done.json" >/dev/null 2>&1 || MISSING="$MISSING $n"
done
[ -z "$MISSING" ] || fail "not scrubbed into v9_256k:$MISSING"
# the scrub records no held-out rows at 262,144: mix.json counts them from the held-out shards, so fetch those
aws s3 sync --only-show-errors "$V256/" "$D256/" --exclude "*" --include "*_val_*.bin" || fail "could not fetch v9_256k's held-out shards"
M21_RECIPE="$R256" M21_DATA="$D256" M21_S3="$V256" bash infra/aws/jobs/m21_data_build.sh 1 2>&1 | tee -a "$D/_logs/build_256k.log"
[ "${PIPESTATUS[0]}" = 0 ] || fail "the 256k folder's mix.json failed (see _logs/build_256k.log)"

# 4. the rescan of every train shard each phase reads (both v9 phases and the 256k folder). Fail closed: a folder gets
#    its pass mark (_rescan_pass.json, which infra/aws/jobs/e42_long.sh requires) only when the scan ran and no test
#    text breaks the rule in any document.
rescan() {  # rescan RECIPE FOLDER_S3 PHASE TAG
  local rec=$1 dest=$2 ph=$3 tag=$4 out="$D/_logs/rescan_$4.json"
  echo "[m21v9] $(now) rescanning every train shard of ${dest##*/} phase $ph"
  "${PY[@]}" python scripts/check_test_overlap.py --recipe "$rec" --phase "$ph" --shards "$dest" --index "$D" \
    --list_frac 0.25 --workers "${SCRUB_WORKERS:-48}" --tmp /dev/shm --out "$out" 2>&1 | tee -a "$D/_logs/rescan.log"
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "[m21v9] !! rescan $tag did not run to the end"; return 1; }
  aws s3 cp --only-show-errors "$out" "$RUN/e42_long_overlap_$tag.json" || true
  python3 - "$out" "$tag" <<'PY' 2>&1 | tee -a "$D/_logs/rescan.log"
import json, sys
r = json.load(open(sys.argv[1]))
bad = {k: v["texts_flagged"] for k, v in r["totals"].items() if v["texts_flagged"]}
print(f"[m21v9] rescan {sys.argv[2]}: {r['scanned']['tokens'] / 1e9:.1f}B tokens in {r['scanned']['shards']} shards; "
      + ("PASS: no test text breaks the rule" if not bad else f"!! texts still breaking the rule: {bad}"))
sys.exit(1 if bad else 0)
PY
  [ "${PIPESTATUS[0]}" = 0 ]
}
rescan "$RECIPE" "$V9" decay v9_decay && rescan "$RECIPE" "$V9" long v9_long || fail "v9 did not pass its rescan (no pass mark)"
echo "{\"rescans\": [\"v9_decay\", \"v9_long\"], \"done\": \"$(now)\"}" > "$D/_rescan_pass.json"
aws s3 cp --only-show-errors "$D/_rescan_pass.json" "$V9/_rescan_pass.json" || fail "could not write v9's pass mark"
rescan "$R256" "$V256" long v9_256k || fail "v9_256k did not pass its rescan (no pass mark)"
echo "{\"rescans\": [\"v9_256k\"], \"done\": \"$(now)\"}" > "$D256/_rescan_pass.json"
aws s3 cp --only-show-errors "$D256/_rescan_pass.json" "$V256/_rescan_pass.json" || fail "could not write v9_256k's pass mark"
rc=0
done_logs
echo "[m21v9] $(now) done (rescan exit $rc)"
sudo shutdown -h now
