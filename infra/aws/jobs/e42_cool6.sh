#!/bin/bash
# E42 second cool-down (author 2026-12-24: "Plan it"; docs/experiments_specs/ahead/E42_concept_tree_05b.md): from the
# same 80B trunk weights as the first cool-down, a longer one with more maths, code and reasoning traces:
#   6B tokens in the trunk's rows of 4,096 (7.5 % of the trunk; the first read 3B), the rate from the peak to a
#   hundredth of it (3 % warm-up, then 1-sqrt; the first ended at a tenth), the trunk's sources and files with new
#   weights (below; web text and its QA rewrites 62 -> 44 %, Wikipedia rewrites 3.4 -> 5, reasoning QA 3.4 -> 6, maths
#   web and textbooks 8.5 -> 15, code 7.7 -> 10, traces 15 -> 20 in the trunk's own proportions), a fresh draw of rows
#   (manifest seed 2042; about 60 % of them are rows the trunk read once, the trunk's plan read every source ~1.2 times).
# Folder cool6/, marker cool6_done.json; the first cool-down (cool/) is left as it is. Otherwise the trunk job's
# settings (infra/aws/jobs/e42_trunk.sh with E42_STAGE=cool): the pair, 256 rows a step, the trunk's read and loops.
# Usage (launch.sh JOB words): infra/aws/jobs/e42_cool6.sh SIZE ARM MUON_PEAK [TOKENS]  (the trunk's own words)
#   MC_SPOT=1 MC_EFA=1 MC_NODES=2 MC_BUDGET_USD=6000 MC_SPEND_NAME_PREFIX=e42 bash infra/aws/keep_running.sh e42-cool6 6 \
#     "infra/aws/jobs/e42_cool6.sh m490d e42 0.01" claude/tree-05b-8ec331 p5.48xlarge \
#     runs/e42/e33n_m490d_e42_muon0.01-trunk_tok1.5e11_seed42/cool6_done.json
# Results: s3://BUCKET/runs/e42/e33n_m490d_e42_muon0.01-trunk_tok1.5e11_seed42/cool6/
export E42_STAGE=cool E42_COOL_TOKENS="${E42_COOL_TOKENS:-6e9}"
export E33N_COOL_NAME=cool6 E33N_COOL_FLOOR=0.01 E33N_COOL_DATA_SEED=2042 E33N_COOL_NOTE="6B, more maths and code"
W="nemotron_cc_hq=0.19,nemotron_cc_dqa=0.12,dclm_edu=0.07,fineweb_edu=0.06,wiki_rewrite=0.05,rqa=0.06"
W="$W,nemotron_cc_math=0.10,math_textbooks=0.05,code_files=0.10"
W="$W,trace_omr=0.065,trace_ot3_math=0.035,trace_ot3_code=0.011,trace_ot3_science=0.006,trace_ln_code=0.020"
W="$W,trace_ln_science=0.002,trace_stem=0.061"
export E33N_COOL_WEIGHTS="$W"
exec bash "$(cd "$(dirname "$0")" && pwd)/e42_trunk.sh" "$@"
