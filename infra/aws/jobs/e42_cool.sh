#!/bin/bash
# E42 cool-down (author 2026-12-23: "Yes, plan it"; docs/experiments_specs/ahead/E42_concept_tree_05b.md): after the
# 80B trunk, 3B tokens of the trunk's own rows of 4,096 that it never read (from its data cursor), the learning rate
# from the peak to a tenth (3 % warm-up, then 1-sqrt), from the trunk's final weights; the trunk job's settings
# otherwise (infra/aws/jobs/e42_trunk.sh with E42_STAGE=cool). A launch.sh job cannot pass environment variables to
# the node, hence this wrapper.
# Usage (launch.sh JOB words): infra/aws/jobs/e42_cool.sh SIZE ARM MUON_PEAK [TOKENS]  (the trunk's own words)
#   MC_SPOT=1 MC_EFA=1 MC_NODES=2 MC_BUDGET_USD=4000 MC_SPEND_NAME_PREFIX=e42 bash infra/aws/keep_running.sh e42-cool 4 \
#     "infra/aws/jobs/e42_cool.sh m490d e42 0.01" claude/tree-05b-8ec331 p5.48xlarge \
#     runs/e42/e33n_m490d_e42_muon0.01-trunk_tok1.5e11_seed42/cool_done.json
# Results: s3://BUCKET/runs/e42/e33n_m490d_e42_muon0.01-trunk_tok1.5e11_seed42/cool/
export E42_STAGE=cool
exec bash "$(cd "$(dirname "$0")" && pwd)/e42_trunk.sh" "$@"
