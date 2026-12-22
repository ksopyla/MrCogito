#!/usr/bin/env bash
# The comparison tier for ONE model, one command: the few-shot checks that 2026 small-model cards report
# (evaluation/run_lm_eval_suite.py --tier fewshot; the protocol of every task is in evaluation/compare_tier.py).
#
#   scripts/compare_tier.sh <model> [checkpoint] [more arguments for run_lm_eval_suite.py]
#
#   <model>       a key of evaluation/reference_models.yaml: its precision, context, start of input and Python
#                 environment come from that file
#   [checkpoint]  for one of ours: the local checkpoint folder
#   more          e.g. --limit 20 (smoke), --tasks mmlu,gsm8k@4, --out_dir DIR, --store FILE, --device cpu,
#                 --allow_code_exec (HumanEval and MBPP run the programs the model writes: skipped without it)
#
#   scripts/compare_tier.sh smollm2-135m --limit 20
#   scripts/compare_tier.sh concept-tree-140m-66.1bt Cache/release/checkpoint
#   PY_TRANSFORMERS5=~/venvs/tf5/bin/python scripts/compare_tier.sh qwen3.5-0.8b-base
#
# The model's environment decides the interpreter: `default` is this checkout's .venv plus the three packages MATH's
# scoring needs (added for the run only, the environment itself is not changed); `transformers5` is the interpreter
# in PY_TRANSFORMERS5 (how to create it: `envs` in evaluation/reference_models.yaml).
# Then: python evaluation/compare_table.py   prints the comparison, the reproduced-against-published check, the cost.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false
[[ $# -ge 1 ]] || { sed -n '2,18p' "$0"; exit 2; }
MODEL=$1; shift
ARGS=(--tier fewshot --model "$MODEL")
if [[ $# -gt 0 && $1 != --* ]]; then ARGS+=(--checkpoint "$1"); shift; fi
ARGS+=("$@")
ENV_NAME=$(.venv/bin/python -c "import sys; sys.path.insert(0, '.')
from evaluation import reference_models as r
print(r.get_model(sys.argv[1])['env'])" "$MODEL")
case $ENV_NAME in
  default)
    exec uv run --no-sync --with sympy --with math-verify --with 'antlr4-python3-runtime==4.11.*' \
        python evaluation/run_lm_eval_suite.py "${ARGS[@]}" ;;
  transformers5)
    : "${PY_TRANSFORMERS5:?$MODEL needs the transformers-5 environment: set PY_TRANSFORMERS5 to its python (see envs in evaluation/reference_models.yaml)}"
    exec "$PY_TRANSFORMERS5" evaluation/run_lm_eval_suite.py "${ARGS[@]}" ;;
  *) echo "unknown environment '$ENV_NAME' for $MODEL" >&2; exit 2 ;;
esac
