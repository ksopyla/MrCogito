"""Rescore the tool-calling tasks (BFCL simple, irrelevance) from lm-eval sample logs with the current parser.

The generations are kept (`run_lm_eval_suite.py --log_samples` writes `<tag>_samples.jsonl`), so a parser fix is
applied to every model alike without generating again (2026-12-25: Qwen3's tokenizer holds `<tool_call>` as a special
token and its decoded replies lost the tags; evaluation/lm_eval_tasks/tools_code_utils.py parse_tool_call).

    uv run python evaluation/rescore_tool_samples.py Cache/e42/pnew/*_gen_samples.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "lm_eval_tasks"))
import tools_code_utils as tcu  # noqa: E402

SCORERS = {"bfcl_simple_ast": tcu.bfcl_simple_process_results,
           "bfcl_irrelevance": tcu.bfcl_irrelevance_process_results}


def rescore(path: Path) -> dict:
    sums: dict = defaultdict(lambda: defaultdict(float))
    counts: dict = defaultdict(int)
    for line in path.open():
        d = json.loads(line)
        task = d.get("task") or d.get("task_name")
        if task not in SCORERS:
            continue
        reply = (d.get("filtered_resps") or d.get("resps"))[0]
        reply = reply[0] if isinstance(reply, list) else reply
        for k, v in SCORERS[task](d["doc"], [reply]).items():
            sums[task][k] += v
        counts[task] += 1
    return {t: {k: round(100 * v / counts[t], 2) for k, v in m.items()} | {"n": counts[t]} for t, m in sums.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("samples", nargs="+", type=Path)
    p.add_argument("--out", type=Path, help="write {file: {task: {metric: %}}} as JSON")
    a = p.parse_args()
    res = {}
    for f in a.samples:
        res[f.name] = rescore(f)
        for t, m in res[f.name].items():
            print(f"{f.name:45s} {t:18s} " + "  ".join(f"{k} {v}" for k, v in m.items()))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
