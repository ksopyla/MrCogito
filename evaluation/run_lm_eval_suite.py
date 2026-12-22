#!/usr/bin/env python
"""Run the small-LM reasoning suite (lm-evaluation-harness) on a Perceiver AR checkpoint or on a
Hugging Face reference model, and write one compact summary row next to the full harness JSON.

The suite is the zero-shot, loglikelihood-scored set that SmolLM2 / Qwen / Pythia model cards
report, so our numbers are directly comparable at equal harness version:

    core : hellaswag arc_easy arc_challenge piqa winogrande openbookqa boolq social_iqa
           commonsense_qa lambada_openai wikitext          (~10 min for a 125M model on one 3090)
    full : core + mmlu (0-shot) + sciq + copa                (+ ~30 min)
    leaderboard : blimp arc_easy wikitext, scored as the Tiny-ML Leaderboard does (BLiMP acc over 67 sets,
           ARC-Easy acc, WikiText-2 byte perplexity; evaluation/tiny_ml_board.py turns them into its score)
    fewshot : the comparison tier (2026-12-22): the few-shot checks that 2026 small-model cards report, each with
           the harness's own prompt, examples, answer length and scoring, one harness call per task:

           | task      | harness task        | shots | scored by  | answer length | metric                    | guess |
           |-----------|---------------------|------:|------------|--------------:|---------------------------|------:|
           | mmlu      | mmlu                |     5 | likelihood | one letter    | acc                       |  25 % |
           | gpqa      | gpqa_main_n_shot    |     5 | likelihood | one letter    | acc (gated dataset)       |  25 % |
           | gpqa_diamond | gpqa_diamond_n_shot |  5 | likelihood | one letter    | acc (gated dataset)       |  25 % |
           | bbh       | bbh_fewshot         |     3 | generation | 256 tokens    | exact_match, reply stripped | 26.1 % |
           | bbh_cot   | bbh_cot_fewshot     |     3 | generation | 1,024 tokens  | exact_match, "the answer is X" | 26.1 % |
           | triviaqa  | triviaqa            |     5 | generation | 256 tokens    | exact_match (any alias)   |   0 % |
           | gsm8k     | gsm8k_cot           |     8 | generation | 256 tokens    | exact_match, "The answer is N." | 0 % |
           | math      | minerva_math        |     4 | generation | 256 tokens    | exact_match (sympy-equal) |   0 % |
           | humaneval | humaneval           |     0 | generation | 1,024 tokens  | pass@1 (its tests run)    |   0 % |
           | mbpp      | mbpp                |     3 | generation | 256 tokens    | pass@1 (its tests run)    |   0 % |
           | mmlu_pro  | mmlu_pro            |     5 | generation | 2,048 tokens  | exact_match, "answer is (X)" | 11.1 % |

           Greedy decoding; the answer length is the task's own (256 is the harness's default where a task names
           none), never a hand-set cap. Each task gets the input length its longest prompt needs (the adapter's
           default of 2,048 cuts few-shot prompts), a model with a smaller window reads the end of the prompt, and
           the number of cut prompts is written beside the result. HumanEval and MBPP execute generated code: only
           with `--allow_code_exec` (skipped with a message without it), only as the harness does
           (`HF_ALLOW_CODE_EVAL=1` for that task alone), in a throwaway folder that is also HOME, with credentials
           taken out of the environment, the harness's 3 s timeout, never as root. That is not real isolation: run
           it on a machine without secrets worth taking. GPQA is skipped with a message while its dataset is gated and
           the run has no token. `--tasks gsm8k@4,hellaswag@10` runs a task with another number of examples (the
           protocols some cards use). The protocol of every task, with its reasons, is in
           `evaluation/compare_tier.py`; results go to the results store (`evaluation/results_store.py`), one row
           per number, and `evaluation/compare_table.py` prints the comparison.

Usage (GPU server, from the repo root):
    uv run python evaluation/run_lm_eval_suite.py --checkpoint Cache/Training/<run>/final --tag e18_stageA
    uv run python evaluation/run_lm_eval_suite.py --hf_model HuggingFaceTB/SmolLM2-135M --tag ref_smollm2_135m
    uv run python evaluation/run_lm_eval_suite.py --checkpoint <ck> --tag t --tier full --limit 200   # smoke
    # the comparison tier: a model of evaluation/reference_models.yaml (its precision, context, start of input and
    # environment come from there), or one of ours with its checkpoint folder
    uv run python evaluation/run_lm_eval_suite.py --tier fewshot --model qwen3-0.6b-base
    uv run python evaluation/run_lm_eval_suite.py --tier fewshot --model concept-tree-140m-66.1bt --checkpoint <ck>
    uv run python evaluation/run_lm_eval_suite.py --tier fewshot --model smollm2-135m --limit 20   # smoke
    scripts/compare_tier.sh <model> [checkpoint]            # the same with the packages MATH's scoring needs

Outputs:
    <out_dir>/<tag>.json          full `lm_eval.simple_evaluate` result (results, versions, configs)
    <out_dir>/summary.csv         one row per (tag): main metric per task + suite average (appended)
    fewshot tier: <out_dir>/<tag>/<task>.json and <task>_replies.jsonl (every item's reply and score), and rows in
    the results store (--store; default docs/2_Experiments_Registry/results/evaluations/comparison_tier/results.csv)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

CORE_TASKS = [
    "hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "openbookqa", "boolq",
    "social_iqa", "commonsense_qa", "lambada_openai", "wikitext",
]
FULL_EXTRA = ["mmlu", "sciq", "copa"]
LEADERBOARD_TASKS = ["blimp", "arc_easy", "wikitext"]
# The Tiny-ML Leaderboard's metrics (acc on ARC-Easy, not the model cards' acc_norm; byte perplexity on WikiText-2)
LEADERBOARD_METRIC = {"blimp": "acc", "arc_easy": "acc", "wikitext": "byte_perplexity"}

# Task yamls that override built-in harness tasks of the same name (later include paths win in
# `TaskManager`). Currently: `social_iqa` read from the Hub's parquet branch because datasets>=4
# refuses the dataset's loading script.
TASK_OVERRIDES_DIR = Path(__file__).resolve().parent / "lm_eval_tasks"

# Metric reported per task in the summary row (the one the model cards quote).
MAIN_METRIC = {
    "hellaswag": "acc_norm", "arc_easy": "acc_norm", "arc_challenge": "acc_norm", "piqa": "acc_norm",
    "winogrande": "acc", "openbookqa": "acc_norm", "boolq": "acc", "social_iqa": "acc",
    "commonsense_qa": "acc", "lambada_openai": "acc", "wikitext": "word_perplexity",
    "mmlu": "acc", "sciq": "acc_norm", "copa": "acc",
}
# Tasks averaged into `avg_acc` (accuracy-like only; perplexities are reported but not averaged).
ACC_TASKS = [t for t in CORE_TASKS + FULL_EXTRA if MAIN_METRIC[t] != "word_perplexity"]


def _tasks_for(tier: str, override: str | None) -> list[str]:
    if override:
        return [t.strip() for t in override.split(",") if t.strip()]
    if tier == "leaderboard":
        return list(LEADERBOARD_TASKS)
    return CORE_TASKS + (FULL_EXTRA if tier == "full" else [])


def _metric(results: dict, task: str, name: str):
    r = results.get(task, {})
    for k, v in r.items():
        if k.split(",")[0] == name and isinstance(v, (int, float)):
            return float(v)
    return None


def _stderr(results: dict, task: str, name: str):
    r = results.get(task, {})
    for k, v in r.items():
        if k.split(",")[0] == f"{name}_stderr" and isinstance(v, (int, float)):
            return float(v)
    return None


def summarize(results: dict, tasks: list[str], metrics: dict | None = None) -> dict:
    row: dict = {}
    accs = []
    for t in tasks:
        m = (metrics or MAIN_METRIC).get(t, "acc")
        v = _metric(results, t, m)
        row[f"{t}/{m}"] = v
        se = _stderr(results, t, m)
        if se is not None:
            row[f"{t}/{m}_stderr"] = se
        if v is not None and t in ACC_TASKS and not m.endswith("perplexity"):
            accs.append(v)
    row["avg_acc"] = sum(accs) / len(accs) if accs else None
    row["n_acc_tasks"] = len(accs)
    return row


def run_fewshot_tier(args) -> int:
    """`--tier fewshot`: one model through the comparison tier (evaluation/compare_tier.py)."""
    from evaluation import compare_tier, reference_models, results_store

    if args.model:
        entry = reference_models.get_model(args.model, args.models_file)
        if entry["kind"] != "base":
            raise SystemExit(f"{args.model}: a {entry['kind']} model; this tier scores base models")
        try:
            lm = reference_models.build_lm(
                entry, checkpoint=args.checkpoint, device=args.device, batch_size=args.batch_size,
                max_length=args.max_length, attn_backend=args.attn_backend, use_hf_token=args.use_hf_token,
                dtype=args.dtype, models_file=args.models_file)
        except reference_models.ModelSkipped as e:
            print(e)
            return 3
        info = compare_tier.ModelInfo(args.model, args.dtype or entry["precision"], int(entry["context"]))
    else:
        lm, _, _ = build_model(args)
        own = None
        if not args.checkpoint:                                        # a Hub model's own window, from its config
            lm._max_length = None
            own = int(lm.max_length)
        info = compare_tier.ModelInfo(args.tag, "bfloat16" if args.checkpoint else (args.dtype or "bfloat16"), own)
    tag = args.tag or args.model
    rows = compare_tier.run_tier(
        lm, info, compare_tier.tier_tasks(args.tasks), out_dir=Path(args.out_dir) / tag,
        store=args.store or results_store.DEFAULT_STORE, limit=args.limit, seed=args.seed,
        batch_size=args.batch_size, gen_batch=args.gen_batch, use_hf_token=args.use_hf_token,
        allow_code_exec=args.allow_code_exec, redo=args.redo)
    print(f"{tag}: {len(rows)} rows written; table: python evaluation/compare_table.py")
    return 0


def build_model(args):
    import lm_eval

    if args.checkpoint:
        import evaluation.lm_eval_perceiver_ar as adapter  # registers "perceiver_ar"

        return adapter.PerceiverARLMEval(
            pretrained=args.checkpoint,
            tokenizer=args.tokenizer,
            attn_backend=args.attn_backend,
            max_length=args.max_length,
            batch_size=args.batch_size,
            device=args.device,
        ), "perceiver_ar", args.checkpoint
    from lm_eval.models.huggingface import HFLM

    return HFLM(
        pretrained=args.hf_model,
        tokenizer=args.tokenizer,
        max_length=args.max_length,
        batch_size=args.batch_size,
        device=args.device,
        dtype=args.dtype or ("bfloat16" if args.device.startswith("cuda") else "float32"),
        trust_remote_code=True,
    ), "hf", args.hf_model


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", help="Perceiver AR checkpoint dir (config.json + weights)")
    p.add_argument("--hf_model", help="Hugging Face causal LM id/path for a reference row")
    p.add_argument("--model", help="fewshot tier: a model of evaluation/reference_models.yaml (its precision, context, "
                                   "start of input and environment come from there); one of ours also takes "
                                   "--checkpoint, its local folder")
    p.add_argument("--tag", default=None, help="row label / output stem, e.g. e18_stageA_ck9030 (default: --model)")
    p.add_argument("--tier", choices=["core", "full", "leaderboard", "fewshot"], default="core")
    p.add_argument("--tasks", default=None, help="comma list overriding the tier (fewshot: task or task@shots)")
    p.add_argument("--store", default=None, help="fewshot tier: the results store (CSV) the rows go to")
    p.add_argument("--models_file", default=None, help="fewshot tier: another list than evaluation/reference_models.yaml")
    p.add_argument("--gen_batch", type=int, default=None,
                   help="fewshot tier: batch for the generation tasks (default: the harness probes at the task's length)")
    p.add_argument("--redo", action="store_true", help="fewshot tier: run tasks again that have a result file")
    p.add_argument("--allow_code_exec", action="store_true",
                   help="fewshot tier: run HumanEval and MBPP, whose scoring executes the programs the model writes "
                        "(in a throwaway folder, without credentials in the environment, never as root). Without "
                        "this flag both are skipped with a message")
    p.add_argument("--use_hf_token", action="store_true",
                   help="send this machine's Hugging Face token (gated datasets and models). Default: anonymous, "
                        "because a stored token that has expired makes even public downloads fail")
    p.add_argument("--num_fewshot", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="examples per task (smoke tests)")
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--batch_size", default="auto",
                   help="int, or 'auto' (harness probes the largest batch that fits per request "
                        "type: short multiple-choice rows vs 2048-token rolling windows)")
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--attn_backend", default="sdpa", help="perceiver_ar only: sdpa (default) | flex")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default=None, choices=["bfloat16", "float16", "float32"],
                   help="hf models only (default bf16 on CUDA). Use float32 for fp16-trained models: Pythia-160M scores "
                        "ARC-Easy 37.5 %% in bf16 vs 43.6 %% in fp32 (EleutherAI publish 43.5 %%), 2026-11-18")
    p.add_argument("--out_dir", default="Cache/Evaluation_reports/lm_eval")
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args(argv)
    if args.model and args.tier != "fewshot":
        p.error("--model is for --tier fewshot")
    if args.model and args.hf_model:
        p.error("--model and --hf_model both name the model: give one")
    if not (args.model or args.checkpoint or args.hf_model) or (args.checkpoint and args.hf_model):
        p.error("give one of --model, --checkpoint, --hf_model")
    if not (args.tag or args.model):
        p.error("--tag is required")
    if args.tier == "fewshot":
        from evaluation import reference_models

        args.models_file = Path(args.models_file) if args.models_file else reference_models.DEFAULT_LIST
        reference_models.anonymous_hub(args.use_hf_token)      # before the first Hub import

    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        args.device = "cpu"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    tasks = _tasks_for(args.tier, args.tasks)
    try:
        args.batch_size = int(args.batch_size)
    except ValueError:
        pass  # "auto" / "auto:N"

    if args.tier == "fewshot":
        return run_fewshot_tier(args)

    import lm_eval
    from lm_eval.tasks import TaskManager

    t0 = time.time()
    lm, model_kind, model_ref = build_model(args)
    res = lm_eval.simple_evaluate(
        model=lm,
        tasks=tasks,
        task_manager=TaskManager(include_path=str(TASK_OVERRIDES_DIR)),
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        random_seed=args.seed,
        numpy_random_seed=args.seed,
        torch_random_seed=args.seed,
        fewshot_random_seed=args.seed,
        log_samples=False,
    )
    elapsed = time.time() - t0
    if res is None:  # non-zero rank in a distributed harness run
        return 0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "tag": args.tag, "model_kind": model_kind, "model": model_ref, "tasks": tasks,
        "num_fewshot": args.num_fewshot, "limit": args.limit, "max_length": args.max_length,
        "elapsed_s": elapsed, "results": res["results"], "versions": res.get("versions"),
        "n_samples": res.get("n-samples"), "lm_eval_config": res.get("config"),
    }
    (out_dir / f"{args.tag}.json").write_text(json.dumps(payload, indent=2, default=str))

    metrics = LEADERBOARD_METRIC if args.tier == "leaderboard" else MAIN_METRIC
    row = {"tag": args.tag, "model": model_ref, "num_fewshot": args.num_fewshot,
           "limit": args.limit if args.limit else "", **summarize(res["results"], tasks, metrics)}
    if args.tier == "leaderboard":
        from evaluation.tiny_ml_board import from_lm_eval, load_board, score
        n_params = sum(p.numel() for p in lm.model.parameters()) if hasattr(lm, "model") else None
        cand = {**from_lm_eval(str(out_dir / f"{args.tag}.json")), "name": args.tag,
                "params": n_params if n_params else float("nan")}
        me = next(r for r in score(load_board(), cand) if r.get("candidate"))
        board = {k: me.get(k) for k in ("blimp", "arc", "wiki", "params", "wiki_score", "overall", "efficiency",
                                        "rank")}
        payload["tiny_ml_board"] = board
        (out_dir / f"{args.tag}.json").write_text(json.dumps(payload, indent=2, default=str))
        row.update({f"board/{k}": v for k, v in board.items()})
    csv_path = out_dir / "summary.csv"
    existing: list[dict] = []
    if csv_path.exists():
        with csv_path.open() as f:
            existing = list(csv.DictReader(f))
    existing = [r for r in existing if r.get("tag") != args.tag] + [row]
    fields: list[str] = []
    for r in existing:
        for k in r:
            if k not in fields:
                fields.append(k)
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in existing:
            w.writerow(r)

    print(f"\n=== lm-eval suite: {args.tag} ({model_ref}) — {elapsed/60:.1f} min ===")
    for t in tasks:
        m = metrics.get(t, "acc")
        v = row.get(f"{t}/{m}")
        se = row.get(f"{t}/{m}_stderr")
        if v is None:
            print(f"  {t:18s} {m:16s}   n/a")
        elif m.endswith("perplexity"):
            print(f"  {t:18s} {m:16s} {v:8.2f}")
        else:
            print(f"  {t:18s} {m:16s} {100*v:6.2f}" + (f" ± {100*se:.2f}" if se else ""))
    if row["avg_acc"] is not None:
        print(f"  {'avg_acc':18s} ({row['n_acc_tasks']} tasks)      {100*row['avg_acc']:6.2f}")
    if "tiny_ml_board" in payload:
        b = payload["tiny_ml_board"]
        print(f"  Tiny-ML board: overall {b['overall']:.2f}, efficiency {b['efficiency']:.2f}, would rank {b['rank']}"
              f" (board snapshot 2026-11-14, {b['params']} parameters)")
    print(f"  json: {out_dir / (args.tag + '.json')}\n  csv : {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
