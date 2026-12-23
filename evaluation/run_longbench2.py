#!/usr/bin/env python
"""LongBench v2 by length bucket, for one of our checkpoints or a model of `evaluation/reference_models.yaml`.

LongBench v2 (Bai et al. 2024; the harness's `longbench2` tasks, dataset `recursal/longbench-v2`): 503 four-choice
questions, each about one long text (20 kinds: papers, legal and financial filings, novels, dialogue histories,
code repositories, tables ...). 0-shot; the letters A–D are scored by likelihood after "Answer:"; a blind guesser
scores 25 %. The harness's prompt and scoring, unchanged.

Reported by the length of the text, estimated as characters / 4.2 so the buckets are the same for every tokenizer:

| bucket      | estimated tokens      | questions |
|-------------|-----------------------|----------:|
| under_32k   | below 32,000          |       124 |
| 32k_128k    | 32,000 – 128,000      |       187 |
| 128k_512k   | 128,000 – 512,000     |       148 |
| 512k_1m     | 512,000 – 1,000,000   |        22 |
| 1m_2m       | 1,000,000 – 2,000,000 |        15 |
| over_2m     | 2,000,000 and more    |         7 |

What each model reads (`evaluation/lm_eval_tail.py`): ours reads the whole text (one forward to 262,144 tokens, past
it window by window with the model card's two switches). A model with a smaller window reads the END of the prompt:
the last part of the text, then the question, the choices and "Answer:" (its start-of-text token stays first, the
instruction line and the start of the text go). Every item's record says how many tokens the prompt has, how many
were read and how many were cut.

    python evaluation/run_longbench2.py --model concept-tree-140m-66.1bt --checkpoint CKPT --buckets under_32k
    python evaluation/run_longbench2.py --model qwen3-0.6b-base                      # all buckets, its last 32,768 tokens
    python evaluation/run_longbench2.py --model ... --budget_min 45                  # stop starting work after 45 min
    python evaluation/run_longbench2.py --model ... --count                          # CPU: the buckets' sizes

A text that fails (out of memory) is recorded in `longbench2_failed.jsonl` and the run goes on with the next.
Resumable: every scored item is appended to `<out_dir>/<model>/longbench2_items.jsonl`; a rerun scores only what is
missing (shortest texts first, `--chunk` items per harness call; `--longest_first` to measure a bucket's cost on its
longest texts before queueing it). Rows go to the results store per bucket: a bucket that is not complete is
written with the number of items scored in `limit`, so the table marks it as a subsample.

Every scored item is stamped with the UTC time and the code version (short commit) that scored it. A row is dated
by its latest text, not by the run that rewrote it, and its note names the code versions its texts were read on
(two versions of the same model code can differ within bf16 rounding). `--rows_only` rebuilds the rows from the
saved items on a CPU, with no model.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

sys.path.append(str(Path(__file__).resolve().parents[1]))

CHARS_PER_TOKEN = 4.2
BUCKETS = [("under_32k", 0, 32_000), ("32k_128k", 32_000, 128_000), ("128k_512k", 128_000, 512_000),
           ("512k_1m", 512_000, 1_000_000), ("1m_2m", 1_000_000, 2_000_000), ("over_2m", 2_000_000, None)]
BUCKET_LABELS = {"under_32k": "under 32k tokens", "32k_128k": "32k–128k tokens", "128k_512k": "128k–512k tokens",
                 "512k_1m": "512k–1M tokens", "1m_2m": "1M–2M tokens", "over_2m": "past 2M tokens"}
HARNESS_GROUP = "longbench2"
# Our models compile their attention once per text length (static shapes) and keep at most MC_DYNAMO_CACHE_LIMIT
# compiled versions (128 by default, set in nn/perceiver_ar_lm.py). Past that the compiler stops and the attention
# falls back to a dense path that asks for hundreds of GiB: on 2026-12-22 the 129th text of one process failed that
# way, and the 57 after it. Every LongBench text has its own length, so the runner asks for room for all of them.
COMPILED_LENGTHS = 4096
NO_LIMIT = 1 << 30          # ours: a window no text reaches


def bucket_of(chars: int) -> str:
    est = chars / CHARS_PER_TOKEN
    for name, lo, hi in BUCKETS:
        if est >= lo and (hi is None or est < hi):
            return name
    raise ValueError(chars)


def task_key(bucket: str) -> str:
    return f"longbench2_{bucket}"


def leaf_tasks(group: str = HARNESS_GROUP, task_manager=None) -> dict:
    """{task name: task object} of the harness group."""
    from lm_eval.tasks import TaskManager, get_task_dict

    out = {}

    def walk(d):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v)
            else:
                out[v.config.task] = v

    walk(get_task_dict([group], task_manager or TaskManager()))
    return out


def list_items(tasks: dict) -> list[dict]:
    """Every question as {task, index (its place among the task's documents), id, chars, bucket}."""
    items = []
    for name in sorted(tasks):
        for i, doc in enumerate(tasks[name].eval_docs):
            chars = len(doc["context"])
            items.append({"task": name, "index": i, "id": str(doc.get("_id", f"{name}:{i}")), "chars": chars,
                          "bucket": bucket_of(chars)})
    return items


def load_done(path: Path) -> dict:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["task"], int(r["index"]))] = r
    return done


def code_version() -> str:
    """Short commit of the checkout that scores, or "" outside a git checkout."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parent,
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _first(x):
    while isinstance(x, (list, tuple)) and x:
        x = x[0]
    return x


def _free_gpu() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def score_chunk(lm, chunk: list[dict], *, evaluate, task_manager, seed: int = 1234) -> list[dict]:
    """Score `chunk` (items of `list_items`) in one harness call; returns their records."""
    by_task: dict = {}
    for it in chunk:
        by_task.setdefault(it["task"], []).append(it)
    for its in by_task.values():
        its.sort(key=lambda it: it["index"])
    lm.start_records()
    res = evaluate(model=lm, tasks=sorted(by_task), task_manager=task_manager, num_fewshot=0,
                   samples={t: [it["index"] for it in its] for t, its in by_task.items()},
                   random_seed=seed, numpy_random_seed=seed, torch_random_seed=seed, fewshot_random_seed=seed,
                   log_samples=True, bootstrap_iters=0)
    out = []
    for task, rows in (res.get("samples") or {}).items():
        its = by_task[task]
        rows = sorted(rows, key=lambda r: r["doc_id"])
        if len(rows) != len(its):
            raise RuntimeError(f"{task}: {len(rows)} results for {len(its)} items")
        # the harness numbers the chosen documents either by their own place or 0, 1, 2 ... in that order
        by_index = {it["index"]: it for it in its}
        own = all(r["doc_id"] in by_index for r in rows) and len({r["doc_id"] for r in rows}) == len(rows)
        for pos, r in enumerate(rows):
            it = by_index[r["doc_id"]] if own else its[pos]
            doc = r.get("doc") or {}
            if str(doc.get("_id", it["id"])) != it["id"]:
                raise RuntimeError(f"{task}: result {r['doc_id']} is document {doc.get('_id')}, expected {it['id']}")
            lls = [_first(x) for x in (r.get("filtered_resps") or [])]
            prompt = _first(_first(r.get("arguments")))
            rec = dict(it)
            rec.update(lm.texts.get(hash(prompt), {}) if isinstance(prompt, str) else {})
            rec.update(acc=float(r["acc"]), answer=doc.get("answer"),
                       pred="ABCD"[max(range(len(lls)), key=lambda j: lls[j])] if len(lls) == 4 else None,
                       difficulty=doc.get("difficulty"), length_label=doc.get("length"), domain=doc.get("domain"))
            out.append(rec)
    return out


def bucket_rows(model: str, precision: str, harness: str, items: list[dict], done: dict, window: Optional[int],
                kept: Optional[dict] = None) -> list[dict]:
    """One results-store row per bucket that has scored items, and one for the whole set when it is complete.

    A row's date is the day its latest text was scored (the items' `utc` stamps). Items scored before they were
    stamped: the row keeps the date of its earlier row in `kept` (task -> row) while it has the same number of
    items, else today's. The note names the code versions of the items (`code` stamps), "unrecorded" for items
    without one, and nothing when no item has one."""
    rows = []
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    groups = [(b, [it for it in items if it["bucket"] == b]) for b, _, _ in BUCKETS] + [("all", items)]
    for b, its in groups:
        recs = [done[(it["task"], it["index"])] for it in its if (it["task"], it["index"]) in done]
        if not recs or (b == "all" and len(recs) < len(its)):
            continue
        n, acc = len(recs), sum(r["acc"] for r in recs) / len(recs)
        cut = sum(1 for r in recs if r.get("cut"))
        read = "the whole text read" if window is None else f"the last {window:,} tokens of the prompt read"
        secs = [r["seconds"] for r in recs if r.get("seconds") is not None]
        note = [f"{cut} of {n} texts cut"] if cut else []
        if n < len(its):
            note.append(f"{n} of {len(its)} questions scored")
        codes = sorted({r.get("code") or "unrecorded" for r in recs})
        if codes != ["unrecorded"]:
            note.append("code " + ", ".join(codes))
        task = "longbench2" if b == "all" else task_key(b)
        stamps = [r["utc"] for r in recs if r.get("utc")]
        before = (kept or {}).get(task) or {}
        date = max(stamps)[:10] if stamps else before.get("date") if str(before.get("n")) == str(n) else today
        rows.append({
            "model": model, "task": task, "shots": 0,
            "limit": "" if n == len(its) else n,
            "protocol": f"0-shot, likelihood of A-D, {read}, texts of ~{BUCKET_LABELS.get(b, 'any length')} "
                        f"(characters / {CHARS_PER_TOKEN})",
            "metric": "acc,none", "value": round(100 * acc, 3),
            "stderr": round(100 * math.sqrt(acc * (1 - acc) / n), 3), "n": n, "guess": 25.0, "harness": harness,
            "precision": precision, "date": date or today,
            "minutes": round(sum(secs) / 60, 1) if secs and b != "all" else "", "note": "; ".join(note),
        })
    return rows


def run(lm, model: str, precision: str, *, out_dir: Path, store: Optional[Path], buckets: list[str],
        window: Optional[int], budget_min: Optional[float] = None, chunk: int = 16, limit: Optional[int] = None,
        max_est_tokens: Optional[int] = None, longest_first: bool = False, evaluate=None, task_manager=None,
        group: str = HARNESS_GROUP, log=print) -> list[dict]:
    import lm_eval
    from lm_eval.tasks import TaskManager

    from evaluation import results_store

    evaluate = evaluate or lm_eval.simple_evaluate
    task_manager = task_manager or TaskManager()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items_path = out_dir / "longbench2_items.jsonl"
    items = list_items(leaf_tasks(group, task_manager))
    done = load_done(items_path)
    todo = [it for it in items if it["bucket"] in buckets and (it["task"], it["index"]) not in done]
    if max_est_tokens:
        skipped = [it for it in todo if it["chars"] / CHARS_PER_TOKEN > max_est_tokens]
        todo = [it for it in todo if it["chars"] / CHARS_PER_TOKEN <= max_est_tokens]
        if skipped:
            log(f"{len(skipped)} texts past ~{max_est_tokens:,} tokens left out (--max_est_tokens)")
    todo.sort(key=lambda it: (it["chars"], it["task"], it["index"]), reverse=longest_first)
    if limit:
        todo = todo[:limit]
    log(f"{model}: {len(todo)} questions to score in {buckets} ({len(done)} done before)")
    t0, failed, code = time.time(), [], code_version()
    for a in range(0, len(todo), chunk):
        if budget_min and (time.time() - t0) / 60 > budget_min:
            log(f"time budget of {budget_min:g} min used: {len(todo) - a} questions left for the next run")
            break
        part = todo[a:a + chunk]
        t1 = time.time()
        try:
            recs = score_chunk(lm, part, evaluate=evaluate, task_manager=task_manager)
        except Exception as e:          # one text that does not fit must not cost the others: one by one
            log(f"chunk failed ({type(e).__name__}: {str(e)[:200]}); scoring its {len(part)} texts one by one")
            recs = []
            for it in part:
                _free_gpu()
                try:
                    recs += score_chunk(lm, [it], evaluate=evaluate, task_manager=task_manager)
                except Exception as e1:
                    failed.append({**it, "error": f"{type(e1).__name__}: {str(e1)[:300]}"})
                    log(f"{it['task']} #{it['index']} (~{it['chars'] / CHARS_PER_TOKEN:,.0f} tokens) FAILED: "
                        f"{type(e1).__name__}: {str(e1)[:200]}")
            _free_gpu()
            if not recs:
                continue
        stamp = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **({"code": code} if code else {})}
        with items_path.open("a") as f:
            for r in recs:
                r.update(stamp)
                done[(r["task"], r["index"])] = r
                f.write(json.dumps(r, default=str) + "\n")
        longest = max(recs, key=lambda r: r.get("tokens") or 0)
        log(f"[{datetime.now(timezone.utc):%H:%M:%SZ}] {a + len(part)}/{len(todo)}: {len(recs)} scored in "
            f"{time.time() - t1:.0f} s, correct {sum(r['acc'] for r in recs):.0f}; longest prompt "
            f"{longest.get('tokens') or 0:,} tokens ({longest.get('read') or 0:,} read) in "
            f"{longest.get('seconds')} s, peak {longest.get('gpu_gb', '?')} GB")
    if failed:
        with (out_dir / "longbench2_failed.jsonl").open("a") as f:
            for it in failed:
                f.write(json.dumps(it, default=str) + "\n")
    harness = f"lm-eval {lm_eval.__version__}"
    done = load_done(items_path)        # another job of the same model may have scored other buckets meanwhile
    kept = {}
    if (out_dir / "longbench2.json").exists():          # the rows of the run before: their dates (see bucket_rows)
        kept = {r["task"]: r for r in json.loads((out_dir / "longbench2.json").read_text()).get("rows", [])}
    rows = bucket_rows(model, precision, harness, items, done, window, kept)
    (out_dir / "longbench2.json").write_text(json.dumps({
        "model": model, "harness_task": group, "resumable": True, "rows": rows, "window": window,
        "items_scored": len(done), "items_total": len(items), "failed_this_run": len(failed),
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }, indent=1))
    if store and rows:
        results_store.upsert(Path(store), rows, supersede=True)
    for r in rows:
        log(f"{r['task']}: {r['value']:.1f} ± {r['stderr']:.1f} % on {r['n']} questions (guess 25)"
            + (f"; {r['note']}" if r["note"] else ""))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a name of evaluation/reference_models.yaml")
    ap.add_argument("--checkpoint", default=None, help="one of ours: its checkpoint folder")
    ap.add_argument("--buckets", default=",".join(b for b, _, _ in BUCKETS))
    ap.add_argument("--window", type=int, default=0,
                    help="tokens an outside model reads (default: its context limit in the list); written into the row")
    ap.add_argument("--max_est_tokens", type=int, default=0, help="leave out texts estimated longer than this")
    ap.add_argument("--budget_min", type=float, default=0, help="start no new chunk after this many minutes")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="smoke tests: only this many questions (shortest first)")
    ap.add_argument("--longest_first", action="store_true",
                    help="score the longest texts first (to measure memory and time before queueing a bucket)")
    ap.add_argument("--out_dir", default="Cache/compare_tier")
    ap.add_argument("--store", default="")
    ap.add_argument("--models_file", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--attn_backend", default="flex", help="ours: flex on a GPU (long texts), sdpa on CPU")
    ap.add_argument("--use_hf_token", action="store_true")
    ap.add_argument("--count", action="store_true", help="CPU: print the buckets' sizes and stop")
    ap.add_argument("--rows_only", action="store_true",
                    help="CPU, no model: rebuild the rows (result file and store) from the saved items and stop")
    a = ap.parse_args(argv)
    import os

    os.environ.setdefault("MC_DYNAMO_CACHE_LIMIT", str(COMPILED_LENGTHS))     # read when the model first attends

    from evaluation import reference_models, results_store

    reference_models.anonymous_hub(a.use_hf_token)
    if a.count:
        items = list_items(leaf_tasks())
        for b, _, _ in BUCKETS:
            print(f"{b}: {sum(it['bucket'] == b for it in items)}")
        print(f"all: {len(items)}")
        return 0
    from evaluation import lm_eval_tail

    models_file = Path(a.models_file) if a.models_file else reference_models.DEFAULT_LIST
    try:
        entry = reference_models.get_model(a.model, models_file)
    except KeyError:
        if not a.checkpoint:
            raise
        # a checkpoint of ours that is not in the list (a new run): scored like the listed ones
        entry = {"name": a.model, "loader": "perceiver_ar", "precision": "bfloat16", "start": "tokenizer_default",
                 "env": "default", "context": NO_LIMIT}
    ours = entry.get("loader") == "perceiver_ar"
    window = None if ours else int(a.window or entry["context"])
    if a.rows_only:
        run(None, a.model, entry["precision"], out_dir=Path(a.out_dir) / a.model,
            store=Path(a.store) if a.store else results_store.DEFAULT_STORE, buckets=[], window=window)
        return 0
    try:
        lm = reference_models.build_lm(
            entry, checkpoint=a.checkpoint, device=a.device, batch_size=1, max_length=window or NO_LIMIT,
            attn_backend=a.attn_backend, use_hf_token=a.use_hf_token, models_file=models_file,
            cls=lm_eval_tail.perceiver_tail_class() if ours else lm_eval_tail.HFTailLM)
    except reference_models.ModelSkipped as e:
        print(e)
        return 3
    run(lm, a.model, entry["precision"], out_dir=Path(a.out_dir) / a.model,
        store=Path(a.store) if a.store else results_store.DEFAULT_STORE,
        buckets=[b for b in a.buckets.split(",") if b], window=window, budget_min=a.budget_min or None,
        chunk=a.chunk, limit=a.limit or None, max_est_tokens=a.max_est_tokens or None,
        longest_first=a.longest_first)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
