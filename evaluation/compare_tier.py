"""The comparison tier: the few-shot checks that 2026 small-model cards report, run one task at a time on one model.

`evaluation/run_lm_eval_suite.py --tier fewshot` calls `run_tier` here. Every task comes from the installed
lm-evaluation-harness (0.4.11) unchanged: its prompt, its few-shot examples, its answer length, its scoring. This
module only decides the order, gives each task the input length it needs, counts cut prompts, saves every reply and
writes one row per result into the results store (`evaluation/results_store.py`).

The tier (`FEWSHOT_TIER`), in the order it runs. "Items" = test questions; "guess" = the score of a blind guesser.

| key       | harness task          | shots | scored by   | answer length | metric                      | guess | items  |
|-----------|-----------------------|------:|-------------|--------------:|-----------------------------|------:|-------:|
| mmlu      | mmlu                  |     5 | likelihood  | one letter    | acc                         |  25 % | 14,042 |
| gpqa      | gpqa_main_n_shot      |     5 | likelihood  | one letter    | acc                         |  25 % |    448 |
| gpqa_diamond | gpqa_diamond_n_shot |    5 | likelihood  | one letter    | acc                         |  25 % |    198 |
| bbh       | bbh_fewshot           |     3 | generation  | 256 tokens    | exact_match, reply stripped | 26.1 % |  6,511 |
| bbh_cot   | bbh_cot_fewshot       |     3 | generation  | 1,024 tokens  | exact_match of "the answer is X" | 26.1 % | 6,511 |
| triviaqa  | triviaqa              |     5 | generation  | 256 tokens    | exact_match (any alias)     |   0 % | 17,944 |
| gsm8k     | gsm8k_cot             |     8 | generation  | 256 tokens    | exact_match, "The answer is"|   0 % |  1,319 |
| math      | minerva_math          |     4 | generation  | 256 tokens    | exact_match (sympy-equal)   |   0 % |  5,000 |
| humaneval | humaneval             |     0 | generation  | 1,024 tokens  | pass@1 (its tests run)      |   0 % |    164 |
| mbpp      | mbpp                  |     3 | generation  | 256 tokens    | pass@1 (its tests run)      |   0 % |    500 |
| mmlu_pro  | mmlu_pro              |     5 | generation  | 2,048 tokens  | exact_match of "answer is (X)" | 11.1 % | 12,032 |

Notes on each protocol (all greedy; the harness's defaults, never a hand-set cap):
- mmlu: 57 subjects, the 5 dev questions of the subject as examples, the four letters scored by likelihood after
  "Answer:"; accuracy weighted by subject size.
- gpqa: the main set (448 questions) and its Diamond subset; examples drawn from the same set (the question itself
  excluded), the choices shuffled with the harness's fixed seed; "(A)".."(D)" scored by likelihood. The dataset is
  gated on the Hub: without a token the tier skips it and says so.
- bbh: 27 BIG-Bench Hard sub-tasks, the harness's 3 fixed examples each, answer only (no reasoning text); a reply
  ends at a blank line or at the next "Q". Guessing: 1 / (number of different answers) per sub-task, 0 for the
  free-form ones, weighted by size (`bbh_guess_rate`): 26.1 %. The harness's task compares the raw reply with the
  answer, and a reply after "A:" starts with a space (" True" against "True"): as shipped it scores a right answer
  wrong (seen 2026-12-22: 0 of 81 with the right answers in the replies). The row here is the exact match after
  stripping the white space around the reply, computed from the saved replies (`stripped_match`); the harness's own
  number is kept as a second row, "bbh (harness, space kept)".
- bbh_cot: the same questions with the 3 worked examples that reason step by step (the protocol the Qwen3 report
  uses for base models); the answer is read after "the answer is", so a reply without that phrase scores 0.
- triviaqa: closed book (rc.nocontext, validation), 5 examples drawn from the training split with the run's seed;
  a reply ends at the first newline, full stop or comma and must equal one of the answer's aliases.
- gsm8k: grade-school maths, the 8 worked examples of Wei et al. 2022 (`gsm8k_cot`); the reply must end with "The
  answer is N." (`strict-match`); the last number in the reply (`flexible-extract`) is stored as a second row.
- math: the Minerva protocol on the 5,000 MATH test problems (7 subjects), its 4 fixed worked examples; the final
  answer must be equal to the reference after normalisation (sympy); `math_verify` is stored as a second row.
  Needs `sympy`, `math_verify` and `antlr4-python3-runtime==4.11` (`uv run --with ...`, see `scripts/compare_tier.sh`).
- humaneval / mbpp: the model completes a Python function (HumanEval: from the signature and docstring, 0-shot; MBPP:
  from a one-line task and three asserts, the harness's 3 fixed examples) and the task's tests are executed.
  Generated code runs only when the run asks for it (`--allow_code_exec`; without it both tasks are skipped with a
  message) and only the way the harness runs it (the `code_eval` metric: one child process per program, 3 s
  timeout, its guard against destructive calls), with `HF_ALLOW_CODE_EVAL=1` set for that task alone, in a
  throwaway working directory that is also HOME and TMPDIR, with credentials removed from the environment, and
  never as root (`code_sandbox`).
- mmlu_pro: 14 subjects, 5 worked examples with reasoning from the validation split, up to 10 options; the model
  writes its reasoning and the letter is read from "answer is (X)". A reply without that phrase scores 0, so a model
  can score below guessing (guessing: the mean of 1 / options, 11.1 %). The task allows 2,048 answer tokens, which makes it the slow one: when card time is short
  it runs on the first N questions of each subject (`--limit N`, written into the row), never with a shorter answer.

Batches. Likelihood tasks use the harness's own batch probe. Generation tasks start from a batch per task (64 for
short prompts down to 16 for the long ones; `--gen_batch` overrides) and halve it when a batch does not fit the
card: the harness's probe sizes generation by full score tables at the task's input length, which for a 150k-word
vocabulary means batches of 2 where 16 fit. Left padding inside a batch moves our model's block edges slightly
(the model card's caveat); every model is batched the same way.

Input length. The adapter's default of 2,048 tokens cuts few-shot prompts from the left (the first examples and the
instruction go first). Each task therefore carries `max_length`: its longest prompt plus its answer length, with a
margin for other tokenizers. Longest prompts over all items, in SmolLM2 tokens (`--measure_prompts`, 2026-12-22):
mmlu 3,147; bbh 1,287; bbh_cot 2,560; triviaqa 456; gsm8k 921; math 2,212; humaneval 395; mbpp 4,352; mmlu_pro
2,964; gpqa not measured (gated), 8,192 allowed. A model with a smaller window reads what fits (the harness keeps
the END of the prompt), and the number of cut prompts is written into the row's note, so a cut is never silent.

`task@N` in `--tasks` runs a task with N examples instead (e.g. `gsm8k@4`, `hellaswag@10`, `arc_challenge@25`): the
protocols some cards use; any harness task name works that way, with the metric `acc` unless the tier knows it.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional

sys.path.append(str(Path(__file__).resolve().parents[1]))

TASK_OVERRIDES_DIR = Path(__file__).resolve().parent / "lm_eval_tasks"
MATH_MODULES = ("sympy", "math_verify", "antlr4")


@dataclass(frozen=True)
class TierTask:
    key: str                       # the row's task name in the results store
    label: str                     # plain name for tables
    harness: str                   # lm-eval task or group
    shots: int
    scoring: str                   # "likelihood" | "generation"
    metric: str                    # main metric key in the harness results
    guess: Optional[float]         # % a blind guesser scores (None = not defined)
    max_length: int                # tokens the longest prompt needs, answer included
    n_items: int = 0
    answer_len: Optional[int] = None   # generation: the task's own limit in tokens
    also: tuple = ()               # further metrics stored as extra rows: (metric key, row suffix)
    strip: bool = False            # main row: exact match after stripping white space around the reply (see bbh)
    unsafe_code: bool = False      # executes generated code
    gated: str = ""                # Hub dataset that needs an accepted licence + token
    needs: tuple = ()              # importable modules the task's scoring needs
    batch: Optional[int] = None    # generation batch to start with (halved when it does not fit); None = the
                                   # harness's own probe, which builds full score tables at max_length and so
                                   # picks far smaller batches than cached generation needs

    def with_shots(self, n: int) -> "TierTask":
        return dataclasses.replace(self, shots=int(n))


FEWSHOT_TIER: list[TierTask] = [
    TierTask("mmlu", "School and university subjects (MMLU)", "mmlu", 5, "likelihood", "acc,none", 25.0,
             max_length=4096, n_items=14042),
    TierTask("gpqa", "Graduate science questions (GPQA)", "gpqa_main_n_shot", 5, "likelihood", "acc,none", 25.0,
             max_length=8192, n_items=448, gated="Idavidrein/gpqa"),
    TierTask("gpqa_diamond", "Graduate science questions (GPQA Diamond)", "gpqa_diamond_n_shot", 5, "likelihood",
             "acc,none", 25.0, max_length=8192, n_items=198, gated="Idavidrein/gpqa"),
    TierTask("bbh", "Reasoning puzzles (BIG-Bench Hard)", "bbh_fewshot", 3, "generation", "exact_match,none", 26.1,
             max_length=2048, n_items=6511, answer_len=256, batch=32, strip=True),
    TierTask("bbh_cot", "Reasoning puzzles, step by step (BIG-Bench Hard)", "bbh_cot_fewshot", 3, "generation",
             "exact_match,get-answer", 26.1, max_length=5120, n_items=6511, answer_len=1024, batch=16),
    TierTask("triviaqa", "Trivia without a text (TriviaQA)", "triviaqa", 5, "generation",
             "exact_match,remove_whitespace", 0.0, max_length=1024, n_items=17944, answer_len=256, batch=64),
    TierTask("gsm8k", "Grade-school maths (GSM8K)", "gsm8k_cot", 8, "generation", "exact_match,strict-match", 0.0,
             max_length=2048, n_items=1319, answer_len=256, also=(("exact_match,flexible-extract", "last number"),),
             batch=32),
    TierTask("math", "Competition maths (MATH)", "minerva_math", 4, "generation", "exact_match,none", 0.0,
             max_length=3072, n_items=5000, answer_len=256, also=(("math_verify,none", "math_verify"),),
             needs=MATH_MODULES, batch=16),
    TierTask("humaneval", "Python functions (HumanEval)", "humaneval", 0, "generation", "pass@1,create_test", 0.0,
             max_length=2048, n_items=164, answer_len=1024, unsafe_code=True, batch=16),
    TierTask("mbpp", "Short Python tasks (MBPP)", "mbpp", 3, "generation", "pass_at_1,none", 0.0,
             max_length=6144, n_items=500, answer_len=256, unsafe_code=True, batch=16),
    TierTask("mmlu_pro", "Harder subject questions (MMLU-Pro)", "mmlu_pro", 5, "generation",
             "exact_match,custom-extract", 11.1, max_length=6144, n_items=12032, answer_len=2048, batch=16),
]
TIER = {t.key: t for t in FEWSHOT_TIER}

# Card protocols outside the tier, reachable by name or as `task@shots`: the likelihood tasks the core tier scores
# 0-shot (Gemma's card: HellaSwag 10-shot, ARC-Challenge 25-shot, WinoGrande 5-shot), GSM8K with answer-only
# examples, MATH-500 (MobileLLM-R1's card), GPQA with reasoning (the Qwen3 report).
# The harness scores these four both ways: the likeliest answer (`acc`) and the likeliest per character of the answer
# (`acc_norm`). Cards mostly print the second without saying so: Gemma 3 270M's HellaSwag at 10 examples is 34.4 %
# plain and 41.8 % normalised against a published 40.9 (2026-12-22). Both are stored; the table shows both.
NORMALISED = (("acc_norm,none", "length-normalised"),)
EXTRA_TASKS: list[TierTask] = [
    TierTask("hellaswag", "Sensible continuation (HellaSwag)", "hellaswag", 0, "likelihood", "acc,none", 25.0,
             max_length=4096, n_items=10042, also=NORMALISED),
    TierTask("arc_challenge", "Hard science quiz (ARC-Challenge)", "arc_challenge", 0, "likelihood", "acc,none",
             25.0, max_length=4096, n_items=1172, also=NORMALISED),
    TierTask("arc_easy", "Science quiz (ARC-Easy)", "arc_easy", 0, "likelihood", "acc,none", 25.0,
             max_length=2048, n_items=2376, also=NORMALISED),
    TierTask("winogrande", "Pronoun resolution (WinoGrande)", "winogrande", 0, "likelihood", "acc,none", 50.0,
             max_length=2048, n_items=1267),
    TierTask("boolq", "Yes/no questions on a passage (BoolQ)", "boolq", 0, "likelihood", "acc,none", 50.0,
             max_length=2048, n_items=3270),
    TierTask("piqa", "Physical common sense (PIQA)", "piqa", 0, "likelihood", "acc,none", 50.0,
             max_length=2048, n_items=1838, also=NORMALISED),
    TierTask("gsm8k_plain", "Grade-school maths (GSM8K, harness default prompt)", "gsm8k", 5, "generation",
             "exact_match,strict-match", 0.0, max_length=4096, n_items=1319, answer_len=256,
             also=(("exact_match,flexible-extract", "last number"),)),
    TierTask("math500", "Competition maths (MATH-500)", "minerva_math500", 4, "generation", "exact_match,none", 0.0,
             max_length=4096, n_items=500, answer_len=256, also=(("math_verify,none", "math_verify"),),
             needs=MATH_MODULES),
    TierTask("gpqa_cot", "Graduate science questions, step by step (GPQA)", "gpqa_main_cot_n_shot", 5, "generation",
             "exact_match,flexible-extract", 25.0, max_length=8192, n_items=448, answer_len=256,
             gated="Idavidrein/gpqa"),
]
EXTRA = {t.key: t for t in EXTRA_TASKS}


# Long-context rows other runners write into the same store (`evaluation/run_longbench2.py`, RULER through
# `scripts/release_evals.sh` + `compare_table.py --ingest_ruler`): key -> the table's label, in the table's order.
LONG_ROWS = {
    "ruler_4k": "Find and track in a 4k-token text (RULER, 13 tasks)",
    "ruler_8k": "Find and track in an 8k-token text (RULER, 13 tasks)",
    "ruler_16k": "Find and track in a 16k-token text (RULER, 13 tasks)",
    "ruler_32k": "Find and track in a 32k-token text (RULER, 13 tasks)",
    "ruler_64k": "Find and track in a 64k-token text (RULER, 13 tasks)",
    "ruler_128k": "Find and track in a 128k-token text (RULER, 13 tasks)",
    "longbench2_under_32k": "Questions on long texts under 32k tokens (LongBench v2)",
    "longbench2_32k_128k": "Questions on long texts of 32k-128k tokens (LongBench v2)",
    "longbench2_128k_512k": "Questions on long texts of 128k-512k tokens (LongBench v2)",
    "longbench2_512k_1m": "Questions on long texts of 512k-1M tokens (LongBench v2)",
    "longbench2_1m_2m": "Questions on long texts of 1M-2M tokens (LongBench v2)",
    "longbench2_over_2m": "Questions on long texts past 2M tokens (LongBench v2)",
    "longbench2": "Questions on long texts, all 503 (LongBench v2)",
}


def parse_task_spec(spec: str) -> TierTask:
    """`mmlu` → the tier's task; `gsm8k@4` → the same task with 4 examples; `hellaswag@10` → a known task outside the
    tier with 10 examples; any other harness task name → likelihood, `acc`, guessing rate unknown."""
    name, _, shots = spec.strip().partition("@")
    t = TIER.get(name) or EXTRA.get(name) or TierTask(name, name, name, 0, "likelihood", "acc,none", None,
                                                       max_length=4096)
    return t.with_shots(int(shots)) if shots else t


def tier_tasks(override: Optional[str] = None) -> list[TierTask]:
    if override:
        return [parse_task_spec(s) for s in override.split(",") if s.strip()]
    return list(FEWSHOT_TIER)


def protocol_text(t: TierTask, max_length: int, limit: Optional[int] = None) -> str:
    """The protocol as one readable cell of the results store."""
    parts = [f"{t.shots}-shot", t.scoring]
    if t.scoring == "generation":
        parts.append(f"answers up to {t.answer_len or 256} tokens")
    parts.append(f"max length {max_length}")
    if limit:
        parts.append(f"first {limit} items per sub-task")
    return ", ".join(parts)


# ----------------------------------------------------------------------------------------------- guards
class TaskSkipped(Exception):
    """A task that cannot run here, with the reason to print and to record."""


def missing_modules(names: Iterable[str]) -> list[str]:
    import importlib.util

    return [n for n in names if importlib.util.find_spec(n) is None]


def check_runnable(t: TierTask, *, use_hf_token: bool, allow_code_exec: bool = False) -> None:
    """Raise TaskSkipped (with a message for the log) when the task cannot run on this machine."""
    if t.unsafe_code and not allow_code_exec:
        raise TaskSkipped(
            f"{t.key}: skipped. Its scoring executes the programs the model writes; that runs only when asked for "
            f"with --allow_code_exec (as an ordinary user, on a machine without secrets worth taking; see "
            f"`code_sandbox`).")
    if t.gated and not use_hf_token:
        raise TaskSkipped(
            f"{t.key}: skipped. Its dataset ({t.gated}) is gated on the Hugging Face Hub and this run has no token "
            f"(anonymous access). Accept the dataset's terms on an account, log in with a valid token, and rerun "
            f"with --use_hf_token.")
    miss = missing_modules(t.needs)
    if miss:
        raise TaskSkipped(
            f"{t.key}: skipped. Its scoring needs {', '.join(miss)}; start the run with "
            f"`uv run --no-sync --with sympy --with math-verify --with 'antlr4-python3-runtime==4.11.*' python ...`.")


def is_out_of_memory(e: BaseException) -> bool:
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


def free_gpu_memory() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def is_gated_error(e: BaseException) -> bool:
    text = f"{type(e).__name__}: {e}".lower()
    return any(s in text for s in ("gated", "401", "403", "access to dataset", "access to model",
                                   "authentication", "datasetnotfound"))


SECRET_WORDS = {"TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "CREDENTIALS", "KEY", "APIKEY", "COOKIE"}
SECRET_PREFIXES = ("AWS_", "WANDB_", "GH_", "GITHUB_", "OPENAI_", "ANTHROPIC_", "AZURE_", "GOOGLE_", "GCP_")
SECRET_NAMES = {"SSH_AUTH_SOCK", "SSH_AGENT_PID", "NETRC", "KUBECONFIG"}
NOT_SECRET = {"HF_HUB_DISABLE_IMPLICIT_TOKEN"}


def secret_env_names(env) -> list[str]:
    """Names in `env` that look like credentials: a TOKEN / KEY / SECRET / PASSWORD word, a cloud or tracker prefix,
    the ssh agent. The scoring processes of a code task must not inherit them."""
    out = []
    for k in env:
        u = k.upper()
        if u in NOT_SECRET:
            continue
        if u in SECRET_NAMES or u.startswith(SECRET_PREFIXES) or SECRET_WORDS & set(u.split("_")):
            out.append(k)
    return sorted(out)


@contextlib.contextmanager
def code_sandbox():
    """Run a code-executing task the way the harness does, and nowhere else. For this block only:
    `HF_ALLOW_CODE_EVAL=1`; the working directory, `HOME` and `TMPDIR` are a fresh temporary folder (removed
    afterwards); every environment variable that looks like a credential is taken out (`secret_env_names`); the
    Hugging Face cache folders stay where they are, while the Hugging Face home (where a login's token file lives)
    points into the temporary folder. Refused as root. Everything is put back on exit.

    The harness's `code_eval` metric itself runs each program in its own child process with a 3 s timeout and its
    guard against destructive calls. That is not real isolation: a program still runs as this user and can read what
    this user can read. The programs here are greedy completions of HumanEval / MBPP by a small language model, run on
    a research machine; for anything less tame, run the tier inside a container without network."""
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        raise TaskSkipped("code execution refused: this process runs as root; run the tier as an ordinary user")
    pins = {}                               # the cache folders only (they hold no credentials), resolved before
    try:                                    # HOME moves; the Hugging Face home itself, with its token file, is not
        from huggingface_hub import constants as hub      # passed on: HF_HOME points into the throwaway folder

        pins["HF_HUB_CACHE"] = hub.HF_HUB_CACHE
        import datasets.config as dcfg

        pins["HF_DATASETS_CACHE"] = dcfg.HF_DATASETS_CACHE
        pins["HF_MODULES_CACHE"] = dcfg.HF_MODULES_CACHE
    except Exception:
        pass
    import multiprocessing.process as mp_process

    # multiprocessing remembers the folder of its sockets (made under TMPDIR on first use): inside the block it must
    # be a new one in the throwaway folder, and afterwards the one it had, or the next code task finds it deleted
    mp_config = mp_process.current_process()._config
    mp_had, mp_old = "tempdir" in mp_config, mp_config.pop("tempdir", None)
    old_cwd, saved = os.getcwd(), dict(os.environ)
    with tempfile.TemporaryDirectory(prefix="mrc_code_eval_") as d:
        for k in secret_env_names(os.environ):
            del os.environ[k]
        for k, v in pins.items():
            os.environ.setdefault(k, str(v))
        os.environ.update(HF_ALLOW_CODE_EVAL="1", HOME=d, TMPDIR=d, HF_HOME=os.path.join(d, "hf_home"),
                          HF_TOKEN_PATH=os.path.join(d, "no_token"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
        old_tmp, tempfile.tempdir = tempfile.tempdir, None      # tempfile caches TMPDIR on first use
        os.chdir(d)
        try:
            yield d
        finally:
            os.chdir(old_cwd)
            tempfile.tempdir = old_tmp
            mp_config.pop("tempdir", None)
            if mp_had:
                mp_config["tempdir"] = mp_old
            os.environ.clear()
            os.environ.update(saved)


# ----------------------------------------------------------------------------------------------- cut prompts
class PromptStats:
    """Counts, per task, the prompts the harness cut to fit `max_length` (it keeps the end of a prompt), by wrapping
    the two places where it truncates. The wrapped calls return exactly what the originals return."""

    def __init__(self, lm):
        self.lm = lm
        self.reset()
        self._ll, self._enc = lm._loglikelihood_tokens, lm.tok_batch_encode
        lm._loglikelihood_tokens = self._loglikelihood_tokens
        lm.tok_batch_encode = self._tok_batch_encode

    def reset(self) -> None:
        self.prompts = self.cut = self.longest = self.room = 0      # room: tokens a prompt may take

    def _loglikelihood_tokens(self, requests, *args, **kwargs):
        limit = int(self.lm.max_length) + 1          # the harness keeps the last max_length + 1 tokens
        self.room = limit
        for _, ctx, cont in requests:
            n = len(ctx) + len(cont)
            self.prompts += 1
            self.cut += n > limit
            self.longest = max(self.longest, n)
        return self._ll(requests, *args, **kwargs)

    def _tok_batch_encode(self, strings, padding_side="left", left_truncate_len=None, truncation=False):
        ids, mask = self._enc(strings, padding_side=padding_side, left_truncate_len=None, truncation=truncation)
        lens = mask.sum(1).tolist()
        self.prompts += len(lens)
        self.longest = max([self.longest] + [int(x) for x in lens])
        if left_truncate_len:                        # generation: the window less the task's answer length
            self.room = int(left_truncate_len)
            self.cut += sum(int(x) > left_truncate_len for x in lens)
            ids, mask = ids[:, -left_truncate_len:], mask[:, -left_truncate_len:]
        return ids, mask

    def restore(self) -> None:
        self.lm._loglikelihood_tokens, self.lm.tok_batch_encode = self._ll, self._enc


def set_batch(lm, batch) -> None:
    """Give the harness model a batch size the way its constructor does: an int, "auto", or "auto:N" (probe again N
    times over a task)."""
    if str(batch).startswith("auto"):
        parts = str(batch).split(":")
        lm.batch_size_per_gpu = parts[0]
        lm.batch_schedule = float(parts[1]) if len(parts) > 1 else 1
    else:
        lm.batch_size_per_gpu = int(batch)
    lm.batch_sizes = {}


def clear_generation_cap(lm, log: Callable[[str], None] = print) -> None:
    """Some Hub models ship `generation_config.max_new_tokens` (Qwen3-0.6B-Base: 2,048), which transformers lets win
    over the `max_length` the harness passes (prompt + the task's answer length). Cleared, the task's own answer
    length governs for every model alike."""
    gc = getattr(getattr(lm, "model", None), "generation_config", None)
    old = getattr(gc, "max_new_tokens", None)
    if old is not None:
        gc.max_new_tokens = None
        log(f"generation_config.max_new_tokens {old} -> None (the task's answer length governs)")


# ----------------------------------------------------------------------------------------------- results
def _num(x) -> Optional[float]:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def _leaf_sizes(res: dict) -> dict:
    return {k: int((v or {}).get("effective", 0)) for k, v in (res.get("n-samples") or {}).items()}


def metric_value(res: dict, task: str, metric: str) -> tuple[Optional[float], Optional[float], int]:
    """(value, standard error, items) of `metric` for a harness task or group, as fractions. A group without its own
    aggregate (or without a standard error) is pooled from its sub-tasks, weighted by size."""
    results, sizes = res.get("results", {}), _leaf_sizes(res)
    name, _, filt = metric.partition(",")
    se_key = f"{name}_stderr,{filt}" if filt else f"{name}_stderr"
    leaves = [k for k in sizes if k in results and _num(results[k].get(metric)) is not None]
    own = results.get(task, {})
    n = sizes.get(task) or sum(sizes[k] for k in leaves)
    val, se = _num(own.get(metric)), _num(own.get(se_key))
    if val is None and leaves:
        tot = sum(sizes[k] for k in leaves)
        val = sum(results[k][metric] * sizes[k] for k in leaves) / tot if tot else None
    if se is None and val is not None:
        ses = [(_num(results[k].get(se_key)), sizes[k]) for k in leaves if k != task]
        if ses and all(s is not None for s, _ in ses) and sum(m for _, m in ses):
            se = math.sqrt(sum((s * m) ** 2 for s, m in ses)) / sum(m for _, m in ses)
        elif n and 0.0 <= val <= 1.0:
            se = math.sqrt(val * (1 - val) / n)          # a 0/1 score per item
    return val, se, int(n)


def _first(x):
    while isinstance(x, (list, tuple)) and x:
        x = x[0]
    return x


def stripped_match(res: dict) -> tuple[Optional[float], Optional[float], int]:
    """(share of replies equal to the answer once the white space around both is stripped, its standard error,
    items), over every sample of a harness result: for a task whose own exact match keeps the reply's leading
    space. One record per item is counted (the first filter's)."""
    hits = n = 0
    for rows in (res.get("samples") or {}).values():
        seen = set()
        for r in rows:
            if r.get("doc_id") in seen:
                continue
            seen.add(r.get("doc_id"))
            hits += str(_first(r.get("filtered_resps"))).strip() == str(r.get("target")).strip()
            n += 1
    if not n:
        return None, None, 0
    p = hits / n
    return p, math.sqrt(p * (1 - p) / n), n


def save_replies(res: dict, path: Path, scoring: str) -> int:
    """Every item's outcome as one JSON line: the reply and what was read from it for generation tasks, the score
    for all. The prompt itself is not stored (it is the harness's, rebuilt from the task and the item id)."""
    n = 0
    with path.open("w") as f:
        for task, rows in (res.get("samples") or {}).items():
            for r in rows:
                rec = {"task": task, "doc_id": r.get("doc_id"), "target": r.get("target")}
                if scoring == "generation":
                    rec["reply"] = _first(r.get("resps"))
                    rec["read"] = _first(r.get("filtered_resps"))
                for k, v in r.items():
                    if k not in ("doc", "arguments", "resps", "filtered_resps", "doc_id", "target", "doc_hash",
                                 "prompt_hash", "target_hash", "filter", "metrics") and isinstance(v, (int, float)):
                        rec[k] = v
                f.write(json.dumps(rec, default=str) + "\n")
                n += 1
    return n


# ----------------------------------------------------------------------------------------------- the run
@dataclass
class ModelInfo:
    name: str                 # the row's model name (a key of evaluation/reference_models.yaml, or a tag)
    precision: str
    context: Optional[int]    # the model's own limit in tokens (None = none below the tier's lengths)


def run_tier(lm, model: ModelInfo, tasks: list[TierTask], *, out_dir: Path, store: Optional[Path],
             limit: Optional[int] = None, seed: int = 1234, batch_size="auto", gen_batch: Optional[int] = None,
             use_hf_token: bool = False, allow_code_exec: bool = False, redo: bool = False,
             evaluate: Optional[Callable] = None, task_manager=None,
             log: Callable[[str], None] = print) -> list[dict]:
    """Run `tasks` on `lm`, one harness call per task. Per task: `<out_dir>/<key>[@shots][_limN].json` (the harness
    results, the protocol, minutes, cut prompts), `..._replies.jsonl` (every item), and rows in the results store.
    A task with a result file is skipped unless `redo`. A task that executes generated code (HumanEval, MBPP) runs
    only with `allow_code_exec`, inside `code_sandbox`. Returns the rows written. `evaluate` replaces
    `lm_eval.simple_evaluate` in tests."""
    import lm_eval
    from lm_eval.tasks import TaskManager

    from evaluation import results_store

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = Path(store).resolve() if store else None
    evaluate = evaluate or lm_eval.simple_evaluate
    task_manager = task_manager or TaskManager(include_path=str(TASK_OVERRIDES_DIR))
    harness = f"lm-eval {lm_eval.__version__}"
    stats = PromptStats(lm)
    clear_generation_cap(lm, log)
    rows_all: list[dict] = []
    try:
        for t in tasks:
            default = TIER.get(t.key) or EXTRA.get(t.key)
            stem = t.key + (f"@{t.shots}" if default is None or default.shots != t.shots else "") \
                + (f"_lim{limit}" if limit else "")
            out_json = out_dir / f"{stem}.json"
            if out_json.exists() and not redo:
                log(f"{stem}: result file exists, skipped (--redo runs it again)")
                continue
            try:
                check_runnable(t, use_hf_token=use_hf_token, allow_code_exec=allow_code_exec)
            except TaskSkipped as e:
                log(str(e))
                (out_dir / f"{stem}.skipped").write_text(str(e) + "\n")
                continue
            max_length = min(t.max_length, model.context) if model.context else t.max_length
            if t.scoring == "generation" and max_length <= (t.answer_len or 256):
                msg = (f"{t.key}: skipped. The task's answers take up to {t.answer_len or 256} tokens and "
                       f"{model.name} reads {max_length}: no room for a prompt.")
                log(msg)
                (out_dir / f"{stem}.skipped").write_text(msg + "\n")
                continue
            lm._max_length = int(max_length)
            bs = (gen_batch or t.batch or batch_size) if t.scoring == "generation" else batch_size
            set_batch(lm, bs)
            stats.reset()
            log(f"{stem}: start ({protocol_text(t, max_length, limit)}; batch {bs})")
            t0 = time.time()
            try:
                while True:
                    box = code_sandbox() if t.unsafe_code else contextlib.nullcontext()
                    try:
                        with box:
                            res = evaluate(
                                model=lm, tasks=[t.harness], task_manager=task_manager, num_fewshot=t.shots,
                                limit=limit, random_seed=seed, numpy_random_seed=seed, torch_random_seed=seed,
                                fewshot_random_seed=seed, log_samples=True, confirm_run_unsafe_code=t.unsafe_code)
                        break
                    except Exception as e:      # a generation batch that does not fit: half the batch, from the start
                        if not (is_out_of_memory(e) and isinstance(bs, int) and bs > 1):
                            raise
                        del e
                        free_gpu_memory()
                        bs = bs // 2
                        set_batch(lm, bs)
                        stats.reset()
                        log(f"{stem}: out of GPU memory, starting the task again with batch {bs}")
            except TaskSkipped as e:
                log(str(e))
                (out_dir / f"{stem}.skipped").write_text(str(e) + "\n")
                continue
            except Exception as e:  # one task's failure must not cost the tasks after it
                if t.gated and is_gated_error(e):
                    msg = (f"{t.key}: skipped. The Hub refused its dataset ({t.gated}): {type(e).__name__}. It is "
                           f"gated; accept its terms on the account whose token this machine uses.")
                else:
                    msg = f"{t.key}: FAILED after {time.time() - t0:.0f} s: {type(e).__name__}: {str(e)[:500]}"
                log(msg)
                (out_dir / f"{stem}.failed").write_text(msg + "\n")
                continue
            minutes = (time.time() - t0) / 60
            n_rep = save_replies(res, out_dir / f"{stem}_replies.jsonl", t.scoring)
            note = []
            if stats.cut:
                note.append(f"{stats.cut} of {stats.prompts} prompts cut to {stats.room} tokens, the start dropped "
                            f"(longest {stats.longest})")
            proto = protocol_text(t, max_length, limit)
            rows = []
            metrics = ((t.metric, ""),) + tuple(t.also)
            if t.strip:                 # the stripped match first (the table's row), the harness's own after it
                metrics = (("exact_match,stripped", ""), (t.metric, "harness, space kept")) + tuple(t.also)
            for i, (metric, suffix) in enumerate(metrics):
                val, se, n = stripped_match(res) if metric == "exact_match,stripped" else \
                    metric_value(res, t.harness, metric)
                if val is None:
                    log(f"{stem}: metric {metric} missing from the harness results")
                    continue
                rows.append({
                    "model": model.name, "task": t.key + (f" ({suffix})" if suffix else ""), "shots": t.shots,
                    "limit": limit or "", "protocol": proto, "metric": metric,
                    "value": round(100 * val, 3), "stderr": round(100 * se, 3) if se is not None else "",
                    "n": n, "guess": "" if t.guess is None else t.guess, "harness": harness,
                    "precision": model.precision, "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                    "minutes": round(minutes, 1) if i == 0 else "", "note": "; ".join(note),
                })
            payload = {
                "model": model.name, "task": t.key, "harness_task": t.harness, "protocol": proto, "shots": t.shots,
                "limit": limit, "max_length": max_length, "batch": str(bs), "seed": seed, "minutes": minutes,
                "prompts": stats.prompts, "prompts_cut": stats.cut, "longest_prompt": stats.longest,
                "prompt_room": stats.room,
                "replies_saved": n_rep, "rows": rows, "results": res.get("results"), "versions": res.get("versions"),
                "n_samples": res.get("n-samples"), "harness": harness,
                "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            out_json.write_text(json.dumps(payload, indent=1, default=str))
            if store and rows:
                results_store.upsert(store, rows)
            rows_all += rows
            for r in rows:
                se = f" ± {r['stderr']:.2f}" if r["stderr"] != "" else ""
                log(f"{stem}: {r['task']} {r['metric']} = {r['value']:.2f}{se} % on {r['n']} items "
                    f"(guess {r['guess']}), {minutes:.1f} min" + (f"; {r['note']}" if r["note"] else ""))
    finally:
        stats.restore()
    return rows_all


# ----------------------------------------------------------------------------------------------- measurements
def measure_prompts(tokenizer_name: str, tasks: list[TierTask], limit: Optional[int] = None) -> dict:
    """The longest prompt of each task in `tokenizer_name`'s tokens (CPU; builds the harness's own requests)."""
    from lm_eval.tasks import TaskManager, get_task_dict
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_name, token=False)
    tm = TaskManager(include_path=str(TASK_OVERRIDES_DIR))
    out = {}

    def leaves(d):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from leaves(v)
            else:
                yield v

    for t in tasks:
        try:
            check_runnable(t, use_hf_token=False, allow_code_exec=True)   # no model code runs here
            box = code_sandbox() if t.unsafe_code else contextlib.nullcontext()
            with box:
                longest = n = 0
                for task in leaves(get_task_dict([t.harness], tm)):
                    task.set_config(key="num_fewshot", value=t.shots)
                    task.build_all_requests(limit=limit, rank=0, world_size=1)
                    seen = set()
                    for inst in task.instances:
                        ctx = inst.args[0]
                        if ctx in seen:
                            continue
                        seen.add(ctx)
                        longest = max(longest, len(tok(ctx, add_special_tokens=False)["input_ids"]))
                        n += 1
            out[t.key] = {"prompts": n, "longest": longest, "answer_len": t.answer_len or 0}
        except Exception as e:  # a gated or missing dataset: report and go on
            out[t.key] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        print(t.key, out[t.key], flush=True)
    return out


def bbh_guess_rate() -> float:
    """BIG-Bench Hard's blind-guess score in %: per sub-task 1 / (number of different answers) when it has at most
    20 (a choice task), else 0 (free-form), weighted by size."""
    import datasets
    from lm_eval.tasks import TaskManager

    tm = TaskManager()
    tot = hit = 0.0
    for sub in sorted(k for k in tm.all_subtasks if k.startswith("bbh_fewshot_")):
        name = sub[len("bbh_fewshot_"):]
        ds = datasets.load_dataset("SaylorTwift/bbh", name, split="test", token=False)
        kinds = len(set(ds["target"]))
        tot += len(ds)
        hit += len(ds) / kinds if kinds <= 20 else 0.0
    return 100 * hit / tot


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Measurements behind the tier's table (CPU).")
    ap.add_argument("--measure_prompts", metavar="TOKENIZER", help="longest prompt per task in this tokenizer")
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--bbh_guess", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    if a.bbh_guess:
        print(f"BBH blind guess: {bbh_guess_rate():.2f} %")
    if a.measure_prompts:
        print(json.dumps(measure_prompts(a.measure_prompts, tier_tasks(a.tasks), a.limit), indent=1))
