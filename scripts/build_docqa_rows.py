#!/usr/bin/env python
"""Document-QA rows for the long-context model: questions about a long document's OWN content, asked after it.

Our other constructed rows (scripts/build_reasoning_rows.py) plant invented facts in books or use 2WikiMultihopQA;
none asks about what the document itself says. Published evidence that this kind of row helps far-context use:
Nemotron Nano 2 (arXiv 2508.14444) added synthetic document QA (questions for ~10 % of the 1,024-token chunks of
documents over 32k tokens) to its long stage, RULER-128k 70.2 -> 79.0; hierarchical summary-QA data (section
summaries, questions ordered top-down; arXiv 2504.12637) raised RULER at 1M from 48.8 to 63.0.

Sets (each <name>_train_%06d.bin, <name>_val_000000.bin, <name>.done.json, <name>.rows.jsonl):

  docqa_64k    0.05e9 tokens   rows of 65,536 tokens, 16 val rows
  docqa_256k   0.05e9 tokens   rows of 262,144 tokens, 8 val rows
  docqa_<n>k   any other length by name (rows of n x 1,024 tokens; --tokens gives its target)

Row (plain next-token text, no loss masks, the layout of build_reasoning_rows.py, read by BinRowDataset with rule
"stream"): [eot] + a contiguous span of one document + at the END a block

  \\n\\nSummary of part 1: <2-3 sentences>  ...  \\n\\nSummary of part K: ...      (K = span / --section_tokens)
  \\n\\nQuestion: ...\\nAnswer: ...  (one per picked chunk)                          \\n\\n

right-padded with eot to exactly seq_len. The span starts at the first word of a paragraph and ends at the end of
a sentence; it is as long as the block lets it be (the block is generated first, for a span planned with an
estimated block, and the span is then cut to fill the row; a question whose chunk falls in a cut tail is dropped).
Chunks: the span in --chunk_tokens (1,024) pieces from its start; ~--qa_share (10 %) of the full chunks are picked,
a deterministic draw seeded by the document id. Sections: the planned span in K equal parts of about
--section_tokens (8,192). Questions are ordered by chunk, earliest first, shuffled within each half (top-down, as
in 2504.12637). --summary_only_share (10 %) of the rows have the summaries and no questions.

Generation. For each picked chunk an instruction model (default Qwen/Qwen3-8B, Apache-2.0, non-thinking mode)
writes ONE question answerable from that chunk and its short answer as strict JSON; for each section a 2-3 sentence
summary. A pair is dropped when: it is not the JSON asked for; the question has no "?", fewer than 4 or more than
40 words, or speaks of "the passage" / "the text" / "the author"; the answer has more than 20 words, is yes / no, or
neither occurs in the chunk nor has all its key words (stemmed, stop words removed) in the chunk; all the answer's
key words are already in the question; the question quotes 8 or more consecutive words of the chunk; the question
or answer contains a string of our evals' needles (build_reasoning_rows.BANNED). A summary is dropped when it is not
the JSON asked for, has under 10 or over 120 words, or contains a RULER needle string. Two backends behind one
interface: vLLM offline batches (a cloud GPU: one L40S 48 GB, infra/aws/jobs/docqa_build.sh) and plain
transformers generate (a tiny local smoke test). Every LLM output is cached in <out>/_docqa_cache/<name>.jsonl,
keyed by (source:document id@span start, kind, chunk or section index) with the model id, prompt version and a hash
of the prompt: a rerun after an interruption does not generate again.

Documents: Common Pile Project Gutenberg (common-pile/project_gutenberg_filtered, licence "Public Domain") by
default; --sources also takes usgpo (common-pile/usgpo_filtered, "Public Domain") and doab
(common-pile/doab_filtered, only plain "Creative Commons - Attribution"; Share-Alike, NC and ND are skipped). The
hold-out rules are build_reasoning_rows.py's for books, per source: a document is never used when the training mix
would hold it out as validation under either rule of scripts/build_m21_mix.py (longdocs_lite replayed over every
document of the source in file order with tiktoken GPT-2 counts, and the hash rule on the id and on the text). The
others are split by the hash of the id into this builder's own val (buckets 0-3 of 100) and train (4-99) documents,
the same for every set, so a val document is never a train document of any docqa set.

Tokens: SmolLM2 (HuggingFaceTB/SmolLM2-135M). Every piece is tokenized on its own and the ids concatenated; every
row is checked to be the tokenization of its own text (done.json: `joint_check`). Shards: the modded-nanogpt layout
(256 int32 header [20240520, 1, n_tokens], uint16 ids), whole rows. done.json: what scripts/build_m21_mix.py reads
for an "external" source (`tokens`, `shards`, train / val `rows` per rule and length) plus the generator model id,
prompt version, prompts, sampling, LLM token counts, drop reasons and answer distances. <name>.rows.jsonl: per row
its document, the summaries and the questions with their chunk's token range and the answer position.

Usage:
  uv run python scripts/build_docqa_rows.py --out DIR --estimate                 # requests and tokens, no build
  python scripts/build_docqa_rows.py --out DIR --backend vllm                    # the two sets, on a GPU node
  # smoke (laptop, CPU / Apple MPS, ~2 GB download: Qwen3-0.6B and the head of one Gutenberg file):
  uv run python scripts/build_docqa_rows.py --out /tmp/docqa_smoke --only docqa_8k --tokens 16384 --val_rows 0 \\
      --chunk_tokens 512 --section_tokens 2048 --qa_share 0.25 --summary_only_share 0 --max_books 2 \\
      --backend transformers --model Qwen/Qwen3-0.6B
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_reasoning_rows as rr  # noqa: E402  - the row, shard, tokenizer, Hub and hold-out code of the mix rows

log = rr.log

PROMPT_VERSION = "docqa-v1"
DEFAULT_MODEL = "Qwen/Qwen3-8B"
RAW_DIR = "_raw_docqa_rows"    # downloads in progress (a folder of its own: --out can be the mix folder)
CACHE_DIR = "_docqa_cache"
CHUNK_TOKENS, SECTION_TOKENS = 1024, 8192
QA_SHARE, SUMMARY_ONLY_SHARE = 0.10, 0.10
MAX_ANSWER_WORDS, COPY_WORDS = 20, 8
QA_MAX_TOKENS, SUMMARY_MAX_TOKENS = 128, 200
SUMMARY_EST, QA_EST = 100, 48  # block tokens a summary / a question is planned with (the span is cut afterwards)
TRIM_KEEP = 0.75               # a summary is kept while the span still holds this share of its section
CHECK_EVERY = 1                # every row: ids == tokenizer(text) and decode(ids) == text
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}  # Qwen3's advice for non-thinking mode
BUCKETS = {"val": (0, 4), "train": (4, 100)}  # rr.book_bucket(id): which split a document feeds, in every set

SETS: dict[str, dict] = {
    "docqa_64k": {"seq_len": 65536, "tokens": 0.05e9, "val_rows": 16, "spans_per_book": 1},
    "docqa_256k": {"seq_len": 262144, "tokens": 0.05e9, "val_rows": 8, "spans_per_book": 1},
}
SOURCES: dict[str, dict] = {
    "gutenberg": {"repo": rr.BOOK_REPO, "licence": ("public domain",)},
    "usgpo": {"repo": "common-pile/usgpo_filtered", "licence": ("public domain",)},
    "doab": {"repo": "common-pile/doab_filtered", "licence": ("creative commons - attribution - ",)},
}

QA_SYSTEM = "You write reading-comprehension questions about passages of long documents. You reply with JSON only."
QA_USER = (
    "Here is a passage from a long document{title}.\n\n<passage>\n{passage}\n</passage>\n\n"
    "Write ONE question about a specific fact stated in this passage (a name, number, date, place, object, event or "
    "reason) that a reader of the whole document could answer only from this passage, and its answer.\n"
    "Rules:\n"
    "- The question stands on its own: name the people, places and things it is about; do not write \"the "
    "passage\", \"the text\", \"this excerpt\" or \"the author\"; no pronoun without the name it refers to.\n"
    "- Do not copy a long phrase from the passage into the question; use your own words.\n"
    "- The answer is short (a few words, at most 20), uses the words of the passage, and is not \"yes\" or \"no\".\n"
    "Reply with one JSON object and nothing else: {{\"question\": \"...\", \"answer\": \"...\"}}")
SUMMARY_SYSTEM = "You summarize parts of long documents. You reply with JSON only."
SUMMARY_USER = (
    "Here is part {part} of {parts} of a long document{title}.\n\n<part>\n{passage}\n</part>\n\n"
    "Summarize this part in 2 to 3 sentences: who or what it is about, and what happens or is stated in it. Name the "
    "people, places and things explicitly; do not begin with the title of the document; do not write \"the "
    "passage\" or \"the text\".\n"
    "Reply with one JSON object and nothing else: {{\"summary\": \"...\"}}")

STOP = set("a an the of to in on at by for with from and or but nor so as is are was were be been being am it its "
           "he she they them his her hers their theirs him we us our you your i me my this that these those there "
           "here who whom whose which what when where why how than then into onto upon about over under after "
           "before during not no yes do does did done have has had having will would shall should can could may "
           "might must also very just only one s".split())
_META_Q = re.compile(r"\b(passages?|excerpts?|the text|this text|the author|this part|this section|the document)\b")
_META_S = re.compile(r"\b(passages?|excerpts?)\b")
_RULER_BANNED = rr.BANNED[: rr.BANNED.index("moved to the")]  # the RULER / pass-key needles (the rest is bAbI)


# ----------------------------------------------------------------------------------------------------------------
# Deterministic parts: chunk picking, validation
# ----------------------------------------------------------------------------------------------------------------
def pick_count(n_chunks: int, share: float) -> int:
    return 0 if n_chunks <= 0 or share <= 0 else max(1, round(share * n_chunks))


def pick_chunks(n_chunks: int, share: float, key: str) -> list[int]:
    """~share of the chunk indices 0..n_chunks-1, sorted: a draw that depends only on `key` (the document id)."""
    return sorted(random.Random(f"docqa-chunks|{key}").sample(range(n_chunks), pick_count(n_chunks, share)))


def section_bounds(n_tokens: int, section_tokens: int) -> list[tuple[int, int]]:
    """[0, n_tokens) in K = round(n / section_tokens) (at least 1) parts of equal length."""
    k = max(1, round(n_tokens / section_tokens))
    b = [round(i * n_tokens / k) for i in range(k + 1)]
    return list(zip(b[:-1], b[1:]))


def order_questions(qas: list, key: str) -> list:
    """By chunk, earliest first; shuffled within the first and within the second half."""
    qas = sorted(qas, key=lambda x: x[0])
    half, rng = (len(qas) + 1) // 2, random.Random(f"docqa-order|{key}")
    first, second = qas[:half], qas[half:]
    rng.shuffle(first)
    rng.shuffle(second)
    return first + second


def norm_words(s: str) -> list[str]:
    return re.sub(r"[\W_]+", " ", s.lower()).split()


def stem(w: str) -> str:
    """A crude plural stemmer, the same on both sides of a comparison."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("xes", "zes", "ches", "shes", "sses")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def key_words(s: str) -> list[str]:
    return [stem(w) for w in norm_words(s) if w not in STOP and (len(w) > 1 or w.isdigit())]


def clean(s) -> str:
    return " ".join(str(s).split()) if isinstance(s, str) else ""


def parse_json(text: str | None, keys: tuple[str, ...]) -> dict | None:
    """The first {...} of a reply (a think block or a code fence around it is ignored), with string `keys`."""
    if not text:
        return None
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        obj = json.loads(t[a: b + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or any(not isinstance(obj.get(k), str) for k in keys):
        return None
    return obj


def check_qa(reply: str | None, chunk: str) -> tuple[str, str, str]:
    """(question, answer, "") for a usable reply about `chunk`, else ("", "", why it is dropped)."""
    obj = parse_json(reply, ("question", "answer"))
    if obj is None:
        return "", "", "parse"
    q, a = clean(obj["question"]), clean(obj["answer"]).rstrip(".")
    if not q or not a:
        return "", "", "empty"
    if "<|" in q + a or "|>" in q + a:
        return "", "", "special"
    qw, aw = norm_words(q), norm_words(a)
    if not q.endswith("?") or not 4 <= len(qw) <= 40:
        return "", "", "question_form"
    if _META_Q.search(q.lower()):
        return "", "", "meta"
    if len(a.split()) > MAX_ANSWER_WORDS:
        return "", "", "answer_long"
    if aw in (["yes"], ["no"]):
        return "", "", "yes_no"
    if rr.banned_in(q + " " + a):
        return "", "", "banned"
    keys = key_words(a)
    if not keys:
        return "", "", "answer_trivial"
    cw = norm_words(chunk)
    if f" {' '.join(aw)} " not in f" {' '.join(cw)} " and not set(keys) <= {stem(w) for w in cw}:
        return "", "", "answer_not_in_chunk"
    if set(keys) <= {stem(w) for w in qw}:
        return "", "", "answer_in_question"
    grams = {tuple(cw[i: i + COPY_WORDS]) for i in range(len(cw) - COPY_WORDS + 1)}
    if any(tuple(qw[i: i + COPY_WORDS]) in grams for i in range(len(qw) - COPY_WORDS + 1)):
        return "", "", "copied"
    return q, a, ""


def check_summary(reply: str | None) -> tuple[str, str]:
    """(summary, "") for a usable reply, else ("", why it is dropped)."""
    obj = parse_json(reply, ("summary",))
    if obj is None:
        return "", "parse"
    s = clean(obj["summary"])
    if "<|" in s or "|>" in s:
        return "", "special"
    if not 10 <= len(s.split()) <= 120:
        return "", "length"
    if _META_S.search(s.lower()):
        return "", "meta"
    low = s.lower()
    if any(x in low for x in _RULER_BANNED):
        return "", "banned"
    return s, ""


def _title(title: str) -> str:
    t = clean(title)
    return f', "{t}"' if t else ""


def qa_messages(passage: str, title: str) -> list[dict]:
    return [{"role": "system", "content": QA_SYSTEM},
            {"role": "user", "content": QA_USER.format(title=_title(title), passage=passage.strip())}]


def summary_messages(passage: str, title: str, part: int, parts: int) -> list[dict]:
    return [{"role": "system", "content": SUMMARY_SYSTEM},
            {"role": "user", "content": SUMMARY_USER.format(title=_title(title), passage=passage.strip(),
                                                            part=part, parts=parts)}]


# ----------------------------------------------------------------------------------------------------------------
# LLM requests, cache, backends
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class Request:
    key: str
    kind: str                 # "qa" | "summary"
    messages: list[dict]
    max_tokens: int
    sha: str = ""

    def __post_init__(self):
        self.sha = hashlib.sha1(json.dumps(self.messages, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


class LLMCache:
    """Every reply, one JSON line each, appended as it comes. A line counts for a request when the key, the model,
    the prompt version and the prompt hash match."""

    def __init__(self, path: Path, model: str, prompt_version: str = PROMPT_VERSION):
        self.path, self.model, self.pv, self.data = Path(path), model, prompt_version, {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raw = self.path.read_bytes()
            for line in raw.decode("utf-8", "replace").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # a line cut by an interruption
                    continue
                if r.get("model") == model and r.get("prompt") == prompt_version:
                    self.data[r["key"]] = r
            if raw and not raw.endswith(b"\n"):
                with open(self.path, "ab") as f:
                    f.write(b"\n")
        self._f = open(self.path, "a", encoding="utf-8")

    def get(self, req: Request) -> dict | None:
        r = self.data.get(req.key)
        return r if r is not None and r.get("sha") == req.sha else None

    def put(self, req: Request, text: str, n_in: int, n_out: int) -> None:
        r = {"key": req.key, "kind": req.kind, "model": self.model, "prompt": self.pv, "sha": req.sha,
             "text": text, "n_in": int(n_in), "n_out": int(n_out)}
        self.data[req.key] = r
        self._f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def flush(self) -> None:
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self) -> None:
        self.flush()
        self._f.close()


def chat_prompt(tk, messages: list[dict]) -> str:
    """The model's chat template with thinking off (Qwen3: an empty <think></think> block; other models ignore it)."""
    return tk.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


class VLLMGenerator:
    """vLLM offline batch generation (one GPU). A request whose prompt does not fit max_model_len gets ""."""

    name = "vllm"

    def __init__(self, model: str, max_model_len: int = 16384, gpu_memory_utilization: float = 0.92,
                 dtype: str = "auto"):
        from vllm import LLM

        self.llm = LLM(model=model, dtype=dtype, max_model_len=max_model_len, seed=0, enable_prefix_caching=True,
                       gpu_memory_utilization=gpu_memory_utilization)
        self.tk, self.max_len = self.llm.get_tokenizer(), int(max_model_len)

    def generate(self, reqs: list[Request]) -> list[tuple[str, int, int]]:
        from vllm import SamplingParams

        prompts = [chat_prompt(self.tk, r.messages) for r in reqs]
        lens = [len(self.tk(p, add_special_tokens=False).input_ids) for p in prompts]
        ok = [i for i, r in enumerate(reqs) if lens[i] + r.max_tokens <= self.max_len]
        sps = [SamplingParams(max_tokens=reqs[i].max_tokens, seed=rr.stable_hash(reqs[i].key) % 2 ** 31, **SAMPLING)
               for i in ok]
        res = self.llm.generate([prompts[i] for i in ok], sps, use_tqdm=False) if ok else []
        out = [("", lens[i], 0) for i in range(len(reqs))]
        for i, o in zip(ok, res):
            out[i] = (o.outputs[0].text, len(o.prompt_token_ids), len(o.outputs[0].token_ids))
        return out


class HFGenerator:
    """transformers generate, batched, for a tiny local smoke test (CUDA, Apple MPS or CPU)."""

    name = "transformers"

    def __init__(self, model: str, device: str | None = None, batch_size: int = 4):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else
                              "mps" if torch.backends.mps.is_available() else "cpu")
        self.tk = AutoTokenizer.from_pretrained(model)
        self.tk.padding_side = "left"
        if self.tk.pad_token is None:
            self.tk.pad_token = self.tk.eos_token
        dtype = torch.float32 if self.dev == "cpu" else torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(self.dev).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tk.pad_token_id}
        self.bs = int(batch_size)

    def generate(self, reqs: list[Request]) -> list[tuple[str, int, int]]:
        torch, prompts = self.torch, [chat_prompt(self.tk, r.messages) for r in reqs]
        order = sorted(range(len(reqs)), key=lambda i: len(prompts[i]))
        out: list = [None] * len(reqs)
        for k in range(0, len(order), self.bs):
            idx = order[k: k + self.bs]
            enc = self.tk([prompts[i] for i in idx], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(self.dev)
            torch.manual_seed(rr.stable_hash(reqs[idx[0]].key) % 2 ** 31)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max(reqs[i].max_tokens for i in idx), do_sample=True,
                                          temperature=SAMPLING["temperature"], top_p=SAMPLING["top_p"],
                                          top_k=SAMPLING["top_k"], pad_token_id=self.tk.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:].tolist()
            for j, i in enumerate(idx):
                ids = new[j][: reqs[i].max_tokens]
                cut = next((p for p, t in enumerate(ids) if t in self.eos), len(ids))
                out[i] = (self.tk.decode(ids[:cut], skip_special_tokens=True),
                          int(enc["attention_mask"][j].sum()), cut)
        return out


def make_generator(args):
    """The one entry point for both backends; created only when a request is not in the cache."""
    if args.backend == "vllm":
        return VLLMGenerator(args.model, args.max_model_len, args.gpu_memory_utilization, args.dtype)
    if args.backend == "transformers":
        return HFGenerator(args.model, args.device, args.hf_batch)
    raise SystemExit(f"unknown backend {args.backend!r}")


class LazyGen:
    def __init__(self, factory):
        self.factory, self.gen = factory, None

    def ensure(self) -> None:
        if self.gen is None:
            t = time.time()
            self.gen = self.factory()
            log(f"[llm] {getattr(self.gen, 'name', 'generator')} ready in {time.time() - t:.0f} s")

    def generate(self, reqs):
        self.ensure()
        return self.gen.generate(reqs)


def llm_outputs(reqs: list[Request], gen, cache: LLMCache, stats: collections.Counter, batch: int) -> dict:
    """{key: reply text} for every request: from the cache, else generated (and cached) `batch` at a time."""
    todo = [r for r in reqs if cache.get(r) is None]
    stats["requests"] += len(reqs)
    stats["cached"] += len(reqs) - len(todo)
    if todo and hasattr(gen, "ensure"):
        gen.ensure()  # the model loads outside the timed generation
    for k in range(0, len(todo), max(1, batch)):
        part, t = todo[k: k + batch], time.time()
        outs = gen.generate(part)
        n_in = n_out = 0
        for r, (text, a, b) in zip(part, outs):
            cache.put(r, text, a, b)
            n_in, n_out = n_in + a, n_out + b
            stats[f"generated_{r.kind}"] += 1
            stats[f"output_tokens_{r.kind}"] += b
            stats[f"input_tokens_{r.kind}"] += a
        cache.flush()
        sec = time.time() - t
        stats["generated"] += len(part)
        stats["input_tokens"] += n_in
        stats["output_tokens"] += n_out
        stats["generate_seconds"] += sec
        log(f"[llm] {len(part):,} replies ({k + len(part):,}/{len(todo):,}): {n_in:,} prompt + {n_out:,} reply tokens"
            f" in {sec:.0f} s ({n_in / max(sec, 1e-9):,.0f} prompt and {n_out / max(sec, 1e-9):,.0f} reply tokens/s)")
    return {r.key: (cache.get(r) or {}).get("text", "") for r in reqs}


# ----------------------------------------------------------------------------------------------------------------
# Documents
# ----------------------------------------------------------------------------------------------------------------
class DocSource(rr.BookSource):
    """rr.BookSource (documents in file order, the mix's longdocs_lite rule replayed over every one) for any of the
    Common Pile repos in SOURCES."""

    def __init__(self, raw_dir: Path, source: str, count=None):
        spec = SOURCES[source]
        self.source, self.repo, self.allowed = source, spec["repo"], spec["licence"]
        self.info = rr.hub_info(self.repo)
        self.files = sorted((n, s) for n, s in self.info["sizes"].items() if n.endswith((".json.gz", ".jsonl.gz")))
        if not self.files:
            raise FileNotFoundError(f"{self.repo}: no .json.gz files")
        self.raw = Path(raw_dir) / f"{source}-{self.info['sha'][:12]}"
        self._prefix = {n: rr.HubPrefix(rr.hub_file_url(self.repo, n, self.info["sha"]), self.raw / n, s)
                        for n, s in self.files}
        self.fetched: dict[str, int] = {}
        self._val, self._marks = rr.LongdocsVal(count), []

    def _rows(self):
        for name, _ in self.files:
            for row in rr.gz_json_lines(self._prefix[name].chunks()):
                self.fetched[name] = max(self.fetched.get(name, 0), self._prefix[name].have())
                meta = row.get("metadata") or {}
                yield (str(row.get("id", "")), str(meta.get("title") or row.get("title") or ""),
                       str(meta.get("license") or ""), row.get("text") or "")

    def describe(self) -> dict:
        return {"source": self.source, "repo": self.repo, "revision": self.info["sha"],
                "license_tag": self.info["license_tag"], "licences_used": list(self.allowed),
                "files": [{"file": n, "bytes_total": s, "bytes_fetched": self.fetched[n]} for n, s in self.files
                          if n in self.fetched]}


def interleave(sources):
    """(source, document) round robin over the sources, each in its own file order."""
    its = [(s, s.books()) for s in sources]
    while its:
        for pair in list(its):
            try:
                doc = next(pair[1])
            except StopIteration:
                its.remove(pair)
                continue
            yield pair[0], doc


# ----------------------------------------------------------------------------------------------------------------
# Rows
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class Plan:
    """One planned row: the longest span the row can hold (`ids`, `text` and token `starts` / `ends` in the
    coordinates of `text`, which starts with `head`), its chunks, picked chunks and sections over the first L0
    tokens, and the LLM requests."""

    split: str
    key: str                  # source:document id@first character of the span in the document
    doc: str
    title: str
    head: str
    head_ids: list[int]
    text: str
    ids: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    L0: int
    chunk_tokens: int
    n_chunks: int
    picked: list[int]
    sections: list[tuple[int, int]]
    summary_only: bool
    requests: list[Request] = field(default_factory=list)

    @property
    def h(self) -> int:
        return len(self.head_ids)

    @property
    def max_len(self) -> int:
        return self.h + len(self.ids)

    def chunk(self, c: int) -> tuple[int, int]:
        return c * self.chunk_tokens, (c + 1) * self.chunk_tokens

    def bchar(self, i: int) -> int:
        """The character where span token i starts (i = 0, or i >= the head's length)."""
        if i == 0:
            return 0
        if i < self.h:
            raise ValueError("a boundary inside the head")
        return len(self.head) if i == self.h else int(self.ends[i - self.h - 1])

    def piece(self, a: int, b: int) -> str:
        return self.text[self.bchar(a): self.bchar(b)]

    def snap_end(self, top: int, floor: int) -> int | None:
        """The largest span length in [floor, top] whose last token ends a sentence (looked for 64 tokens down),
        else a word (512 tokens down), with a token boundary after it."""
        top = min(top, self.max_len)
        for sentence, reach in ((True, 64), (False, 512)):
            for u in range(top, max(floor, self.h + 1, top - reach) - 1, -1):
                v = u - self.h
                e = int(self.ends[v - 1])
                ok = rr._sentence_end(self.text, e) if sentence else (
                    e > 0 and self.text[e - 1] not in rr._WS and (e == len(self.text) or self.text[e] in rr._WS))
                if ok and (v == len(self.ids) or int(self.starts[v]) >= e):
                    return u
        return None


def plan_rows(src: str, doc_id: str, title: str, text: str, ids: list[int], offsets, tok, cfg: dict, args,
              split: str, final: list[int]) -> list[Plan]:
    """Up to cfg["spans_per_book"] non-overlapping planned rows of one document."""
    S, n, C, sec = cfg["seq_len"], len(ids), args.chunk_tokens, args.section_tokens
    if n < S or tok.eot in ids:
        return []
    starts, ends = [o[0] for o in offsets], [o[1] for o in offsets]
    arr = np.asarray(ids, dtype=np.uint16)
    n_spans = min(cfg.get("spans_per_book", 1), n // S)
    seg, plans = n // n_spans, []
    avail = S - 1 - len(final)
    for j in range(n_spans):
        rng = random.Random(f"{args.seed}|docqa|{S}|{src}:{doc_id}|{j}")
        span = rr._choose_span(text, starts, ends, j * seg, (j + 1) * seg, avail, rng, tok)
        if span is None:
            continue
        head, head_ids, t0, t1 = span
        if len(head_ids) >= min(C, sec) // 2:
            continue
        summary_only = rng.random() < args.summary_only_share

        def reserve(L: int) -> int:
            q = 0 if summary_only else pick_count(L // C, args.qa_share)
            return len(section_bounds(L, sec)) * SUMMARY_EST + q * QA_EST

        L0 = avail - reserve(avail)
        L0 = min(avail - reserve(L0), len(head_ids) + t1 - t0)
        c_begin = ends[t0 - 1] - len(head)
        c_stop = min(len(text), ends[t1 - 1] + 64)
        key = f"{src}:{doc_id}@{c_begin}"
        n_chunks = L0 // C
        p = Plan(split, key, doc_id, title, head, head_ids, text[c_begin:c_stop], arr[t0:t1].copy(),
                 np.asarray(starts[t0:t1], dtype=np.int64) - c_begin, np.asarray(ends[t0:t1], dtype=np.int64) - c_begin,
                 L0, C, n_chunks, [] if summary_only else pick_chunks(n_chunks, args.qa_share, f"{args.seed}|{doc_id}|{j}"),
                 section_bounds(L0, sec), summary_only)
        for c in p.picked:
            p.requests.append(Request(f"{key}|qa|{c}", "qa", qa_messages(p.piece(*p.chunk(c)), title), QA_MAX_TOKENS))
        for k, (a, b) in enumerate(p.sections):
            p.requests.append(Request(f"{key}|summary|{k}", "summary",
                                      summary_messages(p.piece(a, b), title, k + 1, len(p.sections)),
                                      SUMMARY_MAX_TOKENS))
        plans.append(p)
    return plans


def assemble(p: Plan, replies: dict, tok, S: int, final: list[int]):
    """(row, row metadata, counts) of a planned row from its replies; (None, None, counts) when nothing is usable."""
    cnt: collections.Counter = collections.Counter()
    qas, sums = [], []
    for c in p.picked:
        q, a, why = check_qa(replies.get(f"{p.key}|qa|{c}"), p.piece(*p.chunk(c)))
        cnt[f"qa_dropped_{why}" if why else "qa_kept"] += 1
        if not why:
            qas.append((c, q, a))
    for k in range(len(p.sections)):
        s, why = check_summary(replies.get(f"{p.key}|summary|{k}"))
        cnt[f"summary_dropped_{why}" if why else "summary_kept"] += 1
        if not why:
            sums.append((k, s))
    while True:  # the span fills what the block leaves; what a shorter span no longer holds is dropped
        qas = order_questions(qas, p.key)  # (again after a drop: the halves are those of the questions kept)
        s_txt = [f"\n\nSummary of part {k + 1}: {s}" for k, s in sums]
        q_txt = [f"\n\nQuestion: {q}\nAnswer:" for _, q, _ in qas]
        a_txt = [f" {a}" for _, _, a in qas]
        enc = tok.encode_batch(s_txt + q_txt + a_txt) if sums or qas else []
        L = min(S - 1 - len(final) - sum(len(x) for x in enc), p.max_len)
        keep_q = [x for x in qas if p.chunk(x[0])[1] <= L]
        keep_s = [x for x in sums if p.sections[x[0]][0] + TRIM_KEEP * (p.sections[x[0]][1] - p.sections[x[0]][0]) <= L]
        if len(keep_q) == len(qas) and len(keep_s) == len(sums):
            break
        cnt["qa_dropped_trimmed"] += len(qas) - len(keep_q)
        cnt["summary_dropped_trimmed"] += len(sums) - len(keep_s)
        cnt["qa_kept"] -= len(qas) - len(keep_q)
        cnt["summary_kept"] -= len(sums) - len(keep_s)
        qas, sums = keep_q, keep_s
    if not qas and not sums:
        cnt["rows_dropped_empty_block"] += 1
        return None, None, cnt
    need = max([p.chunk(c)[1] for c, _, _ in qas] +
               [math.ceil(p.sections[k][0] + TRIM_KEEP * (p.sections[k][1] - p.sections[k][0])) for k, _ in sums])
    u = p.snap_end(L, need)
    if u is None:
        cnt["rows_dropped_no_end"] += 1
        return None, None, cnt
    v = u - p.h
    span_text = p.text[len(p.head): int(p.ends[v - 1])]
    parts, texts = [p.head_ids, p.ids[:v]], [p.head, span_text]
    pos = 1 + u
    q_char = len(p.head) + len(span_text)
    s_ids, q_ids, a_ids = enc[: len(sums)], enc[len(sums): len(sums) + len(qas)], enc[len(sums) + len(qas):]
    meta_s, qa = [], []
    for (k, s), ids_, t in zip(sums, s_ids, s_txt):
        parts.append(ids_)
        texts.append(t)
        a, b = p.sections[k]
        meta_s.append({"part": k + 1, "summary": s, "section_tokens": [1 + a, 1 + min(b, u)], "at": pos})
        pos += len(ids_)
    for (c, q, a), qi, ai, qt, at in zip(qas, q_ids, a_ids, q_txt, a_txt):
        parts += [qi, ai]
        texts += [qt, at]
        ans = pos + len(qi)
        ca, cb = p.chunk(c)
        qa.append({"question": q, "answer": a, "chunk": c, "chunk_tokens": [1 + ca, 1 + cb], "answer_pos": ans,
                   "distance": ans - (1 + cb)})
        pos = ans + len(ai)
    parts.append(final)
    texts.append("\n\n")
    info = {"questions": len(qas), "summaries": len(sums), "sections": len(p.sections), "chunks": p.n_chunks,
            "picked_chunks": len(p.picked), "summary_only_rows": int(p.summary_only),
            "rows_without_questions": int(not qas), "span_tokens": u, "block_tokens": pos - 1 - u,
            "tail_after_planned_span": u - p.L0}
    row = rr.finish_row(tok, S, parts, texts, q_char, qa, info)
    meta = {"split": p.split, "key": p.key, "doc": p.doc, "title": p.title, "span_tokens": u,
            "block_start": 1 + u, "summary_only": p.summary_only, "summaries": meta_s, "qa": qa}
    return row, meta, cnt


class DocqaStats(rr.SplitStats):
    """rr.SplitStats, with the joint tokenization check on every CHECK_EVERY-th row (every row by default)."""

    def add(self, row: rr.Row) -> None:
        if self.rows % CHECK_EVERY == 0:
            body = row.ids[1: row.n].tolist()
            self.checked += 1
            self.mismatched += not (self.tok.encode(row.text) == body and self.tok.decode(body) == row.text)
        self.rows += 1
        self.content += row.n
        self.text_bytes += len(row.text.encode("utf-8"))
        self.items.append(len(row.qa))
        self.fills.append(row.n / self.seq_len)
        self.dist += [q["distance"] for q in row.qa]
        for k, v in row.info.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                self.counts[k] += v


def licence_ok(source, licence: str) -> bool:
    return any(x in licence.lower() for x in getattr(source, "allowed", ("public domain",)))


def build_set(name: str, cfg: dict, sources: list, tok, out: Path, args, gen, cache: LLMCache) -> dict:
    S, splits = cfg["seq_len"], ("val", "train")
    rows = {"train": target_rows(cfg), "val": int(cfg["val_rows"])}
    writers = {s: rr.ShardWriter(out, f"{name}_{s}", S, rr._shard_cap(s, args.shard_tokens, rows, S)) for s in splits}
    stats = {s: DocqaStats(tok, S) for s in splits}
    used: dict[str, list] = {s: [] for s in splits}
    c, llm = collections.Counter(), collections.Counter()
    final = tok.encode("\n\n")
    side_path = out / f"{name}.rows.jsonl.tmp"
    side = open(side_path, "w", encoding="utf-8")
    pending, pending_rows, est = [], {s: 0 for s in splits}, [0]
    per_row = estimate_requests(cfg, args)
    last = [0.0]

    def full(split: str, ahead: bool = False) -> bool:
        return writers[split].rows + (pending_rows[split] if ahead else 0) >= rows[split]

    def flush() -> None:
        plans = []
        for k in range(0, len(pending), 8):  # tokenized 8 documents at a time: offsets of long books are large
            group = pending[k: k + 8]
            for (split, src, doc_id, title, text), (ids, offs) in zip(group, tok.encode_offsets([g[4] for g in group])):
                made = plan_rows(src, doc_id, title, text, ids, offs, tok, cfg, args, split, final)
                c["docs_under_seq_len" if len(ids) < S else "docs_planned" if made else "docs_without_span"] += 1
                plans += made
        pending.clear()
        for s in splits:
            pending_rows[s] = 0
        est[0] = 0
        reqs = [r for p in plans for r in p.requests]
        if not plans:
            return
        log(f"[{name}] {len(plans)} planned rows, {len(reqs):,} LLM requests")
        replies = llm_outputs(reqs, gen, cache, llm, args.gen_batch)
        for p in plans:
            if full(p.split):
                c["planned_rows_unused"] += 1
                continue
            row, meta, cnt = assemble(p, replies, tok, S, final)
            c.update(cnt)
            if row is None:
                continue
            meta["row"] = writers[p.split].rows
            writers[p.split].add(row.ids)
            stats[p.split].add(row)
            side.write(json.dumps(meta, ensure_ascii=False) + "\n")
            if not used[p.split] or used[p.split][-1] != p.doc:
                used[p.split].append(p.doc)
        side.flush()
        log(f"[{name}] docs seen {c['docs_seen']:,}; rows " +
            ", ".join(f"{s} {writers[s].rows:,}/{rows[s]:,}" for s in splits))

    taken = 0
    for source, (doc_id, title, licence, text, mix_val) in interleave(sources):
        if all(full(s) for s in splits) or (args.max_books and taken >= args.max_books):
            break
        c["docs_seen"] += 1
        if mix_val or rr.book_held_out(doc_id, text):  # validation in the training mix: never used here
            c["docs_held_out_longdocs_rule" if mix_val else "docs_held_out_hash_rule"] += 1
            continue
        if not licence_ok(source, licence):
            c["docs_other_licence"] += 1
            continue
        b = rr.book_bucket(doc_id)
        split = next(s for s in splits if BUCKETS[s][0] <= b < BUCKETS[s][1])
        if full(split, ahead=True):
            continue
        if len(text) < 2 * S:  # under two characters per token: it cannot hold seq_len tokens of prose
            c["docs_under_seq_len"] += 1
            continue
        pending.append((split, getattr(source, "source", "docs"), doc_id, title, text))
        pending_rows[split] += cfg.get("spans_per_book", 1)
        est[0] += per_row["requests_per_row"] * cfg.get("spans_per_book", 1)
        taken += 1
        if est[0] >= args.batch_requests or len(pending) >= 256:
            flush()
        elif time.time() - last[0] > 30:
            last[0] = time.time()
            log(f"[{name}] docs seen {c['docs_seen']:,}, {len(pending)} waiting")
    flush()
    side.close()
    os.replace(side_path, out / f"{name}.rows.jsonl")
    res = {}
    for s in splits:
        writers[s].close()
        res[s] = {**stats[s].summary(writers[s]), "target_rows": rows[s], "target_met": full(s),
                  "docs": len(used[s]), "doc_ids": used[s]}
        if not full(s):
            log(f"[{name}] !! {s}: {writers[s].rows:,} of {rows[s]:,} rows: the documents ran out")
    res["docs"] = dict(sorted(c.items()))
    res["llm"] = dict(sorted(llm.items()))
    return res


# ----------------------------------------------------------------------------------------------------------------
# Sizes
# ----------------------------------------------------------------------------------------------------------------
def target_rows(cfg: dict) -> int:
    return max(1, round(cfg["tokens"] / cfg["seq_len"]))


def estimate_requests(cfg: dict, args, qa_out: int = 60, summary_out: int = 80, prompt_tokens: int = 230,
                      llm_tokens_per_token: float = 1.0) -> dict:
    """The LLM work of a set, planned as the builder plans a row (before any drop): requests, prompt and reply
    tokens. `llm_tokens_per_token`: generator tokens per SmolLM2 token of document text."""
    S, C, sec = cfg["seq_len"], args.chunk_tokens, args.section_tokens
    avail = S - 3
    L0 = avail
    for _ in range(2):
        L0 = avail - (len(section_bounds(L0, sec)) * SUMMARY_EST + pick_count(L0 // C, args.qa_share) * QA_EST)
    n_sec, n_q = len(section_bounds(L0, sec)), pick_count(L0 // C, args.qa_share)
    rows = target_rows(cfg) + int(cfg["val_rows"])
    q = rows * (1 - args.summary_only_share) * n_q
    s = rows * n_sec
    prompt = q * (C * llm_tokens_per_token + prompt_tokens) + s * (L0 / n_sec * llm_tokens_per_token + prompt_tokens)
    return {"rows": rows, "seq_len": S, "planned_span": L0, "sections_per_row": n_sec, "questions_per_row": n_q,
            "requests_per_row": n_sec + n_q * (1 - args.summary_only_share),
            "qa_requests": round(q), "summary_requests": s, "prompt_tokens": round(prompt),
            "reply_tokens": round(q * qa_out + s * summary_out)}


def set_config(name: str, args, sets: dict | None = None) -> dict:
    sets = sets or SETS
    m = re.fullmatch(r"docqa_(\d+)k", name)
    if name in sets:
        cfg = dict(sets[name])
    elif m:
        cfg = {"seq_len": int(m.group(1)) * 1024, "tokens": 0.0, "val_rows": 4, "spans_per_book": 1}
    else:
        raise SystemExit(f"unknown set {name!r}: {list(sets)} or docqa_<n>k")
    if args.tokens:
        cfg["tokens"] = float(args.tokens)
    if args.val_rows is not None:
        cfg["val_rows"] = int(args.val_rows)
    if cfg["tokens"] <= 0:
        raise SystemExit(f"{name}: give its target with --tokens")
    return cfg


# ----------------------------------------------------------------------------------------------------------------
# The build
# ----------------------------------------------------------------------------------------------------------------
def run(args, sources=None, tok=None, gen=None, sets: dict | None = None) -> dict:
    """Build the sets that have no done.json yet. `sources`, `tok`, `gen`, `sets`: stand-ins for the tests."""
    out = Path(args.out)
    names = [n for n in (args.only.split(",") if args.only else list(sets or SETS)) if n]
    cfgs = {n: set_config(n, args, sets) for n in names}
    if args.estimate:
        est = {n: estimate_requests(cfgs[n], args) for n in names}
        print(json.dumps(est, indent=2))
        return {"estimate": est}
    out.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not (out / f"{n}.done.json").exists()]
    for n in names:
        if n not in todo:
            log(f"[{n}] done.json exists - skipped")
    if not todo:
        return {"built": [], "skipped": names}
    tok = tok or rr.load_tokenizer(args.tokenizer)
    raw = out / RAW_DIR
    sources = sources or [DocSource(raw, s) for s in args.sources.split(",") if s]
    gen = gen or LazyGen(lambda: make_generator(args))
    for name in todo:
        cfg, t0 = cfgs[name], time.time()
        for stale in list(out.glob(f"{name}_train_*.bin*")) + list(out.glob(f"{name}_val_*.bin*")):
            stale.unlink()  # a set without done.json is rebuilt from scratch (its LLM replies come from the cache)
        log(f"[{name}] {target_rows(cfg):,} train + {cfg['val_rows']} val rows of {cfg['seq_len']:,} tokens; "
            f"plan: {json.dumps(estimate_requests(cfg, args))}")
        cache = LLMCache(out / CACHE_DIR / f"{name}.jsonl", args.model)
        try:
            res = build_set(name, cfg, sources, tok, out, args, gen, cache)
        finally:
            cache.close()
        tr, va, sec = res["train"], res["val"], time.time() - t0
        joint = {"rows": tr["joint_check"]["rows"] + va["joint_check"]["rows"],
                 "mismatched": tr["joint_check"]["mismatched"] + va["joint_check"]["mismatched"]}
        if joint["mismatched"]:
            log(f"[{name}] !! {joint['mismatched']} row(s) are not the tokenizer's own tokenization of their text")
        n_rows = tr["n_rows"] + va["n_rows"]
        done = {"name": name, "kind": "docqa", "seq_len": cfg["seq_len"], "eot": tok.eot, "tokenizer": tok.name,
                "vocab": tok.vocab, "rule": "stream", "rows": tr["n_rows"], "tokens": tr["tokens"],
                "shards": [x["file"] for x in tr["shards"]], "val_shards": [x["file"] for x in va["shards"]],
                "target_tokens": cfg["tokens"], "text_bytes": tr["text_bytes"],
                "items_per_row": tr["items_per_row"], "items_are": "questions per row",
                "answer_distance": tr["answer_distance"],
                "answer_distance_is": "tokens from the end of the chunk a question was written from to the first "
                                      "token of its answer",
                "joint_check": joint, "seconds": round(sec, 2),
                "speed": {"rows_per_s": round(n_rows / max(sec, 1e-9), 4), "of": "train and val rows over the set's "
                          "wall time, downloads and generation included"},
                "train": tr, "val": va,
                "generator": {"model": args.model, "backend": args.backend, "prompt_version": PROMPT_VERSION,
                              "thinking": False, "sampling": SAMPLING,
                              "max_tokens": {"qa": QA_MAX_TOKENS, "summary": SUMMARY_MAX_TOKENS},
                              "prompts": {"qa_system": QA_SYSTEM, "qa_user": QA_USER,
                                          "summary_system": SUMMARY_SYSTEM, "summary_user": SUMMARY_USER},
                              "cache": f"{CACHE_DIR}/{name}.jsonl"},
                "llm": res["llm"],
                "parameters": {"seed": args.seed, "chunk_tokens": args.chunk_tokens,
                               "section_tokens": args.section_tokens, "qa_share": args.qa_share,
                               "summary_only_share": args.summary_only_share, "val_rows": cfg["val_rows"],
                               "spans_per_book": cfg.get("spans_per_book", 1), "shard_tokens": int(args.shard_tokens),
                               "max_answer_words": MAX_ANSWER_WORDS, "copy_words": COPY_WORDS,
                               "planned_block_tokens": {"summary": SUMMARY_EST, "question": QA_EST},
                               "trim_keep_section_share": TRIM_KEEP, "banned_strings_checked": rr.BANNED,
                               "banned_in_summaries": _RULER_BANNED, "docs_skipped_when": rr.HELD_OUT_RULES,
                               "buckets": {k: list(v) for k, v in BUCKETS.items()},
                               "bucket": "stable_hash(id) // 1_000_000 % 100", "max_books": args.max_books,
                               "row_text": "<span>\\n\\nSummary of part k: ...\\n\\nQuestion: ...\\nAnswer: ...\\n\\n"},
                "hub": [s.describe() for s in sources], "docs": res["docs"],
                "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        tmp = out / f"{name}.done.json.tmp"
        tmp.write_text(json.dumps(done, indent=2))
        os.replace(tmp, out / f"{name}.done.json")
        log(f"[{name}] done: {tr['n_rows']:,} train + {va['n_rows']:,} val rows, {tr['tokens']:,} train tokens, "
            f"{tr['items_per_row'].get('mean', 0)} questions per row, {sec:.0f} s; LLM {json.dumps(res['llm'])}")
    for s in sources:
        s.cleanup()
    shutil.rmtree(raw, ignore_errors=True)
    return {"built": todo, "skipped": [n for n in names if n not in todo]}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="directory of the shard sets")
    ap.add_argument("--only", default="", help=f"comma-separated sets: {','.join(SETS)} (default: both) or docqa_<n>k")
    ap.add_argument("--tokens", type=float, default=0.0, help="train-token target of every named set (default: its own)")
    ap.add_argument("--val_rows", type=int, default=None, help="val rows of every named set (default: its own)")
    ap.add_argument("--sources", default="gutenberg", help=f"comma-separated, of {','.join(SOURCES)}")
    ap.add_argument("--chunk_tokens", type=int, default=CHUNK_TOKENS)
    ap.add_argument("--section_tokens", type=int, default=SECTION_TOKENS)
    ap.add_argument("--qa_share", type=float, default=QA_SHARE, help="share of a row's chunks that get a question")
    ap.add_argument("--summary_only_share", type=float, default=SUMMARY_ONLY_SHARE)
    ap.add_argument("--max_books", type=int, default=0, help="stop after this many documents are taken (smoke)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M", help="Hub id, or a folder with tokenizer.json")
    ap.add_argument("--shard_tokens", type=float, default=rr.SHARD_TOKENS)
    ap.add_argument("--backend", default="vllm", choices=("vllm", "transformers"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max_model_len", type=int, default=16384, help="vllm")
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.92, help="vllm")
    ap.add_argument("--dtype", default="auto", help="vllm (auto: the checkpoint's, bf16 for Qwen3-8B)")
    ap.add_argument("--device", default=None, help="transformers: cuda, mps or cpu (default: the best there is)")
    ap.add_argument("--hf_batch", type=int, default=4, help="transformers: prompts per generate call")
    ap.add_argument("--batch_requests", type=int, default=1024, help="LLM requests planned before they are sent")
    ap.add_argument("--gen_batch", type=int, default=512, help="requests per generator call (the cache is saved after each)")
    ap.add_argument("--estimate", action="store_true", help="print the planned LLM work of the sets and stop")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"  # anonymous: no stored token is ever sent
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    run(parse_args(argv))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
