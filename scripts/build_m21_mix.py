"""Build the m21mix_v1 pretraining mix (E38): open Hugging Face text datasets -> token shards, no human step.

Reads a recipe (data/mix_recipes/m21_mix_v1.json), and for every source: lists the Hub files anonymously, reads them
in a fixed order one at a time, tokenizes with the SmolLM2 tokenizer (HuggingFaceTB/SmolLM2-135M, 49,152 ids,
<|endoftext|> = 0), and writes token shards in the layout of data/bin_token_dataset.py (256 int32 header
[20240520, 1, n_tokens], then uint16 ids; <|endoftext|> STARTS every document and appears nowhere else):

  DIR/<name>_train_NNNNNN.bin   at most 100,000,000 tokens each; a document is never split across shards
  DIR/<name>_val_000000.bin     the held-out documents (never in train)
  DIR/<name>.done.json          written LAST: tokens, documents, shards (with token counts), raw files read, UTF-8
                                bytes of the text (for bits per byte), length histogram, rows available per row rule
  DIR/tokenizer/                the tokenizer, pad_token = eos_token
  DIR/mix.json                  every source's done.json + the recipe's phases, each with a "supply" report

Resumable: a source with a done.json is skipped; a source without one is rebuilt from scratch (same order, same
result). A source that fails does not stop the others; the exit code is then non-zero.

Source kinds (recipe "kind"):
  docs       one row = one document (column "text"); optional row filter on a column, min_tokens / max_tokens per
             document (outside -> dropped; min_tokens is how the 16k and 64k tiers are made), and a cheap pre-filter:
             a text shorter than min_tokens x 2 characters is not tokenized.
  repo_pack  rows are source files with a repository name and a path; the files of one repository (within one
             reading round) are sorted by path and rendered
             "# Repository: <name>\\n\\n## File: <path>\\n<code>\\n\\n..."; a pack holds at most max_tokens (then a
             new pack of the same repository starts) and is kept from min_tokens up.
  chat       rows with a "messages" list; one conversation = one document, rendered with the tokenizer's chat template
             (SmolLM2-135M has none: ChatML, "<|im_start|>role\\ncontent<|im_end|>\\n", is used and saved with the
             tokenizer).
  trace      a worked reasoning trace (E42, m21mix_v6): one row = one plain-text document
             "Question:\\n<problem>\\n\\nReasoning:\\n<reasoning>\\n\\nAnswer:\\n<final answer>". The recipe maps the
             columns: "question_column" (a string, or a list of messages: the one user turn) and "response_column" (a
             string, or a list of messages: the last assistant turn), "role_key" / "content_key" for message lists.
             The reasoning is what lies inside <think> ... </think>, the answer what follows the last </think>; the
             tags, chat-template markers (<|im_start|>role, <|eot_id|>, <｜Assistant｜>, ...) and the recipe's
             "question_strip" patterns (instruction boilerplate) are removed. Dropped (and counted): a reasoning that
             never closes (no </think>), an empty reasoning or answer, a question under "min_question_chars" (10;
             OpenCodeReasoning-2 leaves its questions as "-"), a multi-turn conversation, more than "max_per_problem"
             solutions of one problem, and a document that shares a 13-gram with a test item (decontamination,
             below). The held-out rule hashes the problem, so every solution of a problem is on the same side.
             Sources that keep the reasoning and the answer in their own columns (OpenMathInstruct-2: problem /
             generated_solution / expected_answer; SYNTH: query / synthetic_reasoning / synthetic_answer) set
             "reasoning_column" and "answer_column" instead of "response_column"; no <think> tags are then needed.
  docs sources with "decontaminate": true are checked against the same test n-grams (opt-in: web text is not).
  tools      (E42a main stage, m21mix_v8) conversations with tools — tool calling, coding-agent runs — in one
             plain-text layout (Tools / System / User / Assistant with <tool_call> blocks / Tool result), hidden
             reasoning dropped, long runs split at turn boundaries (ToolsRenderer). trace sources may set
             "reasoning": "none" for request -> solution pairs (Question / Answer).
  external   built by another script (or an earlier mix version: "built_in"); never built here, but listed in
             mix.json when its done.json is in DIR.
  Any source may set "decontaminate": "tokens": every document it writes is checked against the recipe's test sets
  by 13-token windows (TokenDecontam; the rule scripts/check_test_overlap.py --index scans and scrubs by).

Decontamination (recipe "decontamination": {"ngram": 13, "tests": [{"name", "repo", "files", "fields"}, ...]}): the
word n-grams (lower-cased, split on whitespace) of every field of every test item are hashed once into
DIR/decontam_<n>gram.npz (+ .json: items, n-grams and fields too short per test set); a trace document sharing one
n-gram with them is dropped, counted per test set in its done.json ("counters": decontam_drop_<test>). Built by the
first source that needs it (a file lock), or up front with --decontam-only.

Repeats (a phase's train entry "repeat": r, default 1): the phase may read that source up to r times. The supply
report counts rows_available x r against rows_needed; the trainer's loader must honour the same field (E42).

Held-out split: a document is held out when a stable hash of its id (or its text, or its repository) falls in the
lowest `val_fraction` (0.5 %). Held-out documents go to the val shard until it holds `val_tokens` (2M) and, for
sources with min_tokens, 40 documents; later ones are dropped, so a held-out document is never trained on.
"heldout": "longdocs_lite" replays scripts/build_longdocs_lite.py's own rule instead (every 100th document that has
>= 40,960 characters and >= 16,384 GPT-2 tokens, in file order), so the documents that were validation there stay
validation here.

Usage:
  uv run python scripts/build_m21_mix.py --recipe data/mix_recipes/m21_mix_v1.json --out DIR --list
  uv run python scripts/build_m21_mix.py --recipe data/mix_recipes/m21_mix_v1.json --out DIR --scale 0.001   # smoke
  uv run python scripts/build_m21_mix.py --recipe data/mix_recipes/m21_mix_v1.json --out DIR --only books --no-mix
  uv run python scripts/build_m21_mix.py --recipe data/mix_recipes/m21_mix_v1.json --out DIR --mix-only
  uv run python scripts/build_m21_mix.py --recipe data/mix_recipes/m21_mix_v6.json --out DIR --decontam-only
On a node: infra/aws/jobs/m21_data_build.sh (sources in parallel processes, each synced to S3 when it is done).
"""
from __future__ import annotations

import argparse
import contextlib
import fnmatch
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

MAGIC, VERSION, HEADER_INTS = 20240520, 1, 256
SHARD_TOKENS = 100_000_000
HIST = (4096, 16384, 65536, 131072)  # length histogram: documents and tokens at >= these many tokens
ROW_LENS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)  # rows available are recorded for these seq_len
DEFAULTS = {"val_fraction": 0.005, "val_tokens": 2_000_000, "val_min_docs": 40, "min_chars_per_token": 2.0,
            "round_chars": 12e9}  # a recipe's "defaults" override these; a source's own field overrides both
CHATML = ("{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + "
          "'<|im_end|>' + '\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")
RETRIES = 6
BATCH_DOCS, BATCH_CHARS, BATCH_ROWS = 512, 16_000_000, 50_000
_sleep = time.sleep  # tests replace it


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg: str) -> None:
    print(f"[{utc()}] {msg}", flush=True)


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------------------------
# Hub access: retries, listing, one raw file at a time
# ----------------------------------------------------------------------------------------------------------------
def is_transient(e: BaseException) -> bool:
    """A network or server error worth another try (not: missing / gated / private, nor a bug in a recipe)."""
    status = getattr(getattr(e, "response", None), "status_code", None)
    if status is not None:
        return status in (408, 425, 429) or status >= 500
    if type(e).__name__ == "LocalEntryNotFoundError":  # huggingface_hub: the Hub did not answer (no cached copy)
        return True
    if isinstance(e, (FileNotFoundError, PermissionError, NotADirectoryError, IsADirectoryError)):
        return False
    if isinstance(e, (ConnectionError, TimeoutError, EOFError, OSError)):
        return True
    return type(e).__module__.split(".")[0] in ("requests", "urllib3", "httpx", "httpcore", "aiohttp", "zlib",
                                                "zstandard")


def backoff(e: BaseException, k: int) -> float:
    """Seconds to wait after failure k (0-based): doubling from 2 s up to 2 min; after a rate limit (HTTP 429) from
    1 min up to 5 min, as the Hub's limit windows are minutes long (2026-12-19: anonymous range reads were refused for
    several minutes, longer than six quick tries)."""
    if getattr(getattr(e, "response", None), "status_code", None) == 429:
        return min(300.0, 60.0 * 2 ** k)
    return min(120.0, 2.0 * 2 ** k)


def retry(fn, what: str, tries: int = RETRIES):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if not is_transient(e) or k == tries - 1:
                raise
            wait = backoff(e, k)
            log(f"retry {k + 1}/{tries - 1} in {wait:.0f} s: {what}: {type(e).__name__}: {str(e)[:200]}")
            _sleep(wait)


def hub_token(spec: dict):
    """False (send no token) for public sources; for a source marked "gated": true, the token in HF_TOKEN (the node
    job reads it from AWS Secrets Manager). A gated source without a token fails loudly in its own build. A public
    source marked "token_if_set": true sends HF_TOKEN when there is one (the Hub's limits for signed-in reads are
    higher than for anonymous ones), and reads anonymously when there is none."""
    if not spec.get("gated"):
        if spec.get("token_if_set"):
            return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or False
        return False
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not tok:
        raise PermissionError(f"{spec.get('repo')} is gated: set HF_TOKEN (the node job reads mrcogito/hf-token)")
    return tok


class Raw:
    """Raw files of a source: a public Hub dataset repo read anonymously, or a local directory ("local").

    mode "download": a Hub file is downloaded whole to raw_dir, read, then deleted (bounded disk).
    mode "stream":   a Hub file is read over HTTP as far as needed (small builds: nothing is downloaded whole).
    """

    def __init__(self, raw_dir: Path, mode: str = "download"):
        self.raw_dir, self.mode = Path(raw_dir), mode
        self._lists: dict[str, dict[str, int]] = {}
        self._fs = None

    def listing(self, spec: dict) -> dict[str, int]:
        """{path: bytes} of every file of the source's repo (or local directory). "list_path" (a folder or a list of
        folders): only the files under it, listed folder by folder (a repo of more than 100,000 files, such as
        allenai/dolma3.5_pool, lists only its first 100,000 in one call)."""
        if spec.get("local"):
            root = Path(spec["local"])
            if not root.is_dir():
                raise FileNotFoundError(f"local source directory {root} does not exist")
            return {str(p.relative_to(root)): p.stat().st_size for p in sorted(root.rglob("*")) if p.is_file()}
        repo = spec["repo"]
        sub = spec.get("list_path")
        if sub:
            subs = [sub] if isinstance(sub, str) else list(sub)
            key = repo + "::" + ",".join(subs)
            if key not in self._lists:
                from huggingface_hub import HfApi

                tok = hub_token(spec)

                def go_tree():
                    api, got = HfApi(token=tok), {}
                    for p in subs:
                        for it in api.list_repo_tree(repo, path_in_repo=p, repo_type="dataset", recursive=True,
                                                     token=tok):
                            if getattr(it, "size", None) is not None:  # a file (folders have no size)
                                got[it.path] = int(it.size)
                    return got

                self._lists[key] = retry(go_tree, f"list {repo} {subs}")
            return self._lists[key]
        if repo not in self._lists:
            from huggingface_hub import HfApi

            tok = hub_token(spec)

            def go():
                info = HfApi(token=tok).dataset_info(repo, files_metadata=True, token=tok)
                if (getattr(info, "gated", False) or getattr(info, "private", False)) and tok is False:
                    raise PermissionError(f"{repo} is gated or private: mark the source \"gated\": true and set HF_TOKEN")
                return {s.rfilename: int(s.size or 0) for s in info.siblings}

            self._lists[repo] = retry(go, f"list {repo}")
        return self._lists[repo]

    @contextlib.contextmanager
    def open(self, spec: dict, path: str):
        """A seekable binary file object for one raw file."""
        if spec.get("local"):
            with open(Path(spec["local"]) / path, "rb") as f:
                yield f
        elif self.mode == "stream":
            tok = hub_token(spec)
            if tok is not False:   # a gated source: its own filesystem object, with the token
                from huggingface_hub import HfFileSystem

                fs = HfFileSystem(token=tok)
            else:
                if self._fs is None:
                    from huggingface_hub import HfFileSystem

                    self._fs = HfFileSystem(token=False)
                fs = self._fs
            # parquet: the reader asks for the byte ranges it needs (pyarrow buffers them); else: read ahead
            kw = ({"block_size": 1 << 20, "cache_type": "none"} if path.endswith(".parquet")
                  else {"block_size": 8 << 20, "cache_type": "readahead"})
            f = retry(lambda: fs.open(f"datasets/{spec['repo']}/{path}", "rb", **kw), f"open {path}")
            try:
                yield f
            finally:
                f.close()
        else:
            from huggingface_hub import hf_hub_download

            local_dir = self.raw_dir / spec["name"]
            local = retry(lambda: hf_hub_download(spec["repo"], path, repo_type="dataset", token=hub_token(spec),
                                                  local_dir=str(local_dir)), f"download {spec['repo']}/{path}")
            try:
                with open(local, "rb") as f:
                    yield f
            finally:
                with contextlib.suppress(OSError):
                    os.remove(local)


def parse_rows(f, path: str, columns: list[str]):
    """Rows of one raw file as dicts: parquet (only `columns`, in small batches) or JSON lines (.gz / .zst / plain)."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        # buffer_size: a column chunk is read in pieces as rows are asked for (some files are ONE 3 GB row group)
        pf = pq.ParquetFile(f, buffer_size=4 << 20, pre_buffer=False)
        names = pf.schema_arrow.names
        missing = [c for c in columns if c not in names]
        if missing:
            raise KeyError(f"{path}: no column {missing}; the file has {names}")
        for batch in pf.iter_batches(batch_size=256, columns=columns):
            yield from batch.to_pylist()
        return
    if path.endswith(".gz"):
        stream = gzip.open(f, "rb")
    elif path.endswith(".zst"):
        import zstandard

        stream = zstandard.ZstdDecompressor().stream_reader(f)
    elif path.endswith((".jsonl", ".json")):
        stream = f
    else:
        raise ValueError(f"{path}: unknown raw file type (parquet, .jsonl, .json.gz, .jsonl.gz, .jsonl.zst)")
    for line in io.TextIOWrapper(stream, encoding="utf-8"):
        if line.strip():
            yield json.loads(line)


def read_rows(raw: Raw, spec: dict, path: str, columns: list[str]):
    """parse_rows with retries: after a transient error the file is opened again and the rows already given skipped."""
    given, fails, given_at_fail = 0, 0, -1
    while True:
        try:
            with raw.open(spec, path) as f:
                for i, row in enumerate(parse_rows(f, path, columns)):
                    if i < given:
                        continue
                    given += 1
                    yield row
            return
        except Exception as e:  # noqa: BLE001
            if given > given_at_fail:
                fails, given_at_fail = 0, given
            if not is_transient(e) or fails >= RETRIES - 1:
                raise
            fails += 1
            wait = backoff(e, fails - 1)
            log(f"[{spec['name']}] retry {fails}/{RETRIES - 1} in {wait:.0f} s after {given:,} rows of {path}: "
                f"{type(e).__name__}: {str(e)[:200]}")
            _sleep(wait)


def get_path(row, dotted: str):
    cur = row
    for k in dotted.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def as_filters(f) -> list[dict]:
    return [] if not f else ([f] if isinstance(f, dict) else list(f))


def passes(row: dict, filters: list[dict]) -> bool:
    """Row filter: {"column": c, "min": x} (value >= x), "max" (value <= x), "in" (value in list), "prefix" (a string
    value starting with one of a list). "json": a dotted path inside a column that holds a JSON string
    (OpenCodeInstruct's llm_judgement). None (or JSON that does not parse) fails."""
    for flt in filters:
        v = get_path(row, flt["column"])
        if v is not None and flt.get("json"):
            try:
                v = get_path(json.loads(v) if isinstance(v, str) else v, flt["json"])
            except (ValueError, TypeError):
                v = None
        if v is None:
            return False
        if "prefix" in flt and not (isinstance(v, str) and v.startswith(tuple(flt["prefix"]))):
            return False
        if "min" in flt and not v >= flt["min"]:
            return False
        if "max" in flt and not v <= flt["max"]:
            return False
        if "in" in flt and v not in flt["in"]:
            return False
    return True


def resolve_parts(spec: dict, listing: dict[str, int]) -> list[dict]:
    """The source's parts: [{"files": [(path, bytes)], "cum_share": float, "filter": [...], "label": str}].

    A source has either "files" (one part) or "parts": [{"share": s, "files": ...}]. "files" is a glob or a list of
    globs over the repo's file paths; each glob's matches are sorted and the globs are read round-robin (one file of
    each in turn), so several directories mix evenly. Part i is read until the train split holds
    target x (share_1 + ... + share_i) tokens.
    """
    parts = spec.get("parts") or [{"share": 1.0, "files": spec.get("files")}]
    total = float(sum(float(p.get("share", 1.0)) for p in parts))
    out, cum = [], 0.0
    for k, p in enumerate(parts):
        globs = p.get("files")
        if not globs:
            raise ValueError(f"source {spec['name']}: part {k} names no files")
        globs = [globs] if isinstance(globs, str) else list(globs)
        columns = []
        for g in globs:
            hits = sorted(f for f in listing if fnmatch.fnmatchcase(f, g))
            if not hits:
                raise FileNotFoundError(f"source {spec['name']}: no file matches {g!r}")
            columns.append(hits)
        files, seen = [], set()
        for i in range(max(len(c) for c in columns)):
            for c in columns:
                if i < len(c) and c[i] not in seen:
                    seen.add(c[i])
                    files.append((c[i], listing[c[i]]))
        cum += float(p.get("share", 1.0)) / total
        out.append({"files": files, "cum_share": min(1.0, cum), "filter": as_filters(p.get("filter")),
                    "label": p.get("label", f"part {k + 1}/{len(parts)}")})
    out[-1]["cum_share"] = 1.0
    return out


def effective_spec(spec: dict, raw: Raw) -> tuple[dict, dict[str, int], bool]:
    """(spec, listing, used_fallback): the source itself, or its "fallback" when the repo cannot be listed."""
    try:
        return spec, raw.listing(spec), False
    except Exception as e:  # noqa: BLE001
        if not spec.get("fallback"):
            raise
        log(f"[{spec['name']}] !! {spec.get('repo')} is not readable ({type(e).__name__}: {str(e)[:200]}); "
            f"using the fallback {spec['fallback'].get('repo')}")
        fb = {k: v for k, v in spec.items() if k not in ("fallback", "parts", "files", "filter")}
        fb.update(spec["fallback"])
        return fb, raw.listing(fb), True


# ----------------------------------------------------------------------------------------------------------------
# Tokenizer
# ----------------------------------------------------------------------------------------------------------------
class Tok:
    """The fast tokenizer. Documents are encoded with special-token strings split as ordinary text, so
    <|endoftext|> written inside a web page never becomes id 0; chats are encoded with them as single ids."""

    def __init__(self, name_or_dir: str):
        from tokenizers import Tokenizer
        from transformers import AutoTokenizer

        self.name = name_or_dir
        self.hf = retry(lambda: AutoTokenizer.from_pretrained(name_or_dir, token=False), f"tokenizer {name_or_dir}")
        if self.hf.eos_token_id is None:
            raise ValueError(f"{name_or_dir}: the tokenizer has no eos token")
        self.eot, self.vocab_size = int(self.hf.eos_token_id), len(self.hf)
        if self.vocab_size > 65536:
            raise ValueError(f"{name_or_dir}: {self.vocab_size} ids do not fit uint16 shards")
        if not self.hf.chat_template:
            self.hf.chat_template = CHATML
        self._special = self.hf.backend_tokenizer
        self._plain = Tokenizer.from_str(self._special.to_str())
        self._plain.encode_special_tokens = True

    def encode_batch(self, texts: list[str], special: bool = False) -> list[np.ndarray]:
        t = self._special if special else self._plain
        fn = getattr(t, "encode_batch_fast", t.encode_batch)
        return [np.asarray(e.ids, dtype=np.uint16) for e in fn(texts, add_special_tokens=False)]

    def render_chat(self, messages: list[dict]) -> str:
        return self.hf.apply_chat_template(messages, tokenize=False)

    def decode(self, ids) -> str:
        return self._special.decode([int(i) for i in ids], skip_special_tokens=False)

    def save(self, path: Path) -> None:
        """DIR/tokenizer with pad_token = eos_token; safe when several builder processes start together."""
        path = Path(path)
        if (path / "tokenizer.json").exists():
            return
        self.hf.pad_token = self.hf.eos_token
        tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
        self.hf.save_pretrained(str(tmp))
        try:
            os.rename(tmp, path)
        except OSError:  # another process saved it first
            shutil.rmtree(tmp, ignore_errors=True)


def utf8(text: str) -> tuple[str, int]:
    """(text the tokenizer accepts, its UTF-8 bytes): lone surrogates from broken JSON escapes become U+FFFD."""
    try:
        return text, len(text.encode("utf-8"))
    except UnicodeEncodeError:
        text = text.encode("utf-8", "replace").decode("utf-8")
        return text, len(text.encode("utf-8"))


# ----------------------------------------------------------------------------------------------------------------
# Held-out rules
# ----------------------------------------------------------------------------------------------------------------
def stable_hash(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "big")


class HashHeldout:
    """Held out when the stable hash of the document's key is in the lowest `fraction` — a property of the document
    alone, whatever the order, the target or the tokenizer."""

    name = "hash"

    def __init__(self, fraction: float):
        self.per_million = int(round(float(fraction) * 1_000_000))

    def is_val(self, key: str) -> bool:
        return stable_hash(key) % 1_000_000 < self.per_million

    def mark(self, keys: list[str], texts: list[str]) -> list[bool]:
        return [self.is_val(k) for k in keys]


class LongdocsLiteHeldout:
    """scripts/build_longdocs_lite.py's rule, replayed: among the rows in file order, a row with at least
    2.5 x min_tokens characters and at least min_tokens GPT-2 tokens is "kept" there, and kept number 99, 199, ...
    (kept % 100 == 99) is validation. `mark` must see every row of the source, in order."""

    name = "longdocs_lite"

    def __init__(self, count_tokens, min_tokens: int = 16384, every: int = 100):
        self.count, self.min_tokens, self.every, self.kept = count_tokens, int(min_tokens), int(every), 0

    def mark(self, keys: list[str], texts: list[str]) -> list[bool]:
        cand = [i for i, t in enumerate(texts) if not len(t) < 2.5 * self.min_tokens]
        out = [False] * len(texts)
        for i, n in zip(cand, self.count([texts[i] for i in cand]) if cand else []):
            if n < self.min_tokens:
                continue
            out[i] = self.kept % self.every == self.every - 1
            self.kept += 1
        return out


def gpt2_counter(threads: int):
    """GPT-2 token counts exactly as build_longdocs_lite.py takes them (tiktoken "gpt2", encode_ordinary_batch)."""
    import tiktoken

    enc = retry(lambda: tiktoken.get_encoding("gpt2"), "tiktoken gpt2")
    return lambda texts: [len(ids) for ids in enc.encode_ordinary_batch(texts, num_threads=max(1, threads))]


# ----------------------------------------------------------------------------------------------------------------
# Shards
# ----------------------------------------------------------------------------------------------------------------
def write_shard(path: Path, arr: np.ndarray) -> None:
    """The layout of data.bin_token_dataset.write_shard, written to a temporary name first."""
    header = np.zeros(HEADER_INTS, dtype=np.int32)
    header[0], header[1], header[2] = MAGIC, VERSION, len(arr)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(header.tobytes())
        f.write(np.ascontiguousarray(arr, dtype=np.uint16).tobytes())
    os.replace(tmp, path)


def shard_tokens(path: Path) -> np.memmap:
    header = np.fromfile(path, dtype=np.int32, count=HEADER_INTS)
    if int(header[0]) != MAGIC:
        raise ValueError(f"{path}: not a token shard")
    return np.memmap(path, dtype=np.uint16, mode="r", offset=HEADER_INTS * 4, shape=(int(header[2]),))


class Split:
    """One split of one source: its shards (a document is never split across two) and its counters.
    Token counts include the <|endoftext|> that starts each document; the length histogram does not."""

    def __init__(self, out: Path, prefix: str, cap: int | None, row_lens: tuple[int, ...]):
        self.out, self.prefix, self.cap = Path(out), prefix, cap
        self.buf: list[np.ndarray] = []
        self.buf_tokens = 0
        self.shards: list[dict] = []
        self.tokens = self.docs = self.bytes = 0
        self.hist = {t: [0, 0] for t in HIST}
        self.doc_rows = {s: 0 for s in row_lens}
        self.last_bytes = self.last_tokens = 0

    def _count(self, n: int, nbytes: int, sign: int) -> None:
        self.tokens += sign * n
        self.docs += sign
        self.bytes += sign * nbytes
        for t in HIST:
            if n - 1 >= t:
                self.hist[t][0] += sign
                self.hist[t][1] += sign * (n - 1)
        for s in self.doc_rows:
            self.doc_rows[s] += sign * (n // s)

    def add(self, doc: np.ndarray, nbytes: int) -> None:
        if self.cap is not None and self.buf and self.buf_tokens + len(doc) > self.cap:
            self.flush()
        self.buf.append(doc)
        self.buf_tokens += len(doc)
        self.last_bytes, self.last_tokens = nbytes, len(doc)
        self._count(len(doc), nbytes, +1)

    def pop(self) -> tuple[np.ndarray, int]:
        """Take back the document added last (it is still in memory: a flush only happens before an add)."""
        doc = self.buf.pop()
        self.buf_tokens -= len(doc)
        self._count(len(doc), self.last_bytes, -1)
        return doc, self.last_bytes

    def flush(self) -> None:
        if not self.buf:
            return
        name = f"{self.prefix}_{len(self.shards):06d}.bin"
        write_shard(self.out / name, np.concatenate(self.buf))
        self.shards.append({"file": name, "tokens": int(self.buf_tokens), "documents": len(self.buf)})
        self.buf, self.buf_tokens = [], 0

    def report(self) -> dict:
        text_tokens = self.tokens - self.docs
        return {
            "tokens": int(self.tokens), "documents": int(self.docs), "text_bytes": int(self.bytes),
            "bytes_per_token": round(self.bytes / text_tokens, 4) if text_tokens else None,
            "shards": self.shards,
            "length_hist": {str(t): {"documents": int(d), "tokens": int(n)} for t, (d, n) in self.hist.items()},
            "rows": {"stream": {str(s): int(sum(sh["tokens"] // s for sh in self.shards)) for s in self.doc_rows},
                     "doc": {str(s): int(n) for s, n in self.doc_rows.items()}},
        }


class Sink:
    """Sends each finished document to train or val, and says when the train target is reached."""

    def __init__(self, name: str, out: Path, target: int, shard_cap: int, val_cap: int, val_min_docs: int,
                 val_min_rows: dict[int, int], row_lens: tuple[int, ...]):
        self.train = Split(out, f"{name}_train", shard_cap, row_lens)
        self.val = Split(out, f"{name}_val", None, row_lens)
        self.target, self.quota, self.share = int(target), int(target), 1.0
        self.val_cap, self.val_min_docs, self.val_min_rows = val_cap, val_min_docs, val_min_rows
        self.val_dropped = [0, 0]
        self.val_fallback = False

    def set_share(self, cum_share: float) -> None:
        """Reading part i: stop at target x (share_1 + ... + share_i); the val budget grows the same way."""
        self.share = cum_share
        self.quota = self.target if cum_share >= 1.0 else int(math.ceil(self.target * cum_share))

    @property
    def done(self) -> bool:
        if self.val.docs > 0:
            return self.train.tokens >= self.quota
        # no held-out document yet (a tiny build): one more document is read, to stand in as validation (see close)
        return self.train.docs >= 2 and self.train.tokens - self.train.last_tokens >= self.quota

    def _val_wants(self, n: int) -> bool:
        if self.val.tokens < self.val_cap * self.share or self.val.docs < math.ceil(self.val_min_docs * self.share):
            return True
        return any(n >= s and self.val.doc_rows[s] < need for s, need in self.val_min_rows.items())

    def add(self, doc: np.ndarray, nbytes: int, is_val: bool) -> None:
        if not is_val:
            self.train.add(doc, nbytes)
        elif self._val_wants(len(doc)):
            self.val.add(doc, nbytes)
        else:  # held out, but the val shard is full: dropped, never trained on
            self.val_dropped[0] += 1
            self.val_dropped[1] += len(doc)

    def close(self) -> None:
        if self.val.docs == 0 and self.train.docs >= 2:
            # too few documents for the held-out rule to pick one (a --scale build): the last train document
            self.val.add(*self.train.pop())
            self.val_fallback = True
        self.train.flush()
        self.val.flush()


class Progress:
    def __init__(self, name: str, sink: Sink, counters: Counter, every: float = 30.0):
        self.name, self.sink, self.c, self.every = name, sink, counters, every
        self.t0 = self.last = time.time()

    def tick(self, where: str, force: bool = False) -> None:
        now = time.time()
        if not force and now - self.last < self.every:
            return
        self.last = now
        dt = max(now - self.t0, 1e-6)
        tr, va = self.sink.train, self.sink.val
        log(f"[{self.name}] {where} | rows {self.c['rows']:,} | train {tr.tokens / 1e6:,.1f}M of "
            f"{self.sink.target / 1e6:,.1f}M tokens ({100 * tr.tokens / max(1, self.sink.target):.0f} %), "
            f"{tr.docs:,} docs | val {va.tokens / 1e6:.2f}M, {va.docs:,} docs | "
            f"{self.c['tokenized'] / dt / 1e6:.2f}M tokens/s tokenized, {dt:.0f} s")


# ----------------------------------------------------------------------------------------------------------------
# Source kinds
# ----------------------------------------------------------------------------------------------------------------
def top_columns(*dotted) -> list[str]:
    out = []
    for d in dotted:
        if d and d.split(".")[0] not in out:
            out.append(d.split(".")[0])
    return out


def make_doc(ids: np.ndarray, eot: int) -> np.ndarray:
    doc = np.empty(len(ids) + 1, dtype=np.uint16)
    doc[0] = eot
    doc[1:] = ids
    return doc


def run_docs(spec: dict, parts: list[dict], sink: Sink, tok, raw: Raw, heldout, c: Counter, raw_files: list[dict],
             prog: Progress, trace=None, decontam: Decontam | None = None,
             tdc: "TokenDecontam | None" = None) -> None:
    """kinds "docs", "chat", "trace" and "tools" (the last two with their renderer; a "tools" row may give several
    documents): one row = one document. `decontam` (documents with "decontaminate": true) drops a document sharing
    an n-gram with a test item, counted like a trace's; `tdc` ("decontaminate": "tokens") drops a document holding
    half or more of one test text's 13-token windows, checked on the very ids that go into the shard."""
    chat = spec["kind"] == "chat"
    text_col = spec.get("messages_column", "messages") if chat else spec.get("text_column", "text")
    id_col = spec.get("id_column")
    min_tok, max_tok = int(spec.get("min_tokens", 0)), int(spec.get("max_tokens", 0))
    min_chars = min_tok * float(spec["min_chars_per_token"])
    keys: list[str] = []
    texts: list[str] = []
    cand: list[bool] = []
    load = [0, 0]  # candidates, candidate characters

    def flush() -> None:
        if not texts:
            return
        marks = heldout.mark(keys, texts)
        idx = [i for i, ok in enumerate(cand) if ok]
        c["short_chars"] += len(texts) - len(idx)
        safe = [utf8(texts[i]) for i in idx]
        ids_list = tok.encode_batch([s for s, _ in safe], special=chat) if idx else []
        c["tokenized"] += int(sum(len(x) for x in ids_list))
        for i, ids, (_, nbytes) in zip(idx, ids_list, safe):
            if sink.done:
                break
            if (ids == tok.eot).any():  # only a chat can hold the literal token; it must not start a "document"
                ids = ids[ids != tok.eot]
                c["eot_inside_removed"] += 1
            if tdc is not None:
                hit = tdc.drop(ids)
                if hit:
                    c["decontam_dropped"] += 1
                    for nm in hit:
                        c[f"decontam_drop_{nm}"] += 1
                    continue
            if len(ids) < max(min_tok, 1):
                c["below_min_tokens"] += 1
            elif max_tok and len(ids) > max_tok:
                c["above_max_tokens"] += 1
            else:
                sink.add(make_doc(ids, tok.eot), nbytes, marks[i])
        reset()

    def reset() -> None:
        keys.clear()
        texts.clear()
        cand.clear()
        load[0] = load[1] = 0

    for part in parts:
        sink.set_share(part["cum_share"])
        filters = as_filters(spec.get("filter")) + part["filter"]
        columns = top_columns(*(trace.columns if trace else (text_col, id_col)), *[f["column"] for f in filters])
        for k, (path, size) in enumerate(part["files"]):
            if sink.done:
                break
            rec = {"path": path, "bytes": size, "rows": 0, "complete": False}
            raw_files.append(rec)
            where = f"{part['label']}, file {k + 1}/{len(part['files'])} {path}"
            for row in read_rows(raw, spec, path, columns):
                rec["rows"] += 1
                c["rows"] += 1
                if not passes(row, filters):
                    c["filtered"] += 1
                    continue
                if trace is not None:
                    got = trace.render(row)  # counts its own drops
                    if not got:
                        continue
                    # a trace: (problem, document), held out by the problem (all its solutions on one side); a tool
                    # conversation: [(conversation id, piece), ...], every piece of it on one side
                    pairs = got if isinstance(got, list) else [got]
                    for key, text in pairs:
                        keys.append(key)
                        texts.append(text)
                        ok = len(text) >= min_chars
                        cand.append(ok)
                        if ok:
                            load[0] += 1
                            load[1] += len(text)
                    if load[0] >= BATCH_DOCS or load[1] >= BATCH_CHARS or len(texts) >= BATCH_ROWS:
                        flush()
                        prog.tick(where)
                        if sink.done:
                            break
                    continue
                else:
                    text = get_path(row, text_col)
                    if chat and text:
                        text = tok.render_chat(text)
                    if not isinstance(text, str) or not text:
                        c["empty"] += 1
                        continue
                    if decontam is not None:
                        hit = decontam.hits(text)
                        if hit:
                            c["decontam_dropped"] += 1
                            for nm in hit:
                                c[f"decontam_drop_{nm}"] += 1
                            continue
                    key = get_path(row, id_col) if id_col else None
                keys.append(str(key) if key not in (None, "") else text)
                texts.append(text)
                ok = len(text) >= min_chars
                cand.append(ok)
                if ok:
                    load[0] += 1
                    load[1] += len(text)
                if load[0] >= BATCH_DOCS or load[1] >= BATCH_CHARS or len(texts) >= BATCH_ROWS:
                    flush()
                    prog.tick(where)
                    if sink.done:
                        break
            else:
                rec["complete"] = True
                flush()  # before the next raw file is opened (or downloaded): it may not be needed
        reset()
        prog.tick(f"{part['label']} done", force=True)


def run_repo_pack(spec: dict, parts: list[dict], sink: Sink, tok, raw: Raw, heldout, c: Counter,
                  raw_files: list[dict], prog: Progress, tmp_dir: Path, scale: float) -> None:
    """kind "repo_pack": the files of one repository, sorted by path, packed into documents.

    The rows of a part are read in rounds of `round_chars` characters (rows of a repository are scattered over the
    raw files, so a round has to be large for a repository to gather its files). A round is spilled to disk in
    buckets by a hash of the repository name; then, bucket by bucket and repository by repository in name order,
    the files are rendered, tokenized and packed. Reading stops as soon as the part's token quota is reached.
    """
    text_col = spec.get("text_column", "text")
    repo_col, path_col = spec.get("repo_column", "metadata.repo_name"), spec.get("path_column", "metadata.path")
    min_tok, max_tok = int(spec.get("min_tokens", 0)), int(spec.get("max_tokens", 0))
    min_chars = min_tok * float(spec["min_chars_per_token"])
    round_chars = float(spec["round_chars"])
    if scale < 1.0:
        round_chars = max(round_chars * scale, min(round_chars, 20e6))
    n_buckets = max(1, min(256, int(math.ceil(round_chars / 200e6))))

    def rows_of(part: dict, filters: list[dict]):
        columns = top_columns(text_col, repo_col, path_col, *[f["column"] for f in filters])
        for path, size in part["files"]:
            rec = {"path": path, "bytes": size, "rows": 0, "complete": False}
            raw_files.append(rec)
            for row in read_rows(raw, spec, path, columns):
                rec["rows"] += 1
                c["rows"] += 1
                if not passes(row, filters):
                    c["filtered"] += 1
                    continue
                repo, text = get_path(row, repo_col), get_path(row, text_col)
                if not repo or not isinstance(text, str) or not text:
                    c["empty"] += 1
                    continue
                yield str(repo), str(get_path(row, path_col) or ""), text
            rec["complete"] = True

    def spill(rows) -> int:
        """Write up to round_chars characters of rows into the bucket files; rows written."""
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True)
        files = [open(tmp_dir / f"bucket_{b:03d}.jsonl", "w", encoding="ascii") for b in range(n_buckets)]
        n = chars = 0
        try:
            for repo, path, text in rows:
                files[stable_hash(repo) % n_buckets].write(json.dumps([repo, path, text]) + "\n")
                n += 1
                chars += len(text)
                if chars >= round_chars:
                    break
        finally:
            for f in files:
                f.close()
        return n

    def pack(pending: list[tuple[str, list[str]]]) -> None:
        """pending: (repository, [header, file segment, ...]) -> packs -> sink."""
        safe = [utf8(s) for _, segs in pending for s in segs]
        ids_all = tok.encode_batch([s for s, _ in safe]) if safe else []
        c["tokenized"] += int(sum(len(x) for x in ids_all))
        at = 0
        for repo, segs in pending:
            ids = [x[x != tok.eot] if (x == tok.eot).any() else x for x in ids_all[at: at + len(segs)]]
            nb = [b for _, b in safe[at: at + len(segs)]]
            at += len(segs)
            if sink.done:
                continue
            is_val = heldout.mark([repo], [""])[0]
            cur, cur_tok, cur_bytes = [ids[0]], len(ids[0]), nb[0]

            def close() -> None:
                if len(cur) == 1:
                    return
                if cur_tok < max(min_tok, 1):
                    c["packs_below_min_tokens"] += 1
                    return
                c["packs"] += 1
                c["packs_single_file"] += len(cur) == 2
                c["files_in_packs"] += len(cur) - 1
                sink.add(make_doc(np.concatenate(cur), tok.eot), cur_bytes, is_val)

            for seg, b in zip(ids[1:], nb[1:]):
                if max_tok and len(ids[0]) + len(seg) > max_tok:
                    c["files_above_max_tokens"] += 1  # one file larger than a whole pack: left out
                    continue
                if max_tok and len(cur) > 1 and cur_tok + len(seg) > max_tok:
                    close()
                    cur, cur_tok, cur_bytes = [ids[0]], len(ids[0]), nb[0]
                cur.append(seg)
                cur_tok += len(seg)
                cur_bytes += b
            close()

    def pack_bucket(path: Path, where: str) -> None:
        repos: dict[str, set] = defaultdict(set)
        with open(path, encoding="ascii") as f:
            for line in f:
                repo, p, text = json.loads(line)
                repos[repo].add((p, text))  # a set: the same file twice counts once
        pending, chars = [], 0
        for repo in sorted(repos):
            files = sorted(repos[repo])
            c["repos"] += 1
            total = sum(len(t) for _, t in files)
            if total < min_chars:
                c["repos_short_chars"] += 1
                continue
            pending.append((repo, [f"# Repository: {repo}\n\n"]
                            + [f"## File: {p.lstrip('/')}\n{t}\n\n" for p, t in files]))
            chars += total
            if chars >= BATCH_CHARS:
                pack(pending)
                pending, chars = [], 0
                prog.tick(where)
                if sink.done:
                    return
        pack(pending)

    try:
        for part in parts:
            sink.set_share(part["cum_share"])
            rows = rows_of(part, as_filters(spec.get("filter")) + part["filter"])
            rnd = 0
            while not sink.done:
                rnd += 1
                n = spill(rows)
                if n == 0:
                    break
                c["rounds"] += 1
                prog.tick(f"{part['label']}, round {rnd}: {n:,} files in {n_buckets} buckets", force=True)
                for b in range(n_buckets):
                    pack_bucket(tmp_dir / f"bucket_{b:03d}.jsonl",
                                f"{part['label']}, round {rnd}, bucket {b + 1}/{n_buckets}")
                    if sink.done:
                        break
            rows.close()
            prog.tick(f"{part['label']} done", force=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ----------------------------------------------------------------------------------------------------------------
# Decontamination: word n-grams of the reported tests
# ----------------------------------------------------------------------------------------------------------------
_NGRAM_MUL = np.uint64(1099511628211)


def ngram_hashes(text: str, n: int) -> np.ndarray:
    """64-bit hashes of the text's word n-grams (lower-cased, split on whitespace); empty under n words. A word is
    its CRC-32 (stable across processes, unlike hash()), an n-gram the polynomial of its n words modulo 2**64."""
    w = np.fromiter((zlib.crc32(x.encode("utf-8", "surrogatepass")) for x in text.lower().split()), dtype=np.uint64)
    m = len(w) - n + 1
    if m <= 0:
        return np.empty(0, dtype=np.uint64)
    h = np.zeros(m, dtype=np.uint64)
    for k in range(n):
        h = h * _NGRAM_MUL + w[k: k + m]  # uint64 arrays wrap around: arithmetic modulo 2**64
    return h


class Decontam:
    """The n-gram hashes of every test item (sorted) and, per hash, a bit mask of the test sets it comes from."""

    def __init__(self, n: int, hashes: np.ndarray, bits: np.ndarray, names: list[str]):
        self.n, self.hashes, self.bits, self.names = int(n), hashes, bits, list(names)

    def hits(self, text: str) -> list[str]:
        """Names of the test sets the text shares an n-gram with (empty: clean)."""
        h = ngram_hashes(text, self.n)
        if not len(h) or not len(self.hashes):
            return []
        idx = np.minimum(np.searchsorted(self.hashes, h), len(self.hashes) - 1)
        m = self.hashes[idx] == h
        if not m.any():
            return []
        mask = int(np.bitwise_or.reduce(self.bits[idx[m]]))
        return [nm for i, nm in enumerate(self.names) if mask >> i & 1]


def decontam_paths(out: Path, n: int) -> tuple[Path, Path]:
    return Path(out) / f"decontam_{n}gram.npz", Path(out) / f"decontam_{n}gram.json"


def build_decontam(cfg: dict, out: Path, raw: Raw) -> dict:
    """Read every test set of cfg["tests"] (anonymous Hub reads) and write DIR/decontam_<n>gram.npz + .json."""
    n = int(cfg.get("ngram", 13))
    tests = cfg["tests"]
    if len(tests) > 32:
        raise ValueError("decontamination: at most 32 test sets (one bit each)")
    found: dict[int, int] = {}
    report = []
    for i, t in enumerate(tests):
        spec = {"name": f"decontam_{t['name']}", "repo": t.get("repo"), **({"local": t["local"]} if t.get("local") else {})}
        listing = raw.listing(spec)
        globs = [t["files"]] if isinstance(t["files"], str) else list(t["files"])
        files = sorted({f for g in globs for f in listing if fnmatch.fnmatchcase(f, g)})
        if not files:
            raise FileNotFoundError(f"decontamination: no file of {t.get('repo') or t.get('local')} matches {globs}")
        items = fields = short = checkable = 0
        before = len(found)
        for path in files:
            for row in read_rows(raw, spec, path, top_columns(*t["fields"])):
                items += 1
                any_ngram = False
                for fld in t["fields"]:
                    for s in item_texts(row, fld):
                        fields += 1
                        h = ngram_hashes(s, n)
                        if not len(h):
                            short += 1
                        any_ngram |= bool(len(h))
                        for x in h.tolist():
                            found[x] = found.get(x, 0) | (1 << i)
                checkable += any_ngram
        report.append({"name": t["name"], "repo": t.get("repo") or t.get("local"), "files": files, "fields": t["fields"], "items": items,
                       "items_checkable": checkable, "texts": fields, "texts_under_n_words": short,
                       "new_ngrams": len(found) - before})
        log(f"[decontam] {t['name']}: {items:,} items from {t.get('repo') or t.get('local')} ({', '.join(files)}), {checkable:,} with a "
            f"text of {n}+ words; {len(found) - before:,} new {n}-grams; {short:,} of {fields:,} texts (questions, "
            f"choices, ...) under {n} words")
    keys = np.fromiter(found.keys(), dtype=np.uint64, count=len(found))
    vals = np.fromiter(found.values(), dtype=np.uint32, count=len(found))
    order = np.argsort(keys)
    npz, js = decontam_paths(out, n)
    tmp = npz.with_name(npz.name + ".tmp.npz")
    np.savez(tmp, hashes=keys[order], bits=vals[order])
    os.replace(tmp, npz)
    meta = {"ngram": n, "names": [t["name"] for t in tests], "ngrams": int(len(keys)), "tests": report,
            "config": cfg, "built_utc": utc()}
    write_json(js, meta)
    log(f"[decontam] {len(keys):,} distinct {n}-grams of {len(tests)} test sets -> {npz}")
    return meta


def load_decontam(cfg: dict, out: Path, raw: Raw) -> Decontam:
    """The cached n-gram set (built here first, under a file lock, when absent or built from another config)."""
    import fcntl

    n = int(cfg.get("ngram", 13))
    npz, js = decontam_paths(out, n)
    with open(Path(out) / "decontam.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            meta = json.loads(js.read_text(encoding="utf-8")) if js.exists() and npz.exists() else None
            if meta is None or meta.get("config") != cfg:
                meta = build_decontam(cfg, out, raw)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    z = np.load(npz)
    return Decontam(n, z["hashes"], z["bits"], meta["names"])


def item_texts(row: dict, fld: str) -> list[str]:
    """Every non-empty string under a test row's field: a string, a list of strings (choices, endings), or nested
    lists and dicts (BFCL's question: a list of turns, each a list of messages)."""
    out: list[str] = []

    def walk(v) -> None:
        if isinstance(v, str):
            if v.strip():
                out.append(v)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)

    walk(get_path(row, fld))
    return out


# ----------------------------------------------------------------------------------------------------------------
# Decontamination by tokens (E42a main stage, m21mix_v8): 13-TOKEN windows, a test text's share of them in one
# document. Why: the word rule needs 13 words and most MATH problems are shorter (MathCoder2 kept 57 MATH-500
# problems verbatim through it, 2026-12-25). The rule is scripts/check_test_overlap.py's, so a scan of the built
# shards finds nothing: a document is dropped when it holds at least half (recipe "token_frac") of the distinct
# windows of one test text (each text tokenized as is, after a space and stripped). One shared window is not enough:
# 13 tokens of code boilerplate or a common phrase would drop clean documents. Short texts: a text needs at least
# "token_min_size" windows to be checked, and at least min(its windows, "token_min_windows") of them in the document
# (the 2026-12-25 smoke build: CRUXEval inputs such as "[1, 2, 3, 4, 5]", 4 windows, dropped 7 % of OpenCodeInstruct's
# rows at half; such fields are left out of the test list, and the minimum keeps other short texts from doing it).
# ----------------------------------------------------------------------------------------------------------------
TOKEN_BASE = np.uint64(0x100000001B3)  # check_test_overlap.py's rolling hash: the same windows give the same keys


def token_window_hashes(ids: np.ndarray, n: int) -> np.ndarray:
    """Rolling hash of every n-token window: [len - n + 1] uint64 (empty when shorter than n)."""
    t = np.asarray(ids)
    m = len(t) - n + 1
    if m <= 0:
        return np.zeros(0, dtype=np.uint64)
    h = t[:m].astype(np.uint64)
    for k in range(1, n):
        h = h * TOKEN_BASE + t[k:k + m].astype(np.uint64)  # uint64 wraps around: arithmetic modulo 2**64
    return h


class TokenDecontam:
    """Every test text's distinct n-token windows: the sorted keys, the texts owning each key (owners[ptr[k] :
    ptr[k + 1]]), each text's window count (`size`), test set (`test`), row and field."""

    def __init__(self, n: int, frac: float, keys: np.ndarray, ptr: np.ndarray, owners: np.ndarray,
                 size: np.ndarray, test: np.ndarray, names: list[str], row: np.ndarray | None = None,
                 field: np.ndarray | None = None, min_windows: int = 1, min_size: int = 1):
        self.n, self.frac = int(n), float(frac)
        self.min_windows, self.min_size = int(min_windows), int(min_size)
        self.keys, self.ptr, self.owners, self.size, self.test = keys, ptr, owners, size, test
        self.names, self.row, self.field = list(names), row, field

    def owners_of(self, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(texts, the position in k each comes from) for key indices k."""
        a, b = self.ptr[k], self.ptr[k + 1]
        lens = (b - a).astype(np.int64)
        tot = int(lens.sum())
        if tot == 0:
            z = np.zeros(0, dtype=np.int64)
            return z, z
        first = np.concatenate(([0], np.cumsum(lens)[:-1]))
        offs = np.repeat(a - first, lens) + np.arange(tot)
        return self.owners[offs].astype(np.int64), np.repeat(np.arange(len(k)), lens)

    def matches(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(texts, how many of their distinct windows ids holds), for the texts with at least one."""
        h = token_window_hashes(ids, self.n)
        if not len(h) or not len(self.keys):
            z = np.zeros(0, dtype=np.int64)
            return z, z
        idx = np.minimum(np.searchsorted(self.keys, h), len(self.keys) - 1)
        k = np.unique(idx[self.keys[idx] == h])
        if not len(k):
            z = np.zeros(0, dtype=np.int64)
            return z, z
        its, _ = self.owners_of(k)
        return np.unique(its, return_counts=True)

    def flag_mask(self, items: np.ndarray, counts: np.ndarray) -> np.ndarray:
        """Which (text, windows held) pairs break the rule: at least frac of the text's windows and at least
        min(its windows, min_windows) of them, for a text of at least min_size windows."""
        size = self.size[items]
        need = np.maximum(self.frac * size, np.minimum(size, self.min_windows))
        return (counts >= need) & (size >= self.min_size)

    def flagged(self, items: np.ndarray, counts: np.ndarray) -> np.ndarray:
        return items[self.flag_mask(items, counts)]

    def drop(self, ids: np.ndarray) -> list[str]:
        """Names of the test sets one of whose texts has at least `frac` of its windows in ids (empty: keep)."""
        items, counts = self.matches(ids)
        if not len(items):
            return []
        hit = self.flagged(items, counts)
        return sorted({self.names[t] for t in self.test[hit].tolist()}) if len(hit) else []


def token_decontam_paths(out: Path, n: int) -> tuple[Path, Path]:
    return Path(out) / f"decontam_tok{n}.npz", Path(out) / f"decontam_tok{n}.json"


def build_token_decontam(cfg: dict, out: Path, raw: Raw, tok) -> dict:
    """Read every test set of cfg["tests"], tokenize each text three ways, write DIR/decontam_tok<n>.npz + .json."""
    n, frac = int(cfg.get("token_ngram", 13)), float(cfg.get("token_frac", 0.5))
    tests = cfg["tests"]
    texts: list[str] = []
    t_test: list[int] = []
    t_row: list[int] = []
    t_field: list[int] = []
    report = []
    for i, t in enumerate(tests):
        spec = {"name": f"decontam_{t['name']}", "repo": t.get("repo"), **({"local": t["local"]} if t.get("local") else {})}
        listing = raw.listing(spec)
        globs = [t["files"]] if isinstance(t["files"], str) else list(t["files"])
        files = sorted({f for g in globs for f in listing if fnmatch.fnmatchcase(f, g)})
        if not files:
            raise FileNotFoundError(f"decontamination: no file of {t.get('repo') or t.get('local')} matches {globs}")
        before, rows = len(texts), 0
        for path in files:
            for row in read_rows(raw, spec, path, top_columns(*t["fields"])):
                for fi, fld in enumerate(t["fields"]):
                    for s in item_texts(row, fld):
                        texts.append(s)
                        t_test.append(i)
                        t_row.append(rows)
                        t_field.append(fi)
                rows += 1
        report.append({"name": t["name"], "repo": t.get("repo") or t.get("local"), "files": files,
                       "fields": t["fields"], "items": rows, "texts": len(texts) - before})
    size = np.zeros(len(texts), dtype=np.int64)
    hs, own = [], []
    B = 20_000
    for a in range(0, len(texts), B):
        chunk = texts[a:a + B]
        ids = tok.encode_batch([v for s in chunk for v in (utf8(s)[0], utf8(" " + s)[0], utf8(s.strip())[0])])
        for j in range(len(chunk)):
            h = np.unique(np.concatenate([token_window_hashes(ids[3 * j + v], n) for v in range(3)]))
            size[a + j] = len(h)
            hs.append(h)
            own.append(np.full(len(h), a + j, dtype=np.int32))
    H = np.concatenate(hs) if hs else np.zeros(0, dtype=np.uint64)
    O = np.concatenate(own) if own else np.zeros(0, dtype=np.int32)
    order = np.lexsort((O, H))
    H, O = H[order], O[order]
    keys, start = np.unique(H, return_index=True)
    ptr = np.append(start, len(H)).astype(np.int64)
    test_arr = np.asarray(t_test, dtype=np.int16)
    for i, r in enumerate(report):
        mine = test_arr == i
        r["texts_checkable"] = int((size[mine] > 0).sum())
        r["windows"] = int(size[mine].sum())
        log(f"[decontam tokens] {r['name']}: {r['items']:,} items, {r['texts']:,} texts, {r['texts_checkable']:,} "
            f"of them {n}+ tokens long, {r['windows']:,} windows")
    npz, js = token_decontam_paths(out, n)
    tmp = npz.with_name(npz.name + ".tmp.npz")
    np.savez(tmp, keys=keys, ptr=ptr, owners=O, size=size, test=test_arr,
             row=np.asarray(t_row, dtype=np.int32), field=np.asarray(t_field, dtype=np.int16))
    os.replace(tmp, npz)
    meta = {"token_ngram": n, "token_frac": frac, "token_min_windows": int(cfg.get("token_min_windows", 1)),
            "token_min_size": int(cfg.get("token_min_size", 1)), "names": [t["name"] for t in tests], "texts": len(texts),
            "keys": int(len(keys)), "tests": report, "tokenizer": getattr(tok, "name", None), "config": cfg,
            "built_utc": utc()}
    write_json(js, meta)
    log(f"[decontam tokens] {len(keys):,} distinct {n}-token windows of {len(texts):,} texts of {len(tests)} test "
        f"sets -> {npz}")
    return meta


def load_token_decontam(cfg: dict, out: Path, raw: Raw, tok) -> TokenDecontam:
    """The cached token-window index (built here first, under a file lock, when absent or built from another config
    or tokenizer)."""
    import fcntl

    n = int(cfg.get("token_ngram", 13))
    npz, js = token_decontam_paths(out, n)
    with open(Path(out) / "decontam_tok.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            meta = json.loads(js.read_text(encoding="utf-8")) if js.exists() and npz.exists() else None
            if meta is None or meta.get("config") != cfg or meta.get("tokenizer") != getattr(tok, "name", None):
                meta = build_token_decontam(cfg, out, raw, tok)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    return open_token_decontam(npz, meta)


def open_token_decontam(npz: Path, meta: dict) -> TokenDecontam:
    z = np.load(npz)
    return TokenDecontam(meta["token_ngram"], meta["token_frac"], z["keys"], z["ptr"], z["owners"], z["size"],
                         z["test"], meta["names"], z["row"], z["field"], int(meta.get("token_min_windows", 1)),
                         int(meta.get("token_min_size", 1)))


# ----------------------------------------------------------------------------------------------------------------
# Reasoning traces (kind "trace")
# ----------------------------------------------------------------------------------------------------------------
# chat-template and role markers: ChatML (with its role line), Llama 3 headers, <|eot_id|>-style tokens, DeepSeek's
# full-width markers (<｜Assistant｜>, <｜end▁of▁sentence｜>)
_MARKERS = re.compile(r"<\|im_start\|>(?:system|user|assistant|tool)?\n?"
                      r"|<\|start_header_id\|>[a-z]*<\|end_header_id\|>\n*"
                      r"|<\|[a-z_]{2,30}\|>"
                      r"|<｜[^｜\n]{1,40}｜>")
USER_ROLES, ASSISTANT_ROLES = ("user", "human"), ("assistant", "gpt")


def strip_markers(s: str) -> str:
    """Remove chat-template markers until none is left (one pass would turn "<|im_<|eot_id|>start|>" into a marker);
    after 8 passes every marker bracket becomes a space (no two pieces can join into a new marker across it), so no
    input costs more than 9 passes."""
    for _ in range(8):
        t = _MARKERS.sub("", s)
        if t == s:
            return t
        s = t
    return re.sub(r"<\||\|>|<｜|｜>", " ", s)


class TraceRenderer:
    """One row -> (problem text, document) or None, every drop counted in the source's counters."""

    def __init__(self, spec: dict, decontam: Decontam | None, c: Counter):
        self.q_col = spec["question_column"]
        self.reason_col, self.answer_col = spec.get("reasoning_column"), spec.get("answer_column")
        # "reasoning": "none" (E42a main stage, m21mix_v8): a request -> solution pair with no reasoning part,
        # "Question:\n<request>\n\nAnswer:\n<solution>" (OpenCodeInstruct, CodeI/O's checked predictions)
        self.plain = spec.get("reasoning") == "none"
        if self.plain:
            if not self.answer_col or self.reason_col or spec.get("response_column"):
                raise ValueError(f"{spec.get('name')}: \"reasoning\": \"none\" takes question_column + answer_column")
            self.r_col = None
            self.role_key, self.content_key = spec.get("role_key", "role"), spec.get("content_key", "content")
            self.strip = [re.compile(p) for p in spec.get("question_strip") or []]
            self.min_q = int(spec.get("min_question_chars", 10))
            self.max_per = int(spec.get("max_per_problem", 0))
            self.decontam, self.c = decontam, c
            self.seen = {}
            return
        if bool(self.reason_col) != bool(self.answer_col):
            raise ValueError(f"{spec.get('name')}: reasoning_column and answer_column go together")
        if self.reason_col and spec.get("response_column"):
            raise ValueError(f"{spec.get('name')}: give response_column or reasoning_column + answer_column")
        self.r_col = spec.get("response_column") if not self.reason_col else None
        if not self.reason_col and not self.r_col:
            raise ValueError(f"{spec.get('name')}: a trace source needs response_column or reasoning_column + "
                             f"answer_column")
        self.role_key, self.content_key = spec.get("role_key", "role"), spec.get("content_key", "content")
        self.strip = [re.compile(p) for p in spec.get("question_strip") or []]
        self.min_q = int(spec.get("min_question_chars", 10))
        self.max_per = int(spec.get("max_per_problem", 0))
        self.decontam, self.c = decontam, c
        self.seen: dict[int, int] = {}  # problem hash -> solutions kept

    @property
    def columns(self) -> list[str]:
        if self.plain:
            return top_columns(self.q_col, self.answer_col)
        if self.reason_col:
            return top_columns(self.q_col, self.reason_col, self.answer_col)
        return top_columns(self.q_col, self.r_col)

    def _turns(self, v) -> list[tuple[str, str]]:
        out = []
        for m in v:
            if isinstance(m, dict):
                body = m.get(self.content_key)
                out.append((str(m.get(self.role_key) or "").lower(), body if isinstance(body, str) else ""))
        return out

    def _question(self, v) -> str | None:
        if isinstance(v, str) or v is None:
            return v
        turns = self._turns(v)
        last_a = max((i for i, (r, _) in enumerate(turns) if r in ASSISTANT_ROLES), default=len(turns))
        users = [t for r, t in turns[:last_a] if r in USER_ROLES]
        if len(users) != 1:
            self.c["trace_multi_turn" if users else "trace_no_question"] += 1
            return None
        return users[0]

    def _response(self, v) -> str | None:
        if isinstance(v, str) or v is None:
            return v
        answers = [t for r, t in self._turns(v) if r in ASSISTANT_ROLES]
        return answers[-1] if answers else None

    def render(self, row: dict) -> tuple[str, str] | None:
        c = self.c
        q = self._question(get_path(row, self.q_col))
        if q is None:
            return None
        q = strip_markers(q)
        for p in self.strip:
            q = p.sub("", q)
        q = q.strip()
        if len(q) < self.min_q:
            c["trace_no_question"] += 1
            return None
        key = " ".join(q.lower().split())
        h = stable_hash(key)
        if self.max_per and self.seen.get(h, 0) >= self.max_per:
            c["trace_over_per_problem"] += 1
            return None
        if self.plain:  # a request -> solution pair: no reasoning part
            answer = get_path(row, self.answer_col)
            answer = strip_markers(answer).strip() if isinstance(answer, str) else ""
            if not answer:
                c["trace_no_answer"] += 1
                return None
            doc = f"Question:\n{q}\n\nAnswer:\n{answer}"
            if self.decontam is not None:
                hit = self.decontam.hits(doc)
                if hit:
                    c["decontam_dropped"] += 1
                    for nm in hit:
                        c[f"decontam_drop_{nm}"] += 1
                    return None
            if self.max_per:
                self.seen[h] = self.seen.get(h, 0) + 1
            c["trace_kept"] += 1
            return key, doc
        if self.reason_col:  # reasoning and answer in their own columns
            reasoning, answer = get_path(row, self.reason_col), get_path(row, self.answer_col)
            if not isinstance(reasoning, str) or not isinstance(answer, str):
                c["trace_no_response"] += 1
                return None
        else:
            resp = self._response(get_path(row, self.r_col))
            if not isinstance(resp, str) or not resp.strip():
                c["trace_no_response"] += 1
                return None
            j = resp.rfind("</think>")
            if j < 0:
                c["trace_unclosed" if "<think>" in resp else "trace_no_reasoning"] += 1
                return None
            i = resp.find("<think>")
            reasoning = resp[i + len("<think>") if 0 <= i < j else 0: j]
            answer = resp[j + len("</think>"):]
            if "<think>" in answer:
                c["trace_malformed"] += 1
                return None
        reasoning = strip_markers(reasoning.replace("<think>", "").replace("</think>", "")).strip()
        answer = strip_markers(answer).strip()
        if not reasoning:
            c["trace_empty_reasoning"] += 1
            return None
        if not answer:
            c["trace_no_answer"] += 1
            return None
        doc = f"Question:\n{q}\n\nReasoning:\n{reasoning}\n\nAnswer:\n{answer}"
        if self.decontam is not None:
            hit = self.decontam.hits(doc)
            if hit:
                c["decontam_dropped"] += 1
                for nm in hit:
                    c[f"decontam_drop_{nm}"] += 1
                return None
        if self.max_per:
            self.seen[h] = self.seen.get(h, 0) + 1
        c["trace_kept"] += 1
        return key, doc


# ----------------------------------------------------------------------------------------------------------------
# Tool use and coding-agent conversations (kind "tools", E42a main stage, m21mix_v8)
# ----------------------------------------------------------------------------------------------------------------
_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def _parse_json(v):
    """A JSON string as its value (else the value itself); Toucan's Python-style dicts by literal_eval."""
    if not isinstance(v, str):
        return v
    s = v.strip()
    if not s or s[0] not in "[{":
        return v
    try:
        return json.loads(s)
    except ValueError:
        import ast

        try:
            return ast.literal_eval(s)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return v


def _drop_none(v):
    """Without the None fields a parquet struct of several tool schemas adds to each (SWE-rebench's tools)."""
    if isinstance(v, dict):
        return {k: _drop_none(x) for k, x in v.items() if x is not None}
    if isinstance(v, list):
        return [_drop_none(x) for x in v]
    return v


def _dumps(v) -> str:
    return json.dumps(v, ensure_ascii=False, default=str)


class ToolsRenderer:
    """One conversation with tools -> one or more plain-text documents, the same layout for every source, no chat
    special tokens (OLMo 3 saw base-model scores fall when chat tokens entered mid-training data):

        Tools:\\n<tools>\\n[{"name", "description", "parameters"}, ...]\\n</tools>\\n\\n
        System:\\n...\\n\\n   User:\\n...\\n\\n
        Assistant:\\n<visible text>\\n<tool_call>\\n{"name": ..., "arguments": {...}}\\n</tool_call>\\n\\n
        Tool result:\\n...\\n\\n

    Readers for the schemas we use: OpenAI-style messages with "tool_calls" (arguments a JSON string or a dict) and
    "tool" turns (Nemotron agentic and SWE sets, SWE-Hero, SWE-rebench: column "trajectory"); Toucan's JSON strings
    with "tool_call" / "tool_response" turns whose content is a Python-style dict; tools as dicts, {"type":
    "function", "function": {...}} or JSON strings (When2Call, Open-SWE-Traces), or one file of the repo
    ("tools_file": SWE-Hero's tools.json). Hidden reasoning ("reasoning_content", <think> ... </think>) is dropped.

    Recipe fields: messages_column ("messages"), tools_column ("tools"), tools_file, id_column (the held-out key:
    every piece of a conversation on one side), system ("keep" or "drop"), max_result_chars (8,000: a longer tool
    result keeps its first two thirds and last third), max_tool_desc_chars (0: whole), split_chars (48,000, about 16k
    tokens): a longer conversation is split at turn boundaries (an assistant turn with its tool results stays whole),
    every piece starting again with the tools, the system text and the task (the first user turn).

    first_call (false): one short document a conversation, the layout of a single-question tool test (BFCL's): the
    tools, the task and the first assistant turn, kept only when that turn calls a tool and comes straight after the
    task; system text and everything after the call are dropped. E42a, 2026-12-26: When2Call's 15,000 rows are this
    layout and every one of them ends without a call; the main stage's model learned to ask for values it was given
    (BFCL simple 12.3 % -> 0 at 12B tokens). These rows make calling and not calling a choice in that layout."""

    def __init__(self, spec: dict, raw: Raw, c: Counter):
        self.msg_col = spec.get("messages_column", "messages")
        self.tools_col = spec.get("tools_column", "tools") if not spec.get("tools_file") else None
        self.id_col = spec.get("id_column")
        self.first_call = bool(spec.get("first_call", False))
        self.keep_system = spec.get("system", "keep") == "keep" and not self.first_call
        self.max_result = int(spec.get("max_result_chars", 8000))
        self.max_desc = int(spec.get("max_tool_desc_chars", 0))
        self.split = int(spec.get("split_chars", 48000))
        self.c = c
        self.fixed_tools = None
        if spec.get("tools_file"):
            with raw.open(spec, spec["tools_file"]) as f:
                self.fixed_tools = json.loads(f.read().decode("utf-8"))

    @property
    def columns(self) -> list[str]:
        return top_columns(self.msg_col, self.tools_col, self.id_col)

    def _tool(self, t) -> dict | None:
        t = _drop_none(_parse_json(t))
        if not isinstance(t, dict):
            return None
        if isinstance(t.get("function"), dict):
            t = t["function"]
        out = {k: self._scrub(t[k]) for k in ("name", "description", "parameters") if k in t}
        if not out.get("name"):
            return None
        if self.max_desc and isinstance(out.get("description"), str) and len(out["description"]) > self.max_desc:
            out["description"] = out["description"][: self.max_desc].rstrip() + " ..."
        return out

    def _clean(self, s) -> str:
        if not isinstance(s, str):
            return "" if s is None else _dumps(s)
        s = _THINK.sub("", s)
        if "<think>" in s:  # a reasoning block that never closes: keep what came before it
            s = s[: s.index("<think>")]
        return strip_markers(s).strip()

    _SHELL_KEYS = {"output", "returncode", "exit_code", "error", "stderr", "stdout"}

    def _result(self, v) -> str:
        """A tool result as text: a shell result ({"returncode", "output"}: mini-swe-agent, Open-SWE-Traces) as its
        output and an exit-code line, content parts ([{"type": "text", "text"}]) joined, other values as JSON."""
        p = _parse_json(v)
        if isinstance(p, dict) and isinstance(p.get("output"), str) and set(p) <= self._SHELL_KEYS:
            s = p["output"].rstrip()
            rc = p.get("returncode", p.get("exit_code"))
            s += "".join(f"\n{k}: {p[k]}" for k in ("stderr", "error") if isinstance(p.get(k), str) and p[k].strip())
            if rc is not None:
                s += f"\n[exit code {rc}]"
        elif isinstance(p, list) and p and all(isinstance(x, dict) and x.get("type") == "text" for x in p):
            s = "\n".join(str(x.get("text", "")) for x in p)
        else:
            s = v if isinstance(v, str) else _dumps(v)
        s = strip_markers(s).strip()
        if self.max_result and len(s) > self.max_result:
            head = self.max_result * 2 // 3
            tail = self.max_result - head
            s = f"{s[:head]}\n[... {len(s) - head - tail:,} characters cut ...]\n{s[-tail:]}"
            self.c["tools_results_cut"] += 1
        return s

    @staticmethod
    def _scrub(v):
        """Chat-template markers out of every string of a call (names, argument keys and values)."""
        if isinstance(v, str):
            return strip_markers(v)
        if isinstance(v, dict):
            return {ToolsRenderer._scrub(k): ToolsRenderer._scrub(x) for k, x in v.items()}
        if isinstance(v, list):
            return [ToolsRenderer._scrub(x) for x in v]
        return v

    @staticmethod
    def _call(name, args) -> str:
        args = ToolsRenderer._scrub(_parse_json(args))
        name = strip_markers(str(name)).strip()
        return f"<tool_call>\n{_dumps({'name': name, 'arguments': args})}\n</tool_call>"

    def _calls_of(self, m: dict) -> list[str]:
        out = []
        fc = _parse_json(m.get("function_call"))  # Toucan's Kimi-K2 / Qwen3 configs: one call a turn, a dict string
        if isinstance(fc, dict) and fc.get("name"):
            out.append(self._call(fc["name"], fc.get("arguments", {})))
        for tc in m.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            if fn.get("name"):
                out.append(self._call(fn["name"], fn.get("arguments", {})))
        return out

    def blocks(self, row: dict) -> tuple[list[str], list[str], list[int]] | None:
        """(header blocks: tools, system, the task; turn blocks; the structured calls in each turn block), or None
        (counted)."""
        msgs = _parse_json(get_path(row, self.msg_col))
        if not isinstance(msgs, list) or not msgs:
            self.c["tools_no_messages"] += 1
            return None
        raw_tools = self.fixed_tools if self.fixed_tools is not None else _parse_json(
            get_path(row, self.tools_col) if self.tools_col else None)
        tools = [t for t in (self._tool(x) for x in (raw_tools or [])) if t]
        header: list[str] = []
        if tools:
            header.append("Tools:\n<tools>\n" + _dumps(tools) + "\n</tools>")
        turns: list[str] = []
        n_calls: list[int] = []  # structured calls rendered into each turn block (never counted from the text)
        task_seen = False
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or m.get("from") or "").lower()
            if role == "system":
                text = self._clean(m.get("content"))
                if self.keep_system and text and not turns and not task_seen:
                    header.append("System:\n" + text)
                continue
            if role in USER_ROLES:
                text = self._clean(m.get("content"))
                if not text:
                    continue
                if not task_seen:
                    header.append("User:\n" + text)
                    task_seen = True
                else:
                    turns.append("User:\n" + text)
                    n_calls.append(0)
            elif role in ASSISTANT_ROLES:
                calls = self._calls_of(m)
                parts = [self._clean(m.get("content"))] + calls
                body = "\n".join(p for p in parts if p)
                if body and turns and turns[-1].startswith("Assistant:\n"):
                    turns[-1] += "\n" + body  # back-to-back assistant turns (text, then a call per turn): one block
                    n_calls[-1] += len(calls)
                elif body:
                    turns.append("Assistant:\n" + body)
                    n_calls.append(len(calls))
                self.c["tools_calls"] += len(calls)
            elif role == "tool_call":  # Toucan: one call per turn, after the assistant's text
                v = _parse_json(m.get("content"))
                if isinstance(v, dict) and v.get("name"):
                    call = self._call(v["name"], v.get("arguments", {}))
                    if turns and turns[-1].startswith("Assistant:\n"):
                        turns[-1] += "\n" + call
                        n_calls[-1] += 1
                    else:
                        turns.append("Assistant:\n" + call)
                        n_calls.append(1)
                    self.c["tools_calls"] += 1
            elif role in ("tool", "tool_response", "function", "observation", "ipython"):
                turns.append("Tool result:\n" + self._result(m.get("content")))
                n_calls.append(0)
        if not task_seen:
            self.c["tools_no_task"] += 1
            return None
        if not any(t.startswith("Assistant:\n") for t in turns):
            self.c["tools_no_assistant"] += 1
            return None
        return header, turns, n_calls

    def render(self, row: dict) -> list[tuple[str, str]]:
        got = self.blocks(row)
        if got is None:
            return []
        header, turns, n_calls = got
        head = "\n\n".join(header)
        key = get_path(row, self.id_col) if self.id_col else None
        key = str(key) if key not in (None, "") else head
        if self.first_call:
            first, k = turns[0], n_calls[0]
            if not head.startswith("Tools:\n") or not first.startswith("Assistant:\n") or k == 0:
                self.c["tools_first_call_skipped"] += 1
                return []
            doc = head + "\n\n" + first
            # the layout's markers only where the renderer put them: one tools block, one tag pair a structured call
            # (a question, a tool description or an argument that writes them out is dropped, not trained on)
            if (doc.count("<tools>") != 1 or doc.count("</tools>") != 1 or doc.count("<tool_call>") != k
                    or doc.count("</tool_call>") != k):
                self.c["tools_first_call_marker_text"] += 1
                return []
            self.c["tools_kept"] += 1
            return [(key, doc)]
        # units: an assistant or user turn with the tool results that follow it
        units: list[str] = []
        for t in turns:
            if t.startswith("Tool result:\n") and units:
                units[-1] += "\n\n" + t
            else:
                units.append(t)
        total = len(head) + sum(len(u) + 2 for u in units)
        if not self.split or total <= self.split:
            self.c["tools_kept"] += 1
            return [(key, head + "\n\n" + "\n\n".join(units))]
        pieces, cur, cur_len = [], [], len(head)
        for u in units:
            if cur and cur_len + len(u) + 2 > self.split:
                pieces.append(cur)
                cur, cur_len = [], len(head)
            cur.append(u)
            cur_len += len(u) + 2
        if cur:
            pieces.append(cur)
        self.c["tools_kept"] += 1
        self.c["tools_split"] += 1
        self.c["tools_pieces"] += len(pieces)
        return [(key, head + "\n\n" + "\n\n".join(p)) for p in pieces]


# ----------------------------------------------------------------------------------------------------------------
# One source
# ----------------------------------------------------------------------------------------------------------------
def recipe_row_lens(recipe: dict) -> tuple[int, ...]:
    lens = set(ROW_LENS) | {int(p["seq_len"]) for p in (recipe.get("phases") or {}).values()}
    for s in recipe.get("sources", []):
        lens |= {int(k) for k in (s.get("val_min_rows") or {})}
    return tuple(sorted(lens))


def source_files(out: Path, name: str) -> list[Path]:
    pats = (f"{name}_train_??????.bin", f"{name}_val_??????.bin", f"{name}_train_??????.bin.tmp",
            f"{name}_val_??????.bin.tmp", f"{name}.done.json.tmp")
    return [p for pat in pats for p in out.glob(pat)]


def build_source(spec: dict, recipe: dict, out: Path, tok, raw: Raw, scale: float = 1.0, workers: int = 1,
                 gpt2_count=None) -> dict:
    """Build one source from scratch; returns (and writes, last) its done.json."""
    name, kind = spec["name"], spec["kind"]
    if kind not in ("docs", "repo_pack", "chat", "trace", "tools"):
        raise ValueError(f"source {name}: unknown kind {kind!r}")
    for p in source_files(out, name):  # what an interrupted build left
        p.unlink()
    t0 = time.time()
    defaults = {**DEFAULTS, **(recipe.get("defaults") or {})}
    used, listing, used_fallback = effective_spec(spec, raw)
    used = {"min_chars_per_token": defaults["min_chars_per_token"], "round_chars": defaults["round_chars"], **used}
    parts = resolve_parts(used, listing)
    long_docs = int(used.get("min_tokens", 0)) > 0
    target = max(1, int(float(used["target_tokens"]) * scale))
    val_min_docs = int(used.get("val_min_docs", defaults["val_min_docs"] if long_docs else 0))
    sink = Sink(
        name, out, target, int(recipe.get("shard_tokens", SHARD_TOKENS)),
        val_cap=int(float(used.get("val_tokens", defaults["val_tokens"])) * scale),
        val_min_docs=val_min_docs if scale >= 1.0 else int(math.ceil(val_min_docs * scale)),
        val_min_rows={int(k): int(v) for k, v in (used.get("val_min_rows") or {}).items()},
        row_lens=recipe_row_lens(recipe))
    rule = used.get("heldout", "hash")
    if rule == "longdocs_lite":
        if kind != "docs" or used.get("filter") or any(p["filter"] for p in parts):
            raise ValueError(f"source {name}: the longdocs_lite held-out rule needs kind docs and no row filter")
        heldout = LongdocsLiteHeldout(gpt2_count or gpt2_counter(workers), int(used.get("heldout_min_tokens", 16384)))
    elif rule == "hash":
        heldout = HashHeldout(float(used.get("val_fraction", defaults["val_fraction"])))
    else:
        raise ValueError(f"source {name}: unknown held-out rule {rule!r}")
    c: Counter = Counter()
    raw_files: list[dict] = []
    prog = Progress(name, sink, c)
    trace, decontam_meta, dc_docs, tdc = None, None, None, None
    if used.get("decontaminate") == "tokens":  # E42a main stage: the 13-token rule, on the ids written (any kind)
        cfg = recipe.get("decontamination")
        if not cfg:
            raise ValueError(f"source {name}: \"decontaminate\": \"tokens\" needs the recipe's \"decontamination\"")
        tdc = load_token_decontam(cfg, out, raw, tok)
        decontam_meta = {"mode": "tokens", "file": token_decontam_paths(out, tdc.n)[0].name, "token_ngram": tdc.n,
                         "token_frac": tdc.frac, "token_min_windows": tdc.min_windows, "token_min_size": tdc.min_size,
                         "windows": int(len(tdc.keys)), "tests": tdc.names}
    if kind == "tools":
        trace = ToolsRenderer(used, raw, c)
    elif kind == "trace" and tdc is not None:
        trace = TraceRenderer(used, None, c)
    elif kind == "trace":
        cfg = recipe.get("decontamination")
        dc = None
        if cfg and used.get("decontaminate", True):
            dc = load_decontam(cfg, out, raw)
            decontam_meta = {"file": decontam_paths(out, dc.n)[0].name, "ngram": dc.n, "ngrams": int(len(dc.hashes)),
                             "tests": dc.names}
        elif used.get("decontaminate", True):
            log(f"[{name}] !! the recipe has no \"decontamination\": the traces are NOT checked against the tests")
        trace = TraceRenderer(used, dc, c)
    elif kind == "docs" and used.get("decontaminate") is True:  # opt-in for documents (E42a: FLAN, StackExchange)
        cfg = recipe.get("decontamination")
        if not cfg:
            raise ValueError(f"source {name}: \"decontaminate\": true needs the recipe's \"decontamination\"")
        dc_docs = load_decontam(cfg, out, raw)
        decontam_meta = {"file": decontam_paths(out, dc_docs.n)[0].name, "ngram": dc_docs.n,
                         "ngrams": int(len(dc_docs.hashes)), "tests": dc_docs.names}
    log(f"[{name}] start: {kind} from {used.get('repo') or used.get('local')}, target {target:,} train tokens, "
        f"{sum(len(p['files']) for p in parts)} raw files listed in {len(parts)} part(s), held-out rule {rule}, "
        f"reading by {'local files' if used.get('local') else raw.mode}")
    if kind == "repo_pack":
        run_repo_pack(used, parts, sink, tok, raw, heldout, c, raw_files, prog, raw.raw_dir / f"{name}.rounds", scale)
    else:
        run_docs(used, parts, sink, tok, raw, heldout, c, raw_files, prog, trace, decontam=dc_docs, tdc=tdc)
    sink.close()
    if sink.train.docs == 0:
        raise RuntimeError(f"source {name}: no document kept ({dict(c)})")
    seconds = time.time() - t0
    done = {
        "name": name, "kind": kind, "repo": used.get("repo") or used.get("local"),
        "tokens": int(sink.train.tokens), "documents": int(sink.train.docs),
        "shards": [s["file"] for s in sink.train.shards], "val_shards": [s["file"] for s in sink.val.shards],
        "target_tokens": target, "short": bool(sink.train.tokens < target), "scale": scale,
        "train": sink.train.report(), "val": sink.val.report(),
        "heldout": {"rule": rule, "val_fallback_last_train_document": sink.val_fallback,
                    "dropped_documents": int(sink.val_dropped[0]), "dropped_tokens": int(sink.val_dropped[1])},
        "raw_files": raw_files, "raw_bytes": int(sum(r["bytes"] for r in raw_files)),
        "counters": {k: int(v) for k, v in sorted(c.items())},
        "seconds": round(seconds, 1), "tokens_per_s": round(c["tokenized"] / max(seconds, 1e-6)),
        "tokenizer": getattr(tok, "name", None), "eot": int(tok.eot), "finished_utc": utc(),
        "used_fallback": used_fallback, "recipe": spec,
    }
    if decontam_meta:
        decontam_meta["dropped"] = {k[len("decontam_drop_"):]: int(v) for k, v in sorted(c.items())
                                    if k.startswith("decontam_drop_")}
        decontam_meta["dropped_documents"] = int(c["decontam_dropped"])
        done["decontamination"] = decontam_meta
    if sink.val_fallback:
        log(f"[{name}] !! no document was held out by the rule (tiny build): the last train document is the val shard")
    if done["short"]:
        log(f"[{name}] !! SHORT: {sink.train.tokens:,} train tokens of {target:,} — the raw files listed ran out")
    write_json(out / f"{name}.done.json", done)
    tr = done["train"]
    log(f"[{name}] done: {tr['tokens']:,} train tokens in {tr['documents']:,} docs, {len(tr['shards'])} shard(s); "
        f"val {done['val']['tokens']:,} tokens in {done['val']['documents']:,} docs; "
        f"{tr['bytes_per_token']} bytes/token; {len(raw_files)} raw files ({done['raw_bytes'] / 1e9:.2f} GB); "
        f"{seconds:.0f} s, {done['tokens_per_s'] / 1e6:.2f}M tokens/s tokenized")
    if kind == "trace":
        drops = {k[len("trace_"):]: v for k, v in sorted(done["counters"].items())
                 if k.startswith("trace_") and k != "trace_kept"}
        log(f"[{name}] traces: {c['rows']:,} rows read, {c['filtered']:,} filtered out by the recipe, "
            f"{c['trace_kept']:,} rendered; dropped {drops or 'none'}; decontamination dropped "
            f"{c['decontam_dropped']:,} {(decontam_meta or {}).get('dropped') or ''}")
    return done


# ----------------------------------------------------------------------------------------------------------------
# mix.json and the supply report
# ----------------------------------------------------------------------------------------------------------------
def count_rows(files: list[Path], rule: str, seq_len: int, eot: int) -> int:
    """Rows BinRowDataset would find in these shards (its _stream_rows / _doc_rows)."""
    n = 0
    for p in files:
        sh = shard_tokens(p)
        if rule == "stream":
            n += len(sh) // seq_len
        else:
            starts = np.flatnonzero(np.asarray(sh) == eot)
            ends = np.append(starts[1:], len(sh))
            n += int(((ends - starts) // seq_len).sum())
    return n


def rows_available(done: dict, split: str, rule: str, seq_len: int, out: Path, eot: int) -> int | None:
    """From the done.json when it has the count; else counted in the shard files when they are here."""
    n = (((done.get(split) or {}).get("rows") or {}).get(rule) or {}).get(str(seq_len))
    if n is not None:
        return int(n)
    files = sorted(out.glob(f"{done.get('name', '')}_{split}_??????.bin"))
    return count_rows(files, rule, seq_len, eot) if files else None


def fill_weights(phase: dict, sources: dict, S: int, tokens: float, out: Path, eot: int) -> dict:
    """A train entry with "fill": NAME may hold less than its planned share (a trace set whose yield under the
    per-problem cap is only known once built): its weight drops to 99 % of what it holds (rows x repeat, so it is
    read at most once over) and the rest of its planned weight moves to source NAME; an entry left with nothing is
    removed (listed under "filled_out"). The weights in mix.json are then the ones the trainer must use; the plan
    stays in "weight_planned". Entries without "fill" are untouched."""
    if not any("fill" in e for e in phase["train"]):
        return phase
    wsum = float(sum(float(e.get("weight", 1.0)) for e in phase["train"])) or 1.0
    w = {e["name"]: float(e.get("weight", 1.0)) for e in phase["train"]}
    moves = []
    for e in phase["train"]:
        if "fill" not in e:
            continue
        if e["fill"] not in w or "fill" in next(x for x in phase["train"] if x["name"] == e["fill"]):
            raise ValueError(f"{e['name']}: fill source {e['fill']!r} must be a train entry of the phase without a fill")
        rule = e.get("rule", phase.get("rule", "stream"))
        done = sources.get(e["name"])
        have = (rows_available(done, "train", rule, S, out, eot) if done else 0) or 0
        cap = 0.99 * have * float(e.get("repeat", 1.0)) * S / tokens * wsum  # the largest weight it can feed
        if cap < w[e["name"]]:
            moves.append({"from": e["name"], "to": e["fill"], "weight_planned": w[e["name"]],
                          "weight": round(cap, 6), "moved": round(w[e["name"]] - cap, 6)})
            w[e["fill"]] += w[e["name"]] - cap
            w[e["name"]] = cap
    if not moves:
        return phase
    train = []
    for e in phase["train"]:
        if w[e["name"]] <= 0:
            continue
        if abs(w[e["name"]] - float(e.get("weight", 1.0))) > 1e-12:
            e = {**e, "weight": round(w[e["name"]], 6), "weight_planned": float(e.get("weight", 1.0))}
        train.append(e)
    for m in moves:
        log(f"fill: {m['from']} holds weight {m['weight']:.6f} of the planned {m['weight_planned']:.6f}; "
            f"{m['moved']:.6f} moved to {m['to']}")
    return {**phase, "train": train, "fills": moves,
            "filled_out": [e["name"] for e in phase["train"] if w[e["name"]] <= 0]}


def write_mix(recipe: dict, out: Path, scale: float = 1.0) -> tuple[dict, list[str]]:
    """DIR/mix.json from the done.json files in DIR; returns (mix, names of built sources that are missing)."""
    eot = int(recipe.get("eot", 0))
    sources, missing, external_missing = {}, [], []
    for spec in recipe["sources"]:
        path = out / f"{spec['name']}.done.json"
        if path.exists():
            sources[spec["name"]] = json.loads(path.read_text(encoding="utf-8"))
            sources[spec["name"]].setdefault("name", spec["name"])
        else:
            (external_missing if spec["kind"] == "external" else missing).append(spec["name"])
    phases, budget, repeats = {}, defaultdict(dict), defaultdict(lambda: 1.0)
    for pname, phase in (recipe.get("phases") or {}).items():
        S, tokens = int(phase["seq_len"]), float(phase["tokens"]) * scale
        phase = fill_weights(phase, sources, S, tokens, out, eot)
        wsum = float(sum(float(e.get("weight", 1.0)) for e in phase["train"])) or 1.0
        rules = {e["name"]: e.get("rule", phase.get("rule", "stream")) for e in phase["train"]}
        supply, eval_supply = [], []
        for e in phase["train"]:
            need_tokens = float(e.get("weight", 1.0)) / wsum * tokens
            need = int(math.ceil(need_tokens / S))
            rep = float(e.get("repeat", 1.0))  # the phase may read the source up to `rep` times
            repeats[e["name"]] = max(repeats[e["name"]], rep)
            done = sources.get(e["name"])
            have = rows_available(done, "train", rules[e["name"]], S, out, eot) if done else None
            row = {"name": e["name"], "rule": rules[e["name"]], "rows_needed": need, "rows_available": have,
                   "short": have is None or have * rep < need, "missing": done is None}
            if "repeat" in e:
                row["repeat"] = rep
            supply.append(row)
            budget[e["name"]][pname] = int(need_tokens)
        for e in phase.get("eval") or []:
            rule = e.get("rule", rules.get(e["name"], phase.get("rule", "stream")))
            done = sources.get(e["name"])
            have = rows_available(done, "val", rule, S, out, eot) if done else None
            eval_supply.append({"name": e["name"], "rule": rule, "rows_needed": int(e.get("rows", 0)),
                                "rows_available": have, "short": have is None or have < int(e.get("rows", 0)),
                                "missing": done is None})
        phases[pname] = {**phase, "supply": supply, "eval_supply": eval_supply}
    token_budget = {}
    for name, per in budget.items():
        built = sources.get(name, {}).get("tokens")
        token_budget[name] = {"tokens_built": built, "tokens_needed": per, "tokens_needed_total": sum(per.values()),
                              "short": built is None or built * repeats[name] < sum(per.values())}
        if repeats[name] != 1.0:
            token_budget[name]["repeat"] = repeats[name]
    mix = {"name": recipe.get("name", "mix"), "tokenizer": "tokenizer", "tokenizer_source": recipe.get("tokenizer"),
           "vocab_size": int(recipe.get("vocab_size", 0)), "eot": eot, "scale": scale, "created_utc": utc(),
           "missing": missing, "external_missing": external_missing, "sources": sources, "phases": phases,
           "token_budget": token_budget}
    write_json(out / "mix.json", mix)
    return mix, missing


def print_supply(mix: dict) -> None:
    def cell(v):
        return "-" if v is None else f"{v:,}"

    for pname, phase in mix["phases"].items():
        print(f"\n== supply, phase {pname}: seq_len {phase['seq_len']:,}, "
              f"{float(phase['tokens']) * mix['scale'] / 1e9:.4g}B tokens")
        print(f"   {'source':<18}{'split':<7}{'rule':<8}{'rows needed':>13}{'rows available':>16}{'x':>8}"
              f"{'repeat':>8}")
        for split, rows in (("train", phase["supply"]), ("val", phase["eval_supply"])):
            for r in rows:
                ratio = "-" if not r["rows_available"] or not r["rows_needed"] else \
                    f"{r['rows_available'] / r['rows_needed']:.2f}"
                flag = ("   !! MISSING" if r["missing"] else "   !! SHORT") if r["short"] else ""
                rep = f"{r['repeat']:.2f}" if r.get("repeat", 1.0) != 1.0 else ""
                print(f"   {r['name']:<18}{split:<7}{r['rule']:<8}{cell(r['rows_needed']):>13}"
                      f"{cell(r['rows_available']):>16}{ratio:>8}{rep:>8}{flag}")
    print("\n== tokens needed over all phases (a source used by several phases is read once: later phases get its "
          "last shards; 'repeat' > 1: the phase may read it that many times)")
    print(f"   {'source':<18}{'built':>16}{'needed':>16}{'reads':>8}")
    for name, b in mix["token_budget"].items():
        reads = f"{b['tokens_needed_total'] / b['tokens_built']:.2f}" if b["tokens_built"] else "-"
        print(f"   {name:<18}{cell(b['tokens_built']):>16}{cell(b['tokens_needed_total']):>16}{reads:>8}"
              f"{'   !! SHORT' if b['short'] else ''}")
    short = sorted({r["name"] for p in mix["phases"].values() for r in p["supply"] + p["eval_supply"] if r["short"]}
                   | {n for n, b in mix["token_budget"].items() if b["short"]})
    if short:
        print(f"\n!! SHORT OR MISSING: {', '.join(short)} — the trainer repeats rows of a short source; "
              f"a missing source has no rows at all")
    if mix["missing"]:
        print(f"!! NOT BUILT: {', '.join(mix['missing'])}")
    if mix["external_missing"]:
        print(f"   external sources not in this folder yet: {', '.join(mix['external_missing'])}")
    sys.stdout.flush()


# ----------------------------------------------------------------------------------------------------------------
# --list
# ----------------------------------------------------------------------------------------------------------------
def list_sources(specs: list[dict], raw: Raw, tokenizer: str | None = None) -> bool:
    """Print, per source, the Hub files it would read and whether the repo answers without a token."""
    ok = True
    if tokenizer and not Path(tokenizer).exists():
        try:
            from huggingface_hub import HfApi

            info = retry(lambda: HfApi(token=False).model_info(tokenizer, token=False), f"model {tokenizer}")
            gated = bool(getattr(info, "gated", False) or getattr(info, "private", False))
            print(f"tokenizer {tokenizer}: {'GATED' if gated else 'reachable without a token'}")
            ok &= not gated
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"tokenizer {tokenizer}: !! NOT REACHABLE: {type(e).__name__}: {str(e)[:200]}")
    for spec in specs:
        cands = [("", spec)]
        if spec.get("fallback"):
            fb = {k: v for k, v in spec.items() if k not in ("fallback", "parts", "files", "filter")}
            cands.append((" (fallback)", {**fb, **spec["fallback"]}))
        for tag, s in cands:
            where = s.get("repo") or s.get("local")
            try:
                parts = resolve_parts(s, raw.listing(s))
                if not s.get("local"):  # the first file answers a request (with the token only if "gated")
                    from huggingface_hub import get_hf_file_metadata, hf_hub_url

                    first = parts[0]["files"][0][0]
                    retry(lambda: get_hf_file_metadata(hf_hub_url(s["repo"], first, repo_type="dataset"),
                                                       token=hub_token(s)), f"head {where}/{first}")
                n = sum(len(p["files"]) for p in parts)
                gb = sum(b for p in parts for _, b in p["files"]) / 1e9
                print(f"{s['name']}{tag}: {where}: reachable{' with the token' if s.get('gated') else ' without a token'}; {n} file(s), {gb:.2f} GB listed, "
                      f"target {float(s['target_tokens']):.3g} tokens")
                for p in parts:
                    names = [f for f, _ in p["files"]]
                    shown = names if len(names) <= 4 else names[:3] + [f"... {len(names) - 3} more"]
                    print(f"    {p['label']} (to {100 * p['cum_share']:.0f} % of the target): {', '.join(shown)}")
            except Exception as e:  # noqa: BLE001
                ok = ok and bool(tag)  # an unreachable fallback is a warning only
                print(f"{s['name']}{tag}: {where}: !! NOT REACHABLE: {type(e).__name__}: {str(e)[:300]}")
    sys.stdout.flush()
    return ok


# ----------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------
def run(args, tok=None, raw: Raw | None = None, gpt2_count=None) -> int:
    recipe = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [s["name"] for s in recipe["sources"]]
    if len(set(names)) != len(names):
        raise ValueError("the recipe names a source twice")
    only = [n for n in (args.only or "").split(",") if n]
    unknown = [n for n in only if n not in names]
    if unknown:
        raise ValueError(f"--only: no source named {unknown}; the recipe has {names}")
    todo = [s for s in recipe["sources"] if s["kind"] != "external" and (not only or s["name"] in only)]
    if args.names == "external":
        print("\n".join(s["name"] for s in recipe["sources"] if s["kind"] == "external"))
        return 0
    if args.names:
        print("\n".join(s["name"] for s in sorted(todo, key=lambda s: -float(s.get("target_tokens", 0)))))
        return 0
    tokenizer = args.tokenizer or recipe.get("tokenizer")
    mode = args.read if args.read != "auto" else ("stream" if args.scale < 0.05 else "download")
    raw = raw or Raw(Path(args.raw) if args.raw else out / "_raw", mode)
    if args.list:
        return 0 if list_sources(todo, raw, tokenizer) else 1
    if args.decontam_only:
        if not recipe.get("decontamination"):
            raise ValueError(f"{args.recipe} has no \"decontamination\" section")
        dc = load_decontam(recipe["decontamination"], out, raw)
        log(f"decontamination set ready: {len(dc.hashes):,} {dc.n}-grams of {', '.join(dc.names)}")
        if "token_ngram" in recipe["decontamination"]:  # m21mix_v8: the 13-token index too
            tdc = load_token_decontam(recipe["decontamination"], out, raw, Tok(tokenizer))
            log(f"token decontamination set ready: {len(tdc.keys):,} {tdc.n}-token windows of {len(tdc.size):,} "
                f"test texts")
        return 0

    failed: dict[str, str] = {}
    if not args.mix_only:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
        os.environ["RAYON_NUM_THREADS"] = str(max(1, args.workers))
        if tok is None:
            tok = Tok(tokenizer)
        for key in ("eot", "vocab_size"):
            if key in recipe and int(recipe[key]) != int(getattr(tok, key)):
                raise ValueError(f"the recipe says {key} = {recipe[key]}, "
                                 f"the tokenizer {tokenizer} has {getattr(tok, key)}")
        tok.save(out / "tokenizer")
        for spec in todo:
            name = spec["name"]
            done_path = out / f"{name}.done.json"
            if done_path.exists():
                old = json.loads(done_path.read_text(encoding="utf-8"))
                same = old.get("recipe") == spec and float(old.get("scale", 1.0)) == float(args.scale)
                log(f"[{name}] already built ({old.get('tokens', 0):,} train tokens): skipped"
                    + ("" if same else " — !! its done.json was built from a different recipe entry or scale; "
                                       "delete it to rebuild"))
                continue
            try:
                build_source(spec, recipe, out, tok, raw, args.scale, args.workers, gpt2_count)
            except Exception as e:  # noqa: BLE001  one source's failure must not stop the others
                failed[name] = f"{type(e).__name__}: {e}"
                log(f"[{name}] !! FAILED: {failed[name]}")
                traceback.print_exc()
                sys.stderr.flush()
    missing: list[str] = []
    if not args.no_mix:
        if tok is None and not (out / "tokenizer" / "tokenizer.json").exists():
            Tok(tokenizer).save(out / "tokenizer")
        mix, missing = write_mix(recipe, out, args.scale)
        print_supply(mix)
        log(f"wrote {out / 'mix.json'}: {len(mix['sources'])} source(s)")
        # a built source whose rows at a phase's length neither its done.json nor shards here give: run_e33n.py
        # reads it as empty and refuses the phase (2026-11-29: run 11's mix was written on the laptop with only the
        # new sets' shards present; twelve launches stopped at "long start")
        unknown = sorted({r["name"] for p in mix["phases"].values() for r in p["supply"]
                          if r["rows_available"] is None and r["name"] in mix["sources"]})
        if unknown:
            print(f"!! ROWS UNKNOWN: {', '.join(unknown)} - no count in the done.json and no shards in {out}; the "
                  f"trainer reads such a source as empty (copy the shards here, or build the mix where they are)")
            return 3
    if not args.mix_only:
        built = [s["name"] for s in todo if s["name"] not in failed]
        log(f"summary: {len(built)} of {len(todo)} source(s) built or already there: {', '.join(built) or '-'}")
    for name, err in failed.items():
        log(f"summary: !! {name} FAILED: {err}")
    if failed:
        return 1
    return 1 if (missing and not only and not args.no_mix) else 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--out", required=True, help="the mix folder (shards, done.json files, tokenizer, mix.json)")
    ap.add_argument("--only", default="", help="comma-separated source names (default: every source)")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every token target (0.001: a smoke build)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="tokenizer threads")
    ap.add_argument("--tokenizer", default=None, help="Hub id or folder (default: the recipe's)")
    ap.add_argument("--list", action="store_true", help="print the Hub files per source and whether each repo "
                                                        "answers without a token; build nothing")
    ap.add_argument("--names", nargs="?", const="build", choices=("build", "external"),
                    help="print the source names this run would build, largest target first (or: the external ones)")
    ap.add_argument("--read", choices=("auto", "download", "stream"), default="auto",
                    help="download: whole raw files to --raw, deleted after use; stream: read over HTTP only as far "
                         "as needed; auto: stream when --scale < 0.05")
    ap.add_argument("--raw", default=None, help="folder for raw downloads and temporary files (default: OUT/_raw)")
    ap.add_argument("--no-mix", action="store_true", help="do not write mix.json (parallel per-source runs)")
    ap.add_argument("--mix-only", action="store_true", help="only write mix.json from the done.json files in OUT")
    ap.add_argument("--decontam-only", action="store_true",
                    help="only build OUT/decontam_<n>gram.npz from the recipe's test sets (before parallel builds)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
