"""E42 (2026-12-19): bytes per token of candidate tokenizers on samples of our trunk mix, long sources and trace sets.

Reads the first row group (parquet) or first lines (json.gz / jsonl) of one file per source through the Hub's
file system, caps each source at MAX_BYTES of UTF-8 text, and encodes it with each tokenizer (no special tokens).
Our own sources are read from their validation shards (uint16 SmolLM2 ids), decoded back to text: copy
s3://<bucket>/data/m21mix_v5/<source>_val_000000.bin into VAL_DIR, and tokenizer/tokenizer.json as
VAL_DIR/smollm2_tokenizer.json. Run: HF_HUB_DISABLE_IMPLICIT_TOKEN=1 uv run --no-project --with 'tokenizers==0.22.1'
--with huggingface_hub --with pyarrow --with numpy python -I scripts/e42_tok_bench.py out.json
Results of 2026-12-19: docs/2_Experiments_Registry/results/evaluations/E42_concept_tree_05b/tok_bench.json
"""
import gzip, io, json, sys, time
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download, list_repo_files
from tokenizers import Tokenizer

MAX_BYTES = 1_500_000
fs = HfFileSystem(token=False)

VAL_DIR = "val"
SHARD_SOURCES = [("nemotron_cc_hq","trunk"),("nemotron_cc_dqa","trunk"),("dclm_edu","trunk"),("fineweb_edu","trunk"),
    ("code_files","trunk"),("nemotron_cc_math","trunk"),("wiki_rewrite","trunk"),("rqa","trunk"),("math_textbooks","trunk"),
    ("books","long"),("arxiv","long"),("pdfs","long"),("code_repos","long"),("infinibyte","decay"),("chat","decay")]
SOURCES = [
    ("openthoughts3", "open-thoughts/OpenThoughts3-1.2M", "data/*.parquet", "conversations", "traces"),
    ("openmathreasoning", "nvidia/OpenMathReasoning", "data/cot-*.parquet", ["problem", "generated_solution"], "traces"),
    ("big_reasoning_traces", "allenai/big-reasoning-traces", "*", None, "traces"),
]

TOKENIZERS = [
    ("SmolLM2 (49,152)", "HuggingFaceTB/SmolLM2-135M"),
    ("LFM2 (65,536)", "LiquidAI/LFM2-350M"),
    ("Olmo 3 (100,352)", "allenai/Olmo-3-1025-7B"),
    ("SmolLM3 / Llama 3.2 (128,256)", "HuggingFaceTB/SmolLM3-3B"),
    ("Qwen3 (151,669)", "Qwen/Qwen3-0.6B"),
    ("Comma (64,256)", "common-pile/comma-v0.1-1t"),
    ("MiniCPM4 (73,448)", "openbmb/MiniCPM4-0.5B"),
    ("Baguettotron (65,536)", "PleIAs/Baguettotron"),
]


def resolve(repo, pattern):
    if "*" not in pattern:
        return pattern
    files = sorted(f for f in list_repo_files(repo, repo_type="dataset", token=False)
                   if f.endswith((".parquet", ".json.gz", ".jsonl", ".jsonl.gz", ".jsonl.zst")))
    import fnmatch
    m = [f for f in files if fnmatch.fnmatch(f, pattern)] if pattern != "*" else files
    return m[0] if m else None


def as_text(row, col):
    if col is None:
        for k in ("text", "content", "response", "generated_solution", "messages", "conversations"):
            if k in row and row[k]:
                return as_text(row, k)
        return " ".join(str(v) for v in row.values() if isinstance(v, str))
    if isinstance(col, list):
        return "\n\n".join(as_text(row, c) for c in col)
    v = row.get(col)
    if isinstance(v, list):
        return "\n\n".join((m.get("value") or m.get("content") or "") if isinstance(m, dict) else str(m) for m in v)
    return v if isinstance(v, str) else ""


def sample(repo, pattern, col):
    f = resolve(repo, pattern)
    if f is None:
        raise RuntimeError(f"no file for {pattern}")
    path = f"datasets/{repo}/{f}"
    texts, n = [], 0
    if f.endswith(".parquet"):
        with fs.open(path, "rb") as fh:
            pf = pq.ParquetFile(fh)
            for rg in range(pf.num_row_groups):
                tab = pf.read_row_group(rg)
                for row in tab.to_pylist():
                    t = as_text(row, col)
                    if t:
                        texts.append(t); n += len(t.encode())
                    if n >= MAX_BYTES:
                        return f, texts
    else:
        with fs.open(path, "rb") as fh:
            stream = gzip.GzipFile(fileobj=fh) if f.endswith(".gz") else fh
            for line in io.TextIOWrapper(stream, encoding="utf-8"):
                t = as_text(json.loads(line), col)
                if t:
                    texts.append(t); n += len(t.encode())
                if n >= MAX_BYTES:
                    break
    return f, texts


def main():
    toks = {}
    for name, repo in TOKENIZERS:
        try:
            p = hf_hub_download(repo, "tokenizer.json", token=False)
            toks[name] = Tokenizer.from_file(p)
            print(f"tokenizer {name}: vocab {len(toks[name].get_vocab(with_added_tokens=True))}", flush=True)
        except Exception as e:
            print(f"tokenizer {name} FAILED: {e}", flush=True)
    results = {}
    import numpy as np
    smol = Tokenizer.from_file(f"{VAL_DIR}/smollm2_tokenizer.json")
    for name, group in SHARD_SOURCES:
        ids = np.fromfile(f"{VAL_DIR}/{name}_val_000000.bin", dtype=np.uint16)
        cuts = np.flatnonzero(ids == 0)
        docs, start = [], 0
        for c in list(cuts) + [len(ids)]:
            if c > start:
                docs.append(ids[start:c].tolist())
            start = c + 1
        texts, n = [], 0
        for d in docs:
            t = smol.decode(d, skip_special_tokens=False)
            texts.append(t); n += len(t.encode())
            if n >= MAX_BYTES:
                break
        nbytes = sum(len(t.encode()) for t in texts)
        row = {"group": group, "file": f"s3 val shard", "docs": len(texts), "bytes": nbytes}
        for tn, tk in toks.items():
            ntok = sum(len(e.ids) for e in tk.encode_batch(texts, add_special_tokens=False))
            row[tn] = nbytes / ntok
        results[name] = row
        print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    for name, repo, pattern, col, group in SOURCES:
        t0 = time.time()
        try:
            f, texts = sample(repo, pattern, col)
        except Exception as e:
            print(f"source {name} FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
            continue
        nbytes = sum(len(t.encode()) for t in texts)
        row = {"group": group, "file": f, "docs": len(texts), "bytes": nbytes}
        for tn, tk in toks.items():
            ntok = sum(len(e.ids) for e in tk.encode_batch(texts, add_special_tokens=False))
            row[tn] = nbytes / ntok
        results[name] = row
        print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}),
              f"{time.time()-t0:.0f}s", flush=True)
    json.dump(results, open(sys.argv[1] if len(sys.argv) > 1 else "tok_bench.json", "w"), indent=1)


if __name__ == "__main__":
    main()
