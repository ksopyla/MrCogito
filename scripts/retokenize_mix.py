"""Re-tokenize a built data mix with another tokenizer (E43, 2026-12-19: m21mix_xl1_natrep, SmolLM2 -> Olmicro's dolma2).

Input: a mix directory written by scripts/build_m21_mix.py (or assembled like it): DIR/mix.json, the shards
DIR/<source>_{train,val}_NNNNNN.bin (data/bin_token_dataset.py layout; <|endoftext|> STARTS every document), and the
source tokenizer in DIR/tokenizer/ (else mix.json's tokenizer_source, from the Hub).

Per shard: split at the source <|endoftext|>, decode each document with the source tokenizer (special tokens kept as
their text), encode the text with the target tokenizer (no special token added; special-token strings inside the text
are split as ordinary text, as the builder encodes documents, so a literal "<|endoftext|>" in a page never starts a
document), and write the target <|endoftext|> + ids per document, in the same order, to a shard of the same name:
uint32 ids (header slot 3 = 4) when the target has more than 65,536 ids, else uint16. A sample of documents per shard
(--check_docs) is checked both ways: the source ids re-encoded from the decoded text (SmolLM2's byte-level BPE
round-trips, except where the builder concatenated separately-encoded pieces: code repositories), and the target ids
decoded back to the same text. Streaming: one batch of documents (--batch_tokens) in memory per process.

Output:
  OUT/<the same shard names>.bin
  OUT/_retok/<shard>.json     that shard's measurements; written after the shard, it marks the shard complete (resume:
                              a shard with its .json, the token count in both and the right file size is skipped)
  OUT/<source>.done.json      the source's done.json with every token count from the new shards: measured where every
                              shard of the split was converted, else scaled by the source's measured ratio ("estimated")
  OUT/tokenizer/              the target tokenizer, loadable by transformers' AutoTokenizer (pad = its pad, else eos)
  OUT/mix.json                scripts/build_m21_mix.py's write_mix over those done.json files: tokenizer_source,
                              vocab_size, eot and token_dtype of the target; each phase's token budget scaled by its
                              sources' weighted ratio (the same text; the old budget kept as tokens_before_retokenize),
                              rows needed / available recounted; "token_ratio" {source: target tokens / source tokens,
                              <|endoftext|> included}; "retokenize" (provenance, round-trip rates, shards done)

Sources whose shards are whole rows (scripts/build_reasoning_rows.py / build_docqa_rows.py: a "seq_len" in their
done.json) are refused unless --allow_row_sources: re-tokenizing changes every row's length, so the planted rows no
longer line up with seq_len (rebuild them with the target tokenizer instead).

Usage:
  uv run python scripts/retokenize_mix.py --mix DIR --target allenai/olmicro-810m-base --out OUT --procs 16
  uv run python scripts/retokenize_mix.py ... --shards 'usgpo_val_*' --check_docs 1000      # a subset, checked more
  uv run python scripts/retokenize_mix.py ... --mix_only                                     # mix.json from what is done
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_m21_mix import (  # noqa: E402  (numpy + stdlib only: no torch in the worker processes)
    HEADER_INTS, HIST, MAGIC, ROW_LENS, TOKEN_BYTES_SLOT, VERSION, shard_tokens, utc, write_json, write_mix)

STATS_DIR = "_retok"


def log(msg: str) -> None:
    print(f"[{utc()}] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# Tokenizers
# ----------------------------------------------------------------------------------------------------------------
def load_hf_tokenizer(name_or_dir: str):
    """transformers' tokenizer (anonymous Hub access). A tokenizer_class this transformers does not know (Olmicro's
    "TokenizersBackend", a transformers 5 name) is rebuilt as PreTrainedTokenizerFast from tokenizer.json and the
    special tokens of tokenizer_config.json, so the saved copy loads with AutoTokenizer here."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    try:
        return AutoTokenizer.from_pretrained(name_or_dir, token=False)
    except ValueError as e:
        if "does not exist or is not currently imported" not in str(e):
            raise

    def fetch(fname: str) -> str:
        if Path(name_or_dir).is_dir():
            return str(Path(name_or_dir) / fname)
        from huggingface_hub import hf_hub_download
        return hf_hub_download(name_or_dir, fname, token=False)

    cfg = json.loads(Path(fetch("tokenizer_config.json")).read_text())
    kw = {k: cfg[k] for k in ("bos_token", "eos_token", "unk_token", "pad_token", "model_max_length",
                              "clean_up_tokenization_spaces", "chat_template") if cfg.get(k) is not None}
    return PreTrainedTokenizerFast(tokenizer_file=fetch("tokenizer.json"), **kw)


def hub_revision(name: str) -> str | None:
    if Path(name).is_dir():
        return None
    try:
        from huggingface_hub import model_info
        return model_info(name, token=False).sha
    except Exception:  # provenance only
        return None


def save_tokenizer(hf, path: Path) -> None:
    """path/ with pad = the tokenizer's own pad (else eos); written to a temporary folder, then renamed."""
    path = Path(path)
    if (path / "tokenizer.json").exists():
        return
    if hf.pad_token is None:
        hf.pad_token = hf.eos_token
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    hf.save_pretrained(str(tmp))
    os.replace(tmp, path)


_TOK: dict = {}


def _tokenizers(src_json: str, tgt_json: str):
    """(source decoder, source plain encoder, target plain encoder, target decoder), cached per process. "plain":
    special-token strings in the text are split as ordinary text (build_m21_mix.Tok's document encoding)."""
    key = (src_json, tgt_json)
    if key not in _TOK:
        from tokenizers import Tokenizer

        src, tgt = Tokenizer.from_file(src_json), Tokenizer.from_file(tgt_json)
        src_plain, tgt_plain = Tokenizer.from_str(src.to_str()), Tokenizer.from_str(tgt.to_str())
        src_plain.encode_special_tokens = True
        tgt_plain.encode_special_tokens = True
        _TOK[key] = (src, src_plain, tgt_plain, tgt)
    return _TOK[key]


def _encode(tok, texts: list[str]) -> list[list[int]]:
    fn = getattr(tok, "encode_batch_fast", tok.encode_batch)
    return [e.ids for e in fn(texts, add_special_tokens=False)]


# ----------------------------------------------------------------------------------------------------------------
# One shard
# ----------------------------------------------------------------------------------------------------------------
def _header(n: int, wide: bool) -> bytes:
    header = np.zeros(HEADER_INTS, dtype=np.int32)
    header[0], header[1], header[2] = MAGIC, VERSION, n
    if wide:
        header[TOKEN_BYTES_SLOT] = 4
    return header.tobytes()


def shard_complete(out_bin: Path, stats_path: Path, src_tokens: int | None = None) -> bool:
    """The output shard and its measurements agree (count, file size) and were made from a source of src_tokens."""
    if not (out_bin.exists() and stats_path.exists()):
        return False
    try:
        st = json.loads(stats_path.read_text())
        n = len(shard_tokens(out_bin))
        width = 4 if st["target_dtype"] == "uint32" else 2
    except Exception:
        return False
    return (st.get("target_tokens") == n and out_bin.stat().st_size == HEADER_INTS * 4 + width * n
            and (src_tokens is None or st.get("source_tokens") == src_tokens))


def retok_shard(job: dict) -> dict:
    """Convert one shard (job: paths, tokenizers, eot ids, options); returns and writes its measurements."""
    t0 = time.time()
    src_dec, src_plain, tgt_plain, tgt_dec = _tokenizers(job["src_tokenizer"], job["tgt_tokenizer"])
    src_eot, tgt_eot = int(job["src_eot"]), int(job["tgt_eot"])
    wide = job["target_dtype"] == "uint32"
    dtype = np.uint32 if wide else np.uint16
    row_lens = [int(s) for s in job["row_lens"]]
    special = np.asarray(sorted(int(i) for i in job["src_special_ids"] if int(i) != src_eot), dtype=np.int64)
    ids = shard_tokens(Path(job["src"]))
    n = len(ids)
    starts = np.flatnonzero(np.asarray(ids) == src_eot)
    if n and (len(starts) == 0 or starts[0] != 0):
        raise ValueError(f"{job['src']}: the shard does not start with <|endoftext|> (id {src_eot})")
    ends = np.append(starts[1:], n).astype(np.int64)
    n_docs = len(starts)
    pick = set(np.unique(np.linspace(0, n_docs - 1, min(int(job["check_docs"]), n_docs)).round().astype(np.int64))
               .tolist()) if n_docs and int(job["check_docs"]) > 0 else set()
    st = {"file": Path(job["out"]).name, "source": job["source"], "split": job["split"], "documents": int(n_docs),
          "source_tokens": int(n), "target_tokens": 0, "text_bytes": 0, "target_dtype": job["target_dtype"],
          "eot_inside_removed": 0, "source_special_tokens": 0, "empty_documents": 0,
          "length_hist": {str(t): [0, 0] for t in HIST}, "doc_rows": {str(s): 0 for s in row_lens},
          "check": {"documents": 0, "source_round_trip_exact": 0, "target_round_trip_exact": 0,
                    "replacement_char_documents": 0, "first_source_mismatch": None, "first_target_mismatch": None}}
    if len(special):
        st["source_special_tokens"] = int(np.isin(np.asarray(ids), special).sum())
    out = Path(job["out"])
    tmp = out.with_name(out.name + ".tmp")
    batch_tokens = int(job["batch_tokens"])
    with open(tmp, "wb") as f:
        f.write(_header(0, wide))
        d = 0
        while d < n_docs:
            e, tok_sum = d, 0
            while e < n_docs and (e == d or (tok_sum < batch_tokens and e - d < 8192)):
                tok_sum += int(ends[e] - starts[e])
                e += 1
            seqs = [np.asarray(ids[starts[k] + 1: ends[k]]).tolist() for k in range(d, e)]
            texts = src_dec.decode_batch(seqs, skip_special_tokens=False)
            enc = _encode(tgt_plain, texts)
            parts = []
            for k, (text, t_ids) in enumerate(zip(texts, enc)):
                arr = np.asarray(t_ids, dtype=np.int64)
                if len(arr) and (arr == tgt_eot).any():  # cannot happen with the plain encoder; kept as a guard
                    arr = arr[arr != tgt_eot]
                    st["eot_inside_removed"] += 1
                m = len(arr) + 1
                st["empty_documents"] += int(m == 1)
                st["target_tokens"] += m
                st["text_bytes"] += len(text.encode("utf-8"))
                for t in HIST:  # the builder's histogram: documents of >= t text tokens, and their text tokens
                    if m - 1 >= t:
                        st["length_hist"][str(t)][0] += 1
                        st["length_hist"][str(t)][1] += m - 1
                for s in row_lens:  # the builder's doc rows: (document length incl. <|endoftext|>) // seq_len
                    st["doc_rows"][str(s)] += m // s
                doc = np.empty(m, dtype=dtype)
                doc[0] = tgt_eot
                doc[1:] = arr
                parts.append(doc)
                if d + k in pick:
                    c = st["check"]
                    c["documents"] += 1
                    c["replacement_char_documents"] += int("�" in text)
                    back = _encode(src_plain, [text])[0]
                    if back == seqs[k]:
                        c["source_round_trip_exact"] += 1
                    elif c["first_source_mismatch"] is None:
                        j = next((i for i, (a, b) in enumerate(zip(back, seqs[k])) if a != b), min(len(back), len(seqs[k])))
                        c["first_source_mismatch"] = {"document": d + k, "position": j, "source_ids": len(seqs[k]),
                                                      "re_encoded_ids": len(back)}
                    if tgt_dec.decode(arr.tolist(), skip_special_tokens=False) == text:
                        c["target_round_trip_exact"] += 1
                    elif c["first_target_mismatch"] is None:
                        c["first_target_mismatch"] = {"document": d + k}
            if parts:
                f.write(np.concatenate(parts).tobytes())
            d = e
        f.seek(0)
        f.write(_header(st["target_tokens"], wide))
    os.replace(tmp, out)
    st["seconds"] = round(time.time() - t0, 2)
    st["ratio"] = round(st["target_tokens"] / n, 6) if n else None
    st["finished_utc"] = utc()
    write_json(Path(job["stats"]), st)
    return st


def _init_worker(serial_tokenizers: bool) -> None:
    if serial_tokenizers:  # one process per core: no Rayon thread pool inside each
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["RAYON_NUM_THREADS"] = "1"


# ----------------------------------------------------------------------------------------------------------------
# The mix
# ----------------------------------------------------------------------------------------------------------------
def split_shards(src: dict, split: str) -> list[dict]:
    """[{file, tokens, documents}] of a source's split, from its report (else the bare file list)."""
    rep = src.get(split) or {}
    if rep.get("shards"):
        return [dict(s) for s in rep["shards"]]
    files = src.get("shards" if split == "train" else "val_shards") or []
    return [{"file": f} for f in files]


def is_row_source(src: dict) -> bool:
    return isinstance(src.get("seq_len"), int)


def mix_row_lens(mix: dict) -> list[int]:
    lens = set(ROW_LENS) | {int(p["seq_len"]) for p in (mix.get("phases") or {}).values()}
    for s in (mix.get("sources") or {}).values():
        for split in ("train", "val"):
            for rule in ((s.get(split) or {}).get("rows") or {}).values():
                if isinstance(rule, dict):
                    lens |= {int(k) for k in rule}
    return sorted(lens)


def _scale_hist(hist: dict | None, r: float) -> dict | None:
    if not isinstance(hist, dict):
        return hist
    return {k: {"documents": v.get("documents"), "tokens": int(round(v.get("tokens", 0) * r))} for k, v in hist.items()}


def rebuild_source(src: dict, stats: dict[str, dict], tgt_name: str, tgt_eot: int, row_lens: list[int]) -> dict | None:
    """The source's done.json in target tokens, or None when none of its shards was converted."""
    mine = {f: st for f, st in stats.items() if st["source"] == src["name"]}
    if not mine:
        return None
    s_tok = sum(st["source_tokens"] for st in mine.values())
    t_tok = sum(st["target_tokens"] for st in mine.values())
    r = t_tok / s_tok if s_tok else 1.0
    new = json.loads(json.dumps(src))
    all_exact, total = True, 0
    for split in ("train", "val"):
        shards = split_shards(src, split)
        if not shards:
            continue
        rep = dict(src.get(split) or {})
        exact = all(sh["file"] in mine for sh in shards)
        all_exact &= exact
        total += len(shards)
        out_shards = []
        for sh in shards:
            st = mine.get(sh["file"])
            if st is not None:
                out_shards.append({"file": sh["file"], "tokens": st["target_tokens"], "documents": st["documents"]})
            else:
                est = int(round(int(sh.get("tokens") or 0) * r))
                out_shards.append({"file": sh["file"], "tokens": est, "documents": sh.get("documents"),
                                   "estimated": True})
        tokens = sum(int(s["tokens"]) for s in out_shards)
        docs = rep.get("documents")
        if exact:
            docs = sum(mine[s["file"]]["documents"] for s in shards)
            rep["text_bytes"] = sum(mine[s["file"]]["text_bytes"] for s in shards)
            rep["length_hist"] = {str(t): {"documents": sum(mine[s["file"]]["length_hist"][str(t)][0] for s in shards),
                                           "tokens": sum(mine[s["file"]]["length_hist"][str(t)][1] for s in shards)}
                                  for t in HIST}
            doc_rows = {str(S): sum(mine[s["file"]]["doc_rows"][str(S)] for s in shards) for S in row_lens}
        else:
            rep["length_hist"] = _scale_hist(rep.get("length_hist"), r)
            old = ((rep.get("rows") or {}).get("doc") or {})
            doc_rows = {k: int(round(int(v) * r)) for k, v in old.items()}  # rough (no per-shard count)
        rep.update({"tokens": int(tokens), "documents": docs, "shards": out_shards, "estimated": not exact,
                    "rows": {"stream": {str(S): int(sum(int(s["tokens"]) // S for s in out_shards)) for S in row_lens},
                             "doc": doc_rows}})
        if rep.get("text_bytes") and docs is not None and tokens > docs:
            rep["bytes_per_token"] = round(rep["text_bytes"] / (tokens - docs), 4)
        new[split] = rep
    if "train" in new and isinstance(new["train"], dict) and "tokens" in new["train"]:
        new["tokens"] = new["train"]["tokens"]
        new["documents"] = new["train"].get("documents", new.get("documents"))
    if new.get("target_tokens"):
        new["target_tokens"] = int(round(float(new["target_tokens"]) * r))
    if isinstance(new.get("heldout"), dict) and new["heldout"].get("dropped_tokens"):
        new["heldout"]["dropped_tokens"] = int(round(new["heldout"]["dropped_tokens"] * r))
    chk = {k: sum(st["check"][k] for st in mine.values())
           for k in ("documents", "source_round_trip_exact", "target_round_trip_exact", "replacement_char_documents")}
    new["retokenized"] = {
        "from_tokenizer": src.get("tokenizer"), "from_eot": src.get("eot"), "from_tokens": src.get("tokens"),
        "ratio": round(r, 6), "source_tokens_converted": int(s_tok), "target_tokens_converted": int(t_tok),
        "shards_converted": len(mine), "shards_total": total, "exact": bool(all_exact and len(mine) >= total),
        "round_trip": chk, "eot_inside_removed": sum(st["eot_inside_removed"] for st in mine.values()),
        "source_special_tokens": sum(st["source_special_tokens"] for st in mine.values()),
        "row_alignment_lost": is_row_source(src)}
    new["tokenizer"], new["eot"] = tgt_name, int(tgt_eot)
    return new


def read_stats(out: Path) -> dict[str, dict]:
    stats = {}
    for p in sorted((out / STATS_DIR).glob("*.json")):
        st = json.loads(p.read_text())
        if shard_complete(out / st["file"], p):
            stats[st["file"]] = st
    return stats


def assemble(mix: dict, out: Path, tgt: dict, info: dict, mix_dir: Path) -> dict:
    """Every converted source's done.json and OUT/mix.json (build_m21_mix.write_mix over them) + the new keys.
    Complete = every shard of mix.json that is in the input directory was converted (sources listed in mix.json with
    no shard in the input, like m21mix_xl1_natrep's unused hansard, are named in not_converted and in "missing")."""
    stats = read_stats(out)
    listed = [sh["file"] for s in (mix.get("sources") or {}).values() for sp in ("train", "val")
              for sh in split_shards(s, sp)]
    present = [f for f in listed if (mix_dir / f).exists() or f in stats]
    row_lens = mix_row_lens(mix)
    ratios, not_done, srcs = {}, {}, {}
    for name, src in (mix.get("sources") or {}).items():
        src = {**src, "name": src.get("name", name)}
        new = rebuild_source(src, stats, tgt["name"], tgt["eot"], row_lens)
        if new is None:
            files = [sh["file"] for sp in ("train", "val") for sh in split_shards(src, sp)]
            not_done[name] = ("not converted yet" if any(f in present for f in files) else "no shard in the input")
            p = out / f"{name}.done.json"
            if p.exists():
                p.unlink()  # a stale copy would be read by write_mix
            continue
        srcs[name] = new
        ratios[name] = new["retokenized"]["ratio"]
        write_json(out / f"{name}.done.json", new)
    phases = {}
    for pname, ph in (mix.get("phases") or {}).items():
        ph = {k: v for k, v in ph.items() if k not in ("supply", "eval_supply")}
        ws = [(float(e.get("weight", 1.0)), ratios[e["name"]]) for e in ph.get("train", []) if e["name"] in ratios]
        if ws:
            r = sum(w * x for w, x in ws) / sum(w for w, _ in ws)
            ph["tokens_before_retokenize"] = ph["tokens"]
            ph["token_ratio"] = round(r, 6)
            ph["tokens"] = float(round(float(ph["tokens_before_retokenize"]) * r))
        phases[pname] = ph
    recipe = {"name": info["name"], "tokenizer": tgt["name"], "vocab_size": tgt["vocab_size"], "eot": tgt["eot"],
              "sources": [{"name": n, "kind": s.get("kind", "docs")} for n, s in (mix.get("sources") or {}).items()],
              "phases": phases}
    new_mix, _ = write_mix(recipe, out, scale=float(mix.get("scale", 1.0)))
    for k, v in mix.items():  # keys only the input mix had (a description, ...)
        new_mix.setdefault(k, v)
    new_mix["token_dtype"] = tgt["dtype"]
    new_mix["token_ratio"] = ratios
    chk = {k: sum(st["check"][k] for st in stats.values())
           for k in ("documents", "source_round_trip_exact", "target_round_trip_exact", "replacement_char_documents")}
    new_mix["retokenize"] = {
        "from_mix": mix.get("name"), "from_tokenizer": mix.get("tokenizer_source"), "from_vocab_size": mix.get("vocab_size"),
        "from_eot": mix.get("eot"), "target_tokenizer": tgt["name"], "target_revision": tgt.get("revision"),
        "eot_token": tgt.get("eot_token"), "pad_token_id": tgt.get("pad_token_id"),
        "shards_listed": len(listed), "shards_in_input": len(present), "shards_converted": len(stats),
        "complete": all(f in stats for f in present),
        "not_converted": not_done, "round_trip": chk,
        "source_tokens": sum(st["source_tokens"] for st in stats.values()),
        "target_tokens": sum(st["target_tokens"] for st in stats.values()),
        "documents": sum(st["documents"] for st in stats.values()),
        "seconds_cpu": round(sum(st["seconds"] for st in stats.values()), 1), "script": "scripts/retokenize_mix.py",
        "updated_utc": utc()}
    write_json(out / "mix.json", new_mix)
    return new_mix


# ----------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mix", required=True, help="input mix directory (mix.json, shards, tokenizer/)")
    ap.add_argument("--target", required=True, help="target tokenizer: Hub id or local directory")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--source_tokenizer", default=None, help="default: MIX/tokenizer, else mix.json tokenizer_source")
    ap.add_argument("--procs", type=int, default=min(16, os.cpu_count() or 1), help="processes, one shard each")
    ap.add_argument("--shards", default=None, help="only shards whose file name matches (comma-separated globs)")
    ap.add_argument("--max_shards", type=int, default=0, help="at most N shards of those selected (in name order)")
    ap.add_argument("--check_docs", type=int, default=64, help="documents per shard checked both ways")
    ap.add_argument("--batch_tokens", type=int, default=4_000_000, help="source tokens decoded / encoded at once")
    ap.add_argument("--name", default=None, help="the new mix's name (default: the input's + '_retok')")
    ap.add_argument("--allow_row_sources", action="store_true", help="convert whole-row sources anyway (see above)")
    ap.add_argument("--mix_only", action="store_true", help="only rewrite done.json files and mix.json")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    mix_dir, out = Path(a.mix), Path(a.out)
    if mix_dir.resolve() == out.resolve():
        raise SystemExit("--out must differ from --mix")
    mix = json.loads((mix_dir / "mix.json").read_text())
    (out / STATS_DIR).mkdir(parents=True, exist_ok=True)

    # tokenizers: the target saved into OUT/tokenizer (the workers read its tokenizer.json)
    tgt_hf = load_hf_tokenizer(a.target)
    if tgt_hf.eos_token_id is None:
        raise SystemExit(f"{a.target}: the tokenizer has no eos token")
    save_tokenizer(tgt_hf, out / "tokenizer")
    tgt = {"name": a.target, "eot": int(tgt_hf.eos_token_id), "eot_token": tgt_hf.eos_token,
           "vocab_size": len(tgt_hf), "pad_token_id": tgt_hf.pad_token_id, "revision": hub_revision(a.target)}
    tgt["dtype"] = "uint32" if tgt["vocab_size"] > 65536 else "uint16"
    src_name = a.source_tokenizer or (str(mix_dir / "tokenizer") if (mix_dir / "tokenizer" / "tokenizer.json").exists()
                                      else mix.get("tokenizer_source"))
    src_hf = load_hf_tokenizer(src_name)
    src_eot = int(mix.get("eot", src_hf.eos_token_id))
    if src_hf.eos_token_id is not None and int(src_hf.eos_token_id) != src_eot:
        raise SystemExit(f"mix.json eot {src_eot} != the source tokenizer's eos {src_hf.eos_token_id}")
    src_json = mix_dir / "tokenizer" / "tokenizer.json"
    if not (a.source_tokenizer is None and src_json.exists()):
        save_tokenizer(src_hf, out / STATS_DIR / "source_tokenizer")
        src_json = out / STATS_DIR / "source_tokenizer" / "tokenizer.json"
    info = {"name": a.name or f"{mix.get('name', 'mix')}_retok"}
    log(f"source {src_name}: {len(src_hf):,} ids, eot {src_eot} | target {a.target}: {tgt['vocab_size']:,} ids, "
        f"eot {tgt['eot']} ({tgt['eot_token']}), pad {tgt['pad_token_id']}, {tgt['dtype']} shards")

    if not a.mix_only:
        where = {}
        for name, src in (mix.get("sources") or {}).items():
            for split in ("train", "val"):
                for sh in split_shards(src, split):
                    where[sh["file"]] = (src.get("name", name), split, src)
        present = sorted(f for f in where if (mix_dir / f).exists())
        unlisted = sorted(p.name for p in mix_dir.glob("*.bin") if p.name not in where)
        if unlisted:
            log(f"!! {len(unlisted)} shard(s) not in mix.json, left out: {unlisted[:5]}")
        globs = [g.strip() for g in (a.shards or "").split(",") if g.strip()]
        sel = [f for f in present if not globs or any(fnmatch.fnmatch(f, g) for g in globs)]
        if a.max_shards > 0:
            sel = sel[: a.max_shards]
        rows = sorted({where[f][0] for f in sel if is_row_source(where[f][2])})
        if rows and not a.allow_row_sources:
            raise SystemExit(f"whole-row sources {rows}: re-tokenizing breaks their rows (see --allow_row_sources)")
        row_lens = mix_row_lens(mix)
        special = sorted(int(i) for i in getattr(src_hf, "added_tokens_decoder", {}) or {})
        jobs, skipped = [], 0
        for f in sel:
            stats_path = out / STATS_DIR / f"{Path(f).stem}.json"
            if shard_complete(out / f, stats_path, len(shard_tokens(mix_dir / f))):
                skipped += 1
                continue
            name, split, _ = where[f]
            jobs.append({"src": str(mix_dir / f), "out": str(out / f), "stats": str(stats_path), "source": name,
                         "split": split, "src_tokenizer": str(src_json), "tgt_tokenizer": str(out / "tokenizer" /
                                                                                                "tokenizer.json"),
                         "src_eot": src_eot, "tgt_eot": tgt["eot"], "target_dtype": tgt["dtype"],
                         "row_lens": row_lens, "check_docs": a.check_docs, "batch_tokens": a.batch_tokens,
                         "src_special_ids": special})
        jobs.sort(key=lambda j: -os.path.getsize(j["src"]))  # largest first: the pool ends evenly
        total_bytes = sum(os.path.getsize(j["src"]) for j in jobs)
        log(f"{len(present)} shard(s) present, {len(sel)} selected, {skipped} done before, {len(jobs)} to convert "
            f"({total_bytes / 1e9:,.2f} GB of source shards), {min(a.procs, max(1, len(jobs)))} process(es)")
        t0, done_bytes = time.time(), 0

        def report(st: dict) -> None:
            nonlocal done_bytes
            done_bytes += os.path.getsize(mix_dir / st["file"])
            el = time.time() - t0
            eta = el / max(done_bytes, 1) * (total_bytes - done_bytes)
            c = st["check"]
            log(f"{st['file']}: {st['documents']:,} docs, {st['source_tokens']:,} -> {st['target_tokens']:,} tokens "
                f"(x{st['ratio']}), round trip {c['source_round_trip_exact']}/{c['documents']} source, "
                f"{c['target_round_trip_exact']}/{c['documents']} target, {st['seconds']:.0f} s | "
                f"{100 * done_bytes / max(total_bytes, 1):.0f} % of the bytes, ETA {eta / 60:.0f} min")

        procs = max(1, min(a.procs, len(jobs)))
        if procs == 1:
            for j in jobs:
                report(retok_shard(j))
        elif jobs:
            import multiprocessing as mp

            with mp.get_context("spawn").Pool(procs, initializer=_init_worker, initargs=(True,),
                                              maxtasksperchild=4) as pool:
                for st in pool.imap_unordered(retok_shard, jobs):
                    report(st)
    new_mix = assemble(mix, out, tgt, info, mix_dir)
    rt = new_mix["retokenize"]
    log(f"mix.json: {rt['shards_converted']} of the input's {rt['shards_in_input']} shards converted "
        f"({rt['shards_listed']} in mix.json), complete {rt['complete']}; "
        f"ratio per source {new_mix['token_ratio']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
