"""Export a `perceiver_ar` checkpoint as a 🤗 Hub folder that loads with `from_pretrained` (2026-11-18).

Engineering spec: docs/engineering_specs/hub_from_pretrained_loading.md. The folder this writes loads with

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(out_dir)
    model = AutoModelForCausalLM.from_pretrained(out_dir, trust_remote_code=True, dtype=torch.bfloat16)

and scores with `labels=` or samples with 🤗 `generate` over the cached decoder (nn/perceiver_ar_hub.py). It holds:

* `modeling_perceiver_ar.py` — the source modules the checkpoint's config uses, pasted in order into one flat file
  with their `nn.` imports resolved inside it (nn/exact_read.py, nn/latent_memory.py, nn/perceiver_ar_lm.py,
  nn/incremental.py, nn/perceiver_ar_hub.py, plus nn/concept_memory.py for the concept read, nn/concept_tree.py for
  the tree of summaries over it (E41) and nn/lsa_buckets.py for LSA's read). Generated, never edited: the source stays the one place to change. Imports of training-only
  packages (Liger, flash-attn, the repo's data modules) sit inside `try` blocks, so 🤗's remote-code check asks only
  for `torch` and `transformers`.
* `configuration_perceiver_ar.py` — `PerceiverARConfig` and the constants it reads.
* `config.json` — the checkpoint's, with `auto_map` (AutoConfig, AutoModelForCausalLM), `architectures` →
  `PerceiverARForCausalLM`, `use_liger: false`, `tokenizer_name` → the Hub tokenizer id, `attn_backend: sdpa` and
  `attn_pad_multiple: 1` (the eval loader's settings: flex attention compiles one graph per shape, so short scoring
  and sampling loops run on sdpa; pass `attn_backend="flex"` to `from_pretrained` for long inputs on CUDA), and
  `tie_word_embeddings: false` (the factorised head reuses the input table itself; 🤗's tying must stay off), and
  for a tree model `fast_read: true` (since 2026-12-26: the read's Triton kernels on a CUDA card, the torch read
  elsewhere; `--no-fast_read` or `from_pretrained(..., fast_read=False)` for the reference read).
* `generation_config.json` (bos / eos / pad ids), the weights (copied, or hard-linked with --link) and the tokenizer
  files saved with the checkpoint.
* `export_manifest.json` — the source commit, the vendored modules, every config field changed (old → new) and the
  sha256 of each file.

Usage:
    uv run python scripts/export_hub_model.py <checkpoint_dir> <out_dir> [--card README.md] [--check]
    uv run python scripts/export_hub_model.py --refresh_code <downloaded_release> [--check]
    uv run python scripts/export_hub_model.py --refresh_tokenizer <downloaded_release>
    uv run python scripts/export_hub_model.py --set_fast_read <downloaded_release> [--no-fast_read]

`--refresh_code` regenerates the code of a release already on the Hub from the current source (weights, tokenizer,
card and config values kept; config fields the release lacks added; the manifest's earlier source in
`code_history`); upload the changed files after the tests. `--refresh_tokenizer` sets only the tokenizer class an
export writes (`PreTrainedTokenizerFast`, which reads tokenizer.json alike under 🤗 Transformers 4 and 5).
`--set_fast_read` sets only a tree release's default `fast_read` (config.json and the manifest).

`--check` loads the folder with `AutoModelForCausalLM.from_pretrained(..., local_files_only=True)` on the CPU and
runs one forward and a 4-token `generate`. The full equivalence tests are tests/test_hub_export.py.
"""
from __future__ import annotations

import argparse
import ast
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Iterable, Optional

REPO = Path(__file__).resolve().parents[1]
NN_DIR = REPO / "nn"
REPO_URL = "https://github.com/ksopyla/MrCogito"

CONFIG_FILE = "configuration_perceiver_ar.py"
MODELING_FILE = "modeling_perceiver_ar.py"
CONFIG_CLASS = "PerceiverARConfig"
MODEL_CLASS = "PerceiverARForCausalLM"
AUTO_MAP = {
    "AutoConfig": f"{CONFIG_FILE[:-3]}.{CONFIG_CLASS}",
    "AutoModelForCausalLM": f"{MODELING_FILE[:-3]}.{MODEL_CLASS}",
}
HUB_TOKENIZER = "HuggingFaceTB/SmolLM2-135M"

# Order matters: a module comes after every module whose names it uses at import time.
SOURCE_ORDER = ("exact_read", "lsa_buckets", "latent_memory", "concept_memory", "scan_triton", "concept_tree",
                "perceiver_ar_lm", "incremental", "perceiver_ar_hub")
ALLOWED_PACKAGES = set(sys.stdlib_module_names) | {"torch", "transformers"}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt",
                   "added_tokens.json", "chat_template.jinja", "tokenizer.model")
WEIGHT_PATTERNS = ("model.safetensors", "model-*.safetensors", "model.safetensors.index.json", "pytorch_model.bin")
# The tokenizer class the export writes into tokenizer_config.json when the folder has a tokenizer.json. Under 🤗
# Transformers 5, `AutoTokenizer` builds a `GPT2Tokenizer` (the class SmolLM2's tokenizer is saved with) with
# GPT-2's own pre-tokenizer in place of the one in tokenizer.json, the tokenizer training used; it splits some
# whitespace (blank lines) differently: 6,650 of the first 8,192 tokens of a markdown text moved. 4.x reads
# tokenizer.json as it is. `PreTrainedTokenizerFast` reads tokenizer.json as it is under both (the same 163,113 tokens under
# 4.57.6 and 5.27.1, 2026-12-25).
FAST_TOKENIZER_CLASS = "PreTrainedTokenizerFast"
# Internal machine names stay out of public files (model-release rule 11): the source comments that cite a run's
# server say "our GPU server" in the export; local paths in the manifest become "<local path>".
PUBLIC_NAMES = {"Odra": "our GPU server", "Polonez": "our GPU server"}


# ---------------------------------------------------------------------------------------------- which modules
def vendored_modules(cfg: dict) -> list[str]:
    """The source modules a checkpoint's config needs, in import order. The reading layer picks the optional ones:
    nn/concept_memory.py for the concept read (E37/E38), with nn/concept_tree.py when the concept read carries the
    tree of summaries (concept_tree, E41), nn/lsa_buckets.py for LSA's read (E33p)."""
    family = cfg.get("checkpoint_family") or cfg.get("model_type")
    if family != "perceiver_ar" or cfg.get("model_type") != "perceiver_ar":
        raise SystemExit(f"only perceiver_ar checkpoints export (checkpoint_family {family!r}, "
                         f"model_type {cfg.get('model_type')!r})")
    read = str(cfg.get("par_global_read") or "dense")
    want = {"exact_read", "latent_memory", "perceiver_ar_lm", "incremental", "perceiver_ar_hub"}
    if read == "concept":
        want.add("concept_memory")
        if cfg.get("concept_tree"):
            want.update(("concept_tree", "scan_triton"))  # the tree read's Triton kernels (`fast_read`)
    elif read == "lsa":
        want.add("lsa_buckets")
    return [m for m in SOURCE_ORDER if m in want]


# ---------------------------------------------------------------------------------------------- source handling
class _Source:
    def __init__(self, name: str):
        self.name = name
        self.path = NN_DIR / f"{name}.py"
        self.text = self.path.read_text(encoding="utf-8")
        self.lines = self.text.splitlines(keepends=True)
        self.tree = ast.parse(self.text, filename=str(self.path))
        self.parents: dict = {}
        for node in ast.walk(self.tree):
            for child in ast.iter_child_nodes(node):
                self.parents[child] = node

    def segment(self, node: ast.AST, with_comments: bool = True) -> str:
        """The node's source lines (decorators included), with the comment lines right above it."""
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        if with_comments:
            while start > 1 and self.lines[start - 2].lstrip().startswith("#"):
                start -= 1
        return "".join(self.lines[start - 1:node.end_lineno])

    def in_try(self, node: ast.AST) -> bool:
        child, parent = node, self.parents.get(node)
        while parent is not None:
            if isinstance(parent, ast.Try) and child in parent.body:
                return True
            child, parent = parent, self.parents.get(parent)
        return False


def _bound_names(node: ast.AST) -> list[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]
    if isinstance(node, ast.Import):
        return [a.asname or a.name.split(".")[0] for a in node.names]
    if isinstance(node, ast.ImportFrom):
        return [a.asname or a.name for a in node.names]
    return []


def _used_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _root(module: Optional[str]) -> str:
    return (module or "").split(".")[0]


def _is_docstring(node: ast.AST) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def _is_main_guard(node: ast.AST) -> bool:
    return (isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__")


def _comment_block(text: str) -> str:
    return "".join(f"# {ln}".rstrip() + "\n" for ln in text.strip("\n").splitlines())


def _dropped_stub(name: str, module: str, src: "_Source") -> str:
    node = next((n for n in src.tree.body if name in _bound_names(n)), None)
    if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        raise SystemExit(f"nn/{src.name}.py imports {name!r} from nn/{module}.py at import time, and it is not a "
                         f"function or class: vendor nn/{module}.py")
    return (f"def {name}(*args, **kwargs):  # nn/{module}.py is not part of this export\n"
            f"    raise NotImplementedError(\"{name}: this checkpoint's config does not use nn/{module}.py\")\n")


def _module_alias(al: ast.alias, vendored: set[str], ind: str) -> str:
    """`from nn import X [as Y]` in the flat file: X's names live in this module, so the name is bound to this module
    itself; a module left out of the export raises where it is imported."""
    if al.name in vendored:
        return f"{ind}{al.asname or al.name} = sys.modules[__name__]  # nn/{al.name}.py: in this file\n"
    return (f"{ind}raise NotImplementedError(\"this checkpoint's config does not use nn/{al.name}.py (left out of "
            f"the export)\")\n")


def _flatten(src: _Source, vendored: set[str], skip_classes: Iterable[str] = ()) -> tuple[str, list[str]]:
    """One module's text for the flat file, and the top-level import statements it needs (stdlib / torch /
    transformers, for the shared header). Top-level `nn.` imports are dropped (the names live in the flat file), the
    nested ones become `pass` (or a NotImplementedError for a module left out), other packages' nested imports are
    wrapped in `try` (🤗's remote-code check skips `try` blocks), `__all__` and `__main__` blocks go."""
    skip_classes = set(skip_classes)
    edits: dict[int, tuple[int, str]] = {}  # first line → (last line, replacement)
    header: list[str] = []
    for i, node in enumerate(src.tree.body):
        a, b = node.lineno, node.end_lineno
        if i == 0 and _is_docstring(node):
            edits[a] = (b, _comment_block(node.value.value))
        elif isinstance(node, ast.ImportFrom) and node.module == "__future__":
            edits[a] = (b, "")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
            if getattr(node, "level", 0):
                raise SystemExit(f"nn/{src.name}.py:{a}: relative import")
            if mod == "nn":  # `from nn import module`: the module is this file (or left out)
                header.append("import sys")
                edits[a] = (b, "".join(_module_alias(al, vendored, "") for al in node.names))
            elif _root(mod) == "nn":
                dep = mod.split(".", 1)[1]
                stubs = "" if dep in vendored else "".join(_dropped_stub(al.name, dep, _Source(dep))
                                                           for al in node.names)
                edits[a] = (b, stubs)
            elif _root(mod) in ALLOWED_PACKAGES:
                header.append(ast.unparse(node))
                edits[a] = (b, "")
            else:
                raise SystemExit(f"nn/{src.name}.py:{a}: top-level import of {mod!r} (only stdlib, torch, "
                                 f"transformers may be imported at import time in a Hub export)")
        elif isinstance(node, ast.Assign) and _bound_names(node) == ["__all__"]:
            edits[a] = (b, "")
        elif _is_main_guard(node):
            edits[a] = (b, "")
        elif isinstance(node, ast.ClassDef) and node.name in skip_classes:
            start = min([a] + [d.lineno for d in node.decorator_list])
            edits[start] = (b, f"# {node.name}: see {CONFIG_FILE} (imported at the top of this file)\n")
    top = set(src.tree.body)
    for node in ast.walk(src.tree):
        if node in top or not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        a, b = node.lineno, node.end_lineno
        ind = " " * node.col_offset
        if not src.lines[a - 1][:node.col_offset].isspace() and node.col_offset:
            raise SystemExit(f"nn/{src.name}.py:{a}: an import that shares its line with other code")
        mod = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
        if getattr(node, "level", 0):
            raise SystemExit(f"nn/{src.name}.py:{a}: relative import")
        if mod == "nn":  # `from nn import module` inside a function: the module is this file (or left out)
            header.append("import sys")
            edits[a] = (b, "".join(_module_alias(al, vendored, ind) for al in node.names))
        elif _root(mod) == "nn":
            dep = mod.split(".", 1)[1]
            if dep in vendored:
                if isinstance(node, ast.Import):  # `import nn.X as Y`: Y is this file's module
                    header.append("import sys")
                    alias = "".join(f"{ind}{al.asname} = sys.modules[__name__]  # {al.name}: in this file\n"
                                    for al in node.names if al.asname)
                else:                             # `from nn.X import a as b`: a is a name of this file
                    alias = "".join(f"{ind}{al.asname} = {al.name}\n" for al in node.names if al.asname)
                edits[a] = (b, alias or f"{ind}pass  # {mod}: in this file\n")
            else:
                edits[a] = (b, f"{ind}raise NotImplementedError(\"this checkpoint's config does not use "
                               f"nn/{dep}.py (left out of the export)\")\n")
        elif _root(mod) not in ALLOWED_PACKAGES and not src.in_try(node):
            stmt = "".join(src.lines[a - 1:b]).strip()
            edits[a] = (b, f"{ind}try:\n{ind}    {stmt}\n{ind}except ImportError as e:  # not part of the Hub export\n"
                           f"{ind}    raise ImportError(\"{mod} belongs to the MrCogito training code ({REPO_URL})\""
                           f") from e\n")
    out, ln = [], 1
    for a in sorted(edits):
        if a < ln:
            raise SystemExit(f"nn/{src.name}.py:{a}: overlapping export edits")
        b, rep = edits[a]
        out.extend(src.lines[ln - 1:a - 1])
        out.append(rep)
        ln = b + 1
    out.extend(src.lines[ln - 1:])
    return "".join(out), header


def _merge_imports(stmts: Iterable[str]) -> str:
    """Top-level import statements → one block: `import x` lines, then one `from m import a, b` line per module."""
    plain, names = set(), {}
    for stmt in stmts:
        node = ast.parse(stmt).body[0]
        if isinstance(node, ast.Import):
            plain.add(stmt)
        else:
            names.setdefault(node.module, set()).update(
                al.name if not al.asname else f"{al.name} as {al.asname}" for al in node.names)
    froms = [f"from {m} import {', '.join(sorted(n))}" for m, n in sorted(names.items())]
    return "\n".join(sorted(plain) + froms)


# ---------------------------------------------------------------------------------------------- the two files
def _provenance() -> dict:
    def git(*a: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return ""

    sha = git("rev-parse", "HEAD").strip() or "unknown"
    dirty = bool(git("status", "--porcelain", "--", "nn", "scripts/export_hub_model.py").strip())
    return {"repo": REPO_URL, "commit": sha, "dirty": dirty}


def _banner(title: str, prov: dict, modules: list[str]) -> str:
    commit = prov["commit"][:12] + (" + uncommitted changes" if prov["dirty"] else "")
    files = ", ".join(f"nn/{m}.py" for m in modules)
    text = (f"Generated by scripts/export_hub_model.py from {prov['repo']} at commit {commit}, from {files}. Do not "
            f"edit: change the source and export again. Engineering spec: "
            f"docs/engineering_specs/hub_from_pretrained_loading.md.")
    paras = [textwrap.fill(p, 116) for p in title.split("\n\n")] + [textwrap.fill(text, 116)]
    return '"""' + "\n\n".join(paras) + '\n"""\n'


def build_configuration(prov: dict) -> str:
    """configuration_perceiver_ar.py: `PerceiverARConfig` and every top-level name it reads (the closure over the
    source modules), with the imports those use."""
    srcs = {m: _Source(m) for m in SOURCE_ORDER}
    defs: dict[str, tuple[str, ast.AST]] = {}
    imports: dict[str, str] = {}
    for m, s in srcs.items():
        for node in s.tree.body:
            names = _bound_names(node)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
                if _root(mod) in ALLOWED_PACKAGES and mod != "__future__":
                    for al in node.names:
                        imports.setdefault(al.asname or (al.name if isinstance(node, ast.ImportFrom)
                                                         else al.name.split(".")[0]),
                                           ast.unparse(ast.ImportFrom(module=mod, names=[al], level=0))
                                           if isinstance(node, ast.ImportFrom) else ast.unparse(
                                               ast.Import(names=[al])))
                continue
            for n in names:
                defs.setdefault(n, (m, node))
    need: dict[int, tuple[str, ast.AST]] = {}
    todo, seen = [CONFIG_CLASS], set()
    used_imports: list[str] = []
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in defs:
            m, node = defs[name]
            need[id(node)] = (m, node)
            todo.extend(_used_names(node) - seen)
        elif name in imports:
            used_imports.append(imports[name])
    parts = sorted(need.values(), key=lambda mn: (SOURCE_ORDER.index(mn[0]), mn[1].lineno))
    body = ""
    for m, node in parts:
        gap = "\n\n\n" if isinstance(node, (ast.ClassDef, ast.FunctionDef)) else "\n\n"
        body += (gap if body else "") + srcs[m].segment(node).rstrip("\n")
    head = _banner("Perceiver AR (MrCogito) configuration for 🤗 Transformers: the configuration of a Hub release.",
                   prov, sorted({m for m, _ in parts}, key=SOURCE_ORDER.index))
    imps = _merge_imports(used_imports)
    return f"{head}from __future__ import annotations\n\n{imps}\n\n\n{body}\n\n\n__all__ = [\"{CONFIG_CLASS}\"]\n"


def build_modeling(modules: list[str], prov: dict) -> str:
    vendored = set(modules)
    header: list[str] = []
    bodies: list[str] = []
    for m in modules:
        text, imps = _flatten(_Source(m), vendored, skip_classes=(CONFIG_CLASS,) if m == "perceiver_ar_lm" else ())
        header.extend(imps)
        rule = "# " + "=" * 110
        bodies.append(f"{rule}\n# nn/{m}.py\n{rule}\n{text.strip(chr(10))}\n")
    head = _banner("Perceiver AR (MrCogito) for 🤗 Transformers: the modeling code of a Hub release.\n\nEntry point: "
                   f"`{MODEL_CLASS}` (AutoModelForCausalLM; nn/perceiver_ar_hub.py at the end of this file). The "
                   "source modules follow in import order, with their `nn.` imports resolved inside this file.",
                   prov, modules)
    imps = _merge_imports(header)
    return (f"{head}from __future__ import annotations\n\n{imps}\n\nfrom .{CONFIG_FILE[:-3]} import {CONFIG_CLASS}\n\n\n"
            + "\n\n".join(bodies) + f"\n\n__all__ = [\"{CONFIG_CLASS}\", \"{MODEL_CLASS}\", \"PerceiverARCache\"]\n")


def check_code(path: Path) -> list[str]:
    """Compiles, has no `nn.` import left, and asks 🤗's remote-code check only for allowed packages. Returns the
    packages 🤗 will require."""
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    compile(tree, str(path), "exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and _root(node.module) == "nn":
            raise SystemExit(f"{path.name}:{node.lineno}: an nn. import survived the export")
    from transformers.dynamic_module_utils import get_imports

    req = get_imports(str(path))
    bad = sorted(set(req) - ALLOWED_PACKAGES)
    if bad:
        raise SystemExit(f"{path.name}: 🤗 trust_remote_code would require {bad}")
    return req


def _public(text: str) -> str:
    for name, generic in PUBLIC_NAMES.items():
        text = re.sub(rf"\b{name}\b", generic, text)
    return text


def _public_value(v):
    return "<local path>" if isinstance(v, str) and v.startswith(("/", "~")) else v


# ---------------------------------------------------------------------------------------------- config + files
def export_config(cfg: dict, tokenizer_name: str, attn_backend: str, fast_read: bool = True) -> tuple[dict, dict]:
    cfg = dict(cfg)
    changes: dict = {}

    def put(key, value):
        if cfg.get(key, "<missing>") != value:
            changes[key] = [cfg.get(key, None), value]
        cfg[key] = value

    put("architectures", [MODEL_CLASS])
    put("auto_map", dict(AUTO_MAP))
    put("use_liger", False)            # Liger's fused loss is a training kernel (Linux / CUDA only)
    put("tokenizer_name", tokenizer_name)
    put("attn_backend", attn_backend)
    put("attn_pad_multiple", 1)
    put("tie_word_embeddings", False)  # TiedFactorizedHead reuses embed.tok itself; 🤗's tying would break it
    if cfg.get("concept_tree"):        # the tree read's Triton kernels; from_pretrained(..., fast_read=False): off
        put("fast_read", bool(fast_read))
    return cfg, changes


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _model_input_names(cls_name: Optional[str]) -> list:
    """The inputs the tokenizer class `cls_name` returns (`GPT2Tokenizer`: input ids and the attention mask)."""
    import transformers

    for name in (f"{cls_name}Fast", cls_name) if cls_name else ():
        cls = getattr(transformers, name, None)
        if cls is not None and getattr(cls, "model_input_names", None):
            return list(cls.model_input_names)
    return ["input_ids", "attention_mask"]


def fast_tokenizer_class(folder: str | Path) -> dict:
    """Set `tokenizer_class` in the folder's tokenizer_config.json to `PreTrainedTokenizerFast` when the folder has
    a tokenizer.json (FAST_TOKENIZER_CLASS says why), and `model_input_names` to the inputs the earlier class
    returned when the file names none (`PreTrainedTokenizerFast` returns `token_type_ids` too under 🤗 Transformers
    4, which the model's forward does not take); the rest of the file is written back as it was. Returns
    {field: [old, new]} for each field changed, or {} when nothing changed."""
    folder = Path(folder)
    tj, tc = folder / "tokenizer.json", folder / "tokenizer_config.json"
    if not (tj.is_file() and tc.is_file()):
        return {}
    d = json.loads(tc.read_text(encoding="utf-8"))
    old = d.get("tokenizer_class")
    if old == FAST_TOKENIZER_CLASS:
        return {}
    was_sorted = list(d) == sorted(d)
    changes = {"tokenizer_class": [old, FAST_TOKENIZER_CLASS]}
    d["tokenizer_class"] = FAST_TOKENIZER_CLASS
    if "model_input_names" not in d:
        d["model_input_names"] = _model_input_names(old)
        changes["model_input_names"] = [None, d["model_input_names"]]
    if was_sorted:  # new keys go where 🤗's save would put them; nested orders (the added tokens by id) stay
        d = dict(sorted(d.items()))
    tc.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return changes


def _check_listed(out: Path, man: dict, written: set) -> None:
    """Refuse a folder whose listed files, other than those about to be written and the card (which may change
    after a release), are not the ones the manifest recorded."""
    bad = [name for name, f in man.get("files", {}).items()
           if name not in written | {"README.md"} and (out / name).is_file()
           and ((out / name).stat().st_size != f["bytes"] or _sha256(out / name) != f["sha256"])]
    if bad:
        raise SystemExit(f"{out}: {bad} differ from the manifest's sha256; not refreshing")


def _rehash(out: Path, man: dict, names: set) -> None:
    files = dict(man.get("files", {}))
    for name in names | ({"README.md"} & set(files)):
        if (out / name).is_file():
            files[name] = {"bytes": (out / name).stat().st_size, "sha256": _sha256(out / name)}
    man["files"] = dict(sorted(files.items()))


def _copy(src: Path, dst: Path, link: bool) -> None:
    if dst.exists():
        dst.unlink()
    if link:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def export(checkpoint: str | Path, out_dir: str | Path, *, tokenizer_name: str = HUB_TOKENIZER,
           attn_backend: str = "sdpa", link: bool = False, card: Optional[str | Path] = None,
           overwrite: bool = False, fast_read: bool = True) -> dict:
    """Write the Hub folder; returns the manifest."""
    ckpt, out = Path(checkpoint), Path(out_dir)
    cfg = json.loads((ckpt / "config.json").read_text())
    modules = vendored_modules(cfg)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise SystemExit(f"{out} is not empty (pass --overwrite)")
    out.mkdir(parents=True, exist_ok=True)
    prov = _provenance()

    (out / CONFIG_FILE).write_text(_public(build_configuration(prov)), encoding="utf-8")
    (out / MODELING_FILE).write_text(_public(build_modeling(modules, prov)), encoding="utf-8")
    requires = sorted(set(check_code(out / CONFIG_FILE)) | set(check_code(out / MODELING_FILE)))

    new_cfg, changes = export_config(cfg, tokenizer_name, attn_backend, fast_read)
    (out / "config.json").write_text(json.dumps(new_cfg, indent=2, sort_keys=True) + "\n")
    import transformers

    gen = {"_from_model_config": False, "bos_token_id": cfg.get("bos_token_id"),
           "eos_token_id": cfg.get("eos_token_id"), "pad_token_id": cfg.get("pad_token_id"),
           "transformers_version": transformers.__version__}
    (out / "generation_config.json").write_text(json.dumps(gen, indent=2) + "\n")

    weights = sorted({p for pat in WEIGHT_PATTERNS for p in ckpt.glob(pat)})
    if not any(p.suffix == ".safetensors" or p.name == "pytorch_model.bin" for p in weights):
        raise SystemExit(f"{ckpt}: no weights (model.safetensors / pytorch_model.bin)")
    for p in weights:
        _copy(p, out / p.name, link)
    tok_files = [ckpt / f for f in TOKENIZER_FILES if (ckpt / f).exists()]
    for p in tok_files:
        shutil.copy2(p, out / p.name)
    tok_changes = fast_tokenizer_class(out)
    warnings = []
    if not tok_files:
        warnings.append(f"no tokenizer files in the checkpoint: save {tokenizer_name}'s tokenizer into the folder")
    for p in tok_files:
        if p.suffix == ".json" and ("/opt/" in p.read_text() or "/home/" in p.read_text()):
            warnings.append(f"{p.name} holds a local path")
    if card is not None:
        shutil.copy2(card, out / "README.md")

    files = {}
    for p in sorted(out.iterdir()):
        if p.is_file() and p.name != "export_manifest.json":
            files[p.name] = {"bytes": p.stat().st_size, "sha256": _sha256(p)}
    import torch

    manifest = {
        "exported_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "source": prov,
        "checkpoint": ckpt.resolve().name,  # the folder name only: no local paths in public files
        "vendored_modules": [f"nn/{m}.py" for m in modules],
        "left_out": [f"nn/{m}.py" for m in SOURCE_ORDER if m not in modules],
        "remote_code_requires": requires,
        "config_changes": {k: [_public_value(a), b] for k, (a, b) in changes.items()},
        "tokenizer_changes": tok_changes,
        "auto_map": AUTO_MAP,
        "exported_with": {"transformers": transformers.__version__, "torch": torch.__version__},
        "warnings": warnings,
        "files": files,
    }
    (out / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def refresh_code(folder: str | Path) -> dict:
    """Regenerate a published export's code from the current source, keeping its weights, tokenizer and card.

    Writes the two code files again, adds to `config.json` only the fields this export sets that the folder lacks
    (an older export has no `fast_read`; its existing values stay as they are), sets the tokenizer class an export
    writes (`fast_tokenizer_class`), and updates the manifest: the new source commit, the earlier one under
    `code_history`, the config fields added, the tokenizer change, and the sha256 of the files it wrote (and of the
    card, which may change after a release). Refuses a folder whose `auto_map` / `architectures` are not the
    exporter's, or whose other listed files (weights, tokenizer) differ from the manifest's sha256. Returns the
    manifest."""
    out = Path(folder)
    man = json.loads((out / "export_manifest.json").read_text())
    cfg = json.loads((out / "config.json").read_text())
    # the code this folder loads is the exporter's: a release whose config points elsewhere is not ours to refresh
    if cfg.get("auto_map") != AUTO_MAP or cfg.get("architectures") != [MODEL_CLASS]:
        raise SystemExit(f"{out}/config.json: auto_map / architectures are not the exporter's; not refreshing")
    # every listed file this does not write must be the one the manifest recorded
    regenerated = {CONFIG_FILE, MODELING_FILE, "config.json"}
    _check_listed(out, man, regenerated)
    modules = vendored_modules(cfg)
    prov = _provenance()

    (out / CONFIG_FILE).write_text(_public(build_configuration(prov)), encoding="utf-8")
    (out / MODELING_FILE).write_text(_public(build_modeling(modules, prov)), encoding="utf-8")
    requires = sorted(set(check_code(out / CONFIG_FILE)) | set(check_code(out / MODELING_FILE)))

    full, _ = export_config(cfg, cfg.get("tokenizer_name", HUB_TOKENIZER), cfg.get("attn_backend", "sdpa"))
    added = {k: v for k, v in full.items() if k not in cfg}
    if added:
        (out / "config.json").write_text(json.dumps(dict(cfg, **added), indent=2, sort_keys=True) + "\n")
    tok_change = fast_tokenizer_class(out)
    _tokenizer_into_manifest(man, tok_change)
    import torch
    import transformers

    man["code_history"] = man.get("code_history", []) + [
        {k: man.get(k) for k in ("exported_at", "source", "vendored_modules", "exported_with")}]
    man["exported_at"] = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    man["source"] = prov
    man["vendored_modules"] = [f"nn/{m}.py" for m in modules]
    man["left_out"] = [f"nn/{m}.py" for m in SOURCE_ORDER if m not in modules]
    man["remote_code_requires"] = requires
    man["config_changes"] = dict(man.get("config_changes", {}), **{k: [None, v] for k, v in added.items()})
    man["exported_with"] = {"transformers": transformers.__version__, "torch": torch.__version__}
    _rehash(out, man, regenerated | ({"tokenizer_config.json"} if tok_change else set()))
    (out / "export_manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    return man


def _tokenizer_into_manifest(man: dict, change: dict) -> None:
    if change:
        man["tokenizer_changes"] = dict(man.get("tokenizer_changes", {}), **change)
        man["tokenizer_changed_at"] = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def refresh_tokenizer(folder: str | Path) -> dict:
    """Set the tokenizer class an export writes (`fast_tokenizer_class`) in a published export, changing nothing
    else: tokenizer_config.json and the manifest (the change, when it was made, the file's new sha256). Refuses a
    folder whose listed files differ from the manifest's sha256 (the card excepted). Returns the manifest."""
    out = Path(folder)
    man = json.loads((out / "export_manifest.json").read_text())
    _check_listed(out, man, set())
    change = fast_tokenizer_class(out)
    if change:
        _tokenizer_into_manifest(man, change)
        _rehash(out, man, {"tokenizer_config.json"})
        (out / "export_manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    return man


def set_fast_read(folder: str | Path, on: bool = True) -> dict:
    """Set a published tree export's default `fast_read` (config.json), changing nothing else: the manifest records
    the change (old -> new in `config_changes`, when, the file's new sha256). Refuses a folder that is not a tree
    model of the exporter's, or whose listed files differ from the manifest's sha256 (the card excepted). Returns
    the manifest."""
    out = Path(folder)
    man = json.loads((out / "export_manifest.json").read_text())
    cfg = json.loads((out / "config.json").read_text())
    if cfg.get("auto_map") != AUTO_MAP or not cfg.get("concept_tree"):
        raise SystemExit(f"{out}/config.json: not a tree model of the exporter's; `fast_read` not set")
    _check_listed(out, man, set())
    if cfg.get("fast_read") is not bool(on):
        old = man.get("config_changes", {}).get("fast_read", [None, None])[0]
        man["config_changes"] = dict(man.get("config_changes", {}), fast_read=[old, bool(on)])
        man["fast_read_changed_at"] = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        (out / "config.json").write_text(json.dumps(dict(cfg, fast_read=bool(on)), indent=2, sort_keys=True) + "\n")
        _rehash(out, man, {"config.json"})
        (out / "export_manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    return man


def quick_check(out_dir: str | Path) -> dict:
    """Load the folder as a reader would (local files only, CPU, fp32): one forward with labels, 4 greedy tokens."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(str(out_dir), trust_remote_code=True, local_files_only=True,
                                                 dtype=torch.float32).eval()
    ids = torch.randint(5, int(model.config.vocab_size), (1, 48), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        loss = float(model(input_ids=ids, labels=ids).loss)
    gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=4, do_sample=False)
    return {"class": type(model).__name__, "module": type(model).__module__, "loss_random_ids": round(loss, 4),
            "generated": gen[0, ids.shape[1]:].tolist()}


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint", nargs="?", help="perceiver_ar checkpoint directory (config.json + weights)")
    ap.add_argument("out_dir", nargs="?", help="the Hub folder to write")
    ap.add_argument("--refresh_code", default=None, metavar="FOLDER",
                    help="regenerate the code of an existing export (a downloaded Hub release) from the current "
                         "source, keeping its weights, tokenizer and card; no checkpoint needed")
    ap.add_argument("--refresh_tokenizer", default=None, metavar="FOLDER",
                    help="set the tokenizer class an export writes (PreTrainedTokenizerFast) in an existing export, "
                         "changing nothing else")
    ap.add_argument("--tokenizer_name", default=HUB_TOKENIZER, help="config.tokenizer_name in the export")
    ap.add_argument("--attn_backend", default="sdpa", choices=("sdpa", "flex"),
                    help="default attention backend of the export (from_pretrained(attn_backend=...) overrides)")
    ap.add_argument("--set_fast_read", default=None, metavar="FOLDER",
                    help="set only a published tree export's default `fast_read` (from --fast_read / --no-fast_read)")
    ap.add_argument("--fast_read", action=argparse.BooleanOptionalAction, default=True,
                    help="a tree model's default `fast_read`: the read's Triton kernels on a CUDA card, the torch "
                         "read elsewhere (default on; from_pretrained(fast_read=...) overrides)")
    ap.add_argument("--card", default=None, help="model card to copy as README.md")
    ap.add_argument("--link", action="store_true", help="hard-link the weights instead of copying them")
    ap.add_argument("--overwrite", action="store_true", help="write into a non-empty out_dir")
    ap.add_argument("--check", action="store_true", help="load the export on the CPU and generate 4 tokens")
    a = ap.parse_args(argv)
    if a.set_fast_read:
        man = set_fast_read(a.set_fast_read, a.fast_read)
        print(json.dumps({k: man.get(k) for k in ("config_changes", "fast_read_changed_at")}, indent=2))
        return
    if a.refresh_tokenizer:
        man = refresh_tokenizer(a.refresh_tokenizer)
        print(json.dumps({k: man.get(k) for k in ("tokenizer_changes", "tokenizer_changed_at")}, indent=2))
        return
    if a.refresh_code:
        man = refresh_code(a.refresh_code)
        print(json.dumps({k: man[k] for k in ("source", "config_changes", "code_history")}, indent=2))
        if a.check:
            print(json.dumps(quick_check(a.refresh_code), indent=2))
        return
    if not (a.checkpoint and a.out_dir):
        ap.error("checkpoint and out_dir are required (or pass --refresh_code FOLDER)")
    man = export(a.checkpoint, a.out_dir, tokenizer_name=a.tokenizer_name, attn_backend=a.attn_backend,
                 link=a.link, card=a.card, overwrite=a.overwrite, fast_read=a.fast_read)
    print(json.dumps({k: man[k] for k in ("vendored_modules", "left_out", "remote_code_requires", "config_changes",
                                          "warnings")}, indent=2))
    for name, f in man["files"].items():
        print(f"  {name:32s} {f['bytes']:>12,d} B  {f['sha256'][:12]}")
    if a.check:
        print(json.dumps(quick_check(a.out_dir), indent=2))


if __name__ == "__main__":
    main()
