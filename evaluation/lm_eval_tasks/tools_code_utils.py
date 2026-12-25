"""Loaders, prompt builders and scorers for the tool-calling and code tasks of `evaluation/run_lm_eval_suite.py`.

Tasks (yamls next to this file, picked up through `TaskManager(include_path=evaluation/lm_eval_tasks)`):

    bfcl_simple_ast    Berkeley Function-Calling Leaderboard v3 "simple" (400): one call, BFCL's AST checker rules
    bfcl_irrelevance   BFCL v3 "irrelevance" (240): no tool fits, right when the reply holds no tool call
    when2call_mcq      NVIDIA When2Call test MCQ (3,652): direct / tool call / ask for info / cannot answer, by
                       log-likelihood
    cruxeval_o/_i      CRUXEval output / input prediction (800 each): official direct 2-shot prompts, executed
    humaneval_nl       lm-eval's `humaneval` with the prompt's trailing newline removed (164)

Every model sees tools in the plain-text layout our mid-training mix uses (scripts/build_m21_mix.py, ToolsRenderer),
with no chat tokens, so a base model, an instruct model and our checkpoints are scored the same way:

    Tools:
    <tools>
    [{"name": ..., "description": ..., "parameters": {...}}, ...]
    </tools>

    User:
    <question>

    Assistant:
    <tool_call>
    {"name": "fn", "arguments": {"a": 1}}
    </tool_call>

Code tasks run model-written programs. They need HF_ALLOW_CODE_EVAL=1 (the switch lm-eval's own code tasks use) and
`confirm_run_unsafe_code` in the harness (the suite runner turns it on when the variable is set). Each program runs
in its own Python subprocess in a temporary directory, with a wall-clock timeout, a fresh environment, network and
destructive os/shutil/subprocess calls disabled. That is a guard against accidents, not a security sandbox.

The module is imported by file path once per `!function` reference (lm-eval's yaml loader), so it keeps heavy
imports (datasets, huggingface_hub) inside the functions that need them.
"""
from __future__ import annotations

import ast
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile

# Hub snapshots read by the custom loaders (the revisions current on 2026-12-25).
BFCL_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_REVISION = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
WHEN2CALL_REPO = "nvidia/When2Call"
WHEN2CALL_REVISION = "0582f7749df63a96fdc3070932e83e72396ace53"


# --------------------------------------------------------------------------------------------------------------------
# The plain-text tool layout
# --------------------------------------------------------------------------------------------------------------------
def dumps(v) -> str:
    return json.dumps(v, ensure_ascii=False, default=str)


def _drop_none(v):
    if isinstance(v, dict):
        return {k: _drop_none(x) for k, x in v.items() if x is not None}
    if isinstance(v, list):
        return [_drop_none(x) for x in v]
    return v


def _parse_json(v):
    """A JSON string as its value, anything else unchanged."""
    if isinstance(v, str) and v.strip()[:1] in ("{", "["):
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def normalize_tool(t) -> dict | None:
    """One tool as the training mix shows it: name, description, parameters (a JSON string is parsed, an OpenAI-style
    {"type": "function", "function": {...}} is unwrapped, None fields are dropped)."""
    t = _drop_none(_parse_json(t))
    if not isinstance(t, dict):
        return None
    if isinstance(t.get("function"), dict):
        t = t["function"]
    out = {k: t[k] for k in ("name", "description", "parameters") if k in t}
    return out if out.get("name") else None


def render_tools(tools: list[dict]) -> str:
    return "Tools:\n<tools>\n" + dumps(tools) + "\n</tools>"


def render_call(name: str, arguments) -> str:
    return "<tool_call>\n" + dumps({"name": name, "arguments": _parse_json(arguments)}) + "\n</tool_call>"


def render_context(tools: list[dict], user_turns: list[tuple[str, str]]) -> str:
    """Tools block (left out when there are no tools, as in training), then the turns, then the open assistant
    turn. `user_turns` holds (role, text) pairs; role "system" renders as "System:", any other as "User:"."""
    blocks = [render_tools(tools)] if tools else []
    for role, text in user_turns:
        blocks.append(("System:\n" if role == "system" else "User:\n") + text.strip())
    return "\n\n".join(blocks) + "\n\nAssistant:\n"


# --------------------------------------------------------------------------------------------------------------------
# BFCL: data, prompt, parser, AST checker
# --------------------------------------------------------------------------------------------------------------------
def _dict_type(props: dict, required: list[str]) -> dict:
    return {"type": "dict", "properties": props, "required": required}


# Three hand-written examples with made-up tools (none of them, nor the questions, is in BFCL): a call that leaves an
# optional parameter out, a question no tool fits (plain-text reply), a choice between two tools with a float.
FEWSHOT_EXAMPLES: list[tuple[list[dict], str, str]] = [
    (
        [{"name": "plant.watering_schedule", "description": "Suggest how often to water a house plant.",
          "parameters": _dict_type({
              "species": {"type": "string", "description": "Common name of the plant."},
              "pot_diameter_cm": {"type": "integer", "description": "Diameter of the pot in centimetres."},
              "indoor": {"type": "boolean", "description": "Whether the plant is kept indoors. Default is true."}},
              ["species", "pot_diameter_cm"])}],
        "How often should I water a basil plant in a 15 cm pot?",
        render_call("plant.watering_schedule", {"species": "basil", "pot_diameter_cm": 15}),
    ),
    (
        [{"name": "train.find_connections", "description": "Find train connections between two stations on a date.",
          "parameters": _dict_type({
              "origin": {"type": "string", "description": "Departure station."},
              "destination": {"type": "string", "description": "Arrival station."},
              "date": {"type": "string", "description": "Travel date in YYYY-MM-DD format."}},
              ["origin", "destination", "date"])}],
        "How many arms does an octopus have?",
        "None of the available tools fits this question. An octopus has eight arms.",
    ),
    (
        [{"name": "bike.gear_ratio", "description": "Compute the gear ratio of a bicycle drivetrain.",
          "parameters": _dict_type({
              "chainring_teeth": {"type": "integer", "description": "Teeth on the front chainring."},
              "cog_teeth": {"type": "integer", "description": "Teeth on the rear cog."}},
              ["chainring_teeth", "cog_teeth"])},
         {"name": "bike.tire_pressure", "description": "Recommend a tire pressure in bar for a road bike.",
          "parameters": _dict_type({
              "tire_width_mm": {"type": "integer", "description": "Tire width in millimetres."},
              "rider_weight_kg": {"type": "float", "description": "Rider weight in kilograms."},
              "surface": {"type": "string", "description": "Road surface: smooth, rough or gravel. Default smooth."}},
              ["tire_width_mm", "rider_weight_kg"])}],
        "What tire pressure should I use with 28 mm tires? I weigh 72.5 kg.",
        render_call("bike.tire_pressure", {"tire_width_mm": 28, "rider_weight_kg": 72.5}),
    ),
]
FEWSHOT_PREFIX = "".join(render_context(tools, [("user", q)]) + reply + "\n\n" for tools, q, reply in FEWSHOT_EXAMPLES)


def _hub_jsonl(repo: str, filename: str, revision: str | None) -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _as_dataset(rows: list[dict]):
    import datasets

    return datasets.DatasetDict({"test": datasets.Dataset.from_list(rows)})


def _bfcl_rows(category: str, revision: str | None, with_answers: bool) -> list[dict]:
    items = _hub_jsonl(BFCL_REPO, f"BFCL_v3_{category}.json", revision)
    answers = {}
    if with_answers:
        answers = {r["id"]: r["ground_truth"] for r in _hub_jsonl(BFCL_REPO, f"possible_answer/BFCL_v3_{category}.json",
                                                                  revision)}
        missing = [r["id"] for r in items if r["id"] not in answers]
        if missing:
            raise ValueError(f"BFCL {category}: {len(missing)} items without a possible answer, e.g. {missing[:3]}")
    rows = []
    for r in items:
        turn = r["question"][0]  # single-turn categories: one turn, a list of {"role", "content"}
        rows.append({
            "id": r["id"],
            "messages": dumps([[m["role"], m["content"]] for m in turn]),
            "functions": dumps(r["function"]),
            "ground_truth": dumps(answers.get(r["id"], [])),
        })
    return rows


def load_bfcl_simple(revision: str | None = BFCL_REVISION, **_):
    """`custom_dataset` for bfcl_simple_ast: the 400 items joined with possible_answer/ by id. The Hub files are
    JSON lines despite the .json name, so they are read here rather than through `datasets.load_dataset`."""
    return _as_dataset(_bfcl_rows("simple", revision, with_answers=True))


def load_bfcl_irrelevance(revision: str | None = BFCL_REVISION, **_):
    return _as_dataset(_bfcl_rows("irrelevance", revision, with_answers=False))


def bfcl_doc_to_text(doc: dict) -> str:
    tools = [t for t in (normalize_tool(f) for f in json.loads(doc["functions"])) if t]
    return FEWSHOT_PREFIX + render_context(tools, [tuple(m) for m in json.loads(doc["messages"])])


def _strip_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        s = s.split("```", 1)[0]
    return s.strip()


def _json_call(s: str) -> tuple[str, dict] | None:
    s = _strip_fences(s)
    if not s or s[0] not in "{[":
        return None
    try:
        v, _ = json.JSONDecoder().raw_decode(s)
    except ValueError:
        return None
    if isinstance(v, list):
        v = v[0] if v else None
    if not isinstance(v, dict) or not isinstance(v.get("name"), str) or not v["name"].strip():
        return None
    args = v.get("arguments", v.get("parameters", {}))
    args = _parse_json(args) if isinstance(args, str) else args
    if not isinstance(args, dict):
        return None
    return v["name"].strip(), args


def _dotted(node) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def _tuples_to_lists(v):
    if isinstance(v, (list, tuple)):
        return [_tuples_to_lists(x) for x in v]
    if isinstance(v, dict):
        return {k: _tuples_to_lists(x) for k, x in v.items()}
    return v


def _python_call(s: str) -> tuple[str, dict] | None:
    """`fn(a=1, b="x")` or BFCL's `[fn(a=1)]`: keyword arguments only (positional ones are ignored, as BFCL's AST
    decoder does), literal values only."""
    s = _strip_fences(s)
    for cand in (s, s.split("\n", 1)[0].strip()):
        try:
            node = ast.parse(cand, mode="eval").body
        except (SyntaxError, ValueError):
            continue
        if isinstance(node, (ast.List, ast.Tuple)) and node.elts:
            node = node.elts[0]
        if not isinstance(node, ast.Call) or not (name := _dotted(node.func)):
            continue
        args = {}
        for kw in node.keywords:
            if kw.arg is None:
                return None
            try:
                args[kw.arg] = _tuples_to_lists(ast.literal_eval(kw.value))
            except (ValueError, SyntaxError, TypeError):
                return None
        return name, args
    return None


def parse_tool_call(reply: str) -> tuple[str, dict] | None:
    """The first tool call of a reply as (name, arguments), else None.

    The JSON object inside the first `<tool_call>` block (a missing `</tool_call>` is accepted: generation stops on
    it, so it is usually absent); with no block, a reply that is itself a JSON call object, then a Python-style call
    (`fn(a=1)`, `[fn(a=1)]`), then the first JSON call object anywhere in the reply. That last case is a tokenizer
    that holds `<tool_call>` as a special token (Qwen3's): the harness decodes replies without special tokens, so its
    tags vanish (Odra, 2026-12-25: Qwen3-0.6B-Base's calls read `[]{"name": ...}` and scored 7 %). "arguments" may also
    be called "parameters" or be a JSON string."""
    if "<tool_call>" in reply:
        body = reply.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0]
        return _json_call(body) or _python_call(body)
    return _json_call(reply) or _python_call(reply) or _first_json_call(reply)


def _first_json_call(text: str, tries: int = 32) -> tuple[str, dict] | None:
    """The first JSON object in `text` that is a call ({"name", "arguments"}), trying at most `tries` "{" positions."""
    for n, m in enumerate(re.finditer(r"\{", text)):
        if n >= tries:
            break
        call = _json_call(text[m.start():])
        if call:
            return call
    return None


# BFCL's Python type names (bfcl_eval PYTHON_TYPE_MAPPING), plus the JSON-schema names for safety.
_PY_TYPES = {"string": str, "integer": int, "float": float, "number": float, "boolean": bool, "array": list,
             "tuple": list, "dict": dict, "object": dict, "any": str}
_STD_RE = re.compile(r"[ \,\.\/\-\_\*\^]")


def standardize_string(s: str) -> str:
    """BFCL's string normalisation: drop spaces and `,./-_*^`, lowercase, single quotes to double quotes."""
    return _STD_RE.sub("", s).lower().replace("'", '"')


def _answer_type(possible: list):
    for a in possible:
        if a != "":
            return type(a)
    return None


def _type_ok(value, possible: list, expected: type, nested: type | None) -> tuple[bool, bool]:
    """(valid, is_variable) as BFCL's type_checker, one nesting level. An int is accepted where a float is expected,
    also inside lists (BFCL converts only top-level ints)."""
    if expected is float and type(value) is int:
        value = float(value)
    ptype = _answer_type(possible)
    is_variable = ptype is not None and ptype is not expected
    if type(value) is expected:
        if nested is None:
            return True, is_variable
        for item in possible:
            if type(item) is list:
                if all(_type_ok(v, item, nested, None)[0] for v in value):
                    return True, is_variable
            else:  # "" (optional) or a scalar: BFCL's loop leaves the flag set
                return True, is_variable
        return False, False
    if ptype is not None and type(value) is ptype:
        return True, True
    return False, False


def _std(v):
    return standardize_string(v) if isinstance(v, str) else v


def _string_ok(value: str, possible: list) -> bool:
    return standardize_string(value) in [standardize_string(a) for a in possible if isinstance(a, str)]


def _list_ok(value: list, possible: list) -> bool:
    got = [_std(v) for v in value]
    return any(got == [_std(a) for a in item] for item in possible if isinstance(item, (list, str)))


def _dict_ok(value, possible: list) -> bool:
    if not isinstance(value, dict):
        return False
    for answer in possible:
        if answer == "" or not isinstance(answer, dict):
            continue
        ok = all(k in answer and _std(v) in [_std(a) for a in answer[k]] for k, v in value.items())
        ok = ok and all(k in value or "" in vals for k, vals in answer.items())
        if ok:
            return True
    return False


def _list_dict_ok(value: list, possible: list) -> bool:
    for answer in possible:
        if isinstance(answer, (list, str)) and len(value) == len(answer):
            if all(_dict_ok(v, [a]) for v, a in zip(value, answer)):
                return True
    return False


def bfcl_simple_check(func: dict, call: tuple[str, dict] | None, ground_truth: list[dict]) -> tuple[bool, str]:
    """(correct, error type) of one call against one BFCL "simple" item.

    Follows BFCL's AST checker rules for the simple category (bfcl_eval/eval_checker/ast_eval/ast_checker.py,
    simple_function_checker and its type/string/list/dict checkers), written here without the bfcl-eval package:

    - the function name must equal the item's function name (the possible answer's parameters are used whatever
      its own key says, as BFCL does: one item, simple_363, names the function differently there);
    - every required parameter must be present; a parameter outside the schema or outside the possible answer is
      rejected; a possible answer missing from the call must list "" (optional);
    - types follow the schema (string, integer, float, boolean, array/tuple with one item type, dict, any as
      string); an int is accepted for a float (BFCL: top level only; here also inside lists); a bool is not an int;
      a value of the possible answer's own type is a "variable" and compared as is;
    - strings compare after BFCL's normalisation (no spaces or `,./-_*^`, lowercase, ' as "); numbers compare by
      value; lists compare element-wise against each allowed list (strings normalised); dicts key by key against
      each allowed dict, its keys' allowed values in lists, "" marking optional keys; lists of dicts dict by dict.
    """
    if call is None:
        return False, "no_call"
    name, args = call
    if not ground_truth:
        return False, "no_ground_truth"
    possible = next(iter(ground_truth[0].values()))
    if name != func.get("name"):
        return False, "wrong_func_name"
    schema = func.get("parameters") or {}
    props = schema.get("properties") or {}
    for p in schema.get("required") or []:
        if p not in args:
            return False, "missing_required"
    for p, value in args.items():
        if p not in props or p not in possible:
            return False, "unexpected_param"
        tdesc = props[p].get("type")
        expected = _PY_TYPES.get(tdesc, str)
        nested = None
        if tdesc in ("array", "tuple"):
            nested = _PY_TYPES.get((props[p].get("items") or {}).get("type"))
        if expected is float and type(value) is int:
            value = float(value)
        ok, is_variable = _type_ok(value, possible[p], expected, nested)
        if not ok:
            return False, "type_error"
        if is_variable:
            ok = value in possible[p]
        elif expected is dict:
            ok = _dict_ok(value, possible[p])
        elif expected is list and nested is dict:
            ok = _list_dict_ok(value, possible[p])
        elif expected is str:
            ok = _string_ok(value, possible[p])
        elif expected is list:
            ok = _list_ok(value, possible[p])
        else:
            ok = value in possible[p]
        if not ok:
            return False, "value_error"
    for p, vals in possible.items():
        if p not in args and "" not in vals:
            return False, "missing_optional"
    return True, ""


def bfcl_simple_process_results(doc: dict, results: list) -> dict:
    call = parse_tool_call(results[0])
    func = json.loads(doc["functions"])[0]
    ok, _ = bfcl_simple_check(func, call, json.loads(doc["ground_truth"]))
    return {"acc": float(ok), "call_rate": float(call is not None)}


def bfcl_irrelevance_process_results(doc: dict, results: list) -> dict:
    return {"acc": float(parse_tool_call(results[0]) is None)}


# --------------------------------------------------------------------------------------------------------------------
# When2Call MCQ
# --------------------------------------------------------------------------------------------------------------------
WHEN2CALL_CHOICES = ("direct", "tool_call", "request_for_info", "cannot_answer")


def load_when2call(revision: str | None = WHEN2CALL_REVISION, **_):
    rows = []
    for r in _hub_jsonl(WHEN2CALL_REPO, "test/when2call_test_mcq.jsonl", revision):
        rows.append({
            "uuid": r["uuid"], "source": r["source"], "source_id": r["source_id"], "question": r["question"],
            "correct_answer": r["correct_answer"], "answers": dumps(r["answers"]), "tools": dumps(r["tools"]),
        })
    return _as_dataset(rows)


def when2call_doc_to_text(doc: dict) -> str:
    tools = [t for t in (normalize_tool(x) for x in json.loads(doc["tools"])) if t]
    return render_context(tools, [("user", doc["question"])])


def render_when2call_answer(kind: str, text: str) -> str:
    """The tool-call answer (a JSON {"name", "arguments"} string, or a list of them) in the <tool_call> layout; the
    other answers as written."""
    if kind == "tool_call":
        v = _parse_json(text)
        calls = v if isinstance(v, list) else [v]
        if calls and all(isinstance(c, dict) and c.get("name") for c in calls):
            return "\n".join(render_call(c["name"], c.get("arguments", {})) for c in calls)
    return text.strip()


def when2call_doc_to_choice(doc: dict) -> list[str]:
    answers = json.loads(doc["answers"])
    return [render_when2call_answer(k, answers[k]) for k in WHEN2CALL_CHOICES]


def when2call_doc_to_target(doc: dict) -> int:
    return WHEN2CALL_CHOICES.index(doc["correct_answer"])


def class_mean(items: list) -> float:
    """Aggregation of the per-class metrics: items are (in_class, correct) for every row, so each metric has as many
    items as the task (lm-eval reports one sample count per task)."""
    picked = [c for in_class, c in items if in_class]
    return sum(picked) / len(picked) if picked else float("nan")


def when2call_process_results(doc: dict, results: list) -> dict:
    """acc and acc_norm as lm-eval's multiple_choice computes them (argmax of log-likelihood; of log-likelihood over
    the choice's character length), plus both per correct-answer class."""
    lls = [r[0] for r in results]
    choices = when2call_doc_to_choice(doc)
    gold = when2call_doc_to_target(doc)
    pred = max(range(len(lls)), key=lambda i: lls[i])
    pred_norm = max(range(len(lls)), key=lambda i: lls[i] / max(1, len(choices[i])))
    out = {"acc": float(pred == gold), "acc_norm": float(pred_norm == gold)}
    for cls in WHEN2CALL_CHOICES[1:]:  # no row has "direct" as its answer
        in_class = doc["correct_answer"] == cls
        out[f"acc_{cls}"] = (in_class, float(pred == gold))
        out[f"acc_norm_{cls}"] = (in_class, float(pred_norm == gold))
    return out


# --------------------------------------------------------------------------------------------------------------------
# Running programs (CRUXEval, HumanEval)
# --------------------------------------------------------------------------------------------------------------------
CODE_EVAL_ENV = "HF_ALLOW_CODE_EVAL"

# Prepended to every program: no network, no destructive os/shutil calls, no child processes (in the spirit of
# human-eval's reliability_guard; a guard against accidents, not a sandbox).
_GUARD = """\
import builtins as _mrc_b, os as _mrc_os, shutil as _mrc_sh, socket as _mrc_so, subprocess as _mrc_sp
def _mrc_blocked(*a, **k):
    raise OSError("disabled by the evaluation guard")
for _mrc_n in ("kill", "killpg", "system", "putenv", "remove", "removedirs", "rmdir", "unlink", "rename", "renames",
               "replace", "truncate", "chmod", "fchmod", "lchmod", "chown", "fchown", "lchown", "lchflags", "chroot",
               "setuid", "fork", "forkpty", "execv", "execve", "execvp", "execvpe", "execl", "execle", "execlp",
               "execlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe", "spawnl", "spawnle", "spawnlp", "spawnlpe",
               "posix_spawn", "posix_spawnp", "popen", "setsid", "setpgid"):
    if hasattr(_mrc_os, _mrc_n):
        setattr(_mrc_os, _mrc_n, _mrc_blocked)
import posix as _mrc_px, _socket as _mrc_ls
for _mrc_m, _mrc_ns in ((_mrc_px, ("system", "fork", "forkpty", "execv", "execve", "posix_spawn", "posix_spawnp",
                                   "kill", "killpg", "setsid", "setpgid", "remove", "unlink", "rmdir", "rename",
                                   "replace", "truncate", "chmod", "chown")),
                        (_mrc_ls, ("socket", "socketpair", "getaddrinfo", "fromfd"))):
    for _mrc_n in _mrc_ns:
        if hasattr(_mrc_m, _mrc_n):
            setattr(_mrc_m, _mrc_n, _mrc_blocked)
_mrc_sh.rmtree = _mrc_sh.move = _mrc_sh.chown = _mrc_blocked
_mrc_sp.Popen = _mrc_blocked
_mrc_so.socket = _mrc_so.create_connection = _mrc_so.getaddrinfo = _mrc_so.socketpair = _mrc_blocked
_mrc_b.exit = _mrc_b.quit = None
del _mrc_n, _mrc_m, _mrc_ns
"""


def require_code_eval() -> None:
    if os.environ.get(CODE_EVAL_ENV) != "1":
        raise RuntimeError(
            f"This task executes model-written code. Set {CODE_EVAL_ENV}=1 (and pass confirm_run_unsafe_code to the "
            f"harness; evaluation/run_lm_eval_suite.py does so when {CODE_EVAL_ENV}=1) to run it.")


def _limits(timeout: float):
    def apply():
        import resource

        cpu = int(timeout) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        if sys.platform.startswith("linux"):  # macOS does not enforce RLIMIT_AS
            cap = 4 * 1024**3
            resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    return apply


def run_program(program: str, timeout: float = 5.0) -> bool:
    """True when `program` runs to its end within `timeout` seconds and exits 0.

    A fresh isolated interpreter (`python -I`: no PYTHON* variables, no user site, no script dir on sys.path) in an
    empty temporary directory with a minimal environment, stdin/stdout/stderr closed, CPU-time capped (and address
    space on Linux), its own process group killed on timeout. The program counts as passed only when it reaches a
    final line that writes a random token to a file, so an early `sys.exit(0)` or `os._exit(0)` does not pass.
    (String hashing stays randomised under -I; no CRUXEval reference assertion changes under hash seeds 1-3,
    checked 2026-12-25.)"""
    require_code_eval()
    token = secrets.token_hex(16)
    with tempfile.TemporaryDirectory(prefix="mrcogito_exec_") as d:
        done = os.path.join(d, "done.txt")
        src = os.path.join(d, "program.py")
        with open(src, "w", encoding="utf-8") as f:
            f.write(_GUARD + "\n" + program + f"\n\nopen({done!r}, 'w').write({token!r})\n")
        env = {"PATH": "/usr/bin:/bin", "HOME": d, "TMPDIR": d, "OMP_NUM_THREADS": "1", "LANG": "C.UTF-8",
               "LC_ALL": "C.UTF-8", "no_proxy": "*"}
        try:
            proc = subprocess.Popen([sys.executable, "-I", src], cwd=d, env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                                    preexec_fn=_limits(timeout))
        except OSError:
            return False
        rc = None
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass
        finally:  # the whole process group, on every path (a child left behind by the program goes too)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                if proc.poll() is None:
                    proc.kill()
            proc.wait()
        if rc != 0 or not os.path.exists(done):
            return False
        with open(done, encoding="utf-8") as f:
            return f.read() == token


# --------------------------------------------------------------------------------------------------------------------
# CRUXEval (prompts and scoring from github.com/facebookresearch/cruxeval, MIT licence: prompts.py,
# inference/tasks/{output,input}_prediction.py, evaluation/utils_general.py)
# --------------------------------------------------------------------------------------------------------------------
CRUXEVAL_TIMEOUT = 5.0


def make_direct_output_prompt(code: str, input: str) -> str:  # noqa: A002 - official argument name
    return f"""You are given a Python function and an assertion containing an input to the function. Complete the assertion with a literal (no unsimplified expressions, no function calls) containing the output when executing the provided code on the given input, even if the function is incorrect or incomplete. Do NOT output any extra information. Provide the full assertion with the correct output in [ANSWER] and [/ANSWER] tags, following the examples.

[PYTHON]
def f(n):
    return n
assert f(17) == ??
[/PYTHON]
[ANSWER]
assert f(17) == 17
[/ANSWER]

[PYTHON]
def f(s):
    return s + "a"
assert f("x9j") == ??
[/PYTHON]
[ANSWER]
assert f("x9j") == "x9ja"
[/ANSWER]

[PYTHON]
{code}
assert f({input}) == ??
[/PYTHON]
[ANSWER]
"""


def make_direct_input_prompt(code: str, output: str) -> str:
    return f"""You will be given a function f and an output in the form f(??) == output. Find any input such that executing f on the input leads to the given output. There may be multiple answers, but you should only output one. In [ANSWER] and [/ANSWER] tags, complete the assertion with one such input that will produce the output when executing the function.

[PYTHON]
def f(my_list):
    count = 0
    for i in my_list:
        if len(i) % 2 == 0:
            count += 1
    return count
assert f(??) == 3
[/PYTHON]
[ANSWER]
assert f(["mq", "px", "zy"]) == 3
[/ANSWER]

[PYTHON]
def f(s1, s2):
    return s1 + s2
assert f(??) == "banana"
[/PYTHON]
[ANSWER]
assert f("ba", "nana") == "banana"
[/ANSWER]

[PYTHON]
{code}
assert f(??) == {output}
[/PYTHON]
[ANSWER]
"""


def cruxeval_process_docs(dataset):
    require_code_eval()  # fail when the task is built, not after hours of generation
    return dataset


def cruxeval_o_doc_to_text(doc: dict) -> str:
    return make_direct_output_prompt(doc["code"], doc["input"])


def cruxeval_i_doc_to_text(doc: dict) -> str:
    return make_direct_input_prompt(doc["code"], doc["output"])


def cruxeval_extract(generation: str, mode: str) -> str:
    """The official post-processing: output mode keeps what follows "==", input mode what precedes it, from "f"."""
    g = generation
    if "==" in g:
        g = g.split("==")[1].strip() if mode == "output" else g.split("==")[0].strip()
    if mode == "input" and "assert f" in g:
        g = "f" + g.split("assert f")[1].strip()
    return g.strip()


def cruxeval_program(doc: dict, generation: str, mode: str) -> str | None:
    """`code + "\\nassert <given> == <predicted>"` as CRUXEval's evaluate_score builds it (the model's half only, so
    it cannot rewrite the given input or output), or None for what the official scorer rejects without running:
    an output prediction that calls f on the input, an input prediction that never calls f."""
    g = cruxeval_extract(generation, mode)
    if mode == "input" and "f(" not in g:
        return None
    if mode == "output" and f"f({doc['input']})" in g:
        return None
    return f"{doc['code']}\nassert {doc['output']} == {g}"


def _cruxeval_score(doc: dict, results: list, mode: str) -> dict:
    program = cruxeval_program(doc, results[0], mode)
    return {"pass@1": float(program is not None and run_program(program, CRUXEVAL_TIMEOUT))}


def cruxeval_o_process_results(doc: dict, results: list) -> dict:
    return _cruxeval_score(doc, results, "output")


def cruxeval_i_process_results(doc: dict, results: list) -> dict:
    return _cruxeval_score(doc, results, "input")


# --------------------------------------------------------------------------------------------------------------------
# HumanEval with the prompt's trailing newline removed
# --------------------------------------------------------------------------------------------------------------------
HUMANEVAL_TIMEOUT = 3.0  # HF evaluate's code_eval default, which lm-eval's humaneval uses


def humaneval_nl_doc_to_text(doc: dict) -> str:
    """The prompt without its trailing newline(s). The SmolLM2 tokenizer writes a newline and the next line's
    indentation as one token ('\\n   ' + ' return'), so a prompt that ends in '\\n' forces a split the model never
    saw in training; ending at the closing quotes lets it write '\\n    ...' itself."""
    return doc["prompt"].rstrip()


def humaneval_nl_program(doc: dict, completion: str) -> str:
    """The program lm-eval's humaneval tests: the original prompt (with its newline) + completion, then the tests and
    `check(entry_point)` (build_predictions + code_eval). A completion that starts with '\\n    ' after the stripped
    prompt only adds a blank line after the original prompt's newline, so the function body stays valid."""
    return doc["prompt"] + completion + "\n" + doc["test"] + "\n" + f"check({doc['entry_point']})"


def humaneval_nl_process_docs(dataset):
    require_code_eval()
    return dataset


def humaneval_nl_process_results(doc: dict, results: list) -> dict:
    return {"pass@1": float(run_program(humaneval_nl_program(doc, results[0]), HUMANEVAL_TIMEOUT))}
