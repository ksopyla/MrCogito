"""evaluation/lm_eval_tasks/tools_code_utils.py: the BFCL AST checker and call parser, the irrelevance scorer, When2Call
choice building, CRUXEval assertion building and execution, humaneval_nl prompt stripping, and that the task yamls are
indexed by lm-eval."""
import importlib.util
import json
from pathlib import Path

import pytest

TASKS_DIR = Path(__file__).resolve().parents[1] / "evaluation/lm_eval_tasks"
spec = importlib.util.spec_from_file_location("tools_code_utils", TASKS_DIR / "tools_code_utils.py")
tcu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tcu)


# --- BFCL ------------------------------------------------------------------------------------------------------------
TRIANGLE = {"name": "calculate_triangle_area", "description": "Area of a triangle.",
            "parameters": {"type": "dict", "required": ["base", "height"], "properties": {
                "base": {"type": "integer", "description": "Base."},
                "height": {"type": "integer", "description": "Height."},
                "unit": {"type": "string", "description": "Unit, default 'units'."}}}}
TRIANGLE_GT = [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]

TRIP = {"name": "travel.plan", "description": "Plan a trip.",
        "parameters": {"type": "dict", "required": ["city", "budget"], "properties": {
            "city": {"type": "string", "description": "City."},
            "budget": {"type": "float", "description": "Budget."},
            "stops": {"type": "array", "items": {"type": "string"}, "description": "Stops."},
            "interval": {"type": "array", "items": {"type": "float"}, "description": "Interval."},
            "flexible": {"type": "boolean", "description": "Flexible dates."},
            "filters": {"type": "dict", "description": "Filters.", "properties": {
                "stars": {"type": "integer"}, "area": {"type": "string"}}}}}}
TRIP_GT = [{"travel.plan": {"city": ["New York City", "NYC"], "budget": [1500.0], "stops": [["Boston", "Philly"], ""],
                            "interval": [[1.0, 3.0], ""], "flexible": [False, ""],
                            "filters": [{"stars": [4], "area": ["Midtown", ""]}, ""]}}]


def check(func, gt, reply):
    return tcu.bfcl_simple_check(func, tcu.parse_tool_call(reply), gt)


def call(name, args, close=True):
    return tcu.render_call(name, args)[: None if close else -len("\n</tool_call>")]


def test_bfcl_right_call():
    assert check(TRIANGLE, TRIANGLE_GT, call("calculate_triangle_area", {"base": 10, "height": 5})) == (True, "")
    assert check(TRIANGLE, TRIANGLE_GT, call("calculate_triangle_area", {"base": 10, "height": 5, "unit": "units"}))[0]


def test_bfcl_wrong_value_and_wrong_name():
    assert check(TRIANGLE, TRIANGLE_GT, call("calculate_triangle_area", {"base": 10, "height": 6})) == (
        False, "value_error")
    assert check(TRIANGLE, TRIANGLE_GT, call("calculate_triangle_area", {"base": 10, "height": 5, "unit": "cm"}))[1] \
        == "value_error"
    assert check(TRIANGLE, TRIANGLE_GT, call("triangle_area", {"base": 10, "height": 5}))[1] == "wrong_func_name"


def test_bfcl_optional_omitted_ok_required_missing_fails():
    assert check(TRIP, TRIP_GT, call("travel.plan", {"city": "NYC", "budget": 1500.0}))[0]
    assert check(TRIP, TRIP_GT, call("travel.plan", {"city": "NYC"}))[1] == "missing_required"
    # a possible answer without "" must be given even when the schema does not require it
    gt = [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["cm"]}}]
    assert check(TRIANGLE, gt, call("calculate_triangle_area", {"base": 10, "height": 5}))[1] == "missing_optional"


def test_bfcl_int_vs_float():
    assert check(TRIP, TRIP_GT, call("travel.plan", {"city": "NYC", "budget": 1500}))[0]      # int for float: ok
    assert check(TRIP, TRIP_GT, call("travel.plan", {"city": "NYC", "budget": 1500.0, "interval": [1, 3]}))[0]
    assert check(TRIANGLE, TRIANGLE_GT, call("calculate_triangle_area", {"base": 10.0, "height": 5}))[1] \
        == "type_error"                                                                      # float for int: no
    assert check(TRIANGLE, TRIANGLE_GT, call("calculate_triangle_area", {"base": True, "height": 5}))[1] \
        == "type_error"                                                                      # bool is not an int
    assert check(TRIP, TRIP_GT, call("travel.plan", {"city": "NYC", "budget": "1500"}))[1] == "type_error"


def test_bfcl_strings_case_and_punctuation_insensitive():
    assert check(TRIP, TRIP_GT, call("travel.plan", {"city": "new york city", "budget": 1500}))[0]
    assert check(TRIP, TRIP_GT, call("travel.plan", {"city": " New-York  City. ", "budget": 1500}))[0]
    assert not check(TRIP, TRIP_GT, call("travel.plan", {"city": "New Jersey", "budget": 1500}))[0]
    assert tcu.standardize_string("April 1, 2024") == tcu.standardize_string("april 1 2024")


def test_bfcl_lists_and_dicts():
    ok = {"city": "NYC", "budget": 1500, "stops": ["boston", "Philly"], "flexible": False,
          "filters": {"stars": 4, "area": "midtown"}}
    assert check(TRIP, TRIP_GT, call("travel.plan", ok))[0]
    assert not check(TRIP, TRIP_GT, call("travel.plan", {**ok, "stops": ["Philly", "Boston"]}))[0]  # order counts
    assert check(TRIP, TRIP_GT, call("travel.plan", {**ok, "filters": {"stars": 4}}))[0]  # optional dict key
    assert not check(TRIP, TRIP_GT, call("travel.plan", {**ok, "filters": {"stars": 5}}))[0]
    assert not check(TRIP, TRIP_GT, call("travel.plan", {**ok, "filters": {"stars": 4, "pool": True}}))[0]
    assert not check(TRIP, TRIP_GT, call("travel.plan", {**ok, "flexible": True}))[0]


def test_bfcl_extra_param_rejected():
    assert check(TRIANGLE, TRIANGLE_GT, call("calculate_triangle_area", {"base": 10, "height": 5, "color": "red"}))[1] \
        == "unexpected_param"
    # in the schema but not in the possible answer: also unexpected
    gt = [{"calculate_triangle_area": {"base": [10], "height": [5]}}]
    assert check(TRIANGLE, gt, call("calculate_triangle_area", {"base": 10, "height": 5, "unit": "units"}))[1] \
        == "unexpected_param"


def test_bfcl_python_call_fallback():
    assert check(TRIANGLE, TRIANGLE_GT, "calculate_triangle_area(base=10, height=5)")[0]
    assert check(TRIANGLE, TRIANGLE_GT, "[calculate_triangle_area(base=10, height=5, unit='units')]")[0]
    assert check(TRIANGLE, TRIANGLE_GT, "<tool_call>\ncalculate_triangle_area(base=10, height=5)\n</tool_call>")[0]
    assert tcu.parse_tool_call("travel.plan(city='NYC', budget=1500.0, interval=(1.0, 3.0))") == (
        "travel.plan", {"city": "NYC", "budget": 1500.0, "interval": [1.0, 3.0]})
    assert tcu.parse_tool_call("I would call area(10, 5) here.") is None


def test_bfcl_missing_closing_tag_and_text_around():
    assert check(TRIANGLE, TRIANGLE_GT, call("calculate_triangle_area", {"base": 10, "height": 5}, close=False))[0]
    open_call = call("calculate_triangle_area", {"base": 10, "height": 5}, close=False)
    reply = "Let me compute that.\n" + open_call + "\n\nUs"
    assert check(TRIANGLE, TRIANGLE_GT, reply)[0]
    # "parameters" for "arguments", and arguments as a JSON string (OpenAI style)
    assert check(TRIANGLE, TRIANGLE_GT, '<tool_call>\n{"name": "calculate_triangle_area", "parameters": '
                                        '{"base": 10, "height": 5}}')[0]
    assert check(TRIANGLE, TRIANGLE_GT, '<tool_call>\n{"name": "calculate_triangle_area", "arguments": '
                                        '"{\\"base\\": 10, \\"height\\": 5}"}')[0]
    assert tcu.parse_tool_call("<tool_call>\n{\"name\": \"calculate_triangle_area\", \"argu") is None


def test_bfcl_answer_key_named_differently_uses_function_name():
    """simple_363: the possible answer's key is not the function's name; BFCL takes its parameters anyway."""
    gt = [{"triangle": {"base": [10], "height": [5], "unit": ["units", ""]}}]
    assert check(TRIANGLE, gt, call("calculate_triangle_area", {"base": 10, "height": 5}))[0]


def test_bfcl_process_results_and_irrelevance():
    doc = {"functions": json.dumps([TRIANGLE]), "ground_truth": json.dumps(TRIANGLE_GT)}
    good = call("calculate_triangle_area", {"base": 10, "height": 5}, close=False)
    assert tcu.bfcl_simple_process_results(doc, [good]) == {"acc": 1.0, "call_rate": 1.0}
    assert tcu.bfcl_simple_process_results(doc, ["I cannot."]) == {"acc": 0.0, "call_rate": 0.0}
    assert tcu.bfcl_irrelevance_process_results(doc, ["None of the tools fits. It is 25 square units."]) == {"acc": 1.0}
    assert tcu.bfcl_irrelevance_process_results(doc, [good]) == {"acc": 0.0}
    assert tcu.bfcl_irrelevance_process_results(doc, ["calculate_triangle_area(base=10, height=5)"]) == {"acc": 0.0}


def test_bfcl_prompt_layout():
    doc = {"messages": json.dumps([["user", "Area of a triangle, base 10, height 5?"]]),
           "functions": json.dumps([TRIANGLE])}
    text = tcu.bfcl_doc_to_text(doc)
    assert text.startswith("Tools:\n<tools>\n[{\"name\": \"plant.watering_schedule\"")
    assert text.count("Tools:\n<tools>\n") == 4 and text.count("\n\nAssistant:\n") == 4
    item = text[len(tcu.FEWSHOT_PREFIX):]
    assert item == ("Tools:\n<tools>\n" + json.dumps([TRIANGLE], ensure_ascii=False) + "\n</tools>\n\n"
                    "User:\nArea of a triangle, base 10, height 5?\n\nAssistant:\n")
    assert '<tool_call>\n{"name": "plant.watering_schedule", "arguments": {"species": "basil", ' \
           '"pot_diameter_cm": 15}}\n</tool_call>\n\n' in tcu.FEWSHOT_PREFIX
    assert "Assistant:\nNone of the available tools fits this question." in tcu.FEWSHOT_PREFIX


# --- When2Call -------------------------------------------------------------------------------------------------------
W2C_ROW = {
    "uuid": "u1", "source": "BFCL v2 Live Simple", "source_id": "s1", "question": "Weather in Oslo?",
    "correct_answer": "request_for_info",
    "answers": json.dumps({"direct": "It is sunny.", "tool_call": '{"name": "weather", "arguments": {"city": "Oslo"}}',
                           "request_for_info": "Which date do you mean exactly?",
                           "cannot_answer": "I cannot check the weather."}),
    "tools": json.dumps(['{"name": "weather", "description": "Weather.", "parameters": {"type": "dict", '
                         '"properties": {"city": {"type": "string"}}, "required": ["city"]}}']),
}


def test_when2call_choices_target_and_context():
    choices = tcu.when2call_doc_to_choice(W2C_ROW)
    assert choices == ["It is sunny.", '<tool_call>\n{"name": "weather", "arguments": {"city": "Oslo"}}\n</tool_call>',
                       "Which date do you mean exactly?", "I cannot check the weather."]
    assert tcu.when2call_doc_to_target(W2C_ROW) == 2
    assert tcu.when2call_doc_to_text(W2C_ROW) == (
        'Tools:\n<tools>\n[{"name": "weather", "description": "Weather.", "parameters": {"type": "dict", "properties": '
        '{"city": {"type": "string"}}, "required": ["city"]}}]\n</tools>\n\nUser:\nWeather in Oslo?\n\nAssistant:\n')
    no_tools = {**W2C_ROW, "tools": "[]"}
    assert tcu.when2call_doc_to_text(no_tools) == "User:\nWeather in Oslo?\n\nAssistant:\n"


def test_when2call_scores_and_per_class():
    # raw log-likelihood picks the short "direct" reply (-3.0 > -6.0); per character it picks the longer
    # request for information (-6.0 / 31 > -3.0 / 12), which is the answer
    lls = [(-3.0, False), (-60.0, False), (-6.0, False), (-40.0, False)]
    out = tcu.when2call_process_results(W2C_ROW, lls)
    assert out["acc"] == 0.0 and out["acc_norm"] == 1.0
    assert out["acc_norm_request_for_info"] == (True, 1.0) and out["acc_norm_tool_call"] == (False, 1.0)
    items = [(True, 1.0), (False, 1.0), (True, 0.0), (False, 0.0)]
    assert tcu.class_mean(items) == 0.5


# --- code execution --------------------------------------------------------------------------------------------------
@pytest.fixture
def code_eval(monkeypatch):
    monkeypatch.setenv("HF_ALLOW_CODE_EVAL", "1")


CRUX = {"code": "def f(s):\n    return s[::-1] + 'x'", "input": "'ab'", "output": "'bax'", "id": "sample_t"}


def test_cruxeval_prompts_end_open():
    o = tcu.cruxeval_o_doc_to_text(CRUX)
    assert o.endswith("[PYTHON]\ndef f(s):\n    return s[::-1] + 'x'\nassert f('ab') == ??\n[/PYTHON]\n[ANSWER]\n")
    i = tcu.cruxeval_i_doc_to_text(CRUX)
    assert i.endswith("assert f(??) == 'bax'\n[/PYTHON]\n[ANSWER]\n")
    assert o.count("[ANSWER]") == 4 and i.count("[ANSWER]") == 4  # instruction, 2 shots, the open one


def test_cruxeval_assertion_building():
    assert tcu.cruxeval_program(CRUX, "assert f('ab') == 'bax'", "output") == CRUX["code"] + "\nassert 'bax' == 'bax'"
    assert tcu.cruxeval_program(CRUX, "assert f('ba') == 'abx'", "input") == CRUX["code"] + "\nassert 'bax' == f('ba')"
    assert tcu.cruxeval_program(CRUX, "assert f('ab') == f('ab')", "output") is None  # calls f on the input
    assert tcu.cruxeval_program(CRUX, "assert 'ab' == 'bax'", "input") is None        # never calls f
    assert tcu.cruxeval_extract("'bax'", "output") == "'bax'"


def test_cruxeval_execution_pass_fail(code_eval):
    assert tcu.cruxeval_o_process_results(CRUX, ["assert f('ab') == 'bax'"]) == {"pass@1": 1.0}
    assert tcu.cruxeval_o_process_results(CRUX, ["assert f('ab') == 'abx'"]) == {"pass@1": 0.0}
    assert tcu.cruxeval_i_process_results(CRUX, ["assert f('ab') == 'bax'"]) == {"pass@1": 1.0}
    assert tcu.cruxeval_i_process_results(CRUX, ["assert f('ab') == 'zzz'"]) == {"pass@1": 1.0}  # only the input counts
    assert tcu.cruxeval_i_process_results(CRUX, ["assert f('xy') == 'bax'"]) == {"pass@1": 0.0}
    assert tcu.cruxeval_o_process_results(CRUX, ["assert f('ab') == "]) == {"pass@1": 0.0}     # syntax error


def test_run_program_timeout_and_early_exit(code_eval):
    assert tcu.run_program("x = 1\nassert x == 1", timeout=5)
    assert not tcu.run_program("while True:\n    pass", timeout=1)
    assert not tcu.run_program("import sys\nsys.exit(0)\nassert False", timeout=5)
    assert not tcu.run_program("import os\nos._exit(0)", timeout=5)
    assert not tcu.run_program("import socket\nsocket.create_connection(('example.com', 80))", timeout=5)
    assert not tcu.run_program("import os\nos.system('true')", timeout=5)


def test_code_tasks_refuse_without_switch(monkeypatch):
    monkeypatch.delenv("HF_ALLOW_CODE_EVAL", raising=False)
    with pytest.raises(RuntimeError, match="HF_ALLOW_CODE_EVAL=1"):
        tcu.run_program("pass")
    with pytest.raises(RuntimeError, match="HF_ALLOW_CODE_EVAL=1"):
        tcu.cruxeval_process_docs([])
    with pytest.raises(RuntimeError, match="HF_ALLOW_CODE_EVAL=1"):
        tcu.humaneval_nl_process_docs([])


HE = {"task_id": "T/0", "prompt": 'def add(a, b):\n    """Add two numbers."""\n', "entry_point": "add",
      "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n"}


def test_humaneval_nl_prompt_and_program(code_eval):
    assert tcu.humaneval_nl_doc_to_text(HE) == 'def add(a, b):\n    """Add two numbers."""'
    completion = "\n    return a + b"  # what a model writes after the stripped prompt
    program = tcu.humaneval_nl_program(HE, completion)
    assert program.startswith(HE["prompt"] + completion)  # the original prompt, newline kept
    compile(program, "<humaneval>", "exec")
    assert tcu.humaneval_nl_process_results(HE, [completion]) == {"pass@1": 1.0}
    assert tcu.humaneval_nl_process_results(HE, ["\n    return a - b"]) == {"pass@1": 0.0}
    assert tcu.humaneval_nl_process_results(HE, ["    return a + b"]) == {"pass@1": 1.0}  # no leading newline: ok too


# --- the yamls -------------------------------------------------------------------------------------------------------
def test_lm_eval_indexes_the_tasks():
    from lm_eval.tasks import TaskManager

    tm = TaskManager(include_path=str(TASKS_DIR))
    for name in ("bfcl_simple_ast", "bfcl_irrelevance", "when2call_mcq", "cruxeval_o", "cruxeval_i", "humaneval_nl"):
        assert name in tm.all_tasks, name


def test_call_without_tags_from_a_special_token_tokenizer():
    """Qwen3 holds <tool_call> as a special token; decoded without it, a reply reads `[]{...}` or `junk\\n{...}`."""
    r = '[]{"name": "math.factorial", "arguments": {"number": 5}}\n[]{"name": "math.factorial", "arguments": {"number": 5}}'
    assert tcu.parse_tool_call(r) == ("math.factorial", {"number": 5})
    assert tcu.parse_tool_call('rieving\n{"name": "f", "arguments": {"a": 1}}\nrieving') == ("f", {"a": 1})
    assert tcu.parse_tool_call("An octopus has eight arms {really}.") is None
    assert tcu.bfcl_irrelevance_process_results({}, ['Sure.\n{"name": "f", "arguments": {}}'])["acc"] == 0.0
