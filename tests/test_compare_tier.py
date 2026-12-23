"""The comparison tier (`evaluation/compare_tier.py`, `reference_models.py`, `results_store.py`, `compare_table.py`)
and the long-document scorer (`lm_eval_tail.py`, `run_longbench2.py`). CPU, a tiny model, fake tasks run through the
real harness from local files (no network)."""
import json
import os

import pytest
import torch

from tests.test_lm_eval_perceiver_ar import WORDS, _save_checkpoint

QUESTIONS = [("the cat sat on", "a", "mat"), ("the dog ran", "b", "far"), ("hello world foo", "c", "bar"),
             ("foo bar the cat", "d", "sat"), ("a b c", "a", "d"), ("on the mat the dog", "b", "ran")]


def _fake_tasks(tmp_path):
    """Two harness tasks read from local JSON lines: four-choice (likelihood) and short answer (generation)."""
    d = tmp_path / "tasks"
    d.mkdir()
    data = d / "data.jsonl"
    data.write_text("\n".join(json.dumps({"question": q, "answer": a, "target": t}) for q, a, t in QUESTIONS) + "\n")
    common = f"dataset_path: json\ndataset_kwargs:\n  data_files:\n    test: {data}\n    train: {data}\n" \
             "test_split: test\nfewshot_split: train\n"
    (d / "fake_mc.yaml").write_text(
        "task: fake_mc\n" + common + "output_type: multiple_choice\ndoc_to_text: \"{{question}}\"\n"
        "doc_to_choice: [\"a\", \"b\", \"c\", \"d\"]\ndoc_to_target: answer\n"
        "metric_list:\n  - metric: acc\n    aggregation: mean\n    higher_is_better: true\n")
    (d / "fake_gen.yaml").write_text(
        "task: fake_gen\n" + common + "output_type: generate_until\ndoc_to_text: \"{{question}}\"\n"
        "doc_to_target: \"{{target}}\"\ngeneration_kwargs:\n  until: [\"\\n\"]\n  max_gen_toks: 3\n  do_sample: false\n"
        "metric_list:\n  - metric: exact_match\n    aggregation: mean\n    higher_is_better: true\n")
    return d


def _tasks():
    from evaluation.compare_tier import TierTask

    return [TierTask("fake_mc", "Fake quiz", "fake_mc", 2, "likelihood", "acc,none", 25.0, max_length=64, n_items=6),
            TierTask("fake_gen", "Fake answers", "fake_gen", 1, "generation", "exact_match,none", 0.0, max_length=64,
                     n_items=6, answer_len=3)]


# ------------------------------------------------------------------------------------------------ the tier
def test_tier_runs_a_tiny_model_on_fake_tasks_and_fills_the_store(tmp_path):
    from lm_eval.tasks import TaskManager

    import evaluation.lm_eval_perceiver_ar as adapter
    from evaluation import compare_tier, results_store

    ck, _, _ = _save_checkpoint(tmp_path)
    lm = adapter.PerceiverARLMEval(pretrained=str(ck), device="cpu", batch_size=2, max_length=24)
    tm = TaskManager(include_path=str(_fake_tasks(tmp_path)), include_defaults=False)
    store, out, log = tmp_path / "store" / "results.csv", tmp_path / "out", []
    info = compare_tier.ModelInfo("tiny", "float32", 48)
    rows = compare_tier.run_tier(lm, info, _tasks(), out_dir=out, store=store, batch_size=2, task_manager=tm,
                                 log=log.append)
    by = {r["task"]: r for r in rows}
    assert set(by) == {"fake_mc", "fake_gen"}
    mc = by["fake_mc"]
    assert mc["shots"] == 2 and mc["n"] == 6 and mc["guess"] == 25.0 and 0 <= mc["value"] <= 100
    assert mc["stderr"] != "" and mc["precision"] == "float32" and mc["harness"].startswith("lm-eval ")
    assert "max length 48" in mc["protocol"] and "2-shot" in mc["protocol"]      # the model's window, not the task's 64
    assert "answers up to 3 tokens" in by["fake_gen"]["protocol"]
    assert lm.max_length == 48
    # every reply saved, one line per item, the prompt not stored
    replies = [json.loads(x) for x in (out / "fake_gen@1_replies.jsonl").read_text().splitlines()]
    assert len(replies) == 6 and all("reply" in r and "target" in r and "doc" not in r for r in replies)
    assert len((out / "fake_mc@2_replies.jsonl").read_text().splitlines()) == 6
    payload = json.loads((out / "fake_mc@2.json").read_text())
    assert payload["harness_task"] == "fake_mc" and payload["prompts"] == 24 and payload["rows"][0]["task"] == "fake_mc"
    # the store holds the rows; a second run skips finished tasks and writes nothing new
    assert {r["task"] for r in results_store.load(store)} == {"fake_mc", "fake_gen"}
    again = compare_tier.run_tier(lm, info, _tasks(), out_dir=out, store=store, batch_size=2, task_manager=tm,
                                  log=log.append)
    assert again == [] and any("result file exists" in x for x in log)
    # the wrappers that count cut prompts are taken off again
    assert lm._loglikelihood_tokens.__func__ is adapter.PerceiverARLMEval._loglikelihood_tokens


def test_tier_counts_cut_prompts_and_marks_a_subsample(tmp_path):
    from lm_eval.tasks import TaskManager

    import evaluation.lm_eval_perceiver_ar as adapter
    from evaluation import compare_tier

    ck, _, _ = _save_checkpoint(tmp_path)
    lm = adapter.PerceiverARLMEval(pretrained=str(ck), device="cpu", batch_size=2, max_length=24)
    tm = TaskManager(include_path=str(_fake_tasks(tmp_path)), include_defaults=False)
    info = compare_tier.ModelInfo("tiny", "float32", 6)                       # a window of 6 tokens cuts 2-shot prompts
    rows = compare_tier.run_tier(lm, info, _tasks()[:1], out_dir=tmp_path / "out", store=None, limit=4, batch_size=2,
                                 task_manager=tm, log=lambda *_: None)
    assert rows[0]["limit"] == 4 and rows[0]["n"] == 4
    assert "prompts cut to 7 tokens" in rows[0]["note"] and "the start dropped" in rows[0]["note"]
    assert (tmp_path / "out" / "fake_mc@2_lim4.json").exists()


def test_a_failing_task_does_not_stop_the_tier(tmp_path):
    from evaluation import compare_tier

    class FakeLM:
        max_length, batch_size_per_gpu, batch_sizes = 64, 1, {}

        def _loglikelihood_tokens(self, *a, **k):
            return []

        def tok_batch_encode(self, *a, **k):
            return None

    calls = []

    def evaluate(**kw):
        calls.append(kw)
        if kw["tasks"] == ["fake_mc"]:
            raise RuntimeError("boom")
        return {"results": {"fake_gen": {"exact_match,none": 0.5, "exact_match_stderr,none": 0.1}},
                "n-samples": {"fake_gen": {"effective": 6}}, "samples": {"fake_gen": []}}

    log = []
    rows = compare_tier.run_tier(FakeLM(), compare_tier.ModelInfo("m", "bfloat16", None), _tasks(),
                                 out_dir=tmp_path, store=None, evaluate=evaluate, task_manager=object(), log=log.append)
    assert [r["task"] for r in rows] == ["fake_gen"] and rows[0]["value"] == 50.0 and rows[0]["stderr"] == 10.0
    assert (tmp_path / "fake_mc@2.failed").read_text().startswith("fake_mc: FAILED") and "boom" in "\n".join(log)
    assert calls[1]["num_fewshot"] == 1 and calls[1]["confirm_run_unsafe_code"] is False
    assert calls[0]["log_samples"] is True


def test_a_generation_batch_that_does_not_fit_is_halved(tmp_path):
    from evaluation import compare_tier

    class FakeLM:
        max_length, batch_size_per_gpu, batch_sizes = 64, 1, {}

        def _loglikelihood_tokens(self, *a, **k):
            return []

        def tok_batch_encode(self, *a, **k):
            return None

    lm, seen = FakeLM(), []

    def evaluate(**kw):
        seen.append(lm.batch_size_per_gpu)
        if lm.batch_size_per_gpu > 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return {"results": {"fake_gen": {"exact_match,none": 1.0, "exact_match_stderr,none": 0.0}},
                "n-samples": {"fake_gen": {"effective": 6}}, "samples": {"fake_gen": []}}

    log = []
    rows = compare_tier.run_tier(lm, compare_tier.ModelInfo("m", "bfloat16", None), _tasks()[1:], out_dir=tmp_path,
                                 store=None, gen_batch=8, evaluate=evaluate, task_manager=object(), log=log.append)
    assert seen == [8, 4, 2] and rows[0]["value"] == 100.0
    assert json.loads((tmp_path / "fake_gen@1.json").read_text())["batch"] == "2"
    assert sum("out of GPU memory" in x for x in log) == 2


def test_a_reply_with_a_leading_space_counts_when_the_task_asks_for_the_stripped_match(tmp_path):
    """The harness's answer-only BBH task compares " True" with "True"; the tier's row is the stripped match and the
    harness's own number stays as a second row."""
    import dataclasses

    from evaluation import compare_tier

    class FakeLM:
        max_length, batch_size_per_gpu, batch_sizes = 64, 1, {}

        def _loglikelihood_tokens(self, *a, **k):
            return []

        def tok_batch_encode(self, *a, **k):
            return None

    def sample(i, target, reply):
        return {"doc_id": i, "target": target, "resps": [[reply]], "filtered_resps": [reply]}

    def evaluate(**kw):
        return {"results": {"fake_gen": {"exact_match,none": 0.0, "exact_match_stderr,none": 0.0}},
                "n-samples": {"fake_gen": {"effective": 4}},
                "samples": {"fake_gen": [sample(0, "True", " True"), sample(1, "(B)", " (B)"), sample(2, "(A)", " (C)"),
                                         sample(3, "] ]", " ] ] >")]}}

    task = dataclasses.replace(_tasks()[1], strip=True)
    rows = compare_tier.run_tier(FakeLM(), compare_tier.ModelInfo("m", "bfloat16", None), [task], out_dir=tmp_path,
                                 store=None, evaluate=evaluate, task_manager=object(), log=lambda *_: None)
    assert [(r["task"], r["metric"], r["value"], r["n"]) for r in rows] == [
        ("fake_gen", "exact_match,stripped", 50.0, 4), ("fake_gen (harness, space kept)", "exact_match,none", 0.0, 4)]
    assert rows[0]["stderr"] == 25.0 and rows[0]["minutes"] != "" and rows[1]["minutes"] == ""
    assert compare_tier.TIER["bbh"].strip and not compare_tier.TIER["bbh_cot"].strip


def test_task_specs_and_the_tier_table():
    from evaluation import compare_tier as ct

    assert [t.key for t in ct.FEWSHOT_TIER] == ["mmlu", "gpqa", "gpqa_diamond", "bbh", "bbh_cot", "triviaqa", "gsm8k",
                                                "math", "humaneval", "mbpp", "mmlu_pro"]
    t = ct.parse_task_spec("gsm8k@4")
    assert (t.harness, t.shots, t.metric) == ("gsm8k_cot", 4, "exact_match,strict-match")
    assert ct.parse_task_spec("hellaswag@10").shots == 10 and ct.parse_task_spec("hellaswag").guess == 25.0
    other = ct.parse_task_spec("some_task")
    assert (other.harness, other.scoring, other.metric, other.guess) == ("some_task", "likelihood", "acc,none", None)
    assert [t.key for t in ct.tier_tasks("mmlu, bbh@0")] == ["mmlu", "bbh"]
    for t in ct.FEWSHOT_TIER:                         # a generation task leaves room for a prompt beside its answer
        assert t.scoring in ("likelihood", "generation") and t.guess is not None
        if t.scoring == "generation":
            assert t.answer_len and t.max_length > t.answer_len


def test_gated_code_and_missing_module_skips_say_why(monkeypatch):
    from evaluation import compare_tier as ct

    with pytest.raises(ct.TaskSkipped, match="gated on the Hugging Face Hub"):
        ct.check_runnable(ct.TIER["gpqa"], use_hf_token=False)
    ct.check_runnable(ct.TIER["gpqa"], use_hf_token=True)
    with pytest.raises(ct.TaskSkipped, match="--allow_code_exec"):
        ct.check_runnable(ct.TIER["humaneval"], use_hf_token=False)
    ct.check_runnable(ct.TIER["mbpp"], use_hf_token=False, allow_code_exec=True)
    monkeypatch.setattr(ct, "missing_modules", lambda names: ["math_verify"] if names else [])
    with pytest.raises(ct.TaskSkipped, match="math_verify"):
        ct.check_runnable(ct.TIER["math"], use_hf_token=False)
    assert ct.is_gated_error(RuntimeError("Dataset 'x' is a gated dataset on the Hub"))
    assert not ct.is_gated_error(ValueError("index out of range"))


def test_code_sandbox_is_a_throwaway_folder_without_credentials(monkeypatch):
    from evaluation import compare_tier as ct

    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    monkeypatch.setenv("WANDB_API_KEY", "x")
    monkeypatch.setenv("MY_SERVICE_PASSWORD", "x")
    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.delenv("HF_ALLOW_CODE_EVAL", raising=False)
    cwd, home = os.getcwd(), os.environ.get("HOME")
    with ct.code_sandbox() as d:
        assert os.environ["HF_ALLOW_CODE_EVAL"] == "1"
        assert os.path.realpath(os.getcwd()) == os.path.realpath(d) and os.environ["HOME"] == d
        for name in ("HF_TOKEN", "AWS_SECRET_ACCESS_KEY", "WANDB_API_KEY", "MY_SERVICE_PASSWORD"):
            assert name not in os.environ
        assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1" and os.environ["TOKENIZERS_PARALLELISM"] == "false"
        assert os.environ["HF_HOME"].startswith(d) and os.environ["HF_TOKEN_PATH"].startswith(d)   # no token file
        assert not os.environ["HF_HUB_CACHE"].startswith(d)                                        # caches stay
    assert os.getcwd() == cwd and os.environ.get("HOME") == home and not os.path.exists(d)
    assert "HF_ALLOW_CODE_EVAL" not in os.environ and os.environ["HF_TOKEN"] == "x"
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
    with pytest.raises(ct.TaskSkipped, match="root"):
        with ct.code_sandbox():
            pass
    assert "HF_ALLOW_CODE_EVAL" not in os.environ


def test_two_code_tasks_in_a_row_each_get_working_process_sockets():
    """The harness's code metric starts a multiprocessing manager; its socket folder is made under TMPDIR on first
    use and remembered. Each sandbox must get its own, or the second code task finds the first one's deleted."""
    import multiprocessing

    from evaluation import compare_tier as ct

    seen = []
    for _ in range(2):
        with ct.code_sandbox() as d:
            with multiprocessing.Manager() as m:
                box = m.list()
                box.append(1)
                assert list(box) == [1]
            seen.append(multiprocessing.util.get_temp_dir())
            assert os.path.realpath(seen[-1]).startswith(os.path.realpath(d))
    assert seen[0] != seen[1]
    with multiprocessing.Manager() as m:                      # and outside a sandbox it still works
        assert list(m.list([2])) == [2]


def test_batch_setting_follows_the_harness_constructor():
    from evaluation.compare_tier import set_batch

    class LM:
        pass

    lm = LM()
    set_batch(lm, "auto:4")
    assert (lm.batch_size_per_gpu, lm.batch_schedule, lm.batch_sizes) == ("auto", 4.0, {})
    set_batch(lm, "auto")
    assert (lm.batch_size_per_gpu, lm.batch_schedule) == ("auto", 1)
    set_batch(lm, "16")
    assert lm.batch_size_per_gpu == 16


def test_metric_value_pools_a_group_by_size():
    from evaluation.compare_tier import metric_value

    res = {"results": {"g": {"alias": "g"}, "a": {"acc,none": 0.5, "acc_stderr,none": 0.05},
                       "b": {"acc,none": 1.0, "acc_stderr,none": 0.0}},
           "n-samples": {"a": {"effective": 100}, "b": {"effective": 300}}}
    val, se, n = metric_value(res, "g", "acc,none")
    assert n == 400 and abs(val - 0.875) < 1e-9 and abs(se - 0.05 * 100 / 400) < 1e-9
    val, se, n = metric_value({"results": {"t": {"acc,none": 0.25}}, "n-samples": {"t": {"effective": 100}}},
                              "t", "acc,none")
    assert abs(se - (0.25 * 0.75 / 100) ** 0.5) < 1e-9
    assert metric_value(res, "g", "f1,none")[0] is None


# ------------------------------------------------------------------------------------------------ list, store, table
def test_reference_list_is_valid_and_ours_come_first():
    from evaluation import reference_models as rm

    models = rm.load_models()
    names = list(models)
    assert models[names[0]].get("ours") and "qwen3-0.6b-base" in names and "gemma-3-270m" in names
    for m in models.values():
        assert m["precision"] in ("bfloat16", "float32", "float16") and m["context"] > 0 and m["licence"]
        for p in m["published"]:
            assert p["source"] and p["read"] and isinstance(p["value"], (int, float)) and p["shots"] >= 0
    assert models["pythia-160m"]["precision"] == "float32" and models["gemma-3-270m"]["gated"]
    with pytest.raises(KeyError):
        rm.get_model("no-such-model")
    with pytest.raises(rm.ModelSkipped, match="transformers"):       # this environment runs transformers 4.x
        rm.check_env(models["qwen3.5-0.8b-base"])
    with pytest.raises(rm.ModelSkipped, match="--checkpoint"):
        rm.build_lm(models[names[0]])


def test_results_store_replaces_a_row_with_the_same_key(tmp_path):
    from evaluation import results_store as rs

    store = tmp_path / "a" / "results.csv"
    row = {"model": "m", "task": "mmlu", "shots": 5, "limit": "", "metric": "acc,none", "value": 30.0, "stderr": 0.4,
           "note": "has, a comma"}
    rs.upsert(store, [row, {**row, "task": "bbh", "value": 10.0}])
    rs.upsert(store, [{**row, "value": 31.5}, {**row, "limit": 20, "value": 40.0}])
    got = rs.load(store)
    assert len(got) == 3 and store.read_text().splitlines()[0].split(",") == rs.FIELDS
    by = {(r["task"], r["limit"]): r for r in got}
    assert rs.number(by[("mmlu", "")]["value"]) == 31.5 and by[("mmlu", "")]["note"] == "has, a comma"
    assert rs.number(by[("mmlu", "20")]["value"]) == 40.0 and rs.number("") is None


def test_a_resumed_run_replaces_its_smaller_subsample(tmp_path):
    from evaluation import compare_table as tb, results_store as rs

    store = tmp_path / "results.csv"
    row = {"model": "m", "task": "longbench2_under_32k", "shots": 0, "metric": "acc,none", "minutes": 5}
    rs.upsert(store, [{**row, "limit": 40, "n": 40, "value": 30.0}], supersede=True)
    rs.upsert(store, [{**row, "limit": 90, "n": 90, "value": 31.0}], supersede=True)
    assert [r["limit"] for r in rs.load(store)] == ["90"]
    rs.upsert(store, [{**row, "limit": "", "n": 124, "value": 32.0},
                      {**row, "task": "longbench2", "limit": "", "n": 503, "value": 33.0, "minutes": ""}],
              supersede=True)
    got = rs.load(store)
    assert [(r["task"], r["limit"], r["n"]) for r in got] == [("longbench2_under_32k", "", "124"),
                                                              ("longbench2", "", "503")]
    # without supersede (two tier runs at different limits) both stay, and the table shows the larger subsample
    rs.upsert(store, [{**row, "task": "mmlu", "shots": 5, "limit": 20, "n": 1140, "value": 20.0, "stderr": 1.0},
                      {**row, "task": "mmlu", "shots": 5, "limit": 200, "n": 9000, "value": 26.0, "stderr": 0.5}])
    rows = rs.load(store)
    assert len(rows) == 4
    best = tb._measured(rows, include_limited=True)[("m", "mmlu", 5)]
    assert best["limit"] == "200"
    assert "| m | 15 |" in tb.cost_table(rows)               # 5 (bucket) + 5 + 5 (two mmlu runs); the total row not
    rs.upsert(store, [{**row, "task": "ruler_16k", "date": "2026-11-29", "minutes": 40}])     # an earlier campaign
    rows = rs.load(store)
    assert "| m | 55 |" in tb.cost_table(rows) and "| m | 40 |" in tb.cost_table(rows, since="2026-11-01")
    assert tb.cost_table(rows, since="2026-12-01").startswith("No timings")        # the undated rows count as old


def _rows():
    base = {"limit": "", "protocol": "p", "metric": "acc,none", "harness": "lm-eval 0.4.11", "precision": "bfloat16",
            "date": "2026-12-22", "note": "", "n": 1000, "guess": 25.0}
    return [
        {**base, "model": "qwen3-0.6b-base", "task": "mmlu", "shots": 5, "value": 52.0, "stderr": 0.4, "minutes": 12},
        {**base, "model": "concept-tree-140m-66.1bt", "task": "mmlu", "shots": 5, "value": 26.1, "stderr": 0.4,
         "minutes": 9},
        {**base, "model": "qwen3-0.6b-base", "task": "gsm8k", "shots": 4, "value": 40.0, "stderr": 1.3, "minutes": 20},
        {**base, "model": "concept-tree-140m-66.1bt", "task": "gsm8k", "shots": 8, "value": 1.5, "stderr": 0.3,
         "minutes": 30, "limit": 50},
        {**base, "model": "concept-tree-140m-66.1bt", "task": "gsm8k (last number)", "shots": 8, "value": 2.5,
         "stderr": 0.4, "minutes": ""},
        {**base, "model": "qwen3-0.6b-base", "task": "gsm8k (last number)", "shots": 4, "value": 58.9, "stderr": 1.3,
         "minutes": ""},
        {**base, "model": "qwen3-0.6b-base", "task": "bbh (harness, space kept)", "shots": 3, "value": 0.0,
         "stderr": 0.0, "minutes": ""},
    ]


def test_table_puts_ours_first_with_published_numbers_in_brackets(tmp_path):
    from evaluation import compare_table as tb, reference_models as rm, results_store as rs

    store = tmp_path / "results.csv"
    rs.upsert(store, _rows())
    rows, models = rs.load(store), rm.load_models()
    text = tb.comparison_table(rows, models, include_limited=True)
    head = text.splitlines()[0]
    assert head.startswith("| Measure | Shots | Guess | **concept-tree-140m-66.1bt** · 141.5M | qwen3-0.6b-base")
    mmlu = next(x for x in text.splitlines() if x.startswith("| School and university subjects (MMLU) | 5 | 25 |"))
    assert "26.1 ± 0.4" in mmlu and "52.0 ± 0.4 (52.81; 52.4†)" in mmlu
    assert any("| Grade-school maths (GSM8K) | 4 | 0 |" in x and "40.0 ± 1.3 (59.59)" in x for x in text.splitlines())
    assert "1.5 ± 0.3 ᴸ" in text and "subsample" in text and "arXiv" in text       # the published numbers' source
    # a second reading of the same replies is its own row, right under the main one; the harness's broken one is not
    lines = text.splitlines()
    i = next(n for n, x in enumerate(lines) if x.startswith("| Grade-school maths (GSM8K) | 4 | 0 |"))
    assert lines[i + 1].startswith("| Grade-school maths (GSM8K), read as: last number | 4 | 0 |") \
        and "58.9 ± 1.3" in lines[i + 1] and "(59.59)" not in lines[i + 1]
    assert "space kept" not in text
    assert "1.5 ± 0.3" not in tb.comparison_table(rows, models)                     # a subsample is opt-in
    rep = tb.reproduction_table(rows, models)
    line = next(x for x in rep.splitlines() if x.startswith("| qwen3-0.6b-base | Grade-school maths (GSM8K) | 4 |"))
    assert "| -19.6 | -15.1 |" in line and line.rstrip().endswith("| gap; within 2 SE read as: last number (58.9 ± 1.3) |")
    assert any("MMLU" in x and "within 2 SE" in x for x in rep.splitlines())
    assert "have no measurement under the same protocol" in rep
    cost = tb.cost_table(rows)
    assert "| qwen3-0.6b-base | 32 |" in cost and "gsm8k@4 20" in cost and "gsm8k (first 50) 30" in cost


def test_table_ingests_finished_task_files(tmp_path):
    from evaluation import compare_table as tb, results_store as rs

    run = tmp_path / "run" / "m"
    run.mkdir(parents=True)
    (run / "mmlu.json").write_text(json.dumps({"harness_task": "mmlu", "rows": _rows()[:1]}))
    (run / "other.json").write_text(json.dumps({"something": "else"}))
    (run / "broken.json").write_text("{")
    store = tmp_path / "results.csv"
    assert tb.ingest(store, [str(tmp_path / "run")]) == 1 and len(rs.load(store)) == 1
    assert tb.main(["--store", str(store), "--out", str(tmp_path / "t.md")]) == 0
    assert "## Reproduced against published" in (tmp_path / "t.md").read_text()


def test_ingest_adds_a_second_reading_from_the_stored_harness_results(tmp_path):
    """A HellaSwag file written before the length-normalised reading was added gets that row at ingest."""
    from evaluation import compare_table as tb, results_store as rs

    row = {"model": "gemma-3-270m", "task": "hellaswag", "shots": 10, "limit": "", "protocol": "p", "metric": "acc,none",
           "value": 34.44, "stderr": 0.47, "n": 10042, "guess": 25.0, "harness": "lm-eval 0.4.11",
           "precision": "bfloat16", "date": "2026-12-22", "minutes": 13.7, "note": ""}
    folder = tmp_path / "runs" / "gemma-3-270m"
    folder.mkdir(parents=True)
    (folder / "hellaswag@10.json").write_text(json.dumps({
        "task": "hellaswag", "harness_task": "hellaswag", "rows": [row], "n_samples": {"hellaswag": {"effective": 10042}},
        "results": {"hellaswag": {"acc,none": 0.3444, "acc_stderr,none": 0.0047, "acc_norm,none": 0.4183,
                                  "acc_norm_stderr,none": 0.0049}}}))
    store = tmp_path / "s.csv"
    assert tb.ingest(store, [str(tmp_path / "runs")]) == 2
    got = {r["task"]: r for r in rs.load(store)}
    norm = got["hellaswag (length-normalised)"]
    assert (norm["value"], norm["stderr"], norm["n"], norm["shots"], norm["minutes"]) == ("41.83", "0.49", "10042", "10", "")
    text = tb.reproduction_table(rs.load(store), __import__("evaluation.reference_models", fromlist=["x"]).load_models())
    line = next(x for x in text.splitlines() if "HellaSwag" in x and "| 10 |" in x)
    assert "gap; within 2 SE read as: length-normalised (41.8 ± 0.5)" in line
    # a second reading that is nearer but still outside two standard errors is named with its distance
    (folder / "hellaswag@10.json").write_text(json.dumps({
        "task": "hellaswag", "harness_task": "hellaswag", "rows": [row], "n_samples": {"hellaswag": {"effective": 10042}},
        "results": {"hellaswag": {"acc,none": 0.3444, "acc_stderr,none": 0.0047, "acc_norm,none": 0.4250,
                                  "acc_norm_stderr,none": 0.0049}}}))
    store2 = tmp_path / "s2.csv"
    tb.ingest(store2, [str(tmp_path / "runs")])
    text = tb.reproduction_table(rs.load(store2), __import__("evaluation.reference_models", fromlist=["x"]).load_models())
    line = next(x for x in text.splitlines() if "HellaSwag" in x and "| 10 |" in x)
    assert "gap; nearer read as: length-normalised (42.5 ± 0.5, +3.3 SE)" in line


def test_ruler_files_become_one_row_per_length(tmp_path):
    from evaluation import compare_table as tb

    tasks = [f"t{i}" for i in range(13)]
    a = {"suite": "ruler", "limit": 100, "seconds": 600.0,
         "results": {"65536": {t: {"65536,none": 0.5} for t in tasks[:6]}}, "mean": {"65536": 0.5}}
    b = {"suite": "ruler", "limit": 100, "seconds": 300.0,
         "results": {"65536": {t: {"65536,none": 1.0} for t in tasks[6:]}}, "mean": {"65536": 1.0}}
    (tmp_path / "a.json").write_text(json.dumps(a))
    (tmp_path / "b.json").write_text(json.dumps(b))
    rows = tb.ruler_rows("m", "bfloat16", [tmp_path / "a.json", tmp_path / "b.json"], harness="lm-eval 0.4.11")
    (row,) = rows
    assert row["task"] == "ruler_64k" and abs(row["value"] - 100 * (6 * 0.5 + 7 * 1.0) / 13) < 1e-3
    assert row["n"] == 1300 and row["minutes"] == 15.0 and row["limit"] == ""
    (part,) = tb.ruler_rows("m", "bfloat16", [tmp_path / "a.json"], harness="lm-eval 0.4.11")
    assert part["limit"] == 600 and "6 of 13 tasks" in part["note"]


# ------------------------------------------------------------------------------------------------ long documents
def test_keep_end_is_the_harness_cut_with_the_start_token_kept():
    from evaluation.lm_eval_tail import keep_end

    ctx, cont = list(range(1, 11)), [99]
    assert keep_end(ctx, cont, 20) == (ctx, 0)
    kept, dropped = keep_end(ctx, cont, 6)                     # the harness: (ctx + cont)[-(6 + 1):][:-1]
    assert kept + cont == (ctx + cont)[-7:] and dropped == 4
    kept, dropped = keep_end(ctx, cont, 6, keep_first=True)
    assert kept == [1, 6, 7, 8, 9, 10] and dropped == 4
    assert keep_end(ctx, [98, 99], 6, keep_first=True)[0] == [1, 7, 8, 9, 10]
    with pytest.raises(ValueError):
        keep_end(ctx, [1] * 8, 6)


def _requests(pairs):
    from lm_eval.api.instance import Instance

    return [Instance(request_type="loglikelihood", doc={}, arguments=p, idx=i) for i, p in enumerate(pairs)]


PAIRS = [("the cat sat on the mat\n\nthe dog ran far hello world\nfoo bar a b c", " d"),
         ("the cat sat on the mat\n\nthe dog ran far hello world\nfoo bar a b c", " e"),
         ("hello world", " foo bar"), ("the dog", " ran"), ("a b c d e f g h the cat sat on mat dog ran far", " hello")]


def test_tail_scoring_equals_the_adapter_on_our_model(tmp_path):
    import evaluation.lm_eval_perceiver_ar as adapter
    from evaluation.lm_eval_tail import perceiver_tail_class

    ck, _, _ = _save_checkpoint(tmp_path)
    ref = adapter.PerceiverARLMEval(pretrained=str(ck), device="cpu", batch_size=1, max_length=64)
    lm = perceiver_tail_class()(pretrained=str(ck), device="cpu", batch_size=1, max_length=1 << 30)
    for ctx, cont in PAIRS:                                    # one tokenisation per prompt gives the harness's tokens
        assert lm._encode_pair(ctx, cont) == ref._encode_pair(ctx, cont)
    want, got = ref.loglikelihood(_requests(PAIRS)), lm.loglikelihood(_requests(PAIRS))
    for (a, ga), (b, gb) in zip(want, got):
        assert abs(a - b) < 1e-4 and ga == gb
    rec = lm.texts[hash(PAIRS[0][0])]
    assert rec["tokens"] == rec["read"] == 18 and rec["cut"] == 0 and rec["seconds"] is not None
    assert lm._model_call(torch.tensor([[4, 5, 6, 7, 8]])).shape == (1, 5, 97)          # at most the last 16 positions
    assert lm._model_call(torch.arange(4, 24)[None]).shape == (1, 16, 97)
    with pytest.raises(ValueError, match="one causal text at a time"):
        lm._model_call(torch.tensor([[4, 5], [6, 7]]))
    with pytest.raises(ValueError, match="reads the last 16 positions"):
        lm.loglikelihood(_requests([("the cat", " " + " ".join(WORDS[:17]))]))


def _tiny_hub_model(tmp_path, positions=64):
    from transformers import GPT2Config, GPT2LMHeadModel

    ck, _, tok = _save_checkpoint(tmp_path)
    torch.manual_seed(0)
    folder = tmp_path / "gpt2"
    GPT2LMHeadModel(GPT2Config(vocab_size=97, n_positions=positions, n_embd=16, n_layer=2, n_head=2,
                               bos_token_id=1, eos_token_id=2)).save_pretrained(folder)
    tok.save_pretrained(folder)
    return folder


def test_tail_scoring_equals_the_stock_class_on_a_hub_model_and_records_the_cut(tmp_path):
    from lm_eval.models.huggingface import HFLM

    from evaluation.lm_eval_tail import HFTailLM

    folder = _tiny_hub_model(tmp_path)
    ref = HFLM(pretrained=str(folder), device="cpu", batch_size=1, max_length=64, dtype="float32")
    lm = HFTailLM(pretrained=str(folder), device="cpu", batch_size=1, max_length=64, dtype="float32")
    assert lm.check_tail() < 1e-4
    for (a, ga), (b, gb) in zip(ref.loglikelihood(_requests(PAIRS)), lm.loglikelihood(_requests(PAIRS))):
        assert abs(a - b) < 1e-4 and ga == gb
    # a window of 8 tokens: both keep the end of the prompt, and the record says what was cut
    ref8 = HFLM(pretrained=str(folder), device="cpu", batch_size=1, max_length=8, dtype="float32")
    lm8 = HFTailLM(pretrained=str(folder), device="cpu", batch_size=1, max_length=8, dtype="float32")
    (a, _), (b, _) = ref8.loglikelihood(_requests(PAIRS[:1]))[0], lm8.loglikelihood(_requests(PAIRS[:1]))[0]
    assert abs(a - b) < 1e-4
    rec = lm8.texts[hash(PAIRS[0][0])]
    assert (rec["tokens"], rec["read"], rec["cut"]) == (18, 9, 9)


def test_tail_scoring_keeps_what_the_model_does_after_its_output_layer(tmp_path):
    """A model that caps its scores after the output layer (as Gemma does) is scored through its own forward: only
    the layer's input is cut, the cap stays the model's code."""
    from evaluation.lm_eval_tail import HFTailLM

    lm = HFTailLM(pretrained=str(_tiny_hub_model(tmp_path)), device="cpu", batch_size=1, max_length=64,
                  dtype="float32")
    inner = lm.model.forward

    def capped(*a, **k):
        out = inner(*a, **k)
        out.logits = torch.tanh(out.logits / 2.0) * 2.0
        return out

    lm.model.forward = capped
    assert lm.check_tail() < 1e-4
    ids = torch.randint(5, 90, (1, 40), generator=torch.Generator().manual_seed(1))
    got = lm._tail_logits(ids)
    assert got.shape == (1, lm.tail, 97) and float(got.abs().max()) <= 2.0
    assert torch.allclose(got, capped(input_ids=ids).logits[:, -lm.tail:], atol=1e-5)
    assert not lm.model.get_output_embeddings()._forward_pre_hooks          # the hook is gone after each call


def test_a_model_whose_scores_change_with_the_cut_is_refused(tmp_path):
    from evaluation.lm_eval_tail import HFTailLM

    lm = HFTailLM(pretrained=str(_tiny_hub_model(tmp_path)), device="cpu", batch_size=1, max_length=64,
                  dtype="float32")
    inner = lm.model.forward

    def mixing(*a, **k):                       # the scores depend on how many positions the output layer saw
        out = inner(*a, **k)
        out.logits = out.logits + out.logits.shape[1] * torch.arange(97.0) / 97
        return out

    lm.model.forward = mixing
    with pytest.raises(NotImplementedError, match="differs from this model's own forward"):
        lm.check_tail()
    tied = HFTailLM(pretrained=str(_tiny_hub_model(tmp_path)), device="cpu", batch_size=1, max_length=64,
                    dtype="float32")
    tied.model.get_output_embeddings = tied.model.get_input_embeddings     # no output layer of its own
    with pytest.raises(NotImplementedError, match="module of its own"):
        tied.check_tail()


def test_our_long_read_streams_past_one_forward_and_puts_the_model_back():
    from evaluation.lm_eval_tail import perceiver_tail_class
    from tests.test_concept_tree import SPARSE, TREE, _ids, _model

    m = _model(warm=True, **{**TREE, **SPARSE})
    cls = perceiver_tail_class()
    lm = cls.__new__(cls)
    lm._model = m
    ids = _ids(S=592, B=1)
    reader = m.layers[m.config.global_layer_index].attn
    w0 = reader.q_norm.weight.detach().clone()
    with torch.no_grad():
        ref = m.hidden_states(ids)[:, -8:]
        lm.one_forward, lm.window, lm.overlap, lm.scale_ref, lm.carry, lm.list_from = 128, 128, 64, 10 ** 9, 0, 10 ** 9
        got = lm._states(ids, 8)                               # 592 tokens > 128: window by window, scale 1, no carry
        assert got.shape == ref.shape and float((got - ref).abs().max()) < 2e-4
        lm.scale_ref, lm.carry = 128, 4                        # the two switches on: other states, the model restored
        other = lm._states(ids, 8)
        assert other.shape == ref.shape and torch.isfinite(other).all()
        assert torch.equal(reader.q_norm.weight, w0) and not reader.tree.get("carry")
        lm.one_forward = 1024                                  # short enough: one forward, the same states
        assert float((lm._states(ids, 8) - ref).abs().max()) < 1e-6


def _fake_longbench(tmp_path):
    d = tmp_path / "lb"
    d.mkdir()
    data = d / "lb.jsonl"
    docs = []
    for i in range(8):
        words = [WORDS[(i * 3 + j) % len(WORDS)] for j in range(6 + 9 * i)]
        docs.append({"_id": f"doc{i}", "context": " ".join(words), "question": "the cat", "answer": "abcd"[i % 4],
                     "difficulty": "easy", "length": "short", "domain": "x"})
    data.write_text("\n".join(json.dumps(x) for x in reversed(docs)) + "\n")    # not in order of length
    (d / "fake_lb.yaml").write_text(
        f"task: fake_lb\ndataset_path: json\ndataset_kwargs:\n  data_files:\n    train: {data}\n"
        "test_split: train\noutput_type: multiple_choice\n"
        "doc_to_text: \"{{context}}\\n\\n{{question}}\\nAnswer:\"\ndoc_to_choice: [\"a\", \"b\", \"c\", \"d\"]\n"
        "doc_to_target: answer\nmetric_list:\n  - metric: acc\n    aggregation: mean\n    higher_is_better: true\n")
    return d, docs


def test_longbench_runner_asks_for_room_for_every_text_length(monkeypatch, capsys):
    """Our models keep one compiled attention per text length, 128 at most by default; the runner raises that before
    the model is built (the 129th length of a process otherwise falls back to a path that cannot fit)."""
    from evaluation import run_longbench2 as lb

    monkeypatch.delenv("MC_DYNAMO_CACHE_LIMIT", raising=False)
    monkeypatch.setattr(lb, "leaf_tasks", lambda *a, **k: {})
    assert lb.main(["--model", "smollm2-135m", "--count"]) == 0
    import os

    assert int(os.environ["MC_DYNAMO_CACHE_LIMIT"]) == lb.COMPILED_LENGTHS >= 503
    monkeypatch.setenv("MC_DYNAMO_CACHE_LIMIT", "9000")                     # a value set by the caller stays
    assert lb.main(["--model", "smollm2-135m", "--count"]) == 0 and os.environ["MC_DYNAMO_CACHE_LIMIT"] == "9000"


def test_longbench_runner_buckets_resumes_and_writes_rows(tmp_path, monkeypatch):
    from lm_eval.tasks import TaskManager

    from evaluation import results_store, run_longbench2 as lb
    from evaluation.lm_eval_tail import perceiver_tail_class

    assert [lb.bucket_of(int(c * 4.2) + 1) for c in (10, 31_999, 32_000, 127_999, 128_000, 600_000, 1_500_000,
                                                      2_000_000)] == \
        ["under_32k", "under_32k", "32k_128k", "32k_128k", "128k_512k", "512k_1m", "1m_2m", "over_2m"]
    # tiny buckets for tiny texts: under 20 estimated tokens, 20 to 40, 40 and more
    monkeypatch.setattr(lb, "BUCKETS", [("under_32k", 0, 20), ("32k_128k", 20, 40), ("128k_512k", 40, None)])
    d, docs = _fake_longbench(tmp_path)
    tm = TaskManager(include_path=str(d), include_defaults=False)
    ck, _, _ = _save_checkpoint(tmp_path)
    lm = perceiver_tail_class()(pretrained=str(ck), device="cpu", batch_size=1, max_length=lb.NO_LIMIT)
    store, out, log = tmp_path / "results.csv", tmp_path / "out", []
    kw = dict(out_dir=out, store=store, window=None, task_manager=tm, group="fake_lb", chunk=2, log=log.append)
    items = lb.list_items(lb.leaf_tasks("fake_lb", tm))
    sizes = {b: sum(it["bucket"] == b for it in items) for b, _, _ in lb.BUCKETS}
    assert sum(sizes.values()) == 8 and all(sizes.values())

    rows = lb.run(lm, "tiny", "float32", buckets=["under_32k", "32k_128k"], limit=3, **kw)   # the 3 shortest texts
    recs = [json.loads(x) for x in (out / "longbench2_items.jsonl").read_text().splitlines()]
    assert len(recs) == 3 and sorted(r["chars"] for r in recs) == sorted(it["chars"] for it in items)[:3]
    by_id = {x["_id"]: x for x in docs}
    for r in recs:                                             # each record is its own document, whole and timed
        assert r["answer"] == by_id[r["id"]]["answer"] and r["pred"] in "abcdABCD" and r["acc"] in (0.0, 1.0)
        assert r["cut"] == 0 and r["tokens"] == r["read"] > 0 and r["seconds"] is not None
        assert r["utc"].endswith("Z") and r.get("code", "x")           # stamped: when, and by which code
    first = {r["task"]: r for r in rows}
    partial = [r for r in rows if r["limit"] != ""]
    assert partial and all("questions scored" in r["note"] for r in partial)
    assert all("the whole text read" in r["protocol"] and r["guess"] == 25.0 and r["shots"] == 0 for r in rows)

    rows = lb.run(lm, "tiny", "float32", buckets=[b for b, _, _ in lb.BUCKETS], **kw)        # the rest, nothing twice
    assert len((out / "longbench2_items.jsonl").read_text().splitlines()) == 8
    assert any("3 done before" in x for x in log)
    by = {r["task"]: r for r in rows}
    assert set(by) == {"longbench2_under_32k", "longbench2_32k_128k", "longbench2_128k_512k", "longbench2"}
    assert by["longbench2"]["n"] == 8 and all(r["limit"] == "" for r in rows)
    assert sum(by[lb.task_key(b)]["n"] for b in sizes) == 8 and first
    assert {r["task"] for r in results_store.load(store)} >= set(by)
    payload = json.loads((out / "longbench2.json").read_text())
    assert payload["harness_task"] == "fake_lb" and payload["items_scored"] == 8
    # a text that fails is recorded and the others are still scored
    calls = {"n": 0}
    import lm_eval

    def flaky(**kw):
        calls["n"] += 1
        if calls["n"] in (1, 2):                              # the chunk of two, then its first text alone
            raise RuntimeError("CUDA out of memory")
        return lm_eval.simple_evaluate(**kw)

    out3 = tmp_path / "out3"
    rows3 = lb.run(lm, "tiny", "float32", buckets=["under_32k"], limit=2, evaluate=flaky,
                   **{**kw, "out_dir": out3, "store": None})
    assert len((out3 / "longbench2_items.jsonl").read_text().splitlines()) == 1
    bad = [json.loads(x) for x in (out3 / "longbench2_failed.jsonl").read_text().splitlines()]
    assert len(bad) == 1 and "out of memory" in bad[0]["error"] and rows3 and rows3[0]["n"] == 1
    # a time budget that is already used starts nothing
    lm2_out = tmp_path / "out2"
    lb.run(lm, "tiny", "float32", buckets=["under_32k"], budget_min=-1, **{**kw, "out_dir": lm2_out, "store": None})
    assert not (lm2_out / "longbench2_items.jsonl").exists()
    # the rows can be rebuilt from the saved items with no model, and stay what they were
    again = lb.run(None, "tiny", "float32", buckets=[], **kw)
    assert [(r["task"], r["n"], r["value"], r["date"], r["note"]) for r in again] == \
        [(r["task"], r["n"], r["value"], r["date"], r["note"]) for r in rows]


def test_longbench_rows_are_dated_by_their_texts_and_name_their_code():
    """A row is dated by its texts, not by the run that rewrote it (on 2026-12-23 a run for one bucket re-dated two
    complete buckets scored the day before), and its note names the code versions the texts were read on."""
    from datetime import datetime, timezone

    from evaluation import run_longbench2 as lb

    items = [{"task": "t", "index": i, "bucket": b} for i, b in enumerate(["under_32k"] * 2 + ["32k_128k"] * 2)]

    def rec(i, **kw):
        return {"task": "t", "index": i, "acc": 1.0, "seconds": 6.0, **kw}

    done = {("t", 0): rec(0), ("t", 1): rec(1),                        # scored before items were stamped
            ("t", 2): rec(2, utc="2026-12-23T10:06:52Z", code="b35afbfc")}
    kept = {"longbench2_under_32k": {"n": 2, "date": "2026-12-22"}}
    rows = {r["task"]: r for r in lb.bucket_rows("m", "bfloat16", "h", items, done, None, kept)}
    assert set(rows) == {"longbench2_under_32k", "longbench2_32k_128k"}          # no row for the whole set yet
    assert rows["longbench2_under_32k"]["date"] == "2026-12-22" and rows["longbench2_under_32k"]["note"] == ""
    part = rows["longbench2_32k_128k"]
    assert (part["date"], part["limit"], part["note"]) == ("2026-12-23", 1, "1 of 2 questions scored; code b35afbfc")
    # finished later on another code version: dated by the latest text, both versions in the note
    done[("t", 3)] = rec(3, utc="2026-12-24T08:00:00Z", code="28c22295")
    rows = {r["task"]: r for r in lb.bucket_rows("m", "bfloat16", "h", items, done, None, kept)}
    assert (rows["longbench2_32k_128k"]["date"], rows["longbench2_32k_128k"]["note"]) == \
        ("2026-12-24", "code 28c22295, b35afbfc")
    assert rows["longbench2"]["date"] == "2026-12-24" and rows["longbench2"]["note"] == \
        "code 28c22295, b35afbfc, unrecorded"
    # unstamped texts whose earlier row had another size (or no earlier row): today's date
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for other in ({"longbench2_under_32k": {"n": 1, "date": "2026-12-22"}}, None):
        got = {r["task"]: r for r in lb.bucket_rows("m", "bfloat16", "h", items, done, None, other)}
        assert got["longbench2_under_32k"]["date"] == today
