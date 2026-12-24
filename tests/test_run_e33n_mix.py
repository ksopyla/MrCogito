"""scripts/run_e33n.py --mix: phase manifests and trainer commands from a built data mix (E38)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from data.bin_token_dataset import load_bin_manifest, write_shard
import pytest

from scripts.run_e33n import SIZES, count, fit, mix_manifests, train_cmd


def _mix(tmp_path, eot=0):
    d = tmp_path / "mix"
    (d / "tokenizer").mkdir(parents=True)
    rng = np.random.default_rng(0)

    def docs(n_docs, length):  # eot starts every document
        out = []
        for _ in range(n_docs):
            out += [eot] + rng.integers(5, 90, length - 1).tolist()
        return out

    for i in range(1, 7):  # web: 6 shards of 640 tokens, short documents
        write_shard(d / f"web_train_{i:06d}.bin", docs(20, 32))
    write_shard(d / "web_val_000000.bin", docs(20, 32))
    for i in range(1, 3):  # books: documents of 200 tokens
        write_shard(d / f"books_train_{i:06d}.bin", docs(8, 200))
    write_shard(d / "books_val_000000.bin", docs(4, 200))
    write_shard(d / "hop_train_000001.bin", docs(10, 64))  # whole rows of 64
    mix = {"name": "t", "tokenizer": "tokenizer", "vocab_size": 100, "eot": eot, "sources": {},
           "phases": {
               "trunk": {"seq_len": 32, "rule": "stream", "seed": 42, "tokens": 2000,
                         "train": [{"name": "web", "weight": 1.0}], "eval": [{"name": "web", "rows": 4}]},
               "decay": {"seq_len": 64, "rule": "doc", "seed": 1042, "tokens": 1000,
                         "train": [{"name": "books", "weight": 0.5}, {"name": "web", "weight": 0.3, "rule": "stream"},
                                   {"name": "hop", "weight": 0.2, "rule": "stream"}],
                         "eval": [{"name": "books", "rows": 2}]},
               "long": {"seq_len": 128, "rule": "doc", "seed": 2042, "tokens": 800,
                        "train": [{"name": "books", "weight": 0.5}, {"name": "web", "weight": 0.5, "rule": "stream"}],
                        "eval": [{"name": "books", "rows": 2}]}}}
    (d / "mix.json").write_text(json.dumps(mix))
    return d


def test_phase_manifests_split_shared_stream_sources(tmp_path):
    d = _mix(tmp_path)
    paths, mix = mix_manifests(d, tmp_path / "run")
    man = {k: json.loads(p.read_text()) for k, p in paths.items()}
    web = {k: [f.split("_")[-1] for s in m["train"] if s["name"] == "web" for f in s["files"]] for k, m in man.items()}
    # long needs 0.5 × 800 × 1.03 = 412 tokens → the last shard (640); decay 0.3 × 1000 × 1.03 = 309 → the one before
    assert web["long"] == ["000006.bin"] and web["decay"] == ["000005.bin"]
    assert web["trunk"] == [f"{i:06d}.bin" for i in range(1, 5)]
    assert not set(web["trunk"]) & set(web["decay"]) and not set(web["decay"]) & set(web["long"])
    books = {k: [s for s in m["train"] if s["name"] == "books"][0]["files"] for k, m in man.items() if k != "trunk"}
    assert books["decay"] == books["long"] and len(books["decay"]) == 2  # long documents are shared
    assert all(m["eot"] == 0 for m in man.values())
    assert [s.get("rule") for s in man["decay"]["train"]] == [None, "stream", "stream"]
    for k, S in (("trunk", 32), ("decay", 64), ("long", 128)):
        train, ev, m = load_bin_manifest(str(paths[k]))
        item = train[0]
        assert item["input_ids"].shape == (S,) and len(train) > 0 and ev is not None and len(ev) > 0
    train, _, _ = load_bin_manifest(str(paths["decay"]))
    assert set(train.rows_per_source) == {"books", "web", "hop"}


def test_train_cmd_takes_tokenizer_tokens_and_rows_from_the_mix(tmp_path):
    d = _mix(tmp_path)
    cmd = train_cmd("dense", "tiny", "decay", data=tmp_path, out=tmp_path / "run", init="X", mix=str(d), fast=True)
    v = lambda flag: cmd[cmd.index(flag) + 1]
    assert v("--tokenizer_name") == str(d / "tokenizer")
    assert v("--max_seq_length") == "64" and v("--use_liger") == "True"
    assert v("--bin_manifest").endswith("manifest_decay.json")
    rows = int(v("--per_device_train_batch_size")) * int(v("--gradient_accumulation_steps"))
    assert int(v("--max_steps")) == max(1, round(1000 / (rows * 64)))  # the mix's 1,000 decay tokens
    assert "--concept_compile" not in cmd  # not a concept arm
    cmd = train_cmd("e37a", "tiny", "trunk", data=tmp_path, out=tmp_path / "run", mix=str(d), fast=True, tokens=640)
    assert cmd[cmd.index("--concept_compile") + 1] == "True" and "--model_compile" not in cmd


def test_lenient_mode_for_small_builds(tmp_path):
    """One web shard for three phases, and a phase source with no row: strict stops, lenient shares and leaves out;
    an evaluation source with no row at the phase's length is always left out."""
    import pytest

    from scripts.run_e33n import mix_supply

    d = _mix(tmp_path)
    for i in range(2, 7):
        (d / f"web_train_{i:06d}.bin").unlink()
    mix = json.loads((d / "mix.json").read_text())
    mix["phases"]["long"]["supply"] = [{"name": "books", "rows_available": 0, "rows_needed": 3},
                                       {"name": "web", "rows_available": 5, "rows_needed": 3}]
    mix["phases"]["long"]["eval_supply"] = [{"name": "books", "rows_available": 0, "rows_needed": 2}]
    mix["phases"]["decay"]["supply"] = [{"name": "books", "rows_available": 12, "rows_needed": 8},
                                        {"name": "web", "rows_available": 10, "rows_needed": 5},
                                        {"name": "hop", "rows_available": 10, "rows_needed": 3}]
    (d / "mix.json").write_text(json.dumps(mix))
    sup = mix_supply(mix)
    assert sup["long"]["empty"] == ["books"] and sup["long"]["eval_empty"] == ["books"]
    assert sup["decay"]["limited_by"] == "books" and sup["decay"]["rows_per_pass"] == 24  # 12 rows at half the weight
    with pytest.raises(ValueError):
        mix_manifests(d, tmp_path / "strict")
    paths, _ = mix_manifests(d, tmp_path / "run", lenient=True)
    man = {k: json.loads(p.read_text()) for k, p in paths.items()}
    assert [s["name"] for s in man["long"]["train"]] == ["web"] and man["long"]["eval"] == []
    assert all(len([s for s in m["train"] if s["name"] == "web"][0]["files"]) == 1 for m in man.values())


def test_leaderboard_size_shares_the_table_and_stays_under_150m(tmp_path):
    """m120t (Tiny-ML leaderboard): the output reuses the input table, and every arm's TOTAL count, the SmolLM2
    vocabulary included, stays under the board's 150M cap."""
    d = _mix(tmp_path)
    cmd = train_cmd("e37a", "m120t", "trunk", data=tmp_path, out=tmp_path / "run", mix=str(d), fast=True)
    v = lambda flag: cmd[cmd.index(flag) + 1]
    assert v("--lm_head_tied") == "true" and v("--intermediate_size") == "2816" and v("--num_hidden_layers") == "9"
    V = SIZES["m120t"]["vocab"]
    for arm in ("e37a", "lsa", "catalogue_reuse_n4", "dense_rope"):
        args, body = fit(arm, "m120t")
        total = count(args, non_embedding=False, vocab=V)
        assert 115e6 < body < total < 150e6, (arm, body, total)
    with pytest.raises(ValueError, match="built data mix"):
        train_cmd("e37a", "m120t", "trunk", data=tmp_path, out=tmp_path / "run")
    mix = json.loads((d / "mix.json").read_text())
    mix["vocab_size"] = 128256
    (d / "mix.json").write_text(json.dumps(mix))
    with pytest.raises(ValueError, match="vocabulary"):
        train_cmd("e37a", "m120t", "trunk", data=tmp_path, out=tmp_path / "run", mix=str(d))


def test_muon_peak_sets_each_phase(tmp_path):
    """--muon_peak: trunk and decay at the peak, the 64k phase at a tenth; the AdamW fallback scales with it."""
    d = _mix(tmp_path)
    v = lambda cmd, flag: float(cmd[cmd.index(flag) + 1])
    kw = dict(data=tmp_path, out=tmp_path / "run", mix=str(d), optimizer="muon", muon_peak=0.01)
    lr0 = SIZES["tiny"]["lr"]
    for phase, f in (("trunk", 1.0), ("decay", 1.0), ("long", 0.1)):
        cmd = train_cmd("e37a", "tiny", phase, init=None if phase == "trunk" else "X", **kw)
        assert abs(v(cmd, "--learning_rate") - 0.01 * f) < 1e-12 and abs(v(cmd, "--muon_adamw_lr") - lr0 * f) < 1e-12
        assert cmd[cmd.index("--optimizer") + 1] == "muon"
    with pytest.raises(ValueError, match="not both"):
        train_cmd("e37a", "tiny", "trunk", lr=0.02, **kw)


def test_cool_phase_reads_the_trunks_rows_with_the_decay_schedule(tmp_path):
    """E42 cool-down: the trunk's manifest and row length, the decay's schedule from the Muon peak, its own folder."""
    d = _mix(tmp_path)
    kw = dict(data=tmp_path, out=tmp_path / "run", mix=str(d), optimizer="muon", muon_peak=0.01)
    cmd = train_cmd("e37a", "tiny", "cool", init="X", tokens=640, **kw)
    v = lambda flag: cmd[cmd.index(flag) + 1]
    assert v("--bin_manifest").endswith("manifest_trunk.json") and v("--max_seq_length") == "32"
    assert v("--lr_scheduler_type") == "warmup_stable_decay" and float(v("--learning_rate")) == 0.01
    assert json.loads(v("--lr_scheduler_kwargs"))["min_lr_ratio"] == 0.1
    assert v("--output_dir") == str(tmp_path / "run" / "cool") and v("--model_name_or_path") == "X"
    trunk = train_cmd("e37a", "tiny", "trunk", **kw)
    assert trunk[trunk.index("--per_device_train_batch_size") + 1] == v("--per_device_train_batch_size")
    with pytest.raises(ValueError, match="--tokens and --init"):
        train_cmd("e37a", "tiny", "cool", init="X", **kw)


def test_second_cool_down_reweights_the_trunks_sources(tmp_path):
    """E42 second cool-down (2026-12-24): new weights over the trunk's own files, its own draw of rows (manifest
    seed), the decay ending at a hundredth, its own folder and manifest; the trunk's manifest is left as it was."""
    d = _mix(tmp_path)
    mix = json.loads((d / "mix.json").read_text())
    mix["phases"]["trunk"]["train"] = [{"name": "web", "weight": 0.8}, {"name": "books", "weight": 0.2}]
    (d / "mix.json").write_text(json.dumps(mix))
    kw = dict(data=tmp_path, out=tmp_path / "run", mix=str(d), optimizer="muon", muon_peak=0.01, init="X", tokens=640)
    cmd = train_cmd("e37a", "tiny", "cool", name="cool6", weights="web=0.4,books=0.6", data_seed=2042,
                    lr_floor=0.01, **kw)
    v = lambda flag: cmd[cmd.index(flag) + 1]
    assert v("--output_dir") == str(tmp_path / "run" / "cool6") and v("--max_seq_length") == "32"
    assert json.loads(v("--lr_scheduler_kwargs"))["min_lr_ratio"] == 0.01 and float(v("--learning_rate")) == 0.01
    assert v("--bin_manifest") == str(tmp_path / "run" / "manifest_cool6.json")
    m = json.loads(Path(v("--bin_manifest")).read_text())
    t = json.loads((tmp_path / "run" / "manifest_trunk.json").read_text())
    assert m["seed"] == 2042 and t["seed"] == 42 and m["eval"] == t["eval"] and m["seq_len"] == t["seq_len"]
    assert {s["name"]: s["weight"] for s in m["train"]} == {"web": 0.4, "books": 0.6}
    assert {s["name"]: s["weight"] for s in t["train"]} == {"web": 0.8, "books": 0.2}
    assert [s["files"] for s in m["train"]] == [s["files"] for s in t["train"]]
    ds, _, _ = load_bin_manifest(v("--bin_manifest"))
    n = ds.rows_per_source
    assert abs(n["books"] / (n["web"] + n["books"]) - 0.6) < 0.02  # rows in proportion to the new weights
    # a weight of 0 leaves a source out; every source must be named once and the weights must sum to 1
    cmd = train_cmd("e37a", "tiny", "cool", name="c2", weights="web=1.0,books=0", **kw)
    m = json.loads(Path(cmd[cmd.index("--bin_manifest") + 1]).read_text())
    assert [s["name"] for s in m["train"]] == ["web"] and m["seed"] == 42
    with pytest.raises(ValueError, match="every source"):
        train_cmd("e37a", "tiny", "cool", weights="web=1.0", **kw)
    with pytest.raises(ValueError, match="every source"):
        train_cmd("e37a", "tiny", "cool", weights="web=0.5,books=0.4,code=0.1", **kw)
    with pytest.raises(ValueError, match="sum to 1"):
        train_cmd("e37a", "tiny", "cool", weights="web=0.5,books=0.4", **kw)
    with pytest.raises(ValueError, match="twice"):
        train_cmd("e37a", "tiny", "cool", weights="web=0.5,web=0.5,books=0", **kw)
    with pytest.raises(ValueError, match="lr_floor"):
        train_cmd("e37a", "tiny", "cool", lr_floor=1.5, **kw)


def test_cool_down_reads_another_phase_of_the_mix(tmp_path):
    """E42a (2026-12-24): a cool-down from the trunk's weights reading another phase of a mix (m21mix_v7's 'mid'):
    that phase's own manifest, sources and row length; --rows_phase is refused on any phase but cool."""
    d = _mix(tmp_path)
    mix = json.loads((d / "mix.json").read_text())
    mix["phases"]["mid"] = {"seq_len": 32, "rule": "stream", "seed": 4242, "tokens": 3000,
                            "train": [{"name": "web", "weight": 0.5}, {"name": "books", "weight": 0.5}],
                            "eval": [{"name": "books", "rows": 2}]}
    (d / "mix.json").write_text(json.dumps(mix))
    kw = dict(data=tmp_path, out=tmp_path / "run", mix=str(d), optimizer="muon", muon_peak=0.01, init="X", tokens=640)
    cmd = train_cmd("e37a", "tiny", "cool", name="pilot_data", rows_phase="mid", lr_floor=0.01, **kw)
    v = lambda flag: cmd[cmd.index(flag) + 1]
    assert v("--bin_manifest").endswith("manifest_mid.json") and v("--max_seq_length") == "32"
    m = json.loads(Path(v("--bin_manifest")).read_text())
    assert m["seed"] == 4242 and {s["name"] for s in m["train"]} == {"web", "books"}
    assert v("--output_dir") == str(tmp_path / "run" / "pilot_data") and v("--model_name_or_path") == "X"
    assert json.loads(v("--lr_scheduler_kwargs"))["min_lr_ratio"] == 0.01
    # with --weights / --data_seed the phase's manifest is copied under the cool-down's own name, as for the trunk's
    cmd = train_cmd("e37a", "tiny", "cool", name="p2", rows_phase="mid", data_seed=7, **kw)
    m = json.loads(Path(cmd[cmd.index("--bin_manifest") + 1]).read_text())
    assert cmd[cmd.index("--bin_manifest") + 1].endswith("manifest_p2.json") and m["seed"] == 7
    with pytest.raises(ValueError, match="rows_phase is for phase cool"):
        train_cmd("e37a", "tiny", "trunk", rows_phase="mid", data=tmp_path, out=tmp_path / "run", mix=str(d))
    with pytest.raises(ValueError, match="no phase 'nope'"):
        train_cmd("e37a", "tiny", "cool", rows_phase="nope", **kw)
