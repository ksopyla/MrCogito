"""Hub releases that load with `from_pretrained` (docs/engineering_specs/hub_from_pretrained_loading.md, 2026-11-18).

`scripts/export_hub_model.py` writes a folder whose flat `modeling_perceiver_ar.py` / `configuration_perceiver_ar.py`
load with `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`; `nn/perceiver_ar_hub.py` is the
🤗 interface inside it (`labels=` scoring, 🤗 `generate` over the cached decoder `nn/incremental.py`).

On the CPU (tiny random models, every run): the export's layout and remote-code imports; the exported model, loaded
with `local_files_only` from the folder, gives the per-token loss of `load_perceiver_ar_for_eval`; 🤗 greedy writes the
tokens of our cached greedy (`IncrementalDecoder.greedy`, the harness geometry) and of 🤗's uncached path; seeded
sampling repeats; beam search with the cache equals beam search without it; a left-padded batch decodes as its rows
alone; the cached row grows past its end; a read the cache does not cover falls back to the uncached loop;
`IncrementalDecoder.reorder` continues as a fresh decoding of the gathered rows.

On CUDA with a real checkpoint (`HUB_EXPORT_CHECKPOINT=<dir>`, e.g. the 150M concept memory on Odra,
`Cache/e38_board/e37a_m120t_final`): the same checks in bf16 on a fixed text (bf16 tolerance for the loss, exact
tokens for 32 greedy tokens), seeded sampling, beam search, and the tokenizer saved in the folder.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

import pytest
import torch

from nn.incremental import IncrementalDecoder
from nn.perceiver_ar_hub import GEN_PAD, PerceiverARCache, PerceiverARForCausalLM
from nn.perceiver_ar_lm import PerceiverARLM
from tests.test_concept_memory import CONCEPT
from tests.test_latent_memory import cfg as base_cfg
from tests.test_lsa_read import DENSE, LSA
from tests.test_note_open import row

ROOT = Path(__file__).resolve().parents[1]
# the 150M concept memory's shape in miniature: concept read, factorised tied head, soft cap, no n-gram tables, one id
# for bos / eos / pad (🤗 pads finished rows with pad, the harness writes eos)
IDS = dict(bos_token_id=0, eos_token_id=0, pad_token_id=0)
ARMS = {
    "concept": dict(CONCEPT, lm_head_tied=True, logit_softcap=30.0, ngram_orders=(), **IDS),
    "dense": dict(DENSE, **IDS),
    "lsa": dict(LSA, logit_softcap=30.0, **IDS),
    # the E41 tree model's read in miniature: the concept read with the tree of summaries over it, followed by
    # descent on the sparse path, the scan with the re-rank (the released tree model's settings, smaller budgets)
    "tree": dict(CONCEPT, concept_tree=True, tree_probes=2, tree_fan=2, tree_sparse=True, tree_follow=2,
                 tree_route="descent", tree_scan=True, tree_rerank=16, lm_head_tied=True, logit_softcap=30.0,
                 ngram_orders=(), **IDS),
    # E42 (the 0.5B): the tree read with the thinking loop over the upper layers (T drawn 1-3 in training, 2 at
    # evaluation) and the trained carry; the deeper stack leaves room for the loop above the memory loop
    "tree_think": dict(CONCEPT, concept_tree=True, tree_probes=2, tree_fan=2, tree_sparse=True, tree_follow=2,
                       tree_route="descent", tree_scan=True, tree_rerank=16, tree_carry=8, lm_head_tied=True,
                       logit_softcap=30.0, ngram_orders=(), stack_layers=6, think_loop_layers=2, think_loop_rounds=3,
                       think_loop_draw="uniform", think_loop_eval_rounds=2, **IDS),
}


def _exporter():
    spec = importlib.util.spec_from_file_location("export_hub_model", ROOT / "scripts" / "export_hub_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny(arm: str, cls=PerceiverARLM, **extra) -> PerceiverARLM:
    torch.manual_seed(3)
    m = cls(base_cfg(**dict(ARMS[arm], **extra))).eval()
    for layer in m.layers:  # warm residuals so every layer shows in the output
        layer.attn.wo.weight.data.normal_(0, 0.2)
        layer.mlp.down.weight.data.normal_(0, 0.2)
    return m


def _prompt(L0: int = 150, B: int = 2) -> torch.Tensor:
    ids = row(L0, B=B)
    ids[ids <= 2] = 5  # no pad / bos / eos (0, 1, 2) in the prompt
    return ids


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """arm → (checkpoint dir, export dir, manifest), each arm exported once."""
    ex = _exporter()
    out = {}
    for arm in ARMS:
        base = tmp_path_factory.mktemp(f"hub_{arm}")
        ckpt = base / "ckpt"
        _tiny(arm).save_pretrained(ckpt)
        man = ex.export(ckpt, base / f"export_{arm}")
        out[arm] = (ckpt, base / f"export_{arm}", man)
    return out


def _load(path, dtype=torch.float32, device="cpu"):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(str(path), trust_remote_code=True, local_files_only=True,
                                                dtype=dtype).to(device).eval()


def _harness_greedy(model, ids, new, eos):
    """Our cached greedy in the harness geometry (`PerceiverARLMEval._model_generate`)."""
    B, L0 = ids.shape
    Lb = -(-(L0 + new) // GEN_PAD) * GEN_PAD
    buf = torch.full((B, Lb), eos, dtype=ids.dtype, device=ids.device)
    buf[:, :L0] = ids
    doc = torch.full((B, Lb), -1, dtype=torch.long, device=ids.device)
    doc[:, :L0] = 0
    return IncrementalDecoder(model).greedy(buf, doc, L0, new, eos=eos)


# ---------------------------------------------------------------------------------------------- the folder
@pytest.mark.parametrize("arm", list(ARMS))
def test_export_folder(exported, arm):
    from transformers.dynamic_module_utils import get_imports

    ckpt, out, man = exported[arm]
    names = {p.name for p in out.iterdir()}
    assert {"config.json", "configuration_perceiver_ar.py", "modeling_perceiver_ar.py", "generation_config.json",
            "model.safetensors", "export_manifest.json"} <= names
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["auto_map"] == {"AutoConfig": "configuration_perceiver_ar.PerceiverARConfig",
                               "AutoModelForCausalLM": "modeling_perceiver_ar.PerceiverARForCausalLM"}
    assert cfg["architectures"] == ["PerceiverARForCausalLM"]
    assert cfg["use_liger"] is False and cfg["tie_word_embeddings"] is False
    assert cfg["tokenizer_name"] == "HuggingFaceTB/SmolLM2-135M"
    assert cfg["attn_backend"] == "sdpa" and cfg["attn_pad_multiple"] == 1
    for f in ("modeling_perceiver_ar.py", "configuration_perceiver_ar.py"):
        req = set(get_imports(str(out / f)))  # what trust_remote_code asks to be installed
        assert {"torch", "transformers"} >= {r for r in req if r not in sys.stdlib_module_names}
    text = (out / "modeling_perceiver_ar.py").read_text()
    assert "\nfrom nn." not in text and "\n    from nn." not in text
    want = {"concept": {"nn/concept_memory.py"}, "lsa": {"nn/lsa_buckets.py"},
            "tree": {"nn/concept_memory.py", "nn/scan_triton.py", "nn/concept_tree.py"},
            "tree_think": {"nn/concept_memory.py", "nn/scan_triton.py", "nn/concept_tree.py"}}.get(arm, set())
    for opt in ("nn/concept_memory.py", "nn/scan_triton.py", "nn/concept_tree.py", "nn/lsa_buckets.py"):
        assert (opt in man["vendored_modules"]) == (opt in want)
    assert ("fast_read" in cfg) == arm.startswith("tree") and cfg.get("fast_read", True) is True  # on by default
    assert man["files"]["model.safetensors"]["sha256"]
    assert man["checkpoint"] == "ckpt"  # no local paths in public files
    assert not any(str(old).startswith("/") for old, _ in man["config_changes"].values())


@pytest.mark.parametrize("arm", ["tree", "concept"])
def test_refresh_code_updates_a_release_without_its_checkpoint(exported, arm, tmp_path):
    """`--refresh_code` on a downloaded release made with older code: the two code files become a fresh export's,
    `config.json` keeps every value it had and gains only the fields it lacked (`fast_read` for a tree model), the
    manifest keeps the earlier source in `code_history` and the hashes of the files it lists, and the weights and
    the card stay as they were. A folder whose config loads other code, or whose weights are not the manifest's, is
    refused before anything is written."""
    import shutil

    ex = _exporter()
    _, out, man0 = exported[arm]
    rel = tmp_path / f"release_{arm}"
    shutil.copytree(out, rel)
    old = (out / "modeling_perceiver_ar.py").read_text() + "\n# older code\n"
    (rel / "modeling_perceiver_ar.py").write_text(old)
    cfg = json.loads((rel / "config.json").read_text())
    cfg.pop("fast_read", None)
    cfg["attn_backend"] = "flex"  # a value the release chose stays
    (rel / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    (rel / "README.md").write_text("the card\n")  # a file the manifest does not list

    man = ex.refresh_code(rel)
    for f in ("modeling_perceiver_ar.py", "configuration_perceiver_ar.py"):
        assert (rel / f).read_text() == (out / f).read_text()
    assert json.loads((rel / "config.json").read_text()) == dict(cfg, **({"fast_read": True} if arm == "tree"
                                                                          else {}))
    assert ("fast_read" in man["config_changes"]) == (arm == "tree")
    assert man["code_history"][-1]["source"] == man0["source"]
    assert man["code_history"][-1]["exported_at"] == man0["exported_at"]
    assert set(man["files"]) == set(man0["files"])
    for name, f in man["files"].items():
        assert f["sha256"] == ex._sha256(rel / name)
    assert man["files"]["model.safetensors"] == man0["files"]["model.safetensors"]
    assert (rel / "README.md").read_text() == "the card\n"
    a, b = _load(rel).state_dict(), _load(out).state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)

    # refused: a config that loads other code, weights that are not the manifest's
    bad = tmp_path / f"other_code_{arm}"
    shutil.copytree(out, bad)
    c = json.loads((bad / "config.json").read_text())
    c["auto_map"]["AutoModelForCausalLM"] = "other_code.Model"
    (bad / "config.json").write_text(json.dumps(c))
    with pytest.raises(SystemExit, match="auto_map"):
        ex.refresh_code(bad)
    bad = tmp_path / f"other_weights_{arm}"
    shutil.copytree(out, bad)
    with open(bad / "model.safetensors", "ab") as f:
        f.write(b"\0")
    with pytest.raises(SystemExit, match="model.safetensors"):
        ex.refresh_code(bad)
    assert (bad / "modeling_perceiver_ar.py").read_text() == (out / "modeling_perceiver_ar.py").read_text()


# SmolLM2's splitting in miniature: digits apart first, then GPT-2's byte-level rules. 🤗 Transformers 5 builds a
# `GPT2Tokenizer` with GPT-2's rules alone, so a blank line before a digit comes out as two newline tokens there
_TOK_TEXT = "Total:\n\n2024 was long.\n\n3 items, 12 rows.\n\nThe end:\n\n7\n"


def _smollm2_like_tokenizer(folder: Path) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import GPT2TokenizerFast

    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)])
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator([_TOK_TEXT] * 20, trainers.BpeTrainer(
        vocab_size=320, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    GPT2TokenizerFast(tokenizer_object=tk, bos_token="<|endoftext|>", eos_token="<|endoftext|>").save_pretrained(folder)


def test_export_writes_the_tokenizer_class_both_transformers_read_alike(tmp_path):
    """A checkpoint saved with `tokenizer_class: GPT2Tokenizer` (SmolLM2's) is exported with
    `PreTrainedTokenizerFast`, the rest of tokenizer_config.json as it was: the folder's tokenizer gives the ids of
    its tokenizer.json (the one training used), under 🤗 Transformers 4 and 5 alike. `--refresh_tokenizer` makes the
    same change in a release exported before it and nothing else (bytes of every other file kept, manifest hash of
    the new file), changes nothing a second time, and refuses a release whose weights are not the manifest's."""
    import shutil

    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    ex = _exporter()
    ckpt = tmp_path / "ckpt"
    _tiny("concept").save_pretrained(ckpt)
    _smollm2_like_tokenizer(ckpt)
    tc0 = json.loads((ckpt / "tokenizer_config.json").read_text())
    assert tc0["tokenizer_class"] == "GPT2Tokenizer"
    out = tmp_path / "export"
    man = ex.export(ckpt, out)
    tc = json.loads((out / "tokenizer_config.json").read_text())
    inputs = ["input_ids", "attention_mask"]  # what GPT2Tokenizer returns; no token_type_ids for the forward
    assert tc == dict(tc0, tokenizer_class="PreTrainedTokenizerFast", model_input_names=inputs)
    want = {"tokenizer_class": ["GPT2Tokenizer", "PreTrainedTokenizerFast"], "model_input_names": [None, inputs]}
    assert man["tokenizer_changes"] == want
    assert man["files"]["tokenizer_config.json"]["sha256"] == ex._sha256(out / "tokenizer_config.json")
    ref = Tokenizer.from_file(str(out / "tokenizer.json")).encode(_TOK_TEXT).ids
    tok = AutoTokenizer.from_pretrained(str(out))
    assert tok(_TOK_TEXT).input_ids == ref
    assert tok.decode(ref) == _TOK_TEXT
    enc = tok(_TOK_TEXT, return_tensors="pt")
    assert list(enc) == list(AutoTokenizer.from_pretrained(str(ckpt))(_TOK_TEXT)) == inputs
    enc["input_ids"] = enc["input_ids"] % 97  # the tiny model's vocabulary; the forward takes every input returned
    with torch.no_grad():
        assert torch.isfinite(_load(out)(**enc, labels=enc["input_ids"]).loss)

    # a release exported before the change: the checkpoint's tokenizer_config.json, the manifest recording it
    rel = tmp_path / "release"
    shutil.copytree(out, rel)
    shutil.copy2(ckpt / "tokenizer_config.json", rel / "tokenizer_config.json")
    old = json.loads((rel / "export_manifest.json").read_text())
    old.pop("tokenizer_changes")
    old["files"]["tokenizer_config.json"] = {"bytes": (rel / "tokenizer_config.json").stat().st_size,
                                             "sha256": ex._sha256(rel / "tokenizer_config.json")}
    (rel / "export_manifest.json").write_text(json.dumps(old, indent=2) + "\n")
    before = {p.name: p.read_bytes() for p in rel.iterdir()}
    man = ex.refresh_tokenizer(rel)
    after = {p.name: p.read_bytes() for p in rel.iterdir()}
    assert {n for n in before if before[n] != after[n]} == {"tokenizer_config.json", "export_manifest.json"}
    assert after["tokenizer_config.json"] == (out / "tokenizer_config.json").read_bytes()
    assert man["tokenizer_changes"] == want
    assert man["files"]["tokenizer_config.json"]["sha256"] == ex._sha256(rel / "tokenizer_config.json")
    assert {k: v for k, v in man.items() if k not in ("tokenizer_changes", "tokenizer_changed_at", "files")} == \
        {k: v for k, v in old.items() if k != "files"}
    ex.refresh_tokenizer(rel)
    assert {p.name: p.read_bytes() for p in rel.iterdir()} == after
    with open(rel / "model.safetensors", "ab") as f:
        f.write(b"\0")
    with pytest.raises(SystemExit, match="model.safetensors"):
        ex.refresh_tokenizer(rel)
    assert (rel / "export_manifest.json").read_bytes() == after["export_manifest.json"]


@pytest.mark.parametrize("arm", ["tree", "tree_think"])
def test_fast_read_off_the_card_is_the_reference(exported, arm):
    """A tree export carries the read's Triton kernels (nn/scan_triton.py in the flat file) behind `fast_read`, on
    by default since 2026-12-26. Where they cannot run (here: no CUDA card), each switch takes the torch read: the
    same logits to the bit as `fast_read=False`, and the module's settings as they were after the forward."""
    from transformers import AutoModelForCausalLM

    _, out, _ = exported[arm]
    ids = _prompt(150, B=2)
    with torch.no_grad():
        off = AutoModelForCausalLM.from_pretrained(str(out), trust_remote_code=True, local_files_only=True,
                                                   dtype=torch.float32, fast_read=False).eval()
        assert off.config.fast_read is False
        ref = off(ids).logits
        fast = _load(out)
        assert fast.config.fast_read is True
        mod = sys.modules[type(fast).__module__]
        before = mod.SCAN_KERNEL, mod.READ_THREADS
        assert torch.equal(fast(ids).logits, ref)
        assert (mod.SCAN_KERNEL, mod.READ_THREADS) == before


@pytest.mark.parametrize("arm", list(ARMS))
def test_loads_from_the_folder_alone(exported, arm):
    ckpt, out, _ = exported[arm]
    model = _load(out)
    assert type(model).__name__ == "PerceiverARForCausalLM"
    assert type(model).__module__.startswith("transformers_modules.")  # the folder's code, not the repo's nn/
    ref = PerceiverARLM.from_pretrained(ckpt).eval()
    a, b = model.state_dict(), ref.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------------------------------------- scoring
@pytest.mark.parametrize("arm", list(ARMS))
def test_same_per_token_loss_as_the_eval_loader(exported, arm):
    from evaluation.lm_eval_perceiver_ar import load_perceiver_ar_for_eval

    ckpt, out, _ = exported[arm]
    model = _load(out)
    ref = load_perceiver_ar_for_eval(str(ckpt), device="cpu", dtype=None)
    ids = _prompt(96, B=2)
    with torch.no_grad():
        got = model(input_ids=ids, labels=ids)
        _, per, valid = ref(input_ids=ids, labels=ids, return_per_token_loss=True)
        mine = torch.nn.functional.cross_entropy(got.logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
    torch.testing.assert_close(mine, per, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got.loss, per.sum() / valid.sum(), atol=1e-6, rtol=1e-6)
    # padding: a left-padded row scores its tokens as the unpadded row does (exactly for full attention; the LSA and
    # concept reads cut the row into blocks at fixed positions, so padding moves the block ends a little)
    pad = 7
    ids_p = torch.cat([ids.new_zeros((1, pad)), ids[:1, :-pad]], 1)
    mask = torch.ones_like(ids_p)
    mask[:, :pad] = 0
    with torch.no_grad():
        lp = model(input_ids=ids_p, attention_mask=mask, labels=ids_p).loss
        lu = model(input_ids=ids[:1, :-pad], labels=ids[:1, :-pad]).loss
    torch.testing.assert_close(lp, lu, atol=1e-5 if arm == "dense" else 5e-3, rtol=0)


# ---------------------------------------------------------------------------------------------- generation
@pytest.mark.parametrize("arm", list(ARMS))
def test_greedy_matches_our_cached_greedy(exported, arm):
    ckpt, out, _ = exported[arm]
    model = _load(out)
    ref = PerceiverARLM.from_pretrained(ckpt).eval()
    ids = _prompt()
    eos = int(model.config.eos_token_id)
    got = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=32, do_sample=False)
    want = _harness_greedy(ref, ids, 32, eos)
    assert torch.equal(got[:, :want.shape[1]], want)
    plain = model.generate(input_ids=ids, max_new_tokens=32, do_sample=False, use_cache=False)
    assert torch.equal(got, plain)


def test_generate_uses_the_cache(exported, monkeypatch):
    model = _load(exported["concept"][1])
    mod = __import__(type(model).__module__, fromlist=["IncrementalDecoder"])
    calls = {"prefill": 0, "step": 0}
    for name in calls:
        fn = getattr(mod.IncrementalDecoder, name)

        def wrap(*a, _fn=fn, _name=name, **k):
            calls[_name] += 1
            return _fn(*a, **k)

        monkeypatch.setattr(mod.IncrementalDecoder, name, wrap)
    ids = _prompt(B=1)
    model.generate(input_ids=ids, max_new_tokens=10, min_new_tokens=10, do_sample=False)
    assert calls == {"prefill": 1, "step": 9}


@pytest.mark.parametrize("arm", ["concept", "dense"])
def test_seeded_sampling_repeats(exported, arm):
    model = _load(exported[arm][1])
    ids = _prompt()
    kw = dict(max_new_tokens=20, min_new_tokens=20, do_sample=True, temperature=0.7, top_p=0.9,
              repetition_penalty=1.1)
    torch.manual_seed(0)
    a = model.generate(input_ids=ids, **kw)
    torch.manual_seed(0)
    b = model.generate(input_ids=ids, **kw)
    torch.manual_seed(1)
    c = model.generate(input_ids=ids, **kw)
    assert torch.equal(a, b) and a.shape == (2, 170)
    assert not torch.equal(a, c)
    assert int(a.max()) < model.config.vocab_size


@pytest.mark.parametrize("arm", list(ARMS))
def test_beam_search_cached_equals_uncached(exported, arm):
    model = _load(exported[arm][1])
    ids = _prompt()
    kw = dict(max_new_tokens=12, num_beams=3, do_sample=False, num_return_sequences=2)
    a = model.generate(input_ids=ids, **kw)
    b = model.generate(input_ids=ids, use_cache=False, **kw)
    assert a.shape == (4, 162) and torch.equal(a, b)


@pytest.mark.parametrize("arm", ["concept", "lsa"])
def test_left_padded_batch_decodes_as_its_rows(exported, arm):
    model = _load(exported[arm][1])
    long, short = _prompt(150, B=1), _prompt(131, B=1)
    pad = long.shape[1] - short.shape[1]
    ids = torch.cat([long, torch.cat([short.new_zeros((1, pad)), short], 1)])
    mask = torch.ones_like(ids)
    mask[1, :pad] = 0
    kw = dict(max_new_tokens=16, min_new_tokens=16, do_sample=False)
    both = model.generate(input_ids=ids, attention_mask=mask, **kw)
    alone = [model.generate(input_ids=x, **kw) for x in (long, short)]
    assert torch.equal(both[0, 150:], alone[0][0, 150:])
    assert torch.equal(both[1, 150:], alone[1][0, 131:])


@pytest.mark.parametrize("arm", ["concept", "lsa"])
def test_row_grows_past_its_end(exported, arm):
    """A cache with one free slot after the prompt (the row ends at 256) re-prefills when the answer reaches the end;
    the tokens are the uncached path's."""
    model = _load(exported[arm][1])
    ids = _prompt(200, B=1)
    kw = dict(max_new_tokens=80, min_new_tokens=80, do_sample=False)
    cache = sys.modules[type(model).__module__].PerceiverARCache(headroom=1)  # the folder's own cache class
    a = model.generate(input_ids=ids, past_key_values=cache, **kw)
    b = model.generate(input_ids=ids, use_cache=False, **kw)
    assert cache.dec.S == 512 and torch.equal(a, b)


@pytest.mark.parametrize("arm", ["tree", "tree_think"])
def test_long_prompts_prefill_window_by_window(exported, arm, monkeypatch):
    """The folder's own code: a prompt past `stream_prefill_from` is prefilled window by window (the model's streamed
    reading; tests/test_streamed_prefill.py) and the tokens are the uncached path's."""
    model = _load(exported[arm][1])
    mod = sys.modules[type(model).__module__]
    calls = []
    real = mod.IncrementalDecoder._prefill_streamed
    monkeypatch.setattr(mod.IncrementalDecoder, "_prefill_streamed",
                        lambda self, *a, **k: calls.append(a) or real(self, *a, **k))
    ids = _prompt(400, B=2)
    kw = dict(max_new_tokens=16, min_new_tokens=16, do_sample=False)
    a = model.generate(input_ids=ids, stream_prefill_from=256, stream_prefill_window=128, stream_prefill_overlap=64,
                       **kw)
    assert calls == [(128, 64, False)]
    assert torch.equal(a, model.generate(input_ids=ids, use_cache=False, **kw))


@pytest.mark.parametrize("arm", ["tree", "tree_think"])
def test_the_folders_own_code_reads_once_and_asks_many(exported, arm, tmp_path):
    """The folder's own `read` / `ask` / `save_document` / `load_document` (2026-12-29; tests/test_long_session.py
    tests them in the repo): two questions after one read, and after a reload, answer as a fresh generate does."""
    model = _load(exported[arm][1])
    model.length_scale_from = 256                  # the document is past it: the folder's own query scale
    ids = _prompt(400, B=1)
    doc, qs = ids[:, :300], [ids[:, 320:340], ids[:, 350:362]]
    kw = dict(max_new_tokens=16, min_new_tokens=16, do_sample=False)
    cache = model.read(doc)
    assert cache.q_scale > 1.0
    got = [model.ask(cache, q, **kw) for q in qs]
    model.save_document(cache, str(tmp_path / "doc.pt"))
    again = [model.ask(model.load_document(str(tmp_path / "doc.pt")), q, **kw) for q in qs]
    model.length_scale_from = 0
    reader = model.layers[model.config.global_layer_index].attn.q_norm.weight
    w0 = reader.detach().clone()
    with torch.no_grad():
        reader.copy_((w0.float() * cache.q_scale).to(w0.dtype))
    want = [model.generate(input_ids=torch.cat([doc, q], 1), **kw)[:, 300 + q.shape[1]:] for q in qs]
    with torch.no_grad():
        reader.copy_(w0)
    assert all(torch.equal(a, b) and torch.equal(c, b) for a, b, c in zip(got, want, again))


@pytest.mark.parametrize("arm", ["tree", "tree_think"])
def test_the_step_read_switches_at_decode_sparse_from(exported, arm, monkeypatch):
    """The folder's own code: below `decode_sparse_from` a step reads each query densely, from there on top-down
    (IncrementalDecoder.sparse_from); an answer that crosses it writes the uncached path's tokens."""
    model = _load(exported[arm][1])
    mod = sys.modules[type(model).__module__]
    seen = []
    real = mod.IncrementalDecoder._tree_read
    monkeypatch.setattr(mod.IncrementalDecoder, "_tree_read",
                        lambda self, q, K, V, r, t, *a, **k: seen.append(t) or real(self, q, K, V, r, t, *a, **k))
    ids = _prompt(150, B=2)
    kw = dict(max_new_tokens=32, min_new_tokens=32, do_sample=False)
    a = model.generate(input_ids=ids, decode_sparse_from=166, **kw)
    assert seen and min(seen) == 165 and max(seen) == 180
    assert torch.equal(a, model.generate(input_ids=ids, use_cache=False, **kw))
    seen.clear()
    assert torch.equal(model.generate(input_ids=ids, **kw), a) and not seen  # the default: dense on short rows


def test_unsupported_read_falls_back_to_the_uncached_loop():
    # the cache covers one global layer (and the tied loop needs exactly one)
    model = _tiny("dense", cls=PerceiverARForCausalLM, global_layers=2, message_loop_rounds=1)
    ids = _prompt(B=1)
    cache = PerceiverARCache()
    a = model.generate(input_ids=ids, past_key_values=cache, max_new_tokens=12, do_sample=False)
    b = model.generate(input_ids=ids, use_cache=False, max_new_tokens=12, do_sample=False)
    assert cache.uncached and torch.equal(a, b)


@pytest.mark.parametrize("arm", list(ARMS))
def test_reorder_continues_as_a_fresh_decoding(arm):
    """Prefill two rows, step 6 tokens, keep rows [1, 0, 1], step 20 more (the concept read crosses block ends of 16,
    LSA's a block end of 32): the hidden states equal a decoder that read the gathered rows from the start."""
    m = _tiny(arm)
    ids = _prompt(150, B=2)
    nxt = row(26, seed=7, B=2) + 3
    buf = torch.full((2, 256), 2)
    buf[:, :150] = ids
    doc = torch.full((2, 256), -1)
    doc[:, :150] = 0
    dec = IncrementalDecoder(m)
    dec.prefill(buf, doc, 150)
    for j in range(6):
        dec.step(nxt[:, j])
    rows = torch.tensor([1, 0, 1])
    dec.reorder(rows)
    fresh = IncrementalDecoder(m)
    fresh.prefill(buf[rows], doc[rows], 150)
    for j in range(6):
        fresh.step(nxt[rows, j])
    for j in range(6, 26):
        torch.testing.assert_close(dec.step(nxt[rows, j]), fresh.step(nxt[rows, j]), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------------------------- the real checkpoint
CKPT = os.environ.get("HUB_EXPORT_CHECKPOINT")
TEXT = (
    "The river rises in the hills above the town and runs for about forty miles before it reaches the sea. In the "
    "eighteenth century its banks were lined with mills that ground grain and later spun cotton, and the town grew "
    "around them. When the railway arrived in 1847, the mills lost much of their trade to larger factories in the "
    "north, and many of the buildings were left empty. Today the old mill houses are a museum, a library and a row "
    "of small shops, and the path along the river is used by walkers and cyclists. Every spring the town holds a "
    "festival in which boats decorated with flowers are carried down the river to the harbour, where a band plays "
    "until the evening. Visitors who stay for a few days can follow the river up into the hills, where the water is "
    "clear and cold, and where the ruins of the first mill can still be seen among the trees."
)


@pytest.mark.skipif(not (CKPT and torch.cuda.is_available()), reason="set HUB_EXPORT_CHECKPOINT on a CUDA machine")
def test_real_checkpoint_on_cuda(tmp_path):
    from transformers import AutoTokenizer

    from evaluation.lm_eval_perceiver_ar import load_perceiver_ar_for_eval

    out = Path(os.environ.get("HUB_EXPORT_OUT") or tmp_path / "export")
    t0 = time.time()
    man = _exporter().export(CKPT, out, overwrite=True)
    t_export = time.time() - t0
    # public files: no internal machine names or local paths (model-release rule 11)
    for f in out.iterdir():
        if f.suffix in (".py", ".json"):
            text = f.read_text()
            assert not re.search(r"\b(Odra|Polonez)\b|/home/|/opt/|/Users/", text), f.name
    tok = AutoTokenizer.from_pretrained(str(out), local_files_only=True, trust_remote_code=True)
    t0 = time.time()
    model = _load(out, dtype=torch.bfloat16, device="cuda")
    t_load = time.time() - t0
    ref = load_perceiver_ar_for_eval(CKPT, device="cuda", dtype=torch.bfloat16)
    enc = tok(TEXT, return_tensors="pt").to("cuda")
    ids = enc["input_ids"]

    # scoring: the eval loader's per-token loss, in bf16
    with torch.no_grad():
        got = model(**enc, labels=ids)
        _, per, valid = ref(input_ids=ids, labels=ids, return_per_token_loss=True)
        mine = torch.nn.functional.cross_entropy(got.logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
    ref_loss = float(per.sum() / valid.sum())
    assert abs(float(got.loss) - ref_loss) < 1e-4
    assert float((mine - per).abs().max()) < 0.05 and float((mine - per).abs().mean()) < 2e-3

    # greedy: 32 tokens, the tokens of our cached greedy
    t0 = time.time()
    g = model.generate(**enc, max_new_tokens=32, min_new_tokens=32, do_sample=False)
    torch.cuda.synchronize()
    t_greedy = time.time() - t0
    want = _harness_greedy(ref, ids, 32, int(model.config.eos_token_id))
    assert torch.equal(g[:, :want.shape[1]], want)

    # seeded sampling repeats; beam search runs
    kw = dict(max_new_tokens=20, min_new_tokens=20, do_sample=True, temperature=0.7, top_p=0.9)
    torch.manual_seed(0)
    s1 = model.generate(**enc, **kw)
    torch.manual_seed(0)
    s2 = model.generate(**enc, **kw)
    assert torch.equal(s1, s2)
    beams = model.generate(**enc, max_new_tokens=16, num_beams=4, do_sample=False, repetition_penalty=1.2)
    assert beams.shape == (1, ids.shape[1] + 16)

    vocab_same = None
    try:
        hub_tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M", local_files_only=True)
        vocab_same = hub_tok.get_vocab() == tok.get_vocab()
        assert vocab_same, "the checkpoint's tokenizer is not HuggingFaceTB/SmolLM2-135M's (config.tokenizer_name)"
    except OSError:
        pass  # not in the local Hub cache
    report = {
        "checkpoint": CKPT, "export": str(out), "vendored_modules": man["vendored_modules"],
        "config_changes": sorted(man["config_changes"]), "text_tokens": int(ids.shape[1]),
        "loss_export": round(float(got.loss), 5), "loss_eval_loader": round(ref_loss, 5),
        "per_token_max_abs_diff": float((mine - per).abs().max()),
        "greedy_32": tok.decode(g[0, ids.shape[1]:]), "sample_20_seed0": tok.decode(s1[0, ids.shape[1]:]),
        "beam_16": tok.decode(beams[0, ids.shape[1]:]), "tokenizer_is_smollm2_135m": vocab_same,
        "seconds": {"export": round(t_export, 1), "load": round(t_load, 1), "greedy_32": round(t_greedy, 2)},
        "gpu": torch.cuda.get_device_name(0),
    }
    print("HUB_EXPORT_REPORT " + json.dumps(report))


# A long document (`HUB_EXPORT_LONG_DOC=<npz>:<key>`, retokenised ids, e.g. a held-out book of the release tests'
# document cache): the short text above closes no 512-token block, so the tree / concept / notes reads are built only
# here. Both loaders run flex attention (the long-input setting the card names), bf16, 16,384 tokens.
LONG_DOC = os.environ.get("HUB_EXPORT_LONG_DOC")


@pytest.mark.skipif(not (CKPT and LONG_DOC and torch.cuda.is_available()),
                    reason="set HUB_EXPORT_CHECKPOINT and HUB_EXPORT_LONG_DOC on a CUDA machine")
def test_real_checkpoint_long_document_on_cuda(tmp_path):
    import numpy as np
    from transformers import AutoModelForCausalLM

    from evaluation.lm_eval_perceiver_ar import load_perceiver_ar_for_eval

    path, key = LONG_DOC.rsplit(":", 1)
    n = int(os.environ.get("HUB_EXPORT_LONG_TOKENS", 16384))
    ids = torch.from_numpy(np.load(path)[key][:n].astype("int64"))[None].cuda()
    assert ids.shape[1] == n
    out = Path(os.environ.get("HUB_EXPORT_OUT") or tmp_path / "export")
    if not (out / "config.json").exists():
        _exporter().export(CKPT, out, overwrite=True)
    model = AutoModelForCausalLM.from_pretrained(str(out), trust_remote_code=True, local_files_only=True,
                                                 dtype=torch.bfloat16, attn_backend="flex").cuda().eval()
    ref = load_perceiver_ar_for_eval(CKPT, device="cuda", dtype=torch.bfloat16, attn_backend="flex")
    t0 = time.time()
    with torch.no_grad():
        got = model(input_ids=ids, labels=ids, logits_to_keep=1)
        torch.cuda.synchronize()
        t_score = time.time() - t0
        _, per, valid = ref(input_ids=ids, labels=ids, return_per_token_loss=True)
    ref_loss = float(per.sum() / valid.sum())
    assert abs(float(got.loss) - ref_loss) < 1e-3, (float(got.loss), ref_loss)
    # the last 16 positions' greedy continuation through the cached decoder after the long prefix
    pre = ids[:, : n - 256]
    g = model.generate(input_ids=pre, max_new_tokens=16, min_new_tokens=16, do_sample=False)
    want = _harness_greedy(ref, pre, 16, int(model.config.eos_token_id))
    assert torch.equal(g[:, :want.shape[1]], want)
    print("HUB_EXPORT_LONG_REPORT " + json.dumps({
        "checkpoint": CKPT, "tokens": n, "loss_export": round(float(got.loss), 5), "loss_eval_loader": round(ref_loss, 5),
        "greedy_16_after_prefix": int(pre.shape[1]), "seconds_score": round(t_score, 1),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1), "gpu": torch.cuda.get_device_name(0)}))


def test_set_fast_read_changes_only_the_default(exported, tmp_path):
    """`--set_fast_read` on a published tree release: config.json's `fast_read` and the manifest (old -> new, when,
    the file's sha256) change, nothing else; setting it again changes nothing. A non-tree export, or a release whose
    weights are not the manifest's, is refused before anything is written."""
    import shutil

    ex = _exporter()
    rel = tmp_path / "release"
    shutil.copytree(exported["tree"][1], rel)
    cfg0 = json.loads((rel / "config.json").read_text())
    before = {p.name: p.read_bytes() for p in rel.iterdir()}
    man = ex.set_fast_read(rel, False)
    after = {p.name: p.read_bytes() for p in rel.iterdir()}
    assert {n for n in before if before[n] != after[n]} == {"config.json", "export_manifest.json"}
    assert json.loads((rel / "config.json").read_text()) == dict(cfg0, fast_read=False)
    assert man["config_changes"]["fast_read"][1] is False and man["fast_read_changed_at"]
    assert man["files"]["config.json"]["sha256"] == ex._sha256(rel / "config.json")
    assert _load(rel).config.fast_read is False
    ex.set_fast_read(rel, False)
    assert {p.name: p.read_bytes() for p in rel.iterdir()} == after
    man = ex.set_fast_read(rel, True)
    assert json.loads((rel / "config.json").read_text()) == cfg0 and man["config_changes"]["fast_read"][1] is True

    other = tmp_path / "concept"
    shutil.copytree(exported["concept"][1], other)
    with pytest.raises(SystemExit, match="not a tree model"):
        ex.set_fast_read(other, True)
    with open(rel / "model.safetensors", "ab") as f:
        f.write(b"\0")
    kept = (rel / "config.json").read_bytes()
    with pytest.raises(SystemExit, match="model.safetensors"):
        ex.set_fast_read(rel, False)
    assert (rel / "config.json").read_bytes() == kept
