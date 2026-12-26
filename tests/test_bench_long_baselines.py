"""evaluation/bench_long_baselines.py without vLLM (2026-12-25): the document is exactly the asked length with each
needle at its depth, the cache each layer kind keeps a token (full attention, a sliding window, a fixed state),
and the position settings past a window (vLLM's rotary table ends at max_position_embeddings). 2026-12-26, the
transformers engine: the causal attention of a piece against the cache, the cache that is allocated once and goes
back to a point, the prompts both engines read."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from evaluation.bench_long_baselines import (DEPTHS, build_document, main, cache_bytes_per_token, cache_gb,
                                             causal_tail_attention, length_prompts, position_overrides,
                                             prealloc_cache_class)


@pytest.mark.parametrize("length", [100, 1000, 4097])
def test_document_length_and_needle_depths(length):
    text = list(range(10_000, 10_000 + 2 * length))
    n1, n2 = [1, 2, 3], [4, 5, 6, 7]
    doc, starts = build_document(text, length, [n1, n2])
    assert len(doc) == length
    assert starts == [int(0.25 * length), int(0.75 * length)]
    assert doc[starts[0]:starts[0] + 3] == n1 and doc[starts[1]:starts[1] + 4] == n2
    assert [t for t in doc if t >= 10_000] == text[:length - 7]  # the text in order, nothing skipped or repeated
    with pytest.raises(ValueError):
        build_document(text[:10], length, [n1, n2])


def test_cache_per_token_by_layer_kind():
    # Qwen2.5-0.5B's shape: 24 full-attention layers, 2 key/value heads of 64 -> 12 KiB a token in bf16
    qwen25 = SimpleNamespace(num_hidden_layers=24, num_key_value_heads=2, num_attention_heads=14, hidden_size=896)
    per = cache_bytes_per_token(qwen25)
    assert per["full_layers"] == 24 and per["bytes_per_token_full"] == 2 * 2 * 64 * 2
    assert cache_gb(per, 2**20) == pytest.approx(24 * 512 * 2**20 / 2**30, abs=1e-3)
    # Gemma 3 1B's shape: every sixth layer global, the others a 512-token window
    gemma = SimpleNamespace(num_hidden_layers=26, num_key_value_heads=1, num_attention_heads=4, head_dim=256,
                            hidden_size=1152, sliding_window=512, sliding_window_pattern=6)
    per = cache_bytes_per_token(gemma)
    assert (per["full_layers"], per["sliding_layers"]) == (4, 22)
    assert cache_gb(per, 2**20) == pytest.approx((4 * 1024 * 2**20 + 22 * 1024 * 512) / 2**30, abs=1e-3)
    # a hybrid with linear-attention layers (Qwen3.5-style): full layers grow, the others keep a fixed state
    hybrid = SimpleNamespace(text_config=SimpleNamespace(
        num_hidden_layers=4, num_key_value_heads=2, num_attention_heads=8, head_dim=256, hidden_size=1024,
        layer_types=["linear_attention"] * 3 + ["full_attention"], linear_num_key_heads=16,
        linear_num_value_heads=16, linear_key_head_dim=128, linear_value_head_dim=128))
    per = cache_bytes_per_token(hybrid)
    assert (per["full_layers"], per["linear_layers"]) == (1, 3)
    assert per["fixed_bytes"] == 3 * 16 * 128 * 128 * 4
    assert cache_gb(per, 0) == pytest.approx(per["fixed_bytes"] / 2**30, abs=1e-3)


def test_position_overrides_past_the_window():
    qwen25 = SimpleNamespace(max_position_embeddings=32768, rope_parameters={"rope_type": "default", "rope_theta": 1e6})
    assert position_overrides(qwen25, 32768, "extend") == {}  # inside the window: the model as published
    assert position_overrides(qwen25, 2**21 + 1024, "table") == {}
    assert position_overrides(qwen25, 2**21 + 1024, "extend") == {"max_position_embeddings": 2**21 + 1024}
    rp = {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "rope_type": "default", "rope_theta": 10000000,
          "partial_rotary_factor": 0.25}
    qwen35 = SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=262144, rope_parameters=dict(rp)))
    assert position_overrides(qwen35, 2**20 + 1024, "extend") == {"text_config": {"max_position_embeddings": 2**20 + 1024}}
    y = position_overrides(qwen35, 2**21 + 1024, "yarn")["text_config"]["rope_parameters"]
    assert y == dict(rp, rope_type="yarn", factor=8.01, original_max_position_embeddings=262144)
    assert y["factor"] * 262144 >= 2**21 + 1024  # the stretched table covers every position asked
    assert qwen35.text_config.rope_parameters == rp  # the config itself untouched
    old = SimpleNamespace(max_position_embeddings=32768)  # no rope_parameters (transformers 4): rope_scaling
    assert position_overrides(old, 2**19, "yarn") == {
        "rope_scaling": {"rope_type": "yarn", "factor": 16.0, "original_max_position_embeddings": 32768}}


@pytest.mark.parametrize("m", [1, 7, 64])
def test_causal_tail_attention_is_the_last_rows_of_full_causal_attention(m):
    torch.manual_seed(0)
    n, hq, hk, d = 64, 4, 2, 16
    q, k, v = torch.randn(1, hq, n, d), torch.randn(1, hk, n, d), torch.randn(1, hk, n, d)
    full = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True,
                                          scale=0.3)
    out, w = causal_tail_attention(None, q[:, :, -m:], k, v, None, scaling=0.3)
    assert w is None and out.shape == (1, m, hq, d)  # (batch, length, heads, dim), as transformers' functions
    torch.testing.assert_close(out, full[:, :, -m:].transpose(1, 2), rtol=1e-5, atol=1e-5)


class _Hybrid:  # the shape of a hybrid model's cache (OlmicroDynamicCache): attention lists and fixed states
    def __init__(self, config):
        n = config.num_hidden_layers
        self.key_cache, self.value_cache = [None] * n, [None] * n
        self.recurrent_states, self.conv_states_q = [None] * n, [None] * n

    def get_seq_length(self, layer_idx=0):
        return 0 if self.key_cache[layer_idx] is None else self.key_cache[layer_idx].shape[-2]


def test_prealloc_cache_appends_and_goes_back():
    Cache = prealloc_cache_class(_Hybrid)
    c = Cache(SimpleNamespace(num_hidden_layers=3), max_len=10)
    kv = lambda t, fill: torch.full((1, 2, t, 4), float(fill))  # noqa: E731
    k, v = c.update(kv(4, 1), kv(4, -1), 2)
    assert k.shape == (1, 2, 4, 4) and c.get_seq_length(2) == 4
    assert k.data_ptr() == c.kbuf[2].data_ptr()  # a view of the buffer allocated once, no copy of the past
    c.recurrent_states[1], c.conv_states_q[1] = torch.ones(2), torch.zeros(3)
    snap = c.snapshot()
    k, v = c.update(kv(3, 2), kv(3, -2), 2)
    assert k.shape[2] == 7 and k[0, 0, :, 0].tolist() == [1] * 4 + [2] * 3 and v[0, 0, 6, 0] == -2
    c.recurrent_states[1] = torch.full((2,), 5.0)  # the model puts a new state in place at each step
    c.restore(snap)
    assert c.get_seq_length(2) == 4 and c.recurrent_states[1].tolist() == [1, 1]
    c.recurrent_states[1].add_(1)  # restored states are copies: the snapshot stays as it was taken
    c.restore(snap)
    assert c.recurrent_states[1].tolist() == [1, 1] and c.conv_states_q[1].tolist() == [0, 0, 0]
    k, _ = c.update(kv(1, 3), kv(1, -3), 2)  # after going back, new tokens overwrite the old continuation
    assert k[0, 0, :, 0].tolist() == [1] * 4 + [3]
    with pytest.raises(ValueError, match="full"):
        c.update(kv(6, 4), kv(6, -4), 2)


class _CharTok:  # a tokenizer of characters, no start-of-text token
    bos_token_id = None

    def __call__(self, s, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(ch) for ch in s])


def test_length_prompts_are_what_the_vllm_loop_read():
    tok, text = _CharTok(), list(range(10_000, 14_000))
    p = length_prompts(2000, 1234, tok, text)
    assert len(p["doc"]) == 2000 and len(p["follow"]) == 512
    for start, value in zip(p["starts"], p["values"]):
        assert value in "".join(chr(t) for t in p["doc"][start:start + 80])
    assert [s / 2000 for s in p["starts"]] == list(DEPTHS)
    assert p["follow"][:100] == text[2000:2100]  # the text after the document, then the second question
    assert "magic number" in "".join(chr(t) for t in p["q1"]) and p == length_prompts(2000, 1234, tok, text)


def test_the_transformers_engine_needs_a_pinned_hub_commit(tmp_path):
    for rev in ([], ["--revision", "main"]):  # a Hub id runs its own code: only a full commit id is accepted
        with pytest.raises(SystemExit, match="--revision"):
            main(["allenai/olmicro-810m-base", "--engine", "transformers", "--mix", str(tmp_path), "--out",
                  str(tmp_path / "x.jsonl"), *rev])
