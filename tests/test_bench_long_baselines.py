"""evaluation/bench_long_baselines.py without vLLM (2026-12-25): the document is exactly the asked length with each
needle at its depth, the cache each layer kind keeps a token (full attention, a sliding window, a fixed state),
and the position settings past a window (vLLM's rotary table ends at max_position_embeddings)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from evaluation.bench_long_baselines import build_document, cache_bytes_per_token, cache_gb, position_overrides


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
