"""evaluation/bench_long_baselines.py without vLLM (2026-12-25): the document is exactly the asked length with each
needle at its depth, and the cache each layer kind keeps a token (full attention, a sliding window, a fixed state)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from evaluation.bench_long_baselines import build_document, cache_bytes_per_token, cache_gb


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
