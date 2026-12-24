"""scripts/e41_long_needle.py token_margins: how sure the model was at each answer position (2026-12-24)."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from e41_long_needle import token_margins  # noqa: E402


def test_margins_right_wrong_and_the_cap():
    V, cap = 10, 30.0
    lg = torch.zeros(3, V)
    lg[0, 4], lg[0, 7] = 12.0, 11.5          # right (4) by a small gap
    lg[1, 2], lg[1, 5], lg[1, 6] = 9.0, 8.0, 3.0   # wrong: said 2, the right token (6) third
    lg[2, 1] = lg[2, 3] = 5.0                # a tie: argmax says the first, the gap is 0
    m = token_margins(lg, [4, 6, 3], cap)
    c = lambda x: cap * math.tanh(x / cap)  # noqa: E731
    assert [t["said"] for t in m] == lg.argmax(-1).tolist() == [4, 2, 1]
    assert math.isclose(m[0]["gap"], round(c(12.0) - c(11.5), 4), abs_tol=1e-4) and m[0]["gap"] > 0
    assert m[0]["rank"] == 0 and m[0]["logp_want"] == m[0]["logp_said"]
    assert math.isclose(m[1]["gap"], round(c(3.0) - c(9.0), 4), abs_tol=1e-4) and m[1]["rank"] == 2
    assert m[1]["logp_want"] < m[1]["logp_said"]
    assert m[2]["gap"] == 0.0 and m[2]["rank"] == 0
    capped = cap * torch.tanh(lg / cap)
    want_lp = torch.log_softmax(capped, -1)[torch.arange(3), torch.tensor([4, 6, 3])]
    assert all(math.isclose(t["logp_want"], round(float(v), 4), abs_tol=1e-4) for t, v in zip(m, want_lp))


def test_margins_without_a_cap_are_raw_logit_gaps():
    lg = torch.tensor([[1.0, 3.0, 2.5]])
    m = token_margins(lg, [2], None)
    assert m[0]["said"] == 1 and m[0]["gap"] == -0.5 and m[0]["rank"] == 1
