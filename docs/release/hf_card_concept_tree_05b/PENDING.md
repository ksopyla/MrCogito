# Pending before the public release (internal checklist; remove before upload)

Every "…" and every **pending** mark in README.md and EVALUATION.md, with the place to fill it and the source.
After filling: rerun `python figures/make_figures.py` and `python far_read/summarise.py`, recount the README
(≤ ≈300 lines after the YAML) and rerun the private-name grep.

| # | Item | Fill in | Source |
|---|---|---|---|
| ~~4~~ | HumanEval without the final newline, CRUXEval-O for this model | README table (HumanEval "4.9 / …", CRUXEval-O "…"); EVALUATION tier table | the code tools job on this model (its tools JSON: `humaneval_nl/pass@1`, `cruxeval_o/pass@1`) → `eval_results/this_model_tools.json`. Do not use 26.2 / 23.8 (not this model's values) | **done 2026-12-28 23:20 UTC**
| ~~5~~ | BLiMP for SmolLM2-360M; BLiMP and WikiText for Olmicro-450M, Qwen2.5-0.5B, Olmicro-810M, SmolLM3-3B (SmolLM2-360M's WikiText, 0.766, is filled from its core-7 run) | README table (BLiMP, WikiText rows; recheck the bold); EVALUATION board table | reference board tier → `references/board/<model>_board.json` | **done 2026-12-29**
| ~~6~~ | Samples and the stock-loader board from the final export | EVALUATION "Loading" and "Text samples" (with the fibonacci note there and in the README samples line) | `samples/samples_ours.json` is dated 2026-12-28 20:48 UTC, before the final export (21:02:48 UTC, `dcb0d9be`); rerun samples (and the board through the stock loader if it predates the export) from the final release folder; replace if anything differs | **done 2026-12-29**
| ~~7~~ | `hub_smoke_test.json` | repository root (EVALUATION "Loading" cites it) | the coordinating session adds it | **done 2026-12-29**
| 8 | Reading speed on the released weights (optional) | EVALUATION "Reading speed and memory" (today: an earlier 86B-token checkpoint) | `evaluation/bench_long_session.py` on one 48 GB L40S, 256k–2M |

Checks before upload: README links to EVALUATION anchors resolve; the "…" cells are gone or still explained by the
table note; the changelog line changes from "private draft" to the release date.
