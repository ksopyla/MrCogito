# Pending before the public release (internal checklist; remove before upload)

Every "…" and every **pending** mark in README.md and EVALUATION.md, with the place to fill it and the source.
After filling: rerun `python figures/make_figures.py` and `python far_read/summarise.py`, recount the README
(≤ ≈300 lines after the YAML) and rerun the private-name grep.

| # | Item | Fill in | Source |
|---|---|---|---|
| 1 | RULER at 32k, the last 8 tasks (`niah_multikey_3` … `ruler_qa_hotpot`) for this model | EVALUATION RULER table (32k column, mean of 13); README RULER line | release scoring queue, RULER 32k parts b and c → `ruler/ruler_32k_b.json`, `ruler_32k_c.json` (+ answers) |
| 2 | RULER at 4k and 8k, all 13 tasks, for this model | EVALUATION RULER bullet (add columns or a line) | release scoring queue, RULER 4k/8k → `ruler/ruler_4k_8k.json` |
| 3 | 16k-token documents (120 docs) for this model | EVALUATION "Our own long-context tests" (add a 16k paragraph as the 140M card has) and the long-documents note | release scoring queue, real documents at 16k → `long_context/real_docs_16k.json`; compare with `ct66_real_docs_16k.json` via `paired.py` |
| 4 | HumanEval without the final newline, CRUXEval-O for this model | README table (HumanEval "4.9 / …", CRUXEval-O "…"); EVALUATION tier table | the code tools job on this model (its tools JSON: `humaneval_nl/pass@1`, `cruxeval_o/pass@1`) → `eval_results/this_model_tools.json`. Do not use 26.2 / 23.8 (not this model's values) |
| 5 | BLiMP for SmolLM2-360M; BLiMP and WikiText for Olmicro-450M, Qwen2.5-0.5B, Olmicro-810M, SmolLM3-3B (SmolLM2-360M's WikiText, 0.766, is filled from its core-7 run) | README table (BLiMP, WikiText rows; recheck the bold); EVALUATION board table | reference board tier → `references/board/<model>_board.json` |
| 6 | Samples and the stock-loader board from the final export | EVALUATION "Loading" and "Text samples" (with the fibonacci note there and in the README samples line) | `samples/samples_ours.json` is dated 2026-12-28 20:48 UTC, before the final export (21:02:48 UTC, `dcb0d9be`); rerun samples (and the board through the stock loader if it predates the export) from the final release folder; replace if anything differs |
| 7 | `hub_smoke_test.json` | repository root (EVALUATION "Loading" cites it) | the coordinating session adds it |
| 8 | Reading speed on the released weights (optional) | EVALUATION "Reading speed and memory" (today: an earlier 86B-token checkpoint) | `evaluation/bench_long_session.py` on one 48 GB L40S, 256k–2M |

Checks before upload: README links to EVALUATION anchors resolve; the "…" cells are gone or still explained by the
table note; the changelog line changes from "private draft" to the release date.
