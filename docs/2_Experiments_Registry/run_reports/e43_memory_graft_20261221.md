# E43 memory graft — our tree of summaries as the long read of Olmicro-810M — `e43-graft` / `e43-control`

**Date:** 2026-12-21
**Machine:** AWS us-east-1 (RTX PRO 6000 96 GB nodes: graft on spot g7e.24xlarge × 4 cards, control on g7e.4xlarge;
tests on g7e.12xlarge and g7e.4xlarge)
**Run ID:** `e43-graft` (2026-12-19 20:44 → 2026-12-20 20:55 UTC), `e43-control` (2026-12-19 20:44 → 2026-12-20 12:45 UTC)
**WandB:** offline on the nodes, not synced; events and held-out losses in s3://mrcogito-train-093337158062/runs/e43/{graft,control}/
**Raw log:** s3://mrcogito-train-093337158062/runs/e43/{graft,control}/events*.log
**Best checkpoint:** s3://mrcogito-train-093337158062/runs/e43/{graft,control}/final/ (last step; no selection)
**Git commit:** branch `claude/memory-graft-1e4c3e` (training from the 2026-12-19 launch; tests with the fixes on that branch)
**Git tag:** —
**Related TODO:** —

---

## Goal
The author's question (2026-12-19): how much does our memory improve a modern pretrained model? E41's tree of
summaries and its sparse read replace dense attention in the three attention layers of Ai2's Olmicro-810M (12 Gated
DeltaNet layers + 3 attention layers), with no new weights and nothing frozen. The graft is compared with the base and
with a matched dense control trained on the same rows, steps and seed with its own attention.

## Configuration
| Item | Value |
|---|---|
| Base | Olmicro-810M (Ai2), our PyTorch port (equal to Ai2's code: loss to 1e-6) |
| Graft | tree read per KV head (8 × 128) in the 3 attention layers; 64k local window |
| Data | m21mix_xl1_natrep re-tokenized with dolma2, 600M tokens, rows of 131,072 |
| Steps | 1,144 × 4 rows; same for both arms |
| Compute | graft 24.2 h on 4 cards (≈ $272 spot); control 16.0 h on 1 card ($65); tests ≈ $240; in all ≈ $580 of the $2,000 cap |

## Training Outcome
Held-out loss, 12 rows of 131k, cross-entropy per token: graft 2.1558 → 1.9170, control 2.2162 → 1.9093. The control
starts 0.06 worse (the base's dense attention past its own 64k) and ends 0.008 ahead. No NaN, no spikes.

## Evaluation
| measure (direction) | base | control | graft |
|---|---|---|---|
| 7 core tasks, mean accuracy (higher) | 64.50 % | 64.58 % | 64.25 % |
| 64k documents, bits per byte (lower) | 0.4835 | 0.4715 | 0.4732 |
| 128k documents, bits per byte (lower) | 0.7580 | **0.4639** | 0.4660 |
| RULER 13 tasks, mean of 4k / 8k / 16k / 32k (higher) | 0.692 | 0.689 | 0.693 |
| far read, later digits of 56 at 512k / 1M / 2M, no test-time scale (higher; chance ≈ 5.6) | 5 / 1 / 0 | 19 / 5 / 0 | **35 / 39 / 42** |
| same, with the log-length test-time scale | 17 / 18 / 5 | 51 / 42 / 37 | 52 / 45 / 32 |
| far read at 4M, later digits of 56 (scaled; graft plain 10) | 6 | 13 | 12 |

At 4M both the graft and the control read only the number planted nearest the question (≈ 260k tokens back), 7 of 7
digits, and sit at chance on the other seven. A 2^31-element size bug was ruled out by reading 2.25M rows whole and
cut below the threshold (same answers). Files: `docs/2_Experiments_Registry/results/evaluations/E43_memory_graft/`.

## Interpretation
Against the spec's marks: criterion 1 (far read above Qwen3.5-0.8B's 31 / 15 / 6 and above the control) is a narrow
edge, since each model at its best differs by 1 / 3 / 5 digits, less than one number; criterion 2 (128k documents
better than base and control) is not met, 0.002 behind the control; criterion 3 (no harm) is met. The tree read
transfers to a body trained by someone else, costs nothing inside the window, and is the only read that holds up past
the window without a test-time setting. But the long-row stage alone, with the base's own attention and a one-line
query scale, buys the same far read and the same long documents. On this base, at 600M tokens, the memory does not add
to what the training rows give.

## Decision
Closed as mixed (done_failed). Open threads, not started: a far read past 2M blurs for both models (the test-time
scale tuned at 131k is one candidate); 8M needs the kept keys moved off the card; the summaries' share at 128k and a
faster batched generate for RULER were not measured.

*Related: `master_experiment_log.md`, `docs/experiments_specs/done_failed/E43_memory_graft.md`, `agenda.md`*
