# E42c — Implementation Plan

- **Spec:** [E42c_far_recall_written_steps.md](E42c_far_recall_written_steps.md) · **Status:** approved (author
  2026-12-30: "Build and run")
- **Authored by:** `implementation-plan` · for → `research-implement`

## 1. Source & fit
- **Origin:** the E42 question test and chain-step check (2026-12-29 / 30): far misses are the reader's (opening and
  exact copy), chains work nearby once written step by step; truncated backpropagation through a kept memory (RMT,
  ARMT) and fine-tunes on synthetic retrieval with answer-only loss (2406.19292, IN2) — scout notes in the spec.
- **Mapping:** the reading layer's window read (queries, reader output), every layer above and below it, the
  thinking loop; loss; data. No new module in the model.
- **Boldness check:** the far part is the release read of 256k – 1M tokens, not a shortened proxy; the gradient
  reaches the reading layer from facts that far back. Not replaced by short-context retrieval rows.

## 2. Reuse map
| Component | Action | Where |
|---|---|---|
| `PerceiverARAttention._tree_read_window` | extend: `stream["grad"]` runs it with a gradient (default: no gradient, as now) | `nn/perceiver_ar_lm.py` |
| `PerceiverARLM._run_layers` checkpoint branch | extend: a checkpointed reading layer with a `stream` replays the stream as the forward saw it (`_replay_stream`, as `_replay_attrs`) | `nn/perceiver_ar_lm.py` |
| `IncrementalDecoder` | extend: `window_states(tokens, overlap, grad)` — `feed_window`'s forward without writing the row (every window of a step reads the same kept memory) | `nn/incremental.py` |
| streamed prefill, mark, `_build_concepts` | reuse as-is (the far read, no gradient) | `nn/incremental.py` |
| tree read under a gradient (`_SparseChunk`, single stream, torch fallbacks of the fast kernels) | reuse as-is | `nn/concept_tree.py` |
| `Muon` | reuse (matrices; AdamW for the rest) | `nn/muon.py` |
| fact families, names, revisions, list facts, `banned_in` | reuse | `scripts/build_reasoning_rows.py` |
| row builder | new: documents + planted facts + windows → `.npy` + `.json` per document | `scripts/build_far_recall_rows.py` |
| window trainer | new: one document a step, its windows accumulated, checkpoints + validation | `scripts/train_far_recall.py` |

## 3. Forward pass (one step, one document of L tokens)
Symbols: L ∈ {262,144; 524,288; 1,048,576}, ov = 8,192 (the test's overlap), n = window tokens (≈ 1.5k – 2.5k),
passes = 4 (the reading layer's loop), d = 1024, V = 49,152.
```
no gradient  doc [1, L]  → streamed prefill (65,536-token windows, the test's read)   → kept K, V per pass [1, L, 1, 64],
                                                                                         local rings, block groupings
per window   [doc[L-ov:L] ‖ window ids] [1, ov + n] → hidden_states with stream{mem = kept K, V, grad=True}
             reading layer: q of the window (grad) · keys = kept (constant) ‖ window's own (grad) → tree read
             → final-norm states [1, ov + n, d] → lm_head (+ softcap) at the n window positions → CE on masked tokens
             backward (layers recomputed, checkpoint_in_eval), gradients accumulated over the step's windows
step         clip 1.0, Muon (lr 1e-4 peak, AdamW part 4.5e-6), zero grads
```
The model stays in eval mode (the test's loop rounds, no training-only auxiliary losses); gradient checkpointing runs
in eval mode (`checkpoint_in_eval`). Weights fp32, the forward under bf16 autocast. The length scale is a forward hook
on the reading layer's `q_norm` (× max(1, ln L / ln 262,144)), set per document, so the trained weight stays unscaled.
Carry 64 and the read settings as the test's `load_model`.

## 4. Inputs & data
- **Haystack:** Common Pile (on Odra): Project Gutenberg books (joined to length), US government documents, UK
  Hansard (to 2024), share 50 / 25 / 25; the held-out 2026 test texts are not in Common Pile (absence-checked); the
  Gutenberg ebooks of the test's two books (76599, 78332, 78336, 78360, 78361, 78377, 78937, 78939 – 78941) and the
  presence controls (7281) excluded by id.
- **Per document:** L tokens of read part, then the near text (1,536 tokens of its continuation) and a tail for plain
  windows. Planted (at sentence ends, uniform depths, 90 – 120 per document): single facts (9 kinds, the lookup
  builder's templates), revised facts, list facts, synonym-key facts (own pair list, disjoint from the test's), counts,
  2 – 3-link chains with look-alike distractors; "not stated" questions ≈ 10 %. The test's words banned (spec list;
  checked on every statement and question).
- **Windows (11 a document, as built 2026-12-30):** 7 far windows (the near text + 16 – 24 questions) and 3 near
  windows (2 – 3 near-only items' sentences inserted in the near text, their questions and 10 – 14 far questions),
  each question `"\n" + question + " " + stem` and the answer; chains answered as written lookups (the links
  restated, then `So the answer is V.`); one plain window (the 4,096-token continuation, loss on every token, weight
  0.25). *Changed from ≈ 24 windows of 8 – 12 after the first probe step (2026-12-30 08:39 UTC): a window costs its
  ≈ 10k tokens of context, not its questions (1M: read 88 s, 21 windows 337 s, peak 15 GB), so the same questions
  go in fewer windows.*
- **Validation:** two held-out Common Pile documents (Gutenberg, Hansard; records never in a training document) at
  524,288 tokens, planted by the question test's own builder with all seven kinds, 40 each (the test's load of
  look-alike sentences); far literal, the far name copied whole and the chain written whole, every 25 steps.

## 5. Loss & objective
Next-token cross-entropy on the answer tokens (written steps included) and on every token of plain windows; no loss
on questions or near text. One optimizer step per document (windows accumulated, loss averaged per token).

## 6. Config & launch
- No model config change. Trainer flags: `--checkpoint --rows --steps 300 --lr 1e-4 --adamw_lr 4.5e-6 --warmup 10
  --decay_frac 0.3 --overlap 8192 --carry 64 --val_every 25 --save_every 50 --wandb`.
- Launch on the card-1 queue (lock `card1.lock`, temperature guard) of Odra, `uv run python scripts/train_far_recall.py`.

## 7. Tests & smoke
- `tests/test_far_recall.py` (CPU, tiny tree model): `window_states` = `feed_window`'s states; with grad the reading
  layer's q, k, v, o and norms get gradients; checkpointing in eval mode gives the same gradients as without; the row
  builder plants every fact, keeps the banned words out, and its windows' answer masks cover exactly the answers.
- Laptop smoke: 3 steps of the tiny model on built rows. Odra probe: 3 steps each at 256k / 512k / 1M (peak memory,
  seconds a window).

## 8. Risks & tradeoffs
- **Memory at 1M:** kept K, V ≈ 1 GB, training state ≈ 7 GB; the window forward recomputes layers. Fallback: overlap
  4,096, or 1M documents dropped (256k / 512k only).
- **Speed:** the tree read under a gradient uses the torch path (no fast kernels). Cheapest signal: the probe's
  seconds a window; if a step passes 6 min, windows go down to 16 and questions per window up to 16.
- **Format transfer:** the test's stems are kept out; the shared shape is "... is" + value. The kill check at step 100
  measures transfer on the test's own templates (validation uses them on held-out texts).
