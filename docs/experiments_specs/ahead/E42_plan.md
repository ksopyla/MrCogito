# E42 — Implementation Plan

- **Spec:** [E42_memory_graft.md](E42_memory_graft.md) · **Status:** implemented in part (model, trainer family,
  checks; 2026-12-19) — data, smoke launcher and the AWS job in progress
- **Authored by:** `implementation-plan` · for → `research-implement`

## 1. Source & fit
- **Origin:** E41's tree read (protocol v2.3) and the protocol's row S1 (graft onto a pretrained base); the author's
  request of 2026-12-19 for a modern base.
- **Verdict:** Adopt E41's read unchanged; adapt only the plumbing a pretrained body needs (several key/value heads,
  head width 128, recurrent layers that must restart at document starts, a 100k vocabulary).
- **Mapping:** the attention read of three layers of a pretrained decoder (no encoder, no new decoder, no new loss).
- **Boldness check:** the bet is "our memory, untouched, makes a body we did not train read past its window"; the plan
  changes no part of the read, adds no weight, freezes nothing.

## 2. Reuse map
| part | where | how |
|---|---|---|
| the tree read | `nn/perceiver_ar_lm.py` `Attention._concept_read` → `_tree_read` → `nn/concept_tree.py` `tree_read_sparse` | reused as is: `nn/olmicro.py` `make_tree_reader` builds an `Attention` on a one-key/value-head config of the base's head width and deletes its projections; the graft calls its `_concept_read` |
| per-document roots | `tree-read-per-doc` (merged, `28b975c5`) | on by default (`ROOTS_BY_DOC`) |
| dense read (base, control) | `nn/perceiver_ar_lm.py` `attend(pattern="full")` | flex attention with document masks, SDPA on CPU |
| trainer | `training/train_concept_pretraining.py`, `PerceiverDenoiseTrainer` | new `model_family=graft` (args, validation, factory, W&B identity); per-step read draws through `_train_progress` / `_tree_step` as for PerceiverARLM |
| data | `data/bin_token_dataset.py` (`--bin_manifest`), `scripts/run_e33n.py manifests` | 32-bit shards (data side, separate commit); `scripts/retokenize_mix.py` decodes our SmolLM2 shards and encodes with `dolma2` |
| evaluation | `evaluation/long_context_compare.py` (documents in bits per byte), `scripts/e41_long_needle.py` (far read), lm-eval, `evaluation/run_lsa_suite.py` (RULER) | `evaluation/graft_loader.py`; `olmicro_graft` registered with `AutoConfig` / `AutoModelForCausalLM`, so lm-eval's stock `hf` model loads a checkpoint folder |
| new | `nn/olmicro.py` | Olmicro in plain PyTorch with Ai2's parameter names; Gated DeltaNet via `fla` on CUDA (`cu_seqlens` per document), a PyTorch port of Ai2's reference elsewhere |

## 3. Forward pass (810M; B rows, S = 262,144, d = 1,024, H = 16 query heads, G = 8 key/value heads, D = 128)
1. `ids [B,S]` → embedding × 32 → RMSNorm → `x [B,S,1024]`.
2. Layers 0–3, 5–8, 10–13 (Gated DeltaNet): q, k `[B,S,16,128]`, v `[B,S,16,256]` after a causal depthwise
   convolution of 4 that restarts at document starts; the gated delta rule, state `[B,16,128,256]` reset at every
   document start (`cu_seqlens`); gated RMSNorm; output projection. Peri-norm and SwiGLU 8,192 as Ai2.
3. Layers 4, 9, 14 (attention): q `[B,S,16,128]`, k, v `[B,S,8,128]` (per-head RMSNorm on q and k; no positions).
   - **dense:** document-causal softmax over all earlier tokens.
   - **tree:** fold heads: q `[B·8,S,2,128]`, k, v `[B·8,S,1,128]`; per folded row: 512 blocks of 512 tokens →
     32,768 concepts (k-means of ~8 keys, no gradient; statistics n, μk, σ², μv with gradient) → level 2: 4,096 nodes
     → level 3: 512 → level 4: 64 → level 5: 8 (fan 8; never across documents); each query: its block and the one
     before (exact), 4 sinks, ≤ 512 opened tokens (scan → re-rank 512 → best 128 concepts), the summaries of every
     node not followed (follow 4–64 drawn in training, 64 at test; 0 opened on summaries-only rows); unfold to
     `[B,S,16,128]`.
   - × sigmoid(gate(x)) → output projection.
4. Final RMSNorm → head 100,352, cross-entropy in chunks of 8,192 positions (the logits of a whole row never exist).

## 4. Inputs & data
- **Mix:** `m21mix_xl1_natrep` (S3, 3.6B SmolLM2 tokens; 600M drawn for the stage), long phase, rows 262,144, rules
  `doc` (books, usgpo, doab) and `stream` (PDFs, code, arXiv, DCLM-edu, Nemotron-CC HQ). Re-tokenized with `dolma2`
  (eos 100257 starts every document, as eot 0 did) into uint32 shards; the manifests by `run_e33n.py manifests`.
- **Collator:** the shared causal-LM collator (`data/data_collators.py`); `doc_ids` reach the model, which restarts
  the recurrent layers and masks every read per document.
- **Held-out:** the mix's own eval rows (books / usgpo / doab) for the trainer's eval loss; the release spans
  (`spans_64k.json.gz`, text with character offsets, so any tokenizer reads the same characters).

## 5. Loss & objective
Next-token cross-entropy only (z-loss off; Ai2 used 1e-5, kept available as `--z_loss`). No auxiliary loss: the
summaries learn through the summaries-only rows (E41's measured recipe).

## 6. Config & launch
- **New flags:** `--model_family graft --graft_base <hub id> --graft_revision main --graft_read tree|dense
  [--graft_log_scale_ref N]`; the read's flags are E41's (`--par_global_read concept --concept_tree true
  --concept_block 512 --concept_per_block 64 --concept_sinks 4 --concept_top_k 512 --concept_sum_len 16384
  --tree_follow 64 --tree_route descent --tree_row_mix 0.0,0.6,0.4 --tree_row_draw step --tree_closed_read sumonly
  --tree_scan true --tree_sparse true --tree_rerank 512`; `nn/olmicro.py` `E41_READ` holds the same values).
- **Optimizer:** `--optimizer adam` (AdamW β 0.9 / 0.95, WD 0.1), peak 5e-5, `linear` schedule, 5 % warm-up,
  gradient clip 1.0, bf16, gradient checkpointing, 4 rows a step (one per card), ≈ 572 steps.
- **Launch (to be written):** `infra/aws/jobs/e42_stage.sh {graft|control}` (sync, `uv pip install
  flash-linear-attention==0.5.2`, data from S3, train, checkpoints to S3, evaluations); home smoke
  `scripts/e42_smoke.sh`.

## 7. Tests & smoke
- `tests/test_olmicro_graft.py` (CPU, 10 tests, passing): chunked delta rule = recurrence; packed rows read as
  alone (dense and tree); no new weights; step 0 with every concept opened = the base (logits and loss); the bounded
  graft trains and never reads ahead; save / load.
- `scripts/e42_check_olmicro.py` (P0): ours vs Ai2's code — 450M, CPU fp32, 1,024 tokens: loss equal to 1e-6, top-1
  agreement 100 %, max logit difference 6e-5 (2026-12-19). Tokenizer ids identical to Ai2's.
- To add: a CUDA test (`fla` path = PyTorch path on packed rows; bf16 vs fp32 loss on an 8k text), the step-0 cost
  of the bounded read on the release spans (P1), the home smoke (P3).

## 8. Risks
- **Eight trees per layer.** The read runs once per key/value head (8 × 3 = 24 reads a forward against E41's 4):
  time and memory at 262k may be 2–3× E41's per token. *Signal:* the smoke test's tokens/s and peak memory; *lever:*
  a choice shared across heads (follow-up), or the 450M (8 heads of 128 too, half the weights).
- **The bounded read costs the base inside its window** (dense attention is the ceiling there). *Signal:* P1 before
  any training; the spec's no-harm marks after it.
- **Recurrent layers already carry the far past** in a fixed state, so the summaries may get little to do. *Signal:*
  the summaries' share on the hybrid (attention layers' far read only).
- **Packed rows:** Ai2 trained with no document masking; restarting at document starts is what every test sees, but
  it is a small change of the base's training condition. *Signal:* the dense control's loss at step 0 vs the base.
