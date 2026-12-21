# E43 — Memory graft: our tree of summaries as the long read of a pretrained modern model (Olmicro-810M)

- **Status:** **done 2026-12-21, mixed** (criterion 2 not met, criterion 1 a narrow edge; see Result). Approved 2026-12-19 ≈ 20:30 UTC: the author set a **budget cap of $2,000** for E43's paid runs (graft,
  control, evaluations; estimate ≈ $480–610). Launched 2026-12-19: graft `e43-graft` i-06b134d089faee6f6 (spot
  g7e.24xlarge, us-east-1c, ≈ $9.20/h, 20:37 UTC, max 60 h; converts the mix on its CPUs first); control `e43-control`
  i-0034668955a2d4dc9 (on-demand g7e.4xlarge at $4.00/h: no 1-card spot capacity in any zone at 20:40 UTC; 20:41 UTC,
  max 90 h). Rows of 131,072, the 810M; results to s3://mrcogito-train-093337158062/runs/e43/{graft,control}/.
  Both trained from 20:44 UTC (the mix converted on the graft node in 5 min). **Measured speed, 21:14–21:44 UTC:**
  graft ≈ 72 s per step of 4 × 131k (≈ 7,300 tokens/s, 0.55 ms per token per card, faster than the 0.75–0.95
  estimated): 1,144 steps ≈ 23 h ≈ $210; control ≈ 48 s per step on its one card: ≈ 15 h ≈ $61. Held-out every
  286 steps (a quarter): graft at step 0 2.1558 (4 rows of 131k); its quarter check falls ≈ 02:30 UTC on 20 Dec.
  Projected in all with the tests ≈ $350–450 of the $2,000 cap.
  **Quarter check passed 2026-12-20 ≈ 02:40 UTC (step 286, 12 held-out rows of 131k, cross-entropy per token):**
  graft 2.1558 → 1.9547 (0.201 better than its step 0: kill criterion not met, training continues). Control on the
  same rows: 2.2162 at step 0 (the base's own dense attention at 131k is 0.060 worse than our read before any
  training) → 1.9500 at step 286: the control has closed that gap and sits 0.005 ahead of the graft (a tie at this
  point). No NaN; gradient norms 1.0–1.5. Pace with evaluations: graft ≈ 75 s/step (end of training ≈ 20:15 UTC
  20 Dec), control ≈ 52 s/step (≈ 13:00 UTC 20 Dec). Spend at 02:55 UTC: graft 6.3 h, control 6.2 h ($25); the
  graft's spend file books $12.14/h (the dearest zone) where us-east-1c bills ≈ $9.20/h, so ≈ $58 real, ≈ $83 in all.
  **Half-way, 2026-12-20 ≈ 08:55 UTC (step 572, same 12 rows):** graft 1.9371, control 1.9296 (control 0.0075 ahead,
  up from 0.0047 at the quarter; control at step 858: 1.9151). Inside 131k the control's dense read sees every token,
  so this is the ceiling the graft approaches, not the test it must win; success criterion 2 (128k better than the
  control) is not met so far. No NaN; gradient norms 0.7–1.9. Graft pace ≈ 77 s/step: end of training ≈ 21:10 UTC.
  **Control trained, 2026-12-20 12:45 UTC** (16.0 h; final in runs/e43/control/final/); its node ran its tests and
  the base's, all eight failed, and it stopped at 13:00 UTC ($65 in all). Three causes, fixed on the branch:
  (1) far reads: torch's `causal_lower_right(w, L)` hides an uninitialised (2, w, L) float tensor (128 GB at a 32k
  window over 512k keys) that a 128 GB node cannot give (`lower_right_bias`, tested); (2) the 7 core tasks (batch 64
  × 126 tokens): Inductor sends queries shorter than 128 to its flex-decoding kernel, which has no valid configuration
  on RTX PRO 6000 cards (sm_120): such queries now take the main kernel there; (3) 64k documents: about 20 documents
  in, the 128 dynamo recompiles ran out and eager flex needed 53 GB: the tests now allow 2,048, as the other AWS
  evaluation jobs do. A tests-only node (`e43_stage.sh control …`, final model from S3, events in
  events_tests.log) reruns the control's and the base's tests, a chain per model, short tests first; at
  12:51–12:56 UTC no g7e of 1–2 cards and no p5.4xlarge had capacity in any zone; at 13:14 UTC `e43-tests`
  i-09d9c365a01926679 (on-demand g7e.12xlarge, 2 cards, $8.29/h, us-east-1c, max 30 h) started: control on card 0, base
  on card 1.
  **Control and base tests, 2026-12-20 13:15–14:07 UTC (the rerun node; all three fixes work on RTX PRO 6000):**
  7 core tasks (zero-shot, mean accuracy): base 64.50 %, control 64.58 % (a tie; every task within 1.1 points;
  WikiText word perplexity 15.93 → 15.31). 64k documents (55 held-out spans, last 4,096 tokens, bits per byte, lower
  is better): base 0.5324 with 1k of context → 0.4835 with the full 61k; control 0.5128 → 0.4715 (0.012 better than
  the base with the full past, 0.020 with 1k: the stage on our mix helped everywhere); the far past swapped for another
  document's: base 0.5089, control 0.4997, so the document's own far past is worth 0.025 / 0.028. Far read without the
  test-time scale, later digits of 56 at 512k / 1M / 2M (chance ≈ 5.6): base 5 / 1 / 0, control 19 / 5 / 0, whole
  numbers 0 of 8 for both (Qwen3.5-0.8B's 31 / 15 / 6 is the success mark). **With the test-time scale (16:05 UTC),
  later digits of 56 at 512k / 1M / 2M / 4M:** base (scale at 65,536) 17 / 18 / 5 / 6, whole numbers 1 / 1 / 0 / 0
  of 8; **control (scale at 131,072) 51 / 42 / 37 / 13**, whole numbers 5 / 3 / 3 / 1: the matched dense control
  alone passes Qwen3.5-0.8B's mark at every length, so criterion 1's bar is the control's 51 / 42 / 37. The node
  stopped at 16:06 UTC (2.9 h, ≈ $24).
  **Graft at three quarters (step 858, 15:00 UTC):** 1.9236, control 1.9151 (control 0.0085 ahead; 0.0075 at half).
  **Added 2026-12-20 15:30 UTC for the closing tests (spec measures the job lacked):** the 128k documents (15
  held-out documents of 128k+: gutenberg 4, arxiv 1, doab 8, usgpo 2; no hansard document is that long), built by
  the 64k set's recipe (`long_context_compare.py prepare --span 131072`; the 64k rebuild matched the stored set byte
  for byte), in data/longctx_release/spans_128k.json.gz; RULER 13 tasks at 4k–32k, 50 documents each (the path
  checked on the laptop's CPU with the 450M base: needle 2 of 2 at 4k). The job takes `spans128`, `ruler` and an
  ALSO list of models; after the graft's own tests, one node runs graft, control and base on 128k documents and RULER
  (plus whatever of the graft's tests failed), a card per model.
  The graft node runs the old code after training: its core tasks will most likely fail the same way (its short
  rows read through flex too) and get the same rerun; its far reads use the tree read.
  **Graft trained, 2026-12-20 20:55 UTC** (24.2 h; final in runs/e43/graft/final/). Held-out loss (12 rows of 131k)
  at steps 0 / 286 / 572 / 858 / 1,144: graft 2.1558 / 1.9547 / 1.9371 / 1.9236 / **1.9170**, control 2.2162 /
  1.9500 / 1.9296 / 1.9151 / **1.9093** (control 0.0077 ahead at the end). Its node's core tasks failed as predicted
  (the flex-decoding error); its 64k documents and far reads ran. The closing node `e43-close` i-02361d9288b3cfd6b
  (on-demand g7e.12xlarge, $8.29/h, 21:10 UTC; `e43_stage.sh graft … core,spans,spans128,ruler control,base`, events
  in graft/events_tests.log) reruns them with the fixes: graft and base chains on card 0, control on card 1.
  **Graft far read (tree read, later digits of 56, 8 texts each):** without the test-time scale (01:50 UTC, 21 Dec)
  **35 / 39 / 42** at 512k / 1M / 2M, whole numbers 1 / 3 / 1 of 8 (control 19 / 5 / 0, base 5 / 1 / 0): the only
  model whose score rises with length. With the scale at 131,072 (02:12 UTC) **52 / 45 / 32**, whole numbers 3 / 2 /
  1 (control 51 / 42 / 37): the scale helps the graft at 512k and 1M and costs it 10 digits at 2M. **4M not
  measured:** out of memory on the 96 GB card while building the 4M row's summaries (`groups_from_spans`, peak
  91 GB already at 2M; 1,424 s per 2M text, ≈ 2.6× per doubling). Criterion 1, judged before the remaining tests:
  above Qwen3.5-0.8B's 31 / 15 / 6 in both settings; against the control at the same setting, far above without the
  scale and 5 digits below at 2M with it; each model at its best (graft 52 / 45 / 42, control 51 / 42 / 37), above
  by 1 / 3 / 5 digits, less than one text's worth (7 digits) at every length: **a narrow edge, not a clear pass**.
  **Other graft tests (closing node, 21:21–22:24 UTC):** 7 core tasks 64.25 % (base 64.50 %, control rerun 64.58 %,
  the same as on the first node): within 0.25 points of the base. 64k documents, bits per byte with the full 61k:
  graft 0.4732, control 0.4715, base 0.4835 (graft 0.010 better than the base: criterion 3 met; 0.0017 behind the
  control). 128k documents (15 held-out, full 127k): graft 0.4660, control 0.4639 (graft 0.002 behind: criterion 2
  not met against the control; the base's 128k pending). Control RULER at 4k / 8k / 16k / 32k (13 tasks, 50 each):
  0.761 / 0.702 / 0.675 / 0.619. The graft node stopped at 02:13 UTC (29.6 h, ≈ $272 at ≈ $9.20/h spot).
  **Closing node cut, relaunched (21 Dec):** the first closing node hit its own 8 h cap (MAX_HOURS 8, my setting) at
  05:10 UTC with the graft's RULER and the base's chain unfinished (≈ $66; its events kept as
  graft/events_tests_close1.log). Relaunched as `e43-close` i-031038b82817f08fa (on-demand g7e.12xlarge, 05:39 UTC,
  20 h cap); its fixed ALSO list re-ran the control's 128k and RULER first, which delayed the base's chain.
  **Graft RULER (16:13 UTC, 13 tasks, 50 each) at 4k / 8k / 16k / 32k: 0.748 / 0.709 / 0.696 / 0.617** (mean 0.693);
  the control's rerun on the same node 0.766 / 0.700 / 0.671 / 0.619 (mean 0.689; first node 0.761 / 0.702 / 0.675 /
  0.619): a tie, the graft 1.8 points behind at 4k and 2.5 ahead at 16k. The bounded read costs nothing measurable
  inside 32k. The graft's RULER took 8.1 h against the control's 2.1 h (generation through the tree read, one row at a
  time). **Base 128k documents (16:15 UTC): 0.7580** bits per byte with the full 127k (0.4779 with 28k): the base
  breaks past its own 64k, where the graft (0.4660) and the control (0.4639) hold. Criterion 2: better than the base
  by 0.29, behind the control by 0.002, **not met**. **Base RULER (17:47 UTC): 0.768 / 0.698 / 0.680 / 0.622**
  (mean 0.692): base, control and graft all within 0.4 points on the mean, so neither the long-row training nor the
  tree read moved RULER inside 32k. The closing node finished at 17:47 UTC (12.2 h, ≈ $101). E43 spend so far
  ≈ $528 (graft node 272, control node 65, first test node 24, first closing node 66, second 101) + the 4M nodes.
  **4M far read, fixed (21 Dec 11:2x UTC):** the streamed tree read rebuilt the summaries over the whole row every
  64k window (≈ 3.8 KB a token a head row); the sliced build from the 10M streamed-read work (built a chunk of blocks
  at a time, the same summaries field for field; test G7b in tests/test_olmicro_graft.py) replaces it (`--slice_blocks
  256`). The 4M rows are the battery's (512k–4M draws, `--compute 4194304`), the same texts the control and the base
  read. No 2- or 4-card g7e had on-demand capacity 11:30–16:30 UTC; launched instead as four one-card nodes, one
  quarter of the 16 rows each (`far4m - plain:0/2` … `scaled:1/2`, events in graft/events_far4m_*.log), each row's
  result uploaded as it lands. 8M is out of reach on one 96 GB card for any model here without moving the kept
  keys off the card (3 attention layers × 8 heads × 128 × 2 × 2 bytes ≈ 12 KB a token: ≈ 96 GB at 8M).
  **4M far read, all 16 rows (spot g7e.4xlarge × 4 in us-east-1c at ≈ $2.38/h, 16:33–21:16 UTC, ≈ $45):**
  4,200–4,250 s a row, peak 92.7–93.7 GB of the 96 GB card (the sliced build fits, barely). **Later digits of 56:
  plain 10, scaled 12** (chance ≈ 5.6), whole numbers 0 of 8 in both; control (scaled) 13, whole 1; base (scaled) 6.
  Per text: the graft read the number planted last (depth 8 of 8, ≈ 260k tokens before the question) 7 of 7 in both
  settings and sits at chance on the other seven (plain 3 of 49, scaled 5 of 49); the control likewise read that
  number 7 of 7 and 6 digits elsewhere. **At 4M graft and control tie: both read only the nearest number.** The
  distance alone does not explain it: graft plain at 2M read the number planted first (≈ 1.9M back) 7 of 7, at 4M
  one ≈ 790k back (depth 7 of 8) 1 of 7; so past 2M the whole length blurs the read; the
  test-time scale set at 131k for 131k training rows is one candidate (untested). (After the first 8 of 16 rows,
  19:40 UTC, the count stood at 1 of 56: each part read its deeper numbers first.)
  **Diagnosis, a size bug ruled out (21 Dec 18:00–19:47 UTC, spot g7e.4xlarge, ≈ $6.5):** the 4M row's kept keys hold
  8 × 4.0M × 128 = 4.1e9 numbers, past 2^31; the 2M row's 2.04e9, just under; so a kernel indexing with 32-bit
  offsets would read 2M and fail at 4M. Job step `thresh`: two rows of 2.25M (depths 1 and 5 of 8) read whole (past
  2^31) and only their last 2.05M tokens (under it, the needle inside): **5 / 14 and 4 / 14 later digits with the
  same answers** (" \"", "1", "000", "9" both times at depth 1; "4", "762" at depth 5). Crossing 2^31 changes
  nothing: the 4M collapse is the model's read, not the code. (A per-row read written for the case, the same states
  in its exactness test, was dropped unused.) 2.25M already reads worse than the 2M battery (9 of 28 on these four
  reads against 42 of 56): the graft's far read falls off between 2M and 4M.
  **Closed 2026-12-21 21:25 UTC:** every planned measure is in and no E43 node runs. E43 spend ≈ $580 of the $2,000
  cap ($528 above + diagnosis ≈ $6.5 + 4M nodes ≈ $45). Result below.
  **P0 passed 2026-12-19 15:2x UTC** (450M, CPU fp32, 1,024 tokens: loss equal to Ai2's code to 1e-6, top-1
  agreement 100 %, largest logit difference 6e-5; tokenizer ids identical). P1–P3 queued on Odra cards 0 / 2 behind
  the main session's jobs (≈ 17:15 UTC).
  **Speed, 2026-12-19 17:32–17:58 UTC (Odra, RTX 3090, 450M):** a training step of the graft runs at ≈ 830 tokens/s
  at 16k and ≈ 800 at 32k (dense: ≈ 9,000); peak 11.7 GB at 16k, 14.9 GB at 32k, out of memory at 64k. The tree
  attention layer takes 6.4 s forward + backward against 0.10 s dense (the recurrent layer 0.08 s): the base has 8
  key/value heads of 128 in each of 3 attention layers, so a step makes 24 tree reads of 128-wide keys where E41's
  makes 4 of 64. Inside the read: the re-rank's member gathers 28 %, opening 12 %, softmax 5 %, concept build
  0.4 %; chunks of 2^30 elements instead of 2^28 are 17 % faster (`MC_SPARSE_CHUNK_LOG2`, the AWS job's default
  30). Base held-out loss on the smoke rows at 32k: 2.3307.
  **Smoke test passed, 2026-12-19 18:00–19:47 UTC (Odra, 450M, 100 steps of 4 × 16k, the same rows for both
  arms):** held-out loss (12 rows of 16k) at steps 0 / 25 / 50 / 75 / 100: graft 2.3062 / 2.3169 / 2.3140 / 2.3108 /
  2.3091; matched dense control 2.3060 / 2.3121 / 2.3097 / 2.3064 / 2.3048. Both rise ≈ 0.01 at the first evaluation
  (the base meets our mix) and come back; no divergence; the graft ends 0.0043 above the control, inside the 0.01
  mark. Inside 16k the dense read is the ceiling and two fifths of the graft's rows read summaries only, so a small
  gap there is expected. The graft trained at ≈ 1,300 tokens/s on the real rows (100 steps in ≈ 84 min, without the
  evaluations), against 830 on one random 16k document in the bench.
  **Memory, 2026-12-19 19:30 UTC (810M, one training step, RTX 3090):** lean checkpointing (the feed-forward block
  in slices of 16k, the recurrent output norm recomputed; the same math) takes the graft's peak to 16.9 / 19.3 /
  21.9 GB at 16k / 24k / 32k (before: 17.9 GB at 16k, out of memory at 32k). Still ≈ 325 KB per token, most of it the
  base's own recurrent layers (the dense 810M: ≈ 340 KB per token; with lean checkpointing ≈ 255): ≈ 92 GB at 262k,
  too tight for a 96 GB card. Holding the layer boundaries in host memory saved only ≈ 13 KB per token (16.7 / 19.0 /
  21.5 GB; dropped). **Rows of 131,072 instead of 262,144** (decided 2026-12-19 20:30 UTC, before any paid run):
  graft ≈ 50 GB, control ≈ 43 GB.
- **Serves:** Vision priority 2 (about 10M tokens of context through a read whose cost does not grow with the text)
  and the meridian21 goal; protocol row S1 ("does the recipe carry to a stronger base; short skill bought, not
  trained"), with a modern base instead of SmolLM2-360M at the author's request.
- **Asked for by the author (2026-12-19, his words):** "spin another agent and traning for graft our memory onto
  other modern model (not SmolLM it is old) - smollm v3, qwen, deepseek ? What would be the best model for such
  experiment, I would like to see how our memory improve the model itself".
- **Implementation plan:** [E43_plan.md](E43_plan.md)
- **Alignment page:** `docs/3_Evaluations_and_Baselines/e43_architecture.html`
- **Owner / dates:** Krzysztof Sopyla · opened 2026-12-19 · trained 2026-12-19 → 20 · evaluated 2026-12-20 → 21 ·
  closed 2026-12-21
- **ID:** a new family: a different body (another lab's pretrained 810M weights and tokenizer) carrying E41's memory.
  First written as E42 (2026-12-19 15:27 UTC); the 0.5B from-scratch session had committed E42 25 s earlier
  (`E42_concept_tree_05b`, branch `claude/tree-05b-8ec331`), so this experiment is **E43** (renumbered 2026-12-19
  ~16:10 UTC; E43 checked unused on every local and origin branch, every worktree and the side-session notes).

## The question, in one line
How much does our memory improve a strong modern small model **itself**: same weights, same tokenizer, the same
amount of extra training, with and without the tree read in its attention layers.

## Why this base (checked 2026-12-19)
**Ai2's Olmicro-810M** (`allenai/olmicro-810m-base`, Apache-2.0, Nov 2026; Hub config and Ai2's recipe file read):
15 layers = 12 Gated DeltaNet (linear recurrent) + 3 gated full-attention layers (layers 4, 9, 14), **no
positional encoding anywhere**, hidden 1,024, 16 query / 8 key-value heads of 128, feed-forward 8,192, vocabulary
100,352 (`dolma2`), 64k window; 1.62T tokens in three stages (1.42T at 8k, 100B mid-training, 100B at 64k), every
intermediate checkpoint public. AdamW (β 0.9 / 0.95, WD 0.1); stage 3: peak 2e-4, linear decay to 0, 64 rows of 64k
per step, documents packed best-fit with no document masking.

- **It already has our shape.** Our 141.5M model is local layers + one reading layer with no word positions. Olmicro
  is recurrent layers (a fixed-size state, any length) + three attention layers with no word positions. The graft
  replaces exactly the three layers that read the whole past, nothing else; their keys carry no position, as our
  read requires.
- **No new weights.** Our tree has no parameters (the concepts are k-means groups of the layer's own keys; their
  statistics carry the gradient into the layer's projections). The grafted model has exactly the base's 810.4M
  weights, so every difference is the read.
- **Step 0 is the base.** Our read is one softmax over the exact local window, opened tokens and summary entries
  whose logit (`log n + q·μk/√d + |q|²σ²/2d`) is the Gaussian estimate of their members' summed attention, with
  the members' mean value. With every branch followed it equals dense attention (a unit test); bounded, it is an
  approximation of the base's own attention, measured before any training (pre-flight P1).
- **Why not the others.** Qwen3-0.6B: all 28 layers carry rotary positions and a 32k window, so a graft must first
  turn some layers into position-free reading layers and the rest into local ones (a large change to the base
  before our memory does anything), and its data is closed (no matched control). It is the second base if E43
  works. Qwen3.5-0.8B: a multimodal wrapper, 248k vocabulary, already reads 262k. SmolLM3: 3B (≈ 5× the cost).
  DeepSeek: no model under 1B. SmolLM2: old (the author).
- **Which checkpoint: the final one (`main`, after Ai2's 64k stage), not the one before it.** The brief proposed
  grafting onto the stage-2 checkpoint and comparing with Ai2's stage 3. That is not a matched control: stage 3 is
  100B tokens, our stage ≈ 0.6B (160×; Ai2's earliest stage-3 checkpoint is already 21B). From `main`, the base has
  the best long training Ai2 could give it, and our own dense control on the same rows isolates the memory.
  (Stage 2 + graft vs Ai2's stage 3 stays a possible later run: "our memory with 1 % of the long tokens".)

## Hypothesis
Grafting the E41 tree read into Olmicro-810M's three attention layers and training **every weight** for one 256k
stage (0.6B tokens, two fifths of the rows read through summaries only) gives the model a far read to 2M tokens
(planted numbers at 512k / 1M / 2M above Qwen3.5-0.8B's 31 / 15 / 6 later digits of 56 **and** above the same model
trained on the same rows with its own dense attention), 128k documents better than both, and no harm inside the
base's window (core 7 tasks within 0.5 points, 64k documents within 0.005 bits per byte), because the base's
recurrent layers already carry the local text and the tree adds an addressable, bounded read of the far past that
neither dense attention nor a fixed-size state gives past the training length.

## Builds-on
- **Foundation:** E41's tree read (`nn/concept_tree.py`, `nn/concept_memory.py`: `build_concepts`, `build_tree`,
  `row_reads`, `tree_read_sparse`, per-document root scoring merged from `tree-read-per-doc`), the shared trainer
  (`training/train_concept_pretraining.py`) and the data loader (`data/bin_token_dataset.py`). New, reusable and
  config-selected: a host-model family (`--model_family graft`) that loads a pretrained Olmicro checkpoint into our
  own PyTorch implementation and swaps its attention layers' dense read for the tree read; 32-bit token shards for
  vocabularies over 65,536.
- **Init:** `allenai/olmicro-810m-base`, revision `main` (= `stage3-step0023842`). Smoke test: `olmicro-450m-base`.
- **Baselines:** (1) the base itself, dense attention, on our whole harness (measured in pre-flight P2);
  (2) **the matched dense control**: the base trained on exactly the same rows, steps and optimizer, its attention
  unchanged; (3) rivals already on our harness: Qwen3.5-0.8B (core 62.5 / RULER 16k 0.790 / documents 0.712; far
  read 31 / 15 / 6 of 56 at 512k / 1M / 2M), Qwen3-0.6B (60.5 / 0.679 / 0.732), our interim 141.5M model
  (48.13 / 0.489 / 0.776; far read 56 / 50 / 50).
- **How it differs from E36 (October, the only earlier graft).** E36 froze SmolLM2-360M and trained only a separate
  10.6M writer that pooled 512-token spans into one vector each; it recovered 18–27 % of the raw text's gain. Here
  (a) nothing is frozen: every weight trains, which our protocol found is the condition for summaries that carry
  content (writer-only training failed, part 0, B2); (b) there is no writer: the summaries are statistics of the
  base's own keys and values, so they start as an estimate of the base's attention instead of a vector the reader
  has never seen; (c) the summaries share one softmax with the exact window and opened tokens, so the base's
  attention, not a new pathway, reads them; (d) the recipe is the one measured on our 141.5M model
  (summaries-only rows, natural long documents, one 256k stage, nothing short after).
- **Nearest published work.** RecSA (preprint 2611.07232): a tree of summary keys sharing one softmax with exact
  tokens on Qwen3-4B, RULER 60.5 at 1M after 0.62B tokens at 32k. Its keys are distilled from a frozen dense teacher
  with no gradient through the choice, and it found LM-loss training of the summaries worse than mean pooling. E43
  trains the summaries by the LM loss through summaries-only rows (our measured recipe), on a hybrid base, at 256k.
- **Materially new:** our memory on a body we did not train (a pretrained hybrid of linear recurrence and attention),
  with the dense control that says how much of any gain is the memory and how much the extra long training.

## The architectural bet
- **Where:** layers 4, 9 and 14 (the base's full-attention layers). Their projections, per-head query/key norms,
  sigmoid output gate and output projection are the base's. Only the read between them changes: one fp32 softmax
  over the query's own 512-token block and the block before (exact, causal), the document's first 4 tokens, at most
  512 opened tokens (scan of every closed concept, re-rank 512 by the best member's own score, width 128), and a
  summary entry for every readable node not followed, at every level of the tree. Reads stop at document edges.
- **Heads:** each of the 8 key/value heads builds its own tree from its own keys and makes its own choice; its query
  heads (2 in the 810M, 1 in the 450M) read it. This is today's one-head read applied per head (the heads folded
  into the batch), not a new read. A shared choice across heads is a later speed lever, not part of this bet.
- **Recurrent layers:** unchanged; their state restarts at every document start in packed rows (the condition every
  test sees: each test text starts from a fresh state).
- **Training:** every weight; one stage, rows of 131,072 tokens (262,144 until 2026-12-19 20:30 UTC, before any paid
  run: a 262k row of the 810M graft needs ≈ 88–91 GB of a 96 GB card), on exactly our 256k stage's mix
  (`m21mix_xl1_natrep`, re-tokenized for the base: the documents decoded from our shards and encoded with `dolma2`,
  so the same documents and the same held-out exclusions): natural long documents in three quarters of the rows
  (books 19.5 %, government documents 15 %, open-access books 10.5 % one document per row; PDFs 18.75 %, code 7.5 %,
  arXiv 3.75 % packed) and short high-quality web text packed into the other quarter (DCLM-edu 10.9 %, Nemotron-CC
  high quality 14.1 %); each optimizer step draws one read for all its rows (`tree_row_draw step`, as E41's stage):
  bounded (follow 4–64) on three fifths of the steps, summaries-only on two fifths (`tree_row_mix 0,0.6,0.4`); each
  query block scores only its own documents' roots. Nothing short after the long stage (protocol v2.3). **The
  budget is 0.6B tokens of the base's tokenizer** (≈ 1,144 steps × 4 rows × 131,072), drawn from the re-tokenized
  mix.
- **Tree depth:** a 131,072-token row closes 254 blocks, so training builds the levels up to ≈ 30 entries per head
  (16,256 / 2,032 / ≈ 250 / ≈ 30); the levels above are read only at test time, as in E41 past 262k. Reaching 2M is
  then the same 16× stretch E41 made from 262k to 4M.
- **Optimizer:** AdamW β (0.9, 0.95), WD 0.1 (none on embeddings), gradient clip 1.0, peak LR 5e-5 (a quarter of Ai2's
  stage-3 peak, as the base sits at the end of a decay to zero), 5 % warm-up, linear decay to 0; 4 rows of 131,072
  per step (524k tokens), ≈ 1,144 steps for 0.6B tokens; bf16, gradient checkpointing (lean: feed-forward in slices).
- **Test time:** the attention layers' queries × max(1, log(p + 1) / log ref) at document position p, ref = the
  model's own last training length (the base 64k; the control and the graft 128k), our measured test-time scale.
  Every model is reported with and without it, so the comparison past the window is not won by a trick the others
  were denied.
- **What a query reads, and what grows:** a query reads a bounded set (≈ 1,024 exact window + 4 sinks + ≤ 512
  opened + about two thousand summaries at 1M), whatever the length; the scan that picks what to open scores every
  closed concept (one per ≈ 8 tokens), so its cost per query grows linearly with the text, as in E41.
- **The control:** identical rows, read draws ignored, steps, optimizer and seed; its three attention layers stay
  dense (document-masked flex attention) at 131,072.

## Why this is not a safe retread
E36 grafted a frozen reader with a new writer; E43 grafts no new weights and freezes nothing. Every E41 result so
far was on bodies we trained ourselves from scratch at 141.5M on ≈ 66B tokens; whether the tree read transfers to a
body trained by someone else on 1.62T tokens, with linear recurrence doing most of the local work, is untested
anywhere (RecSA used a plain transformer and a distilled router). The analogy: a reader who already knows the
language well (the base) is given an index of a library (the tree) and learns to use it in one term.

## What we measure (base · matched dense control · graft; every number on our release harness)
| measure | what it tells | how |
|---|---|---|
| 7 core tasks, board (BLiMP, ARC-Easy, WikiText-2) | short skill kept | lm-eval, our harness |
| RULER 13-task mean at 4k / 8k / 16k / 32k | inside the window: what a bounded read costs | `evaluation/run_lsa_suite.py` |
| documents at 64k and 128k (bits per byte, last 4,096 tokens of 55 held-out spans) | long text, cross-tokenizer | `evaluation/long_doc_loss.py` / `long_context_compare.py` |
| the summaries' share of the far past at 128k | do the summaries carry the document | on a hybrid: (attention layers read the far past only through summaries − attention layers read only their local window) / (full read − local window), the recurrent layers seeing everything in all three, so the share is the attention layers' far read only |
| far read: planted 7-digit number on repeat-free text at 128k, 256k, 512k, 1M, 2M, 4M (8 texts each) | the read past the window | `scripts/e41_long_needle.py` path. **Digits right of 56** (8 texts × 7 digits), teacher-forced, counted per digit: the base's tokenizer groups up to three digits in a token, so a predicted token's characters are compared digit by digit with the true token's (equal to our one-digit-per-token count for SmolLM2 and Qwen); and RULER's own scoring (generate, look for the number), whole numbers of 8 |
| read cost at 1M: peak memory and seconds per text | why a bounded read matters | same runs |

## Pre-flight (free, before any paid run)
- **P0 — our implementation is the base.** Our PyTorch Olmicro (dense read) against Ai2's Hugging Face code
  (Transformers 5.12+, flash-linear-attention) on the same 8k text: next-token loss within 1e-3, top-1 agreement
  ≥ 99.5 %. Gate for everything after it.
- **P1 — step 0 of the graft.** No training: the tree read in place of dense attention on 16k / 64k documents and
  RULER 4k / 16k. With every branch followed it must equal the dense read (unit test, ≤ 1e-4 relative); bounded,
  the gap is reported as the price of the read before training. If it is above 0.05 bits per byte at 64k, the read
  settings (width, re-rank, follow) are checked before the smoke test.
- **P2 — the base on our harness** (all the measures above; the far read as far as a 24 GB card allows densely,
  ≈ 1M; 2M and 4M dense on a 96 GB cloud card with the evaluation runs).
- **P3 — smoke test, 450M on Odra** (cards 0 and 2, under their lock files): the graft trained 1,000–2,000 steps on
  rows of 32k–64k (what fits 24 GB) from the same data; throughput, memory, and held-out loss against its step 0
  and the base. *Revised 2026-12-19 17:59 UTC, before it ran:* at the measured ≈ 830 tokens/s, 1,000 steps of
  4 × 32k would hold a card ≈ 44 h; the smoke is 100 steps of 4 rows of 16k (6.6M tokens, ≈ 2.2 h, warm-up 5 %,
  linear decay), held-out every 25 steps, with the base on the same rows at 16k. Step 0 at 16k (12 held-out rows,
  2026-12-19 18:00 UTC): base 2.3060, untrained graft 2.3062, a gap of 0.0002, so at 16k the read costs nothing
  before training and the half-the-gap mark cannot tell anything; the matched dense control is trained on the same
  100 steps beside it (≈ 12 min), and the smoke is judged against it (kill criteria).

## Success criteria (set before running; all on the 810M after the stage)
1. **Far read:** later digits of 56 at 512k / 1M / 2M above Qwen3.5-0.8B's 31 / 15 / 6 **and** above the matched
   dense control at each length. Ceiling: the same recipe on our 141.5M reads 56 / 50 / 50, so the mark is far
   below what the read has reached.
2. **Long documents:** 128k bits per byte better than both the base and the control.
3. **No harm in the window:** 7 core tasks within 0.5 points of the base; 64k documents within 0.005 bits per byte
   of the base (the base's dense read is the ceiling there).
- **Reported, not gated:** RULER 4k–32k gaps to the base and control (a sparse read inside the window may cost
  points; we report the price), the summaries' share at 128k (our 141.5M: 55 %), the read cost at 1M, 4M far read.

## Kill criteria (set before running)
- **P0 fails** (loss off by more than 1e-3): fix the implementation; nothing else runs.
- **Smoke test** (revised 2026-12-19 18:08 UTC, before the graft's first training evaluation: at 16k its step-0 gap
  is 0.0002, so closing half of it means nothing): the graft's loss diverges, or its held-out loss after the 100
  steps is more than 0.01 above the matched dense control's after the same 100 steps: stop and report before any
  paid run.
- **Paid run:** at a quarter of the stage, the graft's 128k held-out documents are not better than its own step 0:
  stop (≈ a quarter of the cost spent).
- Any NaN or loss spike that does not recover within 20 steps: stop.

## Plan
- **Data:** `m21mix_xl1_natrep` (3.6B SmolLM2 tokens on S3, 600M of them drawn for the stage) re-tokenized with
  `dolma2` into 32-bit shards by `scripts/retokenize_mix.py` (decode each document, encode again; SmolLM2's
  byte-level tokenizer round-trips). Built on Odra's CPU (free; Odra pulls the shards through presigned links), then
  copied to S3 from the laptop. Ai2's own long data (Longmino) is not used: it holds no document past 64k.
- **Compute:** pre-flight and smoke on Odra (free). Paid: spot RTX PRO 6000 nodes (96 GB cards: a 131k row of the
  810M graft needs ≈ 50 GB, more than an L40S's 48), training then the evaluations on the same node (2M / 4M dense
  reads for base and control need a 96 GB card).
- **Cost (re-estimated 2026-12-19 20:20 UTC from the Odra measurements; the first estimate was ≈ $300–600):** the
  read costs about the same on both bases (each has 8 key/value heads of 128 in 3 layers; a training step at 16k:
  810M 773 tokens/s, 450M 832, RTX 3090), so the 450M would save ≈ 5 %, not half: the 810M stays. The tree layer per
  token grows ≈ 11 % per doubling of the row (0.34 ms at 16k, 0.42 ms at 64k, forward + backward); rows two fifths
  summaries-only (≈ 28 % cheaper): ≈ 1.5 ms per token at 131k on a 3090, taken as 0.75–0.95 ms on an RTX PRO 6000.
  Graft on one spot `g7e.24xlarge` (4 cards, $9.28/h on 19 Dec): 0.6B tokens in ≈ 31–39 h, ≈ $290–360, + the mix
  conversion, tests and spot interruptions ≈ $60: **≈ $350–420**. Control on one spot card (`g7e.4xlarge`,
  $2.5–3.7/h; the account's spot quota of 128 vCPUs holds one 4-card and one 1-card node; dense ≈ 0.36 ms per token
  at 131k on a 3090), its training and the base's and its own tests one after another: **≈ $130–190**. **In all
  ≈ $480–610; cap asked: $700.** The graft's first hour measures the real speed: stop if it projects above the cap.
- **Memory (810M, one training step measured to 32k on a 3090, then extrapolated):** lean checkpointing, graft
  ≈ 310–325 KB per token, control ≈ 255: at 131k ≈ 50 GB and ≈ 43 GB on 96 GB cards (262k: ≈ 88–91 GB, too close).
- **Launch (after the go-ahead):** `MC_SPOT=1 bash infra/aws/launch.sh e43-graft <hours> "infra/aws/jobs/e43_stage.sh
  graft" claude/memory-graft-1e4c3e g7e.24xlarge`, then (once the graft node is converting the mix) the same with
  `control` on `g7e.4xlarge`.
- **New foundation code:** `nn/olmicro.py` (the Olmicro body in plain PyTorch, Gated DeltaNet via
  flash-linear-attention with document restarts, loads Ai2's safetensors); a `graft` model family whose attention
  layers call `tree_read_sparse` per key/value head; 32-bit shards in the data builder and loader; an lm-eval / RULER
  / long-document adapter for the family. All config-selected; nothing forks the trainer.

## Follow-ups (only after a positive result)
Qwen3-0.6B as a second base; the carry across the three reading layers (later layers also read where earlier ones
looked; our 4M lever, 29 → 48 later digits); a shared choice across key/value heads for speed; grafting onto Ai2's
stage-2 checkpoint against their 100B-token stage 3.

## Result
- **Runs:** graft `e43-graft` (spot g7e.24xlarge, 4 × RTX PRO 6000, trained 2026-12-19 20:44 → 2026-12-20 20:55 UTC,
  1,144 steps of 4 rows × 131,072 = 600M tokens) and matched dense control `e43-control` (g7e.4xlarge, same rows,
  steps and seed, 16.0 h), both from Ai2's Olmicro-810M; the base itself untouched. Finals in
  s3://mrcogito-train-093337158062/runs/e43/{graft,control}/final/; W&B offline on the nodes (not synced), events
  and held-out losses beside them. Results: `docs/2_Experiments_Registry/results/evaluations/E43_memory_graft/`.
  Report: [E43 run report](../../2_Experiments_Registry/run_reports/e43_memory_graft_20261221.md). Spend ≈ $580 of
  the $2,000 cap.
- **Criteria:** (1) far read: above Qwen3.5-0.8B's 31 / 15 / 6 at 512k / 1M / 2M in both settings (plain 35 / 39 / 42,
  scaled 52 / 45 / 32); above the control far without the test-time scale (control 19 / 5 / 0), but with it the
  control reads 51 / 42 / 37, and each model at its best leads the control by 1 / 3 / 5 digits, less than one
  number: **a narrow edge, not a clear pass**. (2) 128k documents: graft 0.4660, control 0.4639, base 0.7580 bits per
  byte: far better than the base, 0.002 behind the control: **not met**. (3) no harm: core 64.25 vs 64.50 %, 64k
  documents 0.4732 vs 0.4835: **met**. Reported: RULER 4k–32k means 0.693 / 0.689 / 0.692 (graft / control / base):
  a tie; 4M far read 10 / 12 of 56 (control 13, base 6): a tie with the control, both reading only the nearest
  number. Kill criteria never tripped.
- **Verdict: mixed** (lifecycle done_failed: the decisive criterion 2 failed and criterion 1 is not a clear pass).
  The tree read transfers to another lab's pretrained hybrid with no new weights, costs nothing inside the window and
  gives a far read that grows with length without any test-time setting; but the same 600M-token long-row stage with
  the base's own dense attention, plus a one-line test-time scale, reaches about the same far read at 512k–4M and the
  same documents at 128k. On this base the gain over the base comes from the long-row stage, not from the memory.
