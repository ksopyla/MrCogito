# MrCogito — Research Agenda (living)

**Updated:** 2026-11-22 · The daily driver for *current* work. Overarching direction: [vision_and_goals.md](vision_and_goals.md). Results ledger: [master_experiment_log.md](../2_Experiments_Registry/master_experiment_log.md). Specs: [experiments_specs](../experiments_specs/).

> This is **research / exploration** — the direction is genuinely open. This file
> stays small on purpose: how we work, the immediate focus, and a neutral record
> of what we've learned. It is **not** a committed multi-step plan, and nothing
> here is a final verdict.

## How we work (the process — this is the point)
- Go back to fundamentals. Make **small, well-defined increments** — one change at a time.
- One to a few active experiments, each with a frozen spec in
  `docs/experiments_specs/ahead/<ID>.md` (hypothesis · builds-on · single change ·
  success/kill criteria).
- Build on the **existing foundation**; reuse and extend it, don't fork a script per idea
  (see `.cursor/rules/project-overview.mdc`).
- Treat every past run as **evidence that improved our understanding**, not as success or failure. Keep conclusions tentative.

## Guiding direction (open)
We still follow the [Vision](vision_and_goals.md): compress sequences into concepts and **reason in latent space**, working toward a multimodal / audio model eventually. *How* we get there is unsettled and under active exploration. Latent-space reasoning stays a central interest — likely explored with a different approach than before.

## Current focus
- **2027-01-01 — E42d v2, a memory that points, pastes and follows (draft; the author on E42c's results: "current
  results are not acceptable … the reasoning chain for 2 facts, 3, 4, 5 facts should be at the 80 % level at least.
  Please remember all the use cases").** The model writes what it looks for (`Find` / `All` / `Check`), its reading
  layer points at far passages, the tool pastes their stored words beside it, and it quotes one and goes to the next
  fact, one hop at a time; a retrieval loss trains the pointer. Chains of 2 – 5 facts need the pointer right on
  ≥ 89 – 96 % of hops. Use cases, each with a held-out test: a user's actions in long system logs, a character's
  timeline in a novel, described acts and claim checks in detective fiction, 1,000 patients' dated histories. E42c's
  lessons folded in: every link a checked quote, chains of 1 – 6 links, "not found" rows; start from the base model
  with 40 % plain windows and a pull toward the base. Compared with word, embedding and hybrid search as the pointer in
  the same loop, Claude in the loop. 600 steps on Odra card 1, $0; Claude ≈ $550 (Opus 5.6) or ≈ $280 (Sonnet 5.6).
  Pre-flight: chains of 2 – 5 links with every fact nearby (running 2027-01-01). Spec
  [E42d](../experiments_specs/ahead/E42d_quoting_memory.md) · page
  [e42d_architecture](../3_Evaluations_and_Baselines/e42d_architecture.html).
- **2026-12-30 → 31 — E42c, train the reader where it reads: done (partial).** concept-tree-490m-126.9bt fine-tuned
  300 steps on question windows against a kept memory of 256k – 1M-token documents (Odra card 1, $0). Far literal
  recall 68 → 86 % and a far name copied whole 10 → 67 % (both marks met); chains in its own written steps 0 → 32 %
  for 3 links (met) but 12 % for 2 links (missed: after the first link it makes up further links); other words
  (far 0.4 → 8 %) and lists and counts missed. Cost: GSM8K −2.8 and 1 – 2 % worse bits per byte on long documents
  (the gain from long context halves); core-7, TriviaQA, RULER (+0.03) and 4M planted numbers (50 → 54 of 56) hold
  or improve. Spec
  [E42c](../experiments_specs/done_success/E42c_far_recall_written_steps.md) · report
  [e42c run report](../2_Experiments_Registry/run_reports/e42c_far_recall_written_steps_20261231.md).
- **2026-12-24 — E42a, a looped teacher teaches the looped student (pilot done 2026-12-25; asked for by the author: "think about
  how to increase our evaluation metric … You need to beat Qwen with our architecture").** From
  E42's 80B trunk, mid-training on reasoning-dense public data (maths 25 %, question formats 13.5 %, code 11 %, worked
  solutions 12.5 %) with distillation from Ouro-1.4B (a looped 1.4B model that uses our tokenizer), the student's
  T-pass forward pulled toward the teacher's exit after T passes. A two-arm pilot at equal dollars (≈ $200 with the
  data build) decides whether the teacher pays; the main stage (≈ $1,400) would replace E42's web trunk extension.
  Aim: GSM8K 5.3 → ≥ 30, MATH-500 8.6 → ≥ 16, MBPP 4.4 → ≥ 15. Spec
  [E42a](../experiments_specs/ahead/E42a_looped_teacher_reasoning_midtraining.md).
  **2026-12-25 pilot (≈ $199):** the new data alone lifts GSM8K 7.2 → 36.2 in 3.4B tokens (MMLU and core-7 flat;
  a 13-token overlap scan of the whole phase rules out test contamination); the teacher loses to the same dollars
  spent on more tokens. Our MATH-500 figures run ≈ 3 points above clean (118 of 500 problems are in the training
  text). BBH (31.0 → 26.3, chance 26.1) and BoolQ (64.5 → 53.0) fell in the data arm.
  **2026-12-25 main stage planned** (author: "plan the main stage, add more code to increase the coding and agentic
  work"; plan [E42a_plan](../experiments_specs/ahead/E42a_plan.md); **launched 2026-12-25 18:59 UTC** after the
  author's "Build and launch", the new data rescanned clean first, ≈ 24 h on two H100 nodes, kill check at 12B): 45B
  tokens from the 80B trunk, no teacher, warmup-stable-decay, ≈ $1,300; m21mix_v8 with code 11 → 24 % (8.3B new
  tokens: rewritten Python files, HumanEval-shaped functions, request → solution pairs, output prediction,
  notebooks) and 5 % agentic data (tool calling, coding-agent trajectories) in one plain-text tool format; a
  token-level test filter on every source; new measures (fixed HumanEval, BFCL function calls, When2Call,
  CRUXEval) with Qwen3-0.6B-Base scored in the same harness.
- **2026-12-19 — E42, the 0.5B concept tree from scratch (asked for by the author: "train on AWS the 0.5B model from
  scratch ... add the reasoning data ... aim high"; spec drafted, waiting for his go-ahead and a budget cap).** About
  0.49B weights, deeper and thinner than the 141.5M (proposed 40 layers of width 1,024, decided by a free shape screen on
  Odra), the SmolLM2 tokenizer kept (measured: the best under 80K saves 3.4 % of tokens), two loops (the memory loop's
  carry trained; a thinking loop over the upper 8 layers run 1–3 times), reasoning traces 15 % of a 150B-token trunk
  from step 0, then the decay and one 256k stage of the interim recipe. Marks: 7 core tasks ≥ 55 %, planted numbers at
  4M ≥ 48 of 56 and at 10M ≥ 21 of 28 with no test-time switch. Estimate $2,050 – 3,750 on one 8 × H100 spot node.
  Spec [E42](../experiments_specs/ahead/E42_concept_tree_05b.md) · alignment page
  [e42_architecture.html](../3_Evaluations_and_Baselines/e42_architecture.html).
- **2026-11-26 — E41, the tree concept model (asked for by the author: "Build and train 150M … go all in", AWS up
  to $2,000; in build and checks, first 150M run next).** Concept memory's concepts become the leaves of a tree of
  exact summaries (512 → 4k → 32k … tokens per container); a reader walks it top-down and reads what it does not
  follow as summaries; a small reasoner over the tree's nodes corrects summaries, writes a plan and predicts the next
  block's concept codes; training rows close the book at a drawn level (NCM's nested dropout). Every new part starts
  as an identity, so run 1 trains stages 2–3 from concept memory's stage-1 weights on the recall recipe and compares
  like for like with the recall run. First readout on the released model, no training (16k rows): the tree read with
  every node followed is concept memory exactly; following 16 nodes per level keeps about 90 % of the far read's
  value with 173 summary entries instead of about 930. Pass marks: 64k documents ≤ 2.281 (recall run 2.291), RULER
  13-task mean ≥ the best of our models at each length. Spec
  [E41](../experiments_specs/ahead/E41_tree_concept_model.md) · plan
  [E41_plan](../experiments_specs/ahead/E41_plan.md) · alignment page
  [e41_architecture.html](../3_Evaluations_and_Baselines/e41_architecture.html).
- **2026-11-26 — E37f, closed-book practice (spec written at the author's request; waiting for the alignment
  checklist; nothing built).** Measured against cutting the document to its last 1k tokens, concept memory's
  summaries alone are worth −0.091 nats per token at 64k: worse than no far past, while the exact rereads make the far
  past worth 0.142. A summary is a plain average of about 8 tokens' values, and training never needs it because the
  best 512 tokens are always reopened. E37f trains a third of the rows with nothing reopened and a third with 64
  tokens, so the loss reaches the far past only through the summaries; a second version adds E37's shelved reasoner
  (shelved when the book was always open). Retrofit of the released 150M model on Odra, paired with E40's control,
  about one day, $0. Deciding mark: summaries alone beat the 1k cut by ≥ 0.057 at 64k (40 % of the far past), no
  harm ≤ 0.010. Spec [E37f](../experiments_specs/ahead/E37f_closed_book_practice.md) · alignment page
  [e37f_architecture.html](../3_Evaluations_and_Baselines/e37f_architecture.html).
- **2026-11-25 — E40, depth-mixed read: closed, K3 tripped (verdict Watch; home cards, $0).** DeepCrossAttention's
  depth mixes do not help the trained 150M concept-memory model as a retrofit: both the reading-layer-only mixes and
  Google's 2-DCA on every layer tie a paired control on 64k documents (all differences under 0.003 nats per token).
  The author's question is answered by the pre-flight: the concepts' summaries alone carry 18 % of what the memory
  read is worth at 64k (24 % at 16k), the word-for-word reads the rest, and the skips amplify the read. No
  from-scratch run. Spec [E40](../experiments_specs/done_failed/E40_depth_mixed_read.md) · report
  [e40_depth_mixed_read_20261125.md](../2_Experiments_Registry/run_reports/e40_depth_mixed_read_20261125.md).
- **2026-11-22 — E39, living concepts: a new reading-layer memory at 150M (approved by the author for build,
  pre-flight checks and training; nothing built yet).** Concept memory ties the topic index on single needles and
  on long text but loses when one answer needs several far items (all values of one key 0.34 against 0.64 at 8k).
  E39 regroups the reading layer's memory the way text is written: contiguous spans of 1–16 tokens cut where
  neighbouring keys stop resembling each other, and document-wide concepts that each span joins or founds (no
  blocks of equal groups, no bank). A reader scores concepts first, opens the best spans of the best 32 (512
  tokens) and reads one summary per concept for what it did not open. No new weights; the loop of 4 passes stays;
  the concept reasoner and the concept tree are later stages. Same recipe as the other four 150M models
  (`m21mix_v2`, 11.5B tokens, seed 42). Before the paid run: three checks on the released concept-memory model (is
  there a span signal, is the diagnosis right, how do concepts grow); the 30M screen first planned was withdrawn by
  the author the same day ("Skip it"), an early reading at step 2,000 of the paid run stands in. Pass marks: the four
  multi-item RULER cells at 8k and 16k ≥ 0.40 (concept memory 0.25, topic index 0.54), long-document loss within
  0.010 / 0.020 nats of concept memory at 16k / 64k, single needles kept. Budget cap raised to $5,000. Spec
  [E39](../experiments_specs/ahead/E39_living_concepts.md).
- **2026-11-14 — E38, two 100M models on a modern data mix (approved by the author, in build).** The two best
  reads of E37 (concept memory `e37a`, the LSA port), unchanged, on `m21mix_v1`: the SmolLM2 tokenizer, 11.5B tokens
  in three length stages (8.0B at 4k web-heavy with code, math and rewritten text; 3.0B at 16k with 60 % long
  documents; 0.5B at 64k), and 9–15 % rows whose answer sits thousands of tokens back (multi-hop libraries from
  2WikiMultihopQA, planted-fact lookups in real books). Every source is public and built on an AWS node, no laptop
  step. Pass marks in bits per byte against the E37 models on the same documents. Engineering pass the same day
  (branch `eng-100m`, CHANGELOG 2026-11-14): cache, tuning and architecture branches merged; `--fast` trains the
  100M models 39–50 % faster on a home card; a document is read once and questions are answered from its cache.
  Spec [E38](../experiments_specs/ahead/E38_long_budget_mix.md).
- **2026-11-12 — E33t, the catalogue read: stages A–D done.** The notes only
  index the text (never read), balanced filing, an index loss, the budget filled by tokens. Stage A: letting loop
  passes revisit notes (`catalogue_reuse`) lifts 71 → **91 %** of the window→dense gap at 16k (LSA port 95 %), level
  with LSA at 64k, best 128k loss. Stage B: 64 notes per page (`catalogue_reuse_n4`) wins narrowly over 32; 16 is too
  few. Stage C (home, $0 AWS): a 0.1B-token 64k stage lifts the gain over the window control past 128k; after it n4
  gains **0.178** nats at 256k (LSA port 0.157; four documents), level with LSA up to 128k; passwords stay rare (≤ 2/20
  at 128k, LSA 1/20 at 1M); the two-level search loses as a test switch (trained two-level arm deferred). Stage D
  (n4 at 100M on the E37 full protocol, AWS, done 2026-11-12 06:19 UTC, about $100): with the standard 16k recipe and
  no 64k stage it trails the LSA port by 0.02 nats up to 64k and 0.065 at 128k, where its notebook's value drops to
  0.065 nats (0.15–0.21 up to 64k); RULER 0.231 / 0.183 at 4k / 16k (LSA port 0.255 / 0.209, e37a 0.185 / 0.136);
  core a tie (41.6). Open: the 64k stage at 100M for the catalogue and the LSA port, the fair test of the 30M lead
  past 128k. Capability checks for the variant run on the home servers until about Nov 14. Spec
  [E33t](../experiments_specs/ahead/E33t_catalogue_read.md) ·
  [results page](../3_Evaluations_and_Baselines/e33t_results.html).
- **2026-11-07 — E37, concept memory: an encoder, a reasoner and a decoder read for 10M-token context
  (exploration program, draft spec; code + unit tests done, GPU check and 100M runs pending compute).** Encoder:
  each closed 512-key block of the reading layer grouped into 64 balanced content concepts with links to their tokens
  and additive statistics. Reasoner: a small looped transformer over the concepts. Decoder read: exact tokens for the
  concepts with the largest estimated attention mass (512 per query), one calibrated second-order kernel summary per
  other concept (log n + q·μ + |q|²σ²/2), every past token counted once. Stage A at 100M against dense, window, LSA's
  read (our port), notes-open and the e37 arms; pass mark ≥ 90 % of the window→dense gap at 16k with no fade to 64k.
  Branch `arch-10m`; spec [E37](../experiments_specs/ahead/E37_concept_memory.md).
- **2026-11-06 — E33p, a note-indexed exact read on the LSA testbed: stage 1 training (six arms, 30M, home
  servers).** E33n closed at 30M (see below): the far-context value of natural long text is exact copying, which notes
  cannot return. E33p uses the notes as the index (address keys tied to the reading layer's own raw keys) and lets each
  query open the raw tokens behind its 64 best notes (per-query choice, LSA's rule), against LSA's own read ported to
  the same 30M model and three retrained controls (dense now loops, as it should have in E33n), all with training
  instrumentation. Stage 0 passed 2026-11-06 (notes-open 0.79 × the full note read's speed); stage 1 launched
  2026-11-06 09:30 UTC (Odra: notes-open, pages-open, LSA-native; Polonez: dense, window, full read), runs in
  `Cache/e33p_runs/`. 15:41 UTC: the full-read control restarted from scratch (CUDA label assert at step ~35,
  09:35 UTC, cause not found; not an instrumented step, and dense and window passed the same batches); dense resumed from checkpoint-2048 (its
  first burst ended cleanly but lost exit code 3; the run script now detects that and resumes after a crash).
  18:24 UTC: a second seed (seed 1) of all six arms on one AWS spot node, 4 × L40S (`g6e.12xlarge`, ≤ $7.6/h,
  hard stop 36 h ≈ $275), the arms one after another, each on all four GPUs (new: one model on several GPUs, the
  three evals side by side, checkpoints in S3 so a spot interruption resumes); full-read control first, as it ends
  last at home. No on-demand H100 in us-east-1 since 2026-11-04; the us-east-2 quota request is still open.
  2026-11-07 07:20 UTC, first results (notes-open and full read: seed 1 on AWS; controls and LSA-native: seed 42 at
  home): share of the window→dense gap on positions ≥ 2k at 16k — LSA-native 99 %, notes-open 39 % (S1 mark 40 %),
  full read 6 %; notes-open fades 47 → 21 % from 4k to 64k (S3 fails), LSA-native 127 % at 64k. Measured limits:
  30 % empty notes, budget full for 8–19 % of queries (LSA 66 %), note summaries take 37 % of first-pass mass at
  8–16k, passes re-pick 37–47 % (LSA 18–25 %), 10.6k vs 17.6k (LSA) vs 25k (dense) tokens/s at 16k. Analysis and
  the proposed catalogue read (notes as index only + sinks, balanced filing, budget by words, new places per pass,
  no page overlap, two-level search, choice as a list): [e33p_vs_lsa.html](../3_Evaluations_and_Baselines/e33p_vs_lsa.html).
  Eval fixes (561fe26): RULER 16k ran out of memory on every arm (flex recompiled per generated token, fell back to
  eager), notes-open crashed at 128k (opening table > 2³¹ elements); finished runs rerun.
  Spec [E33p](../experiments_specs/ahead/E33p_note_indexed_exact_read.md).
- **2026-10-18 — E36, a trained writer for a frozen reader (SmolLM2-360M). S0 + S1 done on Polonez; the span
  ladder failed its pass mark.**
  - The frozen reader can take a whole 512-token span through one optimised key/value entry: 99.98 % of tokens,
    about 2,000 bits. One input vector carries only about 250 bits.
  - A 10.6M writer, trained task-free with continuation + 20 % reconstruction (0.59B row tokens per run), recovers
    18 / 22 / 27 % of the raw-text gain on books at 512 / 256 / 128 tokens per entry. The input way recovers 3 %.
  - An 8-layer 28.3M writer changes nothing. Facts do not cross: SQuAD with the passage only in memory is 9 %
    (8.8 % with no passage, 51.6 % with it in context).
  - **The writer is the limit:** its entries carry ~36–54 bits; an entry optimised within the same format
    carries 781.
  - **19 Oct — the improved writer:** reconstruction-first training at growing spans (64 → 512) makes entries
    carry 114–145 bits (from 32–48). Continuation recovered rises to 24.5 / 16.7 %. SQuAD from the own memory
    is 11 % vs 6.4 % from another document's. Attention pooling adds nothing. Still below the 50 % pass mark.
  - **21 Oct — S2 teacher matching** (KL to the reader with the raw text in context; SQuAD + SYNTH +
    book/PDF rows): SQuAD from memory 12.6 % vs 5.0 % from another document's (8.8 % with none, 51.6 % with
    the text). Continuation is unchanged (24.7 / 15.8 %). The student plateaus at KL 0.29: one ~130-bit entry
    per passage cannot hold what the teacher uses.
  - **22 Oct — 128 tokens per passage entry** (up to 8 entries per passage): SQuAD from memory 13.0 % (5.0 %
    from another passage's), KL 0.287. More entries per passage do not help.
  - **22 Oct — oracle check: the way in is the limit.** Entries optimised so the frozen reader rebuilds a passage
    word for word answer 9.4 % of new SQuAD questions (the trained writer 11.9 %, the passage as text 50 %).
    Entries fitted to the teacher on the other questions reach 13 %. The reader can recite from key/value
    entries of 128 tokens but cannot consult them.
  - Next (author's call): an oracle at finer entries (16 / 32 / 64 tokens), or a small reader adapter trained
    to consult entries.
  - Spec: [E36_frozen_reader_writer.md](../experiments_specs/ahead/E36_frozen_reader_writer.md) · note:
    [e36_frozen_reader_writer_20261018.md](../4_Research_Notes/e36_frozen_reader_writer_20261018.md).
- **2026-10-17 — Agent to agent through the notebook works (E33f, E33 trained as two agents).** Agent A keeps an
  E33 notebook of a document. Agent B never sees the document: it holds only its question and fetches A's best 4
  notes per read of its loop, for every answer token.
  - Results on documents of 16k–1M tokens, from about 20 fetched notes (5 KB down):
    - far lookup 97–100 %;
    - keyed 86–100 %;
    - word-for-word quotes 92–100 %;
    - 0 % with no notes or another document's notebook;
    - reading the whole 1M notebook: 42 % (lookup) and 0 % (quotes).
  - The trained 16-vector messages (E35) carried nothing in three runs.
  - Open:
    - B's requests (22–29 KB per answer) need compressing;
    - near facts and latest got worse;
    - one seed.
  - Spec: [E33f_notes_on_the_wire.md](../experiments_specs/ahead/E33f_notes_on_the_wire.md).
- **2026-10-14 — E33d, notes with a page distance (built; text runs handed to the text-checks session).**
  E33's notes carry no position, so it cannot tell which of two facts is newer (latest: 95 % at 1k, 22 % at
  4k, guessing 20 %). E33d adds one signed slope per read head, starting at 0, that lowers a note's score by
  the log of how many pages back it is; content matching is untouched. Pass: latest at 4k ≥ 60 %; stop: far
  lookup at 16k more than 5 points under E33. Spec [E33d](../experiments_specs/ahead/E33d_note_page_distance.md) ·
  plan [E33d plan](../experiments_specs/ahead/E33d_note_page_distance_plan.md).
- **2026-10-03 — E31c, the E31 notebook on plain text (designed and built; runs wait for go-ahead).**
  - **The change:** every token reads the notes of the windows that have already closed, plus the
    last 256 tokens verbatim. Slot keys are matched by content, relative to the reader. With
    default flags E31 and E33a are bit-identical; on the exams the answers read exactly the same
    notes.
  - **Plan:**
    1. a no-harm ladder check against E31;
    2. text at 16k (keyed recall in real text + long books), with a no-notebook control and a dense
       ceiling;
    3. length transfer to 256k.
  - No two-level notebook. The compression ladder (12, 16, 32 … tokens per note) comes after,
    one rung at a time.
  - Spec [E31c](../experiments_specs/ahead/E31c_text_memory_read.md) ·
    plan [E31c plan](../experiments_specs/ahead/E31c_text_memory_read_plan.md).
- **2026-10-01 — E31 chosen; E30 parked.** The E30 vs E31 limits study ([E31b](../experiments_specs/ahead/E31b_e30_vs_e31_limits.md),
  [interactive report](../3_Evaluations_and_Baselines/e31b_memory_study_report.html)) closed in favour of
  E31. Its stateful latents keep lookup and decoy retrieval to 128k, and the 4-hop chain only transfers in
  length with E31 plus the order code. E30 is parked: no further E30 runs for now, but the code stays in
  case we return to it as a cheap writer. **Focus: explore E31 further.**
  - Reasoning over the latents: one read does not do multi-hop. The query-side loop ([E33](../experiments_specs/ahead/E33_iterative_concept_reads.md))
    gave no gain; the latent-side loop and answer-side scratchpad are next.
  - More tokens per latent, toward 1M context: the *Cramming 1568 tokens into a single vector* direction
    ([arXiv 2502.13063](https://arxiv.org/abs/2502.13063)). Planned as a next experiment; it feeds the coarse
    level of [E32](../experiments_specs/ahead/E32_two_level_concept_memory.md).
- **2026-09-24 — Capability suite (the standard exams).** Every new architecture now runs
  the same graded exams (L0 learns at all … L4 multi-step reasoning, L5 language-like
  noise, L6 stretch) at 5M / 10M / 30M / 50M on Odra / Polonez, is scored against the
  recorded past results, and gets a scale-up verdict. On the recorded references E30's
  frontier is L1 (misses the 1024 lookalike). Spec
  [capability_suite.md](../engineering_specs/capability_suite.md).
- **2026-09-24 — E31 sliding-window latent memory (draft, awaiting go-ahead).** Review
  found E30 built a narrower write than its idea note: slots are weighted averages of
  token K/V scored from 16-token causal states, not addressed latents. The 1024 lookup /
  lookalike plateau (~26 bits) matches a salience wall (13 of 32 value letters visible to
  the writer) — hypothesis, pre-flight test in the spec. E31 builds the note's design
  (32 addressed latents per 256-token window, two-way context: page encoder vs BiXT).
  Pooling leak in the E30 write is latent (did not fire on ledger rows) — fix first.
  Probe Tier A metrics fixed 2026-09-24 (frozen E30 exams = recorded 64-bit exams;
  per-letter accuracy, eval SE, train-only throughput, warn-only pre-probe). Spec
  [E31](../experiments_specs/ahead/E31_sliding_window_latent_memory.md) · review
  [E30 built vs intended](../experiments_specs/ahead/E30_sliding_window_perceiver.md#built-vs-intended-review-2026-09-24).
- **2026-09-20 — E30 sliding-window Perceiver banks.** Exclusive prefix write is
  overlapping `K`-query CA banks (`C ∝ N`, coverage 8×, stride 0.75 W), not E21
  mean-pool. Fair control is concat frozen-mean. At ≥5M use LR **1e-3** (3e-3
  RankMe-collapses the write). Spec
  [E30](../experiments_specs/ahead/E30_sliding_window_perceiver.md) · plan
  [E30_plan](../experiments_specs/ahead/E30_sliding_window_perceiver_plan.md).
  <10M DNA protocol:
  [small_model_capability_protocol.md](../engineering_specs/small_model_capability_protocol.md).
  TinyHashed / extra SWA / latent mixer are **not** this bet.
  Width hunt 2026-09-21: 9.04M INDEX e30 **37 bits** beats e21 mean; MATCH 12 vs 19.
  **31M GPU 2026-09-22:** seq=512 MATCH e30 **47.6 bits** ≈ e18 48 > e21 44; SELECT@128
  e30 27.8 vs e21 8.8. E21-mean wall is gone at this width.
  **Limits 2026-09-22:** in-order chain @1024 e30 passes (40 bits) and e21 does not (4).
  Lookup wall is 512→1024.
  **Coverage 2026-09-22:** a 128-token window passes that chain; a 512-token window
  writes nothing. The chain is gone at 2048 tokens. The 50M full-read miss was
  undertraining (5e-5 restores it).
  [CPU](../2_Experiments_Registry/run_reports/e30_tiny_5m_9m_capability_20260921.md) ·
  [GPU](../2_Experiments_Registry/run_reports/e30_30m_gpu_odra_polonez_20260922.md) ·
  [limits](../2_Experiments_Registry/run_reports/e30_length_hardness_limits_20260922.md) ·
  [coverage](../2_Experiments_Registry/run_reports/e30_coverage_and_breadth_20260922.md).
- **2026-09-23 — E30 flow viz (no run).** Interactive HTML of the sliding-window write:
  tiny book (every token) and the 50M chain test (1024 tokens, 160 notes, reach 256).
  [e30_architecture.html](../3_Evaluations_and_Baselines/e30_architecture.html).
- **2026-09-17 — E18 vs E21 architecture viz (no run).** Interactive HTML of the real
  `perceiver_ar` split — uncompressed global KV (E18) vs exclusive r=16 slots after QUERY
  (E21), not a reasoning tower:
  [e18_e21_architecture.html](../3_Evaluations_and_Baselines/e18_e21_architecture.html).
- **2026-09-17 — E21 queue Wave B closed (CogitoProbe 1k; 4k skipped); GPUs idle.** Exclusive
  r=16 on CogitoProbe-bits (E28) hit K1: dense packed-answer acc **6.5% / 0.21 bits** on a 40-bit
  prize (need ≥75%); exclusive `fixed` recovered **0 bits**. Bind (E29) hop **4.4% / 0.078 bits**
  with no dense S0; colour-list gist also chance. Do not launch 4k/8k/32k. Do not relaunch Wave B.
  Extra-hop loops (E19) stay gated. Odra and Polonez GPUs idle. Specs
  [E28](../experiments_specs/done_failed/E28_exclusive_cogitoprobe_bits.md) ·
  [E29](../experiments_specs/done_failed/E29_exclusive_cogitoprobe_bind.md) ·
  [E19](../experiments_specs/ahead/E19_looped_slot_refinement.md).
  Wave A remains closed (MATCH miss):
  [E27](../experiments_specs/done_failed/E27_hybrid_key_anchors.md) ·
  [E26](../experiments_specs/done_failed/E26_prefix_ae_exclusive_slots.md).
- **2026-09-12 — E23 Exclusive concept channel (spec ready, not launched).** Parallel
  `perceiver_concept` language bet (exclusive mask + paying CE). Not replaced by the E21
  compressor queue. Spec
  [E23](../experiments_specs/ahead/E23_exclusive_concept_channel.md). Dense control for S3 must be
  rerun from scratch (E22's was lost).
- **Instrument first (zero GPU-days, before launch):** the far-repeat token mask on the E22 mix —
  what share of tokens is far-copyable, and does that share justify the ×8 weight (target: far-repeat
  tokens ≥ 10% of the weighted loss). The number goes into the spec's Plan before the run starts.

## What we've explored so far
- **2026-11-24 → 25 — E40, depth-mixed read (DeepCrossAttention as a retrofit of the 150M concept-memory model;
  Odra, 154M tokens per arm, $0): closed, K3 tripped.**
  - Concepts alone (summaries, nothing opened): 18 % of the memory read's benefit at 64k, 24 % at 16k, worse than a
    1k cut; switching only them off still costs 0.06. They complement the exact reads, they do not carry the far past.
  - Skips: the reading layer feeds layer 9 at +0.74, the rest near zero; the skips amplify the read.
  - Query / key / value depth mixes on the reading layer, and 2-DCA on every layer: whole-document loss and far-past
    gain at 64k within ±0.003 of the control; the mixes stayed near the identity. No harm, 0.96× speed.
  - Hints in both mixed arms, no marks: RULER multi-query +0.06 / +0.12 at 16k, 128k documents 0.005–0.008 better.
  - Spec [E40](../experiments_specs/done_failed/E40_depth_mixed_read.md) · report
    [e40_depth_mixed_read_20261125.md](../2_Experiments_Registry/run_reports/e40_depth_mixed_read_20261125.md).
- **2026-10-17 → 11-21 — E33 multi-hop on the text world, and E33s (written reasoning at 100M): closed; E33s canceled 2026-11-21.**
  - **What worked (30M, warm starts from one E33 run, one run each).** Each loop round trained to name the word its hop finds: compose 8 → 94 %, deduce 13 → 99 % at 4k. With no generator labels, answers that write their steps out, the steps then removed in stages: compose 92 %, deduce 99 %, latest 78 / 92 % at 4k / 16k (R2 and the written route, 19 Oct). Diagnosis note: [e33_text_multihop_diagnosis_20261017.md](../4_Research_Notes/e33_text_multihop_diagnosis_20261017.md).
  - **What did not:** count (17–31 % in every recipe); 3-hop compose (0 %); new sentence shapes (compose 5 %); far quotes (lost in the reasoning line). Nothing was trained from scratch.
  - **E33s.** Its real-data pre-flight (21–22 Oct) showed that real multi-hop QA cannot resolve 100M gates: a pretrained SmolLM2-135M reaches MuSiQue 4.7 % exact. The 24 Oct re-scope (30M from scratch on the text world, then 100M) was never launched. The project moved to real long documents with exact-read memories (E33n, E33p, E33t, E37, E38), which made its model and test bed out of date.
  - **Still standing:** a loop learns multi-hop only from step-wise supervision. The concept-memory reasoner, trained on next-word loss alone, added nothing (E37 e37b, 8 Nov).
  - Spec [E33s](../experiments_specs/canceled/E33s_written_chains_real_data.md) (canceled) · review [e33_multihop_review_label_free_20261018.md](../4_Research_Notes/e33_multihop_review_label_free_20261018.md) · results on the text capability board (frozen 2026-11-21).
- **2026-11-14 — E37c, two-agent split training (the concept-read 100M model fine-tuned on rows cut at random points; 0.2B tokens, one L40S, $9.06).**
  - Main pass mark missed: B with memory only finds 20 / 16 / 9 / 12 of 30 / 30 / 20 / 20 needles at 4k / 16k / 32k / 64k (marks 93 / 86 / 79 % at 4k–32k).
  - Same-document control (cuts off, everything else equal): the cuts are what teaches B to answer from A's memory — 37 against 17 of 70 at 16k–64k (p = 0.0002); untuned 28. The same training without cuts makes memory only worse.
  - The drop as one agent (92 → 77 of 100) comes mostly from the long-document training itself (no cuts: 82, p = 0.23 against cuts), as a growing habit of opening the answer with a blank line.
  - What was trained did move: the extra loss 32–127 tokens after a cut fell from 0.081 to 0.021; the no-cut model stays at 0.078. Cuts cost 0.019 of long-text loss at 64k.
  - Exam lesson: two unseeded runs drew different documents and moved a cell by 27 points; `--seed` added to the probe, all comparisons now paired.
  - Next, if two agents stay a goal: cut rows plus a guard on the answer format (for example question-shaped rows), not more 16k text alone. Spec
    [E37c](../experiments_specs/done_failed/E37c_two_agent_split_training.md) ·
    [run report](../2_Experiments_Registry/run_reports/e37c_two_agent_split_training_20261114.md).
- **2026-11-13 — Two agents from one trained 100M model, no training (eval only).** Agent A reads the document and
  keeps the reading layer's memory; agent B holds only its question and reads A's memory. Number needles in
  documents of 4k–64k tokens, 12–50 documents per cell, one seed.
  - With A's whole state B answers as one agent does (the same score in 23 of 24 cells).
  - With the memory alone B fails more as the document grows: 63 / 43 / 35 / 17–40 % at 4k / 16k / 32k / 64k for the
    concept read, where one agent finds 100 / 97 / 90 / 83–100 %. The models were never trained to start cold.
  - The memory plus A's caches for its last tokens recovers it: 93 % with 16 tokens at 16k, 95–100 % with 32–64
    tokens at 64k (106–213 KB on top of the memory). A preamble of B's own helps at 4k only.
  - No memory, or another document's: 0 %.
  - It saves B's reading time from about 32k tokens up (2 s against 9 s at 64k), not bytes: the memory is 1 KB per
    document token, about 220 times the text; 6–8 bits per number do as well as 16.
  - One input vector of the 100M model holds about 270–300 bits (exact text up to about 32 tokens); 16 vectors
    about 1,900 bits.
  - On essays the concept read itself finds 10 % past 4k, so there is nothing to hand over there; the LSA port keeps
    43–80 % with the memory alone against 50–95 % as one agent.
  - Open: a short fine-tune with the split in training (the E33f route, 0.3B tokens there), which needs separate
    side ids for the local layers because the concept and LSA reads require the message boundary off.
  - Code `nn/agent_split.py`, `scripts/a2a_split_probe.py`; numbers in `CHANGELOG.md` (13 Nov).
- **2026-11-05 — E33n, E33 notebook on natural long text at 30M (LSA testbed: FineWeb-Edu 4k trunk, LongDocs-lite 16k
  decay; home servers, ~66 RTX 3090 hours, AWS $0.17).** At 16k on positions ≥ 2k the dense ceiling beats the window
  control by 0.134 nats; the full note read recovers 5.5 % of that gap and the top-64 read 6.1 % (95 % ≤ 7.8 %) — the
  kill line was 15 %. Top-k costs nothing against the full read. A copy split shows 97 % of the gap sits on the ~10 %
  of tokens whose 4-gram occurred earlier only beyond the window; the notebook closes ~2 % of that part and nearly all of
  the tiny non-copy gap (0.007). Compressed notes carry gist, not exact text; the 30M dense model copies, so access, not
  size, is missing. Spec [E33n](../experiments_specs/done_failed/E33n_lsa_testbed_topk_notes.md) ·
  [report](../2_Experiments_Registry/run_reports/e33n_s30_lsa_testbed_20261105.md).
- **2026-10-05 — E33a read–think–reread loop (closed, inconclusive).** Looping "global read + one local layer" ×4 (tied) before the answer layer keeps every E31 capability: 17 suite tasks within 3 points of `e31_li_m1` (median of 3 seeds), lookup-2k 99 vs 98. On the 2k → 16k lookup curriculum both learn it on 2 of 3 seeds; at the 16k training length 98 vs 98; narrowly lower when read at 2k (88 vs 98) and at 16k on the ladder (94 vs 100). Reasoning is untested: on the parallel chains every model, dense included, sat at the guessing floor (44 / 41 / 39 %), because the read never learned to address the start node. [report](../2_Experiments_Registry/run_reports/e33a_reread_loop_20261005.md) · [diagnosis](../4_Research_Notes/e33a_loop_diagnosis_20261004.md) · [spec](../experiments_specs/done_failed/E33a_reread_loop.md).
- **2026-09-22 — E30 coverage and breadth (31M and 50M).** A 128-token window (coverage 4) passes the 1024 in-order chain (76% of answer tokens); a 512-token window scores 0 bits even with 64 questions per window. The same chain is 0 bits at 2048 tokens for both notebooks; the full read still passes. Far copy at 1024 is unsolved by the full read. The earlier 50M full-read collapse was too few steps at 1e-4: at 5e-5 it scores 99%, and the averaged notebook passes after a doubled budget. [report](../2_Experiments_Registry/run_reports/e30_coverage_and_breadth_20260922.md).
- **2026-09-22 — E30 length and hardness (31M and 50M, Odra + Polonez).** In-order 4-hop chain @1024: e30 **40 bits / 77%** vs averaged notebook 4 bits; at 50M / 1e-4 / 4800 steps the full read on that chain falls to 3 bits and e30 still passes (44 bits / 80%). That 50M full-read miss is superseded by the coverage report (slower step, longer budget). Lookalike @1024: full read 63 bits, e30 26 after a longer budget, average 19. Lookup @1024: only e30 moves (26 bits); @4096 and @16k everyone is at zero. A 3e-4 step at 1024 is a false kill. [report](../2_Experiments_Registry/run_reports/e30_length_hardness_limits_20260922.md).
- **2026-09-22 — E30 ~31M GPU (Odra 3×3090 + Polonez 4×3090).** H=960 4-layer. Seq=512 MATCH e30 **47.6 bits / 99.7%** ≈ e18 48.0 > e21 44.0; INDEX e30 63.1 ≈ e18 64. SELECT@128 e30 **27.8** vs e21 8.8 vs e18 31.3. 1e-3 zero-init at seq=256 is a false kill; 3e-4 + `--warm_residuals` restores. E21-mean MATCH wall is a <10M fact, not a 31M fact. [report](../2_Experiments_Registry/run_reports/e30_30m_gpu_odra_polonez_20260922.md).
- **2026-09-21 — E30 width hunt (CPU BAPO, concat frozen-mean e21).** H=128 3e-3: e30 INDEX 12 bits < e21 17; MATCH chance. H=384 3e-3 RankMe-collapses e30; 1e-3 restores. H=512 1e-3: e30 INDEX **37 bits / 73%** beats e21 14; MATCH **12 bits** vs 0.75× 5M e18 19. E18 MATCH 0-bit wall breaks at 5.16M (25 bits). [report](../2_Experiments_Registry/run_reports/e30_tiny_5m_9m_capability_20260921.md).
- **2026-09-16 — E28 exclusive CogitoProbe-bits @1024 (Wave B).** Dense packed-answer acc **6.5% / 0.21 bits** on a 40-bit prize; exclusive `fixed` recovered **0 bits** (`scaled` 0.003). Seq=4096 not launched. [report](../2_Experiments_Registry/run_reports/e28_exclusive_cogitoprobe_bits_20260916.md) · [spec](../experiments_specs/done_failed/E28_exclusive_cogitoprobe_bits.md).
- **2026-09-16 — E29 exclusive CogitoProbe-bind @1024 (Wave B).** One-hop `hop_friend_place` **4.4% / 0.078 bits**; `attr_color` **2.4% / 0.007**; dense S0 not run; props filler-shuffle Δacc **+0.13 pt**. Seq=4096 not launched. [report](../2_Experiments_Registry/run_reports/e29_exclusive_cogitoprobe_bind_20260916.md) · [spec](../experiments_specs/done_failed/E29_exclusive_cogitoprobe_bind.md).
- **2026-09-16 — E27 hybrid key-span anchors (DNA MATCH @512, 16-token pages).** Exclusive notebook recovered **3 bits** vs uncompressed **48**; collapsing the extra key tokens left the score unchanged (RankMe 1.12). [report](../2_Experiments_Registry/run_reports/e27_hybrid_key_anchors_20260916.md) · [spec](../experiments_specs/done_failed/E27_hybrid_key_anchors.md).
- **2026-09-16 — E26 prefix autoencoder on exclusive 16-token slots (same exam).** The slot reconstructs keys at **66%** and RankMe is **14.6**, but lookup recovered **1 bit** vs uncompressed **47**. [report](../2_Experiments_Registry/run_reports/e26_prefix_ae_slots_20260916.md) · [spec](../experiments_specs/done_failed/E26_prefix_ae_exclusive_slots.md).
- **2026-09-16 — E21 improvement queue frozen (no run).** Ranked specs E27→E26→E28→E29→E19
  (Wave A DNA, Wave B CogitoProbe). Pointer:
  [e21_improvement_queue.md](../4_Research_Notes/e21_improvement_queue.md).
- **2026-09-16 — E18/E21 vs dense diagnosis (append-only note).** Architecture (1-layer keys, mean-pool smear, exclusive leftover, CE that does not pay), not eval/DNA solvability. H1 partial only for MATCH-under-mean; H2 extra-hop is hops-only; H3 split (language CE weak, DNA bits real); E21 32k LM untested (`mean_seq` ~3.2k, checkpoints gone). [diagnosis](../4_Research_Notes/e18_e21_dense_baseline_diagnosis_20260916.md).
- **2026-09-16 — E21 literature synthesis (no new run).** Ranked Adapt levers
  and a 32k exclusive-channel eval protocol:
  [`e21_levers_from_literature.md`](../4_Research_Notes/e21_levers_from_literature.md).
  New reviews: [`information_bottleneck_latent_capacity.md`](../literature_review/information_bottleneck_latent_capacity.md),
  [`learned_kv_context_compression.md`](../literature_review/learned_kv_context_compression.md),
  [`latent_set_refinement.md`](../literature_review/latent_set_refinement.md).
  Does not freeze a spec.
- **2026-09-16 — E25 / E21 exclusive compressed read closed (`done_success`, mapped).** DNA USER_CORE walls vs dense and uncompressed E18 (models ≤10.8M). Copy survives 16-token means at seq=1024 and dies with E18 at 1536; lookup needs identity slots (`r=1`) past that; SELECT cliffs at 692 vs 696; extra hop is hops-only. Not a 1M-context result. Hunt markdown kept as the ledger (95 reports); wall plots grouped under `e25_plots/`. [research report](../2_Experiments_Registry/run_reports/e25_e21_dna_capability_report_20260916.md) · [plot index](../2_Experiments_Registry/run_reports/e25_plots/README.md) · [hunt catalogue](../2_Experiments_Registry/run_reports/e25_README.md) · [wall map](../2_Experiments_Registry/run_reports/e25_dna_s0_ladder_mapped_20260915.md).
- **2026-09-15 — Exclusive-slot <10M CPU law.** A 5.11M exclusive-scope notebook
  copies a 32-letter span through seq=1024 (95.9% @ 96k) versus param-matched 4.97M
  dense (97.1% @ 136k); the no-notebook control stays at chance. 16 tokens/page
  works; 32 misses. Multi-hop lookup is chance for both. Details:
  [run report](../2_Experiments_Registry/run_reports/exclusive_slot_under10m_law_20260915.md).
- **2026-09-13 — HARDER exclusive-slot scaling (first merge-to-dev snapshot; later cells closed 2026-09-14/15; CPU, 95% bar, hidden frozen at 256 / 5.11M).**
  Seq256 r=8 far_copy: A hits **95.0% at 96k examples**; C stays at chance; D hits 95% at
  ~65–72k. Seq256 r=32: A **87.9% at 256k and still climbing** (not a kill). Chain hops=3: A
  floor-killed at chance after 128k; D still in flight. Seq512 not started. LR 3e-3 (easy-end
  winner) floor-kills this geometry; frozen LR is **1e-3**. Do not shrink the model.
  [note](../4_Research_Notes/concept_slot_scaling_frontier_20260913.md).- **2026-09-13 — E24 GPU bridge (Polonez/Odra, right-align INDEX).** Seq=512 `far_copy`:
  E18 **100% / 63.9 bits** vs dense 99.7% (S1 pass). Seq=1024 `far_copy`: dense **99.9% /
  64 bits**, E18 **0 bits** (S1 fail). 512 `recall_single` at a *fixed* offset: dense 32 bits,
  E18 **0 bits** @2500 steps — the content wall is not “find the mark”. 4k spread is K1;
  4k right-align 16M once hit 74% (missed the gate by 1 pt). 
  [report](../2_Experiments_Registry/run_reports/e24_bridge512_bapo_ladder_20260913.md).
- **2026-09-13 — E24 tiny BAPO ladder (CPU, 0.59M).** Packed DNA rungs with a 75% dense control:
  E18 copies 63/64 bits (`far_copy` 99.2% ≈ dense 99.4%) and follows in-order hops (`chain_ordered`
  97.5%), but recovers **0 bits** on single-fact keyed recall (dense 99.2% / 31 bits). `select_1decoy`
  is a marker-type cue (E18 87%), not MATCH2. Shuffled chain and 2–3-item MATCH2 are uncalibrated
  (dense ~30–34%). Encoder-decoder at 0.8M is not a copy baseline.
  [report](../2_Experiments_Registry/run_reports/e24_tiny_bapo_ladder_20260913.md).
- **2026-09-12 — E22 Perceiver Concept LM (from scratch, 32k; killed same day).** First ledger design
  with positional slots (1 / 16 tokens), a transformer *over* the slots and a decoder with no raw route
  past its 1024-token segment, trained under plain CE (+5% keyed recall) to 0.44B tokens (88% of budget) on Odra. The
  array is **live** (Δ_none 0.25 nats, > 10σ) and **diverse** (RankMe 265/768, learned-query pooler
  alive), yet **arm A = arm C** on far tokens (4.167 vs 4.172; C is an 8-layer segment-only decoder at half
  the compute), passkey 0.0, keyed recall 4.8% vs a 3.5% floor. A `near`/`far` ablation added after the
  run decomposes the 0.25: **0.17 is document-level content present redundantly in every slot** (a
  document embedding — a wrong book's array beats no array at 16k–32k), **0.05 is the far slots'
  marginal — the memory the bet was about, flat from 1k to 32k**, 0.03 is a local bypass through the
  `cpos ≤ pos` mask (same-segment slots). Root causes: CE on natural text pays ≈ 0.05 nats for far
  context at this scale — the array captured exactly that and the S1 gate (0.30) was unreachable by
  construction; and the mask never made the array the only route for anything. Two laws added to the
  revisit synthesis' three: *the objective must pay for the channel* (gate on the far marginal, never
  Δ_none) and *exclusivity is two-sided*. Banked: the `perceiver_concept` family, the `near`/`far`
  instrument, `concept_xattn_scope`. Lost: the dense control (disk-full crash + cleanup-sweep bug).
  Spec [E22](../experiments_specs/done_failed/E22_perceiver_concept_lm.md) ·
  [report](../2_Experiments_Registry/run_reports/e22_pilot_verdict_20260912.md) ·
  [root cause](../4_Research_Notes/e22_root_cause_20260912.md).
- **2026-09-13 — the array *can* be addressed, and a zero-init artefact was hiding it** (CPU-hours,
  zero GPU-days, `data/symbolic_tasks.py` + `verification/symbolic_channel_probe.py`). On symbolic
  rows whose information floor is *exact* (`far_copy`, alphabet 4, floor 1.3863 nats), three arms:
  full raw access **0.0000** nats / 100% acc, segment-confined **1.3863** / 25% (pinned at the floor
  for 3000 steps — the task provably does not leak), and the array as the *only* route **1.1726** /
  42%. So the channel carries addressable far content — **the first positive evidence in this
  family** — but recovers only 15% of what raw access does. The write and mask are not at fault: the
  evidence moves the slots (`max|Δz|=1.68`) and the mask exposes exactly those slots, yet the answer
  logits are bit-identical at init. Cause: **two zero-init residual gates in series** on the concept
  path (`pooler.wo`, the only order-sensitive part of the write, and `xattn.wo`, the read's output),
  each one's gradient proportional to the other — so the channel's only early escape is the
  content-free *mean* of its slots, i.e. a document embedding. Seeding both recovers **17× more
  information at matched steps (3/3 seeds)** and removes a ~2000-step plateau. This plausibly
  reframes E22's headline result (0.17 nats of document content, 0.05 far marginal) as an **init
  artefact rather than an architecture limit**; magnitude is seed-variable at 1.3M params and must be
  re-measured at scale. Now config-selectable (`pcl_xattn_wo_init_std`, `pcl_pooler_wo_init_std`,
  default `0.0` = E22). **Consequence: every new read of a new memory must have a warm output
  projection, and the order-sensitive part of a write must be live at init.**
  [note](../4_Research_Notes/concept_channel_cold_start_20260913.md) ·
  [suite](../engineering_specs/symbolic_long_context_suite.md).
- **2026-09-13 — improved Arm A hits ~100% on 32-letter far_copy; the 49% was a dead LR schedule.**
  Same exam, warm init, exclusive scope. Binding knob is **examples under a live schedule**, not
  width: 1.35M reaches **99.9% at 96k examples** (two seeds), 0.38M at 112k, **0.12M at 136k**.
  E22's `r=16` still 99%s, at **184k examples** (~1.9×). A 3k OneCycle horizon on the same 96k
  examples stalls at 49% — the updates were enough, the LR died. Copying 8 letters (8× less loss
  per row) stays at chance: short answers starve the channel. Arm D needs ~64k examples / ~2 min;
  Arm A needs ~1.5× examples and ~5× wall-clock. Taking the array away after 99.9% returns chance.
  Not a language result. [note](../4_Research_Notes/symbolic_arm_a_100pct_limits_20260913.md).
- **2026-09-13 — the family's compute win is a constant, not an asymptote** (analytic, zero GPU-days,
  `analysis/geometry_cost_model.py`). The E22 geometry cuts decode state 192× (18 KB/token of dense KV
  → 96 B/token of array; 180 GB → 0.96 GB at 10M) and that *is* structural. But the *read* is dense —
  every token scores every visible slot — so cross-attention stays O(S²/r) and is 94% of arm A's FLOPs
  at 10M; the whole-model saving converges to `r·L_dense/L_dec` = **36×** at any context length. A
  selective top-k read raises the ceiling to `r²·L_dense/L_latent` = 1152× but then the full-causal
  latent stack becomes the wall; only with a windowed/hierarchical latent stack does the model become
  per-token-work bound (1288× at 10M and growing with S). **Consequence for the 1M/10M goal: a
  selective read and a non-global latent stack are not optimisations, they are requirements** — and
  since E22 showed the dense read fails to *use* far slots anyway, forcing it to name what it wants is
  plausibly the same fix twice. Design constraint for E23's successor; E23 stays one bet.
- **2026-09-12 — E18 / E18b (one global read):** a from-scratch 125M LM whose only unbounded layer is
  a single full-causal read. It is **free** (eval 3.790 vs matched dense 3.786, 1.02× throughput) and
  does exact **positional** retrieval (plain copy @32k offset 16k: **99.9998%**; cutting its reach two
  tokens short → 0.4%). But a model with **no read at all** reaches the same loss (arm C **4.091** vs
  arm A **4.090**), and placement does not change that (arm B, read at layer 7, also 4.090 and depended
  on 5.7× less): next-token prediction never supervises long-range addressing, so the read is *used but
  not useful*. E18b then tried to supply that gradient with dense-label keyed-recall rows: first-token
  accuracy moved 2.4% → 4.2% (5% mix) → 4.4% (+ value embedding on the read) → **4.49%** (100% task
  data, ~20× supervision), passkey 0.0 throughout. The **dense control on the identical task reached
  99.33% and transferred to passkey 0.725 @32k** — so the task is learnable at this scale and the
  architecture is the cause. Read structurally, the pilot is an encoder-decoder with a **1-layer
  encoder**, 1 cross-attention and a 12-layer decoder; we asked one local layer to produce keys
  discriminative enough to be content-addressed. Banked regardless: the context-extension protocol fix
  (weights-only restart at peak lr cost ~2%; resuming at ≤20% lr with decay gains ~12% at 32k), a
  reusable paired **reach-ablation** instrument, and a 1 KB/token cache that is 23× under dense.
  Specs [E18](../experiments_specs/done_failed/E18_perceiver_ar_v2_baseline.md) ·
  [E18b](../experiments_specs/done_failed/E18b_retrieval_trained_read.md) ·
  [verdict report](../2_Experiments_Registry/run_reports/e18_family_verdict_20260912.md).
  **One cheap open question:** move the read to mid-depth (`PAR_GLOBAL_POSITIONS=7` makes everything
  below it a 7-layer encoder, deepening queries *and* keys, with no change to the cache and no LM cost).
  Staged as `Cache/jobs/e18b_mid_taskonly.sh`, ~1.4 GPU-h, not launched.
  [E18c](../experiments_specs/ahead/E18c_concept_compressed_read.md) (compress the read's K/V) is
  **blocked**: it needs a functional retrieval channel, which we do not have.
- **E17e 300M closed (train 2026-08-22, eval 2026-08-25).** Late-half Δperm
  **0.104** CI [0.095, 0.114] on best `checkpoint-2660` (last **0.097** miss);
  RankMe **31.5–57.4** and eval_loss **2.464** passed; gen `real`@256
  **0.162/0.686** (`real=shuffle`). Starve lifted E17d's **0.044**, same
  gist-not-memory decay. **Do not launch 1B.** Do not another half-window in this
  ID. Spec:
  [E17e](../experiments_specs/done_failed/E17e_starved_local_window.md) ·
  [report](../2_Experiments_Registry/run_reports/e17e_starved_local_window_20260825.md).
- **E17d 300M closed (train 2026-08-17, eval 2026-08-18).** Late-bin 256–512 Δperm
  **0.044** CI [0.039, 0.049] missed ≥0.10; RankMe **43.2–76.8** and eval_loss **2.365**
  passed; gen `real`@256 **0.185/0.595** (`real=shuffle`). First-64 Δperm **0.75** is
  multi-bank (unlike E17c). **Do not launch 1B.** Spec:
  [E17d](../experiments_specs/done_failed/E17d_global_concept_assimilation.md) ·
  [report](../2_Experiments_Registry/run_reports/e17d_global_concept_assimilation_20260818.md).
- **E17c 300M closed (2026-08-15).** Carryless first-64 Δpermutation **0.594** CI [0.543, 0.645]
  cleared the registered ≥0.20 gate, almost entirely in bank 0 / layer 5. Geometry collapsed
  (RankMe **6.75**, bank 1 **1.84**) and normal-context Δpermutation_beyond **0.013** missed the
  0.02 stop, so **do not launch 1B**. Free-run `real`@256 **0.23/0.53** stays in the E17 family
  (`real≈shuffle`). Carry dropout only trains a block-boundary gist (see
  [five-whys](../4_Research_Notes/e17c_failure_five_whys_20260815.md)). Spec:
  [E17c](../experiments_specs/done_failed/E17c_depth_private_working_memory.md) ·
  [report](../2_Experiments_Registry/run_reports/e17c_depth_private_working_memory_20260815.md).
- **Still open / still wanted:** [E08 Concept-Flow reasoner](../experiments_specs/ahead/E08_concept_flow_reasoner.md)
  (latent reasoning composition — preferably on a platform that already carries
  concepts), diffusion revive from `parked/` if a materially new ingredient appears,
  and design-only [E11](../experiments_specs/ahead/E11_memtoken_concept_memory.md) /
  [E12](../experiments_specs/ahead/E12_perlayer_kv_prefix_concepts.md) /
  [E13](../experiments_specs/ahead/E13_layerwise_recurrent_kv_memory.md).
  Priorities shifted; exploration stays multi-path.
- **Background references:** E02-long remains the from-scratch semantic reference
  (STS-B 0.714). E10–E16a / E14–E15 remain valid evidence about short-ctx / sparse
  recall regimes — lower priority for the next budget, not erased. E17 init-0.01
  ([done_success/E17](../experiments_specs/done_success/E17_four_bank_concept_memory.md) ·
  [1B gen](../2_Experiments_Registry/run_reports/e17_lowinit_1b_generation_20260810.md))
  remains the per-layer free-run baseline. E17c showed that causal carry dropout can
  force concept use without making that use survive ordinary CE or keep RankMe healthy.

### Series roadmap (genealogy; each step is one registered coherent bet)
1. **E01 — AR decoder from scratch** *(done 2026-06-14, mixed).*
2. **E02 — objective:** [prefix→suffix AR generation](../experiments_specs/done_success/E02_ar_prefix_suffix.md)
   *(done 2026-06-14, mixed/positive; STS-B 0.702).*
3. **E03 — de-collapse via frozen-encoder anchor** *(done).*
4. **E04 — concept-only parallel decoder** [(spec)](../experiments_specs/done_success/E04_concept_only_parallel_decoder.md)
   *(done 2026-06-20, mixed).*
5. **E05 — windowed decoder** [(spec)](../experiments_specs/done_failed/E05_windowed_decoder_concept_memory.md)
   *(done_failed — used but semantically empty at <200M; motivated the Gemma pivot).*
6. **E10–E16a short-ctx Gemma line** *(done_failed / mixed — useful regime evidence; see ledger).*
7. **E16b long-ctx Muon** *(done_success 2026-07-25 — validated long-context path; follow-ups + other routes still open).*
8. **E17 four-bank per-layer (init 0.01)** *(done_success mixed 2026-08-10 — relative free-run win; writes dead).*
9. **E17b per-layer mid write-init 0.1** *(done_failed 2026-08-13 — mid-init not sticky; free-run ≈E17).*
10. **E17c depth-private gated working memory + causal carry pressure** *(done_failed mixed 2026-08-15 — carryless Δperm 0.59 PASS; RankMe 6.7 / Δbeyond 0.013 kill 1B).*
11. **E17d depth-private concept layers as global-attention replacement** *(done_failed mixed 2026-08-18 — RankMe 43–77 PASS; late-bin Δperm 0.044 miss; no 1B).*
12. **E17e starve the local window to K=256** *(done_failed mixed 2026-08-25 — late-half 0.104 on best, last 0.097, gen 0.16/0.69; no 1B).*

## What we've explored so far (evidence, not verdicts)
- **E17e starve local window K=256 (per_layer_banks, Polonez, train 2026-08-22, eval 2026-08-25):**
  300M run `…20260822_120601`. Late-half of each 256-token window Δperm **0.104**
  CI [0.095, 0.114] on best (last **0.097**). RankMe **31.5 / 34.9 / 31.2 / 57.4**.
  First-64 Δperm **1.34**. Free-run `real` greedy @256 **0.162/0.686** (`real=shuffle`;
  E17d **0.185/0.595**). Halving the window lifted late-half vs E17d **0.044**;
  per-bank late-half stayed ~0.025 and generation did not improve. Do not 1B. See
  [report](../2_Experiments_Registry/run_reports/e17e_starved_local_window_20260825.md).
- **E17d attn-residual global mix, no token carry (per_layer_banks, Polonez, train 2026-08-17, eval 2026-08-18):**
  300M run `…20260817_141227`. Late-bin 256–512 Δperm **0.044** CI [0.039, 0.049]
  (E17c **0.026**). RankMe **43.2 / 58.7 / 65.9 / 76.8**. Carryless first-64 Δperm **0.75**
  (banks 0.13 / 0.21 / 0.08 / 0.05 — not a bank-0 monopoly). Free-run `real` greedy @256
  **0.185/0.595** (`real=shuffle`; E17c **0.23/0.53**). Attn-residual + dropped carry
  keeps geometry healthy and spreads the *block-start* gist; it does not assimilate
  late-page tokens. Do not 1B. See
  [report](../2_Experiments_Registry/run_reports/e17d_global_concept_assimilation_20260818.md).
- **E17c gated cell + carry pressure (per_layer_banks, Polonez, train 2026-08-14, eval 2026-08-15):**
  300M run `…20260814_133241`. Carryless first-64 Δpermutation **0.594** CI [0.543, 0.645]
  (bank 0 **0.38**; others ≤0.03). RankMe **6.75** (bank 1 **1.84**). Normal-context
  Δpermutation_beyond **0.013**. Free-run `real` greedy @256 **0.23/0.53** (E17b **0.20/0.60**;
  E17 **0.21/0.59**). Pressure forces concept use when carry is dropped; it does not
  transfer to ordinary CE or keep geometry healthy. Do not 1B. See
  [report](../2_Experiments_Registry/run_reports/e17c_depth_private_working_memory_20260815.md)
  and [five-whys](../4_Research_Notes/e17c_failure_five_whys_20260815.md).
- **E17b mid-init 0.1 (per_layer_banks, Polonez, train 2026-08-10→13, Tier-1+1.5 2026-08-13):**
  write gates opened near ~100M (max \|tanh\| 0.14) then closed to ~0.05 by 1B; RankMe 68;
  Δshuf/static≥1024 **0.0055/0.0033**; free-run `real` greedy @256 **0.20/0.60** (E17 **0.21/0.59**;
  E16b **0.04/0.94**). Mid write-init alone is not sticky under plain CE. See
  [report](../2_Experiments_Registry/run_reports/e17b_per_layer_mid_write_init_20260813.md).
- **E17 low-init 1B (per_layer_banks, Polonez, train 2026-08-07→10, Tier-1.5 2026-08-10):**
  matched init 0.01 vs E16b finished 1B with writes still dead (`|tanh|≤0.033`), Δbeyond ~0.004,
  RankMe 98. Free-run `real` greedy @256 **0.21/0.59** (E16b **0.04/0.94**; base **0.16/0.71**) —
  absolute success bar missed; relative lift vs E16b (prose, `real≈zero`, long prompts help).
  The topology is block-causal, but its write mechanism never engaged. See
  [report](../2_Experiments_Registry/run_reports/e17_lowinit_1b_generation_20260810.md).
- **E16b free-run generation vs base Gemma (Odra, Tier-1.5, 2026-08-01) — FAIL on generation; teacher-forced mechanism interpretation revised 2026-08-14:**
  matched continuation bank + context sweep on `checkpoint-7900` vs `gemma-3-1b-pt`.
  E16b `real` greedy @256: distinct-1 **0.04** / REP-3 **0.94** (digit/punctuation
  attractors); base sample @256 REP-3 **0.03**. Longer prompt prefixes help base and
  hurt E16b free-run. Chat template is not the fix.
  **Layer-0 decode probe (same day, rp=1.2 + `frozen` mode, commit `8a6bafa`):** `zero`
  is the *only* fluent mode (greedy d1@256 **0.74** / r3 **0.01**, base-like); `frozen`
  degenerates like `real` → **refutes "self-writes poison free-run"**; the driver is the
  **concept read pathway** reading a near-static `z` (write gates ≈0 → z ≈ learned
  constant). `repetition_penalty` doesn't help (turns loops into structured junk);
  sampling does. Backbone + LoRA + windowed-global-attention are sound (`zero` is
  fluent) — we did **not** break Gemma. See
  [report](../2_Experiments_Registry/run_reports/e16b_generation_quality_assessment_20260801.md).
- **E16b long-context Muon 1B (Gemma-3-1B, Odra, train 2026-07-18→20, Tier-1 2026-07-25) — recorded success; causal interpretation revised 2026-08-14:**
  shared-depth workspace at seq 4096 on `e16b_long_4k_v1` with Muon for 1B tokens
  reached offline RankMe **101** and Δshuffle/Δstatic≥1024 **2.47/2.35** (clears the
  0.01 gate by a large margin; E16a Muon was 0.0028 at 100M/2K). Δone-block≥1024
  **0.58** showed accumulated multi-block state under the registered protocol. **Revised
  reading:** the implementation rereads non-token-causal current-block writes at later
  same-block depths, so these deltas establish predictive use but not clean causal
  cross-block memory. Free-run separately failed; retain the numbers as historical
  evidence, but do not build new work on the shared-depth topology.
  See [run report](../2_Experiments_Registry/run_reports/e16b_longctx_muon_1b_20260725.md).
- **E16 shared depth-recurrent workspace (Gemma-3-1B, Odra, 2026-07-14):**
  the 50M run kept healthy geometry (within-sample RankMe 62.2; centered 125.0) and
  eval CE 1.8122, but beyond-local static/shuffle deltas were only
  +0.000499/+0.001018 nats, both below 0.01. Interleaved tied writes at four Gemma
  depths did not establish persistent concept use *under 2K CE*; the same architecture
  later cleared the registered metric under E16b’s long-context regime, whose causal
  interpretation was revised on 2026-08-14. See
  [spec](../experiments_specs/done_failed/E16_shared_depth_recurrent_concepts.md).
- **E15 supervision-calibrated delayed recall (Gemma-3-1B, Odra, 2026-07-13):** after
  resuming E14 to 12,000 total answer labels, the block-2 explicit-carry control was still
  below chance (0.98% versus 1.56%; required ≥80%). Thus more exposure alone does not make the
  one-answer-per-2K sparse task learnable, and E15 did not test the E10e memory interface. See
  [run report](../2_Experiments_Registry/run_reports/e15_supervision_calibrated_delayed_recall_20260713.md).
- **E14 forced delayed recall (Gemma-3-1B, Odra, 2026-07-13):** the registered 2M-token stop
  fired (all block-4 memory margins <0.0036 nats), while healthy geometry persisted (RankMe 91.4).
  Because the block-2 explicit-carry control also stayed at chance after only 984 supervised
  answers, the run exposed an input-token-vs-supervision budgeting flaw rather than isolating
  writer retention or read integration. See
  [run report](../2_Experiments_Registry/run_reports/e14_forced_delayed_recall_gate_20260713.md).
- **E10e calibrated concept memory at 100M (Gemma-3-1B, Odra, 2026-07-13):** versus the
  same-budget E10 pilot, CE fell 1.8150→1.7972 and within-sample RankMe rose 77.1→99.9, but
  beyond-local static/shuffle deltas reached only +0.000962/+0.001613 nats; more calibrated
  plain-CE exposure did not yield persistent memory use. See
  [run report](../2_Experiments_Registry/run_reports/e10e_calibrated_memory_100m_20260713.md).
- **E10b normalized concept read (Gemma-3-1B, Odra, 2026-07-12):** at the ~25M decision
  checkpoint, geometry remained healthy (RankMe 112.2; centered 125.1) and local CE matched E10,
  but static−real was only +0.000371 and Δshuffle +0.000179 at positions ≥1024; read normalization
  alone did not create persistent multi-block usage. See
  [run report](../2_Experiments_Registry/run_reports/e10b_normalized_concept_read_20260712.md).
- **E10 100M concept-arm pilot (Gemma-3-1B, Odra, 2026-07-11):** stable and non-collapsed
  (RankMe 77.1; centered 123.1), but every beyond-local recurrent-state ablation was <0.001 nats;
  the matched control is still required before judging the primary recovery criterion. See
  [run report](../2_Experiments_Registry/run_reports/e10_100m_concept_pilot_20260711.md).
- **Reference baseline:** `perceiver_mlm_H512L6C128_20260208_211633` — just a comparison anchor (MRPC 82.7 / STS-B 0.650 via ViaDecoder; concept effective rank ~5/128). Not a target, not "good."
- **MLM + concept losses** (combined / kendall_gal / fixed): pushing concept diversity tended to cost downstream semantics — a tension worth remembering.
- **Diffusion (self-reconstruction, ELBO, VICReg) and prefix diffusion:** explored on MiniPile / WikiText-103; concept effective rank stayed low so far. Code in `parked/`. **2026-06-13 lit scan (CALM/ELF/Cosmos/LDLM/Nemotron):** our 5 failures match a *known* failure mode — an **unvalidated bottleneck + decoder bypass**, not just bugs. Reviving needs a materially-new ingredient (frozen-encoder MSE anchor + concept-dropout/CFG, ideally warm-start), not a re-run. For "do concepts carry semantics?", **AR + ΔCE is the cleaner probe** than diffusion.
- **Recursive / latent-reasoning (Ouro/Huginn/TRM lit scan, 2026-06-13):** recurrent-depth is real but **task-selective** — gains show on multi-step/compositional benches, often flat on plain denoise/STS; **measurement is the bottleneck**. Use **Ouro**, not TRM (its ARC headline was audited down to ensemble + puzzle-ID lookup + shallow step-1). Only worth running on **de-collapsed** concepts (hence E03 first).
- **Perceiver denoise reconstruction:** strongest zero-shot STS-B at the time (~0.607) with still-low-rank geometry and mixed supervised signal. Now superseded by E02.
- **E01 — AR denoising reconstruction (FineWeb-Edu, 1 epoch, 2026-06-14):** AR plumbing confirmed; decoder uses concepts early (Δshuffle 1.50 at step 4000). Eval CE rises monotonically thereafter (overfitting); rank collapses 14.64 → 4.64; best STS-B 0.556. Reconstruction + word-dropout insufficient to sustain concept quality over full training. Best checkpoint is an early checkpoint (4000 steps).
- **E02 — prefix→suffix AR generation (FineWeb-Edu, 1 epoch, 2026-06-14):** STS-B **0.702** — new project best, well above prior best (0.607) and E01-best (0.556). Prefix→suffix creates better semantic pressure than reconstruction. Rank still collapsed (11.57/128), suffix-CE ablation modest (Δshuffle 0.50). Key insight: compact geometry can coexist with high STS-B — the active subspace is semantically loaded even when rank is low.
- **Collapse root-cause + measurement reframe (2026-06-14):** deep dive (code + data + lit) concluded "concept collapse" is mostly **(a) a measurement artifact** and **(b) strong-AR-decoder posterior collapse**, not a capacity problem. (a) The headline "effective rank" SVDs the **batch-averaged** concepts, so it measures *slot redundancy*, not representation dimensionality; zero-shot STS-B **mean-pools 128 slots to one vector**, so it's nearly blind to slot rank. New per-sample manifold metric (RankMe) on a live E03 checkpoint: slot-rank **2.7** vs **RankMe ≈24**, anisotropy 0.28, 100% active slots — the usable geometry is far healthier than the slot-rank number implied. (b) The teacher-forced AR decoder bypasses the bottleneck via local context, so required rate through `z`→0 (Bowman 2015; Chen VLAE 2016; Alemi 2018). **Evidence:** E02 all-position ablation `Δzero=0.50` but **early-position `Δzero=1.43`/`Δshuffle=1.04`** (concepts strongly used where bypass is impossible); `gap_clean_vs_wd=0.037` rules out the word-dropout protocol artifact. New tooling (manifold RankMe, anisotropy, per-slot activity, early-Δ as primary gate) committed in `analysis/`. **Implication:** judge de-collapse on the per-sample manifold + early-Δ, not slot-mean rank; the levers are anchor (E03) + decoder weakening, not more concepts or longer training.
- **E03 anchor-ON warmup (FineWeb-Edu, 0.3 epoch, 2026-06-15):** All kill gates pass. Anchor MSE decreasing (0.512), AR CE stable (4.446 < E01-best 4.676), concept ablation healthy (Δshuffle 1.345, Δshuffle_early 3.342 — notably higher early-position signal than prior runs). Slot rank 10.34 held steady at 19k steps (no collapse seen unlike E01). STS-B 0.556 on par with E01-best on the same reconstruction objective. See [run report](../2_Experiments_Registry/run_reports/e03a_anchor_on_warmup_20260615.md).
- **E03 matched control (anchor-OFF, FineWeb-Edu, 0.3 epoch, eval 2026-06-18):** completes the matched pair. Reconstruction at 0.3 ep **collapses without the anchor** — slot rank peaks 17.4 (0.06 ep) then falls to 5.1, STS-B 0.485 (below E01-best 0.556), `gap_clean_vs_wd 1.677` (the decoder bypasses its collapsing concepts via local context). The anchor arm beats the control on every relative metric — RankMe 167 vs 150 (+16.7), STS-B 0.556 vs 0.485 (+0.071), AR CE 4.45 vs 4.79, and decisively gap_clean_vs_wd 0.128 vs 1.677 (13×). **But** absolute gates are unmet at 0.3 ep (STS-B < 0.62; slot rank +4.4 < +16) and the control's higher early-Δ (5.58 vs 3.34) is a *collapse symptom* (fewer directions used harder), not health. Verdict **mixed/promising**. See [run report](../2_Experiments_Registry/run_reports/e03_control_anchor_off_20260618.md).
- **E02-long — prefix→suffix, 5 epochs (FineWeb-Edu, Polonez, eval 2026-06-18; Tier-2.5 probe 2026-06-20):** **the most important reframe so far.** Longer prefix→suffix training **de-collapses** concepts: slot rank rises 5.9 → 11.6 → 16.7 across 0.3/1/5 epochs — the *opposite* of E01 reconstruction (rank 14.6 → 4.6 over 1 epoch). Upgraded metrics show genuinely healthy geometry (RankMe 245.9, anisotropy 0.32, mean concept cosine 0.124, 63 dims for 95% var). STS-B 0.714 (new project best, +0.012 over 1-ep E02) plateaus despite 5× budget + much richer geometry. Tier-2.5 confirms the extra structure is partly distributed across slots: SICK relatedness improves from mean **P −0.203** to attention **P 0.133** (Δ**+0.336**), while PAWS is mixed (accuracy +0.037, F1 −0.051). **Takeaway:** "concept collapse" is **objective-dependent, not universal** — prefix→suffix improves with scale and is the right objective basis for E05. See [run report](../2_Experiments_Registry/run_reports/e02_long_5epoch_20260618.md).
- **E04 — parallel Perceiver-IO decoder, reconstruction (FineWeb-Edu, Odra, eval 2026-06-20):** removes the AR bypass (no token self-attention). **Within-sample RankMe 107.8**, cross-sample RankMe 177.8 (+27 vs E03 control); STS-B 0.532 > control 0.485 but << E02 0.702. Tier-2.5 pool probe: SICK ΔPearson **+0.22** (mean −0.07 → attn 0.16) — distributed geometry partially hidden from mean pool; PAWS inconclusive; absolute semantics still weak. See [run report](../2_Experiments_Registry/run_reports/e04_parallel_decoder_20260620.md).
- **Anchor status after E03/E02-long:** anchoring concepts to frozen pretrained per-token hidden states helps reconstruction relative to a matched control, but it is an auxiliary/de-risking lever, not the main research direction. The architecture-first path is E05 from scratch with prefix→suffix.
- **Long-context engineering, round 2 (2026-06-27):** the real memory wall was the **output head**, not the encoder — F2's chunked CE secretly retained `[B,N,V]` in the autograd graph (fixed by `ChunkedLMHeadCE`; **256K now fits on one 3090**). **Sequence parallelism (F6) reaches 1M context on 3× 3090 at 22.6 GB/GPU** (validated ≡ single-GPU to ~1e-6 in loss + all grads). **Muon** converges ~2× faster than AdamW on wikitext-103. 10M is the hardware ceiling for 24 GB cards (needs 80 GB cards / ~30 GPUs). Full note: [long_context_memory_optimization_round2_2026_06_27.md](../4_Research_Notes/long_context_memory_optimization_round2_2026_06_27.md).
- **E05 attempt 2 — windowed decoder, diverged at step 40k (Odra, killed + fast-evaled 2026-06-28):** the LR 1e-4 / warmup 1500 retune of attempt 1 (which diverged at step ~20 under LR 3e-4) **delayed but did not prevent** divergence — same signature, just at step 40k / epoch 0.19 / 5.2B tokens instead of step 20: eval_loss 3.32 → 4.03 over 12k steps, pre-clip grad_norm escalated 9 → 56 → 219 → 903 while cosine LR was still ~8.5e-5. **Architecture is sound** — best checkpoint-40000 fast-evaled clears Stage 1 floor on every gate except the beyond-window Δshuffle target (within-sample RankMe **59.8**, early-Δshuffle **0.85**, beyond-window Δshuffle **0.35** ≥ floor 0.3 but < Stage 2 target 0.5). Compute: **81.3 GPU-h / 17.78 kWh / 5.21B tokens** (`compute/max_tokens_b`). **Takeaway:** divergence is optimization-side, not architectural — cosine-kept-hot + HF-default `max_grad_norm=1.0` let bad-direction updates dominate the sharpening late-run loss landscape. Retune for attempt 3: LR 5e-5, `max_grad_norm` 0.5 (now wired through launcher), batch 12, re-scoped to 0.5 ep (~7B tokens). See [run report](../2_Experiments_Registry/run_reports/e05_attempt2_diverged_20260628.md).
- **E05 attempt 3 — windowed decoder, completed 0.5 ep + evaluated (Odra, 2026-06-30):** the LR 5e-5 / clip 0.5 retune of attempt 2 **held — first fully completed E05 run**, and the eval is now in. Training: 0.5 ep / 10.2B tokens / 68.2 GPU-h / 18.24 kWh; eval_loss fell monotonically 5.40 → 3.83 across 17 evals; grad_norm held 0.4–0.55 through step ~48k, then rose to 40–75 in the cosine-tail region (LR ≈ 1e-6) without hurting eval_loss — the *opposite* signature from attempt 2's escalation. **Stage 1 PASS:** within-sample RankMe **37.67** (not collapsed), Δzero_beyond **6.99** (decoder reads concepts), Δshuffle_beyond **0.39** (≥ floor 0.3). **Stage 2 NOT YET MET:** Δshuffle_beyond < target 0.5; **STS-B zero-shot 0.452 is below both trivial floors** (token-embed-mean 0.486, teacher-hidden-mean 0.460) — the concept bottleneck currently *destroys* semantic-similarity signal vs averaging raw token embeddings. Free-running generations are grammatical but semantically empty repetition loops (token-F1 0.149, exact-match 0.015). SICK-R 0.183, SICK-E acc 0.634, PAWS 0.550/0.253, GLUE MRPC 0.669/0.778, GLUE STSB 0.354/0.341 (full-finetune, demoted evidence). **Takeaway:** optimization succeeded and the architecture is stable — this is a "more training / stronger objective" signal, not an architectural dead-end (cf. attempt 2's divergence). Matched A/B now justified. Two eval-script bugs fixed during eval (wandb tag truncation `730e607`, SmolLM2 pad_token `70e1fd2`). See [run report](../2_Experiments_Registry/run_reports/e05_attempt3_completed_20260630.md).
- **E05 Muon A/B — optimizer arm (Odra, 2026-07-02):** stabilized Muon (wd=0.1, adamw_lr=2e-4, LR 0.01) **converges ~5× faster + to a 1.22-nat-lower eval_loss (2.606 vs Adam's 3.83)**, stable end-to-end (no divergence). Naive Muon diverged at LR 0.02 and 0.01 — root-caused (Moonlight arXiv:2502.16982: full-rank orthogonalized updates grow weight spectral norms in the Q·K + lm_head bilinear couplings, with no weight decay to curb it + an over-hot `adamw_lr=2e-3`) and fixed (wd=0.1 + `adamw_lr=2e-4`) + a **sustained-LR (`constant_with_warmup`) calibration protocol** (a short cosine hid the delayed onset — a calibration-fidelity lesson). **Takeaway:** the optimizer is a first-class, ready lever — a compute-efficiency win for E06–E08 (re-validate Muon per objective). **Caveat:** eval_loss ≠ concept semantics (Adam had 3.83 but STS-B 0.45); the Muon semantic/geometry verdict (STS-B, RankMe, Δshuffle) awaits its eval suite. **Eval (2026-07-04, ⚠️ TENTATIVE): split** — downstream semantics up (STS-B **0.518** clearing floors, SICK-R 0.302, GLUE MRPC/STSB improved) BUT concept geometry + long-range gate **regressed** (within-sample RankMe **10.57** vs 37.67, Δshuffle_beyond **0.209** vs 0.39, Δzero_beyond 0.41 vs 6.99) → the lower loss came from the decoder's within-window bypass, not richer concepts. **Not decisive** (wd confound Muon 0.1 vs Adam 0.0; authoritative prefix→suffix `concept_ablation/*` not yet read; single seed) — open for discussion + literature on optimizer-vs-representation-collapse. Adam wd=0.0 vs Muon wd=0.1 confound (wd is part of "what Muon needs to be stable"). See [run report](../2_Experiments_Registry/run_reports/e05_muon_divergence_rootcause_20260701.md).
- **E05 Muon long (2 ep) — compute-matched to E02-long, evaluated (Odra, 2026-07-09):** the 2-ep Muon run (`concept_ar_prefix_H768L6C128D4_20260704_225659`, **300.88 GPU-h / 85.25 kWh / 40.78 B tokens** ≈ E02-long's 290.7 GPU-h) tested whether more compute de-collapses the 0.5-ep Muon bottleneck. **Result: REGRESSION — more compute collapsed it harder.** Stable end-to-end (grad_norm 0.4–0.8 mid, ~3.7 cosine tail, no divergence), eval_loss fell to a project-low **2.581** (best ckpt-272000). But **every concept gate regressed vs the 0.5-ep Muon arm**: within-sample RankMe **4.96/128** (was 10.57; centered 4.61 → genuine collapse, not offset), slot-mean 1.66, mean concept cosine 0.892; Δshuffle_beyond **0.227** (was 0.209 — flat from step 4k in W&B `concept_ablation/*`, so the decoder's long-range concept use was stationary for the whole 2-ep run); **STS-B zero-shot 0.062** (was 0.518 — now 0.42 *below* the token-embed-mean floor 0.486). Frozen-probe SICK-R mean→attn 0.048→0.160 (Δ+0.112, small distributed component). SICK-R 0.111, SICK-E 0.626, PAWS 0.562/0.305, GLUE MRPC 0.699/0.815, STSB 0.341, QQP 0.807, MNLI-m 0.613 (full-finetune, demoted). **Takeaway:** the "is it under-trained?" hypothesis for the windowed+Muon regime is **falsified** — the K=128 within-window bypass is the attractor; extra optimization makes the bypass better, not the concepts richer (opposite of E02-long's full-causal de-collapse where 5→16.7). eval_loss is orthogonal to concept quality (loss ↓ 2.606→2.581 while RankMe ↓ 10.6→5.0 and STS-B ↓ 0.518→0.062). **Closes the E05 from-scratch "more compute" branch.** Open confounds (do not block the pivot): ~~wd (Muon 0.1 vs Adam 0.0)~~ — **RESOLVED 2026-07-11 by [E05b](../experiments_specs/done_success/E05b_wd_confound_control.md): wd is innocent**; Tier-1 protocol split (0.5-ep old / 2-ep new — seq-512 flattens collapse so the regression holds a fortiori; recompute of the 0.5-ep arm under the new protocol queued). Reinforces the E10 pretrained-backbone pivot. **Mechanism deep-dive (2026-07-09):** no weight corruption (0 NaN/Inf, 229 tensors); the collapse is rank-1 of `enc.L5.bixt.rv_lat` (834/1536 dead rows) — 128 diverse slots all fed the same single-rank document summary. The LR=0.003 "grad-norm-rises-while-loss-falls" event is a real Edge-of-Stability threshold crossing (descendable-sharpness ceiling `2/(η·s)` lifts as η falls, crossing the bypass-gorge curvature → loss breaks a 116k-step plateau); wd is the proximate collapse driver (selective shrinkage of bypass-redundant directions, `muon.py:101`) — ~~hypothesis~~ **FALSIFIED 2026-07-11 by [E05b](../experiments_specs/done_success/E05b_wd_confound_control.md)** (Adam@wd=0.1 stays healthy: RankMe 30.88 vs Muon's 1.8–3.6 at identical wd=0.1); the collapse is Muon's full-rank whitened updates converging fast into the intrinsically low-rank bypass minimum, not wd. Turns the wd confound into a decisive cheap test (Adam@wd=0.1 control, [E05b](../experiments_specs/done_success/E05b_wd_confound_control.md)) + a minimal anti-collapse objective extension ([E05c](../experiments_specs/ahead/E05c_anticollapse_extension.md); lit [concept_bottleneck_collapse_mitigation](../literature_review/concept_bottleneck_collapse_mitigation.md)). **Status (2026-07-11): [E05b](../experiments_specs/done_success/E05b_wd_confound_control.md) EVALUATED — DECISIVE, wd innocent.** Adam@wd=0.1 (68.62 GPU-h / 19.13 kWh / 10.2 B tok) within-sample RankMe **30.88** (centered 32.17) — **3–6× Muon's 1.8–3.6 at identical wd=0.1**, Δshuffle_beyond **0.50** (clears Stage-2), active-slot 1.000, 0 NaN → the collapse is Muon-specific (full-rank whitened updates), not wd. [E05c](../experiments_specs/ahead/E05c_anticollapse_extension.md) (non-bypassable objective, config-only) is the next fix; [E05d](../experiments_specs/ahead/E05d_concept_vicreg.md) (VICReg) stays queued. Run report [e05b_wd_confound_control_20260711](../2_Experiments_Registry/run_reports/e05b_wd_confound_control_20260711.md). See [run report](../2_Experiments_Registry/run_reports/e05_muon_long_2ep_collapsed_20260709.md).
- Full history (with caveats): [master_experiment_log.md](../2_Experiments_Registry/master_experiment_log.md); older roadmap + TODO diary in [5_Archive/](../5_Archive/).

## Not active right now (still part of the Vision)
Recursive concept refinement and latent reasoning remain Vision goals — E08 and related
ideas stay in play; compose them only after a strictly causal platform demonstrably carries
content. E17c's carryless signal is not that platform. From-scratch and other bases are not ruled out. Diffusion
decode stays parked/revivable from `parked/`. Instruction SFT, long-context, and audio
remain long-term Vision only. Multi-agent latent communication stays the Stage-2
headline (see [team_brief](../sprind_frontier_ai/team_brief.md)).

- **For later — notebook compression (analysed 2026-10-16, parked 2026-10-17 so that reasoning comes first).**
  Today a note stores 28× more bits than the token ids it covers (6 tokens per note, 48× less memory than a
  dense cache), and our 30M reader takes in only about 85 bits per vector. Plan when we return to it:
  1. Step 0: measure what today's notes use (quantization curve, effective rank, read-back probe), with no
     training.
  2. Step 1: a rate-matched notebook at 30M on the E31c base: 8 notes per page, 192-bit quantized notes,
     notes-only questions, and a note-only decoder that rebuilds and continues the page. Kill it if far lookup
     at 16k falls below 60 %.
  3. Step 2: the same at 100M.

  Note: [notebook_writer_compression_20261016.md](../4_Research_Notes/notebook_writer_compression_20261016.md).

## Engineering notes (not live experiments)
Canonical eval protocol, Tier-1 data-protocol upgrade, compute audit, and training-pipeline
modularization are done — see `docs/engineering_specs/` and
[evaluation_protocol.md](../3_Evaluations_and_Baselines/evaluation_protocol.md).
**2026-09-16 — CogitoProbe dataset series (public Hub v0).** Four length-ladder
probes — [`cogito-probe-bits`](https://huggingface.co/datasets/ksopyla/cogito-probe-bits),
[`cogito-probe-bind`](https://huggingface.co/datasets/ksopyla/cogito-probe-bind),
[`cogito-probe-arith`](https://huggingface.co/datasets/ksopyla/cogito-probe-arith),
[`cogito-probe-props`](https://huggingface.co/datasets/ksopyla/cogito-probe-props) —
seed `20260916`, `--scale full` (8448/896/896). DNA stays the exact-floor
bandwidth instrument. Spec:
[concept_compression_probe_suite.md](../engineering_specs/concept_compression_probe_suite.md).
**2026-09-12 — `perceiver_ar` eval layer on `dev`:** lm-evaluation-harness adapter + SmolLM2-card
0-shot tiers, teacher-forced RULER-lite (`passkey`, `multikey`, `vt`, `fwe`, `buckets`, `reach`),
health check, two-GPU runner `scripts/eval_perceiver_ar_suite.sh`. Spec:
[long_context_reasoning_eval_layer.md](../engineering_specs/long_context_reasoning_eval_layer.md).
