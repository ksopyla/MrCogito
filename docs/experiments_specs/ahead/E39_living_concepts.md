# E39 — Living concepts: dynamic spans and document-wide concepts in the reading layer (150M)

- **Status:** approved for build, pre-flight checks and training (author, 2026-11-22: "I like the dynamic span
  grouping; it needs to be fast on contextualised token vectors. At the same time, please remember our 10M context
  goal and reasoning in latent space; the looping seems helpful" · "lets start with the same training protocol as
  other 150M" · "Start Stages 1 and 2 together, I've raised the budget to $5000"). Spec written 2026-11-22
  19:22 UTC.
- **Pre-flight done, 2026-11-22 (Odra, $0):** P1 and P3 passed; P2 tripped K0 (the failing answers are already
  opened and attended). **The author overrode K0 on 2026-11-23** (design session): "no, this is different arch and
  approach that in my opinion is not promising as concepts. ... Lets train 150M and compare, 150M is already cheap
  model". So the build and the 150M run go ahead; K2a, K2, K3 and K4 still stand. Results below, under Pre-flight
  checks. Built 2026-11-23 (`E39_plan.md`).
- **Changed by the author, 2026-11-22 (before any run):** the first version of this spec put a 30M screen on the
  home servers before the paid run (kill mark K1). Asked whether to keep it, the author answered "Skip it". The
  screen is withdrawn; an early reading inside the paid run (K2a) takes over part of its job.
- **Changed by the author, 2026-11-24 (stage 1 under way, before any result): stages 2 and 3 read `m21mix_v4`.**
  Asked whether E39's stages 2 and 3 should use the recipe with recall questions (v2 plus `recall_16k` at 3 % of
  stage 2 and `recall_64k` at 5 % of stage 3, taken from the `pdfs` share; E38 spec, "List questions run"), the
  author answered: "yes, wait, and then switch to check and compare". Stage 1 started on v2 at 05:50:09 UTC on spot
  g6e.12xlarge `i-0f37f2a0aec00a51b` (the 4 × L40S fallback: no spot H100 from 15:26 to 20:22 UTC on 2026-11-23).
  Stage 1 is the same under both mixes (same phase, sources and shard files, checked 2026-11-24), so the switch is a
  restart of the node from its newest stage-1 checkpoint with `infra/aws/jobs/e39_board.sh` reading v4: when the
  recall run's result is in, or before E39's stage 1 ends, whichever comes first; if the recall run has tripped a
  stop mark by then, E39 stays on v2 and the author is asked. W&B names of stages 2 and 3 end "with recall
  questions". **Reference for stages 2–3 and the tests: the E38 recall run** (concept memory, same stage-1 recipe,
  same v4 stages; `runs/e38/e33n_m120t_e37a_muon0.01-recall_tok8.0e9_seed42/`), test by test. S1–S7 below were set
  against models trained on v2 and are kept as written; with v4, S1's four cells are in a trained form for both
  models, so they compare the two groupings under the same training. K2a, K2, K3 and K4 (stage 1, speed, money)
  are unchanged.
- **Stage 1 readings, 2026-11-24:** K3 met at 06:21 UTC (median 109.9k tokens per second over ~340 steps;
  concept memory 105.6k). **K2a met at 08:37 UTC:** held-out loss at step 2,000 2.318 against concept memory's own
  run 2.317 (limit 2.367); steps 500, 1,000 and 1,500 within 0.004 of it too. **R4 at step 2,000 (4k rows):** the
  largest concept holds 64 % of a document's memory tokens, up from 28 % at step 400 (P3 on frozen keys: 41 % at
  16k); 40 % of concepts are a single span (21 % at step 600); about 23 concepts per document; spans 7.9 tokens and
  12 % of spans founding, so both controllers hold their targets. The biggest concept wins the joins: its centre,
  the normalised sum of many unit keys, leans to the keys' common direction and matches new spans best. At 4k the
  reader keeps 32 concepts and a document has about 23, so it reads all of them and the grouping cannot cost
  anything yet; stage 2 (16k) is the first place it can, read there with R3.
- **Stage 1 done, 2026-11-25 02:16 UTC. K2 met:** held-out loss at the last evaluation of stage 1 2.138 against
  concept memory's 2.135 at the same step (limit 2.155), a tie. R4 at the end of stage 1: the largest concept holds
  75–80 % of a document's memory tokens (flat since about step 4,000), 53 % of concepts are a single span, 18–25
  concepts per document, spans 8.0 tokens, 12 % founding.
- **The switch to v4 came late (2026-11-25).** The trigger fired at 00:28 UTC (stage 1 at step 13,821), but the
  session that acts on it was not woken until 05:49 UTC, so stage 2 started on v2 at 02:16 UTC. At 05:51 UTC the
  branch moved to v4; the keeper was stopped by PID and the node terminated (05:58 UTC); stage 2 on v2 (about
  1,290 of 5,722 steps, held-out loss 2.185, no result used) was moved out of the run folder to
  `runs/e39/aside/e33n_m120t_living_muon0.01_tok8.0e9_seed42_stage2_on_v2/`; the keeper relaunched
  (`i-0ac835358ee4e95df`, us-east-1) and **stage 2 started on v4 at 06:03:31 UTC** from the stage-1 final weights
  (168 shards, `recall_16k` at 3 % of rows; the same stage-2 manifest as the E38 recall run). About $25 of node
  time was lost. Spend on E39's nodes at 06:18 UTC: $174 of $450 (K4), about $340 expected at the end.
- **Stage 2 on v4, first readings (2026-11-25 08:13 UTC, ~13 % of stage 2, 87 log lines).** Speed: median 67.5k
  tokens per second at 16k (S7 asks ≥ 59k; the E38 recall run 69.5k on the same node type). Held-out loss at 16k
  against the E38 recall run at the same step: 2.286 / 2.249 / 2.221 against 2.255 / 2.223 / 2.195 at epochs
  0.065 / 0.097 / 0.129, **+0.026 to +0.031 behind**, where stage 1 ended a tie (+0.003 at 4k). No stop mark is set
  for stage 2; S3 reads it at the end. R4 at 16k: the largest concept's share of a document's memory tokens fell to
  33 % (46 % at the first step of stage 2; 75–80 % at the end of stage 1 at 4k); about 193 concepts per document
  (the reader keeps 32, so at 16k it must choose, unlike at 4k); 48 % single-span; spans 8.3 tokens;
  `living/summary_weight` 0.36 → 0.26.
- **Training done, AWS-job tests read (2026-11-26).** Stage 2 ended 19:36 UTC 11-25, stage 3 02:11 UTC 11-26, the
  job's tests 03:36 UTC; the node powered itself off (no node left running at 06:05 UTC; this laptop's AWS login had
  expired 02:18–06:04 UTC, so the keeper only waited). **K4 met:** nodes $324.56 of $450; the family $3,578.44 of
  $5,000. **S7 met:** 67.6k tokens per second at 16k (≥ 59k), 21.4k at 64k (≥ 18k). Against the E38 recall run
  (concept memory on the same v4 stages 2–3) and concept memory itself (the E38 run), same job and scripts:
  - Held-out loss at the end of stage 2 (16k) **2.017** (1.996 / 1.996) and of stage 3 (64k) **2.003** (1.938 /
    1.936). The gap to concept memory grows with the row length: +0.003 at the end of stage 1 (4k), +0.021 (16k),
    +0.065 (64k); the 64k stage lowered E39's loss by 0.014, concept memory's by 0.060.
  - Long-document loss (the job's test, 7 sources, nats per token) 2.069 / 1.910 / 1.940 / 1.936 / 1.840 at 4k /
    16k / 32k / 64k / 128k (recall run 2.066 / 1.890 / 1.904 / 1.881 / 1.775). Core 7 mean (acc) 46.52 (46.28 /
    46.23); WikiText 0.965 bits per byte (0.964).
  - RULER as the job runs it, 4k / 8k / 16k / 32k: 13-task mean 0.436 / 0.384 / 0.266 / 0.194 (recall run 0.572 /
    0.526 / 0.405 / 0.360; concept memory 0.433 / 0.397 / 0.339 / 0.304); the other 11 0.409 / 0.359 / 0.262 / 0.195
    (0.569 / 0.530 / 0.419 / 0.377; 0.456 / 0.413 / 0.372 / 0.333); all values 0.59 / 0.54 / 0.28 / 0.29 (0.59 /
    0.41 / 0.35 / 0.38); several keys 0.58 / 0.51 / 0.29 / 0.08 (0.58 / 0.59 / 0.29 / 0.15). **Single lookups fall
    past 8k:** one number in an essay (niah_single_2) 0.98 / 0.99 / **0.47 / 0.28** (concept memory 1.00 / 1.00 /
    1.00 / 0.97); one number among distractor keys (multikey 1) 0.86 / 0.70 / **0.50** / 0.32 (0.98 / 0.93 / 0.85 /
    0.80); SQuAD 0.24 / 0.07 / 0.03 / 0.04 (0.34 / 0.19 / 0.21 / 0.22); the noise-haystack needle stays 1.00. Similar
    keys (multikey 2) 0.19 / 0.11 / 0.14 / 0.04; the UUID needle 0.12 / 0.15 / 0.02 / 0.02.
  - R4 at the end of stage 2 (16k): 210 concepts per document, the largest 32 % of memory tokens, 50 % single-span,
    spans 8.3; at the end of stage 3 (64k): **881 concepts per document**, the largest 12 %, 50 % single-span, spans
    8.5. Concepts grow linearly with length (23 at 4k → 210 → 881) while the reader keeps 32, so the share of a
    document a reader can open shrinks as the text grows: the catalogue's lesson in the Risks ("the first level may
    hide the right span"), and the failure pattern fits it (single lookups in an essay fail, in noise they do not).
  - **Early marks on the job's protocol** (the card's protocol decides; it runs on Polonez from 06:09 UTC): S4
    missed (asks ≥ 0.95 and ≥ 0.80 at 16k); S2 missed (asks ≥ 0.49 / 0.41 at 8k / 16k); S3 very likely missed (the
    job's 64k loss is 0.055 above concept memory's, S3 allows 0.02); S1 at the mark (0.405, asks ≥ 0.40), the same
    as the recall run's 0.41, so it comes from the recipe, not the grouping; S6 core met; S7 and K4 met. The bet
    needs S1, S3 and S4.
  - R2 (flat search, every visible span competes, set in a copy of the config) runs on card 0: RULER 16k and the
    64k documents.
- **The card's protocol (Polonez, from 06:09 UTC 11-26; first results 07:04 UTC; `Cache/aws_runs/e39_release`, the
  flat copy `e39_release_flat`).** RULER (each task's own answer length) 13-task mean 0.436 / 0.387 / 0.269 at 4k /
  8k / 16k (concept memory 0.488 / 0.439 / 0.373; the E38 recall run 0.567 / 0.527 / 0.392; full attention 0.459 /
  0.407 / 0.255; topic index 0.541 / 0.540 / 0.439; catalogue 0.433 / 0.407 / 0.356). 64k documents **2.388** nats
  per token (concept memory 2.293, recall run 2.291; the worst of the six models on the same data); switching the far
  read off costs +0.184 (concept memory +0.287), and a 16k cut is only 0.006 worse than the whole 64k (concept
  memory 0.061): past 16k the read adds almost nothing. Our list exam at 16k: single-value 0.71, all values 0.35,
  several facts exact 0.28 (recall run 0.94 / 0.67 / 0.85); 63 % of list answers write a value twice (28 %).
  - **S1 met at the mark:** all values 0.57 / 0.30 and several keys 0.52 / 0.26 at 8k / 16k, mean 0.41 (asks ≥ 0.40;
    concept memory 0.25; the recall run, same recipe, 0.44): the recall rows, not the grouping.
  - **S2 missed** (0.387 / 0.269, asks ≥ 0.49 / 0.41). **S3 missed at 64k** (2.388, asks ≤ 2.313; 16k pending).
    **S4 missed at 16k:** one number in an essay 0.48 (asks ≥ 0.95), one number among distractor keys 0.55 (asks
    ≥ 0.80); 32k pending. **The bet fails: it needs S1, S3 and S4.**
  - **R2, what the first level costs (flat search at test time, same weights):** RULER at 16k 0.269 → **0.344**; one
    number in an essay 0.48 → **1.00**; among distractor keys 0.55 → **0.84**; similar keys 0.10 → 0.16; all values
    0.30 → 0.27; several keys 0.26 → 0.30. 64k documents 2.388 → **2.331**, a 16k cut now 0.040 worse than the whole
    64k. So the concept choice (32 kept of ~210 at 16k, ~880 at 64k) is what drops the single lookups; with every
    span competing the model is still 0.038 behind concept memory on 64k documents and 0.029 on RULER at 16k: trained
    behind a narrow first level, it learned less from far context (its 64k stage lowered the held-out loss by 0.014,
    concept memory's by 0.060).
- **Verdict (card protocol complete, 2026-11-26 07:54 UTC): the bet fails.** S1 met at the mark (0.41, from the
  recall rows); **S2 missed** (13-task mean 0.436 / 0.387 / 0.269 / 0.201 at 4k–32k; asks ≥ 0.49 / 0.41 at 8k /
  16k); **S3 missed** (16k documents 2.161, asks ≤ 2.136; 64k 2.388, asks ≤ 2.313); **S4 missed** (one number in an
  essay 0.48 / 0.31 at 16k / 32k, among distractor keys 0.55 / 0.31; asks ≥ 0.95 and ≥ 0.80 at 16k); S5 met as
  written (the whole 127k is 0.013 worse than the last 61k, asks ≤ 0.031; but the whole-document loss 2.487 is the
  highest of the six models: concept memory 2.451, full attention 2.421, topic index 2.426, catalogue 2.441, and a
  16k cut is 0.035 better than the whole); **S6 met** (BLiMP 79.77, asks ≥ 79.6; 7-task mean 46.61, asks ≥ 45.2);
  S7 and K4 met. Cross-model test: 61k-context long documents 0.827 bits per byte (concept memory 0.795), gain from
  far context 1k → most 0.020 bits per byte (concept memory 0.051, full attention 0.037, topic index 0.049,
  catalogue 0.042). WikiText 0.965 bits per byte (0.964). Tiny-ML board place 22nd (concept memory 24th; ARC-Easy
  50.9 against 49.0).
- **What it says for the next step.** The grouping trains (stage 1 a tie; 50 % single-span concepts, the largest
  12 % at 64k), but a fixed number of concepts per reader cannot hold as concepts grow with length; R1 on the
  training numbers (23 → 210 → 881 concepts per document at 4k / 16k / 64k, linear) points to the concept tree
  before the reasoner. The flat search fixes single lookups at test time but costs a score over every span per
  reader, which does not scale to 10M tokens. The open question for a flavour: trained with every span competing
  in stages 2–3 (from this run's stage-1 weights, where the first level cost nothing), does the grouping match the
  recall run on long text? **Asked and approved 2026-11-26 ("Rerun stages 2–3"): flavour
  [E39a](E39a_living_flat.md).** **E39a's answer (card protocol, 2026-11-27): no.** 64k documents 2.337 and 16k
  2.140 (recall run 2.291 and 2.125): about half of this run's gap closed, not all; single lookups back to the recall
  run's level (one number in an essay 0.99 at 16k, 0.91 at 32k). By E39a's rule this line closes; the author
  confirms. Result files: `docs/2_Experiments_Registry/results/evaluations/E39_living_concepts/` (node tests, the
  card protocol, the flat-search check R2, the list exam).
- **Serves:** the 10M-context goal (author, 2026-11-20: full attention is the ceiling up to 64k, the target is the
  lengths it cannot reach) and Vision priority 1 (reasoning in latent space: concepts that exist for the whole
  document are what a later reasoner would work on).
- **Implementation plan:** `E39_plan.md`.
- **Owner / dates:** Krzysztof Sopyla · opened 2026-11-22 · closed —
- **New family, not a flavour of E37:** the author asked to "treat it as a new architecture". E39 was free on every
  branch and worktree on 2026-11-22 (checked `origin/dev`, `arch-10m`, `eng-100m`, `e37-sft`, `e33t-capability`,
  the card branches).
- **Evidence behind it** (all measured on the four ~150M models of E38, seed 42, same data and recipe; card
  `docs/release/hf_card_concept_memory_150m/EVALUATION.md`):
  - **Where concept memory loses.** On RULER it ties the topic index (our port of Latent Sparse Attention) on single
    needles (1.00 / 1.00 at 4k–16k) and loses when one answer needs several far items: all values of one key
    0.34 against 0.64 at 8k and 0.24 against 0.39 at 16k; several keys at once 0.32 against 0.69 and 0.11 against
    0.43; the most frequent words 0.16 against 0.42 and 0.02 against 0.37. Mean of 13 tasks 0.439 against 0.540 at 8k.
  - **On plain long text the two tie** (64k spans: 2.293 against 2.299 nats per token), so the grouping is not
    losing information in bulk; it loses when several exact items are needed together.
  - **The reading layer works as a sharp pointer.** In the trained weights of the catalogue and full-attention
    models (concept memory's own weights were not read) its largest possible attention logit is 23–24, against
    16–18 for the local layers and 8 untrained, so it is built to copy a few places, not to average many.
  - **What the two groupings do differently.** Concept memory groups each 512-token block by content into 64 equal
    groups, token by token, so the tokens of one multi-token fact can land in different groups and a one-off fact
    shares a group with about 7 unrelated tokens. The topic index pools 4 adjacent tokens before it merges, so a
    fact's neighbours stay together; it has no summaries. Whether this is what costs concept memory the multi-item
    tasks is **a hypothesis**, tested by pre-flight check P2 before any paid run.
  - **30M ladder (E37):** concepts of 32 keys kept 94 % of the window→dense gap at 16k and concepts of 128 keys
    81 % (8 keys: 100 %); there the coarser concept was also the unit that is opened, so the open got less precise
    too. E39 keeps the opened unit at about 8 tokens and makes only the summaries coarser. At 150M, switching the
    summaries off costs 0.023 nats at 16k and 0.068 at 64k: most of the gain is the word-for-word reads.
  - **Two-level search lost once:** at 30M the catalogue's page-first search recovered 3.2 points less of the
    window→dense gap than its flat search at 16k and 15.7 points less at 64k (E33t stage A). Those pages were
    positional (256 adjacent tokens); a page key says little about its content.
  - **The block-bound concept reasoner gave no gain** at 30M (E37b: −0.2 points at 16k). It is not in this bet.

## Hypothesis
If the reading layer groups its memory the way text is written — **contiguous spans** cut where the meaning shifts,
then **document-wide concepts** that each span joins or founds — instead of equal-size content groups inside fixed
512-token blocks, then a 150M model on the unchanged recipe (a) closes at least half of concept memory's gap to the
topic index on the retrieval tasks that need several far items, (b) keeps concept memory's long-document loss up to
64k and loses less past it, and (c) gives each reader a memory whose number of entries grows more slowly than the
document — because a fact's tokens are opened together, a one-off fact gets a group of its own, and everything said
about one thing across the document is reachable through one entry.

## Builds-on
- **Foundation (reused unchanged):** the single entrypoint `scripts/run_e33n.py` (size `m120t`), `PerceiverARLM`
  (`nn/perceiver_ar_lm.py`: shared 384-wide table and gated input map, 3 local layers, reading layer + 1 local layer
  looped 4 times with shared weights, 8 more local layers, tied factorised head), the exact-read machinery
  (`nn/exact_read.py`: `GroupIndex`, `groups_from_spans`, `choose`, `OpenTable`, `ChoiceList`, `open_term`), and the
  concept read's statistics, summary logit, length scale and two-call flex merge (`nn/concept_memory.py`:
  `summary_logit`, `summary_log_scale`, `attend_concepts`, `_attend_concepts_flex`).
- **Init / checkpoint:** random init, seed 42, as the other four models. No warm start: the keys must grow up with
  the new grouping.
- **Baseline to beat:** concept memory at 150M, `Meridian21Lab/concept-memory-140m-11.5bt` (arm `e37a`, run
  `e33n_m120t_e37a_muon0.01_tok8.0e9_seed42`, S3 `runs/e38/`). **Measured ceiling for retrieval:** the topic index,
  `Meridian21Lab/topic-index-140m-11.5bt` (arm `lsa`), same data, seed, budget and layers. Full attention
  (`full-attention-140m-11.5bt`) is the reference inside 64k, not an opponent.
- **Materially new:**
  1. the groups are **contiguous and of variable length** (1–16 tokens), cut by one backward-looking comparison per
     token; no k-means, no balance constraint, no fixed number of groups per block;
  2. **concepts live for the whole document** and are formed online (a span joins or founds), with a causal
     version of every concept per 512-token stride; there is no bank and no fixed count;
  3. a **two-level choice over content clusters** (concepts, then their spans), chosen by match and not by size;
  4. a summary stands for **what was not opened** of its concept (remaining count), so a large concept can be opened
     in part without losing or double-counting the rest.
  Zero new weights: the model has the same 141,506,208 parameters as concept memory.
- **Not new, kept on purpose:** the 512-token window rule (own stride + the one before, raw), 4 sinks, 512 opened
  tokens per reader and pass, one softmax over sinks ‖ window ‖ opened ‖ summaries, the second-order summary logit,
  the length scale, the loop of 4 passes, the U-net skips.

## The architectural bet
One coherent change: **how the reading layer's memory is grouped and searched.** Everything below happens inside the
reading layer (layer 3), without gradient through the grouping; the statistics carry gradient to the member tokens'
keys and values exactly as today.

Shapes are given for a 16k row (S = 16,384, d = 64, 14 query heads, 1 key/value head).

### 1. Spans (replaces the per-block balanced k-means)
- **Signal:** the reading layer's keys of the **first loop pass** (after layers 0–2, the pass marker, `wk` and the
  key norm), as unit vectors k̂ [B, S, 64]. Sinks (the first 4 tokens of a document) and padding are never members.
- **Cut rule:** a new span starts at token t when cos(k̂_t, k̂_{t−1}) < θ, or the document changes, or a 512-token
  stride starts. One shifted dot product for the whole row.
- **Bounds, by construction:** a run longer than 16 tokens is split every 16; a stride with more than 96 natural
  cuts keeps its 96 lowest-cosine ones. So every span has 1–16 tokens, never crosses a stride or a document, and a
  stride holds at most 128 spans (32 forced + 96 natural).
- **Only tokens that can be read from memory form spans.** A token is read as memory by readers of its own
  document two strides later, so in each stride only the last document can matter, and only if it runs on that
  far; shorter documents form no spans (rows of thousands of tiny documents exist in the data). A new document
  restarts the concept slots.
- **θ is held by a slow controller during training** so that the average span is **8 tokens** (the granularity of
  concept memory's 8 keys per concept): after each training step θ moves a small step against the error of the
  observed cut rate (target 1 cut in 8 tokens), from counters summed over all cards. θ is a saved buffer and is
  **frozen at test time**, where the number of spans then follows the text: more in dense passages, fewer in
  repetitive ones. Without the controller the granularity would follow the keys' drifting geometry.
- **Span statistics** (per pass, from that pass's keys and values, additive): n, Σk, Σ|k|², Σv, and the unit
  centre û = normalise(Σk̂).
- **Shapes:** 32 strides × 128 slots = 4,096 span slots, about 2,048 used. The open table T is
  [B, 16,384, 4,096] int16 (134 MB per row; 2.1 GB at 64k, the catalogue model's size).
- **Cost:** replaces ~400 small kernels per call × 4 calls per forward by a handful of kernels once per forward.

### 2. Living concepts (document-wide, formed once per forward)
- **Rule:** strides are processed in reading order. Every span of stride s is compared with the concepts of its own
  document as they stood after stride s − 1 (cosine of unit centres). It **joins** the best one if the cosine is at
  least λ, otherwise it **founds** a concept. Spans of the same stride that would found near-duplicates are merged
  by three parallel rounds of the leader rule inside the stride (earliest unresolved span leads; spans within λ of a
  leader follow it). A concept's centre is the normalised sum of its members' unit keys, so it moves as spans join.
- **λ is held by the same kind of controller** so that on average **1 span in 8 founds** a concept during training
  (about 64 tokens per concept at the training lengths); saved, frozen at test time, where the growth of the
  concept count with length is then a property of the text (readout R1).
- **Capacity:** C_max = S / 16 concept slots per row (1,024 at 16k), allocated in order; when full, spans join their
  nearest concept whatever the cosine. Concepts never mix documents.
- **Formed once, used by all four passes:** the span cuts and the span→concept assignment come from the first pass's
  keys; each pass recomputes the statistics from its own keys and values with the fixed assignment (scatter-adds).
- **Causal versions:** a reader in stride τ sees its own stride and the previous one as raw tokens, and the memory as
  it stood after stride τ − 2. So each concept has one **version per stride**: cumulative sums over the strides,
  [B, 32, 1,024, 64] for Σk and Σv (2.1M numbers each at 16k; 134 MB each at 64k), with gradient. A reader never sees
  a statistic that contains a token it must not see, and cached decoding gives the same numbers as a full forward.
- **Cost:** one loop over the strides (32 at 16k, 128 at 64k) of about 30 small kernels each, once per forward.

### 3. The read (per reader, per pass; no gradient in the choice)
1. **Concepts first:** score every visible concept by the estimated attention weight of an average member,
   max over the 14 query heads of q·μ_k/√d + |q|²σ²/(2d) (today's summary logit **without** log n, so size does
   not win), and keep the best **32**.
2. **Then their spans:** rank the visible spans of those 32 concepts by the same score on the span's own
   statistics, best first, and open them until **512 tokens** are held (`choose`, up to 256 spans, the last one cut
   short). A test-time switch lets all visible spans compete (flat search), to measure what the first level costs.
3. **One softmax** over: the document's 4 sinks ‖ the raw window ‖ the opened tokens ‖ **one summary per visible
   concept**, with key μ_k and value μ_v of its version and logit bias log(n − n_opened) + |q|²σ²/(2d) + the length
   scale. A concept opened whole drops out; a concept opened in part keeps a summary for the rest (same mean
   assumed). Every past token of the document is counted once: in the window, opened, or inside one summary.
- **Shapes:** summary entries 32 versions × 1,024 slots = 32,768 keys, of which a reader sees one version (about
  256 non-empty at 16k; concept memory shows 1,920); the remaining-count table is [B, 16,384, 1,024] int16.
- **Flex path:** unchanged structure — raw call (window, sinks, opened) and summary call merged by their
  log-sum-exp; the summary call's block mask selects the reader's version.

### 4. What stays out
No reasoner over the concepts (stage 3 of the design, a later spec), no concept tree (stage 4), no learned writer,
no index loss, no change to the loop, the skips or any other layer.

### Configuration (one new value of `par_global_read`; no fork)
`par_global_read = "living"` with `living_stride 512`, `living_span_max 16`, `living_span_cap 128`,
`living_span_target 8`, `living_found_target 0.125`, `living_keep 32`, `living_levels 2` (1 = spans only: every span
is its own concept, flat search by the same match score, one summary per unopened span), `living_search
two_level | flat` (test switch), `living_score match | mass` (`mass` = the existing read's rule, the estimated
attention mass with log n; a test switch, and what the regression test against the existing read uses),
`living_servo on | off`, plus the existing `concept_sinks 4`, `concept_top_k 512`, `concept_variance`,
`concept_summaries`, `concept_sum_len`. Arms in `scripts/run_e33n.py`: `living` and `living_spans`.

## Why this is not a safe retread
- Not a retune of concept memory: the grouping principle changes from "equal content clusters per block" to
  "contiguous spans + open-ended document-wide concepts", and the search from one level to two.
- Not the topic index: that has a fixed 64 buckets per block from Ward merges of 4-token pools, a flat cosine
  choice and no summaries.
- Not the catalogue's lost two-level search: the first level here is a content cluster, like the coarse cells of an
  inverted-file vector index (search a few cells, then their vectors), not a positional page.
- Analogies it stands on: text segmentation by dips in adjacent similarity (TextTiling) and H-Net's dynamic chunking,
  whose ablation found content-dependent boundaries better than fixed-width pooling
  (`docs/4_Research_Notes/hierarchy_lessons_hnet_ncm_mai_20261030.md`); one-pass leader clustering with additive
  cluster features (BIRCH), which is also the route to a concept tree; the fast-multipole split kept from E37
  (near field exact, far field by moments).

## Arms
| arm | what | where | role |
|---|---|---|---|
| `living` | spans + living concepts (the bet) | 150M on AWS | the model |
| `living_spans` | spans only (`living_levels 1`) | no run planned | first build milestone; kept as a config for attribution later |

Not in this spec (each ≈ one more 150M run, about $350): a 150M run of spans alone (only if the result needs
attribution), a second seed, the concept reasoner, the concept tree.

## Pre-flight checks (home GPU, $0, before any training)
On the released concept-memory model (the author's own weights, public Hub repository or S3 `runs/e38/`, about
0.6 GB), reading-layer keys and queries captured on held-out documents.
- **P1 — is there a span signal?** Distribution of the adjacent-key cosine at 16k on the seven long sources; θ for
  a mean span of 8; span-length histogram; mean cosine at lag 1 against lag 8. Starting value of θ.
- **P2 — is the diagnosis right?** On the RULER prompts concept memory fails at 8k and 16k (all values of one key,
  several keys at once), for the tokens of each expected answer in the haystack: in how many groups they sit; what
  share the last reader before the answer opens, in any pass; what share of that reader's attention goes to opened
  tokens, summaries and window. The same coverage with the E39 rules simulated on the same keys and queries (spans
  + match, flat and two-level). Three outcomes: answers are **not opened** (grouping or choice: E39's target);
  **opened but outweighed by summaries** (crowding: E39 helps only through fewer summaries; reported before
  training); **opened and attended, answer still wrong** (use, not memory: K0).
- **P3 — how do concepts grow?** The leader rule on 16k, 64k and 128k held-out documents for λ from 0.5 to 0.9:
  concepts against tokens, share of single-span concepts, the largest concept's share of tokens. Starting value of
  λ, and the reachable mark for readout R1.
- **P4 — speed and parity** of the built read on one home card: tokens per second at 4k and 16k against the
  concept-memory arm at the same size; the unit tests below.

### Pre-flight results (2026-11-22, Odra, the released concept-memory model; `scripts/e39_preflight.py`)
- **P1 — span signal: present.** First-pass keys of 112 held-out 16k rows of the seven long sources: adjacent
  cosine 0.653 against 0.361 at lag 8 (K0 needs a gap of at least 0.05; it is 0.29). θ for a mean span of 8:
  **0.486** (0.475–0.504 per source); there 9 % of spans have 1 token and 22 % reach 16, a stride holds 64 spans
  (p95 89, max 107), none reaches the 128 cap. The cuts do not follow words (50 % on a word start against 58 % of
  tokens): they isolate rare, content-heavy tokens such as names and identifiers.
- **P3 — concept growth: at the mark.** λ for 1 span in 8 founding: **0.652** at 16k, 0.702 at 64k. With 0.702
  the concepts grow 1.58× from 64k to 128k (15 documents, median 1.59, range 1.21–1.89; linear = 2.0), with 0.652
  1.51×: R1's 1.6 mark sits right at what these keys give. **Skew:** the largest concept holds 41 % of a 16k
  document's tokens (20 % at 64k) and about half of the concepts hold a single span; leader centres drift toward
  the average key.
- **P2 — the diagnosis: not confirmed (K0's second condition).** RULER, 100 prompts per task. Concept memory puts
  a value's tokens in about 2.5 groups, E39's spans in about 1.1. But the missed values are already read word for
  word and get as much attention as the found ones:

  | length, task | score | summaries off | missed values fully held by some reader | best-pass attention, missed vs found |
  |---|---|---|---|---|
  | 8k several keys | 0.328 | 0.35 | 96 % | 0.075 vs 0.071 |
  | 8k all values of one key | 0.445 | 0.407 | 100 % | 0.113 vs 0.107 |
  | 16k several keys | 0.05 | 0.022 | 93 % | 0.059 vs 0.04 |
  | 16k all values of one key | 0.203 | 0.235 | 100 % | 0.099 vs 0.069 |

  The third loop pass does the opening; summaries off moves no score beyond the ±0.09 noise. The typical 8k failure
  is one value written and then repeated. This is the third outcome above: **use, not memory → K0 tripped.**
- **P4 — speed: passed (2026-11-23 08:35–08:49 UTC, Odra, one RTX 3090, the 150M model, Muon, gradient
  checkpointing, `--fast`, the same settings for both).** Tokens per second, living concepts against concept
  memory: **10,956 against 10,442 at 4k (r = 1.05)** and **7,644 against 7,239 at 16k (1.06)**; peak memory the
  same (3.2 / 4.3 GB at 2 and 1 rows per pass). K3 and S7, read as ratios on the home card for an H100 run: met.
  Unit tests: 19 on the CPU, the cached-decoding suite for both arms, 17 on Odra's GPUs (flex equals the streamed
  read at the 150M shapes at 4k and 16k, cached decoding equals the flex forward across a stride end, two cards
  hold the same thresholds); 141,506,208 parameters for both arms.
- **Overridden by the author, 2026-11-23** (quoted in Status): E39 is trained as a different architecture and
  compared, not as a fix of concept memory's grouping. The probe of the topic-index model through the same record
  (`probe_prompt_lsa`, written and tested) was not run.

## Success criteria (set BEFORE running; 150M, seed 42, the E38 tests unchanged)
Ceilings are the measured scores of the topic index (retrieval) and of concept memory (long text) on the same data.
Run-to-run noise of one RULER task at 100 prompts is ±0.09; of the mean of 13 about ±0.02.
- **S1 (several far items, the bet):** mean of four RULER cells — all values of one key and several keys at once,
  at 8k and 16k — **≥ 0.40**. Concept memory 0.25 (0.34, 0.24, 0.32, 0.11); the topic index 0.54 (0.64, 0.39,
  0.69, 0.43). 0.40 is half of the gap, three times the noise of a four-cell mean.
- **S2 (retrieval overall):** RULER mean of 13 **≥ 0.49 at 8k and ≥ 0.41 at 16k** (concept memory 0.439 / 0.373;
  topic index 0.540 / 0.439).
- **S3 (long text kept):** loss on the last 4,096 tokens of the held-out spans **≤ 2.136 at 16k and ≤ 2.313 at 64k**
  (concept memory 2.126 / 2.293; topic index 2.129 / 2.299; catalogue 2.147 / 2.333).
- **S4 (single lookups kept):** both single-number needles ≥ 0.95 at 4k, 8k, 16k and 32k (concept memory 0.98–1.00);
  one number among distractor keys at 16k ≥ 0.80 (0.91).
- **S5 (past the training length):** on the 15 held-out 128k documents, the whole 127k of context is at most
  **0.031** nats worse than the last 61k alone (concept memory +0.060; topic index +0.031; full attention +0.014).
- **S6 (general ability unchanged):** BLiMP ≥ 79.6 (80.56) and the 7-task mean ≥ 45.2 (46.2).
- **S7 (cost):** training speed at least 0.85 × concept memory's on the same node: ≥ 90k tokens per second at 4k,
  ≥ 59k at 16k, ≥ 18k at 64k (105.6k / 69.7k / 21.6k on 4 × L40S). If the run trains on an H100, where concept
  memory was never timed, S7 and K3 are read as the same ratios against concept memory on one home card (P4).

The bet **succeeds** with S1 and S3 and S4; S2, S5, S6, S7 are reported as met or missed. No "beats" claim follows
from any of them: inside 64k these are no-harm and gap-closing checks.

## Readouts that decide the next step (not pass marks)
- **R1 (toward 10M):** with frozen thresholds, concepts per document at 128k against 64k on the 15 held-out
  documents (linear growth = 2.0×). At most 1.6× → concepts alone carry the memory to long documents and the
  concept reasoner comes next; above 1.8× → the concept tree comes first. The mark is re-read after P3.
- **R2 (what the first level costs):** S1's cells and the 64k loss with the flat search switched on at test time.
- **R3 (what the summaries carry):** the 16k and 64k loss with summaries off (concept memory: +0.023 / +0.068).
- **R4:** the grouping's own numbers through training — mean span length, share of spans at 16 tokens and at 1,
  spans per stride, share of strides that hit the cap, concepts per document, share of single-span concepts, the
  largest concept's share, θ and λ, tokens opened per reader, share of attention on opened / summaries / window.
  **Watched: the largest concept's share of tokens** (W&B `living/largest_share`, with `living/single_span_share`).
  On concept memory's frozen keys P3 measured 41 % of a 16k document and 20 % at 64k, with about half the concepts
  a single span; in training the controllers and the keys growing up with the grouping should break it up.
  Reported at step 2,000 with K2a (added 2026-11-23 at the starting session's request).

## Kill criteria (set BEFORE running)
- **K0 (pre-flight):** P1 shows no span signal (mean adjacent cosine less than 0.05 above the lag-8 cosine), or P2
  shows the failing answers are already opened and attended → stop before the build's training and report; the
  weak spot is not the grouping.
- **K1 — withdrawn** (the 30M screen at home; author, 2026-11-22: "Skip it"). The code is not reused.
- **K2a (150M, step 2,000 of stage 1, about $20 spent):** held-out loss more than **0.05** nats above concept
  memory's own run at the same step (read from its W&B run; the optimizer test before that run measured 2.283 at
  step 2,000) → stop the node and inspect. Added when the screen was withdrawn: it is the first evidence that the
  model learns with the new grouping.
- **K2 (150M, end of stage 1):** held-out loss above **2.155** (concept memory 2.134; the four models span
  2.134–2.145) → stop before stage 2 and inspect. Stage 1 is 53 % of the run's cost.
- **K3 (speed):** below 0.70 × concept memory's speed over the first 500 steps on the node (< 74k tokens per
  second at 4k) → stop and fix; do not pay for a slow run.
- **K4 (money):** the run stops if its own cost would pass **$450**, and nothing launches if the ledger total would
  pass the **$5,000** cap (`MC_BUDGET_USD`, checked by `infra/aws/keep_running.sh` before every launch).

## Plan
- **Data:** `m21mix_v2` (SmolLM2 tokens), unchanged: 8.0B tokens in 4k rows, 3.0B in 16k rows, 0.5B in 64k rows,
  the same shards in the same order as the other four models. Stages 2 and 3 on `m21mix_v4` since 2026-11-24 (see
  Status): the E38 recall run's recipe.
- **Compute:** home servers (Odra, Polonez) for the checks, the build's GPU tests and a short pipeline check, under
  the cooling rules. For the 150M run (author, 2026-11-23: "Lets try on just one H100, 8 maybe to much ... i don't
  want to spent to much money"): **one spot H100 first** (`p5.4xlarge`, us-east-1, the cheapest zones first: in
  the week to 23 Nov 06:05 UTC, 1c median $3.54/h and 1f $3.70/h, the other zones $4.67/h), **never on demand**
  ($6.88/h: dearer than the L40S node at any plausible speed). Our models have never been timed on an H100; the
  estimate is 1.5–2.5× one L40S card, i.e. 0.40–0.68 of the 4 × L40S node: about 62–103 h with tests and $225–480,
  against about 42–49 h and $250–365 on the node (week medians $6.12–7.45/h). **Money rule:** after the first 300
  optimizer steps the run compares its own speed per dollar with the node's: it stays on the H100 only if
  tokens/s ≥ (H100 price ÷ node price, both read at launch) × 105.6k × r, r = E39's speed ÷ concept memory's on the
  same home card (P4); otherwise it checkpoints, stops the H100 (a few dollars lost) and resumes on the 4 × L40S
  spot node. If no spot H100 comes within 6 hours of launch readiness, it takes the node. Checkpoints every 400
  steps on the H100 (800 steps there would be about two hours of work).
- **Steps:** 15,259 × 128 rows of 4k, 5,722 × 32 rows of 16k, 954 × 8 rows of 64k; Muon peak 0.01 (a tenth in the
  64k stage) + AdamW for vectors, bf16, flex attention, `--fast`, seed 42.
- **Launch (150M):** `infra/aws/jobs/e38_board.sh 42 muon:0.01 living` through `infra/aws/keep_running.sh` with
  `MC_SPOT=1 MC_BUDGET_USD=5000`; a thin wrapper may set the experiment tag and the S3 folder to `runs/e39/`. W&B
  name "150M living concepts, Muon".
- **Order of work:**
  1. Read the spend (`infra/aws/status.sh`) and the servers' state; P1–P3 on the released model.
  2. `E39_plan.md`, then the build: spans only first (a swap of the labelling behind the existing read), then the
     concepts, versions, two-level choice and remaining-count summaries; cached decoding and the long-length list
     path for the tests.
  3. Unit tests, then P4 on a home card.
  4. A pipeline check on a home card, not a screen: a few hundred steps of each of the three stages at a small
     size and the tests on the result, so the paid run cannot die on a crash (as E38's plan step 3).
  5. The 150M run on AWS if K0 passes; K3, K2a and K2 read during the run; the E38 tests on the 64k model.
  6. Capability checks core package for the new read on the home servers (`capability-checks`), results to the
     ledger and the NAS; `experiment-track` for the registry and the run report.
- **New foundation code:** a reusable module for the grouping and its index (`nn/living_concepts.py`), selected by
  `par_global_read = "living"` in `PerceiverARLM`; additions to `nn/concept_memory.py` / `nn/exact_read.py` only
  where the read needs the versioned summaries and the remaining count. No new training script.
- **Unit tests (CPU reference path and GPU flex path):** causality (changing a token changes no earlier output, and
  no reader two strides back or less sees it through the memory); every past token counted exactly once; identical
  member keys → the summary read equals full attention; spans-only with given labels and `living_score mass` equals
  the existing concept read with the same labels; cached decoding equals the full forward at 4k and 16k; the bounds (span ≤ 16, ≤ 128 per
  stride, no span across a stride or a document, concepts ≤ C_max, overflow joins); padding readers read zero;
  thresholds frozen in eval and moving toward their targets in training, equal on all cards; flex equals the
  reference path.

## Risks
- **The diagnosis may be wrong** (P2): the topic index may win on multi-item tasks because it has no summaries to
  share the softmax with, not because its groups are contiguous. E39 reduces the summaries about 8× at 16k, so it
  moves in that direction too, but would not isolate it; R2 and R3 are there to tell.
- **The first level may hide the right span** (the catalogue's lesson). Mitigations: content clusters, 32 concepts
  kept, the score's variance term, the flat test switch.
- **Coarser summaries** (about 64 tokens per concept against 8) may give back part of the 0.023–0.068 nats the
  summaries carry; S3 allows 0.010 at 16k and 0.020 at 64k.
- **The thresholds are in cosine units of keys that move during training.** The controllers hold the two ratios in
  training; at test time the thresholds are fixed and R4 shows whether real documents stay inside the bounds.
- **Stage 1 trains on 4k rows of short documents**, where few readers have any memory two strides back; the
  memory is mostly shaped in stages 2 and 3, as for the other models.
- **Three changes land together** (spans, concepts, choice by match). That is the bet as approved; attribution comes
  from the test switches, and from a spans-only run only if needed.
- **No small-scale screen** (the author's choice, for speed): the first evidence that a model learns with the new
  grouping comes from the paid run itself. The readings inside the run bound what a bad run can cost: about $20 at
  K2a, about $180 at K2.
- **One seed.** Differences of a few points on single RULER tasks are not established.
- **Kernel work:** the versioned summary call and the remaining-count table are new flex masks; the open table
  doubles (128 slots per stride). S7 and K3 guard the cost.

## Budget
Cap **$5,000** (author, 2026-11-22). A commit of 2026-11-20 quotes about $3,089 spent; the build session re-reads the
ledger before any launch. This spec's own AWS cost: one 150M run, cap $450.

## Result
—
