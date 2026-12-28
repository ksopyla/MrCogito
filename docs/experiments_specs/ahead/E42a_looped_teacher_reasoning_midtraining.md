# E42a — a looped teacher teaches the looped student: reasoning-dense mid-training with distillation

- **Status:** pilot done 2026-12-25 05:03 UTC (log and Result below): **the data works, the teacher does not** (at
  equal dollars). By the pre-set rule the main stage runs without the teacher. **Main stage planned 2026-12-25**
  (author: "Yes plan the main stage, add more code to increase the coding and agentic work"): 45B tokens, more code
  and agentic data, ≈ $1,300; plan in [E42a_plan.md](E42a_plan.md); it waits for the author's OK to build and launch.
- **Serves:** the author's request of 2026-12-24 ("think about how to increase our evaluation metric. You can do
  better. You need to beat Qwen with our architecture … you can test crazy ideas, this is reserach work"), and the
  meridian21 release: a 0.5B concept tree whose maths and code scores are worth showing next to Qwen3-0.6B-Base.
- **Implementation plan:** the pilot's in this spec (Plan, below); the main stage's in [E42a_plan.md](E42a_plan.md).
  The architecture is E42's; the change is the data (and, in the pilot, one loss).
- **Owner / dates:** tree-concept research sessions · opened 2026-12-24

## Where we stand (cooled E42 0.5B, 83B tokens; our harness, % correct)

| test | ours | Qwen3-0.6B-Base (36T tokens) |
|---|---|---|
| MMLU 5-shot | 29.1 | 52.5 |
| GSM8K 8-shot | 5.3 | 55.3 |
| MATH-500 | 8.6 | 26.2 |
| MBPP | 4.4 | 39.4 |

- The replies are the problem, not the scoring: of 2,638 GSM8K replies, strict scoring gives 6.1 % and the last number
  in the reply 6.8 %; a fifth are unreadable and 18 % loop. MATH-500 and MBPP replies follow the format and are wrong.
- Batching does not lower our score (unlike Ouro's, pre-flight): the first 50 GSM8K questions one at a time give 6 %,
  the same as the batched tier on the same questions (6 %; 14 of 100 reply rows differ by bf16 noise, 2 garbled in
  each), so 5.3 % is the model's.
- MMLU's answer format is not the gap: scored by the answer's text instead of its letter (50 per subject, 2,850
  items, 2026-12-24) it is 30.9 ± 0.9 against 29.1 by letter on the full set; chance is 25. The gap is knowledge.
- The thinking loop's passes at test time change nothing (2026-12-24, Odra): GSM8K 5.08 / 5.3 / 5.31 / 5.23 at
  1 / 2 / 3 / 4 passes (each ± 0.6), MATH-500 8.2 / 8.6 / 9.2 / 9.4. The loop learned no reasoning to deepen: 85 % of the trunk's data
  is web text, and "Closing the Loop" (arXiv 2610.00673) finds a loop's gain depends on curated maths, code and STEM
  data; Saunshi et al. (arXiv 2502.17416) find loops favour reasoning over perplexity only when the data asks for it.

## Hypothesis

From the 80B trunk weights, a mid-training on reasoning-dense data (maths 25 %, question formats 13.5 %, code 11 %,
short worked solutions and traces 12.5 %, web 26 %, knowledge 12 %), with the next-token distribution pulled toward a
**looped teacher at the matching depth** (Ouro-1.4B: the student's T-pass forward imitates the teacher's exit after T
passes), raises GSM8K 8-shot from 5.3 to ≥ 30, MATH-500 from 8.6 to ≥ 16 and MBPP from 4.4 to ≥ 15 at no loss on
core-7, because (1) small models gain most from maths-dense mid-training (OLMo 2's Dolmino anneal: 7B GSM8K 24.1 →
67.5, arXiv 2501.00656), (2) a teacher's full distribution gives each token far more signal than the one right answer
(Gemma 2's 2B ablation 60.3 → 67.7; MobileLLM-R1 distils 2 × 100B tokens, arXiv 2509.24945), and (3) the loop finally
gets data and a depth-by-depth target to learn reasoning with.

## Builds-on

- **Foundation:** `nn/perceiver_ar_lm.py` (E42 arm `e42`), the shared trainer, `scripts/run_e33n.py` / the AWS jobs,
  `scripts/build_m21_mix.py`. No fork.
- **Init:** E42's trunk at 80B tokens (checkpoint-86788, before any cool-down; optimizer state in S3).
- **Baselines:** the first cool-down (3B tokens of trunk data: core-7 57.39, GSM8K 5.3, MATH-500 8.6, MBPP 4.4, MMLU
  29.1) and the second cool-down (6B tokens, more maths and code from the trunk's own sources; scored ≈ 19:30 UTC
  2026-12-24).
- **Materially new:** (a) new data, never in the trunk: Dolmino's maths (TinyGSM-MIND, MathCoder2 synthetic, Tulu
  maths, MetaMath, the GSM8K train split), FLAN, StackExchange, OpenMathInstruct-2 short solutions, PleIAs SYNTH
  (English); (b) a teacher loss, never used in this project; (c) depth-matched distillation of a looped teacher into a
  looped student, which we have not found in the literature.

## The bet

1. **Data (m21mix_v7, `data/mix_recipes/m21_mix_v7.json`, draft):** v6's 16 built sources reused + 10 new ones,
   all public (allenai/dolmino-mix-1124 ODC-BY, nvidia/OpenMathInstruct-2 and PleIAs/SYNTH CC-BY-4.0; checked 2026-12-24). Short worked
   solutions over long traces: small models learn badly from long chains of thought (arXiv 2502.12143); v6's traces
   are long. Every new task-like source is checked against 15 test sets (13-gram overlap, the builder's
   decontamination, now also for documents): the classic six, LAMBADA, GSM8K, MATH-500, MATH test, MMLU, MBPP,
   HumanEval, TriviaQA, BBH.
2. **Teacher (ByteDance/Ouro-1.4B, Apache-2.0, arXiv 2510.25741):** 24 layers × 2048, looped 4 times, 7.7T tokens;
   reported MMLU 67.4, GSM8K 78.9, MATH500 82.4; MMLU after 1 / 2 / 3 / 4 passes 41.2 / 60.4 / 66.7 / 67.5. Its
   tokenizer is ours: SmolLM2's 49,152 entries and merges, only ids 3 / 4 renamed (checked 2026-12-24), so the two
   output distributions compare entry by entry, no tokenizer bridge. Code pinned to the commit that was read
   (574fa66c), loaded from a clean folder with hashes checked.
3. **Loss:** next-token cross-entropy + `kd_weight` × KL(teacher ‖ student) at `kd_positions` = 1,024 random
   positions of each 4,096-token row (teacher probabilities in bf16, the student side recomputed in the backward).
   **Loop-matched, one exit deeper:** when the student's thinking loop runs T passes (T drawn from {1, 2, 3} as in
   the trunk), the target is the teacher's exit after T + 1 passes (`kd_loop_offset` 1), and the teacher runs only
   those passes (average 3 of 4). Each depth imitates a matching depth, a free teacher-assistant ladder against the
   capacity gap (TAKD, arXiv 1902.03393; distillation scaling laws, arXiv 2502.08606). Why one deeper: the student's
   single pass is already 40 layers and beats Ouro's first exit (24 layers) on text, so exit 1 would pull it back
   (pre-flight below).

## Why this is not a safe retread

The project has never trained on task-format data or with a teacher. The loop-matched target is new: it turns a
looped teacher's exits into a curriculum by depth for a looped student, the cross-depth analogue of a teacher
assistant. Risk named up front: Peng et al. (arXiv 2410.16215) saw distillation give a sub-1B student little (330M
−1.5 %, 670M +0.6 %); the pilot exists to measure that here, not assume it.

## Pre-flight (free, Odra card 1, 2026-12-24)

- Ouro-1.4B on our harness at 4 / 2 / 1 passes (GSM8K first 400, MMLU 20 per subject, MATH-500 first 200): the
  teacher's ceiling in our harness; if its 4-pass GSM8K is below 40 the teacher is not worth its cost (go data-only).
  **MMLU 68.3 / 62.5 / 41.5 % (± 1.4, 1,140 items)**, its paper's 67.5 / 60.4 / 41.2 reproduced; GSM8K at 1 pass
  24.3 % (± 2.1; last number 31.3). **Batched generation garbles Ouro's replies** (left padding): its sdpa path fails
  on padded batches at 2+ passes; with eager attention (passed at load time, `Cache/e42tier/eval_eager.py`) it runs
  but 414 of 800 GSM8K replies at 4 passes are repetition (38.0 % correct; 81 % on the clean replies) and MATH-500's
  are mostly blank lines (7.5 / 6.5 % at 4 / 2 passes: the bug, not the model). **One question at a time (no padding),
  4 passes: GSM8K 66.0 % ± 6.8 (last number 70.0), first 50 questions, no garbled reply**; the batched run scored the
  same 50 at 36 % with 56 of 100 rows garbled. The teacher passes the 40 % bar. Ouro's batched numbers in the store
  (`store_probe.csv`, tags `ouro14-T*-gsm8k` / `-math500`) are not its ability; the MMLU rows (likelihood) are.
- Teacher check (16:29 UTC): the exit after pass t is bit-identical whether the loop runs t or 4 passes (max
  difference 0.0 for exits 1 and 2), so running only the passes needed is exact. Speed on one Odra card, 4,096-token
  rows, bf16: 14,200 / 7,100 / 3,550 tokens a second at 1 / 2 / 4 passes (≈ 48 % of the card's peak; 3.7 GB): the
  cost is linear in passes. Scaled to the H100 pair against the student's ≈ 31k tokens a second a GPU, the teacher at
  3 passes on average adds ≈ 55 – 60 % → ≈ $54 a billion tokens (≈ $47 at 2 passes; $34 without).
- Distance to our cooled model (cross-entropy of the true next token, nats; two short texts, so a sketch): worked
  sums: teacher exits 1 – 4 1.31 / 0.88 / 0.88 / 0.96, ours 1.14; web text 2.68 / 1.16 / 0.93 / 0.95, ours 1.98.
  KL(teacher's last exit ‖ ours) 0.62 and 0.95; the two agree on the top token 79 % and 67 % of the time; the
  teacher's top 32 tokens hold 98 % of its probability (a top-32 sparse target would lose little).

## Pilot (two arms at equal dollars, from the 80B trunk, each a short cool-down)

Both arms: m21mix_v7 phase `mid`, the second cool-down's schedule shape (3 % warm-up to the trunk's peak 0.01,
1-sqrt decay to 0.01 ×), T from {1, 2, 3}, 256 rows of 4,096 a step; one 8-H100 node per arm, both at once
(`infra/aws/jobs/e42a_pilot.sh data|kd`; the same spend as one pair running them one after the other). Scored like the cool-downs:
7 core tasks, held-out bits per byte on v6's val shards, then the comparison tier on Odra.

| arm | tokens | ≈ cost |
|---|---|---|
| new data only | 2.4B → 3.4B (00:23 UTC, equal dollars at the measured speeds) | $82 → ≈ $88 |
| new data + loop-matched teacher (kd_weight 1.0, one exit deeper) | 1.5B (≈ $54 a billion tokens, measured basis) | $85 |

Data build on one CPU node first: ≈ $20 – 40.

**Read-out, set before running:**
- **The data works** if the data-only arm's GSM8K ≥ the better cool-down's + 4 points (≈ 4 SE at n = 1,319) with
  core-7 ≥ 56.4 (the first cool-down's 57.39 less 1 point; the new mix has less web).
- **The teacher works** if the teacher arm beats the data-only arm by ≥ 3 points on the mean of GSM8K and MATH-500
  (≈ 3 SE), at equal dollars, with MMLU and core-7 each no more than 1 point lower.
- Both work → the main stage with the teacher. Data only → the main stage without it (more tokens per dollar).
  Neither → stop E42a; the plan reverts to E42's trunk extension on web text and the final cool-down.

## Main stage (only after the pilot's read-out)

> **2026-12-25:** planned without the teacher at 45B tokens (≈ $1,300 at the pilot's measured speed), with code at
> ≈ 24 % and 5 % agentic data at the author's request; the plan's read-out (E42a_plan.md §8) replaces the gates
> below where they differ (GSM8K ≥ 42, MATH-500 on clean items ≥ 16, MBPP ≥ 20, HumanEval ≥ 15, BFCL ≥ half of
> Qwen3-0.6B-Base's, CRUXEval-O ≥ 15, MMLU ≥ 35, core-7 ≥ 57, BBH ≥ 29, BoolQ ≥ 60; kill at 12B tokens).

From the 80B trunk, the winning arm, a warmup-stable-decay run of ≈ $1,400: ≈ 25B tokens with the teacher, ≈ 40B
without. It replaces E42's planned +50B web trunk extension (≈ $1,700) and its final cool-down. Then E42's long stages
(16k / 64k decay, 256k; ≈ $600 – 700) on the result.

- **Success:** GSM8K 8-shot ≥ 30, MATH-500 ≥ 16, MBPP ≥ 15, MMLU ≥ 35, core-7 ≥ 57. Ceilings at this scale:
  MobileLLM-R1-360M base (GSM8K 39.4, MATH500 13.4, MBPP 20.8, MMLU 26.8; 4.2T tokens + 200B distilled), OLMo-2-1B
  (GSM8K 43.8, MMLU 44.3), and Ouro-1.4B in our own harness (pre-flight).
- **Stretch (the author's aim):** any of Qwen3-0.6B-Base's GSM8K 55.3 / MATH-500 26.2 / MBPP 39.4 / MMLU 52.5. Not
  expected in this budget; MMLU (knowledge, 83B against 36T tokens) is the furthest.
- **Kill:** at 10B tokens, held-out bits per byte on v6's web shards worse than the 80B trunk's by > 0.01 (the new mix
  costing general text), or the teacher KL flat over the last 2B tokens; stop and cool down what exists.

## Budget (E42 cap $6,000)

Spent $2,854 + second cool-down ≈ $210 = ≈ $3,064 · data build + pilot ≈ $200 · main stage ≈ $1,400 · long stages
≈ $650 → ≈ $5,300. The author is asked before spend nears $6,000.

## Plan / build state

- Done on the laptop (branch claude/tree-05b-8ec331): `nn/kd_teacher.py` + `kd_*` settings (tests
  `tests/test_kd_teacher.py`, 11 pass; a smoke run through the real trainer with SmolLM2-135M as a stand-in teacher
  trains and logs `kd/kl`); builder: separate reasoning/answer columns, decontamination for documents
  (`tests/test_build_m21_mix.py`, 19 pass); the v7 recipe (sources listed without a token, not built).
- To do after the OK: the data build job (v6's, with the v7 recipe; v6 sources read from S3 by `built_in`), the
  pilot job wrapper (`--mix m21mix_v7`, phase `mid`, `--set kd_teacher=ByteDance/Ouro-1.4B --set kd_weight=1.0 --set
  kd_positions=1024 --set kd_loop_matched=true --set kd_loop_offset=1`), a 20-step check on one node that the teacher fits beside the student
  in 80 GB and its measured cost per token.

## Log

- **2026-12-24 22:25 UTC** — author's OK ("Commit and run two arm test"). Pre-launch check on Odra card 1 (free):
  the real teacher (Ouro-1.4B, pinned, clean folder) with E42's 80B trunk weights through the model's own loss, two
  rows of 4,096 of maths web text: T = 1 / 2 / 3 pulled toward the teacher's exits 2 / 3 / 4, KL 0.36 nats a
  position, the backward runs, 11 GB peak. Code for the pilot: a cool-down reading another phase of a mix
  (`scripts/run_e33n.py --rows_phase`, `E33N_COOL_ROWS_PHASE`; test in `tests/test_run_e33n_mix.py`), the E42 job's
  mix, rows a step and extra settings (`E42_MIX`, `E42_ROWS`, `E42_EXTRA_SET`, `E42_CKSKIP_MAX_GB`), the pilot
  wrapper and the v7 build job (`infra/aws/jobs/m21v7_data_build.sh`). The v6 sources are being copied into the v7
  folder in S3 (server side, from the laptop) before the build node starts.

- **2026-12-25 00:07 UTC** — m21mix_v7 built (1.3 h on one CPU node, ≈ $4): every new source at its target except
  OpenMathInstruct-2 (1.15B of 3B: a few solutions per problem, and 418k documents dropped for 13-gram overlap with
  the tests, 378k of them with the MATH test set) and the GSM8K train split (3.15M of 3.2M); over the 35B main phase
  they would be read 1.2 and 2.2 times. MetaMath lost 8,824 documents to the same check.
- **2026-12-25 00:09 UTC** — both arms launched, one spot p5.48xlarge each (us-east-1f, $26.09/h). First steps: the
  data arm 277k tokens/s (69.5 GB peak), the teacher arm 123k tokens/s (67.8 GB, 20 of the 24 lower layers keep
  their activations; KL to the teacher 0.61 nats at step 30, mean exit 3.05). The teacher makes a step 2.25× as long
  (the pre-flight estimate was ≈ 1.6×), so 2.4B against 1.5B tokens would have cost ≈ $63 against ≈ $88. **Protocol
  change, 00:23 UTC, to keep the pre-registered equal dollars:** the data arm stopped at step ~90 (no checkpoint) and
  relaunched at **3.4B tokens** (≈ $88); the teacher arm unchanged at 1.5B. The read-out rules are unchanged.

- **2026-12-25 03:44 / 04:18 UTC** — the teacher arm and the data arm done (spot nodes ≈ $94 and ≈ $95, the
  stopped first data launch $6, the v7 build $9 at the tracker's CPU price). Scored on Odra card 1, 03:46 – 05:03 UTC.
- **2026-12-25 05:03 UTC — pilot read-out** (our harness; ± is one standard error):

  | | second cool-down (v6 mix) | teacher arm (1.5B) | data arm (3.4B) |
  |---|---|---|---|
  | GSM8K 8-shot, strict | 7.2 ± 0.7 | 27.3 ± 1.2 | **36.2 ± 1.3** |
  | MATH-500 4-shot | 12.0 ± 1.5 | 12.6 ± 1.5 | 14.0 ± 1.6 |
  | MBPP 3-shot | 10.0 ± 1.3 | 4.4 ± 0.9 | 7.6 ± 1.2 |
  | MMLU 5-shot | 31.9 ± 0.4 | 29.1 ± 0.4 | 31.9 ± 0.4 |
  | core-7 | 57.80 | 57.26 | 57.71 |
  | held-out bits per byte, 14 v6 sources (mean) | 0.560 | 0.590 | 0.580 |

  **The data works** (36.2 ≥ 11.2, core-7 57.7 ≥ 56.4). **The teacher does not**: the teacher arm is 5.1 points
  below the data arm on the mean of GSM8K and MATH-500 (19.9 against 25.1; the bar was 3 points above) and 2.8 below
  on MMLU. At this speed the teacher costs 2.25× per token, and the extra tokens of the data arm beat it. By the
  pre-set rule: the main stage without the teacher. Not answered here: whether the teacher wins per TOKEN (its arm
  read 1.5B tokens, the data arm 3.4B; only equal dollars was tested). MBPP fell in both arms (the mix has less code
  than v6's cool-down mix): the main stage needs more code.
- **2026-12-25 08:14 UTC — the rest of the tier** (Odra, both arms; second cool-down → teacher arm → data arm):
  BBH 3-shot 31.0 → 29.0 → **26.3** (guessing 26.1); BoolQ 64.5 → 67.6 → **53.0** (always "yes" gives 62: a yes/no
  bias in the data arm); TriviaQA 12.9 → 12.5 → 12.9; the full MATH test 12.9 → 14.0 → 13.3; MMLU-Pro (280 items)
  11.1 → 15.0 → 13.9; BBH with worked steps 31.1 → 28.0 → 29.8 (± 1.8). HumanEval 0 for every model: 135 – 154 of
  164 replies empty, a harness fault (the prompt's last newline; E42a_plan.md §7), not the models.
- **2026-12-25 05:01 / 05:29 UTC — test-set overlap** (asked by the tree-concept session before the GSM8K jump is
  used; `scripts/check_test_overlap.py`, `infra/aws/jobs/e42a_overlap_check.sh`, two CPU nodes ≈ $4): every 13-token
  window of every shard the phase `mid` reads (25 sources, 154B tokens, a superset of the pilot's rows) looked up
  among the windows of the test questions and solutions. Positive control first: 20 GSM8K and 10 MATH-500 items
  planted in a shard, all found with their answers, nothing else flagged. An item counts as found when half or more
  of its windows stand in one document.
  - GSM8K: 55 of 1,319 questions found (35 in Nemotron-CC's QA rewrites, 12 in its maths web text, 8 in its
    high-quality web, 2 in DCLM), **none in a source new to the pilot**; 2 solutions. Scored apart, the data arm gets
    36.4 % of the 55 and **36.2 % of the 1,264 not found**; the teacher arm 38.2 / 26.8; the second cool-down 5.5 /
    7.3. The jump is on questions the model never saw: not contamination.
  - MATH-500: 118 of 500 found, 57 of them in MathCoder2 (new in v7: its "write a story inspired by this snippet"
    documents quote PRM800K solutions with the MATH problem verbatim), the rest in Nemotron-CC maths web text and
    traces the trunk already read. Every model scores ≈ 23 % on the found items and 8.6 / 9.2 / 11.3 % on the rest
    (cool-down / teacher / data): **our MATH-500 figures are ≈ 3 points above their clean value** (12.0 → 8.6 for
    the second cool-down); the pilot's gain is on clean items. The full MATH test: 1,286 of 4,911 questions found,
    585 in MathCoder2. The build's filter missed them because most MATH problems are under 13 words, the length
    its word n-grams need; a token-level filter is needed before the main stage.
  - MBPP: 18 of 500 prompts found (code files, web, a code trace set), none in a new source; no score effect.
  - The teacher writes no text: it gives next-token probabilities on these same rows, so the rows are all it saw.
- **2026-12-25 17:47 – 18:57 UTC — m21mix_v8 built** (author, after 13:23 UTC: "Build and launch"; `infra/aws/jobs/m21v8_data_build.sh`,
  two CPU-node launches ≈ $12): the token-level test filter (18 test sets, 4.4M windows of 218,603 texts; a document
  goes when it holds half of one text's windows, at least 6, texts of 3+ windows) scrubbed the 25 reused sources from
  v7 (527 shards, 52.4B tokens read; most dropped: Nemotron-CC maths 4,481 documents, MathCoder2 1,942, OpenMathInstruct-2
  1,660) and checked the 15 new sources as they were built. The first launch stopped on Toucan's Kimi-K2 / Qwen3
  configs (calls in a `function_call` field, no tools column): split into `tc_toucan` (SFT) and `tc_toucan_mt`, rebuilt
  at 18:45. Short against their targets: OpenCodeInstruct 0.61B of 1.26B (after its test-score and judge filters),
  OCI-IO 0.81B of 1.01B, When2Call 5.6M (all of it); their shares fill into SwallowCode and Nemotron tool calling; no
  source is short at 45B. **Rescan of every train shard the phase reads, 18:56 UTC: 63.6B tokens in 651 shards, no
  test text breaks the rule** (`runs/…/e42a_overlap_v8_main.json`). The tool and coding-agent shards hold no chat
  special token (first 20M tokens of each checked).
- **2026-12-25 18:59 UTC — main stage launched**: two spot p5.48xlarge on EFA (us-east-1f, $25.70/h each), 45B tokens
  of m21mix_v8 `main` from the 80B trunk, fresh optimizer, 430 warm-up steps, peak to 80 %, decay over the last 20 %
  to a hundredth; checkpoints every 0.5B tokens kept in S3; done marker `main_done.json`. E42 spend at launch $3,261.
- **2026-12-25 18:44 UTC — new measures on Odra card 1** (`Cache/e42/pnew/run_new_measures.sh`): BFCL simple and
  irrelevance, When2Call, CRUXEval-O/I, HumanEval as is and without the prompt's last newline, for Qwen3-0.6B-Base and
  SmolLM2-360M first (checked against published figures), then the second cool-down, the pilot's data arm and the 80B
  trunk. (A first start at 18:20 ran Qwen at 2,048 new tokens a batch, its generation_config overriding the tasks'
  limits; fixed in the runner and restarted.)
- **2026-12-25 21:14 UTC — new measures, baselines** (Odra card 1, 2.5 h; % correct, greedy; BFCL rescored from the
  sample logs with the parser that also reads replies whose `<tool_call>` tags a special-token tokenizer lost):

  | model | HumanEval (fixed prompt / stock) | CRUXEval-O / I | BFCL simple (call made) | BFCL irrelevance | When2Call |
  |---|---|---|---|---|---|
  | Qwen3-0.6B-Base | 29.9 / 28.7 | 26.5 / 26.8 | 79.0 (95.8) | 7.1 | 36.0 |
  | SmolLM2-360M | 12.2 / 0.0 | 19.5 / 31.0 | 61.0 (98.0) | 9.6 | 40.2 |
  | E42 80B trunk | 5.5 / 0.0 | 8.5 / 5.4 | 12.3 (92.0) | 11.7 | 37.0 |
  | E42 second cool-down | 13.4 / 0.0 | 18.9 / 18.3 | 13.0 (79.8) | 15.4 | 40.4 |
  | E42a pilot, data arm | 12.8 / 0.0 | 17.9 / 16.5 | 41.8 (98.0) | 8.3 | 38.6 |

  Checks against published figures: Qwen3's report gives CRUXEval-O 27.0 for Qwen3-0.6B-Base (ours 26.5). The stock
  HumanEval prompt gives 0 for SmolLM2-360M too (same tokenizer: the prompt's last newline against the merged
  newline-and-indent token), so the fixed prompt is the one to read. When2Call: the two largest answer kinds are 35.5 %
  each, so every model sits near that floor. The pilot's data arm, which saw no tool data, makes the right call 3x
  as often as the second cool-down (41.8 vs 13.0): following the three examples' format improved with the reasoning
  data. Every model calls a tool on most questions no tool fits (irrelevance 7 – 15 %).
- **2026-12-25 — release timing** (the author's answer in the release-card session, relayed word for word: "After
  long stages"): nothing of the 0.5B line goes to the Hub before the long-document stages (16k / 64k decay, 256k)
  that follow this main stage; then the 140M tree models' release protocol. Not an OK for the long stages' spend
  (≈ $600 – 800): their plan and cost go to the author as the main stage nears its end.
- **2026-12-25 23:51 UTC — the kill check's bars** (Odra card 1, `Cache/e42/pk12/run_k12.sh`): the undecayed 80B
  trunk (checkpoint 86788), never scored on generation before, gives GSM8K 1.9 % (strict, n = 1,319) and MBPP 1.8 %
  (n = 500) in the comparison tier; its core-7 is 52.84 and its held-out bits per byte at T = 2 on v6's seven web,
  code and maths shards 0.7126 (2026-12-23). Bars at 12B: GSM8K ≥ 11.9, MBPP > 1.8, core-7 ≥ 50.84, bits per byte
  ≤ 0.7426. Spend passed $3,500 at 23:38 UTC (≈ $51/h, ≈ $4,500 at the stage's end).
- **2026-12-26 02:31 UTC — 12B kill check: passes, keep training** (checkpoint 11448, undecayed, peak learning rate;
  in S3 02:05, scored 02:09 – 02:31 UTC):

  | measure | 80B trunk | 12B into the main stage | bar | verdict |
  |---|---|---|---|---|
  | GSM8K 8-shot, strict | 1.9 | 18.5 ± 1.1 | ≥ 11.9 | pass |
  | MBPP 3-shot | 1.8 | 7.8 ± 1.2 | > 1.8 | pass |
  | core-7 | 52.84 | 51.15 | ≥ 50.84 | pass (−1.7) |
  | bits per byte, web shards, T = 2 | 0.7126 | 0.7324 | ≤ 0.7426 | pass (+0.020) |
  | BFCL simple / irrelevance (rescored) | 12.3 / 11.7 | 0.0 / 100.0 | — | regression |

  **Function calls collapsed:** the model calls no tool on any of the 400 simple questions; it asks for the values
  the question already gives ("To proceed with the calculation, I'll need the height of the triangle. Could you
  please provide the height?"), on 400 of 400, even after the one-shot example's call. The 100 % on irrelevance is
  the same habit, not judgement. Likely cause: When2Call's train SFT split (`tc_when2call`, 0.02 % of the stage,
  ≈ 2.4M tokens seen by 12B) holds only no-call replies (ask, decline), in the same single-turn
  "Tools: … User: … Assistant:" layout as the test and with the same wording; no other v8 source shows that layout
  (the others are multi-turn agent runs), so the model learned "this layout → ask". The pilot's mix had no tool
  data and called on 98 % of questions. The fix belongs with calls in the same layout (so ask-or-call is a
  choice), not with dropping When2Call; open question to the author: add such a source to the long stages, or
  relaunch now without When2Call.
- **2026-12-26 ≈ 09:30 UTC — author: "Fix in long stages"** (the main stage runs on unchanged). Checked first:
  all 15,000 rows of When2Call's train SFT are one user turn with no system text, 12,777 with tools, and none
  ends in a call (the 02:31 read had looked at 7 rows). Prepared the fix: the tool renderer's new `first_call`
  mode (`scripts/build_m21_mix.py`, two tests) turns one agent conversation into one test-shaped document —
  tools, the first user turn, the first assistant turn when it calls a tool and comes straight after the task;
  system text and everything after the call dropped. A rendered document is the BFCL prompt plus a
  `<tool_call>` block (a test asserts it). Sample of real rows (Hub row viewer, 2026-12-26): Toucan Kimi-K2 300
  of 300 rows give a document, Nemotron-SFT-Agentic-v4 297 of 300, Toucan SFT 100 of 200; ≈ 1,000 tokens
  median (90th percentile 2,200 – 4,800), one call in 85 – 96 % (Toucan SFT 55 %), median 5 – 7 tools listed;
  40 – 55 % of scalar argument values appear verbatim in the question (most of the rest are reformatted: dates,
  lists). Same licences and the same 13-token test filter as the main stage's tool sources (BFCL and When2Call
  test questions are in it). For the long-stage plan: two sources, Toucan Kimi-K2 + Qwen3 and Nemotron v4
  tool_calling with `"first_call": true`, ≈ 60M tokens (≈ 60k documents, about four call documents per
  When2Call row), When2Call kept once; checked by BFCL simple and irrelevance and When2Call after the decay.
- **2026-12-26 20:52 UTC — main stage done** (checkpoint-42915, 45B tokens from the 80B trunk, 125B in all;
  25.9 h on the EFA pair, ≈ $1,331, E42 total ≈ $4,592 of the $6,000 cap). Held-out loss (W&B eval) fell through
  the decay from 1.340 to 1.1193 at step 42,670 (learning rate 2.4e-04); no reclaims after launch, two laptop login
  expiries waited out by the keeper. The nodes shut themselves down; both Elastic IPs released at 21:00 UTC.
  Final scoring on Odra card 1 from 20:56 UTC (`Cache/e42/pmain/run_main.sh`, tag `e42a-main-125b`): 7 core tasks +
  WikiText, held-out bits per byte at T = 2 and 1, GSM8K / MATH-500 / MBPP / MMLU, BFCL simple and irrelevance,
  then the loop test (GSM8K and MATH-500 at T = 1 and 3), the rest of the comparison tier and the loop probes.
- **2026-12-27 03:46 UTC — long stages done** (from the 125B model, arm `e42_testread40`: two in five rows read the
  past through the summaries only; one run of 16k then 64k rows, then 256k rows from the 64k final). 16k: 2,289 steps,
  1.20B tokens, 22:23 – 01:39 UTC, held-out loss (W&B eval, 16k rows) 1.583 → 1.532 falling every 200 steps, peak
  13.2 GB a card. 64k: 381 steps, 0.40B, 01:39 – 02:53 UTC, eval (64k rows) 1.686 → 1.681, 20.2 GB, ≈ 55k tokens/s.
  256k: 60 steps, 0.25B, 02:53 – 03:46 UTC, 62.2 GB a card, ≈ 78k tokens/s (no eval rows at this length). Every
  stage's final in S3; `long_done.json` written 03:46:28 UTC; the pair shut itself down, both EFA Elastic IPs released
  at 03:58 UTC. Cost ≈ $290 (the stopped first try $11, the relaunch ≈ $276, data builds ≈ $3) of the $650 hard stop;
  **E42 total ≈ $4,881** of the $6,000 cap. Scoring of the 256k final on Odra card 1 from 03:57 UTC
  (`Cache/e42/plong/run_long.sh`, tag `e42-long-256k`): core 7 + WikiText, held-out bits per byte at 4k (T = 2),
  GSM8K / MATH-500 / MBPP / MMLU, BFCL + When2Call (the first-call rows were in the long mix), BBH step by step and
  MMLU-Pro (the stuck-reply rate), then the release long tests (real documents 64k / 128k with the read off / no
  summaries / summaries only, RULER 16k, the cross-model 64k test, the board tier), the rest of the tier, the planted
  numbers at 512k / 1M / 2M and 4M (the trained carry from the config, no test-time switch), RULER 32k needles.
- **2026-12-27 05:10 UTC — the long model's short-skill read-out** (Odra card 1, 03:57 – 05:10 UTC; tag
  `e42-long-256k`, against the 125B model in brackets): core 7 **57.46** (57.70; S1 ≥ 55 held) — ARC-C 32.7 (34.3),
  ARC-E 61.2 (61.4), HellaSwag 46.0 (46.4), LAMBADA 46.1 (44.4), PIQA 67.3 (67.8), SciQ 93.1 (92.7), WinoGrande
  55.8 (56.9); WikiText word perplexity 22.43 (22.20). Held-out bits per byte at 4k, T = 2, mean of 14 sources
  **0.5744** (0.5710; code 0.424 vs 0.434 and DCLM 0.909 vs 0.913 better, the reasoning traces 0.4 – 1.6 % worse).
  GSM8K 42.2 % (44.8), MATH-500 math_verify 19.4 % (17.2), MBPP 21.6 % (23.2), MMLU 29.1 % (29.8). BBH step by step
  (20 a task) 27.4 % (23.5): states an answer 78 % (77 %), repeat loops 43 (40); MMLU-Pro (20 a subject) 12.5 %
  (9.3): states an answer **86 %** (71 %), repeat loops **32** (58). **The function-call fix did not work:** BFCL
  simple 0.25 % (0.75 %; one call in 400 replies), irrelevance 100 % (it never calls), When2Call 68.1 % acc_norm /
  66.2 % acc (Qwen3-0.6B-Base 36.0, pilot data arm 38.6 — in-distribution: When2Call's train set is in both the main
  and long mixes). The replies still ask for values the question gives ("I need the height. Could you please provide
  the height?" with the height in the question), also when the prompt holds a solved example; the first-call rows
  were ≈ 2 % of the cut 16k stage (≈ 26M tokens if drawn in proportion, 1.2B of the planned 3B). Long tests next
  (release harness, then the rest of the tier, the planted numbers, RULER 32k).
- **2026-12-27 07:26 UTC — the long model's long tests** (release harness on Odra card 1, 05:10 – 07:26 UTC, modes
  off / nosum / sumonly; `Cache/e42/plong/release`; summaries by `scripts/e40_longctx_summary.py`, paired on the same
  documents with the interim model `cpt_C2rep50`). **RULER 16k (13 tasks, 100 each) 0.623** (interim 0.489,
  Qwen3-0.6B-Base 0.679; **S3 ≥ 0.60 met**): single needles 1.00 / 1.00 / 0.94, multikey 0.92 / 0.62 / 0.27, multi-query
  0.78, multi-value 0.85, common words 0.43, frequent words 0.45, HotpotQA 0.37, SQuAD 0.45, variable tracking 0.02.
  **Real documents at 128k** (15 documents, nats per token of the last 4,096): 2.2366 [1.84, 2.59] against the
  interim's 2.3198 — paired −0.083 [−0.114, −0.053], better on 14 of 15 (**S4's reading part met**); the memory read
  off 2.4442 (interim 2.5611, paired −0.117), so the far past is worth 0.208 nats here against 0.241 for the interim
  (paired −0.034 [−0.046, −0.023], smaller on 14 of 15): the gain is the bigger local model, not a better far read.
  **Summaries' share of the far past at 128k 42 %** [33, 50] (interim 55 %; **S4's share part missed**; summaries alone
  recover 0.087 nats, opening without summaries 0.109). 64k (55 documents): 2.1712 (paired with the interim −0.067
  [−0.080, −0.053]), the far past (whole document vs the last 1,024 tokens) worth 0.134 (interim 0.142, paired
  −0.008), summaries' share 46 % [41, 51]. The protocol's finding that the last long stage sets the share (training
  protocol, part A2) points at the cut 256k stage (60 steps, 0.25B tokens) as a likely cause; untested. Board tier:
  BLiMP 80.3, ARC-Easy 63.1, WikiText bytes perplexity 1.789. Rest of the tier running from 07:26 UTC.
- **2026-12-27 08:00 UTC — the long model's tier done** (07:26 – 08:00 UTC; against the 125B model in brackets): full
  MATH (5,000, math_verify) 18.42 % (18.66), HumanEval 4.9 % (6.1; two problems), BBH without steps 29.6 % (29.9),
  TriviaQA 13.0 % (12.5), **BoolQ 59.8 % (63.2; ± 0.9, a real drop)**, HellaSwag 46.0 (46.4), PIQA 67.1 (67.8),
  WinoGrande 55.6 (57.5; ± 1.4), ARC-Easy 63.2 (64.5), ARC-Challenge 32.5 (34.3; ± 1.4). Short skill held within
  noise except BoolQ and small drops on WinoGrande and ARC-Challenge — the long stages' usual forgetting (training
  protocol, part A2). Planted numbers at 512k / 1M / 2M from 08:00 UTC, then 4M, then RULER 32k needles.
- **2026-12-27 11:40 UTC — planted numbers at 512k / 1M / 2M** (`scripts/e41_long_needle.py`, mix_xl1, 8 depths,
  top-down, streamed from 524,288, queries log-scaled from 262,144; the trained carry from the config — `tree_carry`
  64, add, up to 2 — and no test-time switch): later digits **56 / 56 / 56 of 56** (interim with the test-time carry,
  P4: 56 / 54 / 54; **S2's 512k – 2M part met**), whole number 7 / 8, 8 / 8, 8 / 8 (the one miss at 512k answered
  ":" first, then every digit right). 150 / 391 / 1,109 s a row, peak 12.6 GB on the card at 2M. 4M from 11:40 UTC
  (≈ 3,000 s a row if the slow-down per doubling holds, ≈ 7 h), then RULER 32k needles.
- **2026-12-27 20:07 UTC — planted numbers at 4M** (11:40 – 20:07 UTC, same harness, trained carry, no test-time
  switch): later digits **50 of 56** (0.893; first answer token 8 / 8; whole number 5 / 8). The interim model: 29 bare, 45
  with its trained carry (P4), 48 with the test-time carry — **S2's 4M part met** (≥ 48), at 16× the longest training
  row. 3,800 s a row (3.4× the 2M row), peak 20.3 GB on the card — still inside a 24 GB card, with ≈ 3.7 GB to
  spare. S2 now waits only on the 10M read (≥ 21 of 28), which needs a 48 GB card. RULER 32k needles from 20:07 UTC.
- **2026-12-27 20:52 UTC — RULER 32k needles; long scoring done** (`release_evals.sh`, `ruler_32k_a`, 100 a task,
  2,737 s): mean of the five needle tasks **0.902** (published concept-tree-140m-66.1bt 0.776, the 150M full-attention
  model 0.410). Single needles 1.00 / 1.00 / 0.92 (66.1bt: 1.00 / 1.00 / 0.40), multikey 0.98 / 0.61 (66.1bt: 0.67 /
  0.81 — the one task where the published model leads). Against its own 16k read: single 1.00 / 1.00 / 0.94, multikey
  0.92 / 0.62 — no fade from 16k to 32k. Every step of `run_long.sh` exited 0 (03:57 – 20:52 UTC).
- **2026-12-28 10:53 UTC — the 10M read launched** (author 2026-12-28 "Run it", ≈ $60): four on-demand g6e.xlarge
  nodes `e42-far10m-a…d` (one 48 GB card each; us-east-1a, 1c ×3), one 10M text each at depths 1/8, 3/8, 5/8, 7/8 —
  the interim model's 10M texts (`infra/aws/jobs/e41_far_read.sh --model e42long
  0:10485760:4:512:log262144:0:on:xl1:I/4`, branch claude/tree-05b-8ec331; the long model's final copied to
  `evals/e41_long512/e42long/final/`). Same settings as the 512k – 4M reads: trained carry from the config, no
  test-time switch. Not on Odra: the interim model's 10M read peaked at 20.1 GB on a 24 GB card and this model sits
  ≈ 2.8 GB above it at 2M and 4M (12.6 / 20.3 against 9.9 / 17.5), so ≈ 22.9 GB expected. Keepers under the E42
  guard (spent $4,881 of $5,250 at launch), max 9 h a node (≈ $17); ≈ 6.5 h a text expected (interim 5.6 h on a
  3090, this model 1.09× slower at 4M). Mark (S2): ≥ 21 of 28 later digits (interim 20 with its carry, 4 texts).
  *Correction 2026-12-28 17:20 UTC: the 20 of 28 is the published concept-tree-140m-12.2bt with the test-time scale
  (E41, 2026-12-07); the interim model with its test-time carry read 25 of 28 (Odra, `C2rep50_L10485760_…_carry64`).*
- **2026-12-28 17:06 UTC — planted numbers at 10M: 24 of 28 later digits; S2 met in full** (reads 10:53 – 17:02 UTC;
  the four nodes shut themselves down by 17:08 UTC; $45.75, E42 ≈ $4,927 of the $6,000 cap). Trained carry from the
  config, no test-time switch. First answer token 4 / 4, later digits **24 of 28** (0.857), whole number 2 / 4. By the
  number's distance before the question (depth 1/8 ≈ 9.2M away, 3/8 ≈ 6.6M, 5/8 ≈ 3.9M, 7/8 ≈ 1.3M): 4 / 6 / 7 / 7 of
  7. Against: the interim model with the test-time carry 25 (5 / 6 / 7 / 7), the published 12.2bt model with the
  test-time scale 20 (2 / 5 / 7 / 6), the recall model 19. **S2's 10M part met (≥ 21)**; with 512k – 2M at 56 / 56 /
  56 and 4M at 50, **S2 is met in full with no test-time switch** — the trained carry does what the interim model
  needed a test-time switch for; one digit behind it at the farthest depth is a tie on 4 texts. 21,791 – 22,074 s a
  text (6.1 h; the published model 27,906 s on the same card type). Peak 43.0 GB on the card (the published model
  39.9 GB on this job; the interim model's Odra read held 20.1 GB) — so whether 10M fits a 24 GB card is still open;
  4M does (20.3 GB). Results `evals/e41_far_read/results/e42long_L10485760_d4_rr512_qlog262144_xl1_p{0..3}of4.json`.
  *Note 2026-12-28 20:56 UTC: the planted number has 7 digits and the SmolLM2 tokenizer writes " 4829175" as a
  space then one token a digit, so "first answer token" is the space and "later digits" are all 7 digits of the
  number (S2's "later digits of 56" = every digit of 8 numbers).*
  *Note 2026-12-28 21:36 UTC: "no test-time switch" in S2 and in the entries above means no carry switch (the carry
  is trained in). Every read past 256k, this model's and the comparison models', applied the length scale: the
  reading layer's queries × ln N / ln 262,144 (`--q_scale_log 262144`; ×1.055 at 512k, ×1.2957 at 10M, logged per
  read). It is a fixed formula with no tuning and nothing changes within 256k, but it is a test-time change, and the
  release card says so. S2's verdict stands because the comparison models had the same scale.*
- **2026-12-26 23:44 UTC — the 125B model's scoring done** (rest of the tier, against the pilot data arm): full MATH
  (5,000, math_verify) 18.66 % (16.3), HumanEval 6.1 % (0), BBH without steps 29.9 % (26.3; guessing 26.1), BoolQ
  63.2 % (53.0), HellaSwag 46.4 (47.7), ARC-Challenge 34.3 (33.8), ARC-Easy 64.5 (65.3), PIQA 67.2 (67.7), WinoGrande
  57.5 (57.3). Loop probe (think_probe.py, T = 1 / 2 / 3 / 4): small sums 88.2 / 88.5 / 88.4 / 88.5 % exact, chained
  sums 46.5 / 48.0 / 47.5 / 48.0 %, GSM8K steps given (computed step) 72.7 / 72.5 / 72.5 / 72.6 % — flat at every pass.
  BBH step by step and MMLU-Pro fall mostly through replies that never state an answer (77 % and 71 % do, against 90 %
  and 80 % for the pilot; repeat loops 40 and 58, against 20 and 28).
- **2026-12-26 22:09 UTC — the loop test on the 125B model** (thinking-loop passes at evaluation, same weights):
  GSM8K strict 45.6 / 44.8 / 44.9 % at T = 1 / 2 / 3 (± 1.4), MATH-500 math_verify 17.4 / 17.2 / 17.2 % (± 1.7):
  no gain from a second or third pass, as the held-out loss (0.0006 bits per byte). Generation tasks of the tier
  (same harness): BBH step by step 23.5 % (pilot data arm 29.8, guessing 26.1), MMLU-Pro 9.3 % (pilot 13.9, guessing
  11.1), TriviaQA 12.5 % (12.9).
- **2026-12-26 21:51 – 22:07 UTC — long stages launched, stopped at step ≈ 100, re-sized, relaunched.** The data
  build passed its rescan at 21:45 (v9 decay 9.0B tokens / 102 shards, v9 long 5.6B / 63, v9_256k 3.8B / 44; no test
  text breaks the rule); the keeper launched the EFA pair at 21:51 (spot, us-east-1f, $25.22/h each). The 16k stage
  ran ≈ 109k tokens/s on the pair (4.8 s a step of 32 rows; peak 12.6 GB a card; W&B run `…_20261226_215339_…_decay`):
  the top-down read costs ≈ 4.6× a token against the main stage's 4k rows (≈ 500k), as the 141.5M's 4.4×. At that
  speed 3B / 1B / 0.5B would take ≈ 13 h, past the keeper's 7 h limit and the $650 stop, so both nodes were
  terminated at 22:04 (≈ $11, no checkpoint) and the stages re-sized to 1.2B at 16k, 0.4B at 64k, 0.25B at 256k
  (≈ 6 h, ≈ $300; budget guard: $4,606 spent + 2 × 7 h × $43 max spot ≤ $5,250). Keeper relaunched 22:06 UTC.
- **2026-12-26 21:41 UTC — final read-out of the 125B main-stage model** (Odra card 1, tag `e42a-main-125b`):
  core-7 57.70 (second cool-down 57.80; flat), WikiText perplexity 22.20. GSM8K 44.8 % strict / 45.0 last number
  (pilot data arm 36.2, the 12B checkpoint 18.5, second cool-down 7.2); MBPP 23.2 % (pilot 7.6, second cool-down 10.0);
  MATH-500 9.8 % exact / 17.2 % math_verify (pilot 14.0 / 18.8); MMLU 29.8 % (pilot and second cool-down 31.9);
  BFCL simple 0.75 % (calls in 0.75 % of replies), irrelevance 100 % — the function-call collapse, as expected (fix in
  the long stages). Held-out bits per byte, mean of 14 sources at 4k: 0.5710 at T = 2, 0.5716 at T = 1 (the second
  loop pass worth 0.0006), second cool-down 0.5599, pilot 0.5797. Qwen3-0.6B-Base on our harness: GSM8K 55.3, MMLU
  52.5, MBPP 39.4, BFCL simple 79.0. The loop test (GSM8K, MATH-500 at T = 1 and 3) and the rest of the tier follow.
- **2026-12-26 21:00 – 21:30 UTC — long stages built; author: "Build and launch"** (asked "Build and launch the
  long-document stages (≈ $500, hard stop $650)?"; the keeper's guard is $5,250 over every `e42*` node). From the main
  stage's final weights, arm `e42_testread40` (the e42 model; only the read differs: two fifths of the rows read the
  past through the summaries only), Muon peak 1e-3 (warm-up 3 %, to a tenth), AdamW part 4.5e-5, layer recompute +
  Liger, on the EFA pair: (1) rows of 16,384, 3B tokens of `m21mix_v9` decay — half long documents and long-context
  tasks (m21mix_v6's pdfs, books, arXiv, open-access books, US government documents, Hansard, code repositories,
  multihop / lookup / recall at 16k), half the main stage's maths, code, traces, questions and web packed in
  (m21mix_v8's shards), plus the function-call fix: `tc_fc_toucan_mt` and `tc_fc_nemo_v4` (first_call mode, 33M tokens
  each, 18,764 and 28,349 single-call documents; 55 Nemotron rows dropped for BFCL overlap) and When2Call once
  (0.15 %); 5,722 steps of 32 rows. (2) rows of 65,536, 1B tokens (three quarters long documents and long tasks, a
  quarter packed short text), 954 steps of 16 rows (two nodes double the 8-row step). (3) rows of 262,144, 0.5B
  tokens of `m21mix_v9_256k` (m21mix_xl1_natrep: three quarters natural long documents, a quarter short web text),
  ≈ 119 steps of 16 rows; written FAILED in the done marker if it does not fit (the pre-flight's 48 GB at 65k tokens
  a card suggests 262k may not fit 80 GB) so the keeper stops. Every reused shard scrubbed by the main stage's 13-token
  test filter (`infra/aws/jobs/m21v9_data_build.sh`, CPU node `e42-v9data2` from 21:23 UTC; a first node at 21:19
  was restarted on the security-review fixes); each folder gets `_rescan_pass.json` only from a clean rescan and the
  job refuses a folder without it. `e33n_run.sh` now hands a phase's final weights from the first node to the other
  through S3 (`NAME_final.json` naming the folder), failing closed. Checks: dry run of both commands on a stand-in mix
  (steps, rates, arm); a laptop scrub of one source through the real index; the combination (loop + carry +
  summaries-only rows + recompute) trained 4 CPU steps at small scale with identical loss under recompute (the 0.5B
  cannot train on the laptop: FlexAttention has no MPS or CPU backward). Keeper `Cache/keepers/e42-long.*`
  (`Cache/ops/e42_long_launch.sh`, max 7 h a launch, at most 4 launches) waits for both pass marks; done marker
  `runs/e42/e33n_m490d_e42_testread40_muon0.001-long_tok1.25e11_seed42/long_done.json`. Estimate ≈ 5.5 h, ≈ $300.

## Result

**Pilot (2026-12-25):** reasoning-dense mid-training data lifts GSM8K from 7.2 to 36.2 % (5×) in 3.4B tokens
(≈ $95) with core-7 and MMLU unchanged; the overlap scan rules out test contamination as its cause. The
loop-matched Ouro-1.4B teacher loses to the same dollars spent on more tokens. Next, after the author's OK: the main
stage without the teacher (≈ 40B tokens, ≈ $1,400), with MathCoder2 and the build filtered at the token level and
more code in the mix.
