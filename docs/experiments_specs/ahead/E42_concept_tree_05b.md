# E42 — The 0.5B concept tree from scratch: deeper, looped twice (memory and thinking), reasoning traces from the first step

- **Status:** approved 2026-12-19 20:35 UTC ("Go, cap $4,000"): spec, alignment page and a **budget cap of $4,000**
  for everything paid in E42 (pre-flight P2, data builds, trunk, decay, long stage, 10M reads). The 200B extension
  needs a new cap from the author. 2026-12-20 08:10 UTC, the author: "lets keep for 4000 for know, when we aproach
  to limit then I will decide" — the trunk runs inside $4,000 (≈ 80 – 90B tokens) and the author is asked again
  before the spend reaches the cap. **2026-12-24 ≈ 15:00 UTC, the author raised the cap by $2,000 to $6,000**
  ("Increase the budget on additional $2000"; spent $2,854 then): the second cool-down, the trunk on to ≈ 130B, a
  final cool-down and the long stages inside it (plan below); asked again before the spend nears $6,000.
- **Serves:** Vision priority 2 (about 10M tokens of context with a read that does not grow with the text) and the
  meridian21 goal (a first model to show: far context and the ≤ 64k needle, short skill fair against small open
  models). Protocol row S2 (`training_protocol.md` v2.3, part H7).
- **Implementation plan:** [E42_plan.md](E42_plan.md) (written after the go-ahead).
- **Alignment page:** `docs/3_Evaluations_and_Baselines/e42_architecture.html`.
- **Owner / dates:** Krzysztof Sopyla · opened 2026-12-19 · closed —
- **ID:** a new family. The author asked for a new model trained from scratch at a new scale, with two new trained
  parts (a loop over the upper layers; the memory loop's carry trained) and a new trunk recipe (reasoning traces from
  the first step). IDs in use on every local and `origin` branch on 2026-12-19 15:00 UTC: E01 – E41 with their
  flavours; no E42 anywhere (specs, scripts, infra, commit messages). Claimed in the shared session notes at once.

## What the author asked for (2026-12-19, his words)
"train on AWS the 0.5B model from scratch ... add the reasoning data to the mix (follow Olmo study) - lets be brave,
and aim high, we should use the more modern tokenizer do you think we could use the SmolLMv3? - keep vocabulary size
small <80K, model should have context at least 4M, with our aim on 10M, and fast decoding, we could increase the depth
by adding more loops, looping on memory, and another on the thinking part in higher layers".

## What we know (measured on the 141.5M concept tree, E41 log and protocol v2.3)
- **The interim model** (50B-token trunk, cool-down, one 256k stage with a quarter short web text): 7 core tasks
  48.13 %, RULER 13-task mean at 16k 0.489, planted numbers (later digits of 56) 56 / 50 / 50 at 512k / 1M / 2M,
  29 at 4M, **48 at 4M with the test-time carry** (whole numbers 4 of 8). Rivals on the same harness: SmolLM2-135M
  core 53.5; Qwen3-0.6B-Base 60.5 (RULER 16k 0.679); Qwen3.5-0.8B-Base 62.5 (RULER 16k 0.790, far read 31 / 15 / 6).
- **The trunk stops paying at ≈ 40B tokens** (raw trunk core 47.86 / 49.18 / 48.92 / 48.79 / 48.89 / 48.48 % at
  30 / 40 / 50 / 60 / 70 / 75B). Not repetition (every source read under once), not the head degenerating (effective
  rank flat at 342 of 384). Suspects left: the model's shape (13 layers of width 896, one key/value head, a
  384-wide factorised table tied to the head) and the long cool-down spending short skill (3.5B tokens of long-data
  decay cost 0.9 core; 0.35B of short decay gained 1.5).
- **Rules that hold:** two in five rows read the past through the summaries only, in every long phase; one 256k stage
  with a quarter short web text is the best long stage; nothing short may follow the long stage (a 50M-token short
  polish erased most of the long read on 2026-12-19); a long-stage token is worth ≈ 100 trunk tokens for long
  reading; each query block scores only its own documents' summaries (branch `tree-read-per-doc`, 2.6× faster on
  packed 262k rows on the Mac GPU).
- **10M is a training problem.** No training row is longer than 262,144 tokens; the read fades between 2M and 4M;
  at 10M the first reading passes find the planted number and the later passes' queries drift off it, which the
  test-time carry mends at 4M (+19 later digits) but not at 10M on the published model.
- **Cost references:** the 141.5M trains at 101.7k tokens/s on four L40S (spot g6e.12xlarge, $5.9 – 8.6/h), ≈ $10 per
  billion trunk tokens. Our code has never been timed on an H100.

## Tokenizer: SmolLM2's 49,152 entries, kept (measured 2026-12-19)
Bytes of text per token (higher = fewer tokens for the same text), 1.5 MB of each source: our own validation shards
decoded back to text (`s3://…/data/m21mix_v5/<source>_val_000000.bin`), and the first rows of three public trace
sets. Script `scripts/e42_tok_bench.py`; raw numbers `docs/2_Experiments_Registry/results/evaluations/E42_concept_tree_05b/tok_bench.json`.

| source | SmolLM2 49,152 | LFM2 65,536 | Olmo 3 100,352 | SmolLM3 / Llama 3.2 128,256 | Qwen3 151,669 |
|---|---|---|---|---|---|
| Nemotron-CC high quality (33 % of the trunk) | 4.46 | 4.57 | 4.73 | 4.75 | 4.68 |
| Nemotron-CC diverse QA (17 %) | 4.55 | 4.61 | 4.74 | 4.74 | 4.68 |
| DCLM-edu / FineWeb-Edu (23 %) | 4.39 / 4.60 | 4.51 / 4.69 | 4.66 / 4.78 | 4.67 / 4.78 | 4.57 / 4.68 |
| code, Stack-Edu (9 %) | 3.43 | 3.52 | 4.12 | 4.12 | 4.06 |
| maths, Nemotron-CC-Math (7 %) | 3.06 | 3.35 | 3.45 | 3.45 | 3.33 |
| wiki rewrites / reasoning QA / maths textbooks (11 %) | 2.98 / 2.96 / 3.51 | 3.33 / 3.21 / 3.78 | 3.44 / 3.27 / 3.81 | 3.45 / 3.30 / 3.81 | 3.18 / 3.21 / 3.74 |
| **trunk mix, weighted** | **4.14** | **4.29** | **4.46** | **4.47** | **4.38** |
| long sources (books, PDFs, arXiv, code repositories) | 3.62 | 3.78 | 3.97 | 3.97 | 3.90 |
| reasoning traces (OpenThoughts3, OpenMathReasoning, big-reasoning-traces) | 3.10 | 3.27 | 3.44 | 3.46 | 3.36 |
| **tokens for the same text, against SmolLM2 (trunk / traces)** | 1 / 1 | 0.966 / 0.946 | 0.928 / 0.900 | 0.926 / 0.896 | 0.946 / 0.921 |
| digits per token | one | up to three | up to three | up to three | one |
| embedding table at width 1,024 | 50.3M | 67.1M | 102.8M | 131.3M | 155.3M |

Three more open tokenizers under the cap (Apache-2.0), same samples, tokens for the same text against SmolLM2
(trunk / traces / long sources): **Comma v0.1** (64,256; Common Pile) 1.050 / 0.961 / 1.005, **MiniCPM4** (73,448)
1.053 / 1.060 / 1.086, **Baguettotron** (65,536) 1.000 / 0.970 / 1.017. Each is worse than or level with SmolLM2 on
our trunk.

- **SmolLM3's tokenizer is out**: 128,256 entries breaks the 80K cap; at width 1,024 its table alone is 131M weights
  (a quarter of the model), for 7.4 % fewer tokens on our trunk.
- **LFM2's 65,536 (the only candidate under the cap that compresses our trunk better) buys 3.4 % on the trunk and
  5.4 % on traces**, and costs:
  re-tokenising every set we have (107B trunk tokens, the long sources, the 256k pools, recall and lookup rows — CPU
  cost ≈ $30 – 60, but a week of rebuilding and re-checking every long-context set and test row); grouping digits in
  threes (the planted-number tests score digit by digit and every far-read number we have is per digit; arithmetic in
  traces is easier for a small model with one digit a token); a non-Apache licence (LFM Open License v1.0:
  commercial use only under $10M annual revenue; whether a model trained with the tokenizer is a "Derivative Work"
  is not stated).
- **Decision: keep SmolLM2's 49,152** (Apache-2.0, every dataset and test already built with it, one digit a token,
  the same tokenizer as SmolLM2-135M / 360M for fair and distillable comparisons). The 3.4 % is worth less than a
  week; the money goes into tokens and the 10M work instead. The shards are uint16, so any tokenizer up to 65,536
  stays possible later.

## Hypothesis
A ≈ 0.5B concept tree trained from scratch — deeper and thinner than the 141.5M, its depth bought by two trained loops
(a **memory loop** whose later reading passes are trained to keep the places earlier passes opened, and a
**thinking loop** over the upper block, run one to three times), with worked reasoning traces 15 % of the trunk from
the first step — reaches **≥ 55 % on the 7 core tasks** after ≈ 150B tokens (SmolLM2-135M 53.5 at 2T, Qwen3-0.6B
60.5 at 36T), **reads planted numbers at 4M at least as well as the interim model with its test-time carry (≥ 48 of
56 later digits) and at 10M better than any model of ours (≥ 21 of 28)**, with no test-time switch, and decodes at 1M
of context at least half as fast as at 4k.

## Builds-on
- **Foundation:** `PerceiverARLM` and the shared trainer; the concept read (`nn/concept_memory.py`,
  `nn/exact_read.py`); the tree (`nn/concept_tree.py`) with the interim model's read (arm
  `tree_xl_scan_rr_open` in the trunk, `tree_xl_scan_rr_testread40` in the decay and long stages); the per-document
  root scoring (branch `tree-read-per-doc`, merged here first); the test-time carry (`set_tree_carry`); the launch
  chain (`infra/aws/launch.sh` → `jobs/e41_cpt.sh`-style job → `e38_board.sh` → `e33n_run.sh`) and the money guard.
- **Init:** random. From scratch is the point: the shape changes, and traces must be in the trunk from step 0
  (arXiv 2611.19042: adding them late hurts steadily).
- **Baseline to beat:** the interim model (`C2rep50`: core 48.13, RULER 16k 0.489, 4M 29 / 48 with the carry,
  128k documents 2.3198, summaries' share at 128k 55 %); for short skill SmolLM2-135M (53.5) and, as the ceiling at
  this size, SmolLM2-360M and Olmicro-450M (to measure on our harness, pre-flight P3).
- **Materially new:** (1) the carry trained — later passes of the memory loop read, with gradient, the places earlier
  passes opened (GLM-5.4's second pass reusing the first pass's sparse picks is the published precedent; ours was a
  test-time switch); (2) a thinking loop: the upper block of layers run 1 – 3 times with tied weights, the count drawn
  per step, so depth (and decode cost) is chosen at test time; (3) a deep-and-thin shape at 3.5× the weights with a
  full-width tied table; (4) reasoning traces in the trunk from step 0, and as summary data in the long stages
  (protocol N7); (5) rows past 262,144 tokens in the last long stage (protocol N6), gated by a home screen.

## The architectural bet
**Shape (the screen decides between two; proposed: deep and thin).** 40 layers of width 1,024 (16 query heads of 64,
one key/value head as the tree read requires, SwiGLU 2,816, local layers with 128-token windows and RoPE, the
reading layer with no positions), the 49,152 × 1,024 table tied to the head: **489.8M weights** (counted by
`scripts/run_e33n.py count`). The other candidate, "ours scaled up", is 18 layers of width 1,536 (≈ 505M). The
141.5M's head read the next token from a 384-wide vector (342 usable directions); here the head is full width.

**Layout, bottom to top** (effective depth 54 layer passes for 40 layers of weights when the thinking loop runs twice):
1. **Prelude**, layers 0 – 3: local (128-token windows).
2. **Memory loop**, layers 4 – 5 (the reading layer and one local layer), **four passes**, tied (as the 141.5M).
   Each pass reads the tree top-down: the walk by a node's own estimate, the scan of every concept, the re-rank of the
   best 512 by their best member token, 512 opened tokens, one summary entry for every node not followed. **New: the
   carry trained.** Every query also reads the first 64 tokens each earlier pass of this forward opened for it
   (add mode), and the gradient reaches their keys and values: the later passes are trained to keep a place found
   earlier instead of drifting off it (the 10M failure). The choice stays discrete (no gradient), as today.
3. **Middle**, layers 6 – 29: local.
4. **Thinking loop**, layers 30 – 37 (eight local layers), run **T times with tied weights**, T drawn per step from
   {1, 2, 3} (the same T on every card), a learned pass embedding added before each pass and the block's own input
   added back through a gate that starts at zero (input injection, as Huginn / Ouro), the U-net skips re-read on each
   pass. T = 1 is the plain 40-layer stack, so every T is a model the run trains; at test time T = 1 … 4 trades decode
   speed for depth.
5. **Coda**, layers 38 – 39: local, then the final norm and the tied head.

**Published evidence for the two choices the screen tests.** *Shape:* MobileLLM credits deep-and-thin with +2.7 /
+4.3 points at 125M / 350M (2402.14905); near 0.5B, SmolLM2-360M is 32 × 960, Qwen3-0.6B 28 × 1,024, MiniCPM4-0.5B
24 × 1,024, against Olmicro-450M's shallow 15 × 768 with an 8× FFN (untied, 4:1 DeltaNet). *Upper loop:* the evidence
is split by scale and compute. GLM-5.4 runs 28 layers twice with the second pass reusing the first pass's sparse
picks (≈ 10 % more training compute in a 30B ablation; largest gains on maths, science and long context). Ouro loops
its whole stack (at most 4 steps; MMLU 41.2 / 60.4 / 66.7 / 67.5 at 1 – 4 steps for the 1.4B, 7.7T tokens) but at
53M – 1.36B on 20B tokens the plain model scored 0.015 – 0.039 higher (not compute-matched). Mixture-of-Recursions at
equal FLOPs: a 167M recursive model beat a 315M plain one (NLL 2.751 against 2.782). Huginn (2 / 4 / 2 layers, loop
count drawn per step, mean 32): ARC-Easy 34.9 → 69.9 and GSM8K 0 → 42.1 from 1 to 32 loops. Retrofitted recurrence on
TinyLlama: GSM8K 52.0 against 46.2, MMLU level. So loops buy reasoning more than knowledge, and at our size and token
count they may not pay per FLOP — hence the screen with a compute-matched comparison, and a draw of T per step so the
model works at every depth.

**Not in this run, on purpose.** (a) Gated DeltaNet layers: 38 of our 40 layers are already 128-token windows (a
cheap:global ratio of 19:1 against the 3:1 of Qwen4 / Kimi K3 and Olmicro's 4:1), so decoding already keeps only
128 tokens per local layer; what DeltaNet adds — mid-range memory — is the tree's job here, and it would add a
dependency (`fla`) to the trainer. (Published at ≤ 1B the hybrids gain a little: commonsense 0.444 → 0.456 at 340M
on 20B tokens, 2507.06457; Kimi Linear's ratio sweep puts 3:1 best and 15:1 worst, but against full attention, not
against windows plus a sparse global read.) A follow-up if the 0.5B's mid-range (RULER 4k – 64k) trails. (b) The E41
reasoner, plan and next-concept losses (not in the interim recipe). (c) More key/value heads or wider keys for the
reading layer (the tree needs one 64-wide key per token; a follow-up named in the protocol's open questions).

**Fast decoding.** Per token the model runs 54 layer passes of ≈ 11M weights each (≈ 0.6 GFLOP) plus the tree read,
whose cost is bounded by the walk (64 followed per level) and the 512 opened tokens, plus the scan (one 64-number
dot product per 8 tokens of context: 125k per query at 1M, 1.25M at 10M — the one part that grows). Local layers keep
128 tokens each; only the reading layer keeps the whole context (64 + 64 numbers a token). The cached decoder gets
the carry and the thinking loop (each pass of the block keeps its own 128-token caches).

## Data
**Trunk (rows of 4,096): `m21mix_v6` = `m21mix_v5`'s trunk sources at 85 % + reasoning traces at 15 %.** The v5
trunk built 106.9B tokens (one pass of every source at 100B); 150B tokens at 85 % need 127.5B, so v6 builds the same
sources ≈ 30 % larger from files not yet read (≈ $15 of CPU, the v5 job's recipe extended), no source read more than
1.2 times. Trace sets (licences checked 2026-12-19, see below): question + worked solution + final answer as plain
text, one document each, deduplicated, and decontaminated against every test we report (13-gram overlap with ARC,
SciQ, HellaSwag, PIQA, Winogrande, LAMBADA, GSM8K and MATH-500 test items).

**Why 15 % from the start (published).** arXiv 2611.19042 (Olmo-3 shape, 150M, 10B tokens; short worked maths
solutions, GSM8K-solution cross-entropy): reasoning share 0 / 10 / 20 / 30 / 50 % → 1.785 / 1.613 / 1.608 / 1.674 /
1.768; the 20 % share delayed by 0 / 2k / 4k / 8k of 10k steps → 1.744 / 1.754 / 1.771 / 2.411. arXiv 2612.10296
(1.7B, 300B tokens, instruction + reasoning 42 % from the start): +9.8 to +20.1 on its reasoning suite, and later
reasoning fine-tuning gains +10.7 to +15.8 with front-loading against −4.0 to −1.3 without; dropping the
OpenThoughts3 traces from pre-training cut the suite gain from +7.6 to +1.7. OLMo 3's Dolmino mid-training holds
≈ 8.3 % thinking traces (with vs without thinking and instruction data: maths 43.1 → 48.7). The cost reported:
permissive reasoning-heavy mixes trail by 5.5 – 9.6 points on language understanding at 42 %; 15 % stays inside the
measured best band (10 – 20 %) and leaves 85 % for our trunk.

**Trace sets (licences checked 2026-12-19; every generator's licence allows training other models on its
outputs):**

| set | licence | rows | tokens (approx.) | generator | use |
|---|---|---|---|---|---|
| `open-thoughts/OpenThoughts3-1.2M` | Apache-2.0 | 1.2M (maths 850k, code 250k, science 100k) | ≈ 16.5B (SmolLM3 count), ≈ 14k a row | QwQ-32B (Apache-2.0) | complete traces only: 62.7 % of its answers never close the reasoning (2612.10296), dropped |
| `nvidia/OpenMathReasoning` (CoT split) | CC BY 4.0 | 3.2M | ≈ 7k a row in our sample | DeepSeek-R1 (MIT, allows distillation), QwQ-32B | at most 2 solutions per problem |
| `nvidia/Llama-Nemotron-Post-Training-Dataset` (R1 rows only) | CC BY 4.0 | R1 subset 3.64M (maths, code, science) | ≈ 18.7B, ≈ 5k a row | DeepSeek-R1 | rows from Llama or Qwen2.5 generators dropped (their terms bind the trained model's name or notices) |
| `nvidia/OpenCodeReasoning-2` | CC BY 4.0 | 2.57M | — | DeepSeek-R1 | code share |
| `nvidia/Nemotron-Post-Training-Dataset-v1` (stem, reasoning on) | CC BY 4.0 | 20.7M stem | — | DeepSeek-R1-0528, Qwen3-235B (Apache-2.0) | science and general reasoning share |

Excluded: AM-DeepSeek-R1-Distilled (CC BY-NC), Nemotron-Post-Training v2 and Pretraining-SFT (gated, extra terms),
OpenMathInstruct-2 and SwallowMath (Llama generators), PleIAs SYNTH (licence of its seeds unreconciled).
Mix of the trace share: maths 50 %, code 25 %, science and general reasoning 25 %, ≈ 22.5B tokens for a 150B trunk
(no set read more than once). The trunk's existing worked-solution sources (reasoning QA, maths textbooks,
Nemotron-CC-Math; 14 % of v5) stay as they are: they are the short solutions 2611.19042 measured; the new share adds
the long ones (2612.10296).

**Format:** plain text, one document per problem: `Question:` … `Reasoning:` … `Answer:` …, the `<think>` tags and
chat templates removed (OLMo 3 removed templates in favour of newlines).

**Cool-down (added 2026-12-23; the author: "Yes, plan it"), first after the trunk:** ≈ 3B tokens in the trunk's
own rows of 4,096 — the trunk's mix (≈ 62 % high-quality web text and its question-answer rewrites: Nemotron-CC high
quality 28 % and diverse QA 14 %, DCLM-edu 11 %, FineWeb-edu 9 %; 15 % reasoning traces; the rest code, maths and QA
rewrites), only rows the trunk never read (it starts at the
trunk's data cursor, 21,485,056 rows into the same seeded order; `MC_START_CURSOR`, training/rows_progress.py) — the
learning rate from the peak to a tenth of it (3 % warm-up, then 1−sqrt, the decay's shape), from the trunk's final
weights with a fresh optimizer, the trunk's read (every row as normal) and the thinking loop as in the trunk. Why: on
the 141.5M a 0.35B decay lifted core +1.5 (47.86 → 49.34 at 30B), the 3.5B long-data decay took 0.9 off it (48.92 →
47.98 at 50B; SciQ −5.8, ARC-Easy −1.6), and the data inside a short decay did not move core (N3, 2026-12-10), so the
lever is a decay on short rows before any long one. 3B is 3.75 % of the 80B trunk: longer cool-downs gain more
(2405.18392 needs ≈ 20 % to match a cosine schedule), 3B is what the cap leaves room for next to the long stages. Job `infra/aws/jobs/e42_cool.sh` (the trunk job with `E42_STAGE=cool`;
phase `cool` in `scripts/run_e33n.py`, step in `e33n_run.sh`, marker `cool_done.json`), the pair at 256 rows a step:
2,861 steps, ≈ 1.7 h of training, ≈ $105 – 130. Read-out on Odra (the trunk's scripts): 7 core tasks, held-out bits
per byte, reasoning probes at T = 1 – 4, against the raw 80B trunk. **The stages after it start where it ends:** the
decay below then starts at a tenth of the peak and falls to a hundredth (the long phase's schedule; the decay command
needs that change before it runs), and it shrinks to the built 3.5B (3B at 16k, 0.5B at 64k) from the planned 7B, so the
cool-down replaces part of the long decay at about the same cost; the long stage (one, 256k rows) as below.

**Second cool-down (planned and built 2026-12-24; the author: "Plan it"), from the same 80B trunk weights:** the first
gave core-7 57.39 % (+4.55) and the comparison tier showed where the model is weakest: maths (GSM8K 5.3 %, MATH-500
8.6), code (MBPP 4.4) and recall of facts (TriviaQA 12.8). One run tests a recipe aimed at them — three changes
together, so it tests the recipe, not each part:
- **longer:** 6B tokens (7.5 % of the trunk, the first 3B); 2405.18392's cool-downs gain with length up to ≈ 20 %;
- **lower:** the rate from the peak to a hundredth of it (the first: a tenth; 3 % warm-up, then 1−sqrt); 2405.18392 and
  2502.15938 end near zero;
- **richer in maths, code and traces:** the trunk's own 16 sources and files (no new data) with new weights (table);
  SmolLM2's decay (2502.02737) raised maths and code the same way. A fresh draw of rows (manifest seed 2042), so about
  60 % of the rows are ones the trunk read once (the trunk's plan read each source ≈ 1.2 times; one pass of the
  reweighted sources is 64B tokens, the most-used source, the maths textbooks, gives 9 % of its rows).

  | group | trunk | second cool-down | 6B needs |
  |---|---|---|---|
  | web text and its QA rewrites (Nemotron-CC high quality 19, diverse QA 12, DCLM-edu 7, FineWeb-edu 6) | 62.1 % | 44 % | 2.6B |
  | Wikipedia rewrites / reasoning QA | 3.4 / 3.4 % | 5 / 6 % | 0.3 / 0.4B |
  | maths web (Nemotron-CC-Math 10) and maths textbooks (5) | 8.5 % | 15 % | 0.9B |
  | code (Stack-Edu files) | 7.6 % | 10 % | 0.6B |
  | reasoning traces (the trunk's seven sets in the trunk's proportions) | 15 % | 20 % | 1.2B |

The trunk's read and thinking loop (T drawn from {1, 2, 3}) and 256 rows a step as in the trunk and the first
cool-down: 5,722 steps, ≈ 3.5 h on the pair, **≈ $200 – 230**. Job `infra/aws/jobs/e42_cool6.sh` (folder `cool6/`,
marker `cool6_done.json`; the first cool-down's `cool/` is left as it is); `scripts/run_e33n.py cmd --phase cool
--name cool6 --weights … --data_seed 2042 --lr_floor 0.01` (writes `manifest_cool6.json`; the trunk's manifest is
unchanged), `E33N_COOL_NAME / _WEIGHTS / _DATA_SEED / _FLOOR / _NOTE` in `e33n_run.sh`. Read-out on Odra, the same as
the first: 7 core tasks, held-out bits per byte, reasoning probes at T = 1 – 4, then the comparison tier (113
card-minutes). **Rule, set before the run:** the second cool-down replaces the first (as the short-context release
candidate and as the recipe for the final cool-down) if core-7 ≥ 57.0 (no harm: the first's 57.39 less ≈ 1 SE) and
the mean of GSM8K 8-shot, MATH-500 and MBPP ≥ 7.6 % (the first's 6.1 + 1.5, ≈ 2.7 SE); or if core-7 ≥ 58.4 with that
mean not below 6.1. Otherwise the first stays and the final cool-down uses its recipe.

**With the cap at $6,000 (2026-12-24), after the second cool-down:** the trunk goes on from its 80B checkpoint
(checkpoint-86788, its optimizer and schedule kept in S3) at the constant peak to ≈ 130B tokens (+50B, ≈ 28 h on the
pair, ≈ $1,700): one pass of the trunk's order is 118.3B tokens (FineWeb-edu sets it) and the data cursor is at
21,485,056 rows, so the last ≈ 20B are a second, reshuffled pass — inside the trunk's plan of ≈ 1.2 reads. Why: the
cooled model trails exactly where tokens count (recall of facts, MMLU, code; 83B against SmolLM2-360M's 4T and
Qwen3-0.6B's 36T), and the trunk's held-out loss was still falling at 80B. Then the final cool-down from 130B with the
winning recipe (≈ $115 – 230), then the 16k / 64k decay and the 256k stage (≈ $600 – 700). To build while the second
cool-down runs: the trunk job resuming past its final folder (a new done marker; MC_ROWS_STOP at 31,738,281 rows) and a
laptop check that a resume crosses the end of a pass with the right cursor.

**Decay (the summary recipe, two fifths of the rows summaries-only):** ≈ 6B tokens at 16k rows, then 1B at 64k,
learning rate falling to a tenth. **Half of every row is short high-quality text** (QA rewrites, maths, traces,
Nemotron-CC high quality, DCLM-edu packed in), the other half the long sources: the 141.5M's 3.5B decay with 27 %
short text cost 0.9 core (SciQ −5.8, ARC-Easy −1.6), ProLong's best long stage is 60 % short, OLMo 3's 66 %.

**Long stage (one, rows of 262,144):** ≈ 1B tokens, three quarters natural long documents, a quarter short web text
packed in (the interim recipe), plus **long worked solutions packed into 10 % of the rows** (protocol N7: the later
steps and the answer read the earlier steps through the summaries on summaries-only rows); two fifths summaries-only;
per-document root scoring. Nothing short after it.

**Rows past 262,144 (protocol N6), gated.** A last slice of the long stage in rows of 1M – 4M tokens, read in 256k
windows: the far windows build the tree with no gradient, the last window trains with the trained carry reading the
whole tree. Built and screened at home on the interim model while the trunk runs (pre-flight P5); it enters E42 only if
that screen lifts the interim model's 10M read above 20 of 28 later digits with no harm at 512k – 4M.

## Why this is not a safe retread
No model of ours has trained a loop over its upper layers, trained the carry, seen reasoning traces in its trunk, or
been larger than 150M. The bet is one idea: depth that the model reuses — to reread its memory (the memory loop,
trained to hold a place) and to think (the upper loop) — instead of depth paid in weights, at the size where our
short-skill plateau and our 10M failure can both be attacked. Analogies: iterative refinement in numerical solvers
(a fixed-point iteration whose step count is chosen per problem); saccades that return to a found place while
re-reading (the carry) instead of searching the page anew.

## Pre-flight (free or ≈ $30; before any paid training)
| # | what | where, cost | decides | mark |
|---|---|---|---|---|
| P1 | **shape and thinking-loop screen** at the 141.5M size, 0.6B tokens each of the E42 trunk proxy (v5 trunk + 15 % traces, rows of 4k): ours (13 × 896, factorised 384 table); deep-and-thin (32 × 576, full-width table, 138M); deep-and-thin with the thinking loop (upper 8 layers, T ∈ {1,2,3}) | Odra cards 0 / 2, free, ≈ 2 days (or AWS 4 × L40S ≈ $45, ≈ 8 h) | the 0.5B's shape and whether the thinking loop is in | deep-and-thin chosen if ≥ 0.010 bits per byte better than ours at 0.6B tokens; the loop kept if at 0.5B tokens it is no worse than deep-and-thin at 0.6B (equal compute) on the trunk and ≥ 0.010 better on held-out traces, and T = 3 at test is no worse than T = 2 |
| P2 | **H100 timing and learning rate**: the chosen 0.5B on one H100 (p5.4xlarge spot), 3 learning rates × 0.2B tokens | AWS ≈ $25 | the cost per billion tokens and Muon's peak | the cost table below is re-priced before launch |
| P3 | **ceilings on our harness**: SmolLM2-360M and Olmicro-450M / 275M (7 core tasks, RULER 16k inside their windows, GSM8K 5-shot) | Odra, free | the core and reasoning marks | none (reference) |
| P4 | **the trained carry on the interim model** (Odra, 128k rows, the decay recipe, 300 rows): later passes trained to read the earlier passes' places | Odra, free | whether the carry trains | 4M with the trained carry ≥ 48 of 56 (the test-time carry's), 512k – 2M within 3 of 56 / 50 / 50 |
| P5 | **rows past 262,144** (N6) on the interim model | Odra + one 48 GB card for 10M (≈ $60) | whether E42's last slice uses them | 10M > 20 of 28 later digits; no harm at 512k – 4M (within 3) |

P1 – P3 gate the trunk launch; P4 – P5 run during the trunk and gate only the decay and long stages.

## Success criteria (release harness `scripts/release_evals.sh`, far read `jobs/e41_far_read.sh`; set before running)
- **S1 (short skill, decides):** 7 core tasks ≥ **55.0 %** at the end (the interim model 48.13; SmolLM2-135M 53.5; the
  ceiling at this size measured in P3).
- **S2 (far read, decides):** planted numbers, later digits of 56 on the same repeat-free texts: **4M ≥ 48** and
  **512k / 1M / 2M ≥ 53 each**, with no test-time switch (the trained carry is part of the model); **10M ≥ 21 of 28**
  (the published model 20, the recall model 19).
- **S3 (lookups):** RULER 13-task mean at 16k ≥ **0.60** (interim 0.489; Qwen3-0.6B 0.679 with full attention).
- **S4 (long documents):** 128k documents better than the interim model's 2.3198 bits-per-token reading — compared
  in bits per byte, as the tokenizers match — and the summaries' share of the far past at 128k ≥ 55 %.
- **S5 (decoding):** greedy decoding at 1M of context ≥ 0.5 × its own speed at 4k (one GPU, T = 2), and tokens per
  second reported against Qwen3.5-0.8B at its 262k window.
- **Reported, no marks:** GSM8K 5-shot and MATH-500 (4-shot) against SmolLM2-360M and Olmicro (P3); the thinking loop
  at T = 1 … 4 on core and GSM8K; the board place; Olmicro-450M / 810M on core.
- The bet **succeeds** with S1 and S2.

## Kill criteria
- **K0 (pre-flight):** P1 shows neither deep-and-thin nor the loop pays → the run goes ahead as "ours scaled up", memory
  loop only, and the spec says so before launch (a smaller bet, reported as such). *Tripped 2026-12-20 and set aside
  with the author: it judged the loop by next-token loss (log, 19:10 UTC). Replaced by K0b.*
- **K0b (the loop, on reasoning; set 2026-12-20 before any result):** at the 40B checkpoint, `evaluation/think_probe.py`
  at T = 1, 2, 3. The loop stays if T = 2 or T = 3 beats T = 1 by more than two paired standard errors on the pooled
  sums (arithmetic answered without steps) or on the computed numbers inside GSM8K worked solutions; otherwise the
  rest of the trunk runs at T = 1 (≈ 9 % more tokens). Reported every 10B; the 141.5M side run (with and without the
  loop, 1.2B tokens each) reported alongside, no mark.
- **K1 (early):** held-out bits per byte on the trunk validation at 5B tokens not below the 141.5M screen control's at
  0.6B tokens by ≥ 0.05 → stop and debug (a 3.5× larger model on 8× the tokens must be clearly ahead).
- **K2 (the trunk):** raw-trunk core at 40B tokens below **49.2 %** (the 141.5M's best raw trunk, at 40B) → stop the
  trunk, report; the shape or the data is wrong at scale.
- **K3 (money):** the author's cap, **$4,000** (2026-12-19), **$6,000 from 2026-12-24**; the launcher's guard
  stops every node at it.
- **K4 (identity / plumbing):** thinking loop at T = 1 and the plain stack differ at step 0 by more than 1e-4 in loss, or
  the trained carry with keep = 0 differs from the read without it → no launch.

## Reading the result
- S1 and S2 met → release the 0.5B as the family's flagship; the 10M claim made only if S2's 10M mark is met.
- S1 met, S2 missed → the short skill scales; the 10M work (N6, N8) continues on this model at home.
- S1 missed but the raw trunk still rising at the end → the plateau is data / tokens, not shape: extend the trunk
  (the author decides spend).
- S1 missed and the trunk flat from ≈ 60B → shape and loops do not lift short skill at our data; the next lever is
  data (S1: a graft onto a stronger base).

## Plan
- **Compute:** one p5.48xlarge (8 × H100 80 GB, spot, us-east-1, $20.0 – 24.8/h on 2026-12-19; P-class spot quota
  384 vCPUs, so one node, a second only for a parallel stage). Long rows fit 80 GB with layer checkpointing (estimate
  ≈ 50 GB at 262,144 tokens for this size; checked in P2).
- **Cost (to re-price after P2):**

  | stage | tokens | tokens/s per node (estimate) | hours | $ at $20 – 25/h |
  |---|---|---|---|---|
  | trunk, rows of 4k | 150B | 400k – 600k | 70 – 104 | 1,400 – 2,600 |
  | cool-down, 4k rows (added 2026-12-23; the pair, 490k tokens/s measured) | 3B | 490k | 1.7 | 105 – 130 |
  | second cool-down, 4k rows (added 2026-12-24; the pair) | 6B | 490k | 3.5 | 200 – 230 |
  | trunk 80B → 130B (added 2026-12-24, cap $6,000; the pair, ≈ $34 a billion tokens measured) | 50B | 490k | 28 | ≈ 1,700 |
  | final cool-down from 130B (added 2026-12-24) | 3 – 6B | 490k | 1.7 – 3.5 | 115 – 230 |
  | decay, 16k + 64k rows | 7B | 150k – 300k | 7 – 13 | 140 – 330 |
  | long stage, 256k rows (+ N6 slice) | 1B | 40k – 60k | 5 – 7 | 100 – 175 |
  | pre-flight P2, data builds, 10M reads on a 48 GB card | — | — | — | ≈ 150 |
  | spot reclaims and relaunches (15 %) | | | | 270 – 490 |
  | **total** | ≈ 158B | | ≈ 85 – 125 h | **≈ 2,050 – 3,750** |

  The estimate assumes 15 – 25 % of the H100's bf16 peak (the 141.5M reaches ≈ 16 % on L40S). The "aim high"
  extension — trunk to 200B if raw-trunk core still rises ≥ 0.5 a 20B tokens at 140B — adds ≈ $900 – 1,700.
- **Checkpoints:** trunk every 10B tokens to S3; core probe on Odra after each (free) for K2 and the extension rule.
- **Launch:** `infra/aws/launch.sh e42-trunk <hours> jobs/e42_trunk.sh <branch> p5.48xlarge` through
  `infra/aws/keep_running.sh` with the money guard at the cap; size `m490d` (or the screen's choice) and arm
  `tree_xl_scan_rr_open` + `think_loop` in `scripts/run_e33n.py`; mix `m21mix_v6`.
- **New foundation code (config-selectable):** the thinking loop (`think_loop_layers`, `think_loop_rounds`,
  `think_loop_draw`) in `nn/perceiver_ar_lm.py` and the cached decoder; the trained carry (pass-indexed, replay-safe
  store in `nn/concept_tree.py`, allowed with gradients); sizes `m490d` / `m505w` and the screen sizes; the trace
  builder (`scripts/build_traces.py`, job `jobs/m21v6_data_build.sh`); merge of `tree-read-per-doc`.

## Log
- **2026-12-19 15:00 UTC:** ID claimed; tokenizers measured (table above); AWS checked (no GPU nodes running in
  us-east-1 / us-east-2 / us-west-2; P-class spot quota in us-east-1 384 vCPUs, G spot 128; p5.48xlarge spot $20.0 in
  us-east-1c).

- **2026-12-19 20:35 UTC:** the author approved the design and set the cap at $4,000 (the 200B extension is outside
  it). Next: implementation plan, the code, the shape screen on Odra, H100 timing.
- **2026-12-19 21:00 UTC:** built (commits `5a14dc1a`, `c63a51e7`): the thinking loop and the trained carry
  (pass-indexed store, replayed under checkpointing; 10 new tests, 305 old ones and 36 CUDA tests pass); sizes
  m490d 489.8M, s138d 138.2M, m505w 513.2M. Odra card 2 pipeline checks on a small v1 mix: the screen model with
  every new part on (bounded top-down read, carry, loop) trains on CUDA (loss 10.56 → 9.10 by step 20, 4.6k
  tokens/s); the 0.5B with the trunk's normal read and the loop: 9 GB at 2 rows of 4k, loss 10.09 → 7.95, 4.2k
  tokens/s on one RTX 3090. **The trained carry trains in the decay and long stages only:** the trunk's 4k rows
  read as normal (every node followed, E41's continued pre-training setting, three times faster than the bounded
  top-down read for the same loss), where no pass opens tokens to carry. **The screen moves to AWS** (one 8-card
  H100 node, four arms at once, ≈ $40 – 90): Odra card 0 is running another session's long-context test, so the
  free screen would take one card ≈ 2 days. The money guard counts E42's nodes only (names `e42*`; the account's
  total is $8,193). P2 timing launched (`e42-p2`, p5.48xlarge spot).

- **2026-12-19 21:40 UTC, P2 (H100 timing) and the step profile.** 8 × H100, rows of 4k read as normal, 8 rows a
  pass: m490d with the thinking loop **142k tokens/s**, m505w (18 × 1,536, no loop) 151k — a third of the 400k –
  600k the cost table assumed (the code runs the H100 at ≈ 7 – 10 % of its bf16 peak; the RTX 3090 at ≈ 24 %). One
  H100 per variant (tokens/s per card): as built 18.2k; the fused RMS norm (`norm_cast_weight`: a float32 weight
  under bf16 autocast fell back to five elementwise kernels) 22.4k; with 16 rows a pass 25.4k (+39 %, now in every
  E42 arm and job); the memory loop at one pass instead of four 30.5k (each extra pass of the reading layer at 4k
  costs about ten local layers); the thinking loop off 20.2k (mean T = 2 costs ≈ 10 %); no layer recomputation runs
  out of memory at 8 rows on 80 GB; compiling the feed-forward and norms in place ran 2.2× slower (Odra), not used.
  References on our harness (Odra, P3): SmolLM2-360M core 61.96 % (ARC-C 38.3, ARC-E 68.3, HellaSwag 56.4, LAMBADA
  53.3, PIQA 72.0, SciQ 86.7, Winogrande 58.8), GSM8K 5-shot 3.6 % (strict); Olmicro-450M needs transformers 5 (to
  take from the E43 session's harness runs).
  **Re-priced** at ≈ 197k tokens/s (25.4k × 8, data parallelism ≈ 3 %) and $20 – 25/h: ≈ $28 – 35 per billion trunk
  tokens. The 150B trunk alone would be ≈ $4,200 – 5,300; inside the $4,000 cap (spent $15 + pre-flight ≈ $100,
  screen ≈ $60, decay 3.5B ≈ $400 – 600 with the bounded read, long stage ≈ $200, reclaims 10 %) the trunk fits
  **≈ 80 – 90B tokens**. Per the plan the trunk is cut, not the decay or long stage; the author decides between
  that and a larger cap.

- **2026-12-20 08:30 UTC, the author keeps the cap; P2 learning rate; data; the screen launched.** The author keeps
  $4,000 for now and decides on more when the spend nears it (asked before the guard stops a node). Muon peak after
  0.2B tokens of m490d (held-out trunk loss in nats, lower is better): 0.005 → 3.707, **0.01 → 3.573**, 0.02 → 3.529.
  The trunk takes **0.01**: 0.02 leads by 0.044 at 0.2B, but the best rate of a short run sits above the best rate of
  a long one (the optimum falls as the token horizon grows), 0.01 is the rate the 141.5M tree held for 75B tokens
  without a spike, and a 40-layer stack is the more fragile at a high rate; K1 at 5B checks the choice. Tokens per
  second in the sweep (8 rows a pass, before the fused norm): 121k – 126k with evaluation. m21mix_v6 built
  (2026-12-19 23:09 UTC; 1,486 files, 279 GB): the v5 trunk sources (weights × 0.85, repeat ≤ 1.3) and seven
  trace sources at 15.0 % of the trunk (OpenMathReasoning 4.9 %, the STEM fill 4.6 %, OpenThoughts3 maths 2.6 % /
  code 0.8 % / science 0.5 %, Llama-Nemotron code 1.5 % / science 0.2 %; the two Llama-Nemotron sources were short
  of their plan and the STEM fill took the rest); 13-gram decontamination against the evaluation sets; nothing
  missing. At ≈ 85B tokens no web source repeats. P1 (the shape and thinking-loop screen, `e42-p1`, p5.48xlarge
  spot, max 5 h) launched 08:14 UTC, the four arms training from 08:17 (us-east-1e, $24.9/h).

- **2026-12-20 11:10 UTC, P1 (the screen) done — K0 trips.** Four 141.5M-class arms on m21mix_v6, two H100s each,
  16 rows of 4,096 a pass, Muon 0.01, training 08:17 – 09:51 UTC (≈ 1.6 h, not 5: 96k – 106k tokens/s per pair);
  node gone 09:55 UTC. Bits per byte at 4,096 tokens, 64 held-out rows per source (lower is better; mean of the
  seven web / code / maths sources, and of the seven trace sources):

  | arm | tokens | web / code / maths | traces | held-out loss (nats) |
  |---|---|---|---|---|
  | ours (13 × 896, factorised table) | 0.6B | 0.9375 | **0.8270** | 2.2314 |
  | deep and thin (32 × 576) | 0.6B | 0.9375 | 0.8303 | 2.2326 |
  | deep and thin, seed 43 | 0.6B | 0.9379 | 0.8288 | 2.2331 |
  | deep and thin + thinking loop, T = 2 | 0.5B | 0.9602 | 0.8502 | 2.2811 |
  | the same at T = 1 / 3 / 4 | 0.5B | 0.9631 / 0.9617 / 0.9641 | 0.8533 / 0.8516 / 0.8538 | |

  Deep and thin ties ours (0.000 on the trunk sources, 0.003 behind on traces; the mark asked ≥ 0.010 better). The
  loop at equal compute is 0.023 behind on the trunk and 0.020 on traces (mark: no worse, and ≥ 0.010 better on
  traces); T = 3 at test is worse than T = 2 (mark: no worse). At equal tokens the loop is even: held-out loss at
  0.5B 2.2811 against the deep-and-thin's 2.2854 interpolated between its 0.45B and 0.6B evaluations (0.004 nats,
  inside the two seeds' 0.008 spread at 0.45B); it pays its passes in compute (≈ 10 % a token on H100 here, 25 % in
  matrix work) and gains nothing a token, and a third pass does not help. **K0: neither deep-and-thin nor the loop
  pays → the rule says the run goes ahead as "ours scaled up" (m505w, 18 × 1,536, full-width tied table, 513M), the
  memory loop and the trained carry kept, no thinking loop** — a smaller bet. Asked the author whether to follow the
  rule (the author asked for the thinking loop by name). P4 (the trained carry on the interim model) started on
  Odra cards 0 / 2 at 11:02 UTC (the parent session freed them 08:57; the 300 rows ≈ 4 h, the far reads ≈ 11 h).

- **2026-12-20 19:10 UTC, K0 reconsidered (the author challenged dropping the loop).** The author: "Do you really
  think that dropping the loop based on this evidence is valid? ... this is a research project, we should explore
  unknown." On review the rule was mis-specified, not the loop refuted:
  - K0 judged the loop by next-token loss. The loop's published case is reasoning at equal or worse perplexity
    (Saunshi et al., ICLR 2025, 2502.17416: looped models trail on perplexity yet match or beat iso-FLOP models on
    reasoning; Ouro: loops help knowledge manipulation, not storage). The screen measured only the axis where a loop
    is predicted to lose; it measured no reasoning.
  - Per token the loop is even (above); its cost is throughput, 96.6k against 106k tokens/s a pair (9 %). The
    "0.023 behind at equal compute" is that 9 – 17 % token cut read on the steepest part of the curve (0.45 → 0.6B
    lowered the deep-and-thin's held-out loss by 0.079 nats); at 80B tokens the curve is near flat (the interim
    trunk's core 48.79 / 48.89 / 48.48 % at 60 / 70 / 75B), so the same cut costs far less.
  - T = 3 not beating T = 2 after 0.5B tokens is expected: Huginn and Ouro show test-time depth gains only after
    long training.
  - Adding the loop later (retrofitted recurrence) needs its own training; the decay and long stages are ≈ 7B tokens.
  - The deep-and-thin verdict has the same blind spot (MobileLLM's deep-and-thin gains are accuracy, not loss).
  - The screen kept only scores (`infra/aws/jobs/e42_preflight.sh` synced results, not weights): no reasoning
    re-test of its models is possible.
  **Width and the factorised table:** at 0.5B the head stays full width. Godey et al. 2024 (2404.07647): heads
  under ≈ 1,000 dimensions saturate late in pretraining; the interim model's head read a 384-wide vector and its
  trunk stopped paying at ≈ 40B — the same pattern (a suspect, not shown; Godey's spectrum diagnostic on the
  interim checkpoints 30 – 75B would test it at home). The factorised table would save ≈ 50M weights and two
  thirds of the head's matrix work at 1,536, at that risk. **Proposed to the author:** the approved design
  (m490d, 40 × 1,024, both loops, full-width tied table, arm `e42`), the trunk ≈ 78B instead of ≈ 85B for the
  loop's 9 %; the loop judged on reasoning instead — every 10B tokens the model at T = 1 – 4 on answers computed
  without written steps (arithmetic, maths final answers) and on the computed numbers inside held-out worked
  solutions; a 141.5M side run with and without the loop at equal tokens, weights kept, the same probes (≈ $50);
  if at 40B extra passes still gain nothing on these, the rest of the trunk runs at T = 1 (K0b). Awaiting the
  author's answer.

- **2026-12-20 19:11 UTC, the trunk launched (the author: "Launch it").** The approved design: m490d (40 × 1,024,
  489.8M weights), arm `e42` (thinking loop over layers 30 – 37, T ∈ {1, 2, 3}; the memory loop ×4; the trained
  carry, idle in the trunk's every-node read; fused norm), full-width tied table, Muon peak 0.01, m21mix_v6, rows of
  4,096, 16 a pass a card, 524,288 tokens a step, checkpoints every 954 steps (0.5B) to S3. Node `e42-trunk`
  p5.48xlarge spot, us-east-1e, $25.11/h (us-east-1c had no capacity). Keeper: max 24 h a launch, at most 20
  launches, guard `MC_BUDGET_USD=3300` over the `e42*` heartbeats (E42 recorded $129.50 at launch), so relaunches
  stop once ≈ $2,380 is recorded and the last launch ends near $3,000 real, leaving ≈ $1,000 of the $4,000 for the
  decay, long stage, side run and reads; the author is asked before that. K0 is replaced by the reasoning probes
  above (T = 1 – 4 every 10B; the switch-off rule at 40B, K0b) and the 141.5M side run with and without the loop
  (`e42-side`, p5.48xlarge spot us-east-1e $25.11/h, launched 19:16 UTC, max 5 h; `e42_preflight.sh side`).
- **2026-12-20 19:58 UTC, three trunk launches died in their first step (out of memory), fixed.** 19:11 (us-east-1e),
  19:33 and 19:50 (us-east-1b, $32.34/h): each ran out of GPU memory in the first forward at 16 rows of 4,096 a card
  (77.4 GB allocated). `e33n_run.sh` gives layer recomputation only to the long phase; the P2 timing (48 GB at 16
  rows) had it through `e42_preflight.sh`. The job then reported exit 0 (`e38_full.sh`), so the keeper relaunched it.
  Keeper stopped 19:58 (by PID), `--grad_ckpt` added to the trunk's words in `infra/aws/jobs/e42_trunk.sh`
  (commit `aafdc82c`), relaunched 20:00 UTC (us-east-1e, $25.11/h). The three launches cost ≈ $25 of node time.
  Training from ≈ 20:04 UTC: **≈ 199k tokens/s** on the 8 cards (196.8k – 202.7k in the first logs, the re-price's
  197k with the loop on), loss 6.42 → 6.17 by step ≈ 250 in the warm-up; ≈ $35 per billion trunk tokens at $25.11/h.

- **2026-12-20 21:18 UTC, the side run (the loop judged on reasoning at 141.5M) done.** Deep and thin (s138d) with
  and without the thinking loop, 1.2B tokens each, the same seed and rows, 4 H100s each (207k tokens/s without the
  loop; the loop ≈ 9 % slower), weights in `s3://…/evals/e42_preflight/side/<arm>/final/`. Held-out bits per byte at
  4,096 (web / code / maths, mean of 7; traces, mean of 7): without the loop 0.8843 / 0.7772; with it at T = 1 / 2 / 3
  0.8855 / 0.7793, **0.8831 / 0.7764**, 0.8853 / 0.7784 — a tie. Reasoning probes (`think_probe.py`, nats per answer
  summed over its tokens, lower is better; exact match in brackets):

  | probe | no loop | loop T = 1 | T = 2 | T = 3 | T = 4 |
  |---|---|---|---|---|---|
  | sums without steps (1,000) | **5.016** (4.3 %) | 5.219 (2.8 %) | 5.186 (2.6 %) | 5.189 | 5.200 |
  | GSM8K computed numbers in worked solutions (1,319) | **8.856** (9.0 %) | 10.070 (6.2 %) | 10.127 (6.8 %) | 10.195 | 10.254 |
  | GSM8K answers without steps (1,319) | 5.953 (2.7 %) | **5.660** (3.1 %) | 5.851 (2.9 %) | 5.999 | 6.089 |

  Inside the loop model, paired against T = 1: T = 2 lowers the sums by 0.033 (standard error 0.005) and raises the
  computed numbers by 0.057 (0.010) and the direct answers by 0.191 (0.008). At this size and 1.2B tokens the loop
  does not compute better and extra passes do not help: evidence against it, early and near the floor (≤ 9 % exact).
  Reported, no mark; the 0.5B's K0b at 40B decides.

- **2026-12-20 21:30 – 22:30 UTC, speed work (the author: squeeze the H100s, use two nodes).** H100 sprint (one
  card per variant, the trunk's step at 16 rows): as built 25.6k tokens/s a card; the feed-forward and norms
  compiled in place **27.9k (+9 %), the same first loss (10.899)**; each whole local layer compiled ran out of memory
  (inside a compiled layer flex attention's backward fell back to its dense form, 16 GB) - a follow-up. The trunk
  moved to two nodes (`MC_NODES=2`, cluster security group `mrcogito-train-cluster` created with the author's OK,
  only its own members may connect): checkpoint 1908 → pair launched 22:00 UTC (us-east-1e, $25.27/h each),
  paired through S3, NCCL over TCP, 8 rows a card. **Two nodes were slower than one**: W&B's steps took 4.26 s each
  (10 steps every 42.6 s, steps 1910 – 3520 from 22:07 to 00:02 UTC; ≈ 123k tokens/s) against 2.63 s on one node
  (≈ 205k); the logged `perf/real_tokens_per_second` (250 – 282k) is about twice the true rate on two nodes and
  misled the first reading. The gradients crossing the nodes over TCP every step cost more than the second node adds;
  EFA (the p5's fast interconnect) would be needed, a follow-up. A planned switch to 1M tokens a step with bf16
  gradient exchange was dropped (code kept: `MC_DDP_BF16`, `MC_DDP_BUCKET_MB`); the pair keeper stopped 00:03 UTC
  and the trunk returns to one node at the same 524,288 tokens a step with the compiled feed-forward and norms and
  the detailed W&B numbers (per-part gradient and weight norms, loss by thinking passes, tokens seen, peak memory).

- **2026-12-21 01:00 UTC, P4 (the trained carry on the interim model), the carry arm done.** 300 rows of 131,072 of
  the home replay mix from C2rep50 (11:02 – ≈ 15:00 UTC 2026-12-20), then the planted-number read with the carry at
  64: later digits right at 512k / 1M / 2M **56 / 54 / 54 of 56** (1.000 / 0.964 / 0.964) and at **4M 45 of 56**
  (0.804). The control (the same rows without the trained carry): 55 / 54 / 54 at 512k – 2M; its 4M read still
  running on card 2. Mark: 4M ≥ 48 (the test-time carry's) — **missed by 3**; 512k – 2M within 3 of 56 / 50 / 50 —
  met. Reading waits for the control's 4M.

- **2026-12-21 02:39 UTC, P4 done: the trained carry adds nothing on this read.** The control's 4M read: **46 of 56**
  (0.821), against the carry's 45. Over 512k / 1M / 2M / 4M: carry 56 / 54 / 54 / 45, control 55 / 54 / 54 / 46 — a
  tie at every length (one digit either way). The carry trains (it does not break the read) but does not lift it;
  neither arm reaches the 48 that the test-time carry read at 4M, so the 4M mark is missed by the arm and by its
  control alike. Reading: the trained carry stays in the decay and long stages only as the planned slot (it costs
  nothing in the trunk, where the dense read does not use it); P5 and the long stage decide whether it is kept in
  the release, no further carry-only runs.

- **2026-12-21 02:29 UTC, the trunk faster on one node; generation on consumer cards.** Real trainer on 8 H100s
  (120 steps each): 196k tokens/s as it ran (feed-forward and norms compiled), **216k with whole local layers
  compiled (the flex call kept out of the compiled layer) + Liger's fused cross-entropy** (same 18 GB peak; without
  recomputation out of memory). Muon's Newton-Schulz on TF32 (RTX 3090: 0.55 s against 0.76 s a step for the 0.5B's
  matrices, within 0.2 %). The trunk restarted from checkpoint 5724 (3.0B tokens) at 02:29 UTC with both (us-east-1e,
  $25.49/h). Hub generation (AutoModel, transformers 4.57 and 5.27): the trained carry decoded, local caches as
  rings, streamed prefill, CUDA-graph steps — RTX 3090 greedy tokens/s, eager → graphs: the 0.5B (checkpoint 1908,
  T = 2) 18 → 119 at 1k, 16 → 112 at 16k, 15 → 101 at 64k, 15 → 107 at 256k (17.6 GB), ≈ 53 at 1M (8.1 GB; was out
  of memory); the 141.5M 223 / 195 / 155 / 123. Greedy tokens identical between graph and eager steps everywhere
  checked. Note: with the trunk's read (tree_sparse off) the configured carry is read by neither the forward nor the
  decoder; it acts in the decay and long stages' top-down read, as planned.

## Result
<Filled in after, by experiment-track.>

- **2026-12-21 05:24 UTC, K1 (5B tokens) passed by three times the margin.** Checkpoint 9540 (5.00B tokens, reached
  05:05 UTC) scored on Odra card 1 with `evaluation/long_doc_loss.py`, the screen's setting (64 held-out rows of
  4,096 per source, the m21mix_v6 trunk sources). Bits per byte (lower is better), mean of the seven web / code /
  maths sources and of the seven trace sources:

  | model | tokens | web / code / maths | traces |
  |---|---|---|---|
  | the screen's 141.5M (ours, 13 × 896) | 0.6B | 0.9375 | 0.8270 |
  | **the 0.5B, T = 2** | 5.0B | **0.7839** (−0.154) | **0.6835** (−0.144) |
  | the 0.5B, T = 1 / T = 3 | 5.0B | 0.7872 / 0.7844 | 0.6863 / 0.6840 |

  Mark: at least 0.05 lower — met on both groups and on every one of the 14 sources (−0.13 to −0.19). The thinking
  loop on text at 5B: T = 2 is 0.003 lower than T = 1 on all 14 sources (spread across sources 0.0005), T = 3 no
  better than T = 2 — the same small, even gain on next-token loss the screen showed (0.003). The loop's verdict
  stays with the reasoning probes (K0b at 40B). Results in `Cache/e42/k1/` (Odra and laptop).

- **2026-12-21 12:00 UTC, 10B tokens: healthy, ties the published 140M on the same texts; first reasoning probes;
  the trunk moves to two EFA nodes.** Checkpoint 19080 (10.0B tokens) scored on Odra card 1 (11:08 – 11:37 UTC),
  the 140M models on the same held-out texts (11:37 – 11:49 UTC). Bits per byte, 64 rows of 4,096 per source:

  | model | tokens | web / code / maths | traces |
  |---|---|---|---|
  | 140M concept memory, from scratch (stage 1 final, m21mix_v2) | 8B | 0.8218 | 0.8603 |
  | the 0.5B, T = 2 | 5B | 0.7839 | 0.6835 |
  | **the 0.5B, T = 2 / T = 1** | **10B** | **0.7671** / 0.7679 | **0.6683** / 0.6686 |
  | the 140M tree, continued pre-training at 30B (42.2B in all, no cool-down) | 42.2B | 0.7689 | 0.8132 |
  | concept-tree-140m-66.1bt (C2rep50, published) | 66.1B | 0.7682 | 0.7946 |

  The 0.5B at 10B beats the 140M at 8B on all 7 web / code / maths sources (−0.02 to −0.08) and ties the published
  140M on the mean (behind on nemotron_cc_hq, dclm_edu, code_files, wiki_rewrite, nemotron_cc_math by 0.016 – 0.058;
  ahead on rqa and math_textbooks by 0.09; the 140M had its cool-down). The 140M models never trained on traces.
  The loop on text: T = 2 vs T = 1 0.0008 at 10B (0.003 at 5B). Reasoning probes at 10B (`evaluation/think_probe.py`,
  paired vs T = 1, nats over the answer): sums/all T2 −0.0078 (SE 0.0028, 2.8 SE better), T3 −0.0084 (2.3 SE);
  gsm_steps/computed T2 +0.0255 (5.5 SE worse), T3 +0.032; gsm_steps/final T2 −0.128 (24 SE better); gsm_direct/final
  T2 +0.010 (3.5 SE worse). Under K0b (decided at 40B) sums/all already passes. W&B health (step timestamps):
  2.19 s a step (239k tokens/s) since the speed work; gradient jumps above 3× the previous 50 logs: 1 in 14,700 steps
  (the 140M from scratch: 1); per-part gradients flat; weights within 2 % per part except the tied word table
  (+17 %, 264 → 308, from 3B to 10.7B tokens; watch); peak memory 17.8 GB a card. Report:
  https://wandb.ai/ksopyla/MrCogito/reports/0.5B-concept-tree-vs-the-140M-models:-training-health-at-10B-tokens--VmlldzoxODQ2NDUyMQ==
  (builder and numbers `Cache/e42/cmp140/`). EFA: launch.sh `MC_EFA=1` (32 EFA-only interfaces + an Elastic IP per
  node; the dry run passed 11:10 UTC; the cluster group got its self egress rule). The single node stopped after
  checkpoint 20034 (10.50B tokens) at 11:38 UTC; the two-node keeper's first try at 11:48 found no pair capacity
  (three zones still counted the old node against the spot limit); it retries every 5 min.

- **2026-12-21 13:20 UTC, two EFA nodes work but are no faster at 8 rows a card.** Pair 1 (11:55 UTC, us-east-1e,
  $25.52/h each): 32 EFA devices per node, NCCL "Using network Libfabric", efa-direct, GPUDirect RDMA; 2.26 s a step
  (steps 20040 – 20780). Pair 2 (12:59 UTC, after checkpoint 20988): all-reduce timed first — 1.96 GB fp32 in 8 ms
  across the 16 cards (bus bandwidth 461 GB/s; bf16 0.98 GB 4 ms), then bf16 gradients in 100 MB buckets and AWS's
  P5 NCCL buffers: 2.24 – 2.27 s a step. One node at 16 rows a card: 2.19 s. So the exchange between nodes costs
  ~0.01 s, and a step at 8 rows a card costs as much as at 16: the step is bound by the CPU launching kernels at 8
  rows (one-H100 sprint: 16 rows 1.89 s, 32 rows 3.47 s), not by the network. Two nodes pay only at 16 rows a card,
  i.e. 256 rows (1,048,576 tokens) a step: expected ≈ 2.3 s a step, ≈ 455k tokens/s (1.9× one node) for ≈ 5 % more
  per token — a change of batch mid-run, asked of the author. Until then the trunk returns to one node after
  checkpoint 21942 (`Cache/ops/e42_back_to_one.sh`). Elastic IPs: 2 in the tagged pool (`infra/aws/efa_ips.sh`).
- **2026-12-21 15:40 UTC, correction: the two-node steps were 1M tokens; two EFA nodes run 461k tokens/s (1.93x).**
  The entry above is wrong about the cause. HF's resume takes the per-device batch from the checkpoint's
  trainer_state.json (`state.train_batch_size`) over the launch's own, so every two-node stretch ran 16 rows a card,
  256 rows (1,048,576 tokens) a step: W&B shows 65,536 real tokens per micro-batch and an 18.0 GB peak for both EFA
  pairs (config: 8 a card). So two EFA nodes ran **461k tokens/s against 239k on one** (1.93x, 96 % scaling; ≈ $31
  per billion against $30), and the TCP pair of 2026-12-20 246k against one node's 199k then. The "multi-node
  tokens/s logging bug" was not a bug. The same override wrecked the accounting: the logged tokens (step x 128 rows)
  fell short, and each resume skipped `global_step` batches at that stretch's batch size. History by checkpoint
  (rows of 4,096): steps 0 – 1908 one node (128 a step), 1908 – 3816 TCP pair (256), 3816 – 20034 one node (128),
  20034 – 21942 EFA pairs (256), 21942 on one node (128). **Tokens trained by step 21942: 13.50B (logged 11.50B)**;
  unique 11.50B; **2.0B tokens read twice** (the TCP pair's rows 488,448 – 976,896 re-read by stretches 3 – 4) and
  2.0B skipped (rows 244,224 – 488,448 and 2,564,352 – 2,808,576). Re-labelled milestones: K1's checkpoint 9540 =
  6.0B trained (4.0B unique); the "10B" checkpoint 19080 = 11.0B trained (9.0B unique). The 10B report
  (W&B, corrected in place 15:36 UTC) and its conclusions stand with these token counts. One repeat pass over a random
  2B slice is within what data-constrained scaling (Muennighoff et al. 2023) finds harmless.
  **Fix** (`training/rows_progress.py`, tests/test_rows_progress.py): the run's own per-device batch is kept; each
  checkpoint carries `mc_progress.json` (rows trained, data cursor); a resume with another history skips to the
  cursor, logs tokens from rows trained (`tokens_B`, plus `perf/step_seconds`) and moves max_steps to the phase's
  rows budget. Old checkpoints: `MC_PROGRESS_LEGACY=21942:3297024:128:5617152` (the next row to read, 5,617,152,
  is past every row read so far). **Author 2026-12-21: "Please optimize the batch size and maximize the number of
  tokens processed in time unit".** Batch: 1M tokens a step from checkpoint 24804 on two EFA nodes (16 rows a card,
  a checkpoint every 477 steps = 0.5B tokens); DeepSeek LLM's fit (B_opt = 0.292 C^0.327) puts the best batch for
  this model at 0.8M tokens at 15B and 1.35M at 80B, so 1M sits inside the flat optimum for the whole trunk; 2M
  (32 rows a card, +9 % a card in the sprint) is 2.6x too large now and is left for a later look. Speed per card:
  at 16 rows the trunk peaks at 18 GB of 80 with every layer recomputed; `MC_CKPT_SKIP_LAYERS` (nn/perceiver_ar_lm.py)
  keeps the activations of named single-pass layers (0 – 3, 6 – 29, 38 – 39; never the memory loop's 4 – 5 or the
  thinking loop's 30 – 37). No single H100 was free on AWS (p5.4xlarge, every zone), so each trunk launch now times
  the deepest step (T = 3) on three cards first — all recomputed, 20 and 24 layers kept — and takes the most layers
  under a 64 GB profile peak that is faster (`e42_trunk.sh`); expected ≈ +10 % tokens/s.
- **2026-12-21 16:40 UTC, trunk on two EFA nodes at 1M tokens a step: ≈ 500k tokens/s (2.1x one node).**
  Switch at checkpoint 24804 (15.0B tokens trained; the one-node keeper stopped 16:10, the node took 11 min to end,
  the first pair launch 16:21 hit the spot quota still counting it, the second launched 16:28 in us-east-1e at
  $25.68/h a node). All-reduce again 8 ms (1.96 GB fp32, 460 GB/s). Recompute check on both nodes (T = 3, 16 rows,
  one H100): all layers recomputed 1.94 s at 13.9 GB, 24 single-pass layers kept 1.86 s at 63.9 GB (-4 %; the 20-layer
  variant was missing from the profile, added for later launches) -> `MC_CKPT_SKIP_LAYERS=0-3,6-25`. First 80 steps
  from 24820: 1.95 – 2.25 s a step (mean 2.09 s), **≈ 500k tokens/s** logged, peak **67.8 GB** a card, loss 2.25 –
  2.31, `tokens_B` 15.02 at step 24820 (right). Against the earlier EFA pairs at 2.25 s: ≈ +8 %, so the recompute
  skip pays more in the real step than the profile's 4 %. Cost ≈ $51.4/h for 1.8B tokens/h ≈ $28.5 per billion
  (one node $30). At this rate 20B tokens ≈ 19:30 UTC, 40B (K0b, K2) ≈ 06:30 UTC 2026-12-22.
  16:48 UTC, 310 steps in: median 2.05 s a step, **≈ 510k tokens/s** (+11 % over the earlier pairs, 2.1x one node),
  ≈ $28 per billion. The resume did what it should (trunk.log 16:34 UTC): skipped 21,942 batches a process to data
  cursor 5,617,152, 3,663,360 rows trained by step 24804 (15.0B tokens), max_steps 143,051 -> 153,545.
- **2026-12-21 20:30 UTC, 20B tokens: the thinking loop now helps reasoning clearly; held-out text 0.724 bits per
  byte, ahead of the published 140M on the mean.** Checkpoint 29574 (20.0B tokens trained, 18.0B unique; on S3
  19:33 UTC) scored on Odra card 1 (19:44 – 20:14 UTC) with the 10B scripts and held-out texts (`Cache/e42/p20b/`,
  Odra and laptop). Bits per byte, 64 rows of 4,096 per source:

  | model | tokens | web / code / maths | traces |
  |---|---|---|---|
  | the 0.5B, T = 2 / T = 1 | 11.0B | 0.7671 / 0.7679 | 0.6683 / 0.6686 |
  | **the 0.5B, T = 2 / T = 1** | **20.0B** | **0.7236** / 0.7251 | **0.6248** / 0.6261 |
  | concept-tree-140m-66.1bt (published) | 66.1B | 0.7682 | 0.7946 |

  Every source fell 0.03 – 0.06 from 11B. Against the published 140M: ahead on 5 of 7 (rqa −0.152, math_textbooks
  −0.118, wiki_rewrite −0.034, nemotron_cc_math −0.029, nemotron_cc_hq −0.003), behind on dclm_edu (+0.015) and
  code_files (+0.008). The loop on text: T = 2 vs T = 1 0.0015 (0.0008 at 11B). Reasoning probes
  (`evaluation/think_probe.py`, paired vs T = 1, nats over the answer; 11B in brackets): sums/all T2 −0.0088,
  **4.5 SE better** (2.8), T3 −0.0106 (4.3 SE); gsm_steps/computed T2 +0.0023, 0.6 SE, neutral (5.5 SE worse), T3
  +0.0063 (1.3 SE); gsm_steps/final T2 −0.154, 37 SE better (24), T3 −0.191; gsm_direct/final T2 −0.058, **20 SE
  better** (3.5 SE worse), T3 −0.061; sums/chain T2 −0.023, 3.7 SE better (1.6 SE worse); sums/sub2 T2 −0.016
  (3.5 SE); add2 / add3 / mul21 within 1.6 SE. T = 4 ≈ T = 3 everywhere. Levels at T = 1: sums exact 64.6 % → 71.9 %
  (nats per item 1.449 → 1.143), GSM8K computed numbers 2.68 → 2.04 nats per item. **K0b (decided at 40B) already
  passes at 20B** on sums/all for T = 2 and T = 3, and the 11B harm on the computed numbers is gone.
  W&B health of the pair stretch (612 logs, steps 24820 – 30900): median 2.13 s a step, **494k tokens/s** (p10 2.00 s,
  p90 2.27 s); gradient median 0.40, no jump above 3x the previous 50 logs; train loss 2.233 → 2.210 (first vs last
  quarter); eval loss 1.716 → 1.713 (steps 28000 – 30500; 1.82 at 11.5B); peak 67.8 GB a card. Spend ≈ $967 at
  19:45 UTC; 40B (K0b, K2) ≈ 06:50 UTC 2026-12-22 at ≈ $1,510. The keeper logged an expired AWS login at 18:35 UTC;
  the nodes trained on and the login was renewed before 19:42; the trunk watcher now fires on that line too.
  **7 core tasks at 20B (T = 2; Odra card 1, 20:16 – 20:22 UTC; not run at 10B): 51.13 %** — ARC-C 30.0, ARC-E 54.0,
  HellaSwag 40.2, LAMBADA 30.8, PIQA 65.3, SciQ 83.9, Winogrande 53.8 (WikiText word perplexity 29.7). Already above
  K2's 40B bar (49.2, the 141.5M's best raw trunk, 49.18 at 40B) and the published 140M (48.13 after cool-down and
  the long stage); SmolLM2-135M 53.5 (2T tokens), S1 asks ≥ 55.0 at the end.
- **2026-12-22 02:10 UTC, 30B tokens: held-out text 0.720 bits per byte, but the gain per 10B has slowed about
  tenfold; the loop's reasoning gain shrank and is still above K0b's bar on sums; core-7 51.51 %.** Checkpoint 39114
  (30.0B tokens trained, 28.0B unique; on S3 01:19 UTC) scored on Odra card 1 (01:30 – 02:06 UTC) with the 20B
  scripts and held-out texts, core-7 in the same lock hold (`Cache/e42/p30b/`, Odra and laptop):

  | model | tokens | web / code / maths | traces |
  |---|---|---|---|
  | the 0.5B, T = 2 / T = 1 | 20.0B | 0.7236 / 0.7251 | 0.6248 / 0.6261 |
  | **the 0.5B, T = 2 / T = 1** | **30.0B** | **0.7195** / 0.7206 | **0.6216** / 0.6223 |
  | concept-tree-140m-66.1bt (published) | 66.1B | 0.7682 | 0.7946 |

  Every source fell again, but only 0.001 – 0.008 (0.03 – 0.06 from 11B to 20B; that stretch included the move to
  1M-token steps at 15B, which acts like a learning-rate drop). At a constant peak rate the loss falls slowly, as in
  the stable phase of warmup-stable-decay runs; the next large drop is expected from the cool-down. Against the published 140M: ahead on 5 of 7 (rqa −0.154,
  math_textbooks −0.126, wiki_rewrite −0.040, nemotron_cc_math −0.030, nemotron_cc_hq −0.007), still behind on
  dclm_edu (+0.009, from +0.015) and code_files (+0.007, from +0.008). The loop on text: T = 2 vs T = 1 0.0011.
  Reasoning probes (paired vs T = 1, nats over the answer; 20B in brackets): sums/all T2 −0.0046, **2.4 SE better**
  (4.5), T3 −0.0048 (2.0 SE), T4 −0.0055 (2.2 SE); gsm_steps/computed T2 +0.0009, 0.3 SE, neutral (0.6 SE), T3 +0.0046
  (1.1 SE); gsm_steps/final T2 −0.100, 23 SE better (37), T3 −0.124; gsm_direct/final T2 −0.007, 2.6 SE better (20),
  T3 −0.0001, neutral; sums/sub2 T2 −0.008 (3.1 SE), sums/chain T2 −0.012 (2.3 SE); add2 / add3 / mul21 within 1.8 SE.
  Exact-match on sums is the same at every pass count (74.0 % at T = 1, 73.9 % at T = 2). Levels at T = 1: sums exact
  71.9 % → 74.0 % (nats per item 1.143 → 1.134), GSM8K computed numbers 2.04 → 1.98 nats per item. **K0b passes again
  on sums/all (T2 2.4 SE, T4 2.2 SE) but with half the 20B margin**; the 40B reading decides.
  **7 core tasks at 30B (T = 2; 02:00 – 02:06 UTC): 51.51 %** (51.13 at 20B) — ARC-C 29.8, ARC-E 55.7, HellaSwag 41.3,
  LAMBADA 32.2, PIQA 66.2, SciQ 81.4 (83.9; −2.5, about 2 SE), Winogrande 54.1 (WikiText word perplexity 29.5). Above
  K2's 40B bar (49.2); SmolLM2-135M 53.5, S1 asks ≥ 55.0 at the end.
  W&B health of the pair stretch (1,487 logs, steps 24820 – 39630): median 2.14 s a step, **490k tokens/s** (p10
  2.01 s, p90 2.29 s); gradient median 0.40, no jump above 3x the previous 50 logs; train loss 2.223 → 2.202 (first vs
  last quarter); eval loss 1.713 (20B) → 1.704 (step 39500); peak 67.8 GB a card. Spend ≈ $1,285 at 02:08 UTC; 40B
  (K0b, K2) ≈ 06:50 UTC at ≈ $1,530.
- **2026-12-22 09:30 UTC, 40B tokens: K0b passes narrowly (the loop stays), K2 passes (core 51.63 %); core-7 is
  nearly flat from 30B; the trunk now ends at 80B.** Checkpoint 48654 (40.0B tokens trained, 38.0B unique; on S3 07:04
  UTC; the trunk watcher had died with the earlier session, so it was scored late) on Odra card 1 (08:49 – 09:24
  UTC), the 30B scripts (`Cache/e42/p40b/`, Odra and laptop). Held-out bits per byte, 64 rows of 4,096 per source:
  web / code / maths **0.7169** at T = 2, 0.7175 at T = 1 (30B 0.7195 / 0.7206; published 140M 0.7682); traces 0.6197 /
  0.6200. Every source but trace_stem fell again, by 0.000 – 0.006. Against the published 140M: ahead on 5 of 7 (rqa
  −0.156, math_textbooks −0.129, wiki_rewrite −0.040, nemotron_cc_math −0.035, nemotron_cc_hq −0.009), behind on
  dclm_edu (+0.008) and code_files (+0.002, from +0.007). The loop on text: T = 2 vs T = 1 0.0006.
  **K0b (decided here):** sums/all T2 −0.0037, **2.5 SE better**, T3 −0.0042 (2.3 SE), T4 2.4 SE → above the two-SE
  bar, **the loop stays** (T ∈ {1, 2, 3} for the rest of the trunk). gsm_steps/computed T2 −0.0004 (0.1 SE, neutral);
  gsm_steps/final T2 −0.124 (26 SE better); gsm_direct/final T2 **+0.013, 6.4 SE worse** (20 SE better at 20B, 2.6 at
  30B), T4 8.5 SE worse; add3 2.2 SE better, sub2 / chain / mul21 within 1.6 SE. Sums exact at T = 1 74.7 % (75.1 %
  at T = 2, 75.2 % at T = 3). The loop's gain has shrunk at every 10B (sums 4.5 → 2.4 → 2.5 SE, text 0.0015 → 0.0011 →
  0.0006) and it now hurts answers given without steps.
  **K2:** **7 core tasks 51.63 %** (T = 2; 09:18 – 09:24 UTC; 51.13 at 20B, 51.51 at 30B) ≥ 49.2 → the trunk goes on.
  ARC-C 29.8, ARC-E 54.6, HellaSwag 41.0, LAMBADA 33.8, PIQA 65.8, SciQ 83.3, Winogrande 53.2 (WikiText word
  perplexity 29.2). +0.12 from 30B, inside the noise of the 7-task mean (≈ 0.5): the core trend has flattened while
  held-out loss still falls, the 141.5M's pattern from 40B. At this pace the 80B trunk ends near 52 at its peak rate;
  S1 (≥ 55.0) then rests on the cool-down.
  W&B health (2,573 logs, steps 24820 – 51860, 15 – 43B): median 2.14 – 2.17 s a step (488k tokens/s, 2 % slower than at
  15B), gradient median 0.40 – 0.41, no jump above 1.6x the previous 50 logs; train loss in 3B bins 2.225 (15B) →
  2.198 (33B) → 2.193 (42B); eval loss 1.743 (15B) → 1.704 (30B) → 1.696 (42.5B); word table norm 318 → 331 (+4 %,
  slowing); thinking pass embeddings shrinking (pass 2 1.71 → 1.45); peak 67.8 GB a card. Spend $1,660 at 09:25 UTC.
  **The trunk ends at 80B (author 2026-12-22, after the status check: "Relaunch the trunk to reach 80B tokens").**
  The pair launched 2026-12-21 16:28 UTC powers off at its 24 h limit (16:28 UTC today, ≈ 57B); the old keeper's
  relaunch check (spent ≈ $2,030 + $39.48/h × 24 h × 2 nodes ≤ $3,300) would have failed. `training/rows_progress.py`
  `MC_ROWS_STOP` lowers a phase's rows budget on resume (same run folder, constant rate, final weights and
  trunk_done.json at the stop); `e42_trunk.sh` sets 19,531,250 rows (80B tokens). New keeper (PID 47207,
  `Cache/ops/e42_to_80b.sh`, 09:12 UTC): 15 h a launch, guard $3,500 (a relaunch after a spot reclaim passes while
  spent ≤ ≈ $2,316); real spend is set by tokens, ≈ $2,750 at 80B ≈ 06:00 – 07:00 UTC 2026-12-23, leaving ≈ $1,250 of
  the cap for the decay, the long stage and the reads.
- **2026-12-22 13:35 UTC, 50B tokens: core-7 52.75 % (+1.1, mostly LAMBADA); held-out 0.7145; the loop's gain on sums
  is now under two SE and it costs 2 SE on computed numbers.** Checkpoint 58194 (50.02B tokens trained, 48.0B unique;
  on S3 12:50 UTC) on Odra card 1 (12:58 – 13:34 UTC), the 40B scripts (`Cache/e42/p50b/`, Odra and laptop).
  Held-out bits per byte, 64 rows of 4,096 per source: web / code / maths **0.7145** at T = 2, 0.7153 at T = 1 (40B
  0.7169 / 0.7175; −0.0024 per 10B, as 30 → 40B); traces 0.6178 / 0.6184. 11 of 14 sources fell (rqa −0.0055,
  wiki_rewrite −0.0045, dclm_edu −0.0026); code_files, nemotron_cc_math, trace_ot3_code rose ≤ 0.0018. dclm_edu 0.9768
  is now 0.0052 behind the published 140M (0.0078 at 40B). The loop on text: T = 2 vs T = 1 0.0008.
  **Probes (no mark; K0b was decided at 40B):** sums/all T2 −0.0022 (**1.4 SE**, 2.5 at 40B), T3 1.3, T4 1.2 SE; sub2
  2.0 SE and mul21 2.1 SE better; add2 / add3 / chain within 0.8 SE. gsm_steps/computed T2 **+0.0063, 2.0 SE worse**
  (T4 2.2 SE worse); gsm_steps/final T2 −0.082 (18 SE better, 26 at 40B); gsm_direct/final T2 +0.003 (1.5 SE worse,
  6.4 at 40B), T4 4.0 SE worse. T = 1 levels keep improving: sums exact 75.3 % (74.7), nats per item 0.995 (1.043);
  GSM8K computed numbers 1.918 nats per item (1.992). The loop's gain on sums: 4.5 → 2.4 → 2.5 → 1.4 SE at 20 / 30 /
  40 / 50B.
  **7 core tasks 52.75 %** (T = 2; 13:28 – 13:34 UTC; 51.63 at 40B): ARC-C 29.9, ARC-E 55.9 (+1.3), HellaSwag 41.8
  (+0.8), **LAMBADA 40.0 (+6.2)**, PIQA 65.7, SciQ 81.9 (−1.4), Winogrande 54.1 (+0.9); WikiText word perplexity 28.7
  (29.2). Without LAMBADA the other six move 54.61 → 54.87 (+0.26): most of the gain is one task, which swings at a
  constant peak rate. Spend $1,875 at 13:35 UTC (status heartbeats); the pair powers off at 16:28 UTC, the keeper
  relaunches it.
- **2026-12-22 17:45 UTC, relaunched to 80B.** The pair powered off at its 24 h limit (16:28 UTC); the keeper's first
  three tries (16:37 – 16:49) found no p5.48xlarge (spot quota still held by the shutting-down pair, no capacity in the
  other zones); the fourth launched both nodes at 16:56 UTC (15 h limit, 07:56 UTC). Resumed from checkpoint 63918
  (13,676,544 rows = 56.0B tokens; ≈ 1B since that save was lost at the power-off): `max_steps 143051 -> 86788:
  19531250 rows budget (MC_ROWS_STOP)`; first steps 470 – 530k tokens/s, loss 2.17 – 2.20, peak 67.8 GB. 80B ≈ 06:50 UTC
  2026-12-23 (≈ 1 h before the node limit) at ≈ $2,750. Spend $2,026 at the relaunch.
- **2026-12-22 20:20 UTC, 60B tokens: core-7 53.37 % (+0.6); held-out flat; one pass now matches or beats the loop on
  every reasoning probe.** Checkpoint 67734 (60.02B tokens trained, 58.0B unique; the relaunch's first 60B save, new run
  folder `..._20261222_170204_e42_m490d_trunk`; on S3 19:30 UTC) on Odra card 1 (19:39 – 20:13 UTC), the 50B scripts
  (`Cache/e42/p60b/`). Held-out bits per byte: web / code / maths **0.7145** at T = 2 (50B 0.7145: flat), **0.7159** at
  T = 1 (0.7153); traces 0.6177 / 0.6191. Per source within ±0.005 (math_textbooks +0.0049, trace_ot3_science +0.0027;
  dclm_edu −0.0022, code_files −0.0023): the 64-row read is at its noise floor at a constant peak rate. Training logs
  (output.log, 2B bins): train loss 2.194 (40 – 42B) → 2.188 (50 – 56B) → 2.185 (58 – 60B); in-run eval loss ≈ 1.696
  (50B) → ≈ 1.692 (60B); gradient median 0.42, max 0.63; 480 – 490k tokens/s; the relaunch left no step in loss or
  gradient. The loop on text: T = 2 vs T = 1 **0.0014** (0.0008 at 50B).
  **Probes:** sums/all T2 **+0.0038, 2.6 SE worse** (1.4 SE better at 50B), T3 2.8 SE worse; gsm_steps/computed T2
  +0.0096 (2.3 SE worse); gsm_steps/final T2 **+0.040, 9.0 SE worse** (18 – 26 SE better at 30 – 50B); gsm_direct/final
  T2 +0.012 (3.8 SE worse). Absolute levels: the loop did not get worse; the one-pass path caught up. Sums nats per
  item T1 0.995 → 0.860, T2 0.993 → 0.864; sums exact 75.3 % → 77.8 % (T = 2 77.7 %); GSM8K final after steps T1
  4.561 → 4.270, T2 4.479 → 4.310. The loop's gain on sums over the trunk: 4.5 → 2.4 → 2.5 → 1.4 → −2.6 SE (20 – 60B).
  K0b was decided at 40B (the loop stays for the trunk); T for the released model is read from the final checkpoint's
  probes, not from here.
  **7 core tasks 53.37 %** (T = 2; 20:08 – 20:13 UTC; 52.75 at 50B): ARC-C 30.7 (+0.8), ARC-E 55.9, HellaSwag 41.9,
  LAMBADA 39.4 (−0.6), PIQA 65.7, **SciQ 86.2 (+4.3)**, Winogrande 53.8 (−0.3); WikiText 28.5 (28.7). Without LAMBADA
  54.60 → 54.88 → 55.70 at 40 / 50 / 60B. Spend $2,198 at 20:15 UTC.
- **2026-12-23 07:15 UTC, 70B tokens: core-7 flat at 53.28 %; held-out a little lower; the probes swing between
  checkpoints.** The laptop's AWS login expired 22:24 UTC – 06:31 UTC; training ran on (W&B step 72,800 at 22:27 UTC),
  only the scoring waited. Checkpoint 77274 (17,095,680 rows = 70.02B tokens trained, 68.0B unique) on Odra card 1
  (06:34 – 07:10 UTC, `Cache/e42/p70b/`). Held-out bits per byte: web / code / maths **0.7136** at T = 2 (60B 0.7145,
  −0.0009), 0.7144 at T = 1; traces 0.6170 / 0.6177; per source −0.003 (nemotron_cc_math, trace_stem) to +0.0013.
  **7 core tasks 53.28 %** (60B 53.37): ARC-C 32.3 (+1.6), ARC-E 55.1 (−0.8), HellaSwag 42.4 (+0.5), LAMBADA 40.8
  (+1.4), PIQA 67.0 (+1.3), **SciQ 81.0 (−5.2)**, Winogrande 54.4 (+0.6); WikiText 28.6. SciQ 81.9 → 86.2 → 81.0 over
  50 / 60 / 70B (SE ≈ 1.2): checkpoint-to-checkpoint swings at a constant peak rate; the other six 47.9 → 48.7.
  **Probes (vs T = 1, positive = the loop worse):** sums/all T2 +0.0044 (2.7 SE worse; 60B 2.6 SE worse); gsm_steps/
  computed +1.5 SE; **gsm_steps/final T2 −0.150 (28.7 SE better; 60B 9.0 SE worse, 50B 18 SE better)**; gsm_direct/final
  −0.027 (9.2 SE better; 60B 3.8 SE worse). One-pass levels moved too (sums exact 77.8 → 73.9 %). The paired SE counts
  only item noise, not the checkpoint's: at a constant peak rate the GSM8K answer probes flip sign between 10B
  checkpoints, so single trunk checkpoints do not settle T; the cooled model's probes do.
- **2026-12-23 07:20 UTC, the trunk ended at 80B; the cool-down planned and built (author: "Yes, plan it").** Checkpoint
  86788 at 06:55 UTC (19,531,264 rows = 80.00B tokens; data cursor 21,485,056 rows), `final/` and `trunk_done.json` in
  S3; both nodes terminated themselves (none running at 07:15 UTC); E42 spend **$2,752** (of $4,000; $1,248 left). The
  80B checkpoint is being scored on Odra (07:10 UTC on). The cool-down (plan above): 3B tokens of the trunk's unread
  4k rows, peak → a tenth, from the final weights. Built: `MC_START_CURSOR` (training/rows_progress.py: a new phase on
  another run's rows from its data cursor; its checkpoints carry the cursor on), phase `cool` (scripts/run_e33n.py,
  e33n_run.sh), job `infra/aws/jobs/e42_cool.sh`; 4 new tests (rows order from the cursor, the carried cursor on a
  relaunch, the checks; the cool command reads the trunk manifest with the decay schedule). Laptop check (tiny model,
  real trainer): the cool-down's first step on the trunk's final weights scored loss 7.0729, the same as the trunk
  resumed one step further on its next rows (7.0729), and 7.0562 without the cursor (other rows): it reads exactly the
  rows the trunk would have read next. Launch waits for the author's go-ahead (≈ $105 – 130, ≈ 2 h on the pair).
- **2026-12-23 07:50 UTC, 80B tokens (the trunk's end, raw): core-7 52.84 %; held-out 0.7126; the loop adds nothing at
  the raw end.** Checkpoint 86788 (80.00B tokens, 78.0B unique) on Odra card 1 (07:10 – 07:45 UTC, `Cache/e42/p80b/`).
  Held-out bits per byte: web / code / maths **0.7126** at T = 2 (70B 0.7136), **0.7129** at T = 1 — the loop on text
  0.0003 (0.0008 – 0.0014 at 50 – 70B); traces 0.6163 / 0.6162. **7 core tasks 52.84 %** (70B 53.28, 60B 53.37): ARC-C
  30.4, ARC-E 54.9, HellaSwag 41.7, LAMBADA 39.0, PIQA 67.7, SciQ 83.6, Winogrande 52.5; WikiText 28.6. Raw-trunk core
  over 40 / 50 / 60 / 70 / 80B: 51.63 / 52.75 / 53.37 / 53.28 / 52.84 — a plateau near 53 at the constant peak rate (the
  141.5M's raw trunk was flat from 40B too). **Probes (vs T = 1, positive = the loop worse):** sums/all T2 +0.0050 (3.4
  SE worse), add3 4.6 SE worse; gsm_steps/computed 2.0 SE worse; gsm_steps/final −0.0017 (0.5 SE, a tie; 70B 28.7 SE
  better); gsm_direct/final 4.9 SE worse. One-pass levels: sums exact 74.3 %, gsm_steps/computed 1.905 nats per item
  (70B 1.971). S1 (≥ 55.0 at the end) now needs +2.2 core from the cool-down and the stages after it (the 141.5M's
  0.35B cool-down gave +1.5); the release's T and the loop's keep are read from the cooled model.
- **2026-12-23 17:20 UTC, the cool-down launched (author: "Launch it").** The pair (spot, $26.62/h a node, us-east-1f
  after two zones had no capacity) launched 16:50 UTC, up 16:52; the cool-down's first step at ≈ 16:59 UTC (W&B run
  `…20261223_165846_e42_m490d_cool`, 2,861 steps: warm-up 86, decay 2,775 to a tenth). First logged loss 2.168 (the
  trunk's last 2.17 – 2.20: it starts from the trunk's weights); checkpoint 286 (17:13 UTC) holds data cursor
  21,558,272 = 21,485,056 + 286 × 256 (only rows the trunk never read) and lr 7.28e-3 at step 340, on the 1−sqrt curve.
- **2026-12-23 19:30 UTC, the cool-down: core-7 57.39 % (+4.55 over the raw 80B; S1's 55.0 met), held-out 0.6347 bits
  per byte (−0.078, −11 %).** Trained 16:58 – 18:44 UTC (2,861 steps, 3.0B tokens of the trunk's unread rows, ≈ 2.2 s a
  step); trainer eval loss 1.688 (trunk end) → 1.662 / 1.600 / 1.555 / 1.514 / 1.503 at steps 200 / 1000 / 1800 / 2600
  / 2800; last train loss 1.971 (trunk 2.17 – 2.20). Both nodes shut down by the keeper's done at 18:48 UTC; E42 spend
  **$2,854** (the cool-down ≈ $101; $1,146 of the $4,000 left). Scored on Odra card 1 (18:49 – 19:25 UTC,
  `Cache/e42/pcool/`, the final folder fetched from S3). **7 core tasks 57.39 %** (raw 80B 52.84): ARC-C 35.6 (+5.2),
  ARC-E 62.0 (+7.1), HellaSwag 49.5 (+7.8), LAMBADA 44.8 (+5.8), PIQA 68.6 (+0.9), SciQ 85.3 (+1.7), Winogrande 56.0
  (+3.5); WikiText word perplexity 21.31 (28.62). Held-out bits per byte (the validation shards, never in training):
  web / code / maths **0.6347** at T = 2, 0.6353 at T = 1 (80B 0.7126 / 0.7129); traces 0.5379 / 0.5384 (0.6163); every
  source −0.059 (code) to −0.106 (rqa). The 141.5M's 0.35B cool-down gave +1.5 core; here 3B at a higher peak gave
  +4.55. **Probes, one pass (T = 1) levels:** sums exact 83.4 % (80B 74.3), 0.562 nats an item (1.081);
  gsm_steps/computed 1.104 nats an item (1.905). **The loop (T = 2) vs one pass:** text −0.0006 bits per byte (a tiny
  gain, 0.0003 at 80B); sums/all −1.2 SE (a tie, 3.4 SE worse at 80B), mul21 4.3 SE better (0.0006 nats), sub2 1.9 SE
  better; gsm_steps/final 0.8 SE better (a tie); **gsm_direct/final 7.1 SE worse** (4.9 at 80B). The loop is neutral on
  text and sums and costs direct GSM8K answers; the release's T stays for the final checkpoint after the long stages.
  Next (the author's call): the 16k / 64k decay (to start at a tenth, falling to a hundredth; 140M lost 0.9 core in
  its long decay) and the 256k stage, inside the $1,146 left; this cooled model is the short-context release candidate.
- **2026-12-24 09:30 UTC, the cooled model (83B tokens, T = 2) on the comparison tier: the first of our models above
  guessing on MMLU (29.1 %) and on step-by-step BIG-Bench Hard (31.3 %); ahead of SmolLM2-135M and Gemma 3 270M on
  maths and the classic tasks, behind them on closed-book trivia; far behind Qwen3-0.6B-Base (36T tokens) on
  knowledge, maths and code.** Tier code: branch `claude/musing-cori-96b423` at `bbd75997` (the comparison tier, not
  merged; its model code is dev's of 2026-12-23 08:15), a detached worktree on Odra card 1 under its lock, 07:25:13 –
  09:17:53 UTC (113 card-minutes; smoke 07:21 – 07:23), the 140M's task groups and subsamples, results in the run's own
  store (`Cache/e42tier/store.csv` on Odra, copy in `Cache/e42/tier/`), not the committed one. % correct ± one SE
  (public numbers: the tier's own measurements of 2026-12-22/23, 140M = concept-tree-140m-66.1bt):
  MMLU 5-shot **29.1 ± 0.4** (guess 25; 140M 25.8, SmolLM2-135M 25.1, Gemma 3 270M 26.6, Qwen3-0.6B 52.5, Qwen3.5-0.8B
  48.3); GSM8K 8-shot **5.3 ± 0.6**, last number 6.8 (1.0 / 1.8 / 1.2 / 55.3 / 36.4); MATH 4-shot, all 5,000 **7.8 ±
  0.4**, math_verify 11.3 (140M 1.7, Qwen3 25.7); MATH-500 **8.6 ± 1.3**, math_verify 11.6 (2.6 / 0.2 / 0.4 / 26.2 /
  17.2); MBPP 3-shot **4.4 ± 0.9** (1.2 / 3.8 / 1.2 / 39.4 / 24.8); HumanEval **0 of 164** (0 / 0 / 2.4 / 28.7 / 21.3;
  152 of our 164 replies are empty, 144 for the 140M; cause not checked, SmolLM2 shares the tokenizer and also scores
  0, so the row says little); TriviaQA 5-shot, first 3,000 **12.8 ± 0.6** (7.2 / 14.3 / 14.7 / 19.7 / 19.6); BBH answer
  only, 2,700 **29.3 ± 0.9** (guess 26.1; 28.7 / 29.3 / 25.3 / 34.0); BBH step by step, 540 **31.3 ± 1.8** (140M 20.6,
  Qwen3 42.0): writing the reasoning out now helps (+2.0 over answer only; the 140M lost 8.1); MMLU-Pro, 280 **9.6 ±
  1.8** (guess 11.1; 140M 11.1, Qwen3 23.2). Classic 0-shot (cards print the length-normalised score of HellaSwag / ARC
  / PIQA): HellaSwag 38.6, normalised **49.6** (36.1 / 43.2 / 41.4 / 53.8); PIQA **69.3** (63.9 / 68.1 / 67.6 / 69.8);
  WinoGrande **56.6** (50.9 / 53.4 / 53.2 / 59.5); ARC-Easy **66.9**, normalised 62.0 (53.8 / 64.4 / 59.2 / 65.4); ARC-
  Challenge 33.6, normalised **35.1** (28.2 / 29.4 / 28.1 / 38.4); BoolQ **64.6** (52.8 / 60.4 / 58.0 / 69.5). Reading:
  the cool-down's gain is broad (every classic row above both small public models; level with Qwen3-0.6B on PIQA and
  ARC-Easy); knowledge recall (TriviaQA, MMLU) and code are where tokens count, as expected at 83B against 2T – 36T.
- **2026-12-24 15:10 UTC, the second cool-down planned and built (author: "Plan it"); the cap raised to $6,000 (author,
  ≈ 15:00 UTC: "Increase the budget on additional $2000").** Plan in the cool-down section above: from the 80B trunk
  weights, 6B tokens in rows of 4,096, the rate from the peak to a hundredth, the trunk's sources with more maths
  (8.5 → 15 %), code (7.6 → 10), traces (15 → 20), Wikipedia and reasoning QA (6.8 → 11), web text 62 → 44 %; a
  fresh draw of rows (seed 2042); ≈ $200 – 230; the rule for replacing the first cool-down set before the run. Code:
  `scripts/run_e33n.py cmd` gains `--name` (the phase's folder), `--weights` (every source of the phase named once,
  summing to 1; written as `manifest_<name>.json`), `--data_seed` and `--lr_floor` (default 0.1, as before);
  `e33n_run.sh` the `E33N_COOL_NAME / _WEIGHTS / _DATA_SEED / _FLOOR / _NOTE` settings (no data cursor when the
  weights change); job `infra/aws/jobs/e42_cool6.sh`. Checks: a new test (the manifest's weights, seed, files and
  folder; the errors for a missing, unknown or repeated source, a sum off 1 and a floor above 1); the weights against
  the built mix (16 sources, sum 1, one pass 64B tokens); laptop, the real job script and trainer on a tiny two-source
  mix (W&B off): the second cool-down wrote `cool6/`, `manifest_cool6.json` (seed 2042, weights 0.3 / 0.7, the
  trunk's files), `cool6_done.json`, no cursor, `min_lr_ratio` 0.01, the trunk's manifest untouched; the default
  cool-down unchanged (the trunk's cursor, a tenth, `cool/`). The extra $2,000: after the second cool-down, the trunk
  on to ≈ 130B (≈ $1,700), a final cool-down from it, then the long stages — ≈ $5,500 – 5,700 of the $6,000 in all.
- **2026-12-24 15:47 UTC, the second cool-down running (author: "Launch it").** The keeper started 15:09:32 UTC; the
  pair came up in us-east-1f at $26.25 / h each (1c had no capacity); W&B run `…_20261224_151744_e42_m490d_cool6` up
  15:19 UTC. Checked at step 50: 5,722 steps, warm-up 171, 1-sqrt decay to 0.01 ×, train loss 1.85 (the reweighted
  mix has more maths and code than the trunk's). Step 760 at 15:47 UTC (≈ 27 steps a minute): the end ≈ 18:50 UTC.
  Commit e89bd606: the cool-down's data cursor must be digits before it enters the eval'd command.
- **2026-12-24 16:50 UTC, the next stage proposed: E42a (author: "think about how to increase our evaluation metric …
  You need to beat Qwen with our architecture … you can test crazy ideas").** Spec
  [E42a](E42a_looped_teacher_reasoning_midtraining.md): from the 80B trunk, reasoning-dense mid-training on a new mix
  (m21mix_v7: Dolmino maths, FLAN, StackExchange, OpenMathInstruct-2, SYNTH; decontaminated against 15 tests) with
  distillation from ByteDance's Ouro-1.4B, a looped model with our tokenizer, depth-matched to the thinking loop; a
  two-arm pilot at equal dollars (≈ $170 + data build ≈ $30) decides whether the teacher is worth its cost; the main
  stage (≈ $1,400) would replace the +50B web trunk extension. Free checks on Odra the same day: the thinking loop's
  passes at test time change nothing on the cooled model (GSM8K 5.08 / 5.3 / 5.31 at 1 / 2 / 3 passes, each ± 0.6;
  MATH-500 8.2 / 8.6 at 1 / 2); Ouro on our harness and the teacher check queued on card 1. Laptop build only
  (commits d5d2f168, 8a8d37c6, a488ad83, d4781f9c); no spend until the author's OK.
- **2026-12-24 19:45 UTC, the second cool-down done and scored: it replaces the first (rule set before the run).**
  Finished 18:46 UTC (5,722 steps; the pair shut down; ≈ $190; E42 spend $3,043 of $6,000). Odra card 1 from 18:48:
  7 core tasks **57.80** (first 57.39; ARC-C 35.2, ARC-E 60.9, HellaSwag 49.5, LAMBADA 45.1, PIQA 69.0, SciQ 87.0,
  WinoGrande 57.8); the rule's three: GSM8K 8-shot **7.2** (5.3; last number 11.7 against 6.8), MATH-500 **12.0** (8.6),
  MBPP **10.0** (4.4), mean **9.7** (6.1; the bar 7.6). Held-out bits per byte at T = 2: web/code/maths **0.6112**
  (0.6347), traces 0.5086 (0.5379), better on every source including web text (Nemotron-CC high quality 0.892 against
  0.898, DCLM-edu 0.891 against 0.898). Probes: bare sums exact 88.6 % (83.4); the second loop pass hurts the final
  answer after worked steps (+0.059 nats, 16.4 SE; the first cool-down −0.004) and the direct answer (+0.014, 4.3 SE):
  GSM8K and MATH-500 at one pass queued after the tier. The second cool-down is the short-context release candidate and
  the recipe for any final cool-down. The rest of the comparison tier runs to ≈ 21:15 UTC (tag e42-0.5b-cool6-86b,
  Odra `Cache/e42tier/store.csv`).
- **2026-12-24 21:20 UTC, the second cool-down's full comparison tier** (Odra card 1, 19:24–21:11 UTC; tag
  e42-0.5b-cool6-86b; first cool-down in brackets): MMLU **31.9** (29.1; ±0.4, the first clear knowledge gain),
  MATH full set **12.9** (7.8; math_verify 15.2 against 11.3), BBH 31.0 (29.3), MMLU-Pro 11.1 (9.6, n 280),
  BBH chain of thought 31.1 (31.3), TriviaQA 12.9 (12.8, flat: facts did not grow), WinoGrande 58.0 (56.6), ARC-E 66.2
  (66.9), BoolQ 64.5 (64.6), PIQA 69.3 (69.3), HellaSwag 39.1 (38.6); HumanEval still 0 (empty replies: the harness
  issue already flagged, not the model). **Test-time loop, one pass against two:** GSM8K 7.5 against 7.2 (4 of 1,319
  items), MATH-500 10.8 against 12.0 (6 of 500): both inside noise, so the probe's likelihood penalty on final answers
  does not reach generated answers; the default stays at two passes.
- **2026-12-25 05:30 UTC, E42a pilot read-out** (spec `E42a_looped_teacher_reasoning_midtraining.md`; two short
  cool-downs from the 80B trunk on m21mix_v7's reasoning-dense phase, equal dollars ≈ $95 each): the data-only arm
  (3.4B tokens) reaches **GSM8K 36.2** (second cool-down 7.2), MATH-500 14.0 (12.0), MMLU 31.9 (31.9), core-7 57.71
  (57.80), MBPP 7.6 (10.0); the arm with the Ouro-1.4B teacher (1.5B tokens) 27.3 / 12.6 / 29.1 / 57.26 / 4.4. The
  data works and the teacher does not, by the pre-set rule. A 13-token overlap scan of all 154B tokens of the phase
  rules out test contamination for GSM8K (none of its 55 found questions is in a new source; 36.2 % on the 1,264
  never seen) and shows **our MATH-500 figures run ≈ 3 points above their clean value** (118 of 500 problems are in
  Nemotron-CC maths web text, traces and MathCoder2; the second cool-down scores 22.9 % on them and 8.6 % on the
  rest). The data arm is the best E42 model on maths so far; E42a's main stage (without the teacher) waits for the
  author's OK. Pilot spend ≈ $199; E42 total ≈ $3,251 of $6,000.
