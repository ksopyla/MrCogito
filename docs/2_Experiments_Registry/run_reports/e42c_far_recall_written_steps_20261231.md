# E42c — far-recall fine-tune with written lookups (0.5B concept tree), 2026-12-30 → 31

Spec: [E42c](../../experiments_specs/done_success/E42c_far_recall_written_steps.md) · plan:
[E42c_plan](../../experiments_specs/done_success/E42c_plan.md) · alignment page:
[e42c_architecture.html](../../3_Evaluations_and_Baselines/e42c_architecture.html) · W&B:
[tdbzawr3](https://wandb.ai/ksopyla/MrCogito/runs/tdbzawr3) · saved results:
`docs/2_Experiments_Registry/results/evaluations/E42c_far_recall/` · machine: Odra card 1 (RTX 3090), $0 of AWS.
Base: `concept-tree-490m-126.9bt` (E42 after the long stages). Every comparison below is base → E42c step 300, the
same harness, the same texts.

## Verdict

**Partial: the reader now finds and copies far facts; it does not yet choose its own steps, find facts asked in
other words, or list.** Far literal recall 68 → 86 % (S1 met), a far name copied whole 10 → 67 % (S2 met), chains in
the model's own written steps 0 → 32 % for 3 links (met) but 0 → 12 % for 2 links (missed: it writes extra, made-up
links). Other words (S4) and lists and counts (S5, narrowly) are missed. Two no-harm marks are missed: GSM8K −2.8
(mark 2) and bits per byte on the 128k documents +2.2 % at full context (mark 0.5 %), so the gain from long context
halves. Core-7, TriviaQA, RULER (+0.034) and planted numbers (4M: 50 → 54 of 56) hold or improve. No kill criterion
tripped. Step 300 is the starting point of E42d.

## Training (Odra card 1, 2026-12-30 09:52 → 23:28 UTC, 13.6 h)

- 300 steps, one document a step (256k 30 %, 512k 40 %, 1M 30 %: Gutenberg books, US government documents, Hansard
  to 2024), the far part read without a gradient, then the question and plain windows trained with a gradient through
  the reading layer against the kept memory. Peak memory 15 GB. No crash, no spike.
- Loss on the answers 0.61 → 0.04 – 0.07 at the end; the plain-text loss swings with the document (1.69 at step 1,
  1.30 and 1.72 at steps 299 – 300) and shows no trend inside training.
- Held-out validation (24 documents from held-out books, templates and names; 60 a measure), step 0 → 300: far fact
  75.0 → 91.7 %, far name copied whole 8.3 → 80.0 %, two-link chain with every step right 6.7 → 75.0 %. The step-100
  stop rule (both first two up ≥ 10 points) was cleared by step 25.

## Question test (held-out 2026 Commons and Lords records; exact value right; 80 a cell per length)

`score` = the fact far back in the text, `ceiling` = the same question with the fact nearby, `floor` = the fact
removed (guessing). Cells: 512k / 1M / 2M / pooled.

| Kind | Ref | Base | E42c |
|---|---|---|---|
| Literal | far | 70.0 / 73.8 / 61.2 / 68.3 | **90.0 / 87.5 / 81.2 / 86.2** |
| Other words (paraphrase) | nearby | 12.1 pooled | 22.9 pooled |
| Other words (paraphrase) | far | 0.4 pooled | 8.3 pooled |
| Several values | nearby | 2.5 pooled | 38.8 pooled |
| Several values | far | 0 | 3.8 |
| Latest value | nearby | 42.9 | 62.9 |
| Latest value | far | 17.5 | 30.8 |
| 2-link chain, one answer | nearby / far | 37.1 / 0 | 60.4 / 2.1 |
| 3-link chain, one answer | nearby / far | 35.8 / 0 | 57.5 / 0 |
| Count | nearby / far / removed | 0 / 2.9 / 0 | 25.8 / 14.6 / 10.0 |

## Chain steps (the scaffold supplies each step's sentence; pooled over 512k / 1M / 2M)

| Chain | Base | E42c |
|---|---|---|
| 2-link far: first link copied whole | 10.4 | **67.1** |
| 2-link far: whole chain right | 5.4 | 62.5 |
| 3-link far: first link | 6.7 | 67.1 |
| 3-link far: whole chain | 0 | 50.4 |
| 2-link nearby: whole chain | 94.6 | 100 |
| 3-link nearby: whole chain | 60.8 | 97.5 |

## Chains in the model's own written steps (greedy, up to 96 tokens, scored on the final value)

The test's chain question cut before its answer stem ("Start at box K and follow the clues."), the model writes up
to 96 tokens greedily from the question test's saved reads, scored on the final 7-digit value. 80 answers a cell
(Commons and Lords); cells 512k / 1M / 2M / pooled. Odra card 1, 2026-12-31 12:15 → 14:30 UTC.

| Chain | Base | E42c |
|---|---|---|
| 2-link, far | 0 / 0 / 0 / 0 | 18.8 / 5.0 / 12.5 / **12.1** |
| 3-link, far | 0 / 0 / 0 / 0 | 40.0 / 26.2 / 28.8 / **31.7** |
| 2-link, nearby | 0 / 0 / 0 / 0 | 10.0 / 25.0 / 2.5 / 12.5 |
| 3-link, nearby | 0 / 0 / 0 / 0 | 30.0 / 47.5 / 6.2 / 27.9 |

Why, from the rows (counting the "points to" sentences written before "So the answer"):

- **2-link far:** the model writes the one link the chain has in 40 of 240 answers and is right in 27 (68 %); it writes
  two or more in 196 and is right in 2. The first link is copied right in 67.5 % of answers; after it, the model
  makes up a next link ("The clue in box Breistei points to box Veimuk") instead of reading what the box holds, and
  ends on a made-up number.
- **3-link far:** the right two links in 147 of 240, right in 76 (52 %); three or more in 82, right in none.
- **Nearby:** in 205 of 240 (2-link) and 171 of 240 (3-link) answers the model does not write the chain at all but
  "The clue is "…"", quoting a phrase of the text; where it writes the right steps it is right 17 of 19 and 57 of 58.
  The scaffolded test gives the same windows 100 % and 97.5 %, so the evidence is there: the test's wording
  ("follow the clues", banned from training) sends the model off the written-lookup form when the far read brings
  back no chain sentences.
- The base model never writes the steps (0 everywhere): the written-lookup form is learned in E42c.

## No-harm checks

| Check | Base | E42c | Mark |
|---|---|---|---|
| Core-7 mean (ARC-C, ARC-E, HellaSwag, LAMBADA, PIQA, SciQ, Winogrande; 0-shot) | 57.46 | 57.59 | within 1.0: **met** |
| — per task | 32.7 / 61.2 / 46.0 / 46.1 / 67.3 / 93.1 / 55.8 | 32.8 / 60.8 / 45.6 / 48.0 / 67.0 / 93.5 / 55.4 | |
| GSM8K strict (flexible extract) | 42.15 (42.15) | 39.35 (40.26) | within 2: **missed** (−2.8) |
| TriviaQA (3,000 items) | 13.03 | 12.57 | within 1: **met** |
| RULER mean, 44 task-lengths 4k – 32k | 0.695 | 0.729 | within 0.02: **met, better** (+0.034) |
| — per length 4k / 8k / 16k / 32k | .711 / .671 / .623 / .902 | .737 / .703 / .668 / .936 | common-word extraction 4k .713 → .572 |
| Planted numbers, later digits right of 56, 512k / 1M / 2M / 4M | 56 / 56 / 56 / 50 | 56 / 56 / 56 / 54 | within 3: **met, better at 4M** |
| Real documents bits per byte, 128k set: 4k / 127k context | 0.7734 / 0.7597 | 0.7830 / 0.7763 | within 0.5 %: **missed** (+1.2 / +2.2 %) |
| Real documents bits per byte, 64k set: 1k / 61k context | — / 0.7525 | +1.24 % / 0.7651 | (+1.7 % at 61k) |
| Held-out plain text at 4k (5 sources) | | ≈ 1 % worse on every source | |
| WikiText word perplexity (core-7 run) | 22.43 | 23.11 | |

The gain from long context on the 128k documents (4k → 127k context) halved: −1.8 % → −0.9 %.

## Marks

| Mark | Result |
|---|---|
| S1 literal far pooled ≥ 85 %, none of 512k / 1M / 2M below 80 | **met** (86.2; 90.0 / 87.5 / 81.2) |
| S2 2-link far first link whole ≥ 40 % | **met** (67.1) |
| S3 own-written 2-link far ≥ 30 %, 3-link ≥ 10 % | **half**: 3-link far 31.7 % met; 2-link far 12.1 % missed (extra made-up links) |
| S4 other words nearby ≥ 40, far ≥ 15 | **missed** (22.9, 8.3) |
| S5 several nearby ≥ 40, count nearby ≥ 30 | **missed, narrowly** (38.8, 25.8) |
| No harm | core-7, TriviaQA, RULER, planted numbers met; **GSM8K (−2.8) and 128k bits per byte (+2.2 %) missed** |
| K1 step-100 validation up < 10 points | not tripped (whole-name copy +48 at step 25) |
| K2 core-7 down > 1.5 | not tripped (+0.13) |
| K3 pre-flight memory | not tripped (all weights trained, 15 GB) |

## What it means

- Training the reading layer on its own far reads works for what the reads already open: far literal recall 68 → 86 %,
  a far name copied whole 10 → 67 %, scaffolded far chains 5 → 63 % (2 links) and 0 → 50 % (3 links). The gain
  carries past the training lengths: planted numbers at 4M tokens (four times the longest training document) 50 → 54
  of 56.
- Other words barely moved (far 0.4 → 8.3 %): when the question's words differ from the text's, the read does not
  open the block, and the next-token loss on the answer gives the block scores little push toward it. E42d adds that
  signal (a retrieval loss on the block scores).
- Own-written chains fail on the step choice, not on retrieval: with the right number of steps the model is right
  52 – 68 % far back. It cannot tell that a link is absent and makes one up, the same failure as a made-up answer to
  a missing fact. E42d's located quotes would flag every made-up link (the sentence is not in the text), and its
  "not in the text" rows train the stop.
- Lists and counts nearby rose from near zero to 38.8 % and 25.8 % but stay below the marks; far back they stay near
  the guessing floor (several values 3.8 %; count 14.6 % against 10.0 % with the fact removed).
- The cost is plain language modelling at long context: ≈ 1 – 2 % more bits per byte, more at 127k than at 4k, so
  the gain from long context halves; GSM8K −2.8. A quarter of the windows as plain text, at loss weight 0.25, did not
  hold the long-context language model. E42d measures its no-harm against E42c, so these losses carry into it unless
  its plain share or weight goes up, or a pull toward the base model on plain text is added.
