---
language:
  - en
license: apache-2.0
pipeline_tag: text-generation
library_name: transformers
tags:
  - mrcogito
  - meridian21
  - custom_code
  - concept-tree
  - size-490m
  - budget-126.9bt
  - long-context
  - base-model
  - research
  - pytorch
  - e42                        # internal experiment code (secondary label)
datasets:
  - nvidia/Nemotron-CC-v2
  - nvidia/Nemotron-CC-Math-v1
  - nvidia/Nemotron-Pretraining-Specialized-v1
  - nvidia/Nemotron-Pretraining-Specialized-v1.1
  - HuggingFaceTB/dclm-edu
  - HuggingFaceFW/fineweb-edu
  - common-pile/stackv2_edu_filtered
  - nvidia/OpenMathReasoning
  - open-thoughts/OpenThoughts3-1.2M
  - nvidia/Llama-Nemotron-Post-Training-Dataset
  - nvidia/Nemotron-Post-Training-Dataset-v1
  - allenai/dolmino-mix-1124
  - allenai/dolma3.5_pool
  - PleIAs/SYNTH
  - nvidia/OpenMathInstruct-2
  - nvidia/OpenCodeInstruct
  - hkust-nlp/CodeIO-PyEdu-Reasoning
  - HuggingFaceTB/issues-kaggle-notebooks
  - nvidia/Nemotron-SFT-Agentic-v4
  - nvidia/Nemotron-SFT-Agentic-v2
  - nvidia/Nemotron-Agentic-v1
  - Agent-Ark/Toucan-1.5M
  - nvidia/When2Call
  - nvidia/Open-SWE-Traces
  - nvidia/Nemotron-SWE-v1
  - nvidia/SWE-Hero-openhands-trajectories
  - nebius/SWE-rebench-openhands-trajectories
  - allenai/dolma3_longmino_pool
  - common-pile/project_gutenberg_filtered
  - common-pile/arxiv_papers_filtered
  - common-pile/doab_filtered
  - common-pile/usgpo_filtered
  - common-pile/uk_hansard_filtered
model-index:
  - name: concept-tree-490m-126.9bt
    results:
      - task: {type: text-generation, name: School maths (GSM8K, 8-shot)}
        dataset: {type: gsm8k, name: GSM8K}
        metrics: [{type: exact_match, value: 42.2, name: exact match, strict (%)}]
      - task: {type: text-generation, name: Finding facts in long text (RULER, 5 needle tasks, 32k tokens)}
        dataset: {type: ruler, name: RULER}
        metrics: [{type: accuracy, value: 90.2, name: share of expected answers found (%)}]
      - task: {type: text-generation, name: Language modelling (WikiText-2)}
        dataset: {type: wikitext, name: WikiText-2}
        metrics: [{type: perplexity, value: 1.789, name: byte perplexity (lower is better)}]
---

# concept-tree-490m-126.9bt: a 0.5B base model that reads a planted number ten million tokens back

**`Meridian21Lab/concept-tree-490m-126.9bt`** · [Project page](https://ai.ksopyla.com/projects/concept-reasoning/) ·
[Code](https://github.com/ksopyla/MrCogito/tree/dcb0d9be) · [Evaluation details](EVALUATION.md) ·
The 140M model of the same design: [concept-tree-140m-66.1bt](https://huggingface.co/Meridian21Lab/concept-tree-140m-66.1bt)

A 489.8M-parameter English base language model, trained from scratch on 126.9B tokens of public data. It reads
every earlier part of a document through a **tree of summaries**, our own design: each 512-token block is filed into
64 groups of tokens with similar meaning, the groups are summarised again at every level above (4k, 32k and 256k
tokens), and for every next word the model walks the tree from the top, follows the branches that matter, reads the
rest as one summary each and opens the best-matching earlier tokens word for word. The tree adds no weights.
It is a public model of [MrCogito](https://ai.ksopyla.com/projects/concept-reasoning/), a project building models that
compress long text into concepts and reason over them, aiming at about 10M tokens of context. A research release:
base model, one training seed, not instruction-tuned.

**What is new against [concept-tree-140m-66.1bt](https://huggingface.co/Meridian21Lab/concept-tree-140m-66.1bt):** 3.5× the parameters,
1.9× the tokens, other data (more maths, code and worked reasoning), and two parts trained in from the first step:
the **carry** (each later pass of the looped reading layer also reads the places earlier passes opened; a test-time
switch on the 140M model) and a **thinking loop** (the upper 8 layers run T times with shared weights, T drawn from
1–3 in training, 2 by default). Past its 256k-token training rows one test-time change remains, the length scale (How
to use). The data differ, so comparisons with the 140M model are not controlled: against it, the seven standard tests
+9.3 points, GSM8K 1.0 → 42.2 %, WikiText 0.082 bits per byte better, RULER +0.10–0.14, long documents better; grammar level.

## Highlights

- **Reads a planted number to ten million tokens.** A 7-digit number hidden in 512k–10M tokens of non-repeating
  text: **every digit at 512k, 1M and 2M**, **50 of 56 at 4M** and **24 of 28 at 10M**, 40 times its longest training
  row, with one test-time switch (the length scale). concept-tree-140m-66.1bt reads as far with a second switch (its
  carry); Qwen3.5-0.8B-Base (its last 262k tokens) finds 6 of 56 digits at 2M, Olmicro-810M (the whole text, with a
  test-time length scale) 5.
- **Finds facts at 32k tokens.** RULER's five needle tasks at 32k: **0.902**, ahead of Qwen3-0.6B-Base (0.856, at
  its 32k window, 284× our training text) and concept-tree-140m-66.1bt (0.776); Qwen3.5-0.8B-Base 0.956. On one key
  among many alike, 0.98 (Qwen3-0.6B-Base 0.75, Qwen3.5-0.8B-Base 0.94).
- **School maths from 127B tokens.** GSM8K 8-shot **42.2 %**, above every reference under 1B parameters except
  Qwen3-0.6B-Base (55.3 %, 36T tokens, 284× ours): Olmicro-810M 40.8 % (1.6T; standard error ±1.4),
  Qwen2.5-0.5B 36.8 % (18T), Qwen3.5-0.8B-Base 36.4 %, Olmicro-450M 28.8 % (954B), SmolLM2-360M 4.2 % (4T); 42.0 %
  on the 1,264 problems not found in our data sources. MATH-500 **19.4 %**, 15.7 % on the 382 problems not found in
  them (footnote ⁴); Qwen2.5-0.5B 16.6 %, Olmicro-810M 16.4 %, Qwen3.5-0.8B-Base 21.4 %, Qwen3-0.6B-Base 30.6 %.
- **Science with a passage at the references' level.** SciQ **93.1 %** by length-normalised accuracy, the highest in
  the table (86.7–92.8 % under 1B, SmolLM3-3B 92.1 %; standard error ±0.8); by plain accuracy 93.0 % (90.8–95.3 %).
- **Long documents.** On the last pages of 55 held-out 64k-token documents it needs **0.753 bits per byte** (lower
  is better; scale below): 0.023 better than concept-tree-140m-66.1bt (on 91 % of the documents) and Granite 4.0
  350M (0.776), 0.052 better than Gemma 3 270M; Qwen3-0.6B-Base (0.732, its 32k window) and Qwen3.5-0.8B-Base
  (0.711) lead.
- **One line to load** (`trust_remote_code=True`), matching our evaluation code (WikiText 0.839218 against 0.839199
  bits per byte); every training source is a public Hugging Face dataset, every number has its raw file here.

<p align="center"><img src="figures/far_read.png" width="760" alt="Digits of a planted number right against the length of the text, 512k to 10M tokens. This model stays at 100 % to 2M, 89 % at 4M and 86 % at 10M; concept-tree-140m-66.1bt with its carry switched on 98–100 % to 2M, 86 % at 4M and 89 % at 10M; Qwen3.5-0.8B-Base falls from 55 % at 512k to 11 % at 2M; Olmicro-810M with a test-time length scale stays near 30 % to 1M and falls to 11 % at 4M; Qwen3-0.6B-Base falls past its 32k window."></p>

*Digits of the planted number found, by length (8 texts per length, 4 at 10M); method under Finding facts far back.*

## Results at a glance

One harness, run by us ([dates and machines](EVALUATION.md#harness-and-settings)): EleutherAI's lm-evaluation-harness
0.4.11, each model in bf16, all test items unless a count is given. Sizes are parameters; training tokens as each card
states them. Accuracy in %, higher is better; best under 1B in **bold** (SmolLM3-3B is the upper reference); "—" = not
measured or past the model's reach.

| Test | Guessing | **this model** · 0.49B · 127B | concept-tree-140m-66.1bt · 0.14B · 66B | SmolLM2-360M · 0.36B · 4T | Olmicro-450M · 0.45B · 954B | Qwen2.5-0.5B · 0.49B · 18T | Qwen3-0.6B-Base · 0.60B · 36T | Qwen3.5-0.8B-Base · 0.75B · ¹ | Olmicro-810M · 0.81B · 1.6T | SmolLM3-3B · 3.1B · 11.2T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Standard tests, 0-shot** | | | | | | | | | | |
| Science quiz (ARC-Easy) ² | 25 | 61.2 | 48.2 | 68.3 | 64.0 | 58.3 | 58.0 | 67.5 | **71.6** | 76.9 |
| Hard science quiz (ARC-Challenge) ² | 25 | 32.7 | 28.3 | 38.3 | 34.0 | 32.2 | 38.1 | **40.4** | **40.4** | 51.8 |
| Sensible continuation (HellaSwag) ² | 25 | 46.0 | 36.1 | 56.4 | 49.2 | 52.1 | 53.7 | 54.9 | **57.7** | 75.2 |
| Physical common sense (PIQA) ² | 50 | 67.3 | 64.9 | **72.0** | 69.2 | 69.6 | 70.0 | 71.5 | 71.9 | 78.8 |
| Science with a passage (SciQ) ² | 25 | **93.1** | 72.2 | 86.7 | 92.4 | 90.4 | 91.5 | 92.0 | 92.8 | 92.1 |
| Last word of a passage (LAMBADA) | ≈0 | 46.1 | 36.4 | 53.3 | 47.6 | 51.8 | 53.7 | 50.8 | **56.2** | 69.8 |
| Pronoun resolution (WinoGrande) | 50 | 55.8 | 50.8 | 58.8 | 55.6 | 56.8 | 58.6 | **60.1** | 59.7 | 67.9 |
| **Mean of the 7 tasks above** | 28.6 | 57.46 | 48.13 | 61.96 | 58.85 | 58.75 | 60.50 | 62.46 | **64.33** | 73.19 |
| Grammar (BLiMP, 67 sets) | 50 | 80.28 | 80.47 | 81.63 | 83.23 | 82.43 | 82.06 | 81.22 | **84.86** | 81.38 ⁹ |
| Wikipedia text (WikiText-2), bits per byte ↓ | — | 0.839 | 0.921 | 0.766 | 0.794 | 0.803 | 0.789 | 0.797 | **0.747** | 0.632 |
| Yes/no questions on a passage (BoolQ) | 50 | 59.8 | 52.8 | — | — | — | **69.5** | — | — | — |
| **Knowledge and reasoning, few-shot** | | | | | | | | | | |
| Knowledge, 57 subjects (MMLU, 5-shot) | 25 | 29.1 | 25.8 | 25.2 | 41.6 | 47.5 | **52.5** | 48.3 | 48.9 | 61.5 |
| Harder knowledge (MMLU-Pro, 5-shot, 280 items) ³ | 11.1 | 12.5 | 11.1 | 12.1 | 13.9 | 13.6 | **23.2** | **23.2** | 18.6 | 32.5 |
| BIG-Bench Hard, step by step (3-shot, 540 items) ³ | 26.1 | 27.4 | 20.6 | 27.2 | 29.6 | 28.1 | 42.0 | **45.0** | 32.0 | 56.5 |
| Trivia, closed book (TriviaQA, 5-shot, 3,000 items) | 0 | 13.0 | 7.2 | 26.5 | 17.4 | 18.7 | 19.7 | 19.6 | **28.7** | 56.2 |
| **Maths and code, generation** | | | | | | | | | | |
| School maths (GSM8K, 8-shot) | 0 | 42.2 | 1.0 | 4.2 | 28.8 | 36.8 | **55.3** | 36.4 | 40.8 | 67.7 |
| Competition maths (MATH-500, 4-shot) ⁴ | 0 | 19.4 | 3.4 | 4.8 | 12.2 | 16.6 | **30.6** | 21.4 | 16.4 | 37.6 |
| Python from a description (MBPP, 3-shot) | 0 | 21.6 | 1.2 | 19.2 | 20.4 | 29.4 | **39.4** | 24.8 | 26.2 | 50.4 |
| Python from a docstring (HumanEval): stock prompt / no final newline ⁵ | 0 | 4.9 / 23.8 | 0.0 / — | 0.0 / 12.2 | 16.5 / 8.5 | 28.7 / 2.4 | **28.7 / 29.9** | 21.3 / 21.3 | 17.7 / 9.8 | 36.6 / 22.6 |
| Predict a program's output (CRUXEval-O) | ≈0 | 23.0 | — | 19.5 | 19.5 | 21.8 | **26.5** | 25.2 | 21.8 | 35.2 |
| **Tool calls** | | | | | | | | | | |
| Write the right function call (BFCL simple) ⁶ | 0 | 0.25 | — | 61.0 | 49.8 | 42.0 | 79.0 | **81.0** | 41.0 | 87.2 |
| Call a tool, ask, or decline (When2Call) ⁷ | ≈36 | 68.1 | — | 40.2 | — | — | 36.0 | — | — | — |
| **Long context** | | | | | | | | | | |
| RULER at 32k, the 5 needle tasks (0–1) | ≈0 | 0.902 | 0.776 | — | — | — | 0.856 | **0.956** | — | — |
| RULER, all 13 tasks, at 16k / 32k (0–1) | ≈0 | 0.623 / 0.611 | 0.489 / 0.468 | — | — | — | 0.679 / 0.597 | **0.790 / 0.766** | — | — |
| Long documents, bits per byte ↓ (most context read) | — | 0.753 (61k) | 0.776 (61k) | — | — | — | 0.732 (32k) | **0.711** (61k) | — | — |
| A planted number at 1M tokens, digits right of 56 ⁸ | ≈6 | **56** | 55 | — | — | — | 1 | 15 | 18 | — |
| A planted number at 4M tokens, digits right of 56 ⁸ | ≈6 | **50** | 48 | — | — | — | — | — | 6 | — |

¹ Qwen3.5-0.8B-Base's card states no token count. ² Length-normalised accuracy (`acc_norm`); plain accuracy, which
the 140M cards print and which reorders ARC-Easy and SciQ, in [EVALUATION.md](EVALUATION.md#standard-benchmarks). ³
20 questions per subject or task. ⁴ Scored with math_verify. 118 of the 500 problems appear in our data sources: this
model scores 15.7 % on the 382 others, 23.5 % on the 68 in sources it read and 42.0 % on the 50 found only in a source
filtered out of its training, so the found problems are mostly easier ones ([test-set overlap](EVALUATION.md#test-set-overlap)). ⁵ SmolLM2's tokenizer (this model's and
SmolLM2-360M's) merges the stock prompt's final newline with the next indent, which breaks replies; dropping it costs
others points. ⁶ 400 questions, the call parsed and matched field by field; Qwen3-0.6B-Base and SmolLM2-360M rescored
with a parser that also reads calls whose tags the tokenizer dropped (Qwen3-0.6B-Base's stock parse: 7.0). ⁷ 3,652 multiple-choice items; this model trained on When2Call's training split
(0.02 % of the main stage, 0.15 % of the 16k stage), the others did not. ⁸ 8 texts; this model with the length scale,
concept-tree-140m-66.1bt with the scale and its carry, the Qwen models their last 32k or 262k tokens, Olmicro-810M
the whole text with a test-time length scale (1 at 1M without it). ⁹ With `<|begin_of_text|>` before each sentence, the start token its generation settings name; the harness's default for a tokenizer without one (end-of-text) gives 69.64 ([check](EVALUATION.md#standard-benchmarks)).

**What "bits per byte" means.** The bits a model needs, on average, to store each byte (about one character) of text
it has not seen, using its own predictions: 0 would be perfect prediction, 8 is plain text with no prediction, lower is
better; there is no 0-to-1 scale. On the long-document pages below gzip needs 2.49, xz 1.97 and bzip2 1.77; this model
0.753, under a tenth of the pages' size. Counting bytes, not tokens, lets models with different tokenizers compare.

<p align="center"><img src="figures/radar.png" width="560" alt="Radar chart of six standard benchmarks for this model, Qwen3-0.6B-Base and Qwen3.5-0.8B-Base. This model is furthest out on SciQ, between the two Qwen models on ARC-Easy, close on grammar and WikiText, inside both on HellaSwag and ARC-Challenge."></p>

*Six standard benchmarks against the two same-size references; each axis as a share of the best of the three.*

## Long documents

<p align="center"><img src="figures/long_docs.png" width="860" alt="Bits per byte on the last pages of 55 held-out 64k-token documents against the context each model is given. This model improves steadily up to 61k tokens and ends at 0.753, ahead of concept-tree-140m-66.1bt, Granite 4.0 350M, Gemma 3 270M, SmolLM2-135M and LFM2.5-350M; Qwen3-0.6B-Base and Qwen3.5-0.8B-Base are ahead."></p>

The last ≈16 KB of 55 held-out 64k-token documents (books, arXiv papers, open-access books, US government and UK
parliamentary text), the context before it cut to the budget on the x-axis; our models trained on other documents of
these sources, the others may have seen these. Table with intervals: [EVALUATION.md](EVALUATION.md#long-documents).

- **Ahead of every model up to 350M parameters:** concept-tree-140m-66.1bt and Granite 4.0 350M by 0.023 bits per
  byte (better on 91 % and 73 % of the documents), Gemma 3 270M by 0.052, SmolLM2-135M by 0.080.
- **It reads the content:** with another document's far past (its own last 4k tokens kept) it scores 0.786, worse
  than the real past on 98 % of the documents. Switching the far read off costs 0.25 nats per token at 64k; the
  summaries alone keep 46 % of what the far past is worth (the 140M model 58 %).

## Finding facts far back

RULER's number needle planted in held-out books, papers and reports joined to the asked length, no filler repeated;
scored teacher-forced (the best guess at each of the 7 digits, given the right ones before it). Past 256k this model
reads window by window with every earlier token still readable. More rows: [EVALUATION.md](EVALUATION.md#planted-numbers-to-10m-tokens).

| Digits right (whole number right) | 512k | 1M | 2M | 4M | 10M |
|---|---:|---:|---:|---:|---:|
| | of 56 (8) | of 56 (8) | of 56 (8) | of 56 (8) | of 28 (4) |
| **this model** (length scale) | **56 (7)** | **56 (8)** | **56 (8)** | **50 (5)** | 24 (2) |
| concept-tree-140m-66.1bt, length scale and carry | 56 (8) | 55 (7) | 55 (7) | 48 (4) | **25 (2)** |
| Olmicro-810M, whole text, test-time length scale | 17 (1) | 18 (1) | 5 (0) | 6 (0) | — |
| Qwen3.5-0.8B-Base, its last 262k | 31 (3) | 15 (2) | 6 (0) | — | — |
| Qwen3-0.6B-Base, its last 32k | 12 (0) | 1 (0) | 0 (0) | — | — |

- **10M:** 4, 6, 7 and 7 of 7 digits from the earliest quarter to the latest; the two farthest numbers (≈9.2M and
  ≈6.6M tokens before the question) are not given whole. At 512k one reply began with a colon (all 56 digits right).
- **Cost:** a 4M text ≈63 minutes and 20.3 GB on one RTX 3090; 10M ≈6.1 hours and 43.0 GB on one 48 GB NVIDIA L40S.

**RULER**, all 13 tasks (not zero-shot for our models: similar lookups in training), 4k → 8k → 16k → 32k: **0.711 →
0.671 → 0.623 → 0.611**, a loss of 0.10 like Qwen3.5-0.8B-Base's (0.868 → 0.766); Qwen3-0.6B-Base loses 0.24 (0.835 →
0.597). Chains of variables stay near zero (≤ 0.05 against 0.61–0.92; [per task](EVALUATION.md#ruler)).

## Data efficiency

<p align="center"><img src="figures/data_eff.png" width="860" alt="Two panels, score against training tokens on a log scale. GSM8K: this model at 127B tokens and 42 %, above Olmicro-450M, Olmicro-810M, Qwen2.5-0.5B and SmolLM2-360M, which trained on 7–140 times more tokens; below Qwen3-0.6B-Base and SmolLM3-3B. Seven standard tasks: this model at 57.5 %, 1–1.5 points below Olmicro-450M and Qwen2.5-0.5B, 4.5 below SmolLM2-360M, below Qwen3-0.6B-Base, Olmicro-810M and SmolLM3-3B."></p>

**School maths:** 42.2 % from 127B tokens, above models trained on 7.5× (Olmicro-450M), 13× (Olmicro-810M), 32×
(SmolLM2-360M) and 140× (Qwen2.5-0.5B) more text. **Seven standard tests:** 1.3–1.4 points below Olmicro-450M and
Qwen2.5-0.5B, 4.5 points below SmolLM2-360M (4T). **The confound:** architecture and data are not separated (≈30 % of
the main stage is maths and worked solutions).

## What its text looks like

Seed 0, not picked (temperature 0.7, top-p 0.9, repetition penalty 1.1); prompt in bold, unedited, cut at a sentence end (…).

> **The capital of France is** Paris. It is the most important city in Europe, with the population of 4,138,740.
> It is located on the right bank of the Seine River. The capital is one of the most famous cities in the world. …
>
> **In 1905, Albert Einstein published** his theory of relativity, which was later known as the theory of special
> relativity. This theory shows that the speed of light is constant and independent of the speed of the observer. …

Fluent English; the first reply invents a population and puts Paris on one bank of its river. Given `def fibonacci(n):`,
seed 0 writes a docstring and a correct recursive function, seeds 1 and 2 and beam search wrong code ([all samples](EVALUATION.md#text-samples)).

## How the tree of summaries works

Full attention rereads every page for every word, at a cost that grows with the square of the length; this model
reads a **book with a table of contents**, opening only the parts that matter and rereading the best-matching words.

```
 tokens ─► 4 local layers ─► [ tree-reading layer ─► 1 local layer ] × 4 ─► 24 local ─► [ 8 local ] × T ─► 2 local ─► next token
 local layers: the last 128 tokens, rotary positions · tree-reading layer: no positions, one softmax over the first
   4 tokens + the current and previous 512-token block + up to 512 opened earlier tokens + one summary per branch
   not followed + (the carry) the 64 best places earlier passes opened · the tree has no learned weights
```

## Training

| | |
|---|---|
| **Parameters** | 489,783,396 (input and output share one token table); 439.5M without the 49,152 × 1,024 table; the tree adds none |
| **Shape** | 40 layers of width 1,024 (SwiGLU 2,816); 16 query heads and one key/value head of 64; the reading layer and the layer after it looped 4 times; the upper 8 layers looped T times (T drawn from 1–3 in training, 2 at evaluation) |
| **Tokenizer** | SmolLM2's (`HuggingFaceTB/SmolLM2-135M`), 49,152 tokens; every document starts with `<\|endoftext\|>` |
| **Budget** | 126.85B tokens: trunk 80.0B at 4k-token rows → main stage 45.0B at 4k → long documents 1.20B at 16k, 0.40B at 64k, 0.25B at 256k |
| **Optimizer** | Muon for the weight matrices (peak 0.01), AdamW for the rest; main stage from a fresh optimizer, held at peak to 80 %, then down to a hundredth; long stages 0.001 down to a tenth; bf16; seed 42 |
| **Machine, time, cost** | 8 × NVIDIA H100 80 GB, rented in the cloud (one node, then two linked nodes); trunk 2026-12-20 to 12-23, main stage 25.9 h, long stages 5.4 h, finished 2026-12-27; ≈ $4,370 at the spot prices paid (≈ $4,880 for the 0.5B line with two cool-downs and a pilot not in this model); energy not measured |

| Stage | Tokens | What it reads (all public Hugging Face datasets; links, licences and [test-set filters](EVALUATION.md#test-set-overlap) in [EVALUATION.md](EVALUATION.md#training-procedure)) |
|---|---:|---|
| Trunk, 4k rows | 80.0B | Nemotron-CC v2 web 28 % and its QA rewrites 14 %, DCLM-Edu 11 %, FineWeb-Edu 8.5 %, educational code 7.7 %, Nemotron-CC-Math 6 %, Wikipedia rewrites, reading QA and maths textbooks 9.4 %, **worked reasoning 15 %** (OpenMathReasoning, OpenThoughts3, Nemotron post-training) |
| Main stage, 4k rows | 45.0B | **code 24 %**, web 22 %, **maths 20 %**, knowledge 10 %, question formats 9.5 % (Dolmino's Flan, StackExchange), worked reasoning 9.5 %, **agentic 5 %** (tool calls and coding-agent runs in one plain-text format) |
| Long, 16k → 64k → 256k | 1.85B | long documents 45 → 67 → 75 % (science PDFs, Gutenberg books, code repositories, arXiv, open-access books, US government documents, UK Hansard), constructed long tasks 6 → 10 → 0 %, short text of the main mix 46 → 24 → 25 %, first-call tool rows ≈2.7 % at 16k; two fifths of the rows read through the summaries alone |

## Scope and trade-offs

- **Base model, one training seed.** No instruction, preference or safety tuning; it makes things up; English and
  code; not for high-stakes or user-facing use.
- **Knowledge and multi-step answers** grow with tokens: MMLU 29.1 % (other references under 1B: 41.6–52.5 %,
  SmolLM2-360M 25.2 %), TriviaQA 13.0 % (17.4–28.7 %); BIG-Bench Hard (27.4 %) and MMLU-Pro (12.5 %) near guessing.
- **Tool calls:** it almost never writes a function call (BFCL simple 0.25 %), though it picks the right kind of reply
  on When2Call, whose format it trained on (5 % of the main stage was tool-calling and coding-agent text).
- **Inside the references' windows**, Qwen3-0.6B-Base and Qwen3.5-0.8B-Base read long documents 0.02–0.04 bits per
  byte better and follow chains of variables in RULER (0.74 and 0.68 against 0.02).
- **The far read:** at 128k the whole document scores the same as its last 61k (15 documents); at 10M the two
  farthest numbers are not given whole; 8 texts per length (4 at 10M), so a few digits are within chance.
- **The thinking loop** adds compute and, so far, no measured gain: on the 125B-token checkpoint before the long
  stages, GSM8K 45.6 / 44.8 / 44.9 % and MATH-500 17.4 / 17.2 / 17.2 % at T = 1 / 2 / 3.
- **Speed** and memory, measured on an earlier 86B-token checkpoint: [EVALUATION.md](EVALUATION.md#reading-speed-and-memory).

## What's next

- **The thinking loop:** train it with a signal that rewards the extra passes, or spend that compute on width.
- **Tool calls:** first-call rows at a real share of a stage, checked by BFCL before and after.
- **Training rows past 256k, aimed at 10M:** the two farthest numbers at 10M are the gap.
- **A longer trunk** for knowledge per token, and an index over the groups' keys so the cost per token stops growing.

## How to use

Needs `torch` and `transformers` (loaded from the Hub with 4.57.6 and 5.27.1); the modeling code ships in this
repository, so loading takes `trust_remote_code=True`. One CUDA GPU in bf16.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "Meridian21Lab/concept-tree-490m-126.9bt"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16,
                                             attn_backend="flex").to("cuda")

inputs = tok("The capital of France is", return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=40, do_sample=True, temperature=0.7, top_p=0.9,
                     repetition_penalty=1.1)
print(tok.decode(out[0], skip_special_tokens=True))

# scoring: mean next-token loss in nats per token
loss = model(**inputs, labels=inputs["input_ids"]).loss
```

- `generate` is 🤗 Transformers' own, over the model's cached decoder; a base model, not a chat model. Defaults: the
  thinking loop runs T = 2 (`think_loop_eval_rounds=1` or `3` in `from_pretrained` changes it), the carry is on.
- **Long documents:** `attn_backend="flex"` (PyTorch flex attention on CUDA) suits them; `sdpa`, the config's
  default, builds a dense mask and suits short inputs. To score a long document, pass `labels` and
  `logits_to_keep=1`: the loss is computed in chunks. For exact scores, avoid left padding (it moves block edges).
- **Past 256k tokens, the length scale:** there a query faces more and stronger candidates, so the reading layer's
  queries are multiplied by ln N / ln 262,144 for an N-token text (×1.11 at 1M, ×1.30 at 10M); a test-time change of
  the loaded model (reload it to undo):

  ```python
  import math
  n = 1_048_576                                   # tokens in the text to read
  reader = model.layers[model.config.global_layer_index].attn
  with torch.no_grad():
      reader.q_norm.weight.mul_(max(1.0, math.log(n) / math.log(262144)))
  ```

  Our numbers past 256k used the streamed read of `scripts/e41_long_needle.py`, which applies the same scale.
- `modeling_perceiver_ar.py` is generated from, and holds only, MrCogito code ([`dcb0d9be`](https://github.com/ksopyla/MrCogito/tree/dcb0d9be)).

## Citation

```bibtex
@misc{sopyla2026concepttree490m,
  author       = {Sopyła, Krzysztof},
  title        = {concept-tree-490m-126.9bt: a 0.5B base language model that reads long documents through a tree of summaries},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/Meridian21Lab/concept-tree-490m-126.9bt}},
  note         = {Meridian21 Lab, MrCogito project. Code: \url{https://github.com/ksopyla/MrCogito}}
}

@online{sopyla2026mrcogito,
  author  = {Sopyła, Krzysztof},
  title   = {MrCogito: Concept Reasoning Model},
  year    = {2026},
  url     = {https://ai.ksopyla.com/projects/concept-reasoning/},
  urldate = {2026-12-28}
}
```

## Licence

Weights, card and code: **Apache License 2.0** (`LICENSE`). The training data are public Hub datasets under their own
licences, NVIDIA's terms for Nemotron-CC-v2 and Nemotron-CC-Math-v1 among them ([list](EVALUATION.md#training-procedure)).

## Changelog and contact

- 2026-12-28: private draft (weights, modeling code, card, evaluation page, raw results, figures).

Krzysztof Sopyła · [ai.ksopyla.com](https://ai.ksopyla.com) · [Meridian21 Lab](https://huggingface.co/Meridian21Lab) · questions and errors: open a discussion on this page.
