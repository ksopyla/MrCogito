# concept-tree-490m-126.9bt: evaluation details

The method and the full tables behind the [model card](README.md). Every number here has its raw file in this
repository (`eval_results/`, `long_context/`, `ruler/`, `far_read/`, `samples/`, `references/`), and
`figures/make_figures.py` draws the card's figures from those files. This model's files are named `this_model_*`
(or carry no prefix in `long_context/` and `ruler/`); concept-tree-140m-66.1bt's carry `ct66_`;
full-attention-140m-11.5bt's `fa_`; the reference models' `ref_` or sit in `references/`.

## Contents
1. [All results in one table](#all-results-in-one-table)
2. [Harness and settings](#harness-and-settings)
3. [Loading with from_pretrained](#loading-with-from_pretrained)
4. [Standard benchmarks](#standard-benchmarks)
5. [Knowledge, maths and code](#knowledge-maths-and-code)
6. [What the long stages changed](#what-the-long-stages-changed)
7. [The thinking loop](#the-thinking-loop)
8. [Tool calls](#tool-calls)
9. [Test-set overlap](#test-set-overlap)
10. [Long documents](#long-documents)
11. [Our own long-context tests](#our-own-long-context-tests)
12. [RULER](#ruler)
13. [Planted numbers to 10M tokens](#planted-numbers-to-10m-tokens)
14. [Reading speed and memory](#reading-speed-and-memory)
15. [Text samples](#text-samples)
16. [Reference models](#reference-models)
17. [What we have not measured](#what-we-have-not-measured)
18. [Training procedure](#training-procedure)
19. [Reproducibility](#reproducibility)

## All results in one table

One harness, run by us ([dates and machines](#harness-and-settings)): EleutherAI's lm-evaluation-harness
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
the 140M cards print and which reorders ARC-Easy and SciQ, in [below](#standard-benchmarks). ³
20 questions per subject or task. ⁴ Scored with math_verify. 118 of the 500 problems appear in our data sources: this
model scores 15.7 % on the 382 others, 23.5 % on the 68 in sources it read and 42.0 % on the 50 found only in a source
filtered out of its training, so the found problems are mostly easier ones ([test-set overlap](#test-set-overlap)). ⁵ SmolLM2's tokenizer (this model's and
SmolLM2-360M's) merges the stock prompt's final newline with the next indent, which breaks replies; dropping it costs
others points. ⁶ 400 questions, the call parsed and matched field by field; Qwen3-0.6B-Base and SmolLM2-360M rescored
with a parser that also reads calls whose tags the tokenizer dropped (Qwen3-0.6B-Base's stock parse: 7.0). ⁷ 3,652 multiple-choice items; this model trained on When2Call's training split
(0.02 % of the main stage, 0.15 % of the 16k stage), the others did not. ⁸ 8 texts; this model with the length scale,
concept-tree-140m-66.1bt with the scale and its carry, the Qwen models their last 32k or 262k tokens, Olmicro-810M
the whole text with a test-time length scale (1 at 1M without it). ⁹ With `<|begin_of_text|>` before each sentence, the start token its generation settings name; the harness's default for a tokenizer without one (end-of-text) gives 69.64 ([check](#standard-benchmarks)).

**What "bits per byte" means.** The bits a model needs, on average, to store each byte (about one character) of text
it has not seen, using its own predictions: 0 would be perfect prediction, 8 is plain text with no prediction, lower is
better; there is no 0-to-1 scale. On the long-document pages below gzip needs 2.49, xz 1.97 and bzip2 1.77; this model
0.753, under a tenth of the pages' size. Counting bytes, not tokens, lets models with different tokenizers compare.

<p align="center"><img src="figures/radar.png" width="560" alt="Radar chart of six standard benchmarks for this model, Qwen3-0.6B-Base and Qwen3.5-0.8B-Base. This model is furthest out on SciQ, between the two Qwen models on ARC-Easy, close on grammar and WikiText, inside both on HellaSwag and ARC-Challenge."></p>

*Six standard benchmarks against the two same-size references; each axis as a share of the best of the three.*

**Against concept-tree-140m-66.1bt.** 3.5× the parameters,
1.9× the tokens, other data (more maths, code and worked reasoning), and two parts trained in from the first step:
the **carry** (each later pass of the looped reading layer also reads the places earlier passes opened; a test-time
switch on the 140M model) and a **thinking loop** (the upper 8 layers run T times with shared weights, T drawn from
1–3 in training, 2 by default). Past its 256k-token training rows one test-time change remains, the length scale ([loading](#loading-with-from_pretrained)). The data differ, so comparisons with the 140M model are not controlled: against it, the seven standard tests
+9.3 points, GSM8K 1.0 → 42.2 %, WikiText 0.082 bits per byte better, RULER +0.10–0.14, long documents better; grammar level.

**Score per training token.**

<p align="center"><img src="figures/data_eff.png" width="860" alt="Two panels, score against training tokens on a log scale. GSM8K: this model at 127B tokens and 42 %, above Olmicro-450M, Olmicro-810M, Qwen2.5-0.5B and SmolLM2-360M, which trained on 7–140 times more tokens; below Qwen3-0.6B-Base and SmolLM3-3B. Seven standard tasks: this model at 57.5 %, 1–1.5 points below Olmicro-450M and Qwen2.5-0.5B, 4.5 below SmolLM2-360M, below Qwen3-0.6B-Base, Olmicro-810M and SmolLM3-3B."></p>

**School maths:** 42.2 % from 127B tokens, above models trained on 7.5× (Olmicro-450M), 13× (Olmicro-810M), 32×
(SmolLM2-360M) and 140× (Qwen2.5-0.5B) more text. **Seven standard tests:** 1.3–1.4 points below Olmicro-450M and
Qwen2.5-0.5B, 4.5 points below SmolLM2-360M (4T). **The confound:** architecture and data are not separated (≈30 % of
the main stage is maths and worked solutions).

**Scope and trade-offs.**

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
- **Speed:** the released weights read 2M tokens in 117 s and 8M in 713 s on one 48 GB card; an earlier 86B-token checkpoint read them in 91 s and 437 s ([below](#reading-speed-and-memory)).

## Harness and settings

- **Machine:** one NVIDIA RTX 3090 (24 GB) per job for every test of this model, 2026-12-27 03:57 UTC to
  2026-12-28 23:14 UTC (benchmarks, long documents, RULER 4k to 32k, planted numbers to 4M, samples); the 10M planted numbers
  on four 48 GB NVIDIA L40S cards, one text each. Reference models: RTX 3090 and L40S cards, 2026-11-18 to 2026-12-28
  (dates per model under [Reference models](#reference-models)).
- **Harness:** EleutherAI lm-evaluation-harness 0.4.11, bf16 for every model (each was trained in bf16). This model
  through our adapter (`evaluation/lm_eval_perceiver_ar.py`), and its board tests again through the stock `hf` model
  (next section); the references through the stock `hf` model.
- **Standard tests:** 0-shot, all items, max length 2,048. The card prints length-normalised accuracy (`acc_norm`)
  for ARC-Easy, ARC-Challenge, HellaSwag, PIQA and SciQ and plain accuracy for LAMBADA and WinoGrande, the
  convention of our comparison store; the 140M cards printed plain accuracy for every task. Both are below.
- **Generation tests:** each task's own answer length (never a hand-set cap), greedy, harness seed 1234; every reply
  saved (`eval_results/tier/*_replies.jsonl`). No prompt was cut.
- **Start of each input:** the way each model's tokenizer starts a text; ours starts with `<|endoftext|>`, as every
  training document did.
- **The read under test** is the model's own: the tree walked top down (64 nodes followed per level, fan 8), 512
  earlier tokens opened from the best groups, the carry on (64 places), the thinking loop at T = 2. Past 256k tokens,
  and only there, the length scale is added; each table says so.

## Loading with from_pretrained

The release folder was exported from commit [`dcb0d9be`](https://github.com/ksopyla/MrCogito/tree/dcb0d9be)
and its board tests rerun through lm-eval's stock `hf` model on an export of the same weights from
[`c2d2da22`](https://github.com/ksopyla/MrCogito/tree/c2d2da22) (2026-12-29; the commits in between change only the
experiment log), loading the folder with `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`
(`eval_results/this_model_board_hf.json`):

| Test | our evaluation code | stock `hf` loader |
|---|---:|---:|
| WikiText-2 bits per byte | 0.839218 | 0.839199 |
| WikiText-2 byte perplexity | 1.78908 | 1.78906 |
| WikiText-2 word perplexity | 22.4349 | 22.4334 |
| BLiMP (67 sets) | 80.2821 | 80.2821 |
| ARC-Easy acc / acc_norm | 63.0892 / 61.1532 | 63.0892 / 61.1532 |

The Hub smoke test (the model loaded from its Hub id in a clean environment) passed on Transformers 4.57.6 and
5.27.1; its record is `hub_smoke_test.json`.

**Using it** (the card's quick start shows loading, sampling and the length scale):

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

## Standard benchmarks

0-shot, all items (`eval_results/this_model_core7.json`, `eval_results/ct66_core7.json`,
`eval_results/ref_qwen3_06b_core7.json`, `eval_results/ref_qwen35_08b_core7.json`, `references/core7/*.json`).
Standard error of this model's scores: ARC-Easy 1.0, ARC-Challenge 1.4, HellaSwag 0.5, PIQA 1.1, SciQ 0.8,
LAMBADA 0.7, WinoGrande 1.4 points.

| Task | metric | **this model** | concept-tree-140m-66.1bt | SmolLM2-360M | Olmicro-450M | Qwen2.5-0.5B | Qwen3-0.6B-Base | Qwen3.5-0.8B-Base | Olmicro-810M | SmolLM3-3B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ARC-Easy | acc_norm | 61.2 | 48.2 | 68.3 | 64.0 | 58.3 | 58.0 | 67.5 | 71.6 | 76.9 |
| ARC-Easy | acc | 63.3 | 53.7 | 70.2 | 66.7 | 64.5 | 65.2 | 70.6 | 73.4 | 78.4 |
| ARC-Challenge | acc_norm | 32.7 | 28.3 | 38.3 | 34.0 | 32.2 | 38.1 | 40.4 | 40.4 | 51.8 |
| ARC-Challenge | acc | 30.6 | 24.2 | 36.2 | 30.7 | 29.4 | 33.4 | 38.3 | 37.0 | 49.1 |
| HellaSwag | acc_norm | 46.0 | 36.1 | 56.4 | 49.2 | 52.1 | 53.7 | 54.9 | 57.7 | 75.2 |
| HellaSwag | acc | 36.5 | 31.8 | 43.1 | 38.4 | 40.5 | 41.1 | 41.9 | 43.7 | 56.3 |
| PIQA | acc_norm | 67.3 | 64.9 | 72.0 | 69.2 | 69.6 | 70.0 | 71.5 | 71.9 | 78.8 |
| PIQA | acc | 67.0 | 64.0 | 72.3 | 69.9 | 70.4 | 70.0 | 70.1 | 71.9 | 77.9 |
| SciQ | acc_norm | 93.1 | 72.2 | 86.7 | 92.4 | 90.4 | 91.5 | 92.0 | 92.8 | 92.1 |
| SciQ | acc | 93.0 | 81.6 | 90.8 | 93.4 | 92.9 | 93.3 | 94.5 | 94.3 | 95.3 |
| LAMBADA (OpenAI) | acc | 46.1 | 36.4 | 53.3 | 47.6 | 51.8 | 53.7 | 50.8 | 56.2 | 69.8 |
| LAMBADA perplexity ↓ | | 16.23 | 33.66 | 9.38 | 12.38 | 10.57 | 9.59 | 11.66 | 7.72 | 3.99 |
| WinoGrande | acc | 55.8 | 50.8 | 58.8 | 55.6 | 56.8 | 58.6 | 60.1 | 59.7 | 67.9 |
| **Mean of 7** | the card's (acc_norm where given) | 57.46 | 48.13 | 61.96 | 58.85 | 58.75 | 60.50 | 62.46 | 64.33 | 73.19 |
| **Mean of 7** | plain accuracy | 56.05 | 48.94 | 60.67 | 57.48 | 58.05 | 59.31 | 60.90 | 62.32 | 70.66 |

- **The metric matters for two highlights.** By `acc_norm` this model leads SciQ (93.1) and is ahead of Qwen2.5-0.5B
  and Qwen3-0.6B-Base on ARC-Easy; by plain accuracy its SciQ (93.0) is below every reference but Qwen2.5-0.5B (92.9)
  and SmolLM2-360M (90.8), and its ARC-Easy (63.3) below them all. The card says so beside the SciQ figure.
- **SmolLM2-360M** (`references/core7/smollm2-360m_core7.json`, 2026-12-28) leads the models under 1B on PIQA (72.0)
  and is 4.50 points above this model on the card's mean of 7 (61.96 against 57.46), from 32× the training tokens.

**Board tests** (`eval_results/*_board.json`; max length 2,048):

| Test | **this model** | concept-tree-140m-66.1bt | SmolLM2-360M | Olmicro-450M | Qwen2.5-0.5B | Qwen3-0.6B-Base | Qwen3.5-0.8B-Base | Olmicro-810M | SmolLM3-3B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BLiMP, 67 sets (acc) | 80.28 | 80.47 | 81.63 | 83.23 | 82.43 | 82.06 | 81.22 | 84.86 | 81.38 (69.64) |
| WikiText-2 bits per byte ↓ | 0.839 | 0.921 | 0.766 | 0.794 | 0.803 | 0.789 | 0.797 | 0.747 | 0.632 |
| WikiText-2 word perplexity ↓ | 22.43 | 30.42 | 17.11 | 19.00 | 19.63 | 18.66 | 19.22 | 15.93 | 10.42 |
| ARC-Easy acc (board run) | 63.09 | 53.79 | 70.16 | 66.54 | 64.48 | 65.36 | 70.50 | 73.65 | 78.66 |

The board's ARC-Easy (63.09) differs from the core-7 run's (63.30): separate runs, batched differently (left padding
moves the block edges); the card uses the core-7 run. The five references from SmolLM2-360M to SmolLM3-3B:
`references/board/<model>_board.json` (2026-12-28/29, stock `hf` model, bf16); SmolLM2-360M's WikiText-2 equals its
core-7 run's (0.766 bits per byte, word perplexity 17.11).

- **SmolLM3-3B's BLiMP and the start token.** BLiMP scores each sentence alone, so its first word is scored after the
  token the harness puts first: the tokenizer's start token, or its end-of-text token when it has none. SmolLM3-3B's
  tokenizer has none, and with end-of-text first it scores 69.64, below every model here; it fails the sets whose two
  sentences differ in the first word (`superlative_quantifiers_2` 28.2, `only_npi_licensor_present` 36.7). With
  `<|begin_of_text|>` first, the start token its `generation_config.json` names: 81.38
  (`references/board/smollm3-3b_blimp_begin_of_text.json`, `blimp_prefix.py`). A check on 200 pairs of three sets
  (`blimp_start_check.py`, `blimp_start_check.json`): the same in fp32 (`superlative_quantifiers_2` 24.0 → 87.5 in
  fp32, 24.0 → 87.0 in bf16), and SmolLM2-360M, whose tokenizer has a start token, moves by at most 7.5 points with
  none. The card shows 81.38. Its WikiText-2 (long text, the start token only before the first window) is unchanged.

## Knowledge, maths and code

This model, `eval_results/tier/*.json` (each file carries its protocol); the references from
`references/comparison_tier_rows.csv` (concept-tree-140m-66.1bt, Qwen3-0.6B-Base, Qwen3.5-0.8B-Base,
2026-12-22/23), `references/store.csv` and `references/runs/` (the others, 2026-12-26/27), same harness and settings.
HumanEval without its final newline and CRUXEval-O: `eval_results/this_model_tools.json` (2026-12-28, lm-eval 0.4.11,
bf16, batch 16), replies in `eval_results/tier/humaneval_nl_replies.jsonl` and `cruxeval_o_replies.jsonl`.

| Test | protocol | items | **this model** (± s.e.) | guessing |
|---|---|---:|---:|---:|
| MMLU | 5-shot, likelihood, max length 4,096 | 14,042 | 29.09 ± 0.38 | 25 |
| MMLU-Pro | 5-shot, generation up to 2,048 tokens, first 20 per subject | 280 | 12.50 ± 1.96 | 11.1 |
| BIG-Bench Hard, step by step | 3-shot, generation up to 1,024 tokens, first 20 per task | 540 | 27.41 ± 1.72 | 26.1 |
| BIG-Bench Hard, answer only | 3-shot, generation up to 256 tokens, first 100 per task | 2,700 | 29.59 ± 0.88 (rescored, below) | 26.1 |
| TriviaQA | 5-shot, generation, first 3,000 | 3,000 | 13.03 ± 0.62 | 0 |
| BoolQ | 0-shot, likelihood | 3,270 | 59.79 ± 0.86 | 50 |
| GSM8K (strict; last number the same) | 8-shot chain of thought, up to 256 tokens | 1,319 | 42.15 ± 1.36 | 0 |
| MATH-500 (math_verify; exact match 8.4) | 4-shot (Minerva), up to 256 tokens | 500 | 19.4 ± 1.8 | 0 |
| MATH, all 5,000 (math_verify; exact match 10.22) | 4-shot (Minerva), up to 256 tokens | 5,000 | 18.42 ± 0.53 | 0 |
| MBPP | 3-shot, pass@1, up to 256 tokens | 500 | 21.6 ± 1.8 | 0 |
| HumanEval, stock prompt | 0-shot, pass@1, up to 1,024 tokens | 164 | 4.88 ± 1.69 | 0 |
| HumanEval, no final newline | 0-shot, pass@1 | 164 | 23.78 ± 3.33 | 0 |
| CRUXEval-O | 0-shot, pass@1 | 800 | 23.00 ± 1.49 | ≈0 |

- **Unanswered replies:** 147 of the 540 step-by-step BIG-Bench Hard replies (27 %) and 39 of the 280 MMLU-Pro replies
  (14 %) state no answer the harness can read; they count as wrong.
- **BIG-Bench Hard, answer only:** the harness's exact match scores 0.0 because every reply starts with a space the
  task does not strip; with the space stripped, 29.59 %. No reference was run this way, so the card leaves it out.
- **HumanEval's final newline:** the stock prompt ends in a newline that SmolLM2's tokenizer merges with the next
  line's indent, so a model with that tokenizer (this model, SmolLM2-360M) starts its reply one indent off. The
  prompt without its final newline fixes it (SmolLM2-360M 0.0 → 12.2) and costs models with other tokenizers
  (Qwen2.5-0.5B 28.7 → 2.4, Olmicro-450M 16.5 → 8.5); both are reported.
- **MATH-500 with the plain exact match** (the harness's string comparison): this model 8.4; math_verify, which checks
  the answer as a maths expression, is the card's figure for every model.

## What the long stages changed

The 125B-token checkpoint at the end of the main stage against this model (the same checkpoint after 1.85B tokens
of long documents), both at T = 2, same harness (`eval_results/tier/store_rows.csv`):

| Test | main stage, 125B tokens | this model, 126.9B | change |
|---|---:|---:|---:|
| GSM8K | 44.81 | 42.15 | −2.7 |
| MATH-500 (math_verify) | 17.2 | 19.4 | +2.2 |
| MATH, 5,000 (math_verify) | 18.66 | 18.42 | −0.2 |
| MBPP | 23.2 | 21.6 | −1.6 |
| HumanEval, stock | 6.10 | 4.88 | −1.2 |
| MMLU | 29.83 | 29.09 | −0.7 |
| MMLU-Pro | 9.29 | 12.50 | +3.2 |
| BIG-Bench Hard, step by step | 23.52 | 27.41 | +3.9 |
| TriviaQA | 12.53 | 13.03 | +0.5 |
| BoolQ | 63.24 | 59.79 | −3.5 |
| ARC-Easy acc_norm (max length 2,048) | 61.41 | 61.20 | −0.2 |
| ARC-Challenge acc_norm (max length 4,096) | 34.30 | 32.51 | −1.8 |
| HellaSwag acc_norm | 46.38 | 46.03 | −0.3 |
| PIQA acc_norm | 67.79 | 67.14 | −0.7 |
| WinoGrande | 57.46 | 55.64 | −1.8 |

The long stages cost about a point on most short tests (BoolQ 3.5, GSM8K 2.7) and gained on the two tests with long
step-by-step answers; one seed, so changes under ≈2 standard errors (GSM8K 1.9, MATH-500 2.5, BBH 2.4) are not
separated from noise. The card reports this model, after the long stages, everywhere.

## The thinking loop

The upper 8 layers run T times with shared weights; T was drawn from 1, 2 and 3 in training and is 2 at evaluation.
On the main-stage checkpoint (125B tokens, before the long stages), the same tests at three T
(`eval_results/loop_test_main_stage/`):

| | T = 1 | T = 2 (default) | T = 3 |
|---|---:|---:|---:|
| GSM8K, strict | 45.64 | 44.81 | 44.88 |
| GSM8K, last number | 45.79 | 45.03 | 45.26 |
| MATH-500, math_verify | 17.4 | 17.2 | 17.2 |
| MATH-500, exact match | 10.4 | 9.8 | 10.6 |

No gain from more passes, within one standard error (GSM8K 1.37, MATH-500 1.7). Not measured on this model after
the long stages.

## Tool calls

`evaluation/lm_eval_tasks/` (BFCL simple and irrelevance, When2Call), 0-shot, in each model's plain prompt format
(`eval_results/this_model_bfcl_when2call.json`, `references/tools/`):

- **BFCL simple** (400 questions, the reply parsed for a function call and matched to the expected call field by
  field): this model 0.25 % (1 of 400); it writes a call in 1 reply of 400 and otherwise answers in prose, often asking
  for values the question gives. BFCL irrelevance (240 questions where no function fits): 100 %, because it never
  calls. The references: SmolLM2-360M 61.0, Olmicro-450M 49.8, Qwen2.5-0.5B 42.0, Qwen3-0.6B-Base 79.0,
  Qwen3.5-0.8B-Base 81.0, Olmicro-810M 41.0, SmolLM3-3B 87.2. Qwen3-0.6B-Base and SmolLM2-360M were rescored
  (`evaluation/rescore_tool_samples.py`, `references/tools/bfcl_rescored.json`) with a parser that also reads calls
  whose tags the tokenizer dropped; Qwen3-0.6B-Base's stock parse is 7.0 on simple and 75.4 on irrelevance, rescored
  79.0 and 7.1.
- **When2Call** (3,652 multiple-choice items: call a tool, ask for missing information, or say it cannot answer;
  `acc_norm`): this model 68.1 (calls 75.0, asks 46.1, declines 79.3); Qwen3-0.6B-Base 36.0, SmolLM2-360M 40.2.
  Always picking the largest answer kind would score ≈36. **In distribution for this model:** When2Call's training
  split is 0.02 % of the main stage and 0.15 % of the 16k stage; the references did not train on it.

## Test-set overlap

`scripts/check_test_overlap.py` looks up every 13-token window of every training shard among the windows of the test
questions and solutions; an item counts as found when half or more of its windows stand in one document. A planted
control (20 GSM8K and 10 MATH-500 items in a shard) was found in full, with nothing else flagged.

- **Main and long stages:** built with a token-level filter against 18 test sets (a document goes when it holds half
  of one test text's windows, at least 6); the rescan of every main-stage shard (63.6B tokens in 651 shards) found no
  test text over the rule. The long stages passed the same filter and rescan.
- **Trunk (80B tokens):** built with a 13-word filter, which misses most MATH problems (they are under 13 words). A
  scan of the trunk's and a later pilot's sources (2026-12-25) found **GSM8K** 55 of 1,319 questions (in Nemotron-CC's
  QA rewrites, maths web text, high-quality web and DCLM); a model of this line trained on them scored 36.4 % on the
  55 and 36.2 % on the rest. **MATH-500:** 118 of 500 found, 57 in MathCoder2 (scrubbed from this model's main stage
  by the token filter) and 61 in Nemotron-CC maths web text and worked solutions the trunk read. Models of this line
  scored ≈23 % on the found items and 8.6–11.3 % on the rest, ≈3 points above their clean value overall. This model:
  **15.7 %** (±1.9) on the 382 clean problems, 23.5 % (±5.1) on the 68 in sources it read, 42.0 % (±7.0) on the 50 found
  only in MathCoder2, which it never read: the found problems are easier ones, so the gap is mostly difficulty. GSM8K:
  45.5 % (±6.7) on the 55 found, **42.0 %** (±1.4) on the 1,264 clean. Per item: `eval_results/overlap_split.json`.
  **MBPP:** 18 of 500 prompts, no score effect.
- **Flan** (Dolmino's, 8 % of the main stage) contains the training splits of many classic tasks; When2Call's training
  split is in the main and 16k stages (above). Test splits were filtered.

## Long documents

`evaluation/long_context_compare.py`: 55 spans of 64k SmolLM2 tokens from held-out documents of five sources; the
target is the last 4,096 tokens of each span (≈16 KB of text), scored in bits per byte so every tokenizer is judged
on the same characters; the context before the target is cut to each budget, and a model past its maximum length
reads sliding windows of that length (its larger budgets repeat that value). Intervals: 95 % bootstrap over
documents. `python long_context/summarise_compare.py compare_ours.json compare_*.json` prints these tables. This
model 2026-12-27; the references 2026-11-18 (SmolLM2-135M, Gemma 3 270M, Granite 4.0 350M, LFM2.5-350M) and
2026-12-04 (Qwen3-0.6B-Base, Qwen3.5-0.8B-Base); concept-tree-140m-66.1bt 2026-12-18.

| Model | Params | Max length | 1k | 4k | 16k | 28k | whole document | saved, 1k → most context | docs better with more | another document's far past |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **concept-tree-490m-126.9bt (this model)** | 489.8M | 65,536 (reads to 10M) | 0.799 | 0.783 | 0.772 | 0.766 | 0.753 | 0.046 [0.033, 0.062] | 95 % | 0.786 |
| concept-tree-140m-66.1bt | 141.5M | 65,536 (reads to 10M) | 0.825 | 0.809 | 0.797 | 0.790 | 0.776 | 0.049 [0.036, 0.065] | 95 % | 0.813 |
| SmolLM2-135M | 134.5M | 8,192 | 0.851 | 0.835 | 0.832 (limit) | — | — | 0.018 [0.014, 0.024] | 95 % | 0.836 |
| Gemma 3 270M | 268.1M | 32,768 | 0.843 | 0.825 | 0.812 | 0.805 | 0.805 (limit) | 0.038 [0.029, 0.049] | 96 % | 0.827 |
| Granite 4.0 350M base | 352.4M | 32,768 | 0.817 | 0.797 | 0.783 | 0.776 | 0.776 (limit) | 0.041 [0.033, 0.051] | 100 % | 0.798 |
| LFM2.5-350M-Base | 354.5M | 32,768 | 0.893 | 0.879 | 0.912 | 0.928 | 0.928 (limit) | −0.035 [−0.051, −0.020] | 22 % | 0.933 |
| Qwen3-0.6B-Base | 596.0M | 32,768 | 0.777 | 0.757 | 0.741 | 0.733 | 0.732 (limit) | 0.045 [0.036, 0.056] | 98 % | 0.759 |
| Qwen3.5-0.8B-Base | 752.4M | 262,144 | 0.780 | 0.759 | 0.740 | 0.730 | 0.711 | 0.069 [0.054, 0.085] | 100 % | 0.757 |

<p align="center"><img src="figures/long_docs.png" width="860" alt="Bits per byte on the last pages of 55 held-out 64k-token documents against the context each model is given. This model improves steadily up to 61k tokens and ends at 0.753, ahead of concept-tree-140m-66.1bt, Granite 4.0 350M, Gemma 3 270M, SmolLM2-135M and LFM2.5-350M; Qwen3-0.6B-Base and Qwen3.5-0.8B-Base are ahead."></p>

- **Ahead of every model up to 350M parameters:** concept-tree-140m-66.1bt and Granite 4.0 350M by 0.023 bits per
  byte (better on 91 % and 73 % of the documents), Gemma 3 270M by 0.052, SmolLM2-135M by 0.080.
- **It reads the content:** with another document's far past (its own last 4k tokens kept) it scores 0.786, worse
  than the real past on 98 % of the documents. Switching the far read off costs 0.25 nats per token at 64k; the
  summaries alone keep 46 % of what the far past is worth (the 140M model 58 %).

Each model with the most of the document it can take, against this model with the whole document:

| Model | its bits per byte | this model | difference (+ = this model better) | documents where this model is better |
|---|---:|---:|---:|---:|
| concept-tree-140m-66.1bt | 0.776 | 0.753 | +0.023 [+0.019, +0.027] | 91 % |
| SmolLM2-135M | 0.832 | 0.753 | +0.080 [+0.065, +0.096] | 96 % |
| Gemma 3 270M | 0.805 | 0.753 | +0.052 [+0.041, +0.064] | 95 % |
| Granite 4.0 350M base | 0.776 | 0.753 | +0.023 [+0.013, +0.035] | 73 % |
| LFM2.5-350M-Base | 0.928 | 0.753 | +0.176 [+0.155, +0.196] | 98 % |
| Qwen3-0.6B-Base | 0.732 | 0.753 | −0.020 [−0.031, −0.009] | 24 % |
| Qwen3.5-0.8B-Base | 0.711 | 0.753 | −0.041 [−0.053, −0.030] | 15 % |

Training tokens as each card states them: SmolLM2-135M ≈2T, Gemma 3 270M 6T, Granite 4.0 350M ≈15T, LFM2.5-350M 28T,
Qwen3-0.6B-Base 36T, Qwen3.5-0.8B-Base not stated. Our models trained on other documents of the same five sources;
the others may have seen these very documents. Scale: gzip -9 needs 2.49 bits per byte on the same targets, xz -9e
1.97, bzip2 -9 1.77. The 120 held-out 16k-token documents are scored in our own tokens only (next section): 0.7414
bits per byte for this model, 0.7702 for concept-tree-140m-66.1bt.

## Our own long-context tests

`evaluation/long_context_use.py` on the same held-out documents in our own tokens: mean loss in nats per token on
the last 4,096 tokens of 16k, 64k and 128k spans (lower is better), and how much it changes when the context is cut to the
last 1k, 4k, 16k or 61k tokens, when the far read is switched off (the window alone), when the summaries are switched
off (the window and the opened tokens only), when the far past is read through the summaries alone (nothing opened),
and when the far past comes from another document of the same source (the own last 4k kept). Positive = worse than
the whole span. `python long_context/summarise.py <file>` prints the per-source detail;
`python long_context/paired.py <file> ct66_<file>` the paired differences.

**At 16k** (120 documents, 24 from each source; 12,287 tokens of full context): whole span 2.003 nats per token,
0.7414 bits per byte (concept-tree-140m-66.1bt 2.079 and 0.7702); cut to 4k +0.036 [+0.029, +0.043]; cut to 1k
+0.081 [+0.068, +0.095] (97 % of documents worse); another document's far past +0.045 [+0.038, +0.053] (97 %); far
read off +0.230 [+0.187, +0.278]; summaries off +0.019 [+0.017, +0.020]; summaries only +0.097 [+0.079, +0.117]
(concept-tree-140m-66.1bt +0.084). Files: `long_context/real_docs_16k.json`, `ct66_real_docs_16k.json`.

**At 64k** (55 documents; whole span 2.171 nats per token, 0.7504 bits per byte):

| variant | this model | worse than its whole span by [95 %] | docs worse | concept-tree-140m-66.1bt, worse by |
|---|---:|---:|---:|---:|
| 1,024 | 2.305 | +0.134 [+0.096, +0.177] | 95 % | +0.142 |
| 4,096 | 2.260 | +0.089 [+0.058, +0.122] | 87 % | +0.096 |
| 16,384 | 2.228 | +0.057 [+0.033, +0.085] | 78 % | +0.063 |
| 61,439 (whole span) | 2.171 | — | | (2.238) |
| far read off | 2.420 | +0.249 [+0.187, +0.320] | 100 % | +0.266 |
| summaries off | 2.233 | +0.062 [+0.056, +0.068] | 100 % | +0.055 |
| summaries only | 2.305 | +0.134 [+0.099, +0.174] | 100 % | +0.113 |
| another document's far past | 2.269 | +0.098 [+0.071, +0.129] | 98 % | +0.108 |

**At 128k** (15 documents: 4 books, 8 open-access books, 2 US government, 1 arXiv; whole span 2.237 nats per token,
0.7648 bits per byte):

| variant | this model | worse than its whole span by [95 %] | docs worse | concept-tree-140m-66.1bt, worse by |
|---|---:|---:|---:|---:|
| 4,096 | 2.277 | +0.040 [+0.007, +0.079] | 60 % | +0.057 |
| 16,384 | 2.253 | +0.016 [−0.009, +0.045] | 40 % | +0.031 |
| 61,440 | 2.239 | +0.002 [−0.009, +0.018] | 40 % | +0.007 |
| far read off | 2.445 | +0.208 [+0.140, +0.292] | 100 % | +0.241 |
| summaries off | 2.336 | +0.099 [+0.083, +0.116] | 100 % | +0.096 |
| summaries only | 2.357 | +0.120 [+0.086, +0.159] | 100 % | +0.109 |
| another document's far past (14 documents) | — | +0.062 [+0.035, +0.091] | 86 % | +0.075 |

- **The summaries' share.** Reading the far past through the summaries alone keeps 1 − (summaries only ÷ far read
  off) of what the far read is worth: 58 % [56, 59] at 16k, 46 % [41, 51] at 64k and 42 % [33, 50] at 128k;
  concept-tree-140m-66.1bt 66 % [64, 68], 58 % [53, 62] and 55 % [47, 62]. This model leans more on the opened tokens.
- **Against concept-tree-140m-66.1bt, paired by document** (this model minus the 140M model, nats per token): whole
  span −0.076 [−0.085, −0.066] at 16k (this model better on 92 % of documents), −0.067 [−0.080, −0.053] at 64k (91 %)
  and −0.083 [−0.114, −0.053] at 128k (93 %); every variant is better, by 0.062 (summaries only) to 0.092 (far read
  off) at 16k and by 0.045 to 0.084 at 64k.
- **At 128k** the whole document scores the same as its last 61k on these 15 documents.

## RULER

`evaluation/run_lsa_suite.py --suite ruler` (lm-eval's RULER tasks with our adapter; the references through the stock
`hf` model), 100 prompts per task and length, greedy, each task's own answer length (counted in each model's
tokenizer), every reply of this model saved in `ruler/*_answers.jsonl`; score = share of expected answers found in the
reply. Qwen3-0.6B-Base reads 32k at its full window; Qwen3.5-0.8B-Base's window is 262k. Not zero-shot for our models:
their training included planted-fact lookups of a similar shape (different templates and filler).

| Task | **this model** 16k | ct-140m-66.1bt 16k | full-attention-140m-11.5bt 16k | Qwen3-0.6B-Base 16k | Qwen3.5-0.8B-Base 16k | **this model** 32k | ct-140m-66.1bt 32k | full-attention-140m-11.5bt 32k | Qwen3-0.6B-Base 32k | Qwen3.5-0.8B-Base 32k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One number, noise filler (`niah_single_1`) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 1.00 | 1.00 |
| One number, essays (`niah_single_2`) | 1.00 | 1.00 | 0.89 | 1.00 | 1.00 | 1.00 | 1.00 | 0.71 | 1.00 | 1.00 |
| Copy a long ID (`niah_single_3`) | 0.94 | 0.29 | 0.03 | 0.99 | 1.00 | 0.92 | 0.40 | 0.05 | 1.00 | 1.00 |
| One key among distractors (`niah_multikey_1`) | 0.92 | 0.85 | 0.38 | 0.81 | 0.95 | 0.98 | 0.67 | 0.26 | 0.75 | 0.94 |
| One pair among many alike (`niah_multikey_2`) | 0.62 | 0.82 | 0.25 | 0.54 | 0.99 | 0.61 | 0.81 | 0.06 | 0.53 | 0.84 |
| Long-ID keys (`niah_multikey_3`) | 0.27 | 0.10 | 0.05 | 0.42 | 0.92 | 0.22 | 0.17 | 0.02 | 0.08 | 0.91 |
| Several values for one key (`niah_multivalue`) | 0.85 | 0.65 | 0.15 | 0.73 | 0.83 | 0.84 | 0.57 | 0.11 | 0.65 | 0.88 |
| Several keys at once (`niah_multiquery`) | 0.78 | 0.65 | 0.21 | 0.89 | 0.93 | 0.71 | 0.55 | 0.13 | 0.85 | 0.85 |
| Follow variables (`ruler_vt`) | 0.02 | 0.02 | 0.10 | 0.74 | 0.68 | 0.03 | 0.03 | 0.02 | 0.61 | 0.76 |
| Common words (`ruler_cwe`) | 0.43 | 0.28 | 0.03 | 0.14 | 0.26 | 0.27 | 0.20 | 0.00 | 0.08 | 0.14 |
| Frequent words (`ruler_fwe`) | 0.45 | 0.38 | 0.02 | 0.71 | 0.80 | 0.61 | 0.32 | 0.11 | 0.53 | 0.77 |
| Questions, SQuAD (`ruler_qa_squad`) | 0.45 | 0.16 | 0.07 | 0.49 | 0.54 | 0.46 | 0.20 | 0.07 | 0.33 | 0.51 |
| Questions, HotpotQA (`ruler_qa_hotpot`) | 0.37 | 0.16 | 0.13 | 0.35 | 0.37 | 0.29 | 0.16 | 0.11 | 0.36 | 0.36 |
| **Mean of 13** | **0.623** | 0.489 | 0.255 | 0.679 | 0.790 | **0.611** | 0.468 | 0.202 | 0.597 | 0.766 |
| **Mean of the first 5** | 0.896 | 0.792 | 0.510 | 0.868 | 0.988 | **0.902** | 0.776 | 0.410 | 0.856 | 0.956 |

- **Files.** Each model's 32k run is in three parts: the first five tasks (`ruler/ruler_32k_a.json`, this model's
  mean 0.902), `niah_multikey_3`, `niah_multiquery`, `niah_multivalue` and `ruler_vt` (`ruler_32k_b.json`, 0.451),
  and `ruler_cwe`, `ruler_fwe`, `ruler_qa_hotpot` and `ruler_qa_squad` (`ruler_32k_c.json`, 0.409); the mean of 13
  weighs every task once: the 13 scores average 0.6115, shown as 0.611. 4k and 8k: `ruler/*_4k_8k.json`; the
  references' files carry the prefixes `ct66_`, `fa_`, `ref_qwen3_06b_` and `ref_qwen35_08b_`.

**Mean of 13 by length** (standard error of this model's means ≈0.008):

| Model | 4k | 8k | 16k | 32k | 4k → 32k |
|---|---:|---:|---:|---:|---:|
| **this model** | **0.711** | **0.671** | **0.623** | **0.611** | −0.099 |
| concept-tree-140m-66.1bt | 0.611 | 0.563 | 0.489 | 0.468 | −0.144 |
| full-attention-140m-11.5bt | 0.459 | 0.407 | 0.255 | 0.202 | −0.257 |
| Qwen3-0.6B-Base | 0.835 | 0.725 | 0.679 | 0.597 | −0.238 |
| Qwen3.5-0.8B-Base | 0.868 | 0.827 | 0.790 | 0.766 | −0.102 |

**This model at 4k and 8k, per task** (`ruler/ruler_4k_8k.json`):

| Task | 4k | 8k |
|---|---:|---:|
| `niah_single_1` / `niah_single_2` / `niah_single_3` | 1.00 / 1.00 / 0.95 | 1.00 / 1.00 / 0.75 |
| `niah_multikey_1` / `niah_multikey_2` / `niah_multikey_3` | 0.95 / 0.88 / 0.47 | 0.96 / 0.77 / 0.33 |
| `niah_multivalue` / `niah_multiquery` | 0.87 / 0.78 | 0.94 / 0.87 |
| `ruler_vt` | 0.05 | 0.02 |
| `ruler_cwe` / `ruler_fwe` | 0.71 / 0.63 | 0.75 / 0.52 |
| `ruler_qa_squad` / `ruler_qa_hotpot` | 0.58 / 0.38 | 0.51 / 0.31 |

- **From 4k to 32k** this model loses 0.10 of its mean of 13, as Qwen3.5-0.8B-Base does; Qwen3-0.6B-Base loses 0.24
  and at 32k (its full window) is level with this model (0.597 against 0.611, a gap of 0.015 within noise: each mean
  ±0.008). Qwen3-0.6B-Base leads at 4k, 8k and 16k.
- **Following variables** stays near zero for both concept-tree models at every length, and for the full-attention
  model of the 140M family too (0.00–0.10), so the gap to the Qwen models is not the tree read alone. 93 % of the
  names in this model's 32k replies have three letters; RULER's variables have five.

## Planted numbers to 10M tokens

<p align="center"><img src="figures/far_read.png" width="760" alt="Digits of a planted number right against the length of the text, 512k to 10M tokens, this model against concept-tree-140m-66.1bt, Qwen3.5-0.8B-Base, Olmicro-810M and Qwen3-0.6B-Base."></p>

`scripts/e41_long_needle.py`: RULER's number needle (`One of the special magic numbers for <word> is: <7 digits>.`)
planted at 8 depths (4 at 10M) in held-out books, papers and reports joined to the asked length, with RULER's question
at the end; no filler text repeated (13,398,810 distinct tokens for rows up to 10M). Scored teacher-forced: the first
answer token (a space before the number) and then each of the 7 digit tokens given the right ones before it; "digits
right" counts the 7 digits, "whole" the texts with the first token and all 7 digits right. Past 256k this model reads
window by window (`--stream_from 524288`), every earlier token still readable, with the length scale on
(`--q_scale_log 262144`: queries ×1.0556 at 512k, ×1.111 at 1M, ×1.167 at 2M, ×1.222 at 4M, ×1.296 at 10M) and its
configured carry; nothing else is switched. Files: `far_read/far_*.json` and `.log`; `python far_read/summarise.py`
prints the rows (`far_read/far_rows.json`).

| Digits right of 56 (whole of 8) | 512k | 1M | 2M | 4M | 10M (of 28, whole of 4) |
|---|---:|---:|---:|---:|---:|
| **this model**, length scale | **56 (7)** | **56 (8)** | **56 (8)** | **50 (5)** | 24 (2) |
| concept-tree-140m-66.1bt, length scale and test-time carry | 56 (8) | 55 (7) | 55 (7) | 48 (4) | 25 (2) |
| concept-tree-140m-66.1bt, length scale only | 56 (8) | 50 (5) | 50 (6) | 29 (0) | — |
| Olmicro-810M, the whole text, test-time length scale | 17 (1) | 18 (1) | 5 (0) | 6 (0) | — |
| Olmicro-810M, the whole text | 5 (0) | 1 (0) | 0 (0) | — | — |
| Qwen3.5-0.8B-Base, its last 262,144 tokens | 31 (3) | 15 (2) | 6 (0) | — | — |
| Qwen3-0.6B-Base, its last 32,768 tokens | 12 (0) | 1 (0) | 0 (0) | — | — |

Guessing a digit is right 1 time in 10 (≈6 of 56). Olmicro-810M reads the whole text in one pass; its length scale multiplies the queries by ln N / ln 65,536 (its training length). The Qwen models
read their last window only; their positions are not extended.

**This model by depth** (digits right of 7; depth 1 = the number near the start of the text, farthest from the
question):

| Length | depth 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | seconds per text | peak GPU memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512k | 7 ¹ | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 150 | 12.65 GB |
| 1M | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 391 | 12.65 GB |
| 2M | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 1,109 | 12.65 GB |
| 4M | 7 | 7 | 4 | 6 | 7 | 5 | 7 | 7 | 3,800 | 20.33 GB |

¹ The first answer token was a colon instead of the space, so this text's whole number counts as wrong.
512k to 4M on one RTX 3090.

**10M** (10,485,760 tokens, 40 times the longest training row; one text per depth at 1/8, 3/8, 5/8 and 7/8, each
on its own 48 GB NVIDIA L40S): 4, 6, 7 and 7 digits of 7 from the farthest number to the nearest (≈9.2M, ≈6.6M,
≈3.9M and ≈1.3M tokens before the question); whole numbers 0, 0, 1, 1. 21,791 – 22,074 s a text (≈6.1 hours), peak
42.97 GB. concept-tree-140m-66.1bt with its carry: 5, 6, 7 and 7.

## Reading speed and memory

<p align="center"><img src="figures/speed.png" width="860" alt="Two panels. Left: time to read a 2M-token text once on one 48 GB GPU: this model 117 s, Olmicro-450M 163 s, Gemma 3 1B 224 s, Olmicro-810M 324 s, Qwen3.5-0.8B-Base 616 s, Qwen2.5-0.5B 1,108 s; Qwen3-0.6B-Base and SmolLM3-3B do not fit. Right: memory that holds the text, 256k to 8M tokens, log scales: this model measured to 18.1 GB at 8M; Gemma 3 1B measured to 16 GB at 4M; the others measured to 2M; beyond that computed: Gemma 3 1B 32 GB, Olmicro-450M, Olmicro-810M, Qwen3.5-0.8B-Base and Qwen2.5-0.5B 96 GB, SmolLM3-3B 576 GB, Qwen3-0.6B-Base 896 GB at 8M."></p>

**The released weights**, one 48 GB NVIDIA L40S, 2026-12-29 09:42–10:11 UTC, `evaluation/bench_long_session.py
--fast_read --ask mark --feed_window 8192` (64 decoding steps, 2 questions; held-out text with no repeats): read one
long document once (time and the memory that holds it), then answer questions about it, and time one decoding step at
that length (`references/speed/concept_tree_490m_final.jsonl`).

| Length | read once | document memory | peak while answering | follow-up question | one decoding step |
|---|---:|---:|---:|---:|---:|
| 256k | 12.3 s | 0.71 GB | 6.3 GB | 5.36 s, then 1.22 s | 9.8 ms |
| 512k | 23.8 s | 1.43 GB | 7.7 GB | 1.77 s, then 1.49 s | 12.4 ms |
| 1M | 51.1 s | 2.28 GB | 11.1 GB | 4.39 s, then 4.10 s | 53.0 ms |
| 2M | 116.8 s | 4.56 GB | 15.3 GB | 5.20 s, then 4.85 s | 55.6 ms |
| 4M | 275.9 s | 9.13 GB | 23.5 GB | 5.80 s, then 5.45 s | 66.1 ms |
| 8M | 713.1 s | 18.05 GB | 42.9 GB | 10.17 s, then 9.03 s | 88.4 ms |

**Read once, ask many through the model's own code** (`read` / `ask` / `save_document` / `load_document`, the Quick
start's snippet; added 2026-12-29), one 24 GB RTX 3090, 2026-12-29 20:27–20:37 UTC, `evaluation/read_ask_check.py`:
a 2026 UK Commons record (not in the training data) with 4 planted 7-digit numbers at depths 12.5–87.5 %, read once;
the 4 questions asked from that read (greedy, 12 answer tokens), again after saving and reloading the read, and the
first one also as a fresh `generate` over text + question, which reads the text again
(`references/speed/read_ask_rtx3090.jsonl`).

| Length | read once | peak while reading | a question from the kept read | the same question, read again | file on disk | save / reload | numbers found |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1M | 96.8 s | 7.4 GB | 2.4–3.1 s (the first 9.7 s) | 93.1 s | 1.0 GB | 2.0 s / 1.0 s | 3 of 4 |
| 2M | 186.8 s | 9.2 GB | 2.8–3.1 s | 188.6 s | 2.0 GB | 4.1 s / 2.2 s | 4 of 4 |

The answer from the kept read equals the fresh read's token for token (both lengths), the answers after reloading
equal those before it (8 of 8), and the model's weights are as loaded after every call (`read` sets the long-text
scale for its own text). The missed number at 1M (depth 12.5 %) was answered with another planted number, the same
in the fresh read.

**An earlier checkpoint (86B tokens: the 80B-token trunk plus a 6B-token cool-down; the same layers, other weights)**
read faster on the same card and text: 11.2 / 20.0 / 42.8 / 91.4 / 198.8 / 437.2 s from 256k to 8M, a decoding step
of 9.5 / 12.0 / 17.9 / 30.2 ms to 2M, and at 8M it ran out of memory while answering, after the read
(`references/speed/concept_tree_490m_86b_checkpoint.jsonl`). From 1M on, the released weights' rows walk the tree
from the top at every decoding step (`top_down_steps`), the checkpoint's do not.

**References**, the same card and text, 2026-12-25, `evaluation/bench_long_baselines.py`: vLLM for the Qwen and Gemma
models and SmolLM3-3B, Transformers with flash attention for the Olmicro models; positions extended past each model's
trained window where needed (speed only: those models do not find facts there). At 2M tokens (read once / follow-up /
one step / cache memory needed): Qwen2.5-0.5B 1,108 s / 3.4 s / 39.6 ms / 24 GB; Qwen3.5-0.8B-Base 616 s / 3.2 s /
38.3 ms / 24 GB; Olmicro-450M 163 s / 2.9 s / 44.2 ms / 24 GB; Olmicro-810M 324 s / 3.0 s / 44.9 ms / 24 GB; Gemma 3
1B (`unsloth/gemma-3-1b-pt`) 224 s / 1.7 s / 16.4 ms / 8 GB. At 4M (2026-12-29) Qwen2.5-0.5B and Qwen3.5-0.8B-Base
need 48.0 GB of cache, past the 45 GB vLLM can use on the card. Gemma 3 1B, rerun 2026-12-29 with a local copy of its
weights: 2M 223.7 s (the 2026-12-25 row: 224.3 s), 4M 866.8 s / 3.07 s / 28.2 ms / 16.0 GB, found neither planted
number at either length; at 8M it does not fit, even with the whole card given to vLLM (32.77 GiB of cache needed, 31.35 GiB left after
loading the model; vLLM's longest length that fits: 8,018,496 tokens). Qwen3-0.6B-Base was timed at 256k only (43.5 s,
28 GB of cache, 44.2 ms a step); SmolLM3-3B at 256k (65 s, 18 GB, 36.9 ms), and at 1M and 2M its cache (72 and 144
GB) does not fit the card. Raw rows: `references/speed/`.

## Text samples

`evaluation/sample_text.py`, 60 new tokens per prompt, start token `<|endoftext|>`; nucleus sampling (temperature 0.7,
top-p 0.9, repetition penalty 1.1) for seeds 0, 1 and 2, and beam search (4 beams, no repeated 3-grams); all outputs
in `samples/samples_ours.json` (2026-12-28, rerun with the release code on 2026-12-29: the same texts). The card shows seed 0 of two prose prompts, unedited. The third prompt,
`def fibonacci(n):`, seed 0:

```python
def fibonacci(n):
    """
    Compute the n-th Fibonacci number.

    :param n:
    :return:
    """
    if n < 2:
        return n
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)
```

Seeds 1 and 2 write functions that sum calls to `fibonacci` (wrong), and beam search an iterative version that is one
step off (it returns 2 for n = 2).

## Reference models

All reference models are base models, run by us through lm-eval's stock `hf` model in bf16 unless noted.

| Model | Hub id | Parameters | Training tokens (card) | Runs and dates |
|---|---|---:|---:|---|
| concept-tree-140m-66.1bt | `Meridian21Lab/concept-tree-140m-66.1bt` | 141.5M | 66.1B | its card's runs, 2026-12-18/19; comparison tier 2026-12-22/23 |
| full-attention-140m-11.5bt | `Meridian21Lab/full-attention-140m-11.5bt` | 141.5M | 11.5B | RULER, from the 140M cards |
| SmolLM2-360M | `HuggingFaceTB/SmolLM2-360M` | 362M | 4T | knowledge, maths, code and tools 2026-12-25 to 12-27; standard tests 2026-12-28 |
| Olmicro-450M | `allenai/olmicro-450m-base` | 454M | 954B | 2026-12-26/27 |
| Qwen2.5-0.5B | `Qwen/Qwen2.5-0.5B` | 494M | 18T | 2026-12-27 |
| Qwen3-0.6B-Base | `Qwen/Qwen3-0.6B-Base` | 596M | 36T | standard, RULER and documents 2026-12-04 to 12-06; tier 2026-12-22/23; tools 2026-12-25 |
| Qwen3.5-0.8B-Base | `Qwen/Qwen3.5-0.8B-Base` | 752M | not stated | as Qwen3-0.6B-Base; tools 2026-12-27 |
| Olmicro-810M | `allenai/olmicro-810m-base` | 810M | 1.62T | 2026-12-26/27; planted numbers 2026-12-28 |
| SmolLM3-3B | `HuggingFaceTB/SmolLM3-3B-Base` | 3.1B | 11.2T | 2026-12-27 (upper reference) |
| SmolLM2-135M, Gemma 3 270M, Granite 4.0 350M base, LFM2.5-350M-Base | see the 140M cards | 135–355M | ≈2T – 28T | long documents only, 2026-11-18 |

Every reference result file is in `references/` or `eval_results/ref_*`; `references/store.csv` is our comparison
store's export (one row per model, task and metric, with protocol, date and harness).

## What we have not measured

- **Not planned for this release:** a second training seed; BABILong; planted numbers below 512k (the 140M card has
  them to 256k); energy use; chat or instruction use (it is a base model).

## Training procedure

Full attention rereads every page for every word, at a cost that grows with the square of the length; this model
reads a **book with a table of contents**, opening only the parts that matter and rereading the best-matching words.

```
 tokens ─► 4 local layers ─► [ tree-reading layer ─► 1 local layer ] × 4 ─► 24 local ─► [ 8 local ] × T ─► 2 local ─► next token
 local layers: the last 128 tokens, rotary positions · tree-reading layer: no positions, one softmax over the first
   4 tokens + the current and previous 512-token block + up to 512 opened earlier tokens + one summary per branch
   not followed + (the carry) the 64 best places earlier passes opened · the tree has no learned weights
```

- **Shape:** 489,783,396 parameters, the 49,152 × 1,024 token table shared by input and output (439.5M without it);
  40 layers of width 1,024, SwiGLU 2,816, 16 query heads and one key/value head of 64. Layers 0–3 local (128-token
  windows, rotary positions); layer 4 the tree-reading layer (no positions) and layer 5 local, both looped 4 times;
  layers 6–29 local; layers 30–37 the thinking loop; layers 38–39 local.
- **The tree read:** 64 groups per closed 512-token block, 8 nodes per block and 8 per level above (4k, 32k, 256k, …);
  a summary is the count, mean key, key spread and mean value of its tokens (no learned weights); the walk follows 64
  nodes per level with fan 8, opens up to 512 tokens and keeps the document's first 4 tokens and the current and
  previous block in full. The carry: each later pass of the loop also reads the 64 best places earlier passes opened for the same
  token (trained from the first step).
- **Stages** (8 × NVIDIA H100 80 GB, rented in the cloud; Muon for the weight matrices, AdamW for the rest; bf16;
  seed 42):

| Stage | Tokens | Rows | Learning rate | Time | Data |
|---|---:|---:|---|---|---|
| Trunk | 80.0B | 4,096 | Muon peak 0.01 | 2026-12-20 to 12-23 (one node, then two) | m21 trunk mix (below) |
| Main stage | 45.0B | 4,096 | fresh optimizer, 1 % warm-up, 0.01 to 80 %, then down to a hundredth | 25.9 h, two nodes | main mix (below) |
| Long documents | 1.20B | 16,384 | 0.001, down to a tenth | 3.3 h | long mix at 16k |
| Long documents | 0.40B | 65,536 | continued | 1.2 h | long mix at 64k |
| Long documents | 0.25B | 262,144 | continued from the 64k final | 0.9 h | long mix at 256k |

In the long stages two rows in five read the past through the summaries alone (nothing opened). Held-out loss at the
end of the main stage 1.119 (4k rows); in the 16k stage 1.583 → 1.532; in the 64k stage 1.686 → 1.681.

**Data** (shares of each stage's tokens; every source a public Hugging Face dataset):

- **Trunk:** [Nemotron-CC v2](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2) high-quality web 28.05 % and
  its diverse QA rewrites 14.45 %; [DCLM-Edu](https://huggingface.co/datasets/HuggingFaceTB/dclm-edu) 11.05 %;
  [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 8.5 %; educational code
  ([Stack v2 Edu, Common Pile](https://huggingface.co/datasets/common-pile/stackv2_edu_filtered)) 7.65 %;
  [Nemotron-CC-Math](https://huggingface.co/datasets/nvidia/Nemotron-CC-Math-v1) 5.95 %;
  [Nemotron pre-training specialised](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1)
  Wikipedia rewrites 3.4 %, reading QA 3.4 % and maths textbooks 2.55 %; worked reasoning 15 %
  ([OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning) 4.9 %,
  [OpenThoughts3](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M) 3.88 %,
  [Llama-Nemotron post-training](https://huggingface.co/datasets/nvidia/Llama-Nemotron-Post-Training-Dataset) 3.13 %,
  [Nemotron post-training v1](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1) 3.08 %).
- **Main stage:** maths 20 % ([Dolmino](https://huggingface.co/datasets/allenai/dolmino-mix-1124) TinyGSM-MIND 8,
  MathCoder2 3, Tulu maths 0.5, MetaMath 0.2, synthetic maths 0.08, GSM8K train 0.02; Nemotron-CC-Math 4;
  [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2) 2.5; maths textbooks 1.7) · code
  24 % (SwallowCode from the [Dolma 3.5 pool](https://huggingface.co/datasets/allenai/dolma3.5_pool) 7,
  [Nemotron code concepts](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1.1) 6, Stack v2
  Edu files 4, [OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) 2.5,
  [CodeIO](https://huggingface.co/datasets/hkust-nlp/CodeIO-PyEdu-Reasoning) 2,
  [Kaggle notebooks](https://huggingface.co/datasets/HuggingFaceTB/issues-kaggle-notebooks) 1, code traces 1.5) ·
  agentic 5 % (tool calls: [Nemotron-SFT-Agentic-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4)
  1.33, [Toucan](https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M) 1.0,
  [Nemotron-Agentic-v1](https://huggingface.co/datasets/nvidia/Nemotron-Agentic-v1) and
  [-SFT-Agentic-v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2) 0.45,
  [When2Call](https://huggingface.co/datasets/nvidia/When2Call) 0.02; coding-agent runs:
  [Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) 1.2,
  [Nemotron-SWE](https://huggingface.co/datasets/nvidia/Nemotron-SWE-v1) 0.4,
  [SWE-Hero](https://huggingface.co/datasets/nvidia/SWE-Hero-openhands-trajectories) 0.25,
  [SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) 0.35; all rendered in one
  plain-text format) · question formats 9.5 % (Dolmino Flan 8, StackExchange 1.5) · web 22 % (Nemotron-CC high-quality
  12 and QA rewrites 5, DCLM-Edu 5) · knowledge 10 % ([SYNTH](https://huggingface.co/datasets/PleIAs/SYNTH) 5.5,
  reading QA 3, Wikipedia rewrites 1.5) · worked reasoning 9.5 % (Nemotron post-training v1 4.5, OpenMathReasoning 3,
  OpenThoughts3 1.8, Llama-Nemotron science 0.2).
- **Long documents at 16k:** science PDFs ([Dolma 3 Longmino](https://huggingface.co/datasets/allenai/dolma3_longmino_pool))
  14 %, [Gutenberg books](https://huggingface.co/datasets/common-pile/project_gutenberg_filtered) 10 %, code
  repositories (Stack v2 Edu) 9 %, [arXiv](https://huggingface.co/datasets/common-pile/arxiv_papers_filtered) 4 %,
  [open-access books](https://huggingface.co/datasets/common-pile/doab_filtered) 3 %,
  [US government documents](https://huggingface.co/datasets/common-pile/usgpo_filtered) 3 %,
  [UK Hansard](https://huggingface.co/datasets/common-pile/uk_hansard_filtered) 2 %; constructed long tasks
  (multi-hop questions, lookups and recall over the stage's own documents) 6 %; first-call tool rows 2.65 %
  (Toucan, Nemotron-SFT-Agentic-v4, When2Call 0.15 %); the main stage's maths, code, traces, questions and web 46 %.
- **At 64k:** science PDFs 23.5 %, books 22 %, code repositories 12 %, arXiv, open-access books and US government
  3 % each; constructed long tasks 9.5 %; TinyGSM-MIND 5, SwallowCode 3, traces 3, Flan 3 and Nemotron-CC 10 %.
- **At 256k:** books 19.5 %, science PDFs 18.75 %, US government 15 %, open-access books 10.5 %, code repositories
  7.5 %, arXiv 3.75 %; Nemotron-CC high-quality 14.1 % and DCLM-Edu 10.9 %.

**Licences of the data:** Apache-2.0 (OpenThoughts3, Toucan, Kaggle notebooks), CC BY 4.0 (DCLM-Edu and most NVIDIA
post-training, agentic and SWE sets, OpenMathInstruct-2, OpenCodeInstruct, SYNTH, When2Call), ODC-By (FineWeb-Edu,
Dolmino, the Dolma 3.5 pool, Dolma 3 Longmino, CodeIO), OpenMDW-1.1 (Nemotron-SFT-Agentic-v4), the Common Pile
sources' open licences, and NVIDIA's terms for Nemotron-CC-v2 and Nemotron-CC-Math-v1 (gated on the Hub). See each
dataset's card. **Cost:** ≈ $4,370 for this model's three stages at the spot prices paid; energy not measured.

## Reproducibility

- **Code:** commit [`dcb0d9be`](https://github.com/ksopyla/MrCogito/tree/dcb0d9be). Training
  `scripts/run_e33n.py` with the mixes in `data/mix_recipes/` (`m21_mix_v6.json` trunk, `m21_mix_v8.json` main
  stage, `m21_mix_v9.json` and `m21_mix_v9_256k.json` long stages); the tree read and the carry `nn/concept_tree.py`;
  export `scripts/export_hub_model.py`; planted numbers `scripts/e41_long_needle.py`; long documents
  `evaluation/long_context_compare.py` and `evaluation/long_context_use.py`; RULER `evaluation/run_lsa_suite.py`;
  benchmarks `evaluation/run_lm_eval_suite.py` with `evaluation/lm_eval_perceiver_ar.py`; tool tests
  `evaluation/lm_eval_tasks/` and `evaluation/rescore_tool_samples.py`; overlap `scripts/check_test_overlap.py`; speed
  `evaluation/bench_long_session.py` and `evaluation/bench_long_baselines.py`; samples `evaluation/sample_text.py`.
  The runner of the knowledge, maths and code tier, [`evaluation/compare_tier.py`](https://github.com/ksopyla/MrCogito/blob/bbd75997/evaluation/compare_tier.py),
  is at the later commit `bbd75997`.
- **W&B (public project `ksopyla/MrCogito`), training curves per stage:** the trunk in 9 parts (restarts from the
  last checkpoint), [first](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H1024L4g1s35N128_20261220_200331_e42_m490d_trunk) to
  [last](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H1024L4g1s35N128_20261222_170204_e42_m490d_trunk);
  [the main stage](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H1024L4g1s35N128_20261225_190534_e42_m490d_main);
  the long stages at [16k](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H1024L4g1s35N128_20261226_222254_e42_testread40_m490d_decay),
  [64k](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H1024L4g1s35N128_20261227_013951_e42_testread40_m490d_long) and
  [256k](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H1024L4g1s35N128_20261227_025402_e42_testread40_m490d_long).
- **In this repository:** `eval_results/` (lm-eval outputs; `tier/` with every generated reply), `long_context/`
  (per-document results and the summarisers), `ruler/`, `far_read/` (every planted-number run with its log),
  `samples/`, `references/` (every reference model's results, the comparison store, speed rows), `figures/make_figures.py`.
