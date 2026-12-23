# concept-tree-140m-12.2bt: evaluation details

The method and the full tables behind the [model card](README.md). Every number here has its raw file in this
repository (`eval_results/`, `long_context/`, `ruler/`, `samples/`), and `figures/make_figures.py` draws the card's
figures from those files. The protocol is the one of the
[concept-memory-140m-11.5bt card](https://huggingface.co/Meridian21Lab/concept-memory-140m-11.5bt/blob/main/EVALUATION.md):
same scripts, settings, documents, prompts and reference runs. The results of the other models are copied here with
a prefix, so every head-to-head can be recomputed from this repository alone: the same model before the summary
stage `base_` (`e41_base150m_` in `eval_results/`, `compare_base.json`), concept-memory-140m-11.5bt `cm_`
(`e38_mem150m_`, `compare_concept_memory.json`), topic-index-140m-11.5bt `ti_` (`e38_lsa150m_`,
`compare_topic_index.json`), catalogue-150m-11.5bt `ca_` (`e38_cat150m_`, `compare_catalogue.json`) and
full-attention-140m-11.5bt `fa_` (`e38_rope150m_`, `compare_full_attention.json`).

## Contents
1. [Harness and settings](#harness-and-settings)
2. [Models on the same first stage](#models-on-the-same-first-stage)
3. [The summary stage](#the-summary-stage)
4. [Standard benchmarks](#standard-benchmarks)
5. [Tiny-ML Leaderboard](#tiny-ml-leaderboard)
6. [Data efficiency](#data-efficiency)
7. [Long documents across models](#long-documents-across-models)
8. [Our own long-context tests](#our-own-long-context-tests)
9. [RULER](#ruler)
10. [A million tokens](#a-million-tokens)
11. [Loading with from_pretrained](#loading-with-from_pretrained)
12. [Text samples](#text-samples)
13. [What we have not measured](#what-we-have-not-measured)
14. [Training procedure](#training-procedure)
15. [Reproducibility](#reproducibility)

## Harness and settings

- **Machine:** one NVIDIA RTX 3090 (24 GB) per job. This model 2026-12-05 13:08–18:21 UTC (the board tests through the stock loader 13:21–13:28 UTC); the model before the summary stage
  2026-11-28 11:57–14:45 UTC; Meridian21's earlier models 2026-11-17 to 2026-11-21; the reference models 2026-11-17
  to 2026-11-18, Qwen3-0.6B-Base and Qwen3.5-0.8B-Base 2026-12-04, all on the same cards.
- **Benchmarks:** EleutherAI lm-evaluation-harness 0.4.11, 0-shot, all test items, max length 2,048, `acc` for
  every task. Our models through our adapter (`evaluation/lm_eval_perceiver_ar.py`, `--model perceiver_ar`), the
  others through lm-eval's stock `hf` model (`evaluation/run_lm_eval_suite.py`). Section 11 repeats the board tests
  on this model through the stock `hf` model too, loaded with `from_pretrained` from the release folder.
- **Precision:** each model in its training precision. Ours, SmolLM2-135M, Gemma 3 270M, Granite 4.0 350M,
  LFM2.5-350M-Base and the two Qwen models in bf16; Pythia-160M (trained in fp16) in fp32, because bf16 costs it about
  6 points of ARC-Easy.
- **Start of each input:** the way each model's own tokenizer starts a text; ours starts with `<|endoftext|>`, as
  every training document did.
- **The read under test** is the checkpoint's own (the tree walked top down, 64 nodes followed per level, 512 tokens
  opened from the best groups of the whole text, re-ranked by their best token): no test-time switch, the same read
  the release folder loads.
- **The whole run** is `scripts/release_evals.sh` (one checkpoint, one card, a queue of jobs).
- **Excluded references, as on the concept-memory-140m-11.5bt card:** LFM2-350M (post-trained for chat),
  MobileLLM-R1-140M-base (gated), state-space models without their CUDA kernels. Qwen3-0.6B-Base and
  Qwen3.5-0.8B-Base (4–5× our size) are added on this card as the strongest open base models under 1B parameters
  with long windows; they appear in the long-document and RULER tables and the full benchmark table.

## Models on the same first stage

This model, concept-memory-140m-11.5bt, topic-index-140m-11.5bt, catalogue-150m-11.5bt and
full-attention-140m-11.5bt share their first training stage's data (8.0B tokens of `m21mix_v2` at 4k-token rows, the
same shards in the same order) and their layer stack; this model and concept-memory-140m-11.5bt share the very same
weights at the end of that stage. After it the four earlier models read the original mix's stages 2 and 3 (3.5B
tokens) with their own reading layers; this model read the revised mix with recall rows (`m21mix_v4`, the same
sources and shares plus 3–5 % recall rows) with concept memory's read, then the 256k stage and the summary stage with
the tree read. So the comparison mixes the read with 1.1B tokens of extra and different training: it says where this
model stands, not which part of the difference the read makes. "Before the summary stage" is this model at the end
of stage 4 (not released), the comparison that isolates the summary stage.

| Test | Unit, direction | **concept-tree-140m-12.2bt** | before the summary stage | concept-memory-140m-11.5bt | topic-index-140m-11.5bt | catalogue-150m-11.5bt | full-attention-140m-11.5bt |
|---|---|---:|---:|---:|---:|---:|---:|
| Training tokens | | 12.2B | 11.8B | 11.5B | 11.5B | 11.5B | 11.5B |
| RULER at 4k, mean of 13 | share found ↑ | **0.578** | 0.564 | 0.488 | 0.541 | 0.433 | 0.459 |
| RULER at 8k | share found ↑ | 0.532 | 0.514 | 0.439 | **0.540** | 0.407 | 0.407 |
| RULER at 16k | share found ↑ | **0.443** | 0.399 | 0.373 | 0.439 | 0.356 | 0.255 |
| RULER at 32k | share found ↑ | **0.433** | 0.374 | 0.319 | 0.390 | 0.287 | 0.202 |
| Long documents, 61k context, cross-model test | bits per byte ↓ | **0.789** | 0.790 | 0.795 | 0.797 | 0.808 | 0.812 |
| Same, our tokens, 64k spans (55 documents) | nats per token ↓ | **2.276** | 2.280 | 2.293 | 2.299 | 2.333 | 2.344 |
| Our tokens, 16k spans (120 documents) | nats per token ↓ | **2.116** | 2.123 | 2.126 | 2.129 | 2.147 | 2.139 |
| Our tokens, 128k spans, whole document (15) | nats per token ↓ | **2.367** | 2.374 | 2.451 | 2.426 | 2.441 | 2.421 |
| Gain from far context, 1k → 61k, cross-model test | bits per byte ↑ | **0.054** | 0.054 | 0.051 | 0.049 | 0.042 | 0.037 |
| Cost of switching the far read off, 64k | nats per token | 0.290 | 0.294 | 0.287 | 0.308 | 0.277 | — (no separate read) |
| Cost of reading the far past through the summaries alone, 64k | nats per token ↓ | **0.189** | 0.242 | — | — | — | — |
| Grammar (BLiMP) | % ↑ | 80.37 ± 0.14 | 79.99 ± 0.14 | 80.56 ± 0.14 | 80.11 ± 0.14 | **80.64** ± 0.14 | 80.13 ± 0.14 |
| Mean of 7 core tasks | % ↑ | 46.16 | 46.33 | 46.22 | 46.46 | **46.54** | 46.21 |
| ARC-Easy (board run) | % ↑ | 49.20 ± 1.03 | 48.78 ± 1.03 | 48.95 ± 1.03 | 48.40 ± 1.03 | **50.42** ± 1.03 | 49.75 ± 1.03 |
| WikiText-2 | byte perplexity ↓ | 1.954 | 1.951 | **1.950** | **1.950** | 1.954 | 1.955 |

**Paired differences, this model minus each other model** (95 % bootstrap over the test items: documents for long
text, prompts for RULER; paired wherever both models saw the same items; − is better for losses, + for RULER):

| Test | Unit, direction | − before the summary stage | − concept memory | − topic index | − catalogue | − full attention |
|---|---|---:|---:|---:|---:|---:|
| RULER at 4k | share found ↑ | +0.013 [+0.001, +0.025] | +0.089 [+0.071, +0.107] | +0.037 [+0.019, +0.055] | +0.145 [+0.125, +0.167] | +0.119 [+0.098, +0.138] |
| RULER at 8k | share found ↑ | +0.018 [+0.006, +0.031] | +0.093 [+0.076, +0.109] | −0.008 [−0.027, +0.010] | +0.125 [+0.105, +0.145] | +0.125 [+0.105, +0.144] |
| RULER at 16k | share found ↑ | +0.044 [+0.030, +0.059] | +0.070 [+0.052, +0.088] | +0.004 [−0.016, +0.024] | +0.086 [+0.066, +0.107] | +0.188 [+0.168, +0.207] |
| RULER at 32k ¹ | share found ↑ | +0.060 [+0.045, +0.074] | +0.115 [+0.094, +0.134] | +0.043 [+0.024, +0.062] | +0.146 [+0.125, +0.166] | +0.232 [+0.210, +0.252] |
| Long documents, 61k, cross-model test | bits per byte ↓ | −0.002 [−0.002, −0.001] | −0.006 [−0.008, −0.004] | −0.008 [−0.010, −0.006] | −0.020 [−0.024, −0.016] | −0.024 [−0.031, −0.017] |
| Our tokens, 64k spans, whole span | nats per token ↓ | −0.005 [−0.007, −0.002] | −0.018 [−0.023, −0.012] | −0.023 [−0.028, −0.018] | −0.057 [−0.067, −0.047] | −0.068 [−0.088, −0.050] |
| Our tokens, 16k spans, whole span | nats per token ↓ | −0.007 [−0.008, −0.005] | −0.010 [−0.013, −0.006] | −0.013 [−0.017, −0.009] | −0.031 [−0.036, −0.027] | −0.022 [−0.027, −0.018] |
| Our tokens, 128k spans, whole document | nats per token ↓ | −0.008 [−0.011, −0.005] | −0.085 [−0.096, −0.072] | −0.059 [−0.071, −0.048] | −0.075 [−0.092, −0.060] | −0.054 [−0.078, −0.034] |
| Summaries-only read, 64k | nats per token ↓ | −0.058 [−0.070, −0.047] | — | — | — | — |

¹ At 32k, concept-memory-140m-11.5bt's run drew different needles for 8 of the 13 tasks (see the topic-index-140m-11.5bt
card), so those 8 are compared unpaired, each model's prompts resampled on their own.

**Reading it.** On long text this model is ahead of all four earlier models at every length tested: 0.010–0.031 nats
per token on 16k documents, 0.018–0.068 on 64k and 0.054–0.085 on 128k (better on all 15 documents against each),
and 0.006–0.024 bits per byte on the cross-model test. On RULER it is ahead of concept-memory-140m-11.5bt,
catalogue-150m-11.5bt and full-attention-140m-11.5bt at every length and of topic-index-140m-11.5bt at 4k and 32k,
level with it at 8k and 16k; topic-index-140m-11.5bt and concept-memory-140m-11.5bt stay ahead on needles among
look-alike keys (multi-key 2 at 8k: 0.77 and 0.84 against 0.62). On the short tests the six columns are level (BLiMP
79.99–80.64 %, the 7-task mean 46.16–46.54 %); LAMBADA is lower than three of them (31.3 % against 33.2–33.3 %;
full-attention-140m-11.5bt 31.3 %). Against the model before the summary stage the differences are the summary
stage's own: RULER +0.013 to +0.060, long documents 0.005–0.008 nats per token better, and the summaries-only read
0.058 better at 64k. The data after stage 1 differ between this model and the four earlier ones, so this table does
not separate the tree read from the revised mix; one seed of each model.

## The summary stage

Before the summary stage, a summary was a plain average that training never needed: the best 512 earlier tokens
were always opened, and the summaries filled in the rest. Read through the summaries alone, the model then recovered
17 % of what the far past is worth at 64k (the far past lowers the loss by 0.294 nats per token; the summaries-only
read keeps 0.051 of that). The stage reads two fifths of its rows **exactly the way that test reads** (every level of
the tree, nothing opened) and three fifths normally, and trains every weight by next-word prediction; the summaries
themselves have no weights, so what learns is how the model writes its keys and values and how it reads them.

The recipe came from 1–2-hour runs on one RTX 3090, each measured on the release documents at 64k (both reads
against the model before the stage): a fifth of the rows read through the summaries gained 0.015 on that read for a
0.001 cost to the normal read, two fifths 0.022 for 0.0025, three fifths 0.028 for 0.0056; more rows kept paying;
natural long documents beat the same rows mixed with constructed lookups on both reads; averaging two runs in
different orders, then blending the average back toward the start, removed the normal read's cost on the smaller
pools. The final recipe: the mixed pool (single long documents 80 %: Gutenberg books, US government documents,
open-access books; science PDFs, code repositories and arXiv papers 20 %), 1,500 rows of 131,072 tokens per run
(a third of the pool's 4,562 rows, no row twice), two runs with different data seeds, averaged weight by weight. At
1,500 rows the plain average is already ahead of the model before the stage on both reads, so it is released without a blend: a blend
moves it back toward a model that is behind on both.

Each recipe minus the model before the stage, on the held-out long documents (loss on each document's last part, nats per token; − is better; 95 % bootstrap over the 55 documents at 64k and the 15 at 128k). *Normal* is the read the model uses; *summaries only* is the test read, every level of the tree with nothing opened. Every row of every run is 131,072 tokens long; the first three are short screens of 180 rows on the older mix with constructed lookups. Raw files and the script that redraws the table: [`long_context/summary_stage/`](long_context/summary_stage/ladder.py).

| Recipe (from the model before the stage) | 64k normal | 64k summaries only | 128k normal | 128k summaries only |
|---|---:|---:|---:|---:|
| a fifth of the rows summaries-only, 180 rows, old mix | +0.0013 [+0.0001, +0.0024] | −0.0161 [−0.0187, −0.0137] | +0.0044 [+0.0023, +0.0065] | −0.0162 [−0.0203, −0.0123] |
| two fifths, 180 rows, old mix | +0.0028 [+0.0017, +0.0038] | −0.0233 [−0.0272, −0.0196] | +0.0060 [+0.0040, +0.0080] | −0.0236 [−0.0312, −0.0173] |
| three fifths, 180 rows, old mix | +0.0058 [+0.0044, +0.0073] | −0.0294 [−0.0348, −0.0244] | +0.0117 [+0.0089, +0.0147] | −0.0291 [−0.0414, −0.0205] |
| two fifths, natural documents, 360 rows | +0.0020 [+0.0004, +0.0036] | −0.0320 [−0.0379, −0.0264] | +0.0064 [+0.0043, +0.0083] | −0.0336 [−0.0444, −0.0248] |
| … 540 rows | +0.0044 [+0.0029, +0.0058] | −0.0381 [−0.0458, −0.0310] | +0.0063 [+0.0034, +0.0096] | −0.0415 [−0.0565, −0.0305] |
| … 720 rows | +0.0018 [+0.0001, +0.0034] | −0.0409 [−0.0492, −0.0329] | +0.0054 [+0.0031, +0.0078] | −0.0415 [−0.0560, −0.0305] |
| … 879 rows (half the natural pool) | +0.0020 [+0.0003, +0.0037] | −0.0438 [−0.0526, −0.0352] | +0.0030 [+0.0000, +0.0058] | −0.0453 [−0.0621, −0.0329] |
| two runs of 879, averaged, blended 85 % | −0.0013 [−0.0027, +0.0001] | −0.0420 [−0.0497, −0.0344] | −0.0008 [−0.0030, +0.0013] | −0.0447 [−0.0595, −0.0342] |
| two fifths, mixed pool, 879 rows | +0.0000 [−0.0016, +0.0016] | −0.0446 [−0.0531, −0.0364] | +0.0023 [−0.0000, +0.0051] | −0.0460 [−0.0587, −0.0357] |
| … 1,500 rows (seed 42) | −0.0013 [−0.0033, +0.0009] | −0.0542 [−0.0656, −0.0435] | −0.0034 [−0.0063, −0.0001] | −0.0570 [−0.0737, −0.0446] |
| … 1,500 rows (seed 43) | −0.0024 [−0.0047, −0.0001] | −0.0566 [−0.0691, −0.0453] | −0.0054 [−0.0102, −0.0014] | −0.0588 [−0.0761, −0.0443] |
| **the two 1,500-row runs averaged: this model** | −0.0047 [−0.0068, −0.0025] | −0.0580 [−0.0700, −0.0467] | −0.0079 [−0.0113, −0.0045] | −0.0615 [−0.0785, −0.0482] |

## Standard benchmarks

Accuracy in %, higher is better, ± standard error from the harness. In brackets: EleutherAI's own published
zero-shot results for Pythia-160M (quoted).

| Benchmark | Chance | **concept-tree-140m-12.2bt** · 12.2B | before the summary stage · 11.8B | concept-memory-140m-11.5bt · 11.5B | SmolLM2-135M · 252B | SmolLM2-135M · ≈2T (final) | Pythia-160M · 300B | LFM2.5-350M-Base · 28T | Qwen3-0.6B-Base · 36T | Qwen3.5-0.8B-Base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BLiMP, 67 sets | 50 | 80.37 ± 0.14 | 79.99 ± 0.14 | 80.56 ± 0.14 | 79.72 ± 0.14 | 80.15 ± 0.14 | 77.48 ± 0.14 | 80.17 ± 0.14 | **82.06 ± 0.13** | 81.22 ± 0.14 |
| ARC-Easy | 25 | 49.2 ± 1.0 | 48.8 ± 1.0 | 49.0 ± 1.0 | 61.6 | 64.3 | 43.6 (43.52) | 70.0 | 65.2 | **70.6** |
| ARC-Challenge | 25 | 21.0 ± 1.2 | 21.2 ± 1.2 | 21.2 ± 1.2 | 27.1 | 28.0 | 19.5 (18.8) | 38.2 | 33.4 | **38.3** |
| HellaSwag | 25 | 29.9 ± 0.5 | 30.0 ± 0.5 | 29.9 ± 0.5 | 32.6 | 35.5 | 28.4 | 37.1 | 41.1 | **41.9** |
| LAMBADA (OpenAI) | ≈0 | 31.3 ± 0.6 | 32.2 ± 0.7 | 33.2 ± 0.7 | 35.0 | 43.0 | 35.4 (32.8) | 35.8 | **53.7** | 50.8 |
| PIQA | 50 | 62.4 ± 1.1 | 62.7 ± 1.1 | 62.8 ± 1.1 | 65.9 | 68.6 | 62.3 (62.7) | 66.6 | 70.0 | **70.1** |
| SciQ | 25 | 77.5 ± 1.3 | 77.5 ± 1.3 | 77.0 ± 1.3 | 80.4 | 84.1 | 75.4 (74.1) | 90.1 | 93.3 | **94.5** |
| WinoGrande | 50 | 51.8 ± 1.4 | 51.9 ± 1.4 | 50.4 ± 1.4 | 50.9 | 53.6 | 51.2 (53.1) | 55.6 | 58.6 | **60.1** |
| **Mean of the 7 above** | 28.6 | 46.2 | 46.3 | 46.2 | 50.5 | 53.9 | 45.1 | 56.2 | 59.3 | **60.9** |
| WikiText-2 byte perplexity ↓ | — | 1.954 | 1.951 | 1.950 | 1.873 | 1.799 | 1.924 | 2.112 | **1.728** | 1.738 |
| WikiText-2 bits per byte ↓ | — | 0.966 | 0.964 | 0.964 | 0.905 | 0.848 | 0.944 | 1.078 | **0.789** | 0.797 |

The 7-task mean uses ARC-Easy from the 7-task run (49.20 %); the board run scored the same. topic-index-140m-11.5bt, catalogue-150m-11.5bt and full-attention-140m-11.5bt are in the table of
section 2.

## Tiny-ML Leaderboard

The [board](https://huggingface.co/spaces/Glint-Research/Tiny-ML-Leaderboard) ranks by `quality × (1 + 0.5 · t)`,
where quality is the mean of BLiMP, ARC-Easy and a WikiText score normalised over the board, and t is a size bonus
from 0 (the largest entry) to 1 (the smallest). `evaluation/tiny_ml_board.py` reproduces the formula on the snapshot
of 2026-11-14 (`evaluation/leaderboards/tiny_ml_board_20261114.json`); each of our rows is placed on its own.

| Place | Model | Organisation | Size | Training tokens | BLiMP % ↑ | ARC-Easy % ↑ | WikiText-2 byte ppl ↓ | Quality | Board score |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Tiny Chick 10M V3 | kurcontko.dev | 9.6M | 24.6B | 77.76 | 59.60 | 2.335 | 77.8 | 87.7 |
| 2 | Tiny Chick 10M V2.1 | kurcontko.dev | 9.6M | 16.3B | 76.79 | 53.79 | 2.342 | 75.5 | 85.2 |
| 3 | Tiny Chick 10M V2 | kurcontko.dev | 9.6M | 16.3B | 76.99 | 50.21 | 2.364 | 74.3 | 83.8 |
| 4 | Slayer139 1.02 | Fabryka AI | 139.3M | 24.0B | 79.22 | 65.91 | 1.862 | 81.7 | 83.4 |
| (4) | *SmolLM2-135M, final (our run)* | | 134.5M | ≈2T | 80.15 | 64.27 | 1.799 | 81.5 | 83.2 |
| 5 | Boris-2-Think | opencerebral | 143.7M | 200B | 82.09 | 63.93 | 1.967 | 81.7 | 83.2 |
| 6 | Slayer149-ARC | Fabryka AI | 149.3M | 31B | 78.38 | 66.58 | 1.907 | 81.5 | 82.9 |
| 7 | Tiny Chick 10M | kurcontko.dev | 9.6M | 8.3B | 75.12 | 48.53 | 2.287 | 73.3 | 82.7 |
| 8 | Slayer139 1.01 | Fabryka AI | 139.3M | 23.7B | 79.13 | 63.09 | 1.878 | 80.7 | 82.3 |
| (9) | *SmolLM2-135M, 252B checkpoint (our run)* | | 134.5M | 252B | 79.72 | 61.62 | 1.873 | 80.4 | 82.1 |
| 9 | Glint-2 | glintresearch | 1.1M | ≈300B | 74.54 | 36.20 | 3.127 | 67.2 | 81.7 |
| 10 | Boris-2 | opencerebral | 143.7M | 200B | 81.13 | 59.76 | 1.895 | 80.2 | 81.7 |
| (11) | *SmolLM2-135M, 503B checkpoint (our run)* | | 134.5M | 503B | 79.62 | 59.97 | 1.861 | 79.9 | 81.6 |
| 11 | JugnuLM-110M-R2+ | altslate | 110.0M | 25B | 82.52 | 55.13 | 1.873 | 79.2 | 81.5 |
| 12 | GPT-X2-125M | axiomiclabs | 125.0M | 75B | 81.28 | 57.07 | 1.860 | 79.5 | 81.4 |
| 13 | Haidass-143M-v1 | DALab | 143.0M | 100B | 79.05 | 60.23 | 1.889 | 79.7 | 81.2 |
| 14 | Slayer149 Balanced ARC-E fine-tune | Fabryka AI | 149.3M | — | 79.98 | 59.34 | 1.897 | 79.7 | 81.0 |
| 15 | Slayer139 base | Fabryka AI | 139.3M | 23.7B | 79.41 | 57.58 | 1.875 | 78.9 | 80.5 |
| 16 | JugnuLM-53M | altslate | 53.0M | 12B | 78.14 | 51.43 | 2.040 | 76.0 | 80.5 |
| 17 | Supra2.1-Ultra-Preview-001 | supralabs | 230.0M | 40.4B | 82.24 | 57.11 | 1.930 | 79.6 | 79.6 |
| 18 | Supra-50M-Instruct | supralabs | 51.8M | 20B | 76.30 | 52.20 | 2.560 | 74.3 | 78.7 |
| 19 | GoLLeM-v5 128M | Fabryka AI | 122.8M | 24.9B | 79.09 | 53.24 | 2.254 | 76.3 | 78.2 |
| 20 | Glint-1.3 (merged) | glintresearch | 982K | 100B | 68.70 | 32.50 | 3.080 | 64.1 | 78.2 |
| (21) | *catalogue-150m-11.5bt* | | 145.6M | 11.5B | 80.64 | 50.42 | 1.954 | 76.7 | 78.1 |
| 21 | Ivme-Conversate-v3-Base | ivmelabs | 24.8M | ≈15B | 78.49 | 39.02 | 2.136 | 71.7 | 78.1 |
| 22 | Supra-50M-Base | supralabs | 51.8M | 20B | 76.30 | 46.00 | 2.040 | 73.5 | 78.0 |
| (23) | *full-attention-140m-11.5bt* | | 141.5M | 11.5B | 80.13 | 49.75 | 1.955 | 76.3 | 77.8 |
| **23** | **concept-tree-140m-12.2bt (this model)** | **Meridian21 Lab** | **141.5M** | **12.2B** | **80.37** | **49.20** | **1.954** | **76.2** | **77.7** |
| 24 | GPT-S-5M | axiomiclabs | 5.2M | 25B | 72.27 | 35.69 | 2.570 | 67.4 | 77.7 |
| (24) | *concept-memory-140m-11.5bt* | | 141.5M | 11.5B | 80.56 | 48.95 | 1.950 | 76.2 | 77.7 |
| 25 | Glint-2.3 | glintresearch | 1.7M | 10B | 67.30 | 36.00 | 3.051 | 64.8 | 77.6 |
| 26 | Zedev-134M-Fudas | meridianmrm | 134.0M | 20.7B | 81.69 | 46.38 | 1.880 | 76.0 | 77.6 |
| (26) | *topic-index-140m-11.5bt* | | 141.5M | 11.5B | 80.11 | 48.40 | 1.950 | 75.9 | 77.4 |
| 27 | Hydrion-v1-Base | opengcm | 114.1M | ≈2.5B | 80.08 | 47.26 | 2.040 | 75.2 | 77.4 |
| 28 | GoLLeM-v5 64M | Fabryka AI | 62.9M | 24.9B | 76.16 | 48.19 | 2.347 | 73.4 | 77.2 |
| 29 | Ivme-Conversate-v2-Base | ivmelabs | 23.9M | ≈12.85B | 75.09 | 39.98 | 2.225 | 70.6 | 77.1 |
| 30 | GoLLeM-v5 64M (v1 recipe) | Fabryka AI | 62.9M | 13.1B | 75.83 | 47.94 | 2.372 | 73.1 | 77.0 |
| 31 | Pollock 1.5 Mini LM 128M | Fabryka AI | 127.4M | 21.50B | 78.50 | 47.73 | 1.944 | 75.1 | 76.9 |
| 32 | Glint-2.3-Mini | glintresearch | 1.1M | 10B | 62.27 | 36.20 | 3.122 | 63.1 | 76.8 |
| 33 | Qielbas Tiny 6M | labqoat | 6.1M | 3B | 73.25 | 36.24 | 3.069 | 66.8 | 76.6 |
| 34 | Hummingbird-V2 | juinron | 9.6M | 10B | 72.90 | 38.85 | 2.955 | 67.8 | 76.5 |
| 35 | TextModel-v1 | benchlabs | 122.7M | 1.64B | 80.31 | 49.71 | 2.628 | 74.6 | 76.5 |
| 36 | GoLLeM-v5 32M | Fabryka AI | 31.6M | 16B | 73.48 | 44.44 | 2.539 | 70.8 | 76.5 |
| 37 | Gros-Michel-90m-Base-v2 | finnianx | 95.0M | 9B | 80.20 | 43.18 | 2.080 | 73.8 | 76.4 |
| 38 | Michel-Nano-v2 | finnianx | 9.9M | 6.5B | 72.52 | 35.90 | 2.460 | 67.8 | 76.4 |
| 39 | MicroSupra-1k | supralabs | 1K | — | 58.61 | 26.39 | 11.270 | 50.9 | 76.3 |
| 40 | min-spark | minimalabs | 5.8M | 10B | 69.19 | 37.08 | 2.775 | 66.4 | 76.3 |
| 41 | ObsidianSmall-Base | dreamw | 8.7M | 4B | 71.89 | 33.29 | 2.467 | 66.7 | 75.5 |
| 42 | Gros-Michel-90m-Base | finnianx | 91.1M | 6.5B | 78.35 | 41.50 | 2.070 | 72.6 | 75.4 |
| 43 | GoLLeM-v5 16M | Fabryka AI | 17.4M | 16B | 70.08 | 40.91 | 2.675 | 68.2 | 75.3 |
| 44 | Cagliari-114M | meridianmrm | 114.0M | 5.24B | 80.22 | 38.30 | 1.960 | 72.5 | 74.6 |
| (44) | *Pythia-160M, final (our run, fp32; over the 150M cap)* | | 162.3M | 300B | 77.48 | 43.64 | 1.924 | 73.5 | 74.5 |
| 45 | KeyLM-75M-Instruct | minimalabs | 75.0M | ≈18B | 76.02 | 39.10 | 2.170 | 70.8 | 74.0 |
| 46 | Michel-Micro | finnianx | 28.4M | 2.6B | 69.75 | 38.59 | 2.300 | 68.2 | 73.9 |

The first 46 places of 101 shown (with this model added), plus our runs of other models in brackets and italics, each
at the place it gets on its own; the full snapshot is in the file above.

By quality alone (no size bonus) the model is 14th of 101; on grammar alone, 8th. Of the board entries that report
15B training tokens or fewer, three place above it (Tiny Chick 10M, JugnuLM-53M and Ivme-Conversate-v3-Base).
ARC-Easy is the test that moves the rank most, as for the other models on the same first stage:
catalogue-150m-11.5bt places 21st, full-attention-140m-11.5bt 23rd, concept-memory-140m-11.5bt 24th,
topic-index-140m-11.5bt 26th.

## Data efficiency

| Test | **This model** at 12.2B | concept-memory-140m-11.5bt at 11.5B | Pythia-160M at 10.5B | at 12.6B | at 300B (final) | SmolLM2-135M at 252B | at 503B | at ≈2T (final) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Grammar (BLiMP) % ↑ | 80.37 | 80.56 | 77.94 | 78.28 | 77.48 | 79.72 | 79.62 | 80.15 |
| Science quiz (ARC-Easy) % ↑ | 49.20 | 48.95 | 42.59 | 42.76 | 43.64 | 61.62 | 59.97 | 64.27 |
| WikiText-2 byte perplexity ↓ | 1.954 | 1.950 | 2.044 | 2.024 | 1.924 | 1.873 | 1.861 | 1.799 |
| Mean of 7 core tasks % ↑ | 46.2 | 46.2 | 42.1 | 43.2 | 45.1 | 50.5 | — | 53.9 |

Pythia-160M checkpoints scored in fp32 (steps 1,000 to 143,000 at 2,097,152 tokens per step, 2.1B to 300B tokens);
SmolLM2-135M from `HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints` (branches `step-240000` and `step-480000`,
1,048,576 tokens per step) and the final model. All of them are the concept-memory-140m-11.5bt card's runs, reused
unchanged.

- **Same budget:** ahead of Pythia-160M at 10.5–12.6B tokens on every test.
- **Tokens to match** (log-linear between Pythia's checkpoints): not reached by 300B tokens for grammar or the science
  quiz; 34.1B tokens (2.8× ours) for WikiText. SmolLM2-135M is below this model's grammar score at all three
  checkpoints.
- **What it does not separate:** architecture from data. The comparison with Pythia is mostly data (the Pile, 2020,
  against 2024–2025 filtered web and educational text); full-attention-140m-11.5bt, on the first stage and mix of the
  earlier models, lands within 0.6 points of this model on every test here, so on these tests the read costs or gains
  nothing measurable.

## Long documents across models

`evaluation/long_context_compare.py`: 55 spans of 64k SmolLM2 tokens from held-out documents of five sources; the
target is the last 4,096 tokens of each span (≈16 KB of text), scored in bits per byte so every tokenizer is judged
on the same characters; the context before the target is cut to each budget, and a model past its maximum length
reads sliding windows of that length (its larger budgets repeat that value). Intervals: 95 % bootstrap over
documents. `python long_context/summarise_compare.py compare_ours.json …` prints these tables from the files.

| Model | Params | Max length | 1k | 4k | 16k | 28k | whole document | saved, 1k → most context | docs better with more | another document's far past |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| concept-tree-140m-12.2bt (this model) | 141.5M | 65,536 | 0.842 | 0.825 | 0.812 | 0.804 | 0.789 | 0.054 [0.039, 0.070] | 98 % | 0.828 |
| concept-tree-140m-12.2bt before the summary stage | 141.5M | 65,536 | 0.845 | 0.827 | 0.814 | 0.806 | 0.790 | 0.054 [0.040, 0.071] | 98 % | 0.829 |
| concept-memory-140m-11.5bt | 141.5M | 65,536 | 0.846 | 0.828 | 0.816 | 0.808 | 0.795 | 0.051 [0.037, 0.067] | 96 % | 0.832 |
| topic-index-140m-11.5bt | 141.5M | 65,536 | 0.845 | 0.828 | 0.816 | 0.809 | 0.797 | 0.049 [0.035, 0.065] | 93 % | 0.834 |
| catalogue-150m-11.5bt | 145.6M | 65,536 | 0.850 | 0.835 | 0.825 | 0.820 | 0.808 | 0.042 [0.030, 0.056] | 93 % | 0.842 |
| full-attention-140m-11.5bt | 141.5M | 65,536 | 0.849 | 0.832 | 0.821 | 0.815 | 0.812 | 0.037 [0.027, 0.049] | 100 % | 0.835 |
| SmolLM2-135M at 252B tokens (step 240,000) | 134.5M | 2,048 | 0.933 (limit) | — | — | — | — | 0.000 [0.000, 0.000] | 0 % | 0.932 |
| SmolLM2-135M | 134.5M | 8,192 | 0.851 | 0.835 | 0.832 (limit) | — | — | 0.018 [0.014, 0.024] | 95 % | 0.836 |
| Pythia-160M | 162.3M | 2,048 | 0.942 (limit) | — | — | — | — | 0.000 [0.000, 0.000] | 0 % | 0.941 |
| Gemma 3 270M | 268.1M | 32,768 | 0.843 | 0.825 | 0.812 | 0.805 | 0.805 (limit) | 0.038 [0.029, 0.049] | 96 % | 0.827 |
| Granite 4.0 350M base | 352.4M | 32,768 | 0.817 | 0.797 | 0.783 | 0.776 | 0.776 (limit) | 0.041 [0.033, 0.051] | 100 % | 0.798 |
| LFM2.5-350M-Base | 354.5M | 32,768 | 0.893 | 0.879 | 0.912 | 0.928 | 0.928 (limit) | −0.035 [−0.051, −0.020] | 22 % | 0.933 |
| Qwen3-0.6B-Base | 596.0M | 32,768 | 0.777 | 0.757 | 0.741 | 0.733 | 0.732 (limit) | 0.045 [0.036, 0.056] | 98 % | 0.759 |
| Qwen3.5-0.8B-Base | 752.4M | 262,144 | 0.780 | 0.759 | 0.740 | 0.730 | 0.711 | 0.069 [0.054, 0.085] | 100 % | 0.757 |

Each model with the most of the document it can take, against concept-tree-140m-12.2bt (this model) with the whole document:

| Model | its bits per byte | concept-tree-140m-12.2bt (this model) | difference (+ = concept-tree-140m-12.2bt (this model) better) | documents where concept-tree-140m-12.2bt (this model) is better |
|---|---:|---:|---:|---:|
| concept-tree-140m-12.2bt before the summary stage | 0.790 | 0.789 | +0.002 [+0.001, +0.002] | 67 % |
| concept-memory-140m-11.5bt | 0.795 | 0.789 | +0.006 [+0.004, +0.008] | 76 % |
| topic-index-140m-11.5bt | 0.797 | 0.789 | +0.008 [+0.006, +0.010] | 85 % |
| catalogue-150m-11.5bt | 0.808 | 0.789 | +0.020 [+0.016, +0.024] | 98 % |
| full-attention-140m-11.5bt | 0.812 | 0.789 | +0.024 [+0.017, +0.030] | 89 % |
| SmolLM2-135M at 252B tokens (step 240,000) | 0.933 | 0.789 | +0.144 [+0.120, +0.170] | 98 % |
| SmolLM2-135M | 0.832 | 0.789 | +0.044 [+0.026, +0.063] | 85 % |
| Pythia-160M | 0.942 | 0.789 | +0.153 [+0.131, +0.177] | 96 % |
| Gemma 3 270M | 0.805 | 0.789 | +0.016 [−0.000, +0.031] | 56 % |
| Granite 4.0 350M base | 0.776 | 0.789 | −0.013 [−0.028, +0.003] | 40 % |
| LFM2.5-350M-Base | 0.928 | 0.789 | +0.139 [+0.115, +0.163] | 95 % |
| Qwen3-0.6B-Base | 0.732 | 0.789 | −0.056 [−0.071, −0.042] | 9 % |
| Qwen3.5-0.8B-Base | 0.711 | 0.789 | −0.077 [−0.091, −0.064] | 2 % |

LFM2.5-350M-Base at its best context (4k, 0.879) against this model with the whole document: +0.090 [0.066, 0.114],
this model better on 89 % of documents. Reference rows are the concept-memory-140m-11.5bt card's runs (same spans,
same script); Qwen3-0.6B-Base and Qwen3.5-0.8B-Base were run on 2026-12-04 with the same script on the same spans;
`long_context/compare_*.json`. Scale: gzip -9 needs 2.49 bits per byte on the same targets, xz -9e 1.97, bzip2 -9
1.77.

## Our own long-context tests

`evaluation/long_context_use.py` on the same held-out documents in our own tokens: mean loss in nats per token on
the last 4,096 tokens of 16k, 64k and 128k spans (lower is better), and how much it changes when the context is cut
to the last 1k, 4k, 16k or 61k tokens, when the far read is switched off (the window alone), when the summaries are
switched off (the window and the opened tokens only), when the far past is read through the summaries alone (the
window and the summaries of every level, nothing opened), and when the far past comes from another document of the
same source. Positive = worse than the whole span. `python long_context/summarise.py <file>` prints the per-source
detail and the intervals.

**At 64k** (55 documents; the other models' values from their own runs on the same documents):

| variant | this model | worse than its full context by [95 %] | docs worse | before the summary stage | concept memory | topic index | catalogue | full attention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 (n=55) | 2.430 | +0.155 [+0.114, +0.201] | 98 % | 2.437 | 2.441 | 2.439 | 2.454 | 2.451 |
| 4096 (n=55) | 2.380 | +0.105 [+0.072, +0.141] | 93 % | 2.386 | 2.390 | 2.390 | 2.410 | 2.402 |
| 16384 (n=55) | 2.343 | +0.067 [+0.042, +0.096] | 85 % | 2.348 | 2.354 | 2.355 | 2.381 | 2.368 |
| 61439 (n=55) | 2.276 | — | | 2.280 | 2.293 | 2.299 | 2.333 | 2.344 |
| off (n=55) | 2.565 | +0.290 [+0.222, +0.367] | 100 % | 2.574 | 2.580 | 2.606 | 2.610 | — |
| summaries off (n=55) | 2.341 | +0.066 [+0.060, +0.072] | 100 % | 2.349 | 2.361 | — | — | — |
| summaries only (n=55) | 2.465 | +0.189 [+0.136, +0.252] | 100 % | 2.523 | — | — | — | — |
| swap (n=55) | 2.390 | +0.114 [+0.085, +0.148] | 100 % | 2.393 | 2.400 | 2.406 | 2.429 | 2.409 |

Rows: the context before the target (1k … the whole 61,439 tokens), "off" (the far read switched off on the full
span: the window alone), "summaries off" (the window and the opened tokens), "summaries only" (the window and the
summaries of every level, nothing opened) and "swap" (own last 4k + another document's 57k). "Worse than full" is
this model's own cost.

**At 16k** (120 documents, 12,287 tokens of full context): full 2.116 nats per token (before the summary stage 2.123,
concept memory 2.126, topic index 2.129, catalogue 2.147, full attention 2.139); cut to 4k +0.043 [0.035, 0.051];
cut to 1k +0.095 [0.081, 0.111] (98 % of documents worse); another document's far past +0.053; far read off +0.267
[0.219, 0.323]; summaries off +0.019; summaries only +0.157 [0.120, 0.198] (before the summary stage +0.204).

**At 128k** (15 documents: 4 books, 8 DOAB, 2 US GPO, 1 arXiv):

| variant | this model | worse than its full context by [95 %] | docs worse | before the summary stage | concept memory | topic index | catalogue | full attention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 (n=15) | 2.432 | +0.066 [+0.032, +0.106] | 80 % | 2.442 | 2.441 | 2.440 | 2.459 | 2.452 |
| 16384 (n=15) | 2.401 | +0.035 [+0.010, +0.066] | 73 % | 2.410 | 2.409 | 2.410 | 2.436 | 2.420 |
| 61440 (n=15) | 2.374 | +0.007 [−0.004, +0.024] | 47 % | 2.384 | 2.391 | 2.395 | 2.421 | 2.406 |
| 126975 (n=15) | 2.367 | — | | 2.374 | 2.451 | 2.426 | 2.441 | 2.421 |
| off (n=15) | 2.628 | +0.261 [+0.188, +0.350] | 100 % | 2.644 | 2.645 | 2.671 | 2.675 | — |
| summaries off (n=15) | 2.468 | +0.101 [+0.085, +0.121] | 100 % | 2.480 | — | — | — | — |
| summaries only (n=15) | 2.543 | +0.177 [+0.125, +0.238] | 100 % | 2.605 | — | — | — | — |
| swap (n=14) | 2.598 | +0.081 [+0.052, +0.111] | 93 % | 2.604 | 2.683 | 2.646 | 2.666 | 2.613 |

The arXiv document has no swap row: no other arXiv validation document is long enough to donate 123k tokens.

- **The far past is used:** from 1k of context to all 61k, 0.155 nats per token, worse with less context on 98 % of
  documents; another document's far past scores worse than a 4k cut (+0.114 against +0.105), worse than the real past
  on every document.
- **The summaries carry a third of the far past:** read through the summaries alone, the far past still lowers the
  loss by 0.101 of the 0.290 it is worth at 64k, 35 % (17 % before the summary stage); 41 % at 16k (25 %) and 32 % at
  128k (14 %).
- **The summaries add to the opened tokens, more with length:** switching them off (the window and the opened tokens
  only) costs 0.019 at 16k, 0.066 at 64k and 0.101 at 128k; by position at 128k, +0.007 at 2k–8k up to +0.088 at
  64k–128k.
- **Per source** (64k, nats per token from 1k to full): US government documents 2.014 → 1.624, arXiv 1.226 → 0.930,
  DOAB 2.294 → 2.131, books 2.948 → 2.872, debates 2.598 → 2.534, the same ranking as the other memory models.
- **Past 64k:** the whole 127k document is 0.007 nats per token better than its last 61k on average ([−0.004, +0.024],
  7 of 15 documents), where concept-memory-140m-11.5bt loses 0.060, topic-index-140m-11.5bt 0.031,
  catalogue-150m-11.5bt 0.020 and full-attention-140m-11.5bt 0.014. This model trained on rows of 256k tokens (stage
  4) and 128k (the summary stage); the others on 64k.
- **"Far read off" overstates the read's value:** the model never trained without it; the context cut is the cleaner
  measure.

## RULER

`evaluation/run_lsa_suite.py --suite ruler` (lm-eval's RULER tasks with our adapter), 100 prompts per task and
length, greedy, each task's own answer length (counted in our tokenizer: the longest reference answer fits every
task's limit), every reply saved in `ruler/*_answers.jsonl`; score = share of expected answers found in the reply.
In brackets: the same model before the summary stage, the same prompts.

<p align="center"><img src="figures/ruler_heat.png" width="520" alt="Heatmap of concept-tree-140m-12.2bt's 13 RULER tasks at 4k, 8k, 16k and 32k: single needles near 1.00 at every length, copying a long ID high at 4k and 8k, variable tracking near zero, the rest between 0.1 and 0.8, falling with length."></p>

| Task | 4k | 8k | 16k | 32k |
|---|---:|---:|---:|---:|
| One number, noise filler (`niah_single_1`) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) |
| One number, essays (`niah_single_2`) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 0.99 (0.98) |
| Copy a long ID (36 characters) (`niah_single_3`) | 0.99 (0.98) | 0.99 (0.94) | 0.59 (0.30) | 0.80 (0.56) |
| One key among distractors (`niah_multikey_1`) | 0.96 (0.97) | 0.95 (0.97) | 0.82 (0.86) | 0.75 (0.72) |
| One pair among many alike (`niah_multikey_2`) | 0.74 (0.63) | 0.62 (0.45) | 0.49 (0.29) | 0.53 (0.28) |
| Long IDs among long IDs (`niah_multikey_3`) | 0.28 (0.27) | 0.10 (0.07) | 0.12 (0.07) | 0.10 (0.06) |
| Every value of one key (`niah_multivalue`) | 0.61 (0.59) | 0.52 (0.47) | 0.44 (0.43) | 0.35 (0.33) |
| Several keys at once (`niah_multiquery`) | 0.66 (0.60) | 0.61 (0.61) | 0.51 (0.32) | 0.36 (0.14) |
| Follow a chain of variables (`ruler_vt`) | 0.01 (0.01) | 0.00 (0.01) | 0.01 (0.01) | 0.01 (0.01) |
| Most common words (`ruler_cwe`) | 0.62 (0.58) | 0.56 (0.48) | 0.35 (0.32) | 0.20 (0.18) |
| Most frequent words (`ruler_fwe`) | 0.19 (0.21) | 0.22 (0.29) | 0.05 (0.16) | 0.13 (0.18) |
| Question on one passage (`ruler_qa_squad`) | 0.25 (0.29) | 0.17 (0.22) | 0.19 (0.21) | 0.21 (0.24) |
| Question across passages (`ruler_qa_hotpot`) | 0.20 (0.20) | 0.17 (0.18) | 0.18 (0.21) | 0.19 (0.17) |
| **Mean of 13** | **0.578** (0.564) | **0.532** (0.514) | **0.443** (0.399) | **0.433** (0.374) |

The references at 4k and 8k and the two Qwen models at 4k–32k (Qwen3.5-0.8B-Base also at 64k) are in
`ruler/ref_*.json`; the card's RULER section shows them by task family. Our models trained on planted-fact lookups
and recall rows, so their needle and several-values scores are not zero-shot; RULER's words are not in our training
rows (checked when the rows were built).

## A million tokens

Texts past 128k tokens are read **window by window**: 65,536-token windows with 8,192 tokens of overlap, the far
read's keys and values carried along, so every earlier token stays readable through the tree and the opened tokens
(`scripts/e41_long_needle.py --stream_from 524288`). On one RTX 3090 a 1M-token text takes 365 s (≈6 minutes) and
5.9 GB of GPU memory, a 512k text 137 s; up to 256k one forward reads the whole text (42 s and 8.7 GB at 256k).

**Planted numbers** (`scripts/e41_needle_battery.sh`, one RTX 3090, 2026-12-05 22:54 to 2026-12-06 00:37 UTC):
held-out documents of the training mix's validation split (books, arXiv, open-access books, US government documents, UK
Hansard) joined into one text of the asked length, RULER's number needle
(`One of the special magic numbers for <word> is: <7 digits>.`) planted at evenly spread depths, RULER's question at the end; scored teacher-forced (the
greedy prediction at each answer position given the true prefix). 32 texts at 64k, 128k and 256k; 8 at 512k and 1M,
so one text is 12 points there. The Qwen models get the same texts in their own tokens and only their last window
before the answer (`scripts/e41_long_needle_hf.py`; Qwen3-0.6B-Base 32,768 tokens, Qwen3.5-0.8B-Base 262,144). The
answer is a space, then the 7 digits (one token each); the measure is the texts with all seven digits right, each
given the right ones before it: the first answer token is often a colon or "the" instead of the space (16 of 32 at
64k for this model), so the whole number, in brackets, mixes finding the number with the answer's format.

| All seven digits right, texts (the whole answer, the space included) | 64k | 128k | 256k | 512k | 1M |
|---|---:|---:|---:|---:|---:|
| **concept-tree-140m-12.2bt** | 31/32 (15) | 25/32 (17) | 24/32 (21) | 6/8 (5) | 2/8 (1) |
| before the summary stage | 30/32 (10) | 24/32 (15) | 26/32 (13) | 8/8 (6) | 4/8 (2) |
| Qwen3-0.6B-Base, its last 32k | 15/32 (6) | 8/32 (4) | 4/32 (2) | 1/8 (1) | 0/8 (0) |
| Qwen3.5-0.8B-Base, its last 262k | 32/32 (32) | 30/32 (27) | 31/32 (30) | 1/8 (1) | 2/8 (2) |

- **Level with the model before the summary stage** on the seven digits to 512k, and **the whole number more
  often** to 256k (15, 17 and 21 of 32 against 10, 15 and 13). With 8 texts at 512k and 1M the two cannot be ranked
  there.
- **At 1M, four times its longest training row (256k),** it gives all seven digits in 2 of 8 texts.
- **Qwen3-0.6B-Base finds the number whenever it falls inside its last 32k** (15 of the 16 inside at 64k; 8 of 8, 4
  of 4 and 1 of 1 later) and cannot otherwise: the window, not the model, sets its score past 32k.
- **Qwen3.5-0.8B-Base holds the whole text to 256k in its window** and finds the number in 32, 30 and 31 of 32
  texts there: inside its window, full attention is the ceiling for this test. From its last 262k tokens it finds 1
  of 8 at 512k and 2 of 8 at 1M (this model 6 and 2, read window by window); with 8 texts per length the two are not
  ranked there. At 512k, 4 of the 8 numbers fell inside its window and it found 1 of them, against 31 of 32 when a
  whole 256k text fits; a window that starts mid-text is the first suspect, not checked yet (2026-12-06 00:37 to
  05:31 UTC, one RTX 3090).

**The filler of the table above repeats past ≈430k tokens.** It is the five sources' validation documents of the
training mix, 428,509 distinct tokens, so its 512k and 1M texts are the same filler 1.2 and 2.4 times over (the
needle and the question unique). Its 64k–256k texts do not repeat.

**Non-repeating text and the length scale** (2026-12-06, one NVIDIA L40S per setting, 17:31 to 21:25 UTC): filler from
the same five sources' validation split of a larger mix, 13,398,810 distinct tokens, so no text here repeats; 8 texts
per length, numbers at evenly spread depths, the same read (re-rank 512, window by window from 512k). The length
scale multiplies the reading layer's query norm by max(1, ln N / ln 262144) for an N-token text (×1.06, ×1.11 and
×1.17 at 512k, 1M and 2M), no retraining (`--q_scale_log 262144`). Counts: digits right, of 56 (7 per
text; in brackets the texts with all seven, of 8, and the whole answer, of 8).

| | 512k | 1M | 2M |
|---|---:|---:|---:|
| **this model, length scale on** | **52** (6; 5) | **40** (4; 3) | **42** (2; 1) |
| this model, as released | 46 (3; 3) | 29 (2; 1) | 15 (0; 0) |
| the same two reads on the repeating filler, scale on | 53 (6; 4) | 50 (4; 3) | 55 (7; 6) |
| the same two reads on the repeating filler, as released | 51 (4; 2) | 44 (2; 2) | 30 (1; 1) |

- **The length scale finds more digits at every length past the training rows:** +6, +11 and +27 of 56 at 512k, 1M
  and 2M on non-repeating text, and the whole number in 9 of 24 texts against 4.
- **The repeating filler flattered the read at 1M and 2M** (as released, 44 and 30 digits against 29 and 15 on
  non-repeating text) and changed 512k little (51 against 46). The repeating texts of the 2M draw are not the
  512k/1M texts of the table above (a longer draw places the needles in a longer filler), so counts differ between
  the two tables.
- **The first answer token** is a newline or a colon more often on non-repeating text (5 of 8 at 2M as released),
  which is why the digits are the measure.
- **Time and memory:** 123, 402 and 1,267 s per text at 512k, 1M and 2M; peak 9.6 GB of GPU memory at 2M.

Result files: `long_context/beyond_window/far_*_xl1.json` (with and without the scale) and `far_*.json` (the repeating
filler); code: commit [`7025741a`](https://github.com/ksopyla/MrCogito/tree/7025741a).

**BABILong** (`evaluation/babilong_eval.py`, one RTX 3090, 2026-12-05; Qwen3.5-0.8B-Base past 64k 2026-12-06): bAbI stories hidden in book text; qa1, qa2
and qa3 need one, two and three facts combined, the answer is one of six rooms (chance 0.17), scored as the most
likely of the six rooms' first tokens after "Answer: The answer is". 50 questions per task to 128k, 20 at 256k, 10
at 512k and 1M; each Qwen model given its last window. qa1 / qa2 / qa3:

| Length | **concept-tree-140m-12.2bt** | Qwen3-0.6B-Base (its last 32k) | Qwen3.5-0.8B-Base (its last 262k) |
|---|---|---|---|
| no filler text | 0.44 / 0.22 / 0.18 | 0.56 / 0.44 / 0.16 | 0.46 / 0.42 / 0.18 |
| 4k | 0.14 / 0.18 / 0.16 | 0.22 / 0.28 / 0.22 | 0.26 / 0.22 / 0.14 |
| 16k | 0.14 / 0.26 / 0.24 | 0.20 / 0.20 / 0.10 | 0.20 / 0.16 / 0.22 |
| 32k | 0.18 / 0.20 / 0.18 | 0.20 / 0.14 / 0.20 | 0.26 / 0.08 / 0.18 |
| 64k | 0.18 / 0.18 / 0.16 | 0.16 / 0.14 / 0.20 | 0.18 / 0.12 / 0.12 |
| 128k | 0.12 / 0.14 / 0.06 | 0.22 / 0.16 / 0.12 | 0.22 / 0.14 / 0.12 |
| 256k | 0.05 / 0.25 / 0.15 | 0.10 / 0.05 / 0.25 | 0.20 / 0.10 / 0.10 |
| 512k | 0.00 / 0.10 / 0.20 | 0.10 / 0.10 / 0.20 | 0.30 / 0.20 / 0.00 |
| 1M | 0.00 / 0.20 / 0.20 | 0.10 / 0.10 / 0.20 | 0.20 / 0.10 / 0.20 |

With no filler text both Qwen models answer qa1 and qa2 more often than this model. From 4k every model is near the
guessing rate, the Qwen models also inside their windows, where the whole story is visible: at this size the test
separates no model past a few thousand tokens.

All result files: `long_context/beyond_window/` (`python summarise.py` there prints both tables). Code for these
tests: commit [`ea69adac`](https://github.com/ksopyla/MrCogito/tree/ea69adac); the four scripts are unchanged there
since before the first of these runs (BABILong's padding fix of 2026-12-05 11:17 UTC is included).

## Loading with from_pretrained

The release folder is written by `scripts/export_hub_model.py` (modeling code generated from the MrCogito source,
with `nn/concept_tree.py` for the tree read; `auto_map`, weights, tokenizer, `export_manifest.json`). Checks:

- `tests/test_hub_export.py` with this checkpoint on an RTX 3090 (2026-12-05 13:20 UTC; the CPU tests 32 of 32):
  the export's loss on a fixed 182-token text equals our evaluation loader's (2.77856 both, largest per-token
  difference 0.0003); on a 16,384-token book with flex attention, where the tree is built and walked, 3.11681 both
  (4.2 s, 1.7 GB peak); 🤗 greedy decoding after the 16k prefix equals our cached decoder token for token; seeded
  sampling repeats; beam search runs.
- The board tests through lm-eval's stock `hf` model on the release folder (`from_pretrained`, bf16, 2026-12-05
  13:21–13:28 UTC): BLiMP 80.37 %, ARC-Easy 49.20 %, WikiText-2 byte perplexity 1.95351; through our adapter
  80.37 %, 49.20 %, 1.95353 (`eval_results/e41_tree150m_final_hf.json`). A reader running lm-eval on the Hub id gets
  this card's numbers.
- Clean environments with only torch 2.15 and Transformers (`python -I scripts/hub_smoke_test.py <folder> --local`,
  CPU, fp32, 2026-12-05): passed on Transformers 4.57.6 and 5.23.0, the same sentence loss (2.3747 nats per token)
  and the same seed-0 sample on both.
- From the Hub id, in the same clean environments (`python -I scripts/hub_smoke_test.py
  Meridian21Lab/concept-tree-140m-12.2bt`, the repository still private, 2026-12-05 18:37 UTC, CPU, fp32): passed on
  Transformers 4.57.6 and 5.23.0, the same sentence loss (2.3747 nats per token) and the same seed-0 sample on both
  (`hub_smoke_test.json`).

## Text samples

`evaluation/sample_text.py`, one RTX 3090, 2026-12-05 18:20 UTC; prompts start with `<|endoftext|>` as in training.
Nucleus sampling: temperature 0.7, top-p 0.9, repetition penalty 1.1 over prompt and reply, seeds 0, 1 and 2. Beam
search: 4 beams, no repeated 3-gram, best by mean log-probability. 60 new tokens. All outputs, unedited:
`samples/samples_ours.json`. The card shows seed 0 for each prompt.

## What we have not measured

- **Texts past 1M tokens, and more than 8 texts per length past 256k:** the planted-number battery stops at 1M, with
  8 texts at 512k and 1M; nothing in training is longer than 256k.
- **Why Qwen3.5-0.8B-Base misses numbers inside its window at 512k** (1 of 4 found, [section 10](#a-million-tokens)):
  a window that starts mid-text is the first suspect; not checked.
- **A same-data control.** The four earlier models read the original mix after stage 1, this model the revised one
  and two more stages: the read and the data are not separated (section 2).
- **A second seed** for stages 1–4. The summary stage's two runs give one measure of its own spread: its two seeds differ
  by 0.001 nats per token on the normal read and 0.002 on the summaries-only read at 64k.
- **Long-document benchmarks with real questions** (LongBench) and documents past 128k with natural text: only four
  held-out documents reach 256k, none 1M.
- **Speed at inference** beyond the measurements in sections 10 and 11; **energy use**.

## Training procedure

| | Stage 1 (main) | Stage 2 (decay) | Stage 3 (long) | Stage 4 (256k) | Summary stage (each of two runs) |
|---|---|---|---|---|---|
| Row length | 4,096 | 16,384 | 65,536 | 262,144 | 131,072 |
| Steps × rows per step | 15,259 × 128 | 5,722 × 32 | 954 × 8 | 286 × 4 | 1,500 × 1 |
| Tokens | 8.0B | 3.0B | 0.5B | 0.3B | 0.197B |
| Mix | `m21mix_v2` | `m21mix_v4` | `m21mix_v4` | `m21mix_xl1` | the mixed long-document pool (4,562 rows; 1,500 read, none twice) |
| Read | concept memory | concept memory | concept memory | the tree | the tree; two fifths of the rows summaries-only |
| Learning rate | Muon peak 0.01, constant after 1 % warm-up | fresh optimizer, 3 % warm-up, 1 − √ decay to 0.1 × | a tenth of the peak, decaying | Muon 3e-4 falling to 3e-5 | Muon 3e-4 after 45 warm-up steps, 1 − √ decay to 3e-5; AdamW 2e-5 |
| Machine | 4 × L40S | 4 × L40S | 4 × L40S | 4 × L40S | one RTX 3090 |
| Speed | 105.6k tokens/s | | | | ≈3.5k tokens/s |
| Wall time | 21.2 h | ≈19 h for stages 2 and 3 together | | ≈8 h | 15.6 h (seed 42) and 16.7 h (seed 43) |

Stage 1 is concept-memory-140m-11.5bt's stage 1, the very same weights. Stages 2 and 3 read the revised mix
(`m21mix_v4`: `m21mix_v2`'s sources and shares plus 3–5 % recall rows) with concept memory's read; stage 4 switched
to the tree read; the summary stage's two runs start from stage 4's final weights and differ in their data seed, and
the released weights are their plain average.

Muon updates the weight matrices; norms, embeddings and other vector parameters use AdamW (betas 0.9 / 0.95, weight
decay 0.1). Gradient clipping at 1.0, bf16, flex attention. Tree settings: 64 groups per closed 512-token block (3
balanced k-means iterations on the reading layer's keys), 8 nodes per container at every level above (fan 8), 64
nodes followed per level, summaries scored with the count, mean key and key spread (log n + q·μ/√d + |q|²σ²/2d), up
to 512 opened tokens from the best 512 groups of the whole text re-ranked by their best member token's own score, 4
sink tokens, a 512–1,024-token raw window (the current and previous block), four passes of the loop. The reasoner
over the tree (`tree_reasoner_layers`), the plan vector and the next-concept loss are off.

## Reproducibility

- **W&B (public project `ksopyla/MrCogito`):**
  [stage 1](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261115_052641_e37a_m120t_trunk) ·
  [stage 2](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261124_114036_e37a_m120t_decay)
  (resumed from step 2,288 of its first attempt, stopped by a spot interruption:
  [run](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261124_055116_e37a_m120t_decay)) ·
  [stage 3](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261124_190049_e37a_m120t_long) ·
  [stage 4](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261128_025016_tree_xl_scan_rr_open_m120t_long).
  The summary stage ran on home cards without W&B logging; its runs' logs and tests are in the experiment log.
- **In this repository:** `eval_results/` (full lm-eval outputs for every model and checkpoint above),
  `long_context/` (per-document results and the summarisers `summarise.py` and `summarise_compare.py`), `ruler/`
  (scores and every reply), `samples/`, `figures/make_figures.py`, `release_evals.sh`.
- **Code:** [commit `26f4167b`](https://github.com/ksopyla/MrCogito/tree/26f4167b). Experiment spec and
  log: `docs/experiments_specs/ahead/E41_tree_concept_model.md`; training protocol (the summary stage):
  `docs/1_Strategy_and_Plans/training_protocol.md`; the tree read: `nn/concept_tree.py` with `nn/concept_memory.py`
  and `nn/perceiver_ar_lm.py`; stages 1–3 `scripts/run_e33n.py` (size `m120t`, arm `e37a`, mixes `m21mix_v2` and
  `m21mix_v4`), stage 4 arm `tree_xl_scan_rr_open` (mix `m21mix_xl1`), the summary stage `scripts/e40_train.sh
  tree_xl_scan_rr_testread40` on the mixed pool; evaluation `scripts/release_evals.sh`; export
  `scripts/export_hub_model.py`.
