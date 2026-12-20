# concept-tree-140m-66.1bt: evaluation details

The method and the full tables behind the [model card](README.md). Every number here has its raw file in this
repository (`eval_results/`, `long_context/`, `ruler/`, `samples/`), and `figures/make_figures.py` draws the card's
figures from those files. The protocol is the one of the
[concept-tree-140m-12.2bt card](https://huggingface.co/Meridian21Lab/concept-tree-140m-12.2bt/blob/main/EVALUATION.md):
same scripts, settings, documents, prompts and reference runs. The results of other models are copied here so every
head-to-head can be recomputed from this repository alone: concept-tree-140m-12.2bt with the prefix `ct12_`
(`e41_tree150m_` in `eval_results/`, `compare_concept_tree_12.2bt.json`), concept-memory-140m-11.5bt `cm_`
(`e38_mem150m_`, `compare_concept_memory.json`), the reference models `ref_`; this model's own files carry no prefix
(`e41_tree66_` in `eval_results/`, `compare_ours.json`).

## Contents
1. [Harness and settings](#harness-and-settings)
2. [What the continued training changed](#what-the-continued-training-changed)
3. [Standard benchmarks](#standard-benchmarks)
4. [Tiny-ML Leaderboard](#tiny-ml-leaderboard)
5. [Data efficiency](#data-efficiency)
6. [Long documents across models](#long-documents-across-models)
7. [Our own long-context tests](#our-own-long-context-tests)
8. [RULER](#ruler)
9. [Planted numbers to 10M tokens](#planted-numbers-to-10m-tokens)
10. [BABILong](#babilong)
11. [Loading with from_pretrained](#loading-with-from_pretrained)
12. [Text samples](#text-samples)
13. [What we have not measured](#what-we-have-not-measured)
14. [Training procedure](#training-procedure)
15. [Reproducibility](#reproducibility)

## Harness and settings

- **Machine:** one NVIDIA RTX 3090 (24 GB) per job. This model 2026-12-18 08:27–10:41 UTC (long documents at 64k
  and 128k, RULER 16k, the 7 core tasks, the board tier, the cross-model test) and 2026-12-19 15:27–17:50 UTC (RULER
  4k, 8k and 32k, 16k documents, samples, the board tier through the stock loader, planted numbers to 256k,
  BABILong); its planted numbers past 256k 2026-12-18 and 2026-12-19, on one NVIDIA L40S and RTX 3090 cards. concept-tree-140m-12.2bt 2026-12-05/06; the reference models 2026-11-17 to
  2026-11-18, Qwen3-0.6B-Base and Qwen3.5-0.8B-Base 2026-12-04 to 2026-12-06, on the same cards.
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
  opened from the best groups of the whole text, re-ranked by their best token), the read the release folder loads.
  The two test-time switches (the length scale and the carry) change nothing up to 256k tokens; they are used only
  for the planted numbers past 256k, where each table says so.
- **The whole run** is `scripts/release_evals.sh` (one checkpoint, one card, a queue of jobs).
- **Excluded references, as on the earlier cards:** LFM2-350M (post-trained for chat), MobileLLM-R1-140M-base
  (gated), state-space models without their CUDA kernels.

## What the continued training changed

concept-tree-140m-12.2bt is the same model after its stages 1–4 and its summary stage; this model starts from those
weights with the first of the two summary-stage runs (seed 42; the released 12.2bt model is the average of two
runs), then trains on 54.1B more tokens: 50.0B of a new mix at 4k-token rows, a 3.5B-token cool-down on long
documents at 16k and 64k, and 0.6B at 256k with a quarter short web text. Every difference below mixes more data, new
data and the later stages; one seed of each.

| Test | Unit, direction | **concept-tree-140m-66.1bt** | concept-tree-140m-12.2bt | paired difference [95 %] |
|---|---|---:|---:|---:|
| Training tokens | | 66.1B | 12.2B | |
| RULER at 4k, mean of 13 | share found ↑ | **0.612** | 0.578 | +0.034 [+0.016, +0.051] |
| RULER at 8k | share found ↑ | **0.563** | 0.532 | +0.031 [+0.013, +0.050] |
| RULER at 16k | share found ↑ | **0.489** | 0.443 | +0.046 [+0.026, +0.065] |
| RULER at 32k | share found ↑ | **0.468** | 0.433 | +0.035 [+0.015, +0.055] |
| Long documents, 61k context, cross-model test | bits per byte ↓ | **0.776** | 0.789 | −0.013 [−0.015, −0.011] |
| Our tokens, 16k spans (120 documents) | nats per token ↓ | **2.079** | 2.116 | −0.038 [−0.042, −0.033] |
| Our tokens, 64k spans (55 documents) | nats per token ↓ | **2.238** | 2.276 | −0.038 [−0.045, −0.031] |
| Our tokens, 128k spans, whole document (15) | nats per token ↓ | **2.320** | 2.367 | −0.047 [−0.067, −0.029] |
| Gain from far context, 1k → 61k, cross-model test | bits per byte ↑ | 0.049 | 0.054 | |
| Cost of switching the far read off, 64k | nats per token | 0.266 | 0.290 | |
| Cost of reading the far past through the summaries alone, 64k | nats per token ↓ | **0.113** | 0.189 | |
| Summaries-only read, 64k / 128k | nats per token ↓ | **2.351 / 2.429** | 2.465 / 2.543 | −0.114 [−0.151, −0.086] / −0.115 [−0.151, −0.082] |
| Share of the far past's worth the summaries alone keep, 64k / 128k | % ↑ | **58 / 55** | 35 / 32 | |
| Planted number at 1M, digits right of 56 (length scale and carry on) | ↑ | **55** | 53 | |
| Planted number at 4M, the same | ↑ | **48** | 36 | |
| Planted number at 10M, digits right of 28 (length scale on; the carry on for this model; off for concept-tree-140m-12.2bt, where it changed nothing on two of the texts) | ↑ | **25** | 20 | |
| Grammar (BLiMP) | % ↑ | **80.47** ± 0.14 | 80.37 ± 0.14 | |
| Mean of 7 core tasks | % ↑ | **48.94** | 46.16 | |
| ARC-Easy (board run) | % ↑ | **53.79** ± 1.02 | 49.20 ± 1.03 | |
| LAMBADA | % ↑ | **36.4** | 31.3 | |
| WikiText-2 | byte perplexity ↓ | **1.894** | 1.954 | |

Paired over the same documents (long text) and prompts (RULER); − is better for losses, + for RULER. The summaries'
share is 1 − (cost of the summaries-only read) / (cost of switching the far read off). `python long_context/paired.py
real_docs_64k.json ct12_real_docs_64k.json` prints the long-document rows.

**Reading it.** The continued training moved everything the same way: long documents 0.038–0.047 nats per token
better at 64k and 128k (93 % of documents), the summaries-only read 0.11 better at both lengths (on every document),
the short tests +2.8 points on average. The far read is worth a little less than before (switching it off costs 0.266
instead of 0.290 at 64k): the extra training improved the model with little context more than with all of it (1k cut:
−0.051, whole span: −0.038).

**Each step on the way** (the 50B trunk checkpoint, then each later stage; only the last column is released; all
tested with the same suite on the same documents and prompts; seven-task mean with `acc`):

| | raw 50B trunk | + cool-down | + 256k stage, natural text only | **+ 256k stage with a quarter short web text: this model** | cool-down + 128k stage with replay (home) | + 256k stage, then the 128k stage |
|---|---:|---:|---:|---:|---:|---:|
| Mean of 7 core tasks % ↑ | **49.40** | 48.61 | 48.42 | 48.94 | 48.82 | 48.68 |
| LAMBADA % ↑ | 31.8 | 35.5 | 34.9 | 36.4 | 36.6 | **37.4** |
| BLiMP % ↑ | 79.62 | 80.19 | 80.46 | 80.47 | **80.92** | 80.64 |
| ARC-Easy % ↑ | **55.43** | 53.79 | 53.45 | 53.79 | 54.71 | 54.67 |
| WikiText-2 byte perplexity ↓ | 1.933 | 1.899 | 1.903 | 1.894 | 1.894 | **1.889** |
| 64k documents, nats per token ↓ | 3.455 | 2.247 | 2.239 | 2.238 | 2.241 | **2.238** |
| 128k documents ↓ | 3.646 | 2.356 | 2.322 | 2.320 | 2.330 | **2.317** |
| Summaries' share of the far past, 64k / 128k ↑ | — | 52 / 28 % | **59 / 56 %** | 58 / 55 % | 55 / 48 % | 57 / 48 % |
| RULER 16k ↑ | 0.248 | 0.501 | **0.518** | 0.489 | 0.482 | 0.479 |
| Training cost of the stage | | ≈42 h node time | $116 | $195 | home cards | |

- **The cool-down repairs the long read** the 4k-row trunk does not train (64k: 3.455 → 2.247 nats per token; the raw
  trunk is better with its far read switched off) and costs 0.8 points on the short tests, most of it on SciQ
  (86.3 → 81.1 %), while LAMBADA gains 3.7.
- **The 256k stage trains the summaries for long text:** their share at 128k goes from 28 % to 55–56 %.
- **Short web text in the 256k stage** wins back 1.5 LAMBADA points and 0.5 on the seven tests over the natural-only
  stage, at the same long read (64k −0.001 [−0.003, −0.000] nats per token; 128k −0.002 [−0.006, +0.002]) and the same
  summaries' share at 128k (+0.001 [−0.003, +0.004] on the summaries-only read).
- **A second stage on 128k rows after it** (the last column) is level on long documents (128k +0.0025 [−0.0025,
  +0.0069] for this model) and 1.0 LAMBADA point ahead, but its summaries carry less: the summaries-only read at 128k
  is 0.0135 [0.0050, 0.0242] better for this model, on 12 of 15 documents. This model takes one stage instead of two.

## Standard benchmarks

Accuracy in %, higher is better, ± standard error from the harness. In brackets: EleutherAI's own published
zero-shot results for Pythia-160M (quoted).

| Benchmark | Chance | **concept-tree-140m-66.1bt** · 66.1B | concept-tree-140m-12.2bt · 12.2B | concept-memory-140m-11.5bt · 11.5B | SmolLM2-135M · 252B | SmolLM2-135M · ≈2T (final) | Pythia-160M · 300B | LFM2.5-350M-Base · 28T | Qwen3-0.6B-Base · 36T | Qwen3.5-0.8B-Base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BLiMP, 67 sets | 50 | 80.47 ± 0.14 | 80.37 ± 0.14 | 80.56 ± 0.14 | 79.72 ± 0.14 | 80.15 ± 0.14 | 77.48 ± 0.14 | 80.17 ± 0.14 | **82.06 ± 0.13** | 81.22 ± 0.14 |
| ARC-Easy | 25 | 53.8 ± 1.0 | 49.2 ± 1.0 | 49.0 ± 1.0 | 61.6 | 64.3 | 43.6 (43.52) | 70.0 | 65.2 | **70.6** |
| ARC-Challenge | 25 | 24.2 ± 1.3 | 21.0 ± 1.2 | 21.2 ± 1.2 | 27.1 | 28.0 | 19.5 (18.8) | 38.2 | 33.4 | **38.3** |
| HellaSwag | 25 | 31.8 ± 0.5 | 29.9 ± 0.5 | 29.9 ± 0.5 | 32.6 | 35.5 | 28.4 | 37.1 | 41.1 | **41.9** |
| LAMBADA (OpenAI) | ≈0 | 36.4 ± 0.7 | 31.3 ± 0.6 | 33.2 ± 0.7 | 35.0 | 43.0 | 35.4 (32.8) | 35.8 | **53.7** | 50.8 |
| PIQA | 50 | 64.0 ± 1.1 | 62.4 ± 1.1 | 62.8 ± 1.1 | 65.9 | 68.6 | 62.3 (62.7) | 66.6 | 70.0 | **70.1** |
| SciQ | 25 | 81.6 ± 1.2 | 77.5 ± 1.3 | 77.0 ± 1.3 | 80.4 | 84.1 | 75.4 (74.1) | 90.1 | 93.3 | **94.5** |
| WinoGrande | 50 | 50.8 ± 1.4 | 51.8 ± 1.4 | 50.4 ± 1.4 | 50.9 | 53.6 | 51.2 (53.1) | 55.6 | 58.6 | **60.1** |
| **Mean of the 7 above** | 28.6 | 48.9 | 46.2 | 46.2 | 50.5 | 53.9 | 45.1 | 56.2 | 59.3 | **60.9** |
| WikiText-2 byte perplexity ↓ | — | 1.894 | 1.954 | 1.950 | 1.873 | 1.799 | 1.924 | 2.112 | **1.728** | 1.738 |
| WikiText-2 bits per byte ↓ | — | 0.921 | 0.966 | 0.964 | 0.905 | 0.848 | 0.944 | 1.078 | **0.789** | 0.797 |

The 7-task mean uses ARC-Easy from the 7-task run (53.75 %); the board run scored 53.79 %. The experiment log quotes
the same runs with `acc_norm` where the task has it (this model 48.13 %, concept-tree-140m-12.2bt 45.34 %); this card
uses `acc` throughout, as the earlier cards did.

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
| **18** | **concept-tree-140m-66.1bt (this model)** | **Meridian21 Lab** | **141.5M** | **66.1B** | **80.47** | **53.79** | **1.894** | **78.0** | **79.5** |
| 19 | Supra-50M-Instruct | supralabs | 51.8M | 20B | 76.30 | 52.20 | 2.560 | 74.3 | 78.7 |
| 20 | GoLLeM-v5 128M | Fabryka AI | 122.8M | 24.9B | 79.09 | 53.24 | 2.254 | 76.3 | 78.2 |
| 21 | Glint-1.3 (merged) | glintresearch | 982K | 100B | 68.70 | 32.50 | 3.080 | 64.1 | 78.2 |
| (21) | *catalogue-150m-11.5bt* | | 145.6M | 11.5B | 80.64 | 50.42 | 1.954 | 76.7 | 78.1 |
| 22 | Ivme-Conversate-v3-Base | ivmelabs | 24.8M | ≈15B | 78.49 | 39.02 | 2.136 | 71.7 | 78.1 |
| 23 | Supra-50M-Base | supralabs | 51.8M | 20B | 76.30 | 46.00 | 2.040 | 73.5 | 78.0 |
| (23) | *full-attention-140m-11.5bt* | | 141.5M | 11.5B | 80.13 | 49.75 | 1.955 | 76.3 | 77.8 |
| (23) | *concept-tree-140m-12.2bt* | | 141.5M | 12.2B | 80.37 | 49.20 | 1.954 | 76.2 | 77.7 |
| 24 | GPT-S-5M | axiomiclabs | 5.2M | 25B | 72.27 | 35.69 | 2.570 | 67.4 | 77.7 |
| (24) | *concept-memory-140m-11.5bt* | | 141.5M | 11.5B | 80.56 | 48.95 | 1.950 | 76.2 | 77.7 |
| 25 | Glint-2.3 | glintresearch | 1.7M | 10B | 67.30 | 36.00 | 3.051 | 64.8 | 77.6 |
| 26 | Zedev-134M-Fudas | meridianmrm | 134.0M | 20.7B | 81.69 | 46.38 | 1.880 | 76.0 | 77.6 |
| (26) | *topic-index-140m-11.5bt* | | 141.5M | 11.5B | 80.11 | 48.40 | 1.950 | 75.9 | 77.4 |
| 27 | Hydrion-v1-Base | opengcm | 114.1M | ≈2.5B | 80.08 | 47.26 | 2.040 | 75.2 | 77.4 |
| … | | | | | | | | | |
| (44) | *Pythia-160M, final (our run, fp32; over the 150M cap)* | | 162.3M | 300B | 77.48 | 43.64 | 1.924 | 73.5 | 74.5 |

The first 27 places of 101 shown (with this model added), plus our runs of other models in brackets and italics, each
at the place it gets on its own; the full snapshot is in the file above, and the concept-tree-140m-12.2bt card lists
its first 46 places.

By quality alone (no size bonus) this model is 12th of 101; on grammar alone, 8th; on ARC-Easy, 14th. Of the board
entries that report 66B training tokens or fewer, eleven place above it.

## Data efficiency

| Test | **This model** at 66.1B | concept-tree-140m-12.2bt at 12.2B | Pythia-160M at 42B | at 300B (final) | SmolLM2-135M at 252B | at 503B | at ≈2T (final) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grammar (BLiMP) % ↑ | **80.47** | 80.37 | 79.23 | 77.48 | 79.72 | 79.62 | 80.15 |
| Science quiz (ARC-Easy) % ↑ | 53.79 | 49.20 | 45.12 | 43.64 | 61.62 | 59.97 | **64.27** |
| WikiText-2 byte perplexity ↓ | 1.894 | 1.954 | 1.943 | 1.924 | 1.873 | 1.861 | **1.799** |
| Mean of 7 core tasks % ↑ | 48.9 | 46.2 | — | 45.1 | 50.5 | — | **53.9** |

Pythia-160M checkpoints scored in fp32 (steps 1,000 to 143,000 at 2,097,152 tokens per step; step 20,000 is 42B
tokens); SmolLM2-135M from `HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints` (branches `step-240000` and
`step-480000`, 1,048,576 tokens per step) and the final model. All of them are the earlier cards' runs, reused
unchanged.

- **Against Pythia-160M:** ahead of every checkpoint up to 300B tokens (4.5× ours) on all three board tests.
- **Against SmolLM2-135M:** ahead on grammar at all three checkpoints; behind on the science quiz and WikiText at all
  three, the first of which read 3.8× our tokens. No public SmolLM2 checkpoint is near 66B tokens.
- **What 54B more tokens bought this model:** grammar +0.1, science quiz +4.6, WikiText byte perplexity −0.060,
  seven tests +2.8. **What it does not separate:** architecture from data.

## Long documents across models

`evaluation/long_context_compare.py`: 55 spans of 64k SmolLM2 tokens from held-out documents of five sources; the
target is the last 4,096 tokens of each span (≈16 KB of text), scored in bits per byte so every tokenizer is judged
on the same characters; the context before the target is cut to each budget, and a model past its maximum length
reads sliding windows of that length (its larger budgets repeat that value). Intervals: 95 % bootstrap over
documents. `python long_context/summarise_compare.py compare_ours.json …` prints these tables from the files.

| Model | Params | Max length | 1k | 4k | 16k | 28k | whole document | saved, 1k → most context | docs better with more | another document's far past |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| concept-tree-140m-66.1bt (this model) | 141.5M | 65,536 | 0.825 | 0.809 | 0.797 | 0.790 | 0.776 | 0.049 [0.036, 0.065] | 95 % | 0.813 |
| concept-tree-140m-12.2bt | 141.5M | 65,536 | 0.842 | 0.825 | 0.812 | 0.804 | 0.789 | 0.054 [0.039, 0.070] | 98 % | 0.828 |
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

Each model with the most of the document it can take, against this model with the whole document:

| Model | its bits per byte | this model | difference (+ = this model better) | documents where this model is better |
|---|---:|---:|---:|---:|
| concept-tree-140m-12.2bt | 0.789 | 0.776 | +0.013 [+0.011, +0.015] | 93 % |
| concept-memory-140m-11.5bt | 0.795 | 0.776 | +0.019 [+0.017, +0.021] | 96 % |
| topic-index-140m-11.5bt | 0.797 | 0.776 | +0.021 [+0.019, +0.023] | 98 % |
| catalogue-150m-11.5bt | 0.808 | 0.776 | +0.033 [+0.030, +0.036] | 100 % |
| full-attention-140m-11.5bt | 0.812 | 0.776 | +0.037 [+0.030, +0.044] | 100 % |
| SmolLM2-135M at 252B tokens (step 240,000) | 0.933 | 0.776 | +0.157 [+0.134, +0.182] | 100 % |
| SmolLM2-135M | 0.832 | 0.776 | +0.057 [+0.040, +0.076] | 91 % |
| Pythia-160M | 0.942 | 0.776 | +0.166 [+0.145, +0.189] | 98 % |
| Gemma 3 270M | 0.805 | 0.776 | +0.029 [+0.015, +0.044] | 73 % |
| Granite 4.0 350M base | 0.776 | 0.776 | +0.000 [−0.014, +0.015] | 44 % |
| LFM2.5-350M-Base | 0.928 | 0.776 | +0.153 [+0.128, +0.176] | 96 % |
| Qwen3-0.6B-Base | 0.732 | 0.776 | −0.043 [−0.057, −0.029] | 11 % |
| Qwen3.5-0.8B-Base | 0.711 | 0.776 | −0.064 [−0.077, −0.051] | 2 % |

Reference rows are the earlier cards' runs (same spans, same script); `long_context/compare_*.json`. Scale: gzip -9
needs 2.49 bits per byte on the same targets, xz -9e 1.97, bzip2 -9 1.77.

## Our own long-context tests

`evaluation/long_context_use.py` on the same held-out documents in our own tokens: mean loss in nats per token on
the last 4,096 tokens of 16k, 64k and 128k spans (lower is better), and how much it changes when the context is cut
to the last 1k, 4k, 16k or 61k tokens, when the far read is switched off (the window alone), when the summaries are
switched off (the window and the opened tokens only), when the far past is read through the summaries alone (the
window and the summaries of every level, nothing opened), and when the far past comes from another document of the
same source. Positive = worse than the whole span. `python long_context/summarise.py <file>` prints the per-source
detail and the intervals; `python long_context/paired.py <file> ct12_<file>` the paired differences.

**At 64k** (55 documents):

| variant | this model | worse than its full context by [95 %] | docs worse | concept-tree-140m-12.2bt |
|---|---:|---:|---:|---:|
| 1024 | 2.380 | +0.142 [+0.103, +0.187] | 95 % | 2.430 |
| 4096 | 2.334 | +0.096 [+0.064, +0.131] | 91 % | 2.380 |
| 16384 | 2.301 | +0.063 [+0.038, +0.090] | 80 % | 2.343 |
| 61439 (whole span) | 2.238 | — | | 2.276 |
| far read off | 2.504 | +0.266 [+0.201, +0.341] | 100 % | 2.565 |
| summaries off | 2.293 | +0.055 [+0.050, +0.061] | 100 % | 2.341 |
| summaries only | 2.351 | +0.113 [+0.085, +0.143] | 100 % | 2.465 |
| another document's far past | 2.346 | +0.108 [+0.080, +0.141] | 100 % | 2.390 |

**At 16k** (120 documents, 12,287 tokens of full context): full 2.079 nats per token (concept-tree-140m-12.2bt
2.116, this model better on 93 % of documents); cut to 4k +0.037 [0.030, 0.046]; cut to 1k +0.086 [0.072, 0.101]
(94 % of documents worse); another document's far past +0.050; far read off +0.246 [0.200, 0.300]; summaries off
+0.016; summaries only +0.084 [0.070, 0.099] (concept-tree-140m-12.2bt +0.157), so the summaries alone keep 66 % of
what the far read is worth (concept-tree-140m-12.2bt 41 %).

**At 128k** (15 documents: 4 books, 8 DOAB, 2 US GPO, 1 arXiv):

| variant | this model | worse than its full context by [95 %] | docs worse | concept-tree-140m-12.2bt |
|---|---:|---:|---:|---:|
| 4096 | 2.377 | +0.057 [+0.025, +0.096] | 80 % | 2.432 |
| 16384 | 2.351 | +0.031 [+0.008, +0.060] | 80 % | 2.401 |
| 61440 | 2.327 | +0.007 [−0.003, +0.021] | 47 % | 2.374 |
| 126975 (whole span) | 2.320 | — | | 2.367 |
| far read off | 2.561 | +0.241 [+0.169, +0.330] | 100 % | 2.628 |
| summaries off | 2.416 | +0.096 [+0.080, +0.113] | 100 % | 2.468 |
| summaries only | 2.429 | +0.109 [+0.083, +0.135] | 100 % | 2.543 |
| another document's far past (n=14) | 2.541 | +0.075 [+0.048, +0.102] | 93 % | 2.598 |

The arXiv document has no swap row: no other arXiv validation document is long enough to donate 123k tokens.

- **The far past is used:** from 1k of context to all 61k, 0.142 nats per token at 64k, worse with less context on 95 %
  of documents; another document's far past scores worse than the real one on every document.
- **The summaries carry more than half of the far past:** read through them alone, the far past still lowers the loss
  by 0.153 of the 0.266 it is worth at 64k (58 %), and by 0.132 of 0.241 at 128k (55 %); concept-tree-140m-12.2bt
  35 % and 32 %.
- **The summaries still add to the opened tokens, more with length:** switching them off costs 0.055 at 64k and
  0.096 at 128k; by position at 128k, +0.004 at 2k–8k up to +0.080 at 64k–128k.
- **Past 64k:** the whole 127k document is 0.007 nats per token better than its last 61k ([−0.003, +0.021], 7 of 15
  documents).
- **"Far read off" overstates the read's value:** the model never trained without it; the context cut is the cleaner
  measure.

## RULER

`evaluation/run_lsa_suite.py --suite ruler` (lm-eval's RULER tasks with our adapter), 100 prompts per task and
length, greedy, each task's own answer length (counted in our tokenizer: the longest reference answer fits every
task's limit), every reply saved in `ruler/*_answers.jsonl`; score = share of expected answers found in the reply.
In brackets: concept-tree-140m-12.2bt, the same prompts. Paired differences of the means, by prompt (95 % bootstrap
interval over the 100 prompts of each task): +0.034 [+0.016, +0.051] at 4k, +0.031 [+0.013, +0.050] at 8k, +0.046
[+0.026, +0.065] at 16k, +0.035 [+0.015, +0.055] at 32k.

<p align="center"><img src="figures/ruler_heat.png" width="520" alt="Heatmap of this model's 13 RULER tasks at 4k, 8k, 16k and 32k: the two single-number needles at 1.00 at every length, several-values and distractor-key tasks between 0.55 and 0.90, copying a long ID falling from 0.89 to 0.29, variable tracking near zero."></p>

| Task | 4k | 8k | 16k | 32k |
|---|---:|---:|---:|---:|
| One number, noise filler (`niah_single_1`) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) |
| One number, essays (`niah_single_2`) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (0.99) |
| Copy a long ID (36 characters) (`niah_single_3`) | 0.89 (0.99) | 0.71 (0.99) | 0.29 (0.59) | 0.40 (0.80) |
| One key among distractors (`niah_multikey_1`) | 0.93 (0.96) | 0.86 (0.95) | 0.85 (0.82) | 0.67 (0.75) |
| One pair among many alike (`niah_multikey_2`) | 0.90 (0.74) | 0.87 (0.62) | 0.82 (0.49) | 0.81 (0.53) |
| Long IDs among long IDs (`niah_multikey_3`) | 0.25 (0.28) | 0.13 (0.10) | 0.10 (0.12) | 0.17 (0.10) |
| Every value of one key (`niah_multivalue`) | 0.70 (0.61) | 0.67 (0.52) | 0.65 (0.44) | 0.57 (0.35) |
| Several keys at once (`niah_multiquery`) | 0.77 (0.66) | 0.77 (0.61) | 0.65 (0.51) | 0.55 (0.36) |
| Follow a chain of variables (`ruler_vt`) | 0.04 (0.01) | 0.04 (0.00) | 0.02 (0.01) | 0.03 (0.01) |
| Most common words (`ruler_cwe`) | 0.51 (0.62) | 0.46 (0.56) | 0.28 (0.35) | 0.20 (0.20) |
| Most frequent words (`ruler_fwe`) | 0.43 (0.19) | 0.45 (0.22) | 0.38 (0.05) | 0.32 (0.13) |
| Question on one passage (`ruler_qa_squad`) | 0.36 (0.25) | 0.19 (0.17) | 0.16 (0.19) | 0.20 (0.21) |
| Question across passages (`ruler_qa_hotpot`) | 0.16 (0.20) | 0.17 (0.17) | 0.16 (0.18) | 0.16 (0.19) |
| **Mean of 13** | **0.612** (0.578) | **0.563** (0.532) | **0.489** (0.443) | **0.468** (0.433) |

**Copying a long ID** is the one task that moved down. Its misses are almost all a format slip, not a lost needle: 7
of 11 at 4k, 29 of 29 at 8k, 69 of 71 at 16k and 58 of 60 at 32k start by repeating the question ("the special magic
uuid for …") instead of giving the ID; concept-tree-140m-12.2bt misses 1 of 100 at 4k and at 8k. Every reply is in
`ruler/ruler_*_answers.jsonl`.

The references at 4k and 8k and the two Qwen models at 4k–32k (Qwen3.5-0.8B-Base also at 64k) are in
`ruler/ref_*.json`. Our models trained on planted-fact lookups and recall rows, so their needle and several-values
scores are not zero-shot; RULER's words are not in our training rows (checked when the rows were built).

## Planted numbers to 10M tokens

**The test** (`scripts/e41_long_needle.py`): held-out documents joined into one text of the asked length, RULER's
number needle (`One of the special magic numbers for <word> is: <7 digits>.`) planted at evenly spread depths,
RULER's question at the end. Scored teacher-forced: the greedy prediction at each answer position given the true
prefix. The answer is a space and then the 7 digits (one token each in our tokenizer); the **digits right** count
each digit given the right ones before it (7 per text), the **whole number** counts texts where all 8 tokens are
right, the space included. The first token is often a newline or a colon instead of the space, so the whole number
mixes finding the number with the answer's format; the digits are the measure.

- **64k–256k** (32 texts per length, one forward per text): the texts of concept-tree-140m-12.2bt's card, held-out
  documents of the training mix's validation split (books, arXiv, open-access books, US government documents, UK
  Hansard; 428,509 distinct tokens, so no text up to 256k repeats) (`scripts/e41_needle_battery.sh`, one RTX 3090,
  2026-12-19 15:28–16:11 UTC; 7.7, 18.3 and 54.2 s per text at 64k, 128k and 256k, peak 8.7 GB).
- **512k–4M** (8 texts per length; one text is 7 digits, 12.5 % of a row): filler from the same five sources'
  validation split of a larger mix, 13,398,810 distinct tokens, so no text repeats. Read **window by window**:
  65,536-token windows with 8,192 tokens of overlap, the far read's keys and values carried along, so every earlier
  token stays readable (`--stream_from 524288`); the length scale on (`--q_scale_log 262144`: queries ×1.06, ×1.11,
  ×1.17 and ×1.22 at 512k, 1M, 2M and 4M); the carry where a row says so (`--carry 64`, add mode: every later pass also reads the 64 best places each
  earlier pass opened). 512k–2M without the carry: one NVIDIA L40S, 2026-12-18; 4M: two RTX 3090, 2026-12-19
  00:34–04:31 UTC (without the carry) and 09:44–13:37 UTC (with); 512k–2M with the carry: two RTX 3090,
  2026-12-19 13:44–15:28 UTC.
- **10M** (10,485,760 tokens, 4 texts, one number each at depth (d + 0.5) / 4 for d = 0–3; the same filler pool):
  the same read with the length scale (×1.30) and the carry, each window's concepts built 128 blocks at a time
  (`--slice_blocks 128`, code `4e022d8d`: the same read in less memory). This model: two RTX 3090, 2026-12-19 21:29
  UTC – 2026-12-20 08:57 UTC. concept-tree-140m-12.2bt: one NVIDIA L40S per text, 2026-12-07 (without the carry, all
  four texts) and 2026-12-09 (with the carry, the two farthest numbers' texts).
- **The other models** get the same texts in their own tokens. concept-tree-140m-12.2bt reads them the same way
  (length scale on); Qwen3-0.6B-Base and Qwen3.5-0.8B-Base get their last window before the answer
  (`scripts/e41_long_needle_hf.py`; 32,768 and 262,144 tokens), and the whole text where it fits.

| Digits right, of 7 × texts (whole number right, of texts) | 64k | 128k | 256k | 512k | 1M | 2M | 4M | 10M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **this model, with the carry** | | | | **56/56 (8/8)** | **55/56 (7/8)** | **55/56 (7/8)** | **48/56 (4/8)** | **25/28 (2/4)** |
| **this model** | **224/224 (31/32)** | 214/224 (**27/32**) | **223/224 (31/32)** | **56/56 (8/8)** | 50/56 (5/8) | 50/56 (6/8) | 29/56 (0/8) | not read |
| concept-tree-140m-12.2bt, with the carry | | | | 56/56 (6/8) | 53/56 (4/8) | 52/56 (3/8) | 36/56 (0/8) | 7/14 (0/2) |
| concept-tree-140m-12.2bt | 223/224 (15/32) | 213/224 (17/32) | 212/224 (21/32) | 52/56 (5/8) | 40/56 (3/8) | 42/56 (1/8) | 24/56 (0/8) | 20/28 (1/4) |
| Qwen3.5-0.8B-Base, the whole text, then its last 262k | **224/224 (32/32)** | **222/224 (27/32)** | **223/224 (30/32)** | 31/56 (3/8) | 15/56 (2/8) | 6/56 (0/8) | — | — |
| Qwen3-0.6B-Base, its last 32k | 117/224 (6/32) | 60/224 (4/32) | 33/224 (2/32) | 12/56 (0/8) | 1/56 (0/8) | 0/56 (0/8) | — | — |

- **Inside 256k it is level with Qwen3.5-0.8B-Base**, which reads these texts whole: the whole number in 31, 27 and
  31 of 32 texts against 32, 27 and 30, the digits 224, 214 and 223 of 224 against 224, 222 and 223. Its first answer
  token is the space before the number in 95 of 96 texts (one " the" at 64k); concept-tree-140m-12.2bt found nearly
  as many digits (223, 213 and 212) but the whole answer in 15, 17 and 21, its first token often " the" or a colon.
- **Past 256k without the carry** this model keeps every digit at 512k (56 of 56, the whole number in 8 of 8) and 50
  of 56 at 1M and 2M; concept-tree-140m-12.2bt 52, 40 and 42 with the same length scale. At 4M the two are 29 and 24.
- **The Qwen models past their windows** find the number only when it falls in their last window: Qwen3.5-0.8B-Base
  found 3 of the 4 numbers inside its last 262k at 512k, 2 of 2 at 1M and 0 of 1 at 2M; Qwen3-0.6B-Base 1 of 1 at
  512k. With a number outside the window neither can find it, so their counts fall with length by construction.
- **The carry** is no worse anywhere past 256k: 56, 55 and 55 digits at 512k, 1M and 2M (without it 56, 50 and 50),
  the whole number in 8, 7 and 7 of 8 (8, 5 and 6); at 4M it lifts this model from 29 to 48 digits (12 → 23 and
  17 → 25 on the two halves of the texts) and from 0 to 4 whole numbers. The carry helps concept-tree-140m-12.2bt too
  (56, 53, 52 and 36 digits at 512k–4M against 52, 40, 42 and 24); this model stays ahead with it at 1M–4M, most at
  4M (48 against 36) and on whole numbers (26 of 32 texts at 512k–4M against 13).
- **Time and memory** (this model, read window by window): 120, 359 and 998 s per text at 512k, 1M and 2M on one
  NVIDIA L40S (peak 9.6 GB of GPU memory at 2M), 140, 370 and 1,034 s with the carry on one RTX 3090; 4M ≈3,440 s without the carry and ≈3,490 s with it on one RTX 3090,
  peak ≈17.5 GB either way. Qwen3.5-0.8B-Base reads its last 262k in 32–38 s a text.

### Ten million tokens

| The number's distance before the question | this model, with the carry | concept-tree-140m-12.2bt | concept-tree-140m-12.2bt, with the carry |
|---|---:|---:|---:|
| ≈9.2M tokens (depth 1/8) | **5 of 7** | 2 of 7 | 2 of 7 |
| ≈6.6M tokens (depth 3/8) | **6 of 7** | 5 of 7 | 5 of 7 |
| ≈3.9M tokens (depth 5/8) | **7 of 7, whole** | **7 of 7, whole** | not read |
| ≈1.3M tokens (depth 7/8) | **7 of 7, whole** | 6 of 7 | not read |
| Digits right (whole numbers) | **25 of 28 (2 of 4)** | 20 of 28 (1 of 4) | 7 of 14 (0 of 2) |
| First digit right | 4 of 4 | 4 of 4 | 2 of 2 |

- **Read as measured:** with the carry this model gets 25 of the 28 digits and 2 whole numbers, concept-tree-140m-12.2bt
  20 and 1 on the same texts, questions and read settings; the two farthest numbers (≈6.6M and ≈9.2M tokens back) are
  not given whole by either model.
- **What is not separated:** this model was not read at 10M without the carry. On concept-tree-140m-12.2bt the carry
  changed nothing at 10M (2 and 5 of 7 on the two farthest numbers, with and without), so the difference between the
  two models at 10M is this model's training and the carry together, not the carry alone.
- **Four texts:** one text is 7 of the 28 digits, so a difference of a few digits is within chance.
- **Time and memory:** this model ≈20,300 s (≈5.6 h) a text on one RTX 3090, peak ≈20.1 GB with the sliced build;
  concept-tree-140m-12.2bt's reads of 2026-12-07, before the sliced build, ≈20,000 s a text (one card ran slow,
  ≈27,900 s), peak ≈39.9 GB on one NVIDIA L40S.

Result files: `long_context/beyond_window/` (`python summarise.py` there prints the table; the 10M files are
`far_*_10M_*`).

## BABILong

`evaluation/babilong_eval.py`, one RTX 3090, 2026-12-19 17:27–17:50 UTC: bAbI stories hidden in book text; qa1, qa2
and qa3 need one, two and three facts combined, the answer is one of six rooms (chance 0.17), scored as the most likely
of the six rooms' first tokens after "Answer: The answer is". 50 questions per task and length, the same questions
for every model; the other models' results from concept-tree-140m-12.2bt's card (2026-12-05/06), each Qwen model given
its last window. qa1 / qa2 / qa3:

| Length | **concept-tree-140m-66.1bt** | concept-tree-140m-12.2bt | Qwen3-0.6B-Base (its last 32k) | Qwen3.5-0.8B-Base (its last 262k) |
|---|---|---|---|---|
| no filler text | 0.48 / 0.22 / 0.22 | 0.44 / 0.22 / 0.18 | 0.56 / 0.44 / 0.16 | 0.46 / 0.42 / 0.18 |
| 4k | 0.30 / 0.22 / 0.10 | 0.14 / 0.18 / 0.16 | 0.22 / 0.28 / 0.22 | 0.26 / 0.22 / 0.14 |
| 16k | 0.24 / 0.18 / 0.12 | 0.14 / 0.26 / 0.24 | 0.20 / 0.20 / 0.10 | 0.20 / 0.16 / 0.22 |
| 32k | 0.22 / 0.16 / 0.10 | 0.18 / 0.20 / 0.18 | 0.20 / 0.14 / 0.20 | 0.26 / 0.08 / 0.18 |

With no filler text both Qwen models answer qa2 about twice as often as our models. From 16k every model is near the
guessing rate, the Qwen models also inside their windows, where the whole story is visible: at this size the test
separates no model past a few thousand tokens (concept-tree-140m-12.2bt's card runs it to 1M with the same result), so
this model was run to 32k only. Result files: `long_context/beyond_window/babilong_*.json`.

## Loading with from_pretrained

The release folder is written by `scripts/export_hub_model.py` (modeling code generated from the MrCogito source,
with `nn/concept_tree.py` for the tree read and its two test-time switches; `auto_map`, weights, tokenizer,
`export_manifest.json`). Checks:

- `tests/test_hub_export.py` with this checkpoint on an RTX 3090 (2026-12-19 15:27 UTC; the CPU tests, with
  `tests/test_tree_carry.py`, 44 of 44): the export's loss on a fixed 182-token text equals our evaluation loader's
  (2.67434 both, largest per-token difference 0.0003); on a 16,384-token book with flex attention, where the tree is
  built and walked, 3.08872 both (4.4 s, 1.7 GB peak); 🤗 greedy decoding after the 16k prefix equals our cached
  decoder token for token; seeded sampling repeats; beam search runs.
- The board tests through lm-eval's stock `hf` model on the release folder (`from_pretrained`, bf16, 2026-12-19
  17:24–17:32 UTC): BLiMP 80.47 %, ARC-Easy 53.79 %, WikiText-2 byte perplexity 1.89386; through our adapter
  80.47 %, 53.79 %, 1.89386 (`eval_results/e41_tree66_final_hf.json`). A reader running lm-eval on the Hub id gets
  this card's numbers.
- Clean environments with only torch 2.16 and Transformers (`python -I scripts/hub_smoke_test.py <folder> --local`,
  CPU, fp32, 2026-12-19): passed on Transformers 4.57.6 and 5.23.0, the same sentence loss (2.0986 nats per token)
  and the same seed-0 sample on both.
- From the Hub id, in the same clean environments (`python -I scripts/hub_smoke_test.py
  Meridian21Lab/concept-tree-140m-66.1bt`, the repository still private, 2026-12-19 18:00 UTC, CPU, fp32): passed on
  Transformers 4.57.6 and 5.23.0, the same sentence loss (2.0986 nats per token) and the same seed-0 sample on both
  (`hub_smoke_test.json`).
- **The switches in the export:** `set_tree_carry(model, 64)` (a function of the generated `modeling_perceiver_ar.py`)
  sets the carry on every tree read of the loaded model and `set_tree_carry(model, 0)` removes it; the length scale is
  a multiplication of the reading layer's `q_norm.weight`, as in How to use.

## Text samples

`evaluation/sample_text.py`, one RTX 3090, 2026-12-19 17:26 UTC; prompts start with `<|endoftext|>` as in training. Nucleus
sampling: temperature 0.7, top-p 0.9, repetition penalty 1.1 over prompt and reply, seeds 0, 1 and 2. Beam search: 4
beams, no repeated 3-gram, best by mean log-probability. 60 new tokens. All outputs, unedited:
`samples/samples_ours.json`. The card shows seed 0 for each prompt.

## What we have not measured

- **More than 8 texts per length past 256k** (4 at 10M), and this model at 10M without the carry; nothing in training
  is longer than 256k.
- **The length scale and the carry on ordinary text past 256k** (their effect on predicting the next word, as
  opposed to finding a planted number), and the carry below 512k.
- **A same-data control.** The continued training adds data and stages at once; the read and the data are not
  separated (section 2).
- **A second seed** of the continued training.
- **Long-document benchmarks with real questions** (LongBench) and documents past 128k with natural text: only four
  held-out documents reach 256k, none 1M.
- **Speed at inference** beyond the measurements above; **energy use**.

## Training procedure

| | Stages 1–4 and S (concept-tree-140m-12.2bt's) | C1. Continued pre-training | C2. Cool-down, 16k | C3. Cool-down, 64k | C4. 256k stage |
|---|---|---|---|---|---|
| Row length | 4,096 → 262,144; S 131,072 | 4,096 | 16,384 | 65,536 | 262,144 |
| Steps × rows per step | see its card; S 1,500 × 1 (seed 42) | 95,400 × 128 | 5,722 × 32 | 954 × 8 | 572 × 4 |
| Tokens | 11.8B + 0.197B | 50.0B | 3.0B | 0.5B | 0.6B |
| Mix | `m21mix_v2`, `m21mix_v4`, `m21mix_xl1`, the long-document pool | `m21mix_v5` trunk | `m21mix_v5` decay (= `m21mix_v4`'s) | `m21mix_v5` long (= `m21mix_v4`'s) | `m21mix_xl1_natrep` |
| Read | concept memory, then the tree | the tree, every row read normally | the tree; two fifths of the rows summaries-only | the same | the same |
| Learning rate (Muon) | see its card | 0.003 after 1,907 warm-up steps (1 %), constant | 0.003 after 171 warm-up steps, 1 − √ decay to 3e-4 | 3e-4 after 28 warm-up steps, 1 − √ decay to 3e-5 | 3e-4 after 17 warm-up steps, 1 − √ decay to 3e-5 |
| Machine | 4 × L40S; S one RTX 3090 | 4 × L40S (spot; resumed after three interruptions) | 4 × L40S | 4 × L40S | 4 × L40S |
| Speed | | ≈101.7k tokens/s | ≈24k tokens/s | ≈17k tokens/s | ≈6.3k tokens/s |
| Wall time | | ≈137 h | 34.0 h | 8.2 h | 26.3 h |

The continued pre-training is planned as 100B tokens (190,735 steps); this model takes its checkpoint at step 95,400
(50.0B tokens), which was copied aside, cooled down and trained at 256k; the trunk itself was paused at 75B.
`m21mix_v5`'s trunk reads files the earlier stages never read (each source built about ten times larger than
`m21mix_v4`'s, plus FineWeb-Edu); synthetic question-answer, math and textbook sets are 31 % of it. Its cool-down
phases are `m21mix_v4`'s decay and long phases, copied. `m21mix_xl1_natrep` is the 256k stage's natural long
documents (`m21mix_xl1_nat`) with every weight × 0.75, plus a quarter of the rows short web text (Nemotron-CC v2
high-quality 14.1 %, DCLM-Edu 10.9 %) from `m21mix_v5`'s files, packed into the same 262,144-token rows.

Muon updates the weight matrices; norms, embeddings and other vector parameters use AdamW (betas 0.9 / 0.95, weight
decay 0.1). Gradient clipping at 1.0, bf16, flex attention. Tree settings: 64 groups per closed 512-token block (3
balanced k-means iterations on the reading layer's keys), 8 nodes per container at every level above (fan 8), 64
nodes followed per level, summaries scored with the count, mean key and key spread (log n + q·μ/√d + |q|²σ²/2d), up
to 512 opened tokens from the best 512 groups of the whole text re-ranked by their best member token's own score, 4
sink tokens, a 512–1,024-token raw window (the current and previous block), four passes of the loop. The reasoner
over the tree (`tree_reasoner_layers`), the plan vector and the next-concept loss are off.

## Reproducibility

- **W&B (public project `ksopyla/MrCogito`):** continued pre-training
  [to step 66,290](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261205_162451_tree_xl_scan_rr_open_m120t_trunk),
  resumed [to 78,870](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261209_204109_tree_xl_scan_rr_open_m120t_trunk),
  [to 86,490](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261210_155716_tree_xl_scan_rr_open_m120t_trunk)
  and [past 95,400](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261211_041237_tree_xl_scan_rr_open_m120t_trunk) ·
  cool-down [at 16k](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261211_181728_tree_xl_scan_rr_testread40_m120t_decay)
  and [at 64k](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261213_041643_tree_xl_scan_rr_testread40_m120t_long) ·
  [the 256k stage](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261216_202046_tree_xl_scan_rr_testread40_m120t_long).
  The earlier stages: the concept-tree-140m-12.2bt card.
- **In this repository:** `eval_results/` (full lm-eval outputs for every model and checkpoint above),
  `long_context/` (per-document results and the summarisers `summarise.py`, `summarise_compare.py` and `paired.py`;
  `beyond_window/` the planted numbers and BABILong), `ruler/` (scores and every reply), `samples/`, `figures/make_figures.py`,
  `release_evals.sh`.
- **Code:** [commit `09f22039`](https://github.com/ksopyla/MrCogito/tree/09f22039). Experiment spec and log:
  `docs/experiments_specs/ahead/E41_tree_concept_model.md`; training protocol: `docs/1_Strategy_and_Plans/training_protocol.md`;
  the tree read and the carry: `nn/concept_tree.py` with `nn/concept_memory.py` and `nn/perceiver_ar_lm.py`; the
  continued pre-training `infra/aws/jobs/e41_cpt.sh` (arm `tree_xl_scan_rr_open`, mix `m21mix_v5`), the cool-down
  and the 256k stage arm `tree_xl_scan_rr_testread40` (`infra/aws/jobs/e41_long.sh`, mix `m21mix_xl1_natrep`); the
  planted numbers `scripts/e41_long_needle.py`; evaluation `scripts/release_evals.sh`; export
  `scripts/export_hub_model.py`.
