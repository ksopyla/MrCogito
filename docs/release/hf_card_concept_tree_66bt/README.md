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
  - size-140m
  - budget-66.1bt
  - long-context
  - base-model
  - research
  - pytorch
  - e41                        # internal experiment code (secondary label)
datasets:
  - nvidia/Nemotron-CC-v2
  - nvidia/Nemotron-CC-Math-v1
  - nvidia/Nemotron-Pretraining-Specialized-v1
  - HuggingFaceTB/dclm-edu
  - HuggingFaceFW/fineweb-edu
  - common-pile/stackv2_edu_filtered
  - common-pile/project_gutenberg_filtered
  - common-pile/arxiv_papers_filtered
  - common-pile/doab_filtered
  - common-pile/usgpo_filtered
  - common-pile/uk_hansard_filtered
  - allenai/dolma3_longmino_pool
  - HuggingFaceTB/smol-smoltalk
model-index:
  - name: concept-tree-140m-66.1bt
    results:
      - task: {type: text-generation, name: Finding facts in long text (RULER, 13 tasks, 8k tokens)}
        dataset: {type: ruler, name: RULER}
        metrics: [{type: accuracy, value: 56.3, name: share of expected answers found (%)}]
      - task: {type: text-generation, name: Grammar (BLiMP, 67 sets, 0-shot)}
        dataset: {type: blimp, name: BLiMP}
        metrics: [{type: accuracy, value: 80.47, name: accuracy (%)}]
      - task: {type: text-generation, name: Language modelling (WikiText-2)}
        dataset: {type: wikitext, name: WikiText-2}
        metrics: [{type: perplexity, value: 1.894, name: byte perplexity (lower is better)}]
---

# concept-tree-140m-66.1bt: a small base model that reads a planted fact four million tokens back

**`Meridian21Lab/concept-tree-140m-66.1bt`** · [Project page](https://ai.ksopyla.com/projects/concept-reasoning/) ·
[Code](https://github.com/ksopyla/MrCogito/tree/09f22039) · [Evaluation details](EVALUATION.md) ·
Training on W&B: [continued pre-training](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261205_162451_tree_xl_scan_rr_open_m120t_trunk),
[cool-down at 16k](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261211_181728_tree_xl_scan_rr_testread40_m120t_decay),
[at 64k](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261213_041643_tree_xl_scan_rr_testread40_m120t_long),
[256k stage](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261216_202046_tree_xl_scan_rr_testread40_m120t_long) ·
The same model at 12.2B tokens: [concept-tree-140m-12.2bt](https://huggingface.co/Meridian21Lab/concept-tree-140m-12.2bt) ·
Same layers and first stage: [concept-memory-140m-11.5bt](https://huggingface.co/Meridian21Lab/concept-memory-140m-11.5bt) ·
The 0.49B model of the same design: [concept-tree-490m-126.9bt](https://huggingface.co/Meridian21Lab/concept-tree-490m-126.9bt)

A 141.5M-parameter English base language model, trained from scratch on 66.1B tokens of public data. It keeps every
earlier part of a document as a **tree of summaries**, our own design: each 512-token block is filed into 64 groups of
tokens with similar meaning, and the groups are summarised again at every level above (8 per block, then 8 per 4k,
32k and 256k tokens), like a table of contents over chapter and page summaries. For every next word the model walks
the tree from the top, follows the branches that matter, reads every other branch as one summary, and opens the
best-matching earlier tokens word for word. The tree adds no weights: a summary is the sum of its parts.

It is a public model of [MrCogito](https://ai.ksopyla.com/projects/concept-reasoning/), a project building models that
compress long text into concepts and reason over them, aiming at about 10M tokens of context. A research release:
base model, one training seed, not instruction-tuned.

**What is new against [concept-tree-140m-12.2bt](https://huggingface.co/Meridian21Lab/concept-tree-140m-12.2bt):**
the same layers and the same weights up to its summary stage, then 54B more tokens: 50B of a larger mix (a third
synthetic questions and answers, math and textbooks), a 3.5B-token cool-down on long documents, and one stage on
256k-token rows with a quarter short web text, which trains the summaries and the language together. Two switches at
test time, with no retraining, take the read past its 256k-token training rows: a **length scale** on the reading
layer and a **carry** that lets the later passes of the looped reading layer keep what the first passes found.

## Highlights

- **Finds a planted number four million tokens back, and most of its digits at ten million.** One 7-digit number
  hidden in 512k to 10M tokens of non-repeating book, paper and report text (8 texts per length, 4 at 10M): with the
  carry this model gets **56, 55, 55 and 48 of the 56 digits** at 512k, 1M, 2M and 4M tokens, the whole number in 8,
  7, 7 and 4 of 8 texts (without the carry 56, 50, 50 and 29), and **25 of 28 digits at 10M**, the whole number in 2
  of 4 (concept-tree-140m-12.2bt on the same texts: 20 of 28, 1 of 4). 10M is 40 times its longest training row,
  read window by window on one 24 GB card.
  Qwen3.5-0.8B-Base, which holds 262k tokens, gets 31, 15 and 6 of 56 from its last 262k at 512k, 1M and 2M; inside
  256k the two give the whole number equally often (89 of 96 texts each).
- **Reads long documents as well as a model 2.5× its size.** On the last pages of 55 held-out 64k-token documents it
  needs **0.776 bits per byte** (lower is better; scale below), level with Granite 4.0 350M (0.776; ≈15T tokens),
  ahead of Gemma 3 270M (0.805), SmolLM2-135M (0.832) and concept-tree-140m-12.2bt (0.789, better on 93 % of the
  documents).
- **Its summaries carry more than half of the far text.** Read through the summaries alone, with no earlier word
  opened, it keeps **58 %** of what the far past is worth at 64k and **55 %** at 128k, against 35 % and 32 % for
  concept-tree-140m-12.2bt.
- **Better on short tasks too.** Mean of seven standard tests 48.9 % (concept-tree-140m-12.2bt 46.2 %); 18th of 101
  on the Tiny-ML Leaderboard (12.2bt: 23rd), 8th on grammar. Against SmolLM2-135M's earliest public checkpoint,
  trained on 3.8× more text (252B tokens): ahead on grammar (80.47 % against 79.72 %), 1.6 points behind on the seven
  tests.
- **One line to load, both switches included.** `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`
  loads it; the length scale and the carry are one line each (How to use). Every training source is a public Hugging
  Face dataset, and every number here has its raw result file in this repository.

<p align="center"><img src="figures/far_read.png" width="760" alt="Digits of a planted number right against the length of the text, 64k to 10M tokens. This model with the carry stays at 98–100 % to 2M, 86 % at 4M and 89 % at 10M; concept-tree-140m-12.2bt with the carry 93–95 % at 1M–2M and 64 % at 4M, without it 71–75 %, 43 % at 4M and 71 % at 10M; Qwen3.5-0.8B-Base is near 100 % inside its 262k window and falls to 11 % at 2M; Qwen3-0.6B-Base falls past its 32k window."></p>

*The planted number's digits found, by length of the text. Up to 256k one forward per text (32 texts per length);
past it, read window by window (8 other texts per length, 4 at 10M, the length scale on). The Qwen models read their
last window; Qwen3.5-0.8B-Base holds texts up to 256k whole. concept-tree-140m-12.2bt with the carry was read on two
of the 10M texts only: in the table below, not drawn.*

## Results at a glance

All numbers in this table come from **one harness**, run by us on RTX 3090 cards (2026-11-17/18 and 2026-12-04 for
the reference models, 2026-12-05 for concept-tree-140m-12.2bt, 2026-12-18/19 for this model): EleutherAI's
lm-evaluation-harness 0.4.11, 0-shot, all test items, max length 2,048; each model in its training precision (bf16).
Long documents: our cross-model test (below). Accuracy in %, higher is better; best in each row in **bold**.

| Measure | Chance | **concept-tree-140m-66.1bt** · 66.1B tokens | concept-tree-140m-12.2bt · 12.2B | SmolLM2-135M · 252B ¹ | LFM2.5-350M-Base · 28T ² | Qwen3-0.6B-Base · 36T ² | Qwen3.5-0.8B-Base ² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grammar (BLiMP, 67 sets) | 50 | 80.47 ± 0.14 | 80.37 | 79.72 | 80.17 | **82.06** | 81.22 |
| Science quiz (ARC-Easy) | 25 | 53.79 ± 1.02 | 49.20 | 61.62 | 70.03 | 65.36 | **70.50** |
| Hard science quiz (ARC-Challenge) | 25 | 24.2 | 21.0 | 27.1 | 38.2 | 33.4 | **38.3** |
| Sensible continuation (HellaSwag) | 25 | 31.8 | 29.9 | 32.6 | 37.1 | 41.1 | **41.9** |
| Science with a passage (SciQ) | 25 | 81.6 | 77.5 | 80.4 | 90.1 | 93.3 | **94.5** |
| Last word of a passage (LAMBADA) | ≈0 | 36.4 | 31.3 | 35.0 | 35.8 | **53.7** | 50.8 |
| Physical common sense (PIQA) | 50 | 64.0 | 62.4 | 65.9 | 66.6 | 70.0 | **70.1** |
| Pronoun resolution (WinoGrande) | 50 | 50.8 | 51.8 | 50.9 | 55.6 | 58.6 | **60.1** |
| **Mean of the 7 tasks above** | 28.6 | 48.9 | 46.2 | 50.5 | 56.2 | 59.3 | **60.9** |
| Wikipedia text (WikiText-2), bits per byte ↓ | — | 0.921 | 0.966 | 0.905 | 1.078 | **0.789** | 0.797 |
| **Long documents**, bits per byte ↓ (most context the model reads) | — | 0.776 (61k) | 0.789 (61k) | 0.933 (2k) | 0.879 (4k, its best) | 0.732 (32k) | **0.711** (61k) |
| **Gain from far context**, 1k → most, bits per byte ↑ | 0 | 0.049 | 0.054 | 0 (reads 2k) | −0.035 (worse with more) | 0.045 | **0.069** |
| **Finding facts far back** (RULER at 8k, mean of 13) ↑ | ≈0 | 0.56 | 0.53 | — (reads 2k) | 0.42 | 0.73 | **0.83** |
| **A planted number at 1M tokens**, digits right of 56 ↑ | ≈6 | **55** (50 without the carry) | 53 (40 without) ³ | — (reads 2k) | — (reads 32k) | 1 (its last 32k) | 15 (its last 262k) |
| Tiny-ML Leaderboard place (of 101) ⁴ | | 18th | 23rd | 9th | 12th (over the 150M cap) | over the 150M cap | over the 150M cap |

¹ SmolLM2-135M's **earliest public training checkpoint** (step 240,000, ≈252B tokens, 3.8× ours), the closest to our
budget a reader can check; its final ≈2T-token model is in the leaderboard table below (7 tasks 53.9 %, long documents
0.832 bits per byte at its 8k limit). These early checkpoints read 2,048 tokens; SmolLM2's 8k context came in its
last training phase.
² 2.5×, 4.2× and 5.3× our size. Training tokens as each card reports them (quoted); Qwen3.5's card does not state
them. LFM2.5's card states a 32k context; on these documents it predicts best with 4k and worse with more (checked in
fp32 and bf16, two attention kernels, Transformers 4.57 and 5.23).
³ With the length scale and the carry switched on, as for this model past 256k tokens (the carry is a function of this
model's modeling code; concept-tree-140m-12.2bt was read with the repository's script); 29 with neither.
⁴ The [Tiny-ML Leaderboard](https://huggingface.co/spaces/Glint-Research/Tiny-ML-Leaderboard) formula reproduced from
its page (snapshot of 2026-11-14), each of our runs placed on its own. WikiText-2 is reported there as byte perplexity:
1.894 for this model (bits per byte = log₂ of it).

**What "bits per byte" means.** The number of bits a model needs, on average, to store each byte (about one
character) of text it has not seen, using its own predictions: 0 would be perfect prediction, 8 is plain text with no
prediction at all, and lower is better. There is no 0-to-1 scale. On the same pages, gzip needs 2.49 bits per byte,
xz 1.97 and bzip2 1.77; this model needs 0.776, so it could store those pages in about a tenth of their size. It
counts bytes rather than tokens, so models with different tokenizers compare fairly. At these values a difference of
0.01 is about 1.3 %.

<p align="center"><img src="figures/radar.png" width="560" alt="Radar chart of six standard benchmarks for concept-tree-140m-66.1bt (this model), concept-tree-140m-12.2bt and SmolLM2-135M at its 252B-token checkpoint. This model is outside concept-tree-140m-12.2bt on every axis; SmolLM2 is further out on the science quizzes, HellaSwag and WikiText, level on grammar and SciQ."></p>

*Six standard benchmarks, same harness for all three, each score as a share of the best of the three (rim = best).*

**Against concept-tree-140m-12.2bt** (same tests, documents and settings): long documents 0.013 bits per byte better
([+0.011, +0.015], on 93 % of the documents), and 0.047 nats per token better at 128k; the summaries alone keep 58 %
of the far past's worth instead of 35 %; the seven standard tests +2.8 points, ARC-Easy +4.6, LAMBADA +5.0, WikiText
0.045 bits per byte better; RULER +0.03 to +0.05 at 4k–32k. Paired differences with intervals:
[EVALUATION.md](EVALUATION.md#what-the-continued-training-changed).

## Long documents

<p align="center"><img src="figures/long_docs.png" width="860" alt="Bits per byte on the last pages of 55 held-out 64k-token documents against the context each model is given. This model improves steadily up to 61k tokens and ends level with Granite 4.0 350M, ahead of concept-tree-140m-12.2bt, Gemma 3 270M and SmolLM2-135M; Qwen3-0.6B-Base and Qwen3.5-0.8B-Base are ahead; LFM2.5-350M-Base gets worse past 4k."></p>

Every model reads the same characters: the last ≈16 KB of each 64k-token span is the target, and the context before
it is cut to the budget on the x-axis (sliding windows past a model's maximum length). Held-out documents from five
public sources (Gutenberg books, arXiv papers, open-access academic books, US government publications, UK
parliamentary debates); our models trained on other documents of these sources, the others may have seen these very
documents. One RTX 3090; reference models 2026-11-18 and 2026-12-04, this model 2026-12-18.

| Model | Size | Training tokens | Reads at most | Bits per byte ↓ | Gain, 1k → most ↑ | Another document's far past ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **concept-tree-140m-66.1bt** | 141.5M | 66.1B | 10M (tested to 64k here) | **0.776** | **0.049** [0.036, 0.065] | 0.813 |
| concept-tree-140m-12.2bt | 141.5M | 12.2B | 2M (tested to 64k here) | 0.789 | 0.054 [0.039, 0.070] | 0.828 |
| concept-memory-140m-11.5bt | 141.5M | 11.5B | 64k | 0.795 | 0.051 [0.037, 0.067] | 0.832 |
| SmolLM2-135M, 252B checkpoint | 134.5M | 252B | 2k | 0.933 | — | 0.932 |
| SmolLM2-135M, final | 134.5M | ≈2T | 8k | 0.832 | 0.018 [0.014, 0.024] | 0.836 |
| Gemma 3 270M | 268.1M | 6T | 32k | 0.805 | 0.038 [0.029, 0.049] | 0.827 |
| Granite 4.0 350M base | 352.4M | ≈15T | 32k | 0.776 | 0.041 [0.033, 0.051] | 0.798 |
| LFM2.5-350M-Base | 354.5M | 28T | 32k | 0.879 at 4k; 0.928 at 28k | −0.035 [−0.051, −0.020] | 0.933 |
| Qwen3-0.6B-Base | 596.0M | 36T | 32k | 0.732 | 0.045 [0.036, 0.056] | 0.759 |
| Qwen3.5-0.8B-Base | 752.4M | not stated | 262k | 0.711 | 0.069 [0.054, 0.085] | 0.757 |

Training tokens as each card reports them (quoted); 95 % bootstrap intervals over documents. "Another document's
far past": the own last 4k tokens kept, everything older taken from a different document of the same source.

- **Level with Granite 4.0 350M** (+0.000 [−0.014, +0.015]; better on 44 % of the documents), with 2.5× fewer
  parameters and ≈230× less training text; ahead of Gemma 3 270M by 0.029 ([+0.015, +0.044], 73 %) and of
  SmolLM2-135M's final model by 0.057 ([+0.040, +0.076], 91 %).
- **Behind the larger models:** Qwen3-0.6B-Base by 0.043 and Qwen3.5-0.8B-Base by 0.064 bits per byte; they have
  4–5× our parameters and ≈550× our training text where stated.
- **It reads the content.** With another document's far past it scores 0.813, worse than a plain 4k cut (0.809) and
  worse than the real past on all 55 documents.
- **The gain from far context stays large** (0.049 from 1k to 61k; Qwen3-0.6B-Base 0.045, Granite 4.0 350M 0.041);
  the continued training lowered the short-context loss more than the long one (1k: −0.017, 61k: −0.013).

Our own tests on longer documents and with parts of the read switched off (16k, 64k and 128k spans in our tokens)
are in [EVALUATION.md](EVALUATION.md#our-own-long-context-tests). In short: at 128k the whole document is
0.007 nats per token better than its last 61k ([−0.003, +0.021]); switching the far read off costs 0.27 nats per
token at 64k; reading through the summaries alone costs 0.11 (concept-tree-140m-12.2bt 0.19).

## Finding facts far back

### Planted numbers, 64k to 10M tokens

RULER's number needle (`One of the special magic numbers for <word> is: <7 digits>.`) planted in held-out books,
papers and reports joined to the asked length, RULER's question at the end. Scored teacher-forced: the model's best
guess at each of the number's 7 digits, given the right ones before it. Up to 256k tokens each text is one forward
(32 texts per length); past 256k, this model's longest training row, it reads window by window with every earlier
token still readable, the length scale on (8 texts per length, 4 at 10M, no filler text repeated: 13.4M distinct tokens).

| Digits right (whole number right) | 64k ⁵ | 128k ⁵ | 256k ⁵ | 512k | 1M | 2M | 4M | 10M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| | of 224 (32) | of 224 (32) | of 224 (32) | of 56 (8) | of 56 (8) | of 56 (8) | of 56 (8) | of 28 (4) |
| **this model, with the carry** | | | | **56 (8)** | **55 (7)** | **55 (7)** | **48 (4)** | **25 (2)** |
| **this model** | **224 (31)** | 214 (**27**) | **223 (31)** | **56 (8)** | 50 (5) | 50 (6) | 29 (0) | not read |
| concept-tree-140m-12.2bt, with the carry | | | | 56 (6) | 53 (4) | 52 (3) | 36 (0) | 7 (0) ⁷ |
| concept-tree-140m-12.2bt | 223 (15) | 213 (17) | 212 (21) | 52 (5) | 40 (3) | 42 (1) | 24 (0) | 20 (1) |
| Qwen3.5-0.8B-Base, the whole text, then its last 262k | **224 (32)** | **222 (27)** | **223 (30)** | 31 (3) | 15 (2) | 6 (0) | — | — |
| Qwen3-0.6B-Base, its last 32k | 117 (6) | 60 (4) | 33 (2) | 12 (0) | 1 (0) | 0 (0) | — | — |

⁵ The texts of concept-tree-140m-12.2bt's card (held-out validation documents of the training mix, no text repeated
up to 256k). ⁷ Two of the four 10M texts: of 14 digits (2 numbers); without the carry on the same two, also 7 (0).

- **Inside 256k it answers as often as a model that reads the whole text:** the whole number in 31, 27 and 31 of
  32 texts at 64k, 128k and 256k (89 of 96), Qwen3.5-0.8B-Base 32, 27 and 30 (89); the digits 224, 214 and 223 of 224
  against 224, 222 and 223. concept-tree-140m-12.2bt found nearly as many digits but gave the whole answer in 53 of
  96: its first token was often " the" or a colon instead of the space before the number.
- **Past the window of every model we compared:** at 1M tokens it gets 55 of 56 digits with the carry (50 without)
  where Qwen3.5-0.8B-Base, which reads its last 262k tokens, gets 15, and the whole number in 7 of 8 texts against 2.
- **The carry** (every later pass of the looped reading layer also reads the 64 places each earlier pass opened)
  lifts 4M from 29 to 48 digits and from 0 to 4 whole numbers, the best 4M read of any of our models (concept-tree-140m-12.2bt with the carry: 36 and
  0), and costs
  nothing below: 56, 55 and 55 digits at 512k, 1M and 2M against 56, 50 and 50 without it.
- **Ten million tokens** (4 texts, 40 times its longest training row, with the carry): 25 of 28 digits and the whole
  number in 2 of 4, against 20 of 28 and 1 of 4 for concept-tree-140m-12.2bt on the same texts. By the number's
  distance before the question: ≈1.3M and ≈3.9M tokens back the whole number (concept-tree-140m-12.2bt: 6 of 7 digits
  and the whole number), ≈6.6M back 6 of 7 digits (5), ≈9.2M back 5 of 7 (2); the two farthest are not given whole.
  This model was not read at 10M without the carry, and on concept-tree-140m-12.2bt the carry changed nothing at 10M
  (7 of 14 digits on two texts, with and without), so the difference is this model's training and the carry together,
  not the carry alone.
- **Time and memory:** a 4M text takes ≈58 minutes and ≈17.5 GB of GPU memory on one RTX 3090, read window by
  window, with or without the carry; a 10M text ≈5.6 hours and ≈20 GB on one RTX 3090, with each window's concepts
  built in slices (concept-tree-140m-12.2bt's 10M reads, before that change, used ≈40 GB on one NVIDIA L40S). Method,
  every count and the time per length: [EVALUATION.md](EVALUATION.md#planted-numbers-to-10m-tokens).

### RULER

The standard long-context suite: 13 tasks, 100 prompts per task and length, greedy decoding, each task's own answer
length; score = share of the expected answers found in the reply (0 to 1, higher is better). Every model runs through
the same harness, its prompts sized in its own tokens; RTX 3090 cards, 2026-11-18 and 2026-12-04 (reference models),
2026-12-05 (concept-tree-140m-12.2bt), 2026-12-18/19 (this model). Not zero-shot for our models: the earlier
training stages included planted-fact lookups and recall rows of a similar shape.

<p align="center"><img src="figures/ruler_radar.png" width="900" alt="Four small radar charts of RULER at 8k tokens by task family, this model and concept-tree-140m-12.2bt each against one reference model: SmolLM2-135M, Gemma 3 270M, Granite 4.0 350M and LFM2.5-350M-Base. This model is outside every reference on distractor keys and several values, inside Granite 4.0 350M on following variables and questions."></p>

| RULER at 8k, by task family | **concept-tree-140m-66.1bt** | concept-tree-140m-12.2bt | SmolLM2-135M | Gemma 3 270M | Granite 4.0 350M | LFM2.5-350M-Base | Qwen3-0.6B-Base | Qwen3.5-0.8B-Base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| One needle | 0.90 | **1.00** | 0.72 | 0.55 | **1.00** | 0.83 | **1.00** | **1.00** |
| Needle among distractor keys | 0.62 | 0.56 | 0.20 | 0.34 | 0.42 | 0.36 | 0.69 | **0.97** |
| Several values or keys at once | 0.72 | 0.57 | 0.28 | 0.29 | 0.70 | 0.51 | 0.82 | **0.95** |
| Count words | 0.46 | 0.39 | 0.11 | 0.34 | 0.31 | 0.05 | 0.49 | **0.59** |
| Follow variables | 0.04 | 0.00 | 0.06 | 0.00 | 0.17 | 0.13 | **0.81** | 0.77 |
| Answer questions | 0.18 | 0.17 | 0.15 | 0.15 | 0.27 | 0.31 | 0.46 | **0.49** |
| **Mean of the 13 tasks, 8k** | 0.56 | 0.53 | 0.30 | 0.33 | 0.54 | 0.42 | 0.73 | **0.83** |
| Mean of the 13 tasks, 4k | 0.61 | 0.58 | 0.40 | 0.48 | 0.62 | 0.47 | 0.84 | **0.87** |
| Mean of the 13 tasks, 16k | 0.49 | 0.44 | — | — | — | — | 0.68 | **0.79** |
| Mean of the 13 tasks, 32k | 0.47 | 0.43 | — | — | — | — | 0.60 | **0.77** |

- **Above concept-tree-140m-12.2bt at every length:** +0.034, +0.031, +0.046 and +0.035 at 4k, 8k, 16k and 32k (by
  prompt, every interval clear of zero), most on several values at once (0.72 against 0.57 at 8k) and on one pair
  among many alike (0.87 against 0.62).
- **Ahead of the same-size references at 8k:** SmolLM2-135M (0.30), Gemma 3 270M (0.33) and LFM2.5-350M-Base
  (0.42); level with Granite 4.0 350M (0.54). Qwen3-0.6B-Base and Qwen3.5-0.8B-Base (4–5× our size) lead every
  family, most of all on following variables, where this model scores near 0.
- **One task moved down:** copying a 36-character ID, 0.71 at 8k against 0.99; nearly every miss repeats the question
  ("the special magic uuid for …") instead of giving the ID. Every task at every length:
  [EVALUATION.md](EVALUATION.md#ruler).

<p align="center"><img src="figures/ruler_lengths.png" width="860" alt="Six small charts, one per RULER task family, share of answers found against context length from 4k to 32k tokens for this model and concept-tree-140m-12.2bt. This model is above on distractor keys, several values and counting words, below on one needle, level on following variables and questions."></p>

*RULER by task family, 4k to 32k tokens: this model (violet) and concept-tree-140m-12.2bt (red, dashed).*

## Tiny-ML Leaderboard

The board ranks models up to 150M parameters on grammar (BLiMP), the easy science quiz (ARC-Easy) and Wikipedia text
(WikiText-2 byte perplexity, lower is better), with a bonus of up to 50 % for small size. Board entries are the
board's own runs (quoted, snapshot 2026-11-14); rows in *italics* are our runs of other models, each placed on its own.

| Place | Model | Size | Training tokens | BLiMP % ↑ | ARC-Easy % ↑ | WikiText-2 byte ppl ↓ | Quality ⁶ | Board score |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Tiny Chick 10M V3 | 9.6M | 24.6B | 77.76 | 59.60 | 2.335 | 77.8 | 87.7 |
| 2 | Tiny Chick 10M V2.1 | 9.6M | 16.3B | 76.79 | 53.79 | 2.342 | 75.5 | 85.2 |
| 3 | Tiny Chick 10M V2 | 9.6M | 16.3B | 76.99 | 50.21 | 2.364 | 74.3 | 83.8 |
| 4 | Slayer139 1.02 | 139.3M | 24.0B | 79.22 | 65.91 | 1.862 | 81.7 | 83.4 |
| *(4)* | *SmolLM2-135M, final* | *134.5M* | *≈2T* | *80.15* | *64.27* | *1.799* | *81.5* | *83.2* |
| 5 | Boris-2-Think | 143.7M | 200B | 82.09 | 63.93 | 1.967 | 81.7 | 83.2 |
| … | | | | | | | | |
| *(9)* | *SmolLM2-135M, 252B checkpoint* | *134.5M* | *252B* | *79.72* | *61.62* | *1.873* | *80.4* | *82.1* |
| … | | | | | | | | |
| 15 | Slayer139 base | 139.3M | 23.7B | 79.41 | 57.58 | 1.875 | 78.9 | 80.5 |
| 16 | JugnuLM-53M | 53.0M | 12B | 78.14 | 51.43 | 2.040 | 76.0 | 80.5 |
| 17 | Supra2.1-Ultra-Preview-001 | 230.0M | 40.4B | 82.24 | 57.11 | 1.930 | 79.6 | 79.6 |
| **18** | **concept-tree-140m-66.1bt** | **141.5M** | **66.1B** | **80.47** | **53.79** | **1.894** | **78.0** | **79.5** |
| 19 | Supra-50M-Instruct | 51.8M | 20B | 76.30 | 52.20 | 2.560 | 74.3 | 78.7 |
| 20 | GoLLeM-v5 128M | 122.8M | 24.9B | 79.09 | 53.24 | 2.254 | 76.3 | 78.2 |
| … | | | | | | | | |
| *(23)* | *concept-tree-140m-12.2bt* | *141.5M* | *12.2B* | *80.37* | *49.20* | *1.954* | *76.2* | *77.7* |
| *(24)* | *concept-memory-140m-11.5bt* | *141.5M* | *11.5B* | *80.56* | *48.95* | *1.950* | *76.2* | *77.7* |
| … | | | | | | | | |
| *(44)* | *Pythia-160M (over the 150M cap)* | *162.3M* | *300B* | *77.48* | *43.64* | *1.924* | *73.5* | *74.5* |

⁶ Quality: the mean of BLiMP, ARC-Easy and the board's WikiText score, before the size bonus. By quality alone this
model is 12th of 101; on grammar alone, 8th. Full board with our rows: [EVALUATION.md](EVALUATION.md#tiny-ml-leaderboard).

## Data efficiency

"Data-efficient" here means a better score from the same number of training tokens, measured against the published
training checkpoints of Pythia-160M (one every 2.1B tokens) and SmolLM2-135M (from 252B tokens), all scored by us
with the same harness.

<p align="center"><img src="figures/data_eff.png" width="860" alt="Three panels, score against training tokens on a log scale: Pythia-160M's checkpoints, SmolLM2-135M's checkpoints from 252B tokens, concept-tree-140m-12.2bt at 12.2B and this model at 66.1B. On grammar this model sits above every Pythia and SmolLM2 checkpoint; on the science quiz and WikiText it is above every Pythia checkpoint and below SmolLM2's."></p>

- **Against Pythia-160M:** ahead of every checkpoint up to its final 300B tokens (4.5× ours) on grammar (80.47 %
  against at most 79.23 %), the science quiz (53.79 % against at most 45.12 %) and WikiText (1.894 against at best
  1.924 byte perplexity).
- **Against SmolLM2-135M:** ahead on grammar at every public checkpoint (79.62–80.15 %); its earliest, at 252B tokens
  (3.8× ours), is ahead on the science quiz (61.62 %) and WikiText (1.873), and 1.6 points ahead on the seven tests.
- **What 54B more tokens bought:** +4.6 points on the science quiz, +2.8 on the seven tests, 0.06 lower WikiText byte
  perplexity, +0.1 on grammar. **What it does not separate:** architecture from data; most of the gap to Pythia is
  newer, cleaner data.

## What its text looks like

Nucleus sampling (temperature 0.7, top-p 0.9, repetition penalty 1.1), 60 new tokens, seed 0, not picked; prompt in
bold, unedited, cut at a sentence end (…). More seeds and beam-search outputs: `samples/samples_ours.json`.

> **The capital of France is** Paris. It is the largest city in France and the capital of France. The capital of
> France is the largest city in France and the capital of France. …
>
> **In 1905, Albert Einstein published** his famous theory of special relativity, which states that light travels at
> the speed of light. This was a major breakthrough in physics and revolutionized the way we view the world around
> us.
>
> In 1907, Einstein was awarded the Nobel Prize in Physics for his work on special relativity. …
>
> **def fibonacci(n):**
> ```python
> return fibonacci(n-1)+fibonacci(n-2)
> ```
> How do I calculate the nth Fibonacci number?
>
> The nth Fibonacci number is:
> ```python
> n = 0
> for i in range(1, n+1):
> n = n
> ```
> …

On-topic English and code-shaped output. The first reply repeats itself; the second gets the 1905 paper right
(special relativity) and invents the prize (Einstein's Nobel Prize came in 1921, for the photoelectric effect); the
code calls itself with no base case and drops the indentation.

## How the tree of summaries works

Think of a student reading a long book for an exam. Rereading every page for every answer is what full attention
does: exact, but the cost grows with the square of the book's length. concept-memory-140m-11.5bt gives the student a
notebook with one line per group of similar words on every page, and the student scans every line for every
question. This model turns the notebook into a **book with a table of contents**: page summaries, chapter summaries
and part summaries above them. For each question the student starts at the top, opens the parts and chapters that
matter, reads the others as one line each, and rereads the best-matching words in full.

```
 tokens ─► 3 local layers ─► ┌──── looped 4 times, shared weights ────┐ ─► 8 local layers ─► next token
          (last 128 tokens)  │ tree-reading layer ─► 1 local layer    │    (last 128 tokens)
                             └────────────────────────────────────────┘
 tree-reading layer, for each new token, one softmax over:
   the document's first 4 tokens + the current and previous 512-token block, word for word
   + up to 512 earlier tokens from the best-matching groups of the whole text, word for word ("opened")
   + one summary entry for every branch not followed, at every level of the tree
 the tree, built as the text is read (no learned weights; a summary is the count, mean key, key spread and mean
 value of its tokens, so a parent is exactly the sum of its children):
   level 1: 64 groups of similar tokens per closed 512-token block (concept-memory-140m-11.5bt's groups)
   level 2: 8 nodes per block · level 3: 8 per 4k tokens · level 4: 8 per 32k · level 5: 8 per 256k · …
   the walk: at each level, from the top, follow the 64 nodes with the most estimated attention, read the rest as one
   entry each; every earlier token is represented exactly once (window, opened, or inside one summary)
```

The tokens to open are chosen from the groups of the whole text: every group gets a score for the current query (one
matrix product), the best 512 are put in the order of their best member token's own score, and their tokens are
opened up to 512. That search scores one entry per 8 earlier tokens, so its cost still grows with length (with a
small constant); the walk down bounds the summaries.

**Training the summaries.** In the cool-down and the 256k stage two fifths of the training rows are read **through
the summaries alone** (every level, nothing opened), the other three fifths normally, and every weight trains by
next-word prediction, so the summaries must carry the text.

**Two switches past the training length** (test time, no retraining; How to use):

- *The length scale.* Past its 256k-token training rows a query faces more and stronger candidates, and its attention
  over them flattens. The scale multiplies the reading layer's queries by ln N / ln 262,144 for an N-token text
  (×1.06 at 512k, ×1.11 at 1M, ×1.17 at 2M, ×1.22 at 4M; texts up to 256k unchanged), as in Scalable-Softmax
  (Nakanishi, 2025), here fixed at test time.
- *The carry.* The reading layer runs four times per token (shared weights). At 4M tokens the first passes often open
  the planted number and the later passes lose it to their own choices. With the carry, every later pass also reads
  the 64 best places each earlier pass opened for the same token, beside its own choice.

## Training

| | |
|---|---|
| **Parameters** | 141,506,208 (input and output share one token table, counted once); 122.6M without the 49,152 × 384 table; the tree adds none |
| **Shape** | width 896; 13 distinct layers; one tree-reading layer looped four times with the next layer; local layers see the last 128 tokens; 14 query heads and one key/value head of 64 in the reading layer |
| **Tokenizer** | SmolLM2's (`HuggingFaceTB/SmolLM2-135M`), 49,152 tokens; every document starts with `<\|endoftext\|>` |
| **Budget** | 66.1B tokens: concept-tree-140m-12.2bt's stages 1–4 (11.8B) and the first of its two summary-stage runs (0.2B at 128k) → continued pre-training 50.0B at 4k-token rows → cool-down 3.0B at 16k and 0.5B at 64k → 0.6B at 256k |
| **Optimizer** | Muon for the weight matrices: 0.003 after a 1 % warm-up, held through the 50B; the cool-down 0.003 → 3e-4 at 16k and 3e-4 → 3e-5 at 64k, the 256k stage 3e-4 → 3e-5 (1 − √ decay); AdamW for the rest; bf16; seed 42 |
| **Machine** | AWS spot nodes with 4 × NVIDIA L40S (48 GB) for every stage of this release |
| **Time and cost** | the 50B at ≈101.7k tokens/s, ≈137 hours of node time; the cool-down ≈42 hours; the 256k stage 26 hours; ≈ $1,650 at the spot prices paid (≈ $7–8.6/h), on top of the 12.2B model's ≈ $390 and two RTX 3090 runs; energy not measured |
| **Finished** | 2026-12-17 (the 256k stage) |

**Data, all public Hugging Face datasets.** Shares are of each stage's tokens; stages 1–4 and the summary stage are
concept-tree-140m-12.2bt's ([its card](https://huggingface.co/Meridian21Lab/concept-tree-140m-12.2bt#training) lists
their data).

| Stage | Tokens | What it reads |
|---|---:|---|
| 1–4, S. concept-tree-140m-12.2bt's stages and its first summary run (seed 42) | 12.0B | `m21mix_v2` at 4k, `m21mix_v4` at 16k and 64k with recall rows, `m21mix_xl1` at 256k, natural long documents at 128k |
| C1. Continued pre-training, 4k rows, documents packed (`m21mix_v5`, files the earlier stages never read) | 50.0B | [Nemotron-CC v2](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2) high-quality web 33 % and its Diverse-QA rewrites 17 %, [DCLM-Edu](https://huggingface.co/datasets/HuggingFaceTB/dclm-edu) 13 %, [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 10 %, educational code ([Stack v2 Edu](https://huggingface.co/datasets/common-pile/stackv2_edu_filtered)) 9 %, [Nemotron-CC-Math](https://huggingface.co/datasets/nvidia/Nemotron-CC-Math-v1) 7 %, [Nemotron](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1) Wikipedia rewrites 4 %, reading-comprehension QA 4 % and math textbooks 3 % |
| C2. Cool-down, 16k rows, one document each | 3.0B | **long documents 57 %**: science PDFs ([Dolma 3 Longmino](https://huggingface.co/datasets/allenai/dolma3_longmino_pool)) 19 %, [Gutenberg](https://huggingface.co/datasets/common-pile/project_gutenberg_filtered) books 12 %, code packed per repository 12 %, [arXiv](https://huggingface.co/datasets/common-pile/arxiv_papers_filtered) 5 %, open-access books ([DOAB](https://huggingface.co/datasets/common-pile/doab_filtered)) 3 %, [US government documents](https://huggingface.co/datasets/common-pile/usgpo_filtered) 3 %, [UK Hansard](https://huggingface.co/datasets/common-pile/uk_hansard_filtered) 3 %; web 20 %; Nemotron InfiniByte reasoning 7 %; multi-hop "libraries" 6 %; planted-fact lookups 3 %; recall rows 3 %; chat ([smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)) 4 %; two fifths of the rows read through the summaries alone |
| C3. Cool-down, 64k rows, one document each | 0.5B | science PDFs 25 %, books 25 %, code repositories 15 %, multi-hop libraries 10 %, lookups 5 %, recall rows 5 %, web 5 %, arXiv 4 %, DOAB 3 %, US GPO 3 %; two fifths summaries alone |
| C4. 256k rows | 0.6B | single long documents 45 % (books 19.5 %, US GPO 15 %, DOAB 10.5 %), packed science PDFs 19 %, code repositories 7.5 %, arXiv 4 %; **short web text 25 %** (Nemotron-CC v2 high-quality 14 %, DCLM-Edu 11 %) packed into the same rows; two fifths summaries alone |

The constructed row types (about 1 % of this release's tokens): *multi-hop libraries*, the paragraphs of 20–160
2WikiMultihopQA training questions shuffled, with the questions and answers at the end; *lookups*, 4–24 invented
facts planted in a real book passage and asked at the end; *recall rows*, lists of invented values asked back in full.
The 256k stage reads natural text only. The test sets on this card (BLiMP, ARC, WikiText, HotpotQA, SQuAD, the
held-out long documents and the planted-number texts) are not in the training data. Stage-by-stage settings:
[EVALUATION.md](EVALUATION.md#training-procedure).

## Scope and trade-offs

- **Base model.** No instruction or preference tuning; about 1 % of training text was chat transcripts rendered as
  plain text (the tokenizer folder carries a ChatML template for that reason). English, plus code.
- **Knowledge tests** (ARC, SciQ, HellaSwag, LAMBADA) are below SmolLM2-135M's 252B checkpoint on most of them
  (seven tests 48.9 % against 50.5 %; its final model 53.9 %), and below LFM2.5-350M-Base, Qwen3-0.6B-Base and
  Qwen3.5-0.8B-Base (56.2–60.9 %; 2.5–5.3× our size, ≈420–550× our text where stated).
- **Against larger models inside their windows:** Qwen3-0.6B-Base and Qwen3.5-0.8B-Base read long documents 0.04–0.06
  bits per byte better and find more facts (RULER at 8k 0.73 and 0.83 against 0.56); Qwen3.5-0.8B-Base holds 256k-token texts whole and gets
  223 of 224 digits of the planted numbers there.
- **Past 2M tokens** the read fades without the carry (29 of 56 digits at 4M) and keeps 48 with it, the whole number
  in 4 of 8 texts; at 10M, with the carry, the two numbers farthest from the question (≈6.6M and ≈9.2M tokens back)
  miss 1 and 2 of their 7 digits. 8 texts per length from 512k to 4M and 4 at 10M, so a difference of a few digits is
  within chance. The first answer token
  (a space before the number) is often a newline or a colon, which is why the digits are the measure.
- **Hard RULER tasks:** following a chain of variables stays at 0.02–0.04 at every length; copying a 36-character
  ID falls with length (0.89 at 4k, 0.29 at 16k; concept-tree-140m-12.2bt 0.99 and 0.59), the misses repeating the
  question instead of giving the ID.
- **BABILong** (bAbI facts hidden in book text, the answer one of six rooms): 0.48 / 0.22 / 0.22 on its first three
  tasks with no filler text (Qwen3-0.6B-Base 0.56 / 0.44 / 0.16), 0.30 / 0.22 / 0.10 at 4k, then near the guessing
  rate (1 in 6) at 16k and 32k; so are both Qwen models from 4k, inside their windows too.
- **The search still grows with length:** the opened tokens are chosen from a score of every group (one per 8
  earlier tokens), a small cost next to the read, but not a bounded one.
- **One training seed;** differences of a point or two between our models are within what a second seed could move.
- **Facts and safety:** it makes things up, and has no safety tuning or output filtering; not for high-stakes or
  user-facing use.

## What's next

- **Training rows past 256k tokens, aimed at 10M:** at 10M the two farthest numbers are not given whole (6 and 5 of
  7 digits ≈6.6M and ≈9.2M tokens back), and without the carry the read fades past 2M (29 of 56 digits at 4M); the
  10M work starts from there.
- **More trunk:** the 75B checkpoint of the same continued pre-training, after the same cool-down and a 256k stage of
  natural text, reads 128k documents ≈0.005 nats per token better and scores +0.35 on the seven tests than the 50B
  after the same stages (tested, not released): the trunk has flattened, the long stages move the model more.
- **A cheaper long stage:** each query scored only against its own document's top summaries, so 256k rows packed
  with short web text stop costing extra (the 256k stage with short text cost 1.7× the plain one).
- **A bounded search:** an index over the groups' keys, so the cost per token stops growing with the text.
- **The reasoner over the tree** (a learned correction of every summary and a next-concept loss: built, switched off
  here).

## How to use

Needs `torch` and `transformers` (tested with 4.57.6, 5.0.0, 5.12.0 and 5.27.1). The modeling code ships in this repository, so
loading takes `trust_remote_code=True`. Runs on one CUDA GPU in bf16.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "Meridian21Lab/concept-tree-140m-66.1bt"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16).to("cuda")

inputs = tok("The capital of France is", return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=40, do_sample=True, temperature=0.7, top_p=0.9,
                     repetition_penalty=1.1)
print(tok.decode(out[0], skip_special_tokens=True))

# scoring: mean next-token loss in nats per token
loss = model(**inputs, labels=inputs["input_ids"]).loss
```

- `generate` is 🤗 Transformers' own (sampling, greedy, beam search), running over the model's cached decoder, which
  reproduces the tree read step by step (greedy outputs with and without the cache are identical). This is a base
  model, not a chat model.
- **Long documents:** add `attn_backend="flex"` to `from_pretrained` (PyTorch flex attention on CUDA). The default,
  `sdpa`, builds a dense attention mask and suits short inputs. To score a long document, pass `labels` and
  `logits_to_keep=1`: the loss is computed in chunks; a 16k-token document takes ≈4.4 s and 1.7 GB of GPU memory on an RTX 3090.
- **Past 256k tokens, the two switches** (each a test-time change of the loaded model; texts up to 256k read the
  same with the scale on):

  ```python
  import math, sys
  n = 1_048_576                                   # tokens in the text to read
  reader = model.layers[model.config.global_layer_index].attn
  with torch.no_grad():                           # the length scale (reload the model to undo it)
      reader.q_norm.weight.mul_(max(1.0, math.log(n) / math.log(262144)))
  sys.modules[type(model).__module__].set_tree_carry(model, 64)    # the carry; 0 switches it off
  ```

  The carry works in a forward pass (scoring); `generate`'s cached decoder refuses it. Every number past 256k on
  this card was read window by window with the repository's streamed read,
  `scripts/e41_long_needle.py --stream_from 524288 --q_scale_log 262144 [--carry 64]`, which applies the same two
  switches; a 4M text needs ≈17.5 GB of GPU memory that way. The 10M texts were read with `--slice_blocks 128` (code
  [`4e022d8d`](https://github.com/ksopyla/MrCogito/tree/4e022d8d)), which builds each window's concepts a slice at a
  time: the same read in ≈20 GB.
- For exact scores, batch prompts of one length or score them one at a time: left padding moves the block edges and
  changes scores slightly.
- `modeling_perceiver_ar.py` is generated from the MrCogito source (`export_manifest.json` names the commit) and holds
  only MrCogito code. Training and evaluation code: [`09f22039`](https://github.com/ksopyla/MrCogito/tree/09f22039).

## Citation

```bibtex
@misc{sopyla2026concepttree140m66b,
  author       = {Sopyła, Krzysztof},
  title        = {concept-tree-140m-66.1bt: a small base language model that reads long documents through a tree of summaries},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/Meridian21Lab/concept-tree-140m-66.1bt}},
  note         = {Meridian21 Lab, MrCogito project. Code: \url{https://github.com/ksopyla/MrCogito}}
}

@online{sopyla2026mrcogito,
  author  = {Sopyła, Krzysztof},
  title   = {MrCogito: Concept Reasoning Model},
  year    = {2026},
  url     = {https://ai.ksopyla.com/projects/concept-reasoning/},
  urldate = {2026-12-19}
}
```

## Licence

Weights, card and code: **Apache License 2.0** (text in `LICENSE`). The training data come from public Hub datasets
under their own licences: DCLM-Edu (CC BY 4.0), FineWeb-Edu (ODC-By), Dolma 3 Longmino (ODC-By), smol-smoltalk
(Apache-2.0), the openly licensed Common Pile sources, Nemotron-Pretraining-Specialized (CC BY 4.0, CC BY-SA 4.0,
GFDL and NVIDIA terms per subset), and NVIDIA's Nemotron-CC-v2 and Nemotron-CC-Math-v1 (gated on the Hub under
NVIDIA's terms; about half of the training tokens). See each dataset's card for its terms.

## Changelog and contact

- 2026-12-19: first release (weights, modeling code with the length scale and the carry, card, evaluation page, raw
  results, figures).
- 2026-12-20: planted numbers at 10M tokens (4 texts, with the carry): 25 of 28 digits, the whole number in 2 of 4;
  concept-tree-140m-12.2bt on the same texts 20 of 28 and 1 of 4 (raw files `long_context/beyond_window/far_*_10M_*`);
  the far-read table and figure run to 10M.
- 2026-12-29: link to [concept-tree-490m-126.9bt](https://huggingface.co/Meridian21Lab/concept-tree-490m-126.9bt), the 0.49B
  model of the same design.

Krzysztof Sopyła · [ai.ksopyla.com](https://ai.ksopyla.com) · [Meridian21 Lab](https://huggingface.co/Meridian21Lab)
· questions and errors: open a discussion on this page.
