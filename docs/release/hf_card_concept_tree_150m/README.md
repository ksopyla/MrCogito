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
  - budget-12.2bt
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
  - common-pile/stackv2_edu_filtered
  - common-pile/project_gutenberg_filtered
  - common-pile/arxiv_papers_filtered
  - common-pile/doab_filtered
  - common-pile/usgpo_filtered
  - common-pile/uk_hansard_filtered
  - allenai/dolma3_longmino_pool
  - HuggingFaceTB/smol-smoltalk
model-index:
  - name: concept-tree-140m-12.2bt
    results:
      - task: {type: text-generation, name: Finding facts in long text (RULER, 13 tasks, 8k tokens)}
        dataset: {type: ruler, name: RULER}
        metrics: [{type: accuracy, value: 53.2, name: share of expected answers found (%)}]
      - task: {type: text-generation, name: Grammar (BLiMP, 67 sets, 0-shot)}
        dataset: {type: blimp, name: BLiMP}
        metrics: [{type: accuracy, value: 80.37, name: accuracy (%)}]
      - task: {type: text-generation, name: Language modelling (WikiText-2)}
        dataset: {type: wikitext, name: WikiText-2}
        metrics: [{type: perplexity, value: 1.954, name: byte perplexity (lower is better)}]
---

# concept-tree-140m-12.2bt: a small base model that reads long documents through a tree of summaries

**`Meridian21Lab/concept-tree-140m-12.2bt`** · [Project page](https://ai.ksopyla.com/projects/concept-reasoning/) ·
[Code](https://github.com/ksopyla/MrCogito/tree/26f4167b) · [Evaluation details](EVALUATION.md) ·
Training on W&B: [stage 1](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261115_052641_e37a_m120t_trunk),
[stage 2](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261124_114036_e37a_m120t_decay),
[stage 3](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261124_190049_e37a_m120t_long),
[stage 4](https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261128_025016_tree_xl_scan_rr_open_m120t_long) ·
Same layers and first stage: [concept-memory-140m-11.5bt](https://huggingface.co/Meridian21Lab/concept-memory-140m-11.5bt) ·
[topic-index-140m-11.5bt](https://huggingface.co/Meridian21Lab/topic-index-140m-11.5bt) ·
[catalogue-150m-11.5bt](https://huggingface.co/Meridian21Lab/catalogue-150m-11.5bt) ·
[full-attention-140m-11.5bt](https://huggingface.co/Meridian21Lab/full-attention-140m-11.5bt) ·
This model trained on 54B more tokens: [concept-tree-140m-66.1bt](https://huggingface.co/Meridian21Lab/concept-tree-140m-66.1bt)

A 141.5M-parameter English base language model, trained from scratch on 12.2B tokens of public data. It keeps
every earlier part of a document as a **tree of summaries**, our own design: each 512-token block is filed into 64
groups of tokens with similar meaning, and the groups are summarised again at every level above (8 per block, then 8
per 4k, 32k and 256k tokens), like a table of contents over chapter and page summaries. For every next word the
model walks the tree from the top, follows the branches that matter, reads every other branch as one summary, and
opens the best-matching earlier tokens word for word. The tree adds no weights: a summary is the sum of its parts.
A last training stage teaches the model to work from the summaries alone, so they carry more of the text.

It is a public model of [MrCogito](https://ai.ksopyla.com/projects/concept-reasoning/), a project building models that
compress long text into concepts and reason over them, aiming at about 10M tokens of context. A research release:
base model, one training seed, not instruction-tuned.

This model has the layers of [concept-memory-140m-11.5bt](https://huggingface.co/Meridian21Lab/concept-memory-140m-11.5bt)
and starts from the same first training stage (8.0B tokens, the very same weights), then reads differently and
trains on: two stages on a revised mix with recall rows (3.5B tokens), a stage on 256k-token rows with the tree read
(0.3B), and the summary stage (2 × 0.2B on long documents). Meridian21's four models released earlier read the same
first stage and then the original mix ([concept-memory](https://huggingface.co/Meridian21Lab/concept-memory-140m-11.5bt),
[topic-index](https://huggingface.co/Meridian21Lab/topic-index-140m-11.5bt),
[catalogue](https://huggingface.co/Meridian21Lab/catalogue-150m-11.5bt),
[full-attention](https://huggingface.co/Meridian21Lab/full-attention-140m-11.5bt)), so each card compares them on
the same tests; data and read are not separated here. Against them this model finds the most facts far back
(RULER at 32k 0.43 against 0.20–0.39) and reads long documents best (0.789 bits per byte against 0.795–0.812), level
on the standard tests (46.2 % against 46.2–46.5 %).

## Highlights

- **Finds more facts far back than any of our earlier 150M models.** RULER, 13 tasks that hide facts in a long text
  and ask for them (score = share of expected answers found, 1 = all): **0.578 / 0.532 / 0.443 / 0.433** at 4k / 8k /
  16k / 32k tokens, the highest of Meridian21's 150M models at 4k and 32k and level with topic-index-140m-11.5bt at
  8k and 16k (0.541 / 0.540 / 0.439 / 0.390). At 8k it is level with Granite 4.0 350M (0.538; 2.5× our size, ≈15T
  tokens) and ahead of SmolLM2-135M (0.299), Gemma 3 270M (0.326) and LFM2.5-350M-Base (0.419).
- **Reads long documents best of the models under 270M parameters.** On the last pages of 55 held-out 64k-token
  documents it needs **0.789 bits per byte** (lower is better; scale below), ahead of SmolLM2-135M (0.832; ≈2T
  tokens), Gemma 3 270M (0.805; twice our size, 6T tokens) and every earlier model of ours (0.795–0.812), and it gains
  the most from far context of any model under 0.6B parameters: 0.054 bits per byte from 1k to 61k tokens.
- **Past 64k tokens it keeps every gain.** On 128k-token documents it is 0.054–0.085 nats per token ahead of our
  four earlier models, better on all 15 documents against each; they trained to 64k, this model to 256k.
- **Its summaries carry the text.** Read through the summaries alone, with no earlier word opened, it recovers 35 % of
  what the far past is worth at 64k (17 % before the summary stage), better on all 55 documents, and its normal read
  improves too (by 0.005 nats per token).
- **Reads past its training length with one switch at test time.** Past 256k tokens, its longest training row,
  scaling the reading layer's queries with the text's length (no retraining; shorter texts read exactly as before)
  finds more of a planted number in non-repeating text: 40 of 56 digits at 1M tokens and 42 of 56 at 2M, against 29
  and 15 without (8 texts per length; whole numbers in [Finding facts far back](#finding-facts-far-back-ruler)).
- **Two million tokens on one card, and one line to load.** It reads a long text chunk by chunk with every earlier
  key and value still readable (1M tokens: ≈6 GB and ≈6 minutes on one RTX 3090; 2M: ≈10 GB and ≈21 minutes on one
  NVIDIA L40S). It loads with
  `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`, generates with 🤗 `generate` over a cached
  decoder, and gives the same leaderboard scores through that loader as through our own. Every training source is a
  public Hugging Face dataset, and every number here has its raw result file in this repository.

<p align="center"><img src="figures/radar.png" width="560" alt="Radar chart of six standard benchmarks for concept-tree-140m-12.2bt (this model), concept-memory-140m-11.5bt and SmolLM2-135M at its 252B-token checkpoint. The two Meridian21 models overlap almost everywhere; SmolLM2 is further out on the science quizzes, HellaSwag and WikiText, level on grammar, close on SciQ."></p>

*Six standard benchmarks, same harness for all three, each score as a share of the best of the three (rim = best).
This model trained on 12.2B tokens, concept-memory-140m-11.5bt on 11.5B, SmolLM2-135M on 252B at this checkpoint.
Every number, Pythia-160M and LFM2.5-350M-Base included, in the table below.*

## Results at a glance

All numbers in this table come from **one harness**, run by us on RTX 3090 cards (2026-11-17/18 for the reference
models, 2026-11-21 for the earlier Meridian21 models, 2026-12-05 for this model): EleutherAI's
lm-evaluation-harness 0.4.11, 0-shot, all test items, max length 2,048; each model in its training precision (our
models, SmolLM2 and LFM2.5 in bf16, Pythia in fp32). Long documents: our cross-model test (below). Accuracy in %,
higher is better; best in each row in **bold**.

| Measure | Chance | **concept-tree-140m-12.2bt** · 12.2B tokens | concept-memory-140m-11.5bt ¹ · 11.5B | SmolLM2-135M · 252B ² | Pythia-160M · 300B ³ | LFM2.5-350M-Base · 28T ⁴ |
|---|---:|---:|---:|---:|---:|---:|
| Grammar (BLiMP, 67 sets) | 50 | 80.37 ± 0.14 | **80.56** | 79.72 | 77.48 | 80.17 |
| Science quiz (ARC-Easy) | 25 | 49.20 ± 1.03 | 48.95 | 61.62 | 43.64 (43.52) | **70.03** |
| Hard science quiz (ARC-Challenge) | 25 | 21.0 | 21.2 | 27.1 | 19.5 (18.8) | **38.2** |
| Sensible continuation (HellaSwag) | 25 | 29.9 | 29.9 | 32.6 | 28.4 | **37.1** |
| Science with a passage (SciQ) | 25 | 77.5 | 77.0 | 80.4 | 75.4 (74.1) | **90.1** |
| Last word of a passage (LAMBADA) | ≈0 | 31.3 | 33.2 | 35.0 | 35.4 (32.8) | **35.8** |
| Physical common sense (PIQA) | 50 | 62.4 | 62.8 | 65.9 | 62.3 (62.7) | **66.6** |
| Pronoun resolution (WinoGrande) | 50 | 51.8 | 50.4 | 50.9 | 51.2 (53.1) | **55.6** |
| **Mean of the 7 tasks above** | 28.6 | 46.2 | 46.2 | 50.5 | 45.1 | **56.2** |
| Wikipedia text (WikiText-2), bits per byte ↓ | — | 0.966 | 0.964 | **0.905** | 0.944 | 1.078 |
| **Long documents**, bits per byte ↓ (most context the model reads) | — | **0.789** (61k) | 0.795 (61k) | 0.933 (2k) | 0.942 (2k) | 0.879 (4k, its best) |
| **Gain from far context**, 1k → most, bits per byte ↑ | 0 | **0.054** | 0.051 | 0 (reads 2k) | 0 (reads 2k) | −0.035 (worse with more) |
| **Finding facts far back** (RULER at 8k, mean of 13) ↑ | ≈0 | **0.53** | 0.44 | — (reads 2k) | — (reads 2k) | 0.42 |
| Tiny-ML Leaderboard place (of 101) ⁵ | | 23rd | 24th | 9th | 44th (over the 150M cap) | 12th (over the 150M cap) |

¹ [concept-memory-140m-11.5bt](https://huggingface.co/Meridian21Lab/concept-memory-140m-11.5bt), Meridian21's model
with the same layers and the same first training stage: it reads the 64 groups of every block as one flat list
(opening the best and reading the rest as summaries) and trained its later stages on the original mix, to 64k.
² SmolLM2-135M's **earliest public training checkpoint** (step 240,000, ≈252B tokens, 20× ours), the closest to our
budget a reader can check; its final ≈2T-token model is in the leaderboard table below. These early checkpoints read
2,048 tokens; SmolLM2's 8k context came in its last training phase.
³ Pythia-160M's final checkpoint, scored by us in fp32 (it loses ≈6 ARC-Easy points in bf16). In brackets:
EleutherAI's own published zero-shot results (`evals/pythia-v1/pythia-160m` in their GitHub repository, quoted).
⁴ LFM2.5-350M-Base (Liquid AI, March 2026), 2.5× our size; training tokens as its card reports (quoted). Its card
states a 32k context; on these documents it predicts best with 4k and worse with more (checked in fp32 and bf16, two
attention kernels, Transformers 4.57 and 5.23).
⁵ The [Tiny-ML Leaderboard](https://huggingface.co/spaces/Glint-Research/Tiny-ML-Leaderboard) formula reproduced from
its page (snapshot of 2026-11-14), each of our runs placed on its own. WikiText-2 is reported there as byte perplexity:
1.954 for this model (bits per byte = log₂ of it).

**What "bits per byte" means.** The number of bits a model needs, on average, to store each byte (about one
character) of text it has not seen, using its own predictions: 0 would be perfect prediction, 8 is plain text with no
prediction at all, and lower is better. There is no 0-to-1 scale. On the same pages, gzip needs 2.49 bits per byte,
xz 1.97 and bzip2 1.77; this model needs 0.789, so it could store those pages in about a tenth of their size. It
counts bytes rather than tokens, so models with different tokenizers compare fairly. At these values a difference of
0.01 is about 1.3 %.

**Against Meridian21's earlier models** (same tests, documents and settings): RULER 0.07–0.23 higher than
concept-memory-140m-11.5bt, catalogue-150m-11.5bt and full-attention-140m-11.5bt at every length; against
topic-index-140m-11.5bt higher at 4k (+0.037 [+0.019, +0.055]) and 32k (+0.043 [+0.024, +0.062]), level at 8k and
16k. Long documents 0.006–0.024 bits per byte ahead at 61k (better on 76–98 % of documents); on 16k documents
0.010–0.031 nats per token ahead. Level on the seven standard tasks (46.2 % against 46.2–46.5 %), grammar (80.37 %
against 80.11–80.64 %) and WikiText (0.966 against 0.964–0.967 bits per byte); LAMBADA is 1.9 points below concept-memory-140m-11.5bt (31.3 % against
33.2 %). Paired differences with intervals: [EVALUATION.md](EVALUATION.md#models-on-the-same-first-stage).

## Long documents

<p align="center"><img src="figures/long_docs.png" width="860" alt="Bits per byte on the last pages of 55 held-out 64k-token documents against the context each model is given. This model improves steadily up to 61k tokens and ends ahead of concept-memory-140m-11.5bt, full-attention-140m-11.5bt, Gemma 3 270M and SmolLM2-135M; Granite 4.0 350M, Qwen3-0.6B-Base and Qwen3.5-0.8B-Base are ahead; LFM2.5-350M-Base gets worse past 4k."></p>

Every model reads the same characters: the last ≈16 KB of each 64k-token span is the target, and the context before
it is cut to the budget on the x-axis (sliding windows past a model's maximum length). Held-out documents from five
public sources (Gutenberg books, arXiv papers, open-access academic books, US government publications, UK
parliamentary debates); our models trained on other documents of these sources, the others may have seen these very
documents. One RTX 3090; reference models 2026-11-18 and 2026-12-04, this model 2026-12-05.

| Model | Size | Training tokens | Reads at most | Bits per byte ↓ | Gain, 1k → most ↑ | Another document's far past ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **concept-tree-140m-12.2bt** | 141.5M | 12.2B | 2M (tested to 64k here) | **0.789** | **0.054** [0.039, 0.070] | 0.828 |
| concept-memory-140m-11.5bt | 141.5M | 11.5B | 64k | 0.795 | 0.051 [0.037, 0.067] | 0.832 |
| topic-index-140m-11.5bt | 141.5M | 11.5B | 64k | 0.797 | 0.049 [0.035, 0.065] | 0.834 |
| catalogue-150m-11.5bt | 145.6M | 11.5B | 64k | 0.808 | 0.042 [0.030, 0.056] | 0.842 |
| full-attention-140m-11.5bt | 141.5M | 11.5B | 64k | 0.812 | 0.037 [0.027, 0.049] | 0.835 |
| SmolLM2-135M, 252B checkpoint | 134.5M | 252B | 2k | 0.933 | — | 0.932 |
| SmolLM2-135M, final | 134.5M | ≈2T | 8k | 0.832 | 0.018 [0.014, 0.024] | 0.836 |
| Pythia-160M | 162.3M | 300B | 2k | 0.942 | — | 0.941 |
| Gemma 3 270M | 268.1M | 6T | 32k | 0.805 | 0.038 [0.029, 0.049] | 0.827 |
| Granite 4.0 350M base | 352.4M | ≈15T | 32k | 0.776 | 0.041 [0.033, 0.051] | 0.798 |
| LFM2.5-350M-Base | 354.5M | 28T | 32k | 0.879 at 4k; 0.928 at 28k | −0.035 [−0.051, −0.020] | 0.933 |
| Qwen3-0.6B-Base | 596.0M | 36T | 32k | 0.732 | 0.045 [0.036, 0.056] | 0.759 |
| Qwen3.5-0.8B-Base | 752.4M | not stated | 262k | 0.711 | 0.069 [0.054, 0.085] | 0.757 |

Training tokens as each card reports them (quoted); 95 % bootstrap intervals over documents. "Another document's
far past": the own last 4k tokens kept, everything older taken from a different document of the same source.

- **Ahead of every model under 270M parameters,** on 76 % (concept-memory-140m-11.5bt, 0.006 bits per byte) to 98 %
  (SmolLM2-135M at 252B, 0.144) of documents; 0.016 ahead of Gemma 3 270M ([−0.000, +0.031], better on 56 %).
- **Behind the larger models:** Granite 4.0 350M by 0.013 ([−0.003, +0.028]), Qwen3-0.6B-Base by 0.056 and
  Qwen3.5-0.8B-Base by 0.077 bits per byte; they have 2.5–5× our parameters and 1,200–3,000× our training text
  where stated.
- **It reads the content.** With another document's far past it scores 0.828, worse than a plain 4k cut (0.825) and
  worse than the real past on all 55 documents.
- **The largest gain from far context of any model under 0.6B:** 0.054 bits per byte from 1k to 61k tokens (Qwen3-0.6B
  0.045, Granite 4.0 350M 0.041, Gemma 3 270M 0.038); only Qwen3.5-0.8B-Base, which reads 262k tokens, gains more
  (0.069).

Our own tests on longer documents and with parts of the read switched off (16k, 64k and 128k spans in our tokens)
are in [EVALUATION.md](EVALUATION.md#our-own-long-context-tests). In short: at 128k the whole document is
0.007 nats per token better than its last 61k ([−0.004, +0.024]), where concept-memory-140m-11.5bt loses 0.060 and
full-attention-140m-11.5bt 0.014 past their 64k training length; switching the far read off costs 0.29 nats per
token at 64k; reading through the summaries alone costs 0.19 (0.24 before the summary stage).

## Finding facts far back (RULER)

The standard long-context suite: 13 tasks, 100 prompts per task and length, greedy decoding, each task's own answer
length; score = share of the expected answers found in the reply (0 to 1, higher is better). Every model runs through
the same harness, its prompts sized in its own tokens; RTX 3090 cards, 2026-11-18 and 2026-12-04 (reference models),
2026-11-21 (Meridian21's earlier models), 2026-12-05 (this model). Not zero-shot for our models: the later
training stages included planted-fact lookups and recall rows of a similar shape.

<p align="center"><img src="figures/ruler_radar.png" width="900" alt="Four small radar charts of RULER at 8k tokens by task family, this model and concept-memory-140m-11.5bt each against one reference model: SmolLM2-135M, Gemma 3 270M, Granite 4.0 350M and LFM2.5-350M-Base."></p>

| RULER at 8k, by task family | **concept-tree-140m-12.2bt** | concept-memory-140m-11.5bt | topic-index-140m-11.5bt | full-attention-140m-11.5bt | SmolLM2-135M | Gemma 3 270M | Granite 4.0 350M | LFM2.5-350M-Base | Qwen3-0.6B-Base | Qwen3.5-0.8B-Base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One needle | **1.00** | 0.76 | 0.85 | 0.90 | 0.72 | 0.55 | **1.00** | 0.83 | **1.00** | **1.00** |
| Needle among distractor keys | 0.56 | 0.62 | 0.59 | 0.43 | 0.20 | 0.34 | 0.42 | 0.36 | 0.69 | **0.97** |
| Several values or keys at once | 0.57 | 0.33 | 0.67 | 0.35 | 0.28 | 0.29 | 0.70 | 0.51 | 0.82 | **0.95** |
| Count words | 0.39 | 0.29 | 0.45 | 0.14 | 0.11 | 0.34 | 0.31 | 0.05 | 0.49 | **0.59** |
| Follow variables | 0.00 | 0.01 | 0.00 | 0.00 | 0.06 | 0.00 | 0.17 | 0.13 | **0.81** | 0.77 |
| Answer questions | 0.17 | 0.17 | 0.23 | 0.16 | 0.15 | 0.15 | 0.27 | 0.31 | 0.46 | **0.49** |
| **Mean of the 13 tasks, 8k** | 0.53 | 0.44 | 0.54 | 0.41 | 0.30 | 0.33 | 0.54 | 0.42 | 0.73 | **0.83** |
| Mean of the 13 tasks, 4k | 0.58 | 0.49 | 0.54 | 0.46 | 0.40 | 0.48 | 0.62 | 0.47 | 0.84 | **0.87** |
| Mean of the 13 tasks, 16k | 0.44 | 0.37 | 0.44 | 0.25 | — | — | — | — | 0.68 | **0.79** |
| Mean of the 13 tasks, 32k | 0.43 | 0.32 | 0.39 | 0.20 | — | — | — | — | 0.60 | **0.77** |

- **The best of Meridian21's 150M models at 4k and 32k** and level with topic-index-140m-11.5bt at 8k and 16k; above
  concept-memory-140m-11.5bt by 0.07–0.12 at every length ([+0.05, +0.13] by prompt).
- **Ahead of the same-size references at 8k:** SmolLM2-135M (0.30) and Gemma 3 270M (0.33), and LFM2.5-350M-Base
  (0.42); level with Granite 4.0 350M (0.54). Qwen3-0.6B-Base and Qwen3.5-0.8B-Base (4–5× our size) lead every
  family, most of all on following variables, where every 150M model of ours scores near 0.
- **Where the summary stage moved it:** +0.013 to +0.060 over the model before the summary stage at every length
  (intervals clear of zero), most at 32k; copying a 36-character ID at 16k 0.59 (0.30 before). Every task at every
  length: [EVALUATION.md](EVALUATION.md#ruler).

<p align="center"><img src="figures/ruler_lengths.png" width="860" alt="Six small charts, one per RULER task family, share of answers found against context length from 4k to 32k tokens for this model, concept-memory-140m-11.5bt and full-attention-140m-11.5bt."></p>

*RULER by task family, 4k to 32k tokens: this model (red), concept-memory-140m-11.5bt and full-attention-140m-11.5bt
(dashed), same harness and settings, 100 prompts per task and length.*

**Past 32k: one planted number in up to two million tokens.** RULER's number needle in held-out books, papers and
reports joined to the asked length, its question at the end (32 texts per length to 256k, 8 from 512k). This model
gives all seven digits of the number in 31, 25 and 24 of 32 texts at 64k, 128k and 256k. Past 256k,
its longest training row, it reads window by window with every earlier token still readable, and a length scale
(one number on the reading layer, set by the text's length; [How to use](#how-to-use)) sharpens the read:

| Non-repeating text, 8 per length | 512k | 1M | 2M |
|---|---:|---:|---:|
| Digits right, of 56 (7 per text): with the length scale | **52** | **40** | **42** |
| without it (the setting this card first shipped with) | 46 | 29 | 15 |
| Whole number right, of 8: with the length scale | **5** | **3** | 1 |
| without it | 3 | 1 | 0 |

Qwen3-0.6B-Base, given its last 32k tokens of the same texts, finds the number only when it falls in that window (15
of 32 at 64k). Qwen3.5-0.8B-Base holds the whole text to 256k in its window and finds the number in 32, 30 and 31 of
32 there; past its window, on our first 512k and 1M texts, it found 1 and 2 of 8 from its last 262k tokens, this
model 6 and 2 without the scale (those texts repeat their filler past ≈430k tokens; too few texts to rank the two).
Method, the first texts and the model before the summary stage: [EVALUATION.md](EVALUATION.md#a-million-tokens).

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
| 6 | Slayer149-ARC | 149.3M | 31B | 78.38 | 66.58 | 1.907 | 81.5 | 82.9 |
| 7 | Tiny Chick 10M | 9.6M | 8.3B | 75.12 | 48.53 | 2.287 | 73.3 | 82.7 |
| 8 | Slayer139 1.01 | 139.3M | 23.7B | 79.13 | 63.09 | 1.878 | 80.7 | 82.3 |
| *(9)* | *SmolLM2-135M, 252B checkpoint* | *134.5M* | *252B* | *79.72* | *61.62* | *1.873* | *80.4* | *82.1* |
| 9 | Glint-2 | 1.1M | ≈300B | 74.54 | 36.20 | 3.127 | 67.2 | 81.7 |
| 10 | Boris-2 | 143.7M | 200B | 81.13 | 59.76 | 1.895 | 80.2 | 81.7 |
| … | | | | | | | | |
| *(21)* | *catalogue-150m-11.5bt* | *145.6M* | *11.5B* | *80.64* | *50.42* | *1.954* | *76.7* | *78.1* |
| 22 | Supra-50M-Base | 51.8M | 20B | 76.30 | 46.00 | 2.040 | 73.5 | 78.0 |
| *(23)* | *full-attention-140m-11.5bt* | *141.5M* | *11.5B* | *80.13* | *49.75* | *1.955* | *76.3* | *77.8* |
| **23** | **concept-tree-140m-12.2bt** | **141.5M** | **12.2B** | **80.37** | **49.20** | **1.954** | **76.2** | **77.7** |
| 24 | GPT-S-5M | 5.2M | 25B | 72.27 | 35.69 | 2.570 | 67.4 | 77.7 |
| *(24)* | *concept-memory-140m-11.5bt* | *141.5M* | *11.5B* | *80.56* | *48.95* | *1.950* | *76.2* | *77.7* |
| 25 | Glint-2.3 | 1.7M | 10B | 67.30 | 36.00 | 3.051 | 64.8 | 77.6 |
| 26 | Zedev-134M-Fudas | 134.0M | 20.7B | 81.69 | 46.38 | 1.880 | 76.0 | 77.6 |
| *(26)* | *topic-index-140m-11.5bt* | *141.5M* | *11.5B* | *80.11* | *48.40* | *1.950* | *75.9* | *77.4* |
| 27 | Hydrion-v1-Base | 114.1M | ≈2.5B | 80.08 | 47.26 | 2.040 | 75.2 | 77.4 |
| … | | | | | | | | |
| *(44)* | *Pythia-160M (over the 150M cap)* | *162.3M* | *300B* | *77.48* | *43.64* | *1.924* | *73.5* | *74.5* |

⁶ Quality: the mean of BLiMP, ARC-Easy and the board's WikiText score, before the size bonus. By quality alone this model is 14th of 101; on grammar alone, 8th.
Full board with our rows: [EVALUATION.md](EVALUATION.md#tiny-ml-leaderboard).

## Data efficiency

"Data-efficient" here means a better score from the same number of training tokens, measured against the published
training checkpoints of Pythia-160M (one every 2.1B tokens) and SmolLM2-135M (from 252B tokens), all scored by us
with the same harness.

<p align="center"><img src="figures/data_eff.png" width="860" alt="Three panels, score against training tokens on a log scale: Pythia-160M's checkpoints, SmolLM2-135M's checkpoints, and this model and concept-memory-140m-11.5bt as points near 12B tokens. On grammar and the science quiz the two Meridian21 points sit above every Pythia checkpoint; on WikiText Pythia passes them after about 34B tokens."></p>

- **Same budget:** against Pythia-160M at 10.5B and 12.6B tokens, this model is ahead on grammar (80.37 % against
  77.94–78.28 %), the science quiz (49.20 % against 42.59–42.76 %) and WikiText (1.954 against 2.024–2.044 byte
  perplexity).
- **Tokens to match:** Pythia-160M does not reach this model's grammar or science-quiz score at any checkpoint up to
  300B tokens (25× ours); it reaches its WikiText score after ≈34B tokens (2.8×). SmolLM2-135M is below this model
  on grammar at every public checkpoint (79.62–80.15 %) and ahead on the knowledge tests from its first checkpoint.
- **What it does not separate:** architecture from data. Most of the gap to Pythia is newer, cleaner data: on these
  short tests, full-attention-140m-11.5bt, on the first stage and mix of the earlier models, lands within 0.7 points
  of this model. The read shows on long text, not here.

## What its text looks like

Nucleus sampling (temperature 0.7, top-p 0.9, repetition penalty 1.1), 60 new tokens, seed 0, not picked; prompt in
bold, unedited, cut at a sentence end (…). More seeds and beam-search outputs: `samples/samples_ours.json`.

> **The capital of France is** Paris, the capital of France, and the capital of France. The capital of France is
> Paris, the capital of France, and the capital of France. …
>
> **In 1905, Albert Einstein published** his famous work on the universe, The Theory of Relativity. Einstein's theory
> of relativity was a major breakthrough in the field of physics and was one of the first to provide an explanation
> for the behavior of spacetime at large distances. …
>
> **def fibonacci(n):**
> ```python
> return fibonacci(n-1) + fibonacci(n-2) + ... + fibonacci(n-m)
> ```
> In the following, we provide a simple method to calculate fibonacci numbers up to a given number n. …

On-topic English and code-shaped output; the first reply repeats itself, the facts are loose (Einstein's 1905 papers
were on special relativity, under other titles) and the code turns into prose, as expected from a 150M base model at
12.2B tokens. The samples of the other models on the same first stage read the same.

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
small constant); the walk down bounds the summaries. With every branch followed the read is exactly
concept-memory-140m-11.5bt's.

**The summary stage.** Before it, the summaries were plain averages the model rarely had to rely on: the best 512
tokens were always opened. In the last stage two fifths of the training rows are read **through the summaries
alone** (every level, nothing opened), the other three fifths normally, and every weight trains by next-word
prediction. Two such runs with different seeds were averaged weight by weight (as in model soups); the average reads
better than either run alone, on both reads, and better than the model before the stage.
A small reasoner over the tree's nodes, a learned correction of each summary and a next-concept loss are built and
switched off in this release.

## Training

| | |
|---|---|
| **Parameters** | 141,506,208 (input and output share one token table, counted once); 122.6M without the 49,152 × 384 table; the tree adds none |
| **Shape** | width 896; 13 distinct layers; one tree-reading layer looped four times with the next layer; local layers see the last 128 tokens; 14 query heads and one key/value head of 64 in the reading layer |
| **Tokenizer** | SmolLM2's (`HuggingFaceTB/SmolLM2-135M`), 49,152 tokens; every document starts with `<\|endoftext\|>` |
| **Budget** | 12.2B tokens in five stages: 8.0B at 4k-token rows → 3.0B at 16k → 0.5B at 64k → 0.3B at 256k → the summary stage, two runs of 0.2B at 128k, averaged |
| **Optimizer** | Muon for the weight matrices (peak 0.01 in stages 1–3; 3e-4 falling to 3e-5 in stage 4 and in the summary stage), AdamW for the rest; bf16; seed 42, and 43 for the second summary run |
| **Machine** | stages 1–4: AWS spot nodes with 4 × NVIDIA L40S (48 GB); the summary stage: one RTX 3090 (24 GB) per run |
| **Time and cost** | stages 1–3 ≈40 hours of node time, stage 4 ≈8 hours, ≈ $390 for the cloud stages at ≈ $8–10/h; the summary stage ≈16 hours per run on one RTX 3090, two runs; energy not measured |
| **Finished** | 2026-12-05 (the average of the two summary-stage runs) |

**Data, all public Hugging Face datasets.** Shares are of each stage's tokens.

| Stage | Tokens | What it reads |
|---|---:|---|
| 1. Main, 4k rows, documents packed (`m21mix_v2`, shared with Meridian21's earlier models) | 8.0B | [Nemotron-CC v2](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2) high-quality web 30 % and its Diverse-QA rewrites 22 %, [DCLM-Edu](https://huggingface.co/datasets/HuggingFaceTB/dclm-edu) (score ≥ 3) 12 %, educational code ([Stack v2 Edu](https://huggingface.co/datasets/common-pile/stackv2_edu_filtered)) 10 %, [Nemotron](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1) Wikipedia rewrites 8 %, [Nemotron-CC-Math](https://huggingface.co/datasets/nvidia/Nemotron-CC-Math-v1) (4+) 8 %, Nemotron reading-comprehension QA 6 %, Nemotron math textbooks 4 % |
| 2. Decay, 16k rows, one document each (`m21mix_v4`) | 3.0B | **long documents 57 %**: science PDFs ([Dolma 3 Longmino](https://huggingface.co/datasets/allenai/dolma3_longmino_pool)) 19 %, [Gutenberg](https://huggingface.co/datasets/common-pile/project_gutenberg_filtered) books 12 %, code packed per repository 12 %, [arXiv](https://huggingface.co/datasets/common-pile/arxiv_papers_filtered) 5 %, open-access books ([DOAB](https://huggingface.co/datasets/common-pile/doab_filtered)) 3 %, [US government documents](https://huggingface.co/datasets/common-pile/usgpo_filtered) 3 %, [UK Hansard](https://huggingface.co/datasets/common-pile/uk_hansard_filtered) 3 %; web replay 20 %; Nemotron InfiniByte reasoning 7 %; multi-hop "libraries" 6 %; planted-fact lookups 3 %; recall rows 3 %; chat ([smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)) 4 % |
| 3. Long, 64k rows, one document each (`m21mix_v4`) | 0.5B | science PDFs 25 %, books 25 %, code repositories 15 %, multi-hop libraries 10 %, lookups 5 %, recall rows 5 %, web replay 5 %, arXiv 4 %, DOAB 3 %, US GPO 3 % |
| 4. 256k rows, read through the tree (`m21mix_xl1`) | 0.3B | single long documents 40 % (books 22 %, US GPO 10 %, DOAB 8 %), recall rows over several books 25 %, packed science PDFs 13 %, code repositories 8 %, arXiv 3 %, multi-hop libraries 7 %, lookups 4 % |
| S. Summary stage, 128k rows, one document each, two runs of 1,500 rows | 2 × 0.20B | single long documents 80 % (Gutenberg books 45 %, US government documents 20 %, DOAB 15 %), science PDFs 10 %, code repositories 7 %, arXiv 3 %; two fifths of the rows read through the summaries alone |

The constructed row types (about 5 % of all tokens): *multi-hop libraries*, the paragraphs of 20–160 2WikiMultihopQA
training questions shuffled, with the questions and answers at the end; *lookups*, 4–24 invented facts planted in a
real book passage and asked at the end; *recall rows*, lists of invented values asked back in full, half as a
question and half as a statement to complete. The summary stage reads natural documents only. The test sets on this card (BLiMP, ARC, WikiText, HotpotQA, SQuAD, the
held-out long documents) are not in the training data. Stage-by-stage settings: [EVALUATION.md](EVALUATION.md#training-procedure).

## Scope and trade-offs

- **Base model.** No instruction or preference tuning; about 1 % of training text was chat transcripts rendered as
  plain text (the tokenizer folder carries a ChatML template for that reason). English, plus code.
- **Knowledge tests** (ARC, SciQ, HellaSwag, LAMBADA) are below SmolLM2-135M, which trained on 20× (at 252B) to
  ≈160× (final) more text, and LFM2.5-350M-Base (2.5× our size, ≈2,300× our text); at this size these tests track
  training tokens closely.
- **Next to Meridian21's earlier models:** level on the standard tests; LAMBADA 1.9 points below
  concept-memory-140m-11.5bt (31.3 % against 33.2 %; 0.9 below the model before the summary stage); RULER below
  concept-memory-140m-11.5bt and topic-index-140m-11.5bt on needles among look-alike keys (multi-key 2 at 8k: 0.62
  against 0.84 and 0.77).
- **Against larger models:** Qwen3-0.6B-Base and Qwen3.5-0.8B-Base read long documents 0.06–0.08 bits per byte
  better and find far more facts (RULER at 32k 0.60 and 0.77 against 0.43) inside their windows; Granite 4.0 350M
  is ahead on documents by 0.013. Their windows end at 32k (Qwen3-0.6B, Granite) and 262k (Qwen3.5); past them, see
  the planted numbers in [Finding facts far back](#finding-facts-far-back-ruler).
- **Hard RULER tasks:** following a chain of variables stays at 0.00–0.01 at every length, and most tasks fall with
  length.
- **BABILong** (bAbI facts hidden in book text, the answer one of six rooms): 0.44 / 0.22 / 0.18 on its first three
  tasks with no filler text (Qwen3-0.6B-Base 0.56 / 0.44 / 0.16), then near the guessing rate (1 in 6) from 4k to 1M
  tokens; so are both Qwen models from 4k, inside their windows too.
- **Past 256k tokens** (four to eight times its longest training row): with the length scale 71–93 % of the
  digits are right from 512k to 2M, the whole number 5, 3 and 1 of 8 at 512k, 1M and 2M; the first answer
  token is often a newline or a colon instead of the space before the number. This card's 512k and 1M numbers of 2026-12-06 came
  from filler that repeats past ≈430k tokens; on non-repeating text the read without the scale is lower at 1M and 2M
  (29 and 15 of 56 digits against 44 and 30 on the repeating texts).
- **The search still grows with length:** the opened tokens are chosen from a score of every group (one per 8
  earlier tokens), a small cost next to the read, but not a bounded one.
- **One training seed** for stages 1–4 (two runs with different seeds in the summary stage, averaged); differences of a point or two
  between our models are within what a second seed could move.
- **Facts and safety:** it makes things up, and has no safety tuning or output filtering; not for high-stakes or
  user-facing use.

## What's next

- **The summary stage over its whole data pool:** this model read half of it (two runs of 1,500 rows); a run over
  all 3,000 rows is queued.
- **Continued pre-training: released** as [concept-tree-140m-66.1bt](https://huggingface.co/Meridian21Lab/concept-tree-140m-66.1bt): this model trained on 54B more
  tokens (50B of a larger mix with ≈30 % synthetic QA, math and textbooks, a cool-down on long documents and a 256k
  stage with short web text). It reads long documents 0.013 bits per byte better, keeps 58 % of the far past in its
  summaries and finds a planted number to 4M tokens.
- **Rows longer than 256k in the summary stage:** 160 more summary-stage rows of 256k already lift the 1M read as
  much as the length scale does; rows of 512k are prepared, aimed at whole numbers past 1M.
- **A bounded search:** an index over the groups' keys, so the cost per token stops growing with the text.
- **The reasoner over the tree** (a learned correction of every summary and a next-concept loss: built, switched off
  here).

## How to use

Needs `torch` and `transformers` (tested with 4.57.6, 5.0.0, 5.12.0 and 5.27.1). The modeling code ships in this repository, so
loading takes `trust_remote_code=True`. Runs on one CUDA GPU in bf16.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "Meridian21Lab/concept-tree-140m-12.2bt"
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
  `logits_to_keep=1`: the loss is computed in chunks; a 16k-token document takes ≈4 s and 1.7 GB of GPU memory on an
  RTX 3090. Texts past 128k tokens are read chunk by chunk with the repository's streamed read
  (`scripts/e41_long_needle.py --stream_from`), not through this interface.
- **Past 256k tokens, switch the length scale on:** `scripts/e41_long_needle.py --stream_from 524288 --q_scale_log
  262144` multiplies the reading layer's query norm by max(1, ln N / ln 262144) for an N-token text (×1.06 at 512k,
  ×1.11 at 1M, ×1.17 at 2M; texts up to 256k unchanged), the setting of every scaled number on this card (code:
  [`7025741a`](https://github.com/ksopyla/MrCogito/tree/7025741a)).
- For exact scores, batch prompts of one length or score them one at a time: left padding moves the block edges and
  changes scores slightly.
- `modeling_perceiver_ar.py` is generated from the MrCogito source (`export_manifest.json` names the commit) and holds
  only MrCogito code. Training and evaluation code: [`26f4167b`](https://github.com/ksopyla/MrCogito/tree/26f4167b).

## Citation

```bibtex
@misc{sopyla2026concepttree140m,
  author       = {Sopyła, Krzysztof},
  title        = {concept-tree-140m-12.2bt: a small base language model that reads long documents through a tree of summaries},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/Meridian21Lab/concept-tree-140m-12.2bt}},
  note         = {Meridian21 Lab, MrCogito project. Code: \url{https://github.com/ksopyla/MrCogito}}
}

@online{sopyla2026mrcogito,
  author  = {Sopyła, Krzysztof},
  title   = {MrCogito: Concept Reasoning Model},
  year    = {2026},
  url     = {https://ai.ksopyla.com/projects/concept-reasoning/},
  urldate = {2026-12-05}
}
```

## Licence

Weights, card and code: **Apache License 2.0** (text in `LICENSE`). The training data come from public Hub datasets
under their own licences: DCLM-Edu (CC BY 4.0), Dolma 3 Longmino (ODC-By), smol-smoltalk (Apache-2.0), the openly
licensed Common Pile sources, Nemotron-Pretraining-Specialized (CC BY 4.0, CC BY-SA 4.0, GFDL and NVIDIA terms per
subset), and NVIDIA's Nemotron-CC-v2 and Nemotron-CC-Math-v1 (gated on the Hub under NVIDIA's terms; about 40 % of
the training tokens). See each dataset's card for its terms.

## Changelog and contact

- 2026-12-05: first release (weights, modeling code, card, evaluation page, raw results, figures).
- 2026-12-06: planted numbers to 1M tokens and BABILong to 1M, with Qwen3-0.6B-Base and Qwen3.5-0.8B-Base on the
  same texts (`long_context/beyond_window/`).
- 2026-12-19: planted numbers to 2M tokens on non-repeating text (13.4M distinct tokens), with and without a
  length scale on the reading layer switched on at test time; the 512k and 1M texts of 2026-12-06 repeat their filler
  past ≈430k tokens, so they are kept only for the comparison with the Qwen models; How to use gains the switch.
  The planted-number counts are now described as they were scored: the answer is a space and then the 7 digits, and
  the count is of texts with all seven digits right (the earlier text said "the rest of the number after its first
  digit"; the numbers are unchanged). Link to concept-tree-140m-66.1bt.

Krzysztof Sopyła · [ai.ksopyla.com](https://ai.ksopyla.com) · [Meridian21 Lab](https://huggingface.co/Meridian21Lab)
· questions and errors: open a discussion on this page.
