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

# concept-tree-490m-126.9bt

**A small open language model that reads 10 million tokens on one GPU, about 75 novels at once, and recalls a
number hidden anywhere in them.**

[Meridian21 Lab](https://huggingface.co/Meridian21Lab) · [Project page](https://ai.ksopyla.com/projects/concept-reasoning/) ·
[Code](https://github.com/ksopyla/MrCogito/tree/dcb0d9be) · [Full evaluation](EVALUATION.md) · Apache-2.0

| **10M tokens** | **4M tokens** | **2 minutes** | **42 %** |
|:---:|:---:|:---:|:---:|
| read on one 48 GB GPU; a planted 7-digit number recalled (24 of 28 digits) | on one 24 GB gaming card (RTX 3090) | to read 2M tokens (117 s); the small models we compared take 2.7–18.5 minutes | school maths (GSM8K) from only 127B training tokens |

<p align="center"><img src="figures/reach.png" width="820" alt="Bar chart, linear scale to 10M tokens. This model: 10M tokens, the longest text it was tested on, where it recalls a planted 7-digit number (24 of 28 digits right) on one GPU. The small open models we compared take 8k (SmolLM2-360M), 32k (Qwen3-0.6B-Base, Qwen2.5-0.5B, Gemma 3 1B), 64k (Olmicro-810M), 64k native and 128k with YaRN (SmolLM3-3B), and 262k native and 1.01M with an extension (Qwen3.5-0.8B-Base)."></p>

## What it is

A 0.49B-parameter English **base model**: it continues text and is not a chat assistant. We trained it from scratch
on 127B tokens of public data for ≈ $4,370. Most language models look back at every earlier word for each new word, so
their memory and time grow with the text, and the small open models we compared stop between 8k and 1M tokens. This one reads through a **tree of
summaries**, our own design:

<p align="center"><img src="figures/how_it_reads.png" width="820" alt="Diagram: the text is cut into 512-token blocks; above them sit summaries of every 4k tokens and one summary of everything. For the next word the model starts at the top, follows only the branch that matches, opens the best-matching earlier words in one block word for word, reads every other branch as one summary, and reads the last lines in full."></p>

Every earlier word stays readable, but each new word opens at most 512 of them, besides the summaries and the last two
blocks, so the cost per word grows slowly with the length of the text. The tree has no weights of its own; the model learns how to use it.

## Why it matters

- **Long memory on hardware you own.** 4M tokens fit on one 24 GB RTX 3090, 10M on one 48 GB card. Reading 8M tokens
  takes 12 minutes and 18 GB to hold the text (43 GB at the peak while answering). A standard transformer keeps a cache entry for every token:
  SmolLM3-3B would need 144 GB for 2M tokens, Qwen3-0.6B-Base ≈ 224 GB.
- **It finds what it read.** A 7-digit number planted in 512k–2M tokens of real books and reports: every digit right
  in every text. At 4M, 50 of 56 digits; at 10M, 24 of 28. It trained on texts of at most 256k tokens, 40 times
  shorter.
- **It reads fast.** A 2M-token text in 117 seconds; the small models we compared take 163 to 1,108 seconds, and of
  those we tested for recall at that length, none does better than guessing (≈ 6 of 56 digits).
- **More from less data.** School maths (GSM8K) 42.2 % after 127B training tokens, above Qwen2.5-0.5B (36.8 %, 18T
  tokens) and Olmicro-810M (40.8 %, 1.6T); Qwen3-0.6B-Base is ahead (55.3 %, from 284 times our data).
- **Open all the way.** Weights and modeling code under Apache-2.0, every training source a public Hugging Face
  dataset, every number on this page with its raw file in this repository.

<p align="center"><img src="figures/speed.png" width="860" alt="Two panels. Left: time to read a 2M-token text once on one 48 GB GPU: this model 117 s, Olmicro-450M 163 s, Gemma 3 1B 224 s, Olmicro-810M 324 s, Qwen3.5-0.8B-Base 616 s, Qwen2.5-0.5B 1,108 s; Qwen3-0.6B-Base and SmolLM3-3B do not fit (their caches would need 224 and 144 GB). Right: memory that holds the text, 256k to 8M tokens, log scales: this model measured to 18.1 GB at 8M; the others measured to 2M and computed beyond, 32 to 896 GB at 8M."></p>

*Measured on the released weights, one 48 GB GPU, 2026-12-29. The other models read 2M tokens with their positions
stretched past their training: this measures speed only. [Full table](EVALUATION.md#reading-speed-and-memory).*

## Is there anything like it?

To our knowledge (a search of papers, model cards and reports up to 2026-12-29), this is **the only open-weight,
general-purpose base model under 2B parameters with a published recall test at 10 million tokens**. Models that take a
million tokens or more exist, but they are 16 to 930 times larger and need a multi-GPU server at those lengths:

| Model | Parameters | Longest recall test reported | Hardware at that length |
|---|---:|---|---|
| **this model** | **0.49B** | **10M** (planted number, 24 of 28 digits; 1M and 2M: every digit) | **one 48 GB GPU** |
| [Llama 4 Scout](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) | 109B (17B active) | advertises 10M; needle plot without numbers | 8 × H200 ([SGLang](https://sgl-project.github.io/_sources/basic_usage/llama4.md)) |
| [MiniMax-Text-01](https://huggingface.co/MiniMaxAI/MiniMax-Text-01) | 456B (45.9B active) | 4M (needle test, its card) | multi-GPU server |
| [UltraLong-8B-4M](https://huggingface.co/nvidia/Llama-3.1-8B-UltraLong-4M-Instruct) | 8B | 4M (needle test, [paper](https://arxiv.org/abs/2504.06214)) | ≈ 550 GB of cache at 4M (computed from its config) |
| [Qwen2.5-14B-Instruct-1M](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-1M) | 14B | 1M (passkey) | ≥ 320 GB of GPU memory (its card) |
| [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) | 0.75B | its card: 262k native, 1.01M with an extension | — |

Small research models with a recurrent memory ([RMT and ARMT](https://arxiv.org/abs/2407.04841), ≈ 0.14B) also reach
10M on the BABILong test, after fine-tuning on that test's task; this model was not trained on the planted-number test.

## What you can use it for

- **Find a needle in a huge text on one GPU:** an exact number, name, line or quote in logs, a code base, contracts or
  a book series that the small models we compared cannot take in at once.
- **A base for long-memory products:** fine-tune it for your documents or your agent's memory; the reading method stays
  the same.
- **Research:** a small, cheap, fully open model to study long-context reading, with the recipe and data public.

**Not yet:** a chat or tool-calling assistant (it almost never writes a valid function call), or questions that join
several far-apart facts (RULER's chains of variables: under 0.05 of 1). Knowledge grows with training tokens: MMLU
29.1 % (guessing 25 %), where most references under 1B score 41.6–52.5 % (SmolLM2-360M 25.2 %).

## Key results

One harness for every model, run by us (EleutherAI's lm-evaluation-harness 0.4.11, each model in bf16). Higher is
better; best in **bold**; "—" = past the model's reach or not measured. All tests against 8 models:
[EVALUATION.md](EVALUATION.md#all-results-in-one-table).

| Test | **this model** | Qwen3-0.6B-Base | Qwen3.5-0.8B-Base | Olmicro-810M | Qwen2.5-0.5B |
|---|---:|---:|---:|---:|---:|
| Size · training tokens | 0.49B · 127B | 0.60B · 36T | 0.75B · not stated | 0.81B · 1.6T | 0.49B · 18T |
| Planted number at 1M tokens, digits right of 56 ¹ | **56** | 1 | 15 | 18 | — |
| … at 2M tokens, of 56 | **56** | 0 | 6 | 5 | — |
| … at 4M tokens, of 56 | **50** | — | — | 6 | — |
| … at 10M tokens, of 28 | **24** | — | — | — | — |
| Finding facts at 32k (RULER, 5 needle tasks, 0–1) | 0.902 | 0.856 | **0.956** | — | — |
| School maths (GSM8K, 8-shot, %) | 42.2 | **55.3** | 36.4 | 40.8 | 36.8 |
| Competition maths (MATH-500, 4-shot, %) | 19.4 | **30.6** | 21.4 | 16.4 | 16.6 |
| Python from a description (MBPP, 3-shot, %) | 21.6 | **39.4** | 24.8 | 26.2 | 29.4 |
| Science with a passage (SciQ, %) | **93.1** | 91.5 | 92.0 | 92.8 | 90.4 |
| Mean of 7 standard tasks (%) ² | 57.5 | 60.5 | 62.5 | **64.3** | 58.8 |
| Knowledge, 57 subjects (MMLU, 5-shot, %) | 29.1 | **52.5** | 48.3 | 48.9 | 47.5 |

¹ 8 texts per length (4 at 10M); guessing gets ≈ 6 of 56. This model reads the whole text; the Qwen models read their
last 32k or 262k tokens, Olmicro-810M the whole text with a test-time length scale. ² ARC-Easy, ARC-Challenge,
HellaSwag, PIQA, SciQ, LAMBADA, WinoGrande; guessing 28.6 %.

<p align="center"><img src="figures/far_read.png" width="760" alt="Digits of a planted number right against the length of the text, 512k to 10M tokens. This model stays at 100 % to 2M, 89 % at 4M and 86 % at 10M; concept-tree-140m-66.1bt with its carry switched on 98–100 % to 2M, 86 % at 4M and 89 % at 10M; Qwen3.5-0.8B-Base falls from 55 % at 512k to 11 % at 2M; Olmicro-810M with a test-time length scale stays near 30 % to 1M and falls to 11 % at 4M; Qwen3-0.6B-Base falls past its 32k window."></p>

## Quick start

Needs `torch` and `transformers` (tested with 4.57.6 and 5.27.1) and one CUDA GPU; the modeling code ships in this
repository, so loading takes `trust_remote_code=True`.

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
```

**A long text: read it once, ask many questions.** `read` keeps the text; each `ask` costs its question and answer,
not the text (2M tokens on one 24 GB RTX 3090: 187 s to read once, then ≈ 3 s a short answer; [measured](EVALUATION.md#reading-speed-and-memory)). Past 256k tokens `read` sets
the long-text setting itself (the reading layer's queries × ln N / ln 262,144: × 1.11 at 1M, × 1.30 at 10M), for
that text only.

```python
text = open("book.txt").read()
doc = tok("<|endoftext|>" + text, return_tensors="pt").input_ids.to("cuda")   # start as the training documents did
cache = model.read(doc)                                                       # once
for q in ["\nAccording to the text, the treaty was signed by",                 # a base model: write each question
          "\nAccording to the text, the treaty was signed in the year"]:     # as the text would go on
    q_ids = tok(q, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    answer = model.ask(cache, q_ids, max_new_tokens=32)                       # greedy; any generate option
    print(tok.decode(answer[0], skip_special_tokens=True))
model.save_document(cache, "book.pt")        # later, without reading again: cache = model.load_document("book.pt")
```

Scoring, long-document settings and the streamed read we used past 256k: [EVALUATION.md](EVALUATION.md#loading-with-from_pretrained).

## How it was made

| | |
|---|---|
| **Size** | 489.8M parameters; 40 layers of width 1,024; the tree-reading layer looped 4 times, the top 8 layers looped twice (a "thinking loop") |
| **Data** | 126.85B tokens, all public Hugging Face datasets: web and educational text, maths, code, worked reasoning, agent traces; then 1.85B tokens of long documents up to 256k tokens ([list and licences](EVALUATION.md#training-procedure)) |
| **Compute** | 8 × NVIDIA H100, 2026-12-20 to 12-27, ≈ $4,370 |
| **Tokenizer** | SmolLM2's, 49,152 tokens |

The same design as [concept-tree-140m-66.1bt](https://huggingface.co/Meridian21Lab/concept-tree-140m-66.1bt), with
3.5 times the parameters and 1.9 times the data.

## What's next

- **Training texts past 256k tokens, aimed at 10M:** the two farthest numbers at 10M are the gap.
- **Tool calls**, trained at a real share of the data and checked before and after.
- **More training tokens** for knowledge.
- **The thinking loop:** a training signal that rewards the extra passes (no measured gain yet).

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
  urldate = {2026-12-29}
}
```

## Licence

Weights, card and code: **Apache License 2.0** (`LICENSE`). The training data are public Hub datasets under their own
licences, NVIDIA's terms for Nemotron-CC-v2 and Nemotron-CC-Math-v1 among them ([list](EVALUATION.md#training-procedure)).

## Changelog and contact

- 2026-12-29: read once, ask many in the model's code (`read`, `ask`, `save_document`, `load_document`; the long-text
  setting applied by `read`).
- 2026-12-29: public release; the card rewritten as a short overview, the full tables moved to [EVALUATION.md](EVALUATION.md).
- 2026-12-28: first upload (private).

Krzysztof Sopyła · [ai.ksopyla.com](https://ai.ksopyla.com) · [Meridian21 Lab](https://huggingface.co/Meridian21Lab) · questions and errors: open a discussion on this page.
