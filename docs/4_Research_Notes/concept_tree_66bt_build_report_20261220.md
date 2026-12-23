# concept-tree-140m-66.1bt: how it is built, how it reads, how it was trained

Source report for a post or project page on ai.ksopyla.com. Written 2026-12-20 from the public model card, its
evaluation page, the model code and the run log. Every number here is on the public card or its evaluation page
unless marked *(log)*. Model: <https://huggingface.co/Meridian21Lab/concept-tree-140m-66.1bt> (public since
2026-12-19 20:36 UTC; 10M-token result added 2026-12-20 19:17 UTC).

---

## 1. The result in one paragraph

A 141.5M-parameter language model, trained from scratch on 66.1B tokens of public data for about $2,040 of cloud
time, finds a 7-digit number hidden in a text **four million tokens long** (48 of 56 digits, the whole number in 4
of 8 texts) and gets most of its digits at **ten million tokens** (25 of 28 digits, the whole number in 2 of 4
texts). It was never trained on rows longer than 256k tokens: 10M is 40 times that. It reads the 10M-token text on
one 24 GB consumer GPU (RTX 3090, ≈20 GB, ≈5.6 hours per text). It does this by keeping everything it has read as a
**tree of summaries** (our own design) and, for every next word, walking the tree from the top, following the
branches that matter and reopening the best-matching earlier words verbatim. On ordinary 64k-token documents it
predicts text as well as IBM's Granite 4.0 350M, a model 2.5 times its size trained on ≈230 times more text.

Why this is a milestone for the project: the project's stated goal is a model that uses about **10M tokens of
context**. In September the blog post *A Memory That Reads by Content* ended with "a million tokens will need a
two-level memory". This model is that multi-level memory. The tree line is the first in the project to be tested
at 10M tokens, and this model is its best reader there (its 12.2B-token predecessor: 20 of 28 digits, 1 of 4 whole).

---

## 2. Headline numbers (all from the card)

| What | Number | Compared with |
|---|---|---|
| Size | 141,506,208 parameters (122.6M without the token table); the tree adds none | |
| Training text | 66.1B tokens, all public Hugging Face datasets | SmolLM2-135M ≈2T, Qwen3-0.6B 36T, Granite 4.0 350M ≈15T |
| Cloud cost | ≈$390 (first 12.2B tokens) + ≈$1,650 (the next 54B) ≈ **$2,040** for the model's own training stages, AWS spot, 4 × L40S nodes; the whole tree research line with every screen and failed run ≈$4,200 *(log)* | |
| Longest training row | 262,144 tokens (256k) | |
| Planted number, 512k / 1M / 2M / 4M tokens, with the carry | **56, 55, 55, 48 of 56 digits**; whole number 8, 7, 7, 4 of 8 texts | Qwen3.5-0.8B-Base (262k window): 31, 15, 6 of 56 at 512k / 1M / 2M (it reads its last 262k) |
| Planted number at **10M tokens**, with the carry | **25 of 28 digits**, whole number 2 of 4 texts | concept-tree-140m-12.2bt on the same texts: 20 of 28, 1 of 4 |
| Planted number inside 256k (64k/128k/256k, 96 texts) | whole number in 89 of 96 | Qwen3.5-0.8B-Base reading the whole text: also 89 of 96 |
| Long documents (last pages of 55 held-out 64k-token documents), bits per byte ↓ | **0.776** | Granite 4.0 350M 0.776 (level), Gemma 3 270M 0.805, SmolLM2-135M final 0.832; Qwen3-0.6B 0.732 and Qwen3.5-0.8B 0.711 are ahead |
| Far text carried by the summaries alone (nothing reopened) | **58 %** at 64k, 55 % at 128k | the same model at 12.2B tokens: 35 % and 32 % |
| Seven standard short tests (mean) | 48.9 % | 12.2bt 46.2 %; SmolLM2-135M's 252B checkpoint 50.5 % |
| Tiny-ML Leaderboard (models ≤150M) | **18th of 101**; 12th by quality alone; **8th on grammar** | |
| RULER at 8k (13 long-context tasks) | 0.56 | SmolLM2-135M 0.30, Gemma 3 270M 0.33, LFM2.5-350M 0.42, Granite 0.54, Qwen3-0.6B 0.73, Qwen3.5-0.8B 0.83 |

How the planted-number test works (for the post): RULER's needle sentence "One of the special magic numbers for
<word> is: <7 digits>." is hidden in held-out books, papers and reports joined to the asked length; RULER's question
comes at the end. Scored per digit, teacher-forced: the model's best guess for each digit, given the right ones
before it (chance ≈ 1 in 10 per digit, ≈6 of 56). No filler text repeats: 13.4M distinct tokens. Past 256k the model
reads the text window by window, with every earlier token still readable through the tree.

At 10M, by how far back the number was: ≈1.3M and ≈3.9M tokens before the question the whole number; ≈6.6M back 6
of 7 digits; ≈9.2M back 5 of 7.

Bits per byte, for readers: the bits a model needs per byte (≈ one character) of unseen text using its own
predictions; 8 = plain text, 0 = perfect, lower is better. On the same pages gzip needs 2.49, xz 1.97, bzip2 1.77;
this model 0.776, about a tenth of the original size. Counting bytes, not tokens, makes models with different
tokenizers comparable. A difference of 0.01 is ≈1.3 %.

---

## 3. How it is built

### 3.1 The analogy (the card's, reusable)

A student reads a long book for an exam. Rereading every page for every question is what full attention does: exact,
but the cost grows with the square of the book's length. The earlier model (concept-memory-140m-11.5bt) gives the
student a notebook with one line per group of similar words on every page; the student scans every line for every
question. This model turns the notebook into a **book with a table of contents**: page summaries, chapter
summaries, part summaries above them. For each question the student starts at the top, opens the parts and chapters
that matter, reads the others as one line each, and rereads the best-matching words in full.

### 3.2 The body: an ordinary small transformer with one special layer

```
 tokens ─► 3 local layers ─► ┌──── looped 4 times, shared weights ────┐ ─► 8 local layers ─► next token
          (last 128 tokens)  │ tree-reading layer ─► 1 local layer    │    (last 128 tokens)
                             └────────────────────────────────────────┘
```

| Part | Setting |
|---|---|
| Width | 896; feed-forward 2,816 (SwiGLU) |
| Layers | 13 distinct: 3 local below, the tree-reading layer and the local layer after it (run 4 times, shared weights), 8 local above |
| Local layers | sliding window of the last 128 tokens, rotary positions |
| Tree-reading layer | 14 query heads, **one** key/value head of 64 numbers; no positional encoding (it reads by content) |
| Tokens | SmolLM2's tokenizer, 49,152 tokens; a 384-number token table projected to 896, shared by input and output |
| Other | RMSNorm, logit soft-cap 30, bf16 |

Only one layer of 13 sees further back than 128 tokens. Everything the model knows about the far past comes through
that layer and the tree it reads.

### 3.3 Level 1: concepts (groups of similar tokens)

As text is read, every closed block of 512 tokens is filed into **64 groups by meaning**: a balanced k-means on the
reading layer's keys (3 rounds, Sinkhorn-balanced, no gradient), each token filed under its best group. A group (a
"concept", ≈8 tokens) keeps:
- **links to its member tokens**, so they can be reopened word for word;
- **statistics** of them: count n, mean key μ, key spread σ², mean value.

### 3.4 Levels 2 and up: the tree

A block's 64 concepts are grouped again into 8 nodes by meaning; then every higher level groups the nodes of 8
neighbouring containers into 8: one container per 512 tokens, 4k, 32k, 256k, 2M tokens, and so on. A node's
statistics are **exact sums** of its children's, so the tree has **no weights**: a level first seen at 10M tokens
needs nothing new. A 64k-token text has ≈8,064 concepts, 1,008 level-2 nodes, 120 at 4k, 8 at 32k.

### 3.5 The read (one softmax per token)

For each new token the reading layer builds **one** attention over:
1. the document's first 4 tokens and the current and previous 512-token block, word for word;
2. up to **512 earlier tokens opened word for word** from the best-matching groups of the whole text;
3. **one summary entry for every branch not followed**, at every level of the tree.

The walk goes from the top: at each level it follows the 64 nodes with the most estimated attention and reads every
other node as a single entry. Every earlier token is represented **exactly once**: in the window, opened, or inside
one summary.

The trick that makes a summary usable in a softmax: a summary's score is an estimate of how much attention all its
member tokens together would get,

    log n + q·μ/√d + |q|²σ²/(2d)

(count, mean key and spread; the second-order expansion of the exponential kernel). Its value is the members' mean
value. The same estimate decides what to open. So the large contributions are read exactly and the rest coarsely:
the same split as the fast multipole method in physics (near field exact, far field by moments) or Barnes–Hut. If
every branch is followed, the read is exactly the flat concept memory of the earlier model.

### 3.6 Four passes

The reading layer and the local layer after it run four times per token with shared weights: each pass reads the
tree again with a query refined by the previous pass.

### 3.7 Two test-time switches (no retraining) that take the read past its training length

- **Length scale.** Past 256k a query faces more and stronger candidates and its attention flattens. The reading
  layer's queries are multiplied by ln N / ln 262,144 for an N-token text (×1.06 at 512k, ×1.11 at 1M, ×1.17 at 2M,
  ×1.22 at 4M, ×1.30 at 10M; nothing changes up to 256k). The idea is Scalable-Softmax (Nakanishi, 2025), here fixed
  at test time.
- **The carry.** At 4M tokens the first passes often opened the planted number and the later passes lost it to their
  own choices. With the carry, each later pass also reads the 64 best places every earlier pass opened for the same
  token. It lifts 4M from 29 to 48 digits (0 → 4 whole numbers) and costs nothing below (56, 55, 55 at 512k–2M).

### 3.8 What it costs and what still grows

- 4M-token text: ≈58 minutes, ≈17.5 GB on one RTX 3090. 10M: ≈5.6 hours, ≈20 GB, with each window's concepts built a
  slice at a time (the earlier model needed ≈40 GB on an L40S for the same 10M read before that change).
- Honest limit: choosing which tokens to open still scores every group of the whole text (one entry per 8 tokens, one
  matrix product). Small next to the read, but it grows with length. The walk down the tree is what stays bounded.

### 3.9 Built, but switched off in this release

The design (2026-11-26) also had a **reasoner over the tree** (a small transformer writing a learned correction to
every summary and a "plan" vector fed back to the text), a **next-concept loss** (predict the next passage's concept
codes) and a **parent-predicts-children** loss for routing. All are in the code and switched off in the release; see
the timeline for why.

---

## 4. How it was trained

### 4.1 Stages

| Stage | Tokens | Row length | What it reads | Machine, time |
|---|---:|---:|---|---|
| 1. Main | 8.0B | 4k | web (Nemotron-CC v2 high quality + its QA rewrites), DCLM-Edu, educational code, Wikipedia rewrites, math, reading-comprehension QA, math textbooks | 4 × L40S, AWS spot |
| 2. Decay | 3.0B | 16k | **long documents 57 %** (science PDFs, Gutenberg books, code by repository, arXiv, open-access books, US government documents, UK Hansard), web 20 %, reasoning, multi-hop "libraries", planted-fact lookups, recall rows, chat | 4 × L40S |
| 3. Long | 0.5B | 64k | books, science PDFs, code repositories, libraries, lookups, recall rows | 4 × L40S (stages 1–3 ≈40 h node time) |
| 4. Tree | 0.3B | 256k | single long documents, recall rows over several books, science PDFs, code | 4 × L40S, ≈8 h |
| S. Summary stage | 0.2B | 128k | long natural documents; **two fifths of the rows read through the summaries alone** | one RTX 3090, ≈16 h |
| = concept-tree-140m-12.2bt (released 2026-12-05; ≈$390 cloud) | 12.0B used here | | | |
| C1. Continued pre-training | **50.0B** | 4k | a 10× larger mix the earlier stages never read: Nemotron-CC v2 33 % + its Diverse-QA rewrites 17 %, DCLM-Edu 13 %, FineWeb-Edu 10 %, educational code 9 %, math 7 %, Wikipedia rewrites 4 %, reading QA 4 %, math textbooks 3 % (a third synthetic Q&A, math and textbooks) | 4 × L40S, ≈101.7k tokens/s, ≈137 h, three spot interruptions resumed |
| C2. Cool-down | 3.0B | 16k | stage 2's mix; two fifths summaries-only rows | 34.0 h |
| C3. Cool-down | 0.5B | 64k | stage 3's mix; two fifths summaries-only | 8.2 h |
| C4. 256k stage | 0.6B | 256k | single long documents 45 %, packed science PDFs 19 %, code 7.5 %, arXiv 4 %, **short web text 25 % packed into the same rows**; two fifths summaries-only | 26.3 h |
| = concept-tree-140m-66.1bt (finished 2026-12-17; ≈$1,650 more cloud) | **66.1B** | | | |

Optimizer: Muon for the weight matrices (peak 0.01 in stages 1–3; 0.003 held flat through the 50B; cool-downs
decay 0.003 → 3e-4 → 3e-5 with a 1 − √ shape), AdamW for norms and embeddings; gradient clipping 1.0; bf16; one seed
(42). Compute in all: ≈253 hours of 4 × L40S node time (≈1,000 GPU-hours) plus two ≈16-hour runs on one RTX 3090.
Energy not measured.

The constructed rows (about 1 % of this release's tokens, about 5 % of the 12.2B model's): *multi-hop libraries*
(paragraphs of 20–160 2WikiMultihopQA training questions shuffled, questions and answers at the end), *lookups* (4–24
invented facts planted in a real book passage, asked at the end), *recall rows* (lists of invented values asked back
in full). The test texts on the card are not in the training data. Because earlier stages saw lookups of a similar
shape, RULER and the planted-number test are **not zero-shot** for this model (the card says so).

### 4.2 The training ideas that mattered

- **Reading through the summaries alone.** Before the summary stage the summaries were plain averages the model never
  needed, because the best 512 tokens were always opened (alone they were *worse* than cutting the far past off).
  Reading two fifths of the rows through the summaries only, with every weight trained by plain next-word
  prediction, forces the summaries to carry the text: 35 % of the far past's worth after the 12.2B model's summary
  stage, **58 %** after the 66.1B model's cool-down and 256k stage.
- **Averaging two runs** (12.2B model): two summary-stage runs with different seeds averaged weight by weight (as in
  model soups) read better than either alone.
- **More data, then long documents again.** 50B more tokens of general text, then the same long-document cool-down
  and a 256k stage. What 54B more tokens bought: +4.6 points on ARC-Easy, +2.8 on the seven tests, long documents
  0.013 bits per byte better (on 93 % of the documents), RULER +0.03 to +0.05 at every length.
- **Short web text in the 256k rows** (a quarter): trains the summaries and the language together.
- **Test-time fixes for lengths never trained:** the length scale and the carry (§3.7).

---

## 5. Lineage: how the project got here

| Date | Model | What changed |
|---|---|---|
| 2026-09-28 | blog post *A Memory That Reads by Content* | memory cells find a planted fact at 128k after training on 16k (small synthetic models); "a million tokens will need a two-level memory" |
| 2026-11-18 | four 141.5M models on the same 11.5B tokens, same layers, only the reading layer differs: concept-memory-140m-11.5bt, topic-index-140m-11.5bt (our port of Latent Sparse Attention, Kubicek et al.), catalogue-150m-11.5bt, full-attention-140m-11.5bt | the first public MrCogito models; concept memory reads 64k |
| 2026-11-26 | the tree design approved by the author (cap $2,000 for the line) | from one flat level of summaries to a tree |
| 2026-12-05/06 | concept-tree-140m-12.2bt | first tree model; planted numbers to 1M, later to 2M |
| 2026-12-19 | **concept-tree-140m-66.1bt** | 54B more tokens, summaries trained to stand alone, length scale + carry: 4M |
| 2026-12-20 | the 10M result added | 25 of 28 digits at 10M tokens |

Detailed timeline from the run log: §8.

---

## 6. Where it stands, in fair terms (keep these in any public text)

- **Bigger models win inside their windows.** Qwen3-0.6B-Base and Qwen3.5-0.8B-Base (4–5× the size, ≈550× the text
  where stated) read long documents 0.04–0.06 bits per byte better and score higher on RULER (0.73 and 0.83 against
  0.56 at 8k). Inside 256k, Qwen3.5-0.8B-Base and this model give the whole planted number equally often (89 of 96).
  The win is **past every compared model's window**, where they can only read their last window.
- **Full attention is the ceiling, not the opponent** (the author's framing, 2026-11-20): the point is reaching
  lengths full attention cannot afford, not beating it at 64k.
- **Small samples past 4M:** 8 texts per length from 512k to 4M, 4 at 10M; a few digits either way is within chance.
  At 10M the two numbers farthest from the question (≈6.6M and ≈9.2M back) are not given whole.
- **Without the carry the read fades past 2M** (29 of 56 digits at 4M).
- **Not zero-shot** on lookups: training included planted-fact rows of a similar shape.
- **Knowledge tests** are below SmolLM2-135M's 252B-token checkpoint (48.9 % against 50.5 % on the seven tests) and
  well below the larger models; it is a base model, not a chat model, and it makes things up.
- **Hard RULER tasks:** following a chain of variables stays near 0; BABILong is near chance from 16k (so are both
  Qwen models from 4k).
- **One training seed.** The 10M result combines this model's training and the carry; on the 12.2B model the carry
  changed nothing at 10M.
- **The search for tokens to open still grows with length** (small constant); a bounded index is next.

Words to use: "finds a planted number 4M tokens back", "most of its digits at 10M", "level with Granite 4.0 350M on
long documents", "18th of 101 on the Tiny-ML Leaderboard", "trained on 256k-token rows". Words to avoid: "beats
Qwen", "solves long context", "10M context" without "planted number" and the sample size, "reasoning" (the reasoner
is off).

---

## 7. What's next (queued or running, from the card and the run log)

- Training rows past 256k, aimed at 10M (the two farthest 10M numbers are not whole yet).
- More trunk: a 75B checkpoint of the same continued pre-training, after the same long stages, is better again
  (tested, not released).
- A cheaper long stage: each query scored only against its own document's top summaries (a session is working on
  this now).
- A bounded search: an index over the groups' keys, so the cost per token stops growing with the text.
- The reasoner over the tree, switched on.
- A 0.5B concept tree trained from scratch with reasoning data (launched 2026-12-20, cap $4,000).

---

## 8. Timeline from the run log *(log)*

All times UTC. "Loss" is held-out next-token loss in nats per token, lower is better. "The baseline" is the best
earlier 150M model: concept memory with recall training.

**Building the tree (2026-11-26 to 11-28)**

- **11-26 20:55.** The author approved the design with a $2,000 cap: "go all in with the new arch". Before any
  training, the tree read with 64 nodes followed per level already keeps **94 %** of the far past's value at 64k with
  about a fifth of the entries (824 summaries instead of ≈4,000).
- **11-26 21:48.** Run 1 trains the full design (tree, reasoner, plan vector, next-concept loss, closed-book rows) on
  AWS spot 4 × L40S. The pre-set kill rule stops it after 3 h: loss 2.236 against a 2.227 limit. Cost $24.
- **11-27 01:04.** Run 2: the tree read and closed-book rows, no new weights. It passes the kill line (2.186) but ends
  below the baseline on RULER. Cost $170.
- **11-27 04:25.** The top-down read is built: a 256k-token forward takes 19.2 s and 8.2 GB on one RTX 3090, and the
  cost per token stays flat as the row grows.
- **11-27.** A surprise: scoring every group of the whole text to pick the tokens to open (the "scan") beats choosing
  them by walking down the tree (14 of 16 planted numbers against 9 of 16 at 64k). A screen trained on 128k rows
  finds 22 of 32 numbers at 256k, where the earlier released model found 0 of 8.
- **11-27/28.** The first 256k-row cloud stages (0.3B tokens, ≈15k tokens/s, $65–70 each). With the scan, 128k
  documents read 0.070 nats better than the earlier released model (better on 15 of 15).
- **11-28 05:28.** A re-rank of the opened groups by their best token: the first 64k gain clear of noise (−0.011).
- **11-28 11:40.** The same without closed-book rows is better on every test; it becomes the base for everything
  after (stage 4 of the released model).

**Teaching the summaries to carry the text (11-29 to 12-05)**

- **11-29.** The author's goal: beat our 150M models and the small Qwen models, and "figure out how to train the
  summaries".
- **11-29/30.** Several ways to train the summaries on their own (training only the summary writer, distilling the
  full read, wider per-head summaries) all cost the normal read 0.013–0.021.
- **11-30 03:05.** The reason found: no training row ever read the way the summaries-only test reads (the training
  cuts read a few nodes per level or only the top level; the test reads every level with 64 followed). The model was
  being trained for a read it was never tested on.
- **11-30 18:50.** The first recipe that helps without harm: train everything end to end, and read some rows through
  the summaries only, exactly as the test reads them.
- **12-05 13:15.** The summary stage: two runs of 1,500 rows of 131,072 tokens on home RTX 3090s (≈15.5 h each, no
  cloud cost), averaged weight by weight. The summaries' share of the far past rises from 17 % to 35 %.
- **12-05/06.** Published as concept-tree-140m-12.2bt.
- **12-06 21:27.** A correction: the first 1M and 2M planted-number results rode on filler text that repeated past
  ≈430k tokens. Rebuilt on 13.4M distinct tokens, 512k stands, 1M and 2M fall. On the clean texts the length scale
  (§3.7) lifts the 12.2B model at 2M from 15 to 42 of 56 digits.

**More data, then long documents again (12-05 to 12-17)**

- **12-05 16:17.** Continued pre-training starts on a new, larger mix, planned to 100B tokens, at ≈101.7k tokens/s on
  4 × L40S spot (≈$6.76/h). The author approves it at $3,000 and raises the total AWS cap to $8,000.
- **12-07 05:15.** The 12.2B model is read at 10M tokens for the first time: 20 of 28 digits, 1 of 4 whole numbers;
  5.6 h per text and a 39.9 GB peak, on a 48 GB card.
- **12-08 22:45.** The carry (§3.7) is built as a no-training remedy for the drift seen at 10M: later passes of the
  looped reading layer had lost what the first pass opened.
- **12-09.** A lesson: the raw 30B checkpoint is better on short tests (47.9 % against 45.3 %) but has forgotten long
  documents (64k loss 3.24 against 2.28, RULER at 16k 0.20). A small cool-down on long documents (0.35B tokens) brings
  RULER back to 0.52 and keeps the short-test gain. The cool-down is essential.
- **12-09 22:05.** The author picks the 50B checkpoint for the next public model.
- **12-11.** The author pauses the trunk at 75B (cap raised to $9,000).
- **12-13.** The 50B checkpoint after the cool-down (3B tokens at 16k, 0.5B at 64k, with summaries-only rows): 64k
  loss 2.247 against 2.276 before, seven tests 48.0 %.
- **12-16/17.** On the author's request, a 256k stage with a quarter short web text: 0.6B tokens, 572 steps, 26.3 h,
  $195. The summaries now carry 55 % of the far past at 128k, and the short tests hold.

**Past the training length (12-18 to 12-20)**

- **12-19 13:55–15:35.** The new model with the carry: 4M from 29 to 48 of 56 digits (0 → 4 whole numbers), and no
  cost at 512k–2M (56, 55, 55).
- **12-19 20:36.** Published as concept-tree-140m-66.1bt.
- **12-20 09:00.** The 10M read on one RTX 3090 (each window's concepts built a slice at a time: peak 20.15 GiB, ≈5.6 h
  per text): 25 of 28 digits, 2 of 4 whole numbers.

**Built, tried and dropped (with the measurement)**

| Idea | What happened |
|---|---|
| Reasoner over the tree + plan vector | the plan cost +0.009 to +0.023 loss; the reasoner without it flatlined, later tied (−0.0003): off |
| Next-concept loss | harmless (+0.003), never helped: off |
| Choosing tokens by walking down the tree | 13 of 32 numbers at 64k against 32 of 32 for the scan: the scan stays (its cost still grows with length) |
| Closed-book rows (nothing below a level readable) | dropping them was better on every test |
| Training the summary writer alone | cost the normal read 0.013–0.021 |
| A trained length scale | adds nothing over the fixed test-time one |
| 512k-token training rows | no gain |
| A recall stage after the 256k stage | 2M digits 50 → 45: dropped |
| More trunk, 50B → 75B | only −0.005 at 128k after the same long stages |

**Mistakes and surprises worth telling**

- An early score undercounted right answers that began with ":" or "the"; the per-digit score replaced it.
- Earlier 1M and 2M results rode on filler text that repeated (12-06 above); every number above 256k on the current
  cards is on 13.4M distinct tokens.
- The summaries were trained for a read the test never used (11-30 above).
- The trunk ran 3.5× too slow at first (speed read per card, not per node) until fixed.
- Spot nodes were reclaimed during the 50B run (resumed three times); a home server had a kernel fault.
- BABILong stays at chance past 4k for every model tested, the Qwen models included.

**Money** *(log)*: the released model's own training stages cost ≈$2,040 of AWS spot time (§2). The whole tree line,
with every screen, failed run and probe, was ≈$4,200 by 2026-12-18. The 4M and 10M reads ran on home cards at no cloud
cost.

---

## 9. Assets and links

- Model: <https://huggingface.co/Meridian21Lab/concept-tree-140m-66.1bt> · evaluation page:
  <https://huggingface.co/Meridian21Lab/concept-tree-140m-66.1bt/blob/main/EVALUATION.md>
- Earlier tree model: <https://huggingface.co/Meridian21Lab/concept-tree-140m-12.2bt>; first family:
  <https://huggingface.co/Meridian21Lab/concept-memory-140m-11.5bt>
- Code at the release commit: <https://github.com/ksopyla/MrCogito/tree/09f22039>; 10M read code:
  <https://github.com/ksopyla/MrCogito/tree/4e022d8d>
- W&B runs: continued pre-training
  <https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261205_162451_tree_xl_scan_rr_open_m120t_trunk>,
  256k stage
  <https://wandb.ai/ksopyla/MrCogito/runs/perceiver_ar_perceiver_H896L3g1s9N128_20261216_202046_tree_xl_scan_rr_testread40_m120t_long>
- Figures (PNG, light background, same as the card), in this repository under
  `docs/release/hf_card_concept_tree_66bt/figures/`:
  - `far_read.png`: digits of the planted number against text length, 64k → 10M (the headline chart)
  - `long_docs.png`: bits per byte against context length, against eight models
  - `radar.png`: six standard benchmarks against the 12.2B model and SmolLM2-135M
  - `ruler_radar.png`, `ruler_lengths.png`: RULER by task family
  - `data_eff.png`: score against training tokens, against Pythia and SmolLM2 checkpoints
- Loading: `AutoModelForCausalLM.from_pretrained("Meridian21Lab/concept-tree-140m-66.1bt", trust_remote_code=True)`;
  the length scale and the carry are one line each (card, How to use).
- Licence: Apache-2.0 (weights, card, code).
