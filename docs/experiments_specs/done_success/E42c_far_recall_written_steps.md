# E42c — train the reader where it reads: far-recall fine-tune with written lookups

- **Status:** done_success (partial), 2026-12-31: S1, S2 and the 3-link half of S3 met; the 2-link half of S3, S4, S5
  and two no-harm marks (GSM8K, 128k bits per byte) missed; no kill criterion tripped. Approved 2026-12-30 (author:
  "Build and run"); trained 2026-12-30 09:52 → 23:28 UTC and tested to 2026-12-31 14:30 UTC, Odra card 1, $0.
  Run report: [e42c_far_recall_written_steps_20261231](../../2_Experiments_Registry/run_reports/e42c_far_recall_written_steps_20261231.md)
- **Serves:** the product use the author chose on 2026-12-29: ask questions of a text too long for other models on
  one GPU. The author, 2026-12-30: "please improve the finding relevant facts and multi hop reasoning in the model".
- **Implementation plan:** [E42c_plan.md](E42c_plan.md)
- **Owner / dates:** E42 session · opened 2026-12-30
- **Alignment page:** [e42c_architecture.html](../../3_Evaluations_and_Baselines/e42c_architecture.html)

## Hypothesis
If concept-tree-490m-126.9bt is fine-tuned on question windows that **read a kept memory of a 256k – 1M-token
document** (the far part read once with no gradient, each window trained against it), with answers that **write each
lookup as a sentence**, then on the held-out question test (Commons and Lords records of 2026, the test's own
templates, never trained on) a fact in its own words far back rises from **61 – 74 % to ≥ 85 %** at 512k – 2M, a planted
name is copied whole from **8 – 14 % to ≥ 40 %**, and a two-link chain answered in the model's own written steps from
**0 % to ≥ 30 %** — with no harm on short tests. Mechanism: every far miss we have dissected is the reader's (which
place it opens at 512k, how sharply it copies at 1M; E41 diagnosis 2026-12-06), and the reader has never had a
gradient from a fact more than 64k tokens back; chains already work nearby once each link is written (93 – 98 % for two links).

## Builds-on
- **Foundation:** the release checkpoint and its read (`nn/concept_tree.py`, the long-text query scale); the cached
  decoder's streamed read (`nn/incremental.py`: `prefill(stream=…)`, the kept per-pass keys and values); the reading
  layer's window read (`PerceiverARAttention._tree_read_window` in `nn/perceiver_ar_lm.py`, today evaluation-only);
  the question builder's planting (`evaluation/long_doc_qbuild.py`); the lookup builder's 9 fact kinds, 53 statement
  and 52 question templates, revisions, "not stated" facts, list facts and banned eval words
  (`scripts/build_reasoning_rows.py`).
- **Init:** concept-tree-490m-126.9bt (the release weights, `cklong`).
- **Baseline to beat (measured 2026-12-29 / 30, rows in
  `docs/2_Experiments_Registry/results/evaluations/E42_concept_tree_05b/long_doc_questions/`):** value right,
  far back at 512k / 1M / 2M (both texts, 80 a cell): literal 70.0 / 73.8 / 61.2 %; paraphrase 0 / 0 / 1.2; several
  values 0; latest value 20.0 / 18.8 / 13.8 (chance ≈ 25); chains 0; count 0 / 2.5 / 6.2. Nearby (evidence in the last
  2k): literal 100; paraphrase 11 – 14; several 0 – 5; count 0; one-line chains 14 – 65. Chains written step by step
  (`evaluation/long_doc_chain_steps.py`, the scaffold supplies the sentences): nearby 92.5 / 93.8 / 97.5 % (2 links),
  61 / 58 / 64 % (3 links); far 3.8 / 5.0 / 7.5 % (2 links), 0 % (3 links); the far link's name whole 10.0 / 7.5 /
  13.8 % while 72 – 76 % of its tokens are right (flat over 512k – 2M: not the length); the value after a true last
  link 50 – 63 %.
- **Materially new:** (1) a gradient from facts 256k – 1M tokens back (training rows so far ≤ 256k, constructed tasks
  ≤ 64k); (2) multi-hop as written lookups the model produces itself (chain-of-retrieval: each link restated, then the
  next lookup keyed by it); (3) non-numeric values (names, codes, phrases) and synonym keys at far range, among
  look-alike distractors; (4) all of it on one 24 GB card.

## What the literature says (scout, 2026-12-30)
- **Synthetic retrieval fine-tunes transfer, if the data is right.** 350 numeric key-value prompts, loss on the answer
  only, lifted Mistral-7B's multi-document QA by 10.5 points with MMLU flat; needle-style data instead cost TriviaQA 6
  points ([2406.19292](https://arxiv.org/abs/2406.19292)). IN2 (1.75M questions on 4k – 32k contexts) lifted probing
  47 → 86 with MMLU flat ([2404.16811](https://arxiv.org/abs/2404.16811)). ProLong saw synthetic long data lower its
  average even at 1 % ([2410.02660](https://arxiv.org/abs/2410.02660)). → answer-only loss, real documents as the
  haystack, plain continuation windows, and TriviaQA added to the no-harm list.
- **Small long-memory models reach millions of tokens when the chunk choice gets a gradient** (HiLS 345M, NIAH 96 at
  4M, [2607.02980](https://arxiv.org/abs/2607.02980); HSA 240M, RULER 80 at 32M after task fine-tuning,
  [2510.17196](https://arxiv.org/abs/2510.17196); GCA/DRT 128M, 2-hop 79 at 4M,
  [2410.01651](https://arxiv.org/abs/2410.01651)). Block-sparse retrieval fails where a mean-pooled block key hides the
  one decisive token ([2611.21917](https://arxiv.org/abs/2611.21917)) — the same miss E41 diagnosed in our summaries.
- **Multi-hop:** writing the intermediate keys is what keeps 3+ hops alive in HashHop (weak evidence, a blog);
  KeyChain RL (UUID chains) lifts 7B multi-hop by 23 points, an exact-match reward beating a judge
  ([2510.19363](https://arxiv.org/abs/2510.19363)); nothing below 7B for RL.
- **Facts asked in other words:** no study at ≤ 1B trains synonym keys for in-context retrieval; the one gain at 0.5B
  (NoLiMa +10) came from reweighting the pretraining loss ([2605.10544](https://arxiv.org/abs/2605.10544)). S4 is the
  least supported mark.

## The architectural bet
Training at the distance of use through a **kept memory**: the far part of a long document is read once per step with
no gradient (exactly the release read), and many short question windows are trained against it, the way recurrent
memory transformers train with truncated backpropagation and retrieval models train against a stale index. The
window's queries (every loop pass of the reading layer), the reader's output, the local layers and the thinking loop
learn from facts hundreds of thousands of tokens back; the keys learn from the windows whose evidence is inside them
(the same projection reads far keys). The answer format turns a chain into a sequence of single lookups the model can
already do, so the far skill to learn is one: open the right place and copy it exactly.

Scope: the fine-tune and its data; the evaluation. Not in scope (follow-ups after a positive signal): reinforcement
learning with exact-answer rewards on the same rows; gradient into the far keys (re-read per step); more than one card.

## Why this is not a safe retread
The long stages trained lookups, revisions, lists and written 2Wiki chains at 16k – 64k only; nothing reached the
distances where the model fails, and a 512k training row does not fit a 48 GB card (E41, 2026-12-06). The kept-memory
window removes that limit (the far read costs a forward, not a backward). Analogy: a student who can quote a page they
just read, trained by questions about chapters read hours ago, with the book closed except for their notes.

## Data (built on Odra, CPU)
- **Documents:** Common Pile Project Gutenberg books (joined to length), US government documents and UK Hansard to
  2024 (on Odra, 20 GB), cut to L ∈ {256k 30 %, 512k 40 %, 1M 30 %}. Never the question test's texts (2026 records)
  nor the release card's planted-number texts.
- **Planted facts** (≈ 80 – 120 a document, at sentence ends, depths uniform): the lookup builder's 9 kinds (numbers,
  names, codes, phrases, dates, colours, owners …) with its templates; **synonym keys** (the fact says one word, the
  question another, from a pair list disjoint from the test's 20 adjective and 30 noun pairs); **several values** of one
  key; **revised values** (the latest asked); **counts**; **2 – 3-link chains** in new wordings, with **look-alike
  distractor links** (the same entities in other chains); **"not stated"** questions (≈ 10 %).
- **Banned in training** (the test's own words, kept for transfer): RULER's needle words (already banned), "clue",
  "points to box", "follow the clues", "trail", "locker", "parcel number", "vault", "access code", "lantern", "hall",
  "serial code", "identifier", every word of the test's synonym pairs.
- **Question windows:** the document's near text (1,536 tokens), then 8 – 16 questions with their answers. Chains are
  answered as written lookups: `"<link 1 restated>. <link 2 restated>. So the answer is V."`. In ≈ 30 % of the windows
  the evidence sits inside the window (trains the keys and the nearby skills), in the rest far back. ≈ 25 % of the
  window tokens are plain continuations of the document (next-token loss on all of them: no harm).
- **Loss:** next-token loss on the answers and written steps; on the plain windows on every token. Held-out
  validation: 24 documents from held-out books, held-out templates and names.

## Training (Odra card 1, free)
- **Step = one document:** the streamed read of its far part with no gradient (≈ 20 / 41 / 87 s at 256k / 512k / 1M),
  then ≈ 24 – 32 windows with gradient against the kept memory, accumulated, one optimizer step. ≈ 3 min a step;
  **300 steps ≈ 15 – 20 h** (≈ 85k questions, ≈ 1M supervised tokens, ≈ 20M window tokens).
- **Optimizer:** the training's own (Muon for the matrices, AdamW for the rest), the long stage's final rate (1e-4),
  10-step warm-up, down to a tenth over the last 30 %. The release read settings (carry 64, length scale past 256k,
  the fast read, bf16); the thinking loop's rounds drawn as in training.
- **New foundation code:** a `grad` switch for the window read (today `@torch.no_grad`; a scratch probe on the tiny
  model, 2026-12-30: with it lifted the reading layer's queries, keys, values and norms get gradients and the window's
  states equal the evaluation path's exactly), the single-stream read under gradient on CUDA, a window trainer over a
  kept memory, and the row builder. Reusable: any long-memory fine-tune (RL included) uses the same trainer.

## Success criteria (set before running; held-out test, both texts, 80 a cell)
- **S1 (finding facts):** literal far back ≥ **85 %** pooled over 512k / 1M / 2M (now 68.3 %); none of the three below 80.
- **S2 (exact copy):** a planted name whole, far back (the scaffold's link step, 2-link chains) ≥ **40 %** (now 10.4 %).
- **S3 (multi-hop):** 2-link chains answered in the model's own written steps (greedy, scored on the final value) ≥
  **30 %** far back (now 0 %); 3-link ≥ 10 %.
- **S4 (other words):** paraphrase nearby ≥ **40 %** (now 12), far ≥ **15 %** (now 0.4).
- **S5 (lists and counts, nearby):** several values ≥ 40 % (now 2.5), count ≥ 30 % (now 0).
- **No harm:** 7 core tasks mean within 1.0 point; GSM8K within 2; TriviaQA within 1 (needle-style training cost a 7B
  six points there); RULER 4k – 32k mean within 0.02; planted numbers 512k – 4M later digits within 3 of 56; 128k
  documents within 0.5 % bits per byte.
- Ceilings these rest on: nearby literal 100 % (the reader can copy); scaffolded nearby chains 93 – 98 % (the stepping
  works); search plus SmolLM2-135M reads 77 – 85 % of far literal facts (S1 asks to match search on its own ground).

## Kill criteria
- After 100 steps: held-out validation far literal and whole-name copy each up by < 10 points over step 0 → stop.
- Core-7 down > 1.5 at any checkpoint (every 50 steps) → stop and report.
- Pre-flight: a 512k step does not fit 24 GB with all weights trained → train the upper half and the reading layer
  only (decided before step 1, reported).

## Plan
| Step | What | Where | Time |
|---|---|---|---|
| P1 | the `grad` switch + tests: gradient window = evaluation states; gradients reach the reading layer; CUDA single stream | laptop + Odra card 1 | ≈ 3 h build |
| P2 | row builder + a 10-step memory and speed probe at 256k / 512k / 1M | Odra card 1 | ≈ 1 h |
| T | 300 steps, checkpoints every 50, validation every 25 (W&B) | Odra card 1 | ≈ 15 – 20 h |
| E | question test + chain steps + own-written chains at 512k / 1M / 2M; no-harm suite | Odra card 1 | ≈ 5 h |
- **Cost:** $0 (Odra). No AWS. Card 1 under its lock; cards 0 and 2 stay with the other sessions.
- **Launch:** `scripts/train_far_recall.py --checkpoint <cklong> --rows <built rows> --steps 300` on the card-1 queue.

## Result
Step 300 of 300 (W&B `tdbzawr3`), against concept-tree-490m-126.9bt on the same held-out 2026 Commons and Lords
records; full tables in the run report, rows in `docs/2_Experiments_Registry/results/evaluations/E42c_far_recall/`.

| Mark | Base → E42c | |
|---|---|---|
| S1 literal far, pooled (512k / 1M / 2M) | 68.3 → **86.2** (90.0 / 87.5 / 81.2) | met |
| S2 2-link far, first link copied whole | 10.4 → **67.1** | met |
| S3 own-written chains far, 2-link / 3-link | 0 → 12.1 / 0 → **31.7** | half (2-link missed) |
| S4 other words nearby / far | 12.1 → 22.9 / 0.4 → 8.3 | missed |
| S5 several values / count, nearby | 2.5 → 38.8 / 0 → 25.8 | missed, narrowly |
| Core-7 mean | 57.46 → 57.59 | met |
| GSM8K strict | 42.15 → 39.35 | **missed** (−2.8) |
| TriviaQA | 13.03 → 12.57 | met |
| RULER 4k – 32k mean | 0.695 → 0.729 | met (better) |
| Planted numbers, later digits of 56, 512k / 1M / 2M / 4M | 56 / 56 / 56 / 50 → 56 / 56 / 56 / 54 | met |
| 128k documents bits per byte, 4k / 127k context | +1.2 % / +2.2 % | **missed** |

- The own-written 2-link chains fail on the step choice: the model copies the first link right in 67.5 % of answers,
  then makes up further links in 196 of 240; with the right number of steps it is right 68 % (2-link) and 52 %
  (3-link). Nearby, the test's wording sends it off the written form ("The clue is …") in most answers.
- Other words did not move: the next-token loss does not push the block scores toward a block whose words differ
  from the question's. Lists and counts far back stay near the guessing floor.
- The gain from long context on the 128k documents halves (−1.8 % → −0.9 %).
- Next: E42d (a memory that quotes) was to start from this step 300; its v2 (2027-01-01: point, paste and follow) starts from the base model with these question families in its rows, so the plain-text costs above are not inherited.
