# E42d — a memory that points, pastes and follows: chains of 2 – 5 facts, every mention in order, "not in the text"

- **Status:** draft v2, 2027-01-01. v1 (2026-12-31) asked for by the author: "1. return the passage, not just the
  value; 2. say 'not in the text'; 3. find facts asked in other words; 4. latest value and every mention … proper test
  and baseline". v2 after his answer to E42c's results (2027-01-01): "fold them [E42c's two lessons] if this improves
  the results … current results are not acceptable … the reasoning chain for 2 facts, 3, 4, 5 facts should be at the
  80 % level at least. Please remember all the use cases; we want this model to be useful for specific tasks."
- **Serves:** our model as the memory of a long text too long for any context window, alone and as the memory tool of
  a large assistant (Claude): read once, then answer many questions with evidence the assistant can check.
- **Implementation plan:** E42d_plan.md (after the go-ahead)
- **Owner / dates:** E42 session · opened 2026-12-31, v2 2027-01-01
- **Alignment page:** [e42d_architecture.html](../../3_Evaluations_and_Baselines/e42d_architecture.html)

## The use cases (the author's, 2027-01-01) and the test that stands in for each
| Use case (his words, shortened) | What the memory must do | Test (held out of training) |
|---|---|---|
| Long system logs: "a list of actions a bad user tried in some far-away period" | every line of one user or address in a time window, in time order; follow a link (the address that failed first → what it did next) | **log test**: real public logs, 1M – 10M tokens |
| A novel: "a retrospective of one character: when introduced, then what he did in timeline order" | the first mention, then every scene with the character, in text order | **novel test**: public-domain novels, 1M – 4M tokens joined |
| Detective stories / a long book: "all the places where Snape tries to protect Harry", "check the deduction" | every passage that fits a described act (the assistant judges each); each premise of a claim backed by a quote, or "not in the text" | **novel test** (described acts) and **detective test** (claim pairs) |
| Medical: "1,000 patients' whole medical history … match all the facts in timeline fashion" | every result of one test for one patient in date order; the event after another event; patients matching a pattern | **medical test**: 1,000 synthetic patients as dated notes, 2M – 10M tokens |
| Chains of 2, 3, 4 and 5 facts at ≥ 80 % | follow a fact to the next, without making links up, and stop at the end | **chain test**, plus BABILong and MuSiQue |

Harry Potter itself cannot be in a test we publish (copyright): public-domain books stand in, and the tool runs on
any text a user owns.

## Hypothesis
If the model answers a memory question by **pointing** (its reading layer ranks far passages for a line it writes,
`Find: …` or `All: …`), having the **stored passages it points at pasted into its window**, and **quoting from them**
one hop at a time (reading the pasted passages with the far read closed), with the pointer trained by a retrieval
loss on its own block scores, then chains of 2, 3, 4 and 5
facts far back (512k – 2M tokens) come out right, every link right, **≥ 80 % at each length**, and the log and
medical lists return **≥ 90 %** of the asked lines in order: each hop becomes a nearby read (E42c with a chain
nearby and the far read closed: 97.5 – 100 % at 5 links, 95 – 97.5 % with look-alikes beside each link; P0a') and the
only far step left is pointing, which must be right on
≥ 89 / 93 / 95 / 96 % of hops for 2 / 3 / 4 / 5 facts (0.8^(1/k)). Today the compressed read alone gets 86 % of
single far facts and 12 – 32 % of chains written by the model.

## Builds-on
- **Foundation:** the E42c kept-memory trainer (`scripts/train_far_recall.py`: far part read once without a gradient,
  question windows trained against it through `IncrementalDecoder.window_states(grad=True)`), its row builder
  (`scripts/build_far_recall_rows.py`), the tree read (`nn/concept_tree.py`: `node_logit`, `choose_chunk`, the
  `WATCH` record of opened places and attention), the question test and its saved reads
  (`evaluation/long_doc_questions.py`, `long_doc_qbuild.py`), the chain tests (`long_doc_chain_steps.py`, with fresh
  2 – 5-link chains since 2027-01-01; `long_doc_written_chains.py`), the word-search opponent
  (`evaluation/long_doc_opponents.py`).
- **Init:** the base model, **concept-tree-490m-126.9bt** (not E42c: lesson 2 below), with E42c's question families in
  the rows so its gains are trained again.
- **Baselines to beat** (question test and chain tests, 2026-12-31, far back, 512k – 2M pooled, base → E42c step 300):
  chains written by the model 0 → 12.1 % (2 links), 0 → 31.7 % (3 links); chains with the steps supplied 5.4 → 62.5 %
  (2), 0 → 50.4 % (3); single literal fact 68.3 → 86.2 %; other words far 0.4 → 8.3 %; several values far 0 → 3.8 %;
  latest far 17.5 → 30.8 % (chance ≈ 25); count far 2.9 → 14.6 %. Search pointers (word, embedding, hybrid) are
  measured on the new tests in P0.
- **Materially new:** (1) the model points and a tool pastes the stored words, one hop at a time (E42c answered from
  the compressed read); (2) a retrieval loss on the pointer itself, far keys trained (E42c froze them); (3) chains of
  1 – 6 links with no fixed length, "Not found" when no pasted passage holds the asked fact; (4) use-case data (logs,
  dated records, books); (5) the comparison runs the same loop with search as the pointer, so only the pointing
  differs.

## The architectural bet
**The compressed memory finds; the stored text speaks.** The student's notebook (the concept tree) says where a fact
is; the student opens the book there, reads the sentence, and follows it to the next page. A 10M-token text is ≈ 20 MB
of token ids, small next to the read's kept keys and values, so the tool keeps it.

**The loop.** The model writes `Find: <what it looks for>` (or `All: <thing> | <range>`); generation pauses; the
**pointer** ranks far passages by the attention the line's last tokens give them (the tree's own choice, then the
opened tokens' weights, summed over heads and the 4 loop rounds, pooled into 64-token spans); the tool pastes the top 4
as sentence-snapped passages of ≤ 96 tokens with their place (and date, when the text has one); the model writes
`Quote (2): "…"`, a copy of a pasted sentence, then the next `Find:` or `Answer:`. **The quote and answer tokens
read with the far read closed** (only the window and the pasted passages): P0a' found the far read of a long text
pulls nearby reading down (5 links nearby: 76 % with a 2M-token far read, 100 % with 8k), so the student closes the
notebook while reading the page it pointed to. The `Find:` line reads the far memory in full. If no pasted passage holds the
asked thing it writes `Not found`; the tool widens to 16 passages once; then `Not in the text.` A quote that is not a
substring of its passage is flagged (it cannot pass to the assistant as evidence).

```
Start at box Krel and follow the clues. What number is at the end?
Find: box Krel        → 4 passages pasted (place 412,880 · …)
Quote (3): "The clue in box Krel points to box Vash."
Find: box Vash        → 4 passages pasted
Quote (1): "Box Vash contains the number 4417230."
Answer: 4417230
```

**The operations** (the same for the model and for the assistant):
- `Find: q` → the top 4 passages (16 on a retry).
- `All: q | range` → every passage whose pointer score passes a threshold (calibrated on a development split), in
  text order, in pages of 8; the range comes from a **date index** the tool builds once from the text's own dates
  (log timestamps, record dates, chapter heads), the same filter given to every search baseline. The model (or the
  assistant) keeps the passages that fit; latest = the last kept, count = how many, first mention = the first.
- `Check: claim` → one `Find:` per premise → each premise "supported: quote", "contradicted: quote" or "not in the
  text".

**Why pointing can reach the mark.** Chains fail today in two places: copying a far name (link 1 right 67 % far) and
making links up after the first one (E42c wrote ≥ 2 links in 196 of 240 two-link answers, 2 of them right). Pasting
turns the copy into a nearby copy (100 % / 97.5 % nearby) and a link can only be a quote of a pasted sentence. What
is left is the pointer: ≥ 96 % a hop for 5 facts. The retrieval loss trains exactly that: for every `Find:` / `All:`
line, InfoNCE over the tree's block scores (`node_logit`), the evidence block(s) against 63 others (16 look-alikes:
the same entity or template elsewhere; 47 random far blocks), the far blocks' first-pass keys recomputed with a
gradient from 1,024 tokens each (the reading layer sits after 4 local layers of window 128, so a first-pass key
depends only on the 512 tokens before it: no re-read).

Scope: the fine-tune, its data, the tool (pointer, paste, date index, quote check), the tests and their baselines.
Not in scope (follow-ups): reinforcement learning on the loop; later loop rounds' keys (only the first pass is
recomputed); a public release.

## Lessons from E42c, folded in
1. **Made-up links** (after a right first link, the model invents further ones): every link must quote a pasted
   sentence (checked by string match); training chains run 1 – 6 links with the length never fixed by a template, so
   the model stops when a quote gives a value; 15 % of hops paste no evidence and teach `Not found`; 10 % of
   questions are about absent facts and teach `Not in the text.`
2. **Plain text got worse at long context** (+2.2 % bits per byte at 127k, the gain from long context halved) **and
   GSM8K fell 2.8 points**: start from the base model; plain windows 40 % of window tokens (from 25 %), drawn from the
   main stage's mix (code 24 %, maths, agentic); a pull toward the base model on plain windows (KL to the base's
   next-token distribution, the base reading the same far part, ≈ +30 % step time); no-harm measured against the base
   model, not E42c.

## Data (built on Odra, CPU; an open model on card 1 for rewrites)
- **Documents** as E42c (Gutenberg books, US government documents, UK Hansard to 2024), L ∈ {512k 40 %, 1M 40 %,
  2M 20 %}; never the test's texts.
- **Tool traces** (≈ 50 % of questions): the loop written out with the pasted passages. At build time the pasted set
  for a hop is the true passage (85 %) or none (15 %), plus look-alikes chosen by word search over the same document
  (hard negatives), shuffled; the pointer is trained by the retrieval loss, not by these pastes.
  - chains of 1 – 6 links: literal links (box names, as E42c) and other-words links (the clue names the next box in
    other words: "the copper chest" / "the copper trunk", training pairs from a word list, the test's written by
    Claude and disjoint); MuSiQue train (2 – 4 hops, real wording, CC BY 4.0) planted far back;
  - every mention / latest / count / first mention: a thing mentioned 3 – 30 times far apart, values changing;
  - logs: public log sources not used by the log test, with planted sessions (a user's actions in a window);
  - dated records: Synthea patients (Apache 2.0) from other seeds than the medical test's, rendered as dated notes;
  - books: Gutenberg novels not in the novel or detective tests (character mentions from names and aliases).
- **Real wording and other words (from v1):** Natural Questions, SQuAD 2.0 (with its unanswerable near misses),
  HotpotQA; every planted fact asked in its own words and rewritten by Qwen3 (Apache 2.0) with the fact's content
  words banned (overlap ≤ 20 %); context-dependent facts ("she", "there": the name in the previous paragraph).
- **Absent (10 % of questions):** never mentioned and near misses (the person is there, the asked fact is not).
- **E42c's families** (direct answers, its format) 10 % of questions: keeps the direct-answer ability it measured.
- **Plain windows** 40 % of window tokens (lesson 2).

## Training (Odra card 1, free)
- Step = one document, as E42c: far read without a gradient, ≈ 11 question windows (up to ≈ 4k tokens with pastes)
  with a gradient; the first-pass keys of each `Find:` line's evidence and 63 negative blocks recomputed with a
  gradient; the base model reads the same far part for the plain-window pull.
- **Loss:** answer, quote and `Find:` tokens (cross-entropy; pasted passages are context, not targets) + 0.5 ×
  retrieval (InfoNCE, every mention positive) + 0.25 × plain continuation + 1.0 × KL to the base on plain windows.
- 600 steps (≈ 30 – 36 h), checkpoints every 50, validation every 25: pointer recall@4 a hop (literal, other words),
  chains of 2 – 5 written with the tool, mentions found, "not found" right, plain-text loss against the base.

## The tests
Every method gets the same held-out texts and questions, the same card (one RTX 3090) and the same tool loop; only the
**pointer** differs. Where the assistant reads, it is the same Claude with one prompt for every memory.

**Pointers compared**
1. **Our memory:** E42d's own read (and the base and E42c as before / after).
2. **Word search:** BM25 over passages.
3. **Embedding search:** Qwen3-Embedding-0.6B (Apache 2.0).
4. **Hybrid search + reranker:** BM25 + Qwen3-Embedding-0.6B, top 128 reranked by Qwen3-Reranker-0.6B (the Raw-RAG
   recipe, [2610.30755](https://arxiv.org/html/2610.30755): 87.5 on LongMemEval-S against 66 – 83 for published memory
   systems). The one to beat.
5. **Ceiling:** Claude reading the whole text (≤ 1M only; a 40-question sample a test, prompt caching); and our model
   with the right passages pasted (the nearby ceiling, P0a).
Passage size for search tuned per method on a development split (64 / 128 / 256 tokens); all compared at the same
passages a hop and the same tokens sent to Claude.

**Chain test (the author's bar).** Held-out Commons and Lords records (Jul – Dec 2026) at 512k / 1M / 2M (4M
reported); chains of 2, 3, 4 and 5 facts, links placed in random order far back; literal links and other-words links;
40 chains a length a style a text. Our model alone writes every step with the tool (no scaffold). Scores: right =
the final value and every link right; pointer recall@4 a hop; hops written against hops needed (made-up links). Also
**BABILong** qa1 – qa3 (1, 2, 3 supporting facts, Apache 2.0, cached) at 128k / 512k / 1M (published qa3: ARMT, a
137M recurrent model trained on BABILong itself, 86 at 128k, 72 at 1M, 37 at 10M; GPT-4 32 at 128k), **MuSiQue** dev
(2, 3, 4 hops, real wording, CC BY 4.0; 425 four-hop questions in its test split) planted far back, and
**NovelHopQA** ([2506.02000](https://arxiv.org/html/2506.02000v2), CC BY-SA 4.0: 1 – 4 hops over 83 public-domain
novels, ≈ 960 questions a hop count; at 128k the best models score 82.2 at 3 hops and 78.8 at 4, retrieval + a model
47.2 / 43.8), each book placed inside a 1M-token shelf of other books.

**Log test.** Real system logs from LogHub ([logpai/loghub](https://github.com/logpai/loghub): "freely available for
research or academic work", cite the repository and paper): OpenSSH (655k lines, 28 days of real login attempts by
user and address) and Linux (26k lines, 264 days) for the test; BGL, Thunderbird, HDFS, Apache and Spark for
training. Windows of 1M – 10M tokens. No public test asks for every action of one user in a window (LogCopilot,
[2606.17094](https://arxiv.org/html/2606.17094), has 400 tasks over the full OpenSSH log, licence not stated: compared
if released). Questions with ground truth computed from the parsed fields: every action of user or address X between T1 and
T2 (5 – 50 lines); the first or last event of X before an event; two- and three-hop questions (the address that first
failed a root login → everything it did afterwards). Scores: lines found and precision, time order, hop questions
right.

**Novel test.** Public-domain novels (Gutenberg, before 1929, none in training), joined to 1M – 4M tokens;
characters and their aliases and pronouns from BookNLP (MIT); NovelQA's public-domain books and its "times" and "span"
questions (how often a character or place appears, every city visited; Apache 2.0, answers scored by its leaderboard)
as the published comparison. Character
retrospectives: the first mention, then every scene with the character in order (ground truth from names and
aliases, hand-checked on 100 mentions); described acts ("every place where X helps, protects or deceives Y": labels
from Claude chapter by chapter, hand-checked on 100 passages). Scores: first mention right, scenes found at a budget,
and (with Claude) the timeline Claude writes, judged against the labels.

**Detective test.** Public-domain detective fiction, the 77 Gutenberg titles of WhoDunIt
([2502.07747](https://arxiv.org/html/2502.07747v1), Apache 2.0: ≈ 40 Conan Doyle, six Christie to 1928, Sayers),
joined to 1M – 2M tokens: "who did it, and the evidence" (its culprits); claim pairs on the same event, one true, one
false (NoCha's design), written by Claude with the deciding quote, hand-checked on 50, plus NoCha's released pairs on
*The Adventures of Sherlock Holmes* (MIT); claims the book never settles. Scores:
both claims of a pair right; the deciding quote found; "not in the text" on unsettled claims.

**Medical test.** Synthea (Apache 2.0; its text and per-visit note exporters), 1,000 synthetic patients (seeds not
used in training) as dated notes, one text of ≈ 5M – 10M tokens, and a 2M subset; plus LongHealth
([2401.14490](https://huggingface.co/papers/2401.14490), Apache 2.0 on GitHub, examples not to be shared): 20
physician-written cases, 400 questions (look up, not in the text, sort events by date; best published 77 %), its 20
cases joined into one record. Ground truth from the records: every result of test T for patient P in date order;
the drug started after diagnosis D (2 hops) or at the visit where a value peaked (3 hops); which patients had A within
30 days after B (a list over patients). Scores: results found and precision, date order, hop questions right, list
F1.

**Kinds test (v1 Part A, kept).** The Commons and Lords texts at 1M / 2M / 4M; literal, other words,
context-dependent, latest, every mention, absent (never mentioned / near miss); 40 a kind a text a length. Scores:
evidence found, mentions found, abstained / wrongly abstained, Claude's answer right, tokens sent to Claude.

**Public memory tests (v1 Part B, kept).** LongMemEval (S all 500; M, ≈ 1.5M tokens a history, a 200-question sample:
no memory system has published M), BEAM (chats of 1M – 10M tokens, abstention, updates, event order), NoLiMa inside the
project only (non-commercial licence).

**What "better" means in public:** on the chain, log and medical tests our model alone clears 80 % / 90 %; and the
assistant with our memory answers more questions right than the assistant with hybrid search at the same tokens, on
each use-case test. Where search wins (literal facts in their own words, which word search finds well), the card says
so. Honest prior: literal chains and exact-entity lists (logs, medical) are where pointing plus pasting should clear
the marks; other-words links at 5 facts need ≥ 96 % a hop in other words, far above anything measured (8 % far
today), and may not reach 80 %.

## Success criteria (set before running)
- **S1 chains (the author's bar):** ≥ 80 % right (value and every link) at each of 2, 3, 4 and 5 facts, far back,
  512k – 2M pooled, model alone: literal links, BABILong qa2 / qa3, MuSiQue 2 – 4 hops. Other-words links: 80 % is the
  target; the mark is ≥ the hybrid pointer in the same loop. Ceiling: the nearby run (P0a).
- **S2 pointer:** recall@4 a hop ≥ 96 % on literal hops; on other-words hops ≥ the embedding pointer's and ≥ 80 %.
- **S3 every mention:** log and medical tests ≥ 90 % of the asked lines found at ≥ 90 % precision, in order; novel
  scenes ≥ the hybrid pointer at the same budget.
- **S4 absent:** "not in the text" on ≥ 80 % of absent questions, wrongly on ≤ 10 % of present ones.
- **S5 with the assistant:** Claude + our memory ≥ Claude + hybrid search on each of the log, novel, detective and
  medical tests, at ≤ its tokens.
- **No harm vs the base model:** core-7 within 1.0 (57.46); GSM8K within 2 (42.15); TriviaQA within 1 (13.03);
  RULER 4k – 32k within 0.02 (0.695); 128k documents within 1 % bits per byte (0.7597 at 127k); planted numbers at 4M
  ≥ 50 of 56; single far literal fact (direct answer) ≥ E42c's 86 %.

## Kill criteria
- P0a: chains of 5 with the facts nearby and look-alikes beside them < 85 % → local reading is the first bottleneck:
  pasted-chain rows with look-alikes lead the data, and at step 50 the nearby run with look-alikes (far read
  closed) must reach ≥ 95 % at 5 links, else stop and report (E42c, the fallback start, already has 95 – 97.5 %).
  P0a tripped this mark with the far read open (E42c 70 – 74 %) and passed it with the far read closed (P0a').
- After 150 steps: literal pointer recall@4 < 90 % or 3-fact chains < 50 % → stop and report.
- Plain-text loss up > 1 % against the base at step 50 → double the pull once; again → stop.

## Plan
| Step | What | Where | Time / cost |
|---|---|---|---|
| P0a | nearby ceiling: chains of 2 – 5 with every sentence nearby, clean and with 3 look-alikes a link (base, E42c) | Odra card 1 | done 2027-01-01 19:52 UTC, $0 |
| P0a' | the same with the far read cut to 8,192 tokens (length scale kept) | Odra card 1 | done 2027-01-01 20:14 UTC, $0 |
| P0b | the pointer today: recall@4 / @16 a hop of the base's and E42c's read on the chain and kinds tests; the search pointers on the same hops | Odra card 1 | ≈ 1 day build, ≈ 4 h run |
| P0c | the use-case texts and questions (logs, novels, detective, medical), the date index, licences | Odra CPU | ≈ 2 days |
| P0d | Claude in the loop on a 10 % sample (prompt, cost check) | API | ≈ $10 |
| D | rows: tool traces, chains 1 – 6, use-case sources, v1 rows, plain windows, base-model pull | Odra | ≈ 2 days |
| T | 600 steps | Odra card 1 | ≈ 30 – 36 h, $0 |
| E | all tests, all pointers, Claude on each use-case test, the no-harm suite | Odra card 1 + API | ≈ 3 days of card time |
- **P0a result** (2027-01-01 18:24 – 19:52 UTC, Odra card 1; `long_doc_chain_steps.py --fresh_hops 2,3,4,5`; the
  Commons and Lords texts, 80 chains a cell; every sentence of the chain in the last 1,536 tokens, steps supplied, a
  chain right when every link and the value are right; look-alikes: 3 other boxes' clues or numbers a link beside them):

  | Model, far text | 2 links | 3 links | 4 links | 5 links |
  |---|---|---|---|---|
  | E42c, 512k | 100 | 97.5 | 96.2 | 88.8 |
  | E42c, 2M | 100 | 93.8 | 86.2 | 76.2 |
  | E42c, 512k, look-alikes | 95.0 | 83.8 | 86.2 | 73.8 |
  | E42c, 2M, look-alikes | 92.5 | 85.0 | 70.0 | 70.0 |
  | base, 512k | 96.2 | 55.0 | 31.2 | 15.0 |
  | base, 2M | 88.8 | 56.2 | 28.8 | 7.5 |
  | base, 512k / 2M, look-alikes | 31 / 36 | 20 / 15 | 9 / 6 | 1 / 5 |

  Three findings. (1) Training on 2 – 3-link chains taught following in general: the base model's 15 % at 5 links
  nearby became 89 % in E42c, though E42c never saw 4 or 5 links. (2) Look-alikes cost E42c 5 – 16 points: it picks the
  right link ≈ 89 – 96 % of the time when other boxes' clues sit beside it. (3) **A longer far text hurts even when the
  chain is nearby:** 5 links 89 % at 512k, 76 % at 2M. The kill mark (≥ 85 % at 5 links with look-alikes) is tripped
  for E42c, as expected for a model never trained with look-alikes: look-alike pastes lead the data and gate step 50.
- **P0a' result** (2027-01-01 19:52 – 20:14 UTC): the same chains, E42c, with only the text's first 8,192 tokens
  read far back and the length scale of the full text kept:

  | E42c, far read 8k | 2 links | 3 links | 4 links | 5 links |
  |---|---|---|---|---|
  | 512k scale | 100 | 100 | 100 | 97.5 |
  | 2M scale | 100 | 97.5 | 98.8 | 100 |
  | 512k scale, look-alikes | 100 | 95.0 | 97.5 | 97.5 |
  | 2M scale, look-alikes | 98.8 | 98.8 | 97.5 | 95.0 |

  The far read of a long text, not the length scale and not the look-alikes, is what pulled nearby chains down: with
  it cut, E42c follows 5 links nearby 95 – 100 % even with look-alikes (≈ 99 % a link). Hence the design's closed far
  read during quotes; the pointer alone then decides the far chains (≥ 96 – 97 % a hop for 80 % at 5 facts).
- **Cost:** training and test runs $0 (Odra card 1, under its lock). Claude: the tool loop on samples of the chain and
  use-case tests (≈ 2,900 runs, 4 memories), single answers on the kinds and public tests (≈ 11k), the whole-text
  ceiling on 140 questions with caching, labels and claims for the novel and detective tests: **≈ $550 with Claude
  Opus 5.6, ≈ $280 with Claude Sonnet 5.6** (fits the ≈ $1,070 left under the E42 cap). Needs the author's OK.
- **Launch:** `scripts/train_far_recall.py --checkpoint Cache/e42/plong/cklong --rows <E42d rows> --steps 600
  --retrieval_weight 0.5 --negatives 63 --plain_share 0.4 --base_pull 1.0` on the card-1 queue.
- **New foundation code:** the pointer (the read's attention pooled into passages, over a range) and the memory tool
  (paste, date index, quote check, `Find` / `All` / `Check`); the first-pass key recompute and the retrieval loss; the
  base-model pull; tool traces in the row builder; the comparison harness (search pointers in the same loop, the
  assistant in the loop, scoring). All options of the existing trainer and evaluation code.

## Result
<Filled in after the run.>
