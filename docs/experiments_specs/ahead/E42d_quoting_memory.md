# E42d — a memory that quotes: evidence, "not in the text", other words, every mention

- **Status:** draft 2026-12-31 (asked for by the author: "let's prepare another version of the model, which focus on
  1. return the passage, not just the value; 2. say 'not in the text'; 3. find facts asked in other words; 4. latest
  value and every mention … How could we know this is better than competition or alternative methods? Proper test and
  baseline")
- **Serves:** the product use chosen 2026-12-29 / 30: our model as the long-text memory of a large assistant (Claude):
  it reads a text too long for any context window once, then answers many questions about it with evidence the
  assistant can check.
- **Implementation plan:** E42d_plan.md (after the go-ahead)
- **Owner / dates:** E42 session · opened 2026-12-31
- **Alignment page:** [e42d_architecture.html](../../3_Evaluations_and_Baselines/e42d_architecture.html)

## Hypothesis
If the E42c model is fine-tuned to answer every memory question by **copying the evidence word for word** (each
mention, in text order) or saying **"Not in the text."**, on **real human-written questions** planted with their
passages far back in long documents, and with a **direct retrieval loss** that teaches its reading layer to rank the
evidence block first (keys recomputed with a gradient, no re-read), then as Claude's memory on held-out texts at
1M – 4M tokens it finds the evidence for questions asked in other words **at least as often as same-size embedding
search** (today: 8 % answer right far back, 0 % for word search), says "not in the text" for **≥ 80 %** of absent facts
while wrongly abstaining on **≤ 10 %** of present ones, and returns **more of a thing's mentions than hybrid search**
at the same budget. Mechanism: an answer loss cannot teach the read to open a block it never opened (the top-k choice
passes no gradient to unchosen blocks); our working explanation of why E42c's paraphrase gain stayed small (12 → 23 %
nearby, 0.4 → 8 % far), to be checked in P0b by asking whether the read opens the evidence at all.

## Builds-on
- **Foundation:** the E42c kept-memory trainer (`scripts/train_far_recall.py`: the far part read once without a
  gradient, question windows trained against it through `IncrementalDecoder.window_states(grad=True)`), its row builder
  (`scripts/build_far_recall_rows.py`), the tree read (`nn/concept_tree.py`: `node_logit`, `choose_chunk`), the
  question test and its saved sessions (`evaluation/long_doc_questions.py`, `long_doc_qbuild.py`), the free-answer
  runner (`evaluation/long_doc_written_chains.py`: greedy answers from a saved read), the word-search opponent
  (`evaluation/long_doc_opponents.py`, Okapi BM25).
- **Init:** E42c step 300 (`Cache/e42c/run2/step0300`): it already finds far literal facts (86 %), copies far names
  whole (67 %) and follows supplied chain steps (63 % far). Its costs (plain text +1.2 – 2.2 % bits per byte, GSM8K
  −2.8) are accepted for a memory tool; drift beyond them is a no-harm mark below.
- **Baselines to beat** (E42c step 300, 2026-12-31, question test, both texts, 80 a cell, far back, 512k / 1M / 2M):
  paraphrase answer right 10.0 / 8.8 / 6.2 %, nearby 22.9 pooled; several values far 10.0 / 1.2 / 0, nearby 38.8;
  latest far 26.2 / 31.2 / 35.0 (chance ≈ 25); literal far 90.0 / 87.5 / 81.2. Abstention: not measured yet (P0).
  The outside baselines (word search, embedding search, hybrid search with a reranker, Claude reading the whole text)
  are measured on the new test before training (P0) and fix the marks below.
- **Materially new:** (1) a retrieval loss on the read itself, with the far keys trained (E42c froze them); (2) output
  is evidence, not a value: quotes the tool can locate, date and verify in the text; (3) real human question wording
  instead of synonym tables; (4) abstention on near misses (the entity is there, the asked fact is not); (5) a test
  against the methods a practitioner would actually use, with the same assistant reading each one's output.

## The architectural bet
**The reading layer becomes a retriever trained inside the reader.** In the release model the global reading layer
sits right after the 4 local layers (window 128), so the first-pass key of any token depends only on the 512 tokens
before it. The key of any far block can therefore be **recomputed exactly, with a gradient, from ≈ 1,024 tokens** —
without re-reading the document. Each question then gets a contrastive loss over block scores (the tree's own leaf
score, `node_logit`): the evidence block(s) against ≈ 63 others (16 look-alikes: the same entity or template elsewhere;
47 random far blocks). Both the question's queries and the far keys learn, the way a dual-encoder retriever learns,
but the two towers are the model's own reading layer, so what it learns to find is what it reads.

**The answer is the evidence.** The model writes `Quote: "<the evidence sentence>"` for each mention in text order,
then `Answer: <value>`; or `Not in the text.` A small tool around the model finds each quote in the text (exact, else
the best fuzzy match), returns the surrounding passage with its place (and date, when the text has one) and marks a
quote it cannot find as unverified. "Latest" then comes from the places, not from the model's sense of order (E42c's
far "latest" is near chance); hallucinated evidence is caught by a string search.

Analogy: Claude needs a librarian who brings the page, not an oracle who says the answer. Scope: the fine-tune, its
data, the tool, the test and its baselines. Not in scope (follow-ups): reinforcement learning on located quotes;
later loop passes' keys (only the first pass is recomputed); a public release.

## Why this is not a safe retread
E41's router training (2026-12-06) fitted the scan's routing keys to the model's **own** attention mass, every weight
frozen: it can only find what the model already looks for. Here the target is the **evidence** and the reading layer's
queries and keys move. E42c trained the answer only; its far keys never had a gradient. No earlier run returned
evidence or abstained on near misses.

## Data (built on Odra, CPU; generator on card 1 before training)
- **Documents:** as E42c (Gutenberg books, US government documents, UK Hansard to 2024), L ∈ {512k 40 %, 1M 40 %,
  2M 20 %}; never the test's texts (2026 records), LongMemEval, NoLiMa or BABILong haystacks.
- **Questions with real wording** (planted with their passage, far back): Natural Questions (real search queries,
  Wikipedia passages), SQuAD 2.0 (crowd questions, with its unanswerable near-miss questions), MuSiQue (2 – 4-hop, with
  unanswerable variants), HotpotQA (cached). Licences checked before use; MS MARCO excluded (non-commercial).
- **Questions in other words:** every planted fact asked twice, once in its own words, once rewritten by an open
  model on card 1 (Qwen3, Apache 2.0) with the fact's content words banned from the question (word overlap ≤ 20 %).
  The test's other-words questions come from a different writer (see the test), so the model cannot learn one
  writer's style.
- **Context-dependent facts:** the evidence sentence says "she" / "there" / "the new one"; the name sits in the
  previous paragraph (chunked search loses it).
- **Every mention and latest:** a thing mentioned 3 – 8 times far apart, values changing; the answer quotes every
  mention in text order (the last one is the latest).
- **Absent (20 %):** never mentioned (5 %), near miss (15 %: the person is there, the asked fact is not; or a
  look-alike has it). Answer `Not in the text.`
- **E42c's families** (literal, synonym keys, several, counts, 2 – 3-link chains) kept at 40 % of questions, answered
  in the quote format. **Plain continuation windows** 25 % of window tokens, as E42c.

## Training (Odra card 1, free)
- Step = one document, as E42c: far read without a gradient, ≈ 11 question windows with a gradient; plus, per
  question, the evidence and 63 negative blocks' first-pass keys recomputed with a gradient (≈ 64 × 1,024 tokens
  through 4 local layers and one projection, small next to the windows).
- **Loss:** answer and quote tokens (cross-entropy) + 0.5 × retrieval loss (InfoNCE over block scores, all evidence
  blocks positive) + 0.25 × plain continuation.
- 300 steps (≈ 15 – 20 h), checkpoints every 50, validation every 25: evidence recall@5 of the read, quote located,
  abstain / false-abstain, answer right. Optimizer and rates as E42c.

## The test: is it better than the alternatives?
Each method gets the same held-out texts and questions, the same card (one RTX 3090), and **the same assistant
reading its output** (Claude, one prompt for all), so only the memory differs.

**Methods compared**
1. **Our memory:** E42d quotes (and E42c, the base model: before / after).
2. **Word search:** BM25 over passages, top 5 (the opponent of 2026-12-28).
3. **Embedding search:** Qwen3-Embedding-0.6B (the same size class; Apache 2.0, MMTEB retrieval 64.6), top 5.
4. **Hybrid search + reranker**, the recipe that beats the published memory systems: Raw-RAG
   ([2610.30755](https://arxiv.org/html/2610.30755), Oct 2026: 256-token windows, embedding top 128 reranked to 15)
   scores 87.5 on LongMemEval-S with GPT-4.1-mini, against Mem0 66.4 and Zep / MemOS / EverMemOS 71 – 83. Here: BM25 +
   Qwen3-Embedding-0.6B, top 128 reranked by Qwen3-Reranker-0.6B (Apache 2.0). The strongest setup a practitioner
   runs on one card, and the one to beat.
5. **Ceiling:** Claude reads the whole text (≤ 1M only; a 40-question sample a cell, prompt caching).
6. **Reference, ≤ 256k only:** Qwen3.5-0.8B-Base reads the whole text (262k native, cached on Odra). A no-harm
   reference, not a rival: past 256k it cannot read.
Passage size for search is tuned on a development split (128 / 256 / 512 tokens), best per method. Every method is
compared **at the same number of tokens sent to Claude**: ≈ 1.3k (5 passages) and ≈ 4k (15 passages); our memory's
quotes come with their located passages, cut to the same budget.

**Part A — held-out texts with known evidence** (Commons and Lords records, Jul – Dec 2026, at 1M / 2M / 4M; 40
questions a kind a text a length). Kinds: literal; other words (rewritten by Claude, word overlap ≤ 20 %, checked by
hand on 50); context-dependent; latest; every mention (3 – 8); absent, never mentioned; absent, near miss. Scores:
evidence found (recall@1 / @5: a returned passage contains the evidence sentence), mentions found (share of all
mentions returned), abstention (absent → "not in the text"; present → wrongly abstains), quotes located (ours),
Claude's answer right, tokens sent to Claude, seconds per question, GPU memory.

**Part B — public tests with published numbers** (scout, 2026-12-31):
- **LongMemEval** ([2410.10813](https://arxiv.org/abs/2410.10813), MIT, `xiaowu0162/longmemeval-cleaned`): 500
  questions on chat histories (multi-session 133, knowledge update 78, temporal 133, 30 false-premise abstention
  questions). The M setting is ≈ 1.5M tokens per question. Published on M: session recall@5 BM25 0.634, Contriever
  0.723, Stella-1.5B 0.720; Stella top-5 + GPT-4o answers 0.714. **No memory system has published an M result.** A
  200-question stratified sample on M (each question has its own history: ≈ 140 s a read, ≈ 8 h) and all 500 on S.
- **BEAM** ([2510.27246](https://arxiv.org/html/2510.27246v2), ICLR 2026, CC BY-SA 4.0, `Mohammadta/BEAM`,
  `BEAM-10M`): 100 synthetic chats of 100k – 10M tokens, 2,000 questions over 10 abilities, among them abstention,
  contradiction, knowledge update and event ordering. At 10M, top-5 retrieval beats reading the whole text (Llama-4
  Maverick 0.249 vs 0.104). Our regime exactly; the 1M – 4M chats first, 10M if the read fits.
- **BABILong** ([2406.10149](https://arxiv.org/abs/2406.10149), Apache 2.0, cached on Odra): bAbI facts in books to
  10M; qa1 – qa3 ask a moving person's latest place, qa7 counts, qa8 lists. The standard table for long-memory
  architectures (RMT, ARMT, Mamba, Titans); retrieval baselines sit near 60 % on qa1 at every length.
- **NoLiMa** ([2502.05167](https://arxiv.org/abs/2502.05167)): 58 question–needle pairs with almost no shared words,
  published to 32k (GPT-4o 69.7 at 32k). Its data licence is non-commercial (Adobe Research): used inside the project
  only, with its needles in our longer haystacks; published only if the licence allows.
- Evidence return has a short-context standard (LongBench-Cite, citation F1, up to ≈ 100k words); no standard
  long-context abstention test exists, so Part A's absent kinds and BEAM's abstention ability carry that claim.

**What "better" means** (the claim we would make in public): at 1M – 4M, Claude with our memory answers more
questions right than Claude with the best search setup (hybrid + reranker), on the mean over kinds and on other words,
context-dependent, every mention and absent, at the same tokens sent to Claude; and on LongMemEval-M and BEAM our row
sits above the published retrieval rows with the same reader. Where search wins (literal facts in their own words), the
card says so. Honest prior: on LongMemEval-S plain retrieval with a reranker already beats every published memory
system, so a tie with it at 1M – 4M plus wins on the kinds search cannot do (every mention, absent, context-dependent)
is the realistic good outcome.

## Success criteria (set before running; marks from P0's measured baselines)
- **S1 (other words):** evidence recall@5 far back, 1M – 4M pooled, ≥ embedding search's, and ≥ 3 × E42c's.
- **S2 (absent):** "not in the text" on ≥ 80 % of absent questions (both kinds), wrongly abstaining on ≤ 10 % of
  present literal ones.
- **S3 (every mention, latest):** mentions found ≥ hybrid search's at the same passage budget; Claude's latest-value
  answer right ≥ hybrid search's.
- **S4 (checkable):** ≥ 90 % of quotes located in the text.
- **S5 (the claim):** Claude + our memory ≥ Claude + hybrid search on the mean over kinds, 1M – 4M, at ≤ its tokens.
- **No harm vs E42c:** literal far within 3 points; RULER 4k – 32k mean within 0.02; core-7 within 1.0; 128k documents
  within 1 % bits per byte. GSM8K reported, no mark (maths is the assistant's job).

## Kill criteria
- After 100 steps: validation evidence recall@5 on other words up < 10 points over step 0, or quotes located < 70 % →
  stop and report.
- Plain-text loss up > 2 % at step 50 → halve the retrieval weight once; again → stop.
- P0: if hybrid search already finds ≥ 95 % of other-words evidence at 4M, S1 cannot show an edge: report, and move
  the bet to context-dependent, every-mention and absent questions before training.

## Plan
| Step | What | Where | Time / cost |
|---|---|---|---|
| P0a | the new test (kinds above) + baselines 2 – 4 (no Claude): evidence found, mentions found | Odra (CPU + card 1 after the E42c evaluation) | ≈ 1 day build, ≈ 4 h run |
| P0b | E42c on the new test: free answers (abstention), its read's opened blocks as a search engine (recall@5) | Odra card 1 | ≈ 3 h |
| P0c | Claude end-to-end on a 10 % sample (prompt, cost check) | API | ≈ $10 |
| D | rows: real-wording questions, rewrites by the open model, absent near misses, every mention | Odra | ≈ 1 day |
| T | 300 steps | Odra card 1 | ≈ 15 – 20 h, $0 |
| E | Part A all methods + Claude, Part B (LongMemEval S + M sample, BEAM 1M – 4M, BABILong 1M – 10M), no-harm suite | Odra card 1 + API | ≈ 2 days of card time |
- **Cost:** training and test runs $0 (Odra card 1, under its lock). Claude as the reader: ≈ 11k answers (Part A
  1,680 questions, LongMemEval 700, BEAM ≈ 400; 4 memories; budgets of ≈ 1.3k and ≈ 4k tokens) ≈ 65M input tokens,
  plus the whole-text ceiling on a 140-question sample at 1M with prompt caching: **≈ $350 with Claude Opus 5.6, ≈ $175
  with Claude Sonnet 5.6.** Needs the author's OK and Claude API access on the machine that runs the reader.
- **Launch:** `scripts/train_far_recall.py --checkpoint Cache/e42c/run2/step0300 --rows <E42d rows> --steps 300
  --retrieval_weight 0.5 --negatives 63` on the card-1 queue.
- **New foundation code:** the first-pass key recompute with a gradient and the retrieval loss (an option of the
  E42c trainer, reusable by any long-memory fine-tune); the quote format in the row builder; the memory tool (read,
  ask, locate quotes, return passages); the comparison harness (search baselines, Claude reader, scoring).

## Result
<Filled in after the run.>
