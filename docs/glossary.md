# Glossary — plain language

One page for the vocabulary that keeps coming back. Written for a human reading quickly, not for the
ledger. Every entry says **what it measures**, **which way is good**, and **what a number roughly means**.

Rule for agents: if a term is used in chat and is not here, either gloss it inline or add it here.
See the `research-comms` skill.

---

## The standing picture

Almost everything in this project is the same story: **a student reading a long book for an exam.**

- The **book** is the input text — too long to keep in front of you.
- The **notebook** is the concept array (also called latents, slots, concept memory): a small set of
  vectors the model writes while reading.
- **Writing** is the encoder — deciding what goes in the notebook.
- **Reading** is cross-attention — looking something up in the notebook.
- The **dense model** is a student allowed to reread any page of the book at any moment. Expensive,
  loses nothing. It is the thing we must beat, or at least match more cheaply.
- A **control** is the same student with something removed — usually the notebook. If his score does
  not change, the notebook was decoration.

The project's recurring failure, in one sentence: **if the model can still see the raw text, it will
never bother to use the notebook.**

---

## Words we use for experiments

| term | plain meaning |
|---|---|
| **arm** | one version of a run in a comparison. Always name it by what it *is* ("the no-memory control"), never by a letter. |
| **control** | the arm with the thing under test removed or replaced, so a difference can be attributed. |
| **dense control / dense baseline** | a normal transformer, same size and data, full attention everywhere. The "reread any page" student. |
| **gate** | a pass mark written down *before* the run. **Success gate** = what would make us continue; **kill gate** = what would make us stop. |
| **ablation** | break one part on a trained model and re-measure. The drop is that part's contribution. |
| **probe** | a small targeted test run after training (e.g. hide a password, ask for it later). |
| **closed-window read** (E31c) | the text rule for the notebook: each word may look up the notes of every page that is already finished (closed), plus the last 256 words verbatim. On the exams it gives the answer exactly the notes the question-only rule gave. |
| **page distance** (E33d) | how many pages back a note was written, counted from the word that is reading it. E33d lowers each note's lookup score by a per-head amount times the log of this distance; a head can prefer newer notes, older notes, or ignore age. Content matching is unchanged. |
| **reader-relative slot keys** (E31c) | notes carry no page number in the lookup; every note is matched by content, as if it sat right next to the reader. The text form of E31's "all notes at the question" trick. |
| **teacher-forced** | the model is shown the correct previous words while scoring. Easy mode; flatters memory. |
| **free-run / generation** | the model writes from its own output. Hard mode; where weak models fall apart. |
| **warm start** | continuing from an existing checkpoint instead of from scratch. |
| **pilot / main run** | small cheap version to decide; the full-budget version afterwards. |
| **data mix `m21mix_v1`** (E38) | the training text for the long 100M runs, built on an AWS machine from public sources only and cut into the SmolLM2 tokenizer's tokens: web pages picked for teaching value, code, math, rewritten encyclopedia text, long documents (books, papers, PDFs, whole code repositories) and a few percent of constructed rows. Three stages by row length: 4k, 16k, 64k tokens. |
| **multi-hop library** (E38) | a constructed training row: the source paragraphs of many two-step questions shuffled together like shelves of a library, with all the questions and answers at the end, so each answer needs paragraphs thousands of tokens back. Built from 2WikiMultihopQA's training split. |
| **planted-fact lookup** (E38) | a constructed training row: a stretch of a real book with a handful of invented facts slipped in, asked for at the end. Some questions ask for a fact that was never stated (the right answer says so); some facts are corrected later (the right answer is the latest). The password test's cousin, used for training. |
| **fast settings (`--fast`)** | the 2026-11-14 training speed switches: the loss computed by one fused routine instead of in chunks (the same number, a third less memory) and the notebook's grouping step compiled (the same groups), with more rows per card. 39–50 % more tokens per second on a home card. |
| **read once, answer many** | the model reads a long document one time and keeps its working state; each question then costs only the question's and the answer's tokens, not the document again. Same answers as reading document + question from scratch. |
| **frontier-shaped dense control** | a dense model laid out like current frontier models (MAI-Thinking-1, Gemma): five sliding-window layers (window 512, with position code) for every one full-attention layer (no position code). Proposed 2026-10-30 as the fair competitor: its global layers are exactly what our notebook replaces. |

---

## Numbers we quote

| metric | what it measures | good direction | scale |
|---|---|---|---|
| **far-context gap (G) and its share** | G = window control's loss − dense ceiling's loss on far positions of long documents (≥ 2k tokens in): how much reading the whole book is worth over the last pages. A model's *share* = how much of G it closes | share higher | in nats. E33n 30M at 16k: G 0.134; notes closed 6 % |
| **copy split (near / far / no copy)** | sorts each scored word by whether its short phrase (4-gram) appeared earlier inside the local window (near), only further back (far), or never (no copy), then measures loss per group — shows whether far context is worth exact copying or meaning | — | E33n 30M: far-copy words are ~10 % of words and 97 % of G |
| **loss / cross-entropy (CE), in nats** | how surprised the model is by the true next token | lower | 0 = certain. 0.69 = a coin flip. 1.39 = a blind guess among 4. Typical small-LM values: 2.5–4.5. A 0.05 difference is small; 0.5 is large. |
| **perplexity (ppl)** | the same thing as "how many options is it choosing between" | lower | `exp(loss)`. ppl 50 ≈ picking among 50 words. |
| **bits per byte (BPB)** | the bits a model needs, on average, to store each byte (about one character) of unseen text with its own predictions: loss in nats ÷ ln 2 ÷ UTF-8 bytes. Counts bytes, not tokens, so models with different tokenizers compare fairly | lower | 0 = perfect, 8 = plain text, no 0-to-1 scale. ~1.5 = weak small model, ~1.0 = decent small model. On the 55 held-out long documents (2026-11-18): gzip 2.49, xz 1.97, bzip2 1.77, 150M concept memory 0.795. Byte perplexity (lm-eval WikiText) is the same quantity: BPB = log₂ byte perplexity. The only fair ruler against public models. |
| **Δ (delta) of an ablation** | how much worse the model gets when we break something — the notebook's rent | higher = the part matters | in nats. Under 0.01 means "not used". 0.25 is real but modest. Over 1.0 is load-bearing. |
| **Δzero** | Δ when the concepts are replaced with zeros | higher | |
| **Δshuffle / Δperm** | Δ when the concepts are shuffled between examples or positions — harder than zeroing, because it removes *this* document's information while keeping the general statistics | higher | the honest version of the test. |
| **reach ablation** | Δ when we shorten only how far back a layer is allowed to look, on an already-trained model | higher = long range matters | our headline instrument for "is long context actually used?" |
| **guessing rate (text checks)** | the score of a reader that knows the answer is one of the candidates planted in the document (the twelve homes, the eleven places a person lived) but not which one: 1 / candidates | — | text-world-v2 keeps it below 10 % for every task (v1: up to 50 %). |
| **graded pick (`pick_prob`)** | the share of the model's probability that goes to the right candidate's first token, among all candidates' first tokens | higher | equals the guessing rate for a blind reader, 1 for a sure one. Moves before exact-answer accuracy does, so calibration runs read it. |
| **answer surprise (`answer_nll`)** | nats per token on the right answer, with the fact in the document and with it removed | lower with the fact | a large gap shows the model uses the document, but it also rewards "the answer is a word from this document" without knowing whose; the graded pick separates the two. |
| **copy probe** | surprise on a passage the second time it is shown, against the first time | a large drop = it copies | the skill every text task builds on. |
| **far / near facts (text checks)** | the score on items whose fact sits early or in the middle of the story (far) vs at the very end (near) | higher | near facts sit inside every model's short window up to 4k, so they say nothing about memory; quote, lookup and keyed are read on far facts (rules of 2026-10-13). |
| **effective floor** | the best score of a reader that does not really do the task: guessing one candidate, or a known partial trick | — | latest: following every move but ignoring whose it is gets 1 in 5, so its effective floor is 20 %, not 9 %. |
| **learned (text checks)** | the score is above the effective floor by 10 points or 3 standard errors, whichever is larger | — | "the skill switched on"; **pass** (75 %) is "mastered". A task is **learnable** at a budget when the dense reference learned it. |
| **trust label (text board)** | each run on the text board is *in use* (feeds the scoreboard), *calibration* (sets the recipe), *history* (older exams or recipe, kept with the reason) or *pipeline* (plumbing, no conclusions) | — | each claim is *holds*, *single run*, *open* or *retracted*, with the date and the evidence. |
| **RankMe** | how many genuinely different directions the notebook uses (`exp` of the entropy of the singular values) | higher | out of the slot count or width. Near 1 = **collapse**: every page says the same thing. 200 of 2048 = healthy. |
| **passkey accuracy** | hide a password early in a long text, ask for it at the end | higher | 0.0 means the model cannot retrieve at all. |
| **RULER / RULER-lite** | a small suite of long-context retrieval tasks: passkey, multi-key lookup, variable tracking, frequent-word counting | higher | |
| **RULER (13 tasks)** | the full lm-eval version used for the 100M comparison: eight needle-in-a-haystack kinds, variable tracking, common- and frequent-word counting, SQuAD and HotpotQA questions; the model writes the answer, string-matched | higher | share of puzzles solved. 100M models at 16k: 8–21 %. |
| **BLiMP** | grammar: 67 sets of sentence pairs, one grammatical and one not; right when the model finds the grammatical one more likely | higher | 50 % = guessing. Added 2026-11-12. |
| **SWDE** | read a real web page and copy one field out of it (e.g. a film's director); the Based paper's recall test, where efficient-attention models fall behind full attention | higher | share of pages answered. Added 2026-11-12. |
| **BABILong (tasks 1–3)** | one, two or three facts (who went where) scattered through book text at 2k–128k; answer the question about them | higher | share answered. Tests combining facts, where RULER tests finding them. Added 2026-11-12. |
| **context-cut test** | the last 4k tokens of a real held-out document, predicted with 1k, 4k, 16k … or all of the document before them (`evaluation/long_context_use.py`). The student reads the last chapter after the whole book, or only after the previous few pages | loss falling as the context grows = far context used | nats per token more than with the full context. 150M concept memory at 16k: +0.094 with 1k. Added 2026-11-17. |
| **swapped-past test** | as the context cut, but the far part of the context is taken from a *different* document of the same source (the nearest 4k tokens stay the document's own). Same length, wrong book | worse than the full context = the gain is the document's own content, not "more text before" | nats per token more than with the full context. Added 2026-11-17. |
| **cross-model long-document test** | the context-cut test for *any* model: the same text for every model (the last ~16 KB of each 64k document as the target), scored in bits per byte so tokenizers do not matter; a model that cannot read that far gets sliding windows of its own limit (`evaluation/long_context_compare.py`). Several students read the same book; each may only look back as far as their notebook allows | lower | bits per byte on the target. 2026-11-18, 55 documents: 150M concept memory 0.795, SmolLM2-135M 0.832 (8k), Gemma 3 270M 0.805, Granite 4.0 350M 0.776. "Saved, 1k → most context" is each model against itself. Added 2026-11-18. |
| **tokens to match** | how many training tokens a reference model (with public checkpoints, e.g. Pythia-160M) needs to reach our score on a test, as a multiple of our budget; read off its checkpoint curve | higher multiple = we are more data-efficient | "> 26×" = not reached by its last checkpoint. Measures the model *as trained* (data + architecture), not the architecture alone. Added 2026-11-18. |
| **HumanEval / MBPP** | write a short Python function from its description (HumanEval: signature + docstring, 164 tasks; MBPP: one sentence + 3 tests, 500 tasks); the reply's code is run against hidden tests | higher | % of tasks whose tests pass (pass@1). Qwen3-0.6B-Base: MBPP 39.4. Our HumanEval read 0 until 2026-12-25 for a harness fault (the prompt's last newline). |
| **BFCL non-live AST** | function calling: given tool descriptions and a request, write the call; right when the function, every required argument and its value match the allowed answers (Berkeley Function Calling Leaderboard, its fixed sets: one call, a choice among tools, several calls). The irrelevance set asks for no call at all | higher | % correct, the mean of the four call sets. Added 2026-12-25 (E42a). |
| **When2Call** | four candidate replies to a request (answer, call a tool, ask for details, decline), the model's likelihood picks one: does it know when a tool is needed? | higher | % right; 25 % = guessing. Added 2026-12-25. |
| **CRUXEval-O** | read a short Python function and an input, write what it returns; run to check | higher | % right. Qwen3-0.6B-Base 27.0, Qwen2.5-0.5B 12.1 (1-shot). Added 2026-12-25. |
| **instruction tuning (SFT)** | a short extra training stage on question → answer conversations, with loss only on the answers, so the model learns the answer format | — | E37's run: about 200M tokens of smol-smoltalk, ~6 % of pretraining. |
| **STS-B (zero-shot)** | do two sentences the model considers similar match human similarity ratings — our semantic-quality reference | higher | 0.714 is our best from-scratch result. |
| **distinct-1** | share of the words the model generates that are different from each other — is it saying new things? | higher | our gate has been ≥0.20. Below that it is looping. |
| **REP-3** | share of 3-word sequences it has already said — is it repeating itself? | lower | our gate has been ≤0.60. Quoted next to distinct-1, so a pair like `0.162/0.686` means "not diverse enough and repeating too much". |
| **σ (sigma)** | how many standard errors away from zero a difference is | higher = more certain it is real | under 2 = noise. Over 10 = definitely real (but possibly tiny). |
| **efficiency multiplier** | how much more training dense needs to reach a model's result: dense's tokens to pass ÷ the model's tokens to pass on a task, or the dense tokens needed to reach the model's final loss. MAI-Thinking-1 calls it Efficiency Gain. Proposed 2026-10-30. | higher | 1× = no saving; 2× = dense needs twice the data; below 1× = dense is cheaper. |
| **rate–distortion curve (notebook)** | an exam's score when each page may be read through only its first 1, 2, 4 … 32 notes | higher at fewer notes | shows how many notes an answer really needs; a flat curve at few notes means the notes are not ordered by importance. Proposed 2026-10-30. |
| **evidence found (recall@1 / @5)** | the share of questions where one of the first 1 (or 5) passages a memory returns contains the evidence sentence. Our model returns quotes, which the memory tool locates in the text; search returns its top passages | higher | 0–100 %. Proposed 2026-12-31 (E42d). |
| **mentions found** | for a thing mentioned several times, the share of all its mentions a memory returns | higher | 0–100 %; search with a fixed top 5 cannot pass 5 of 8. Proposed 2026-12-31 (E42d). |
| **abstained / wrongly abstained** | the share of questions about absent facts answered "not in the text" (higher is better), and the share of questions about present facts answered that way (lower is better) | see left | 0–100 %; both are reported together, since always abstaining scores 100 % on the first. Proposed 2026-12-31 (E42d). |
| **quotes located** | the share of quotes our model writes that the memory tool finds in the text (exact, or ≥ 60 % of their tokens in order) | higher | 0–100 %; a quote not found is an invented one, flagged before the assistant sees it. Proposed 2026-12-31 (E42d). |
| **note budget curve** | an exam's score when each question may read only its top 16, 64, 256 … notes (by read score) | higher at smaller budgets | shows how selective a reader can be per task; single-fact lookup usually survives tiny budgets, many-key and counting tasks do not. Proposed 2026-11-04. |

**Real and tiny are different things.** A difference can be 25σ and still be worth nothing. Always
report both: is it real, and is it big enough to matter.

**Position bins.** Ablation numbers are usually quoted for a slice of positions, not the whole text,
because that is where memory could possibly help. "First-64" means the first 64 tokens after a block
boundary — the model has just lost its local view, so memory should matter most there. "Late half" or
"late bin" means deep into the window, far from anything local attention can reach. A number is
meaningless without knowing which slice it came from.

---

## Architecture words

| term | plain meaning |
|---|---|
| **concepts / latents / slots** | the small set of vectors the long input is compressed into. The notebook pages. |
| **cross-attention** | the mechanism for looking things up in the notebook; the "read". |
| **indexed notebook / opened tokens (E33p)** | the notebook used as a table of contents: the reader picks its best notes, then rereads the original tokens those notes summarise ("opened tokens") — exact words, not a summary. Like LSA's buckets: the summary only says where to look. |
| **tied address key** | a note's lookup key built as the average of the reader's own keys for the tokens it summarises, so a question that matches those tokens also matches the note. |
| **per-query choice** | every token picks its own notes to open (not one pick shared by a block of 128 tokens, which would let a token see what later tokens wanted: a leak of the next word). |
| **LSA-native arm** | our 30M model with LSA's released read in the reading layer: the reader's own keys grouped into buckets of about 8 by similarity, each token opens its best buckets' tokens. No notebook. |
| **concept memory read (E37)** | each closed block of 512 tokens is grouped by content into concepts (64 of about 8 tokens). A query rereads the tokens of its best concepts exactly and reads every other concept as one summary entry weighted by its estimated share of attention. Opened tokens = the pages reread; summaries = the chapter summaries of the rest. |
| **length scale (E37)** | past the training length, the summaries' total weight is shrunk in proportion to how much more text they stand for, so the far past claims as much of the read as it did at the training length. Without it the summaries swamp the read on long documents (the fade). |
| **span (E39)** | a run of 1–16 neighbouring tokens that the reading layer keeps together: a new span starts where a token's key stops resembling the previous token's. The unit that is reopened word for word. Like a phrase or a sentence part underlined as one piece, instead of single words sorted into equal piles. |
| **living concept (E39)** | a group of spans from anywhere in the document that resemble each other. Each new span joins the concept it resembles or founds a new one, so the number of concepts follows the text and there is no fixed bank. Like the entries of a book's index, which grow as the book introduces new things. |
| **cut threshold / join threshold (E39)** | the two similarity levels of the grouping: below the cut threshold a new span starts; at or above the join threshold a span joins an existing concept. During training each is nudged so that spans average 8 tokens and 1 span in 8 founds a concept; at test time both are fixed and the text decides. |
| **concept version (E39)** | the state of a concept at the end of one 512-token stride. A reader sees each concept as it stood two strides earlier, so no summary ever contains a token the reader must not see. |
| **depth mix (E40)** | a layer's input built as a learned, weighted sum of what each earlier layer added to the stream, instead of their plain sum; DeepCrossAttention gives attention three of them, one each for the question, the keys and the values. Like a writer choosing which drafts to consult, instead of reading one pile with every draft stacked on top. |
| **summaries only (E40)** | a test switch for the concept read: nothing is opened word for word, every concept is read as its summary. It measures how much the concepts carry by themselves. |
| **opening budget (E37)** | how many far tokens a query may reread word for word (512 in the released concept memory). Like the number of pages the student may flip back to during the exam. `open64` is the test switch with a budget of 64. |
| **concept tree (E41)** | concept memory's concepts as the leaves of a tree of summaries: 8 nodes per 512-token block, then 8 per 4k, per 32k, and so on; every node is the exact sum of what lies under it. Like a book's table of contents with a line per chapter, section and paragraph, each pointing down to the words. |
| **following a node (E41)** | a reader opens a node to see its children; a node it does not follow is read as one summary that stands for everything under it. `tree16` = 16 nodes followed per level (the bounded read); every node followed = concept memory's flat read. |
| **cut (E41)** | a training row or a test switch where nothing below a level may be read and no token opened (`cut1` = the closed book, every concept a summary; `cut3` = only the 4k level and above). The exam where the student gets the chapter summaries only. |
| **reasoner over the tree (E41)** | a small network that works on the tree's nodes instead of tokens (about one position per 56 tokens): it corrects each summary's key and value, writes a plan for the next block, and predicts the next block's concept codes. |
| **next-concept loss (E41)** | after each 512-token block the reasoner guesses the codes of the next block's concepts (a code = the nearest of 4,096 entries of a slowly moving codebook); the guess is scored by cross-entropy. Lower = the notebook predicts where the text goes. |
| **route loss (E41)** | trains a node's own estimate of how much attention its branch deserves toward the sum of its concepts' estimates, so a reader can pick branches without scoring every concept. |
| **summary stage (E41, 2026-11-29)** | a short training stage where only the summary writer learns and every other weight is frozen, so the summaries must get better without the reader changing how it reads. Like letting a student rewrite only their notebook while the exam stays the same. Borrowed from DeepSeek-V3.2's indexer warm-up and NCM's frozen staging. |
| **share of summaries-only rows (E41, 2026-11-30)** | the fraction of training rows read through summaries only, exactly as the tests' summaries-only read reads (every level, no token opened), while every weight trains; the other rows read normally. Two fifths is the recipe that passes both marks at screen size. Like setting a closed-notebook exam on two days in five. |
| **share schedule (E41, `tree_row_mix_end`, 2026-12-01)** | that share changing linearly over a stage, e.g. three fifths at the first step falling to one fifth at the last, to test whether the normal read's cost follows the share near the end while the gain follows the summaries-only rows seen overall. Many closed-notebook days early in term, few near the end. |
| **summaries-only gap / gap weighting (E41, `tree_gap_weight`, 2026-12-02)** | a token's gap is its loss under the summaries-only read minus its loss under the normal read (which may open the exact earlier tokens): how much the notebook alone misses on that word. Gap weighting multiplies each word's training loss on summaries-only rows by min(exp(gap), 5), scaled so the weights average 1, so training spends its signal on the words the notebook still gets wrong (LongCE's form). On run 8, 5 % of the words hold 89 % of the gap. |
| **anchor KL (E41, `tree_anchor_kl`, 2026-12-02)** | while the summaries train, the rows that still read the normal way are also pulled toward what the starting model (a frozen copy of it) would have predicted there: a penalty on the difference between the two next-word distributions (KL divergence) at 1,024 positions per row. The student keeps notes, and is asked not to forget how it read the book before (Learning without Forgetting's form). |
| **weight interpolation (E41, 2026-12-02)** | a model whose every weight is a fixed blend of two models that started from the same point: `(1 − a) · run 8 + a · trained`. No training; it tests whether a part of the training's change keeps most of its gain for less of its cost (WiSE-FT's form). |
| **local-text cost (E41, 2026-12-02)** | how much worse a model reads when it sees only the last 1k, 4k or 16k tokens and no far past at all. If a recipe's normal-read cost is as large there as with the whole 64k, the recipe hurt the plain language model, not the far read. |
| **recovered share (E41, 2026-12-02)** | how much of the far past's worth the summaries alone give back: the loss with only the recent window minus the loss reading through summaries only, divided by the window-only loss minus the normal read's (which may open the exact earlier pages). 0 % = the notebook is useless, 100 % = the notebook is as good as rereading the book. Run 8: 17 % at 64k; the best blend: 27 %. |
| **natural-documents summary stage (E41, 2026-12-02)** | the summary stage trained only on real long documents (books, reports, papers, code), without the synthetic retrieval rows (random keys and values hidden in filler) that made up a third of the long mix. A notebook cannot hold a random number, so on summaries-only rows those rows only taught the model to guess; without them the summaries learn more and the normal read loses nothing. |
| **Fisher-weighted blend (E41, 2026-12-02)** | a weight interpolation where each weight moves toward the trained model in proportion to how much the summaries-only read depends on it, and stays at run 8 in proportion to how much the normal read depends on it (each measured by its squared gradients, the diagonal Fisher). Matena & Raffel's form. |
| **soup (E41, 2026-12-02)** | the plain average of several trained models that started from the same point, here then blended back toward run 8. Like asking several students who read the same book in different orders and averaging their notebooks: it helps only when they took different notes — two runs on different rows and orders helped, five runs in one order did not. |
| **seed spread (E41, 2026-12-03)** | how much one result moves when the same recipe is run again with another random seed (here, other rows in another order): about 0.001 nats per token on each read for the summary trials, so smaller differences between single runs are not findings. |
| **wide writer (E41, `tree_wide`)** | per-head summary values: a learned, zero-initialised map from a node's mean state to a separate value for every reading head, so a summary's text need not share one value with its routing. Failed end to end on 2026-12-01 (both reads worse than run 8). |
| **summary distillation (E41, `tree_sum_distill`)** | in training, each row is read twice: normally (with exact tokens opened) and through summaries only; the summaries-only read is pushed toward what the normal read produced. The student who lost the book is trained to answer the way the student with the book did. |
| **closed-book practice (E37f)** | training where some rows get no opening budget (nothing reread) and some a small one, so the far past reaches the model only through the summaries and the loss teaches them to hold it. Like practice exams without the book, so the student learns to write a notebook worth reading. |
| **notebook value (E37f)** | loss with only the last 1k tokens given minus loss with summaries only: what the summaries alone are worth against simply cutting the document. Positive = the notebook helps; the released model scores about −0.09 at 64k (worse than nothing). The ceiling is the far past's whole value with rereads, 0.142. |
| **two-level choice (E39)** | a reader first picks its 32 best-matching concepts, then opens the best-matching spans inside them until it holds 512 tokens. Chosen by how well an average member matches, not by size. "Flat search" (all spans compete) is the test switch that measures what the first level costs. |
| **catalogue read (E33t)** | the notebook used only as a library catalogue: notes decide which original tokens a query opens, but their summaries are no longer read. Pages are drawers, notes are cards. |
| **balanced filing** | every page token is filed under exactly one note, with each note holding about the same number of tokens (none empty, at most 16); done by balancing the writer's assignment (Sinkhorn iterations). E33p's unbalanced filing left 30 % of notes empty. |
| **index loss** | a small extra loss that teaches each note's score to predict how much of the read's attention its tokens actually receive once opened, so the catalogue learns where queries look. LSA's index has no such training. |
| **empty slots (sinks)** | a few extra keys in the read with no content, where attention can go when nothing fits. LSA uses the first 4 tokens of the document; E33t uses 4 learned slots. |
| **a new place per pass** | in the reading loop, each pass may only open notes that the same query has not opened in earlier passes, so four passes are four lookups that can follow a chain of references. Its cost (2026-11-07): a planted password found on pass 1 cannot be reread on the last pass, where the LSA port and dense copy it; the `catalogue_reuse` arm trains without the rule. |
| **planted-password probe** | the passkey test run through the reading probe: for each answer token, was the password's place among the tokens the read opened on each loop pass, how much of the read's attention it got, and was the answer right. Separates "never found it" from "found it but did not use it". |
| **two-level search** | a query scores page keys first, keeps its best pages, then scores only those pages' notes: the work per query grows with the number of pages, not tokens (the route past 1M tokens). |
| **update ratio / logit lens / CKA** | training probes: how much one optimizer step changes a layer's weights (relative); the next-word loss read straight from a layer's output (where in depth the prediction forms); a 0–1 similarity of two layers' outputs on the same tokens (do two models' layers do the same work). |
| **self-attention** | tokens looking at each other. |
| **sliding-window attention (SWA)** | each token can only see the last *K* tokens. Cheap; limits how far back a single layer sees. |
| **reach** | how far back information can actually travel through a stack of windows: roughly `layers × window`. |
| **bypass** | the raw-text path around the notebook. Its existence is why the notebook gets ignored. |
| **KV cache** | what a model must keep in memory per token while generating. Our compression story is mostly about shrinking this. |
| **encoder–decoder** | one stack summarises, another stack writes. Most of our designs are this, even when they look like one model. |
| **Perceiver / Perceiver AR** | architecture family where a long input is read into a small fixed set of latents by cross-attention. |
| **BiXT** | a Perceiver variant where tokens and latents refine each other both ways. |
| **full-book read (E18)** | the notebook is the uncompressed prefix. One lookup can see every earlier token. |
| **exclusive compressed read (E21)** | at a `query` boundary the local window is cut; the only prefix the answer may read is compressor slots (typically one slot per 16 tokens). The fair E30 control averages each chunk. |
| **sliding-window Perceiver write (E30)** | overlapping windows; a few learned questions per window fill the notebook, and the notebook grows with the text. Scored against E21's average on the same exclusive read. |
| **latent memory write (E31)** | each overlapping window is written by a set of addressed latent vectors that read the window *in context* (two arms: a two-way page encoder first, or latents and tokens refining each other with no encoder). Unlike E30's notes, a latent has its own state and width, not a weighted average of token keys/values. |
| **salience wall** | the ceiling on what a blind writer can keep: only tokens it can recognise as important from what it sees locally. In E30 the writer's tokens see 16 tokens back, so only 13 of 32 value letters are recognisable (≈ 26 bits). Higher is better; broken by giving the writer more context. |
| **first-letter accuracy** | is the first answer letter right? The honest score on any exam with several candidate answers: later letters can be copied once the first ones identify the candidate. Chance on DNA exams is 25 %. |
| **parallel chain (pchain)** | four shuffled chains A→B→C→D stored as separate facts; the question gives a start node and asks for the end node. Chance 25 %, but its guessing floor is ~40 % (see link-target guess). |
| **link-target guess** | answering a chain question with the commonest first letter among the targets of *all* links, without picking a chain. Scores 44 / 41 / 39 % first letter on the 2 / 3 / 4-hop parallel chain. Every E33a arm and the dense model sat here (diagnosis 2026-10-04); decoded answers were spread evenly over link targets. |
| **chain-end shortcut** | answering a parallel chain with *any* chain's end node (a node that never starts a link). Scores 1/4 + 3/4 · 1/4 = 43.75 % on the first letter with 4 chains over DNA. Open to models, but none used it. |
| **picked candidate (score)** | for exams with several same-shaped candidates: decode the answer greedily, find the planted candidate nearest to it, and count it right if that is the asked one. A random candidate scores 1 / #candidates (8 / 6 / 5 % on the 2 / 3 / 4-hop chains with overhang) instead of ~40 % on the first letter, and a slightly blurred copy of the right fact still counts. |
| **guessing floor** | the score a model gets without doing the task (e.g. answering with any candidate). Every capability task lists it next to chance; a score is only evidence above it. |
| **hop count in the question** | the chain question says how many links to follow (one hop marker per link after the start node). Without it, and with an overhang, nothing tells the model where to stop, so a 2-hop stage contradicts a 1-hop stage; with it, both can be trained together. |
| **overhang (chain)** | `chain_overhang`: every chain continues past the asked node, so the answer is not a chain end and the chain-end shortcut scores nothing. |
| **key-free exam** | an exam solvable without matching the question's key, e.g. the single-fact lookup (one fact) or look-alikes marked by a different block symbol. It shows the memory can carry and locate a fact, not that it can be addressed by key. |
| **read–think–reread loop (E33a)** | the question side repeats "global read + one local layer" R times with the same weights, so each reread of the memory asks with what the previous one found. The memory itself stays read-only. |
| **prelude / core / answer layer** | the three parts of a looped stack: the prelude runs once (reads the question), the core repeats with tied weights, the answer layer runs after the last loop and formulates the answer. Names from the looped-transformer papers (Huginn). |
| **exit / deep supervision** | during training the answer layer also decodes the state after every loop (an "exit"), and each exit gets its own loss. "Progress" exits predict the next node on the chain; "answer" exits predict the final answer. |
| **hop naming (E33q)** | in training, each loop round must name, through the model's own output layer, the word its hop finds (the teacher, then the place). The student says each intermediate answer to itself before the final one. With it, compose and deduce rose from guessing to 94–99 % at 30M. |
| **read target (E33r)** | in training, each loop round's notebook read is pushed onto the page that holds the next fact of the chain. Tells the student where to look; never used at exam time. |
| **written reasoning (R2)** | the training answers write their chain out ("Pim's teacher is Mari. Mari lives in Corvo. So Corvo."); a rule reads the read target and hop-naming word off that text, so no generator label is used; the written steps are then removed in stages (all → drop the first → none), so at exam time the model answers directly. |
| **order term (E33j)** | a bonus in the notebook read for newer notes among those that match the question about as well as the best one. Gives the notes a sense of "which came last"; needed for latest. |
| **notebook switch-on** | the point in training where a memory model starts reading far facts from its notebook (far lookup jumps from guessing). It happens in some runs and not others at 30M, and only when training asks many far-fact questions. |
| **capability suite (v3)** | the earlier graded exams, levels L0–L6 at 5M–50M, scored on the mean over answer letters. Kept as history; each of its cells maps one-to-one onto a v4 capability-checks task. |
| **frontier level** | the highest capability-suite level at which every level up to it passes (median answer accuracy ≥ 75 % on every gating cell). Higher is better. |
| **uncalibrated (level)** | the candidate missed only cells where the full model also missed on the same run: the exam was not learnable at that budget, so it counts neither for nor against the architecture. |
| **scale-up verdict** | the scorecard's call on more compute: `scale up` (≥ 30M, frontier ≥ L2, a long-reach or reasoning win, no regression with size, speed ≥ 0.5× dense), `promising — fix before scaling`, or `not ready`. |
| **capability checks** | the one leveled series of synthetic learning-capability tasks every new architecture or variant takes, always trained from scratch: C0 Carry, C1 Address, C2 Discriminate, C3 Hold many, C4 Compose, C5 Reason, C6 Aggregate, C7 Language-like; length (read to 128k) and size (5M–50M) are separate dials. Scored on the first answer letter; 75 % passes. Definitions `evaluation/capability_tasks.py`, process `docs/engineering_specs/capability_checks.md`. |
| **length battery (v1)** | the E31b protocol: lookup trained 2k → 8k → 16k, then chains and harder tasks started from the run's own lookup weights, all read up to 128k. Its lookup stages are the C1.lookup-16k curriculum; its chains and hard tasks map as `curriculum-differs`. |
| **champion** | the architecture every variant is compared with; since 2026-10-01 E31 latent memory with one reader entry per latent (`e31_li_m1`). |
| **no-harm rule** | a variant has lost a capability when it scores more than 5 points below the champion on an exam and length where the champion passes (≥ 75 %, first letter, median over seeds). Zero lost is the goal. |
| **capability ledger / board** | the ledger is the committed compact copy of every suite and battery result (`docs/2_Experiments_Registry/results/capability/`); the board is the one generated page that draws them all side by side (`capability_board.html`). |
| **in-run curriculum** | a training schedule inside one from-scratch run (e.g. 2 → 3 → 4 hops, or 2k → 8k → 16k tokens), written in the task definition and identical for every architecture. Starting from another run's checkpoint is not a curriculum and not a capability result. |
| **text capability checks** | the next step after the DNA checks: one from-scratch language model per architecture (30M screen, 100M main), trained on the same simple stories plus generated "world documents" with fact sentences and questions, then asked T1 Quote, T2 Lookup, T3 Keyed, T4 Latest, T5 Compose (T6 Count, T7 Deduce frontier) at 1k → 128k after training at 4k. Spec `docs/engineering_specs/text_capability_checks.md` (proposed). |
| **text capability board** | the one generated page of the text checks: the round plan with each step's state, per-model verdicts (frontier, language vs dense, tokens to pass, reach), the task table, length charts, learning and tuning curves, runs and cost. `analysis/text_board.py`. |
| **evidence-removed control** | the same question with the sentences that answer it replaced by filler. A model doing the task must drop to the guessing floor; if it does not, it found a shortcut and the score is not evidence. |
| **memory loop (E42)** | the reading layer and the local layer after it run four times with the same weights (the read–think–reread loop of E33a on the tree); each pass asks the memory again with what the earlier passes found. |
| **carry; trained carry (E42)** | in the memory loop, every later pass also reads the first 64 tokens each earlier pass opened for the same query. Until E42 a test-time switch (no training; +19 later digits of 56 at 4M on the interim model); "trained" means the same read during training, with the gradient reaching the carried tokens' keys and values, so later passes learn to keep a place found earlier. The choice of places itself stays without gradient. |
| **thinking loop (E42)** | an upper block of layers (8 of 40) run T times with the same weights before the last layers, T drawn from 1–3 each training step, 1–4 at test time. It adds depth without weights and lets decoding trade speed for depth. It does not reread the memory. |
| **reasoning traces** | training documents of the form question → worked reasoning (a long chain of steps, as a reasoning model writes it) → final answer, in plain text. E42 puts them in 15 % of the trunk from the first step. |
| **exact answer (teacher-forced)** | the model's top token is the right one at every answer token including the closing period. Same verdict as greedy generation, in one forward pass. |
| **recipe card** | an architecture's own initialization, optimizer and step-size schedule for the text checks, chosen by the same small tuning budget for every architecture, on development loss only, and frozen before the scored run. |
| **tokens to pass** | how many training tokens a model needed before a text task first passed (≥ 75 %) — the headline trainability number. Lower is better. |
| **reach (text checks)** | the longest document length at which a text task still passes, for a model trained at 4k. |
| **flawed task** | a task with a known shortcut (the shuffled chain without decoy chains, triple-match, majority): kept with its reason, never used as evidence of the capability it is named after. |
| **match label** | how a past result relates to its v4 task: `same`, `settings-differ`, `curriculum-differs`, `not-from-scratch`, `flawed`. Only `same` counts as v4 evidence. |
| **concept coverage** | how many tokens of the book each learned question is asked to summarize (`W/K`). Short coverage means a smaller window and more notes. The default is about 8. |
| **INDEX / MATCH / SELECT / HOPS** | BAPO exam classes: copy a marked span; look up a key; pick fact vs decoy; follow a chain. |
| **information_flow** | recovered bits / prize bits on a packed answer. 1 = full prize; 0 = chance. |
| **prefix AE** | reconstruct each 16-token prefix block from its slot with a weak head — a write loss, not an extra reasoning hop. |
| **hybrid key anchors** | identity raw keys on the *key* tokens plus pooled gist for the rest (BAPO `b` + `a`). |
| **CogitoProbe** | four local synthetic families (`bits`, `bind`, `arith`, `props`) with Hub *names* `ksopyla/cogito-probe-*`. Not on the Hub until approved. Length ladder 1k→32k; `fixed` vs `scaled`. |
| **subexpr / match / eval** | arith tasks: packed internal-node values (primary); Dyck-3 closer index (stack); root scalar (calculator shortcut — not a success metric). |
| **ordered notes / nested dropout** | training trick from Next-Concept Modeling (arXiv 2610.14162): during training a page is sometimes read through only its first k notes, so the first notes learn to hold the gist and later ones add detail — like a progressive JPEG that is already a blurry picture after its first bytes. |
| **coarse-to-fine notebook** | the 2026-10-30 proposed bet: ordered notes first, then notes placed by a learned boundary router (H-Net style: more notes where the facts are, fewer on filler), then (since 4 Nov) a clustered note index. One writer for every compression rate, read coarse-then-fine. |
| **two-agent split (eval only)** | one trained model run as two agents with no retraining (13 Nov): agent A reads the document and keeps the reading layer's memory of it; agent B never sees the document, it reads only its own question plus A's memory. **Full-state handoff** = B also keeps A's short-range caches (the same answers as one agent). **Memory only / cold start** = B's short-range layers start empty at its first word — the case the models were never trained for, and where they fail. **Tail** = B is also given A's caches for its last 16–64 tokens. **Remote read** = B sends its lookups and A answers them from its memory, so the traffic does not grow with the document. Like a colleague who read the book handing you his notebook: with his last half page of working notes you can carry on; with the notebook alone you do not know where he was. `nn/agent_split.py`. |
| **cut row / split training (E37c)** | a training row cut at random points (14 Nov): after a cut the nearby-words (local) layers see only their own side, while the reading layer still reads the whole document. One such row is agent A (before the cut) and agent B (after it) at once. Like a nurse starting mid-shift with only the chart. Switches `par_cut_gap_min` / `par_cut_gap_max`; spec `E37c_two_agent_split_training.md` |
| **cold start** | agent B's first tokens: its local layers have nothing before them, and everything it knows of the document must come from A's memory. Untrained, this costs most of the needle score (43 % against 97 % at 16k) |
| **cut loss** | how much more surprised the model is by the next word right after a cut than at the same place without the cut, by distance from the cut (0-7, 8-31, 32-127, 128+ tokens); lower is better, 0 = the cut costs nothing. Script `scripts/a2a_cut_loss.py` |
| **clustered note index** | step 3 of the coarse-to-fine notebook (4 Nov), after Latent Sparse Attention (arXiv 2610.42147): finished notes are grouped by content into buckets of about eight; a question first scores one centre per bucket, then reads only the notes of the best buckets plus the recent raw text — like checking a library's subject index before pulling books off the shelf. |

---

## Where things are written down

| you want | look in |
|---|---|
| what we are doing now | `docs/1_Strategy_and_Plans/agenda.md` |
| the plan for one experiment, frozen before the run | `docs/experiments_specs/<lifecycle>/<ID>.md` |
| what every run produced | `docs/2_Experiments_Registry/master_experiment_log.md` |
| the story of one run and what it meant | `docs/2_Experiments_Registry/run_reports/` |
| what changed in the code | `CHANGELOG.md` |
