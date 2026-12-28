# The training protocol for our 150M memory models (v4.1, 2026-12-28; v4.0, 2026-12-28; v3.2, 2026-12-26; v3.1 2026-12-26; v3.0 2026-12-25; v2.9 2026-12-25; v2.8 2026-12-25; v2.7 2026-12-24; v2.6 2026-12-24; v2.5 2026-12-23; v2.4 2026-12-22; v2.3 2026-12-19; v2.2 2026-12-18; v2.1 2026-12-09; v2 2026-12-05; v1 2026-11-29)

## The protocol, v4, on one page (2026-12-28)

Every line in force today, with its status (**measured** here, **published** elsewhere, **proposed**) and where its
evidence is. The version notes below and parts 0 – 7 keep the history; the E41 log has every run. v4 adds the read at
length (item 6) and gathers v2.2 – v3.2 into one place; nothing earlier is reversed. v4.1 (same day): the walk of
item 6 holds to 1M and loses its lead at 2M; what that means for items 7 and 10.

**Where the recipe stands.** The interim tree model (141.5M weights, ≈ 66B tokens) with the last stage of item 4:
core 50.1 % (7 tasks, chance ≈ 29; SmolLM2-135M 53.5, Qwen3-0.6B-Base 60.5, Qwen3.5-0.8B-Base 62.5), RULER at 16k
59.7 (Qwen3-0.6B 67.9, Qwen3.5-0.8B 79.0). The gap inside the rivals' windows is short-text skill per weight; past
them the order flips: planted numbers 2M tokens back, later digits right 27 of 28 (half the set; Qwen3.5-0.8B 6 of
56 on all of it).

1. **Trunk** (measured). High-quality short text in rows of 4,096, read normally (the bounded read only from 16k):
   filtered web, code, maths and synthetic question-answer text (Nemotron-CC high-quality and diverse QA, DCLM-edu,
   FineWeb-Edu, Stack-Edu, Nemotron-CC maths; ≈ 30 % synthetic; `m21mix_v5`). At 141.5M weights it pays to ≈ 40B
   tokens and then stops (part 0 H1): more of the same trunk is not the lever. **Proposed for the next trunk:**
   worked reasoning traces at 10 – 20 % from the start (published at 150M, part 2 item 13; ours has none), rewrites
   rather than repeats (item 6 there), long rows chosen by their far dependency after a duplicate filter (item 17).
2. **Cool-down** (measured). 3B tokens in 16k rows and 0.5B in 64k rows with the summary recipe of item 5. Its length
   trades short skill for the long read: 0.35B tokens lifted core 1.5 points, 3.5B lost 0.9 and bought the long read
   (part 0 H6). **Proposed** (N4): a quarter short question-style text in it, as the long-data decay forgets SciQ and
   ARC.
3. **One long stage** (measured). 0.6B tokens in rows of 262,144: natural long documents in three quarters of the
   rows, short high-quality web text packed into the rest, each query block scoring only its own documents'
   summaries (part 0 H3 – H5). Nothing short comes after it (v2.3). Recall rows (stage R) only for a model with no
   such stage.
4. **Last long stage, part J** (measured, v3.2). 600 rows of 128k from the interim model, Muon 3e-4 on the matrices
   and AdamW 2e-5 on the rest, falling to a tenth: 0.75 natural long documents, a tenth cold-item rows (facts in
   public-domain books, long identifiers, asked again inside the document), a twentieth film plots with questions
   people wrote, a tenth worked maths solutions. Against the control: RULER 16k 48.8 → 59.7, core 47.9 → 50.1, the
   far read and the 64k documents unchanged (part 0 J).
5. **How the summaries are trained** (measured). Every weight trains; two fifths of the long rows are read through
   the summaries alone, exactly as the tests read them (every level, the test's width, no token opened; part 0 B1 –
   B2); natural documents, not synthetic retrieval puzzles, in those rows (B3). Read at **4 tokens a summary** in
   the long stages, a setting of the read: trained at 8 and switched, or trained at 4, within 0.003 (N10, v2.5). Data
   does not change what a summary holds: no row kind moved the summaries' share at 64k
   off 57 – 58.5 % (part 0 J, "Open").
6. **The read at length** (measured at test time, new in v4; E41 log 27 – 28 December). Past ≈ 256k the summaries'
   job is the routing: which parts of the tree a query opens. **Walk down the tree, scoring each candidate node by
   the summed estimates of its grandchildren, with the heads pooled by their share of the mass, and drop the scan of
   every concept.** On held-out texts it beats the released scanned read by 0.010 nats a token at 256k – 512k (12 of
   12 texts) and 0.030 at 512k – 1M (3 texts), within 0.001 of the exact ranking; it finds more planted numbers, 7 of
   8 against 4 at 512k and 6 against 2 at 1M; near (32k) the scan still adds 0.001 – 0.003. Beside it the reading
   layer's log-length scale (queries × max(1, log N / log 64k) up to 256k, log 256k past it) and the carry past the
   training length (part 0 F, G1). As built the walk was 3.6 – 5.3× slower than the scanned read; with the same
   choices made faster on 28 December it reads a 512k text in 210 s against the release's 105 s (2×). It still
   scores every concept for every query, so its cost grows with the square of the length; the design that would make
   it ≈ 15× cheaper than the scan at 10M is not built (E41 log, the walk's cost). That design needs no whole-text
   total: each head's share taken over a query's candidates only reads as well (0.002 better at 256k – 512k, 12
   texts, 28 December), so it keeps the choices measured here. A first build of it (scoring only each level's
   candidates, test time, 28 December) makes the same choices and costs what the table does to 1M (206 s at 512k,
   647 s against 695 s at 1M), but words that share one product follow different branches as the text grows, so its
   cost a word still grows. Scored per branch instead (each candidate with its siblings under its parent, for the
   queries that hold them) a word pays for its own branches only: the same choices, 1M in 527 s at 7.3 GB against
   695 s at 18.1 GB, a cost a word that should hold to 10M. **At 2M the walk loses its lead** (v4.1, E41 log 28
   December 17:56 – 21:17 UTC): planted numbers, later digits right 24 of 56 against the release's 40 (one whole
   number of 8 each), at 1.6× the release's time a row. Not the heads' share (at 1M the candidates' share costs 2
   digits: 51 of 56 against 53); the length. The walk keeps 64 nodes a level: to 1M every level-5 node (≈ 4k concepts,
   ≈ 16k tokens) is followed and the first cut is among level-4 nodes; at 2M the walk must also drop 48 of ≈ 112
   level-5 nodes, where one planted number is a small part of a node's mass. Following levels 5 and 6 in full bought
   nothing on the first two texts (4 digits of 14 against 5; the release 12) at 3.6× the time: it only moves the cut
   to level 4, which then keeps 64 of ≈ 1,000 nodes. The release loses less because its scan opens tokens from the
   best concepts of the whole row, past the walk. So the walk is the better read to 1M; at 2M the release is, until a
   trace of the level at which each missed number leaves the walk (queued, `e41_needle_why.py --walk`) says which cut
   to fix. Adopting the walk in a released read is the author's call.
7. **Training with the walk** (proposed, ready, the author's call). Item 4's recipe with the scan off and the walk of
   item 6 in training (`claude/tree-route-heads`, `Cache/ops/walk_ft.sh`; smokes 2026-12-28): 45 s a step against 28
   s with the walk off and 33 s for item 4 as released, so ≈ 7.5 h on one home card (11.5 h before the speed-up).
   Marks: ≥ 0.015 nats a token better than today's walk at 256k – 512k, no more than 0.003 worse near. Its rows
   (128k) never make the walk cut among coarse nodes: at 128k every level-4 node is followed and the first cut is at
   level 3, while at 2M the cuts start at level 5. So it can teach the cuts that hold to 1M, not the coarse cuts that
   fail at 2M (v4.1); a recipe for those waits on the trace of item 6.
8. **How every recipe is judged** (the same harness for every model). Core (7 tasks, lm-eval); RULER at 16k (13 tasks,
   paired by prompt; the one long ID flips between seeds, so judge the other twelve); the 64k documents read
   normally and through the summaries alone; held-out real texts at 512k – 1M (12 and 3 texts, paired by text,
   nats a token by distance); planted numbers at 512k / 1M / 2M on repeat-free filler; held-out cold items and plot
   questions. Two trained models compared past 256k need ≥ 0.015 nats a token or two seeds. Never train on SQuAD,
   HotpotQA, TriviaQA, BoolQ or MuSiQue, nor on any test's template.
9. **Tried and not taken** (measured): writer-only training, the normal read as the summaries' teacher, a wider
   writer, a falling summaries-only share, weighting hard words, a pull to the start model (part 0 B2); state rows
   (G4); woven rows, report summaries, chains of names, near restatements, selected rows on part J (part 0 J); stage
   R after a 256k stage and short text after the long stage (v2.3); a learned routing key per concept (F, R1) and a
   recalibrated node estimate (E41 log 27 December 18:44 UTC).
10. **Open, in order of the prize.** (a) Training with the walk (item 7). (b) What a summary holds, the one content
    lever left: smaller summaries (2 tokens: 0.003 better at 256k – 512k, 0.002 worse at 512k – 1M), a value
    correction, several keys a node, groups by keys and values (only a run trained on them can judge them): each a
    change to the summary, the author's call. (c) The walk past 1M: the level where it loses planted numbers at 2M (trace queued), then a cut that holds
    to 10M — a width or a node score by node size, or training rows whose walk meets coarse cuts — cheap enough for
    4M – 10M reads and for training.
    (d) The next trunk with reasoning traces (item 1), for short-text skill per weight. (e) The same recipe on our
    other memory models (part 0 D): the summary-size lever already carries to the concept memory (18 → 37 → 68 % of
    the far gain at 8 → 4 → 2 tokens, nothing trained).

> **v3.2 (2026-12-26): part J takes a tenth worked maths solutions (N22), the plain rows at 0.75.** Against N20 at the
> same seed: RULER 16k 59.7, +2.5 [+1.0, +4.0] on the twelve tasks without the coin-flip long ID (frequent words
> 36 → 52, multiquery +5, common words +3; the same tasks rose with a fifth, N7), the 64k documents +0.0010 against the
> control, core 50.1, the far read, passages, cold items and plots within their marks. The summaries' share on held-out
> solutions 62 → 69 % is a ratio: the full read's gain falls and the summaries carry the same (0.152 against 0.153 nats
> a token). Selected rows on part J (N21) are not kept: +0.8 [−0.5, +2.0] on the twelve, the 64k documents +0.0025.
> Open: no row kind on this page has made the summaries carry more (share at 64k 57 – 58.5 %, RULER through the
> summaries 8.0 – 9.5 in N19 – N22).

> **v3.1 (2026-12-26): part J takes N20's shares, plot rows at a twentieth; both of N19's costs are gone.** N20
> (cold items a tenth, plots a twentieth, plain rows 0.85) against the control: the 64k documents +0.0002 nats a token
> (N19 +0.0022), frequent words 36.0 (N19 23.7, the control 38.0); RULER 16k 56.7 (+7.9 and +6.6 against the two
> control seeds), SQuAD 29 against 18, HotpotQA 21 against 14, held-out plot questions from far 26.5 % (12.8), held-out
> cold items 83 – 86 %, core 50.2 against 47.9, the far read unchanged. Chains of names on N14's rows (N15) are not
> kept: first name right on held-out chains 21 → 68 %, the whole list 0 → 13 %, RULER's name chain unmoved (1.8). Rows
> chosen by their far dependency (N9) hold at matched seeds (+2.5 and +1.9). Next: each kept lever on part J's rows
> (N21 selected rows, not kept at 2026-12-26 21:48 UTC: +0.8 on the twelve tasks, the 64k documents +0.0025; N22 worked
> solutions at a tenth).

> **v3.0 (2026-12-25): the last long stage is N14's cold items and N16's film plots together, on one page (part J).**
> N19 (a tenth of the long rows each) keeps both gains: RULER 16k 57.2 against the control's 48.8 and 50.1 (two
> seeds; +8.4 and +7.1 paired), SQuAD 33 against 18, HotpotQA 25 against 14, long IDs looked up by long IDs 27
> against 9 and 5; held-out cold items 81 – 87 % whole right, held-out plot questions 29 % from far; core 50.2
> against 47.9 (SciQ 85 against 71); the far read to 2M unchanged. Its costs: the frequent-words task 24 against 38,
> and plain long documents 0.002 nats a token worse at 64k, just over that bar (0.0022 against 0.002), real and seven
> times the two control seeds' spread. **A correction:** the control's second seed copies the one long ID 59 times
> in 100 against its first seed's 28, so that task is a coin flip between seeds; N14's "28 → 63" there is +4 against
> the second seed, while its RULER gain holds (+5.5 [+4.2, +7.0]). Row kinds are judged on the paired mean and the
> other twelve tasks, not on the one long ID.
>
> **v2.9 (2026-12-25): long identifiers and near restatements in the recall rows, both screened; the last stage is
> unchanged.** N12 (a tenth of the long rows as recall rows with long identifiers as values and keys) lifts RULER
> 16k 48.8 → 53.1 (+4.3 paired [+2.7, +6.0]) with no harm, but neither long-ID task passes its mark (the one long
> ID 28 → 32, keyed 9 → 13): the gain is the recall form in the long stage (lists, keys, SQuAD, common words). On
> held-out rows of its own kinds long values rise 66.5 → 84.9 % whole in our wording, and RULER's wording does not
> follow. N13 (N12's rows with three quarters of the facts restated 256 – 16k tokens later) learns the
> restatements (in prose: register entries 25 → 44 %, keyed 69 → 77, long values 81 → 92 against N12) and gives
> RULER nothing beyond N12 (−0.3 [−1.4, +0.6]); N14's cold items stay above both (+2.5 and +2.9). So the question
> and its back-reference were what RULER's long ID lacked, not the value's length or the distance. N14's rows,
> which hold N12's kinds, stay the last stage's recall rows; N19 (with N16's plots) is training.
>
> **v2.8 (2026-12-25): summaries people wrote do not join the last stage; the composed screen is queued.** N17 (a
> quarter of the long rows as GAO reports, each followed by the summary its authors wrote) raised what the summaries
> carry of held-out reports from 49 to 60 % of the far past's worth (69 → 77 % at 4 tokens a summary), but the far
> past's worth itself fell, another agency's reports moved 2 points, plain text did not move (the 64k documents
> 56.7 → 57.5 %, RULER through the summaries 7.7 → 7.3), and plain text paid (64k documents +0.006 nats a token,
> core −0.6). The summary's size stays the one lever found for what the summaries carry. N19 (N14's cold items and
> N16's film plots, a tenth each) runs on card 2 after N13; its marks are in the E41 log.
>
> **v2.7 (2026-12-24): film plots with questions people wrote join the cold items in the last stage.** N16 (a
> tenth of the long rows as DuoRC film plots under their titles, two to four of a plot's human questions asked cold
> between later plots or at the row's end) lifts RULER's SQuAD at 16k 18.1 → 30.4 and HotpotQA 14 → 27; on
> held-out plots it answers 29.5 % of questions from far against 12.8, 33 % straight after the plot against 21
> (Qwen3-0.6B 39.6), and it copies a swapped-in answer twice as often (20 → 43 %): it reads the passage. Core rises
> 2.8 points (SciQ 71 → 86), the far read and the 64k documents tie. The one long ID falls 28 → 15 (more replies
> open with the question's words), which N14's rows fix: a screen of both together is owed before the recipe is
> rewritten.
>
> **v2.6 (2026-12-24): cold items in three forms take the recall rows' place in the last stage.** N14 (a tenth of
> the long rows with long identifiers asked once more inside the document, as a statement to complete, our quiz
> form or a question with its answer line, half with a back-reference in our own words) lifts RULER 16k by 6.9
> points over the control, paired [+5.5, +8.4]: the one long ID 28 → 63 of 100 (replies that open with the
> question's words 69 → 31; *v3.0: the control's second seed scores 59 there, so this one is seed spread*), keyed long IDs 9 → 22, every retrieval task with a value to copy 5 – 10 points;
> held-out cold items 61 → 83 % whole right, registers 10 → 47. Nothing is harmed (core +0.25, the far read 28 /
> 27 / 26 against 28 / 26 / 26 later digits at 512k / 1M / 2M, the 64k documents a tie leaning better). The two
> passage tasks and the name chain do not move (N16 and N15 are their screens; N15 is queued on N14's rows). The
> long stages and the 0.5B model read 4 tokens a summary (section 3; grouping by key similarity is kept, consecutive
> spans halve the summaries' share).
>
> **v2.5 (2026-12-23): the summary's size is a setting of the read, not something to train; the summaries are
> judged past 128k; and over half of the RULER gap to Qwen3.5-0.8B is identifiers our rows never had.** (1) N10,
> the control trained at 4 tokens a summary, adds 0.0026 nats to the summaries-only read and 0.0020 to the normal
> read at 64k over the same weights switched at test time (share 75.2 % against 74.7 %; kill under 0.002, pass at
> 0.010), with nothing harmed (core −0.19, RULER 16k −0.8, far read 27 / 26 / 26 later digits against 28 / 26 /
> 26): between its marks at the kill line. A stage is trained at the size it will be read at because that is
> free, not for a gain; on held-out worked solutions the switch alone lifts the summaries' share 63 → 81 %. (2) By
> distance into a document the summaries' own part of the far gain grows 3 → 35 % by 64k – 128k while the 512
> opened tokens alone fall 97 → 65 %: the 64k test every screen used is where the summaries matter least. A test
> on held-out natural texts of 256k – 1M tokens (LongBench v2's prose, read window by window) is built and runs
> on the night of 23 December (part I, item 5). (3) Task by task, 56 % of the RULER gap to Qwen3.5-0.8B at 16k
> and 64 % at 64k are three tasks: copying one long ID, looking long IDs up by long IDs, and a chain of names.
> The replies do not begin the long value (73 of 100 hold no ID; the value itself is held), and no training row
> has a value longer than 10 characters or a fact keyed by a code. N12 tries the data fix: a tenth of the long
> rows as recall rows with long identifiers as values and keys (part I, item 6). *Done (v2.9): RULER +4.3,
> neither long-ID task fixed.* (4) Rows woven from four
> look-alike documents (N11, training) ask the start model for less far context than natural rows, 0.6 – 0.8
> times, so the weave to try next keeps each thread's own past. (5) The size lever carries to our other
> model with summaries: the released concept memory's summaries hold 18 → 37 → 68 % of the far gain at 8 → 4 → 2
> tokens a summary with nothing trained (part F). (6) Read against their prompts, the low RULER tasks are answered
> from the wrong place, and a long ID a few hundred tokens before the question is never begun; our recall rows
> hold 0.3 % of their facts that near. N13 restates three quarters of a row's facts 256 – 16k tokens later
> (section 7, part I's table). *Done (v2.9): learned, nothing on RULER beyond N12.*
> (7) RULER's one long ID is decided at the reply's first token: 69 of the control's 100 replies open with the
> question's own words and none of them holds the ID, 25 open with the fact's colon and all are right. The
> answer line's wording decides it (the fact's own sentence is continued 97 % of the time, RULER's line 45 –
> 81 %), not the distance, the value's length or the summary's size, and the stage that replays short web text
> doubled the wrong openings (38 → 69). N14 asks cold inside the document in three forms, half with a
> back-reference in the answer line; it runs first (section 7, part I's table).
> (8) RULER's two reading-comprehension tasks (18 and 14 against Qwen3.5-0.8B's 54 and 37) are not answered
> from memory (3 % with no passage) and are half read when the passage stands alone (52 %); 15k tokens of other
> passages in front cost 12 points and the distance another 19; a fact swapped in the passage is copied one
> time in five. No row of ours asks a person's question about natural text. N16 adds plot rows (DuoRC film
> plots with human questions, asked cold and at the row's end); the control answers 13 % of their held-out
> questions from far and 21 % with the plot right there (SmolLM2-135M 18, Qwen3-0.6B 40). N15 adds chains of
> names to N14's rows (the control resolves 0 of 95 held-out chains). With 4-token summaries 256 opened tokens
> read as well as 512 at 8 tokens (+0.0006 nats).
> (9) Woven rows (N11) are dropped: RULER 16k +0.7 [−0.7, +2.1], the summaries' share unchanged (57.0 %). The
> next data idea is text that is about its whole far past: a summary its authors wrote after a long report. On
> held-out GAO reports the control predicts the summary 0.91 nats a token better with the report in its far
> past (the 64k documents: 0.27), a swapped report gives nothing, and the summaries alone carry 60 % of the
> gain with one report in the read, 49 % with ten in a row (69 % at 4 tokens a summary). N17 puts such rows
> in a quarter of the long rows (1,662 reports; a third of the summaries written after the next report and
> named by title; at a tenth the summaries would be 0.5 % of what is read) and runs after N14. *Not kept
> (2026-12-25): v2.8.*
> The reading level on RULER's passages was set by the trunk (57 % with the passage alone at the cooled 50B, 52
> after both long stages); the long ID's lost openings are the 256k stage's own, with or without the replay.
> (10) What the summaries miss on a report's summary is ordinary content words (65 % of the unrecovered loss),
> not numbers and names (11 %); at 4 tokens a summary every kind rises alike (48 → 68 %). On the 64k
> documents the summaries alone carry 57 / 74 / 86 % of the far gain at 8 / 4 / 2 tokens with nothing trained.
> The 256k stage raised what they carry of a report from 36 to 50 %; the 128k stages added nothing.
> The words they miss are the report's own rare words: 39 % of the far gain carried on a word the report uses
> once, 61 % on one it uses 20 times or more; the far past is worth twice as much on the rare ones.
> (11) Read-back probes (nothing trained): a summary is the mean of 8 token values, 64 numbers; one summary
> names 52 – 60 % of its tokens but 5 – 15 % of the rare ones; the four groupings a token is in name it among
> the first 8 choices 88 % of the time (rare 51), the opened token's values 99.9 % (rare 98). A random code of
> the same width names 69 % of a group's tokens (rare 16, content words 49.5; the model's values 60.5 / 14.5 /
> 41); 128 numbers 78 %, 256 numbers 82 %. A learned gate on the mean moves content words 42 → 47.5. So at
> 8 tokens to 64 numbers the mean is the limit (40 – 50 % of content words whatever the code): training-side
> levers at this form are worth single points, and the levers are the form: the size (4 tokens a summary,
> nothing trained, twice the entries) and the width (a trained read). A read-back loss (N18) is not built.
>
> **v2.4 (2026-12-22): the summary's size, not the data or the objective, sets what the summaries carry.** Three
> screens on the interim model (600 rows of 128k each, a home card). Worked solutions as a fifth of the rows raise
> the summaries' share on held-out solutions 63 → 68 %: kept as 10 % of the next long stage (N7). Rows chosen by how
> much their far past matters move retrieval in a dose-response (RULER 16k +2.5 points over random rows, −2.0 for
> the least dependent) and leave the summaries where they were: selection is a retrieval lever (N9; a second seed
> of the selected rows repeats it, +3.2 points, the control's second seed still owed). And with nothing trained,
> 16 → 8 → 4 → 2 → 1 tokens a summary carry 35 → 57 → 74 → 85 → 91 % of the far gain on the 64k documents, while
> reading two or four times as many 8-token summaries adds one point, groups at their natural sizes instead of
> equal ones add two, and exact outliers cost four (section 3). So the recipe's next change is the leaf size, and
> nothing else about the leaf: 4 tokens a summary keep their 74 % with the read at the trained size (16 nodes a
> block), which is the setting the training run uses (N10; its result is in v2.5 above; marks in the
> E41 log, 2026-12-22 10:00 and 14:52 UTC). What the summaries carry is gist, not facts to look up: asked through
> the summaries alone, RULER 16k is 8 / 13 / 44 points at 8 / 4 / 1 tokens a summary against 49 with the normal
> read (22:08 UTC), so exact lookups stay the opened tokens' job.
>
> **v2.3 (2026-12-19), with the polish result (09:48 UTC): nothing short comes after the long stage.** A 50M-token
> pass of short text in 16k rows after the 256k stage gave core +0.1 and took away most of the long read (128k +0.10,
> the summaries' share 55 % → below zero; part 4, Stage 4, "Polish caution").
>
> **v2.3 (2026-12-19): stage R is dropped after a 256k stage.** On the 50B with the 256k stage, the far read is
> already 56 / 50 / 50 later digits of 56 at 512k / 1M / 2M; stage R and its 60 % blend give 55 / 46 / 45, 1.5
> LAMBADA points and ≈ 0.003 of the summaries-only read (part H7, N1). It stays for a model with no 256k stage of
> natural documents, where it was measured to help (published 12.2B: 52 / 40 / 42 → 56 / 55 / 51).
>
> **v2.2 in one paragraph (2026-12-18; part H has the evidence).** Base: a trunk of high-quality short text in rows of
> 4,096 pays to about 40B tokens at 141.5M weights and then stops (more trunk is not the lever). Decay: 3B tokens at
> 16k rows and 0.5B at 64k with the summary recipe (two fifths of the rows read through the summaries alone); a
> quarter short question-style text in it is the next change to test (the long-data decay forgets SciQ / ARC).
> Long stage: **one** stage of 0.6B tokens in rows of 262,144, natural long documents in three quarters of the rows
> and short high-quality web text packed into the other quarter, two fifths summaries-only, each query block scoring
> only its own documents' summaries. Then stage R (160 recall rows of 256k) and a 60 % blend back. At test time the
> log-length scale and the carry past the training length. The summaries' share of the far past follows the last
> stage's recipe, so whatever comes last must keep the summaries-only rows.

The recipe we train our long-memory models with: stages, data, objectives and the order of experiments that
decides each open choice. Written for the tree concept model (E41) first, then for our other 150M models
(concept memory, topic index, catalogue) to check whether it helps them too.

Status keys: **measured** (our runs), **published** (others' evidence, linked), **proposed** (not yet tested here).

Sources: three research notes made for this page on 2026-11-29 (SOTA training recipes; how others make summaries
carry content; open data and creative uses), our E37f / E39 / E41 records in `docs/experiments_specs/`, and
NCM (arXiv 2610.14162). Every external number below has its link.

---

## 0. The protocol, v2, on one page (2026-12-05)

Numbers are against run 8 on the release documents at 64k (nats per token on the last 4,096; summaries-only read /
normal read; lower is better); one run of a recipe moves each read about 0.001 by chance (second seeds). The rest of
this page and the E41 log hold the evidence behind every line.

**A. Language base (stages 1–3).** Pre-train on high-quality filtered web, code, math and synthetic question-answer
and textbook text (Nemotron-CC high-quality and diverse QA, DCLM-edu, FineWeb-Edu, Stack-Edu, Nemotron-CC math and
specialised sets; about 30 % synthetic), rows of 4,096, then 16k and 64k stages. **Measured** gap: our 11.5B tokens
against SmolLM2-135M's 2T is 8 points on the core tasks at the same size; summary training cannot close it (the
release suite: short tasks level). Continued pre-training on 100B new tokens of this mix is running (stage C1).
**Read 4k rows as normal; the bounded top-down read only from 16k.** At 4k a row holds a few hundred concepts, so a
bounded read buys nothing: on the soup's weights it had the same loss (to 0.0006) at half the speed or less, and the
gap grows with the rows a card holds (the first C1 launch: 31.5k tokens/s on four L40S against 100–120k for the base
read; 2026-12-05). Throughput figures in our trainer logs are the whole node's, not one card's.

**B. The summary stage (stage S) — the change that matters, all measured at 128k rows on a home card.**
1. **Read the summaries in training the way the tests read them** (every level, the test's follow count, no token
   opened). Every trial before this fix failed; every one after it worked.
2. **Train every weight; read two fifths of the rows through the summaries alone.** One fifth −0.016 / +0.001, two
   fifths −0.023 / +0.003, three fifths −0.029 / +0.006 (and lookups fall, 0.28 against 0.36). Writer-only training,
   a teacher (the normal read as target), a wider writer, a falling share, weighting the hard words and a pull toward
   the starting model all failed or changed nothing.
3. **Train on long documents a notebook can hold, not on synthetic retrieval puzzles.** Random keys and values cannot
   be summarised, so on summaries-only rows they only teach guessing: natural documents beat the synthetic-heavy mix
   on both reads (−0.0031 / −0.0022, intervals clear of zero) and lookups held. **Best pool: single long documents
   (books, government documents, open-access books) 80 %, varied sources (PDFs, code, arXiv) 20 %**: single
   documents alone gain more on their own kinds but lose on arXiv and on copying long IDs; the 20 % keeps coverage.
4. **Train longer — the gain has not stopped.** Natural rows of 128k, 360 → 540 → 720 → 879 (half the 1,758-row
   pool): −0.032 → −0.038 → −0.041 → −0.044, the normal cost falling as training lengthens; on the mixed pool 879 →
   1,500 rows (a third of its 4,562): −0.045 / +0.000 → −0.054 / −0.0013. **Row counts are true counts** (corrected
   2026-12-05): the home launcher counts its step argument in 65,536-token units, so every 128k-row screen read half
   the rows its name says (`e2e_mixdocs40_3000` = 1,500 rows, 196.6M tokens). Two thirds of the mixed pool is unread.
5. **Two runs in different orders, averaged (a soup).** On both reads better than either run (1,500-row runs:
   normal −0.0034, summaries-only −0.0038 against the first run, on 93–96 % of documents); runs in one order
   cancel little.
6. **Blend back toward the starting model only while the normal read costs something.** A blend of 70–85 % keeps most
   of the gain for a fraction of the cost (WiSE-FT's form; the start sits at the normal read's minimum, so leaving it
   costs second order); once the trained model is no worse on the normal read, use the plain soup.
   **Result: the plain soup of two 1,500-row mixed runs (0.39B tokens of summary training in all; the published model,
   12.2B tokens), −0.058 / −0.0047 at 64k and −0.062 / −0.0079 at 128k; the summaries alone recover 35 % of the far
   past's worth (run 8 17 %).**

**C. Length to 2M and beyond (stages C2–C3, prepared).** After the language stages: 0.6B tokens in rows of 262,144
with two fifths summaries-only on natural documents (60 % single documents, 40 % varied; `m21mix_xl1_nat`), then stage
S at home (B above) and the plain soup or the blend. Tested to 2M tokens by planted numbers read window by window
(1M today: 4 of 8 for run 8 and the 85 % soup, 2 of 8 for the published model, too few texts to rank; to 512k
all three are level, the published model saying the whole number most often). Nothing trains past 256k rows yet, and
at 1M the rest of the number is right only a quarter of the time: one digit in seven routes wrong at every depth.
Eight times the candidates for the member-token re-rank (4096 instead of 512) read the same 1M texts the same (2 of 8,
2026-12-06), so the limit is not how many places a query considers. **Diagnosis (2026-12-06), in two looks.** First:
a missed later digit at 1M has its own token ranked about 9th of the row's million by its key, while its concept
ranks about 7,400th by its summary (the mean of ~8 member keys hides the one member the query wants); finer groups
(4 tokens: 44 of 56 later digits against 44) and a trained routing key (44) leave 1M unchanged. Second (part F): a
perfect choice of concepts reads 512k better (55 of 56 from 52) and 1M not at all (45); every missed digit's token is
then opened and gets a flat share of the attention (the largest 0.09, against 0.65 when right). **So up to about
twice the training length the summaries' choice decides; past it, the reader's sharpness.** The reading layer's
queries × max(1, log N / log 256k), no training, lifts every far length (R2 in part F). **On repeat-free filler
(measured 2026-12-06 21:27 UTC; 13.4M distinct tokens), later digits of 56 without → with it: 512k 46 → 52, 1M
29 → 40, 2M 15 → 42; whole numbers 3 → 5, 1 → 3, 0 → 1 of 8.** The earlier far filler (430k distinct tokens,
repeated) had flattered 1M and 2M (50 and 55 with the scale, 6 of 8 whole numbers at 2M); 512k stood. So the scale is
a real gain, larger on clean text, but **the 2M goal is not met**: the digits are mostly there (75 %), the whole
number rarely. **Measured 2026-12-07: 4M and 10M on the clean filler** (the published model, the scale on): 4M later
digits 24 of 56 (43 %, whole numbers 0 of 8); 10M 20 of 28 (71 %, 1 of 4), fading with distance (9.2M back 2 of 7, 1.3M
6 of 7); a 10M read fits one 48 GB card (40 GB) at 5.6 h a text.

**Stage R — recall rows at 256k after stage S (measured 2026-12-07; the far-read lever).** 160 rows of `recall_256k`
(several public-domain books joined into one 256k text, 24–56 planted facts, lists and multi-key questions at the end;
`scripts/build_reasoning_rows.py`), read normally, every weight, Muon 3e-4 / AdamW 2e-5 decaying, 41.9M tokens, one
L40S for 4 h (≈ $15), from the published model: clean-filler later digits of 56 at 512k / 1M / 2M **55 / 55 / 50**
(published 52 / 40 / 42; Qwen3.5-0.8B-Base 31 / 15 / 6), whole numbers 6 / 5 / 2 of 8. Language: the release
documents' normal read +0.0008 bits per byte at 64k, level at 128k; seven core tasks 45.36 % (45.27). **Rows of 512k
add nothing** (80 rows, same tokens: 54 / 52 / 50, a 96 GB card, a little more language cost): the gain is the recall
data, not the row length, so the 512k stage is dropped. The cost: the summaries-only read +0.0037 at 64k (the
summaries' share of the far past 35 % → 31 %), as the recall rows train the read where the answer is opened.
**Then blend 60 % toward the model before stage R (measured 2026-12-07): the far read stays, most of the cost goes.**
The published model + 0.6 × the mean update of the 256k and 512k arms: later digits 56 / 55 / 51 of 56 at 512k / 1M /
2M (the 256k arm 55 / 55 / 50), whole numbers 6 / 5 / 3 of 8; the summaries-only read +0.0015 at 64k and +0.0003 at
128k (the arm +0.0037 / +0.0028), the normal read +0.0001 / −0.0005. The full average of the two arms keeps the far
read but not the summaries (+0.0029). This is B6's rule again: the far-read gain lies along the update, the drift
shrinks with it. At 4M the blend reads 35 of 56 later digits (the recall model 38, published 24); inside 256k the
rest of the number 28 of 32 (published 29); seven core tasks 45.40 % (45.27), LAMBADA 30.78 % (31.30). Its one loss:
whole numbers at 256k 26 → 21 of 32, as the answer more often starts with " the" (10 of 32 against 6). The rows
cannot simply be asked in the test's wording: the builder bans it ("special magic", "magic number": no training on
the test's template), and half of their asked items already answer right after "is". The fair measure is RULER's
own (generate the answer, look for the number in it), for every model alike. **Stage R does not reach 10M**
(the recall model 19 of 28 later digits, the published model 20, text by text the same): the misses there sit 6.6M
and 9.2M tokens back, past where 256k rows teach the choice. **Nor does a sharper read** (the scale's reference 64k
instead of 256k, ×1.46 at 10M): 7 of 14 later digits on those two texts, exactly as before, while at 1M the same
lever recovered most misses. So 10M fails differently from 1M; a diagnostic of which places the read opens at 10M
decides between the choice (part C's upper levels, R3, or a wider choice at test time) and the read. The full 300
recall rows are being measured. (Part B's rule against synthetic retrieval data holds for the summaries-only
rows; here the facts sit inside natural books and are read normally.)

**The test-time scale's reference is the reader's learned length (measured 2026-12-07).** Inside 256k the published
model trailed Qwen3.5 (the rest of the number at 256k 26 of 32 against 31); queries × max(1, log N / log 64k) at test
time lifts 256k to 29 (later digits 213 → 219 of 224, whole numbers 22 → 26); a flat ×1.1 does less and costs 64k.
The model learned to read mostly on 64k rows, so 64k is its reference even though its last rows were 256k. The recall
model repeats it (256k later digits 211 → 219 of 224). **Past the window the reference stays at the longest row
(256k)**: the 64k reference there (×1.25 at 1M, ×1.31 at 2M) gains 3 later digits of 168 but loses 5 first digits of
24 and 2 whole numbers (recall model, clean filler, 2026-12-07). So: ×max(1, log N / log 64k) up to 256k, ×max(1,
log N / log 256k) past it; one function of N that does both is untested.

**F. Training the choice: the summaries' second job (2026-12-06, in progress).** A summary does two jobs: it is read
as an entry (stage S trains that), and it ranks its concept for opening (nothing trains that: the choice is discrete,
so the next-word loss never reaches it). The measured target is the exact member mass — the log-sum-exp of the
members' own scores for the query — and the published recipes for trained selectors all distil it: RecSA (a pooled
key per subtree, KL to the dense teacher's subtree mass, 32k → 1M), DeepSeek-V3.2's indexer (KL to the main
attention, its input detached), Focused Transformer and GCA/HSA (the choice score in the forward pass, distractors
from other rows). Our steps, each with its marks in the E41 log:
1. **R1 — fit a routing key on the frozen model** (`nn/concept_router.py`, `scripts/e41_train_router.py`, branch
   `tree-summary`): a 25k-number pooler per reading layer, zero at start, KL to the frozen model's own exact member
   mass on sampled queries; the model is untouched, so the cost is one forward per row and rows can be as long as a
   forward fits (1M on one 48 GB card). **Ceiling (measured 2026-12-06)**: the same texts read with the choice
   perfect summaries would make (concepts ranked by their best member's own score): 512k later digits 55 of 56
   (checkpoint 52), the rest of the number 7 of 8 (6); **1M 45 of 56 (45), unchanged**. So a trained choice can win
   up to about twice the longest training row; at four times, every missed digit's token is opened and the reader
   gives it a fifth of the attention it gives a digit it copies. **Run r1 (measured): the 25k-number key fitted on
   600 rows cut the KL by 44 % and read the battery exactly as the checkpoint (512k 52, 1M 44 of 56)**: one static
   key per concept does not reach the planted digits' concepts. Parked as a 512k lever; it returns for the tree's
   upper levels (R3).
2. **R2 — the reader under crowding (the 1M lever, by the ceiling).** Past the training length the opened set holds
   harder distractors (the best 512 of a million tokens score higher than the best 512 of 256k) and more summary
   entries, so a reader trained at 256k spreads its attention. Three published remedies, each a config or small
   change here: a log-length scale of the read's logits (SSMax, learned s; `global_logit_scale "log"` exists),
   distractor tokens from other rows added to the opened set in training (Focused Transformer: 16–64× past the
   training length), and rows longer than 256k (memory-bound on 48 GB cards). Joint with the language loss on every
   weight and the routing KL on the pooler (DeepSeek's second stage: sparse training after the indexer warm-up).
   **Measured at test time (2026-12-06): the reading layer's queries ×1.1 read 512k whole (56 of 56 later digits,
   8 of 8 numbers) and 1M at 50 of 56 (from 44; numbers 5 of 8 from 2); ×1.25 the same at 1M (51).** A missed digit's
   attention is flat (the copying head's largest share 0.09, against 0.65 when right) with no look-alike taking it,
   so the read lacks margin, which a length scale restores. **Protocol (decided by the sharpness screen,
   2026-12-06 21:35 UTC): no trained scale; every model reads past its longest training row with the fixed form**
   queries × max(1, log N / log REF), REF = that row length (×1.11 at 1M, ×1.17 at 2M for 256k). The screen trained
   `global_logit_scale "log_floor"` (references 64k and 16k, s learned) against two controls, 160 rows of 256k each
   from the published model: same held-out loss, and at 1M later digits 48 and 45 of 56 against 50 / 50 for the
   controls and 51 for a control with the fixed form; nothing worse inside 256k. The same screen showed that 160 more
   summary-stage rows of 256k alone lift 1M from 44 to 50: **longer rows, not a trained scale, are the next 1M+
   lever.** **The 2M
   check of the test-time form (measured 2026-12-06): later digits at 2M 55 of 56 (30 without), whole numbers 6 of 8
   (1); over 512k + 1M + 2M, 13 of 24 whole numbers against 5; the cost, 3 of 24 answers starting with the format
   token ":".** That filler repeated; on repeat-free filler the same form reads 2M at 42 of 56 (15 without), whole
   numbers 1 of 8 (0), and 1M at 40 (29) (2026-12-06 21:27 UTC; part C).
3. **R3 — every level of the tree**: the same KL for the upper nodes (a node's teacher is the log-sum-exp of its
   subtree's tokens), so the top-down walk can bound the choice at 10M, where scoring every concept per query (the
   scan, 1.25M concepts at 10M) costs too much.
Data for F is free: every row of any text gives a teacher at every query; planted-number rows add the queries the
tests ask. The routing key carries to every model with a choice step (the flat concept memory's opening table, the
earlier recall runs), since it needs only member keys and the model's own scores.

**D. What carries to our other models (proposed, to measure).** Points B3–B6 (natural long data, longer training,
soups, blend back) need no tree; B1–B2 need a summaries-only read, which the flat concept memory has at test time but
not yet in training (a small code change). The first transfer run (the released concept memory, one natural pass,
blend) was stopped: its flat read trains 3.5 times slower on 128k rows; rerun on 64k rows.
**The test-time length scale (R2) carries over where the read dilutes (measured 2026-12-06).** The reading layer's
queries × max(1, log N / log 64k) on the released models trained at 64k, planted numbers at 64k–256k (32 a length):
the concept memory at 256k reads 202 of 224 later digits (156 without) and 17 of 32 whole numbers (6); the topic index
gains nothing (217 → 222 later, whole numbers 25 → 21), its exact bucket read already holding 97 % at 4× its training
length. So every model with a summary-scored read gets the fixed scale at test time past its training length (the
sharpness screen found nothing to gain from training it; part F, R2).
**The summary's size (queued 2026-12-22).** The tree model's summaries carry more of the far gain the smaller they
are, at test time (part I). The released concept memory has the same mean summaries without the tree, so the same
switch is queued on it (64 / 128 / 256 concepts a block, the 55 documents of 64k): if its share rises as the
tree's does, the size lever is a property of mean summaries and carries to every model that reads them.
**Result (2026-12-23 17:19 UTC; E41 log 17:33 UTC).** It does: summaries-only 2.5291 → 2.4755 → 2.3865 nats a token
at 8 → 4 → 2 tokens a summary, 17.8 → 36.5 → 67.5 % of its far gain (no memory 2.5802, normal 2.2933), every
source the same way; mark met (+18.7 points at 4 tokens against the 10 asked). The normal read is level to
slightly better at 4 tokens (−0.0047 [−0.0068, −0.0028]). The concept memory starts lower than the tree (57 %)
because it never trained a summaries-only row: at its trained size its summaries alone are worse than the last
1,024 tokens (2.4410). So for every model that reads mean summaries the size is a setting of the read, and the
trained lever to try on the concept memory is stage S (summaries-only rows), judged against this curve.

**G. What 8–9 December changed (measured; E41 log of those dates).**
1. **Read with the carry past the training length (test time, no training).** Every message-loop pass after the first
   also reads the places the earlier passes opened (add mode, 64 a pass). Later digits of 56 on repeat-free filler,
   published model without → with it: 512k 52 → 56, 1M 40 → 53, 2M 42 → 52, 4M 24 → 36; no harm at 64k – 256k; scored as
   RULER scores it (decode the answer, look for the number) it says the number on 17 of 24 texts at 512k – 2M. It does
   at 4M what stage R does (recall model without the carry 38; with both 41), so stage R stays as a small extra. The
   replace mode (later passes read only the earlier passes' places) equals add at 512k – 2M and pushes the answer's
   first token toward format words at home: not used.
2. **10M is a training problem now.** Neither the sharper read nor either carry moves 10M (7 of 14 later digits on the
   two texts tried, as without). The diagnostic: the first passes find the place, the later passes' queries drift off it,
   and one number is never found. No training row comes near 10M (recall rows 256k; 512k rows added nothing at 1M –
   2M). Next levers: training rows far past 256k for the read that decides (streamed windows, the later passes' queries
   trained to keep a place: the carry as a training-time read), and the tree's upper levels (F, R3). **Measured
   2026-12-19: the one-stage 256k natural-document recipe fades between 2M and 4M.** The interim model (the 50B with
   one 256k stage and no recall rows) reads 56 / 50 / 50 later digits of 56 at 512k / 1M / 2M, within 5 of the recall
   model, but 29 at 4M (recall model 38, its blend 35, published 24); it finds the number on all 8 texts (first token
   8 of 8) and loses later digits. So the recall rows do work past 2M that natural 256k rows do not, even though they
   cost the summaries at 64k (N1). **With the carry (measured 2026-12-19 13:55 UTC) the same model reads 48 of 56
   at 4M** (whole numbers 4 of 8; the recall model's blend with the carry 41, the published model's 36): the carry
   mends exactly this drift, so a long stage of natural documents plus the carry at test time reaches 4M without
   recall rows. The carry ships switched on past 512k: with it the same model reads 56 / 55 / 55 at 512k / 1M / 2M (whole numbers 8 / 7 / 7; without 56 / 50 / 50), so it helps at every length past training. 10M with this
   model is still unmeasured (it needs a 48 GB card).
3. **Continued pre-training (C1): a short cool-down shows where the run ends.** The trunk (4k rows, web + code +
   maths, no long sources) at 30B tokens: 7 core tasks 47.86 % (published 45.34), RULER 16k 0.198 (0.443), long
   documents far worse (64k 3.238 against 2.276), the summaries hurting on long rows. A tenth of the planned decay and
   long phase from that checkpoint (0.3B tokens at 16k + 0.05B at 64k): core 49.14 %, board 78.24 (76.23), RULER 16k
   0.515, the far read's gain back in full (0.284 nats against 0.290), long documents 2.372 at 64k: 90 % of the loss
   back, the rest the same with the far read off, so it is next-token prediction on the test's five sources (books,
   arXiv, open-access books, US government, Hansard), which the trunk leaves out. The summaries-only read is weaker
   than the published model's (+0.253 over the normal read, against +0.189), because C1's arm reads every row
   normally: **a second probe with stage S's recipe in the decay and long phases (two fifths summaries-only) is
   running** (launched 2026-12-09 12:31 UTC); if it carries, C1's decay and long phases switch to it. Probes on later
   trunk checkpoints (40B, ≈ 10 December) decide whether more trunk still pays.
4. **State rows fail (open experiment E1 closed).** 15 % state-tracking rows in stage S: BABILong qa1 0.20 at 4k –
   32k (fail line 0.22; chance 0.17), held-out state questions 19 % → 26 % with 16 % answered with the far read off
   (a random town 13 %, the best shortcut 31 %): the rows teach an answer's form, not tracking. Not added.

**H. What 10–18 December changed (measured; E41 log of those dates).** The continued pre-training (C1) ran its trunk
to 75B tokens and took the 50B and 75B checkpoints through the same cool-down and long stages, all on the release
tests (7 core tasks, the Tiny-ML board, RULER 16k, the release documents at 64k / 128k with summaries-only and
memory-off reads, the cross-model test against SmolLM2-135M, Qwen3-0.6B and Qwen3.5-0.8B).
1. **The trunk stops paying at about 40B tokens.** Raw trunk checkpoints (4k rows of m21mix_v5, constant rate), 30B /
   40B / 50B / 60B / 70B / 75B: 7 core tasks 47.86 / 49.18 / 48.92 / 48.79 / 48.89 / 48.48 %; HellaSwag and WikiText
   flat from 30B. A cool-down does not unlock a hidden gain: through the same full cool-down and 256k stage the 75B
   ends 0.005 nats better at 128k and +0.35 core points than the 50B (25B more tokens, ≈ $250). SmolLM2-135M, the same
   size, keeps gaining to 2T tokens (core 53.5 %), so the plateau is ours: the mix, the model's short-text path, or
   both — not the token count. **More trunk is not the lever; the next short-task gain has to come from the data in
   the decay or from the model.** (Each 50B → 75B comparison is one run each; the core mean moves ±≈ 0.5 by chance.)
   Ruled out: repetition — at 75B every trunk source was read less than once (`m21mix_v5` trunk: 100B needed, 106.9B
   built, 0.91–0.99 of a pass per source). Not yet separated: (a) the constant-rate trunk banking a short-skill gain
   that our long-data cool-down then spends (part H2) — a 0.35B decay at 4k on the trunk's own short mix from the 50B
   and from the 75B measures it for ≈ $75 (the 30B probe of this form gained +1.5 core); (b) the model's shape — 13
   layers of width 896 with one key-value head and a 384-wide factorised embedding, against SmolLM2-135M's 30 layers
   of 576 with three key-value heads; at 125M, MobileLLM measured deep-and-thin ahead of shallow-and-wide on
   zero-shot common sense (30 × 512: 45.8 against 12 × 768: 44.9; [2402.14905](https://arxiv.org/abs/2402.14905)),
   which a protocol cannot fix; (c) **the output head's rank**: the head is tied to the 384-wide factorised
   embedding, so the next-token distribution comes from a 384-dimensional vector (SmolLM2-135M: 576). Small models
   with a hidden size under 1,000 saturate late in training as their head's representations degenerate (Pythia-160M,
   LAMBADA included; [2404.07647](https://arxiv.org/abs/2404.07647)) — a plateau at a fixed token count is what that
   predicts. **Measured 2026-12-18 (N2a; `Cache/ops/head_rank.py`): not this cause.** The head's effective rank
   (exp of the entropy of its normalised singular values) on the raw trunk at 30B / 40B / 50B / 60B / 70B / 75B:
   341.8 / 342.5 / 342.7 / 342.4 / 342.4 / 342.1 of 384, the top singular value's share of the energy 0.47 – 0.48,
   flat; SmolLM2-135M's head reads 504.7 of 576 with 0.51 — the same share of its width (89 % against 88 %) and the
   same anisotropy. So the head does not degenerate as the trunk goes on; it is only narrower (≈ 342 usable directions
   against ≈ 505), a fixed capacity gap a wider or untied head would close in a new run. The cool-down and long stages
   concentrate it a little (effective rank 335, top share 0.555 – 0.567).
2. **The long-data decay forgets short question-style text.** The full cool-down (3B at 16k + 0.5B at 64k, the run's
   decay mix, two fifths summaries-only) took the raw 50B from 48.92 to 47.98 % core (SciQ −5.8, ARC-Easy −1.6) while
   LAMBADA rose +3.7 and long documents improved by 1.2 nats at 64k; a 0.35B decay on the 30B had lifted core +1.5.
   This is part A2's forgetting (OLMo 3, ProLong: long stages keep a majority of short rows). The decay mix already
   holds 20 % short web text (Nemotron-CC high quality 14 %, DCLM-edu 6 %) and 4 % chat, but none of the trunk's
   question-answer rewrites (17 % of the trunk), maths (10 %) or wiki rewrites, the kinds SciQ and ARC reward.
   Proposed change, to test: the decay's short quarter as question-answer rewrites, maths and DCLM-edu, the summary
   recipe on the rest.
3. **The summaries' share of the far past follows the last stage's recipe, and one stage can have both
   ingredients.** On the cooled 50B (share = how much of the far past's worth the summaries alone recover, 128k):

   | long stage(s) after the cooled 50B | 128k ↓ | share at 128k | core % | LAMBADA % | AWS cost |
   |---|---|---|---|---|---|
   | none (the cooled 50B) | 2.3556 | 27 % | 47.98 | 35.5 | — |
   | 128k rows at home, a quarter short web text | 2.3298 | 48 % | 47.76 | 36.6 | home cards |
   | 256k rows, natural documents only | 2.3216 | 57 % | 47.68 | 34.9 | $116 |
   | 256k, then the 128k home stage | 2.3173 | 48 % | 47.84 | 37.4 | $116 + home |
   | **one 256k stage, a quarter short web text** | **2.3198** | **55 %** | **48.13** | 36.4 | $195 |

   The second of two stacked stages overwrites the first's share (57 → 48 %); one 256k stage with the short text
   packed into a quarter of its rows keeps the share (55 %), reads as well as the two stages (paired 64k −0.0002,
   128k +0.0025, both inside ±0.007), reads better with the summaries alone (128k −0.0135 [−0.024, −0.005], 12 of 15
   documents), and has the best core score of the line. It is part A2 confirmed on our model: short rows inside the
   long stage cost nothing on long reading and keep language. Not yet tried: a larger short share (ProLong's best is
   60 % short), and the short share as separate 4k rows instead of packed text.
4. **A long-stage token is worth on the order of 100 trunk tokens for long reading.** The 256k stage (0.6B tokens)
   moved the cooled 75B by 0.034 nats at 128k; 25B trunk tokens moved the end point by 0.005. At this size the
   budget belongs in long stages, recall rows and their data, once the trunk is past ≈ 40B.
5. **Packed short documents cost read time: score each query only against its own documents' summaries.** Packing
   short web text into 262k rows left hundreds of tree roots that every query scored; the replay stage ran 26.3 h
   against ≈ 13 h. The per-document read (branch `tree-read-per-doc`, outputs equal to ≤ 5e-7) takes a packed 262k
   row from 1.3× to 0.5× the time of a one-document row on the Mac GPU (CUDA timing pending). It is the same rule
   as the per-document masking with best-fit packing that OLMo 3 and DeepSeek-V4 use (part 2, lesson 3).
6. **Where the best checkpoint stands (2026-12-18).** The one-stage 50B against our 150M models and the rivals, on
   the same harness (core: 7 tasks, chance ≈ 29 %; RULER: 13-task mean at 16k; documents: bits per byte on the
   last 4,096 tokens of 55 spans of 64k, lower is better):

   | model | weights | training tokens | core % | RULER 16k | documents |
   |---|---|---|---|---|---|
   | **one-stage 50B (this protocol)** | 141.5M | ≈ 66B | **48.1** | **0.489** | **0.776** |
   | concept-tree-140m-12.2bt (published) | 141.5M | 12.2B | 45.7 | 0.373 | 0.789 |
   | our other 150M models on the same data (topic index, catalogue, full attention and three more) | ≈ 140–150M | ≈ 11.5–12B | 45.5–46.0 | 0.26–0.44 | — |
   | SmolLM2-135M, earliest public checkpoint (step 240,000) | 135M | 252B | 49.75 | — (2k window) | — |
   | SmolLM2-135M | 135M | 2T | 53.5 | — (8k window) | 0.832 (8k window) |
   | Qwen3-0.6B-Base | 0.6B | 36T | 60.5 | 0.679 | 0.732 (32k window) |
   | Qwen3.5-0.8B-Base | 0.8B | trillions | 62.5 | 0.790 | 0.712 |

   (Added 2026-12-19.) At SmolLM2's earliest checkpoint (252B tokens, 3.8× ours) the core gap is 1.6 points; our
   30B trunk with a short 0.35B cool-down (2026-12-09 probe, 49.34) is 0.4 behind it at an eighth of its tokens, and
   the raw 40B trunk 49.18. The cool-down's length is the lever: the same decay mix (57 % long sources) for 0.35B
   tokens lifted the 30B trunk's core by 1.5 (47.86 → 49.34), for 3.5B tokens it lowered the 50B's by 0.9
   (48.92 → 47.98; every fully cooled checkpoint sits at 47.7 – 48.1), while buying the long read (64k documents
   2.372 after the short one, 2.247 after the full one). Data in the cool-down did not move core (N3's note). So the
   open trade is the long decay's short share: the 3.5B decay keeps 27 % short text; N4's question (a larger short
   share) applies to the decay as much as to the 256k stage. SmolLM2 at 252B from the concept-memory card's
   raw results (`ref_smollm2_135m_step240k_core7.json`, same harness and metric mix as this table).

   It beats every 150M model of ours on all three, and SmolLM2-135M on long documents; it trails SmolLM2 by 5.4 core
   points and both Qwen models everywhere inside their windows. Almost all of the documents gap to Qwen is short-range
   modelling: with only 1,024 tokens of past, 0.825 against 0.777 / 0.780; the gain from the far past (1k → 61k) is
   −0.049 for ours, −0.045 for Qwen3-0.6B (to its 32k window) and −0.069 for Qwen3.5-0.8B. Past their windows the
   order flips: planted numbers at 2M, later digits of 56, published tree + stage R 50, Qwen3.5-0.8B 6 (part C).
   No DeepSeek model is under 1B (part 6). **So the summaries now carry over half the far past at 128k, and the
   remaining gap to the rivals is short-text skill per weight, which more of the same trunk data does not close.**

   (Added 2026-12-27.) **The 0.5B tree model (E42) against the sub-1B field, one harness** (lm-eval 0.4.11, the same
   few-shot code for every model; core-7 as above; MATH-500 scored with math_verify; BBH step by step; HumanEval the
   better of the trimmed and stock prompts for every model; BFCL simple; finished 2026-12-27 06:08 UTC, raw files in the
   results-page session's store on Odra, `~/dev/cmp_refs/{store.csv,core7,tools}`):

   | model | core-7 | MMLU | GSM8K | MATH-500 | BBH | MBPP | HumanEval | BFCL |
   |---|---|---|---|---|---|---|---|---|
   | **our 0.5B, main stage (125B tokens)** | 57.7 | 29.8 | **44.8** | 17.2 | 23.5 | 23.2 | 26.2 | 0.75 |
   | our 0.5B after the long stages | 57.5 | — | 42.2 | 19.4 | — | 21.6 | — | 0.25 |
   | Olmicro-450M | 58.9 | 41.6 | 28.8 | 12.2 | 29.6 | 20.4 | 16.5 | 49.8 |
   | Olmicro-810M | 64.3 | 48.9 | 40.8 | 16.4 | 32.0 | 26.2 | 17.7 | 41.0 |
   | Qwen2.5-0.5B | 58.8 | 47.5 | 36.8 | 16.6 | 28.1 | 29.4 | 28.7 | 42.0 |
   | SmolLM2-360M | 62.0 | 25.2 | 4.2 | 4.8 | 27.2 | 19.2 | 12.2 | 61.0 |
   | Qwen3.5-0.8B | 62.5 | 48.3 | 36.4 | 21.4 | 45.0 | 24.8 | 21.3 | 81.0 |
   | SmolLM3-3B (upper reference) | 73.2 | 61.5 | 67.7 | 37.6 | 56.5 | 50.4 | 36.6 | 87.3 |

   School maths is ours to lead under 1B (Qwen3-0.6B's 55.3 the one exception); the gaps are knowledge (MMLU 18 – 19
   points under the Qwen models), step-by-step puzzles (replies that loop rather than lost skill, E42 log), and
   function calls, where a 2 % share of fix rows in a cut 16k stage did not move the habit of asking for given values.
7. **Next, in order (2026-12-18).** Marks are set before each run; costs are AWS estimates.

   | # | what | cost | decides | mark |
   |---|---|---|---|---|
   | N1 | stage R (160 recall rows of 256k) and the 60 % blend on the one-stage 50B and on the two-stage 50B; **done 2026-12-19: neither blend passes** — far read 55 / 46 / 45 and 52 / 45 / 40 against the start's own 56 / 50 / 50; summaries-only at 64k +0.0030 and +0.0026; core −0.20 and −0.07 (LAMBADA −1.5 both); normal read a tie | ≈ $54 in all | the interim model; does stage R carry over to a continued pre-training checkpoint | far read at 512k / 1M / 2M within 3 later digits of 56 of `rec256`'s 55 / 55 / 50; summaries-only at 64k no worse than its start by 0.002 after the blend; core within 0.5 |
   | N2 | the full release tests on N1's choice, then the card (publishing on the author's word); **N1's choice: the one-stage 50B without stage R** (core 48.13, RULER 16k 0.489, 128k 2.3198, far read 56 / 50 / 50; its release tests done 2026-12-18) | Odra, free | the interim release | no harm against the published model on every release measure |
   | N2a | the output head's singular-value spectrum on the published model and the 30B / 50B / 75B trunk checkpoints (part H1 (c)) | Odra CPU, free; **done 2026-12-18: flat (342 of 384 at every trunk checkpoint), not the cause** | whether the head's rank explains the plateau | effective rank falling from 30B to 75B points at the head; flat clears it |
   | N2b | a short 0.35B decay at 4k on the trunk's own short mix, from the raw 50B and from the raw 75B (part H1 (a)) | ≈ $75 | is the trunk still banking short skill | the 75B's probe ≥ 1.0 core point above the 50B's means the trunk pays and the long cool-down hides it |
   | N3 | (**low priority since 2026-12-19: already tested at 30B on 2026-12-10** — a fifth of a 0.3B decay moved from general web to the trunk's QA, reasoning and maths sources gave core 49.02 against 49.14, no effect, only ARC-Easy +1.3 on the board; SmolLM2's 135M also gained nothing from an anneal, item 5 below) a decay whose short part is question-answer rewrites, STEM web and DCLM-edu (OLMo 3's microanneals at 7B: QA rewrites +1.5 – 3 on multiple-choice tasks), the summary recipe on the rest, on the 50B trunk; first as two 0.35B microanneals (half target data, half web), then the full decay with the winner | ≈ $75, then ≈ $340 | does the decay keep short skill (part H2) | microanneal: core ≥ 0.5 above the trunk-mix probe of N2b; full: core ≥ 48.9 (the raw 50B) with 64k ≤ 2.2469 (the cooled 50B) |
   | N4 | the 256k stage with 50 – 60 % short rows (ProLong 60 / 40 at 8B; OLMo 3: 34 % long cost 0.8 short points against 2.5 at 66 %), the short part high-quality (FineWeb-Edu alone cost ProLong 2.5 points against its mix), with the per-document read | ≈ $120 once the read fix is in | the long stage's short share | share at 128k ≥ 52 %, 128k ≤ 2.3198, core ≥ 48.13 |
   | N5 | the protocol on our other 150M models: one 256k stage with a quarter short text on the released concept memory and topic index | ≈ $120 each | transfer (part D) | 128k documents better than each released model, core no worse by 0.5 |
   | N6 | rows far past 256k for 10M (streamed windows, the carry as a training-time read; parts F and G2); **the start is the interim model's 4M fade (2026-12-19: 29 of 56 later digits, recall model 38; with the test-time carry 48)**; data design in part 4, Stage 4 (self-mined hard-negative interleaving, shuffled chunks, recall rows small and late) | ≈ $120 + a free embedding pass | the 10M vision | 10M planted numbers above the published model's 20 of 28 later digits; 4M ≥ 48 with the carry |

   **Proposed 2026-12-19 (after the polish result and the scan, part 2 items 11–16), each waiting for the author:**

   | # | what | cost | decides | mark |
   |---|---|---|---|---|
   | N7 | reasoning traces as summary data: long worked solutions (open, permissively licensed trace sets) packed into 64k – 256k rows, two fifths summaries-only, so the later steps and the answer read the earlier steps through the summaries; 10 % of the next long stage. **Pre-flight 2026-12-20 (E41 log, 09:28 UTC): on 32 held-out OpenMathReasoning solutions of 8k – 32k tokens the far past is worth 0.25 nats a token at the end (64k documents: 0.29), two thirds of it the problem's own steps; the interim model's summaries already carry 62 % of it (published 49 %), so the old mark was met untrained.** Screen on Odra (free): 600 rows of 128k from the interim model, 20 % solutions against the same pool alone. **Done 2026-12-21: between the marks** — the answer's summaries' share 68 % against the control's 63 % (+5.3 points, 95 % [3.5, 7.3], higher on 29 of 32 solutions), short of 75 % and +8, above the 3-point kill; far read 28 / 26 / 27 against 28 / 26 / 26; 64k +0.0022 and core −0.58 (ARC-Easy −3.1), each just over its mark, the cost of the documents the solutions displaced. **Kept as 10 % of the next long stage, not a stage of its own** | Odra, free (screen); inside N4 / N6's stage later | do summaries carry a reasoning state | (reset 2026-12-20, against the control arm) the answer's summaries' share ≥ 75 % and ≥ 8 points above the control; no harm: 64k documents within 0.002, core within 0.5, far read 512k – 2M with the carry within 2 later digits of 28; kill under 3 points |
   | N8 | RL on the read, not on the text: the choice of places to open and the carry across passes as the action, reward = the planted answer's probability at 2 – 4× the training length (TAMTRL's per-step form), the summaries kept on the exact gradient | Odra, free (slow) | can a trained choice reach 4M – 10M | 4M above the test-time carry's 48 later digits, 10M above 20 of 28 |
   | N9 | long rows chosen by how much their far past matters, scored by the model itself ('on' against its local-only 'off' read; LongPPL key-token density on the front half, Jia et al. 2026, arXiv 2610.24469: +3.3 RULER / +4.5 HELMET over random long documents at 128k, three seeds; LongFilter, arXiv 2510.25804: filtered data worth about twice its tokens); the best 40 % of 1,500 candidates per source, the control's source shares kept, and a contrast arm with the worst 40 %. **Done 2026-12-22: killed on its mark, a retrieval win instead** — 64k summaries-only −0.0002 [−0.0026, +0.0018] against the control (the least-dependent arm −0.0001: no dose-response at all on the summaries); RULER 16k 51.2 against 48.8 (+2.5 [+1.2, +3.8]) and 46.8 for the least-dependent rows, a 4.5-point spread in order (one seed each); 64k normal +0.0015, core −0.52 (just over its mark), held-out solutions' share 62.6 % against 62.7 %. **Data choice moves retrieval, not the summaries** (every data change at this size leaves their share put: held-out solutions 62 – 63 %, 64k documents 55 – 59 %); selection goes into the next long stage as a retrieval lever. **Second seed of the selected rows (2026-12-22 14:37 UTC): the same** — RULER 16k 52.0 (+3.2 [+2.0, +4.5]), 64k summaries-only −0.0007 [−0.0034, +0.0014], normal +0.0017, core −0.66 (ARC-Easy −1.8 and SciQ −1 in both seeds: the rows' cost, not the seed's); the control's second seed is still owed | Odra, free | does what a row teaches move the summaries, not just how many rows | 64k summaries-only ≥ 0.005 better than N7's control (= doubling the rows), normal within +0.002; core within 0.5, far read within 2 later digits; kill under 0.002 |
   | N10 | the leaf summary's size: N7's control run again with 4 tokens a summary (128 concepts a block), judged against the same weights switched at test time (74.3 % of the far gain untrained; 56.7 % at 8 tokens). Before it, a test-time probe of uneven summary sizes at the same count (the leaf grouping's equal-share step scaled; 64 and 32 entries a block). **Probe done 2026-12-22 14:47 UTC: the uneven 64 gives +1.9 points of share (58.6 %), under its mark, dropped; the 16 farthest keys stored alone −4.1 points, dropped; the uneven 32 gives 36.9 %, no half-the-entries shortcut; 4 tokens a summary with 16 nodes a block keep 74.4 % while a query reads 512 leaf entries as the control does.** So N10 trains that setting (`concept_per_block=128, tree_probes=16`), judged against the control switched the same way (74.4 %, 2.3082 nats); the 8-node setting only if it leaves no final model. **Done 2026-12-23 11:28 UTC: between its marks, at the kill line** — trained at 4 tokens against the control switched to 4 at test time, 64k documents: summaries-only −0.0026 [−0.0037, −0.0015], normal read −0.0020 [−0.0025, −0.0015], share 75.2 % against 74.7 % (the control at 8 tokens 56.7 %); 128k share 67.6 % against the control's 51.0 %; core 47.67 against 47.86; RULER 16k 48.0 against 48.8 (−0.8 [−1.6, −0.0]), through the summaries alone 12.7 against the switch's 12.5; held-out solutions' share 80.4 % against the switch's 81.0 % (the control at 8 tokens 62.7 %); far read 27 / 26 / 26 later digits of 28 against 28 / 26 / 26, at 1.7 times the time at 2M (twice the stored entries). **The size is a setting of the read: the switch gives the share, training at it adds 0.002 – 0.004 nats and harms nothing.** Whether 4 tokens ships is decided on the long documents (part I, item 5). RULER 16k through the summaries alone, the same switch at test time (22:08 UTC): 12.5 at 4 tokens against 7.7 at 8 (+4.9 [+3.7, +6.1], 3.6 of it the one task with a repeated-sentence haystack) and 43.8 at 1 token, the normal read 48.8: between its two marks, read as gist, so N10 is judged on the documents and the far read | Odra, free | does training at the finer size add to the switch; is the equal size what costs | summaries-only at 64k ≥ 0.010 better than the switch, or a share ≥ 79 %; kill under 0.002; no harm against N7's control: normal read within +0.002, core within 0.5, RULER 16k within 1.5 points, far read within 2 later digits. Probe: the uneven 64 earns a training arm at ≥ +5 points of share, dropped under +2 |
   | N11 | woven rows: the far dependency built into the long rows, not selected. Four look-alike documents (TF-IDF cosine inside books / US GPO / DOAB) cut into pieces of 1,024 – 3,072 tokens and woven into four rows of 131,072 tokens, so continuing any thread needs its own earlier pieces across the others' text; 300 woven and 300 natural rows, N7's control with the mix changed and nothing else (the hard-negative idea of part 4, Stage 4). **Result (2026-12-23 22:30 UTC, E41 log): dropped by its mark.** RULER 16k +0.72 [−0.66, +2.12] over the control (49.5 / 48.8; the one long ID 28 → 43, every value 66.0 → 60.5, frequent words 38.0 → 33.7); the summaries' share at 64k 57.0 % (56.9), RULER through the summaries 7.7 (7.7); 64k documents +0.0030 and core 47.26 (47.86), both a little outside the no-harm marks; far read 28 / 26 / 27. Weaving look-alike documents is closed as a way to train the summaries. Pre-flight, reported, no gate: the woven rows' far gain ≥ 1.5 × the natural rows' = they ask for the far past; under 1.1 × = no usable dependency. **Pre-flight 11:10 UTC: under the mark** — against natural rows of the same source the woven rows give the start model 0.60 (books), 0.78 (US GPO) and 0.75 (DOAB) times the far gain: four threads leave each a quarter of the row, so its own past is a quarter as long. Expectation logged before the result: at or below the control on RULER 16k unless the switches teach what an untrained read cannot show | Odra, free | does a built-in far dependency move retrieval more than selection; does it move the summaries | RULER 16k ≥ +2.5 over the control's 48.8, the paired interval clear of zero and above the two control seeds' spread = kept; ≥ +5 = stronger than selection; under +1.0 = dropped. Secondary: the summaries' share at 64k ≥ 60 % (56.7 %) or RULER through the summaries alone ≥ 10.7 (7.7). No harm: 64k normal within +0.002 of 2.2393, summaries-only within +0.002 of 2.3558, core within 0.5 of 47.86, far read within 2 later digits of 28 / 26 / 26 |
   | N12 | long identifiers in the recall rows: a tenth of the long rows are the builder's `recall_128k` rows with three new kinds as 60 % of a row's 24 – 48 single facts: a named thing's code of 16 – 40 characters (the value is long), a fact whose subject is a code (the key is long), and a register of 8 – 40 `code – code` entries with look-alike keys, one asked for (many alike); none of the evals' words, not the UUID's 8-4-4-4-12 shape (`Cache/ops/build_longid_rows.py`; 92 training and 32 held-out rows built 2026-12-23 11:28 UTC). N7's control with the mix changed and nothing else. **Done 2026-12-25: RULER 16k 53.1 (+4.3 [+2.7, +6.0]); the one long ID 32 and keyed 13, under their marks; held-out long values 84.9 % (66.5); no harm. Its kinds are in N14's rows; E41 log 2026-12-25** | Odra, free | are the three RULER tasks that hold over half of the gap to Qwen3.5-0.8B a matter of data the rows never had | RULER 16k ≥ +3.0 over the control's 48.8, the paired interval clear of zero = kept; the one-long-ID task ≥ 60 (28; the screens' range 24 – 38) = the start of a long value is a data matter, under 40 = not fixed at this share; the keyed task ≥ 25 (9; range 6 – 17) = key matching learned in part, under 15 = the read does not address by a long code. No harm: the other ten tasks within 1.5; 64k normal within +0.002 of 2.2393, summaries-only within +0.003 of 2.3558; core within 0.5 of 47.86; far read within 2 later digits of 28 / 26 / 26 |
   | N13 | near restatements: N12's recall rows with three quarters of a row's single facts restated once inside the document (the statement to complete and the value, at a sentence or paragraph boundary), 256 – 16,384 tokens after the fact, evenly on a log scale; the end block unchanged (`Cache/ops/build_near_rows.py`; 92 training and 32 held-out rows built 2026-12-23 17:07 UTC; 2,902 restated facts, a third each at 256 – 1k, 1 – 4k and 4 – 16k). N12 with the rows changed and nothing else. **Done 2026-12-25, not kept: RULER 16k 52.8, −0.3 [−1.4, +0.6] against N12; restatements learned (in prose 43.9 / 76.7 / 91.8 %), no harm: statements alone do not do what N14's three forms do; E41 log 2026-12-25** | Odra, free | is the long ID that is never begun from 0.4 – 3k tokens back a matter of the distances our rows hold (0.3 % of N12's facts at 256 – 1k, 88 % beyond 16k) or of the read | against N12 on the same tests: the one long ID's 19 documents with the ID 0.4 – 3k back (the control 0), 6 or more beyond N12 = distances, the composed stage restates; within ± 2 = the read's. RULER 16k ≥ +2.0 over N12, the paired interval clear of zero = kept; under +0.5 = not worth its place. On the held-out rows, restated in prose, whole right: register entries ≥ 30 % (the control 1.9), keyed by a code ≥ 60 (45.2), long values ≥ 80 (66.5); under 10 / 50 / 70 = not learned at this share. No harm against N12: held-out end block within 3 points, far read within 1 later digit, core within 0.3, 64k within +0.002 / +0.003 |
   | N14 | cold items in three forms: N12's facts and end block, and three quarters of a row's single facts asked once more inside the document as a statement to complete, our quiz form or the question followed by its answer line (a third each), 256 tokens to the row's length after the fact, half of them with a back-reference between the subject and the verb in our own words (`Cache/ops/build_cold2_rows.py`; 92 training and 32 held-out rows built 2026-12-23 19:38 UTC; 2,049 cold items). N12 with the rows changed and nothing else. **Done 2026-12-24, kept: RULER 16k +6.9 [+5.5, +8.4], the one long ID 63 (31 replies open with the question's words), held-out cold items 83 % whole right, no harm; the wording probe 73 % and 87.5 % against 80 and 90; E41 log 2026-12-24 12:01 UTC** | Odra, free | RULER's one long ID is lost at the reply's first token (69 of 100 replies open with the question's words); does practice with answer lines that are not the fact's sentence move that token | against the control: the one long ID ≥ 60 (28) with ≤ 30 replies opening with the question's words (69); under 40 = not fixed. Wording probe 1: the uuid in RULER's form begun in ≥ 80 % of reads (45), ≥ 10 of 16 in gutenberg text (2). RULER 16k ≥ +3.0 over 48.8 paired = takes the recall rows' place; under +1.0 = dropped. Held-out cold items, whole right: asked ≥ 75 % (52.5), statements ≥ 80 (59.9), quiz ≥ 85 (72.8), registers ≥ 30 (9.6). No harm: core within 0.3, far read within 1 later digit, 64k within +0.002 / +0.003, held-out end block within 3 points |
   | N15 | chains of names: N14's rows with two to four chains of three to six names a row (a value given to one name, later names set equal to an earlier one; four families in our own wording), the names asked as a list at the row's end and, for three quarters, cold after the last link (`Cache/ops/build_chain_rows.py`; 92 training and 32 held-out rows built 2026-12-23 20:19 UTC). **Done 2026-12-26, not kept: RULER's name chain 1.8 (the replies copy the worked example's names); held-out chains, first name 21 → 68 %, whole list 0 → 13 %; no harm; E41 log 2026-12-26** | Odra, free | the name chain is a compose step no row trained: the control resolves 0 of 95 held-out chains and copies a list that already stands in the row 71 % of the time | RULER's name chain at 16k ≥ 15 (2.2); held-out chains asked for the first time: whole list ≥ 30 % (0), first name ≥ 60 % (18 – 30); against N14: the one long ID within 10, held-out cold items within 5 points, the RULER mean not more than 1.0 under; no harm as N14 |
   | N16 | plot rows, natural passages with questions people wrote: DuoRC SelfRC film plots (MIT) under their titles, two to four of a plot's questions asked cold between later plots (256 tokens to 64k after the plot) or at the row's end, half with the film's title in the question; a tenth of the plots held out (`Cache/ops/build_plot_rows.py`; 92 training and 16 held-out rows built 2026-12-23 20:56 UTC; 46k questions). The control with a tenth of the long rows changed and nothing else. **Done 2026-12-24, kept: RULER SQuAD 16k 30.4 (18.1), HotpotQA 27 (14), passage probe 70 / 43 / 56 %, held-out plot questions 29.5 % from far and 33 % straight after; the one long ID 15 (28); no harm; E41 log 2026-12-24 21:41 UTC** | Odra, free | RULER's reading-comprehension tasks: 3 % closed book, 52 % with the passage alone, 21 % as built; does practice on human questions over natural text lift near reading and the read from far | RULER SQuAD at 16k ≥ 30 (18.1), under 22 = not fixed; the passage probe: passage alone ≥ 65 % (52), a swapped-in answer ≥ 35 % (20), near after 15k tokens ≥ 50 % (40); held-out plot questions, whole right: straight after the plot ≥ 30 % (21.0; Qwen3-0.6B 39.6), from far ≥ 20 % (12.8), end block ≥ 15 % (9.6); the other eleven RULER tasks within 1.0; no harm as N14 |
   | N17 | report rows, summaries people wrote after long reports: GAO reports (`launch/gov_report`, CC BY 4.0; US government work), each followed by the highlights its authors wrote, two in three directly after the report and one in three after the next report, named by the title (`Cache/ops/build_report_rows.py`; 92 training rows with 945 reports and 16 held-out rows with 170, built 2026-12-23 22:02 UTC; summaries 5.3 % of the rows' tokens; the training rows rebuilt with the files' broken characters repaired: 160 rows, 1,662 reports). The control with a **quarter** of the long rows changed and nothing else (a tenth would make the summaries 0.5 % of what is read; E41 log, 2026-12-23 22:59 UTC). **Done 2026-12-25, not kept: held-out reports' share 59.6 % (48.6; 77.2 at 4 tokens against 68.7) with the far gain 0.868 under its guard; GAO 65.0 % (60.3), CRS 59.7 (57.3); the 64k documents' share 57.5 (56.7), RULER through the summaries 7.3 (7.7); RULER 16k 49.1 (48.8); 64k documents +0.0061 and core 47.29: harm on plain text; E41 log 2026-12-25** | Odra, free | a report is worth 0.91 nats on every token of its own summary on the control (64k documents' far past: 0.27), a swapped report nothing, and the summaries alone carry 60 % of it with one report in the read and 49 % with ten in the row: does text that is about its whole far past teach the summaries to carry more | held-out report rows: the summaries' share ≥ 56 % (48.6; the start model 50.5; 68.7 at 4 tokens a summary untrained), under 52 = no, far gain not under 0.90; one report a read: GAO ≥ 66 % (60.3), a second agency never trained ≥ 62 % (57.3); the 64k documents' share ≥ 60 % (56.9) or RULER through the summaries ≥ 10.7 (7.7); RULER 16k within 1.0; no harm as N14. Kept = the first with the second or the third |
   | N19 | the composed last stage: N14's cold-item rows and N16's film-plot rows, a tenth of the long rows each, the other sources scaled by 0.80 (`Cache/ops/make_comp_pool.py`, mix `m21xl128_mixcomp_home`). The control with a fifth of the long rows changed and nothing else. **Done 2026-12-25, kept with its costs: RULER 16k 57.2 (the control 48.8 / 50.1), SQuAD 33.4, HotpotQA 25, held-out cold items and plots held, core +2.3; the 64k documents +0.0022 against the +0.002 bar, frequent words 23.7 against 38.0; part J, E41 log 2026-12-25** | Odra, free | each was kept against the control alone, and N16's rows cost the one long ID that N14's rows fix: do the two gains hold together, and do they add | the one long ID ≥ 50 with ≤ 45 replies opening with the question's words; RULER SQuAD 16k ≥ 27 and HotpotQA ≥ 22; RULER 16k mean ≥ 56.0 and not under N14 by more than 1.0; held-out cold items within 5 of N14, plot questions from far ≥ 25 %, straight after ≥ 30; the passage probe ≥ 65 / 35 %; no harm as N14. Kept = the long ID, the reading and the mean held, with no harm |
   | N20 | N19 with the plot rows at half their share (a twentieth), the other sources scaled by 0.85 (`Cache/ops/make_comp_pool2.py`, mix `m21xl128_mixcomp2_home`). **Done 2026-12-26, kept: part J's shares (v3.1)** | Odra, free | do N19's two costs follow the plot rows' share | the 64k documents ≤ +0.001 against the control and frequent words ≥ 33; SQuAD ≥ 27, HotpotQA ≥ 20, plot questions from far ≥ 25 %, the RULER mean within 1.5 of N19's, cold items within 5; no harm. Met: +0.0002, 36.0; 29.1, 21, 26.5 %, −0.50 |
   | N21 | part J's rows with the plain rows taken from N9's selected rows (selected .85, cold items .10, plots .05; `Cache/ops/make_comp_pool3.py sel`). **Done 2026-12-26, not kept: RULER 16k 59.3, +2.55 against N20 over 13 tasks but +0.77 [−0.48, +1.99] on the twelve without the long ID (81, the coin flip); the 64k documents +0.0025 against the control; part J stays (E41 log 2026-12-26 21:48)** | Odra, free | does the selection lever add on top of the cold and plot rows | the RULER 16k mean ≥ N20's + 1.0 paired; part J's gains within 5; no harm (core ≥ N20 − 0.5, the 64k documents ≤ +0.002, frequent words ≥ 33) |
   | N22 | part J's rows with N7's worked maths solutions at a tenth (plain .75, cold items .10, plots .05, solutions .10; `Cache/ops/make_comp_pool3.py trace`). **Done 2026-12-26, kept: part J (v3.2). RULER 16k 59.7, +2.49 [+1.02, +4.02] on the twelve tasks without the long ID; no harm; the summaries' share 68.8 % from a smaller full-read gain, the summaries' own carry unchanged (0.152 against 0.153)** | Odra, free | do worked solutions at a tenth still raise what the summaries carry, on part J's rows | the summaries' share on held-out solutions ≥ 65 % (N20 62.0); part J's gains within 5, the RULER mean within 1.5 of N20's; no harm as N21 |
   | S1 | scale by grafting the memory onto a pretrained base with our tokenizer (SmolLM2-360M: 4T tokens, Apache-2.0), then the decay and one 256k stage | ≈ $700 – 1,000 | does the recipe carry to a stronger base; short skill bought, not trained | core above SmolLM2-135M's 53.5; far read at 512k / 1M / 2M above Qwen3.5-0.8B's 31 / 15 / 6 of 56 |
   | S2 | a from-scratch ≈ 0.5B model (shape picked by a free deep-and-thin screen on Odra; reasoning traces 10 – 15 % of the trunk from the start), 60 – 100B tokens, then the same long stages | ≈ $4,000 – 5,500 | the architecture's own scaling | core ≥ 55 with the far read of the interim model |

   N1 and N2a are done; the N2 card and N2b–N6 wait for the author's decision (cap $9,000; ≈ $8,000 spent at
   00:30 UTC 2026-12-19, so ≈ $1,000 left: N2b–N4 together ≈ $610, with N5's two runs ≈ $850; N6's first stage
   ≈ $120).

**I. What 19–22 December changed (measured on home cards; E41 log of those dates).** Three screens from the interim
model (600 rows of 128k each) and the test-time probes on the control's weights:

1. **Data changes what is retrieved, not what the summaries hold.** Worked solutions as a fifth of the rows lift the
   summaries' share on held-out solutions 63 → 68 % (N7; kept as 10 % of the next long stage). Rows chosen by how
   much their far past matters move RULER 16k +2.5 points for the most dependent and −2.0 for the least, the
   summaries unmoved (N9; into the next long stage as a retrieval lever). A second seed of the selected rows gives
   the same: RULER +3.2, the summaries unmoved, core −0.66 after −0.52 (ARC-Easy −1.8 both times), so the lever
   has a small, repeatable price on short tasks; the control's own second seed is still owed (*v3.1: at matched seeds selection gives +2.5 and +1.9, core −0.18 at seed 43*). Read through the
   summaries alone RULER 16k is 8 against 49 with the normal read: lookups run through the opened tokens. Finer
   summaries do not change that until a summary is a single token (2026-12-22 22:08 UTC, the size switched at test
   time): 12.5 at 4 tokens, where 3.6 of the 4.9 points gained are the one task whose haystack is a repeated
   sentence and the other twelve tasks go 7.0 → 8.3; 43.8 at 1 token, nine tenths of the normal read with no
   opening step but one entry a token. A mean of four tokens does not give a number back; the 2-token point is
   queued.
2. **The summary's size sets its share, and nothing else about the leaf does.** 16 → 8 → 4 → 2 → 1 tokens a summary
   carry 35 → 57 → 74 → 85 → 91 % of the far gain on the 64k documents with nothing trained. At 8 tokens: reading
   two or four times as many summaries adds one point, following every node nothing, groups at their natural sizes
   instead of equal ones two points (under its mark, dropped), the 16 farthest keys of a block stored alone cost
   four. Not the upper levels, the routing, the read's width or how the groups are drawn (section 3). And the
   finer summary costs stored entries, not the read: 4 tokens a summary with 16 nodes a block keep 74.4 % while a
   query reads the same 512 leaf entries as today (2026-12-22 14:47 UTC).
3. **At 64k the normal read does not move with the size** (+0.001 nats at 4, 2 and 1 tokens a summary): the 512
   tokens a query opens already hold the detail finer summaries add. So what a finer summary can buy is fewer
   opened tokens a query (speed) and content at lengths where 512 opened tokens are a thin sample (1M – 10M). Both
   are queued; neither is measured yet, and the size is judged there, not on the 64k normal read.
4. **Training at the size adds almost nothing to switching it (N10, done 2026-12-23 11:28 UTC).** The control
   trained at 4 tokens a summary against the same weights switched to 4 at test time: summaries-only at 64k
   −0.0026 nats [−0.0037, −0.0015], normal read −0.0020 [−0.0025, −0.0015], share 75.2 % against 74.7 %; on
   held-out worked solutions the switch alone takes the share 62.7 → 81.0 % (higher on 32 of 32) and training
   gives 80.4 %; core, RULER 16k and the far read to 2M within their marks (−0.19, −0.8, 27 / 26 / 26 against
   28 / 26 / 26), the far read at 2M 1.7 times slower with twice the stored entries. Between its marks at the
   kill line: **a summary's size is a dial of the read, and a stage is trained at the size it will be read at
   only because that is free.** Running and queued (marks in the E41 log): the switched control's release tests
   and far read, the size switch on the released concept memory (done, mark met: part F), the open budget against the size on
   the normal read, RULER 16k through the summaries at 2 tokens, N11 (woven rows, training), the long-document
   test of item 5, N12 (item 6), and the control's second seed for N9.
5. **By distance into a document, the summaries' own part grows; the 64k test is where they matter least**
   (2026-12-23, the release tests' position buckets, no card). Every screen was judged on the last 4,096 tokens
   of a 64k document. On the 15 held-out documents of 128k (control, 8 tokens a summary), from 2k – 8k to
   64k – 128k: the far past is worth 0.135 → 0.231 nats a token; the 512 opened tokens alone carry 97 → 92 → 85 →
   78 → 65 % of it; what is lost when the summaries are taken out of the normal read is 3 → 8 → 15 → 22 → 35 %
   [26, 46]; the summaries alone 60 → 54 %. The 55 documents of 64k give the same first four steps, and the
   start model and every screen the same profile (32 – 37 % at 64k – 128k). At 4 tokens a summary the summaries
   alone (71 %) pass the opened tokens alone (67 %) past 64k, with the normal read still only 0.001 better than
   at 8 tokens in every bucket. So a screen of the summaries is judged at 128k and beyond, on what only they
   carry, and the size on the normal read where 512 opened tokens are a thin sample. No natural-document test
   existed past 128k; built the same day: LongDocs-lite's 7 held-out documents at 256k and LongBench v2's prose
   texts (12 of 512k – 1M tokens, 3 past 1M), read window by window on a home card (`Cache/ops/doc_stream.py`;
   marks in the E41 log, 10:22 UTC; results on 24 December). The reader was checked on one 128k book against the
   whole forward: the normal read within 0.0005 nats a token in every position bucket, the summaries-only read
   within 0.003 (on the merged `dev` code, about twice as fast at 1M, which the streamed runs use).
6. **Against Qwen3.5-0.8B on RULER, over half of the gap is identifiers and chains, a matter of data the rows
   never had** (2026-12-23; the comparison tier's first like-for-like 64k number: ours 44.4 ± 1.4, Qwen 68.8; at
   16k 48.8 and 79.0). Three of the 13 tasks carry 56 % of the gap at 16k and 64 % at 64k: one long ID to copy
   (ours 28 / 27, Qwen 100 / 99), long IDs looked up by long IDs (9 / 9 against 92 / 74), a chain of names with
   one value (2 / 1 against 68 / 66). The other ten tasks together are 13 of the 30 points at 16k and 9 of the
   24 at 64k, and on two of them at 64k ours is ahead (one pair among many alike 70 against 62; most common words 11 against 5). The
   replies say why: on the one-ID task 73 of 100 hold no value at all, while a reply that begins the value is
   right every time (and 99.7 % of a long value's later tokens are right once its first is given); with IDs as
   keys 71 of 100 give another pair's ID. The recall rows' longest value is a 10-character identifier, no fact is
   keyed by a code, and the long stage of the screens holds no recall rows at all. So the first try is data
   (N12): a tenth of the long rows as recall rows with long identifiers as values and as keys, in none of the
   evals' words or shapes. The chain task is left out of it: state rows taught the form of a chain's answer and
   not the tracking (part E), so it needs its own design (short worked chains first, then stretched).

**J. The last long stage, on one page (v3.2, 2026-12-26; v3.1 2026-12-26; v3.0 2026-12-25; measured on home cards; E41 log of 24 – 26 December).**
600 rows of 128k from the interim model (C2rep50), 1,200 steps, Muon 3e-4 / AdamW 2e-5 decaying, two fifths of the
rows read through the summaries alone (B2), read at 4 tokens a summary in the long stages and in the 0.5B (v2.6).
1. **Rows, 0.75 natural long documents** as in B3 (books .3375, US GPO .15, open-access books .1125, PDFs .075,
   repository code .0525, arXiv .0225: the control's weights × 0.75; v3.1 had 0.85, v3.0 0.80).
2. **A tenth cold-item rows** (N14): facts planted in public-domain books, long identifiers among the values and
   keys, three quarters of a row's single facts asked once more inside the document (a statement to complete, our
   quiz form, or a question with its answer line; half with a back-reference in our own words), lists and keys at
   the row's end. None of the tests' words or templates.
3. **A twentieth plot rows** (N16; a tenth in v3.0, halved by N20): DuoRC SelfRC film plots (MIT) under their titles, two to four of a plot's questions
   people wrote, asked cold between later plots or at the row's end. Never SQuAD, HotpotQA, TriviaQA, BoolQ or MuSiQue.
4. **A tenth worked maths solutions** (N22; N7 had a fifth): OpenMathReasoning solutions, each a long written chain
   of steps and its answer (`m21xl128_mixcomp4_home`, source `trace_omr`).
5. **At test time** the reading layer's log-length scale and the carry (part F, R2).

**Measured** (N20 against the control's two seeds): RULER 16k 56.7 against 48.8 / 50.1 (+7.9 [+6.1, +9.8] and
+6.6 [+4.9, +8.5] paired); SQuAD 29.1 against 18.1 / 17.8, HotpotQA 21 against 14 / 14; held-out cold items 83 – 86 %
whole right, held-out plot questions 26.5 % from far (12.8); core 50.16 against 47.86 / 47.38; the far read 28 / 27 /
27 later digits of 28 at 512k / 1M / 2M (28 / 26 / 26); the summaries' share at 64k 57 % (57); the frequent-words task
36.0 (38.0 / 36.7) and the 64k documents +0.0002 nats a token, both at the control. **Against v3.0's tenth of plots
(N19):** the passages about four points lower (SQuAD 33.4, HotpotQA 25), the plot questions from far 29.2, the costs
gone (frequent words 23.7, the 64k documents +0.0022). **With the worked solutions (N22, v3.2, against N20 at the
same seed):** RULER 16k 59.7, +2.99 [+1.53, +4.53] paired, +2.49 [+1.02, +4.02] on the twelve tasks without the long
ID (frequent words 36.0 → 51.7, multiquery +5.2, common words +2.6); the 64k documents +0.0010 against the control;
core 50.10; cold items 80 – 86 %, plot questions from far 26.7 %, SQuAD 29.8, HotpotQA 24. The summaries' share on
held-out solutions 62 → 69 % comes from the full read's gain falling (0.247 → 0.221 nats a token on solution text the
model now predicts better); what the summaries carry stays 0.152 against 0.153.
**Tried on these rows and not taken:** rows chosen by their
far dependency (N9; +2.5 and +1.9 RULER at matched seeds on plain rows) add +0.8 [−0.5, +2.0] on the twelve tasks on
top of these rows and cost the 64k documents +0.0025 (N21): not taken. **Left out after their screens:** chains of names (N15),
report summaries (N17), near restatements (N13), woven rows (N11); long-ID recall rows alone (N12) are inside item 2. **Measuring rule:** the one long ID flips between seeds (the
control 28 and 59), so a row kind is judged on the paired mean and the other twelve tasks. **Open:** no row kind on this page has made the summaries carry more on their own: their share at 64k stays
57 – 58.5 % and RULER read through them 8.0 – 9.5 in N19 – N22 (E41 log, 26 December 22:22 UTC). Read through the
summaries alone, held-out cold items more than 64k back are right 13.7 – 14.9 % (the control 12.6; the normal read
72.5 – 73.8 against 60.3) and plot questions 4.6 – 5.2 % (1.3; normal 23.6 – 24.5 against 11.3): the question rows
teach the exact read. At the summaries' present size the data levers are spent; a summary that carries the answer
needs a change to what it holds (E41 log, 26 December 22:55 UTC).
**At 512k – 1M on held-out real text** (the control, E41 log 26 December 23:05 UTC): the far gain keeps growing
with distance (0.29 → 0.37 nats a token from 32k – 64k to 256k – 512k back on 12 texts; 1.03 on 3 texts of 1M),
the opened tokens carry 69 – 90 % of it, and 4 tokens a summary beat 8 in the normal read by 0.004 / 0.012 / 0.018
at 128k – 256k / 256k – 512k / 512k – 1M (nothing at 64k). The summaries' job at length is the routing; screens of
the summaries are judged at 512k – 1M from now on.
Part J v3.2 against the control there (E41 log 27 December 03:16 UTC): 0.0095 nats a token worse at 256k – 512k
back on 12 texts [+0.0036, +0.0174], level to 128k; 2 tokens a summary beat 4 by 0.003 at 256k – 512k and lose by
0.002 at 512k – 1M, so 4 tokens stay. Two seeds of the control differ by 0.0072 there (E41 log 27 December
04:47 UTC), so part J's 0.0095 is seed noise, and the worked solutions add nothing at length (−0.0005). Trained
models compared past 256k need ≥ 0.015 nats a token or two seeds; a test-time switch on one model keeps its interval.
The read's width at length (E41 log 27 December 07:39 UTC): following 128 nodes a level instead of 64 reads the far
past 0.0071 nats a token better at 256k – 512k (12 of 12 texts; 0.003 at 128k – 256k, 0 at 64k), all through the
summaries (their share 42 → 53 %), for 1.8 × the read time: at length the summaries' read misses nodes, so the
width grows with the length read, and the next lever for the summaries is routing (an objective on the routing
scores, so a fixed width finds what a wider one finds). Wider still and at 1M: queued.
What a summary holds (E41 log 27 December 07:53 UTC, a test-time proxy): a rank-1 value correction (+128 numbers)
ties halving at 8 tokens and trails it at 4 (−3.4 points against 2 tokens at equal memory); halving stays the
content lever, rank 1 only a way to buy some of it without more entries to scan.
Grouping a block's tokens by keys and values (a free proxy gain of +5.4) loses in nats at 64k: the share −1.2 points,
the normal read +0.0011 (E41 log 27 December). The cause is the reader's fit to key-grouped summaries, not a worse
index: with every node followed the value-aware groups lose more (+0.0134 nats a token summaries-only, 52 of 55
documents), and at 64k following every node is no better than the trained descent (E41 log 27 December 19:08 UTC).
Only a run trained on such groups can judge them; their summaries' spread is not the cause (within 2 – 4 % of
key-only groups). Routing as a limit is measured at 256k and beyond.
At 1M the wider read pays more again (−0.0088 nats a token at 512k – 1M, 3 of 3 texts): the release reads with a
width set as a share of the tree, and training's routing (16 nodes a level on 128k rows) is the next lever.
256 nodes add as much again at 256k – 512k (−0.0133 against 64, 10 of 12 texts; 2.4× the read time): the
trained routing leaves at least 0.013 nats a token on the table at 512k; the ceiling (512, 1024 nodes) is being measured.
At 4M the wider read (128 nodes) leaves exact recall where it was (11 of 28 later digits against 12; the carry
gives 23): the width pays in the summaries' gist far back, while exact digits come through the scanned tokens and
the query, where the carry is the lever.
512 nodes pay as much again (−0.0197 against 64 at 256k – 512k, 11 of 12; each doubling ≈ 0.0065): a query
follows one set of nodes for all its heads, ranked by the largest raw estimate over the heads; whether a
fairer pooling at 64 recovers the gain is being measured (E41 log 27 December 15:38 UTC).
1024 nodes add little more (−0.0014 against 512 at 256k – 512k, not resolved; +0.002 in each nearer bucket): the
width's gain at 512k ends near 512 nodes, ≈ 0.020 nats a token against the release's 64. That is the room a trained
routing has at this tree, and it has to come without the near cost a wide read pays (E41 log 27 December 17:18 UTC).
Ranking nodes fairly across the heads (each head's share of its own mass) gains 0.0025 at 256k – 512k at the
release's 64 (12 of 12 texts, better in every bucket, no time cost): about a seventh of the width's 0.020. The rest of
the miss is in each head's own ranking, the node's own estimate, which is what a routing loss has to train
(E41 log 27 December 18:20 UTC).
That estimate (a node's mean key, spread and size) cannot be fixed by recalibration: three fitted numbers a level
close 0 – 3 % of its gap to the exact ranking, scoring a node by its children closes a third to a half. A node of 32 –
256 tokens needs more than one key for routing; the exact ranking (its concepts' scores summed up the tree) is the
target, and the scan already computes those scores (E41 log 27 December 18:44 UTC).
Read with that exact ranking at the release's 64, the far loss falls 0.0048 nats a token at 256k – 512k (12 of 12
texts, better in every bucket, no near cost): a quarter of the 0.020 that 512 nodes buy. It needs the heads pooled
by their shares: pooled by the largest head, as released, the exact ranking changes nothing in the normal read (E41
log 27 December 22:36 UTC), so a trained routing and the head pooling go together.
Past the scan's reach the routing is the whole read: without the scan of every concept, a walk down by a node's own
estimate loses 0.010 – 0.018 nats a token; routed by its concepts' mass it gains 0.027 back and beats the scanned
read by 0.009 at 256k – 512k (12 of 12 texts) for a read whose cost grows with the nodes followed, not the
concepts held (E41 log 27 December 23:11 UTC). Training the routing to the concepts' mass is the 10M read's lever, and a test-time lookahead already takes it at 512k: a node scored by its children's own estimates, no scan, takes 69 % of that gain and ties the scanned read at 256k – 512k (E41 log 28 December 01:23 UTC), and by its grandchildren's 96 %, 0.010 better than the scanned read far back and within 0.001 of the exact ranking (E41 log 28 December 04:04 UTC); a trained routing is worth ≈ 0.001 at 512k, the scan 0.001 – 0.002 at 32k, and at 1M (3 texts, a direction) two levels still add over one, and the walk beats the scanned read by 0.030 at 512k – 1M, the gap growing with length (E41 log 28 December 05:10 UTC), and it finds more planted numbers than the scanned read, 7 of 8 against 4 at 512k and 6 against 2 at 1M (E41 log 28 December 08:07 UTC): the read to build and train for 10M is the walk, not the scan. The rest is coverage, not
choice: at 512k a head's mass is spread over more nodes than 64 can hold. So the summaries' training has two
targets: the routing (prize ≈ 0.005 at 64, target the concepts' mass), and a wide read at length without the near
cost, trained with the width it is read with (E41 log 27 December 21:22 UTC).

**E. Open experiments.** (1) State-tracking facts inside natural documents (bAbI-style "Mary went to the kitchen",
which a notebook can hold, unlike random IDs) as summary-stage data: our model is at chance on BABILong from 4k (and
40 % on its easiest task with no filler), the reasoning skill missing. Built 2026-12-06 (state rows: an invented
cast moving between towns and passing objects inside book spans, questions about the final state, none of
BABILong's words; `scripts/build_reasoning_rows.py --only state_128k`) and queued as a 1,500-row screen at 15 % of
the mixed pool, tests about 8 December; the marks are in the E41 log. **Closed 2026-12-09: failed (G4).** (2) The
continued-pre-training checkpoints every 10B tokens (does language skill grow without losing the notebook): the
trunk checkpoints lose the long read by design (no long sources, 4k rows), so each is also judged through a short
cool-down probe (G3). (3) The transfer above. (4) The summary recipe inside C1's decay (G3, running). (5) Reasoning
over facts read in a long text, in a form that cannot be shortcut (G4): worked chains on short texts first, then
stretched, scored by whole answers against the shortcut floors.

---

## 1. Where we stand (measured)

**The protocol every 150M model of ours has had** (`data/mix_recipes/m21_mix_v4.json`, then E41's 256k stage):

| stage | rows | tokens | data |
|---|---|---|---|
| 1 | 4k | 8.0B | Nemotron-CC-v2 High-Quality 30 %, its Diverse-QA rewrites 22 %, dclm-edu 12 %, Stack-Edu files 10 %, Nemotron wiki rewrites 8 %, Nemotron-CC-Math 8 %, RQA 6 %, math textbooks 4 % |
| 2 | 16k | 3.0B | long PDFs 19 %, books 12 %, code repos 12 %, arXiv/DOAB/USGPO/Hansard 14 %, web replay 20 %, infinibyte 7 %, synthetic multi-hop / lookup / recall 12 %, chat 4 % |
| 3 | 64k | 0.5B | PDFs 25 %, books 25 %, code repos 15 %, arXiv/DOAB/USGPO 10 %, synthetic 20 %, web 5 % |
| 4 (E41) | 256k | 0.3B | whole books / DOAB / USGPO 40 %, planted-fact recall rows 25 %, packed PDFs / repos / arXiv / multi-hop / lookup 35 %; **no short replay** |

Muon on the matrices (peak 0.01 in stages 1–2, a tenth at 64k, 0.003 → a tenth in E41's 256k stage), AdamW on the
rest, SmolLM2 tokenizer, 141.5M weights (148.5M with the tree reasoner). 11.8B tokens in all.

**What the summaries carry today** (run 8, the best tree model; 55 real documents of 64k, the last 4,096 tokens
scored; nats per token, lower is better; each row against the normal read 2.2803):

| read | change |
|---|---|
| memory off (window only) | +0.294 |
| summaries only (no exact tokens opened) | +0.242 |
| last 1k tokens only (a plain cut) | +0.156 |
| summaries off (opened tokens kept) | +0.068 |

So the summaries alone are worth 0.05 nats against no memory at all, and they lose to a plain cut by 0.09. At
10M tokens a reader opens 0.005 % of the text; the summaries must carry nearly everything there, and for one agent
to hand its tree to another.

**What we tried to make them carry content, and what happened:**
- **Closed-book rows** (NCM's nested dropout in our form: rows that may read summaries only, cut at a drawn level),
  everything training. Runs 2 and 4–7. They cost the exact lookups (RULER's long value 0.97 → 0.28 in run 2) and moved
  the summaries little (summaries-only 0.015 better with a fifth of such rows, run 7 against run 8). Dropped in
  runs 8–9.
- **A learned writer** (the reasoner's corrections) **with the next-concept loss**, everything training at a full
  stage's rates (run 3): the normal read fell behind (held-out 2.330 against 2.308 at step 200); stopped. Back in
  run 10 (2026-11-29 09:28-18:23 UTC) with the next-concept loss kept off the reasoned states: a near tie with
  run 8 on its node (documents worse by 0.002-0.0035, RULER level or up to 0.015 better); its summaries-only read,
  the measure that decides it, is queued on Odra.
- **Writer-only summary stage, first round** (2026-11-29, home screens): the arms inherited run 10's next-concept
  and route losses, which made ~1.5 of the 3.1 step loss when only the writer trains, so the writer learned to
  predict the next concept rather than to be read: summaries-only 0.038 worse than run 8, the normal read 0.022
  worse. Rerun without them (the `_pure` arms): the next-word arm missed again (2026-11-30 00:12 UTC:
  summaries-only 0.032 worse, the normal read 0.022 worse, in every source), so the cause is the objective, not
  the extra losses. Run 8's 256k stage already trained these reads with every weight learning; through a frozen
  reader the next word gives the writer little signal (summaries alone are worth 0.052 of the far read's 0.294).
  The KL and distillation writer screens missed as well (E41 log, 2026-11-30 02:55 UTC). The oracle ceiling
  (summaries tuned per document) ran on 2026-11-30 and gave none: free per-document corrections overfit both
  next-word and KL tuning (held-out summaries-only −0.032 at step 5, +0.022 at step 40; E41 log 15:20 UTC, §3).
- **Wide summaries** (a value per head): home screen, no harm and no gain in 230 steps.
- **Data:** planted-fact share 0.25 against 0.05 moves single lookups by ≤ 0.02 at full scale (runs 8, 9).

The common thread: in every training row the exact tokens are within reach, so the next-word loss is satisfied
without the summaries; and when we forced summaries-only rows, the whole model, reader included, moved to cope,
which cost the exact read.

---

## 2. What the strongest open models do (published)

From Kimi K2 / K3, Qwen3 / 3.5, GLM-4.5 / 5, DeepSeek-V3 / V3.2 / V4, OLMo 3, SmolLM2 / 3, Gemma 3, Nemotron
Nano 2 / 3 Nano, Granite 4.0 Nano, LFM2, MobileLLM-R1 / Pro. The lessons that apply to a 150M model at 10–80B tokens,
in order of expected gain:

1. **Synthetic long tasks give the largest long-context gains.** Nemotron Nano 2: RULER-128k 70.2 → 79.0 with
   synthetic document-QA in the 256k stage, 81.0 at 512k ([2508.14444](https://arxiv.org/html/2508.14444v3)); OLMo 3
   (CWE 3.9 %, REX 12.2 % of the long stage), GLM-5 (MRCR-like rows), Kimi K3 (shuffled joined documents that need
   the full 1M) all add them. Counter-evidence: SmolLM3 found that upsampling natural long data did not lift RULER.
2. **Long stages keep a majority of short rows.** Long data is 34 % of OLMo 3's long stage, 40 % of SmolLM2's, 21 %
   of Nemotron 3's; ProLong found 60 / 40 best and 100 % long "significantly hurts"
   ([2410.02660](https://arxiv.org/abs/2410.02660)); flipping OLMo 3's ratio cost 2.5 points on short tasks
   ([2512.13961](https://arxiv.org/abs/2512.13961)). Mixed 512k + 4k rows beat 512k alone (Nemotron 3).
3. **Train on longer rows than you test.** 512k rows beat 256k and 128k because fewer documents are cut (Nemotron
   Nano 2, ProLong). Best-fit packing with per-document masking (OLMo 3, DeepSeek-V4).
4. **Warm up a cheap selector against the full attention before going sparse.** DeepSeek-V3.2: only the indexer
   trains, by KL to the summed main attention, 1,000 steps, 2.1B tokens at LR 1e-3; then everything trains with
   the indexer's input detached ([2512.02556](https://arxiv.org/html/2512.02556)). GLM-5: the same warm-up, then
   only 20B tokens of sparse adaptation ([2602.15763](https://arxiv.org/html/2602.15763v2)).
5. **High-quality and reasoning data go in the decay, the mix chosen by cheap anneals.** OLMo 3's 100B Dolmino:
   web 27.5, code 20, math 19.2, QA 13.9, thinking traces 8.3, instructions 6.1, PDFs 5 (%), picked by 10B
   "microanneals". SmolLM3: 35B reasoning traces × 4 epochs. But SmolLM2's 135M / 360M did best with one stage of
   high-quality data and no anneal ([2502.02737](https://arxiv.org/abs/2502.02737)).
6. **Rewrite rather than repeat.** Ten rephrasings seen once beat ten epochs of raw text (Kimi K2, SimpleQA
   23.8 → 28.9, [2507.20534](https://arxiv.org/html/2507.20534)); Nemotron-CC's high-quality + rewrites +5.6 MMLU
   over DCLM ([2412.02595](https://arxiv.org/abs/2412.02595)); FinePhrase's table format +3.4 over DCLM at 1.2B
   ([2604.13977](https://arxiv.org/abs/2604.13977)). Keep synthetic text ≤ ~50 %.
7. **Logit distillation from a bigger model is risky at our size**: it hurt a 330M student with 9B / 32B teachers;
   it works when the student is ≥ ~10 % of the teacher ([2410.16215](https://arxiv.org/html/2410.16215)); Gemma 2
   still gained at 200M. Only worth it with a teacher that shares our tokenizer (SmolLM2-360M / 1.7B) and only if
   compute allows (a 1.7B teacher's forward costs ~4× our training step).
8. **Positions:** NoPE or partial RoPE on the long layers is spreading (Kimi K3, Granite-H, Nemotron 3, SmolLM3).
   Our reading layers are already NoPE.
9. **Muon's edge is small at small scale** (about 1.3× at 0.1B, [2509.02046](https://arxiv.org/abs/2509.02046));
   matrices only, momentum 0.95, WD 0.1. WSD with a 10–20 % decay is the norm; it lets long stages branch before
   the final decay.
10. **Data quality can stand in for scale.** MobileLLM-R1-950M beats Qwen3-0.6B on common sense with 4.2T tokens
    against 36T ([2509.24945](https://arxiv.org/html/2509.24945v3)). Our rivals saw 2–36T tokens; we saw 0.012T:
    short-text knowledge gaps are a data budget, not a design flaw.

**Scan of 2026-12-19 (releases of August – December 2026; several only as cards or abstracts).**
11. **Two frontier designs converge on ours.** Qwen4's sparse attention averages keys over 4-token groups and keeps
    up to 512 groups per query ([card](https://huggingface.co/Qwen/Qwen4-35B-A3B)): our concepts (the mean of ≈ 8
    member keys, re-rank 512). GLM-5.4 runs its layers twice and the second pass reuses the first pass's sparse
    picks, converted from the trained model by continued training ([docs](https://docs.z.ai/guides/llm/glm-5.4)):
    our carry, trained. So N6's "carry as a training-time read" has a precedent at scale.
12. **Long context at the frontier is hybrid and stops at 1M.** Linear attention with sparse full attention every
    4th–8th layer (Qwen4 3:1, Kimi K3 3:1, the next OLMo 7:1, Olmicro 4:1 already at 275M with no positions and 64k
    rows, [blog](https://huggingface.co/blog/allenai/olmicro)); DeepSeek V4.1 and Kimi K3 reach 1M. No lab reports
    training rows past 1M; 10M stays ours to show.
13. **Reasoning traces belong in the trunk from the start, at our size.** Olmo-3 150M on 10B tokens: a 10–20 %
    reasoning share is best, and delaying it hurts steadily ([2611.19042](https://arxiv.org/html/2611.19042v1)); at
    1.7B, traces in pre-training are what later reasoning fine-tuning builds on
    ([2612.10296](https://arxiv.org/abs/2612.10296)). Our trunk (`m21mix_v5`) has none: question-answer rewrites
    17 %, maths 10 %, reasoning-QA 4 %, no worked traces. (Our 2026-12-10 anneal moved short QA / maths into the
    decay, not traces, and changed nothing.)
14. **RL works on small models, but labs finish their smallest with distillation.** GRPO on a 1B base helps from
    ≈ 4B training tokens (GSM8K 2 → 18 %, keeping general skills where fine-tuning eroded them;
    [2606.04272](https://arxiv.org/html/2606.04272v1)); 400 RL steps doubled MATH-500 at 275M (Olmicro, blog only);
    MobileLLM-R1.5-140M used on-policy distillation instead ([card](https://huggingface.co/facebook/MobileLLM-R1.5-140M)).
15. **RL that rewards memory.** TAMTRL, the one result below 1B (Qwen3-0.6B): a chunk-by-chunk memory writer whose
    per-step reward is the answer's probability given the chunk times the outcome beats MemAgent, 39.3 against 37.3
    on 7 benchmarks ([2603.21663](https://arxiv.org/html/2603.21663v1)). MEMENTO (8B): notes written in hindsight,
    then RL; book questions to 2.5M tokens 36.9 → 67.8 % with at most 20k tokens in view
    ([2611.00244](https://arxiv.org/abs/2611.00244)). RECAP rewards a summary by how little the model's later behaviour
    changes against the full context ([2611.31258](https://arxiv.org/abs/2611.31258)) — the differentiable form of
    that (the normal read as the summaries' teacher) failed here (part 0, B2), because our summaries already get the
    exact gradient. CompactionRL (Zhipu) trains summary writing and the task jointly
    ([2607.05378](https://arxiv.org/abs/2607.05378)). Caution: a compaction study found no strategy beating the
    model's default self-summary ([2610.31778](https://arxiv.org/abs/2610.31778)).
16. **Token budgets of current small open models.** Olmicro 275M: 623B tokens (≈ 2,300 a weight), 100B of them in
    64k rows; 810M: 1.62T ([card](https://huggingface.co/allenai/olmicro-275m-base)).
17. **Choose long rows by how much their far past matters, scored by a model's own long against short read.**
    LongPPL key-token density on the front half (Jia et al. 2026, [2610.24469](https://arxiv.org/abs/2610.24469),
    Qwen2.5-3B at 128k, three seeds): +3.3 RULER / +4.5 HELMET over random long documents, gains mostly in
    retrieval, short tasks unchanged; perplexity, gzip and an LLM judge do not beat random. LongFilter
    ([2510.25804](https://arxiv.org/abs/2510.25804)): 1.5B filtered tokens match 3 – 4B unfiltered. **Measured here
    (N9, 2026-12-22, 141M, 600 rows of 128k):** the most-dependent 40 % per source +2.5 RULER-16k points over random
    rows, the least-dependent 40 % −2.0, while the summaries-only read did not move in either arm: a retrieval
    lever, not a summaries one. Read summaries-only, RULER falls to 7 – 8 for every model and the +2.5 is gone
    (−0.0 [−0.8, +0.7]): the gain is in opening and copying the right tokens. At our scale the score picks
    repetition too (DOAB, USGPO), so a duplicate filter belongs before it.

---

## 3. How others make summaries carry content (published)

The finding that matters most for us: **the methods with the strongest evidence train the cheap read to imitate
the expensive read, with only the summary writer learning.** Reconstruction losses and LM-only training come second.

| method | objective and protocol | evidence that it works |
|---|---|---|
| Compressive Transformer ([1911.05507](https://ar5iv.labs.arxiv.org/html/1911.05507)) | the compressed memory must reproduce the old memories' attention outputs; the compressor trains only on that loss | enwik8 bits per char 0.973 against 0.982 mean pooling, 0.984 autoencoding, 0.996 task loss alone |
| KV-Distill ([2503.10337](https://arxiv.org/html/2503.10337v1)) | kept-and-rewritten tokens under a frozen base; 0.6 forward + 0.4 reverse KL to the uncompressed model; kept share sampled 0.1–80 % | SQuAD 87.6 → 86.0 at 20 % kept; KL 86.0 against autoencoding+LM 79.1 |
| Cartridges ([2506.06266](https://arxiv.org/html/2506.06266)) | a trained KV cache, frozen model; per-token KL to the model with the corpus in context | KL beats next-token training on the same data by +8.6 chrF; matches in-context with 38.6× less memory |
| Still (2026, [2606.07878](https://arxiv.org/html/2606.07878)) | per-layer compactor, frozen base, forward KL on answer tokens of synthetic questions | beats KV-Distill in 16 of 18 RULER cells |
| xRAG ([2405.13792](https://arxiv.org/html/2405.13792)) | projector only; paraphrase stage, then NLL + 2·KL to a full-text teacher | without the KL 41.5 against 44.6 |
| DeepSeek-V3.2 sparse attention | indexer only, KL to dense attention (warm-up), then joint with the indexer detached | the frontier recipe for a learned selector |
| Attention Matching ([2602.16284](https://arxiv.org/html/2602.16284v1)) | no training: a per-key bias matches attention mass, values fit to attention outputs | up to 50× with little loss; compacted blocks are systematically under-weighted without the bias |
| ICAE, 500xCompressor, REFRAG | autoencoding with a frozen decoder, then continuation / QA | strong at 4–8×; REFRAG calls its 1→L chunk curriculum "essential" |
| Activation Beacon ([2401.03462](https://arxiv.org/html/2401.03462)) | frozen LLM, beacons trained by LM loss; compression ratio sampled per chunk | per-chunk ratio 40.5 against per-row 37.7 |
| NCM ([2610.14162](https://arxiv.org/html/2610.14162v1)) | residual levels trained by reconstruction with nested dropout, then frozen under the generator | 98.8–99.99 % reconstruction; no ablation of the nested dropout |
| HSA ([2511.23319](https://arxiv.org/html/2511.23319v1)) | 64-token chunks summarised by a CLS token, LM loss | > 90 % retrieval to 16M tokens; a 4k window trained from scratch starves the far path of gradient |

Two cautions: none of these measures content at 64–512 tokens per node, and all distillation results are with
frozen 4–8B readers, not a 150M model.

**Measured on our tree, 2026-11-30.** (1) *Train the read you test.* Every summaries-only training read in runs
1–12 and the summary screens drew a cut level and a bound from one number, so the read the release tests score
(every level, 64 nodes each, nothing opened) was never trained; writer-only training on the drawn read damaged
both reads, more the longer it ran (home screen: normal +0.019, summaries-only +0.042 nats; run 12 at full scale:
+0.033 and +0.107, RULER 0.396 → 0.365). The switch `tree_closed_read sumonly` makes every summaries-only training
read the tests' read. (2) *Per-document tuning of the summaries is not a ceiling.* Free corrections to one
document's summaries, tuned on its middle and scored on its held-out last 4,096 tokens: by next word they
memorise the tuned stretch (gutenberg: tuned −0.35, held-out +0.08 worse by step 40), as Cartridges found; matched
to the normal read (KL) the loss falls 70 % but the held-out gain is transient (−0.032 at step 5, +0.022 at step
40, mean of five sources). The corrections have far more freedom than one document constrains; only an amortised
writer (shared over documents) can generalise. (3) *Train the reader with the summaries, not the writer alone.*
Four screens from run 8's final, 360 rows of 64k, each with the tests' read (64k documents, against run 8):

| what trains | objective | normal read | summaries-only | against its drawn-read twin |
|---|---|---|---|---|
| writer only | next word, half the rows summaries-only | +0.021 | +0.006 | summaries-only −0.026 |
| writer only | KL to the normal read | +0.014 | −0.008 (ns) | summaries-only −0.049 |
| writer + reading layer | KL to the normal read | +0.013 | −0.011 | — |
| **everything** | next word, a fifth of the rows summaries-only | **+0.001** | **−0.016** (every source; 128k alike) | — |

Changing the summaries under a frozen reader moves the normal read's walk down the tree, whatever the objective;
training every weight with a share of summaries-only rows read as the tests read improves the summaries-only read
and keeps the normal read (RULER's 16k multi-key lookup no worse). Writer-only staging (DeepSeek-V3.2's indexer
warm-up, NCM's frozen generator) does not carry over to a tree whose summaries also route the normal read.

**Selectors that hold far past their training length (literature check, 2026-12-06).** Our 1M misses are routing
or reading errors that grow with the number of candidates (one answer token in fourteen at 512k, one in seven at
1M; eight times the re-rank candidates change nothing), and a 512k training row does not fit a 48 GB card. What
the published selectors do about many more candidates than training showed:

| method | how the selector learns | trained → tested |
|---|---|---|
| Focused Transformer ([2307.03170](https://arxiv.org/html/2307.03170v2)) | the memory layer's one softmax also holds the previous windows of d − 1 *other* documents of the batch (negatives), LM loss only, nothing detached; d = 2, then d = 64 for the last tenth | 8k → passkey 94.5 % at 100k, 73 % at 256k; d = 1 decays with length |
| GCA / DRT ([2410.01651](https://arxiv.org/html/2410.01651v4)), HSA ([2510.17196](https://arxiv.org/html/2510.17196v2), [2511.23319](https://arxiv.org/html/2511.23319v1)) | the chunks' outputs are fused by a softmax (or stick-breaking) over their retrieval scores, so the score gets the LM gradient; a small top-k in training (HSA: top-8 at 32M 79.8 against top-64 69.7) | 4–16k → 16–32M |
| RecSA (preprint, [2611.07232](https://arxiv.org/html/2611.07232)) | a tree of summary keys sharing one softmax with exact tokens; the key = mean of the children's keys + a small MLP term, KL-distilled from a frozen dense teacher's *subtree attention mass* over the student's own candidates, no gradient through the choice; a shift penalty on the MLP term | Qwen3-4B, 0.62B tokens at 32k → RULER 60.5 at 1M (best rival 40.0), 49.3 at 2M; the MLP term's gain grows with length (3.3 points at 131k, 23.4 at 1M); trained by the LM loss instead it scored below mean pooling |
| DeepSeek-V3.2 DSA ([2512.02556](https://arxiv.org/html/2512.02556v1)) | indexer KL to head-summed attention, dense warm-up, then only over the selected set, input detached | 128k; nothing reported past it |
| SSMax ([2501.19399](https://arxiv.org/html/2501.19399)), ASEntmax ([2506.16640](https://arxiv.org/html/2506.16640v4)) | attention logits scaled by s·log n (learned s per head) against dilution as n grows | 2k → 16k needle 0.8 % (softmax) → 75 % → 97 %; best from the start |

For our tree: the summaries are averaged keys (the mass estimate), not a learned pooler, and the choice is hard,
so the only gradient a token key gets is from the softmax over the places opened, which are the hardest
negatives a 256k row offers. Three ways to train for 1M-scale competition without 1M rows: (a) distractor places
from other rows in the reading layer's choice and softmax during training (the Focused Transformer's cross-batch,
d raised late); (b) the choice's score in the forward (a softmax over the chosen concepts' scores weighting their
tokens, as GCA / HSA), so routing learns from the LM loss; (c) a routing KL: for sampled queries, the scan's
distribution over the candidate concepts matched to the exact attention mass of their member tokens (RecSA, DSA),
the reader not frozen (writer-only training failed here). A log-length scale of the read's logits (SSMax) is a
test-time check first. The 1M diagnosis (opened or not, per answer token) picks among them.

**How many tokens a summary may hold (measured here and published, 2026-12-22).** Every data and objective change
at 141M left the summaries' share of the far gain where it was (55 – 59 % on the release test's 64k documents), so
the room probe changed only the size of a summary, at test time, on N7's control weights (summaries-only read,
the release test's 55 documents, nothing trained): **8 tokens a summary (as trained) 56.7 %, 4 tokens 74.3 %,
2 tokens 85.2 %, 1 token 91.0 %**, every source alike, the normal read within +0.0014. Following every node of
the tree instead (8 tokens a summary everywhere, 18 documents) changed nothing (+0.0007 nats): a query's 64 followed
level-2 nodes, about 4,096 tokens read at leaf size, already hold what the far read uses, and what it loses is the
detail inside those places. The matched control agrees on all 55 documents: finer summaries also double the leaf
entries a query reads, but reading those same 1,024 or 2,048 entries at 8 tokens each (128 or 256 nodes followed)
gives 57.7 % and 57.6 %, +1 point where 4 and 2 tokens a summary give +18 and +29.
So the leaf summary's size, not the upper levels, the routing or the width of the read, is the limit. This is
the summary's rate–distortion curve, not a free gain: a 1-token summary is the token itself, each halving doubles
the leaf entries stored and scanned, and the normal read gains nothing at 64k. Published curves agree: about 4× is close to free and each doubling past it costs
(gist tokens on Llama-3.1-8B, [2412.17483](https://arxiv.org/abs/2412.17483): 46.2 / 40.7 / 34.9 / 31.0 on long
tasks at 4 / 8 / 16 / 32×, full attention 55.6, recall falling fastest; ICAE: 4× near lossless, 8× "much less
satisfactory"; ShadowKV's mean-key landmarks lose accuracy past 8 tokens a chunk; Multipole attention's centroid
read, our read rule, stops improving at 16 – 32 tokens a centroid). Two 2026 studies with trained compressors give
the same shape and the same division of labour (numbers checked against both papers, 2026-12-23). Plain mean
pooling of a trained encoder's states beats learned compression tokens at every ratio to 16×, and one model
trained on six ratios at once is within 2 F1 of a model trained for each ratio (No Mean Feat,
[2510.20797](https://arxiv.org/abs/2510.20797): Qwen3-8B, F1 74.3 with the whole context and 23.1 with none;
mean pooling 71.7 / 63.9 / 47.9 at 4 / 16 / 128×, compression tokens 67.0 / 56.2 / 47.5; all ratios minus one
ratio −1.1 / +0.8 / −2.0; Qwen3-0.6B: 61.2 / 47.6 / 29.9 of 65.4, floor 9.3). That is N10's result from the other
side: the size of a mean summary is a setting, not something to train for. And with a 0.6B encoder, a 4B decoder
and ≈ 400B tokens of compressor training, pooled vectors still lose exact strings first (LCLM,
[2606.09659](https://arxiv.org/abs/2606.09659), RULER 16k: 93.5 uncompressed, 90.9 / 85.8 / 67.0 at 4 / 8 / 16×;
at 16× the UUID needle 59, the three-key lookup 34 and the common-words count 22 against 100 / 100 / 88), and its
authors add an on-demand expansion of the compressed chunk for lookups: the summaries find the place and carry
the gist, exact tokens answer, which is the tree's read. Their encoder must see far around the group it writes
(16× at RULER 16k: 22.5 when it sees only its own 16 tokens, 50.2 with 256, 56.7 with 1,024), as our states do.
What makes a summary richer at the same size:

| method | mechanism | effect |
|---|---|---|
| InfLLM ([2402.04617](https://arxiv.org/abs/2402.04617)) | several representative keys per unit (the best-scoring tokens), not one mean | key retrieval 96.8 against 84.6 for the mean key |
| ShadowKV ([2410.21465](https://arxiv.org/abs/2410.21465)) | mean landmarks plus the chunks least like their mean kept exact | RULER 83.6 (full 85.5, Quest 76.3) |
| MuSe ([2509.10406](https://arxiv.org/abs/2509.10406)) | centroid plus a key–value covariance term applied to the query's residual | relative error 0.045 → 0.025 |
| REFRAG ([2509.01092](https://arxiv.org/abs/2509.01092)), density-aware ratios ([2603.25926](https://arxiv.org/abs/2603.25926)) | finer summaries where the text is dense, coarser elsewhere, same average | beats a uniform ratio at the same average, most at 4 – 16× |
| gist-token study | a reconstruction loss and token-importance weights in training | +4.0 / +2.9 at 4 / 8×, recall 40.6 → 62.1 at 4× |
| Activation Beacon, M3 | ratio drawn per chunk in training | needed for length extension; about neutral for mean pooling |

For our weight-free summaries (mean key, mean value, key variance) the levers are: the size itself (a training
run at 4 tokens a summary, **done 2026-12-23: it adds 0.002 – 0.004 nats to the test-time switch, RULER and the
far read do not gain, the far read at 2M takes 1.7 times as long**; part I, item 4); finer summaries only where a query
looks (the followed nodes' concepts split once more at read time from the stored keys and values: the detail
without storing finer summaries for every block); and a second vector per summary (MuSe's covariance term
at rank 1 costs what halving the size costs, so it must beat the halving to be worth it). **Measured and dropped
(2026-12-22 14:47 UTC, test time, 64k documents):** at a fixed average size, an uneven split (the grouping's
equal-share step removed, groups of 1 – 34 tokens) gives 58.6 % against 56.7 %, +1.9 points where the published
density-aware result promised its most; keeping the 16 farthest keys of a block exact (ShadowKV's lever) gives
52.6 %, because the remaining groups get coarser. For mean summaries the count is the rate: 35 / 57 / 74 / 85 /
91 % at 16 / 8 / 4 / 2 / 1 tokens, and the read does not have to widen with it (4 tokens at the trained 512
entries a query: 74.4 %).

**Where this form sits among published memories (2026-12-24 00:41 UTC; the papers read by a scout, the arithmetic of "numbers
of memory per source token" ours, widths not stated in a paper taken from the model's config).** Ours: 8 a write
(64 numbers for 8 tokens), 32 over the reading layer's four writes. Cramming 2.6 (one 4,096-vector per 1,568
tokens, found by per-sample optimisation; what limits it is the text's total surprise, about constant per model:
[2502.13063](https://arxiv.org/abs/2502.13063)); xRAG 23 (one vector per 175-token document:
[2405.13792](https://arxiv.org/abs/2405.13792)); AutoCompressors 63 – 100
([2305.14788](https://arxiv.org/abs/2305.14788)); mean-pooled windows under a trained encoder and a full-context
teacher 256 / 64 / 8 at 4 / 16 / 128× on Qwen3-0.6B, F1 61.2 / 47.6 / 29.9 against the teacher's 65.4 and 9.3 with
no context ([2510.20797](https://arxiv.org/abs/2510.20797)); REFRAG 128 – 512
([2509.01092](https://arxiv.org/abs/2509.01092)); ICAE 1,024 / 512 / 256 at 4 / 8 / 16×, BLEU 99 at 4× and "much
less satisfactory" at 8 and 16 ([2307.06945](https://arxiv.org/abs/2307.06945)); per-layer key-value memories in
the thousands (gist tokens, 500xCompressor, KV-Distill, CCM). A probe on a gist memory of Llama-3.1-8B names 77 /
40 / 19 / 10 % of the tokens at 4 / 8 / 16 / 32× with the whole model as the probe and 54 / 19 / 10 / 5 % with one
block ([2412.17483](https://arxiv.org/abs/2412.17483), Table 3); our two-layer probe names 60 % of a group's
tokens from one 64-number summary at 8×, and the four writes together hold a token among the first 8 choices
88 % of the time. Three readings. (a) The ratio is the rate in every published curve, as in ours: 4× is where
content is kept nearly whole, 8× and beyond keep the gist. (b) At 8× and beyond exact strings go first whatever
the width or the training (their needle recall for an 8-digit number 59 – 69 % at 8×, a 32-digit UUID under half;
ICAE on random text BLEU 0.2 at 4×; gist tokens fail on "phrases that must be copied verbatim"): that is the
work our opened tokens do, and no summary objective replaces it. (c) Plain means hold against learned
compressors once the encoder is trained for them (Compressive Transformer: mean pooling 0.982 bits per character
against 0.973 for its best learned compressor; [2510.20797]: pooled states beat learned compression tokens at 4×
and 16×), and ARC-Encoder reports averaging consecutive positions above k-means merging (45.5 against 38.6 at
4×: [2510.20535](https://arxiv.org/abs/2510.20535)). Ours groups by k-means on the keys: a group is three or four
short runs scattered over its block (8.4 tokens, 6.2 different ones, 2.8 kinds of token, members 271 tokens
apart end to end, 40 % of consecutive members neighbours in the text; 39 % of tokens share their group with a
copy of themselves). **Measured (2026-12-24 08:35 UTC): the grouping stays.** Consecutive spans at test time
drop the summaries' share on the 64k documents from 56.7 to 32.7 % (random groups: −2 %); their means hold
no more than the k-means groups' (content words 32.4 against 29.7, each different token once). Per number
stored the size wins (content words: 8 / 4 / 2 tokens at 64 numbers 41 / 58 / 80 %; 8 tokens at 128 / 256
numbers 43.5 / 60.5 %); the width keeps the entry count but needs a trained read. Standard read: 4 tokens.

---

## 4. The protocol, v1

The parts marked **measured** stay as they are; the rest are **proposed**, each with the experiment in section 5
that decides it.

### Stage 1 — short pretraining, 4k rows (measured, kept)
m21mix_v4's stage 1 as it is (8B tokens; Nemotron-CC high-quality + rewrites already follow lessons 6 and 10).
For a fresh model later (proposed): 10 % FinePhrase (table and math formats) in place of part of the web share,
7 % FinePDFs-Edu, synthetic text ≤ 50 %.

### Stage C — continued pre-training of the tree model (approved 2026-12-05 at $3,000; 100B tokens, launching)
Why: inside 64k the gap to the outside models is the base's training text, not the memory. SmolLM2-135M (our size)
scores 53.5 % on the core 7 tasks against our 45 %, on about 2T tokens against our 11.5B; Qwen3-0.6B is four times
larger on about 36T. Summary training moved the normal read by ±0.003; a data term of a few hundredths of a nat is
what more good tokens buy. Plan:
- **Data** (`data/mix_recipes/m21_mix_v5.json`): m21mix_v4's trunk sources built about four times larger (37B
  tokens: Nemotron-CC high-quality 12B, its synthetic diverse QA 6B, DCLM-edu 5B, FineWeb-Edu 4B, Stack-Edu code 3B
  from three times the raw files per language, Nemotron-CC math 2.5B, rewritten Wikipedia 2B, rqa 1.5B, math
  textbooks 1B). Synthetic question-answer, math and textbook sets are about 30 % of the trunk — the role reasoning
  data plays in Qwen3's, Kimi's and SmolLM3's mid-training. The earlier build made 13.8B tokens in 35 minutes for
  $0.71 on one 32-core spot node, so this build costs a few dollars.
- **Training**: from the final summary-trained model, 35B tokens in rows of 4,096 with a re-warmed, lower peak and a
  decay (continual pre-training's re-warm and re-decay, arXiv 2403.08763; the same distribution, so no replay
  needed), then 3B tokens in rows of 16,384 on m21mix_v4's decay mix with two fifths of the rows read summaries-only
  (the tests' read), then stage S at home: the mixed pool twice in different orders, souped, blended.
- **Cost and time**: the concept-memory model trained at 105.6k tokens/s at 4k on spot g6e.12xlarge (4 × L40S, about
  $8/h; E38); the tree runs 10–15 % slower, so about $19–25 per billion tokens: 35B ≈ 108 h and $650–870 on 4 cards
  (about 54 h on 8), the 16k part ≈ 14 h and $85–110, data a few dollars — about $750–1,000 in all, inside the E41
  cap (about $1,128 left). The launcher's family guard ($5,000; family spend about $4,556) must be raised to about
  $5,700 by the author.
- **Left to build before launch**: a job script that starts the 4k stage from our weights (the runner starts it
  from scratch today) with the re-warmed schedule, our final weights in S3, and a 20–30 minute check on the node
  (about $5) that confirms the speed, the loss at step 0 equal to the model's own, and resume after interruption.
- **Expected**: a clear step up on the core tasks and documents, and lookups that need language skill; not Qwen3-0.6B
  inside 64k (four times the parameters). Judged by the full release suite against run 8 and the final candidate.
- **Approved version (2026-12-05)**: the author accepted $3,000, then set $8,000 as the total AWS cap (spend then
  $4,397 by the bill, all covered by credits); the target is "the best model to beat others", reading at least
  2M tokens, with every summary-training finding. The full path:
  1. **C1, language** (cloud): 100B new tokens at 4k (m21mix_v5), then v4's decay (3B at 16k) and long phase (0.5B
     at 64k), every row a bounded read (run 8's arm), Muon peak 0.003; a checkpoint tested at home after every 10B
     tokens from 30B (documents 64k / 128k, RULER 16k, core 7, board). Spot g6e.48xlarge (8 × L40S) where available.
  2. **C2, the 256k summary stage** (cloud, `infra/aws/jobs/e41_long.sh`): 1B tokens in rows of 262,144 with two
     fifths of the rows read summaries-only as the tests read (`tree_xl_scan_rr_testread40`), on natural long
     documents only (m21mix_xl1 without its synthetic recall, multihop and lookup rows; a mix.json over the same
     shards); run 14 (0.3B, with the synthetic rows) gave −0.036 / +0.006.
  3. **C3, stage S at home** (128k rows): the mixed pool (single long documents 80 %, varied sources 20 %), two runs in
     different orders, souped; blended back toward C2's model at 85 %, or the plain soup when its normal read is
     already no worse (the 1,500-row run alone was −0.054 / −0.0013). The row count is set by the ladder now running
     (true 1,500 → 3,000 → 4,500 rows of the 4,562-row pool, 2026-12-06).
  4. **Tests**: the full release suite, the planted-number battery to **2M tokens** (64k–256k in one forward,
     512k / 1M / 2M window by window; 1M took 6 GB and 6 minutes a row), BABILong to 1M, and the outside models
     on the same rows (`scripts/e41_long_needle_hf.py`, `evaluation/babilong_eval.py`).

### Stage 2 — 16k rows (proposed change: more short replay, document QA)
- **Short replay 55 %** (today about 31 %): Nemotron-CC high-quality and dclm-edu at 4k packed into the 16k rows,
  each document read within itself.
- **Natural long 30 %**: PDFs 12, books 8, repository code 7, arXiv 3.
- **Synthetic 15 %**: multi-hop / lookup / recall (today's, 6), document-grounded QA over long documents (new, 5:
  questions about one chunk of a long document, asked at its end), hierarchical summary rows (new, 4: a chunk's
  summary written after it, from BookSum-style pairs or generated).
  *First built as N17's report rows (GAO reports with their own highlights; E41 log, 2026-12-23 22:30 UTC), at 128k, not here;
  not kept at a quarter of the rows (2026-12-25, v2.8).*

### Stage 3 — 64k rows (proposed)
Short 35, books 25, repository code 20, PDFs 5, synthetic 15 (document QA, NExtLong-style rows where hard negatives
are spliced into the document, lookups).

### Stage S — summaries-only rows inside the long stages (measured at screen size, 2026-11-30; the key change)
> **Row counts below are the launcher's step counts (corrected 2026-12-05).** Each step is 65,536 tokens, so on rows
> of 131,072 tokens a run "of N rows" read N / 2 rows: 720 → 360, 1,080 → 540, 1,440 → 720, "one full pass"
> 1,758 → 879 (half the natural pool), 3,000 → 1,500 (a third of the mixed pool). Section 0 (B) has the true counts.

Not a separate stage: in every long stage (64k and longer) **a share of the rows is read through the summaries
only, exactly as the tests read them** (every level, 64 nodes each, nothing opened; `tree_closed_read sumonly`),
the rest as run 8 reads them (bounded), and **every weight trains** by next word, one forward a step. At a fifth
of the rows (`tree_xl_scan_rr_testread`) a 360-row screen gained 0.016 on the summaries-only read over run 8 at
the normal read's +0.001 (section 3). Against run 8 continued without these rows (the control, which changed
nothing): a fifth −0.015 / +0.001, **two fifths −0.022 / +0.0025** (summaries-only / normal at 64k; 128k alike) —
two fifths pass both document marks.

The share curve bends at two fifths, and length keeps paying (2026-12-01, same screens, against the control):

| summaries-only rows | rows trained | summaries-only read | normal read |
|---|---|---|---|
| a fifth | 360 | −0.015 | +0.001 |
| two fifths | 360 | −0.022 | +0.0025 |
| three fifths | 360 | −0.028 | **+0.0056** (fails 0.003) |
| two fifths | 720 | −0.029 (vs run 8) | +0.004 (vs run 8; no 720-row control) |

The third fifth buys 0.006 for 0.003 of normal read, half the second fifth's rate; doubling the rows buys the same
0.006 at half the normal cost. The gain tracks the summaries-only rows seen, the cost tracks the share. **Share:
two fifths, held through the whole long stage; let length do the rest.** Open: the full-stage size of the gain
(run 14, the 256k stage with two fifths against run 8, from 2026-12-01 22:00 UTC). The wide writer (per-head
summary values, end to end) does not help: both reads ended worse than run 8 (two fifths: +0.015 normal, +0.012
summaries-only). The share's schedule does not matter (2026-12-02): three fifths falling to one fifth gave
−0.0236 / +0.0025 against run 8, the constant two fifths −0.0233 / +0.0028; gain and cost follow the average share.

**Where the summaries fall short is a few tokens** (2026-12-02, run 8, 15 of the test documents at 64k): the far
past lowers the loss by 0.232 nats per token and the summaries recover 0.058 of it (25 %). 5 % of the tokens hold
89 % of the summaries-only read's gap to the normal read, mostly rare names and terms the normal read copies; the
three-fifths model's gain lands on those tokens (it recovers 38 %). Plain next word spreads a summaries-only row's
signal evenly over tokens the summaries already match. Per-token weighting of the summaries-only rows by that gap
(`tree_gap_weight`, LongCE's form) does not help: two fifths weighted −0.0256 / +0.0052, one fifth weighted
−0.0175 / +0.0020, both below the line the share alone traces (2026-12-02).

**The normal read's cost is a local-text cost** (2026-12-02): it is the same with 1k, 4k or 16k of recent text and
no far past as with 64k, and it sits on tokens the far past cannot supply (three fifths vs run 8: new bigrams
+0.011, recent-window copies +0.015 nats per token; far-past copies −0.001). Summaries-only rows shift the shared
layers toward far-past guesses.

**Then blend back toward the start** (2026-12-02, the best recipe so far): every weight `0.3 · start + 0.7 · trained`
after two fifths summaries-only for 720 rows gave −0.0246 on summaries-only at +0.0012 on the normal read against
run 8 — better than two fifths alone on both reads (paired: −0.0013 and −0.0016) — and no local-text cost at all
(WiSE-FT's form, arXiv 2109.01903). The start sits at a minimum of the normal read's loss, so moving away costs it to
second order, while the summaries-only read gains to first order. So stage S is: train the summaries hard, then
blend. The blend weight: 70 % keeps the normal read within 0.0012 (−0.0246 summaries-only), 85 % within 0.0024
(−0.0270); the 720-row two-fifths model blends better than three fifths, a falling share or gap weighting. Blend a
model that continued from the start, not a sibling: run 8 + run 14 (the same 256k stage with two fifths) half each
gave only −0.0222 / +0.0022, because run 14's normal read lost training rows rather than drifted. An anchor KL to the
frozen start during training (`tree_anchor_kl`, weight 1) changed nothing.

**Train it on natural documents only, and longer** (2026-12-02 16:20 UTC). The summary stage's data matters more than
its loss shape: dropping the synthetic retrieval rows (a third of the long mix; exact random answers summaries cannot
hold, so on summaries-only rows they only teach guessing — and the sources were short, so they repeated) gave, at the
same two fifths and 720 rows, −0.0320 / +0.0020 against −0.0289 / +0.0042 with them (paired: −0.0031 and −0.0022,
both intervals clear of zero). Blended 70 % toward it: **−0.0266 summaries-only at −0.0007 on the normal read** (a tie
with run 8 that leans better, −0.0018 to +0.0004), the first recipe with no normal-read cost at all. More rows still
pay: 360 → 720 → 1,080 rows took summaries-only −0.0233 → −0.0289 → −0.0340 for normal +0.0028 → +0.0042 → +0.0050,
and the 1,080-row model blends better than the 720-row one at the same weight (−0.0039 more summaries-only, normal a
tie). So stage S is: two fifths summaries-only on natural long documents, as many rows as the stage allows, then a
70 % blend back. Keep synthetic retrieval rows on normal rows only, if anywhere. 16k lookups held without the synthetic
rows (0.37, blended 0.36; run 8 0.31), and the 70 % natural blend stays inside the marks at 128k (−0.0290 / +0.0014).
The 85 % natural blend gives −0.0298 / +0.0003 at 64k: most of the gain for almost no cost. Three fifths on natural
documents gains more (−0.0389) but costs +0.0067 and weakens lookups (0.28); blended 70 % it sits on a steeper
cost line than two fifths blended 85 %, so two fifths stays the share. Natural documents for 1,080 rows: −0.0381 /
+0.0044 (lookups 0.36); blended 70 % **−0.0314 / +0.0005**, 85 % −0.0354 / +0.0021 — the best line so far, and it
still moves with rows. **1,440 natural rows (82 % of the 1,758-row pool, rows of 131,072 tokens) pass every mark
without blending (−0.0409 / +0.0018), and blended 70 % beat run 8 on both reads with both intervals clear of zero
(−0.0326 / −0.0015; 85 %: −0.0372 / −0.0004).** Longer training lowered the normal cost as well as raising the
gain. One run moves about 0.001 per read by chance (a second seed of 1,080 rows), so differences under about 0.0015
need a second seed. A soup of two runs in different orders, blended, beats either run's own blend on both reads
(85 %: normal −0.0021, summaries-only −0.0012), the frontier labs' soup working once the runs differ; at equal
compute one longer run matches it. So stage S: two fifths summaries-only on natural long documents for a full
pass, then a 70–85 % blend back; with compute to spare, two runs in different orders souped before the blend.
**One full natural pass (1,758 rows) blended 85 %: −0.0404 / −0.0001; the soup of two full passes blended 85 %:
−0.0420 / −0.0013, and at 70 % −0.0368 / −0.0022 with both intervals clear of zero** (2026-12-03 20:10 UTC): the
release candidate. Its full release suite (2026-12-04): RULER 0.578 / 0.533 / 0.436 / 0.402 at 4k–32k against run
8's 0.564 / 0.514 / 0.399 / 0.374, documents a hair better, short tasks level (LAMBADA −0.9), far reads to 1M
unchanged (whole number at 256k 22 against 13 of 32). **Single long documents only** (books, government documents,
open-access books at full scale, 4,572 rows) for one 1,758-row run: −0.0438 / −0.0003 unblended (128k −0.0512 /
−0.0050), blended it ties the two-run soup — but the gain is on the kinds of documents it trained on, with a loss
on arXiv papers (+0.007) and on copying long IDs (RULER single_3 0.45 against 0.60). So: as many single long
documents as exist, plus a share of the varied sources for coverage. **The mixed pool (single long documents 80 %,
pdfs / code / arXiv 20 %) is the best data so far**: one 1,758-row run −0.0446 / +0.0000 unblended, the normal read
better than the natural pool's on every kind of document (−0.0020 overall), blended 85 % −0.0405 / −0.0015. The
final recipe: two fifths summaries-only on the mixed pool for 3,000 rows (two runs in different orders), souped,
blended 85 % (training from 2026-12-04 18:11 UTC). Transfer to the released concept memory: its flat read trains
3.5 times slower on 128k rows (about 32 h for a pass); stopped, to rerun on 64k rows.

**What frontier labs do** (sources read 2026-12-02, primary reports): blending back toward the start is common
practice, though never measured on a memory path. Gemma 2/3's preference stage (WARP, [2406.16768](https://arxiv.org/abs/2406.16768))
ends by interpolating the merged policy toward its initialisation "to recover features from pre-training"; LongRecipe
([2409.00509](https://arxiv.org/abs/2409.00509)) blends half the short-context model with half the long-context one
and recovers short skills (Llama3-8B at 80k: GSM8K 50.9 → 57.9); SmolLM3 merges a soup 0.9 with a long-context
checkpoint 0.1 to recover RULER after reasoning mid-training ([blog](https://huggingface.co/blog/smollm3)). Soups and
checkpoint averages: Llama 3 averages checkpoints during its final anneal and averages post-training runs
([2407.21783](https://arxiv.org/abs/2407.21783) §3.4.3, §4.1.5); OLMo 2/3 soup several annealing runs (MMLU 61.2 →
62.0 at 7B, one mix worse) and average the last three long-context checkpoints ([2501.00656](https://arxiv.org/abs/2501.00656),
[2512.13961](https://arxiv.org/abs/2512.13961)); ByteDance's PMA averages pre-training checkpoints to match an annealed
model ([2505.12082](https://arxiv.org/abs/2505.12082)). Long stages keep short data to protect the short read: Qwen2.5-1M
75 % at the stage's length / 25 % shorter, ProLong 60 % long / 40 % short (100 % long hurts), OLMo 3 34 % long, MiniMax-01
30/30/40 at 1M ([2501.15383](https://arxiv.org/abs/2501.15383), [2410.02660](https://arxiv.org/abs/2410.02660),
[2501.08313](https://arxiv.org/abs/2501.08313)) — our two fifths of summaries-only rows is the same kind of share.
Compressor pathways either freeze the base (Activation Beacon: about −1 MMLU; Cartridges; KV-Distill's LoRA) or train
it (AutoCompressors, gist study); none blends back, so "train the summaries end to end, then blend" is new. Next from
this: a soup of our summary-trained screens blended back (2026-12-02, card 2), and checkpoint averaging over a
screen's last checkpoints.

The summaries-only read taught by the normal read (next-token KL, every weight training) does not help: with every
row keeping its normal next word it gained −0.022 on summaries-only at +0.010 on the normal read; on top of two
fifths −0.028 at +0.012 (2026-12-01) — next word's gain at four times the cost, and 1.75 × the step time.

Dropped by measurement: a writer-only summary stage, by next word, KL or reading-layer distillation (DeepSeek-V3.2's
warm-up, NCM's frozen staging, KV-Distill / Cartridges' objective) — it cost the normal read 0.013–0.033 at screen
and full size; the same KL end to end (every weight, every row keeping its normal next word: +0.010 on the normal
read for next word's summaries-only gain); a share of summaries-only rows past two fifths (three fifths: +0.0056);
per-head summary values (the wide writer) end to end (both reads worse than run 8); a schedule of the share
(gain and cost follow its average); per-token weighting of the summaries-only rows by their gap (more gain for
proportionally more cost, below the share's line);
and any summaries-only training read other than the tests' read (the drawn read: −0.026 to −0.049 worse than the
tests' read in matched pairs).

### Stage 4 — 256k and 512k rows (proposed changes)
Rows of mixed length in one stage: 4k rows 30, 64k rows 20, maximum-length rows 50 (whole books, whole repositories,
related-document concatenations, multi-hop and hierarchical summary-QA over the whole row). The planted-fact share at
0.25 (run 8) until the document-QA rows replace it. A final 512k slice for the 10M path (lesson 3).

**Data for the read past 2M (scouted 2026-12-19, for N6).** Measured on our side: one 256k natural-document stage
reads 56 / 50 / 50 later digits of 56 at 512k / 1M / 2M but 29 at 4M; the recall rows give 38 at 4M and cost the
summaries at 64k (N1). Published recipes that build far dependencies from short or medium text, most at 7–8B and
≤ 512k, the memory models at 137M – 370M:
- *Hard-negative interleaving* (NExtLong, [2501.12766](https://arxiv.org/html/2501.12766)): each ≈ 2k-token
  piece of a document is followed by its top-k most similar corpus pieces (an embedding index over FineWeb-Edu /
  Cosmopedia); 128k at 8B: average 62.6 against 52.9 for random concatenation, recall 82.6 against 62.3; the
  document's own piece first beats last or random (82.6 against 72.7 / 74.5); 512k: needle 100 %, RULER 85.5
  against ProLong-512K's 78.6, short tasks unchanged. **For the tree this is a summary-training signal, not only
  long data:** neighbouring spans that look alike force the summaries to carry what tells them apart (the choice,
  part F). Our own twist, free: mine the negatives with the tree's own summary vectors, so the distractors are the
  ones its read confuses.
- *Which look-alikes, and mined by which model* (PolicyLong, [2604.07809](https://arxiv.org/abs/2604.07809),
  Qwen2.5-3B, 4B tokens; numbers checked against the paper, 2026-12-23): RULER 64k / 128k 71.1 / 66.0 against
  EntropyLong's 69.9 / 63.5, NExtLong's 70.2 / 61.7 and the base model's 65.4 / 63.2 (three seeds, spread ≤ 0.16
  on the 8k – 128k average). By the distractors' source, 8k – 128k average: random pieces 73.8, word-overlap (BM25)
  look-alikes 74.0, the least similar pieces 75.5, embedding-near ones 76.7, and EntropyLong (no distractors, no
  re-mining) 74.9, so word-overlap look-alikes were no better than random ones and embedding-near ones are what pays;
  look-alikes mined once add +0.8 past 32k; re-mining the data with the partly trained model +1.2 after one
  refresh, +1.7 after three, no more after four. Short tasks unchanged (59.0 against 59.0). No published source
  varies the share of woven rows, the number of distractors or the piece length, and none trains a model under 1B
  at 64k or more (scout, 2026-12-23; the scout also reports LongSkywork, 2406.00605, interleaving 2 / 4 / 8
  documents' chunks 0.514 / 0.494 / 0.492 against 0.338 for concatenation, not checked against the paper). **For
  our woven-rows screen (N11): its look-alikes are word-overlap ones, the weak source here, and its distractors
  are the other threads' own text, not added pieces. A flat N11 therefore does not close the idea; the next arm is
  the one already written above, look-alikes mined with the tree's own summary vectors, re-mined once.**
- *Shuffled chunks with a backtrace target* (UtK, [2409.04774](https://arxiv.org/html/2409.04774)): documents cut at
  random points, the chunks shuffled with marker tokens and ids, the row ending in the original order; 128k at 7B:
  RULER 75.0 against 54.8 for plain continued training; 30 % of documents treated keeps most of it (73.1); short
  tasks −0.8.
- *Distance in the data, not only the window* (HSA-UltraLong, [2511.23319](https://arxiv.org/html/2511.23319v1)):
  > 90 % retrieval to 16M from 32k training rows; the data's effective dependency length was "often much shorter"
  than the window and data whose dependencies reach far past it extrapolated much better; a short fine-tune hurt
  extrapolation. Hence the polish caution below.
- *Planted facts in book text with a curriculum on length* (BABILong [2406.10149](https://arxiv.org/html/2406.10149),
  ARMT [2407.04841](https://arxiv.org/html/2407.04841)): GPT-2 137M trained to 16k holds 98.5 % at 1M and 89.4 % at
  10M on one fact, 37 % on three facts. Our recall rows are this recipe.
- *Questions filtered so the context is needed* (MemAgent, [2507.02259](https://arxiv.org/html/2507.02259)): half of
  80k multi-hop questions were answerable without the documents and were dropped; trained at 32k, 71 % at 3.5M.
  Only rows that need the far text give the summaries a gradient.
- *Straight to the target length, separators kept* (UltraLong [2504.06214](https://arxiv.org/html/2504.06214v1)):
  1B tokens at 4M, needle 100 % at 4M; one step beat two; removing separators cost 26.3 → 22.8 on InfiniteBench.
- *Synthetic share small and late*: MiniMax-01 adds 10 % long QA only in the last fifth of each stage
  ([2501.08313](https://arxiv.org/html/2501.08313)); HSA 1 % of warm-up rows; Llama 3 0.1 % of SFT. ProLong's long
  average falls as synthetic SFT grows (0 % 55.7, 10 % 53.9, 50 % 43.3). This fits N1: stage R (all recall rows)
  cost the summaries; a small late share may not.

N6 proposal (design, the author decides spend): one 256k stage from the interim model whose long rows are
NExtLong-style interleavings mined with the tree's own summaries (half the long rows), UtK-shuffled documents (a
fifth), natural long documents (the rest), with recall rows as 10 % of the stage's last fifth; ≈ 0.6B tokens
(≈ $120, as N4) plus a free embedding pass on Odra. Marks: 4M later digits ≥ 38 (the recall model) with the
summaries-only read at 64k no worse than the interim model by 0.002 and core within 0.5; 10M above 20 of 28.

**Polish caution (from HSA).** A short fine-tune can cost extrapolation, so a short-text polish that pays on core
is adopted only after its far read at 512k / 1M / 2M (free on Odra, ≈ 3.5 h on two cards) stays within 3 later
digits of the interim model's 56 / 50 / 50. **Measured 2026-12-19 (E41 log 09:48 UTC): a polish does not pay at
all.** 50M tokens of high-quality short text in rows of 16k after the 256k stage, two fifths summaries-only, two
seeds: core +0.1 / +0.15 (48.24 / 48.28 against 48.13), while 64k documents lost 0.047, 128k 0.10–0.11, the far past's
worth at 128k fell from 0.241 to ≈ 0.14 nats and the summaries' share there from 55 % to below zero. **No stage of
short rows may follow the long stage**; the short skill has to be kept inside it (N4: a larger short share packed
into the 256k rows) or bought before it.

### Anneal (proposed, decided by microanneals)
The last 10–20 % of stage 2's decay: web 28, math 19, code 20, document QA 14, reasoning traces 8 (SmolTalk2's
Mid subset: OpenThoughts3 and Llama-Nemotron traces, Apache-2.0 / CC-BY-4.0), instructions 6, PDFs 5. Two or three
anneals of 0.2B tokens each from the same branch point, judged on the 7 core tasks and the long-document loss.

### Objectives through the whole run
Next word (all stages); the next-concept loss off the reasoned states (run 10 decides it); the route loss for the
walk down; next word on the summaries-only rows (stage S) in every long stage.

---

## 5. Experiments that decide the protocol, in order

| # | what | where, cost | decides | mark |
|---|---|---|---|---|
| A1 | the summary stage, three home screens from run 8's final, 180 rows of 128k: next-word loss on summaries-only rows (`tree_xl_sumstage`, card 0), reading-layer distillation (`tree_xl_sumdistill`, card 1), next-token KL distillation (`tree_xl_sumkl`, card 1 after it) | Odra, free; first round 2026-11-29 (sum_wide: missed both marks, the next-concept loss shaped the writer), clean rerun (`_pure` arms) from 17:43 UTC; the clean next-word screen missed both marks too (2026-11-30 00:12 UTC: normal +0.022, summaries-only +0.032 worse; every source), KL missed worse (+0.019 / +0.042), distillation's loss flat (stopped); cause found 03:05 UTC: the drawn summaries-only read never trained the tests' read. Corrected round with the tests' read (360 rows of 64k), 2026-11-30: writer-only next word +0.021 / +0.006, writer-only KL +0.014 / −0.008, writer + reader KL +0.013 / −0.011 (normal / summaries-only) all fail the normal mark; **everything training with a fifth of the rows summaries-only: +0.001 / −0.016**, the first recipe that helps without harm (just short of 0.020). Control (run 8 continued alone) changed nothing; two fifths −0.022 / +0.0025 passes both marks; three fifths fails the normal mark (+0.0056); two fifths for twice the rows −0.029 / +0.004 vs run 8 (2026-12-01). KL end to end failed (+0.010 normal); the wide writer end to end failed (both reads worse than run 8); the share's schedule changed nothing (2026-12-02: three fifths falling to one fifth −0.024 / +0.0025); per-token weighting by the gap moved along the same trade-off, less well (two fifths −0.026 / +0.005); the cost is local text (same at 1k as at 64k); **blending back 30 % toward run 8 after two fifths for 720 rows: −0.025 / +0.0012, passes both marks and beats two fifths on both reads** (2026-12-02 05:00 UTC); the sweep: 85 % toward it −0.027 / +0.0024 (passes); run 14 (the 256k stage with two fifths, cloud) −0.036 / +0.0062, its blends with run 8 no better (half −0.022 / +0.0022); the anchor KL did nothing; 1,080 rows −0.034 / +0.0050, blended 70 % −0.029 / +0.0016; **natural documents only (no synthetic retrieval rows) −0.032 / +0.0020, better on both reads than the same recipe with them; blended 70 % −0.027 / −0.0007, no normal-read cost** (2026-12-02 16:20 UTC); three fifths natural −0.039 / +0.0067, lookups 0.28 (two fifths stays); **1,080 natural rows blended 70 % −0.031 / +0.0005, 85 % −0.035 / +0.0021** (23:35 UTC); **1,440 natural rows −0.041 / +0.0018 unblended; blended 70 % −0.033 / −0.0015, better than run 8 on both reads**; a second seed moves each read about 0.001; soups of two seeds beat one run's blend (2026-12-03 08:10 UTC); full pass blended 85 % −0.040 / −0.0001; **soup of two full passes blended 85 % −0.042 / −0.0013** (2026-12-03 20:10 UTC), the candidate (RULER better at 4k–32k, short tasks level, far reads unchanged); single long documents only −0.044 / −0.0003 unblended, domain trade (2026-12-04); mixed pool (80 % single documents) −0.045 / +0.0000 unblended, the best data; final recipe (3,000 rows ×2, soup, 85 %) training (2026-12-04 18:40 UTC); transfer to the released model stopped (too slow at 128k), to rerun at 64k. The per-document upper bound is no ceiling (section 3) | stage S's recipe | summaries-only at 64k better than run 8 by ≥ 0.020 (and toward the last-1k line), the normal read within 0.003, RULER's two 16k lookups within 0.05 |
| A0 | run 10: learned summaries and the next-concept loss on the 256k stage, everything training | AWS, done 2026-11-29 18:23 UTC, $72; node marks met (documents within 0.003, RULER level); summaries-only on Odra next | whether the writer and the next-concept loss pay with all weights training | normal read within 0.003 of run 8; summaries-only better by ≥ 0.020 |
| A2 | the winner of A1 at full scale: run 13, run 8's 256k stage from the same start with a fifth of the rows summaries-only as the tests read (`tree_xl_scan_rr_testread`, branch `e41-run13`) | AWS, ~$68; prepared 2026-11-30 18:50 UTC, waits for the AWS login. Run 12 (writer-only KL, drawn read) failed 2026-11-30 05:05 UTC: normal +0.033, summaries-only +0.107, RULER 0.365 vs 0.396, $67 | stage S at full scale | S3's mark (summaries alone better than the last-1k cut by 0.03) is the goal; ≥ 0.05 closer than run 8 is the bar to continue |
| B1 | stage 4 with short replay and mixed row lengths (lessons 2–3), the rest run 8's | AWS, ~$70; home screen 2026-11-30 (180 rows of 128k with short web replay, from the recall run's final): 7 core tasks 46.07 vs 45.99 % for the same screen without replay (a tie), documents +0.007 worse at 128k: not worth a cloud run at this share | the long-stage mix | core tasks back to ≥ 45.7 with the 128k documents within 0.003 |
| B2 | document-QA rows built from our long documents (lesson 1) in stage 4 | data build + AWS ~$70; run 11 (2026-11-30, $79): RULER +0.019 / +0.012 at 16k / 32k (multi-key, multi-query, multi-value needles), documents level with run 8 (summaries-only too), core level | synthetic long tasks | RULER 13-task mean at 16k / 32k ≥ +0.02 over B1 |
| C | the full protocol: stages 2–4 + S from the recall run's stage-1 trunk | AWS, ~$250 | the protocol as a whole | beats run 8 on documents and RULER; no-harm on core |
| D | the protocol on our other 150M models (concept memory, topic index) | later | transfer | — |

E41's AWS spend is $811 of $2,000 (2026-11-30 05:07 UTC; runs 11 and 12 done, nothing running in the cloud). The launchers' family stop (heartbeats of every research node) is
at $4,548 of $5,000; it is raised only within E41's grant, and said so in the log.

---

## 6. Rivals

Our card's rivals: SmolLM2-135M, Pythia-160M, Gemma 3 270M, LFM2.5-350M-Base, Granite 4.0 350M. Added 2026-11-29:
**Qwen3.5-0.8B-Base** (February 2026; 0.8B; hybrid Gated DeltaNet 3:1 with gated attention; 262,144 tokens native,
up to about 1M) and **Qwen3-0.6B-Base** (April 2025; 0.6B; 36T tokens; 32k). DeepSeek has no language model under
1B (its smallest text base model is deepseek-coder-1.3b). Both Qwen models are scored on our release protocol (measured 2026-11-29 12:16–23:33 UTC on one Odra
card, in their own precision; Qwen3-0.6B's RULER needs its shipped `max_new_tokens` 2048 cleared so the task's answer
length governs, as for every other model: `Cache/e41/qwen_ref_scripts/hf_genfix.py` on Odra):

| model | bits per byte, 55 documents of 64k (lower is better) | RULER 13-task mean 4k / 16k / 32k | 7 core tasks |
|---|---|---|---|
| tree run 8 (ours, 141.5M) | 0.790 | 0.56 / 0.40 / 0.37 | 45.4 % |
| SmolLM2-135M | 0.832 (8k window) | 0.40 / — / — | 53.5 % |
| Granite 4.0 350M | 0.776 | 0.62 / — / — | — |
| Qwen3-0.6B-Base | 0.732 (32k window) | 0.84 / 0.68 / 0.60 | 60.5 % |
| Qwen3.5-0.8B-Base | 0.712 | 0.87 / 0.79 / 0.77 (0.69 at 64k) | 62.5 % |

Run 8 reads long documents better than every rival under 300M weights (Gemma 3 270M 0.805, Pythia-160M 0.942,
LFM2.5-350M 0.928) and behind the three larger ones. Of Qwen3.5's 0.078 lead on documents with the whole span,
0.065 is there already when both read only the last 1k tokens (0.780 against 0.845), so most of it is the base
model's short-text skill (trillions of tokens), not the memory; on lookups the gap is the memory's.
From 4k to 32k on RULER, run 8 keeps 66 % of its score, Qwen3-0.6B (full attention, 32k window) 71 %, Qwen3.5-0.8B
89 %: the hybrid's recurrent state holds lookups over length better than both. That share kept with length, not the
4k level (the base model's skill), is what the summaries are meant to raise.

Where we can and cannot win, stated before the numbers: Qwen3.5-0.8B has 5–6× our weights and trillions of tokens;
on short tasks and up to its 262k window it is expected to lead. Our claims are per weight and per training token,
past its window (1M → 10M), and in what a tree of summaries makes possible (handing memory between agents).

---

## 7. Open questions
- Does a reading-layer target transfer to the final next-token loss at 150M, or is the KL on outputs needed?
- Does the writer's room (a value per head, ~8 numbers per token at level 1) cap what summaries can carry?
  **Answered 2026-12-22 (section 3, last part): the leaf summary's size does** — 8 → 4 → 2 → 1 tokens a summary
  carry 57 → 74 → 85 → 91 % of the far gain at test time, untrained; following every tree node does not help. Open:
  what a training run at 4 tokens adds (N10, part D's table). **Answered 2026-12-23: almost nothing** — 0.0026
  nats on the summaries-only read and 0.0020 on the normal read over the test-time switch, nothing harmed (part
  I, item 4). Closed 2026-12-22: an uneven split at the same average size buys 2 points, exact outliers cost 4
  (section 3).
- What do finer summaries buy where they can matter: fewer opened tokens a query at the same loss, the far read
  past 2M? At 64k the normal read does not move with the size (part I). **Answered for lookups 2026-12-22 22:08
  UTC: not facts** — RULER 16k through the summaries alone is 7.7 / 12.5 / 43.8 at 8 / 4 / 1 tokens a summary
  against 48.8 with the normal read (part I, item 1); the 2-token point is queued.
- Past 128k on natural text: who carries the far past, and does a finer summary pay in the normal read once 512
  opened tokens are a thin sample? By distance inside the 128k documents the summaries' own part grows 3 → 35 %
  and the opened tokens alone fall 97 → 65 % (part I, item 5). The test on held-out texts of 256k – 1M tokens is
  built and queued (E41 log, 2026-12-23 10:22 UTC); a set at 2M – 10M does not exist yet.
- Which RULER tasks are data, and which are the read? The one-long-ID task looks like data (the value is held,
  the reply does not begin it); looking long IDs up by long IDs may be the read (one 64-number key has to carry
  a 35-token string's identity); the name chain is reasoning over read facts. N12 separates the first two (part
  I, item 6). **Across the 36 tested checkpoints (E41 log, 2026-12-23 14:44 UTC):** the skills are held by small doses
  of rows and traded by whichever stage ran last. The one-long-ID task is 55 – 71 in eleven checkpoints and
  24 – 38 in the home screens (a reply that begins an ID has the right one); every value of one key is 80 – 90 in
  the 30B lineage and 57 – 72 after; the frequent words are 0 – 12 or 29 – 43. Each task's repeatedly reached
  level adds up to 58.5 on the mean of 13 against the control's 48.8 and the best single checkpoint's 52.0, so
  the last long stage should carry a small share of recall rows of every kind to keep (N12 is the first of
  them). Keyed long IDs (at most 17) and the name chain (at most 13) are low everywhere: new row kinds or the
  read. List replies repeat a value or count up from the first one where they should read again.
  **The replies read against their prompts (E41 log, 2026-12-23 16:58 UTC):** three low tasks are copies from the
  wrong place, exact over 16k tokens: the name chain's reply is the answer of the worked example the prompt opens
  with (95 % of the names; 76 of 100 replies verbatim), the common words' reply is the head of the list, a
  wrong keyed ID is the document's first pair 23 – 25 % of the time. So the name chain is not yet a test of
  reasoning for us, and it is a row we never trained: no row opens with a worked example. The one long ID is
  never begun when it sits 0.4 – 1k tokens back (0 – 6 % in every family: the reading layer's window, beyond the
  other layers' 256 tokens), where a 7-digit number is found; the first token of the answer is the local
  layers' copy of the question unless the read overrules it. Our recall rows ask from a block at the row's
  end: 88 % of their facts lie beyond 16k tokens and 0.3 % at 256 – 1k, while RULER 16k has every fact inside
  16k. For the composed last stage: distances spread evenly on a log scale from 256 tokens up (N13: three
  quarters of a row's facts restated 256 – 16k tokens later), N12's kinds and lists; counting tasks are not
  lookups and get no row.
  **The worked example cut from the prompt (E41 log, 2026-12-23 17:33 UTC):** the name chain falls from 2.4 to
  0.0 on the same 100 documents; every reply then recites the filler's nouns and writes no name. The example was
  the answer's only format cue, and the model took the content with it. So the name chain is a compose task we
  never trained (from a value to the name that holds it, to the names set equal to that name, answered as a
  list), not a matter of a misleading example: a chain kind in the recall rows is the candidate (mark: ≥ 15 at
  16k; the control 2.2, the best checkpoint 13.2), behind N12 and N13, which decide the single lookups first. A
  row that opens with a misleading example is dropped as a fix for this task.
  **The near rows' held-out set with nothing trained (E41 log, 2026-12-23 18:12 UTC):** teacher-forced, a missed value is a
  missed first token (166 of 246 missed answers have one wrong token; 94 % of the tokens inside missed answers
  are right): the step from the key to the value's first token is what fails, the copy after it holds. The
  control begins a long value from far 71 % of the time in our rows' wording (RULER's wording 27 %), though no
  row ever held one, so N12's premise is weaker than when it was set; a register entry restated in prose is read
  2 % of the time against 50 % from the end block, a code-keyed fact 45 against 56 %. The cooled 50B (65 on
  RULER's long ID) is level with the control on the restated values: lookups in prose by a code key are a gap
  of their own, which N13 trains, and RULER's long ID is a question of the cold question, which N12 and N13
  both test. Inside our rows the near zone is not a distance effect (the end block's nearest facts are its
  best).
  **Why RULER's one long ID fails (E41 log, 2026-12-23 20:10 UTC):** the reply's first token. 69 of the control's 100
  replies open with the question's own words and none holds the ID; 25 open with the fact's colon and all are right
  (the cooled 50B 32 / 61, the 256k stage without the web-text replay 38 / 52, with it 69 / 25). With one fact planted
  in held-out natural text and asked in four wordings, the uuid is begun 45 % of the time in RULER's form against 75 %
  in our quiz form and 92 % in the fact's own words, the same at 300 and 8,000 tokens; with the answer line equal to
  the fact's sentence 97 %, with RULER's four words between the key and the verb 81 %, without a colon to copy 50 %;
  two solved items before the question change nothing. The model retrieves by continuing the fact's sentence or on our
  quiz cue, and an answer line that is neither falls to prose. Half-size summaries leave every held-out lookup where
  it was. N14 trains answer lines that are not the fact's sentence (three forms, cold, every distance, half with a
  back-reference); the end-block version of the asked form was dropped before it ran (inside the block the form is no
  harder: 66 % against 73 and 64). If N14 learns the form and RULER does not follow, the answer lines go into the
  web-text replay rows, where the pull came from.
  **RULER's two reading-comprehension tasks (E41 log, 2026-12-23 21:37 UTC):** not answered from memory (3 % with no
  passage), half read with the gold passage alone (52 %; first lines made of the passage's words 25 of 100), 40 %
  with the passage nearest after 15k tokens of other passages, 21 % as RULER builds it (1 – 8k back), 12 % through
  the summaries. A fact swapped in the passage is copied 20 % of the time against 48 % for the true one: near
  reading is partly recall around the topic. The saved replies are made of the gold passage's words 9 times in
  100 (Qwen3-0.6B 34) and echo the question 37 times on HotpotQA (the cooled trunk 19: the web-text replay
  doubled it, as it did the long ID's wrong openings). The plot rows (N16) are the first rows with human
  questions over natural text; the chain rows (N15) train the compose step of the name chain. If the plot rows
  teach reading and RULER does not follow, the next rows are look-alike passages in RULER's layout from data that
  is not SQuAD; if more is answered but a swapped fact is still not copied, the plots' characters are renamed.
- Short replay inside 256k rows: packed short documents, or separate 4k rows in the same stage?
- How to build document QA for long documents without a large model (programmatic questions over entities and
  numbers, or a small generator on Odra)? First try, 2026-12-23: questions people wrote, from public data that is none of our
  tests' (DuoRC film plots, N16, kept 2026-12-24; NarrativeQA's whole stories with human summaries are sized and are the next such rows).
