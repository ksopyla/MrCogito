# Long-document questions: concept-tree-490m-126.9bt (2026-12-29)

`evaluation/long_doc_questions.py run` (commit 0ed0180f) on one RTX 3090, the release read settings (length scale past
256k, carry 64, fast read, bf16), kinds a-f, two texts (commons_2026h2, lords_2026h2), 40 questions per kind per text
per length. Runs 2026-12-29 20:41-22:58 UTC. The 140M rows (concept-tree-140m-66.1bt) are the other session's, same
question sets.

`value_right`: every token of the asked value right, teacher-forced. floor = the evidence removed; ceiling = the
evidence in the last 2k tokens before the question; score = the evidence far back. Both texts pooled (n = 80 a cell).

| kind | length | floor 490 / 140 | ceiling 490 / 140 | score 490 / 140 |
|---|---|---|---|---|
| literal | 512k | 0 / 0 | 100 / 100 | 70.0 / 35.0 |
| literal | 1M | 0 / 0 | 100 / 100 | 73.8 / 38.8 |
| literal | 2M | 0 / 0 | 98.8 / 97.5 | 61.2 / 28.8 |
| paraphrase | 512k | 0 / 0 | 11.2 / 30.0 | 0 / 0 |
| paraphrase | 1M | 0 / 0 | 13.8 / 31.2 | 0 / 1.2 |
| paraphrase | 2M | 0 / 0 | 11.2 / 18.8 | 1.2 / 2.5 |
| several | 512k | 0 / 0 | 5.0 / 11.2 | 0 / 0 |
| several | 1M | 0 / 0 | 2.5 / 8.8 | 0 / 0 |
| several | 2M | 0 / 0 | 0 / 5.0 | 0 / 0 |
| latest | 512k | 0 / 0 | 37.5 / 37.5 | 20.0 / 25.0 |
| latest | 1M | 0 / 0 | 45.0 / 22.5 | 18.8 / 20.0 |
| latest | 2M | 0 / 0 | 46.2 / 31.2 | 13.8 / 33.8 |
| chain of 2 | 512k | 0 / 0 | 65.0 / 41.2 | 0 / 0 |
| chain of 2 | 1M | 0 / 0 | 32.5 / 67.5 | 0 / 0 |
| chain of 2 | 2M | 0 / 0 | 13.8 / 3.8 | 0 / 0 |
| chain of 3 | 512k | 0 / 0 | 53.8 / 40.0 | 0 / 0 |
| chain of 3 | 1M | 0 / 0 | 32.5 / 53.8 | 0 / 1.2 |
| chain of 3 | 2M | 0 / 0 | 21.2 / 12.5 | 0 / 0 |
| count | 512k | 0 / 0 | 0 / 0 | 0 / 0 |
| count | 1M | 0 / 0 | 0 / 0 | 2.5 / 1.2 |
| count | 2M | 0 / 0 | 0 / 0 | 6.2 / 2.5 |

The question sets differ by length (other names and values), so a change along the length column mixes the length
with the draw of items. Read: 41 s (512k), 87 s (1M), 193 s (2M, the commons 2M read was reloaded from its saved
file), peak 6.8 / 7.3 / 9.1 GB; a question ≈ 1.2-1.6 s (median).

## Chains written step by step (2026-12-30)

`evaluation/long_doc_chain_steps.py` (commit b201d2f0), the same sets and saved reads, 05:52-06:38 UTC. The chain is
written in the planted sentences' own words ("The clue in box K1 points to box K2. Box K2 contains the number V"); the
model's parts (each name with its full stop, the value) are scored teacher-forced, which equals greedy decoding with
the fixed frame. `direct` (the test's own one-line question) reproduces the test's rows to four decimals.

| chain | length | one-line, far | written, nearby | written, far | far: name whole given true earlier | far: value given true last box |
|---|---|---|---|---|---|---|
| 2 links | 512k | 0 | 92.5 | 3.8 | 10.0 | 58.8 |
| 2 links | 1M | 0 | 93.8 | 5.0 | 7.5 | 55.0 |
| 2 links | 2M | 0 | 97.5 | 7.5 | 13.8 | 53.8 |
| 3 links | 512k | 0 | 61.2 | 0 | 6.2 / 15.0 | 62.5 |
| 3 links | 1M | 0 | 57.5 | 0 | 5.0 / 13.8 | 51.2 |
| 3 links | 2M | 0 | 63.8 | 0 | 8.8 / 17.5 | 50.0 |

With the evidence removed every cell is 0. Far back, 72-76 % of a name's tokens are right but the whole name rarely.
