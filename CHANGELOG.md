# Changelog

All notable engineering and architecture changes are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

**Relationship to other docs:**
- This file: *What* changed in code and *when* (engineering log)
- `docs/2_Experiments_Registry/master_experiment_log.md`: *What* training runs produced which results (science log)
- `docs/1_Strategy_and_Plans/agenda.md`: *What* to do next (slim living agenda) +
  `docs/experiments_specs/<lifecycle>/<ID>.md` specs

The `git_tag` column in the master experiment log links each training run to the
exact code version. Tag format: `arch/{feature}` for architecture changes,
`train/{run_id}` before launching a training run.

---

## [2026-12-29] - Hub model: read once, ask many (`read` / `ask` / `save_document` / `load_document`)

**Why:**
- People would use the tree models to ask questions of one text too long for other models on a GPU. The public code
  could keep a read document between `generate` calls (since 2026-12-22), but only by handing the cache back with
  the whole document's ids in every row, and a long text needed the reading layer's query norm scaled by hand
  ("reload the model to undo it"). The card showed neither, so a reader re-read 2M tokens for every question.

**Impact:**
- `nn/perceiver_ar_hub.py` (vendored into every export): `model.read(ids, room=4096)` reads once and returns the
  cache; `model.ask(cache, question_ids, **generate_kwargs)` returns the answer's ids from the document's end (earlier
  questions dropped, a longer question grows the row); `save_document` / `load_document` keep the read on disk
  (`IncrementalDecoder.save_session` / `load_session`). `length_scale_from` (262,144): past it a tree model's cache
  carries `q_scale` = ln N / ln 262,144, applied to the reading layer's query norm around each forward with that cache
  and restored after (in place, so CUDA-graph steps read it); a plain `generate` is unchanged.
- Tests: `tests/test_long_session.py` (each answer equals a fresh generate over document + question, a row that
  grows, save + load, the document prefilled once; the scale equals scaling by hand and leaves the weights as
  loaded), `tests/test_hub_export.py` (the same through an exported folder's own code).
- `evaluation/read_ask_check.py`: the API on one GPU with a natural long text and planted numbers (read seconds and
  memory, seconds per question, the file, the load, a fresh generate compared token by token).

## [2026-12-29] - Long-document question test: real questions about one 0.5–4M-token text, read once

**Why:**
- "Reads 10M tokens" rested on one planted number per read. This test asks 280 questions of seven kinds
  (literal, paraphrase, three under one key, latest of a changed value, chains of 2 and 3, count) plus gist
  (next passage, far-context loss) of one natural long text read once, each question from the kept state at
  the cost of one window, with floor / ceiling / score per question and same-size opponents.

**Impact:**
- Texts: UK Hansard (Commons, Lords) and the US Congressional Record (Senate, House), Jul–Dec 2026, and two
  Gutenberg books; none of their documents is in the Common Pile datasets the checkpoint read (by id); for the
  10M step both Houses day by day (10.59M tokens) and the whole Record (18.42M). Manifest in
  `evaluation/long_doc_texts.json`.
- Kept state = fresh read (512k): fp32 76/76 answer tokens, every window position the same; bf16 136/136,
  99.8 % of positions against 96.2 % for the chunk-size yardstick.
- 141.5M checkpoint, Odra RTX 3090, 2026-12-28 22:20 – 2026-12-29 05:33 UTC (6 texts at 512k, 5 at 1M, 4 at 2M
  and 4M, plus joined-documents texts): a literal fact from far back 47 / 34 / 31 / 33 % at 512k / 1M / 2M / 4M
  (ceiling 99–100 %; BM25 top-4 search with SmolLM2-135M 77–85 %); paraphrase, three-under-one-key, chains and
  count at the floor for every model; far context lowers next-token loss by 0.05–0.19 nats per token. Read 32 /
  64 / 148 / 394 s; asking from a kept 4M state needs 20.2 GB, so a 10M state does not fit one card (about 47 GB).

**What changed:**
- [added] `scripts/build_long_doc_texts.py` (Hansard by House or all Houses, Congressional Record by section or
  all, Gutenberg; tokenize), `scripts/check_long_doc_absence.py` (by id and date, seeded 13-gram sample with
  controls; `--manifest`).
- [added] `evaluation/long_doc_qbuild.py` (the question ladder, planted at depths 5 / 50 / 90 %),
  `evaluation/long_doc_questions.py` (`build`, `run`: one read, a mark, each question one window, sessions
  saved, resumable without re-reading a finished phase, growable CUDA segments; `parity`: kept state vs fresh
  read with the yardstick; `multirow`: every question in one row, the 10M design, with its peak memory),
  `evaluation/long_doc_opponents.py` (SmolLM2-135M: last window; BM25 filling the window; BM25 top 4 before the
  question), `evaluation/long_doc_summary.py` (every table, intervals over texts).
- [added] `tests/test_long_doc_questions.py`: 7 CPU tests on a tiny tree model (items, planting, gist cuts,
  kept state = fresh read in fp32, one-row spans, BM25, rerun bookkeeping).

## [2026-12-26] - `bench_long_baselines --engine transformers`: hybrid models vLLM cannot serve (Olmicro)

**Why:**
- The 0.5B results page lacked Ai2's Olmicro (most of its layers keep a fixed-size state, so it competes on speed and
  memory) and SmolLM3-3B. vLLM 0.36.0 has no Olmicro, so the long-read comparison needed a second engine.

**Impact:**
- Olmicro-450M and 810M and SmolLM3-3B-Base measured on one L40S on the 25 Dec text, 256k → 2M tokens (node
  speed-cmp4-l40s, 21:18–21:46 UTC, ≈ $1). Reads at 2M: Olmicro-450M 163 s, 810M 324 s (24 GB of cache each);
  SmolLM3 65 s at 256k and does not fit at 512k on 48 GB (vLLM: 36.1 GB of cache needed, 35.4 left at 97 %). None
  finds the planted numbers past its 64k window; all three find both at 16k. Rows on S3 runs/speed/speed-cmp4-l40s/.

**What changed:**
- [added] `evaluation/bench_long_baselines.py` `--engine transformers`: the model's remote code pinned to a full
  commit (`--revision`, refused without one for a Hub id), its document read in `--chunk` pieces into a cache
  allocated once (a subclass of the model's own cache class), flash-attn's causal kernel against the cache, the
  follow-up from the document's end (attention cache cut back, fixed states restored); `--check_len` compares one
  forward with the pieces. The prompts are shared by both engines (`length_prompts`).
- [added] `tests/test_bench_long_baselines.py`: the attention of a piece is the last rows of full causal attention,
  the cache appends and goes back, the prompts are the vLLM loop's, a Hub id needs a pinned commit.

## [2026-12-26] - Tree exports read fast by default (`fast_read: true`); `export_hub_model --set_fast_read`

**Why:**
- The fast read (the five Triton kernels, two read threads; 10.9× on a 10M read, as close to the reference as the
  reference with another chunk size) was off by default in the Hub export, so `from_pretrained` users got the slow
  read unless they knew the switch. The author's word on 2026-12-26: "switch to fast decoding".

**Impact:**
- A tree export's `config.json` now has `fast_read: true`: on a CUDA card with Triton the read's kernels run
  around each forward; elsewhere (CPU, no Triton, other head sizes, under a gradient) each switch takes the torch
  read, the same numbers to the bit. `from_pretrained(..., fast_read=False)` gives the reference read.
- Both published tree models read fast by default since 08:31 UTC (Hub commits `287fc333` for
  concept-tree-140m-12.2bt, `5bfcdc04` for 66.1bt; only `config.json` and `export_manifest.json` changed).
  Checked first on an L40S from the 66.1bt release as downloaded plus `--set_fast_read`: the export and fast-read
  tests with the real weights pass (72 passed, 1 skipped); `generate` at 300,007 tokens runs the kernels by default
  (1.36M queries; none with `fast_read=False`), first call 22.6 s against 32.2 s, a follow-up 14.8 s against
  32.8 s, peak 11.6 against 13.9 GB; its 32 answer tokens are the 25 Dec fast read's and the reference read's with
  a quarter-size chunk (the yardstick), all three parting from the plain reference at token 12, a near-tie.

**What changed:**
- [changed] `scripts/export_hub_model.py` — `export_config` / `export` default `fast_read=True`; `--fast_read` /
  `--no-fast_read` (default on); `--refresh_code` adds `fast_read: true` to an older export that lacks it.
- [added] `--set_fast_read FOLDER` — sets only a published tree release's default (`config.json`; the manifest's
  `config_changes`, `fast_read_changed_at` and the file's sha256); refuses a non-tree export or changed weights.
- [changed] `evaluation/bench_hub_generate.py` — `--fast_read [on|off|config]` (config: the folder's own value);
  rows record the value used and how many queries went through the read's kernels.
- [fixed] `tests/test_build_reasoning_rows.py::test_list_facts_and_templates` expected the list sets before
  `recall_512k` (added 2026-12-06); stale on dev since then.
- [changed] `tests/test_hub_export.py`, `tests/test_fast_read_edges.py` — the default is on; a test of
  `--set_fast_read`.

## [2026-12-25] - The two published tree models' tokenizer reads the same under 🤗 Transformers 4 and 5; `export_hub_model --refresh_tokenizer`

**Why:**
- Under 🤗 Transformers 5, the published tree models' tokenizer (`tokenizer_class: GPT2Tokenizer`, as SmolLM2's is
  saved) is built with GPT-2's own pre-tokenizer in place of the one in `tokenizer.json`, the tokenizer the models
  were trained with: SmolLM2 splits digits apart first, so a blank line before a digit is one token there and two
  under Transformers 5 (6,650 of the first 8,192 tokens of a markdown text shift). Readers on Transformers 5 gave
  the models text they were not trained on. The author approved publishing the fix on 2026-12-25.

**Impact:**
- Both Hub models carry it (Hub commits `e7307f03` for concept-tree-140m-12.2bt and `516e4b18` for 66.1bt, 17:29
  UTC): `tokenizer_class: PreTrainedTokenizerFast`, which reads `tokenizer.json` as it is, and `model_input_names:
  [input_ids, attention_mask]`. Checked on both models under 4.57.6 and 5.27.1, from the Hub: every common call
  (single and batched text, left and right padding, truncation, offsets, decoding, the chat template, special
  tokens, 163,113 tokens of a markdown text) gives what the earlier tokenizer gave under 4.57.6; the Hub smoke test
  passes with the published loss and sample. Weights, code and cards unchanged.
- **A two-minute break, fixed:** the first upload (17:24:51 UTC, the class line alone) made Transformers 4 return
  `token_type_ids` too, which the model's forward rejects; the smoke test caught it, both repos were reverted at
  17:26:45 and the fix with `model_input_names` went up at 17:29:06. The earlier check had compared token ids only.

**What changed:**
- [changed] `scripts/export_hub_model.py` — an export writes `PreTrainedTokenizerFast` and the earlier class's
  `model_input_names` into `tokenizer_config.json` when the folder has a `tokenizer.json`, the rest of the file
  byte for byte as it was (the manifest's `tokenizer_changes`); `--refresh_code` does the same.
- [added] `--refresh_tokenizer FOLDER` — the same change in a published export and nothing else (the manifest
  records it and the file's new sha256); refuses a folder whose listed files differ from the manifest's.
- [added] `tests/test_hub_export.py` — a miniature SmolLM2-style tokenizer: the export's tokenizer gives
  `tokenizer.json`'s ids and only the inputs the forward takes; `--refresh_tokenizer` changes two files only, a
  second run nothing, and refuses changed weights. Passes under 4.57.6 and 5.27.1; under 5.27.1 the old class
  fails it (30 tokens for 27).

## [2026-12-25] - The two published tree models' code updated for 🤗 Transformers 5; `export_hub_model --refresh_code`

**Why:**
- Under 🤗 Transformers 5, the published concept-tree-140m-12.2bt and concept-tree-140m-66.1bt models' `generate`
  re-read the whole prompt for every new token: their code predated the cache-name fix of 2026-12-24 (the
  generation cache is called `cache` in Transformers 5). The author approved re-publishing the code on 2026-12-25.

**Impact:**
- Both Hub models run the current code (the Hub commits `49b48443` and `d831459b`, 09:48 UTC): `generate` uses the
  cache under Transformers 4.57 and 5.x; the faster streamed read of 2026-12-22/24 comes with it, its Triton kernels
  behind `fast_read` (off by default; `config.json` gains `fast_read: false`). Weights, tokenizer and cards unchanged.
- Checked on a CPU in fp32 with an 8,192-token text: the new code gives the old code's outputs (12.2bt identical to
  the bit; 66.1bt per-token log-probabilities within 1.2e-5, the same top token at all 8,192 positions) and the same
  32 greedy tokens; under Transformers 5.27.1, on the same token ids, identical to 4.57.6 to the bit. 32 tokens after
  the 8k prompt under 5.27.1: 366 s with the old code, 12 s with the new. The Hub smoke test passes from both Hub
  ids under 4.57.6 and 5.27.1 (66.1bt: the published sentence loss 2.0986 and sample again).
- **Found, not changed (a Hub tokenizer change needs the author's yes):** Transformers 5 loads these tokenizers as
  `GPT2Tokenizer`, which merges blank lines differently from the fast tokenizer the models were trained with (6,650
  of the first 8,192 tokens of a long markdown text shift; SmolLM2-135M's own tokenizer does the same under 5.27.1).
  `"tokenizer_class": "PreTrainedTokenizerFast"` in `tokenizer_config.json` gives identical ids under 4.57.6 and
  5.27.1 (163,113 tokens). Published later that day (the entry above).

**What changed:**
- [added] `scripts/export_hub_model.py` `--refresh_code FOLDER` — regenerates a downloaded release's two code files
  from the current source without its checkpoint: config values kept, fields the release lacks added, the earlier
  source kept in the manifest's `code_history`; refuses a folder whose config loads other code or whose weights and
  tokenizer differ from the manifest's sha256. Test in `tests/test_hub_export.py`.

## [2026-12-24] - The streamed read 10.8× faster again: the scan and the read's gathers as Triton kernels, chunks by the card

**Why:** the author asked for the 10M read another 10× faster with the same results ("keep the same results on fixed
speed test set"), on the 3090's class and newer cards (Odra and AWS, $2,000 cap). After the first stage the scan of
every concept was 70–90 % of a 2M–10M read, and past it the card waited on the host (62 % busy late in a 10M read).

**What (the reference read stays the default; the fast read is a set of switches, see below):**
- `nn/scan_triton.py`: the scan as one fused kernel (`SCAN_KERNEL`: fp32 `ieee`, `tf32x3`, or `fp16` with a proved
  choice: fp16 scores choose a pool of 1.5 × the wanted concepts, rescored in fp32 and proved against the rounding
  bound, else a 4 × pool, else an fp32 scan); the re-rank (`MEMBER_KERNEL`), the candidates' logits and weighted
  values (`GATHER_KERNEL`, also the best head of each candidate), the softmax over the read's parts kept apart
  (`MIX_KERNEL`) and the opened tokens (`OPEN_KERNEL`) as kernels; scan warps by card (2 on Ada);
- `nn/concept_tree.py`: the read's chunks on several host threads, each on its own stream (`READ_THREADS`, bit
  for bit the one-thread read); the largest chunk by the card (`chunk_max`: 2^32 elements on 40 GB or more, 2^30
  below) and `CHUNK_BYTES` 1 (0.6–0.7 bytes an element measured, was 4); the tree's grouping of containers made of
  kept blocks kept from window to window (`build_tree(known=)`, `TREE_REUSE`, bit for bit);
- streamed read (`nn/perceiver_ar_lm.py`, `nn/exact_read.py`, `nn/concept_memory.py`): document starts shared by a
  window's passes and extended window to window (`doc_starts(prev=)`); the farthest-point start no longer copies a
  host index to the card at every pick; the sliced group index writes its counts into the int16 table directly;
- fixed: a later pass's keys placed at a freed address were taken for the earlier pass's cached fp16 copy
  (`5ccc0af5`).

L40S, 141.5M, one 10,485,760-token text, bf16: the code merged on 2026-12-23 8,628 s → five kernels 1,187 s (the
needle text's 8 answer tokens the same as the merged code's) → 797 s with everything (10.8×). 2M on an A10G (the 3090's class): 170 s
(the first stage's 3090: 577 s). Same output, 524k read, 8,192 greedy next tokens: in bf16 the fast read differs
from the reference by 157 (L40S) and 140 (A10G), the reference from itself with another chunk size by 159; in fp32
by 50–78 tokens against 5, near-ties (median top-2 gap 0.02 logits). Measured and not kept: low-rank keys with a
proof (the keys fill all 64 directions), the scan without its score store (at most 10 % of the scan), fp8 / int8
scans (error bound 10–64× larger), a tile-first choice, three or more threads, 2^33 chunks.

**One switch, and the 🤗 export:** `nn/concept_tree.py` `FAST_READ` (`read_settings(FAST_READ)` for a block,
`set_fast_read()` for the process; each kernel falls back to the torch read off CUDA, without Triton or with other
head sizes). The Hub export vendors `nn/scan_triton.py` into the flat file (Triton is imported in a `try`, so
`trust_remote_code` still asks only for torch and transformers) and writes `fast_read: false` into a tree model's
config: `from_pretrained(..., fast_read=True)` applies the fast settings around each forward and restores them.
Fixed on the way: the export failed on this branch's tree code (`from nn import scan_triton` and
`import nn.concept_tree as ct_mod` became broken lines of the flat file); `tests/test_hub_export.py` passes again.

**Fixed by the tests on five cards (2026-12-25):** the fp16 key copies of `nn/scan_triton.py` were one entry shared
by the read threads, so a thread could read a copy its stream had not yet written, or another thread could free it
(two rows on two threads gave two different reads on a T4; with one row, the fp32 copy of the exact fallback scan
was made lazily inside a thread): each thread now makes and reads its own. The re-rank kernel needed 68 KB of shared
memory in fp32 and a T4 has 64 KB (the fp32 read crashed there): it takes fewer candidates a program where the card
has less. The Hub model under 🤗 Transformers 5 (the generation cache is called `cache` there): a cache handed to
`generate` was refused, and without one every new token read the whole prompt again; it now takes either name
(`tests/test_hub_export.py` passes under 4.57.6, 5.0.0, 5.12.0 and 5.27.1; on a card with the real checkpoint under
5.27.1 too). After the fixes: every card passes the GPU tests (L40S, A10G, L4, T4, RTX PRO 6000 Blackwell); from
262k to 4M tokens, on each card, the fast read's greedy tokens are as close to the reference's as the reference's
are to itself with other chunk sizes (bf16); the 0.5B reads 1M tokens 3.2× faster with the same closeness; the 10M
read on the L40S 782 s (790 s before; the fixes cost nothing in an alternating timing). Not changed: the T4 cannot run
bf16 (torch's compiler refuses it there, the reference too); it runs in fp32. `evaluation/bench_hub_generate.py
--chunk_max_div` gives the yardstick for generated text.

**How:** `evaluation/bench_long_session.py --fast_read` (or the five kernel flags with `--scan_elems 30
--read_threads 2`); `evaluation/bench_hub_generate.py --hub --fast_read` for the exported model. Tools: `--stream_times`, `--kprof_window` (now with the card's
idle gaps and its busy time over several streams), `--kprof_stack`, `--kprof_parts`; `check_stream_parity.py`
settings `kern5`, `fast`, `fast30`, `tree`, `newq`. Tests: `tests/test_scan_triton.py` (87 passed on an A10G with
`test_scan_fast.py`), `test_fast_read_edges.py` (two rows, several documents, a padded tail, masked keys, documents
shorter than a block, chunks that do not divide the queries, more threads than chunks, exact ties, a pool too small
for the proof, the streamed model read at odd lengths, the exported model with `fast_read`), `test_hub_export.py`,
`test_concept_tree.py`, `test_sliced_build.py`, `test_stream_reuse.py`. Not merged into `dev`.
Not measured: an RTX 3090 (Odra's cards busy), an H100 (no AWS capacity), the 0.5B model.

## [2026-12-22] - Long sessions on one GPU: the far read twice as fast, questions without a re-read, sessions on disk

**Why:** the author asked for the inference time of the tree models in long sessions (a 1M – 10M-token document read
once, then many questions), measured before anything was changed; it also sets the cost per item of an evaluation on
2M – 10M-token documents. The first code cut the far read's queries into pieces smaller than one block from 262k
tokens on (a fixed budget of 2^28 elements that also counted the scan's products), so an RTX 3090 stood at 41 – 49 %
use and a read was bound by the host; a question after a read copied the kept state or read the document again.

**What (same output by default: the tests below, the streamed read of 524k tokens in fp32 and bf16 on both real
checkpoints, far recall at 512k – 4M):**
- top-down read (`nn/concept_tree.py`): a chunk of queries has 2^30 elements wherever the card has 10.7 GB free and
  shrinks only below that (`chunk_elems`, `CHUNK_MAX`, `CHUNK_ROOM`); the scan's products are sliced on their own
  (`SCAN_ELEMS`); the fast scan (`SCAN_FAST`, `scan_top`: the visible prefix only, all heads in one product, a
  two-step top-k) picks the first scan's concepts bit for bit;
- streamed read: each block's grouping is kept from window to window (`set_stream_reuse`,
  `build_concepts_sliced(known=)`), the build runs a chunk of blocks at a time (`set_stream_slice`), session indexes
  drop the unit mean keys;
- cached decoder (`nn/incremental.py`): `mark` / `rollback` (a question without a copy of the read document),
  `feed_window` (a question in one forward), `grow`, `save_session` / `load_session` (1.04 kB a token, 1.2 s to load);
  `score_continuations` (2026-12-23, asked for by the comparison tier): the log-probability of each of several
  candidate continuations after one read (a step per token from a mark, rolled back), so a harness's
  log-likelihood requests on one document cost one read;
- Hub wrapper (`nn/perceiver_ar_hub.py`): a cache handed to a later `generate` call over the same document goes back
  to the end of the prompt (`feed_window_from`) instead of reading the document again;
- block masks at inference: the compiled build stops before the sort of each row's key blocks
  (`compiled_block_mask`, `MASK_SORT_EAGER`); the compiler wrote that sort out as one unrolled kernel and sat in the
  assembler for over 8 minutes on shapes not yet in the cache.

RTX 3090, first code → new. 141.5M, the read: 256k 75 → 28 s, 1M 345 – 402 → 197 – 205 s, 2M 1,013 → 577 s,
4M 3,440 – 3,490 → 1,980 – 2,035 s, 10M 20,305 → 10,281 s (one text); a question after a 1M read 34 → 6.2 s as one
window; kept state 4.2 → 2.2 GB per 1M tokens. 0.5B (40B tokens), the read: 1M 374 → 143 – 151 s, 2M 590 → 295 s;
a question at 1M 11.3 → 2.9 s. Reordered float operations alone move 1.5 – 2 % of greedy next tokens in bf16
(0.02 – 0.3 % in fp32); the yardstick for "same output" is the first code against itself with half-size chunks
(`evaluation/check_stream_parity.py`).

**Options that change the output (off by default, measured):** the scan in the first N reading passes only
(`set_scan_passes`; with two: far recall kept at 512k and 1M, 1.24× faster at 1M, loss on 64k documents +0.008 nats),
no scan, fewer reading passes (`--loop_rounds`), a half-precision pre-scan (`SCAN_PRE`, not worth it).

**Tools and tests:** `evaluation/bench_long_session.py` (first read, steps, block ends, questions, `--profile`,
`--dump`), `evaluation/check_stream_parity.py`, `evaluation/bench_hub_generate.py`; `tests/test_long_session.py`,
`test_scan_fast.py`, `test_stream_reuse.py`, `test_block_mask_build.py`, `test_sliced_build.py`. Open: host-side
stalls in reads past 2.5M tokens, a 10M session that fits one card, the published Hub export still carries the
first code. Merged into `dev` together with the 0.5B branch's code it was built on (E42, as of 2026-12-22).

## [2026-12-25] Test-set overlap scan of the shards a run reads

- `scripts/check_test_overlap.py`: looks up every 13-token window of every shard of a mix phase among the windows of
  the GSM8K, MATH-500, MATH and MBPP test questions and solutions; per test item and document, the share of its
  windows found, and whether the final answer stands in the matched span. A second check beside the build's 13-word
  filter: it reads the tokens the trainer reads, in every source (web text included). Tests:
  `tests/test_check_test_overlap.py` (planted items across chunk borders, document starts, answer reading).
- `infra/aws/jobs/e42a_overlap_check.sh`: the scan of m21mix_v7's phase "mid" (25 sources, 154B tokens) on one CPU
  node, shards streamed through memory; report next to the E42 runs in S3.

## [2026-12-24] - E42a pilot jobs: a cool-down reads another mix phase; the v7 data build

**Why:** the author approved E42a's two-arm pilot ("Commit and run two arm test").

**What:**
- `scripts/run_e33n.py`: `--rows_phase` (phase cool only) reads another phase of the mix (m21mix_v7's `mid`) instead
  of the trunk's rows; `infra/aws/jobs/e33n_run.sh`: `E33N_COOL_ROWS_PHASE` (no data cursor, the phase's own draw).
- `infra/aws/jobs/e42_trunk.sh`: `E42_MIX` (default m21mix_v6), `E42_ROWS` (rows a step on any node count),
  `E42_EXTRA_SET` (more command words, e.g. the `--set kd_*` settings), `E42_CKSKIP_MAX_GB` (default 64: the kept-layer
  peak). Defaults leave the trunk and cool-down jobs as they were.
- `infra/aws/jobs/e42a_pilot.sh` (arms `data`, `kd`, one node each) and `infra/aws/jobs/m21v7_data_build.sh`.

**Checks:** `tests/test_run_e33n_mix.py` 8 pass (a new test for `--rows_phase`); on Odra the real teacher with E42's
80B trunk weights through the model's loss (T = 1 / 2 / 3 → exits 2 / 3 / 4, KL 0.36 nats, backward runs).

## [2026-12-24] - Distillation from a same-tokenizer teacher (loop-matched); decontamination for documents; m21mix_v7 draft

**Why:** the author asked how to raise E42's benchmark scores ("You need to beat Qwen with our architecture"). The
proposal E42a needs a teacher loss and a reasoning-dense mix; nothing is launched.

**What:**
- `nn/kd_teacher.py`, `nn/perceiver_ar_lm.py`: `kd_teacher`, `kd_weight`, `kd_positions`, `kd_teacher_loops`,
  `kd_loop_matched` (off by default; old configs and checkpoints unchanged). The loss adds KL(teacher ‖ student) at
  `kd_positions` random positions per row; the teacher is frozen, outside the module tree (not saved); with
  `kd_loop_matched` a T-pass forward of the thinking loop is pulled toward a looped teacher's exit after T passes and
  the teacher runs only those passes (`kd_loop_offset` k: the exit after T + k passes). `kd/kl` and `kd/teacher_exit`
  in the periodic log. Teacher code only from a
  reviewed repo at its reviewed commit (Ouro-1.4B at 574fa66c), loaded from a clean folder with hashes checked; any
  other teacher with `trust_remote_code` off and safetensors only.
- `scripts/build_m21_mix.py`: trace sources may give `reasoning_column` + `answer_column`; docs sources may opt in
  to the 13-gram decontamination (`"decontaminate": true`); test sets may be local folders; up to 32 test sets.
- `data/mix_recipes/m21_mix_v7.json` (draft, not built): v6's sources + Dolmino maths, FLAN, StackExchange,
  OpenMathInstruct-2, SYNTH; 15 decontamination test sets; phase `mid`, 35B tokens.

**Checks:** `tests/test_kd_teacher.py` 11 pass (KL against a hand computation, the teacher frozen and unsaved, loop
matching, passes run, the code checks); `tests/test_build_m21_mix.py` 19 pass; think loop, hub export, concept tree
and run_e33n suites 203 pass; a laptop smoke run through the real trainer with SmolLM2-135M as the teacher.


## [2026-12-21] - Fast generation on consumer GPUs; compiled layers keep flex fused; Muon on TF32

**Why:** the author asked for faster training on H100s and fast inference on consumer cards (RTX 3090 – 5090). The
cached decoder refused E42's trained carry, re-read the whole past per token, kept full-length caches in local
layers, prefilled in one forward (1M out of memory on 24 GB) and ran each token as thousands of small
Python-launched kernels (≈ 25 tokens/s on a 3090 for the 141.5M, 15 for the 0.5B).

**What (decoder, nn/incremental.py, nn/perceiver_ar_hub.py; each exact against the forward, tests added):**
- the trained carry in cached decoding (add and replace); the per-token read top-down from `decode_sparse_from`
  (1,048,576) and dense below; local layers' caches are rings of their window; long prompts prefilled window by
  window (`stream_prefill_from`, 262,144), also for a densely read tree (E42's trunk read); a block end re-groups only
  the closed block;
- **CUDA-graph steps** (`decode_graphs`, on by default on CUDA): every position-dependent index read from a device
  tensor, captured once per block and replayed per token, the eager step's output bit for bit. RTX 3090, greedy, 128
  new tokens, eager → graphs: 141.5M 30 → 223 tokens/s at 1k, 28 → 195 at 16k, 25 → 155 at 64k, 25 → 123 at 256k;
  0.5B (T = 2) 18 → 119, 16 → 112, 15 → 101, 15 → 107; the 0.5B at 1M from out of memory to ≈ 53 at 8.1 GB. Greedy
  tokens identical in every graph/eager comparison (both models, 1k – 256k, real text).

**What (training):** `compile_blocks` keeps the local attention's flex call out of the compiled layer
(`torch.compiler.disable(recursive=False)`), so flex keeps its fused forward and backward; the E42 trunk runs whole
local layers compiled + Liger's fused cross-entropy (real trainer on 8 H100s: 216k against 196k tokens/s, the same
18 GB peak). Muon's Newton-Schulz products run on TF32 tensor cores (`MC_MUON_NS_PRECISION`, RTX 3090: 0.55 s against
0.76 s for the 0.5B's matrices, results within 0.2 %). Splitting the iteration over the processes (exact) is on branch
`claude/tree-05b-muon-shard`, not yet GPU-tested.

## [2026-12-20] - E42 speed work: compiled layers, detailed W&B numbers, multi-node AWS jobs

**Why:** the 0.5B trunk trains at ≈ 199k tokens/s on 8 H100s, ≈ 9 % of their bf16 peak. The 2026-12-19 H100 profile
of one step: ≈ 60 % of GPU time in small elementwise kernels (multiplies, copies, adds, sums), ≈ 25 % in the matrix
products, and more CPU time launching kernels (2.0 s) than GPU time (1.3 s). The author asked to squeeze the H100s
and use two nodes; W&B showed only loss, gradient norm, rate, data counts and speed.

**What:**
- `PerceiverARLM.compile_blocks()` + `--model_compile blocks` (`run_e33n.py --compile blocks`): each whole local
  layer compiled in place (static shapes), the reading layer eager. Same loss and gradients as eager on a tiny model
  (CPU: loss within 5e-7, gradients within 2e-11).
- `scripts/e42_step_profile.py` sprint variants and `e42_preflight.sh sprint`: the trunk as it runs against compiled
  layers, only the feed-forward and norms compiled, Liger's fused linear cross-entropy, 32 rows, no recomputation,
  one per H100; then 80 real trainer steps on 8 cards with compiled layers and Liger.
- `training/detail_callback.py` + `MC_DETAIL_LOG=1`: per part of the stack (prelude, memory loop, middle, thinking
  loop, coda, table) the gradient and weight norms, the thinking loop's gate and pass-embedding sizes, peak memory;
  the trainer logs the loss by the passes the loop ran (`think/loss_T<k>`) and tokens seen (`train/tokens_B`).
- Multi-node data parallelism (`MC_NODES=N`; 1, the default, is the old single-node path unchanged): `launch.sh`
  starts N nodes together in one zone, also in a cluster security group (`MC_SG_CLUSTER`); `node_run.sh` pairs them
  through `s3://BUCKET/coord/<pair>/` (rank, rendezvous address) and sets NCCL over TCP with many flows;
  `run_e33n.py` runs `torchrun --nnodes` and spreads a step's rows over every card; only the first node uploads the
  run folder; `keep_running.sh` counts every node in its budget check. `jobs/e42_pair_test.sh` +
  `scripts/nccl_bench.py`: the all-reduce bandwidth and 60 trunk steps on 16 H100s.
- `infra/aws/jobs/e42_trunk.sh`: layer recomputation in the trunk phase (the first three launches ran out of memory).

## [2026-12-20] - AWS spend heartbeat at the node's own zone price (E42's cap)

**Why:** `infra/aws/launch.sh` wrote the highest spot price across the zones into the node's spend heartbeat
($38.5/h for a p5.48xlarge on 2026-12-19/20) while the node paid its own zone's price ($20.0 in us-east-1c, $24.9 in
us-east-1e). The money guard (`keep_running.sh`, `status.sh`) then counted E42's $4,000 cap about 1.6x too fast and
would have stopped the trunk near 55 – 65B tokens instead of the ≈ 85B the cap pays for.

**What:** each zone tried gets its own user data with that zone's spot price (`@ZONE_PRICE@`); on demand, or a zone
without a quote, keeps the old price. The launch check in `keep_running.sh` still uses the highest price (a launch
may land in any zone). Heartbeats already written stay as they were (over-counted, the safe side).

## [2026-11-27] - E41: the planted-number test's fair score, a recorder of the read's choices, the re-rank
## [2026-11-26] - E39a: living concepts trained with every span competing

**Why:**
- The planted-number test counted a number as read only when the first predicted token was its first token; a
  model that says a colon or a quote first and then copies every digit scored half. Two wrong readings were
  logged before this was seen (corrected in the spec's log).
- Run 5's remaining misses at 128k-256k: the digit to copy scores among the best tokens of the whole row for the
  query in every pass of the reading layer, while the summary of its concept (about 8 tokens) ranks in the
  hundreds, so the place is opened in some passes only.

**What changed:**
- [changed] `scripts/e41_long_needle.py` - reports `digits_after_first` (every token after the first right) and
  `said_first_instead` next to the strict score; `--top_k`, `--width`, `--rerank` overrides.
- [added] `nn/concept_tree.py` - `WATCH`, a recorder for diagnostics (off unless set): per call of the top-down
  read, which watched source positions a query opened, where its attention went (window, sinks, opened tokens,
  summaries, the watched tokens), the scan rank of the watched tokens' concepts and the rank of the tokens
  themselves among every token the query may open. `scripts/e41_needle_why.py` runs the planted-number texts
  with it.
- [added] `tree_rerank` n (config, args, `nn/concept_tree.py` `member_table`, `member_best`; the top-down read,
  the cached decoder's `choose_chunk`, the streamed read): the scan's best n concepts are put in the order of
  their best member token's own score for the query (the first 16 members of a concept), and the best
  `concept_width` of those open tokens. Arm `tree_xl_scan_rr` (n = 512). Costs about a quarter more read time at
  128k (13.7 s to 17.0 s per forward on one RTX 3090; the first form, gathering element by element over the
  padded member table, tripled it).
- [added] `scripts/gpu_when_free.sh` (a per-card queue with a lock for home tests), `scripts/e41_home_screen.sh`
  (one long-stage screen with its checkpoint copier and evaluator), `SCHED=decay` in `scripts/e40_train.sh`;
  `scripts/e41_ck_watch.sh` takes its card through the queue.
- [changed] `infra/aws/jobs/e41_long.sh` - a fourth argument to skip the on-node planted-number part, and
  `E37_EVAL_NO_OLDLOOP=1` (`infra/aws/jobs/e37_evals_long.sh`) drops the old-loop decode check that kept two paid
  nodes busy for hours after their real tests.

**Impact:**
- Every planted-number figure logged before 16:08 UTC on 2026-11-27 is the strict score and undercounts models
  that open with a quote or a colon; the spec's log carries both scores from then on.
- Nothing changes for models without `tree_rerank`; the recorder is inert unless set.

**Tests:** `tests/test_concept_tree.py` (the re-rank: unchanged when every candidate is opened anyway, causal,
independent of the chunking, the row's best-scoring token always opened; the cached decoder and the streamed read
with it).

---

## [2026-11-27] - E41: tokens opened from the best concepts of the whole row; reading window by window

**Why:**
- Walking down the tree to choose which tokens to open fails for single facts: a node of thousands of tokens
  averages one fact away, and a planted number's success tracked the share of upper nodes followed. Scoring every
  closed concept of the row for the opening (the tree then bounds the summaries only) restored it.
- A forward of 1M tokens does not fit a 24 GB card in one piece.

**What changed:**
- [added] `nn/concept_tree.py` - `tree_read_sparse(scan=True)` (config `tree_scan`): tokens are opened from the best
  concepts of the whole row, one matrix product per head with a running maximum (the variance term folded into
  the product), scores in fp32 whatever the model's precision; `scan` passed through `choose_chunk`,
  `tree_choice`, `tree_read_stream` and the cached decoding.
- [added] `nn/perceiver_ar_lm.py` - `PerceiverARLM.hidden_states_streamed` (a long row read in windows, default
  65,536 with 8,192 overlap; the reading layer's keys and values carried from window to window per loop pass,
  concepts and tree rebuilt per window; `Attention._tree_read_window`, `Attention.stream`). Forward only.
- [added] `tree_span` (experimental, forward only, off): an opened token brings the tokens after it. Parked: no
  help on the planted-number test without training.
- [added] `scripts/run_e33n.py` arms `tree_xl_scan` (`tree_xl` + `tree_scan`), `tree_xl_scan_read` (the same with
  only the reading layer's attention training, `train_only_params layers.3.attn.`), `tree_np_side`.
- [added] `scripts/e41_long_needle.py` - `--scan`, `--span`, `--stream_from`, `--window`, `--overlap`;
  `scripts/e41_needle_battery.sh` (one model on one home card: 32 numbers at 64k, 128k, 256k in one forward, 8 at
  512k and 1M window by window); `scripts/e41_ck_watch.sh` (copies a screen's checkpoints to the NAS and tests
  each one); `scripts/e41_rate_screen.sh`.
- [fixed] `infra/aws/watch_run.sh` - a single failed S3 read no longer ends the watcher once the stage log has
  been read; `WATCH_SPEED_LINES` for stages that log fewer than 33 lines.

**Impact:**
- A model with `tree_scan` reads 1M tokens on a 24 GB card in about 6 GB (327 s per text on one RTX 3090).
- Nothing changes for models without `tree_sparse` / `tree_scan`.

**Tests:** `tests/test_concept_tree.py` (the top-down read against the streamed read with and without the scan,
streamed reading against the single forward, spans causal and inside the cap), `tests/test_concept_tree_cuda.py`
(`top_down_scan`, `scan_bounded`).

---

## [2026-11-27] - E41: the top-down read, rows of 262,144 tokens, wide summaries

**Why:**
- No row was ever longer than 65,536 tokens: the concept read, and the tree's bounded read as first built, score
  every concept of the row for every query, so a training step's cost and memory grow with the square of the row
  (128k rows fill a 24 GB card, 256k rows do not fit). The released 150M models find a planted number at 64k and
  never at 256k. The author's roadmap starts with memory on text at 256k (spec log, 2026-11-27).
- A summary handed a reader 64 numbers shared by all 14 heads; the reasoner's corrections to them had not helped
  the closed-book rows.

**What changed:**
- [added] `nn/concept_tree.py` - `tree_read_sparse` (config `tree_sparse`): the bounded read made top-down. A query
  scores, level by level, only the children of the nodes it followed (packed lists from `sparse_index`) and each
  level's roots; the same read as `tree_read_stream` for bounded rows chosen by descent (`reads_top_down`). Its own
  backward: a chunk of queries is computed without a graph and recomputed alone (`_SparseChunk`); gradients to the
  row's keys, values and nodes go through one buffer per tensor (`_SparseAnchor`). Cost per token flat in the row's
  length (one RTX 3090: a 256k forward 19 s and 8 GB; training rows of 64k and 128k both about 4k tokens/s).
  `row_reads(top_down=True)`: every training row bounded, by descent; a cut row keeps its bound above the cut.
- [added] wide summaries (`tree_wide`): `Attention.tree_writer`, a zero-initialised linear read of a node's mean
  state that gives every query head its own value slice (`TreeIndex.val_h`), in the reference, flex, streamed,
  top-down and cached reads. Trained in the reasoner's AdamW group (`--tree_reasoner_lr`).
- [added] `scripts/run_e33n.py` arms `tree_wide`, `tree_xl` (top-down, rows 80 % bounded and 20 % cut, evaluation
  at 64 followed per level by descent), `tree_xl_wide`.
- [added] `scripts/build_reasoning_rows.py` - sets `recall_256k` and `recall_128k`: recall rows whose prose is
  several books in a row (`join`), since one book in twenty holds 262,144 tokens.
- [added] `data/mix_recipes/m21_mix_xl1.json` (one phase at 262,144 tokens: single long documents 40 %, recall rows
  25 %, packed shorter documents 35 %) and `m21_mix_xl128.json` (the same at 131,072, for 24 GB cards);
  `scripts/e41_xl_data_build.sh` (home build), `infra/aws/jobs/m21xl1_data_build.sh` (AWS; `M21_COPY_ONLY` in
  `m21v3_data_build.sh` copies only the sources a mix reads).
- [added] `infra/aws/jobs/e41_long.sh` - the 256k stage as `e33n_run.sh`'s `long` phase on `m21mix_xl1` from a
  finished model (the run folder is seeded with it as stages 1 and 2); `E33N_LONG_STAGE` names the phase on W&B.
- [added] `scripts/e41_long_step.py` (time and memory of a training step by row length), `scripts/e41_read_profile.py`
  (a forward's time by read), `--top_down` in `scripts/e41_long_needle.py`.
- [changed] `scripts/e40_train.sh` - `MUON_LR` / `ADAMW_LR` (other constant rates), arms `tree_xl*`.

**Impact:**
- Rows of any length can be trained where the saved layer inputs fit (0.94 GB per block at 256k: 48 GB cards).
- With every tree option off nothing changes; a model without `tree_sparse` reads as before.

**Tests:** `tests/test_concept_tree.py` (78: the top-down read against the streamed read in 18 cases, forward and
gradients; the model with `tree_sparse` against the bounded model; checkpointing; wide summaries),
`tests/test_concept_tree_cuda.py` (30), `tests/test_build_reasoning_rows.py` (28).

---

## [2026-11-26] - E41 tree concept model: the concept tree over the concept read

**Why:**
- The author asked for a new architecture built around a tree of learned summaries, read from trunk to leaves, with
  NCM's training signals, a next-concept loss and a thin decoder's access to every level (spec
  `docs/experiments_specs/ahead/E41_tree_concept_model.md`, plan `E41_plan.md`, alignment page
  `docs/3_Evaluations_and_Baselines/e41_architecture.html`). AWS money up to $2,000.

**What changed:**
- [added] `nn/concept_tree.py` - levels of exact summaries above the concept read's concepts (`build_tree`: 8 nodes
  per container, containers of 512 → 4k → 32k … tokens; statistics add, no weights), the top-down choice with
  per-row budgets (`tree_choice`, scores `lookahead` and `descent`), the read (`attend_tree`: dense reference and a
  flex path of two calls merged by log-sum-exp), the closed-book row draw (`row_reads`), the reasoner over the
  tree's nodes (`TreeReasoner`: key and value corrections, a plan per block, next-concept prediction on codes of a
  fixed random projection with moving-average codebooks), the route loss, probe scalars (`read_stats`).
- [changed] `nn/perceiver_ar_lm.py` - `concept_tree` and 18 `tree_*` config fields over `par_global_read concept`
  (all off = the concept read, unchanged); `Attention._tree_read`; the reading block may return auxiliary losses as
  a second output (`_call_block_aux`), so they train under gradient checkpointing; `pop_train_stats` reports
  `tree/next_word_loss`, `tree/next_concept_*`, `tree/route`.
- [changed] `nn/incremental.py` - cached decoding of the tree read (per-pass tree with the reasoner's corrections,
  the one-query top-down read, the plan); refuses when a tree probe is armed.
- [changed] `training/concept_pretraining_args.py`, `training/concept_pretraining_factories.py` - the fields and
  their pass-through; a warm start may add `tree_reasoner.` weights (fresh, zero outputs).
- [changed] `scripts/run_e33n.py` - arms `tree` (148.9M at m120t), `tree_noaux`, `tree_read`, their tiny sizes, `tree`
  in the 150M size check.
- [changed] `evaluation/long_context_use.py` - memory modes `tree<N>`, `descent<N>` (bounded reads), `cut<M>`
  (nothing below level M read, no token opened).
- [added] `scripts/e41_tree_view.py` - a tree-read view of a concept-memory checkpoint and its check table.
- [added] `infra/aws/jobs/e41_tree.sh` (stages 2–3 from concept memory's stage 1 on `m21mix_v4`, experiment E41),
  `infra/aws/watch_run.sh` (a run's watcher: loss and speed marks, a money cap per run); plain W&B names for the
  tree arms in `e38_full.sh`.
- [added] `tests/test_concept_tree.py` (32), `tests/test_concept_tree_cuda.py` (17), three tree arms in
  `tests/test_incremental_decode.py`.
- [merged] `origin/claude/concept-use-fix` (E39 living concepts, recall recipes `m21mix_v3` / `v4`, shared read
  helpers) into `tree-concept`; `tests/test_long_context_use_switch.py` uses a mode name no read knows.

**Checked:** with every node followed the read equals the concept read (CPU tests, flex on an RTX 3090, and the
released 150M weights at 16k: hidden states identical); flex = reference forward and backward for bounded, cut and
training rows; cached decoding = full forward to 6e-7.

---

- [fixed] `infra/aws/keep_running.sh` - `alive()` checks each region query's exit code: a failed query counts the
  node as alive (logged with the error, retried next interval); only answers from every region with no instance id
  read as gone. Tested with a fake `aws` (failing, empty, one node, second region failing); the old check returned
  "gone" on a failing query.
## [2026-11-24] - E40 depth-mixed read: pre-flight, the depth-mix component, home data and the retrofit pipeline

**Why:**
- The author asked whether the concepts are the main source of the far past, given the skip connections, and to
  test DeepCrossAttention's depth mixes (spec `docs/experiments_specs/done_failed/E40_depth_mixed_read.md`). Home cards
  only, no AWS money.

**What changed:**
- [added] `nn/depth_mix.py` - DeepCrossAttention's GRN-v3 mixes over the stream's depth increments for a layer's
  query, key and value inputs (`par_depth_mix`: `read` = the reading layer's four loop passes, `dca2` = 2-DCA on
  every layer run). Written as stream + Σ (b' + gate) ⊙ column, so a warm start is exactly unchanged (fp32 logits
  identical at 16k and 64k); the gate is relu with gradient 1 at 0 (the paper's zero start could never learn) and
  reads the mean over dimensions (with the sum, one Adam step moved it by ~0.7); the three mixes of a run share
  each column's work, compiled in training (`DEPTH_MIX_COMPILE=1`).
- [changed] `nn/perceiver_ar_lm.py` - config `par_depth_mix`; `Block._forward_mixed` (query / key / value from the
  three mixes, the feed-forward reads the query mix + attention, as the paper); `Attention.forward(x_kv=)` and
  `kv_raw(xv=)` for separate key and value inputs; the concept read's eval switch `concept["open"]` (summaries only).
- [changed] `nn/incremental.py` - cached decoding with depth mixes, and with the summaries-only switch.
- [changed] `training/` - `--par_depth_mix`, warm start allows the fresh `depth_mix.*` weights, `--depth_mix_lr`
  (the mixes' own constant AdamW group under Muon).
- [changed] `scripts/run_e33n.py` - arms `e40_read`, `e40_dca2`; `--constant_lr`, `--depth_mix_lr`.
- [changed] `evaluation/long_context_use.py` - memory mode `sumonly` (nothing opened, every concept a summary).
- [added] `scripts/depth_weights.py` (α, β, σ and the mixes' weights of a checkpoint), `scripts/e40_identity.py`
  (P3), `scripts/e40_longctx_summary.py` (one model or two paired by document, the summaries' share of the read),
  `scripts/e40_data_build.sh` (the 16k and 64k phases' sources of `m21mix_v2` rebuilt at home at small scales),
  `scripts/e40_train.sh` (one arm: 16k rows then 64k rows, constant rates), `scripts/e40_pipeline.sh` (three arms,
  the halfway kill mark, the release tests), `scripts/heat_guard.sh` (pauses our own GPU jobs on a card at 79 °C,
  resumes at 72 °C, by PID).
- [added] tests: `tests/test_depth_mix.py` (identity, gradients, causality, checkpointing, the shared kernel, CUDA
  compiled = eager), the mixed arms and summaries-only in `tests/test_incremental_decode.py`, summaries-only in
  `tests/test_long_context_use_switch.py`.
- [added] `scripts/e40_compare_arms.py` (the arms' marks from their release-test folders); results in
  `docs/2_Experiments_Registry/results/evaluations/E40_*`, run report
  `docs/2_Experiments_Registry/run_reports/e40_depth_mixed_read_20261125.md`.

**Result (2026-11-25):** E40 closed in `done_failed/` (K3 tripped, verdict Watch): both mixed arms tie the paired
control on 64k documents; the concepts' summaries alone carry 18 % of the memory read at 64k. The depth-mix
component stays in the code (off by default) for a later from-scratch test.
## [2026-11-26] - E39a: living concepts trained with every span competing

**Why:**
- E39 failed on single lookups past 8k and on long text; the flat search at test time (R2) brought the lookups back,
  so the author approved stages 2-3 again with the flat search in training ("Rerun stages 2–3").

**What changed:**
- [added] `scripts/run_e33n.py` - arm `living_flat` = `living` with `living_search = "flat"` (same parameters; the
  tiny pipeline settings of `living`).
- [added] `infra/aws/jobs/e39a_flat.sh` - stages 2-3 from E39's stage-1 weights on `m21mix_v4`, folder `runs/e39a/`.
- [changed] `infra/aws/jobs/e38_full.sh` - the arm's plain W&B name ("living concepts, every span competing").
- [added] `docs/experiments_specs/ahead/E39a_living_flat.md` - the flavour's spec with its pass and stop marks.

## [2026-11-24] - Spot keeper: a failed node query no longer reads as "node gone"

**Why:**
- At 14:41 UTC `DescribeInstances` failed once with AuthFailure (the login check had passed seconds before); the
  recall run's keeper read the empty answer as "no node" and tried to launch a second node while its node trained.
  Only the full G spot quota stopped it. Two nodes of one name would resume the same checkpoint and write the same
  run folder in S3.

**What changed:**
- [fixed] `infra/aws/keep_running.sh` - `alive()` checks each region query's exit code: a failed query counts the
  node as alive (logged with the error, retried next interval); only answers from every region with no instance id
  read as gone. Tested with a fake `aws` (failing, empty, one node, second region failing); the old check returned
  "gone" on a failing query.

## [2026-11-22] - E39 spec (living concepts); AWS budget cap $5,000

**Why:**
- The author chose the next reading-layer memory after the walkthrough of the four 150M models ("I like the dynamic
  span grouping", "Start Stages 1 and 2 together, I've raised the budget to $5000").

**What changed:**
- [added] `docs/experiments_specs/ahead/E39_living_concepts.md` - the frozen spec: contiguous spans cut on the
  reading layer's own keys, document-wide concepts formed online with one causal version per 512-token stride, a
  two-level choice by match, summaries for the unopened rest; pre-flight checks, pass and kill marks against the
  measured 150M concept-memory and topic-index scores, the plan. No code yet.
- [changed] `infra/aws/env.sh` - `MC_BUDGET_USD` default 4000 → 5000 (the cap `keep_running.sh` checks before every
  launch).
- [changed] `docs/1_Strategy_and_Plans/agenda.md` (current focus), `docs/glossary.md` (span, living concept, the two
  thresholds, concept version, two-level choice).

## [2026-11-21] - The 150M family drawn: architecture page and NN Builder designs

**Why:**
- The author asked for a deep, step-by-step walkthrough of the four ~150M models (concept memory, topic index,
  catalogue, full attention), refreshed HTML reports and NN Builder designs; none of the `m120t` models had either.

**What changed:**
- [added] `docs/3_Evaluations_and_Baselines/e38_150m_architectures.html` - one page for the four `m120t` models: a
  model switch, the network step by step (what each step does, why, shapes at a 16k row, weights), what one reader
  sees in the reading layer, the four reads side by side, trainer-exact weight tables and the training stages.
- [added] `tools/nn-builder/designs/e38_*_150m.json` - the four designs, totals pinned to the trainer (141,506,208 ×3;
  catalogue 145,607,265), with the tied factorised head (output through a 896 → 384 projection onto the shared table).
- [changed] `docs/experiments_specs/ahead/E38_long_budget_mix.md` - Builds-on points to the page and the designs.

**Found while reading the code:** in the catalogue model the page writer is trained by the index loss only. The cards
choose what opens but are not in the read (`_attend_catalogue`), so the next-token loss never reaches the writer. The
writer's parts that only feed its own note keys and values, or the unused page-start address, stay in the graph through
0× terms and get zero gradient: `addr`, `to_k`, `to_k_read`, `to_v`, `to_v_state`, `k_out_norm`, `out_norm`,
`read_norm` (164,928 of its 4,100,544 weights). The catalogue card's line "learns the filing through the next-token
loss and an index loss" overstates the first.

## [2026-11-19] - Closed read: room for many documents per row

- `nn/perceiver_ar_lm.make_message_mask_pred` packs the closed read's slot code as doc · 2¹⁷ + close for rows of
  ≤ 131,072 tokens (≤ 16,383 documents per row) and keeps doc · 2²² (≤ 511 documents) for longer rows. The E38
  catalogue run crashed in its 16k phase on 2026-11-19 on a row of 2,637 tiny documents. Masks are unchanged
  wherever the old code ran (close ≤ S − 1 < stride). Test: `tests/test_text_memory.py::test_closed_mask_many_documents_per_row`.

---

## [2026-11-18] - Second public release (topic index) and one protocol for every release

**Why:** the 150M LSA port was scored with the concept-memory card's protocol and released as
`Meridian21Lab/topic-index-140m-11.5bt` (author's name for it); the author asked for the same template and method for
every model, cards that read alike, Hub ids instead of "sibling", and the cards of models on the same data aligned
and cross-linked.

- **`scripts/release_evals.sh`:** the whole release protocol for one `perceiver_ar` checkpoint (board tier, 7 core
  tasks, board tier through the stock `hf` model on the `from_pretrained` export, samples, cross-model long documents,
  our long-context tests at 16k / 64k / 128k, RULER 4k–32k with saved replies) over a shared GPU queue that waits for
  idle cards; `ONLY=` reruns a subset.
- **`evaluation/long_context_use.py`:** "memory off" also switches the LSA read off (`lsa_off`); it was a silent
  no-op on LSA checkpoints. Switches a checkpoint does not have are refused. **`long_context_compare.py prepare`**
  builds a missing document cache instead of failing.
- **Cards:** `docs/release/hf_card_topic_index_150m/` (new) and `hf_card_concept_memory_150m/` aligned: one section
  order, shared sections from one template, both models in every table, one figure script (`CARD` line differs) with
  one colour per model; each model's raw results ship in the other card's folder (`cm_` / `ti_` prefixes).
- **Skills:** `model-release` rules 15–19 (Hub ids, line names, families of cards, one figure script, same protocol
  and loading first), card template v4, evaluation traps (switch no-ops, RULER prompt pairing, GPU checks, export
  into an empty folder, quoted heredocs); `huggingface-project` (org write token, `move_repo`, new lines);
  `experiment-evaluate` (the protocol script, switch checks, RULER pairing).

---

## [2026-11-18] - Hub releases that load with `from_pretrained`

**Why:** the first public release (150M concept memory) could only be used by cloning the repo and calling our
loader; the author asked that every release load with `AutoModelForCausalLM.from_pretrained` and be smoke-tested that
way before it goes public (spec `docs/engineering_specs/hub_from_pretrained_loading.md`).

- **Export:** `scripts/export_hub_model.py <checkpoint> <out_dir>` vendors the `nn/` modules a `perceiver_ar`
  config uses into flat `modeling_perceiver_ar.py` / `configuration_perceiver_ar.py` (generated from the source, never
  edited), adds `auto_map`, switches off training-only fields (`use_liger`, the AWS `tokenizer_name`, flex as the
  default backend), copies weights + tokenizer and writes `export_manifest.json`.
- **🤗 interface:** `nn/perceiver_ar_hub.PerceiverARForCausalLM` (same weights and keys as `PerceiverARLM`):
  `labels=` gives the eval loader's per-token loss (no z-loss); 🤗 `generate` (greedy, sampling, beam search) runs
  over the cached decoder through `PerceiverARCache`, re-prefills when the row is full, falls back to the uncached
  loop where the cache does not cover a read. `IncrementalDecoder.reorder` (beam search) is new in `nn/incremental.py`.
- **Release checklist:** `scripts/hub_smoke_test.py` (load from the Hub id, score one sentence, sample 20 tokens) in
  the `model-release` and `huggingface-project` skills.
- Checked: `tests/test_hub_export.py` (CPU tiny models; the 150M checkpoint on an Odra RTX 3090: same loss as our
  loader, 32 greedy tokens identical to our cached greedy); clean venvs with Transformers 4.57.6 and 5.23.0.
- Backfill: `Meridian21Lab/concept-memory-140m-11.5bt` now loads with `from_pretrained` (Hub PR #1, merged 15:00 UTC;
  exported from `2e6b9573`); the export writes no server names or local paths into public files.

## [2026-11-14] - Plain W&B names for the AWS long runs

- `training/utils_training.init_wandb` reads `MC_WANDB_NAME` (display name), `MC_WANDB_TAGS` (extra comma-separated
  tags) and `MC_WANDB_NOTES` from the environment; the run id, which resume relies on, stays the coded identifier,
  now also stored as config `run_name_code`. Nothing changes for jobs that set none of them.
- `infra/aws/jobs/e38_full.sh` sets them per arm in plain words ("150M concept memory, Muon"; tags E38, size, mix,
  arm, optimizer, seed, plus `leaderboard` from `e38_board.sh`), and `e33n_run.sh` adds the stage ("stage 1 of 3").
- Checked: `tests/test_training_runtime_contract.py::test_init_wandb_takes_plain_labels_from_the_job`, and a two-stage
  Odra run with offline W&B logged "30M concept memory, AdamW, stage 1 of 3" and "… stage 2 of 3".

## [2026-11-14] - E37c follow-up: no-cut control mode, same-document re-exam

**Why:**
- E37c could not say whether its memory-only gain and its one-agent loss came from the cuts or from more long-document
  training, and its two exams had drawn different documents. The author approved the control ("Yes, run it").

**What changed:**
- [changed] `scripts/run_e33n.py` - `--cut_max 0` drops the cut settings of the split phase (same rows, rate, seed).
- [changed] `infra/aws/jobs/e37c_split_ft.sh` - words MODE (cut | nocut) and PROBE_SEED (a node job gets words, not
  environment).
- [added] `infra/aws/jobs/e37c_reexam.sh` - the untuned and cut-tuned models on probe documents from one seed.
- [added] `scripts/a2a_paired_compare.py` - the three-model table on paired documents with McNemar tests.

**Related:** `docs/2_Experiments_Registry/run_reports/e37c_two_agent_split_training_20261114.md` (follow-up section)

---

## [2026-11-14] - Two-agent probe: documents from a seed

**Why:**
- E37c's exam was meant to use the documents of 2026-11-13 and did not: lm-eval's needle generator draws needles,
  keys and depths from the global random state, and the probe never seeded it. Two checkpoints were therefore
  compared on different documents (found when the references of the two runs did not match).

**What changed:**
- [added] `scripts/a2a_split_probe.py` - `--seed N`: the documents of every (task, length) cell come from that seed
  (checked: the same seed gives the same documents); -1 = unseeded, as the earlier runs were. Recorded in the output.

**Related:** `docs/2_Experiments_Registry/run_reports/e37c_two_agent_split_training_20261114.md` (the run's result)

## [2026-11-14] - E37c: cut rows, so a model can be trained as two agents (spec, code, job)

**Why:**
- The eval-only two-agent test of 13 Nov: agent B with only agent A's memory finds 43 % of the needles at 16k against
  97 % for one agent, while the same memory plus A's last 16 tokens' local caches gives 93 %. The memory holds the
  answer; B fails on its cold start, a state training never showed the model (an empty local window with a full
  memory). The author approved a short fine-tune that trains on that state (14 Nov, "Yes, spec it").

**Impact:**
- Any arm without a notebook or message boundary (dense, LSA port, concept read) can now be trained with rows cut at
  random points. A training row with a cut is the two-agent setting of `nn/agent_split.py` (unit-tested equal).
- Off by default: no change to any existing run, checkpoint or eval.

**What changed:**
- [added] `nn/perceiver_ar_lm.py` - `par_cut_gap_min` / `par_cut_gap_max` / `par_cut_prob` (config), `draw_cuts`,
  `cut_sides`, the `cut_ids` argument of `forward` and `hidden_states`. In a cut row the local (sliding-window) layers
  get a side id per stretch between cuts; layers with the full pattern keep the document id. Cuts are drawn in
  training mode only; refused with a notebook, a message boundary, n-gram input tables or the local sink.
- [added] `training/concept_pretraining_args.py`, `training/concept_pretraining_factories.py` - the three switches.
- [added] `scripts/run_e33n.py` - phase `split` (the decay's 16k rows in another order, the long phase's rate,
  0.2B tokens at m100, `--cut_min` / `--cut_max`).
- [added] `scripts/a2a_cut_loss.py` - the loss of the positions 0-7 / 8-31 / 32-127 / 128+ after a cut against the
  same positions without cuts, and the loss on rows cut as training cuts them.
- [added] `infra/aws/jobs/e37c_split_ft.sh` - pre-flight, training with checkpoints to S3, then the two-agent probe
  with the settings of 13 Nov; writes only to its own folder `runs/e37c/`.
- [added] `tests/test_cut_rows.py` - 17 tests (no cut = the plain forward; a cut row = the two-agent decoder for
  dense, LSA and concept reads; local layers stop at a cut; chained cuts; the draw; refusals).
- [added] `docs/experiments_specs/done_failed/E37c_two_agent_split_training.md`,
  `docs/3_Evaluations_and_Baselines/e37c_architecture.html` (alignment page).

**Checked:** 17 new tests and 278 existing model / trainer tests pass. Laptop pipeline checks only (no conclusions):
12 training steps of the tiny size with cuts; the cut-loss script on the 100M checkpoint at 2,048 tokens.

**Related:** `docs/experiments_specs/done_failed/E37c_two_agent_split_training.md`

## [2026-11-13] - Two agents from one trained 100M model, eval only: the hand-over works with A's last tokens, not with the memory alone

**Why:** can the 100M models already show agent-to-agent work through latents, with no training, and what does it
cost in bytes and time against sending the text.

- `nn/agent_split.py` (new, `SplitDecoder` on the cached decoding). Agent A = the prefill of the document; its memory
  = the reading layer's key and value per token and loop pass. Agent B = the steps over its own text and its answer.
  With the split on, B's local layers read B's own tokens only; the reading layer is unchanged, so A's memory is all
  that crosses. Options: `tail` (B's local layers still read A's last N tokens), `bits` (A's memory on a coarse
  grid, the read's index rebuilt from it), `blank` (no memory: the floor). Counts the traffic of handing the memory
  over and of a remote read (B sends its queries, A returns the read vector and the log of its softmax mass).
  Full attention, LSA's read and the concept read; the note reads and n-gram input tables are refused.
  `nn/incremental.py`: an optional `trace` hook in the concept read (the keys and summaries a read opens).
  `tests/test_agent_split.py` (14): split off = the tokens and hidden states of one row; split on = scrambling
  every local layer's cache of A's tokens changes nothing for B; blank memory = B decoding alone.
- `scripts/a2a_split_probe.py` (new): RULER needle documents cut at the question into A's document and B's text.
  Conditions: one agent; full state (split off); memory only; memory + A's last N tokens; memory + a 148-token
  preamble of B's own; 8 / 4-bit memory (on the preamble start); no memory; the previous document's memory. Records
  seconds and sizes (text as UTF-8, zstd-19, bits under the model itself; memory; remote read; what the concept
  read opened). `scripts/cramming_probe.py`: `--bin` (documents from a token shard).
  `infra/aws/jobs/a2a_probe_node.sh` (new).
- Run: 100M models (3.4B tokens), two spot g6e.xlarge in us-east-1, 13 Nov 21:34 UTC - 14 Nov 00:18 UTC, $8.15.
  Node `a2a-e37a-short` ran four jobs on one card (12 answer tokens); node `a2a-dense` came up from a launch retry
  and ran the first, heavier configuration (50 documents, 32 answer tokens, bits on every document) — it was noticed
  only at 23:37 UTC. % of needles found; `number` = RULER niah_single_1 (repeated filler), `essays` = niah_single_2:

  | model, task, length (n) | one agent | full state | memory only | + A's last 16 | + B's preamble | 8-bit | 4-bit | none / other doc |
  |---|---|---|---|---|---|---|---|---|
  | concept read, number, 4k (30) | 100 | 100 | 63 | 100 | 90 | 93 | 80 | 0 / 0 |
  | concept read, number, 16k (30) | 97 | 97 | 43 | 93 | 40 | 33 | 33 | 0 / 0 |
  | concept read, number, 32k (20) | 90 | 90 | 35 | 60 | 20 | 20 | 0 | 0 / 0 |
  | concept read, number, 64k (12) | 83 | 83 | 17 | 58 | 8 | 17 | 17 | 0 / 0 |
  | concept read, number, 64k (20, second run) | 100 | 100 | 40 | 95 (last 32), 100 (last 64) | 15 | – | – | 0 / 0 |
  | concept read, essays, 4k / 16k / 32k (30 / 30 / 20) | 63 / 10 / 10 | 63 / 10 / 10 | 10 / 10 / 20 | 43 / 23 / 15 | 27 / 7 / 10 | 13 / 13 / 27 | 7 / 27 / 13 | 0 / 0 |
  | LSA port, number, 4k / 16k / 32k (20 / 20 / 14) | 100 / 100 / 100 | 100 / 100 / 100 | 40 / 25 / 7 | 80 / 80 / 79 | 50 / 30 / 14 | 40 / 30 / 10 | 30 / 10 / 0 | 0 / 0 |
  | LSA port, essays, 4k / 16k / 32k (20 / 20 / 14) | 95 / 50 / 57 | 95 / 50 / 57 | 80 / 45 / 43 | 90 / 45 / 57 | 85 / 70 / 57 | 80 / 60 / 50 | 80 / 70 / 40 | 0 / 0 |
  | dense, number, 4k / 16k (30) | 77 / 70 | 77 / 70 | 17 / 43 | 60 / 57 | 53 / 57 | 40 / 47 | 27 / 27 | 0 / 0 |
  | dense, essays, 4k / 16k (30) | 97 / 57 | 97 / 57 | 7 / 33 | 73 / 47 | 73 / 40 | 80 / 40 | 67 / 47 | 0 / 0 |
  | dense, number, 4k / 16k (50, first configuration) | 70 / 72 | 70 / 74 | 20 / 52 | 44 / 38 (last 64: 62 / 60) | 40 / 54 | 40 / 56 | 28 / 40 | 0 / 0 |
  | dense, essays, 4k / 16k (50, first configuration) | 88 / 54 | 88 / 54 | 12 / 38 | 70 / 54 (last 64: 86 / 48) | 74 / 38 | 72 / 38 | 56 / 36 | 0 / 0 |

  The 8 / 4-bit columns of the 12-token runs cover the first 15 documents of a cell (10 for the LSA port, 6 at 64k).
  In the 50-document run they cover all: 6 bits 36 / 52 / 72 / 36 and 3 bits 12 / 22 / 40 / 30 in the row order
  above, so 8 and 6 bits equal 16 and 4 bits loses. UUID needles (niah_single_3, dense, 50): one agent 10 / 12 %.
  - Full state = one agent: the same score in 23 of 24 cells and the same answer text in 680 of 720 documents. Most
    of the 40 share a beginning and then differ (bf16; the one agent runs the question inside the prefill, the
    hand-over steps through it). In float32 the tests are exact and the 100M concept model gave the same text in 33
    of 33 documents of 2k (laptop pipeline check).
  - With the previous document's memory B never reports its own needle; it reports the other document's, at a rate
    within 20 points of its preamble score in every cell.
  - Seconds, median, concept read, A reads / B answers / one agent: 0.56 / 1.95 / 1.01 at 4k, 1.45 / 1.98 / 1.76 at
    16k, 4.9 / 2.0 / 5.1 at 32k, 8.6 / 1.8 / 9.1 at 64k (shared card). B's ~45 single-position steps cost ~2 s at
    any length.
  - Sizes: the memory is 512 numbers per document token (4 passes × (64 key + 64 value)) = 1 KB at 16 bits: 3.9 /
    16 / 33 / 67 MB at 4k / 16k / 32k / 64k, against 17 / 75 / 152 KB of essay text as UTF-8 (zstd-19: 6.9 / 26 /
    51 KB; 5.0-5.2 bits per token under the model itself: 2.4 / 10 / 20 KB). A remote read is 14.4 KB per token of
    B's (3,584 numbers up, 3,640 down) at any length. The concept read opened 3.1 / 6.0 / 7.5 / 9.7 MB of keys,
    values and summaries at 4k / 16k / 32k / 64k. A's local caches are 3.3 KB per token (13 local layer calls × 128
    numbers): 53 / 106 / 213 KB for the last 16 / 32 / 64 tokens.
- Capacity of input vectors for the dense 100M model as the receiver (`cramming_probe.py`, 8 FineWeb-Edu validation
  texts, 2,000 steps; bits gained on the text, share of texts reproduced exactly):

  | vectors | tokens → bits (exact) |
  |---|---|
  | 1 (two runs) | 16 → 85, 96 (75 %, 100 %) · 32 → 165, 165 (62 %, 50 %) · 64 → 265, 237 (0 %, 25 %) · 128 → 266, 301 (0 %) |
  | 4 (two runs) | 64 → 288, 280 (12 %, 25 %) · 128 → 501, 524 · 256 → 585, 574 · 512 → 677, 720 (0 %) |
  | 16 (two runs) | 256 → 1,054, 1,087 (12 %, 38 %; 96-97 % of tokens) · 512 → 1,538, 1,440 · 1,024 → 1,932, 1,899 (0 %) |

  The two runs use the same texts and differ in the vectors' random start and in the card (shared / alone).

- Results: `s3://mrcogito-train-<account>/runs/a2a_probe/a2a-e37a-short/` and `.../a2a-dense/`.
- Not done: training with the split. The concept and LSA reads require the message boundary off in the config, so a
  split fine-tune needs separate side ids for the local layers.

## [2026-11-14] - Tiny-ML Leaderboard recipe: shared input/output table, a bigger body under 150M, board scoring

Author, 2026-11-14: submit the 100M models to the Tiny-ML Leaderboard; then "SmolLM2, bigger body". Branch `eng-100m`.

- **Shared table (`--lm_head_tied`):** `nn/perceiver_ar_lm.TiedFactorizedHead`, the output as (h·Pᵀ)·Eᵀ with the input
  table E; every loss path (plain, chunked, Liger fused, softcap) takes the projected states and the table. Tests:
  `tests/test_tied_head.py`, the CUDA fused-loss test over plain and tied heads.
- **Size `m120t` in `scripts/run_e33n.py`:** 896 wide, 9 stacked layers, FFN 2,816, tied, SmolLM2 vocabulary:
  141.5M total (catalogue 145.6M). `run_e33n.py sizes` prints each arm's total.
- **`--muon_peak`:** a whole Muon run from one peak (64k phase at a tenth); `infra/aws/jobs/e38_full.sh` takes
  `E38_SIZE`, `E38_OPT`; `infra/aws/jobs/e38_board.sh` is the leaderboard recipe on `m21mix_v2`; `E33N_TAG` names runs.
- **Board scoring:** `evaluation/run_lm_eval_suite.py --tier leaderboard` and `evaluation/tiny_ml_board.py`
  (reproduces the live board's score), board snapshot under `evaluation/leaderboards/`.
- **Pipeline check by size:** `infra/aws/jobs/e38_pipeline_check.sh SCALE ARM SIZE`.

## [2026-11-14] - Engineering pass for the 100M models: branches merged, faster training, read-once decoding, data mixes

Author, 2026-11-14: "please implement the engineering improvements and merge to dev, inform other agents what have
been done. Test it properly, and compare to past runs." Branch `eng-100m` (worktree `MrCogito-eng`).

- **Merged into one line:** `e37-needles` (which holds `kv-cache` and `e37-long`), `arch-10m` and `e37-sft`, on top of
  dev. `scripts/run_e33n.py` keeps both extra phases (`long`, 64k rows; `sft`). The NN Builder designs keep dev's
  versions (the architecture tracker's, 8 Nov). With no new flag, the launcher's commands are byte-identical to the
  source branches' (checked for e37a, lsa, catalogue_reuse_n4 at m100: trunk, decay, long, sft).
- **Faster training, `scripts/run_e33n.py --fast`:** Liger's fused linear + cross-entropy instead of the chunked loss
  (the same function: equal in fp32 with gradients to 1e-6; 7e-5 apart in bf16, gradients 0.3–0.5 %), and the
  concept read's grouping compiled (`nn/concept_memory.concept_labels`, `CONCEPT_COMPILE=1`: the same labels, 12 ms →
  4.5 ms a call). The fused loss frees a third of the memory, which pays for more rows per pass. One RTX 3090 (Odra),
  m100, real trainer and shards, 100 steps, tokens per second:

  | model, phase | old settings | fused loss, same rows | `--fast`, 4 rows per pass |
  |---|---|---|---|
  | e37a, trunk 4k | 13,076 (16.2 GB, 2 rows) | 14,400 (11.2 GB) | 19,674 (19.0 GB), +50 % |
  | lsa, trunk 4k | 15,044 (15.8 GB, 2 rows) | 16,976 (10.8 GB) | 20,882 (18.1 GB), +39 % |
  | e37a, decay 16k | 10,297 (21.5 GB, 1 row) | 11,115 (19.2 GB) | 11,665 (19.2 GB, 1 row), +13 % |

  The bare step without the Trainer gives the old settings' speed (13,089 vs 13,076): the trainer and the dataloader
  add nothing. 57 % of e37a's forward is the reading layer (four passes), and the step has a fixed cost per pass that
  larger batches spread on the 3090.

  One L40S, the card of every 100M run to date (`infra/aws/jobs/eng_check_node.sh`, spot g6e.xlarge in us-west-2,
  07:17–08:30 UTC, ~$2; `s3://…/runs/eng_check/eng-check/`), 60 steps each, tokens per second (peak GB):

  | model, phase | old settings | `--fast`, same rows per pass | `--fast`, more rows per pass |
  |---|---|---|---|
  | e37a, trunk 4k (4 rows) | 20,334 (29.4); with `--flow` 20,350 | 30,280 (19.2), +49 % | 6: 29,202 · 8: 30,523 (34.6) · 10: 30,399 (42.3) |
  | e37a, decay 16k (1 row) | 15,218 (21.6) | 20,439 (19.3), +34 % | 2: 20,164 (35.1) · 3: out of memory |
  | lsa, trunk 4k (4 rows) | 22,667 (28.7); with `--flow` 22,689 | 31,536 (18.3), +39 % | 6: 31,046 · 8: 32,495 (33.0) · 10: 32,724 (40.3) |
  | lsa, decay 16k (1 row) | 17,566 (20.8) | 23,404 (18.5), +33 % | 2: 23,541 (33.4) · 3: out of memory |

  The old settings reproduce the past runs (4 × 20.3k = 81k; stage B measured 79k on four cards). On the L40S more
  rows per pass add nothing, so the long runs keep the E37 micro-batches and gain from the fused loss and the
  compiled grouping alone.
- **Same quality:** e37a m100 trunk, seed 42, 400 optimizer steps of 16 rows, one RTX 3090 each (Odra, 07:12–07:50
  UTC). Held-out FineWeb-Edu loss at steps 100 / 200 / 300 / 400: old 6.2147 / 5.5052 / 5.1449 / 4.9117; `--fast` (4
  rows per pass instead of 2) 6.1946 / 5.4920 / 5.1417 / 4.9122. Wall time 2,258 s vs 1,485 s (1.52×).
- **Whole-model `torch.compile` is not usable** on these models with torch 2.11 (`--compile static`, kept as a switch):
  after graph breaks on the forward's data-dependent branches the process aborts inside dynamo's guard code ("failed to
  add version watcher to dict"). The earlier estimate of 1.5–2× from compiling was wrong.
- **Read once, answer many:** `IncrementalDecoder.snapshot / restore / feed / ask` and `evaluation/doc_session.py`
  (`DocumentSession`, with a CLI). A document is prefilled once; each question restores the snapshot, writes its
  tokens as steps and decodes. Every read type (dense, dense + RoPE, LSA, catalogue, notes, concept, concept +
  reasoner, concept + length scale) answers with the tokens of a fresh prefill over document + question
  (`tests/test_incremental_decode.py`). `evaluation/bench_cached_decoding.py --questions N` times it. On one L40S,
  100M stage-B models, a needle question with a 32-token answer, bf16, seconds:

  | model | length | fresh prompt, cached (2026-11-13 path) | read once | then each question | same answer |
  |---|---|---|---|---|---|
  | e37a | 16k / 64k / 128k | 1.10 / 4.92 / 16.55 | 0.46 / 4.26 / 15.89 | 1.06 / 1.06 / 1.07 | yes |
  | dense | 16k / 64k / 128k | 0.45 / 1.03 / 2.23 | 0.07 / 0.42 / 1.17 | 0.59 / 0.90 / 1.62 | yes |
  | lsa | 16k / 64k / 128k | 1.01 / 3.38 / 10.92 | 0.27 / 2.66 / 10.09 | 1.16 / 1.17 / 1.19 | no at 16k, yes at 64k and 128k |

  The LSA port's 16k prompt is the near-tie already seen on 2026-11-13: its first answer token is decided by 0.015
  logits (":" then the number, against " the"), under bf16 rounding, so the uncached loop, the cached prefill and
  the stepped question do not all land on the same side. The eight other cases agree token for token.

  For the concept read a question costs about a second whatever the document's length (its step reads 512 opened
  tokens and the summaries), so at 128k a question is 15× cheaper than a fresh prompt once the document is read;
  full attention's step reads every key, so its saving is small. Peak memory with the snapshot: 4.5 GB at 64k and
  10.8 GB at 128k for e37a.
- **Data mixes:** `scripts/run_e33n.py --mix DIR` trains on a built mix (its tokenizer, sources, row lengths and
  tokens per phase; a stream source read by several phases is split by shards); `evaluation/long_doc_loss.py
  --sources / --eot / --tokenizer` (bits per byte, to compare tokenizers on the same documents); `E33N_MIX`,
  `E33N_TOKENIZER`, `E33N_LONGDOCS` in the job scripts. Spec: `docs/experiments_specs/ahead/E38_long_budget_mix.md`.
- **Operations:** `infra/aws/keep_running.sh` (relaunches a spot job until its done-marker is in S3; refuses a launch
  that could pass the cap), `infra/aws/jobs/e38_full.sh`, `scripts/profile_train_step.py`; `MC_BUDGET_USD` default
  4,000 (author, 2026-11-14: "Increase our budget to $4000").
- **E38 data (`m21mix_v1`):** `scripts/build_m21_mix.py`, `scripts/build_reasoning_rows.py`, their node jobs and
  `scripts/run_e33n.py mixinfo`. Built 07:23–07:58 UTC on two CPU nodes for $0.90: 13.76B train tokens, 20 public
  sources, SmolLM2 tokens, 25.7 GiB in S3; no source short in any phase. Pipeline check on Odra
  (`infra/aws/jobs/e38_pipeline_check.sh`): a 1 % build, a 30M e37a through trunk, decay and the 64k phase with
  evaluations, resume, then the tests in quick form.
- **Tests:** 1,599 passed after the changes (1,583 on the merged branch before them); the one failure
  (`test_launcher_e05_profile_reaches_canonical_parser`) is the same on dev.

---

## [2026-11-13] - Cached decoding timed on one L40S: 25-28x at 64k, same answers

- `infra/aws/jobs/bench_cache_node.sh` (new) on one spot g6e.xlarge (us-west-2c, 08:15-08:45 UTC, ~$1): the five
  100M models through `evaluation/bench_cached_decoding.py`, RULER-like needle prompt, 32 answer tokens, bf16, flex.
  Seconds per prompt, uncached → cached (speedup):

  | model | 16k | 32k | 64k | 128k (cached only) |
  |---|---|---|---|---|
  | dense | 2.1 → 0.43 (4.9x) | 5.2 → 0.53 (9.8x) | 13.0 → 1.0 (12.8x) | 2.2 |
  | LSA port | 7.7 → 1.0 (7.7x) | 23.5 → 1.5 (16x) | 82.0 → 3.3 (25x) | 10.5 |
  | catalogue n4 | 12.3 → 1.1 (11x) | 43.1 → 2.1 (21x) | 170.3 → 6.0 (28x) | 15.4 |
  | e37a (concept read) | 12.8 → 1.1 (11x) | 42.0 → 2.0 (21x) | 134.1 → 4.9 (28x) | 16.5 |
  | notes_open | 19.4 → 2.1 (9x) | 63.4 → 3.5 (18x) | 198.5 → 7.8 (25x) | 24.8 |

  Same tokens both ways at every length timed both ways. LSA 16k differed once (first job): the cached answer was
  identical in the rerun, where the uncached one then matched, so the uncached bf16 path itself varied. Peak GPU
  memory is the same both ways (±0.1 GB; the one pass over the row dominates; 128k peaks: 4.9-19.9 GB). Results:
  `s3://mrcogito-train-<account>/runs/kvcache_bench/kvcache-bench/` (dense and LSA 16k from the rerun, `*_16k_v2`).
- `evaluation/bench_cached_decoding.py`: untimed warm-up of each path per length that runs at least 3 tokens (the
  first job's one-token warm-up ran no cached step, so dense 16k timed 7 s of first-step set-up); peak memory per
  path; results written after every length; on a mismatch, the first differing position and the uncached path's
  logit gap there.

## [2026-11-13] - Cached decoding covers E37's concept read and E33p's notes read

- Branch `kv-cache` merges `e37-catalogue-later` (the E37 concept read from `arch-10m`, the catalogue model, the later-pass
  files), so one branch carries every 100M reading layer.
- `nn/incremental.py`: E37's concept read (`decode_kind` → "concept"): concepts and the reasoner's updates rebuilt from
  the cache when the answer crosses a block end; one query's choice (`choose`, the table row of t) and one fp32
  softmax over sinks ‖ block-aligned window ‖ opened members ‖ summaries with their bias and the length scale.
- `nn/incremental.py`: E33p's notes read (notes_open, "notes"): the pages holding the newest position are rewritten
  every step (the writer on that page alone, tied keys redone per pass); the previous position is redone first,
  since the page it read closes one position later once the next token is written. Answers up to raw window − page
  (256 tokens for notes_open), as for the catalogue.
- `nn/incremental.py`: a catalogue scored by a softmax over the visible notes is refused (the cached notebook lacks the
  pages holding answer tokens; the cosine score used by every E33t arm does not depend on them).
- Tests: concept arms (plain, reasoner, length scale) and the notes arm in `tests/test_incremental_decode.py`; the
  step test's row is long enough for the answer's block to have concepts.

## [2026-11-12] - Cached greedy decoding for the Perceiver AR family

- `nn/incremental.py` (new): `IncrementalDecoder` reads the row once (the model's own forward over the fixed-length
  row the harness decoding uses, with every attention call's keys and values kept) and then runs one position per
  step through the layers. The harness loop re-ran the whole row for every answer token (E33t stage D, 64k on one
  L40S: 5.2 s per forward, 32 forwards, ~180 s per RULER prompt). Covered: full attention, LSA's read (buckets rebuilt
  when the answer crosses a block end) and the catalogue read (E33t, reuse arms; exact for answers shorter than
  raw window − page, 256 tokens for n4, longer requests refused); local sliding-window layers, the tied loop, U-net
  skips, n-gram embeddings. Other reads (E33p's gist read, E37's concept read) raise `NotImplementedError`.
- `evaluation/lm_eval_perceiver_ar.py`: `_model_generate` takes the cached path when the model is covered
  (`PERCEIVER_AR_GEN_CACHE=0` keeps the old loop); same row geometry, same stop rule.
- The list read takes a query range (`attend_list(q_offset=)`, `ChoiceList(row0=, members=)`,
  `note_open_table(q_offset=, members=)`, `lsa_open_table(q_offset=, members=)`); defaults unchanged.
- Tests: `tests/test_incremental_decode.py` (tokens equal the uncached loop's; each step's hidden state equals the
  full forward's at that position, fp32; the catalogue horizon; fallback for uncovered reads).
  `tests/test_lm_eval_perceiver_ar.py`: the stale "generation unsupported" test now checks greedy decoding.

## [2026-10-23] - Server runs from the main checkout; e31 branches archived

- `e31-latent-memory` and `e31-text-memory` are merged into `dev` and archived as tags `archive/e31-latent-memory`
  and `archive/e31-text-memory`. Their worktrees are gone, locally and on Odra / Polonez; the servers' run data
  (`Cache/text_checks`, `Cache/study`, `Cache/capability`, `Cache/length_ladder`) now sits in `~/dev/MrCogito/Cache`,
  and that checkout is on `dev`.
- `scripts/pull_text_checks_results.sh`: `REMOTE_REPO` defaults to `~/dev/MrCogito` (was `~/dev/MrCogito-text`). The
  usage examples in `scripts/pull_capability_results.sh` and `analysis/capability_ledger.py`, the `text-checks` skill
  and the text checks handbook name the same folder.

## [2026-10-14] - E33d: a page distance on the notebook read (opt-in)

- `nn/perceiver_ar_lm.py`: `lm_note_age` ("none" | "log" | "linear", default "none") and `lm_note_age_unit` (0 = the
  page step, `lm_stride`). The global read of a text latent-memory model gets one signed slope per query head
  (`note_age_slope`, zeros), and every note's score drops by slope × f(pages between the reader and the note's read
  position). Added outside the key, on the note columns only: flex `score_mod`, or a float mask on the SDPA path.
  `note_age_bias` is the shared formula. Needs `lm_slot_pos = "reader"`. With the defaults every model and checkpoint
  is bit-identical; with zero slopes the output equals E33's (tested on both backends).
- Trainer, factory and launcher pass it through (`--lm_note_age`, `PAR_LM_NOTE_AGE`, `PAR_LM_NOTE_AGE_UNIT`).
- `evaluation/text_checks.py`: arches `e33d`, `e33d_plain` (E33 + `lm_note_age = log`), recipe cards borrowing E33's
  tuned step size. Tests: `tests/test_e33d_note_age.py` (the flex gradient test runs on a GPU only: flex attention has
  no backward on CPU). Spec: `docs/experiments_specs/ahead/E33d_note_page_distance.md`.
- GPU check (Polonez RTX 3090, 30M, 4 × 4,096 tokens, bf16, compiled flex): E33d 0.51 s per training step vs E33
  0.49 s, same peak memory (15.3 GiB); all 12 E33d tests pass on the GPU, including flex vs SDPA slope gradients.
  The flex `score_mod` reads a per-(row, head, query) copy of the slopes: with 9 shared addresses, flex's atomic
  gradient adds made the step 2.3× slower (1.15 s).

## [2026-10-06] - Chain exams: hop count in the question (opt-in), mixed-hop replay

- `data/symbolic_tasks.py`: `hop_count_in_question` (default False). On the chain tasks the question becomes
  [query, start node, hop × k, answer], so the asked node k hops away is stated, not implied by the book. With an
  overhang the book alone cannot say where to stop, and the E33a curriculum showed the cost: a 2-hop stage
  punished the 1-hop answer and every arm lost hop 1 (edge 99 % → 12 % on the same 1-hop question). Default rows
  are bit-identical (new test pins sha256 fingerprints of five recorded exams). Guessing floors unchanged.
- `verification/bapo_capability_probe.py`: `--hop_count_in_question`; `--replay_hops K` replays the main chain exam
  at K hops inside a stage (e.g. 1-hop rows in the 2-hop stage). The picked-candidate scorer, the guessing floors
  and `analysis/loop_read_trace.py` read edges from the book only (the question may now hold hop markers).
- Task definitions using the option are the capability-checks owner's (protocol: one recipe for every model,
  dense calibration first).

## [2026-10-06] - Capability checks: training budget is part of the recipe; calibration log

- `evaluation/capability_tasks.py` (v4-draft-2026-10-06): `Task.train` — the training budget every
  architecture uses (`TRAIN_1K`, `TRAIN_1K_X4`); C1.edge-1k and C3.recall8-1k at 4×, C1.keyed4-1k at 1×
  (dense passes them from scratch in calibration rounds 1–2).
- `docs/engineering_specs/capability_checks.md`: rule 7 (one protocol for every model; a recipe change bumps
  `VERSION` and is logged) and the calibration log (rounds 0–2, 2026-10-05).
- `scripts/study_plans/e30_vs_e31.py`: `task_job` builds a run from the task definition; phases
  `calibrate_reasoning`, `calibrate_reasoning_r2`, `confirm_calibration`, `lookup16k_root/_stages`.
- `analysis/capability_board.py`: calibration section (dense from scratch per task, own score vs floor,
  teacher-forced accuracy); candidate-scored tasks use the picked candidate; non-default suite step sizes
  are `settings-differ`; one run per seed (diagnostic seeds > 2 stay out of medians).
- `analysis/capability_ledger.py`: suite runs carry ladders; the greedy picked candidate and guessing floors.
- `scripts/run_bursts.sh`, `scripts/ladder_suite_run.sh`: Polonez bursts with a cooldown; read-only ladders
  over saved suite models.

## [2026-10-05] - Capability checks: keyed lookups, guess-proof reasoning exams, picked-candidate score

- **Probe** (`verification/bapo_capability_probe.py`): at the final eval of chain and recall exams the answer is
  decoded greedily and scored as `answer_exact` = {`candidate` (the planted candidate nearest to the decoded answer
  is the asked one), `exact` (every letter), `first_greedy`}; the parallel chain also prints its guessing floors
  (`guess_floor`: any link target on the first letter / picked candidate, a chain end), measured on its own eval rows.
  `--answer_exact {auto,on,off}` (auto = chain and recall exams). Training and the existing scores are unchanged.
  Checked on trained checkpoints: the recall16 E31 model keeps 88 % (first letter 88 %, every letter only 24 %); the
  E33a pchain3 single-read model drops from 45 % first letter to 12 % picked candidate (floor 8 %).
- **Capability tasks** (`evaluation/capability_tasks.py`, `v4-draft-2026-10-05`): new fields `score`
  (`first` | `candidate`) and `floor`; keyed C1 tasks `C1.keyed4-1k` (1 of 4 facts by key) and `C1.edge-1k` (1 of 4
  edges by start node, stage 1 of the C5 curriculum); C5 parallel chains now have 16-letter nodes, one edge of
  overhang and the picked-candidate score (floors 8.3 / 6.2 / 5 %), curriculum candidate 1 → 2 → … hops; the old
  pchain exams become flawed `X.pchain{2,3,4}-1k-v1` (first-letter floor 44 / 41 / 39 %), and the battery's
  pchain slots map there. C2 / C4 level texts name their key-free routes (decoy marker; hop counting); C3 lists
  its first-letter floor. Calibration (dense ceiling) of the new C1 / C5 tasks is the tracking session's phase.

## [2026-10-04] - E33a diagnosis tools: chain overhang, 1-hop parallel chains, read trace, local Apple GPU

**Why:** every E33a arm (and the dense model) plateaued on the parallel chain at a guessing floor (the
commonest first letter among all link targets: 44 / 41 / 39 % for 2 / 3 / 4 hops), and the read never
addressed the start node, so the loop was never tested on a first hop it could build on. A better
shortcut (pick a chain end, 43.75 %) is also open. Diagnosis: `docs/4_Research_Notes/e33a_loop_diagnosis_20261004.md`.

**Added:**
- `data/symbolic_tasks.py`: `chain_overhang` (default 0) — every chain continues past the asked node, so
  the answer is not a pure target; `hops = 1` is legal for the shuffled chain with `n_chains > 1` (a keyed
  lookup in chain format, the first stage of a hop curriculum). Default rows are byte-identical.
- `verification/bapo_capability_probe.py`: `--chain_overhang`; `--device {auto,cuda,mps,cpu}` (default
  unchanged: cuda if available else cpu).
- `analysis/loop_read_trace.py`: per loop round, the share of the memory read on each chain edge / fact at
  the first-answer position (checked on the recall-16 model: 52 % on the asked fact).

**Changed:**
- `nn/latent_memory.py::_boundary_pos`: int32 scatter-amin on MPS only (MPS has no int64 version);
  CUDA / CPU paths unchanged.

## [2026-10-04] - Capability checks v4 structure: one leveled series, from scratch only, flawed tasks flagged

**Why:** the checks had grown in four layers (ad-hoc probes, suite v3, length battery v1, E33 exams) on
one engine, with conflicting training protocols, two scoring rules, different seeds and shortcut tasks
still counted, so the same task gave different numbers in different tables. Author's decisions
(2026-10-04): from scratch only; an in-run curriculum only when written in the task definition; flawed
tasks removed from evidence and marked; past reports get dated re-scoring notes. Spec
`docs/engineering_specs/capability_checks.md` (rewritten).

**Added:**
- `evaluation/capability_tasks.py`: levels C0 Carry → C7 Language-like, every task (recipe, length,
  prize, written curriculum, chance, what it measures, status active / calibrating / flawed), packages
  (screen, core, frontier, language), and `legacy_suite` / `legacy_battery` mapping past results to v4
  tasks with a match label. `tests/test_capability_tasks.py`.
- `Cell.flaw` in `evaluation/capability_suite.py`; `run_capability_suite.py` prints FLAWED cells;
  the scorecard labels them. No exam changed, so `SUITE_VERSION` stays `2026-09-25.v3`.

- Capability board rebuilt on the v4 structure: every recorded result mapped to its task with a match
  label (nothing re-run or re-scored), task table by level with row status, protocol badges on legacy cells,
  flawed rows crossed out, no-harm on `same` evidence only, length charts by level, task guide, one model
  filter; it also writes the re-run list `docs/3_Evaluations_and_Baselines/capability_reruns.md`
  (10 tasks to calibrate, 5 training jobs, 2 length-ladder jobs).

**Changed:** skills `capability-checks` (rewritten around levels, rules and packages; `suite.md` and
`battery.md` marked as legacy runners), `experiment-track` (task names, match labels, dated re-scoring
notes), `experiment-evaluate` (router), `experiment-design` (core package, written curricula only);
`project-overview.mdc`; glossary (capability checks, in-run curriculum, flawed task, match label).

## [2026-10-03] - Capability checks: one process, a committed results ledger, NAS archive, capability board

**Why:** the E30/E31/E31b capability results lived only in server `Cache/` folders — never on W&B
(the runners do not pass `--wandb`) or the NAS — so the E31 suite and half the E31b study became
unreachable when Polonez shut down for heat. Every new variant hand-copied the E31b job list, the
E31 reference numbers existed only in hand-written HTML, and no skill described the length protocol.
Process spec `docs/engineering_specs/capability_checks.md`.

**Added:**
- `analysis/capability_ledger.py` (stdlib only): collects a suite or study folder into a compact
  JSON (per job and arch: accuracy ± SE, first letter, per-letter accuracy, bits, speed, every ladder
  length). `scripts/pull_capability_results.sh` streams it over ssh into
  `docs/2_Experiments_Registry/results/capability/` and archives the raw folder to
  `/nas/ml_data/mrcogito/results/`. Backfilled from Odra: `e30_vs_e31` (164 jobs) and five suite folders.
- `analysis/capability_board.py` + `capability_board_template.html`: one generated page with the
  no-harm verdict vs the champion (`e31_li_m1`), the length battery as small multiples and the suite
  grid → `docs/3_Evaluations_and_Baselines/capability_board.html`.
- `battery_jobs()`, `BATTERY_VARIANTS`, `BATTERY_VERSION` and phase `battery_<tag>` in
  `scripts/study_plans/e30_vs_e31.py`: the E31b protocol as one function. `e33a_e31b` now calls it
  (job list verified identical).
- `analysis/capability_scorecard.py --in_dir` accepts ledger files (scores with the servers off).
- `tests/test_capability_ledger.py`.
- `docs/2_Experiments_Registry/results/` as the one home of every cited result: `capability/` (the
  ledger, moved from `capability_ledger/`) and `evaluations/<name>/`, filled by
  `scripts/save_eval_results.sh <host> <name> <files…>` (no checkpoints, ≤ 5 MB per file). Docs no
  longer cite `Cache/` paths (139 such links in current docs, 13 resolvable on the Mac); old links
  are left as written.
- `scripts/archive_reports_to_nas.sh <host>`: archives every report-like Cache folder of every server
  checkout (evaluation reports, eval suites, old probe outputs, logs; no checkpoints) to
  `/nas/ml_data/mrcogito/results/reports/<host>/`. Odra done (50 MB). The collector now counts a job
  without a DONE marker as done when its rung JSON has results (pre-marker runs) and skips `logs/`.

**Changed (skills and docs):** skill `capability-suite` → `capability-checks` (hub: suite + length
battery + no-harm + ledger + board; suite details in `suite.md`, battery in `battery.md`);
`experiment-evaluate` is scoped to trained text checkpoints with a "which evaluation?" router;
`experiment-track` gains "Recording capability checks" and the board as the standard visual summary;
cross-references in `project-overview.mdc`, `experiment-run`, `experiment-design`, glossary,
master log routing table, `capability_suite.md`, E31b and E33a specs.

## [2026-10-03] - E33a read–think–reread loop (tied loop over the layers above the global read)

**Why:** E33's read-only loop gave no multi-hop gain. E33a loops the global read *and* the next local layer, and
decodes every loop through the untied answer layer (deep supervision). Spec
`docs/experiments_specs/done_failed/E33a_reread_loop.md`.

**Added (all default-off; old checkpoints and configs are unchanged):**
- `PerceiverARConfig.message_loop_rounds / _span / _inject / _exit_aux / _exit_targets`. `PerceiverARLM` runs
  prelude → [global read + span layers] × R (tied, zero-init `loop_emb`) → answer layer. Exits are computed in
  `_run_layers` and their loss in `_loop_exit_loss`. `_loop_rounds_override` makes exit r equal to the R = r
  forward.
- Probe: `--loop_*` flags, `--replay_recipe/--replay_frac` (mixed batches), `--freeze_writer`, and a final
  per-exit + replay evaluation (`loop_exits`, `replay_eval` in the rung JSON). `round_target_labels` falls back to
  the answer on rows without chain nodes.
- Length ladder: `--loop_rounds`, `--recipe` (ladder another exam than the trained one).
- Study runner: a `ladders` job field for extra ladders. Study phase `e33a` (27 jobs).
- Tests: `tests/test_reread_loop.py`.

## [2026-09-24] - Capability suite: standard graded exams for new architectures

**Why:**
- Each architecture was scored on its own flag set, so results were hard to compare and
  easy to misread. The author asked for one organised set of exams of increasing
  difficulty, run at 5M / 10M / 30M / 50M, compared with past experiments, with a clear
  rule for when to scale compute.

**Impact:**
- `scripts/run_capability_suite.py --arch <arch> --tier screen|standard|full` plans probe
  jobs and per-GPU Byobu scripts (resumable); `analysis/capability_scorecard.py` writes a
  scorecard (md / html / json / csv) with level passes, the frontier, comparisons with
  recorded references and a scale-up verdict. No change to how the probe trains.

**What changed:**
- [added] `evaluation/capability_suite.py` (levels, 19 cells, sizes, policy, tiers, 60
  references from the E30 ledger, scale rule; `SUITE_VERSION` 2026-09-24.v1).
- [added] `scripts/run_capability_suite.py`, `analysis/capability_scorecard.py`,
  `tests/test_capability_suite.py`.
- [added] `docs/engineering_specs/capability_suite.md`; glossary entries; links from the
  small-model protocol and the experiment-evaluate / experiment-design skills.
- [added] `capability-suite` skill (end-to-end process: register → plan → smoke → sync →
  launch → monitor → score → record → change the suite); pointers from experiment-evaluate,
  experiment-run and the project-overview rule.
- [changed] generated GPU scripts set `PATH` for `uv`, tee progress to
  `launch/<host>_gpu<N>.log`, use a portable timestamp; the starter creates the byobu
  session `capability` and uses absolute paths; the scorecard merges several `--in_dir`.

---

## [2026-09-24] - BAPO probe Tier A metrics: fixes and per-position accuracy

**Why:**
- Review of `53f2f9c`: the frozen E30 limit exams resolved to 16-bit prizes (the recorded
  ones are 64-bit), the dense pre-probe would have skipped the rungs where E30 showed
  signal, throughput charged eval and write diagnostics to training, and the 75 %
  criterion fired on single noisy evals. E31's pre-flight needs per-letter accuracy.

**Impact:**
- `lookup_1key` / `lookalike` / `chain_4hop` now reproduce the recorded exams exactly
  (values checked against the saved `pack` blocks on Odra). JSON gains `acc_se`,
  `per_position_acc`, patient `examples_to_criterion`, train-only `throughput`.
- Old JSON stays readable: `first_crossing_step`, `wall_sec`, `dense_preprobe.passed`.

**What changed:**
- [fixed] `data/bapo_ladder.py` `E30_LIMIT_RECIPES` no longer pin key/value length or 3 decoys;
  [added] `EXPECTED_PRIZE_BITS`.
- [changed] `verification/bapo_capability_probe.py`: `_examples_to_criterion` (patience,
  confirmed), `_throughput` (training time only), `_preprobe_decision` (pass / learning /
  flat; `--dense_preprobe_action warn|skip`, default warn; `--dense_preprobe_min_gain`),
  `evaluate` (row standard error, per-position accuracy), launch-time prize check,
  `--criterion_patience`.
- [added] `tests/test_bapo_probe_tiers.py`; [changed] `tests/test_bapo_ladder.py` (1 decoy,
  bridge scales).
- [changed] `docs/engineering_specs/small_model_capability_protocol.md` Tier A table.

---

## [2026-09-22] - E30 31M GPU DNA probes (Odra + Polonez)

**Why:**
- CPU 31M was too slow; user asked for Odra/Polonez in parallel. 1e-3 at this
  width collapsed E30 on CPU and K1'd e18/e21 INDEX at seq=256.

**Impact:**
- Scored 31M DNA ladder on GPU. Seq=512 MATCH: e30 47.6 bits ≈ e18 48 > e21 44.
- Protocol: H=960 uses 3e-4 + `--warm_residuals` from seq=256.

**What changed:**
- [changed] `docs/engineering_specs/small_model_capability_protocol.md` tiny_wide LR at H=960.
- [added] `docs/2_Experiments_Registry/run_reports/e30_30m_gpu_odra_polonez_20260922.md`.

**Related:** `docs/experiments_specs/ahead/E30_sliding_window_perceiver.md`

---

## [2026-09-21] - E30 ~31M capacity hunt (outside <10M protocol)

**Why:**
- 9.04M E30 beats frozen-mean E21 on INDEX but still misses 0.75× live E18 MATCH
  at seq=128. Next question is capacity on longer seq and harder rungs, not a
  <10M retune.

**Impact:**
- Width-matched 4-layer H=960 (~31.00M dense / 31.13M e30) is a capacity hunt
  with `--max_params 40000000`. Spec K3 is unchanged: 30M is not a rescue of
  the seq=128 S1 miss.

**What changed:**
- [changed] `docs/engineering_specs/small_model_capability_protocol.md` — 30M
  launch skeleton, H=960 row, tiny_wide LR at H≥384.

**Related:** `docs/experiments_specs/ahead/E30_sliding_window_perceiver.md`

---

## [2026-09-21] - E30 capability protocol: width-aware LR and K1 write budget

**Why:**
- Fair tiny concat showed 3e-3 is right at H=128, but the same LR RankMe-collapses
  E30 at 5.16M. Dense 99% early-stop at 1600 starved the 5M write.

**Impact:**
- Non-dense BAPO arms train for `max(steps × k1_mult, dense_steps_used)`.
- Small-model protocol records width-matched 4-layer sizes (0.6 / 5.16 / 9.04M)
  and LR 1e-3 at H≥384.

**What changed:**
- [changed] `verification/bapo_capability_probe.py` non-dense step budget.
- [changed] `docs/engineering_specs/small_model_capability_protocol.md`.

**Related:** `docs/experiments_specs/ahead/E30_sliding_window_perceiver.md`;
`docs/2_Experiments_Registry/run_reports/e30_tiny_5m_9m_capability_20260921.md`

---

## [2026-09-20] - E30 sliding-window Perceiver write

**Why:**
- E21 frozen-mean slots recover 0 MATCH bits at seq=512 while E18 is live. A uniform
  mean is the wrong sufficient statistic for a lookup key (Tishby IB; Fine-KV 16×
  collapse). The notes in `docs/experiment_ideas/sliding_window_perceiver.md` ask for
  overlapping positional Perceiver banks instead of averaging `r` tokens.

**Impact:**
- Config-selectable exclusive write `message_write=sw_perceiver`: `K` learned queries
  per overlapping window, `C ∝ N`, coverage 8×, stride 0.75 W. Default remains
  `block_mean` (E18/E21 checkpoints still load). BAPO factory arch `e30`. Small-model
  (<10M) protocol now has a falling-CE K1 extension so a late takeoff is not a false kill.

**What changed:**
- [added] `SlidingWindowPerceiverCompressor` / `swp_geometry` in `nn/perceiver_ar_lm.py`
  — overlapping CA banks, concat exclusive path only; inplace / identity / prefix-AE illegal.
- [added] BAPO arch `e30` in `evaluation/bapo_models.py`, probe diagnostics and
  `analysis/plot_bapo_capability.py` write-geometry panel.
- [added] `docs/experiments_specs/ahead/E30_sliding_window_perceiver.md` + `_plan.md`.
- [added] `docs/engineering_specs/small_model_capability_protocol.md` — length-aware LR,
  `n_windows≥2` gate, falling-CE K1 rule (wired in `verification/bapo_capability_probe.py`).
  Fair E21 vs E30 write is concat frozen-mean (no inplace). SWP scoring keeps ≥4 heads
  instead of gcd-dropping (H=384 / 6 Q heads / qdim=128 → 8 heads, not 2).
- [added] `tests/test_sw_perceiver.py`.

**Git tag:** `arch/e30-sw-perceiver`
**Related:** `docs/1_Strategy_and_Plans/agenda.md` → E30 current focus;
`docs/experiments_specs/ahead/E30_sliding_window_perceiver.md`

---

## [2026-09-17] - E18 vs E21 architecture flow HTML

**Why:**
- Krzysztof asked to *see* the E18 / E21 split (uncompressed global KV vs exclusive
  r=16 slots), not a new experiment.

**Impact:**
- Self-contained looping diagram of the `perceiver_ar` forward that actually ran.
  Pause / step / replay; hover a block for shape + role. No training, no code-path change.

**What changed:**
- [added] `docs/3_Evaluations_and_Baselines/e18_e21_architecture.html` — interactive
  side-by-side: hashed embed → SWA pre-encoder → one global read (E18: KV_LEN=S;
  E21: KVCompressor r=16 exclusive slots, QUERY severs local) → SWA stack → LM head.

**Related:** `docs/experiments_specs/done_failed/E18_perceiver_ar_v2_baseline.md`,
E21 original on `cursor/strategy-sota-review-2026-09-e212`,
`docs/experiments_specs/done_success/E25_e21_bapo_capability_ladder.md`,
`nn/perceiver_ar_lm.py`

---

## [2026-09-17] - Flavour letters apply to every family

**Why:**
- Flavour IDs were wrongly documented as E21-only. Letters `a, b, c, …`
  apply to every experiment family.

**Impact:**
- A small detail inside the current family is `E{NN}a`, `E{NN}b`, …
  Unlettered `E21` / `E18` is the parent; first small change is `a`.
  New family numbers only when the user asks for a new family or a
  different encode/reason/decode object.

**What changed:**
- [changed] `.cursor/skills/experiment-design/SKILL.md` — family-generic
  flavour vs family ID scheme.
- [changed] `docs/experiments_specs/README.md`, `docs/experiments_specs/TEMPLATE.md`
  — matching ID scheme.

**Related:** `.cursor/skills/experiment-design/SKILL.md`

---

## [2026-09-17] - E21 flavour IDs in experiment-design

**Why:**
- E26–E29 were mis-numbered tests of E21. Small architecture tweaks must not
  mint a new family integer.

**Impact:**
- `experiment-design` defaults to `E21b`, `E21c`, … for live-family flavours.
  New `E0NN` only when the user asks for a new family or a different
  encode/reason/decode object. No spec in `ahead/` unless asked to design or run.

**What changed:**
- [changed] `.cursor/skills/experiment-design/SKILL.md` — flavour vs family ID
  scheme, workflow step 6, scope-check.
- [changed] `docs/experiments_specs/README.md`, `docs/experiments_specs/TEMPLATE.md`
  — matching ID scheme.

**Related:** `.cursor/skills/experiment-design/SKILL.md`

---

## [2026-09-16] - Skip Odra Hub bind after bits

**Why:**
- Polonez already trains exclusive bind. Odra `E21_QUEUE` would have started
  a second Hub bind after bits.

**Impact:**
- After bits (dense S0 → exclusive 1k → 4k if 1k is load-bearing) the Odra
  queue parks. `SKIP_E29=1` or `Cache/logs/SKIP_E29` refuses bind/arith
  launches. Bits arms still run.

**What changed:**
- [added] `scripts/skip_e29_guard.sh` — shared skip for bind/E19.
- [changed] `scripts/e21_queue_continue.sh`, `scripts/launch_e29.sh`,
  `scripts/launch_e28.sh` — park/refuse bind when skip is set.

**Related:** `docs/experiments_specs/done_failed/E29_exclusive_cogitoprobe_bind.md`

---

## [2026-09-16] - E29 hops vs gist eval on Hub bind

**Why:**
- Exclusive bind on Polonez needs the same Hub `evaluate_cogito_probe.py`
  path as E28 bits, with hop vs gist task breakouts and a props filler-shuffle
  control. Overall `by_task` is not enough to score the bind claim.

**Impact:**
- E29 trains exclusive perceiver on `ksopyla/cogito-probe-bind` and scores
  `hop_friend_place` vs `attr_color` / `who_place`, plus props `prop_color`
  with optional filler permutation (gold labels stay put).

**What changed:**
- [changed] `evaluation/evaluate_cogito_probe.py` — `--shuffle_filler` permutes
  tokens between `evidence_end` and Q.
- [changed] `scripts/launch_e29.sh` — exclusive identity slots; hops/gist/props
  eval commands after the E28-style train.
- [changed] `tests/test_cogito_probe_loader.py` — task filter + filler-shuffle
  invariants.

**Related:** `docs/experiments_specs/done_failed/E29_exclusive_cogitoprobe_bind.md`

---

## [2026-09-16] - E27 key-span anchors and E26 prefix-AE write loss

**Why:**
- E21 improvement queue (E27 then E26) cannot run until exclusive E21 has
  identity keys on DNA key spans and a weak prefix-block AE that is the
  *write* objective. E25 type_marks-at-r=1 added zero extra keys; learned
  pooling under answer CE wiped MATCH.

**Impact:**
- `--message_global_anchors key_spans` marks the `key_len` tokens after each
  sender `keymark` (not the mark, not values). At r>1 those positions keep raw
  K/V instead of the mean-pool slot. Defaults stay `none` (E18-loadable).
- `--message_prefix_ae` adds a linear slot→r×vocab head. Compressor `u`/`delta`
  see AE grads only (slots detached on the exclusive read). Off by default.
- Probe logs MATCH ablations (`none` / `swapped` / `slots_only`), slot RankMe,
  and optional W&B (run starts immediately so the id is in the shell log).
  `PAR_MESSAGE_*` knobs flow through the generic launcher.
- Wave B launchers `load_dataset` public Hub ids
  `ksopyla/cogito-probe-{bits,bind,arith,props}` (seed 20260916, `--scale full`,
  8448/896/896 mixed 1k–32k; filter seq_len/variant; 1k then 4k, no 32k).
  Teacher-forced eval writes recovered bits vs `prize_bits`. Local generate
  is fallback only.

**What changed:**
- [added] `nn/perceiver_ar_lm.py` — `key_spans` anchors, `PrefixAEHead`, stopgrad
  read, `PAR_MESSAGE_*` config fields.
- [changed] `evaluation/bapo_models.py`, `verification/bapo_capability_probe.py` —
  CLI + factory + post-train MATCH ablation / RankMe / `--wandb`.
- [changed] `scripts/train_concept_pretraining_multigpu.sh`,
  `training/concept_pretraining_args.py`, `training/concept_pretraining_factories.py`
  — reusable `PAR_MESSAGE_*` env knobs (defaults off).
- [added] `scripts/launch_e27.sh`, `scripts/launch_e26.sh`, `scripts/e21_queue_eval.sh`,
  `scripts/launch_e28.sh`, `scripts/launch_e29.sh`, `scripts/e21_queue_continue.sh`,
  `evaluation/evaluate_cogito_probe.py`.
- [changed] `scripts/launch_e28.sh` — dense S0 forces message knobs off (boundary needs perceiver).

**Related:** `docs/experiments_specs/done_failed/E27_hybrid_key_anchors.md`,
`docs/experiments_specs/done_failed/E26_prefix_ae_exclusive_slots.md`,
`docs/4_Research_Notes/e21_improvement_queue.md`

---

## [2026-09-16] - CogitoProbe public Hub v0

**Why:**
- The public v0 recipe is `--scale full` (10,240 rows/family, seed `20260916`), not the
  464-row pilot. Holding every 32k row in Python lists OOMs a 16GB builder. Hub YAML
  also requires `configs[].data_files` as a list of `{split, path}` objects.

**Impact:**
- Four public datasets under `ksopyla/cogito-probe-{bits,bind,arith,props}` (Apache-2.0).
- Builder streams Hub parquet, verifies splits / `seq_len` / leakage from disk, and
  renders cards with Hub URLs, author, and `10K<n<100K`.

**What changed:**
- [changed] `scripts/build_concept_probe_datasets.py` — streaming parquet writer, `--hub_only`
- [changed] `data/concept_probes/stats.py` — online accumulator, parquet verify, published card header
- [changed] `data/concept_probes/schema.py` — `expected_split_totals` (full = 8448/896/896)
- [changed] `tests/test_concept_probes.py` — Hub URL / author / full-count guards
- [changed] dataset cards + `concept_compression_probe_suite.md` — published Hub ids

**Related:** `docs/engineering_specs/concept_compression_probe_suite.md`

---

## [2026-09-16] - CogitoProbe concept-compression dataset series

**Why:**
- Current mixes (FineWeb-Edu, DCLM, PG-19, FinePDFs) and the DNA A=4 exam cannot
  tell whether a concept bottleneck stores semantically rich latents. E21's
  length claim needs a 1k→32k ladder with known information content.

**Impact:**
- Four config-selectable families (bits / bind / arith / props) share a length
  ladder and a deterministic build. Arithmetic/brackets is kept only as an
  AST/Dyck-3 *structure* control after a tokenizer probe showed glued BPE is not
  1:1 and eval-only is a ~7-bit calculator shortcut. Nothing is uploaded to the
  Hub until approval.

**What changed:**
- [added] `data/concept_probes/` — atom table, generators, stats, card renderer
- [added] `scripts/build_concept_probe_datasets.py` — seed `20260916` build
- [added] `verification/probe_arith_tokenization.py` — SmolLM3 tokenisation probe
- [added] `tests/test_concept_probes.py`
- [added] `docs/engineering_specs/concept_compression_probe_suite.md`
- [added] `docs/3_Evaluations_and_Baselines/dataset_cards/` — four HF cards + stats

**Related:** `docs/engineering_specs/concept_compression_probe_suite.md`

---

## [2026-09-15] - Close seq1024 exclusive-slot D9 and C on the <10M law

**Why:**
- Seq1024 true-reach needed param-matched D and leak-check C before the
  <10M exclusive-slot law could speak vs dense and vs a no-concept control.

**Impact:**
- Plots drop the hatched in-flight legend once `in_flight` is empty.
- Inventory records D9 97.1% @ 136k and C 26.0% at the floor.

**What changed:**
- [changed] `verification/plot_exclusive_slot_law.py` — in-flight hatch only
  when `in_flight` is non-empty.
- [changed] `tests/test_scale_hard_io.py` — closed seq1024 D9/C inventory
  assertions.

**Related:** `docs/4_Research_Notes/concept_slot_scaling_frontier_20260913.md`

---

## [2026-09-14] - Exclusive-slot plots label A=concepts vs D=dense vs C=leak

**Why:**
- Comparison plots used letter markers without saying which arm is the
  concept-slot model and which is the dense baseline.

**Impact:**
- Figures state A = exclusive-scope concepts, D/D9 = dense full-causal
  baseline, C = no-concept leak check (not a baseline). Per-task grouped
  bars cover far_copy length, compression, and chain composition.

**What changed:**
- [changed] `verification/plot_exclusive_slot_law.py` — architecture legends;
  D vs D9 markers; hatched in-flight D9; new
  `exclusive_slot_task_comparisons.png`.
- [changed] `docs/4_Research_Notes/exclusive_slot_law_inventory.json` — added
  easy r=16, chain hops=3 C, and the live seq1024 D9 snapshot (not a closed cell).

**Related:** `docs/4_Research_Notes/concept_slot_scaling_frontier_20260913.md`

---

## [2026-09-14] - Scale-hard JSON lands on workspace disk

**Why:**
- Seq=1024 exclusive-slot A hit 95.9% then `Path.write_text` raised
  `FileNotFoundError` because `/opt/cursor/artifacts` (FUSE, size 0) vanished
  mid-write. Matched D9/C at that length still need to run.

**Impact:**
- Finished cells survive an artifact-store wipe. The remaining seq1024 D9 and C
  controls write to `/workspace/Cache/scale_hard` (and `/tmp/scale_hard`).

**What changed:**
- [changed] `verification/symbolic_channel_probe.py` — `write_result_json`
  dual-writes `--out` plus durable fallbacks; raises only if every dest fails.
- [changed] `verification/run_scale_job.sh` and the scale-hard runners default
  `SCALE_OUT_DIR` to `/workspace/Cache/scale_hard`.
- [added] `verification/run_scale_hard_reach_seq1024_dc.py` — D9 then C only;
  does not rerun A.
- [added] `verification/plot_exclusive_slot_law.py` and
  `docs/4_Research_Notes/exclusive_slot_law_inventory.json` — comparison plots
  that do not depend on the wiped JSON store.

**Related:** `docs/1_Strategy_and_Plans/agenda.md` HARDER exclusive-slot scaling

---

## [2026-09-14] - True-reach runner skips 800-step LR probes

**Why:**
- Packed hops=2 D9 stayed at chance through 128k (exam kill). An 800-step probe
  would have false-killed it even earlier. The length axis must not repeat that.
- seq512 copy already has a winner LR (3e-4); seq=1024 starts one step lower.

**What changed:**
- [changed] `verification/run_scale_hard_reach.py` trains A then param-matched
  D9 at a geometry-specific LR (3e-4 / 1e-4) with 2500/4000-step patience.
- [changed] `verification/run_scale_hard_continue.py` does not 1e-4-retune
  hops=2 after a floor kill at 25%.

**Related:** `docs/1_Strategy_and_Plans/agenda.md` HARDER exclusive-slot scaling

---

## [2026-09-14] - Param-match composition; skip padded seq1024

**Why:**
- Width-matched 4-layer D missed seq512 copy. Using it as the hops=2 "is the exam
  solvable?" gate would false-kill composition. Param-match D (9 layers) first.
- seq=1024 min_gap=32 only adds padded slots; true reach is a separate runner.

**What changed:**
- [changed] `verification/run_scale_hard_continue.py` runs hops=2 against 4.97M D
  for 8000 steps at 3e-4 with 4000-step floor patience (an 800-step LR probe is a
  false kill — seq512 copy D9 was still at chance then). Growing-`min_gap` length
  stays on `run_scale_hard_reach.py`.

**Related:** `docs/1_Strategy_and_Plans/agenda.md` HARDER exclusive-slot scaling

---

## [2026-09-14] - Scale-hard resume + live-log LR

**Why:**
- The <10M continuation / true-reach queue is hours of CPU. A crash should skip
  finished JSON cells instead of rerunning D9.
- Live D9 logs were plotted with a hardcoded `lr=0.001` even when the run used 3e-4.

**What changed:**
- [added] skip-if-json-exists in `verification/run_scale_hard_continue.py` and
  `verification/run_scale_hard_reach.py`.
- [fixed] `verification/plot_scale_hard.py` captures LR (and s/step) from live logs.
- [added] `tests/test_plot_scale_hard.py` for the D9 param/LR parse.

**Related:** `docs/1_Strategy_and_Plans/agenda.md` HARDER exclusive-slot scaling

---

## [2026-09-13] - HARDER concept-slot scaling plots + frontier note

**Why:**
- The exclusive-scope <10M campaign needed a closed length×compression×composition
  snapshot against the 95% bar (seq256, r=32, chain hops=3, seq512), not a new
  training fork. The first merge-to-dev snapshot marked in-flight chain/seq512 cells.

**Added:**
- `verification/plot_scale_hard.py` writes dedicated snake_case panels
  (`harder_accuracy_vs_examples.png`, `harder_accuracy_vs_steps.png`,
  `harder_difficulty_vs_accuracy.png`, `harder_lr_probe.png`,
  `harder_params_vs_max_seq.png`) plus `concept_slot_scaling_frontier.png`.
  Skips the r=32 D reuse stub as a second curve; parses in-progress chain logs.
- Dated note: `docs/4_Research_Notes/concept_slot_scaling_frontier_20260913.md`
  (seq512 A 97% @ 72k / 3e-4; width-matched D misses seq512; r=32 A 87.9%;
  chain is an exam kill for both A and D).

---

## [2026-09-13] - Symbolic probe: live LR, wall-clock JSON, CUDA if present

**Why:**
- Mapping the exclusive-scope length×difficulty frontier needs a schedule that cannot
  fake-ceil (OneCycle horizon = expected finish stalled improved Arm A at 49%) and a
  JSON log of examples/params/steps/acc/CE/LR/seq/r/task/hops/wall.

**Added:**
- `verification/symbolic_channel_probe.py`: `--sched warmup_constant` (warmup then
  constant LR), `--floor_patience_steps` (kill a run still at chance), per-arm
  `summary` with wall-clock and LR, `cuda` when `torch.cuda.is_available()`.
- `verification/run_scale_job.sh`: `SCALE_OUT_DIR` (default `scale/`, campaign uses
  `/opt/cursor/artifacts/scale_hard`).
- `verification/run_scale_hard_campaign.py`: LR search then seq/r/chain/seq512
  cells over the shared probe (no training fork).
- `verification/plot_scale_hard.py`: accuracy-vs-examples + difficulty panels.

---

## [2026-09-13] - Symbolic probe: early-stop at target accuracy + example accounting

**Why:**
- Mapping “what does improved Arm A need for ~100% on `far_copy`?” required counting unique rows
  seen and not wasting CPU after the gate. A 3k OneCycle horizon had produced a fake 49% ceiling
  on the same model that later reached 99.9% with a longer horizon and `--target_acc 0.99`.

**Added:**
- `verification/symbolic_channel_probe.py`: `--target_acc`, `--token_embedding_dim`, `--run_name`;
  logs `examples` / `examples_seen` / `supervised_tokens_seen`.
- `verification/run_scale_job.sh`: thin wrapper so long CLI lines cannot wrap inside tmux.
- Limits: `docs/4_Research_Notes/symbolic_arm_a_100pct_limits_20260913.md`.

---

## [2026-09-14] - E21 `--message_pack_stride` (QUERY-aligned leftover drop, default off)

**Why:**
- Exclusive identity SELECT passes at seq=692 and is chance at seq=696. Inspection:
  `--message_pool_remainder` is a no-op at r=1 (every sender token is already an
  identity slot). 693-696 add 4 left-filler tokens after BOS under right-align,
  not an incomplete DNA evidence block. QUERY shifts +4. The 4-token leftover
  vs the 32-token packed-answer stride is 14 (692) vs 18 (696).
- Need one packing/geometry knob that can actually drop vs keep those leftover
  tokens as exclusive identity slots, without a new attend stack or raw KV.

**Impact:**
- `--message_pack_stride N` (default 0) drops exclusive leftover sender tokens
  vs N-token packs tiled to end at QUERY. Remainder-on keeps them as identity
  slots. r=1 identity without this flag is unchanged. E18 checkpoints stay
  loadable (no new parameters; default 0).

**What changed:**
- [added] `PerceiverARConfig.message_pack_stride` in `nn/perceiver_ar_lm.py`
- [added] probe `--message_pack_stride`; `ArchSpec` field
- [added] tests for r=1 remainder no-op vs pack_stride leftover drop on 688/692/696 SELECT

**Related:** `docs/experiments_specs/done_success/E25_e21_bapo_capability_ladder.md`


## [2026-09-14] - BAPO probe `--seq_len 692` on `bridge_1k` for SELECT length bracket

**Why:**
- E25 SELECT length-wall hunt needs seq=692 (between 688 PASS and 696 chance)
  without inventing a scale enum. Probe already overrides `seq_len`; lock packed
  `select_1decoy` geometry (`min_gap=64` > `local_window=16`, 32-token / 64-bit
  prize matching 1024, not the 24-token `bridge` pack). Prize packing follows
  the scale's `target_answer_len`, not the seq override.

**Impact:**
- No new `SCALES` entry. Hunt uses `--scale bridge_1k --seq_len 692`.

**What changed:**
- [added] `test_bridge_1k_seq_len_692_select_keeps_window_below_gap` in `tests/test_bapo_ladder.py`

**Does not:** change packing, window, compressor defaults, or add architecture flags.

## [2026-09-14] - BAPO probe `--seq_len 696` on `bridge_1k` for SELECT length bracket

**Why:**
- E25 SELECT length-wall hunt needs seq=696 (between 688 PASS and 704 chance)
  without inventing a scale enum. Probe already overrides `seq_len`; lock packed
  `select_1decoy` geometry (`min_gap=64` > `local_window=16`, 32-token / 64-bit
  prize matching 1024, not the 24-token `bridge` pack).

**Impact:**
- No new `SCALES` entry. Hunt uses `--scale bridge_1k --seq_len 696`.

**What changed:**
- [added] `test_bridge_1k_seq_len_696_select_keeps_window_below_gap` in `tests/test_bapo_ladder.py`

**Does not:** change packing, window, compressor defaults, or add architecture flags.

## [2026-09-14] - BAPO probe `--seq_len 688` on `bridge_1k` for SELECT length bracket

**Why:**
- E25 SELECT length-wall hunt needs seq=688 (between 672 PASS and 704 chance)
  without inventing a scale enum. Probe already overrides `seq_len`; lock packed
  `select_1decoy` geometry (`min_gap=64` > `local_window=16`, 32-token / 64-bit
  prize matching 1024, not the 24-token `bridge` pack).

**Impact:**
- No new `SCALES` entry. Hunt uses `--scale bridge_1k --seq_len 688`.

**What changed:**
- [added] `test_bridge_1k_seq_len_688_select_keeps_window_below_gap` in `tests/test_bapo_ladder.py`

**Does not:** change packing, window, compressor defaults, or add architecture flags.

## [2026-09-14] - E21 QUERY-side neighborhood anchors (`query_side`, default off)

**Why:**
- Seq=1024 packed `select_1decoy` stays at chance after attend-stack knobs (extra hops,
  unfrozen slot K/V, second global layer, keep_local_swa) while uncompressed E18 copies
  ~64 bits. `type_marks` leaked keymark+decoy which are already r=1 replace slots
  (extra non-slot count 0). Existing `query_nbhd` is 4 sender tokens *before* QUERY —
  also r=1 slots. SELECT's type request sits at/after QUERY (query key tokens).

**Impact:**
- Default stays `none` (E18 checkpoints loadable; no new params).
  `--message_global_anchors query_side` leaks QUERY plus a small window after the
  message boundary into exclusive slot K/V as raw keys. Count << seq. Still not
  the full raw prefix.

**What changed:**
- [added] `query_side` on `PerceiverARConfig.message_global_anchors` in `nn/perceiver_ar_lm.py`
- [added] probe `--message_global_anchors query_side`
- [added] tests in `tests/test_perceiver_ar_message.py` and `tests/test_bapo_ladder.py`

**Does not:** restore raw global KV, enable remainder, unsever SWA, extra hops,
unfreeze `u`/`delta`, or change the default (`none`).

## [2026-09-14] - E21 second exclusive global layer uses existing `global_layers` (default 1)

**Why:**
- Seq=1024 packed `select_1decoy` stays at chance with extra exclusive hops over frozen
  or rewritten slot K/V (0 bits @800) while uncompressed E18 copies ~64 bits. Extra hops
  are two sequential attends *inside one* Attention. Next knob: a second full exclusive
  global Attention+FFN Block over slots (`global_layers=2`), not extra hops and not
  extra SWA (`stack_layers` already 2 on prior hunts).

**Impact:**
- No new config field. Probe `--global_layers` already existed (default 1, E18-loadable).
  `global_layers=2` is two sequential exclusive (E21) or raw (E18) global Blocks.
  Distinct from `--stack_layers` and `--message_extra_slot_attends`. Still not raw prefix.

**What changed:**
- [docs] `nn/perceiver_ar_lm.py`, `evaluation/bapo_models.py` — distinguish the three knobs
- [added] hunt JSON `global_layers`; probe `--global_layers` / `--stack_layers` help
- [added] tests in `tests/test_perceiver_ar_message.py` and `tests/test_bapo_ladder.py`

**Does not:** restore raw global KV, enable remainder, extra hops, unsever SWA, or
unfreeze `u`/`delta`. Default `global_layers` stays 1.

## [2026-09-14] - E21 rewrite exclusive slot K/V between extra hops (`message_update_slot_kv`, default off)

**Why:**
- Seq=1024 packed `select_1decoy` stays at chance with extra exclusive hops over *frozen*
  slot K/V (0 bits @800) while uncompressed E18 copies ~64 bits. Inspection: extra hop
  is two sequential attends with updated Q (QUERY Q can contain type after hop 1);
  K/V stay the first-hop snapshot. Not a no-op bug. Next knob: rewrite exclusive
  slot K/V from the post-attend residual before the next exclusive attend.

**Impact:**
- Default stays frozen extra hops (E18 checkpoints loadable; no new params).
  `--message_update_slot_kv` rewrites exclusive slot K/V between hops. Extra=0
  is byte-identical to prior exclusive E21 either way. Still not raw prefix KV.

**What changed:**
- [added] `PerceiverARConfig.message_update_slot_kv` in `nn/perceiver_ar_lm.py`
- [added] probe `--message_update_slot_kv`; ArchSpec field
- [added] tests in `tests/test_perceiver_ar_message.py` and `tests/test_bapo_ladder.py`

**Does not:** restore raw global KV, enable remainder, unsever SWA, unfreeze
`u`/`delta`, or change the default extra-hop count (stays 0).

## [2026-09-14] - E21 sparse exclusive-plus-anchors (`message_global_anchors`, default `none`)

**Why:**
- Seq=1024 packed `select_1decoy` stays at chance with r=1 identity, identity+keep_local_swa,
  and identity+extra exclusive hop (0 bits), while uncompressed E18 copies ~64 bits. Slots
  already carry post-pre-SWA K/V; type-cue tokens already land in r=1 identity slots. Next
  knob: leak a *sparse* non-slot subset into the exclusive global read (QUERY neighborhood
  and/or type markers), still not the full raw prefix (that is E18).

**Impact:**
- Default stays exclusive slots only (E18 checkpoints loadable; no new params).
  `--message_global_anchors {none,query_nbhd,type_marks,query_nbhd+type}` adds those
  sender positions to exclusive slot K/V as raw keys. `query_nbhd` is 4 tokens before
  QUERY. `type_marks` are keymark/decoy/spanmark/hop/mark. Count << seq.

**What changed:**
- [added] `PerceiverARConfig.message_global_anchors` in `nn/perceiver_ar_lm.py`
- [added] probe `--message_global_anchors`; ArchSpec fields
- [added] tests in `tests/test_perceiver_ar_message.py` and `tests/test_bapo_ladder.py`

**Does not:** restore raw global KV, enable remainder, unsever SWA, extra hops, or
unfreeze `u`/`delta`. Default stays `none`.

## [2026-09-14] - E21 extra exclusive slot attends (`message_extra_slot_attends`, default 0)

**Why:**
- Seq=1024 packed `select_1decoy` stays at chance with r=1 identity (0 bits) and with
  identity + `--message_keep_local_swa` (0.01 bits), while MATCH at the same scale
  recovers 60.35 bits with one exclusive read. Inspection: slot K/V are already
  post-pre-SWA mixed states (not frozen embeddings); type-cue tokens (`keymark` /
  `decoy`) already land in r=1 identity slots. SELECT may need a second read in
  slot space (type then value). Not E18 raw prefix KV.

**Impact:**
- Default stays one exclusive global attend (E18 checkpoints loadable; no new params).
  `--message_extra_slot_attends N` re-reads the same frozen exclusive slot K/V with
  queries updated from the previous hop. Not DNA `--hops`. Not `keep_local_swa`.

**What changed:**
- [added] `PerceiverARConfig.message_extra_slot_attends` in `nn/perceiver_ar_lm.py`
- [added] probe `--message_extra_slot_attends`; ArchSpec field
- [added] tests in `tests/test_perceiver_ar_message.py` and `tests/test_bapo_ladder.py`

**Does not:** restore raw global KV, unsever SWA, enable remainder, unfreeze `u`/`delta`,
or change the default hop count.

## [2026-09-14] - E21 keep local SWA across QUERY (`message_keep_local_swa`, default off)

**Why:**
- Seq=1024 packed `select_1decoy` r=1 identity scored 0 bits while E18 copies ~64.
  r=1 inplace identity already exposes every sender token KV to the exclusive global
  read (not a type-cue coverage hole). The remaining E21-only cut is QUERY as a
  SWA/n-gram document start.

**Impact:**
- Default local path stays severed. `--message_keep_local_swa` keeps exclusive
  compressed/identity slots on the global read and lets the sliding window (and
  n-gram hashes) see raw prefix tokens that fall inside the window. E18 checkpoints
  stay loadable.

**What changed:**
- [added] `PerceiverARConfig.message_keep_local_swa` in `nn/perceiver_ar_lm.py`
- [added] probe `--message_keep_local_swa`; ArchSpec field
- [added] tests in `tests/test_perceiver_ar_message.py` and `tests/test_bapo_ladder.py`

**Does not:** restore full raw global KV, turn the flag on by default, enable remainder,
or change identity/inplace scatter.

## [2026-09-14] - BAPO probe `--seq_len 672` on `bridge_1k` for SELECT length bracket

**Why:**
- E25 SELECT length-wall hunt needs seq=672 (between 640 PASS and 704 chance)
  without inventing a scale enum. Probe already overrides `seq_len`; lock packed
  `select_1decoy` geometry (`min_gap=64` > `local_window=16`, 32-token / 64-bit
  prize matching 1024, not the 24-token `bridge` pack).

**Impact:**
- No new `SCALES` entry. Hunt uses `--scale bridge_1k --seq_len 672`.

**What changed:**
- [added] `test_bridge_1k_seq_len_672_select_keeps_window_below_gap` in `tests/test_bapo_ladder.py`

**Does not:** change packing, window, compressor defaults, or add architecture flags.

## [2026-09-14] - BAPO probe `--seq_len 704` on `bridge_1k` for SELECT length bracket

**Why:**
- E25 SELECT length-wall hunt needs seq=704 (between 640 PASS and 768 chance)
  without inventing a scale enum. Probe already overrides `seq_len`; lock packed
  `select_1decoy` geometry (`min_gap=64` > `local_window=16`, 32-token / 64-bit
  prize matching 1024, not the 24-token `bridge` pack).

**Impact:**
- No new `SCALES` entry. Hunt uses `--scale bridge_1k --seq_len 704`.

**What changed:**
- [added] `test_bridge_1k_seq_len_704_select_keeps_window_below_gap` in `tests/test_bapo_ladder.py`

**Does not:** change packing, window, compressor defaults, or add architecture flags.

## [2026-09-14] - BAPO probe `--seq_len 640` on `bridge_1k` for SELECT length bracket

**Why:**
- E25 SELECT length-wall hunt needs seq=640 (between 512 PASS and 768 chance)
  without inventing a scale enum. Probe already overrides `seq_len`; lock packed
  `select_1decoy` geometry (`min_gap=64` > `local_window=16`, 32-token / 64-bit
  prize matching 1024, not the 24-token `bridge` pack).

**Impact:**
- No new `SCALES` entry. Hunt uses `--scale bridge_1k --seq_len 640`.

**What changed:**
- [added] `test_bridge_1k_seq_len_640_select_keeps_window_below_gap` in `tests/test_bapo_ladder.py`

**Does not:** change packing, window, compressor defaults, or add architecture flags.

## [2026-09-14] - BAPO probe `--seq_len 768` on `bridge_1k` for SELECT length bracket

**Why:**
- E25 SELECT length-wall hunt needs seq=768 (between 512 PASS and 1024 chance)
  without inventing a scale enum. Probe already overrides `seq_len`; lock packed
  `select_1decoy` geometry (`min_gap=64` > `local_window=16`, 32-token / 64-bit
  prize matching 1024, not the 24-token `bridge` pack).

**Impact:**
- No new `SCALES` entry. Hunt uses `--scale bridge_1k --seq_len 768`.

**What changed:**
- [added] `test_bridge_1k_seq_len_768_select_keeps_window_below_gap` in `tests/test_bapo_ladder.py`

**Does not:** change packing, window, compressor defaults, or add architecture flags.

## [2026-09-14] - BAPO probe `--seq_len 2048` on `bridge_1k`

**Why:**
- E25 INDEX length-wall hunt needs seq=2048 without inventing a scale enum.
  Probe already overrides `seq_len`; lock packed `far_copy` geometry
  (`min_gap=64` > `local_window=16`, span 32 / 64-bit prize, right-align).

**Impact:**
- No new `SCALES` entry. Hunt uses `--scale bridge_1k --seq_len 2048`.

**What changed:**
- [added] `test_bridge_1k_seq_len_2048_keeps_window_below_gap` in `tests/test_bapo_ladder.py`

**Does not:** change packing, window, or compressor defaults.

## [2026-09-14] - E21 identity slots: freeze mean-pool at any ratio

**Why:**
- Rung 5h asks whether 16-token means carry INDEX on the trusted inplace mask. Identity
  already mean-pooled every block of `r`; tests now lock that r=16 is frozen mean-pool,
  not last-token copy and not a no-op.

**Impact:**
- `--message_identity_slots` at any `message_compress_ratio` is `k_norm(mean)` / `mean(v)`
  over valid tokens in each block. Learned `u`/`delta` stay unused. Default off.

**What changed:**
- [added] r=16 identity mean-pool tests in `tests/test_perceiver_ar_message.py`
- [docs] comments in `nn/perceiver_ar_lm.py` and `evaluation/bapo_models.py`

**Does not:** change the identity forward, turn the flag on by default, or enable remainder.

## [2026-09-14] - E21 hard-identity slots (`message_identity_slots`, default off)

**Why:**
- In-place compressor r=1 scored 0 bits; in-place raw token KV copied 63 bits. Isolates
  learned `u`/`delta` from the compressor/scatter path.

**Impact:**
- Default learned pool is unchanged. `--message_identity_slots` bypasses `u`/`delta`
  (frozen mean of each block of `r`; r=1: hard copy of `k_norm(k_raw)`, `v`). Still
  scatters through inplace when that flag is on; does not skip the compressor the way
  `--message_inplace_raw_kv` does.

**What changed:**
- [added] `PerceiverARConfig.message_identity_slots` in `nn/perceiver_ar_lm.py`
- [added] probe `--message_identity_slots`; ArchSpec field
- [added] tests in `tests/test_perceiver_ar_message.py` and `tests/test_bapo_ladder.py`

**Does not:** turn the flag on by default, skip inplace scatter, or break E18 checkpoints.

## [2026-09-14] - E21 in-place raw token KV (`message_inplace_raw_kv`, default off)

**Why:**
- Seq=512 in-place identity slots scored 0 bits. Raw override copies 64 bits on the same
  sdpa backend. Isolates compressor values vs the exclusive `~replace` leak mask.

**Impact:**
- Default concat and compressor-inplace paths are unchanged. With inplace on,
  `--message_inplace_raw_kv` writes token K/V into `replace` positions; receivers still
  cannot see uncompressed remainder.

**What changed:**
- [added] `PerceiverARConfig.message_inplace_raw_kv` in `nn/perceiver_ar_lm.py`
- [added] probe `--message_inplace_raw_kv`; ArchSpec field
- [added] tests in `tests/test_perceiver_ar_message.py` and `tests/test_bapo_ladder.py`

**Does not:** turn the flag on by default, change remainder pooling, or break E18 checkpoints.

## [2026-09-13] - E21 in-place sender-prefix slots (`message_slots_inplace`, default off)

**Why:**
- Seq=512 exclusive concat slots scored 0 bits at r=16/64/1. `--message_override raw`
  (in-stream prefix K/V, QUERY local-doc still on) copied 64 bits. Concat extra KV is the
  512 killer. Next isolation: write slots into sender positions so KV_LEN stays S.

**Impact:**
- Default concat path is unchanged. `--message_slots_inplace` replaces sender complete-block
  K/V with slots; receivers cannot see uncompressed remainder tokens. Token-position RoPE
  after scatter.

**What changed:**
- [added] `PerceiverARConfig.message_slots_inplace` in `nn/perceiver_ar_lm.py`
- [added] probe `--message_slots_inplace`; ArchSpec field
- [added] in-place tests in `tests/test_perceiver_ar_message.py`

**Does not:** turn in-place on by default, change remainder pooling, or break E18 checkpoints.

## [2026-09-13] - E21 probe `--message_override` (raw / none / swapped)

**Why:**
- Seq=512 INDEX scored 0 bits at r=16, r=64, and identity r=1. Compression is not the
  wall. The next isolation is the exclusive cut: keep QUERY as a local document start
  but let the global read see uncompressed prefix K/V (`message_override='raw'`).

**Impact:**
- Default `real` is unchanged (exclusive slots). `--message_override raw` wraps only the
  e21 train/eval forwards in the existing `model.message_override` context manager.

**What changed:**
- [added] probe `--message_override {real,none,swapped,raw}` in `verification/bapo_capability_probe.py`
- [added] factory wiring test `test_e21_raw_override_is_wired` in `tests/test_bapo_ladder.py`

**Does not:** change the E21 mask default, remainder pooling, or E18 checkpoints.

## [2026-09-13] - E21 remainder-block pooling (config flag, default off)

**Why:**
- Tiny far_copy E21 recovered 17.7 bits (S1 fail) with complete-block-only slots. A 32-token
  span often sits in the incomplete last sender block next to QUERY. Experiment 1 must stay
  reproducible, so remainder pooling is a flag, not a silent default change.

**Impact:**
- `message_pool_remainder=False` (default) is byte-identical to the first E25 rung.
- Probe `--message_pool_remainder` scores the one architecture change on the same recipe.

**What changed:**
- [added] `PerceiverARConfig.message_pool_remainder` in `nn/perceiver_ar_lm.py`
- [added] probe `--message_pool_remainder`; ArchSpec field
- [added] remainder-slot tests in `tests/test_perceiver_ar_message.py`

**Does not:** turn remainder on by default, score recall/512, or change E18 checkpoints.

## [2026-09-13] - E21 message boundary + KVCompressor on the BAPO probe (E25)

**Why:**
- The capability-ladder goal was E21, not E18. E24's instrument and dense/E18 numbers stay
  as controls. E21 is an exclusive compressed read (QUERY severs SWA; prefix is r=16 slots).

**Impact:**
- `perceiver_ar` gains config-selectable E21 (`message_boundary_token_id=-1` default, E18
  checkpoints unchanged). Probe `--arch e21` scores it on DNA rungs. First experiment is
  tiny packed `far_copy` only.

**What changed:**
- [added] `KVCompressor`, `MessageCtx`, `attend_message` in `nn/perceiver_ar_lm.py`
- [added] probe arch `e21`; `--message_ratio`; DNA `query` as the boundary
- [added] `tests/test_perceiver_ar_message.py`
- [added] spec/plan `docs/experiments_specs/done_success/E25_e21_bapo_capability_ladder.md`

**Does not:** score recall/512/4k, change DNA generators, or relabel E24's E18 tables.

## [2026-09-13] - Glyph family: typed vocab, structured-noise capability exams

**Why:**
- DNA A=4 + iid filler is the right exact-floor instrument for channel *bandwidth*, but it
  cannot test “ignore language-like distractors” or reverse/filter/Dyck algorithms. The
  literature (RULER essay haystacks, BABILong facts-in-books, Delétang reverse/Dyck, MAD
  selective copy, Olsson reverse) uses structured noise and typed alphabets, not 4 iid
  symbols.

**Impact:**
- A second, config-selectable family sits beside DNA. Probe default is unchanged (Odra
  DNA medium stays valid). Glyph rungs stay uncalibrated until a dense S0. No new
  `train_*.py`. E23 is not derailed.

**What changed:**
- [added] `data/glyph_tasks.py` — vocab 16/32, Markov/Dyck/arith/mixed noise, verifiers
- [added] `data/bapo_ladder.py` Glyph recipes; probe `--width` / `--noise` / `--recipe reverse …`
- [added] `tests/test_glyph_tasks.py`
- [added] `docs/4_Research_Notes/glyph_capability_ladder.md`,
  `docs/literature_review/synthetic_capability_exams.md`

**Does not:** close E24, launch Glyph on GPU, or touch DNA generators.

---

## [2026-09-13] - BAPO Glyph family + named 512/1k bridge scales

**Why:**
- DNA A=4 / iid filler is the exact-floor bandwidth instrument, not a language-like
  distractor test. A second family (typed vocab 16/32, Markov/Dyck/arith filler) is
  needed before claiming "ignore structured noise".
- Advertised `--scale medium` (4k, spread placement) is K1: dense never leaves ln(4).
  The first honest GPU INDEX rung is seq=512 with `evidence_align=right` and
  `local_window < min_gap`. Name that scale instead of overloading `--scale tiny --seq_len 512`.

**What changed:**
- [added] `data/glyph_tasks.py` — typed-vocab tasks (`copy_span`, `reverse`, `every_k`,
  `filter_mod`, `dyck_close`, `fact_markov`, `story_fact`, chain-in-noise). Uncalibrated
  until a dense S0 hits 75%. DNA defaults unchanged.
- [added] `bridge` (512) and `bridge_1k` (1024) scales; window 16, min_gap 64
- [added] `scripts/e24_bapo_hunt.sh` — GPU hunt wrapper that does not hardcode `far_copy`
- [added] probe `--width` / `--noise` / `--every_k` / `--modulus` and `generate_row_for`

**Does not:** score E18 on Glyph or on 4k until dense ≥ 75%. Tiny DNA numbers unchanged.

---

## [2026-09-13] - Warm residual init for BAPO 512+ S0 hunts

**Why:**
- GPU isolation: dense far_copy learns at seq=128 (bf16 82%) and slowly at seq=256
  (70% @5k, still climbing) but is **dead at seq=512** even at 16M / 4000 steps. Same
  zero-init `attn.wo` that hid the concept-channel read. At 512+ the 1/S attention mass
  cannot open a dead residual write, so CE sits at ln(4) forever.

**What changed:**
- [added] `PerceiverARConfig.zero_init_residuals` (default True = E18 checkpoints)
- [added] probe `--warm_residuals` for S0 hunts at 512 / 4k

**Does not:** change E18 training defaults.

---

## [2026-09-13] - BAPO probe S0 hunt knobs (4k dense was stuck at chance)

**Why:**
- The advertised medium protocol (seq=4096, H=256, 1 KV head, no SSMax) left dense
  pinned at ln(4) / ~25% for 3800+ steps on every calibrated recipe. Scoring E18 there
  would have been a false kill. The generator is valid (gap ≥ 1025, 32 packed labels);
  the 2.2M 4-layer 1-KV control cannot find a marked span ~1–3k tokens away.

**What changed:**
- [added] probe `--kv_heads` / `--global_logit_scale` / `--attn_backend` / `--seq_len` /
  `--min_gap` / `--local_window` / `--z_loss` so S0 can hunt a dense-solvable 4k recipe
  without a new training script
- [fixed] factory: a non-dividing `--kv_heads` now becomes full MHA instead of silently
  dropping to 1 KV head

**Does not:** close E24. Tiny numbers unchanged (defaults match the measured ladder).

---

## [2026-09-13] - BAPO calibrated recipes, CUDA AMP, plot task order

**Why:**
- Tiny S0 hunts showed which DNA rungs are actually solvable at 0.6M. Scoring E18 on the
  default MATCH2 / shuffled-chain generators would have been a false kill. Medium GPU runs
  need bf16 and a named recipe so `--n_distractors 0` is not applied to every task in one job.

**What changed:**
- [added] `data/bapo_ladder.py` `CALIBRATED_RECIPES` / `UNCALIBRATED_AT_TINY` / `resolve_recipe`
- [added] probe `--recipe` and `--amp auto` (CUDA bf16)
- [fixed] `analysis/plot_bapo_capability.py` display order (`far_copy` → recall → select → chain)

**Does not:** close E24 or launch 16k/128k.

---

## [2026-09-13] - BAPO ladder: packed answers, dense-first K1, VE on the global read

**Why:**
- The first tiny probe proved the instrument on packed `far_copy` (dense 85%) but left
  `recall` / `select` / `chain` at chance because those rungs had 2–4 supervised tokens (the
  same packed-loss trap as Arm-A span=8). Scoring E18 there would have been a false kill.
  The probe also omitted a value embedding on E18's global read (layer 1); E18's own 32k
  copy result used VE on the retrieving layer.

**What changed:**
- [added] `data/bapo_ladder.py` `pack_overrides` — grow answer spans toward 16/24/32 tokens
  at tiny/tiny_wide/medium+; tiny seq_len 128 so chain keys can pack.
- [added] probe `--dense_first` / `--k1_mult` — dense trains up to 4× steps; other arches
  skipped if it misses 75%.
- [added] E18/dense value embeddings on layers 0 and 1 (the global read).
- [added] plot CE curves, uncalibrated markers, `capability_table.csv`.
- [fixed] `nn/encdec_lm.py` sinusoidal positions — the first tiny run's encoder-decoder
  sat at ~31% on copy because the encoder was a bag of tokens.
- [added] probe `--n_distractors` / `--key_len` / … overrides for MATCH2 solvability hunts.

**Does not:** launch medium/large GPU runs. Packed tiny calibrated `far_copy` and
`chain_ordered`; MATCH2 rungs still need a smaller contrast set / more width.

---

## [2026-09-13] - BAPO DNA capability ladder (E18 vs dense vs encoder-decoder)

**Why:**
- The DNA-alphabet suite made long-range information *measurable*, and a sibling agent is
  mapping `perceiver_concept` Arm A to 100% far_copy at seq=128. We still had no calibrated
  way to ask the same questions of **E18** at tiny → 4k–16k → 32k–128k, no BAPO-hard tasks
  (shuffled vs ordered chains, unique, match3, majority, signal-vs-noise), no encoder-decoder
  control, and no bits/token plots. E18b already showed positional copy works and content
  addressing does not, on text-shaped rows whose prize was unknown. Spec:
  `docs/engineering_specs/bapo_capability_ladder.md` · experiment
  `docs/experiments_specs/ahead/E24_e18_bapo_capability_ladder.md`.

**Added:**
- `data/symbolic_tasks.py`: `select`, `chain_ordered`, `unique`, `match3`, `majority`; `decoy`
  control; `BAPO_CLASS` / retrieval vs aggregation split; `prize_bits`.
- `data/bapo_ladder.py`: named scales `tiny` … `large_128k` and the 75% solvability gate.
- `evaluation/bapo_metrics.py`: recovered bits, information flow, bits/token, bytes/token,
  nominal BAPO `(a, b)` from the KV cache.
- `nn/encdec_lm.py`: suffix-only decoder with cross-attention to a bidirectional prefix encoder
  (probe baseline, not a training family).
- `verification/bapo_capability_probe.py` + `analysis/plot_bapo_capability.py`.
- Tests: new-task oracles, floors, every (scale, task) constructs, all four arches train a step.

**Does not:** touch the `perceiver_concept` 100% far_copy exam or launch medium/large GPU runs.

---

## [2026-09-13] - Symbolic long-context task suite with closed-form information floors

**Why:**
- E22 measured a concept channel with data whose long-range information content was unknown: the
  whole natural-text prize for far context is ~0.05 nats at pilot scale, the pre-registered gate
  asked for 0.30, and the run could not separate "the objective does not pay", "the read cannot
  address the array" and "the write blurred the content". These generators remove that ambiguity —
  the supervised tokens are determined by evidence at a controlled distance and independent of
  everything local, so the prize is `ln(n_symbols)` (28× the text prize) and the floor for a model
  that cannot reach the evidence is **exact**, which is what `experiment-design`'s "cite a measured
  ceiling" rule needs. Spec: `docs/engineering_specs/symbolic_long_context_suite.md`.

**Added:**
- `data/symbolic_tasks.py`: `SymbolicVocab` / `SymbolicTaskConfig` / `generate_row` / `iter_rows`
  plus `floor_nats` and `chance_accuracy`. Four tasks, one mechanism each — `recall` (content
  addressing), `far_copy` (channel bandwidth, sweep `span_len`), `chain` (composition over slots,
  edges shuffled out of reading order), `count` (aggregation; the first task in this family designed
  so a compressive bottleneck could *beat* exact attention rather than merely lose less). Rows
  guarantee `gap >= min_gap + 1`, so a raw window of `min_gap` provably cannot see the evidence for
  either `dec_local` mode; nothing is memorisable across rows.
- `scripts/build_symbolic_dataset.py`: one manifest source per `--task`; default schema
  `input_ids`/`labels`/`gap` for diagnostics, `--lm_columns_only` for the exact columns
  `pretokenize_mix.py` writes so rows mix into a text corpus (`--sym_lo` reserves an id slice,
  supervision via the recorded `answer`/`end` markers). The manifest records the floor per source.
- `verification/symbolic_channel_probe.py`: CPU falsification probe — tiny arm A
  (`concept_xattn_scope=exclusive`, the array as the only route) vs arm C (`concept_mode=none`)
  against the floor, with same-weights `concept_override("none"|"far")` attribution. Arm C sitting
  at the floor is the instrument's self-check for a leaky task.
- `tests/test_symbolic_tasks.py`: 36 tests. Beyond shapes and determinism, the three load-bearing
  properties are tested rather than asserted — solvable from the evidence (each task solved by
  following its construction), not solvable locally (uniform answer marginal, independence from the
  query key, and a memorising local-window oracle at chance on held-out rows), and floor correctness
  (`_binomial_mod_entropy` vs a 400k-draw Monte Carlo). Both label routes are cross-checked.

**Wired:** supplies E23's two outstanding dense-label builders (far span copy, multi-hop chain) and
adds a zero-GPU pre-flight mechanism gate to its plan.

---

## [2026-09-13] - `perceiver_concept`: config-selectable warm init for the concept path

**Why:**
- The first run of the symbolic probe found that the concept path has **two zero-init
  residual-writing projections in series** between the evidence and the loss — `pooler.wo` (the
  learned-query branch, and the only order-sensitive part of the write; the rest is a mean over the
  block, an order-free bag) and `xattn.wo` (the read's output). The gradient into the read's
  query/key projections *and* into `pooler.wo` is proportional to `xattn.wo`, so at zero the read
  cannot become selective and the write cannot become order-sensitive: the channel's only early
  escape is the content-free **mean** of its visible slots, which is exactly a document embedding.
  That plausibly reframes E22's headline (0.17 nats of document content, 0.05 nats of far marginal)
  as an init artefact rather than an architecture limit. On the symbolic `far_copy` probe, seeding
  both gates at 0.02 recovered **17× more information at matched steps (3/3 seeds)** and removed a
  ~2000-step plateau sitting exactly on the analytic floor. Evidence and caveats (the magnitude is
  seed-variable at 1.3M params): `docs/4_Research_Notes/concept_channel_cold_start_20260913.md`.

**Added:**
- `PerceiverConceptConfig.xattn_wo_init_std` and `.pooler_wo_init_std`, applied through a shared
  `_init_residual_write` helper. Both default to **0.0**, i.e. the E22 behaviour exactly, so all
  existing checkpoints load and reproduce bit-for-bit; self-attention and MLP writes stay zero-init
  regardless. Plumbed as `--pcl_xattn_wo_init_std` / `--pcl_pooler_wo_init_std` with validation, and
  as `PCL_XATTN_WO_INIT_STD` / `PCL_POOLER_WO_INIT_STD` through
  `scripts/train_concept_pretraining_multigpu.sh` and `scripts/launch_e22.sh`.
- Tests: defaults are zero, both knobs are selectable and survive a config round-trip, the
  self-attention/MLP writes are unaffected, and arm C (no pooler, no cross-attention) ignores the
  knobs without crashing.

---

## [2026-09-13] - `analysis/geometry_cost_model.py`: analytic FLOP + decode-state model for concept geometries

**Why:**
- Every spec in this family claims a compute/state win over a matched dense baseline, and until now the
  claim was asserted from the pooling ratio rather than computed. Asked why the concept geometry is
  cheaper, the arithmetic showed the answer is narrower than assumed: the decode-state win is structural
  (192×) but the compute win is a **constant 36×**, because the read is dense over slots and therefore
  still O(S²/r). That materially constrains the 1M/10M goal, so the model belongs in the repo where
  future specs and the K4 throughput gate can re-run it. Analysis:
  `docs/4_Research_Notes/e22_root_cause_20260912.md` §7.5.

**Added:**
- `analysis/geometry_cost_model.py`: prices `perceiver_ar --par_mode dense` against `perceiver_concept`
  at any context length. Splits forward FLOPs into the terms quadratic in S (per component: encoder,
  decoder self, cross, latent) and the per-token terms, and splits decode cache into bounded (fixed
  windows) and unbounded (grows with S) bytes per token. Flags mirror the real config knobs
  (`--ratio`, `--dec_segment`, `--enc_window`, `--exclusive`) plus two counterfactual knobs used to
  locate the next bottleneck: `--cross_topk` (selective slot read) and `--latent_window`.

**Verified:** closed-form asymptotes reproduced by the script — 34.8× for the built geometry (predicted
`r·L_dense/L_dec` = 36×) and 1053× with a top-64 read (predicted `r²·L_dense/L_latent` = 1152×).

---

## [2026-09-12] - `perceiver_concept`: `concept_xattn_scope` (exclusive channel) + `near`/`far` concept ablations

**Why:**
- The E22 concept probe showed Δ_none ≈ 0.22 nats already inside the first 1024-token segment, where
  the decoder has the whole raw context and no far slot exists, and CE(shuffled) < CE(none) at 16k–32k.
  The `cpos ≤ pos` cross-attention mask let a token read up to 63 slots from its own raw segment, so
  the array was never the *only* route for anything. This change makes the diagnosis measurable
  (which slots carry the loss) and the fix selectable for E23. Diagnosis:
  `docs/4_Research_Notes/e22_root_cause_20260912.md`.

**Changed:**
- `nn/perceiver_concept_lm.py`: `PerceiverConceptConfig.concept_xattn_scope = causal | exclusive`
  (default `causal` = E22 as run; old checkpoints load unchanged). `raw_span()` gives, per row index,
  how many earlier tokens the decoder's raw self-attention covers (`t mod segment` for `block`,
  `segment − 1` for `swa`); `_cross_mask_pred` / `attend_cross` take `span` + `scope` and admit, under
  `exclusive`, only slots with `pos(slot) < pos(t) − span(t)` (plus the null slot). Flex and SDPA share
  the rule; the flex block-mask memo is keyed by scope. `concept_override` gains `near` (only slots
  inside the raw window remain) and `far` (only slots before it remain); `far` on a causal checkpoint
  equals the exclusive-scope forward with the same weights.
- `evaluation/long_context_probes.py`: `--probe concept` scores `real,none,shuffled,near,far` by
  default; `--concept_modes` overrides (must start with `real`).
- `training/concept_pretraining_args.py` (`--pcl_concept_xattn_scope`, validated),
  `training/concept_pretraining_factories.py` (config plumbing, init log, W&B architecture id gets a
  trailing `x` for the exclusive scope), `scripts/train_concept_pretraining_multigpu.sh` and
  `scripts/launch_e22.sh` (`PCL_CONCEPT_XATTN_SCOPE`).
- `tests/test_perceiver_concept_lm.py`: mask partition tests for `block` and `swa` decoders
  (exclusive ∪ local_only = causal, intersection = null slot), `far` == exclusive-model equivalence,
  config round trip, flex/SDPA equivalence parametrised over scope × override (CUDA; passed on Odra).

**Docs (experiment-track):** E22 spec + plan moved to `docs/experiments_specs/done_failed/`
(Status / Result filled); run report `run_reports/e22_pilot_verdict_20260912.md`; ledger rows;
agenda Current focus → E23; new spec `docs/experiments_specs/ahead/E23_exclusive_concept_channel.md`.

---

## [2026-09-12] - E22 `perceiver_concept` family: encoder → positional concept array → latent transformer → segment-confined decoder

**Why:**
- The Perceiver-style encoder→concepts→decoder idea had never been trained with the three
  conditions the ledger and the 2026 frontier agree on (no raw long-range bypass at any layer,
  positional slot allocation, contextualise before pooling), nor with a transformer *over* the
  concept array. E18/E21 have one K/V read and no latent stack. Spec:
  `docs/experiments_specs/done_failed/E22_perceiver_concept_lm.md` (moved from `ahead/` when the experiment closed); rationale:
  `docs/4_Research_Notes/perceiver_revisit_synthesis_20260912.md`.

**Changed:**
- `nn/perceiver_concept_lm.py` (new): `PerceiverConceptConfig`, `ConceptPooler` (mean-pool +
  zero-init learned-query attention per block of `concept_ratio` tokens, flat positional bias),
  `ConceptCrossAttention` / `attend_cross` (token queries → concept K/V, RoPE both sides, flex
  block mask or sdpa reference, learned null slot so no query row is empty), `DecoderBlock`
  (segment-confined self-attention via segment-augmented doc ids → cross-attention → SwiGLU),
  `PerceiverConceptLM` (`forward` with Liger/chunked CE, `hidden_states`, `concepts()`,
  `concept_override(real|none|shuffled)`, gradient checkpointing per block),
  `analytic_param_count` with a compute / dense-table / sparse-table breakdown. Reuses the
  E18 primitives by import; `nn/perceiver_ar_lm.py` is untouched.
- `nn/perceiver_families.py` (new): `checkpoint_family`, `load_perceiver_lm` — one loader for
  `perceiver_ar` and `perceiver_concept` checkpoints.
- `training/concept_pretraining_args.py`: `model_family=perceiver_concept`, `pcl_*` knobs;
  `training/concept_pretraining_factories.py`: `_build_perceiver_concept_model`, W&B identity
  (`perceiver_concept_H..e..r..c..l..d..s..`), refuses `dataset_mix_weight_override` on a
  pretokenized manifest (length / packing caches are keyed by the manifest file);
  `training/train_concept_pretraining.py`: skips the concept-attention probe for both from-scratch families.
- `scripts/train_concept_pretraining_multigpu.sh`: `PCL_*` env knobs behind
  `MODEL_FAMILY=perceiver_concept`; `DATASET_MIX_WEIGHT_OVERRIDE` plumbing (recipe path).
- `scripts/launch_e22.sh` (new): arms `A` (the bet), `C` (`concept_mode=none`), `dense`
  (`perceiver_ar` `PAR_MODE=dense`, 18 layers); packed 32k rows, keyed-recall span labels,
  effective batch 24 rows, `E22_SMOKE=1` calibration path.
- `scripts/write_manifest_variant.py` (new): re-weighted copy of a pretokenized manifest from
  token-share targets (mean row tokens measured per source).
- `evaluation/long_context_probes.py`: family-aware `load_model`; `--probe concept` (paired
  `real` / `none` / `shuffled` CE per position bucket with tail stats).
  `evaluation/lm_eval_perceiver_ar.py`, `analysis/check_model_health.py`,
  `scripts/eval_perceiver_ar_suite.sh`: accept the new family (suite runs the concept probe
  where E18 ran the reach probe).
- Tests: `tests/test_perceiver_concept_lm.py` (causality through the concept path, structural
  closure, concepts as the only long-range path, straddling-document pooling, packed isolation,
  padding invariance, per-token loss contract, save/load, flex ≡ sdpa on CUDA),
  `tests/test_launch_e22.py`.

**Calibration (Odra 3090, 32k, flex, bf16, grad-ckpt, 2026-09-12):** arm A 317.4M total /
127.9M compute; B=2: 11.4 GiB peak, ~19.8k tok/s/GPU; arm C: 8.0 GiB, ~29k tok/s/GPU.

## [2026-09-13] - `research-comms` skill: how findings are reported in chat

**Why:**
- An audit of three sessions (2026-09-11 → 2026-09-12) showed the author was routinely losing the
  thread: 8,544 assistant words against 676 user words in one session; a 22-word question answered
  with 2,579 words; "explain simply" answered with 2,221; gate codes (`S1`–`S6`, `K1`–`K4`) and arm
  letters used as if shared, several never defined anywhere; unlabelled number pairs
  (`0.162/0.686`). Consequences in the transcripts: the same status question asked twice, the same
  conceptual question re-asked in simpler words, one request for a plain explanation sent twice
  byte-identical, and "Do it iteratively without my permissions" — the author stopped reviewing.

**Changed:**
- `.cursor/skills/research-comms/SKILL.md` (new): five laws (outcome first, short first pass, no
  private codenames, every number carries unit/direction/comparison/verdict, offer the menu), a
  per-situation word budget table, the Brief template, naming and number laws, the depth-on-demand
  order (analogy → diagram → proper terms → numbers → caveat), a standing analogy set, a ban list,
  and a pre-send checklist.
- `.cursor/skills/research-comms/examples.md` (new): six before/after rewrites of verbatim messages
  from the audited sessions, plus a jargon → plain-language swap table.
- `docs/glossary.md` (new): plain-language vocabulary — the "student, book and notebook" picture,
  experiment words (arm, control, gate, ablation, probe, teacher-forced vs free-run), and a metric
  table giving what each measures, which direction is good, and what a value roughly means
  (loss/nats, perplexity, BPB, Δzero/Δshuffle/Δperm, reach ablation, RankMe, passkey, RULER, STS-B, σ).
- `.cursor/rules/communication.mdc` (new, `alwaysApply: true`): the five laws in short, pointing at
  the skill; imported into `CLAUDE.md` alongside the other canonical rules.
- `.cursor/rules/project-overview.mdc`: `research-comms` added to the skill pipeline; `docs/glossary.md`
  added to the docs map.
- Reporting clauses added to `experiment-design`, `implementation-plan`, `research-implement`,
  `experiment-run`, `experiment-evaluate`, `experiment-track`, `research-synthesis`, `research-explain`:
  those skills own what goes in the docs, `research-comms` owns what goes in the chat.
- `AGENTS.md`: "How to report to the author" section.

**Validation:**
- Two rounds of a fresh agent given *only* the skill and asked to write the chat message for three
  real cases it had not seen (the E17e close, the E18 family verdict, a raw status dump). Round one
  produced compliant messages at 120 / 120 / 60 words and exposed six contradictions in the skill
  (the Number law demanding a unit the ban list forbade, no budget row for a family verdict, no
  procedure for an unlabelled pair, a self-check that the Brief template could never pass, the menu
  vs the 60-word status budget, banned operational details with nowhere to go). All were fixed;
  round two passed its own checklist on every line and surfaced only scope questions, which are now
  answered in the text (table cells count toward the budget; a mid-run number with no baseline is
  reported qualitatively; naming duties are suspended at the 60-word status budget).
- Round two also found a real glossary gap while resolving `0.162/0.686`: `distinct-1`, `REP-3` and
  the position-bin vocabulary ("first-64", "late half") are now in `docs/glossary.md`.

**Impact:**
- No code, training, evaluation or checkpoint behaviour changes.

---

## [2026-09-11] - Evaluation layer for `perceiver_ar`: lm-eval-harness reasoning + RULER-lite long context

**Why:**
- E18/E21 decisions rested on training CE and a single hand-launched passkey probe. The family
  had no reasoning evaluation and no long-context test beyond needle retrieval, and nothing
  was comparable across checkpoints or to public models. Decision record:
  `docs/engineering_specs/long_context_reasoning_eval_layer.md`.

**Changed:**
- `evaluation/lm_eval_perceiver_ar.py` (new): registers `perceiver_ar` as an lm-evaluation-harness
  `HFLM` subclass (sdpa, `attn_pad_multiple=1`, softcapped logits scored as trained; `generate`
  deliberately unsupported).
- `evaluation/run_lm_eval_suite.py` (new): `core` / `full` tiers over the SmolLM2-card task set,
  `--hf_model` reference rows, per-tag JSON + `summary.csv` upsert.
- `evaluation/long_context_probes.py`: teacher-forced RULER-lite probes `multikey`, `vt`
  (variable tracking), `fwe` (frequent-words extraction) with exact / token / first-token
  accuracy per length; `--probe suite` runs several probes from one model load with per-probe
  error capture; tokenizer resolved from the checkpoint dir before the SmolLM3 default.
- `evaluation/summarize_eval_suite.py` (new): one markdown table across tags from the lm-eval CSV
  and the long-context / reach JSONs.
- `scripts/eval_perceiver_ar_suite.sh` (new): health → lm-eval ∥ long-context suite + reach on two
  GPUs, failure tolerant, outputs under `Cache/eval/<tag>/` and `Cache/Evaluation_reports/lm_eval/`.
- `analysis/check_model_health.py`: `--model_type perceiver_ar`; forward/loss checks drop
  tokenizer keys the model does not accept.
- Tests: `tests/test_lm_eval_perceiver_ar.py`, `tests/test_summarize_eval_suite.py`, new probe
  builder / suite tests in `tests/test_long_context_probes.py`.
- `.cursor/skills/experiment-evaluate/SKILL.md`: `perceiver_ar` inventory rows and pipeline section.

**Fixed (2026-09-12, first Polonez run):**
- `social_iqa` aborted the whole harness run: `allenai/social_i_qa` is still a script dataset and
  datasets 4.x refuses loading scripts. `evaluation/lm_eval_tasks/social_iqa.yaml` overrides the
  built-in task (same prompt and metric) with `revision: refs/convert/parquet`; the runner passes
  a `TaskManager(include_path=evaluation/lm_eval_tasks)` so the override shadows the built-in.
- `scripts/eval_perceiver_ar_suite.sh` hung after both halves finished: under `exec > >(tee …)`
  a bare `wait` (bash ≥ 5.1) also waits for the `tee` process substitution. Waits on the two half
  PIDs instead.
- Job scripts launched from Byobu on Polonez must `export PATH="$HOME/.local/bin:$PATH"` (`uv`
  is not on the non-interactive shell's PATH).
- `wikitext` `loglikelihood_rolling` OOMed on a 3090 (one `[B, S, 128k]` fp32 logits tensor,
  15.7 GiB). `evaluation/lm_eval_perceiver_ar.py` `_model_call` now returns log-probs computed
  in row chunks of ≤ 2 GiB (harness `log_softmax` is idempotent on log-probs), and
  `--batch_size` defaults to `auto` (the harness probes a batch per request type: 64 for
  multiple-choice, 7 for rolling at 32k). Row chunking is unit-tested for exactness.

## [2026-09-07] - Document packing (`batch_packing_mode=pack`), E18 main-run recipe, multi-node launch

**Why:**
- Long-context training beyond 32k cannot be fed one document per row: short web rows would
  leave most of the window unused. Packing whole documents into full-length sequences with
  per-token `doc_ids` keeps every sequence full while the model masks cross-document attention.

**Changed:**
- `data/packed_dataset.py` (new): seeded best-fit packing of rows into `max_seq_length` bins
  (99.8% fill at 8k / 99.9% at 32k on a 2.7M-row distribution, ~5 s), cached next to the
  manifest as `<manifest>.packed_c{S}_s{seed}.npz`; `PackedDataset` yields concatenated
  `input_ids` + `doc_ids`.
- `DataCollatorForCausalLM`: pads `doc_ids` with −1 and sets labels to −100 at document
  starts; unchanged when features carry no `doc_ids`.
- `nn/perceiver_ar_lm.py`: per-forward block-mask memo (`block_masks`) so batch-dependent
  flex masks are built once per pattern instead of once per layer and checkpoint recompute.
- `train_concept_pretraining.py` / args / trainer: `pack` mode reuses the length cache and
  requires a forward that accepts `doc_ids` (perceiver_ar); padding metrics use float32 on MPS.
- `scripts/train_concept_pretraining_multigpu.sh`: `NUM_MACHINES`, `MACHINE_RANK`,
  `MAIN_PROCESS_IP`, `MAIN_PROCESS_PORT` pass through to `accelerate launch`; effective batch
  and token budgeting include `NUM_MACHINES`. Single-node behaviour unchanged.
- `data/mix_recipes/e18_main_stage1_v1.json` (new, Nemotron-first per user decision): Nemotron-CC-v2.1
  (HQ, MHQ, capped HQ-Synthetic, translated, DQA), Nemotron-Pretraining-Code-v1 Synthetic-Code,
  Nemotron-CC-Math-v1 4plus, Specialized-v1 (math textbooks, RQA, STEM-SFT, wiki rewrite),
  Specialized-v1.2 fact-seeking, SFT-v1 general; FinePDFs + PG-19 remain as the only non-Nemotron
  long-document tier. Row weights solved from token-share targets. Access to Nemotron-CC-Code-v1
  and Nemotron-Pretraining-Code-v2 requested on the Hub for Meridian21Lab (pending NVIDIA approval).
- Tests: `tests/test_packed_dataset.py` (coverage, capacity, determinism, cache, collator
  contract, packed == unpacked per-token losses, flex memo == sdpa);
  `verification/e18_cpu_smoke.py` gains `SMOKE_PACKING=pack`.

- `nn/perceiver_ar_lm.py`: `swa_sink` config knob (`--par_swa_sink` / `PAR_SWA_SINK`): windowed
  layers may also attend to the document's first token (per-document anchor under packing);
  flex/sdpa only; tests vs naive masks and packed == unpacked. Off by default.
- `hidden_states()` on `PerceiverARLM`; `evaluation/long_context_probes.py` passkey/copy probes
  project the head in chunks (full S×V logits OOM'd at 16k+); flex `create_block_mask` compiled
  on CUDA for every mask (eager path materialised ~8 GB of index grids at 32k).
- `verification/e18_copy_tiny.py` (new): CPU study of the P2 copy task; `scripts/build_copy_task_dataset.py
  --task copy|mirror`. Finding: mirrored copy is not learned by this family *or* the dense control
  at small budgets; plain copy is, provided the retrieving layer has a value embedding → P2 amended
  to plain copy and `PAR_VALUE_EMBED_LAYERS` should include the global layer.

- 2026-09-08: `DataCollatorForCausalLM` ignores out-of-vocab *precomputed* labels (−100 + warning)
  instead of raising (one corrupt int32 in 983M copy-task labels killed the P2 run); `launch_e18.sh`
  sets `DDP_TIMEOUT=10800` (rank-0 length-cache build for the 32k manifest took 37 min > NCCL's 30);
  `NUM_GPUS` is overridable in the generic launcher.

**Ops (Polonez, E18 pilot):** stage A stopped at checkpoint-9030 (1.0B tokens, eval loss
3.79); the log-grep waiters never fired (exit marker went to the terminal, not the log) and
were replaced by one chained job `Cache/jobs/e18_dense_then_stageB.sh` (dense control 1B →
stage B 32k warm-started from checkpoint-9030) with `.exit` marker files.

---

## [2026-09-06] - E18 Perceiver AR v2 family (`perceiver_ar`) on the shared training spine

**Why:**
- New VC-facing long-context platform: a from-scratch LM with tiny hashed n-gram input
  embeddings, a sliding-window pre-encoder, ONE full-causal global read (the only unbounded
  KV cache) and a deep window-N stack, trained on every token. Spec
  `docs/experiments_specs/ahead/E18_perceiver_ar_v2_baseline.md`; feasibility note
  `docs/4_Research_Notes/perceiver_ar_modern_reproduction_feasibility.md`.

**Impact:**
- `model_family=perceiver_ar` + `objective_variant=causal_lm` selects the family; every other
  family's argument flow is byte-identical (`MODEL_FAMILY=auto` default; `PAR_*` knobs are passed
  only for this family). Hooks for E19 (`write_back_hook`) and E20 (`block_attention_mode`) are
  config-only.

**What changed:**
- [added] `nn/perceiver_ar_lm.py` — `PerceiverARConfig`, `PerceiverARLM`, per-layer attention
  patterns (`swa`/`full`), sdpa/flex/flash backends with one mask predicate, hashed n-gram
  embeddings, value embeddings, U-net skips, chunked soft-capped CE + z-loss (Liger fast path),
  `prefix_kv()`, no-cache `generate()`, `analytic_param_count()`.
- [changed] `training/concept_pretraining_args.py` (E18 fields + validation),
  `training/concept_pretraining_factories.py` (factory, W&B identity, collator vocab lookup),
  `training/train_concept_pretraining.py` (skip the concept-family flash probe),
  `scripts/train_concept_pretraining_multigpu.sh` (`MODEL_FAMILY` / `PAR_*` env knobs,
  `--prediction_loss_only` for this family).
- [added] `scripts/launch_e18.sh`, `data/mix_recipes/e18_pilot_longdoc_v1.json`,
  `evaluation/long_context_probes.py` (position buckets, passkey, copy),
  `scripts/build_copy_task_dataset.py`, `verification/e18_cpu_smoke.py`.
- [added] tests: `tests/test_perceiver_ar_lm.py`, `tests/test_launch_e18.py`,
  `tests/test_long_context_probes.py`.

## [2026-08-22] - E17e starve local window (K=256)

**Why:**
- E17d's late-page Δperm stayed 0.044 with a healthy concept geometry. The remaining
  cause is Gemma's 512-token local softmax, which already covers FinePDFs CE after
  ~64 tokens of a new window.

**Impact:**
- `concept_block` is the authority for the local window and write cadence. Loaded
  Gemma `sliding_window` (config + each `Gemma3Attention`) is aligned to it, so
  K=256 launches without raising. `launch_e10.sh` honors a caller `CONCEPT_BLOCK`.

**What changed:**
- [arch] `nn/backbone_concept_lm.py` — `align_backbone_sliding_window`
- [train] `scripts/launch_e17e.sh`, `scripts/launch_e10.sh` default-not-overwrite
  `CONCEPT_BLOCK`, E17d wrapper pins 512
- [tested] E17e align / write-cadence / launcher pin tests

**Git tag:** `arch/e17e-starved-local-window` ·
`train/backbone_concept_gemma_3_1b_pt_K256_concept_20260822_120601`
**Related:** [E17e](docs/experiments_specs/done_failed/E17e_starved_local_window.md)

---

## [2026-08-17] - E17d global-attention concept layers

**Why:**
- E17c's four banks were optional post-FFN sidecars with a 512-token cheat sheet at
  decode. Carry dropout trained a block-start gist (first-64 Δperm 0.59, almost all
  bank 0) that vanished by tokens 256–512. The friend's claim is that Gemma's four
  global layers should assimilate long-range context the way full attention used to.

**Impact:**
- Concept mix can sit in the attention residual before FFN (`attn_residual`). Eval and
  `generate()` honor `inference_carry_policy`, so E17d can drop the token carry at
  train and decode. Untied additive writers now receive `write_gate_init` (they were
  stuck at 0.0). Late intra-block permutation bins are logged. Defaults keep E17c
  checkpoints loadable.

**What changed:**
- [arch] `nn/backbone_concept_lm.py` — `concept_read_placement`, wrapped
  `_AttnWithConceptResidual`, `_resolve_carry_policy`, intra-block ablation bins,
  untied additive `gate_init`, additive `concept_gate_metrics`
- [train] `scripts/launch_e17d.sh`, generic launcher + `ModelArguments` knobs;
  Polonez `length_group` sweep ranked by real tok/s selected bs=8 accum=2
  (effective batch 64; 300M token budget unchanged)
- [tested] `tests/test_backbone_concept_lm.py` E17d suite including gradient-checkpoint replay; launcher pin test

**Git tag:** `arch/e17d-global-concept-assimilation` ·
`train/backbone_concept_gemma_3_1b_pt_K512_concept_20260817_141227`
**Related:** [E17d](docs/experiments_specs/done_failed/E17d_global_concept_assimilation.md)

---

## [2026-08-14] - Parallel Hugging Face length cache

**Why:**
- The E17c 300M launch never reached step 0 because rank 0 scanned 16.6M interleaved
  rows with a single-process `Dataset.iter()`. Pretokenization already uses
  `datasets.map` + `save_to_disk`; the length sidecar did not.

**Impact:**
- Length grouping builds (or loads) a standard Hugging Face Arrow dataset beside the
  manifest. First-run scans use multiprocess `map`; later launches are a `load_from_disk`
  of one `int32` column. Legacy `*.lengths.npz` files are ignored and deleted on rewrite.

**What changed:**
- [train] `data/length_cache.py` computes lengths with picklable `Dataset.map` and
  stores `{manifest}.lengths/` via `save_to_disk`; cache hits use Arrow `to_numpy`
  rather than Python `Dataset.__getitem__` formatting
- [train] `scripts/manifest_length_cache.py` accepts `--num_proc` and inspects the Arrow
  sidecar without reloading the mix when the cache is valid
- [train] `scripts/launch_e17c.sh` sets `LENGTH_CACHE_NUM_PROC=32` for the Polonez rebuild
- [tested] Arrow roundtrip, cache-hit skip, seed/row invalidation, `num_proc` equality,
  leftover `.tmp`/`.old` cleanup, and rejection of the old npz format

**Related:** [pad-free / low-padding training](docs/engineering_specs/pad_free_variable_length_training.md)

---

## [2026-08-14] - E17c implementation audit and 300M first-run budget

**Why:**
- The E17c cell needed an explicit check against the E17b “concepts as memory” diagnosis
  before spending a full Polonez run, and the first scientific decision is the 300M
  mechanism verdict rather than a 1B cosine.

**Impact:**
- The frozen spec records that dedicated reads, untied gated writers, and carry pressure
  are implemented as specified. Residual risk is the remaining local-carry bypass and
  gate-closing, not a missing idea.
- `scripts/launch_e17c.sh` now defaults to 300M non-padding tokens. A later 1B quality
  run is a separate scheduler and is launched only if this gate passes.

**What changed:**
- [docs] E17c spec/plan, agenda, and experiment index record the implementation audit
  and the 300M first-run budget
- [train] `scripts/launch_e17c.sh` pins `TARGET_TOKENS=300000000`; launcher test asserts
  the pin

**Related:** [E17c](docs/experiments_specs/done_failed/E17c_depth_private_working_memory.md)

---

## [2026-08-14] - Cached length-grouped training

**Why:**
- E17b showed that raising the 4K microbatch could reduce useful-token throughput because
  heterogeneous rows made pad-to-batch-max execute substantially more empty token slots.

**Impact:**
- Pretokenized runs can group nearby lengths inside bounded, deterministically reshuffled
  windows while preserving every row, source weight, document boundary, and legacy default.
- E17c enables the mode for its pending 4-GPU run. This is a 4K efficiency improvement,
  not the future million-token attention solution; true variable-length kernels and
  boundary-safe packing remain later phases.

**What changed:**
- [added] manifest-keyed `int32` length sidecars with atomic invalidation and a standalone
  cache inspection command
- [added] an epoch-seeded sortish sampler using bounded 20-window grouping while leaving
  Accelerate responsible for disjoint DDP batch sharding
- [added] globally reduced padding, sequence-length, and real-token throughput telemetry
- [preserved] `BATCH_PACKING_MODE=none` for historical launchers and the existing causal
  collator/model path; length grouping never concatenates documents
- [tested] cache invalidation, padding reduction, epoch reshuffle, simulated 4-rank
  disjointness/length alignment, trainer metrics, launcher parameter flow, Python
  compilation, and the full `388 passed, 9 skipped` suite
- [fixed] padding telemetry always participates in DDP reduction, including empty
  local windows, and flushes the last incomplete window on the final `train_loss` log

**Related:** [pad-free / low-padding training](docs/engineering_specs/pad_free_variable_length_training.md)

---

## [2026-08-14] - E17c depth-private gated working memory

**Why:**
- E17/E17b's private state tensors remained coupled to Gemma QKV and one tied additive
  writer, while ordinary causal LM loss rewarded the explicit local carry instead of
  durable concept content.

**Impact:**
- The shared backbone-concept family can train strictly block-causal, depth-private
  working-memory cells and directly test their necessity under deterministic carryless
  evaluation without changing E17b defaults or checkpoint keys.

**What changed:**
- [added] config-selectable dedicated concept reads, untied BiXT writers, content-gated
  retain/replace dynamics, per-example causal carry dropout, and weighted early-token CE
- [added] all-bank geometry, per-bank permutation, carryless first-64 diagnostics, dynamic
  update/state telemetry, and a thin E17c launcher over the existing Gemma training path
- [fixed] the E16b wrapper now honors explicit 4K cache/manifest overrides for isolated
  launcher verification; its default immutable 4K path remains unchanged
- [fixed] gated replacement casts autocast BF16 candidates/gates back to the FP32 recurrent
  state dtype before interpolation, preventing the first-step mixed-precision crash
- [fixed] eval/ablation forwards no longer overwrite the last observed training carry-drop
  fraction, so W&B reports the intervention rate instead of a misleading zero
- [preserved] the default E17b read/write path, model family, collator, data manifest,
  optimizer/evaluation plumbing, and W&B identity contract
- [tested] legacy construction, private-cell gradients, causal pressure masking, weighted
  CE, causality, per-bank ablations, checkpoint round-trip, launcher parameter flow, the
  full 381-test suite, and matched one-/50-step Polonez BF16+DDP+W&B runs

**Related:** [E17c](docs/experiments_specs/done_failed/E17c_depth_private_working_memory.md)

---

## [2026-07-19] - Remove low-quality deductive-stories prototype

**Why:**
- In-repo synthetic narrative pipeline produced quality far below the intended hard
  long-context deduction dataset; better as a separate repository.

**Impact:**
- MrCogito no longer ships deductive-stories generation code, eng spec, or Azure
  dataset-generation env knobs.

**What changed:**
- [removed] `data/deductive_stories/`, `scripts/build_deductive_stories.py`, tests,
  mix snippet, eng spec; dropped `openai` dependency added for that prototype

**Related:** `docs/1_Strategy_and_Plans/agenda.md`

---

## [2026-07-15] - E16b long-context Muon 1B protocol

**Why:** Short 2K cautious pilots (E10–E16a) kept concepts geometrically healthy
but never unlocked persistent causal use. The next bet needs longer documents,
more tokens, and Muon together.

**Impact:** the shared depth-recurrent architecture can train at seq 4096 on a
long-document Gemma mix for a 1B-token Muon run without a model fork.

**What changed:**
- [added] `e16b_long_4k_v1` long-document mix (FinePDFs + PG19 + Wikipedia +
  DCLM/FineWeb/Stack); superseded the short-lived FinePDFs-heavy 4K draft.
- [added] thin `scripts/launch_e16b.sh` pinning Muon + 4K + 1B over `launch_e10.sh`.
- [fixed] `launch_e10.sh` now allows `MAX_SEQ_LENGTH` override (default remains 2048).
- [fixed] E16b 4K corpora isolated under `datasets_tok_gemma_4k` (avoids 2K fingerprint clash).
- [tested] mix weight/policy contract and E16b launcher parameter flow.

**Related:** [E16b](docs/experiments_specs/done_success/E16b_longctx_muon_1b.md)

---

## [2026-07-14] - E16a optimizer A/B launch protocol

**Why:** E16 remained stable but causally unused at 50M tokens; E16a tests whether
optimizer efficiency changes that trajectory before context length and data are scaled.

**Impact:** the shared depth-recurrent architecture can run a reproducible, unattended
100M-token Adam-versus-Muon comparison with matched model, data, initialization, and
evaluation cadence.

**What changed:**
- [added] a thin E16a protocol wrapper that pins the implemented shared-depth architecture
  and selects either calibrated differential AdamW or the stabilized Muon recipe.
- [added] a fail-fast sequential Adam→Muon pipeline for exclusive use of Odra's GPUs.
- [tested] optimizer-specific LR/weight-decay propagation, shared E16 invariants, invalid
  optimizer rejection, pipeline ordering, and existing Muon/backbone optimizer contracts.

**Related:** [E16a](docs/experiments_specs/done_failed/E16a_muon_optimizer_ab.md)

---

## [2026-07-13] - Shared depth-recurrent concept workspace

**Why:** E10e updated one shared concept state only after a full 26-layer block, so every
concept-reading depth saw the same stale state and persistent causal use remained negligible.

**Impact:** the backbone-concept family can now test repeated depth-wise refinement of one
coherent state without changing the backbone, read interface, objective, data, or legacy E10
checkpoint behavior.

**What changed:**
- [added] config-selectable `shared_depth_recurrent` execution that discovers Gemma's global
  layers, applies one tied BiXT write after each concept read, and gives each depth its own
  scalar gate.
- [preserved] the default `global_kv` monolithic path, legacy scalar write gate and checkpoint
  keys, `concept_num=0` control path, all recurrent-state ablations, and existing eval APIs.
- [added] checkpoint-safe explicit Gemma layer execution: recurrent state is passed to reads
  explicitly and updated only in the parent block loop after checkpointed layers return.
- [extended] per-depth gate telemetry and differential optimizer coverage for depth gates.
- [tested] native-loop equivalence with concepts disabled, interleaved write ordering and state
  chaining, all ablations, finite gradients, checkpointed gradient equivalence, checkpoint
  round-trip, control compatibility, CLI/launcher propagation, and optimizer routing.

**Related:** [E16](docs/experiments_specs/done_failed/E16_shared_depth_recurrent_concepts.md)

---

## [2026-07-13] - Forced delayed-recall memory diagnostic

**Why:** E10 through E10e retained diverse concept states but never developed measurable
persistent-memory dependence under natural plain-token CE, leaving the memory mechanism
confounded with a weak training signal.

**Impact:** the unchanged E10e architecture can now be tested on a counterfactual task where
only block-1 memory identifies a block-4 answer. Sparse labels and deterministic donor
interventions provide direct CE, accuracy, and paired-bootstrap gates before any E12/E13 pivot.

**What changed:**
- [added] deterministic Gemma-tokenized delayed-recall data and manifest generation with
  balanced single-token values, train/eval-disjoint counterfactual twins, and block-2/3
  memory-age views.
- [added] opt-in preservation of precomputed causal-LM label masks; defaults preserve all
  existing E10 behavior.
- [added] sparse per-position CE/top-1 model instrumentation and explicit batch concept-state
  permutation for conflicting-donor evaluation without changing the real recurrent path.
- [added] paired delayed-recall checkpoint evaluation, E14's thin protocol wrapper, and
  parser/launcher/model/data regression coverage.
- [verified] Gemma tokenizer artifact build, end-to-end tiny-checkpoint evaluator smoke, and
  full local suite: 333 passed, 9 skipped.

**Related:** [E14](docs/experiments_specs/done_failed/E14_forced_delayed_recall_memory.md)

---

## [2026-07-12] - E10 concept-path calibration controls

**Why:** E10's 100M pilot kept diverse concepts but showed <0.001-nat recurrent-state
dependence, with low-scale concept reads and concept-path updates far below LoRA.

**Impact:** the same pretrained-Gemma architecture can now isolate three cumulative recovery
tests without changing data or objective: normalized concept reads, small-live memory gates,
and a higher AdamW LR for newly initialized concept-memory parameters. Defaults reproduce E10.

**What changed:**
- [added] optional per-global-layer RMSNorm before concept-read K/V projections.
- [exposed] backward-compatible read/write gate initialization through model args, factory,
  launcher, checkpoints, and W&B config.
- [added] exhaustive AdamW parameter grouping for an optional concept-memory LR; LoRA retains
  the base LR, scalar/norm parameters remain no-decay, unknown trainables fail closed, and Muon
  rejects the incompatible option.
- [tested] zero-init equivalence and old defaults, normalized-read checkpoint round-trip,
  first-step gradients with 0.01 gates, optimizer partitioning, parser/factory plumbing, and
  shell env-to-CLI propagation.

**Related:** [E10b](docs/experiments_specs/done_failed/E10b_normalized_concept_read.md) →
[E10c](docs/experiments_specs/done_failed/E10c_nonzero_memory_gates.md) →
[E10d](docs/experiments_specs/done_failed/E10d_differential_concept_lr.md)

---

## [2026-07-12] - Portable remote path contract

**Why:** the training refactor contract suite passed locally but its isolated cache-path test
resolved Odra's real checkout when run on Odra, instead of the test workspace.

**Impact:** launchers keep the same canonical Odra/Polonez path by default, while tests and
explicit tooling can safely override `PROJECT_ROOT`.

**What changed:**
- [fixed] made `scripts/remote_paths.sh` preserve an explicit `PROJECT_ROOT`.
- [fixed] made the runtime-contract harness set its isolated project root explicitly.

---

## [2026-07-11] - Training refactor Stage 4 retired paths

**Why:** the active training tree still exposed sparse weighted-MLM as a maintained command, while
the parked tree carried an unrun recursive-MLM fork that no longer represented the project's
recurrent-memory direction.

**Impact:** new research has one maintained concept-pretraining foundation. Historical weighted-MLM
checkpoints keep their live model and evaluation routes, with the trainer retained under `parked/`
for exact reproduction. Diffusion and prefix diffusion remain parked and revivable. The old
recursive-MLM implementation is recoverable from git but no longer appears as a viable current
training family.

**What changed:**
- [parked] moved `training/train_mlm.py` to the accurately named
  `parked/training/train_weighted_mlm.py`; corrected its repository import path and retained its
  logging, data, W&B, and CLI behavior.
- [preserved] kept `nn/concept_encoder_weighted.py`, weighted checkpoint routing, benchmark
  choices, and 18 historical W&B runs intact.
- [retired] removed the isolated recursive encoder/model/trainer/tests/launcher after confirming
  there is no recursive W&B or experiment-ledger run; added a recovery tombstone pointing to git
  history and `pre-consolidation-20260605`.
- [preserved] made no code or protocol changes to masked diffusion or prefix diffusion.
- [reconciled] current matrix, README, engineering plan, tests, rules, and skills while preserving
  frozen results, run reports, dated diagnoses, archived plans, and historical changelog entries.
- [verified] parked weighted-MLM CLI help, historical evaluation routing, and checkpoint round-trip
  succeed; full suite: 319 passed, 9 skipped.

---

## [2026-07-11] - Training refactor Stage 3 launcher roles

**Why:** the generic multi-family launcher still carried the original Perceiver-denoising name,
while experiment wrappers and orchestration pipelines had distinct responsibilities that were
encoded only in comments and operational knowledge.

**Impact:** new ad hoc maintained-family runs use
`scripts/train_concept_pretraining_multigpu.sh`. Existing commands using
`train_perceiver_denoise_multigpu.sh` continue to generate the same training arguments through a
thin compatibility wrapper. E05/E10 protocols, preprocessing, logging paths, W&B identities,
checkpoint layout, and parked launchers are unchanged.

**What changed:**
- [renamed] the generic runner to `scripts/train_concept_pretraining_multigpu.sh`; retained the old
  path as an executable compatibility wrapper.
- [clarified] `launch_e05.sh` and `launch_e10.sh` are protocol wrappers, while
  `launch_e10_pipeline.sh` is a prerequisite/gate/pretokenization orchestration pipeline.
- [documented] launcher roles and change policy in `scripts/README.md`, README, workspace guidance,
  and operational skills.
- [preserved] frozen experiment specs, append-only ledgers, historical reports, and parked
  recursive/diffusion launchers retain their recorded paths and semantics.
- [tested] canonical and compatibility runners produce identical captured arguments; E05 and E10
  wrappers preserve their architecture, objective, tokenizer, data, and backbone pins; the E10
  pipeline remains chained through its protocol wrapper.
- [verified] full suite: 315 passed, 9 skipped; all live training launchers pass Bash syntax checks.

---

## [2026-07-11] - Training pipeline contract test hardening

**Why:** module-level tests covered the extracted pieces, but the highest-risk boundaries remained
under-tested: Bash environment variables becoming Python arguments, the canonical `main()`
assembling the runtime, and parsed values reaching Trainer, W&B, data routes, and final saves.

**Impact:** training refactors now fail locally if they drop or misroute representative E05/E10
arguments, cache paths, direct/pretokenized/mix data selection, logging/W&B metadata, resume state,
optimizer settings, DDP timeout, or final artifacts. No model, data, checkpoint, or W&B identity
changed.

**What changed:**
- [tested] representative E05 and E10 CLI profiles through the canonical parser, the complete
  family/objective validation matrix, config mapping, and model-family routing.
- [tested] direct-Hub and pretokenized `main()` orchestration through logging, factories, W&B,
  Trainer construction, resume, and final saves; added one real CPU Trainer optimizer step with
  loss logging.
- [tested] the generic Bash launcher end-to-end with command capture, including Hugging Face cache
  propagation, manifest precedence, exact-token guards/calculation, optional experiment arguments,
  Muon settings, and the first-process-group DDP timeout.
- [tested] registered-mix routing, deterministic eval caps, effective-dataset priority, and a local
  two-source split/tokenize/interleave/eval integration.
- [fixed] empty optional argument arrays now expand safely under macOS Bash 3 with `set -u`; Linux
  launcher arguments are unchanged.
- [verified] 30 new tests; full suite: 310 passed, 9 skipped; launcher syntax passes.

---

## [2026-07-11] - Training refactor Stage 2 canonical entrypoint

**Why:** the historical `train_perceiver_denoise.py` name described only the original parallel
reconstruction model, but the maintained command now trains Perceiver reconstruction, concept AR,
prefix-to-suffix generation, windowed decoding, anchors, and pretrained-backbone concept memory.

**Impact:** new commands and live documentation use the accurate
`training/train_concept_pretraining.py` path. The old path remains executable and re-exports its
public symbols for one migration window. Logging, data processing, Hugging Face caches, workspace
artifacts, CLI flags, checkpoint metadata, and W&B identities are unchanged.

**What changed:**
- [renamed] the multi-family orchestration implementation to
  `training/train_concept_pretraining.py`.
- [compatibility] retained `training/train_perceiver_denoise.py` as a thin executable/import
  wrapper.
- [updated] the generic launcher and local smoke command, maintained tests, README, training/eval
  matrix, workspace rule, and training skills to use the canonical path.
- [preserved] frozen experiment specs, append-only ledgers, historical reports, and older changelog
  entries keep the entrypoint path that was true when recorded; launcher filenames are deferred to
  Stage 3.
- [tested] both canonical and compatibility CLIs expose the same model/data arguments; the generic
  launcher targets the canonical path.
- [verified] full suite: 280 passed, 9 skipped; live launcher syntax and linter diagnostics pass.

---

## [2026-07-11] - Training refactor Stage 1 neutral extraction

**Why:** `training/train_perceiver_denoise.py` combined CLI schemas, compatibility validation,
custom Trainer behavior, data routing, collator selection, model construction, and W&B identity
with runtime orchestration. That coupling made small training changes difficult to review and
increased the chance of unrelated behavior drift.

**Impact:** the historical entrypoint and launcher commands remain operational, and its public
imports remain compatible. Training behavior, console/file/W&B logging, dataset priority and
processing, Hugging Face caches, workspace `Cache/` paths, checkpoint metadata, and W&B identities
are unchanged.

**What changed:**
- [refactored] import-light objective constants and EOS policy into
  `training/concept_pretraining_objectives.py`; preprocessing no longer imports the full training
  entrypoint for this shared policy.
- [refactored] argument dataclasses and family compatibility validation into
  `training/concept_pretraining_args.py`.
- [refactored] custom loss, anchor, Muon, deterministic-eval, concept-ablation, and geometry Trainer
  behavior into `training/concept_pretraining_trainer.py`.
- [refactored] direct/pretokenized/mix data routing plus model, collator, special-token, and W&B
  identity construction into `training/concept_pretraining_factories.py`.
- [compatibility] `training/train_perceiver_denoise.py` re-exports its previously imported public
  symbols and remains the canonical command during this migration stage.
- [tested] added extraction-boundary tests for re-exports, validation, data-source priority, cache
  propagation, objective-specific collators, deterministic eval seeds, E10 W&B grouping, and
  distributed arm-specific run ids.
- [verified] full suite: 278 passed, 9 skipped; preprocessing CLI import smoke passed; no linter or
  whitespace diagnostics.

---

## [2026-07-11] - Training refactor Stage 0 contract baseline

**Why:** the maintained training entrypoint now serves several model/objective families, while
parked training families duplicate parts of the runtime pipeline. Modularizing that code without
first pinning its external behavior risks changing datasets, W&B lineage, logs, cache locations,
or checkpoint compatibility under the guise of a structural refactor.

**Impact:** no production training behavior changed. The next extraction stage now has executable
compatibility gates for console/file/W&B logging, direct and pretokenized Hugging Face data,
canonical cache roles, and the workspace `Cache/` artifact layout.

**What changed:**
- [docs] added the staged
  [training pipeline modularization spec](docs/engineering_specs/training_pipeline_modularization.md),
  including immutable logging, data, cache, checkpoint, W&B, and parked-code contracts.
- [tested] every active/parked training entrypoint still uses the shared logging helpers; W&B
  project/group/run identity, effective dataset metadata, and bounded tags are characterized.
- [tested] direct Hub loading retains the configured `HF_DATASETS_CACHE`, while pretokenized
  manifests load `save_to_disk()` datasets without Hub access.
- [tested] `scripts/remote_paths.sh` retains the `datasets` / `datasets_tok` / `datasets_raw`
  roles, honors explicit overrides, and keeps `Cache/Training` plus `Cache/logs`.
- [verified] 40 focused training/data/W&B/evaluation-lineage tests pass; touched tests have no
  linter diagnostics.

---

## [2026-07-11] - E10 pre-launch protocol and observability audit

**Why:** the E10 Stage-0 architecture was sound, but the launch wrapper had drifted from the
frozen effective batch and the live diagnostics did not measure the pre-registered long-range
and collapse gates. Launching a ~2B-token arm in that state would make the 50%-budget kill
decision unreliable.

**Impact:** E10 now launches with the specified optimizer-update batch, reports the decisive
≥1024 concept-content signal and within-sample collapse metric during training, exposes gate
opening directly, and can be analyzed from saved checkpoints through the canonical Tier-1 runner.

**What changed:**
- [fixed] E10 launcher default from effective batch 24 to 72. Odra calibration selected
  `8 × 3 GPUs × accum 3` (19.97 GiB peak; batch 10 OOM); the matched Polonez control uses
  `6 × 4 × accum 3`.
- [fixed] recurrent concept ablation now separates the explicit-carry region `[K,2K)` from
  true beyond-carry positions `≥2K`; E10's Δshuffle gate therefore matches the spec's ≥1024
  region instead of being diluted/inflated by locally reachable context.
- [added] live within-sample raw/centered RankMe and tanh read/write-gate telemetry at each
  evaluation; added `backbone_concept` support to the held-out Tier-1 geometry/ablation runner.
- [tested] production gradient-checkpointing concept/write gradient path and E10 Tier-1
  ablation-contract normalization; 33 targeted tests pass.
- [fixed] Gemma tokenizer/model vocabulary mismatch: the tokenizer-only multimodal
  `<image_soft_token>` id 262144 exceeds the text backbone's 262144-entry embedding table.
  Pretokenization now splits literal special-token strings as ordinary text and the causal
  collator validates against the model vocabulary, preventing a delayed CUDA index assert.
- [fixed] frozen Gemma LM-head CE backward no longer allocates/computes a ~1.1 GiB fp32
  weight gradient; resume now restores Trainer/optimizer/scheduler/RNG state; final saves use
  `<run>/final` instead of duplicating `<run>/<run>`.
- [fixed] E10 defaults backbone gradient checkpointing to the non-reentrant PyTorch path.
  Reentrant checkpoint hooks marked block-reused LoRA parameters ready multiple times under DDP
  and aborted the first production launch before step 1.
- [fixed] the training banner now resolves the effective pretokenized manifest instead of printing
  the unused default MiniPile argument; causal-LM eval collation is labeled deterministic/no
  corruption. Gemma Trainer-facing special-token configs are explicitly aligned to canonical
  tokenizer IDs (PAD=0, BOS=2, EOS=1), eliminating one benign warning per DDP rank.
- [added] exact manifest token counting/checksum and a 2B non-padding-token target schedule
  (deterministic rounding within one optimizer batch); retained ~10%-budget checkpoints support
  matched 50%/100% A/B comparisons, while live eval
  uses a deterministic 2,048-row subset.
- [optimized] the one-time token count now uses an 8-worker reducing `Dataset.map`, reports
  progress/ETA, selects only `input_ids`, and atomically caches the result beside the manifest.
- [optimized] weighted `all_exhausted` dataset interleaving now vectorizes Hugging Face's exact
  1,000-choice RNG protocol instead of appending one row index per Python iteration. This removes
  the single-core multi-hour startup cost for both token counting and Trainer dataset loading.
- [added] recurrence-specific static and previous-block-only ablations plus
  `run_e10_comparison.py` for paired concept/control 2K/8K CE, local regression, RankMe, and
  bootstrap CIs. Stage 0 can now use one frozen held-out long-doc manifest paired across lengths.
- [hardened] pretoken caches require complete train+eval artifacts and persist a tokenizer /
  revision / sequence / objective-source fingerprint; eval-only manifests support immutable 8K
  protocol data. DDP loss is globally token-weighted across unequal rank padding.
- [docs/data] declared `causal_lm` compatibility on the reused 2K mix and reconciled the E10
  spec, implementation plan, and agenda.

**Related:** `docs/experiments_specs/done_failed/E10_gemma_backbone_concept_memory.md`

---

## [2026-07-08] - E10 foundation: pretrained-backbone concept memory (Gemma-3 graft, Design C)

**Why:** the platform pivot (spec
`docs/experiments_specs/done_failed/E10_gemma_backbone_concept_memory.md`): stop paying the
from-scratch language-acquisition cost per run — graft the concept read/write
machinery onto a frozen pretrained decoder (`google/gemma-3-1b-pt`, whose
5-sliding:1-global layer pattern is a ready-made socket) and make the concepts a
gated recurrent memory written per 512-token block (the E09 write design,
executed on the backbone). Recurrent encode == recurrent decode: no separate
encoder, unbounded input length at fixed memory, O(N·(K+C)).

**What changed:**
- [added] `nn/backbone_concept_lm.py` — `BackboneConceptLM` + `BackboneConceptConfig`
  (new config-selectable model family, `concept_io_mode="global_kv"`; E11
  `mem_tokens` / E12 `kv_prefix` land here later). Frozen backbone + peft LoRA
  (`inject_adapter_in_model`); mask-dict surgery windows ALL token↔token
  attention; the 4 global layers get a zero-init tanh-gated concept read using
  their own (LoRA-adapted) q/k/v/o projections, no RoPE on the read (position-free
  memory ⇒ length-extrapolation-safe); `ConceptWriteHead` reuses
  `BiXTCrossAttention(update_tokens=False)` with zero-init α + sandwich RMSNorm;
  block-recurrent forward with one-block carry, per-block position reset, and
  `ChunkedLMHeadCE` (the 262K-vocab [B,S,V] logits are never materialized);
  `per_position_ce` (blockwise / single_windowed / full_attention scorers),
  `concept_ablation_ce` + `encode_concepts` matching the trainer's eval-hook
  contract. Zero-init property: gates at 0 ⇒ block loop == plain window-masked
  Gemma for the first two blocks, harder history truncation beyond (that truncated
  context is exactly the concepts' channel); `concept_num=0` = the control arm.
- [added] `data/data_collators.py:DataCollatorForCausalLM` — plain next-token-LM
  collator (pad to batch max, labels −100 at pad).
- [changed] `training/train_perceiver_denoise.py` — new `objective_variant`
  `causal_lm` + `--backbone_model`/`--concept_block`/`--concept_io_mode`/`--lora_*`
  args; backbone branch for model build, collator, W&B identity
  (`backbone_concept` family, concept-arm/control-arm tags); default path
  byte-identical when `backbone_model` unset.
- [changed] `scripts/train_perceiver_denoise_multigpu.sh` — `BACKBONE_ARGS`
  (gated on `BACKBONE_MODEL`), `GRADIENT_CHECKPOINTING` knob (was hardcoded
  False), `DATASETS_TOK_DIR` overridable (tokenizer-switch cache isolation).
- [added] `scripts/launch_e10.sh` — E10 protocol wrapper (concept arm default,
  `CONCEPT_NUM=0` control arm; Gemma-tokenized `smollm3_inspired_2k_e05` mix into
  its own `datasets_tok_gemma` tree).
- [added] `analysis/run_e10_stage0.py` — Stage-0 go/no-go: full-attention vs
  blockwise-truncated CE gap G by position bucket at seq 2048/8192.
- [changed] `scripts/pretokenize_mix.py` — `--objective causal_lm` choice.
- [added] `tests/test_backbone_concept_lm.py` — 14 tests on a tiny random
  Gemma3 config (no hub): zero-init equivalence (blocks 0–1 exact vs
  single windowed forward + deliberate divergence beyond), padding/ragged blocks,
  loss==per-position mean, gradient reach (gate/LoRA at init; z0/write with open
  gates), block causality (no future leak), read-effect, ablation contract,
  encode shape, control-arm guards, save/load roundtrip, collator. Full suite
  242 passed / 9 skipped.
- [added] dependency `peft` 0.19.1 (`pyproject.toml`, `uv.lock`).
- [docs] specs E10 (+plan), E11/E12 (design-only, queued); agenda Current focus
  updated (E10 is the next run; E08 composes on top later; E09 folded into E10).

**Known deviations (recorded in the spec):** Gemma tokenizer (262K vocab)
replaces SmolLM2 ⇒ CE not comparable with E01–E09; backbone-native 1152-dim
token embeddings (the tiny-token-embedding asymmetry applies to the write-op
economics, not the frozen embedding table).

---

## [2026-07-07] - Tier-1 eval data-protocol upgrade: held-out, 2K, length-stratified, seeded

**Why:** a review of the concept-health measures found the metric *design* sound
(geometry / ΔCE-usage / faithfulness are deliberately orthogonal) but the *data
protocol* feeding them flawed: `run_concept_analysis.py` streamed the first ~320
docs of the **train** split (train-contaminated — training's holdout is a seeded
split of the same data), truncated everything to a single 512-token length (so
seq-2048 windowed E05 checkpoints were measured at a quarter of their trained
length and the L3 compression curve collapsed to one bucket), used an unseeded
`randperm` shuffle (with ~1 identity fixed point per batch, diluting Δshuffle),
judged hard Δ gates on point estimates, and silently fell back to the ModernBERT
tokenizer on load failure.

**What changed:**
- [changed] `analysis/run_concept_analysis.py` — new `--eval_source
  {holdout,pretokenized,stream}` (default `holdout` reproduces the training
  eval split via `_select_train_eval_splits`; `pretokenized` consumes a
  pretokenize-mix manifest's eval split; legacy `stream` kept behind a loud
  contamination warning); default seq **2048** with length-stratified batches
  (`--length_buckets`, per-bucket geometry + ΔCE in report/JSON); `--seed`
  seeds everything; ablation deltas reported ± per-batch std; recommendation
  verdict re-keyed on within-sample RankMe with C-scaled thresholds (was: the
  demoted slot-mean rank); tokenizer fallback removed (fails loudly,
  `--tokenizer_name` to override); JSON carries `data_protocol_version`.
- [changed] `nn/concept_encoder_perceiver.py` — `concept_ablation_ce` shuffle is
  now a random cyclic shift (guaranteed derangement, consistent with the
  specificity eval's `roll(1)`).
- [changed] `analysis/concept_analysis.py` — within-sample RankMe now also
  reports a **centered** variant to disambiguate shared-offset anisotropy
  (raw low / centered high) from genuine collapse (both low).
- [added] `tests/test_run_concept_analysis_protocol.py` — bucket parsing,
  std/per-bucket aggregation, derangement guarantee, centered-vs-raw RankMe.
- [docs] `docs/engineering_specs/concept_information_eval_upgrade.md` (dated
  section), `.cursor/skills/experiment-evaluate/SKILL.md` (Tier-1 commands +
  fixed stale doc pointer), dated "not comparable" notes in
  `master_experiment_log.md` and the E02-long / E05-attempt-3 / E05-Muon run
  reports.

**Impact:** pre-2026-07-07 Tier-1 numbers (RankMe, recon-contract Δzero/Δshuffle,
round-trip, compression curve) are internally comparable but NOT comparable with
post-upgrade numbers; recompute planned for E02-long and the E05 variants.
Training-time W&B `concept_ablation/*` (real holdout) and STS-B/SICK/PAWS/GLUE
are unaffected. Note: the derangement change also shifts training-time Δshuffle
logging slightly (removes the fixed-point dilution).

---

## [2026-06-30] - Eval-script fixes: wandb tag truncation + SmolLM2 pad_token

**Why:** the E05 attempt 3 eval pipeline (`eval-runner`) aborted at `wandb.init()`
with a 74-char tag built from the checkpoint path. Two latent bugs surfaced
together; both are pre-existing and would have blocked any SmolLM2-based
checkpoint eval, not just E05.

**Changes:**
- `evaluation/wandb_identity.py` — `_safe_tag_value` truncated the *value* to
  64 chars but callers prepended `prefix:`, so `tokenizer:<value>` could be
  up to 75 chars (wandb rejects any tag > 64). New `_safe_prefixed_tag(prefix,
  value)` reserves room for the prefix+colon and truncates the value so the
  total is always ≤ 64. New `resolve_tokenizer_name_for_tag` prefers
  `model.config.tokenizer_name` (the canonical HF id stored at training time)
  when the CLI arg is a local path — so tags read
  `tokenizer:huggingfacetb-smollm2-135m` instead of a truncated checkpoint dir.
- `evaluation/evaluate_on_benchmark.py`, `evaluation/evaluate_model_on_glue.py`
  — SmolLM2's tokenizer ships without a `pad_token`; `AutoTokenizer.from_pretrained`
  doesn't honor the model config's `pad_token_id`. All batch-encoding eval
  entrypoints now set `pad_token = eos_token` right after load. STS-B / SICK /
  PAWS / GLUE would otherwise crash with "Asking to pad but the tokenizer does
  not have a padding token".
- `tests/test_wandb_lineage.py` — 7 regression tests covering long-path
  truncation, hub-id-vs-path disambiguation, and the fallback chain.

**Impact:** eval pipeline runs end-to-end on SmolLM2 checkpoints. Commits
`730e607` (tag fix) + `70e1fd2` (pad_token fix).

---

## [2026-06-28] - Post-hoc compute audit (GPU-h, energy, tokens) + W&B compute panel

**Why:** Comparing runs on compute spent — especially within a `wandb_group`
(same experiment, varying data mix / optimization / hyperparameters) — needed
GPU-hours, total energy, and training-token numbers that W&B does not log as
scalars and HF Trainer does not provide (`train/total_flos` is 0 for the custom
`ConceptEncoder`; `include_num_input_tokens_seen` is off and would add a
per-micro-step DDP sync + startup dataloader enumeration). The data already
lives in W&B system metrics (`system/gpu.{i}.powerWatts` ~7.5 s cadence,
`_runtime`, config knobs), so a post-hoc audit covers past and future runs with
no training-loop change and no throughput tax.

**Impact:**
- New `analysis/run_compute_audit.py` — reads W&B via `run.history(stream='system',
  samples=1e6)` (full-res), integrates per-GPU power trapezoidally with real `dt`
  (gap-splitting >60 s) into `compute/energy_kwh`; computes `compute/gpu_hours`
  (`runtime × world_size / 3600`), `compute/max_tokens` (`global_step × grad_accum
  × pbs × world_size × max_seq_length`), a flagged `compute/loss_tokens_est`
  (per-family loss fraction; run-name fallback for older runs without
  `model_family`), and four derived ratios. Writes `compute/*` back into each
  finished run's W&B summary (deferred for running runs) and emits a CSV +
  matplotlib comparison chart + per-run JSON to `Cache/Evaluation_reports/compute_audit/`.
  Structural gates hard-fail (gpu-count mismatch / missing config →
  `compute/audit_state=failed`, no scalars written); plausibility gates
  write-with-flag (avg-power bounds, trapezoid-vs-avg, summary-vs-ts-span).
  `compute/group_for_panel` = `wandb_group` or architecture-prefix, so older runs
  without `wandb_group` still group in the panel.
- New `tests/test_compute_audit.py` — synthetic integrator falsification anchor
  (constant-power and linear-ramp exact-energy, gap-splitting), gate logic, token
  math, per-family loss fraction, running-run write-back deferral, offline FakeRun
  (no network). 24 tests.
- `experiment-evaluate` skill — run-level "Compute audit" preamble before Tier 0
  (W&B-only, no GPU, once per training run) so the audit fires automatically when a
  run is evaluated; script-inventory row + outputs/handoff updated.
- `experiment-track` skill — compute scalars added to "reconstruct run facts",
  the compute-budget judgment factor (prefer audited scalars; note
  `compute/audit_state`), and a `Compute` row in the run-report template.
- `docs/engineering_specs/compute_audit_wandb_panel.md` — frozen engineering spec
  (grill-me decisions, target design, W&B panel spec the user builds once, validation).

**Verified:** Dry-run + live audit on 5 runs (`concept_ar_prefix_*` E02/E05,
`concept_ar_*` E01, `perceiver_denoise_*`); `compute/*` scalars persisted to the 4
finished runs' W&B summaries (read back confirmed); numbers cross-checked (run2
290.7 GPU-h, 61.4 kWh ≈ 4×210 W×261,630 s/3.6e6; 24.5 B max-tokens). Added
`compute/max_tokens_b` (tokens in billions) so the grouped "compute profile"
panel can show GPU-hours / energy / tokens on one linear axis (raw tokens ~1e9
dominate); these are **stable absolute values** (comparable across past and future
runs — cohort-relative `%` was rejected because a future heavier run would rescale
everything), with a `_profile.png` chart mirroring the panel. Full pytest suite:
198 passed, 9 skipped. The running E05 run is `running-partial` (write-back
deferred — re-run after it finishes).

**After pull:** the W&B compute panel is built once manually in the UI from the
spec (bar charts on `compute/gpu_hours` / `compute/energy_kwh` / `compute/max_tokens`
+ a table panel, grouped by `compute/group_for_panel`); thereafter it auto-populates
for every audited run. No training-loop or model changes.

**Related:** `docs/engineering_specs/compute_audit_wandb_panel.md`,
`docs/1_Strategy_and_Plans/agenda.md` -> instrumentation / compute comparability.

## [2026-06-27] - Robust pretokenize for huge docs; pretokenized-as-standard data path

**Why:** The live mix loader (`load_dataset`) cannot cap huge recursive sources — DCLM
(27,838 `.jsonl.zst`) downloaded for ~190h, and a gigantic DCLM web doc killed a `num_proc`
tokenize worker (opaque "subprocess abruptly died"). Tokenization must be separated from
training so the long-context mix (DCLM, FinePDFs) is tractable and reusable across the E05
1-ep/5-ep arms and future phases (SFT, SFT+reasoning).

**Impact:**
- `data/dataset_preprocess.py` — `_make_tokenize_fn` gains an opt-in `max_chars` param that
  pre-truncates raw text BEFORE the Fast tokenizer scans it (lossless for the kept
  `max_seq_length` tokens; default `None` = backward-compatible).
- `scripts/pretokenize_mix.py` — passes `PRETOKENIZE_MAX_CHARS` (default 100k) and adds a
  `num_proc=1` fallback so a dead worker surfaces the real error instead of the generic
  multiprocessing message.
- `docs/experiments_specs/done_failed/E05_windowed_decoder_concept_memory.md` — switches the launch
  workflow to pretokenize → manifest → train (`PRETOKENIZED_MANIFEST`); live
  `DATASET_MIX_RECIPE` kept only as a small-dataset fallback. Documents the same spine as the
  standard data path for future phases (objective-agnostic manifest + one tokenize mode + one
  collator per phase). Records the staged 1ep/5ep proving plan, calibrated batch (8×2,
  effective 48), LR 1e-4 / warmup 1500.

**Verified:** DCLM tokenized cleanly (1.495M docs, ~11.5 min, no crash); the full e05 mix
pretokenized (7 sources, 4.93M train rows); E05 1-epoch training launched from the manifest
and passed the divergence kill-gate (step ~200: loss 14.28, grad_norm 3.4 — vs the 2026-06-26
divergence at grad_norm 500k).

**After pull:** no action for existing runs (defaults unchanged). For mix training, prefer
`scripts/pretokenize_mix.py` → `PRETOKENIZED_MANIFEST` over live `DATASET_MIX_RECIPE` for any
source with `file_glob`/`recursive`/`max_shards` (DCLM, FinePDFs, …).

## [2026-06-20] - Fix W&B MCP auth (hosted bridge)

**Why:** Local `wandb-mcp-server` pulls `wandb>=0.27.1`, whose Public API path goes through
`wandb-core` and returned `relogin required` for the project API key (while `wandb` 0.23.x /
0.27.0 still worked).

**Impact:**
- `.cursor/scripts/wandb-mcp.sh` — bridge Cursor stdio to hosted `mcp.withwandb.com` via
  `mcp-remote` + Bearer token from `.env`.
- `.cursor/mcp.json` — `bash` launcher + `envFile: ${workspaceFolder}/.env`.
- `verification/test_wandb_mcp.py` — smoke test for hosted MCP auth.
- `.cursor/skills/wandb-review/SKILL.md`, `.env.example` — updated troubleshooting.

**After pull:** run `uv run python verification/test_wandb_mcp.py`, then restart Cursor
(Tools and MCP → reload wandb server).


**Why:**
- E05 keeps the AR decoder (a good generator) but restricts its self-attention to the last K tokens,
  making the 128 concepts the ONLY carrier of cross-window context — the "scalpel" test of
  concepts-as-long-range-memory that a plain decoder swap (E04) cannot give. Scoped to **seq-len 2K**
  on a **dataset mix** per the 2026-06-17/18 discussion. Foundation only — not yet launched (gated behind E04).

**Impact:**
- **`nn/concept_encoder.py`** — new backward-compatible config `decoder_context_window: Optional[int] = None`
  (None = full causal, all prior checkpoints unchanged).
- **`nn/concept_encoder_perceiver.py`** — `build_sliding_window_causal_mask()` + `ConceptCausalDecoderStack`
  builds/caches the `[T,T]` window-causal mask and passes it to `ConceptCausalDecoderLayer._self_attention`,
  which uses `is_causal=(mask is None)` (keeps the flash path when no window). `concept_ablation_ce(...,
  window_k=K)` adds beyond/within-window deltas (`delta_{zero,shuffle}_beyond_window`) — the E05 long-range
  memory gate. **Note:** stacked window layers reach ≈ `L·(K−1)` back (depth grows the receptive field).
- **`data/dataset_preprocess.py`** — `load_and_preprocess_dataset_mix()` + `DATASET_MIXES["long_2k_base_v1"]`
  (FinePDFs-100BT 0.50 / FineWeb-Edu sample-10BT 0.30 / FineMath-3+ 0.20), weighted `interleave_datasets`;
  tokenize fn refactored to module-level `_make_tokenize_fn` (shared with the single-dataset path). No packing.
- **`training/train_perceiver_denoise.py`** — `--decoder_context_window`, `--dataset_mix`; trainer logs
  beyond-window ablation for the windowed arm. **`analysis/run_concept_analysis.py`** — `--ablation_window_k`
  for the offline windowed-vs-control A/B + a beyond-window report block. **launcher** — `DECODER_CONTEXT_WINDOW`,
  `DATASET_MIX` knobs (passed only when set; default behaviour unchanged).
- **Tests:** `tests/test_e05_windowed_decoder.py` (7, green); end-to-end MPS smoke green; full suite 140 passed
  (4 pre-existing `test_wandb_identity` failures from the E04 job_type rename — unrelated).

## [2026-06-18] - E04 parallel decoder: linear Perceiver-IO + data-contract fix + W&B clarity

**Why:**
- E04 swaps the causal-AR decoder for the parallel `perceiver_posonly` (Perceiver-IO) decoder, matched
  to the E03 anchor-OFF control. Tracing the path surfaced two blockers and a usability gap.

**Impact:**
- **`nn/concept_encoder_perceiver.py` — `PerceiverDecoderLayer` is now linear Perceiver-IO.** Removed the
  O(N²) self-attention over the N output position queries outright (no compat flag): it violated the
  project's O(C·N) bottleneck invariant and the long-context vision. Layers now cross-attend the C
  concepts + FFN only; output positions are conditionally independent given concepts (standard
  non-autoregressive decode). Also makes `AnchorDistillHead` consistent with its own "no self-attn" docstring.
- **`training/train_perceiver_denoise.py` — data-contract fix (`resolve_append_eos_token_id`).** The
  perceiver reconstruction path now appends EOS and stays variable-length (padding=False), like causal_ar.
  Previously it took the `padding="max_length"` path, and `DataCollatorForTSDAE` (which rebuilds the mask
  from row length) marked all pad positions real → the encoder attended the eos/pad tail and the decoder
  was trained to predict `<eos>` on hundreds of pad positions (a concept-free shortcut), on a *different*
  data contract than the E03 baseline. Now byte-identical to the control.
- **`training/utils_training.py` — W&B clarity.** Runs carry legible `decoder:parallel|autoregressive` and
  `task:reconstruction|generation` tags and scannable `job_type`s (`train_parallel_reconstruction`,
  `train_ar_generation_prefix_suffix`, …); parallel-recon defaults to experiment `E04`. The
  `checkpoint_family` eval-routing key is unchanged.
- **Tests:** `tests/test_perceiver_denoise.py` adds linear-decoder, EOS-append, and W&B-tag guards;
  existing collator/anchor/AR suites still green (45 tests). NOTE: dropping output self-attn changes the
  perceiver decoder state dict — old `perceiver_denoise` checkpoints with `self_attn` weights are no longer
  load-compatible (intentional; the parallel family is being retrained fresh for E04).

## [2026-06-16] - L1/L3 generation & compression faithfulness eval

**Why:**
- The eval protocol's L1 (generation faithfulness) and L3 (compression) tiers had no implementation:
  we measured whether the decoder *uses* concepts (ΔCE) but not whether the input can be *recovered
  from* the concepts, nor how recovery degrades with compression ratio.

**Impact (research eval-foundation; read-only on checkpoints, no training changes):**
- New `analysis/concept_generation_eval.py`: round-trip token recovery (teacher-forced accuracy +
  free-running exact-match / token-F1), reconstruction-vs-compression-ratio curve (bucketed by
  `⌈seq_len/C⌉`), and latent specificity (matched vs row-shuffled concepts → acc-drop + symmetric-KL).
  Reuses the model's exact teacher-forcing convention (`encode_concepts`/`_shift_right`/`decode_logits`).
- Wired into `analysis/run_concept_analysis.py` behind `--generation_eval` (default on for `concept_ar`)
  + `--free_running_examples`; prints an "L1/L3 — Generation & compression faithfulness" section and
  adds `generation_faithfulness` to the JSON report.
- Tests: `tests/test_concept_generation_eval.py` (token_f1, recovery ranges, compression bucketing,
  specificity).
- Docs: implementation pass-2 section in `engineering_specs/concept_information_eval_upgrade.md`;
  tier statuses updated in `3_Evaluations_and_Baselines/evaluation_protocol.md`. L2 SentEval/MTEB
  explicitly deferred to a remote slice (heavy deps, needs GPU).

## [2026-06-15] - Concept-information eval upgrade (probe + baselines + rank hygiene)

**Why:**
- The eval suite could not answer its own headline question ("do the 128 concepts store
  meaningful information?"): every semantic probe mean-pools the C concepts to one vector before
  scoring, so it is mathematically blind to the de-collapse E03+ chases; STS-B had no floor/ceiling
  anchor; and three different "rank" numbers (batch-avg slot rank, cross-sample RankMe, and a
  non-existent within-sample rank) were used interchangeably. Full-finetune GLUE re-routes around
  the bottleneck and was being read as concept-content evidence.

**Impact (eval-foundation only; read-only on checkpoints, no training changes):**
- **Within-sample concept-set RankMe** added (`analysis/concept_analysis.py`
  `compute_within_sample_concept_rank`) as the PRIMARY de-collapse metric; runner relabels the
  slot-mean rank as secondary and the cross-sample manifold RankMe as embedding-diversity.
- **Trivial-floor STS-B baselines** added to `evaluation/evaluate_on_benchmark.py`
  (`--baseline token_embed_mean|teacher_hidden_mean`) so STS-B numbers are interpretable.
- **Attention-pool readout** added to `ConceptEncoderForSentencePairClassification`
  (`pool_mode=mean|attention`, `AttentionPool`) + `--pool_mode` on both eval CLIs — the
  frozen-encoder probe that makes distributed-across-concepts information visible.
- `experiment-evaluate` skill rewritten: rank disambiguation, Tier-2 floors, new Tier 2.5 probe,
  GLUE full-finetune demoted from concept-content evidence.
- Tests: `tests/test_concept_manifold_metrics.py` (within-sample rank), `tests/test_sentence_pair_pool_modes.py`.
- Spec/plan: `docs/3_Evaluations_and_Baselines/concept_information_eval_upgrade.md`.
- Backward-compatible: absent flags reproduce prior numbers; `pool_mode='mean'` is byte-identical.

## [2026-06-14] - Make E03 anchor runs W&B-identifiable

**Why:**
- The live E03 anchor-ON warmup on Odra was launched with `anchor_loss=true` but inherited the E01 W&B group/tag identity, making it hard to separate from the AR reconstruction baseline.

**Impact:**
- Future anchor-enabled concept-AR runs self-label as E03 anchor runs in W&B, and the run checklist now requires verifying group, job type, tags, and `experiment_id` before training.

**What changed:**
- [fixed] `training/utils_training.py`, `training/train_perceiver_denoise.py` - make W&B identity anchor-aware (`E03`, `train_concept_ar_anchor_reconstruction`, `anchor`/`anchor-on` tags) and log anchor config explicitly.
- [updated] `.cursor/skills/experiment-run/SKILL.md`, `docs/experiments_specs/done_success/E03_concept_anchor_decollapse.md`, `docs/experiments_specs/done_success/E03_concept_anchor_decollapse_plan.md` - add W&B preflight guidance and `EXPERIMENT_ID=E03` to E03 launch recipes, including the matched control.
- [added] `tests/test_wandb_identity.py` - regression coverage for E03 anchor W&B identity.

## [2026-06-13] - Standardize W&B identity for shared perceiver/AR training

**Why:**
- E01 (`concept_ar`) and E02 (`concept_ar_prefix`) run through the same shared training entrypoint, but W&B still logged them with the legacy `perceiver_denoise` group and job type. That made model families and objectives hard to separate in the run table.

**Impact:**
- New W&B training runs expose experiment/model/objective identity directly in `group`, `job_type`, tags, and config. E01/E02 retries now group separately by experiment plus architecture while preserving timestamped run ids.

**What changed:**
- [added] `training/utils_training.py` - `WandbRunIdentity` and `build_perceiver_wandb_identity()` derive stable W&B group/job_type/tags/config facets for the shared perceiver/AR entrypoint.
- [updated] `training/train_perceiver_denoise.py` - uses the identity helper for W&B metadata; logs `experiment_id`, `model_family`, `objective_family`, `architecture_id`, `checkpoint_family`, and `pretraining_objective`; removes misleading `perceiver-denoise` tags from AR runs.
- [added] `tests/test_wandb_identity.py` - regression tests for legacy perceiver denoise, E01, E02, and explicit experiment-id overrides.
- [updated] `.cursor/skills/wandb-review/SKILL.md`, `docs/1_Strategy_and_Plans/training_eval_matrix.md` - document the W&B grouping contract and maintained `concept_ar` family.

## [2026-06-13] — E02 warm-up follow-ups: deterministic data split, single DDP run_id, early-suffix ablation + live effective-rank, linear-probe eval

**Why:**
- Full evaluation of the E02 0.3-epoch warm-up (`concept_ar_prefix_H768L6C128D4_20260612_094555`) was promising (zero-shot STS-B **0.683**, beats prior 0.607) but surfaced several issues before scaling to a full run:
  - The no-`seed` `train_test_split` reshuffled the holdout every launch, so the tokenization `.map()` cache never hit (the warm-up re-tokenized all 9.57M FineWeb-Edu rows, ~1.5–2 h) and each DDP rank built a *different* train/eval split.
  - `run_identifier` was computed from `datetime.now()` inside `main()`, so DDP ranks straddling a second boundary forked into two output dirs (`…094555`/`…094600`) with duplicated checkpoints and "Could not locate the best model" warnings.
  - The averaged suffix-CE concept-ablation Δ is diluted by teacher-forced AR self-context (late positions predictable without concepts), under-measuring concept usage; effective rank (collapse gate) was only computed offline.
  - Supervised sentence-pair eval (`concept_ar`) was near chance across SICK/PAWS/MRPC despite strong zero-shot STS-B — it full-fine-tunes the lightly-pretrained encoder at LR 1e-5 on tiny datasets, destroying the pretrained geometry.
  - Eval run names labelled the encoder-only sub-model as e.g. `73M`, implying the checkpoint is that small (full model is 161.6M).

**Impact:**
- Full-corpus runs reuse the tokenization cache (no re-tokenize per launch) and all DDP ranks share one split and one `run_id`/output dir. The full E02 run logs sharper concept-usage signals (early-suffix Δ) and live concept geometry (effective rank) each eval. A robust linear-probe path is available for trustworthy supervised concept-quality measurement.

**What changed:**
- [fixed] `data/dataset_preprocess.py` — `_select_train_eval_splits`/`load_and_preprocess_text_dataset` take a `split_seed` (default 42) passed to `train_test_split(seed=...)`; `training/train_perceiver_denoise.py` passes `training_args.seed`. Deterministic split → reusable tokenization cache and rank-consistent splits.
- [fixed] `training/utils_training.py` — added `broadcast_object()` (rank-0 broadcast via `broadcast_object_list`, no-op when not distributed); `train_perceiver_denoise.py` broadcasts `run_identifier` so all ranks share one output dir/W&B run.
- [added] `nn/concept_encoder_perceiver.py` — `concept_ablation_ce()` now also returns early-position metrics (`ce_intact_early`, `delta_zero_early`, `delta_shuffle_early`, default first `early_k=16` suffix tokens) via new `_teacher_forced_ce_early`.
- [added] `training/train_perceiver_denoise.py` — `PerceiverDenoiseTrainer` logs `concept_geometry/effective_rank(_normalized)` each eval (SVD nuclear/spectral norm of the mean concept matrix, matching `analysis/concept_analysis`).
- [added] `evaluation/evaluate_on_benchmark.py`, `evaluation/evaluate_model_on_glue.py`, `scripts/evaluate_concept_encoder_glue.sh` — `--freeze_encoder` (linear probe; `FREEZE_ENCODER=1` for the GLUE launcher) freezes the encoder and trains only the task head; eval run/report names mark encoder-only models with a `-enc` suffix.

## [2026-06-11] — Fix double-shift in AR teacher-forced CE (skip-one objective bug)

**Why:**
- `ConceptEncoderForConditionalLM` builds decoder inputs with `_shift_right` (`[bos, x0..x_{N-2}]`, T5 convention: `logits[t]` predicts `x_t`) **and** the loss helper shifted again (GPT convention: `logits[:, :-1]` vs `labels[:, 1:]`). Net effect: every target `x_t` was predicted from context ending at `x_{t-2}` — the decoder never saw the immediately preceding token of its target. This trained a harder "skip-one" objective, inflated all CE numbers, explains the at-chance no-concept floor in the E01 warm-up (a pure next-next-token LM is far weaker), and made the greedy generation loop (single-shift convention) inconsistent with training. The E02 plan even listed this exact risk ("loss shift is off by one for suffix generation").

**Impact:**
- All `concept_ar` losses (training CE, eval CE, concept-ablation CE, `ce_intact_wd`) now measure true next-token teacher forcing; generation and training conventions agree. CE values are not comparable with the buggy warm-up / first relaunch numbers. E01 was relaunched from scratch on the fixed code; E02 inherits the fix before its first run.

**What changed:**
- [fixed] `nn/concept_encoder_perceiver.py` — `_next_token_ce` → `_teacher_forced_ce`: plain `CE(logits, labels)` with `ignore_index=-100`, no second shift (decoder inputs are already shift-right-ed). All call sites updated (forward loss + concept ablation, reconstruction and prefix/suffix paths).
- [added] `tests/test_concept_ar_decoder.py::test_loss_is_single_shift_teacher_forcing` — contract regression test (reconstruction + prefix/suffix), fails on the old double-shift code.

## [2026-06-11] — E01 eval-protocol fixes: matched word-dropout CE, deterministic eval corruption, pad=eos analysis labels

**Why:**
- The E01 warm-up run (`concept_ar_H768L6C128D4_20260607_172931`) showed eval CE *rising* (6.82 → 9.0) while train CE fell (10.2 → 3.1) on a single data pass — impossible as overfitting, so a train/eval protocol mismatch. Diagnosis: training applies decoder word-dropout p=0.4 while eval scores with clean decoder inputs; the decoder specializes to the blanked-input distribution and the clean condition becomes out-of-distribution (supported by ce_zero ≈ ln(vocab): the decoder learned no pure-LM use of its left context). Two further eval-trust issues from code review: TSDAE deletion is resampled every eval call (noisy `eval_loss`, lucky best-checkpoint selection), and `run_concept_analysis.py` masked labels by token id — with SmolLM2 pad=eos that silently dropped every real eos target.

**Impact:**
- E01/E02 eval numbers become trustworthy: eval CE is now also measured under the train-matched word-dropout condition (`ce_intact_wd`, `gap_clean_vs_wd` — a large gap flags the OOD mismatch directly), held-out corruption is deterministic so `eval_loss` is comparable across evaluations and runs, and offline concept-analysis CE agrees with the training-eval label contract for pad=eos tokenizers.

**What changed:**
- [updated] `nn/concept_encoder_perceiver.py` — `ConceptCausalDecoderStack.embed()` honors an explicitly passed `word_dropout_p` regardless of train/eval mode (callers still gate the training default); `concept_ablation_ce()` additionally returns `ce_intact_wd` (intact concepts, train-matched word-dropout) and `gap_clean_vs_wd` when the config has `decoder_word_dropout > 0`.
- [updated] `data/data_collators.py` — `DataCollatorForTSDAE` and `DataCollatorForPrefixGeneration` accept `seed`; when set, deletion masks / prefix-suffix split points are a pure function of (seed, batch content) for reproducible eval corruption.
- [updated] `training/train_perceiver_denoise.py` — trainer takes a separate seeded `eval_data_collator` (swapped in via `get_eval_dataloader`); concept-ablation aggregation passes through whatever metric keys the model returns.
- [fixed] `analysis/run_concept_analysis.py` — ablation labels now mask padding positionally via `attention_mask` instead of by `pad_token_id` (pad=eos safe); prints the matched-word-dropout CE and the clean-vs-wd gap; documents that offline ablation encodes the full clean sequence (absolute CE not comparable with training eval).
- [added] tests: seeded-collator determinism, unseeded resampling, pad=eos TSDAE label/visibility contract (`tests/test_tsdae_collator.py`); eval-mode forced word-dropout, `ce_intact_wd` reporting (`tests/test_concept_ar_decoder.py`).

**Related:** `docs/experiments_specs/done_failed/E01_concept_ar_decoder.md` (rerun uses these fixes), E01 warm-up review (eval CE divergence diagnosis)

## [2026-06-14] - Make E03 anchor runs W&B-identifiable

**Why:**
- The live E03 anchor-ON warmup on Odra was launched with `anchor_loss=true` but inherited the E01 W&B group/tag identity, making it hard to separate from the AR reconstruction baseline.

**Impact:**
- Future anchor-enabled concept-AR runs self-label as E03 anchor runs in W&B, and the run checklist now requires verifying group, job type, tags, and `experiment_id` before training.

**What changed:**
- [fixed] `training/utils_training.py`, `training/train_perceiver_denoise.py` - make W&B identity anchor-aware (`E03`, `train_concept_ar_anchor_reconstruction`, `anchor`/`anchor-on` tags) and log anchor config explicitly.
- [updated] `.cursor/skills/experiment-run/SKILL.md`, `docs/experiments/E03_concept_anchor_decollapse.md`, `docs/experiments/E03_concept_anchor_decollapse_plan.md` - add W&B preflight guidance and `EXPERIMENT_ID=E03` to E03 launch recipes, including the matched control.
- [added] `tests/test_wandb_identity.py` - regression coverage for E03 anchor W&B identity.

## [2026-06-13] - Standardize W&B identity for shared perceiver/AR training

**Why:**
- E01 (`concept_ar`) and E02 (`concept_ar_prefix`) run through the same shared training entrypoint, but W&B still logged them with the legacy `perceiver_denoise` group and job type. That made model families and objectives hard to separate in the run table.

**Impact:**
- New W&B training runs expose experiment/model/objective identity directly in `group`, `job_type`, tags, and config. E01/E02 retries now group separately by experiment plus architecture while preserving timestamped run ids.

**What changed:**
- [added] `training/utils_training.py` - `WandbRunIdentity` and `build_perceiver_wandb_identity()` derive stable W&B group/job_type/tags/config facets for the shared perceiver/AR entrypoint.
- [updated] `training/train_perceiver_denoise.py` - uses the identity helper for W&B metadata; logs `experiment_id`, `model_family`, `objective_family`, `architecture_id`, `checkpoint_family`, and `pretraining_objective`; removes misleading `perceiver-denoise` tags from AR runs.
- [added] `tests/test_wandb_identity.py` - regression tests for legacy perceiver denoise, E01, E02, and explicit experiment-id overrides.
- [updated] `.cursor/skills/wandb-review/SKILL.md`, `docs/1_Strategy_and_Plans/training_eval_matrix.md` - document the W&B grouping contract and maintained `concept_ar` family.

## [2026-06-13] — E02 warm-up follow-ups: deterministic data split, single DDP run_id, early-suffix ablation + live effective-rank, linear-probe eval

**Why:**
- Full evaluation of the E02 0.3-epoch warm-up (`concept_ar_prefix_H768L6C128D4_20260612_094555`) was promising (zero-shot STS-B **0.683**, beats prior 0.607) but surfaced several issues before scaling to a full run:
  - The no-`seed` `train_test_split` reshuffled the holdout every launch, so the tokenization `.map()` cache never hit (the warm-up re-tokenized all 9.57M FineWeb-Edu rows, ~1.5–2 h) and each DDP rank built a *different* train/eval split.
  - `run_identifier` was computed from `datetime.now()` inside `main()`, so DDP ranks straddling a second boundary forked into two output dirs (`…094555`/`…094600`) with duplicated checkpoints and "Could not locate the best model" warnings.
  - The averaged suffix-CE concept-ablation Δ is diluted by teacher-forced AR self-context (late positions predictable without concepts), under-measuring concept usage; effective rank (collapse gate) was only computed offline.
  - Supervised sentence-pair eval (`concept_ar`) was near chance across SICK/PAWS/MRPC despite strong zero-shot STS-B — it full-fine-tunes the lightly-pretrained encoder at LR 1e-5 on tiny datasets, destroying the pretrained geometry.
  - Eval run names labelled the encoder-only sub-model as e.g. `73M`, implying the checkpoint is that small (full model is 161.6M).

**Impact:**
- Full-corpus runs reuse the tokenization cache (no re-tokenize per launch) and all DDP ranks share one split and one `run_id`/output dir. The full E02 run logs sharper concept-usage signals (early-suffix Δ) and live concept geometry (effective rank) each eval. A robust linear-probe path is available for trustworthy supervised concept-quality measurement.

**What changed:**
- [fixed] `data/dataset_preprocess.py` — `_select_train_eval_splits`/`load_and_preprocess_text_dataset` take a `split_seed` (default 42) passed to `train_test_split(seed=...)`; `training/train_perceiver_denoise.py` passes `training_args.seed`. Deterministic split → reusable tokenization cache and rank-consistent splits.
- [fixed] `training/utils_training.py` — added `broadcast_object()` (rank-0 broadcast via `broadcast_object_list`, no-op when not distributed); `train_perceiver_denoise.py` broadcasts `run_identifier` so all ranks share one output dir/W&B run.
- [added] `nn/concept_encoder_perceiver.py` — `concept_ablation_ce()` now also returns early-position metrics (`ce_intact_early`, `delta_zero_early`, `delta_shuffle_early`, default first `early_k=16` suffix tokens) via new `_teacher_forced_ce_early`.
- [added] `training/train_perceiver_denoise.py` — `PerceiverDenoiseTrainer` logs `concept_geometry/effective_rank(_normalized)` each eval (SVD nuclear/spectral norm of the mean concept matrix, matching `analysis/concept_analysis`).
- [added] `evaluation/evaluate_on_benchmark.py`, `evaluation/evaluate_model_on_glue.py`, `scripts/evaluate_concept_encoder_glue.sh` — `--freeze_encoder` (linear probe; `FREEZE_ENCODER=1` for the GLUE launcher) freezes the encoder and trains only the task head; eval run/report names mark encoder-only models with a `-enc` suffix.

## [2026-06-11] — Fix double-shift in AR teacher-forced CE (skip-one objective bug)

**Why:**
- `ConceptEncoderForConditionalLM` builds decoder inputs with `_shift_right` (`[bos, x0..x_{N-2}]`, T5 convention: `logits[t]` predicts `x_t`) **and** the loss helper shifted again (GPT convention: `logits[:, :-1]` vs `labels[:, 1:]`). Net effect: every target `x_t` was predicted from context ending at `x_{t-2}` — the decoder never saw the immediately preceding token of its target. This trained a harder "skip-one" objective, inflated all CE numbers, explains the at-chance no-concept floor in the E01 warm-up (a pure next-next-token LM is far weaker), and made the greedy generation loop (single-shift convention) inconsistent with training. The E02 plan even listed this exact risk ("loss shift is off by one for suffix generation").

**Impact:**
- All `concept_ar` losses (training CE, eval CE, concept-ablation CE, `ce_intact_wd`) now measure true next-token teacher forcing; generation and training conventions agree. CE values are not comparable with the buggy warm-up / first relaunch numbers. E01 was relaunched from scratch on the fixed code; E02 inherits the fix before its first run.

**What changed:**
- [fixed] `nn/concept_encoder_perceiver.py` — `_next_token_ce` → `_teacher_forced_ce`: plain `CE(logits, labels)` with `ignore_index=-100`, no second shift (decoder inputs are already shift-right-ed). All call sites updated (forward loss + concept ablation, reconstruction and prefix/suffix paths).
- [added] `tests/test_concept_ar_decoder.py::test_loss_is_single_shift_teacher_forcing` — contract regression test (reconstruction + prefix/suffix), fails on the old double-shift code.

## [2026-06-11] — E01 eval-protocol fixes: matched word-dropout CE, deterministic eval corruption, pad=eos analysis labels

**Why:**
- The E01 warm-up run (`concept_ar_H768L6C128D4_20260607_172931`) showed eval CE *rising* (6.82 → 9.0) while train CE fell (10.2 → 3.1) on a single data pass — impossible as overfitting, so a train/eval protocol mismatch. Diagnosis: training applies decoder word-dropout p=0.4 while eval scores with clean decoder inputs; the decoder specializes to the blanked-input distribution and the clean condition becomes out-of-distribution (supported by ce_zero ≈ ln(vocab): the decoder learned no pure-LM use of its left context). Two further eval-trust issues from code review: TSDAE deletion is resampled every eval call (noisy `eval_loss`, lucky best-checkpoint selection), and `run_concept_analysis.py` masked labels by token id — with SmolLM2 pad=eos that silently dropped every real eos target.

**Impact:**
- E01/E02 eval numbers become trustworthy: eval CE is now also measured under the train-matched word-dropout condition (`ce_intact_wd`, `gap_clean_vs_wd` — a large gap flags the OOD mismatch directly), held-out corruption is deterministic so `eval_loss` is comparable across evaluations and runs, and offline concept-analysis CE agrees with the training-eval label contract for pad=eos tokenizers.

**What changed:**
- [updated] `nn/concept_encoder_perceiver.py` — `ConceptCausalDecoderStack.embed()` honors an explicitly passed `word_dropout_p` regardless of train/eval mode (callers still gate the training default); `concept_ablation_ce()` additionally returns `ce_intact_wd` (intact concepts, train-matched word-dropout) and `gap_clean_vs_wd` when the config has `decoder_word_dropout > 0`.
- [updated] `data/data_collators.py` — `DataCollatorForTSDAE` and `DataCollatorForPrefixGeneration` accept `seed`; when set, deletion masks / prefix-suffix split points are a pure function of (seed, batch content) for reproducible eval corruption.
- [updated] `training/train_perceiver_denoise.py` — trainer takes a separate seeded `eval_data_collator` (swapped in via `get_eval_dataloader`); concept-ablation aggregation passes through whatever metric keys the model returns.
- [fixed] `analysis/run_concept_analysis.py` — ablation labels now mask padding positionally via `attention_mask` instead of by `pad_token_id` (pad=eos safe); prints the matched-word-dropout CE and the clean-vs-wd gap; documents that offline ablation encodes the full clean sequence (absolute CE not comparable with training eval).
- [added] tests: seeded-collator determinism, unseeded resampling, pad=eos TSDAE label/visibility contract (`tests/test_tsdae_collator.py`); eval-mode forced word-dropout, `ce_intact_wd` reporting (`tests/test_concept_ar_decoder.py`).

**Related:** `docs/experiments/E01_concept_ar_decoder.md` (rerun uses these fixes), E01 warm-up review (eval CE divergence diagnosis)

## [2026-06-06] — Complete the research pipeline: add `implementation-plan`, remove duplicate spec index

**Why:**
- The skill set had a gap between *framing* an experiment (`experiment-design`) and *writing code* (`research-implement`): nothing produced a detailed, repo-rooted implementation plan (which modules to reuse, forward pass with shapes, data, loss, config, snippets) — the research analog of a PRD. Also, the per-experiment `docs/experiments_specs/README.md` carried a manual Index/Status table that duplicated the canonical results ledger (`master_experiment_log.md`) and would drift.

**Impact:**
- The pipeline is now explicit and complete: `research-scout` → `research-explain` → `research-synthesis` → `experiment-design` → `implementation-plan` → `research-implement` → run → `experiment-track`. Canonical homes are unambiguous: intent → specs/plans, results → `master_experiment_log.md`, live memory → `agenda.md`.

**What changed:**
- [added] `.cursor/skills/implementation-plan/SKILL.md` — the bridge skill; writes `docs/experiments_specs/<ID>_plan.md` (reuse map, forward pass with shapes, inputs/data, loss/objective, config + launch, tests, risks, optional code sketches), rooted in real repo classes.
- [added] `docs/experiments_specs/PLAN_TEMPLATE.md` — template for `<ID>_plan.md`.
- [updated] `experiment-design`, `research-implement` (now reads spec **and** `<ID>_plan.md`), `experiment-discipline.mdc` (Roles = full pipeline order), `research-synthesis` (handoff to design/plan), `project-overview.mdc` (compact Research Pipeline map + canonical-homes note), `docs/experiments_specs/README.md` (two-file model, self-indexing, where-things-live), `docs/experiments_specs/TEMPLATE.md` (link to plan).
- [removed] the manual `## Index` table in `docs/experiments_specs/README.md` — `master_experiment_log.md` stays the single results ledger; the experiments folder is self-indexing.

## [2026-06-05] — Experiment-system consolidation: slim agenda, scoped specs, foundation audit

**Why:**
- This is a process change, not a direction change. Experiments had blended together: a 700-line `roadmap.md` read as a committed schedule, an 835-line `active_todos.md` result-diary, 8 tracks (A–H), and a forked `train_*.py` / `nn/concept_encoder_*.py` per idea — which made runs hard to interpret. The goal is smaller, well-defined increments built on the existing foundation. The long-term Vision is unchanged; the direction within it stays open and exploratory.

**Impact:**
- A slim living agenda + per-experiment frozen specs replace the monolith. Experiments become small increments expressed as args/configs over the shared foundation rather than new forks (encouraged by a rule + the `experiment-design` skill). Dead code removed; recursive + diffusion families parked but revivable.

**What changed:**
- [added] `docs/1_Strategy_and_Plans/agenda.md` — slim living agenda (the process, current focus, candidate directions, neutral "what we've explored" learnings). New daily driver.
- [added] `docs/experiments_specs/` — `TEMPLATE.md` (frozen spec format) + `README.md` (lifecycle, ID scheme `E0NN_slug`).
- [added] `.cursor/skills/experiment-design/SKILL.md` — front-half skill: hypothesis → one minimal spec before code.
- [added] `.cursor/rules/experiment-discipline.mdc` — always-applied guardrail: spec-before-code, configs-over-forks, one variable at a time.
- [archived] `roadmap.md` → `docs/5_Archive/roadmap_v5_20260301.md`, `active_todos.md` → `docs/5_Archive/active_todos_v3_20260314.md` (OBSOLETE banners).
- [updated] `project-overview.mdc`, `experiment-track`, `engineering-change-tracking`, `docs-hygiene`, `research-synthesis`, `remote-experiment-evaluator`, `CHANGELOG.md`, `training_eval_matrix.md`, `vision_and_goals.md` — repointed from `roadmap.md`/`active_todos.md` to `agenda.md` + `docs/experiments_specs/`.
- [renamed] `.cursor/skills/pytorch-architecture/` → `.cursor/skills/research-implement/` — rewritten from generic PyTorch guidance into a codebase-grounded implementation skill (module map, encode→reason→decode patterns, configs-over-forks, training entrypoint + bash-launcher mechanics, and a hard reproducibility rule: never delete old code/checkpoints — park instead). It is the implementation half of the spec→code workflow.
- [removed] `nn/concept_encoder_methods.py` (dead stub, `forward`=`pass`), `nn/concept_encoder_sim_matrix.py` (orphan), `training/concept_enc_dec.py` (standalone ModernBERT→GPT-2 summarizer, never used the concept encoder), `training/model_sft.py` (orphan). Cleaned `train_mlm.py` registry (`sim_matrix_mlm`, `concept_mlm`), `run_concept_analysis.py` MODEL_CLASSES, GLUE eval `model_type` choices, and the broken stub test classes in `tests/test_concept_encoder_layer.py`.
- [parked] `parked/` — recursive family (`concept_encoder_recursive*`, `train_recursive_mlm`) and diffusion family (`concept_encoder_diffusion`, `train_diffusion`, `train_prefix_diffusion`) + their tests/scripts; excluded from foundation, registries, and `testpaths`. See `parked/README.md`.

**Git tag:** `pre-consolidation-20260605` (snapshot before this change)
**Related:** `docs/1_Strategy_and_Plans/agenda.md`

## [2026-04-20] — Local Dev Migration: Windows + Poetry → macOS + uv

**Why:**
- Primary dev machine moved from a Windows laptop with RTX 3080 to an Apple Silicon MacBook. Poetry was already swapped for `uv` upstream; the local toolchain, docs, and helper scripts had not caught up.
- Tests refused to collect on a fresh checkout because the project is application-style (no installable package) and pytest had no `pythonpath` configured.

**Impact:**
- Fresh-checkout setup on macOS is now `uv sync` → `uv run pytest tests/ -v` with no manual PYTHONPATH or per-shell tweaks.
- README, the local-environment Cursor rule, and `verification/torch_test.py` reflect the macOS / MPS reality. The remote-servers rule no longer claims poetry is the runtime.
- `scripts/sync_evaluation_reports.sh` gives macOS/Linux a first-class equivalent of the existing PowerShell sync (rsync-based, supports download / upload / two-way / dry-run).
- `~/.ssh/config` now defines `polonez` and `odra` host aliases that downstream scripts already assume; user still needs to push the public key with `ssh-copy-id`.

**What changed:**
- [updated] `pyproject.toml` — added `[tool.pytest.ini_options]` with `pythonpath = ["."]` and `testpaths = ["tests"]` so tests collect without an editable install.
- [updated] `verification/torch_test.py` — also detects Apple MPS and CPU fallback; reports the device and runs a sanity matmul.
- [updated] `README.md` — Setup section uses `uv sync` / `uv run pytest`; project tree comment notes uv instead of poetry.
- [updated] `.cursor/rules/local-environment.mdc` — rewritten for macOS / zsh / uv. Documents `uv add`, `uv add --group dev`, MPS fallback, and that liger-kernel is Linux-only.
- [updated] `.cursor/rules/remote-servers.mdc` — dropped the stale "servers use poetry" runtime block; minor CPU label cleanup.
- [updated] `.cursor/agents/experiment_remote_evaluator.md` — `model: inherit`.
- [added] `.env.example` — template for `HF_TOKEN`, `WANDB_API_KEY`, `HF_HOME`, `PYTORCH_ENABLE_MPS_FALLBACK`.
- [added] `scripts/sync_evaluation_reports.sh` — bash/rsync twin of the existing `.ps1`.
- [added] `.python-version`, `uv.lock` — pin Python 3.12 and lock dependencies for reproducible installs across macOS, Linux, Windows.

## [2026-03-08] — Perceiver V2 Denoising Reset

**Why:**
- The maintained perceiver path was still split across retired MLM-era assumptions: path-based evaluation routing, shallow decoder reuse, legacy `perceiver_mlm` / `perceiver_posonly_mlm` naming, and training wrappers that still advertised abandoned `combined` / `kendall_gal` defaults.
- The research direction is now denoising-first and semantic-first: BiXT encoder, position-only stacked decoder, checkpoint-declared evaluation routes, separate sentence-pair evaluation, and zero-shot STS-B before full fine-tuning sweeps.

**Impact:**
- Perceiver checkpoints now train and evaluate through one canonical denoising stack with a shared decoder between pretraining and `ViaDecoder` downstream evaluation.
- Pair-task evaluation is now contract-driven and separate-encoding by default for new perceiver checkpoints, and benchmark evaluation includes zero-shot STS-B as a first-class gate.
- The old interface names `perceiver_mlm`, `perceiver_posonly_mlm`, `perceiver_decoder_cls`, and the unused `training/train_tsdae.py` path are retired from the maintained training/evaluation surface.

**What changed:**
- [added] `training/train_perceiver_denoise.py` - canonical perceiver denoising entrypoint with `reconstruction` and `reconstruction+contrastive` objective variants.
- [removed] `training/train_tsdae.py` - deleted because it was never trained/evaluated as an independent path; it only duplicated the new denoising entrypoint name and added confusion.
- [changed] `training/train_mlm.py`, [added] `training/train_recursive_mlm.py` - generic MLM training now excludes recursive experiments, which live on their own isolated script.
- [changed] `nn/concept_encoder.py`, `nn/concept_encoder_perceiver.py` - added decoder-depth config, shared stacked position-only decoder, canonical denoising perceiver model, decoder reuse in `ViaDecoder`, and mean pooling for concept-space classifiers.
- [changed] `evaluation/concept_eval_routing.py`, `evaluation/evaluate_model_on_glue.py`, `evaluation/evaluate_on_benchmark.py`, [added] `evaluation/concept_checkpoint_loader.py` - metadata-driven perceiver routing, shared checkpoint loading, and zero-shot STS-B benchmark support.
- [changed] `analysis/run_concept_analysis.py`, `analysis/check_model_health.py` - aligned analysis defaults and recommendations with the new perceiver family and semantic-first gating.
- [removed] `scripts/train_perceiver_mlm.ps1`, `scripts/train_mlm_multigpu_perceiver.sh`, `scripts/test_tsdae_local.ps1` - deleted to avoid leaving misleading legacy wrappers that no longer matched the maintained code path.
- [added] `scripts/train_perceiver_denoise.ps1`, `scripts/train_perceiver_denoise_multigpu.sh`, `scripts/test_perceiver_denoise_local.ps1` - explicit denoising training/test entrypoints with non-legacy names.
- [added] `tests/test_perceiver_denoise.py`, [changed] `tests/test_evaluation_routing.py` - coverage for the denoising config contract, shared decoder stack, sentence-pair cosine path, and perceiver metadata routing.

**Retired on:** `2026-03-08`
**Git tag:** `arch/perceiver-denoise-reset`
**Reason for retirement:** the old perceiver MLM family encoded historical ablation names and evaluator aliases into the active interface, which was causing confusion about what is still a supported research path versus what is only a historical checkpoint/result.
**Related TODO:** internal implementation plan → `Perceiver V2 Training And Eval Reset`

## [2026-03-07] — Prefix Diffusion Evaluation Hardening & V2 Training Path

**Why:**
- Diffusion-family checkpoints were still easy to evaluate incorrectly: pair tasks were concatenated, diffusion/prefix checkpoints could silently fall back to encoder-only weighted pooling, and the checkpoint itself did not declare the only valid downstream route.
- The first prefix diffusion baseline also used the weakest training path: no BiXT requirement, no reduced token embedding default, and random token cuts on short/low-information samples.

**Impact:**
- Diffusion and prefix checkpoints now carry an explicit evaluation contract in `config.json`; pair tasks are routed automatically to separate sentence encoding, and diffusion-family checkpoints without the new metadata now fail loudly instead of being evaluated through a silent legacy fallback.
- Prefix diffusion training now defaults to the stronger v2 path: BiXT-only, reduced token embedding width, sentence-boundary prefix splits, and short-example filtering before training.

**What changed:**
- [added] `evaluation/concept_eval_routing.py` - shared routing contract for concept checkpoint families.
- [changed] `evaluation/evaluate_model_on_glue.py`, `evaluation/evaluate_on_benchmark.py` - automatic metadata-based routing, separate-encoding pair evaluation for diffusion-family checkpoints, and removal of silent legacy diffusion fallback.
- [changed] `nn/concept_encoder.py`, `training/train_diffusion.py`, `training/train_prefix_diffusion.py` - checkpoint metadata contract for evaluation, BiXT-only prefix training, reduced token embedding default, and richer training metadata logging.
- [changed] `data/data_collators.py` - added `sentence_boundary` split strategy for prefix/suffix generation.
- [changed] `scripts/train_prefix_diffusion_multigpu.sh` - aligned the Polonez/Odra launcher with the hardened prefix v2 defaults.
- [added] `tests/test_evaluation_routing.py`
- [changed] `tests/test_data_collators.py` - added coverage for sentence-boundary splitting and invalid split-strategy rejection.

**Git tag:** `arch/prefix-diffusion-v2-hardening`
**Related TODO:** `active_todos.md` → `TODO 13b: Prefix diffusion evaluation hardening + v2 training path` (completed)

## [2026-03-07] — Training Script Logging Unification & Rename

**Motivation:** Each training script carried ~100-200 lines of copy-pasted boilerplate
for directory setup, config logging, and WandB init. Divergent formats made cross-run
comparison unreliable, and every new script required re-copying the same block.

### Refactored — `training/utils_training.py`

Extracted 6 shared functions (`setup_file_logging`, `log_data_config`, `log_loss_config`,
`log_training_config`, `setup_run_dirs`, `init_wandb`) that all training scripts now
call. Each accepts an `extra_fields`/`extra_config` dict for script-specific values.

### Refactored — all training scripts

- `train_mlm.py`, `train_diffusion.py`, `train_prefix_diffusion.py`, `train_tsdae.py`
  replaced inline boilerplate with shared function calls.
- Renamed `mlm_training.py` → `train_mlm.py`; updated all references across 11 files.

### Impact

- **-270 net lines** (314 added in utils, 584 removed from scripts).
- Identical log format and WandB config structure across all runs.
- New training scripts need ~5 function calls instead of ~150 lines of copy-paste.

---

## [2026-03-04] — SODA-style Prefix Generation (Encode Prefix → Generate Suffix)

**Motivation:** Deep analysis ([diffusion_elbo_deep_analysis_20260301.md](docs/4_Research_Notes/diffusion_elbo_deep_analysis_20260301.md))
proved that **self-reconstruction through a concept bottleneck teaches a positional hash
function, not semantic representations.** All self-reconstruction variants collapsed:
MLM (rank 5/128), diffusion L2 (10.1/128), diffusion L6+ELBO (5.74/128), diffusion+VICReg
(5.09/128). Kendall-Gal forced rank to 95% but STS-B crashed (0.341). The SODA principle
(Hudson, CVPR 2024) shows bottleneck diffusion learns semantics only when the decoder
generates DIFFERENT content than the encoder saw. Prefix generation is the text equivalent:
encode the first 30-50% of a document, generate the remaining 50-70% via masked diffusion.
Concepts MUST carry semantic gist because surface tokens don't transfer across segments.

### Added — `nn/concept_encoder_diffusion.py`

- **`PrefixDiffusionDecoder`**: Diffusion decoder with sinusoidal (fixed, non-learnable)
  position embeddings so suffix positions always start at index 0 and generalise to any
  suffix length without retraining. Same `DiffusionDecoderLayer` (AdaLN-Zero +
  cross-attention only) as `ConceptDiffusionDecoder`.
- **`ConceptEncoderForPrefixDiffusion`**: Full model for prefix generation.
  - `forward()`: (1) encode clean prefix → concepts, (2) sample noise t ~ U(t_min, 1),
    (3) mask suffix tokens, (4) decode via concept cross-attention, (5) sparse ELBO-weighted
    CE loss at masked suffix positions.
  - `generate()`: iterative denoising from all-[MASK] suffix, confidence-based unmasking.
  - Supports `--model_name_or_path` for warm-starting encoder from MLM checkpoints.
  - Supports BiXT encoder via `use_bixt=True`.

### Added — `data/data_collators.py`

- **`DataCollatorForPrefixGeneration`**: Splits documents into prefix/suffix:
  - Strips [CLS]/[SEP], splits content at random ratio (default 30-50% prefix),
    wraps prefix as `[CLS] content [SEP]`, suffix as `content [SEP]`.
  - Enforces minimum content lengths per side (default: 5 prefix, 10 suffix).
  - Dynamic padding per batch (prefix and suffix independently).
  - Output: `prefix_input_ids`, `prefix_attention_mask`, `suffix_input_ids`,
    `suffix_attention_mask`, `labels` (with -100 at pad positions).

### Added — `training/train_prefix_diffusion.py`

- Full training script with HF Trainer integration, WandB logging, warm-start support.
- `PrefixDiffusionTrainer` subclass extracts loss from `DiffusionOutput`.
- CLI args: `--prefix_ratio_min`, `--prefix_ratio_max`, `--use_bixt`, `--token_embedding_dim`,
  `--model_name_or_path` (warm-start), concept loss args.

### Added — `scripts/train_prefix_diffusion_multigpu.sh`

- Multi-GPU launch script for Polonez/Odra via accelerate.
- Default config: H512 L6 C128 D2, ELBO=True, t_min=0.3, LR 3e-4, cosine schedule,
  batch 64, grad_accum 2, 20 epochs, no concept losses (clean baseline).

### Added — `tests/test_prefix_diffusion.py`

- 27 tests: forward shapes (9), gradient flow (8), ELBO weighting (3),
  sinusoidal positions (3), end-of-sequence (2), generation (2).

### Added — `tests/test_data_collators.py` (prefix generation tests)

- 12 tests for `DataCollatorForPrefixGeneration`: output keys/shapes, split ratios,
  no information leak, special tokens, labels padding, dynamic padding, minimum lengths.

### Verification

```
pytest tests/test_prefix_diffusion.py -v       → 27 passed
pytest tests/test_data_collators.py -k Prefix -v → 12 passed
```

**Git tag:** `arch/prefix-diffusion-20260304`

---

## [2026-03-02] — Paper-Faithful BiXT Cross-Attention (Shared Similarity Matrix)

**Motivation:** The previous `BiConceptEncoderLayer` used two separate
`nn.MultiheadAttention` modules, computing the similarity matrix twice with 6
projection matrices. The BiXT paper (Hiller et al., NeurIPS 2024, Eq. 2-3)
computes the similarity once and transposes it, using 4 projections (R+V per
side) — saving ~1/3 of cross-attention params and halving the dominant O(C*N)
matmul. At the project's 1M-token target (C=8192, N=1M), this eliminates
terabytes of redundant compute per forward pass.

The rewrite also enables true Dimension Inversion in BiXT mode: tokens stay at
`token_embedding_dim` (e.g. 32) throughout all layers instead of being projected
to `hidden_size` (e.g. 512) before the first layer. The BiXT attention handles
the dimension bridging internally via its R/V projections, yielding a 16x
reduction in persistent token memory for long sequences.

### Changed — `nn/concept_encoder.py`

- **Added `BiXTCrossAttention`**: Custom cross-attention module implementing
  Eq. 2-3 from the BiXT paper. Single similarity matrix `S = R_lat @ R_tok^T`,
  transposed for the reverse direction. Supports `dim_lat != dim_tok` for
  Dimension Inversion. Proper `key_padding_mask` handling via masked_fill.
- **Rewrote `BiConceptEncoderLayer`**: Now uses `BiXTCrossAttention` instead of
  two `nn.MultiheadAttention` modules. Both sides are updated simultaneously
  from pre-update representations (matching paper). Layer ordering: BiXCA →
  optional token FFN → concept self-attention → concept FFN.
- **Added optional token FFN** (`bixt_token_ffn` config flag, default True):
  Gated FFN on the token side after cross-attention, matching the reference
  implementation's `CABlock`. Very cheap at small `dim_tok` (e.g. 32 → 128
  intermediate).
- **`ConceptEncoder` skips `token_projection`** when `use_bixt=True`: Tokens
  stay at `token_embedding_dim` through all layers.
- **Added `bixt_token_ffn` to `ConceptEncoderConfig`**.

### Changed — `training/train_tsdae.py`

- Added `bixt_token_ffn` argument to `ModelArguments`, passed to config and
  logged to wandb.

### Changed — `training/utils_training.py`

- `count_model_params` now counts `bixt_cross_attn` params under
  `cross_attention` component.

### Changed — `analysis/concept_analysis.py`

- Attention hook registration handles both `bixt_cross_attn` (new BiXT layers)
  and `concept_token_attn` (standard layers).

### Breaking — State dict incompatibility

Old BiXT checkpoints (using `concept_token_attn` / `token_concept_attn` param
names) will NOT load into the new `BiConceptEncoderLayer`. No existing trained
BiXT models need migration — all prior experiments used standard
`ConceptEncoderLayer`.

---

## [2026-02-27] — VICReg + t_regs_mst Concept Regularization with Warmup

**Motivation:** The L6 diffusion baseline (step 20k) showed severe concept collapse
(effective rank 5.45/128 = 4.3%). Previous regularization attempts with `combined`
loss failed: Kendall-Gal weighting (Feb 19) destroyed MLM quality, fixed weight 0.1
(Feb 21) failed at both goals. Root cause analysis identified two issues: (1) `combined`
operates across-batch and cannot prevent intra-sample concept collapse, (2) Kendall-Gal
is wrong for secondary constraints. Solution: VICReg (cross-batch dimensional health) +
t_regs_mst (within-sample concept diversity) with fixed small weights and warmup.

### Changed — `nn/loss_manager.py`

- **Added `warmup_steps` to `LossConfig`**: Linear warmup for concept loss weights
  (0 = no warmup). Only applies to fixed weighting; learnable strategies adapt on
  their own.
- **Added warmup to `FixedWeighting`**: Concept loss weights are linearly ramped
  from 0 to their configured value over `warmup_steps`. Task loss weight is always
  full strength. Implementation: `weight *= min(1.0, step / warmup_steps)`.
- **Added `_current_step` tracking to `LossManager`**: Fallback step counter used
  when `step` is not passed to `forward()`. Set by `ConceptLossStepCallback`.
- **Added `ConceptLossStepCallback`**: Duck-typed TrainerCallback that sets
  `model.loss_manager._current_step = state.global_step` on every training step.
  Required for warmup since HF Trainer doesn't pass step through `model.forward()`.
- **Added `t_regs_mst` to `ConceptLossType` literal** (was missing from type hint).

### Changed — Training scripts

- **`training/train_diffusion.py`**: Added `--concept_loss_warmup_steps` CLI arg,
  registered `ConceptLossStepCallback` when warmup > 0, added to WandB config.
- **`training/train_mlm.py`**: Same CLI arg and callback registration.
- **`training/train_tsdae.py`**: Same CLI arg and callback registration.

### Changed — Shell scripts

- **`scripts/train_diffusion_multigpu.sh`**: Default changed from
  `CONCEPT_LOSSES="none"` to `"vicreg t_regs_mst"`, `LOSS_WEIGHT=0.02`,
  `CONCEPT_LOSS_WARMUP_STEPS=2000`. Added `--concept_loss_warmup_steps` to
  accelerate launch command.
- **`scripts/test_diffusion_local.ps1`**: Updated to test with `vicreg t_regs_mst`,
  weight 0.02, and warmup 10 steps.

### Added — Tests

- **`tests/test_loss_manager.py`**: 26 tests covering FixedWeighting warmup
  (8 tests), LossConfig warmup fields (5 tests), LossManager integration with
  VICReg + t_regs_mst (5 tests), VICReg component behavior (2 tests), t_regs_mst
  component behavior (3 tests), ConceptLossStepCallback (3 tests).

### Verification

```
pytest tests/test_loss_manager.py -v  → 26 passed
pytest tests/test_diffusion.py -v     → 10 passed (no regression)
```

---

## [2026-02-26] — ELBO Loss Weighting + L6 Diffusion Config

**Motivation:** Root cause analysis of L2 diffusion run (STS-B 0.138, near-random) identified
missing ELBO loss weighting and low t_min as two of five root causes. MDLM (Sahoo, NeurIPS 2024)
derives that the proper ELBO for masked diffusion is a weighted average of MLM losses with weight
proportional to 1/t. LLaDA (Nie, 2025) uses `loss / p_mask`. The diagnosis proposed a batch-level
approximation (`loss / t.mean()`), but this is mathematically incorrect — it's just a global scaling
that doesn't reweight across noise levels. Implemented correct per-token 1/t weighting instead.
Full analysis: `docs/4_Research_Notes/diffusion_diagnosis_20260226.md`.

### Changed — `nn/concept_encoder_diffusion.py`

- **Added ELBO per-token 1/t loss weighting** in `ConceptEncoderForMaskedDiffusion.forward()`:
  - Computes `F.cross_entropy(reduction='none')` to get per-token losses
  - Maps each masked token to its sample's `t` value via `sample_indices`
  - Weights each token's loss by `1 / t.clamp(min=0.1)`
  - Takes weighted mean: `(per_token_loss * weights).sum() / weights.sum()`
  - Controlled by `elbo_weight: bool` parameter (default `True`)
  - Old unweighted path preserved when `elbo_weight=False` for backward compat
- **Changed `t_min` default** from 0.1 to **0.3**: avoids the near-MLM regime (t<0.2)
  where local context suffices and concepts are unnecessary

### Changed — `training/train_diffusion.py`

- Added `elbo_weight: bool` field to `ModelArguments` (default `True`)
- Changed `t_min` default from 0.1 to **0.3**
- Passes `elbo_weight` to model constructor
- Logs `elbo_weight` to WandB config

### Changed — `scripts/train_diffusion_multigpu.sh`

| Parameter | Previous | New | Reason |
|---|---|---|---|
| `NUM_ENCODER_LAYERS` | 2 | **6** | L2 proven too shallow for compositional semantics |
| `INTERMEDIATE_SIZE` | 1024 | **2048** | Match L6 perceiver_mlm baseline FFN dim |
| `T_MIN` | 0.1 | **0.3** | Avoids near-MLM regime where concepts unnecessary |
| `ELBO_WEIGHT` | (N/A) | **True** | ELBO per-token 1/t weighting |

### Changed — `scripts/test_diffusion_local.ps1`

- Added `--t_min 0.3` and `--elbo_weight True` arguments

### Added — `tests/test_diffusion.py`

- 10 tests covering forward pass, backward pass, ELBO vs unweighted comparison,
  gradient magnitude stability across t values, t_min behavior, and generation.

### Verified

- All 10 tests pass (`poetry run pytest tests/test_diffusion.py -v`)
- Local training sanity test: 50 steps on wikitext-2, loss 9.5→2.3, grad_norm stable,
  eval_loss 2.78. No gradient explosion.

**Git tag:** `arch/elbo-loss-weighting-20260226`

---

## [2026-02-23] — Diffusion Decoder Architectural Redesign + Training Fixes

**Motivation:** Post-mortem of the first diffusion run (`diffusion_H512L2C128D2_20260221_195554`)
revealed three critical problems: (1) the decoder contained full O(N²) token self-attention —
directly contradicting the project's core O(C·N) efficiency goal; (2) AdaLN timestep conditioning
was unbounded and multiplicative, causing a catastrophic gradient explosion at epoch 12 when
the model had memorized Minipile (eval_loss → 0.009) but the LR was still 2e-4; (3) the lm_head
was applied to all L=512 positions instead of only the M masked positions (~6.6x wasted compute).
Full diagnosis: `agent_memory/cleaned_log.txt` (see conversation [Diffusion training log analysis](b3e92e31-4e4f-4e41-89ab-85e7bde3acb8)).

**Research basis:** Muse (Chang et al., 2023) — masked generation conditioned on latent embeddings
via cross-attention; DiT (Peebles & Xie, 2023) — AdaLN-Zero for stable timestep conditioning;
Perceiver IO (Jaegle et al., 2021) — cross-attention-only decoding.

### Changed — `nn/concept_encoder_diffusion.py` (complete rewrite)

**`DiffusionDecoderLayer`** — removed token self-attention, redesigned around concept cross-attention:
- **Removed:** `self.norm_self`, `self.self_attn` (full O(N²) self-attention between all token positions)
- **Kept:** `self.cross_attn` — tokens attend to C=128 concept keys/values: O(N·C)
- **Replaced AdaLN with AdaLN-Zero** (Peebles & Xie, DiT 2023):
  - Single `adaLN` linear maps timestep to 6 modulation vectors: `[scale_ca, shift_ca, gate_ca, scale_ff, shift_ff, gate_ff]`
  - `nn.init.zeros_()` on both weight and bias — layer starts as identity, gates start at zero
  - Modulates both cross-attention and FFN independently
  - **Eliminates multiplicative runaway** that caused grad_norm → 947 in the previous run

**`ConceptDiffusionDecoder`** — returns hidden states, NOT logits:
- Removed `self.lm_head` from decoder; lm_head now lives in the model class
- Enables sparse logit computation: lm_head applied only to M masked positions

**`ConceptEncoderForMaskedDiffusion`** — sparse loss, label smoothing, padding-safe noise:
- Added `self.lm_head` at model level; applied sparsely to masked positions only (matching MLM perceiver's sparse decoding pattern)
- Added `label_smoothing` parameter (default 0.1): prevents overconfident predictions and near-zero eval_loss that signals memorization
- Fixed `_apply_noise()`: now respects `attention_mask` — padding positions are never masked
- Changed `t_min` default: 0.05 → 0.1 (minimum ~51 masked tokens/sample vs ~25, reducing gradient variance)
- In `generate()`: full lm_head over all positions is acceptable (inference, no sparsity constraint)

**Complexity comparison per decoder layer:**

| Sequence length | Previous (self + cross) | New (cross-attention only) | Speedup |
|---|---|---|---|
| 512 | O(N²) + O(N·C) = 269K | O(N·C) = 65K | 4× |
| 4,096 | O(N²) + O(N·C) = 17.3M | O(N·C) = 524K | 33× |
| 2,000,000 | O(N²) + O(N·C) ≈ 4T | O(N·C) = 256M | **15,000×** |

### Changed — `scripts/train_diffusion_multigpu.sh`

| Parameter | Previous | New | Reason |
|---|---|---|---|
| `LEARNING_RATE` | 5e-4 | **3e-4** | Matches stable MLM perceiver L6; 5e-4 caused explosion post-overfit |
| `lr_scheduler_type` | linear | **cosine** | At 60% progress: cosine→3e-5 vs linear→2e-4; faster mid-training decay |
| `GRADIENT_ACCUMULATION_STEPS` | 1 | **2** | Effective batch 512 (matching MLM perceiver); halves step count 78K→39K |
| `T_MIN` | 0.05 | **0.1** | Reduces gradient variance; still covers full range to t=1.0 |
| `LABEL_SMOOTHING` | (none) | **0.1** | Prevents memorization and overconfident logits |
| `DECODER_LAYERS` description | "Diffusion decoder layers" | "Cross-attention layers (no self-attention)" | Clarified |

### Changed — `training/train_diffusion.py`

- Added `label_smoothing: float` field to `ModelArguments` (default 0.1)
- Passes `label_smoothing` to `ConceptEncoderForMaskedDiffusion.__init__()`
- Logs `label_smoothing` to WandB config for experiment traceability
- Changed `t_min` default from 0.05 to 0.1

### Changed — `scripts/test_diffusion_local.ps1`

- Updated `lr_scheduler_type` from `"linear"` to `"cosine"`
- Added `--label_smoothing 0.1` argument

### Verified

- Forward pass: loss computed, `masked_logits` shape `[M, V]` (sparse), `logits=None` during training
- Backward pass: gradients flowing through cross-attention and AdaLN-Zero modulation
- Generate: iterative denoising produces `[1, 64]` output
- No linter errors

**Git tag:** `arch/diffusion-xattn-only-20260223`

**Expected impact on next run:**
- No gradient explosion (AdaLN-Zero zero-initialization + cosine decay + label smoothing)
- ~3–4× faster per step (no self-attention + sparse lm_head)
- ~2× fewer steps (grad_accum=2)
- Scales to sequences of any length (O(N·C) decoder is the long-context foundation)

---

## [2026-02-21] — TSDAE Architecture Overhaul

**Motivation:** Five structural misalignments in MLM+Perceiver pipeline identified.
See `docs/4_Research_Notes/mlm_perceiver_diagnosis_20260221.md`.

### Added
- `training/data_collators.py`: `DataCollatorForTSDAE` — token deletion (60%),
  dense labels at all non-pad positions, attention_mask zeroing for deleted tokens.
- `nn/concept_encoder.py`: `BiConceptEncoderLayer` — BiXT-style bidirectional
  cross-attention (tokens update from concepts at each layer). O(C*N) preserved.
  Enabled via `use_bixt=True` in `ConceptEncoderConfig`.
- `nn/concept_encoder_perceiver.py`: `ConceptEncoderForSentencePairClassification` —
  separate sentence encoding, weighted concept pooling, InferSent-style feature
  engineering `[z_a; z_b; |z_a-z_b|; z_a*z_b]`, `cosine_only` mode for zero-shot STS-B.
- `training/train_tsdae.py`: Full TSDAE training script with BiXT support,
  WandB logging, warm-start from MLM checkpoints.
- `scripts/test_tsdae_local.ps1`: Local smoke test (standard + BiXT modes).
- `tests/test_tsdae_collator.py`: 10 tests for `DataCollatorForTSDAE`.
- `training/utils_training.py`: `get_git_info()` — returns current commit hash
  and git tags for WandB traceability.

### Changed
- `nn/concept_encoder_perceiver.py`:
  - `ConceptEncoderForMaskedLMPerceiverPosOnly`: rewrote `forward()` to use
    **dense reconstruction loss** (CE at all non-pad positions, `ignore_index=-100`).
    Removes sparse MLM loss path. TSDAE-compatible.
  - `ConceptEncoderForSequenceClassificationPerceiver`: replaced single CLS query
    cross-attention with **weighted concept pooling** (`concept_scorer` Linear +
    softmax + weighted sum). Removes `cls_query`, `cls_cross_attn`, `cls_ffn`.
  - `ConceptEncoderForSequenceClassificationViaDecoder`: added `decoder_posonly`
    config flag (default False for backward compat). When True, decoder queries
    use position embeddings only (matching PosOnly pretraining).
- `training/evaluate_model_on_glue.py`:
  - Added `preprocess_function_separate()` for per-sentence tokenization.
  - Added `perceiver_pair_cls` model type.
  - Added `ConceptEncoderForSentencePairClassification` to model registry.

### Verified
- All 10 TSDAE collator tests pass.
- TSDAE training: standard mode (exit 0, loss decreasing).
- TSDAE training: BiXT mode (exit 0, loss 10.84→10.72, gradients flowing).

**Git tag:** `arch/tsdae-overhaul-20260221`

---

## [2026-02-19] — Concept Loss Experiments + Beyond-GLUE Eval

### Added
- `nn/loss_manager.py`: `TREGSMSTLoss` — MST-based uniformity regularization.
- `nn/concept_encoder_recursive.py`: `RecursiveConceptEncoder` (1 shared layer, K iterations).
- `nn/concept_encoder_recursive_mlm.py`: `RecursiveConceptEncoderForMaskedLM`.
- `evaluation/evaluate_on_benchmark.py`: SICK + PAWS beyond-GLUE evaluation.
- `evaluation/evaluate_model_on_glue.py`: moved from `training/`, added `perceiver_decoder_cls`.

### Changed
- `scripts/train_mlm_multigpu_perceiver.sh`: enabled `combined` concept losses +
  `kendall_gal` weighting by default.
- `training/evaluate_model_on_glue.py`: STS-B bug fixed (predictions squeezed to 1D).
- `training/train_mlm.py`: added `torch_compile_dynamic` flag (fixes step 8000
  gradient explosion).

**Key result:** Combined+kendall_gal fixed concept rank (5/128 → 122/128) but muted
MLM gradient (loss 2.54 → 4.31). GLUE regressed. See `run_reports/concept_losses_20260219.md`.

---

## [2026-02-08] — L6 Scaling Baseline

### Added
- Training runs: `perceiver_mlm_H512L6C128`, `perceiver_posonly_mlm_H512L6C128`,
  `weighted_mlm_H512L6C128` — all 40 epochs on Minipile.
- Sparse MLM decoding fix: avoids OOM from accelerate fp32 conversion on [B,L,V] tensor.

**Key result:** `perceiver_mlm` L6 best model: MRPC 81.3%, MNLI 59.1%, STS-B 0.627.
Concept effective rank: 5/128 (severe collapse). See `master_experiment_log.md`.

---

## [2026-01-17] — L2 Baseline + ModernBERT Tokenizer

### Added
- Training runs: `weighted_mlm_H512L2C128`, `perceiver_mlm_H512L2C128`,
  `perceiver_posonly_mlm_H512L2C128` — 20 epochs on Minipile.
- ModernBERT-base tokenizer (50k vocab, 8192 max length).
- `nn/concept_encoder_perceiver.py`: initial `ConceptEncoderForMaskedLMPerceiver`,
  `ConceptEncoderForMaskedLMPerceiverPosOnly`.

**Key result:** `weighted_mlm` best MRPC F1 82.2%. All models hit architectural ceiling
on CoLA (MCC ~0.13). Average GLUE gap to BERT-Base: -23.7pts.
