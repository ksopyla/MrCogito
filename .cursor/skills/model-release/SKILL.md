---
name: model-release
description: How to present a MrCogito / Meridian21 model to the public - the model card (README, a short landing page: tagline, number tiles, diagrams, a checked uniqueness claim) and its evaluation page, which comparisons to run against which models, how to show results (one comparison table, the community leaderboard table, radar and long-context charts), how to explain units, how to show text samples, and the tone (lead with measured wins, report trade-offs without judging, honest about limits, written to attract collaborators and funding). Use this skill whenever a model is about to be published, a Hugging Face card is drafted, reworked or reviewed, results are being prepared "for the community", "for VCs" or "for a release", someone asks how our model compares with other small models, or asks whether we can claim something (data-efficient, long context, better than X) in public. Also when several of our models were trained on the same data and their cards must be aligned, cross-linked and updated together, or a new model needs a public name. Pair with huggingface-project for the Hub mechanics (naming, upload, licence gates) and experiment-evaluate for running the scripts. Not for internal run reports or the experiment registry (experiment-track).
---

# Model release

## Mission

A release card is the project's public face. Two kinds of readers open it: researchers deciding whether the model is
worth a download, and people deciding whether the project is worth backing. Both want the same three things in the
first screen: **what is new, where it wins, and how fairly that was measured.** The card is honest and blunt about
limits, because a single overclaim found by a reader costs more credibility than any number earns; but it is written
from the side of what the model *does*, because we are still training and improving the architecture and the card
should show the potential, not apologise for it.

This skill owns *what to measure, what to compare against, and how to write it down*. Hub naming, tags, licence gates
and upload steps live in `huggingface-project`; running the evaluation scripts lives in `experiment-evaluate`.

## The author's rules (2026-11-18 review of the first release), with the reason for each

1. **Lead with measured wins; report trade-offs without judging.** No "where it is weak", "weak spots" or
   "limitations" verdict language in the top half. Every model has trade-offs: state them as facts in a neutral
   *Scope and trade-offs* section ("ARC-Easy 49.0 % against 61.6 % for SmolLM2-135M at 252B tokens"). Where we
   clearly win, say so plainly and put it first. *Why:* judging our own model in its card reads as either false
   modesty or spin; facts let the reader judge, and wins deserve the headline.
2. **Short card, deep annex.** The README is read once, top to bottom, in a few minutes: aim for ≤ ~300 lines after
   the YAML (the reference card: 650 → ~320 with three more models and the leaderboard table added).
   Method, per-test tables, our own diagnostic switches and long result tables go to `EVALUATION.md` in the same Hub
   repo (linked at the top), or into `<details>` blocks. *Why:* the first card was 650 lines and the strengths were
   buried; detail is for the reader who asks for it. **Since 2026-12-29 the README is a landing page of ≈200 lines
   (rule 20)**; this rule's annex is where the full material lives.
3. **One place to compare.** One *Results at a glance* table (measures as rows, models as columns, ours first) holds
   every same-harness number for every reference; a second table puts our model, at its computed rank, **inside the
   community leaderboard** we report against (for the Tiny-ML Leaderboard: rank, model, parameters, training tokens,
   the board's three tests, its score). Never spread one model's numbers over several sections. *Why:* the author
   could not compare models when the numbers lived in five places.
4. **Fair, current references, chosen before running.** At least two same-size models (the strongest open one at that
   size included), a data-matched one when its training checkpoints are public, and **a modern reference** from the
   last ~12 months (search the Hub for base models up to ~3× our size). For a model trained on far more data than ours,
   use its **earliest public checkpoint** in the comparison (name the token count) and show the final model only in
   the leaderboard table. *Why:* old references (Pythia, 2023) make any new model look good; the earliest checkpoint is
   the closest to our budget a reader can check.
5. **Each model in its own precision, started the way its tokenizer starts a text, quoted numbers in brackets.** If a
   reference publishes its own scores, show ours and theirs in **one column**, theirs in brackets, with a footnote
   naming the source and date ("43.64 (43.52)"). *Why:* bf16 cost Pythia-160M 6 ARC-Easy points and a stray start
   token wrecked Granite at long lengths; brackets show the reader our harness reproduces the published numbers.
   When a reference behaves oddly (a long-context model that gets worse with context), rule out our side first
   (precision, attention kernel, library version, start token) on one document, then report what was measured and
   how it was checked.
6. **Explain every unit at first use, with a scale.** Bits per byte: "how many bits the model needs to store each
   byte of unseen text; 0 is perfect, 8 is plain text, lower is better; gzip needs ~2.5, xz ~2.0 on the same pages".
   Byte perplexity is the same quantity (bits per byte = log₂ byte perplexity). Accuracy: name chance. *Why:* the
   author asked what 0.795 means and whether the scale runs 0–1; a reader without the scale cannot tell a win from
   noise.
7. **Figures the author asked for.** The radar shows the six standard benchmarks (BLiMP, ARC-Easy, ARC-Challenge,
   SciQ, HellaSwag, WikiText), ours and two same-size references, each axis as a share of the best of the three, raw
   values printed; everything else goes in the table. Long context gets its own line chart (bits per byte against
   context length, one line per model, the line ending at the model's limit). Data efficiency gets score against
   training tokens. *Why:* a radar of mixed measures hid which axes were ours; separate charts show one idea each.
8. **Text samples with modern decoding.** Never show greedy text for prose (it loops and undersells a small base
   model). Use nucleus sampling (temperature 0.7, top-p 0.9, repetition penalty 1.1), show the seed-0 reply unpicked,
   state the settings, keep the rest in a file; beam search (4 beams, no repeated 3-gram) is the alternative.
   `evaluation/sample_text.py` does both for our checkpoints and for 🤗 models. Exact-answer benchmarks (RULER, needle
   tests) stay greedy, as their official setups are.
9. **Generation benchmarks use the task's own answer length.** Never hand-set a cap. Before trusting a generation
   score, count the reference answers in *this model's* tokenizer and save every reply. *Why:* a 32-token cap that
   held every RULER answer in GPT-2 tokens cut correct answers in SmolLM2's tokenizer (one digit per token: a UUID is
   35 tokens), and a card shipped wrong RULER numbers.
10. **Claims about efficiency or context need a stated measure and the confound.** "Data-efficient" = a better score
    from the same tokens, measured as same-budget checkpoint, tokens-to-match, or against the field; always say that
    data and architecture are not separated without a same-data control. "Long context" = gain from far context on
    held-out real documents of the same text for every model, plus a swapped-past control.
11. **Keep what backers and replicators need:** training budget in tokens, wall time, hardware, cost; the data mix by
    stage with Hub links to every dataset and their licences; where the raw results are. Name hardware **generically**
    ("one RTX 3090", "4 × NVIDIA L40S on AWS spot"): no server names (Odra, Polonez), hostnames, absolute paths
    (home folders, `/opt/...` build paths), instance types or regions in anything that goes public, including script
    docstrings, figure captions, `config.json` and the JSON files shipped with the card. Relative checkout paths
    inside raw result files (`Cache/...` model ids) may stay: raw results are shipped as produced. *Why:* the author does not publish internal infrastructure (2026-11-18).
12. **How to use goes at the bottom, and only with code that runs for the reader.** `perceiver_ar` releases are
    exported with `scripts/export_hub_model.py` and load with
    `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` (2026-11-18). The card shows that snippet
    only after the **Hub smoke test** passed from the Hub id (checklist below); a family without an export says so in
    two lines and points to the repo.
13. **Citation ready to copy:** a BibTeX `@misc` for the model and an `@online` for the project page
    (<https://ai.ksopyla.com/projects/concept-reasoning/>), plus the code at its commit.
14. **Show the road ahead, briefly.** A *What's next* section of 3–5 bullets naming work that is actually queued or
    running (controls, bigger runs, features switched off in this release). *Why:* the card should show potential,
    and the honest form of potential is the next experiments, not adjectives.

## Added after the second release (topic index, 2026-11-18), with the reason for each

15. **Name a model by its Hub id; never by its relation to another model.** In every card, table, figure legend and
    evaluation section, another model is its Hub id (`concept-memory-140m-11.5bt`), and this card's model is "this
    model" or its own id. No "sibling", "ours vs port", "the LSA model", private codes (`e37a`, `m120t`). *Why:* the
    author, 2026-11-18: "do not refer models as siblings, use the HF model names, we will have a few other models".
16. **A line name says what the model does, in plain words, and credits a borrowed method separately.** Pick the
    `{line}` slot before the first upload: propose 3–4 names (with a Hub search for clashes), say which reads as
    someone else's brand, and let the author choose. A method from a paper keeps its authors' name for the method
    ("its read is Latent Sparse Attention (LSA), Kubicek et al."), the model gets ours ("topic index"). While the repo
    is private, a rename is one `HfApi.move_repo` call. *Why:* "could we have a better name for our port … propose a
    few model names" (2026-11-18); "LSA port" read as the paper's model and as unfinished work.
17. **Models trained on the same data are one family, and their cards read alike.** Every Meridian21 model trained on
    the same data, in the same order, for the same budget gets: a column in each family card's *Results at a glance*,
    standard-benchmark, data-efficiency and RULER tables; a row in its long-document and leaderboard tables; a link in
    the header and the intro; a *Models on the same data* section in `EVALUATION.md` (paired differences with
    intervals). The cards share one section order and write their shared sections from **one template filled with
    each model's numbers**; only Highlights, the samples, "How the … works", extra citations and the changelog
    differ. Check it: normalise model ids and numbers and diff the two READMEs section by section (shared sections at
    ≥ 0.85 similarity). *Why:* "align both of the model cards, lets cross link, update the results tables in both
    cards" and "open both of the cards side by side … compare section by section, they should be similar".
18. **One figure script, one colour per model, in every card.** `figures/make_figures.py` is the same file in each
    family card except its `CARD = "…"` line; each model keeps its dataviz slot on every chart of every card (concept
    memory blue, topic index orange, SmolLM2-135M aqua, other references grey); this model is drawn solid, the other
    family models dashed. A family model's raw results ship in each card's folder under a prefix (`cm_`, `ti_`), so
    every figure and table can be redrawn from that repo alone. *Why:* with colours tied to "ours", the same model
    changed colour between the two pages and the author could not compare them side by side.
19. **Same protocol, same loading, before any number is written.** A new model is exported for `from_pretrained`
    first (export, CUDA tests, clean-environment smoke test), then scored with `scripts/release_evals.sh` exactly as
    the earlier family models were, including the board tests through lm-eval's stock `hf` model on the export (they
    must equal our adapter's numbers). *Why:* "start with making the AutoModel and from_pretrained available as we
    did in 150M concept model … I want the evaluations run the same template, methodology" (2026-11-18).

## Added after the 0.5B tree release (2026-12-29), with the reason for each

20. **The README is a landing page; `EVALUATION.md` is the archive.** The card is read by developers, their coding
    agents and possible investors, most of whom stop after the first screen. In simple words and pictures it says what
    the model is, what it is for, and what the reader gets from it. Aim for ≈200 lines after the YAML, in this order:
    1. **Tagline and links.** The title, then one bold tagline in plain words: what it does, at a scale anyone can
       picture ("reads 10 million tokens on one GPU, about 75 novels at once"). Then one line of links.
    2. **Number tiles.** 3–4 tiles, as a one-row table: a big number, and under it one line saying what it means and
       what it is compared with.
    3. **Hero figure.** One figure showing what it can do against the models compared.
    4. **What it is.** One paragraph and a how-it-works diagram; label the boxes with roles, not class names.
    5. **Why it matters.** At most 5 bullets, each a benefit with its number and comparison. Speed and memory count.
    6. **Is there anything like it?** Rule 21.
    7. **What you can use it for**, then **Not yet**, as facts with numbers and no verdict.
    8. **Key results.** One table of at most 5 models and about 12 rows.
    9. **The rest:** quick start, how it was made (one table), what's next, citation, licence and changelog.

    Everything else goes to `EVALUATION.md`, which opens with **All results in one table**: every reference model as
    a column, the leaderboard table, radar, data efficiency and the scope-and-trade-offs bullets. Then come the
    per-test sections, the method and the usage details. Rules 1–19 still hold for what each page says.
    Reference filled card: `docs/release/hf_card_concept_tree_05b/`.
    *Why:* the author, 2026-12-29, of a ≈330-line card: "it contains to much text, and users do not know why it is
    for, what it brings, why they should use it, this page plays the marketing role … it should impress and in simple
    word or diagrams explains what it is, what for, and how they can benefit". The rewrite that shipped is 190 lines.
21. **A "first", "only" or "no other model" claim is searched first, then written with a dated scope.**
    - **Search for counterexamples first,** in papers, on the Hub and in vendor announcements (`research-scout`).
    - **Then write the claim with its scope and the search date:** "To our knowledge (search to 29 Dec 2026), the only
      open-weight general-purpose base model under 2B parameters with a published recall test at 10 million tokens".
    - **Show the nearest models** in a small table: size, the length each claims, the hardware it needs.
    - **Name the near-misses.** Models fine-tuned for one task count as near-misses: say so (RMT/ARMT reach 10M on
      BABILong after task training).

    *Why:* the author asked for the claim "(needs to be checked)". Two easy drafts were false. "No other open model
    reads 10M" is wrong: Llama 4 Scout advertises 10M. "First small model at 1M+" is wrong: Chuxin-1.6B-1M,
    Larimar and Infini-attention came first.
22. **Speed and memory are results; measure them on the released weights.** Measure each of these on one named GPU,
    with the same engine settings, at lengths up to where the references stop fitting:
    - the time to read the text once;
    - the memory that holds the text;
    - the peak memory while answering;
    - the time for a follow-up question;
    - the time per generated token.

    Past the length where a reference no longer fits, compute its memory from its own measured cache per token. Draw
    it dashed and label it "computed". Before the card gives a reason why a reference failed, diagnose it: a missing
    weight download was first written up as an engine failure. *Why:* "or you can use our speed evaluations as an
    value" (the author, 2026-12-29). The first draft quoted an earlier checkpoint that read 2M tokens in 91 s; the
    released weights take 117 s, so a peer session had to correct the card.

## Workflow

1. **Collect the facts** from the run report and the spec: parameters (with and without the token table), token
   budget by stage, hardware, wall time, cost, data mix with Hub ids, what is switched off, the pass marks.
2. **Choose the references** (rule 4) and write them down before running anything. Search the Hub
   (`hub_repo_search`, base models, sort by downloads and by date); check each one's config for its context length
   and whether it is a base model; check gated access from the server that will run it.
3. **Export, then run the protocol** (rule 19). Export the checkpoint (`scripts/export_hub_model.py`, step 6) so
   the board tests can also run on the export; then `scripts/release_evals.sh <checkpoint> <out> <longdocs>
   0,1,2 <memory switches> <tag>` with `HF_EXPORT=<export folder>` runs everything for our model on one machine, one
   harness, over a shared GPU queue (≈1 h 15 on three RTX 3090): the leaderboard tier and the 7 core tasks, the
   board tier through the stock `hf` model on the export, sampled text, the cross-model long-document test, our own
   long-context tests at 16k / 64k / 128k and RULER 4k–32k with task-default answer lengths and saved replies.
   Reference models run once per document set and are reused (their files are copied, not rerun). Details and known
   gotchas: [references/evaluation_methods.md](references/evaluation_methods.md).
4. **Draw the figures** with the family's shared `figures/make_figures.py` (rule 18), copied from the newest family
   card with its `CARD` line changed, following the `dataviz` skill (validated palette, light background, one idea
   per chart). Look at every PNG before using it (clipped labels, overlapping end labels, legend colours).
5. **Write the card** from [references/card_template.md](references/card_template.md) and the long material into
   `EVALUATION.md`; fill the shared sections from the same template as the family's other cards (rule 17) and add
   this model to every other family card's tables in the same change. The README follows the landing-page order of
   rule 20 (reference: `docs/release/hf_card_concept_tree_05b/`); for the shared sections of a family, see
   `docs/release/hf_card_concept_memory_150m/` and `docs/release/hf_card_topic_index_150m/`.
6. **Export and check:** `uv run python scripts/export_hub_model.py <checkpoint> <export_dir> --card README.md`
   (modeling code, `auto_map`, weights, tokenizer, `export_manifest.json`), run `tests/test_hub_export.py` with
   `HUB_EXPORT_CHECKPOINT=<checkpoint>` on a CUDA machine, go through the list below, then hand both folders to
   `huggingface-project` for the upload (private first, Hub smoke test, rendered page, then public). Re-export into
   an **empty** folder after the last card edit: the manifest hashes the README, and an export into an old folder
   lists files from the previous run.
7. **Publish the family together.** A family card that links a private repo shows the public a 404: switch the new
   repo public and push the updated family cards in one step, after the author has looked at the rendered pages.
   Ask before changing any public card. To change a card that is already public, change only the card files:
   - Re-export from the pushed commit into an empty folder, to confirm that the weights, config and code still match
     the Hub. Only the commit line in the code may differ.
   - Upload the changed card files and `export_manifest.json` with its README entry re-hashed, in one commit made on
     top of the head you checked.
   - Afterwards, check with a no-login read that the weights and code are unchanged. The code the public loads never
     changes for a card edit.
8. **Record** the Hub URL in the run report and the result files' location on the ledger (append-only).

## Before publishing — checklist

- [ ] First screen: a plain-words tagline, 3–4 number tiles with their comparisons, one hero figure; no verdict
      language about our own model.
- [ ] README ≈200 lines after the YAML, in rule 20's order (what it is with a diagram, why it matters, anything like
      it, use it for / not yet, key results); method and long tables in `EVALUATION.md`.
- [ ] Any "first / only / no other" claim searched, scoped and dated (rule 21); the nearest models shown.
- [ ] Speed and memory from the released weights (rule 22); computed values labelled as such.
- [ ] `EVALUATION.md` opens with one results table with every reference as a column, and our row inside the
      leaderboard table.
- [ ] References include a same-size model, a modern one (≤ 12 months), and the earliest public checkpoint of any
      big-data reference; chosen before running; post-trained (chat) weights excluded.
- [ ] Every number has a unit, a direction and a comparison; every unit is explained once with its scale.
- [ ] Quoted numbers sit in brackets with a footnote (source, date); everything else is our harness, named above the
      table (harness version, shots, precision per model, machine, date).
- [ ] Generation tasks: task-default answer lengths, replies saved, answer lengths checked in our tokenizer.
- [ ] Samples: sampling settings stated, seed-0 reply shown unpicked, no greedy prose.
- [ ] Training budget, cost, hardware, data mix with links and licences present.
- [ ] No server names, hostnames, absolute paths, instance types or regions in any uploaded file
      (`grep -riE "odra|polonez|/home/|/opt/|~/dev"` over the upload folder and the scripts copied into it).
- [ ] How to use at the bottom; no code that fails for a reader; `from_pretrained` status stated.
- [ ] **Hub smoke test passed** after the private upload, before going public: in an environment with only `torch`
      and `transformers`, `python -I scripts/hub_smoke_test.py <org>/<repo>` loads the model from the Hub id with
      `trust_remote_code=True`, scores one sentence and samples 20 tokens (exit 0, its JSON line saved next to the
      release files). Only then: the `from_pretrained` snippet in How to use, `library_name: transformers` and the
      `custom_code` tag in the YAML.
- [ ] BibTeX for the model and the project page; changelog line with the date.
- [ ] Raw results, scripts and figures in the repo folder that gets uploaded.
- [ ] No `~` for "about" in the card: Hub markdown turns a pair of tildes into strikethrough; write ≈.
- [ ] Models named by Hub id everywhere (cards, tables, legends, `summarise_compare.py` labels); no "sibling", "ours",
      "port" or private codes (`grep -rniE "sibling|\(ours\)| port\b|e37a|m120t"` over the folder, the test data
      excepted).
- [ ] Family: this model added to every other family card's tables and links; the same section order; shared
      sections from the template (section-by-section diff after normalising ids and numbers); figure script identical
      but for `CARD`; each model in its own colour on every chart.
- [ ] The private-name grep skips the weights (`find … ! -name model.safetensors`): grepping 560 MB of safetensors
      for text stalls.
- [ ] After upload: open the rendered page and scroll it once (figures, tables, strikethrough, links).
