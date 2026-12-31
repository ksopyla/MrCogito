# E42c results (step 300, 2026-12-31)

Raw results of the E42c far-recall fine-tune, copied from the run's evaluation queue (home-folder prefixes removed).
Spec: `docs/experiments_specs/done_success/E42c_far_recall_written_steps.md`; tables and reading in
`docs/2_Experiments_Registry/run_reports/e42c_far_recall_written_steps_20261231.md`. The base model's twins of the
question-test rows are in `../E42_concept_tree_05b/long_doc_questions/`.

| Folder / file | What |
|---|---|
| `long_doc_questions/ours_*.jsonl` | the question test (`evaluation/long_doc_questions.py`), 2026 Commons and Lords, 512k / 1M / 2M |
| `long_doc_questions/chain_steps_*.jsonl` | chain steps with the scaffold supplying each sentence |
| `written_chains/{e42c,base}_written_chains_*.jsonl` | chains in the model's own written steps (`evaluation/long_doc_written_chains.py`), both models |
| `core7/` | the 7 core tasks, 0-shot |
| `tiers/gsm8k_triviaqa.csv` | GSM8K (8-shot) and TriviaQA (5-shot, 3,000 items), both models, from the tier store |
| `release/ruler/` | RULER 4k – 32k, with every answer |
| `release/long_context/` | real-document bits per byte, 64k and 128k sets |
| `far/mid.json`, `far/4M.json` | planted numbers at 512k / 1M / 2M and at 4M |
| `loss_T2.json` | held-out plain text at 4k, five sources |
