# E42a — Implementation Plan: the main stage (no teacher, more code, agentic data)

- **Spec:** [E42a_looped_teacher_reasoning_midtraining.md](E42a_looped_teacher_reasoning_midtraining.md) ·
  **Status:** draft 2026-12-25, waits for the author's OK to build and launch
- **Asked by the author (2026-12-25):** "Yes plan the main stage, add more code to increase the coding and agentic
  work". The pilot's rule already chose the arm: no teacher (it lost at equal dollars).
- **Authored by:** `implementation-plan` · for → `research-implement`

## 1. Source & fit

- **Origin:** the pilot (spec, Log 2026-12-25): 3.4B tokens of reasoning-dense data lifted GSM8K 7.2 → 36.2 % with
  MMLU and core-7 flat; MBPP fell 10.0 → 7.6 because the mix had less code than the trunk's cool-down mix (11 %
  against ≈ 17 %). The overlap scan found MATH test problems verbatim in MathCoder2 that the word 13-gram filter
  missed. The rest of the tier (scored 05:00 – 08:14 UTC) shows two losses the main stage must not deepen: BBH
  3-shot 31.0 → 26.3 % (guessing gives 26.1) and BoolQ 64.5 → 53.0 % (below always answering "yes", 62 %: a
  yes/no bias more than lost knowledge; the teacher arm rose to 67.6); TriviaQA flat (12.9), the full MATH test
  12.9 → 13.3 %, MMLU-Pro 11.1 → 13.9 % (± 2), HumanEval 0 for every model (a harness fault, §7).
- **What changes against the pilot:** (1) ≈ 13× the tokens (45B, a warmup-stable-decay run, not a short cool-down);
  (2) code from 11 % to ≈ 24 % with new sources the trunk never read, and a new agentic share (≈ 5 %): function
  calls, multi-step tool use and coding-agent trajectories, in one tool-call format; (3) a token-level test filter
  on every source the stage reads; (4) new measures for code and tool use, with Qwen3-0.6B-Base scored in the same
  harness as the bar.
- **Architecture mapping:** data and schedule only. The model, the thinking loop (T from {1, 2, 3} in training) and
  the trainer are E42's.
- **Boldness check:** the bet is the spec's (a loop that learns to reason once the data asks for it); this stage adds
  the author's code and agentic aim. The teacher is dropped by the pre-registered rule, not to play safe.

## 2. Reuse map

| Component | Action | Where |
|---|---|---|
| mix builder, decontamination | extend: token-level windows, the "half an item's windows" rule | `scripts/build_m21_mix.py` (`Decontam`, `build_decontam`) |
| overlap scanner | extend: `--scrub OUT` writes shards without the flagged documents | `scripts/check_test_overlap.py` |
| tool-call renderer | new builder kind `tools`: one format for every agentic source | `scripts/build_m21_mix.py` |
| m21mix_v8 recipe | new | `data/mix_recipes/m21_mix_v8.json` |
| v8 build job | new (v7's job, plus the scrub of the reused sources) | `infra/aws/jobs/m21v8_data_build.sh` |
| schedule | extend: `--decay_frac` (default 0.97 = today's cool-downs) | `scripts/run_e33n.py`, `infra/aws/jobs/e33n_run.sh` (`E33N_COOL_DECAY_FRAC`, `E33N_COOL_WARMUP`) |
| main-stage job | new wrapper over `e42_trunk.sh` (as `e42a_pilot.sh`) | `infra/aws/jobs/e42a_main.sh` |
| tool-call and code-reasoning measures | new | `evaluation/function_call_eval.py`, `evaluation/cruxeval_eval.py` |
| HumanEval in the comparison tier | fix: prompt without its trailing newline | the tier's runner (Odra, MrCogito-e42tier) |

## 3. Forward pass

Unchanged (E42: 40 layers × 1,024, the thinking loop over layers 30 – 37, rows of 4,096). Rows are drawn from the
v8 phase `main` by the stream rule; a tool-use document is one plain text like any other document.

## 4. Inputs & data — m21mix_v8, phase `main` (45B tokens, rows of 4,096)

Shares by group (pilot's v7 `mid` in brackets). Every source keeps under about one read in 45B tokens unless noted.

| group | share | sources |
|---|---|---|
| maths | 20 % (25) | v7's: TinyGSM-MIND 8, Nemotron-CC maths 4, MathCoder2 3 (scrubbed), OpenMathInstruct-2 short solutions 2.5, maths textbooks 1.7, Tulu / MetaMath / synthetic / GSM8K train 0.8 |
| **code** | **24 % (11)** | new, below; Stack-Edu files 4 (a second read), code traces 1.5 (Llama-Nemotron R1 1, OpenThoughts3 0.5) |
| **agentic** | **5 % (0)** | new, below |
| question formats | 9.5 % (13.5) | FLAN 8, StackExchange 1.5 |
| web | 22 % (26) | Nemotron-CC high quality 12, its QA rewrites 5, DCLM-Edu 5 |
| knowledge | 10 % (12) | SYNTH 5.5, Nemotron RQA 3, Wikipedia rewrites 1.5 |
| long traces | 9.5 % (12.5) | Nemotron STEM 4.5, OpenMathReasoning 3, OpenThoughts3 maths 1.5, science 0.5 |

**New code sources (≈ 8.3B tokens; surveyed 2026-12-25 from the Hub cards; licences checked, none gated):**

| source | share | ≈ tokens | what it is | licence · generator |
|---|---|---|---|---|
| SwallowCode-v2, Ai2's decontaminated copy (`allenai/dolma3.5_pool`, `swallow-code/`) | 7 % | 3.2B of 49.8B | Stack v2 Python files rewritten for clarity (style, names, comments); +20.7 HumanEval over Stack-Edu at 8B (its paper) | ODC-BY (orig. Apache-2.0) · Qwen3-235B-A22B-Instruct-2507 |
| Code-Concepts (`nvidia/Nemotron-Pretraining-Specialized-v1.1`) | 6 % | 2.7B of 7.3B | Python functions with signature, docstring, doctests and solution: HumanEval's shape; NVIDIA reports +6 HumanEval from ≈ 10B tokens late in training | CC-BY-4.0 · gpt-oss-20b / 120b (Apache-2.0) |
| OpenCodeInstruct (`nvidia/OpenCodeInstruct`), rows whose unit tests pass and the judge scores high | 2.5 % | 1.1B of ≈ 2.8B | short request → solution: MBPP's shape | CC-BY-4.0 · Qwen2.5-32B-Instruct and Qwen2.5-Coder-32B-Instruct (both Apache-2.0)¹ |
| CodeI/O (`hkust-nlp/CodeIO-PyEdu-Reasoning`) | 2 % | 0.9B of ≈ 3B | a program and an input, reasoning in words, the predicted output (or input): CRUXEval's skill | ODC-BY · DeepSeek-V2.5 |
| Kaggle notebooks (`HuggingFaceTB/issues-kaggle-notebooks`, `kaggle/`) | 1 % | 0.45B of 1.7B | real notebooks as Markdown + code | Apache-2.0 (card text) · none |

¹ v6's rule dropped every Qwen2.5 generator; its reason (naming and notice terms) holds for Qwen2.5-72B and 3B
under the Qwen licence, not for the Apache-2.0 32B models. Llama-generated rows stay out.

Rendering: plain text, no chat special tokens (OLMo 3 saw base-model scores collapse when chat tokens entered
mid-training data; our traces already strip them). Request → solution pairs use the trace layout without the
reasoning part (`Question:` / `Answer:`); the builder's trace kind gains `reasoning: optional`. Left out: gated
NVIDIA code sets (a manual accept on the Hub; their share goes to the two above), OpenAI-generated sets (terms of
use), SwallowCode v1 (Llama), KodCode (non-commercial), rStar-Coder and OpenCodeReasoning (long traces on problems
our traces already hold).

**New agentic sources (≈ 2.25B tokens, 5 %; surveyed 2026-12-25; all open, none gated):** about half tool
calling (one or several calls, results read back, the next step chosen), half coding-agent work (read files, edit,
run tests, on real repository issues).

| source | share | ≈ tokens | what it is | licence · generator |
|---|---|---|---|---|
| `nvidia/Nemotron-SFT-Agentic-v4`, `tool_calling` + `knowledge_agent` | 1.3 % | 0.6B of ≤ 4.7B | multi-step tool use with parallel calls; the newest set | OpenMDW-1.1 · Qwen3.5-397B-A17B, GLM-5.2 |
| `Agent-Ark/Toucan-1.5M`, `SFT/` + the Kimi-K2 and Qwen3 configs | 1 % | 0.45B | real tool runs on 495 MCP servers (2,000+ tools) | Apache-2.0 · Qwen3-32B, Kimi-K2 |
| `nvidia/Nemotron-Agentic-v1` + `Nemotron-SFT-Agentic-v2`, `tool_calling` only (deduplicated against Toucan) | 0.45 % | 0.2B | tool calling | CC-BY-4.0 · Qwen3-235B, Qwen3-32B, DeepSeek-V3.2, GLM-4.6, gpt-oss-120b |
| `nvidia/When2Call`, train | 0.02 % (2 reads) | 0.01B | when NOT to call a tool (ask, answer, or decline) | CC-BY-4.0 · not named |
| `nvidia/Open-SWE-Traces`, solved runs only (`resolved` = 1), the mini-swe-agent, SWE-agent and OpenCode harnesses | 1.2 % | 0.55B | coding-agent trajectories, 9 languages | CC-BY-4.0 · MiniMax-M2.5, Qwen3.5 / 3.6 / 3.8, DeepSeek-V4-Flash |
| `nvidia/Nemotron-SWE-v1` (R2E-Gym) + `nvidia/SWE-Hero-openhands-trajectories` | 0.65 % | 0.3B | coding-agent trajectories checked by running tests | CC-BY-4.0 · Qwen3-Coder-480B |
| `nebius/SWE-rebench-openhands-trajectories`, solved | 0.35 % | 0.15B | real issues from 1,823 repositories | CC-BY-4.0 · Qwen3-Coder-480B |

- **One format for every source** (builder kind `tools`, a reader per schema: OpenAI-style `messages` +
  `tool_calls` + `tools`; Toucan's JSON strings with Python-style dicts; SWE-rebench's `trajectory`), plain text, no
  chat special tokens:

  ```
  Tools:
  <tools>
  [{"name": "...", "description": "...", "parameters": {...}}, ...]
  </tools>

  User:
  ...

  Assistant:
  <tool_call>
  {"name": "...", "arguments": {...}}
  </tool_call>

  Tool result:
  ...

  Assistant:
  ...
  ```
- Hidden reasoning (`reasoning_content`) dropped; visible text kept. Trajectories over 16k tokens are split at turn
  boundaries, each piece starting again with the tools, the system text and the task (a row of 4,096 cut from the
  middle of a long run would otherwise lose what the task was).
- Left out: closed-model trajectories (SWE-smith, R2E-Gym's, SWE-Gym's, AgentInstruct, Agent-FLAN: Claude or GPT
  outputs, terms of use), APIGen-MT (non-commercial), `nebius/SWE-agent-trajectories` (Qwen2.5-72B and Llama 3),
  the Claude Code harness split of Open-SWE-Traces (Claude Code's own system prompt), sets whose generator is not
  named (ToolMind, Dolci tool use, Nemotron-SFT-SWE-v3), xlam-60k (gated: a manual accept).

## 5. Test filter — token-level, every source of the phase

- **Why:** the word 13-gram filter needs 13 words; most MATH problems are shorter, so MathCoder2 kept 57 MATH-500
  problems verbatim. 13 SmolLM2 tokens are ≈ 9 words.
- **Rule (the overlap scan's, so a rescan after the build must find nothing):** a document is dropped when it holds
  half or more of one test item's distinct 13-token windows (each item tokenized three ways: as is, with a leading
  space, stripped). One shared window is not enough: 13 tokens of code boilerplate or a common phrase would drop
  clean documents (the positive control flagged nothing else at this rule).
- **Test sets (18):** v7's 15 (the classic six, LAMBADA, GSM8K, MATH-500, MATH test, MMLU, MBPP, HumanEval,
  TriviaQA, BBH) + BFCL (every category's questions, live ones too) + When2Call's test + CRUXEval (code and
  input). Questions and, where public, solutions.
- **HumanEval, read apart:** Code-Concepts was seeded from the concepts HumanEval tests, so near-paraphrases can pass
  any verbatim filter. HumanEval and MBPP are scored on the items the post-build scan finds and on the rest apart
  (as GSM8K was in the pilot), with a looser scan (a quarter of an item's windows) to list the near copies.
- **New sources:** filtered in the builder as they are tokenized (`Decontam` gains a token mode; the word rule stays
  on for the sources that had it).
- **Reused sources (built in v6 / v7):** the build job reads their shards, drops flagged documents and writes the
  shards into the v8 folder (`check_test_overlap.py --scrub`); a document is the span from one end-of-text to the
  next, the header's token count is rewritten, the source's done.json gets the new counts and the drops per test
  set. This also replaces the laptop's S3 copy for those sources.
- **Check:** the overlap scan on v8's phase `main` after the build: 0 items found is the pass mark.

```python
# sketch: scripts/build_m21_mix.py
class TokenDecontam:
    """Sorted 13-token window hashes of every test item; per hash its items (CSR); per item its window count."""
    def drop(self, ids: np.ndarray) -> list[str]:   # test sets whose item has >= half its windows in this doc
        ...
```

## 6. Schedule and launch

- From E42's 80B trunk weights (checkpoint-86788), fresh optimizer, Muon peak 0.01 (the trunk's).
- **Warmup-stable-decay:** 1 % warm-up, stable at the peak to 80 %, 1-sqrt decay over the last 20 % (9B tokens) to
  a hundredth of the peak (the second cool-down's and the pilot's floor). Today's cool-down decays over 97 % of the
  phase; `--decay_frac 0.2` gives the stable part.
- 256 rows of 4,096 a step (1M tokens); two p5 nodes with EFA if both spot nodes come up (≈ 535k tokens/s, the
  trunk's EFA pair at 1.93× one node), else one (277k, measured in the pilot). Checkpoints every 0.5B tokens to S3
  (a relaunched spot node resumes, `training/rows_progress.py`).
- Launch (after the build and the checks of §7):
  `MC_SPOT=1 MC_NODES=2 MC_EFA=1 MC_BUDGET_USD=6000 MC_SPEND_NAME_PREFIX=e42 bash infra/aws/keep_running.sh e42a-main 30 "infra/aws/jobs/e42a_main.sh m490d e42 0.01" claude/tree-05b-8ec331 p5.48xlarge runs/e42/e33n_m490d_e42_muon0.01-trunk_tok1.5e11_seed42/main_done.json`

## 7. Measures, checks before launch (Odra card 1, free)

Every model below is scored in the same harness, so the bars are measured, not quoted: the 80B trunk (undecayed:
the kill check's baseline), the second cool-down, the pilot's data arm, Qwen3-0.6B-Base, SmolLM2-360M.

- **HumanEval (164) — fix first.** Our tier's replies are empty for 135 of 164 items (second cool-down) and 154 of
  164 (pilot data arm): the prompt ends in a newline, our tokenizer writes a newline and the next line's indent as
  one token, so the model's likely next token is gone and it stops at once. Fix: strip the prompt's trailing
  newline (the bigcode harness does). Pass: SmolLM2-360M and Qwen3-0.6B-Base within ± 3 points of their cards.
- **MBPP (500), 3-shot** as now; MBPP's and HumanEval's harder tests (EvalPlus) only if the fixed runner allows it.
- **Function calls** (`evaluation/function_call_eval.py`, new): BFCL's non-live sets
  (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`, Apache-2.0): simple 400, multiple 200, parallel 200,
  parallel-multiple 200, and irrelevance 240 (no tool fits: the right reply is no call). Each prompt in the
  training format (§4), 3 solved examples from When2Call's train split first (a base model needs to see the format;
  never BFCL's own items), greedy, the `<tool_call>` blocks parsed and checked by BFCL's own AST checker
  (`bfcl-eval`, pinned; `ast_checker` called directly, no model handler): the right function, every required
  argument, values among the allowed ones. Score: % correct per set; headline = the mean of the four call sets
  ("non-live AST"). No base model of this size has a published BFCL score; instruct models do (Qwen3-0.6B 71.8,
  Llama-3.2-1B-Instruct 38.4, to recheck), so Qwen3-0.6B-Base in our harness is the bar.
- **When to call a tool** (When2Call, 3,652 multiple-choice items, `nvidia/When2Call` test `mcq`): each of the
  4 candidate replies (answer directly, call a tool, ask for missing details, decline) scored by likelihood, as
  MMLU; nothing is generated, the most base-friendly check. Reported: accuracy and how often a tool is called when
  none fits.
- **Code reasoning** (`evaluation/cruxeval_eval.py`, new): CRUXEval-O (`cruxeval-org/cruxeval`, MIT), 800 short
  Python functions with an input; the model writes the output, checked by running `assert f(input) == output`.
  Published 1-shot base figures (Qwen3 report, arXiv 2505.09388, Table 8): Qwen3-0.6B-Base 27.0, Qwen2.5-0.5B 12.1,
  Gemma-3-1B 3.8; the runner passes when it gives Qwen3-0.6B-Base 27 ± 3.
- **Quick tier for the kill check** (≈ 25 min a checkpoint): GSM8K first 400, MBPP, BFCL simple (400),
  core-7.
- **Pipeline check of the new mix:** a 50-step run of the real job on the laptop's tiny model is not needed (the
  data path is the pilot's); the build's own supply report (`mix.json`, every source at or above its need) and the
  overlap rescan are the checks.

## 8. Read-out, set before running

All on the final (decayed) weights, our harness, against the pilot's data arm (3.4B tokens) and the bars measured
in §7. "Clean" MATH-500 = the 382 items the overlap scan did not find.

- **Success (all):** GSM8K ≥ 42 (pilot 36.2; OLMo-2-1B 43.8); MATH-500 clean ≥ 16 (pilot 11.3); MBPP ≥ 20 (pilot
  7.6; MobileLLM-R1-360M base 20.8); HumanEval ≥ 15 on the items the scan does not find (after the fix); function
  calls (BFCL non-live AST) ≥ half of Qwen3-0.6B-Base's in the same harness, with irrelevance ≥ 50 %; CRUXEval-O
  ≥ 15 (Qwen2.5-0.5B 12.1, Qwen3-0.6B-Base 27.0); MMLU ≥ 35;
  core-7 ≥ 57.0; BBH 3-shot ≥ 29 and BoolQ ≥ 60 (the second cool-down's 31.0 and 64.5 less ≈ 2 and 4 points: the
  pilot's two losses must not stay).
- **Stretch (the author's aim):** any of Qwen3-0.6B-Base's GSM8K 55.3 / MBPP 39.4 / MMLU 52.5, or its function-call
  score in our harness.
- **Kill, at 12B tokens (stable phase, undecayed weights, quick tier):** stop and decay what exists if GSM8K is not
  ≥ 10 points above the undecayed 80B trunk's, or MBPP is not above it, or core-7 is more than 2 points below it, or
  held-out bits per byte on v6's web shards is worse than the trunk's by more than 0.03 (the pilot's decayed arm
  was 0.02 worse on 14 sources and still won).
- **No-harm:** the long stages (16k / 64k, E42's plan) run on the result; the length battery is re-run there, not
  here.

## 9. Budget (E42 cap $6,000)

Measured basis (the pilot, 2026-12-25): one spot p5.48xlarge $26.09/h, 277k tokens/s at 256 rows a step without
the teacher; the trunk's EFA pair 1.93× one node.

| item | ≈ cost |
|---|---|
| spent on E42 so far (trunk, two cool-downs, pre-flights, v7 build, pilot, overlap scans) | $3,251 |
| v8 build: new sources (≈ 12 – 15B tokens) + scrub of the reused sources + rescan, CPU nodes | $20 |
| main stage, 45B tokens: two nodes ≈ 23 h ($1,280) or one node ≈ 45 h ($1,230) | $1,280 |
| kill check, final scoring, measures (Odra) | $0 |
| **E42 after the main stage** | **≈ $4,550** |
| E42's long stages afterwards (16k / 64k decay, 256k; their own OK) | ≈ $650 |
| left of the $6,000 cap | ≈ $800 |

The kill check at 12B tokens bounds a failed run at ≈ $350.

## 10. Risks

- **Code crowds out maths and knowledge.** Code rises from 11 to ≈ 24 %, web and FLAN fall. Signal: the kill
  check's GSM8K and core-7; MMLU on the final weights. Fallback: decay the stable checkpoint on v7's `mid` weights.
- **A 0.5B base model may not learn the tool-call format from ≈ 2B tokens.** Signal: the function-call score at
  the kill check against the trunk's (which never saw the format; expect ≈ 0). If it stays at 0 by 12B tokens the
  agentic share is wasted; it is ≈ 5 % of the spend.
- **Repeated reads.** Sources read more than twice over 45B tokens are capped by the recipe's `repeat`; the
  supply report flags short ones before launch.
- **Measures that do not measure.** HumanEval was silently broken; the function-call and CRUXEval runners are new.
  Each is checked on Qwen3-0.6B-Base or SmolLM2-360M against a published figure before it scores our model.
- **Spot capacity for two nodes.** One node is the fallback at the same cost, twice the time.
- **Licences.** Rows generated by Llama models and by Qwen2.5 under the Qwen licence (72B, 3B) stay out (naming and
  notice terms); the Apache-2.0 Qwen2.5-32B models are allowed (§4, note 1). Closed-model outputs (GPT, Claude) and
  gated sets are left out of this build; each source's licence and generator go in the recipe's notes.
- **Long trajectories, few of them.** Coding-agent runs are 10 – 50 thousand tokens; at 2.2 % of the mix (1B
  tokens) the model sees some 20 – 100 thousand of them. The split pieces keep the task in front of each piece.
