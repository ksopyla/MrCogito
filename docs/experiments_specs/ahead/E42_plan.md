# E42 — Implementation Plan

- **Spec:** [E42_concept_tree_05b.md](E42_concept_tree_05b.md) · **Status:** approved with the spec (2026-12-19 20:35 UTC,
  cap $4,000)
- **Authored by:** `implementation-plan` · for → `research-implement`

## 1. Source & fit
- **Origin:** the E41 concept tree (141.5M, `nn/concept_tree.py`, arm `tree_xl_scan_rr_open`); its test-time carry
  (2026-12-08, `set_tree_carry`) that lifted 4M from 29 to 48 of 56 later digits; GLM-5.4 (second pass reusing the
  first pass's sparse picks, trained); Huginn / Ouro (a looped block with per-pass embeddings, input injection and a
  random loop count per step); arXiv 2611.19042 / 2612.10296 / OLMo 3 Dolmino (traces in pre-training from step 0).
- **Synthesis verdict:** Adapt. Take the trained second-pass reuse (ours keeps the first 64 picks of every earlier
  pass, add mode, discrete choice), the looped upper block with T drawn per step (ours: T ∈ {1,2,3}, zero-init
  pass embeddings and a zero-init per-channel injection gate so T = 1 is the plain stack). Drop Ouro's learned exit
  and Huginn's 32-loop mean (too costly at 150B tokens).
- **Architecture mapping:** reasoning (the thinking loop over the upper block), the memory read (the trained carry
  over the memory loop), the shape (40 × 1,024), the data (traces 15 % of the trunk).
- **Boldness check:** all three new parts are built as the spec states; none is replaced by a safer one. The screen
  (P1) can only drop the thinking loop or the deep-thin shape if it measures no gain (K0).

## 2. Reuse map
| Component | Action | Where |
|---|---|---|
| `PerceiverARLM._run_layers` (prelude → memory loop × R → tail) | extend: the tail runs the thinking loop when `think_loop_layers > 0` | `nn/perceiver_ar_lm.py` ≈ 4700 – 4900 |
| `loop_emb` / `loop_gate` (E33a) | pattern reused for `think_emb` [max(R, 4), H] zeros and `think_gate` [H] zeros | `nn/perceiver_ar_lm.py` ≈ 4129 |
| `_replay_message_state` | generalised: `_replay_attrs(fn, obj, fields)` so a checkpoint recomputation sees the memory-loop pass index the forward saw | `nn/perceiver_ar_lm.py` ≈ 3870 |
| `tree_read_sparse(..., carry=)` / `carried()` | extend: a pass-indexed, replay-safe store; allowed with gradients | `nn/concept_tree.py` ≈ 980, 1157 |
| `ConceptAttention._tree_carry()` | extend: carry from the config (training and eval), with the call's pass index | `nn/perceiver_ar_lm.py` ≈ 3039 |
| `set_tree_carry` | unchanged API (test time on old models); now pass-indexed as well | `nn/concept_tree.py` 901 |
| cached decoder `IncrementalDecoder.run` | extend: per-pass caches `(i, r)` for the thinking block; the carry in the cached path (before S5, not before the trunk) | `nn/incremental.py` ≈ 540 – 600 |
| `PerceiverARConfig`, `ModelArguments`, `_plain_loop_kwargs` | new fields (defaults = off) | `nn/perceiver_ar_lm.py`, `training/concept_pretraining_args.py`, `training/concept_pretraining_factories.py` |
| `SIZES`, `ARMS` | new sizes `m490d`, `m505w`, `s138d`; arms `e42`, `e42_think`, `e42_carry` | `scripts/run_e33n.py` |
| mix builder | extend: a `trace` source kind (question / reasoning / answer, think tags and templates removed, 13-gram decontamination against the reported tests) | `scripts/build_m21_mix.py`, `data/mix_recipes/m21_mix_v6.json`, `infra/aws/jobs/m21v6_data_build.sh` |
| launch chain, money guard | reuse as is | `infra/aws/launch.sh`, `keep_running.sh`, a new `infra/aws/jobs/e42_trunk.sh` modelled on `e41_cpt.sh` |

## 3. Forward pass (tensor shapes, the 0.5B at a 4k trunk row)
Symbols: B rows, S = 4,096 tokens, H = 1,024, V = 49,152, h = 16 query heads of 64, one key/value head of 64.
```
(B, S)        → embed (49,152 × 1,024 table, up-projection to H) → (B, S, H)
layers 0–3    local, 128-token windows, push U-net skips             → (B, S, H)
memory loop   r = 0..3: x += loop_emb[r]; layers 4 (tree read) + 5 (local), tied
              tree read pass r: opened 512 + carried ≤ 64·r tokens (pass-indexed store) + summaries → (B, S, h, 64)
layers 6–29   local (skips popped from layer 20 on)                   → (B, S, H)
thinking loop T drawn per step ∈ {1,2,3} (same on every card): xin = x;
              pass t: x += think_emb[t]; if t ≥ 1: x += think_gate ⊙ xin; layers 30–37 with a fresh copy of the
              skips each pass                                         → (B, S, H)
layers 38–39  local; final norm; tied head                            → (B, S, V) chunked CE (never materialised)
```
The memory loop is as built (E33a code path); only the carry changes. The thinking loop sits in the tail.
Per token compute at T = 2: 54 layer passes; parameters 489.8M (meta count).

## 4. Inputs & data
- **Trunk `m21mix_v6`** (rows of 4,096): the nine v5 trunk sources reused from `s3://…/data/m21mix_v5/` (copied from the
  laptop, as the node role cannot copy S3-to-S3), weights × 0.85, each read at most 1.2 times over 150B tokens
  (v5 holds 106.9B; 127.5B needed) — no rebuild of the web sources; plus the trace sources at 15 %: maths 50 %,
  code 25 %, science and general 25 %, ≈ 22.5B tokens. The builder writes `mix.json` with the same phases format.
- **Trace kind:** one document per problem, `Question:\n…\n\nReasoning:\n…\n\nAnswer:\n…`; `<think>` tags, chat
  templates and role markers removed; OpenThoughts3 rows whose reasoning never closes dropped; at most 2 solutions per
  problem (OpenMathReasoning); Llama-Nemotron rows kept only for DeepSeek-R1 generators; decontamination: any document
  sharing a 13-gram with an ARC / SciQ / HellaSwag / PIQA / Winogrande / LAMBADA / GSM8K / MATH-500 test item dropped.
- **Decay and long stages:** v5's sources (copied) plus the trace sources packed into long rows (N7), built later
  (during the trunk).
- **Screen proxy (P1):** v6's trunk at 0.6B tokens (the same mix), from the same build, on Odra.
- **Collator:** the trainer's existing packed-row loader with documents' ids (unchanged).

## 5. Loss & training objective
Next-token cross-entropy (chunked, z-loss 1e-4, soft cap 30) as every E41 run; no auxiliary loss. The tree's row mix
of the arm (`tree_xl_scan_rr_open` in the trunk: every row the normal read; the decay / long stages
`testread40`: two fifths summaries-only). The thinking loop trains only through the final loss at the drawn T.

## 6. Config & launch
New fields (all off by default, so every old config and checkpoint builds as before):
```python
# sketch — PerceiverARConfig / ModelArguments
think_loop_layers: int = 0        # layers in the thinking block (0 = off)
think_loop_start: int = -1        # first layer of the block (-1: leave a 2-layer coda: n - layers - 2)
think_loop_rounds: int = 1        # T at training ("fixed") or its largest value ("uniform")
think_loop_draw: str = "fixed"    # "uniform": T ~ U{1..rounds} per training forward, the same on every card
think_loop_eval_rounds: int = 0   # T at evaluation (0 = think_loop_rounds); `_think_rounds_override` sets it per call
tree_carry: int = 0               # the trained carry: keep the first n opened tokens of each earlier memory-loop pass
tree_carry_mode: str = "add"      # "add" | "replace" (as set_tree_carry)
tree_carry_upto: int = 2
```
Sizes (`scripts/run_e33n.py`): `m490d` hidden 1,024, e 1,024, pre 4, stack 35 (+1 reading layer = 40), ffn 2,816,
tied, vocab 49,152; `m505w` hidden 1,536, 18 layers; `s138d` (screen) hidden 576, e 576, pre 4, stack 27 (32
layers), ffn fitted to ≈ 138M. Arms: `e42` = `tree_xl_scan_rr_open` + thinking loop (8 layers, rounds 3, uniform,
eval 2) + `tree_carry` 64 add; `e42_think` = the loop without the carry (screen); `e42_carry` = the carry alone.

Launch (trunk): `infra/aws/launch.sh e42-trunk <hours> infra/aws/jobs/e42_trunk.sh claude/tree-05b-8ec331 p5.48xlarge`
through `keep_running.sh` with the money guard at the cap; the job calls the `e38_board.sh` → `e38_full.sh` →
`e33n_run.sh` chain with `SIZE=m490d ARM=e42 MIX=m21mix_v6`.

## 7. Tests & smoke
- `tests/test_think_loop.py`: T = 1 with zero-init embeddings and gate equals the plain stack exactly (K4, < 1e-4 on
  the loss, max-abs on logits); T = 2, 3 differ; gradients reach `think_emb` and `think_gate` at T ≥ 2 and every
  parameter has a grad (or a zero) at T = 1 (DDP); the draw is a function of the step counter only; gradient
  checkpointing on vs off gives the same loss and gradients.
- `tests/test_tree_carry.py` (extend): the carry with keep 0 equals no carry (K4); the trained carry's loss and
  gradients are equal with and without layer checkpointing and with chunked recomputation (the replay-safe store);
  a carried place's key receives a gradient; test-time `set_tree_carry` gives the same outputs as before on a fixed
  seed (add and replace).
- Mac smoke (MPS, < 10 min): `tiny` size, arm `e42`, 50 steps on a v5 validation shard, loss finite and falling.
- Odra pipeline check (one card, 20 min): `s138d` × `e42_think` on the real mix, tokens/s and memory.

## 8. Risks & tradeoffs
- **The draw desynchronises cards** (different T → different graphs, a DDP hang). Cheapest signal: the 2-card Odra
  screen; T comes from the shared forward counter, as `_tree_step`.
- **The carry's recomputation reads a later pass's picks** (wrong gradients, silent). Signal: the checkpoint on / off
  test; the store refuses a write that differs from the stored picks of the same pass (assert in tests only).
- **H100 speed** unknown (never timed): P2 before launch re-prices the cost table; at < 300k tokens/s the trunk is cut
  to fit the cap, not the decay or long stage.
- **Traces at 15 % cost short skill** (2612.10296: −5.5 to −9.6 on language understanding at 42 %). Signal: K2 at 40B.
- **Repetition 1.2×** of the v5 trunk: inside the published harmless range (Muennighoff et al. 2023: up to 4 epochs
  ≈ fresh data).

## 9. Code sketches
```python
# sketch — the tail with the thinking loop (both code paths of _run_layers end with it)
def run_tail(x, skips, start, stop):
    a, b = self.think_span                    # [a, b) or None
    if not a or not (start <= a < b <= stop):
        for i in range(start, stop): x = run_layer(i, x, skips); return x
    for i in range(start, a): x = run_layer(i, x, skips)
    T, xin, s0 = self._think_rounds(), x, list(skips)
    for t in range(T):
        x = x + self.think_emb[min(t, len(self.think_emb) - 1)].to(x.dtype)
        if t: x = x + self.think_gate.to(x.dtype) * xin
        s = list(s0)
        for i in range(a, b): x = run_layer(i, x, s)
    if T == 1: x = x + 0.0 * self.think_gate.sum().to(x.dtype)   # DDP: every parameter in the graph
    skips[:] = s
    for i in range(b, stop): x = run_layer(i, x, skips)
    return x

# sketch — the pass-indexed carry store (nn/concept_tree.py carried())
# store[(s0, s1)] = {pass: (top_p, top_ok)}; pass r reads passes < r (or < upto for replace) and writes its own
# entry only when absent, so a recomputation (layer checkpoint, _SparseChunk backward) sees what the forward saw.
```
