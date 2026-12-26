# JEPA revisited for the 0.5B concept tree (26 December 2026)

Follows the 8 November review (`jepa_vs_concept_memory_20261108.html`, lab `jepa_concept_lab_20261108.html`). The
author parked JEPA on 2026-11-12 ("We should get back in December to this JEPA style models") and asked on
2026-12-26 to revisit it, check the field, and see how the 0.5B (E42) could be trained or up-trained differently,
compared with what E42 and E42a did. Research stance: crazy ideas welcome.

## The short answer

1. **The November verdict still holds and the field moved little:** JEPA on text works only next to the next-word
   loss, gains are modest, and the strongest cases are reasoning and planning targets that the context nearly
   determines. Since 8 November: LLM-JEPA's headline fine-tuning gain (NL-RX 57 → 71) vanishes once its baseline
   is trained to stop (a padding bug; +0.11, p = 0.49 over 5 seeds); a looped or latent reasoner needs a target
   for its latents (4-step arithmetic at 124M: 99.2 % with a per-latent target against 22.5 % without,
   2612.06444); and still nobody has published a JEPA term in continued pretraining of a pretrained LM against an
   equal-compute control — the comparison proposed here would be the first.
2. **Our 0.5B has the exact hole JEPA fills.** Its thinking loop (layers 30 – 37, run 1 – 3 times) is trained only by
   the next-word loss and learned nothing of its own: the loop's gain on sums went from 4.5 standard
   errors at 20B tokens to −2.6 at 60B, the second pass hurts answers given without steps (7.1 SE at the cool-down), and at
   test time 1 / 2 / 3 / 4 passes give GSM8K 5.1 / 5.3 / 5.3 / 5.2. The November review said the same of the E37
   reasoner: "a training signal of its own" is what it lacks.
3. **What E42a taught about up-training:** data beats a teacher at equal dollars (GSM8K 7.2 → 36.2 for the data arm,
   27.3 for Ouro-1.4B distillation, which cost 2.25× a token). Any new signal must be nearly free per token, or it
   loses the same way. A JEPA term on the loop is: its targets come from the same forward pass.
4. **Recommendation (E42b, a flavour of E42): the look-ahead loop.** Each pass of the thinking loop predicts the
   gist of a further piece of the future — pass 1 the next 16 tokens, pass 2 tokens 17 – 64, pass 3 tokens 65 – 256 —
   against the model's own final-layer states, stop-gradient, cosine, next-word loss kept. More passes then mean
   looking further ahead, which gives depth a job. Up-train from a main-stage checkpoint in two arms at equal tokens,
   the E42a recipe with and without the term; free screen at home first, then ≈ $200 on AWS if it passes.

## What we measured (E41, E42, E42a)

| what | result | source |
|---|---|---|
| E41 next-concept loss (140M): the reasoner predicts codes of the next block's concepts (BEST-RQ codebook, cross-entropy, 0.1) | pushed into the states the summaries are read from: +0.015 held-out loss; kept off them: +0.001 – 0.003, never a gain on the cut rows | E41 log 2026-11-27 |
| E41 plan vector added to every token's stream | +0.023 (the part the model does not tolerate) | E41 log 2026-11-27 |
| E42 thinking loop at 141.5M, 1.2B tokens | ties on text; worse on GSM8K computed numbers (10.07 against 8.86 nats) | E42 side run 2026-12-20 |
| E42 thinking loop, 0.5B trunk 20 → 80B | text T2 − T1 0.0015 → 0.0006 bits per byte; sums 4.5 → −2.6 SE; answers without steps worse at T = 2 | E42 log |
| E42 cooled (83B), test-time passes | GSM8K 5.08 / 5.3 / 5.31 / 5.23, MATH-500 8.2 / 8.6 / 9.2 / 9.4 at 1 – 4 passes | E42a "where we stand" |
| E42a pilot: data arm vs Ouro-1.4B teacher (equal dollars) | GSM8K 36.2 vs 27.3, MATH-500 14.0 vs 12.6, MMLU 31.9 vs 29.1 | E42a log 2026-12-25 |
| E42a main stage at 12B (of 45B, undecayed) | GSM8K 1.9 → 18.5, MBPP 1.8 → 7.8, core-7 −1.7; function calls collapsed (When2Call layout) | E42a log 2026-12-26 |

Two lessons for any JEPA bet here: (a) a vector the reasoner writes into every token's stream, or a latent loss that
moves the states the read depends on, costs loss — the term must touch the loop's own states, not the memory's;
(b) at equal dollars, cost per token decides (the teacher lost on cost, not on idea).

## The field since 8 November

Scout pass on 2026-12-26 (arXiv date-filtered search, the ICLR 2027 submissions on OpenReview, GitHub); ids and
first-version dates read from the arXiv pages. "Abstract only" items were not read beyond the abstract.

**What weakened.**
- **LLM-JEPA's main fine-tuning result.** With padding set to the end-of-sequence token, Llama's end-of-turn token is
  masked out of the loss, so the baseline never learns to stop. Fixed (a reserved padding id, Llama-3.2-1B-Instruct,
  NL-RX, 5 seeds): plain fine-tuning 83.74 ± 0.27, LLM-JEPA 83.85 ± 0.51 (pull request #11 on the official repo,
  21 Nov; an independent audit repo reproduces the paper's 57.3 → 71.5 with the bug, and SIGReg on top lowers exact
  match by 0.3 – 10.5). The GSM8K 32.4 → 36.4 claim was not retested. Two-view JEPA fine-tuning now has no solid win.
- **Latent chains of thought as an inference channel** (2612.26220, abstract only): vector-quantising CODI, Coconut
  and SIM-CoT latents to one code per position barely moves accuracy (CODI on Llama-3.2-1B 41.56 against 41.94); a
  fixed prefix reproduces it. The latent rollout seems to matter as a training signal, not as information passed at
  test time. An ICLR 2027 submission ("Does Latent CoT Actually Reason?", 21 configurations) agrees for logic tasks,
  not for arithmetic.
- **Hierarchical and patch models at equal time or data** tie or lose: Clocked HRM at 0.5B is 0.005 bits per byte
  better at equal tokens and behind at equal time (2612.20623, abstract only); byte patches lose 5.2 % to BPE at
  350M (2611.31790, abstract only).

**What strengthened.**
- **Loops need a target of their own** (2612.06444, IEEE BigData 2026): GPT-2 124M on synthetic 4- and 6-step
  arithmetic. Each latent regressing the mean embedding of its chain-of-thought step: 99.2 % (chain of thought
  99.9 %); without that target 22.5 %, below pause tokens (38.3 %); recurrence on raw hidden states without a
  target 30.1 / 46.6 / 60.7 % at 1 / 2 / 4× the training budget. A label-free collapse check (relative-variance
  decay of the latents) flags failure with AUROC 0.89 over 185 runs. This is our thinking loop's situation, and the
  target it used — a step's mean embedding — is the shape of the target proposed below.
- **StepJEPA** (2611.40377, v3 9 Dec): one reasoning step = one latent; predict the next step's latent (MSE to a
  stop-gradient encoding, SIGReg, decoded steps under cross-entropy; < 1 % extra parameters; LoRA on pretrained
  models). GSM8K 45.4 at 124M (chain of thought 48.5, CODI 31.2), 46.7 at 1B (chain of thought 62.0); out of
  distribution iGSM 8-step 80.5 against 55.5; 3.2× fewer forward passes than chain of thought. Fine-tuning on
  GSM8K-Aug, not mid-training; no code.
- **LR-JEPA** (2612.35332): step-sentence embeddings as targets (smooth-L1 + SIGReg) plus an energy head trained by
  temporal differences, planning over imagined states; at 10 – 90M on synthetic deduction it solves longer-than-
  training problems (0.51) where language models and a looped LM get 0.00. Synthetic only.
- **FloMoT** (2612.40371, 24 Dec): Qwen3-0.6B up-trained (4.87B tokens of SFT data) to predict 16-token blocks by
  continuous diffusion, next-token loss kept: HumanEval 52.4 against 50.6, GSM8K 78.9 against 78.0 for the same data
  as plain fine-tuning — but 1.20B trainable weights against 0.44B and 10 denoiser passes a block. A pretrained
  0.6B can be moved to block-level latent prediction; the gain is small and not compute-matched.

**Loops in general.** Looped models "overthink" past their training depth (2611.37814, abstract only: GSM8K −77 %
after standard SFT beyond the trained depth; a < 5M-weight fix loses 0.8). Polyphase looped LMs average K
phase-shifted loop states and beat a looped baseline at equal weights and tokens, with more GSM8K and MATH-500 solved
after the same post-training at ≥ 370M (2612.39608, abstract only). Feeding the top layer's state into the next
token's input saves up to 48 % of compute in a from-scratch equal-compute scaling study at 60 – 271M (2611.20404,
abstract only; code ifm-ai/LoRM, Apache-2.0).

**Still missing.** No JEPA or latent-prediction term in continued pretraining or mid-training of a 0.1 – 8B LM against
an equal-compute "train longer" control on GSM8K / MATH / MBPP / MMLU. Closest: LIFT (2609.38149, abstract only:
next token plus a teacher LM's state at 135M – 1B, ahead at matched tokens, level or ahead at matched compute) and
ULME (2610.30705: an InfoNCE predictive term in post-training at 0.5 – 8B changes generation by nothing, MMLU 76.4
against 76.5). Nothing for text from AMI Labs in the window (Platonic Reasoning, 2611.41696, is a 109M text JEPA as a
bridge to other modalities); a viral "JEPA solved" claim of 13 Dec has no paper or code.

## Mapping onto the 0.5B

| idea | touches | evidence | verdict |
|---|---|---|---|
| **Look-ahead loop**: pass k predicts the gist of the k-th future span (depth = horizon) | thinking loop | the loop has no signal and learned none; loops without a latent target fail where a per-latent step-mean target succeeds (2612.06444: 99.2 against 22.5 %); Future Summary Prediction, NextLat, LoopMTP give latent targets cheaply; H-JEPA's levels predict further ahead | **ADAPT · MAIN BET** |
| Latent chain of thought by self-distillation (CODI-like): the loop at the question's end matches the state the model has at the answer after reading the worked solution | loop, reasoning rows | the loop is worst on answers without steps; CODI matched explicit steps on GSM8K at GPT-2 scale; two views, ≈ 1.3× compute on reasoning rows | ADAPT · SECOND (follow-up if the main bet moves the depth curve; 2612.26220 suggests the gain, if any, comes from training, not from the latents at test time) |
| Next block's concept set, matched by Sinkhorn (November's richer variant) | tree, reasoner | E41's code-histogram version was neutral at 140M | WATCH |
| LLM-JEPA two-view fine-tuning (text ↔ code, question ↔ answer) | whole model | ≈ 2× compute; the 1B audit found nothing significant; its NL-RX gain vanished after the padding fix | REJECT |
| Step-latent reasoner (StepJEPA-like: one latent a reasoning step, decoded on demand) | loop, decoding | GSM8K 15 points under chain of thought at 1B, better out of distribution; fine-tuning only | WATCH (after the look-ahead loop: its heads are the step predictor this would need) |
| Polyphase loop states (average K phase-shifted passes) | thinking loop | beats a looped baseline on GSM8K / MATH-500 at ≥ 370M (abstract only); no target, a second cheap change | WATCH · a separate flavour, never mixed with the main bet |
| Top-layer state fed into the next token's input (latent feedback) | whole stack | up to 48 % compute saved from scratch at 60 – 271M (abstract only) | WATCH · from-scratch only |
| Latent distillation from Ouro's hidden states | whole model | same teacher forward as the KL arm that lost | REJECT |
| Replace next-word loss by latent prediction (LCM-style) | objective | collapses or averages on text in every report | REJECT |
| JEPA energy as a stopping rule for test-time depth (stop when pass k + 1's predicted future agrees with pass k's) | inference | none published for text; cheap once the heads exist | WATCH · free after the main bet |

## The proposal: E42b, the look-ahead loop

**Claim.** The thinking loop learned nothing because nothing asked its passes for different work. If pass k must
predict the gist of the text 16 · 4^(k−1) tokens ahead, the loop becomes a latent rollout — each pass sweeps further
into the future — and extra passes start paying on reasoning: at equal tokens the arm with the term beats the same
recipe without it on GSM8K, and its T = 2 – 3 beat its own T = 1.

**Analogy.** Hippocampal theta sequences: in every theta cycle place cells sweep ahead of the animal's position,
further on later phases — a look-ahead computed in one recurrent circuit, read by planning. Also predictive coding
(higher, slower areas predict further ahead) and H-JEPA's levels.

**Mechanism (sketch, to be pinned in a plan).**
- Anchors: 256 random positions t per 4,096-token row (any row kind; reasoning rows give question ends and step
  ends their natural share).
- Targets: z_k(t) = L2-normalised mean of the final norm's output (the head's input, computed anyway) over the
  window W_k = (t + a_k, t + b_k], with (a, b) = (0, 16), (16, 64), (64, 256); gradient stopped; windows cut at the
  document's end (anchors without a full window skipped).
- Predictor: after loop pass k (k ≤ T, T drawn from {1, 2, 3} as in the trunk), a two-layer MLP g (1,024 → 1,024,
  shared, with the pass embedding as its cue) maps the residual stream at t to ẑ_k(t).
- Loss: next word + λ · mean_k,t (1 − cos(ẑ_k, z_k)), λ = 0.1, ramped from 0 over the first 2 % of the stage.
- Gradient: into the loop's layers and everything below the loop; never into the targets. The memory loop
  (layers 4 – 5) gets the term only through the shared residual stream; if the needle drops, stop the gradient at
  the loop's input (the E41 lesson).
- Anti-collapse: stop-gradient + predictor + the next-word loss anchoring the targets. Watch the effective rank of
  ẑ and z; if ẑ's rank falls below half of z's, add SIGReg (weight 0.05, 256 directions) on ẑ.
- Cost: 256 anchors × ≤ 3 passes through a 2M-weight MLP per row, and three window means: well under 1 % of a step.

**Diagnostics.** Collapse: the label-free relative-variance decay check of 2612.06444 on ẑ across passes, plus the
effective rank. Persistence baseline (predict the last 16 / 48 / 192 tokens' gist instead): the term must beat it
by ≥ 10 % at every horizon. Depth check: pass k on horizon k must beat pass 1 on horizon k (else depth adds nothing).
Test-time depth curve on GSM8K, MATH-500 and the reasoning probes at T = 1 – 4. No-harm: core-7, held-out bits per
byte on the 14 sources, the 64k needle and the far read.

**Protocol (compared with what E42a did).**
1. **Free screen, home cards (≈ 1 day):** from the main stage's last undecayed checkpoint, two short decays of
   0.4B tokens on the main stage's mix, identical rows and seed, with and without the term (Polonez, two cards).
   Pass: the term beats persistence at every horizon and the depth check holds. Kill: it does not.
2. **AWS pilot (≈ $200, the E42a pilot's size):** the same two arms at 3.4B tokens each on the two H100 machines.
   Success: GSM8K strict ≥ 3 points above the control arm (≈ 2.5 SE), or T = 2 / 3 ≥ 2 points above T = 1 on GSM8K
   in the term's arm while the control stays flat; MATH-500 not lower. No harm: core-7 within 1 point, bits per byte
   within 0.005, the 64k needle within 3 points. Kill: GSM8K within 1 point of the control and a flat depth curve.
3. If it passes, the term rides in the long stages and the next mid-training; the CODI-like latent steps follow as
   their own flavour.

**Risks.** Overthinking: looped models degrade past their training depth (2611.37814), so T = 4 is reported but
not judged. The latent may act only during training (2612.26220): the decision rests on GSM8K against the
control at equal tokens, with the depth curve as the second reading. If the final-layer targets drift with the
model, fall back to the window's mean input embedding (2612.06444's target, fixed and collapse-proof). The future is several futures: a mean target averages them (the "centroid" failure); the 16-token
window is nearly determined by the context, the 192-token one is not — if the far horizon's loss stays at the
persistence level, keep horizons 1 – 2 only. The term may just add a little next-token look-ahead the coda
already has (NextLat's lower rank); the depth check is there to catch it. Budget: the E42 cap is $6,000 with the
long stages still to fund; the AWS pilot needs the author's OK.

## Sources

Field (2026-12-26 pass): StepJEPA arXiv 2611.40377 · When Continuous Latent Reasoning Fails 2612.06444 ·
Rethinking Latent Reasoning Methods 2612.26220 · LR-JEPA 2612.35332 · FloMoT 2612.40371 · Polyphase Looped LMs
2612.39608 · Rectifying Latent Dynamics 2611.37814 · Latent Feedback 2611.20404 (github.com/ifm-ai/LoRM) · Clocked HRM
2612.20623 · Byte patches vs BPE 2611.31790 · LIFT 2609.38149 · ULME 2610.30705 · HiLP 2608.05806 · Platonic Reasoning
2611.41696 · LLM-JEPA padding fix: github.com/galilai-group/llm-jepa/pull/11 and the audit repo
github.com/GonzaloFuentes1/llm-jepa-sigreg · ICLR 2027 forums waUSxoLCcz ("Does Latent CoT Actually Reason?") and
OP23G1Ltef (Echo). Earlier sources: the 8 November review's list (LLM-JEPA 2509.14252, LeJEPA 2511.08544, Future
Summary Prediction 2510.14751, NextLat 2511.05963, CODI 2502.21074, LoopMTP 2608.03624, H-JEPA 2610.06805, the JEPA
audit 2605.15394, the JEPA Paradox 2607.23531).

Ours: E41 spec log (2026-11-26 – 27), E42 spec log (2026-12-20 – 25), E42a spec (pilot 2026-12-25, 12B check
2026-12-26), the 8 November review and lab.
