"""Perceiver AR v2 — one global causal read, deep window-N stack, every token trained (E18).

Family `perceiver_ar`, selected via `model_family=perceiver_ar` in the shared training
entrypoint. Spec: docs/experiments_specs/ahead/E18_perceiver_ar_v2_baseline.md.

Training-time structure (all layers share one block; only the attention *pattern* differs):

    ids ─► tiny factorized embedding (e=256) + hashed 2/3-gram tables ─► MLP up-proj ─► x0
        ─► [swa(pre_window)] × pre_layers          # local pre-encoder: contextualize the history
        ─► [full causal]     × global_layers        # exclusive (E21) or raw (E18) global read+FFN
        ─► [swa(block)]      × stack_layers         # deep local processing over the last N tokens
        ─► RMSNorm ─► chunked soft-capped lm_head + CE (+ z-loss)

`par_mode="dense"` turns every layer into `full` with zero pre-layers (the matched control).

Attention backends: `sdpa` (explicit boolean mask; reference / tests), `flex`
(torch.nn.attention.flex_attention block masks; default on Ampere), `flash`
(flash-attn varlen; Hopper fast path for packed inputs — wired, optional dependency).

Hooks for the family (config fields only — no parameters unless enabled):
  * `write_back_hook` (E19): a zero-init projection from latent states into the global
    layer's K/V space, exposed via `prefix_kv()` / `global_kv_space` so latent thoughts and
    agent messages (E21) can be appended to the prefix cache.
  * `block_attention_mode` (E20): `causal` (E18) | `bidirectional` (block-diffusion adaptation).
  * `message_boundary_token_id` / `message_compress_ratio` (E21): a reserved token splits a
    row into sender | receiver. Local layers and n-gram tables treat the boundary as a
    document start; the global read lets receivers see the prefix only as `KVCompressor`
    slots (one per `ratio` tokens, in the read's own K/V space). Complete homogeneous
    blocks only by default; `message_pool_remainder` also pools the incomplete last sender
    block. `message_slots_inplace` writes slots into sender prefix positions (KV_LEN=S).
    `message_inplace_raw_kv` (requires inplace) copies token K/V into those positions
    instead of compressor slots; the exclusive `~replace` mask still hides uncompressed
    remainder.     `message_identity_slots` bypasses learned `u`/`delta` so each slot is a
    frozen mean of the r tokens in the block (r=1: hard copy of token K/V after `k_norm`;
    not last-token copy). `message_pack_stride` (default 0 = off) drops exclusive
    leftover sender tokens vs N-token packs tiled to end at QUERY (left leftover
    after BOS). r=1 identity otherwise keeps every sender token, so `--message_pool_remainder`
    is a no-op at r=1; this flag is how incomplete leftover tokens are dropped vs kept
    as identity slots (`message_pool_remainder` keeps them). E18-loadable.
    `message_keep_local_swa` (default off) keeps exclusive slots on
    the global read but does not treat QUERY as a SWA/n-gram document start — the local
    window still sees raw prefix tokens that fall inside the sliding window.
    `message_raw_window` (default 0 = full causal) limits the global read's raw keys to a
    causal window of that many tokens, so the slots are the only long-range path and the
    whole model is linear in length (the long-context length ladder).
    `message_extra_slot_attends` (default 0) re-reads the *same* exclusive slot K/V
    with queries updated by the previous hop — extra attends *inside one* Attention,
    not a second global Block and not DNA `--hops`. Off by
    default (`id=-1`) so E18 checkpoints stay byte-identical.
    `global_layers` (default 1) is the count of sequential full Attention+FFN
    blocks after the pre-encoder. `global_layers=2` is a second exclusive
    (E21) or raw (E18) global read+FFN over that layer's own slot/prefix K/V —
    distinct from `--stack_layers` (SWA) and from extra hops inside one Attention.
    `message_update_slot_kv` (default off) rewrites exclusive slot K/V from the
    post-attend residual before each extra hop (queries *and* slot keys update).
    Extra=0 is unchanged either way; still not the full raw prefix.
    `message_global_anchors` (default `none`) leaks a *sparse* set of extra
    tokens into the exclusive global read. `query_nbhd`: a few sender tokens
    immediately before QUERY (already r=1 replace slots). `query_side`: QUERY
    itself plus a small window *after* the message boundary (receiver-side
    type request; not prefix replace slots). `type_marks`:
    `keymark`/`decoy`/`spanmark`/`hop`/`mark`. `key_spans` (E27): the DNA
    *key* tokens after each sender `keymark` (not the mark, not `*val`).
    Those positions join exclusive slot K/V as **raw** keys; at r>1 the
    compressor does not overwrite them (identity `b` + pooled `a`). The rest
    of the prefix stays exclusive (not E18 raw KV). `prefix_kv(as_message=True)`
    returns those slots.
    `message_prefix_ae` (E26, default off) adds a weak linear head that
    reconstructs each complete sender block's token ids from that block's
    slot. Compressor `u`/`delta` see AE gradients only when
    `message_prefix_ae_stopgrad_answer` (default on) detaches slots on the
    exclusive read. E18 checkpoints stay byte-identical with both flags off.
    `message_write` (E30, default `block_mean`): `block_mean` is E21's
    `KVCompressor`; `sw_perceiver` writes overlapping Perceiver banks
    (`SlidingWindowPerceiverCompressor`, K learned queries per window,
    stride < W, no mean residual). Concat exclusive path only. Off by
    default so E18/E21 checkpoints stay byte-identical.
    `message_write="latent_memory"` (E31): a separate writer branch (`nn/latent_memory.py`)
    reads the token embeddings, writes `lm_latents` addressed latents per overlapping
    window from two-way context (`lm_context`: page encoder | BiXT rounds) and hands them to
    the global read as precomputed slots (`MessageCtx.slots`). The main path is unchanged.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from nn.latent_memory import LM_CONTEXTS, LatentMemoryWriter, lm_geometry, window_pick


def _memlog(tag: str) -> None:
    """E41 (2026-12-01): with E41_MEMLOG set, the CUDA memory held and the peak so far, at a named point."""
    if os.environ.get("E41_MEMLOG") and torch.cuda.is_available():
        print(f"[memlog] {tag}: held {torch.cuda.memory_allocated() / 2**30:.2f} GiB, peak "
              f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)

logger = logging.getLogger(__name__)

# Sparse exclusive-plus-anchors (E21). Default `none` is prior exclusive slots.
# `query_nbhd` = sender tokens immediately before QUERY (prefix; r=1 slots).
# `query_side` = QUERY + window after the boundary (receiver; not prefix slots).
# `key_spans` = DNA key-field tokens after each sender keymark (E27 hybrid b).
MESSAGE_GLOBAL_ANCHORS = (
    "none", "query_nbhd", "query_side", "type_marks", "query_nbhd+type", "key_spans",
)
MESSAGE_QUERY_NBHD_DEFAULT = 4  # sender-before or QUERY-plus-after window
MESSAGE_WRITES = ("block_mean", "sw_perceiver", "latent_memory")
SWP_BANK_DEFAULT = 32
SWP_COVERAGE_DEFAULT = 8
SWP_OVERLAP_DEFAULT = 0.25  # stride = (1 - overlap) * window → 192/256 in the notes

# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------


class PerceiverARConfig(PretrainedConfig):
    model_type = "perceiver_ar"

    def __init__(
        self,
        vocab_size: int = 128256,
        hidden_size: int = 1280,
        intermediate_size: int = 3456,
        token_embedding_dim: int = 256,
        # pattern
        par_mode: str = "perceiver",          # "perceiver" | "dense"
        pre_layers: int = 2,
        pre_window: int = 1024,
        global_layers: int = 1,
        global_positions: Optional[tuple[int, ...]] = None,  # explicit layer indices of the global read(s)
        stack_layers: int = 20,
        block: int = 4096,                    # N — window of the stack layers
        # heads / positions
        num_attention_heads: Optional[int] = None,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        rope_theta: float = 500000.0,
        nope_every: int = 4,                  # every k-th stack layer has no RoPE (SmolLM3); 0 = off
        global_nope: bool = False,            # global read(s) without RoPE: content-only retrieval (iRoPE-style)
        global_logit_scale: str = "none",     # "log": q *= s*log(n_visible) on full layers (SSMax; anti-dilution);
                                              # "log_floor" (E41 2026-12-06): q *= max(1, s*log(n_visible)) - the
                                              # read unchanged up to global_scale_ref, sharper past it
        global_scale_ref: int = 8192,         # n at which the log scale equals 1 at init (s = 1/log(ref))
        # input
        ngram_orders: tuple[int, ...] = (2, 3),
        ngram_buckets: int = 131072,
        value_embed_layers: tuple[int, ...] = (0, 7, 14),
        value_embed_dim: int = 64,
        # head / loss
        logit_softcap: float = 30.0,
        z_loss: float = 1e-4,
        chunked_ce_block_size: int = 2048,
        use_liger: bool = True,
        # backend / hooks
        attn_backend: str = "flex",           # "sdpa" | "flex" | "flash"
        attn_pad_multiple: int = 2048,
        block_attention_mode: str = "causal", # "causal" | "bidirectional" (E20)
        swa_sink: bool = False,               # windowed layers may also attend to the document's first token
        write_back_hook: bool = False,        # E19 — adds write_back_proj params when True
        message_boundary_token_id: int = -1,  # E21 — reserved id that splits sender | receiver (-1 = off)
        message_compress_ratio: int = 16,     # E21 — prefix tokens per message slot (1 = uncompressed, arm U)
        message_pool_remainder: bool = False, # E21 — pool the incomplete last sender block (default: complete blocks only)
        message_slots_inplace: bool = False,  # E21 — write slots into sender prefix positions (KV_LEN=S; default concat)
        message_inplace_raw_kv: bool = False,  # E21 — inplace: token K/V at replace positions (skip compressor values)
        message_identity_slots: bool = False,  # E21 — freeze mean-pool at any r; bypass u/delta
        message_pack_stride: int = 0,  # E21 — exclusive leftover vs N-token packs ending at QUERY (0=off)
        message_keep_local_swa: bool = False,  # E21 — local SWA/n-grams still see across QUERY
        message_raw_window: int = 0,  # >0: the global read's raw keys are a causal window (memory is the only long path)
        message_extra_slot_attends: int = 0,  # E21 — extra exclusive attends over frozen slots
        message_read_rounds: int = 1,     # E33 — tied read→update rounds of the global block (slots frozen after round 1)
        message_round_aux: float = 0.0,   # E33 — weight of per-round targets (round r predicts chain node r+1)
        message_loop_rounds: int = 1,     # E33a — tied loop of [global read + span layers]; 1 = today's stack
        message_loop_span: int = 1,       # E33a — layers after the global read inside the loop
        message_loop_inject: str = "none",  # E33a — "prelude": add the prelude output back each loop (gated)
        message_loop_exit_aux: float = 0.0,  # E33a — weight of each non-final loop exit's CE
        message_loop_exit_targets: str = "progress",  # E33a — "progress" (round targets) | "answer" (labels)
        message_loop_name_aux: float = 0.0,  # E33 — weight: each loop state names its whole node at the decision position
        message_loop_name_len: int = 0,  # E33 — letters per node name for the name head (the chain's key_len)
        message_loop_read_aux: float = 0.0,  # text multi-hop (2026-10-17) — weight of the per-round read target
        message_loop_exit_mask: str = "all",  # text multi-hop — loop exits score "all" labels or only "answers"
        message_loop_read_target: str = "page",  # text multi-hop — read target on a page's notes or the span's "note"s
        message_loop_name_lens: float = 0.0,  # E33q — weight: round r names hop r's output word (its tokens) at the
                                              #   question's decision position, read through the shared LM head
        message_loop_feedback: str = "none",  # E33q — "soft": round r's LM-head distribution, re-embedded with the
                                              #   shared token table and input layer, is added to round r+1 (gate from 0)
        message_loop_feedback_temp: float = 1.0,  # E33q — softmax temperature of that re-embedding
        message_loop_control: str = "none",  # E33c — "question": each round reads its next relation from the question
                                             #   (MAC control unit over the last `window` tokens, gate from 0)
        message_loop_control_window: int = 48,  # E33c — tokens before (and at) each position the control reads
        message_loop_control_dim: int = 128,  # E33c — control state width (split over the control heads)
        message_loop_control_heads: int = 4,  # E33c — control heads, each with its own pointer into the question
        message_loop_control_words: str = "embed",  # E33c — what the control reads: "embed" (the input layer: one
                                                    #   vector per word, the same at every "teacher of") | "prelude"
        lm_writer_input: str = "table",   # notebook writer input: "table" (the shared token table, E31-E33) | "embed"
                                          #   (the decoder's whole input layer: the writer and reader share one encoding)
        message_update_slot_kv: bool = False,  # E21 — rewrite exclusive slot K/V between extra hops
        message_global_anchors: str = "none",  # E21 — sparse raw keys joining exclusive slot K/V
        message_anchor_token_ids: tuple[int, ...] = (),  # type-mark / keymark ids
        message_anchor_window: int = MESSAGE_QUERY_NBHD_DEFAULT,  # nbhd width (query_nbhd / query_side)
        message_anchor_key_len: int = 0,  # E27 — key-span length (0 = treat as 2)
        message_prefix_ae: bool = False,  # E26 — weak prefix-block reconstruction from slots
        message_prefix_ae_weight: float = 0.0,
        message_prefix_ae_stopgrad_answer: bool = True,  # compressor sees AE grads only
        message_write: str = "block_mean",  # E30 — "block_mean" (E21) | "sw_perceiver"
        swp_bank_size: int = SWP_BANK_DEFAULT,
        swp_coverage: int = SWP_COVERAGE_DEFAULT,
        swp_window: int = 0,              # 0 → coverage * bank_size
        swp_stride: int = 0,              # 0 → round((1 - overlap) * window)
        swp_n_heads: int = 0,             # 0 → max(4, num_attention_heads)
        swp_query_dim: int = 0,           # 0 → max(head_dim, 4 * token_embedding_dim)
        swp_auto_fit: bool = True,        # shrink K so n_windows≥2 on short seq
        swp_slot_pos: str = "page",       # E30 slot RoPE position: "page" end | "boundary" (the QUERY; length-invariant)
        lm_context: str = "page_bidir",   # E31 — "page_bidir" | "bixt"
        lm_window: int = 256,             # E31 — fixed geometry (no auto-shrink)
        lm_stride: int = 192,
        lm_latents: int = 32,
        lm_latent_dim: int = 512,
        lm_heads: int = 8,                # per-latent heads, never averaged
        lm_writer_dim: int = 256,
        lm_enc_layers: int = 2,           # page_bidir only
        lm_rounds: int = 2,               # latent read rounds (bixt: latent⇄token rounds)
        lm_competition: bool = True,      # softmax over latents per token, then renormalise
        lm_null_latent: bool = False,     # one latent the reader never sees
        lm_readback_aux: float = 0.0,     # text multi-hop (2026-10-17): each note's value names the tokens it read
        lm_key_grad: str = "full",        # text multi-hop: "detach" = key-side losses do not move what a latent reads;
                                          # "address" = detach + the key's own read of the page
        lm_reader_tokens: int = 5,        # reader K/V entries per latent (m)
        lm_pos_prior: bool = True,        # per-latent sub-page prior at init
        lm_addr: str = "window_start",    # latent address: "window_start" sinusoid | "none" (length-invariant)
        lm_slot_pos: str = "read",        # slot RoPE position: "read" (what it read) | "boundary" (the QUERY) | "scaled"
                                          #   | "mixed" | "reader" (E31c: no slot rotation, met by the un-rotated query)
        message_override: str = "real",  # E31c control: "none" = the model is built and trained without slots
        lm_read: str = "exclusive",       # E31c — "exclusive" (only tokens after QUERY read earlier sides) |
                                          #   "closed" (every token reads the windows closed at or before it: text)
        slot_pos_ref: int = 2048,         # "scaled" slot positions: max query–slot distance (order kept, length-invariant)
        lm_read_topk: int = 0,            # E33n — top-k note read (LSA-style selection on notes): each query and head reads
                                          #   only its k best visible notes (by its own score, chosen without gradient)
                                          #   plus the raw window; 0 = every visible note (E31c / E33)
        lm_note_age: str = "none",        # E33d — page distance on the note read, outside the key: "none" | "log" | "linear"
                                          #   (score −= s_h · f((pos(t) − slot_pos) / unit), s_h per head, starts at 0)
        lm_note_age_unit: int = 0,        # E33d — tokens per distance unit; 0 = lm_stride (one page step)
                                          # E33e — lm_note_age="rank": f = log(1 + soft count of NEWER notes that match the
                                          #   query about as well as its best note), so a lone fact pays nothing at any length
        lm_note_rank_margin: float = 1.0, # E33e — a note "matches" when its score is within ~margin of the best note's
        lm_note_rank_sharp: float = 2.0,  # E33e — steepness of that match gate: σ(sharp · (score − best + margin))
        lm_note_age_init: str = "",       # E33g — per-head starting strengths, comma-separated (one value = every head,
                                          #   fewer than the heads = the last heads); "" = 0 on every head (E33d / E33e)
        lm_note_age_learn: bool = True,   # E33g — False keeps those strengths fixed (order heads that cannot fade)
        lm_note_order_gate: bool = False,  # E33i — order on demand: the order term × σ(w·x_t + b) per reader position
                                           #   (w = 0, b = −2 at the start), so a question can turn order up while story
                                           #   text keeps it off; one learned switch instead of one scalar per head
        lm_note_rank_gate: str = "own",   # E33g2 — "own": each head counts matches by its own score; "content": by the
                                          #   mean score of the strength-0 heads (the asked person's notes), for all heads
        lm_count_heads: int = 0,          # E33h — count heads beside the global read (summing read; 0 = off)
        lm_count_max: int = 10,           # E33h — the counts coded as a soft one-hot over 0..lm_count_max
        lm_count_aux: float = 0.0,        # E33k — weight: each count head's sum at a count question's decision position
                                          #   must equal the true number of visits (read-target quads, round base 100)
        lm_note_key: str = "writer",      # E33p — "tied": a note's key in the read is κ_n = Σ_t A[t,n] k_t / Σ_t A[t,n],
                                          #   the writer-assignment-weighted mean of the reading layer's own raw keys
        lm_open: str = "none",            # E33p — "notes": each query opens the raw tokens of its best notes' members;
                                          #   "pages": of its best whole pages; "none" = notes are read as gist only
        lm_open_k: int = 0,               # E33p — notes (or pages) each query chooses
        lm_open_cap: int = 512,           # E33p — opened raw tokens per query, at most
        lm_note_read: str = "gist",       # E33t — "index": the notes only choose what opens; they are not keys of the read
        lm_filing: str = "argmax",        # E33t — "balanced": Sinkhorn-balanced assignment, ≤ lm_filing_cap tokens per note
        lm_filing_iters: int = 3,         # E33t — Sinkhorn iterations of the balanced filing
        lm_filing_cap: int = 16,          # E33t — most tokens filed under one note
        lm_open_score: str = "sum_softmax",  # E33t — "max_cos": cosine of query and note key, best query head
        lm_open_new_per_pass: bool = False,  # E33t — a loop pass may not open notes the query opened in earlier passes
        lm_open_levels: int = 1,          # E33t — 2: a query keeps its best pages first, then chooses among their notes
        lm_open_pages: int = 16,          # E33t — pages kept by the two-level search
        lm_sinks: int = 0,                # E33t — learned empty slots in the catalogue read (a key and a value each)
        lm_index_loss: float = 0.0,       # E33t — weight of the index loss (note scores predict the read's mass)
        lm_index_queries: int = 256,      # E33t — sampled query positions per row and pass for the index loss
        lm_index_negatives: int = 32,     # E33t — sampled unchosen notes per query in the index loss
        par_global_read: str = "dense",   # E33p — "lsa": LSA's released flat read on the global layer (nn/lsa_buckets.py)
        lsa_window: int = 512,            # LSA read: raw window
        lsa_sinks: int = 4,               # LSA read: first tokens of each document, always read
        lsa_block: int = 512,             # LSA read: keys per clustered block
        lsa_bucket: int = 8,              # LSA read: average keys per bucket (buckets per block = block / bucket)
        lsa_pool: int = 4,                # LSA read: neighbouring keys summed into one pool before the merges
        lsa_bucket_cap: int = 16,         # LSA read: most keys a bucket may hold
        lsa_top_k: int = 512,             # LSA read: keys each query takes beyond its sinks and window
        lsa_width: int = 0,               # LSA read: buckets each query ranks, at most (0 = 2 · top_k / bucket)
        # E37 concept memory (par_global_read="concept", nn/concept_memory.py): encoder → reasoner → decoder read
        concept_block: int = 512,         # E37: keys per clustered block (the window covers the query's block + one)
        concept_per_block: int = 64,      # E37: concepts per block (balanced soft k-means on the unit keys)
        concept_iters: int = 3,           # E37: k-means rounds (each a Sinkhorn-balanced plan)
        concept_tau: float = 0.05,        # E37: assignment temperature
        concept_sinks: int = 4,           # E37: first tokens of each document, always read
        concept_top_k: int = 512,         # E37: member tokens each query opens exactly, at most
        concept_width: int = 0,           # E37: concepts each query ranks for opening (0 = 2 · top_k · per_block / block)
        concept_summaries: bool = True,   # E37: every concept not opened enters the read as one summary entry
        concept_variance: bool = True,    # E37: the summary logit's second-order term |q|² σ² / 2d
        concept_sum_len: int = 0,         # E37: length scale of the summaries' weight past this row length (0 = off)
        concept_reasoner_layers: int = 0,  # E37: transformer layers of the concept reasoner (0 = none)
        concept_reasoner_dim: int = 512,  # E37: reasoner width
        concept_reasoner_heads: int = 8,  # E37: reasoner heads
        concept_reasoner_loops: int = 2,  # E37: reasoner loops (input injection each loop)
        # E41 the concept tree (nn/concept_tree.py): levels of summaries over the concept read, a top-down read with
        # budgets, a reasoner over the tree. All off = the concept read, unchanged.
        concept_tree: bool = False,       # E41: build the levels above the concepts and read top-down
        tree_probes: int = 8,             # E41: nodes per container at every level ≥ 2
        tree_fan: int = 8,                # E41: child containers per container (level ≥ 3)
        tree_follow: int = 0,             # E41: nodes a query follows per level outside training (0 = all: flat)
        tree_route: str = "lookahead",    # E41: the choice's score: lookahead (summed concept mass) | descent (own)
        tree_row_mix: str = "",           # E41: training rows' reads "normal,bounded,cut" shares ("" = all normal)
        tree_row_draw: str = "row",       # E41: the read is drawn per row, or per step (the same on every row and card)
        tree_train_follow: int = 16,      # E41: nodes followed per level in a bounded training row
        tree_reasoner_layers: int = 0,    # E41: layers of the reasoner over the tree's nodes (0 = none)
        tree_reasoner_dim: int = 512,     # E41: its width
        tree_reasoner_heads: int = 8,     # E41: its heads
        tree_reasoner_loops: int = 2,     # E41: its loops (input injection each loop)
        tree_plan: bool = False,          # E41: the reasoner's plan vector per block, added to the token stream
        tree_reasoner_keys: bool = True,  # E41: the reasoner also corrects the summaries' keys (False: values only)
        tree_aux_detach: bool = False,    # E41: the extra losses do not reach the token layers (node states detached)
        tree_plan_from: str = "state",    # E41: the plan is read from the reasoned state, or from the predictor (pred)
        tree_wide: bool = False,          # E41: wide summaries: a learned linear read of a node's mean state gives
                                          # every query head its own value slice (hidden → heads · head_dim, zero start)
        tree_predict_ahead: int = 1,      # E41: the block the next-concept prediction is about (b + this)
        tree_scan: bool = False,          # E41: tokens are opened from the best concepts of the whole row (every
                                          # concept scored, as the concept read chooses); the tree bounds the summaries
        tree_span: int = 0,               # E41 (experimental, top-down read): an opened token brings this many
                                          # tokens after it (a fact is a run of tokens)
        tree_rerank: int = 0,             # E41 (with tree_scan, top-down read): the scan's best n concepts are put in
                                          # the order of their best member token's own score before tokens are opened
        tree_sparse: bool = False,        # E41: the top-down read (a query scores only the children of the nodes it
                                          # followed: rows of any length); training rows are all bounded, by descent
        tree_token_update: bool = False,  # E41: opened tokens carry their concept's value correction
        tree_next_concept: float = 0.0,   # E41: weight of the next-concept loss (0 = no predictor)
        tree_codes_coarse: int = 1024,    # E41: codebook of the level-2 nodes
        tree_codes_fine: int = 4096,      # E41: codebook of the concepts
        tree_code_dim: int = 64,          # E41: width of the fixed random projection the codes live in
        tree_route_loss: float = 0.0,     # E41: weight of "a node's own estimate = its concepts' summed estimate"
        tree_route_queries: int = 256,    # E41: queries per row that loss samples
        tree_sum_distill: float = 0.0,    # E41: weight of the summaries-only read regressing the normal read's output
        tree_kl_distill: float = 0.0,     # E41: weight of the summaries-only forward's next-token KL to the normal one
        tree_kl_positions: int = 1024,    # E41: positions per row that KL is taken at (with a far past)
        tree_kl_split: bool = False,      # E41: the KL student pass backpropagates after the normal pass (one GPU)
        tree_closed_read: str = "drawn",  # E41: summaries-only training reads (cut rows, KL student): drawn | sumonly
        tree_carry: int = 0,              # E42: the trained carry - each memory-loop pass also reads the first n tokens
                                          # every earlier pass of the same forward opened (gradient through them)
        tree_carry_mode: str = "add",     # E42: "add" (beside the pass's own choice) | "replace" (passes >= upto read
                                          # only the first passes' places), as nn.concept_tree.set_tree_carry
        tree_carry_upto: int = 2,         # E42: with "replace", the passes that choose
        think_loop_layers: int = 0,       # E42: layers of the thinking loop over the upper block (0 = off)
        think_loop_start: int = -1,       # E42: its first layer (-1: n - think_loop_layers - 2, a two-layer coda)
        think_loop_rounds: int = 1,       # E42: passes T at training ("fixed") or the largest T ("uniform")
        think_loop_draw: str = "fixed",   # E42: "uniform": T ~ U{1..rounds} per training forward, the same on every card
        think_loop_eval_rounds: int = 0,  # E42: T at evaluation (0 = think_loop_rounds)
        kd_teacher: str = "",             # E42a: next-token distillation from a frozen teacher with this tokenizer
                                          # (a Hub id or a folder, nn/kd_teacher.py; "" = off)
        kd_weight: float = 0.0,           # E42a: weight of KL(teacher || student) added to the loss (0 = off)
        kd_positions: int = 1024,         # E42a: positions per row the KL is taken at
        kd_teacher_loops: int = 0,        # E42a: a looped teacher's passes (Ouro's total_ut_steps; 0 = its own)
        kd_loop_matched: bool = False,    # E42a: the student's T-pass forward is pulled toward the teacher's exit
                                          # after T passes (the last exit when T is larger), not always the last
        kd_loop_offset: int = 0,          # E42a: with kd_loop_matched, the exit after T + offset passes
        norm_cast_weight: bool = False,   # E42 speed: RMS norms cast their weight to the input's dtype (bf16 under
                                          # autocast), so the fused kernel runs instead of five elementwise ones
        tree_row_mix_end: str = "",       # E41: the row mix at the last training step ("" = tree_row_mix throughout);
                                          # the shares move linearly from tree_row_mix at the first step to this
        tree_gap_weight: float = 0.0,     # E41: summaries-only rows' next-token loss weighted per token by
                                          # min(exp(gap), this), gap = its summaries-only loss - the normal read's
                                          # (a no-grad second pass); weights scaled to mean 1; 0 = off
        tree_anchor_kl: float = 0.0,      # E41: weight of the rows not read summaries-only's next-token KL to a frozen
                                          # copy of the model at its first training step (tests' normal read); 0 = off
        tree_anchor_positions: int = 1024,  # E41: positions per row that anchor KL is taken at
        # E40 (docs/experiments_specs/done_failed/E40_depth_mixed_read.md, nn/depth_mix.py): DeepCrossAttention's GRN-v3
        # mixes over the stream's depth increments for a layer's query, key and value inputs. "read" = the reading
        # layer's runs only (every loop pass), "dca2" = 2-DCA on every layer run. Exact identity at initialisation.
        par_depth_mix: str = "none",
        # E39 living concepts (par_global_read="living", nn/living_concepts.py): contiguous spans + document-wide
        # concepts; the read shares concept_sinks / concept_top_k / concept_summaries / concept_variance / concept_sum_len
        living_stride: int = 512,         # E39: tokens per stride (the window is the query's stride + the one before)
        living_span_max: int = 16,        # E39: longest span, tokens
        living_span_cap: int = 128,       # E39: most spans per stride (forced + natural cuts)
        living_span_target: float = 8.0,  # E39: mean span length the cut threshold θ is held at in training
        living_found_target: float = 0.125,  # E39: share of spans founding a concept the join threshold λ is held at
        living_keep: int = 32,            # E39: concepts kept by the first level of the search
        living_width: int = 256,          # E39: spans a query opens, at most
        living_levels: int = 2,           # E39: 1 = spans only (every span its own concept, flat), 2 = + concepts
        living_search: str = "two_level",  # E39: "flat" = every visible span competes (test switch)
        living_score: str = "match",      # E39: "mass" = + log n, the concept read's choice rule (test switch; with
                                          # living_levels 1 it is the concept read with span labels, exactly)
        living_servo: bool = True,        # E39: the thresholds' controllers act in training
        living_theta: float = 0.49,       # E39: starting cut threshold (cosine of adjacent first-pass keys; P1)
        living_lam: float = 0.65,         # E39: starting join threshold (cosine of span and concept centres; P3)
        living_servo_step: float = 1e-3,  # E39: a threshold's largest move per training forward
        # E37c two-agent split training (docs/experiments_specs/done_failed/E37c_two_agent_split_training.md): rows are cut
        # at random points in training. A local layer reads its own side of a cut only; layers with the full pattern
        # (the reading layer) keep reading the whole document. Off by default; nothing is cut in eval unless asked.
        par_cut_gap_min: int = 0,         # E37c: shortest gap between cuts, tokens
        par_cut_gap_max: int = 0,         # E37c: longest gap (0 = no cuts); gaps are log-uniform in [min, max]
        par_cut_prob: float = 1.0,        # E37c: share of training rows that are cut
        init_std: float = 0.02,
        zero_init_residuals: bool = True,    # False: warm attn.wo / mlp.down (needed at 512+)
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        lm_head_tied: bool = False,          # 2026-11-14: the output reuses the input token table through a projection
        **kwargs,
    ):
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.token_embedding_dim = token_embedding_dim
        self.lm_head_tied = bool(lm_head_tied)
        self.par_mode = par_mode
        self.pre_layers = pre_layers
        self.pre_window = pre_window
        self.global_layers = global_layers
        self.global_positions = tuple(int(p) for p in global_positions) if global_positions else None
        self.stack_layers = stack_layers
        self.block = block
        self.num_attention_heads = num_attention_heads or (hidden_size // head_dim)
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.nope_every = nope_every
        self.global_nope = bool(global_nope)
        self.global_logit_scale = global_logit_scale
        self.global_scale_ref = int(global_scale_ref)
        self.ngram_orders = tuple(int(o) for o in ngram_orders)
        self.ngram_buckets = ngram_buckets
        self.value_embed_layers = tuple(int(l) for l in value_embed_layers)
        self.value_embed_dim = value_embed_dim
        self.logit_softcap = logit_softcap
        self.z_loss = z_loss
        self.chunked_ce_block_size = chunked_ce_block_size
        self.use_liger = use_liger
        self.attn_backend = attn_backend
        self.attn_pad_multiple = attn_pad_multiple
        self.block_attention_mode = block_attention_mode
        self.swa_sink = swa_sink
        self.write_back_hook = write_back_hook
        self.message_boundary_token_id = int(message_boundary_token_id)
        self.message_compress_ratio = int(message_compress_ratio)
        self.message_pool_remainder = bool(message_pool_remainder)
        self.message_slots_inplace = bool(message_slots_inplace)
        self.message_inplace_raw_kv = bool(message_inplace_raw_kv)
        self.message_identity_slots = bool(message_identity_slots)
        self.message_pack_stride = int(message_pack_stride)
        self.message_keep_local_swa = bool(message_keep_local_swa)
        self.message_raw_window = int(message_raw_window)
        self.message_extra_slot_attends = int(message_extra_slot_attends)
        self.message_read_rounds = int(message_read_rounds)
        self.message_round_aux = float(message_round_aux)
        self.message_loop_rounds = int(message_loop_rounds)
        self.message_loop_span = int(message_loop_span)
        self.message_loop_inject = str(message_loop_inject or "none")
        self.message_loop_exit_aux = float(message_loop_exit_aux)
        self.message_loop_exit_targets = str(message_loop_exit_targets or "progress")
        self.message_loop_name_aux = float(message_loop_name_aux)
        self.message_loop_name_len = int(message_loop_name_len)
        self.message_loop_read_aux = float(message_loop_read_aux)
        self.message_loop_exit_mask = str(message_loop_exit_mask or "all")
        self.message_loop_read_target = str(message_loop_read_target or "page")
        self.message_loop_name_lens = float(message_loop_name_lens or 0.0)
        self.message_loop_feedback = str(message_loop_feedback or "none")
        self.message_loop_feedback_temp = float(message_loop_feedback_temp or 1.0)
        self.message_loop_control = str(message_loop_control or "none")
        self.message_loop_control_window = int(message_loop_control_window or 48)
        self.message_loop_control_dim = int(message_loop_control_dim or 128)
        self.message_loop_control_heads = int(message_loop_control_heads or 4)
        self.message_loop_control_words = str(message_loop_control_words or "embed")
        self.lm_writer_input = str(lm_writer_input or "table")
        if self.lm_writer_input not in ("table", "embed"):
            raise ValueError("lm_writer_input must be 'table' or 'embed'")
        self.message_update_slot_kv = bool(message_update_slot_kv)
        self.message_global_anchors = str(message_global_anchors or "none")
        self.message_anchor_token_ids = tuple(int(x) for x in (message_anchor_token_ids or ()))
        self.message_anchor_window = int(message_anchor_window)
        self.message_anchor_key_len = int(message_anchor_key_len)
        self.message_prefix_ae = bool(message_prefix_ae)
        self.message_prefix_ae_weight = float(message_prefix_ae_weight)
        self.message_prefix_ae_stopgrad_answer = bool(message_prefix_ae_stopgrad_answer)
        self.message_write = str(message_write or "block_mean")
        self.swp_bank_size = int(swp_bank_size)
        self.swp_coverage = int(swp_coverage)
        self.swp_window = int(swp_window)
        self.swp_stride = int(swp_stride)
        self.swp_n_heads = int(swp_n_heads)
        self.swp_query_dim = int(swp_query_dim)
        self.swp_auto_fit = bool(swp_auto_fit)
        self.lm_context = str(lm_context)
        self.lm_window = int(lm_window)
        self.lm_stride = int(lm_stride)
        self.lm_latents = int(lm_latents)
        self.lm_latent_dim = int(lm_latent_dim)
        self.lm_heads = int(lm_heads)
        self.lm_writer_dim = int(lm_writer_dim)
        self.lm_enc_layers = int(lm_enc_layers)
        self.lm_rounds = int(lm_rounds)
        self.lm_competition = bool(lm_competition)
        self.lm_null_latent = bool(lm_null_latent)
        self.lm_reader_tokens = int(lm_reader_tokens)
        self.lm_readback_aux = float(lm_readback_aux)
        self.lm_key_grad = str(lm_key_grad)
        self.lm_pos_prior = bool(lm_pos_prior)
        self.lm_addr = str(lm_addr)
        self.lm_slot_pos = str(lm_slot_pos)
        self.lm_read = str(lm_read)
        self.message_override = str(message_override)
        self.swp_slot_pos = str(swp_slot_pos)
        self.slot_pos_ref = int(slot_pos_ref)
        self.lm_read_topk = int(lm_read_topk or 0)
        self.lm_note_age = str(lm_note_age or "none")
        self.lm_note_age_unit = int(lm_note_age_unit or 0)
        self.lm_note_rank_margin = float(lm_note_rank_margin)
        self.lm_note_rank_sharp = float(lm_note_rank_sharp)
        self.lm_note_age_init = str(lm_note_age_init or "")
        self.lm_note_age_learn = bool(lm_note_age_learn)
        self.lm_note_rank_gate = str(lm_note_rank_gate or "own")
        self.lm_note_order_gate = bool(lm_note_order_gate)
        self.lm_count_heads = int(lm_count_heads or 0)
        self.lm_count_max = int(lm_count_max)
        self.lm_count_aux = float(lm_count_aux or 0.0)
        self.lm_note_key = str(lm_note_key or "writer")
        self.lm_open = str(lm_open or "none")
        self.lm_open_k = int(lm_open_k or 0)
        self.lm_open_cap = int(lm_open_cap)
        self.lm_note_read = str(lm_note_read or "gist")
        self.lm_filing = str(lm_filing or "argmax")
        self.lm_filing_iters = int(lm_filing_iters)
        self.lm_filing_cap = int(lm_filing_cap)
        self.lm_open_score = str(lm_open_score or "sum_softmax")
        self.lm_open_new_per_pass = bool(lm_open_new_per_pass)
        self.lm_open_levels = int(lm_open_levels or 1)
        self.lm_open_pages = int(lm_open_pages)
        self.lm_sinks = int(lm_sinks or 0)
        self.lm_index_loss = float(lm_index_loss or 0.0)
        self.lm_index_queries = int(lm_index_queries)
        self.lm_index_negatives = int(lm_index_negatives)
        self.par_global_read = str(par_global_read or "dense")
        self.lsa_window = int(lsa_window)
        self.lsa_sinks = int(lsa_sinks)
        self.lsa_block = int(lsa_block)
        self.lsa_bucket = int(lsa_bucket)
        self.lsa_pool = int(lsa_pool)
        self.lsa_bucket_cap = int(lsa_bucket_cap)
        self.lsa_top_k = int(lsa_top_k)
        self.lsa_width = int(lsa_width or 0) or (2 * self.lsa_top_k // max(self.lsa_bucket, 1))
        self.concept_block = int(concept_block)
        self.concept_per_block = int(concept_per_block)
        self.concept_iters = int(concept_iters)
        self.concept_tau = float(concept_tau)
        self.concept_sinks = int(concept_sinks)
        self.concept_top_k = int(concept_top_k)
        self.concept_width = int(concept_width or 0) or max(
            1, 2 * self.concept_top_k * self.concept_per_block // max(self.concept_block, 1))
        self.concept_summaries = bool(concept_summaries)
        self.concept_variance = bool(concept_variance)
        self.concept_sum_len = int(concept_sum_len or 0)
        self.concept_reasoner_layers = int(concept_reasoner_layers or 0)
        self.concept_reasoner_dim = int(concept_reasoner_dim)
        self.concept_reasoner_heads = int(concept_reasoner_heads)
        self.concept_reasoner_loops = int(concept_reasoner_loops)
        self.concept_tree = bool(concept_tree)
        self.tree_probes = int(tree_probes)
        self.tree_fan = int(tree_fan)
        self.tree_follow = int(tree_follow or 0)
        self.tree_route = str(tree_route or "lookahead")
        self.tree_row_mix = str(tree_row_mix or "")
        self.tree_row_draw = str(tree_row_draw or "row")
        self.tree_train_follow = int(tree_train_follow)
        self.tree_reasoner_layers = int(tree_reasoner_layers or 0)
        self.tree_reasoner_dim = int(tree_reasoner_dim)
        self.tree_reasoner_heads = int(tree_reasoner_heads)
        self.tree_reasoner_loops = int(tree_reasoner_loops)
        self.tree_plan = bool(tree_plan)
        self.tree_reasoner_keys = bool(tree_reasoner_keys)
        self.tree_aux_detach = bool(tree_aux_detach)
        self.tree_plan_from = str(tree_plan_from or "state")
        self.tree_wide = bool(tree_wide)
        self.tree_sparse = bool(tree_sparse)
        self.tree_scan = bool(tree_scan)
        self.tree_span = int(tree_span or 0)
        self.tree_rerank = int(tree_rerank or 0)
        self.tree_predict_ahead = int(tree_predict_ahead or 1)
        self.tree_token_update = bool(tree_token_update)
        self.tree_next_concept = float(tree_next_concept or 0.0)
        self.tree_codes_coarse = int(tree_codes_coarse)
        self.tree_codes_fine = int(tree_codes_fine)
        self.tree_code_dim = int(tree_code_dim)
        self.tree_route_loss = float(tree_route_loss or 0.0)
        self.tree_route_queries = int(tree_route_queries)
        self.tree_sum_distill = float(tree_sum_distill or 0.0)
        self.tree_kl_distill = float(tree_kl_distill or 0.0)
        self.tree_kl_positions = int(tree_kl_positions or 1024)
        self.tree_kl_split = bool(tree_kl_split)
        self.tree_closed_read = str(tree_closed_read or "drawn")
        self.tree_carry = int(tree_carry or 0)
        self.tree_carry_mode = str(tree_carry_mode or "add")
        self.tree_carry_upto = int(tree_carry_upto or 2)
        self.think_loop_layers = int(think_loop_layers or 0)
        self.think_loop_start = int(-1 if think_loop_start is None else think_loop_start)
        self.think_loop_rounds = int(think_loop_rounds or 1)
        self.think_loop_draw = str(think_loop_draw or "fixed")
        self.think_loop_eval_rounds = int(think_loop_eval_rounds or 0)
        self.kd_teacher = str(kd_teacher or "")
        self.kd_weight = float(kd_weight or 0.0)
        self.kd_positions = int(kd_positions or 1024)
        self.kd_teacher_loops = int(kd_teacher_loops or 0)
        self.kd_loop_matched = bool(kd_loop_matched)
        self.kd_loop_offset = int(kd_loop_offset or 0)
        self.norm_cast_weight = bool(norm_cast_weight)
        self.tree_row_mix_end = str(tree_row_mix_end or "")
        self.tree_gap_weight = float(tree_gap_weight or 0.0)
        self.tree_anchor_kl = float(tree_anchor_kl or 0.0)
        self.tree_anchor_positions = int(tree_anchor_positions or 1024)
        self.par_depth_mix = str(par_depth_mix or "none")
        self.living_stride = int(living_stride)
        self.living_span_max = int(living_span_max)
        self.living_span_cap = int(living_span_cap)
        self.living_span_target = float(living_span_target)
        self.living_found_target = float(living_found_target)
        self.living_keep = int(living_keep)
        self.living_width = int(living_width)
        self.living_levels = int(living_levels)
        self.living_search = str(living_search or "two_level")
        self.living_score = str(living_score or "match")
        self.living_servo = bool(living_servo)
        self.living_theta = float(living_theta)
        self.living_lam = float(living_lam)
        self.living_servo_step = float(living_servo_step)
        self.par_cut_gap_min = int(par_cut_gap_min or 0)
        self.par_cut_gap_max = int(par_cut_gap_max or 0)
        self.par_cut_prob = float(par_cut_prob)
        self.init_std = init_std
        self.zero_init_residuals = bool(zero_init_residuals)
        # Bookkeeping consumed by the shared entrypoint / W&B init / eval routing.
        self.checkpoint_family = "perceiver_ar"
        self.pretraining_objective = "causal_lm"
        self.concept_num = 0
        self.hidden_act = "silu"       # SwiGLU (informational; the entrypoint logs it)
        self.norm_type = "rmsnorm"
        self.max_sequence_length = kwargs.get("max_sequence_length", None)
        self._validate()
        self.num_hidden_layers = self.total_layers

    def _validate(self):
        if self.par_mode not in {"perceiver", "dense"}:
            raise ValueError(f"par_mode must be 'perceiver' or 'dense', got {self.par_mode!r}")
        if self.num_attention_heads % self.num_kv_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_kv_heads")
        if self.num_attention_heads * self.head_dim > 4 * self.hidden_size:
            raise ValueError("num_attention_heads*head_dim is implausibly large vs hidden_size")
        if self.attn_backend not in {"sdpa", "flex", "flash"}:
            raise ValueError(f"unknown attn_backend {self.attn_backend!r}")
        if self.block_attention_mode not in {"causal", "bidirectional"}:
            raise ValueError("block_attention_mode must be 'causal' or 'bidirectional'")
        if self.global_logit_scale not in {"none", "log", "log_floor"}:
            raise ValueError("global_logit_scale must be 'none', 'log' or 'log_floor'")
        if self.global_scale_ref < 2:
            raise ValueError("global_scale_ref must be >= 2")
        if self.global_layers < 1 and self.par_mode == "perceiver":
            logger.warning("perceiver mode with global_layers=0: a purely local model (ablation only)")
        if self.global_positions is not None:
            n = self.pre_layers + self.global_layers + self.stack_layers
            if len(self.global_positions) != self.global_layers:
                raise ValueError("global_positions must list exactly global_layers indices")
            if len(set(self.global_positions)) != len(self.global_positions):
                raise ValueError("global_positions must be distinct")
            if any(p < 0 or p >= n for p in self.global_positions):
                raise ValueError(f"global_positions must lie in [0, {n})")
        if self.message_compress_ratio < 1:
            raise ValueError("message_compress_ratio must be >= 1")
        if self.message_pack_stride < 0:
            raise ValueError("message_pack_stride must be >= 0")
        if self.message_extra_slot_attends < 0:
            raise ValueError("message_extra_slot_attends must be >= 0")
        if self.message_read_rounds < 1:
            raise ValueError("message_read_rounds must be >= 1")
        if self.message_loop_rounds < 1:
            raise ValueError("message_loop_rounds must be >= 1")
        if self.message_loop_inject not in ("none", "prelude"):
            raise ValueError("message_loop_inject must be 'none' or 'prelude'")
        if self.message_loop_exit_targets not in ("progress", "answer"):
            raise ValueError("message_loop_exit_targets must be 'progress' or 'answer'")
        if self.message_loop_exit_mask not in ("all", "answers"):
            raise ValueError("message_loop_exit_mask must be 'all' or 'answers'")
        if self.message_loop_read_target not in ("page", "note"):
            raise ValueError("message_loop_read_target must be 'page' or 'note'")
        if self.message_loop_control not in ("none", "question"):
            raise ValueError("message_loop_control must be 'none' or 'question'")
        if self.message_loop_control != "none":
            if self.message_loop_rounds < 2:
                raise ValueError("message_loop_control needs message_loop_rounds >= 2")
            if self.message_loop_control_words not in ("embed", "prelude"):
                raise ValueError("message_loop_control_words must be 'embed' or 'prelude'")
            if self.message_loop_control_window < 2:
                raise ValueError("message_loop_control_window must be >= 2")
            if self.message_loop_control_heads < 1 or self.message_loop_control_dim % self.message_loop_control_heads:
                raise ValueError("message_loop_control_dim must be a multiple of message_loop_control_heads")
        if self.message_loop_rounds > 1:
            if self.message_read_rounds > 1:
                raise ValueError("message_loop_rounds and message_read_rounds (E33) are exclusive")
            if self.par_mode != "perceiver" or self.global_layers != 1:
                raise ValueError("message_loop_rounds needs par_mode='perceiver' with exactly one global layer")
            n_layers = self.pre_layers + self.global_layers + self.stack_layers
            gi = self.global_layer_index
            if self.message_loop_span < 0 or gi + 1 + self.message_loop_span > n_layers:
                raise ValueError(f"message_loop_span must keep the loop inside the stack (<= {n_layers - gi - 1})")
        if self.think_loop_layers > 0:
            a, b = self.think_span()
            if self.par_mode != "perceiver":
                raise ValueError("think_loop_layers needs par_mode='perceiver'")
            lo = self.global_layer_index + 1 + (self.message_loop_span if self.message_loop_rounds > 1 else 0)
            if a < lo or b > self.pre_layers + self.global_layers + self.stack_layers:
                raise ValueError(f"the thinking loop [{a}, {b}) must sit above the reading layer and its loop "
                                 f"(first layer >= {lo}) inside the stack")
            if self.think_loop_rounds < 1 or self.think_loop_draw not in ("fixed", "uniform"):
                raise ValueError("think_loop_rounds >= 1, think_loop_draw fixed | uniform")
        if self.kd_weight < 0 or self.kd_positions < 1 or self.kd_teacher_loops < 0 or self.kd_loop_offset < 0:
            raise ValueError("kd_weight >= 0, kd_positions >= 1, kd_teacher_loops >= 0, kd_loop_offset >= 0")
        if self.kd_weight > 0 and not self.kd_teacher:
            raise ValueError("kd_weight > 0 needs kd_teacher (a Hub id or a folder)")
        if self.kd_loop_matched and self.think_loop_layers <= 0:
            raise ValueError("kd_loop_matched pairs the thinking loop's passes with the teacher's: it needs "
                             "think_loop_layers > 0")
        if self.tree_carry < 0 or self.tree_carry_mode not in ("add", "replace") or self.tree_carry_upto < 1:
            raise ValueError("tree_carry >= 0, tree_carry_mode add | replace, tree_carry_upto >= 1")
        if self.message_global_anchors not in MESSAGE_GLOBAL_ANCHORS:
            raise ValueError(
                f"message_global_anchors must be one of {MESSAGE_GLOBAL_ANCHORS}, "
                f"got {self.message_global_anchors!r}"
            )
        if self.message_anchor_window < 0:
            raise ValueError("message_anchor_window must be >= 0")
        if self.message_anchor_key_len < 0:
            raise ValueError("message_anchor_key_len must be >= 0")
        if self.message_prefix_ae_weight < 0:
            raise ValueError("message_prefix_ae_weight must be >= 0")
        if self.message_prefix_ae and not self.message_enabled:
            raise ValueError("message_prefix_ae needs message_boundary_token_id >= 0")
        if self.message_write not in MESSAGE_WRITES:
            raise ValueError(
                f"message_write must be one of {MESSAGE_WRITES}, got {self.message_write!r}"
            )
        if self.swp_bank_size < 1:
            raise ValueError("swp_bank_size must be >= 1")
        if self.swp_coverage < 1:
            raise ValueError("swp_coverage must be >= 1")
        if self.swp_window < 0 or self.swp_stride < 0:
            raise ValueError("swp_window and swp_stride must be >= 0 (0 = derive)")
        if self.swp_n_heads < 0 or self.swp_query_dim < 0:
            raise ValueError("swp_n_heads and swp_query_dim must be >= 0 (0 = derive)")
        if self.message_write == "sw_perceiver":
            if not self.message_enabled:
                raise ValueError("message_write='sw_perceiver' needs message_boundary_token_id >= 0")
            if self.message_slots_inplace:
                raise ValueError("sw_perceiver uses concat slots; message_slots_inplace is not 1:1")
            if self.message_identity_slots:
                raise ValueError("sw_perceiver has no mean-pool identity; leave message_identity_slots off")
            if self.message_prefix_ae:
                raise ValueError("message_prefix_ae is a block-mean write (E26); not defined for sw_perceiver")
            if self.swp_slot_pos not in ("page", "boundary", "scaled", "mixed"):
                raise ValueError(f"swp_slot_pos must be page / boundary / scaled / mixed, got {self.swp_slot_pos!r}")
        if self.message_override not in ("real", "none", "swapped", "raw"):
            raise ValueError(f"message_override must be real / none / swapped / raw, got {self.message_override!r}")
        if self.lm_read not in ("exclusive", "closed"):
            raise ValueError(f"lm_read must be 'exclusive' or 'closed', got {self.lm_read!r}")
        if self.lm_read == "closed" and self.message_write != "latent_memory":
            raise ValueError("lm_read='closed' is the E31 text read; it needs message_write='latent_memory'")
        if self.message_write == "latent_memory":
            if not self.message_enabled:
                raise ValueError("message_write='latent_memory' needs message_boundary_token_id >= 0 "
                                 "(or lm_read='closed', which needs no question boundary)")
            if self.message_slots_inplace or self.message_identity_slots or self.message_prefix_ae:
                raise ValueError("latent_memory uses concat slots; inplace / identity / prefix_ae do not apply")
            if self.lm_context not in LM_CONTEXTS:
                raise ValueError(f"lm_context must be one of {LM_CONTEXTS}, got {self.lm_context!r}")
            if min(self.lm_window, self.lm_stride, self.lm_latents, self.lm_heads,
                   self.lm_writer_dim, self.lm_reader_tokens) < 1:
                raise ValueError("lm_window/stride/latents/heads/writer_dim/reader_tokens must be >= 1")
            if self.lm_latent_dim % self.lm_heads != 0:
                raise ValueError("lm_latent_dim must be divisible by lm_heads")
            if self.lm_stride > self.lm_window:
                raise ValueError("lm_stride must be <= lm_window (windows must tile the book)")
            if self.lm_addr not in ("window_start", "none"):
                raise ValueError(f"lm_addr must be 'window_start' or 'none', got {self.lm_addr!r}")
            if self.lm_slot_pos not in ("read", "boundary", "scaled", "mixed", "reader"):
                raise ValueError(
                    f"lm_slot_pos must be read / boundary / scaled / mixed / reader, got {self.lm_slot_pos!r}"
                )
            if self.message_extra_slot_attends or self.message_update_slot_kv:
                raise ValueError("latent_memory: extra slot attends are not defined (read once; E31a reads per layer)")
            if self.lm_note_age not in ("none", "log", "linear", "rank"):
                raise ValueError(f"lm_note_age must be none / log / linear / rank, got {self.lm_note_age!r}")
            if self.lm_note_rank_sharp <= 0:
                raise ValueError("lm_note_rank_sharp must be > 0")
            if self.lm_note_age_unit < 0:
                raise ValueError("lm_note_age_unit must be >= 0 (0 = lm_stride)")
            if self.lm_note_age != "none" and self.lm_slot_pos != "reader":
                raise ValueError("lm_note_age measures from each note's read position: it needs lm_slot_pos='reader'")
        if getattr(self, "lm_note_age", "none") != "none" and self.message_write != "latent_memory":
            raise ValueError("lm_note_age (E33d) is a latent-memory read option; it needs message_write='latent_memory'")
        if self.lm_read_topk < 0:
            raise ValueError("lm_read_topk must be >= 0 (0 = read every visible note)")
        if self.lm_read_topk > 0:
            if self.message_write != "latent_memory" or self.lm_read != "closed":
                raise ValueError("lm_read_topk (E33n) selects among notes: it needs message_write='latent_memory' and "
                                 "lm_read='closed'")
            if self.lm_note_age != "none" or int(getattr(self, "lm_count_heads", 0) or 0) > 0:
                raise ValueError("lm_read_topk is not combined with lm_note_age / lm_count_heads (scores would differ)")
        self._validate_e33p()
        if self.message_raw_window < 0:
            raise ValueError("message_raw_window must be >= 0 (0 = full causal raw keys)")
        if self.message_raw_window and self.message_slots_inplace:
            raise ValueError("message_raw_window applies to the concat read, not inplace slots")
        if self.message_enabled:
            if self.message_boundary_token_id >= self.vocab_size:
                raise ValueError("message_boundary_token_id must be a vocabulary id")
            if self.par_mode != "perceiver" or self.global_layers < 1:
                raise ValueError("the message boundary needs perceiver mode with >= 1 global read layer")
            if self.attn_backend == "flash":
                raise ValueError("message boundary is not expressible with the flash backend; use flex or sdpa")
            for tid in self.message_anchor_token_ids:
                if tid < 0 or tid >= self.vocab_size:
                    raise ValueError("message_anchor_token_ids must be vocabulary ids")

    def _validate_e33p(self):
        """E33p: tied note keys, the opened read, and LSA's read on the global layer (plan §6)."""
        if self.lm_note_key not in ("writer", "tied"):
            raise ValueError(f"lm_note_key must be writer | tied, got {self.lm_note_key!r}")
        if self.lm_open not in ("none", "notes", "pages"):
            raise ValueError(f"lm_open must be none | notes | pages, got {self.lm_open!r}")
        if self.lm_open_k < 0 or not 1 <= self.lm_open_cap <= 32767:
            raise ValueError("lm_open_k must be >= 0 and lm_open_cap in [1, 32767]")
        if self.lm_open != "none":
            if self.lm_open_k < 1:
                raise ValueError("lm_open needs lm_open_k >= 1")
            if self.lm_note_key != "tied":
                raise ValueError("lm_open needs lm_note_key='tied' (the notes are the index)")
            if self.message_raw_window <= 0:
                raise ValueError("lm_open needs message_raw_window > 0 (opened tokens lie beyond the window)")
        if self.lm_note_key == "tied":
            need = {
                "message_write='latent_memory'": self.message_write == "latent_memory",
                "lm_read='closed'": self.lm_read == "closed",
                "lm_competition=True": bool(self.lm_competition),
                "lm_null_latent=False": not bool(self.lm_null_latent),
                "lm_reader_tokens=1": int(self.lm_reader_tokens) == 1,
                "lm_slot_pos='reader'": self.lm_slot_pos == "reader",
                "global_nope=True": bool(self.global_nope),
                "lm_read_topk=0": self.lm_read_topk == 0,
                "lm_note_age='none'": self.lm_note_age == "none",
                "lm_count_heads=0": self.lm_count_heads == 0,
                "message_read_rounds=1": self.message_read_rounds == 1,
                "attn_backend != flash": self.attn_backend != "flash",
            }
            bad = [k for k, ok in need.items() if not ok]
            if bad:
                raise ValueError("lm_note_key='tied' (E33p) needs " + ", ".join(bad))
        # E33t: the catalogue read (spec docs/experiments_specs/ahead/E33t_catalogue_read.md)
        if self.lm_note_read not in ("gist", "index"):
            raise ValueError(f"lm_note_read must be gist | index, got {self.lm_note_read!r}")
        if self.lm_filing not in ("argmax", "balanced"):
            raise ValueError(f"lm_filing must be argmax | balanced, got {self.lm_filing!r}")
        if self.lm_open_score not in ("sum_softmax", "max_cos"):
            raise ValueError(f"lm_open_score must be sum_softmax | max_cos, got {self.lm_open_score!r}")
        if self.lm_open_levels not in (1, 2) or self.lm_open_pages < 1:
            raise ValueError("lm_open_levels must be 1 or 2 and lm_open_pages >= 1")
        if self.lm_sinks < 0 or self.lm_index_loss < 0 or self.lm_index_queries < 1 or self.lm_index_negatives < 0:
            raise ValueError("lm_sinks, lm_index_loss, lm_index_negatives >= 0 and lm_index_queries >= 1")
        e33t = {
            "lm_note_read='index'": self.lm_note_read == "index",
            "lm_filing='balanced'": self.lm_filing == "balanced",
            "lm_open_score='max_cos'": self.lm_open_score == "max_cos",
            "lm_open_new_per_pass": self.lm_open_new_per_pass,
            "lm_open_levels=2": self.lm_open_levels == 2,
        }
        used = [k for k, on in e33t.items() if on]
        if used and self.lm_open != "notes":
            raise ValueError(", ".join(used) + " need lm_open='notes' (E33t)")
        if (self.lm_sinks > 0 or self.lm_index_loss > 0) and self.lm_note_read != "index":
            raise ValueError("lm_sinks and lm_index_loss need lm_note_read='index' (E33t)")
        if self.lm_filing == "balanced":
            if self.lm_filing_iters < 0 or self.lm_filing_cap < 1 or self.lm_filing_cap > 511:
                raise ValueError("lm_filing_iters >= 0 and lm_filing_cap in [1, 511]")
            if self.lm_filing_cap * int(self.lm_latents) < int(self.lm_window):
                raise ValueError("lm_filing_cap · lm_latents must be >= lm_window (every token needs a note)")
        if self.par_global_read not in ("dense", "lsa", "concept", "living"):
            raise ValueError(f"par_global_read must be dense | lsa | concept | living, got {self.par_global_read!r}")
        if self.par_global_read == "living":
            if self.message_enabled:
                raise ValueError("par_global_read='living' (E39) is its own memory: turn the message boundary off")
            if not self.global_nope or self.num_kv_heads != 1:
                raise ValueError("par_global_read='living' needs global_nope=True and num_kv_heads=1")
            if self.attn_backend == "flash" or self.par_mode != "perceiver" or self.global_layers < 1:
                raise ValueError("par_global_read='living' needs perceiver mode with a global layer, flex or sdpa")
            if not 2 <= self.living_stride <= 512 or self.living_stride % self.living_span_max:
                raise ValueError("living_stride in [2, 512] (member rank code), a multiple of living_span_max")
            if self.living_span_cap <= self.living_stride // self.living_span_max or self.living_span_cap > 511:
                raise ValueError("living_span_cap must be > living_stride / living_span_max (room for natural cuts)")
            if self.attn_backend == "flex" and self.living_stride % 128:
                raise ValueError("the flex living read needs living_stride in whole 128-token blocks")
            if self.living_levels not in (1, 2) or self.living_search not in ("two_level", "flat"):
                raise ValueError("living_levels in (1, 2), living_search two_level | flat")
            if self.living_score not in ("match", "mass"):
                raise ValueError("living_score match | mass")
            if self.living_keep < 1 or self.living_width < 1 or not 1 <= self.concept_top_k <= 32767:
                raise ValueError("living_keep >= 1, living_width >= 1, concept_top_k in [1, 32767]")
            if not (self.living_span_target >= 1 and 0 < self.living_found_target <= 1):
                raise ValueError("living_span_target >= 1, living_found_target in (0, 1]")
        if self.par_global_read == "concept":
            if self.message_enabled:
                raise ValueError("par_global_read='concept' (E37) is its own memory: turn the message boundary off")
            if not self.global_nope or self.num_kv_heads != 1:
                raise ValueError("par_global_read='concept' needs global_nope=True and num_kv_heads=1")
            if self.attn_backend == "flash" or self.par_mode != "perceiver" or self.global_layers < 1:
                raise ValueError("par_global_read='concept' needs perceiver mode with a global layer, flex or sdpa")
            if self.concept_block % self.concept_per_block or self.concept_block > 511 * self.concept_per_block:
                raise ValueError("concept_per_block must divide concept_block")
            if self.concept_block > 512:
                raise ValueError("concept_block must be <= 512 (member rank code, nn.exact_read)")
            if not 1 <= self.concept_top_k <= 32767 or self.concept_sinks < 0 or self.concept_iters < 1:
                raise ValueError("concept_top_k in [1, 32767], concept_sinks >= 0, concept_iters >= 1")
            if self.concept_reasoner_layers and self.concept_reasoner_dim % self.concept_reasoner_heads:
                raise ValueError("concept_reasoner_heads must divide concept_reasoner_dim")
        if self.concept_tree:  # E41
            if self.par_global_read != "concept":
                raise ValueError("concept_tree (E41) extends par_global_read='concept'")
            if self.tree_probes < 1 or self.concept_per_block % self.tree_probes or self.tree_fan < 2:
                raise ValueError("tree_probes must divide concept_per_block; tree_fan >= 2")
            if self.tree_row_draw not in ("row", "step"):
                raise ValueError(f"tree_row_draw must be row | step, got {self.tree_row_draw!r}")
            if self.tree_route not in ("lookahead", "descent"):
                raise ValueError(f"tree_route must be lookahead | descent, got {self.tree_route!r}")
            if self.concept_reasoner_layers:
                raise ValueError("concept_tree has its own reasoner (tree_reasoner_layers), not concept_reasoner_layers")
            if self.tree_reasoner_layers and self.tree_reasoner_dim % self.tree_reasoner_heads:
                raise ValueError("tree_reasoner_heads must divide tree_reasoner_dim")
            if (self.tree_plan or self.tree_token_update or self.tree_next_concept > 0
                    or self.tree_route_loss > 0) and not self.tree_reasoner_layers:
                raise ValueError("tree_plan / tree_token_update / tree_next_concept / tree_route_loss need the reasoner")
            if self.tree_row_mix:
                mix = [float(t) for t in self.tree_row_mix.split(",")]
                if len(mix) != 3 or min(mix) < 0 or abs(sum(mix) - 1.0) > 1e-6:
                    raise ValueError("tree_row_mix = 'normal,bounded,cut' shares that sum to 1")
            if self.tree_row_mix_end:
                mix = [float(t) for t in self.tree_row_mix_end.split(",")]
                if not self.tree_row_mix or len(mix) != 3 or min(mix) < 0 or abs(sum(mix) - 1.0) > 1e-6:
                    raise ValueError("tree_row_mix_end = 'normal,bounded,cut' shares that sum to 1, with tree_row_mix")
            if self.tree_sum_distill > 0 and not getattr(self, "tree_sparse", False):
                raise ValueError("tree_sum_distill needs the top-down read (tree_sparse)")
            if self.tree_closed_read not in ("drawn", "sumonly"):
                raise ValueError(f"tree_closed_read must be drawn | sumonly, got {self.tree_closed_read!r}")
            if self.tree_gap_weight and (self.tree_gap_weight < 1.0 or not self.tree_row_mix
                                         or self.tree_closed_read != "sumonly"):
                raise ValueError("tree_gap_weight (a cap >= 1) weights the cut rows: it needs tree_row_mix and "
                                 "tree_closed_read 'sumonly'")
            if self.tree_anchor_kl < 0 or self.tree_anchor_positions < 1:
                raise ValueError("tree_anchor_kl must be >= 0 and tree_anchor_positions >= 1")
        elif (self.tree_reasoner_layers or self.tree_row_mix or self.tree_follow or self.tree_plan
              or self.tree_next_concept > 0 or self.tree_route_loss > 0 or self.tree_sum_distill > 0
              or self.tree_kl_distill > 0):
            raise ValueError("tree_* options need concept_tree=True")
        if self.par_depth_mix not in ("none", "read", "dca2"):
            raise ValueError(f"par_depth_mix must be none | read | dca2, got {self.par_depth_mix!r}")
        if self.par_depth_mix != "none" and (self.message_enabled or int(self.message_read_rounds or 1) != 1):
            raise ValueError("par_depth_mix: models without a notebook / message read and one read round only")
        if self.par_depth_mix == "read" and self.global_layers != 1:
            raise ValueError("par_depth_mix='read' needs exactly one reading (global) layer")
        if self.par_global_read == "lsa":
            if self.message_enabled:
                raise ValueError("par_global_read='lsa' is the no-notebook LSA arm: turn the message boundary off")
            if not self.global_nope or self.num_kv_heads != 1:
                raise ValueError("par_global_read='lsa' needs global_nope=True and num_kv_heads=1 (LSA's max rule)")
            if self.attn_backend == "flash" or self.par_mode != "perceiver" or self.global_layers < 1:
                raise ValueError("par_global_read='lsa' needs perceiver mode with a global layer, flex or sdpa")
            if self.lsa_block % self.lsa_bucket or self.lsa_bucket % self.lsa_pool:
                raise ValueError("lsa_bucket must divide lsa_block and lsa_pool must divide lsa_bucket")
            if self.lsa_bucket_cap < 2 * self.lsa_bucket:
                raise ValueError("lsa_bucket_cap must be >= 2 * lsa_bucket (Ward needs the room; LSA's ward_merge)")
            if self.lsa_window < 1 or self.lsa_sinks < 0 or not 1 <= self.lsa_top_k <= 32767 or self.lsa_width < 1:
                raise ValueError("lsa_window >= 1, lsa_sinks >= 0, lsa_top_k in [1, 32767], lsa_width >= 1")
            if self.lsa_bucket_cap > 511:
                raise ValueError("lsa_bucket_cap must be < 512 (member rank code)")

        if self.par_cut_gap_max:  # E37c
            if not 1 <= self.par_cut_gap_min <= self.par_cut_gap_max or not 0.0 <= self.par_cut_prob <= 1.0:
                raise ValueError("par_cut needs 1 <= par_cut_gap_min <= par_cut_gap_max and par_cut_prob in [0, 1]")
        self.check_cuts(self.par_cut_gap_max > 0)

    def check_cuts(self, on: bool = True) -> None:
        """E37c: what a cut row needs of the model (also checked when cuts are passed to a forward)."""
        if not on:
            return
        if self.message_enabled:
            raise ValueError("cut rows (E37c) are for models without the message boundary or a notebook: "
                             "those have their own sides and pages that straddle a cut")
        if self.par_mode != "perceiver" or self.global_layers < 1 or self.attn_backend == "flash":
            raise ValueError("cut rows (E37c) need perceiver mode with a reading layer, flex or sdpa")
        if tuple(self.ngram_orders or ()) or self.swa_sink:
            raise ValueError("cut rows (E37c): n-gram input tables and the local sink read across a cut")

    @property
    def message_enabled(self) -> bool:
        """E21: rows may carry a sender|receiver boundary token; receivers read the prefix only
        through compressed slots of the global read. E31c: the closed-window latent memory is always
        on (every token reads the closed windows), with or without a boundary token."""
        return self.message_boundary_token_id >= 0 or (
            getattr(self, "message_write", "block_mean") == "latent_memory"
            and getattr(self, "lm_read", "exclusive") == "closed"
        )

    @property
    def total_layers(self) -> int:
        return self.pre_layers + self.global_layers + self.stack_layers

    @property
    def resolved_global_positions(self) -> tuple[int, ...]:
        """Layer indices of the global read(s). Default: the `global_layers` layers right after
        the pre-encoder (E18). `global_positions` moves them anywhere — e.g. mid-depth, so the
        read's queries are formed by half the stack (E18 reach-ablation follow-up)."""
        if self.par_mode == "dense":
            return ()
        if self.global_positions is not None:
            return self.global_positions
        return tuple(range(self.pre_layers, self.pre_layers + self.global_layers))

    @property
    def stack_indices(self) -> list[int]:
        """Layers governed by the stack rules (NoPE every k-th, E20 bidirectional): every layer in
        dense mode; every non-pre, non-global layer in perceiver mode."""
        if self.par_mode == "dense":
            return list(range(self.total_layers))
        g = set(self.resolved_global_positions)
        return [i for i in range(self.pre_layers, self.total_layers) if i not in g]

    def layer_patterns(self) -> list[tuple[str, int]]:
        """Per-layer (pattern, window). Dense = all full causal with the same layer count."""
        if self.par_mode == "dense":
            return [("full", 0)] * self.total_layers
        pats = [("swa", self.pre_window)] * self.pre_layers + [("swa", self.block)] * (
            self.global_layers + self.stack_layers
        )
        for p in self.resolved_global_positions:
            pats[p] = ("full", 0)
        return pats

    def think_span(self) -> Optional[tuple[int, int]]:
        """E42: [first, end) of the thinking loop's layers, or None when it is off."""
        n = int(getattr(self, "think_loop_layers", 0) or 0)
        if n <= 0:
            return None
        total = self.pre_layers + self.global_layers + self.stack_layers
        a = int(getattr(self, "think_loop_start", -1))
        a = total - n - 2 if a < 0 else a
        return a, a + n

    @property
    def global_layer_index(self) -> int:
        """Index of the (first) global read layer — the one-layer prefix cache / message space."""
        if self.par_mode == "dense":
            return 0
        g = self.resolved_global_positions
        return min(g) if g else self.pre_layers


# --------------------------------------------------------------------------------------
# Masks (single source of truth for every backend)
# --------------------------------------------------------------------------------------


def make_mask_pred(
    pattern: str,
    window: int,
    key_valid: Optional[torch.Tensor],
    doc_ids: Optional[torch.Tensor],
    causal: bool = True,
    sink: bool = False,
    sink_pos: Optional[torch.Tensor] = None,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """Return mask_mod(b, h, q, kv) -> bool with FlexAttention semantics.

    Rules: causal (kv <= q) unless bidirectional; sliding window (q - kv < window) for
    `swa`; padded keys masked except the diagonal (keeps every query row non-empty);
    cross-document attention masked when `doc_ids` is given. With `sink=True` a `swa`
    query may additionally attend to its document's first token (`sink_pos[b, q]`, or
    position 0 when `sink_pos` is None): with RoPE that single extra key gives every
    windowed layer an absolute-position signal (q·k_0 is a function of q's position) that a
    purely relative, windowed stack otherwise never has — needed for position-based
    retrieval such as copy at a fixed offset (E18 gate P2).
    """

    def pred(b, h, q, kv):
        ok = (kv <= q) if causal else (kv >= 0)
        if pattern == "swa":
            dist = q - kv
            in_win = (dist < window) & (dist > -window)
            if sink:
                anchor = sink_pos[b, q] if sink_pos is not None else torch.zeros_like(q)
                in_win = in_win | (kv == anchor)
            ok = ok & in_win
        if key_valid is not None:
            ok = ok & (key_valid[b, kv] | (kv == q))
        if doc_ids is not None:
            ok = ok & (doc_ids[b, q] == doc_ids[b, kv])
        return ok

    return pred


def dense_bool_mask(
    S: int,
    pattern: str,
    window: int,
    key_valid: Optional[torch.Tensor],
    doc_ids: Optional[torch.Tensor],
    device,
    causal: bool = True,
    batch: int = 1,
    sink: bool = False,
    sink_pos: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """[B,1,S,S] boolean mask (True = attend) — reference path used by `sdpa`."""
    q = torch.arange(S, device=device)[:, None]
    kv = torch.arange(S, device=device)[None, :]
    ok = (kv <= q) if causal else torch.ones(S, S, dtype=torch.bool, device=device)
    if pattern == "swa":
        dist = q - kv
        in_win = (dist < window) & (dist > -window)
        if sink:
            if sink_pos is None:
                in_win = in_win | (kv == 0)
            else:
                anchor = (kv[None, None] == sink_pos[:, None, :, None])  # [B,1,S,S]
                in_win = in_win[None, None] | anchor
        ok = ok & in_win
    ok = ok[None, None].expand(batch, 1, S, S) if ok.dim() == 2 else ok.expand(batch, 1, S, S)
    if key_valid is not None:
        kv_ok = key_valid.bool()[:, None, None, :] | torch.eye(S, dtype=torch.bool, device=device)[None, None]
        ok = ok & kv_ok
    if doc_ids is not None:
        ok = ok & (doc_ids[:, None, :, None] == doc_ids[:, None, None, :])
    return ok


_FLEX_CACHE: dict = {}
_flex_attention_fn = None


def _get_flex():
    global _flex_attention_fn
    if _flex_attention_fn is None:
        from torch.nn.attention.flex_attention import flex_attention

        if torch.cuda.is_available():
            # Every (pattern, window) closure × grad-mode × batch/sequence shape is a separate
            # dynamo graph. The default cache_size_limit (8) is exceeded as soon as eval runs
            # next to training, and dynamo then silently falls back to EAGER flex_attention,
            # whose dense-math kernel materialises the S×S scores (48 GB at 32k) → OOM.
            # Cached decoding compiles one graph per prompt length and flex call (dynamic=False): e37a's two
            # calls a layer over 100 RULER documents at 128k passed 128 graphs at the 88th document (E37
            # needles, 2026-11-14: frequent words OOM'd on the eager fallback). MC_DYNAMO_CACHE_LIMIT raises
            # the limit for such eval runs; the default (128) keeps training as it was.
            import os

            import torch._dynamo.config as dyn_cfg

            lim = int(os.environ.get("MC_DYNAMO_CACHE_LIMIT", "128"))
            dyn_cfg.cache_size_limit = max(int(getattr(dyn_cfg, "cache_size_limit", 8)), lim)
            if hasattr(dyn_cfg, "accumulated_cache_size_limit"):
                dyn_cfg.accumulated_cache_size_limit = max(
                    int(dyn_cfg.accumulated_cache_size_limit), 1024, 8 * lim
                )
            _flex_attention_fn = torch.compile(flex_attention, dynamic=False)
        else:
            _flex_attention_fn = flex_attention
    return _flex_attention_fn


@torch.compiler.disable(recursive=False)
def _flex_call(qt, kt, vt, bm, enable_gqa):
    """The local attention's flex call, kept out of an enclosing compiled region (`compile_blocks`): compiled whole
    layers step around it and the call runs flex's own compiled kernel, forward and backward. Inside a compiled
    layer its backward fell back to the dense form (16 GB at 16 rows of 4k, H100 sprint 2026-12-20). In eager code
    the decorator does nothing."""
    return _get_flex()(qt, kt, vt, block_mask=bm, enable_gqa=enable_gqa)


# The compiled build of a block mask (2026-12-22). `create_block_mask(_compile=True)` ends in a stable sort of every
# query block's row of key blocks, and the compiler writes a sort of up to 512 entries out as one kernel: for a row
# of 65 to 128 key blocks that is 7-9 MB of assembly whose assembler ran for more than 8 minutes with the card idle
# (Odra: a row of 8,448 tokens of the 141.5M model, the dense tree read of the 0.5B at 64k tokens, 72 key blocks).
# MASK_SORT_EAGER: with no gradient (evaluation, generation), the two block grids are built compiled as before
# (the predicate over every pair, block by block) and put in order in ordinary code: the same lists. Under a
# gradient (training) and with the switch off, as first written.
MASK_SORT_EAGER = True
# MASK_SORT_EAGER_GRAD (E42c, 2026-12-30): the same under a gradient: the mask is built without one (it has none to
# carry) and takes the path above. Off by default, so training stays as first written; the far-recall fine-tune turns
# it on: its rows of 10-12k tokens have 80-96 key blocks, and a window sat on the compiled sort's assembler for minutes
# with the card idle.
MASK_SORT_EAGER_GRAD = False
_MASK_GRIDS_FN = None


def _mask_grids(mask_mod, B, H, Q_LEN, KV_LEN, device, block):
    import torch.nn.attention.flex_attention as fa

    m = fa.create_mask(mask_mod, B, H, Q_LEN, KV_LEN, device)
    return fa._convert_mask_to_block_mask(m, Q_BLOCK_SIZE=block, KV_BLOCK_SIZE=block, separate_full_blocks=True)


def compiled_block_mask(mask_mod, *, B, Q_LEN: int, KV_LEN: int, device, block: int = 128):
    """`create_block_mask`, compiled on CUDA (the eager build materialises index grids over every pair; CPU keeps
    it: no compiler cost in unit tests), with the lists' sort outside the compiled part where `MASK_SORT_EAGER`
    applies. The same BlockMask either way."""
    import torch.nn.attention.flex_attention as fa

    if not torch.cuda.is_available():
        return fa.create_block_mask(mask_mod, B=B, H=None, Q_LEN=Q_LEN, KV_LEN=KV_LEN, device=device,
                                    BLOCK_SIZE=block)
    if (not MASK_SORT_EAGER or (torch.is_grad_enabled() and not MASK_SORT_EAGER_GRAD)
            or not hasattr(fa, "_create_sparse_block_from_block_mask")):
        return fa.create_block_mask(mask_mod, B=B, H=None, Q_LEN=Q_LEN, KV_LEN=KV_LEN, device=device,
                                    BLOCK_SIZE=block, _compile=True)
    global _MASK_GRIDS_FN
    if _MASK_GRIDS_FN is None:
        _MASK_GRIDS_FN = torch.compile(_mask_grids)
    with torch.no_grad():
        grids = _MASK_GRIDS_FN(mask_mod, 1 if B is None else B, 1, Q_LEN, KV_LEN, device, block)
        return fa._create_sparse_block_from_block_mask(grids, mask_mod, (Q_LEN, KV_LEN), block, block)


def _flex_block_mask(S, pattern, window, key_valid, doc_ids, device, causal, batch,
                     sink=False, sink_pos=None):
    batch_dependent = key_valid is not None or doc_ids is not None or sink_pos is not None
    key = None
    if not batch_dependent:
        key = (S, pattern, window, causal, sink, str(device))
        if key in _FLEX_CACHE:
            return _FLEX_CACHE[key]
    pred = make_mask_pred(pattern, window, key_valid, doc_ids, causal=causal, sink=sink, sink_pos=sink_pos)
    if pattern == "swa" and S * S > _CHUNKED_MASK_PAIRS:
        # Long rows: the band's block lists directly (O(S) work, not O(S²) predicate calls).
        extra = None
        if sink:
            nqb = -(-S // 128)
            first_q = torch.arange(nqb, device=device) * 128
            if sink_pos is not None:
                extra = (sink_pos[:, first_q] // 128)[..., None]
            else:
                extra = torch.zeros(batch, nqb, 1, dtype=torch.long, device=device)
        bm = _band_block_mask(pred, B=batch if batch_dependent or extra is not None else 1, Q_LEN=S, KV_LEN=S,
                              window=window, causal=causal, device=device, extra_blocks=extra)
        if key is not None:
            _FLEX_CACHE[key] = bm
        return bm
    # Always compile the mask build on CUDA: the eager path materialises int64 (Q_LEN, KV_LEN)
    # index grids (~8 GB transient at 32k, impossible at 256k); the compiled path works
    # block by block. CPU keeps the eager path (no inductor cost in unit tests).
    bm = compiled_block_mask(pred, B=batch if batch_dependent else None, Q_LEN=S, KV_LEN=S, device=device)
    if key is not None:
        _FLEX_CACHE[key] = bm
    return bm


# Above this many (query, key) pairs the global-read mask is built in query chunks: the
# message predicate gathers per-token tags, and create_block_mask then materialises the full
# bool (Q_LEN, KV_LEN) grid (29 GiB at 128k tokens + 109k slots) even when compiled.
_CHUNKED_MASK_PAIRS = 1 << 30


def _chunked_block_mask(pred, *, B: int, Q_LEN: int, KV_LEN: int, device, block: int = 128,
                        max_pairs: int = 1 << 29):
    """`create_block_mask` over query chunks of ≤ `max_pairs` (query, key) pairs, stitched with
    `BlockMask.from_kv_blocks`. Same mask; peak transient memory ≈ `max_pairs` bytes."""
    from torch.nn.attention.flex_attention import BlockMask

    qc = max(block, (max_pairs // max(KV_LEN, 1)) // block * block)
    q0 = torch.zeros((), dtype=torch.int32, device=device)  # captured tensor: no recompile per chunk

    def pred_c(b, h, q, kv):
        return pred(b, h, q + q0, kv)

    parts = []
    for start in range(0, Q_LEN, qc):
        q0.fill_(start)
        n = min(qc, Q_LEN - start)
        bm = compiled_block_mask(pred_c, B=B, Q_LEN=n, KV_LEN=KV_LEN, device=device, block=block)
        parts.append((bm.kv_num_blocks, bm.kv_indices, bm.full_kv_num_blocks, bm.full_kv_indices))
    cat = [None if parts[0][i] is None else torch.cat([p[i] for p in parts], dim=2) for i in range(4)]
    return BlockMask.from_kv_blocks(cat[0], cat[1], cat[2], cat[3], BLOCK_SIZE=block, mask_mod=pred,
                                    seq_lengths=(Q_LEN, KV_LEN))


def _band_block_mask(mask_mod, *, B: int, Q_LEN: int, KV_LEN: int, window: int, causal: bool, device,
                     extra_blocks: Optional[torch.Tensor] = None, block: int = 128):
    """Block mask for a mask that is zero outside a band `|q − kv| < window` (plus optional extra
    KV blocks per query block, e.g. attention sinks or memory slots), built from the band
    geometry in O(blocks) instead of evaluating every (q, kv) pair. Every listed block is
    *partial*, so `mask_mod` still decides each entry: the mask is exact as long as the lists are
    a superset of the true non-zero blocks. `window <= 0` means unbounded (full causal).
    `extra_blocks` [B, n_q_blocks, E] int, −1 = unused."""
    from torch.nn.attention.flex_attention import BlockMask

    nqb = -(-Q_LEN // block)
    nkb = -(-KV_LEN // block)
    qb = torch.arange(nqb, device=device)
    q_lo, q_hi = qb * block, torch.clamp(qb * block + block - 1, max=Q_LEN - 1)
    if window <= 0:
        lo = torch.zeros_like(qb)
        span = nqb
    else:
        lo = torch.clamp(q_lo - (window - 1), min=0) // block
        wb = -(-(window - 1) // block)
        span = wb + 2 if causal else 2 * wb + 3
    hi_kv = q_hi if causal or window <= 0 else q_hi + (window - 1)
    hi = torch.clamp(hi_kv // block, max=nkb - 1)
    band = lo[:, None] + torch.arange(span, device=device)[None, :]
    band = torch.where(band <= hi[:, None], band, torch.full_like(band, -1))
    cand = band[None].expand(B, nqb, span)
    if extra_blocks is not None:
        cand = torch.cat([cand, extra_blocks.to(cand.dtype)], dim=-1)
    big = torch.full_like(cand, nkb)
    cand = torch.where((cand >= 0) & (cand < nkb), cand, big)
    cand, _ = cand.sort(dim=-1)
    dup = torch.zeros_like(cand, dtype=torch.bool)
    dup[..., 1:] = cand[..., 1:] == cand[..., :-1]
    cand = torch.where(dup, big, cand)
    cand, _ = cand.sort(dim=-1)
    num = (cand < nkb).sum(-1).to(torch.int32)
    idx = torch.where(cand < nkb, cand, torch.zeros_like(cand)).to(torch.int32)
    # flex expects one column per KV block; valid entries are sorted first and number ≤ nkb
    idx = F.pad(idx, (0, nkb - idx.shape[-1])) if idx.shape[-1] < nkb else idx[..., :nkb]
    return BlockMask.from_kv_blocks(num[:, None], idx[:, None].contiguous(), None, None, BLOCK_SIZE=block,
                                    mask_mod=mask_mod, seq_lengths=(Q_LEN, KV_LEN))


def _message_extra_blocks(ctx: "MessageCtx", S: int, block: int = 128) -> Optional[torch.Tensor]:
    """Slot KV blocks for every query block that holds a receiver token (superset). Closed read
    (E31c): for each query block, the slot blocks holding a slot whose window closed at or before
    the block's last query."""
    if ctx.override in ("none", "raw") or ctx.n_slots == 0:
        return None
    B = ctx.side.shape[0]
    nqb = -(-S // block)
    if ctx.read_rule == "closed":
        nb = ctx.n_slots
        big = torch.iinfo(torch.long).max
        close = torch.where((ctx.slot_doc >= 0) & (ctx.slot_close >= 0), ctx.slot_close,
                            torch.full_like(ctx.slot_close, big))
        # slot j is KV index S + j: align slots to KV blocks, then the earliest close per KV block
        first, last = S // block, (S + nb - 1) // block
        lead = S - first * block
        n_kb = last - first + 1
        close = F.pad(close, (lead, n_kb * block - lead - nb), value=big).view(B, n_kb, block).amin(-1)
        q_hi = torch.clamp(torch.arange(nqb, device=close.device) * block + block - 1, max=S - 1)
        need = close[:, None, :] <= q_hi[None, :, None]  # [B, nqb, n_kb]
        ids = torch.arange(first, last + 1, device=close.device)
        ex = ids[None, None, :].expand(B, nqb, n_kb)
        return torch.where(need, ex, torch.full_like(ex, -1))
    pad = nqb * block - S
    side = F.pad(ctx.side, (0, pad), value=0) if pad else ctx.side
    has_recv = (side.view(B, nqb, block) >= 1).any(-1)  # [B, nqb]
    first, last = S // block, (S + ctx.n_slots - 1) // block
    slot_blocks = torch.arange(first, last + 1, device=ctx.side.device)
    ex = slot_blocks[None, None, :].expand(B, nqb, slot_blocks.numel())
    return torch.where(has_recv[..., None], ex, torch.full_like(ex, -1))


def attend(
    q: torch.Tensor,   # [B,S,h,dh]
    k: torch.Tensor,   # [B,S,g,dh]
    v: torch.Tensor,   # [B,S,g,dh]
    *,
    pattern: str,
    window: int,
    key_valid: Optional[torch.Tensor],
    doc_ids: Optional[torch.Tensor],
    backend: str,
    causal: bool = True,
    cu_seqlens: Optional[torch.Tensor] = None,
    block_masks: Optional[dict] = None,
    sink: bool = False,
    sink_pos: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Attention with the E18 pattern semantics. Returns [B,S,h,dh].

    `block_masks` is an optional per-forward memo for batch-dependent flex masks (padding or
    packed doc_ids): the same (pattern, window, causal) mask is shared by every layer of one
    forward (and its checkpoint recompute) instead of being rebuilt per layer.
    """
    B, S, h, dh = q.shape
    g = k.shape[2]
    if backend == "flash":
        if sink and pattern == "swa":
            raise NotImplementedError("swa_sink is not expressible with flash-attn window_size; use flex")
        return _attend_flash(q, k, v, pattern, window, causal, cu_seqlens, key_valid)
    qt, kt, vt = (t.transpose(1, 2) for t in (q, k, v))  # [B,h/g,S,dh]
    if backend == "flex":
        memo_key = (pattern, window, causal, sink)
        if block_masks is not None and memo_key in block_masks:
            bm = block_masks[memo_key]
        else:
            bm = _flex_block_mask(S, pattern, window, key_valid, doc_ids, q.device, causal, B,
                                  sink=sink, sink_pos=sink_pos)
            if block_masks is not None:
                block_masks[memo_key] = bm
        qt, kt, vt = qt.contiguous(), kt.contiguous(), vt.contiguous()
        out = _flex_call(qt, kt, vt, bm, g != h)
        return out.transpose(1, 2)
    # sdpa reference
    if g != h:
        rep = h // g
        kt = kt.repeat_interleave(rep, dim=1)
        vt = vt.repeat_interleave(rep, dim=1)
    if pattern == "full" and key_valid is None and doc_ids is None and causal:
        out = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
    else:
        mask = dense_bool_mask(S, pattern, window, key_valid, doc_ids, q.device, causal, B,
                               sink=sink, sink_pos=sink_pos)
        out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask)
    return out.transpose(1, 2)


def _attend_flash(q, k, v, pattern, window, causal, cu_seqlens, key_valid):
    try:
        from flash_attn import flash_attn_func, flash_attn_varlen_func
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("attn_backend='flash' requires the flash-attn package") from e
    win = (window - 1, 0 if causal else window - 1) if pattern == "swa" else (-1, -1)
    if cu_seqlens is None:
        if key_valid is not None and not bool(key_valid.all()):
            raise RuntimeError("flash backend needs packed inputs (no padding) or cu_seqlens")
        return flash_attn_func(q, k, v, causal=causal, window_size=win)
    B, S = q.shape[:2]
    max_len = int((cu_seqlens[1:] - cu_seqlens[:-1]).max())
    out = flash_attn_varlen_func(
        q.reshape(B * S, *q.shape[2:]),
        k.reshape(B * S, *k.shape[2:]),
        v.reshape(B * S, *v.shape[2:]),
        cu_seqlens, cu_seqlens, max_len, max_len, causal=causal, window_size=win,
    )
    return out.reshape(B, S, *out.shape[1:])


# --------------------------------------------------------------------------------------
# E37c cut rows: two agents in one training row (local layers stop at a cut, the reading layer does not)
# --------------------------------------------------------------------------------------


def draw_cuts(B: int, S: int, gap_min: int, gap_max: int, prob: float = 1.0, device=None,
              generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """[B, S] bool, True where a new side starts. Gaps between cuts are log-uniform in [gap_min, gap_max] tokens (the
    first gap starts at the row's first token); a row is cut with probability `prob`."""
    gap_min, gap_max = max(1, int(gap_min)), max(1, int(gap_max))
    n = S // gap_min + 1
    u = torch.rand(B, n, generator=generator, device=device)
    lo, hi = math.log(gap_min), math.log(gap_max + 1)
    gaps = torch.exp(lo + u * (hi - lo)).floor().long().clamp(gap_min, gap_max)
    at = gaps.cumsum(1).clamp(max=S)                       # position S = past the row, dropped below
    cuts = torch.zeros(B, S + 1, dtype=torch.bool, device=device)
    cuts.scatter_(1, at, True)
    cuts = cuts[:, :S]
    if prob < 1.0:
        cuts = cuts & (torch.rand(B, 1, generator=generator, device=device) < prob)
    return cuts


def cut_sides(doc: torch.Tensor, cuts: torch.Tensor) -> torch.Tensor:
    """[B, S] ids for the local layers of a cut row: a new id at every document start and at every cut, so a local
    layer's same-document rule stops at both. Padding (doc < 0) keeps its id."""
    start = torch.ones_like(cuts)
    start[:, 1:] = doc[:, 1:] != doc[:, :-1]
    seg = (start | cuts.bool()).long().cumsum(1) - 1
    return torch.where(doc < 0, doc, seg)


# --------------------------------------------------------------------------------------
# E21 message boundary: sender | receiver split of a row, prefix visible only as slots
# --------------------------------------------------------------------------------------


TAG_SIDES = 64  # sides (boundary-separated parts) per document the global read's mask tag can hold


@dataclass
class MessageCtx:
    """Per-forward geometry of the E21 message boundary (built once in `_run_layers`).

    `side[b, t]` counts boundary tokens seen so far inside t's document (0 = sender, ≥ 1 =
    receiver). Local layers and the n-gram hashes treat a side change as a document start
    (`local_doc_ids`, unless `message_keep_local_swa`). On the global read a query may use raw keys only from its own side and,
    when it is a receiver, the compressed *slots* of every earlier side of its document.
    Slot `j` covers absolute positions [j·r, (j+1)·r) for `message_write=block_mean`.
    For `sw_perceiver`, slots are `K` queries per overlapping window (`C = n_windows·K`);
    a mixed window keeps the earliest side. By default a block-mean slot is addressable
    only when the block is homogeneous in (document, side) — `slot_doc[b, j]` is that
    document (−1 otherwise). With `message_pool_remainder`, a mixed block still emits a
    slot from the first run of (doc, side) in that block (the incomplete last sender
    block next to QUERY).
    `anchor` [B,S] marks a sparse sender subset that joins exclusive slot K/V as raw keys
    (QUERY neighborhood and/or type marks). It is not the full prefix.
    `message_pack_stride>0` (remainder off) invalidates exclusive slots for the
    QUERY-aligned left leftover `[0, P % stride)` so incomplete leftover tokens are
    dropped rather than kept as r=1 identity slots.
    """

    side: torch.Tensor          # [B,S] int64
    doc: torch.Tensor           # [B,S] int64 — original document ids (pad / invalid = -1)
    local_doc_ids: torch.Tensor  # [B,S] int64 — doc ⊕ side, fed to swa layers and the n-gram tables
    slot_doc: torch.Tensor      # [B,nb] int64
    slot_side: torch.Tensor     # [B,nb] int64
    slot_pos: torch.Tensor      # [B,nb] int64 — RoPE position of each slot (its block's last token)
    n_sides: int = 0            # max(side) + 1 over the batch; 0 = derive lazily from `side`
    override: str = "real"      # "real" | "none" | "swapped" | "raw"
    external: Optional[tuple[torch.Tensor, torch.Tensor]] = None  # (k̄, v̄) given by a receiver-only forward
    pool_valid: Optional[torch.Tensor] = None  # [B,S] tokens that enter compressor slots (remainder path)
    ratio: int = 1              # message_compress_ratio (scatter width for inplace)
    inplace: bool = False       # True: slots overwrite sender prefix K/V; KV_LEN stays S
    inplace_raw_kv: bool = False  # True: keep token K/V at replace positions (skip compressor)
    extra_slot_attends: int = 0  # extra exclusive attends over the frozen slot K/V (default 0)
    update_slot_kv: bool = False  # rewrite exclusive slot K/V from post-attend residual
    anchor: Optional[torch.Tensor] = None  # [B,S] bool — sparse raw keys joining exclusive slots
    anchor_mode: str = "none"
    slots: Optional[tuple[torch.Tensor, torch.Tensor]] = None  # E31: precomputed (k̄, v̄), normed + RoPE'd
    slot_pos_lo: Optional[torch.Tensor] = None  # "mixed" slot positions: the low-frequency pairs' position
    raw_window: int = 0         # >0: raw keys only within `q - j < raw_window` (linear-cost global layer)
    window_valid: Optional[torch.Tensor] = None  # [B,n_w,W] per-window pool mask (E30 / E31)
    read_rule: str = "exclusive"  # E31c "closed": any token reads slots of its document whose window closed ≤ it
    slot_close: Optional[torch.Tensor] = None  # [B,nb] int64 — last token a slot's window wrote from (closed rule)
    slot_nope: bool = False       # E31c "reader": slot keys are un-rotated and met by the un-rotated query
    note_topk: int = 0            # E33n: each query and head reads only its k best visible notes (0 = all)
    index: Optional[object] = None  # E33p: nn.exact_read.NoteOpen (tied keys; what opens), built after the writer
    open_eval: str = "on"         # E33p eval switch: "on" | "off" (no opened tokens) | "gist_off" (notes masked)
                                  #   E33t: | "reuse" (a pass may re-open notes opened by earlier passes)
    open_seen: Optional[torch.Tensor] = None  # E33t: [B,S,G] bool, notes each query opened in earlier passes
    index_losses: Optional[list] = None       # E33t: index-loss terms of this forward (training)
    capture: Optional[dict] = None  # exam probe: {"q_pos": [B,P]} → appends each read's attention mass per note,
                                    # [B,P,nb] summed over heads, to capture["mass"] (`capture_note_mass`)
    # text multi-hop (2026-10-17), training only: per-round read targets [B,T,4] (answer position, round, first and
    # last token of the fact; −1 = padding), the round being read, the losses gathered, and the page geometry
    read_targets: Optional[torch.Tensor] = None
    read_round: int = 0
    read_losses: Optional[list] = None
    page_starts: Optional[torch.Tensor] = None  # [n_w] first token of each page
    page_window: int = 0
    notes_per_page: int = 0
    read_target: str = "page"  # "page": any note of a page covering the span; "note": notes whose position is in it

    @property
    def n_slots(self) -> int:
        return int(self.slot_doc.shape[1])

    def tag_stride(self) -> int:
        """Stride M of the (doc, side) → `doc * M + side` tag. M = 2 · `TAG_SIDES` keeps the slot range test
        `0 < tag_q − slot_tag < M/2` false for every other document and true exactly for an earlier side of the same
        document, for any row with at most `TAG_SIDES` sides per document (checked where sides are counted).
        A constant, not 2 · (max side + 1): under dynamic-shape compilation a data-dependent stride is a SymInt, and
        `div(tensor, SymInt)` does not trace inside the block-mask vmap. Rows with one side specialised to a constant,
        so E21 / E31c never hit it; E33f's question boundaries (up to ~13 sides) did (Polonez, 16 Oct)."""
        return 2 * TAG_SIDES

    def tags(self) -> tuple[torch.Tensor, torch.Tensor]:
        """int32 `tag` [B,S] and `slot_tag` [B,nb]: `doc * M + side`, −1 for pad / invalid slots."""
        m = self.tag_stride()
        tag = torch.where(self.doc < 0, torch.full_like(self.doc, -1), self.doc * m + self.side)
        slot_tag = torch.where(self.slot_doc < 0, torch.full_like(self.slot_doc, -1),
                               self.slot_doc * m + self.slot_side)
        return tag.to(torch.int32), slot_tag.to(torch.int32)


def build_message_anchors(
    input_ids: torch.Tensor,
    side: torch.Tensor,
    doc: torch.Tensor,
    *,
    mode: str,
    token_ids: tuple[int, ...] = (),
    window: int = MESSAGE_QUERY_NBHD_DEFAULT,
    key_len: int = 0,
) -> torch.Tensor:
    """Sparse extra positions that join exclusive slot K/V as raw keys. [B,S] bool.

    `type_marks`: control tokens in `token_ids` on the sender side (DNA keymark/decoy/
    spanmark/hop, Glyph mark). `query_nbhd`: the `window` sender tokens immediately
    before each QUERY (document-start of side ≥ 1) — prefix, already r=1 replace
    slots. `query_side`: QUERY itself plus the next `window-1` receiver tokens
    (the SELECT type request lives here; not prefix replace slots). `key_spans`:
    the `key_len` sender tokens *after* each sender `keymark` (token_ids[0]); the
    mark itself and the value field are not marked. Default `none` is all-False.
    Count is << seq: a handful of marks and/or `window` tokens per QUERY, never
    the full prefix.
    """
    B, S = input_ids.shape
    anchor = torch.zeros(B, S, dtype=torch.bool, device=input_ids.device)
    mode = mode or "none"
    if mode == "none":
        return anchor
    sender = (side == 0) & (doc >= 0)
    is_query = torch.zeros(B, S, dtype=torch.bool, device=input_ids.device)
    is_query[:, 0] = side[:, 0] >= 1
    is_query[:, 1:] = (side[:, 1:] >= 1) & (side[:, :-1] == 0)
    if mode in ("type_marks", "query_nbhd+type") and token_ids:
        ids = torch.tensor(list(token_ids), device=input_ids.device, dtype=input_ids.dtype)
        is_mark = (input_ids.unsqueeze(-1) == ids).any(dim=-1)
        anchor = anchor | (is_mark & sender)
    if mode in ("query_nbhd", "query_nbhd+type") and int(window) > 0:
        w = int(window)
        nbhd = torch.zeros(B, S, dtype=torch.bool, device=input_ids.device)
        for d in range(1, w + 1):
            at_q = is_query[:, d:]
            same = doc[:, :-d] == doc[:, d:]
            nbhd[:, :-d] = nbhd[:, :-d] | (at_q & same)
        anchor = anchor | (nbhd & sender)
    if mode == "query_side" and int(window) > 0:
        w = int(window)
        nbhd = is_query.clone()
        for d in range(1, w):
            at_q = is_query[:, :-d]
            same = doc[:, d:] == doc[:, :-d]
            recv = side[:, d:] >= 1
            nbhd[:, d:] = nbhd[:, d:] | (at_q & same & recv)
        anchor = anchor | nbhd
    if mode == "key_spans" and token_ids:
        n = int(key_len) if int(key_len) > 0 else 2
        keymark = torch.as_tensor(int(token_ids[0]), device=input_ids.device, dtype=input_ids.dtype)
        is_mark = (input_ids == keymark) & sender
        span = torch.zeros(B, S, dtype=torch.bool, device=input_ids.device)
        for d in range(1, n + 1):
            at_mark = is_mark[:, :-d]
            same_doc = doc[:, d:] == doc[:, :-d]
            same_side = side[:, d:] == side[:, :-d]
            span[:, d:] = span[:, d:] | (at_mark & same_doc & same_side & sender[:, d:])
        anchor = anchor | span
    return anchor


def exclusive_visible(replace: torch.Tensor, ctx: MessageCtx) -> torch.Tensor:
    """In-place exclusive keys: slot replace positions ∪ sparse anchors."""
    vis = replace
    if ctx.anchor is not None:
        vis = vis | ctx.anchor
    return vis


_CLOSE_STRIDE = 1 << 22  # E31c closed read: slot code = doc · 2²² + close (int32: ≤ 4M tokens, ≤ 511 docs)
# Rows of ≤ 128k tokens pack with 2¹⁷ instead (≤ 16,383 docs per row): 2²² alone crashed the E38 catalogue run on
# 2026-11-19 (a 16k row of 2,637 tiny documents). close ≤ S − 1 < stride, so the masks are identical where both fit.
_CLOSE_STRIDE_SHORT = 1 << 17


def make_message_mask_pred(S: int, ctx: MessageCtx, key_valid: Optional[torch.Tensor], *, opened=None,
                           gist: bool = True):
    """mask_mod over KV = raw keys [0, S) ‖ slot keys [S, S + nb) for the global read.

    The predicate captures two int32 tag buffers rather than the four int64 buffers
    (`doc`, `side`, `slot_doc`, `slot_side`): every captured tensor is gathered into an integer
    tile inside the Triton template, and with head_dim 128 / bf16 the four int64 tiles push the
    kernel past the 99 KB shared-memory limit of sm86 (RTX 3090). With `tag = doc * M + side`
    (M = 2·n_sides), "same document and same side" is one equality and "same document, earlier
    side" is the range test `0 < tag_q − slot_tag < n_sides`. `dense_message_mask` is the
    reference semantics.

    E33p: `opened(b, q, j)` (nn.exact_read.open_term) also lets query q read raw key j of its own document beyond the
    raw window; `gist=False` masks every slot (the "gist off" switch: opened tokens and window only).
    """
    nb = ctx.n_slots
    m = ctx.tag_stride()
    n_sides = m // 2
    tag, slot_tag = ctx.tags()
    raw_cross = ctx.override == "raw"
    slots_on = ctx.override not in ("none", "raw") and gist
    raw_window = int(ctx.raw_window or 0)
    anchor = ctx.anchor
    if anchor is None:
        anchor = torch.zeros(tag.shape, dtype=torch.bool, device=tag.device)
    closed = ctx.read_rule == "closed"
    stride = _CLOSE_STRIDE_SHORT if S <= _CLOSE_STRIDE_SHORT else _CLOSE_STRIDE  # fixed powers of two
    if closed:
        # E31c: one int32 per slot, doc · S + close (no extra captured tensor; see the docstring)
        if ctx.slot_close is None:
            raise RuntimeError("the closed read needs ctx.slot_close")
        # The packing stride is a fixed power of two, not S: under dynamic-shape compilation S is a SymInt
        # and `div(tensor, SymInt)` does not trace (it broke flex at varying eval lengths on CUDA).
        n_doc = int(ctx.slot_doc.max().item()) + 1 if ctx.slot_doc.numel() else 1
        if S > stride or max(n_doc, 1) * stride >= 2**31:
            raise ValueError(f"closed read: {n_doc} documents × {S} tokens overflow the int32 slot code "
                             f"(≤ {stride} tokens, ≤ {2**31 // stride - 1} documents per row)")
        slot_tag = torch.where((ctx.slot_doc < 0) | (ctx.slot_close < 0), torch.full_like(ctx.slot_doc, -1),
                               ctx.slot_doc * stride + ctx.slot_close).to(torch.int32)

    def pred(b, h, q, kv):
        is_raw = kv < S
        j = torch.where(is_raw, kv, kv - S)
        js = torch.clamp(j, max=max(nb - 1, 0))
        jr = torch.clamp(j, max=S - 1)  # raw lookups only (a slot index can exceed S: short rows, many notes)
        tq = tag[b, q]
        tj = tag[b, jr]
        same_doc = torch.div(tj, m, rounding_mode="floor") == torch.div(tq, m, rounding_mode="floor")
        if raw_cross:
            same = same_doc
        else:
            same = tj == tq
        causal_same = (j <= q) & same
        raw_ok = causal_same
        if raw_window > 0:
            raw_ok = raw_ok & (q - j < raw_window)
        if opened is not None:
            raw_ok = raw_ok | (causal_same & opened(b, q, jr))
        if not raw_cross:
            dq = torch.div(tq, m, rounding_mode="floor")
            sq = tq - dq * m
            anc = is_raw & (tq >= 0) & (tj >= 0) & (sq >= 1) & anchor[b, jr] & same_doc
            raw_ok = raw_ok | anc
        if key_valid is not None:
            raw_ok = raw_ok & (key_valid[b, jr] | (j == q))
        if not slots_on:
            return raw_ok & is_raw
        s = slot_tag[b, js]
        if closed:
            dq = torch.div(tq, m, rounding_mode="floor")
            s_doc = torch.div(s, stride, rounding_mode="floor")
            slot_ok = (j < nb) & (s >= 0) & (tq >= 0) & (s_doc == dq) & (s - s_doc * stride <= q)
        else:
            d = tq - s
            slot_ok = (j < nb) & (s >= 0) & (d > 0) & (d < n_sides)
        return torch.where(is_raw, raw_ok, slot_ok)

    return pred


def dense_message_mask(S: int, ctx: MessageCtx, key_valid: Optional[torch.Tensor], device, *,
                       opened: Optional[torch.Tensor] = None, gist: bool = True) -> torch.Tensor:
    """[B,1,S,S+nb] boolean mask (True = attend) — reference path used by `sdpa`.

    E33p: `opened` [B,S,S] bool (nn.exact_read.dense_open) adds raw keys beyond the window for the same document and
    side; `gist=False` masks every slot."""
    side, doc = ctx.side, ctx.doc
    B = side.shape[0]
    q = torch.arange(S, device=device)[:, None]
    j = torch.arange(S, device=device)[None, :]
    causal = (j <= q) & (q - j < ctx.raw_window) if ctx.raw_window else (j <= q)
    causal_doc = causal[None, None] & (doc[:, None, :, None] == doc[:, None, None, :])
    if opened is not None:
        causal_doc = causal_doc | ((j <= q)[None, None] & (doc[:, None, :, None] == doc[:, None, None, :])
                                   & opened[:, None])
    if ctx.override == "raw":
        raw = causal_doc
    else:
        same_side = side[:, None, :, None] == side[:, None, None, :]
        raw = causal_doc & same_side
        if ctx.anchor is not None:
            # Receiver queries may read anchored keys as extra exclusive raw
            # (sender type_marks / query_nbhd, or QUERY-side query_side). Still
            # causal + same-document; not the full prefix.
            anc = (side[:, None, :, None] >= 1) & ctx.anchor[:, None, None, :]
            raw = raw | (causal_doc & anc)
    if key_valid is not None:
        raw = raw & (key_valid.bool()[:, None, None, :] | torch.eye(S, dtype=torch.bool, device=device)[None, None])
    if ctx.read_rule == "closed":  # E31c: every token reads its document's windows closed at or before it
        slot = (
            (doc[:, None, :, None] >= 0)
            & (ctx.slot_doc[:, None, None, :] >= 0)
            & (ctx.slot_doc[:, None, None, :] == doc[:, None, :, None])
            & (ctx.slot_close[:, None, None, :] >= 0)
            & (ctx.slot_close[:, None, None, :] <= q[None, None])
        )
    else:
        slot = (
            (side[:, None, :, None] >= 1)
            & (ctx.slot_doc[:, None, None, :] >= 0)
            & (ctx.slot_doc[:, None, None, :] == doc[:, None, :, None])
            & (ctx.slot_side[:, None, None, :] < side[:, None, :, None])
        )
    if ctx.override in ("none", "raw") or not gist:
        slot = torch.zeros_like(slot)
    return torch.cat([raw.expand(B, 1, S, S), slot], dim=-1)


def mix_inplace_kv(k, v, k_bar, v_bar, ctx: MessageCtx):
    """Scatter slot K/V onto sender positions covered by a valid complete block.

    `k`/`v` and `k_bar`/`v_bar` are un-RoPE'd. Returns mixed K/V at length S and `replace`
    [B,S] (True = this prefix position holds a slot, not uncompressed sender KV).
    When `ctx.inplace_raw_kv`, keep token K/V at those positions (skip compressor values)
    and still return the same `replace` mask so receivers cannot see uncompressed remainder.
    """
    B, S, g, dh = k.shape
    r = max(int(ctx.ratio), 1)
    valid_tok = (ctx.slot_doc >= 0).repeat_interleave(r, dim=1)[:, :S]
    replace = valid_tok & (ctx.side == 0) & (ctx.doc >= 0)
    write = replace
    # E27: at r>1 keep raw token K/V on key-span anchors (identity b); r=1 identity
    # slots already are raw keys, so do not punch holes in the replace mask.
    if ctx.anchor is not None and r > 1 and bool(ctx.anchor.any()):
        write = replace & ~ctx.anchor
    if getattr(ctx, "inplace_raw_kv", False):
        return k, v, replace
    k_exp = k_bar.repeat_interleave(r, dim=1)[:, :S]
    v_exp = v_bar.repeat_interleave(r, dim=1)[:, :S]
    k_mix = torch.where(write[..., None, None], k_exp.to(k.dtype), k)
    v_mix = torch.where(write[..., None, None], v_exp.to(v.dtype), v)
    return k_mix, v_mix, write


def dense_inplace_mask(S: int, ctx: MessageCtx, key_valid: Optional[torch.Tensor],
                       replace: torch.Tensor, device) -> torch.Tensor:
    """[B,1,S,S] — causal same-document (raw geometry) minus uncompressed sender leaks."""
    side, doc = ctx.side, ctx.doc
    q = torch.arange(S, device=device)[:, None]
    j = torch.arange(S, device=device)[None, :]
    raw = (j <= q)[None, None] & (doc[:, None, :, None] == doc[:, None, None, :])
    if key_valid is not None:
        raw = raw & (key_valid.bool()[:, None, None, :] | torch.eye(S, dtype=torch.bool, device=device)[None, None])
    recv = (side >= 1)[:, None, :, None]
    send = (side == 0)[:, None, None, :]
    leak = recv & send & (~replace[:, None, None, :])
    return raw & ~leak


def make_inplace_mask_pred(S: int, ctx: MessageCtx, key_valid: Optional[torch.Tensor], replace: torch.Tensor):
    """mask_mod over KV length S for the in-place exclusive read."""
    m = ctx.tag_stride()
    tag, _ = ctx.tags()

    def pred(b, h, q, kv):
        tq = tag[b, q]
        tj = tag[b, kv]
        same_doc = torch.div(tj, m, rounding_mode="floor") == torch.div(tq, m, rounding_mode="floor")
        raw_ok = (kv <= q) & same_doc
        if key_valid is not None:
            raw_ok = raw_ok & (key_valid[b, kv] | (kv == q))
        leak = (ctx.side[b, q] >= 1) & (ctx.side[b, kv] == 0) & (~replace[b, kv])
        return raw_ok & ~leak

    return pred


def attend_inplace(q, k, v, *, ctx: MessageCtx, replace, key_valid, backend, block_masks=None):
    """Global read over in-place mixed K/V (length S). Returns [B,S,h,dh]."""
    B, S, h, dh = q.shape
    g = k.shape[2]
    if backend == "flash":
        raise NotImplementedError("message boundary needs flex or sdpa")
    visible = exclusive_visible(replace, ctx)
    qt, kt, vt = (t.transpose(1, 2) for t in (q, k, v))
    if backend == "flex":
        from torch.nn.attention.flex_attention import create_block_mask

        memo_key = ("message_inplace", ctx.override, ctx.n_slots, getattr(ctx, "anchor_mode", "none"))
        if block_masks is not None and memo_key in block_masks:
            bm = block_masks[memo_key]
        else:
            pred = make_inplace_mask_pred(S, ctx, key_valid, visible)
            bm = create_block_mask(pred, B=B, H=None, Q_LEN=S, KV_LEN=S, device=q.device,
                                   _compile=torch.cuda.is_available())
            if block_masks is not None:
                block_masks[memo_key] = bm
        qt, kt, vt = qt.contiguous(), kt.contiguous(), vt.contiguous()
        out = _get_flex()(qt, kt, vt, block_mask=bm, enable_gqa=(g != h))
        return out.transpose(1, 2)
    if g != h:
        rep = h // g
        kt = kt.repeat_interleave(rep, dim=1)
        vt = vt.repeat_interleave(rep, dim=1)
    mask = dense_inplace_mask(S, ctx, key_valid, visible, q.device)
    out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask)
    return out.transpose(1, 2)


class KVCompressor(nn.Module):
    """One message slot per `ratio` prefix tokens, in the global read's K/V space (E21 / E18c).

    Slot = attention-pooled block: weights softmax_j(h_j · u_g) per kv-head (u zero-init → uniform =
    mean pool), keys pooled *before* `k_norm`, plus a zero-init linear correction from the block's
    mean hidden state. At init this is exact mean pooling; with `ratio=1` every slot is one token's
    K/V exactly (the uncompressed arm U) *until* `u`/`delta` move. `identity_slots` bypasses
    `u`/`delta` for a frozen mean of valid tokens in each block of `r` (r=1: hard copy of
    `k_norm(k_raw)`, `v`; r>1: not last-token copy). RoPE is applied by the caller at the
    slot's position.
    """

    def __init__(self, cfg: PerceiverARConfig):
        super().__init__()
        self.ratio = int(cfg.message_compress_ratio)
        self.g, self.dh = cfg.num_kv_heads, cfg.head_dim
        self.identity_slots = bool(getattr(cfg, "message_identity_slots", False))
        self.u = nn.Parameter(torch.zeros(self.g, cfg.hidden_size))
        self.delta = nn.Linear(cfg.hidden_size, 2 * self.g * self.dh, bias=False)
        nn.init.zeros_(self.delta.weight)

    def participation(self) -> torch.Tensor:
        """Keep compressor params in the graph when a batch has no QUERY (DDP)."""
        return self.u.sum() + self.delta.weight.sum()

    def n_slots(self, S: int) -> int:
        return -(-S // self.ratio)

    def forward(self, h, k_raw, v, k_norm, valid: Optional[torch.Tensor] = None):
        """h [B,S,d] (attn-normed block input), k_raw/v [B,S,g,dh] (k before k_norm) →
        (k̄, v̄) each [B,nb,g,dh]; `valid` [B,S] excludes tokens from the pooling."""
        B, S, d = h.shape
        r, g, dh = self.ratio, self.g, self.dh
        nb = self.n_slots(S)
        pad = nb * r - S
        if pad:
            h = F.pad(h, (0, 0, 0, pad))
            k_raw = F.pad(k_raw, (0, 0, 0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, 0, 0, pad))
        ok = torch.ones(B, S, dtype=torch.bool, device=h.device) if valid is None else valid.bool()
        if pad:
            ok = F.pad(ok, (0, pad), value=False)
        ok = ok.view(B, nb, r)
        if self.identity_slots:
            w = ok.to(dtype=k_raw.dtype)
            w = w / w.sum(dim=2, keepdim=True).clamp(min=1)
            k_bar = torch.einsum("bnr,bnrgd->bngd", w, k_raw.view(B, nb, r, g, dh))
            v_bar = torch.einsum("bnr,bnrgd->bngd", w, v.view(B, nb, r, g, dh))
            z = (self.u.sum() + self.delta.weight.sum()).to(k_bar.dtype) * 0.0
            return k_norm(k_bar) + z, v_bar + z
        hb = h.view(B, nb, r, d)
        scores = torch.einsum("bnrd,gd->bnrg", hb, self.u.to(hb.dtype))
        scores = scores.masked_fill(~ok[..., None], float("-inf"))
        w = torch.softmax(scores.float(), dim=2)
        w = torch.nan_to_num(w, nan=0.0).to(hb.dtype)
        k_bar = torch.einsum("bnrg,bnrgd->bngd", w, k_raw.view(B, nb, r, g, dh))
        v_bar = torch.einsum("bnrg,bnrgd->bngd", w, v.view(B, nb, r, g, dh))
        cnt = ok.sum(dim=2, keepdim=True).clamp(min=1).to(hb.dtype)
        h_mean = (hb * ok[..., None].to(hb.dtype)).sum(dim=2) / cnt
        dk, dv = self.delta(h_mean).view(B, nb, 2, g, dh).unbind(dim=2)
        return k_norm(k_bar) + dk, v_bar + dv


# --------------------------------------------------------------------------------------
# E30: overlapping Perceiver banks (learned queries, no mean residual)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SWPGeometry:
    """Length-scaling window banks. `n_slots = n_windows * bank_size` (C ∝ N)."""

    bank_size: int
    window: int
    stride: int
    n_windows: int
    starts: tuple[int, ...]
    n_slots: int
    n_heads: int
    query_dim: int
    coverage: float
    compression: float
    sliding: bool  # n_windows >= 2 — the sliding claim is live


def swp_resolved_heads(cfg: PerceiverARConfig) -> tuple[int, int]:
    """(n_heads, query_dim) for the write. Count first; width is scoring bandwidth.

    Do not gcd-drop below 4 heads when `query_dim` is not divisible (H=384, 6 Q
    heads, qdim=128 would otherwise silently become 2 heads). Derived head counts
    snap to a ≥4 divisor of qdim; an explicit `--swp_n_heads` keeps the count and
    rounds qdim up.
    """
    requested = int(getattr(cfg, "swp_n_heads", 0) or 0)
    n_heads = requested if requested > 0 else max(4, int(cfg.num_attention_heads))
    qdim = int(getattr(cfg, "swp_query_dim", 0) or 0)
    if qdim <= 0:
        qdim = max(int(cfg.head_dim), 4 * int(cfg.token_embedding_dim))
    if qdim % n_heads == 0:
        return n_heads, qdim
    if requested <= 0:
        for h in (8, 4):
            if qdim % h == 0:
                return h, qdim
    qdim = ((qdim + n_heads - 1) // n_heads) * n_heads
    return n_heads, qdim


def _swp_window_starts(seq_len: int, window: int, stride: int) -> tuple[int, ...]:
    S = int(seq_len)
    W = min(max(int(window), 1), max(S, 1))
    st = max(1, int(stride))
    if S <= W:
        return (0,)
    starts = list(range(0, S - W + 1, st))
    last = S - W
    if starts[-1] != last:
        starts.append(last)
    # unique, still increasing (last is always ≥ the range's final start)
    return tuple(dict.fromkeys(starts))


def swp_geometry(cfg: PerceiverARConfig, seq_len: int) -> SWPGeometry:
    """Derive (K, W, stride, windows) for this length.

    Canonical: K=32, W=8K, stride=0.75 W (notes: 256 / 192). On short sequences
    auto-fit halves K until at least two windows exist, keeping coverage ≈ 8.
    Parameter tensors stay at `swp_bank_size`; unused queries are dummy-summed.
    """
    bank_max = max(1, int(getattr(cfg, "swp_bank_size", SWP_BANK_DEFAULT) or SWP_BANK_DEFAULT))
    coverage = max(1, int(getattr(cfg, "swp_coverage", SWP_COVERAGE_DEFAULT) or SWP_COVERAGE_DEFAULT))
    pinned_w = int(getattr(cfg, "swp_window", 0) or 0)
    pinned_st = int(getattr(cfg, "swp_stride", 0) or 0)
    auto = bool(getattr(cfg, "swp_auto_fit", True))
    S = max(int(seq_len), 1)
    K = bank_max
    n_heads, qdim = swp_resolved_heads(cfg)

    def _pack(k: int) -> tuple[int, int, tuple[int, ...]]:
        w = pinned_w if pinned_w > 0 else coverage * k
        w = min(max(w, 1), S)
        st = pinned_st if pinned_st > 0 else max(1, int(round(w * (1.0 - SWP_OVERLAP_DEFAULT))))
        st = max(1, min(st, w))
        starts = _swp_window_starts(S, w, st)
        return w, st, starts

    W, stride, starts = _pack(K)
    if auto and pinned_w <= 0:
        while len(starts) < 2 and K > 1:
            K = max(1, K // 2)
            W, stride, starts = _pack(K)
    n_w = len(starts)
    n_slots = n_w * K
    return SWPGeometry(
        bank_size=K,
        window=W,
        stride=stride,
        n_windows=n_w,
        starts=starts,
        n_slots=n_slots,
        n_heads=n_heads,
        query_dim=qdim,
        coverage=W / max(K, 1),
        compression=S / max(n_slots, 1),
        sliding=n_w >= 2,
    )


class SlidingWindowPerceiverCompressor(nn.Module):
    """K learned queries per overlapping window, pooling token K/V (E30).

    Slot = attention-weighted sum of the window's `k_raw`/`v` — a filter, not a
    mean. No residual mean, no slot–slot mixer. Queries that auto-fit does not
    use still participate via `participation()` so DDP stays happy.
    """

    def __init__(self, cfg: PerceiverARConfig):
        super().__init__()
        self.bank_max = max(1, int(getattr(cfg, "swp_bank_size", SWP_BANK_DEFAULT) or SWP_BANK_DEFAULT))
        self.g, self.dh = cfg.num_kv_heads, cfg.head_dim
        self.cfg_ref = cfg
        n_heads, qdim = swp_resolved_heads(cfg)
        self.n_heads, self.query_dim = n_heads, qdim
        self.dh_q = qdim // n_heads
        self.norm = nn.RMSNorm(cfg.hidden_size)
        self.q = nn.Parameter(torch.randn(self.bank_max, n_heads, self.dh_q) * cfg.init_std)
        self.wk = nn.Linear(cfg.hidden_size, n_heads * self.dh_q, bias=False)
        self.q_norm = nn.RMSNorm(self.dh_q)
        self.k_norm_q = nn.RMSNorm(self.dh_q)
        # Flat so Muon treats it as a bias, matching ConceptPooler.pos_bias.
        max_w = max(self.bank_max * max(1, int(getattr(cfg, "swp_coverage", SWP_COVERAGE_DEFAULT) or SWP_COVERAGE_DEFAULT)),
                    int(getattr(cfg, "swp_window", 0) or 0),
                    1)
        self.pos_bias = nn.Parameter(torch.zeros(max_w * n_heads))
        self._last_entropy = None
        self._last_geometry = None

    def geometry(self, S: int) -> SWPGeometry:
        return swp_geometry(self.cfg_ref, S)

    def n_slots(self, S: int) -> int:
        return self.geometry(S).n_slots

    def participation(self) -> torch.Tensor:
        return self.q.sum() + self.wk.weight.sum() + self.pos_bias.sum()

    def slot_positions(self, pos: torch.Tensor) -> torch.Tensor:
        """pos [B,S] → slot RoPE positions [B,C] (page centres inside each window)."""
        B, S = pos.shape
        geo = self.geometry(S)
        device = pos.device
        starts = torch.tensor(geo.starts, device=device, dtype=torch.long)
        page = max(geo.window // max(geo.bank_size, 1), 1)
        qix = torch.arange(geo.bank_size, device=device)
        off = (qix + 1) * page - 1
        idx = (starts[:, None] + off[None, :]).clamp(0, S - 1).reshape(-1)
        return pos.index_select(1, idx)

    def forward(self, h, k_raw, v, k_norm, valid: Optional[torch.Tensor] = None,
                window_valid: Optional[torch.Tensor] = None):
        """h [B,S,d], k_raw/v [B,S,g,dh] → (k̄, v̄) [B,C,g,dh].

        `window_valid` [B,n_w,W] is the per-window pooling rule (own earliest side, one
        document). When given it replaces the global `valid` mask, which let a window pool
        tokens that were only poolable in *another* window (a future-token leak)."""
        B, S, d = h.shape
        geo = self.geometry(S)
        self._last_geometry = geo
        n_w, W, K = geo.n_windows, geo.window, geo.bank_size
        H, dh_q = self.n_heads, self.dh_q
        g, dh = self.g, self.dh
        device = h.device
        starts = torch.tensor(geo.starts, device=device, dtype=torch.long)
        tok = starts[:, None] + torch.arange(W, device=device)
        in_range = tok < S
        tok = tok.clamp(max=max(S - 1, 0))
        ok = in_range[None].expand(B, n_w, W)
        if window_valid is not None:
            ok = ok & window_valid.bool()
        elif valid is not None:
            ok = ok & valid.bool()[:, tok]
        hn = self.norm(h)
        hb = hn[:, tok]  # [B, n_w, W, d]
        k_win = k_raw[:, tok]  # [B, n_w, W, g, dh]
        v_win = v[:, tok]
        k_s = self.k_norm_q(self.wk(hb).view(B, n_w, W, H, dh_q))
        q = self.q_norm(self.q[:K])  # [K, H, dh_q]
        logits = torch.einsum("khd,bnwhd->bnkhw", q, k_s) / math.sqrt(dh_q)
        bias = self.pos_bias[: W * H].view(W, H).t()  # [H, W]
        logits = logits + bias[None, None, None]
        logits = logits.masked_fill(~ok[:, :, None, None, :], float("-inf"))
        w_h = torch.softmax(logits.float(), dim=-1)
        w_h = torch.nan_to_num(w_h, nan=0.0)
        w = w_h.mean(dim=3).to(k_raw.dtype)  # [B, n_w, K, W]
        live = ok.any(dim=-1)  # [B, n_w]
        w = w * live[:, :, None, None].to(w.dtype)
        k_bar = torch.einsum("bnkw,bnwgd->bnkgd", w, k_win)
        v_bar = torch.einsum("bnkw,bnwgd->bnkgd", w, v_win)
        k_bar = k_bar.reshape(B, n_w * K, g, dh)
        v_bar = v_bar.reshape(B, n_w * K, g, dh)
        # unused auto-fit tail (queries, pos_bias beyond W) stays in the graph for DDP
        extra_q = self.q[K:].sum() if K < self.bank_max else self.q.sum() * 0.0
        used_b = W * H
        extra_b = self.pos_bias[used_b:].sum() if used_b < self.pos_bias.numel() else self.pos_bias.sum() * 0.0
        z = (extra_q + extra_b).to(k_bar.dtype) * 0.0
        # entropy of the token distribution (diagnostic: smear ≈ log W)
        w_tok = w.clamp(min=0)
        w_tok = w_tok / w_tok.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        ent = -(w_tok * (w_tok + 1e-12).log()).sum(dim=-1)
        live_f = live[:, :, None].expand_as(ent)
        if bool(live_f.any()):
            self._last_entropy = float(ent[live_f].mean().detach())
        else:
            self._last_entropy = float("nan")
        return k_norm(k_bar) + z, v_bar + z


class PrefixAEHead(nn.Module):
    """Weak linear reconstruction of each r-token block from its slot K (E26)."""

    def __init__(self, g: int, dh: int, r: int, vocab: int):
        super().__init__()
        self.r = int(r)
        self.vocab = int(vocab)
        self.proj = nn.Linear(g * dh, self.r * vocab, bias=False)

    def forward(self, k_bar: torch.Tensor) -> torch.Tensor:
        """k_bar [B,nb,g,dh] → logits [B,nb,r,V]."""
        B, nb, g, dh = k_bar.shape
        return self.proj(k_bar.reshape(B, nb, g * dh)).view(B, nb, self.r, self.vocab)


def note_age_bias(pos: torch.Tensor, slot_pos: torch.Tensor, slope: torch.Tensor, unit: float,
                  mode: str) -> torch.Tensor:
    """E33d: additive score bias on the note columns, [B,h,S,C] (fp32).

    bias[b,h,t,c] = −slope[h] · f(max(0, pos[b,t] − slot_pos[b,c]) / unit), f = log1p ("log") or
    identity ("linear"). `pos` [B,S] are the readers' positions in their documents, `slot_pos` [B,C]
    each note's read position (the writer's expected position of what its latent read)."""
    age = (pos.to(torch.float32)[:, :, None] - slot_pos.to(torch.float32)[:, None, :]).clamp(min=0.0) / float(unit)
    f = torch.log1p(age) if mode == "log" else age
    return -slope.to(torch.float32)[None, :, None, None] * f[:, None]


def note_rank_logcount(q_slot: torch.Tensor, k_bar: torch.Tensor, ctx: "MessageCtx", *, scale: float, rep: int,
                       margin: float, sharp: float, chunk: int = 1024,
                       gate_heads: Optional[list] = None) -> torch.Tensor:
    """E33e: how many NEWER notes match the reader about as well as its best note, per page, [B,h,S,n_w] fp32.

    For reader t, head h and visible note c (same document, page closed at or before t — the closed read),
    l = q_slot·k̄ · scale is the read's own note score and m the best visible score. The match gate is
    σ(sharp · (l − m + margin)); a page's count is the summed gate over the visible notes of every strictly
    newer page (later close), and the returned value is log(1 + count). A lone fact has no newer match, so it
    keeps its score at any length; among several matches (Anna's ten moves) the newest gets 0, the one
    before it ≈ log 2, … — an order that does not grow with the document. Computed without gradient (the
    read's scores are trained by the read itself); only the per-head strength in front of it learns.
    `rep` = notes per page (latents × reader tokens): the pages are the n_w = C / rep groups of the slot axis.
    `gate_heads` (E33g2): the match is the MEAN score of these heads (the content heads that find the asked person's
    facts) and every head gets that one count — so the order heads rank the asked person's notes, not anyone's."""
    B, S, h, dh = q_slot.shape
    C, g = k_bar.shape[1], k_bar.shape[2]
    n_w = C // rep
    with torch.no_grad():
        sd, sc = ctx.slot_doc, ctx.slot_close  # [B,C]
        wclose = sc.view(B, n_w, rep)[..., 0]  # every note of a page shares its close
        newer = (wclose[:, :, None] > wclose[:, None, :]).float()  # [B, w', w]: page w' is newer than page w
        kbh = k_bar.float().repeat_interleave(h // g, dim=2)  # [B,C,h,dh]
        tpos = torch.arange(S, device=q_slot.device)
        out = torch.zeros(B, h, S, n_w, dtype=torch.float32, device=q_slot.device)
        for s0 in range(0, S, chunk):
            s1 = min(S, s0 + chunk)
            vis = ((sd[:, None, :] >= 0) & (sd[:, None, :] == ctx.doc[:, s0:s1, None])
                   & (sc[:, None, :] >= 0) & (sc[:, None, :] <= tpos[None, s0:s1, None]))  # [B,s,C]
            l = torch.einsum("bshd,bchd->bhsc", q_slot[:, s0:s1].float(), kbh) * scale
            l = l.masked_fill(~vis[:, None], float("-inf"))
            if gate_heads:
                l = l[:, gate_heads].masked_fill(~vis[:, None], 0.0).mean(1, keepdim=True)
                l = l.masked_fill(~vis[:, None], float("-inf"))
            m = l.amax(-1, keepdim=True)
            m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
            gate = torch.sigmoid(sharp * (l - m + margin))  # exactly 0 on invisible notes
            gw = gate.view(B, l.shape[1], s1 - s0, n_w, rep).sum(-1)
            out[:, :, s0:s1] = torch.log1p(torch.einsum("bhsk,bkw->bhsw", gw, newer))  # one gate head broadcasts
    return out


@torch.no_grad()
def score_notes(qs: torch.Tensor, raw_lse: torch.Tensor, k_bar: torch.Tensor) -> torch.Tensor:
    """Agent A's side of a request: B's note queries `qs` [B,P,h,dh] and raw log-totals `raw_lse` [B,P,h] (from
    `capture_note_mass`) against A's notebook keys `k_bar` [B,nb,g,dh] → each note's share of B's read, summed over
    heads, [B,P,nb] — the same numbers `capture_note_mass` gives with the whole notebook visible."""
    rep = qs.shape[2] // k_bar.shape[2]
    sl = torch.einsum("bphd,bchd->bphc", qs.float(), k_bar.float().repeat_interleave(rep, dim=2)) * qs.shape[-1] ** -0.5
    lse = torch.logsumexp(torch.cat([raw_lse.float()[..., None], sl], -1), -1, keepdim=True)
    return torch.exp(sl - lse).sum(2)


@torch.no_grad()
def capture_note_mass(q, k, k_bar, ctx: MessageCtx, key_valid, *, q_slot=None) -> None:
    """Notes-budget exam: the share of each note in this read's attention, at the query positions `ctx.capture["q_pos"]`
    [B,P], summed over heads → appended to `ctx.capture["mass"]` as [B,P,nb] (one entry per read: a looped model
    appends one per round). The softmax is the read's own: raw keys in the raw window ‖ the notes this query may
    see, logits q·k and q_slot·k̄ (or q·k̄) at scale 1/√dh. The E33d / E33e note terms are not included.
    With `_note_keep` set, the notes this query could see in the whole notebook are scored (`capture["slot_close_all"]`),
    hidden ones included: what agent A computes when B sends this query (B adds its raw-key total per head)."""
    cap = ctx.capture
    if cap.get("slot_close_all") is not None:
        ctx = dataclasses.replace(ctx, slot_close=cap["slot_close_all"])
    qp = cap["q_pos"].to(q.device)
    B, S, h, dh = q.shape
    g, nb = k.shape[2], k_bar.shape[1]
    rep = h // g
    bi = torch.arange(B, device=q.device)[:, None]
    sc = dh ** -0.5
    qq = q[bi, qp].float()                                   # [B,P,h,dh]
    qs = (q_slot if q_slot is not None else q)[bi, qp].float()
    kb = k_bar.float().repeat_interleave(rep, dim=2)         # [B,nb,h,dh]
    sl = torch.einsum("bphd,bchd->bphc", qs, kb) * sc
    pred = make_message_mask_pred(S, ctx, key_valid)
    kv = S + torch.arange(nb, device=q.device)[None, None]
    vis = pred(bi[:, :, None], None, qp[:, :, None], kv)     # [B,P,nb]
    sl = sl.masked_fill(~vis[:, :, None], float("-inf"))
    W = int(ctx.raw_window or 0) or (int(qp.max()) + 1)
    j = qp[..., None] - torch.arange(W, device=q.device)     # [B,P,W]
    kr = k[bi[..., None], j.clamp(min=0)].float().repeat_interleave(rep, dim=3)  # [B,P,W,h,dh]
    rl = torch.einsum("bphd,bpwhd->bphw", qq, kr) * sc
    ok = pred(bi[:, :, None], None, qp[:, :, None], j.clamp(min=0)) & (j >= 0)
    rl = rl.masked_fill(~ok[:, :, None], float("-inf"))
    lse = torch.logsumexp(torch.cat([rl, sl], -1), -1, keepdim=True)
    cap.setdefault("mass", []).append(torch.exp(sl - lse).nan_to_num(0.0).sum(2))
    # the request itself, for an agent A that scores its own notebook (`score_notes`): B's note query per head and the
    # log-total of B's own raw attention per head
    cap.setdefault("queries", []).append((qs, torch.logsumexp(rl, -1)))


def read_target_loss(q, k, k_bar, ctx: MessageCtx, key_valid, *, q_slot=None) -> None:
    """Text multi-hop (2026-10-17): round r of a question's read should land on fact r of its chain.

    For this round's targets (`ctx.read_targets` rows with round == `ctx.read_round`) the share of the read's own
    softmax (raw window ‖ the notes this query may see, logits q·k and q_slot·k̄ at 1/√dh, mean over heads) that falls
    on the fact — its raw tokens where they sit in the window, the notes of every page covering it otherwise — is
    turned into −log(share) and appended to `ctx.read_losses`. Differentiable; the E33d / E33e note terms are not
    included (as in `capture_note_mass`)."""
    rt = ctx.read_targets
    sel = (rt[..., 1] == int(ctx.read_round)) & (rt[..., 0] >= 0)
    if not bool(sel.any()):
        return
    bi, ti = sel.nonzero(as_tuple=True)
    qp, t0, t1 = rt[bi, ti, 0], rt[bi, ti, 2], rt[bi, ti, 3]
    B, S, h, dh = q.shape
    g, nb = k.shape[2], k_bar.shape[1]
    rep = h // g
    dev = q.device
    pred = make_message_mask_pred(S, ctx, key_valid)
    kv = S + torch.arange(nb, device=dev)[None]
    vis = pred(bi[:, None], None, qp[:, None], kv)                       # [N,nb]
    W = min(int(ctx.raw_window or 0) or S, S)
    j = qp[:, None] - torch.arange(W, device=dev)[None]                  # [N,W] raw positions, newest first
    jc = j.clamp(min=0)
    ok = pred(bi[:, None], None, qp[:, None], jc) & (j >= 0)
    raw_t = ok & (j >= t0[:, None]) & (j <= t1[:, None])
    page = torch.arange(nb, device=dev) // max(1, int(ctx.notes_per_page))
    st = ctx.page_starts.to(dev)[page.clamp(max=ctx.page_starts.numel() - 1)]
    note_t = vis & (st[None] <= t1[:, None]) & (st[None] + int(ctx.page_window) > t0[:, None])
    if ctx.read_target == "note" and ctx.slot_pos is not None:
        # the notes whose latent read the span (its expected position within 2 tokens of it); the page if none does
        sp = ctx.slot_pos.to(dev)[bi]                                     # [N,nb]
        near = vis & (sp >= t0[:, None] - 2) & (sp <= t1[:, None] + 2)
        note_t = torch.where(near.any(-1, keepdim=True), near, note_t)
    has = raw_t.any(-1) | note_t.any(-1)
    if not bool(has.any()):
        return
    bi, qp, vis, ok, jc, raw_t, note_t = bi[has], qp[has], vis[has], ok[has], jc[has], raw_t[has], note_t[has]
    N = bi.shape[0]
    sc = dh ** -0.5
    with torch.autocast(device_type=dev.type, enabled=False):  # fp32 throughout (autocast would make einsum bf16)
        qq = q[bi, qp].float().view(N, g, rep, dh)
        qs = (q_slot if q_slot is not None else q)[bi, qp].float().view(N, g, rep, dh)
        sl = torch.einsum("ngrd,ncgd->ngrc", qs, k_bar[bi].float()).reshape(N, h, nb) * sc
        rl = torch.einsum("ngrd,nwgd->ngrw", qq, k[bi[:, None], jc].float()).reshape(N, h, W) * sc
        neg = torch.finfo(torch.float32).min
        rl = rl.masked_fill(~ok[:, None], neg)
        sl = sl.masked_fill(~vis[:, None], neg)
        lse = torch.logsumexp(torch.cat([rl, sl], -1), -1)
        hit = torch.logsumexp(torch.cat([rl.masked_fill(~raw_t[:, None], neg),
                                         sl.masked_fill(~note_t[:, None], neg)], -1), -1)
        share = torch.exp(hit - lse).mean(-1)                             # [N] mean over heads
        ctx.read_losses.append(-torch.log(share.clamp(min=1e-6)))


@torch.no_grad()
def note_topk_threshold(q_slot: torch.Tensor, k_bar: torch.Tensor, ctx: MessageCtx, key_valid, *, k: int,
                        chunk: int = 1024) -> torch.Tensor:
    """E33n: per (row, head, query) the k-th best score among the notes this query may see, [B,h,S] fp32.

    The score is the read's own slot logit, q_slot·k̄ / √dh (the logit `attend_message` gives the notes). A query that
    sees at most k notes gets −inf (it keeps all of them). Computed in query chunks without gradient: the choice of
    the k notes carries no gradient, the logits of the kept notes keep theirs (LSA's native selection, arXiv
    2610.42147, applied to compressed notes instead of raw keys). One KV head is shared by its query heads, so each
    query head ranks the notes by its own score."""
    B, S, h, dh = q_slot.shape
    C, g = k_bar.shape[1], k_bar.shape[2]
    rep = h // g
    dev = q_slot.device
    sc = dh ** -0.5
    pred = make_message_mask_pred(S, ctx, key_valid)
    bi = torch.arange(B, device=dev)[:, None, None]
    kv = S + torch.arange(C, device=dev)[None, None, :]
    kb = k_bar.float()
    kk = min(int(k), C)
    out = torch.full((B, h, S), float("-inf"), dtype=torch.float32, device=dev)
    for s0 in range(0, S, chunk):
        s1 = min(S, s0 + chunk)
        qi = torch.arange(s0, s1, device=dev)[None, :, None]
        vis = pred(bi, None, qi, kv)                                                     # [B,s,C]
        qq = q_slot[:, s0:s1].float().reshape(B, s1 - s0, g, rep, dh)
        lg = torch.einsum("bsgrd,bcgd->bgrsc", qq, kb).reshape(B, h, s1 - s0, C) * sc
        lg = lg.masked_fill(~vis[:, None], float("-inf"))
        t = lg.topk(kk, dim=-1).values[..., -1]                                          # [B,h,s]
        many = (vis.sum(-1) > kk)[:, None]                                               # [B,1,s]
        out[:, :, s0:s1] = torch.where(many, t, torch.full_like(t, float("-inf")))
    return out


def attend_message(q, k, v, k_bar, v_bar, *, ctx: MessageCtx, key_valid, backend, block_masks=None,
                   q_slot=None, note_bias=None, opened=None, gist: bool = True):
    """Global read over raw keys ‖ message slots with the E21 mask. Returns [B,S,h,dh].

    `q_slot` (E31c "reader" slot keys): the query used against the slots instead of `q` (the
    un-rotated query, while `q` is RoPE'd for the raw keys). One softmax over both, done exactly by
    concatenating head dims: Q = [q, q_slot], raw K = [k, 0], slot K = [0, k̄], scale 1/√dh — so
    the raw logits are q·k and the slot logits q_slot·k̄. Values keep width dh.

    `note_bias` (E33d) = (slope [h], pos [B,S], slot_pos [B,C], unit, mode): adds `note_age_bias` to the
    slot logits only (flex `score_mod`, or a float mask on the SDPA path); raw logits are unchanged.
    E33e (mode "rank") = (slope [h], logcount [B,h,S,n_w], None, rep, "rank"): adds −slope[h] · logcount at
    each note's page (`note_rank_logcount`).

    E33p: `opened` (nn.exact_read.OpenTable) lets each query also read the raw tokens it opened beyond the window (its
    own per-query table; the kernel is exact, not sparse in compute: plan §0.2); `gist=False` masks the notes."""
    B, S, h, dh = q.shape
    g = k.shape[2]
    if backend == "flash":
        raise NotImplementedError("message boundary needs flex or sdpa")
    if opened is not None or not gist:
        if note_bias is not None or q_slot is not None or int(getattr(ctx, "note_topk", 0) or 0) > 0:
            raise NotImplementedError("the E33p read is not combined with note_bias, reader slot queries or top-k")
        return _attend_open(q, k, v, k_bar, v_bar, ctx=ctx, key_valid=key_valid, backend=backend, opened=opened,
                            gist=gist)
    if getattr(ctx, "capture", None) is not None:
        capture_note_mass(q, k, k_bar, ctx, key_valid, q_slot=q_slot)
    if getattr(ctx, "read_losses", None) is not None and ctx.read_targets is not None:
        read_target_loss(q, k, k_bar, ctx, key_valid, q_slot=q_slot)
    # E33n top-k note read: a note below its query's and head's k-th best score is cut from the softmax
    topk = int(getattr(ctx, "note_topk", 0) or 0)
    tau = None
    if topk > 0 and k_bar.shape[1] > topk and ctx.override == "real":
        if note_bias is not None:
            raise NotImplementedError("lm_read_topk is not combined with note_bias (E33d / E33e)")
        qs0 = q_slot if q_slot is not None else q
        # small slack below the k-th score: the kernel's bf16-input scores and these fp32 ones differ by ~1e-6
        tau = note_topk_threshold(qs0, k_bar, ctx, key_valid, k=topk) - 1e-3
        if backend != "flex":  # SDPA (CPU / MPS tests): the keep mask on the slot columns, [B,h,S,C]
            rep_t = h // g
            lg = torch.einsum("bshd,bchd->bhsc", qs0.float(), k_bar.float().repeat_interleave(rep_t, dim=2)) * dh ** -0.5
            topk_keep = lg >= tau[..., None]
    scale = None
    if q_slot is not None:
        q = torch.cat([q, q_slot.to(q.dtype)], dim=-1)
        k = torch.cat([k, torch.zeros_like(k)], dim=-1)
        k_bar = torch.cat([torch.zeros_like(k_bar), k_bar], dim=-1)
        scale = dh ** -0.5
    K = torch.cat([k, k_bar.to(k.dtype)], dim=1)
    V = torch.cat([v, v_bar.to(v.dtype)], dim=1)
    qt, kt, vt = (t.transpose(1, 2) for t in (q, K, V))
    if backend == "flex":
        from torch.nn.attention.flex_attention import create_block_mask

        memo_key = ("message", ctx.override, ctx.n_slots, getattr(ctx, "anchor_mode", "none"), ctx.raw_window)
        if block_masks is not None and memo_key in block_masks:
            bm = block_masks[memo_key]
        else:
            pred = make_message_mask_pred(S, ctx, key_valid)
            if S * (S + ctx.n_slots) > _CHUNKED_MASK_PAIRS and getattr(ctx, "anchor_mode", "none") == "none":
                bm = _band_block_mask(pred, B=B, Q_LEN=S, KV_LEN=S + ctx.n_slots, window=int(ctx.raw_window or 0),
                                      causal=True, device=q.device, extra_blocks=_message_extra_blocks(ctx, S))
            elif S * (S + ctx.n_slots) > _CHUNKED_MASK_PAIRS:
                bm = _chunked_block_mask(pred, B=B, Q_LEN=S, KV_LEN=S + ctx.n_slots, device=q.device)
            else:
                bm = create_block_mask(pred, B=B, H=None, Q_LEN=S, KV_LEN=S + ctx.n_slots, device=q.device,
                                       _compile=torch.cuda.is_available())
            if block_masks is not None:
                block_masks[memo_key] = bm
        qt, kt, vt = qt.contiguous(), kt.contiguous(), vt.contiguous()
        score_mod, kernel_options = None, None
        if note_bias is not None:
            slope, pos_t, spos, unit, mode = note_bias
            # One copy of the slopes per (row, head, query): flex accumulates a captured buffer's gradient
            # with atomic adds, and 9 shared addresses made the backward 2.3× slower (Polonez, 30M, 4k).
            sl = slope.to(torch.float32)[None, :, None].expand(B, h, S).contiguous()
            if mode == "rank":
                # One captured buffer, the bias per (row, head, reader, page) with the strength already in it (its
                # gradient reaches the strength through autograd). A page index depends on the key, so the buffer is
                # gathered as a full query × key tile: with the default 128 × 128 blocks that overflowed the 3090's
                # shared memory (148 KB of 99 KB), hence the smaller blocks.
                nbw = (-slope.to(torch.float32)[None, :, None, None] * pos_t.to(torch.float32)).contiguous()
                rep_i = int(unit)
                kernel_options = {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 1,
                                  "bwd_BLOCK_M1": 32, "bwd_BLOCK_N1": 64, "bwd_BLOCK_M2": 64, "bwd_BLOCK_N2": 32}

                def score_mod(score, b, hh, q_idx, kv_idx):
                    w = torch.div(torch.clamp(kv_idx - S, min=0), rep_i, rounding_mode="floor")
                    return torch.where(kv_idx >= S, score + nbw[b, hh, q_idx, w], score)
            else:
                pos_f, spos_f = pos_t.to(torch.float32), spos.to(torch.float32)
                unit_f, log_f = float(unit), mode == "log"

                def score_mod(score, b, hh, q_idx, kv_idx):
                    c = torch.clamp(kv_idx - S, min=0)
                    age = torch.clamp(pos_f[b, q_idx] - spos_f[b, c], min=0.0) / unit_f
                    f = torch.log1p(age) if log_f else age
                    return torch.where(kv_idx >= S, score - sl[b, hh, q_idx] * f, score)
        elif tau is not None:
            tau_c = tau.contiguous()

            def score_mod(score, b, hh, q_idx, kv_idx):
                return torch.where((kv_idx >= S) & (score < tau_c[b, hh, q_idx]), -float("inf"), score)

        if kernel_options is not None and torch.cuda.is_available():
            out = _get_flex()(qt, kt, vt, block_mask=bm, enable_gqa=(g != h), scale=scale, score_mod=score_mod,
                              kernel_options=kernel_options)
        else:
            out = _get_flex()(qt, kt, vt, block_mask=bm, enable_gqa=(g != h), scale=scale, score_mod=score_mod)
        return out.transpose(1, 2)
    if g != h:
        rep = h // g
        kt = kt.repeat_interleave(rep, dim=1)
        vt = vt.repeat_interleave(rep, dim=1)
    mask = dense_message_mask(S, ctx, key_valid, q.device)
    if tau is not None:  # E33n on SDPA: cut the notes below each query's and head's k-th score
        mask = mask.expand(B, h, S, mask.shape[-1]).clone()
        mask[..., S:] &= topk_keep
    if note_bias is not None:  # E33d: float mask, per head, the bias on the slot columns only
        slope, pos_t, spos, unit, mode = note_bias
        fm = torch.zeros(mask.shape, dtype=torch.float32, device=q.device).masked_fill(~mask, float("-inf"))
        if mode == "rank":  # E33e: the page count broadcast to the page's notes
            nb = -slope.to(torch.float32)[None, :, None, None] * pos_t.to(torch.float32).repeat_interleave(int(unit), dim=-1)
        else:
            nb = note_age_bias(pos_t, spos, slope, unit, mode)
        mask = torch.cat([fm[..., :S].expand(B, h, S, S), fm[..., S:] + nb], dim=-1).to(qt.dtype)
    dv = vt.shape[-1]
    if qt.shape[-1] != dv:
        # Reader mode (QK width 2·dh, V width dh). Some SDPA backends assume equal widths (MPS
        # returns the QK width; CUDA flash needs them equal), so pad V with zeros and slice: exact.
        vt = F.pad(vt, (0, qt.shape[-1] - dv))
    out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask, scale=scale)[..., :dv]
    return out.transpose(1, 2)


def _attend_open(q, k, v, k_bar, v_bar, *, ctx: MessageCtx, key_valid, backend, opened, gist: bool):
    """E33p read: raw window ‖ opened raw tokens ‖ notes (gist) in one softmax. [B,S,h,dh] → [B,S,h,dh]."""
    from nn.exact_read import dense_open, open_term

    B, S, h, dh = q.shape
    g = k.shape[2]
    rw = int(ctx.raw_window or 0)
    K = torch.cat([k, k_bar.to(k.dtype)], dim=1)
    V = torch.cat([v, v_bar.to(v.dtype)], dim=1)
    qt, kt, vt = (t.transpose(1, 2) for t in (q, K, V))
    if backend == "flex":
        term = open_term(opened.T, opened.index.codes, cap=opened.cap, raw_window=rw) if opened is not None else None
        pred = make_message_mask_pred(S, ctx, key_valid, opened=term, gist=gist)
        extra = []
        if gist:
            e = _message_extra_blocks(ctx, S)
            if e is not None:
                extra.append(e)
        if opened is not None:
            extra.append(opened.extra_blocks())
        bm = _band_block_mask(pred, B=B, Q_LEN=S, KV_LEN=S + ctx.n_slots, window=rw, causal=True, device=q.device,
                              extra_blocks=torch.cat(extra, dim=-1) if extra else None)
        out = _get_flex()(qt.contiguous(), kt.contiguous(), vt.contiguous(), block_mask=bm, enable_gqa=(g != h))
        return out.transpose(1, 2)
    if g != h:
        rep = h // g
        kt = kt.repeat_interleave(rep, dim=1)
        vt = vt.repeat_interleave(rep, dim=1)
    od = dense_open(opened.T, opened.index.codes, cap=opened.cap, raw_window=rw) if opened is not None else None
    mask = dense_message_mask(S, ctx, key_valid, q.device, opened=od, gist=gist)
    out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask)
    return out.transpose(1, 2)


def _attend_catalogue(q, k, v, sink_k, sink_v, *, ctx: MessageCtx, key_valid, backend, opened):
    """E33t catalogue read: one softmax over the raw window ‖ the raw tokens this query opened ‖ the learned empty slots.
    The notes do not appear (they only chose what opened). q [B,S,h,dh], k / v [B,S,g,dh], sink_k / sink_v [n,dh] or
    None, `opened` (nn.exact_read.OpenTable) or None → [B,S,h,dh]. A slot is readable by every valid query."""
    from nn.exact_read import dense_open, open_term

    from nn.exact_read import ChoiceList

    B, S, h, dh = q.shape
    g = k.shape[2]
    rw = int(ctx.raw_window or 0)
    n = 0 if sink_k is None else int(sink_k.shape[0])
    if isinstance(opened, ChoiceList):  # E33t stage C: the list read (evaluation at 128k–1M)
        if ctx.anchor is not None and bool(ctx.anchor.any()):
            raise NotImplementedError("the list read has no anchors")
        tag, _ = ctx.tags()
        ek = sink_k.to(k.dtype)[:, None, :].expand(n, g, dh) if n else None
        ev = sink_v.to(v.dtype)[:, None, :].expand(n, g, sink_v.shape[-1]) if n else None
        return attend_list(q, k, v, opened=opened, raw_window=rw, tag=tag, key_valid=key_valid, extra_k=ek,
                           extra_v=ev)
    if n:
        K = torch.cat([k, sink_k.to(k.dtype)[None, :, None, :].expand(B, n, g, dh)], dim=1)
        V = torch.cat([v, sink_v.to(v.dtype)[None, :, None, :].expand(B, n, g, dh)], dim=1)
    else:
        K, V = k, v
    qt, kt, vt = (t.transpose(1, 2) for t in (q, K, V))
    tag, _ = ctx.tags()
    if backend == "flex":
        term = open_term(opened.T, opened.index.codes, cap=opened.cap, raw_window=rw) if opened is not None else None
        base = make_message_mask_pred(S, ctx, key_valid, opened=term, gist=False)

        def pred(b, hh, qi, kv):
            return torch.where(kv < S, base(b, hh, qi, kv), (kv - S < n) & (tag[b, qi] >= 0))

        nqb = -(-S // 128)
        extra = []
        if n:
            lo_b, hi_b = S // 128, (S + n - 1) // 128
            extra.append(torch.tensor([lo_b, hi_b], device=q.device).expand(B, nqb, 2))
        if opened is not None:
            extra.append(opened.extra_blocks())
        bm = _band_block_mask(pred, B=B, Q_LEN=S, KV_LEN=S + n, window=rw, causal=True, device=q.device,
                              extra_blocks=torch.cat(extra, dim=-1) if extra else None)
        out = _get_flex()(qt.contiguous(), kt.contiguous(), vt.contiguous(), block_mask=bm, enable_gqa=(g != h))
        return out.transpose(1, 2)
    if g != h:
        rep = h // g
        kt = kt.repeat_interleave(rep, dim=1)
        vt = vt.repeat_interleave(rep, dim=1)
    od = dense_open(opened.T, opened.index.codes, cap=opened.cap, raw_window=rw) if opened is not None else None
    raw = dense_message_mask(S, ctx, key_valid, q.device, opened=od, gist=False)[..., :S]
    mask = torch.cat([raw, (tag >= 0)[:, None, :, None].expand(B, raw.shape[1], S, n)], dim=-1) if n else raw
    out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask)
    return out.transpose(1, 2)


def attend_list(q, k, v, *, opened, raw_window: int, tag: torch.Tensor, key_valid, extra_k=None, extra_v=None,
                ds: Optional[torch.Tensor] = None, n_sinks: int = 0, valid_query: bool = False,
                chunk: int = 256, q_offset: int = 0) -> torch.Tensor:
    """E33t stage C (plan §10.3), evaluation at 128k–1M: the exact read without the [B, S, G] table. Per chunk of
    queries, one softmax over the raw window ‖ the raw tokens each query opened (`opened`, nn.exact_read.ChoiceList, or
    None) ‖ the extra keys: the catalogue's learned empty slots (`extra_k` / `extra_v` [n, g, dh], readable by every
    query with tag ≥ 0) or LSA's sinks (the `n_sinks` first tokens of the query's document, `ds` [B, S] its start;
    those inside the window are read there, once). Window keys: j ≤ q, q − j < raw_window, tag[j] == tag[q]; opened
    and sink keys: tag[j] == tag[q]; with `valid_query` (LSA) a query of tag < 0 reads nothing raw; key_valid[j] (or
    j == q) as in the table's masks. Same keys and weights as `_attend_catalogue` / `attend_lsa` with the table (tests:
    `test_list_read_matches_table`). q [B,S,h,dh], k / v [B,S,g,dh], tag [B,S] int → [B,S,h,dh]; scale 1/√dh, fp32.

    `q_offset` (cached decoding, nn/incremental.py): q holds the queries [q_offset, q_offset + Q) of the row that
    k / v / tag cover (S = k.shape[1]); the output has Q rows."""
    B, Q, h, dh = q.shape
    S = int(k.shape[1])
    q0 = int(q_offset)
    g = k.shape[2]
    rep = h // g
    rw = int(raw_window)
    sc = dh ** -0.5
    kvf = key_valid.bool() if key_valid is not None else None
    tag = tag.long()
    neg = float("-inf")
    out = torch.empty(B, Q, h, v.shape[-1], dtype=q.dtype, device=q.device)

    def take(x, pos):  # x [B, S, ...] at pos [B, ch, P] → [B, ch, P, ...]
        Bp, ch, P = pos.shape
        flat = pos.reshape(Bp, ch * P)
        if x.dim() == 2:
            return x.gather(1, flat).view(Bp, ch, P)
        idx = flat.view(Bp, ch * P, *([1] * (x.dim() - 2))).expand(Bp, ch * P, *x.shape[2:])
        return x.gather(1, idx).view(Bp, ch, P, *x.shape[2:])

    for s0 in range(q0, q0 + Q, chunk):
        s1 = min(q0 + Q, s0 + chunk)
        ch = s1 - s0
        qp = torch.arange(s0, s1, device=q.device)
        qc = q[:, s0 - q0:s1 - q0].float().reshape(B, ch, g, rep, dh)
        tq = tag[:, s0:s1]
        logits, vals = [], []
        # the raw window
        j0 = max(0, s0 - rw + 1)
        jw = torch.arange(j0, s1, device=q.device)
        d = qp[:, None] - jw[None, :]
        ok = ((d >= 0) & (d < rw))[None] & (tag[:, j0:s1][:, None, :] == tq[..., None])
        if valid_query:
            ok = ok & (tq >= 0)[..., None]
        if kvf is not None:
            ok = ok & (kvf[:, j0:s1][:, None, :] | (d == 0)[None])
        kw, vw = k[:, j0:s1].float(), v[:, j0:s1].float()
        lw = torch.einsum("bqgrd,bkgd->bqgrk", qc, kw) * sc
        logits.append(lw.masked_fill(~ok[:, :, None, None, :], neg))
        vals.append(("shared", vw))
        # the opened tokens
        if opened is not None:
            pos, ok = opened.opened(s0, s1, rw)
            if pos.shape[-1]:
                ok = ok & (take(tag, pos) == tq[..., None])
                if valid_query:
                    ok = ok & (tq >= 0)[..., None]
                if kvf is not None:
                    ok = ok & take(kvf, pos)
                ko, vo = take(k, pos).float(), take(v, pos).float()                      # [B, ch, P, g, dh]
                lo = torch.einsum("bqgrd,bqpgd->bqgrp", qc, ko) * sc
                logits.append(lo.masked_fill(~ok[:, :, None, None, :], neg))
                vals.append(("own", vo))
        # learned empty slots (catalogue)
        if extra_k is not None and extra_k.shape[0]:
            le = torch.einsum("bqgrd,ngd->bqgrn", qc, extra_k.float()) * sc
            logits.append(le.masked_fill(~(tq >= 0)[:, :, None, None, None], neg))
            vals.append(("slots", extra_v.float()))
        # LSA's sinks outside the window
        if n_sinks:
            sp = ds[:, s0:s1][..., None] + torch.arange(n_sinks, device=q.device)               # [B, ch, n]
            ok = (sp <= qp[None, :, None]) & (qp[None, :, None] - sp >= rw) & (sp < S)
            spc = sp.clamp(max=S - 1)
            ok = ok & (take(tag, spc) == tq[..., None])
            if valid_query:
                ok = ok & (tq >= 0)[..., None]
            if kvf is not None:
                ok = ok & take(kvf, spc)
            ks, vs = take(k, spc).float(), take(v, spc).float()
            ls = torch.einsum("bqgrd,bqpgd->bqgrp", qc, ks) * sc
            logits.append(ls.masked_fill(~ok[:, :, None, None, :], neg))
            vals.append(("own", vs))
        w = torch.nan_to_num(torch.softmax(torch.cat(logits, dim=-1), dim=-1), nan=0.0)
        o, a = 0.0, 0
        for lg, (kind, val) in zip(logits, vals):
            n = lg.shape[-1]
            wi = w[..., a:a + n]
            a += n
            if kind == "shared":
                o = o + torch.einsum("bqgrk,bkgd->bqgrd", wi, val)
            elif kind == "own":
                o = o + torch.einsum("bqgrp,bqpgd->bqgrd", wi, val)
            else:
                o = o + torch.einsum("bqgrn,ngd->bqgrd", wi, val)
        out[:, s0 - q0:s1 - q0] = o.reshape(B, ch, h, -1).to(q.dtype)
    return out


def attend_lsa(q, k, v, *, doc, key_valid, backend, opened, window: int, sink: torch.Tensor, ds: torch.Tensor,
               n_sinks: int):
    """LSA-native read on the global layer: sinks ‖ raw window ‖ the keys each query took (nn.lsa_buckets), one softmax
    over raw keys only, within the query's document. q [B,S,h,dh], k/v [B,S,g,dh], doc [B,S] (−1 = pad),
    `sink` [B,S] bool (the first tokens of each document), `ds` [B,S]: each token's document start."""
    from nn.exact_read import ChoiceList, dense_open, open_term

    if isinstance(opened, ChoiceList):  # E33t stage C: the list read (evaluation at 128k–1M)
        return attend_list(q, k, v, opened=opened, raw_window=int(window), tag=doc, key_valid=key_valid, ds=ds,
                           n_sinks=int(n_sinks), valid_query=True)
    B, S, h, dh = q.shape
    g = k.shape[2]
    qt, kt, vt = (t.transpose(1, 2) for t in (q, k, v))
    doc32 = doc.to(torch.int32)
    rw = int(window)
    if backend == "flex":
        term = open_term(opened.T, opened.index.codes, cap=opened.cap, raw_window=rw) if opened is not None else None
        sk = sink.to(torch.int32)

        def pred(b, hh, qi, j):
            same = (doc32[b, j] == doc32[b, qi]) & (doc32[b, qi] >= 0)
            ok = (j <= qi) & same
            keep = (qi - j < rw) | (sk[b, j] > 0)
            if term is not None:
                keep = keep | term(b, qi, j)
            ok = ok & keep
            if key_valid is not None:
                ok = ok & (key_valid[b, j] | (j == qi))
            return ok

        nqb = -(-S // 128)
        first_q = torch.arange(nqb, device=q.device) * 128
        sink_lo = ds[:, first_q] // 128
        sink_hi = torch.clamp(ds[:, first_q] + max(n_sinks - 1, 0), max=S - 1) // 128
        extra = [torch.stack([sink_lo, sink_hi], dim=-1)]
        if opened is not None:
            extra.append(opened.extra_blocks())
        bm = _band_block_mask(pred, B=B, Q_LEN=S, KV_LEN=S, window=rw, causal=True, device=q.device,
                              extra_blocks=torch.cat(extra, dim=-1))
        out = _get_flex()(qt.contiguous(), kt.contiguous(), vt.contiguous(), block_mask=bm, enable_gqa=(g != h))
        return out.transpose(1, 2)
    if g != h:
        rep = h // g
        kt = kt.repeat_interleave(rep, dim=1)
        vt = vt.repeat_interleave(rep, dim=1)
    qi = torch.arange(S, device=q.device)[:, None]
    j = torch.arange(S, device=q.device)[None, :]
    same = (doc[:, :, None] == doc[:, None, :]) & (doc[:, :, None] >= 0)
    keep = (qi - j < rw)[None] | sink[:, None, :]
    if opened is not None:
        keep = keep | dense_open(opened.T, opened.index.codes, cap=opened.cap, raw_window=rw)
    mask = (j <= qi)[None] & same & keep
    if key_valid is not None:
        mask = mask & (key_valid.bool()[:, None, :] | torch.eye(S, dtype=torch.bool, device=q.device)[None])
    out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask[:, None])
    return out.transpose(1, 2)


# --------------------------------------------------------------------------------------
# Input: tiny factorized embedding + hashed n-gram tables
# --------------------------------------------------------------------------------------

_HASH_PRIMES = (0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1)


def hashed_ngram_ids(
    ids: torch.Tensor, order: int, buckets: int, doc_ids: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Deterministic bucket id of the n-gram ending at each position.

    Positions whose n-gram would cross the sequence start (or a document boundary when
    `doc_ids` is given) use a sentinel for the out-of-range part, so the first token of a
    document always hashes the same way regardless of what precedes it.
    """
    B, S = ids.shape
    sentinel = torch.full_like(ids, -1)
    acc = torch.zeros_like(ids, dtype=torch.int64)
    for j in range(order):
        shifted = ids[:, : S - j] if j == 0 else torch.cat([sentinel[:, :j], ids[:, : S - j]], dim=1)
        if doc_ids is not None and j > 0:
            same = torch.cat(
                [torch.zeros(B, j, dtype=torch.bool, device=ids.device), doc_ids[:, j:] == doc_ids[:, : S - j]],
                dim=1,
            )
            shifted = torch.where(same, shifted, sentinel)
        acc = acc ^ ((shifted.to(torch.int64) + 2) * _HASH_PRIMES[j % len(_HASH_PRIMES)])
        acc = acc & 0x7FFFFFFFFFFFFFFF
    return acc % buckets


def note_age_init(spec: str, h: int) -> torch.Tensor:
    """E33g: per-head starting strengths of the note-order term. "a" = every head; "a,b,…" with fewer values than
    heads = the LAST heads (the first ones stay at 0), so one pattern keeps the same order heads at every size."""
    if not str(spec or "").strip():
        return torch.zeros(h)
    vals = [float(x) for x in str(spec).split(",")]
    if len(vals) == 1:
        vals = vals * h
    if len(vals) > h:
        raise ValueError(f"lm_note_age_init has {len(vals)} values for {h} query heads")
    vals = [0.0] * (h - len(vals)) + vals
    return torch.tensor(vals, dtype=torch.float32)


def note_count(qc: torch.Tensor, k_bar: torch.Tensor, k_raw: torch.Tensor, ctx: "MessageCtx", *, scale: float,
               window: int, stride: int, a: torch.Tensor, b: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """E33h: a summing read — how many things match the count query, [B,S,nc] fp32 (with gradient).

    A softmax read returns an average, so it cannot tell three matching visits from five. Here each count head h
    adds up σ(a_h · q·k · scale + b_h) over everything the reader at t may see, each token of the document once:
    - notes of closed pages of the same document, but only the notes whose read position lies in the first `stride`
      tokens of their page (pages are `window` tokens long and overlap by window − stride; a token in the overlap
      belongs to the later page, so no event is counted twice);
    - the raw keys k_raw of the tokens no closed page owns yet: after (newest close − (window − stride)), up to t.
    `k_bar` [B,C,g,dh] and `k_raw` [B,S,g,dh] use their first key head; `qc` [B,S,nc,dh]."""
    B, S, nc, dh = qc.shape
    sd, sc, sp = ctx.slot_doc, ctx.slot_close, ctx.slot_pos
    ok = (sd >= 0) & (sc >= 0)
    own = ok & ((sp - (sc - window + 1)) < stride)  # [B,C]
    kb, kr = k_bar[:, :, 0].float(), k_raw[:, :, 0].float()
    aa, bb = a.float()[None, :, None, None], b.float()[None, :, None, None]
    out = []
    for s0 in range(0, S, chunk):
        s1 = min(S, s0 + chunk)
        t = torch.arange(s0, s1, device=qc.device)
        doc_t = ctx.doc[:, s0:s1]
        q = qc[:, s0:s1].float()
        seen = ok[:, None, :] & (sd[:, None, :] == doc_t[:, :, None]) & (sc[:, None, :] <= t[None, :, None])  # [B,s,C]
        last = torch.where(seen, sc[:, None, :], torch.full_like(sc[:, None, :], -(10 ** 9))).amax(-1)  # [B,s]
        ln = torch.einsum("bshd,bcd->bhsc", q, kb) * scale
        cnt = (torch.sigmoid(aa * ln + bb) * (seen & own[:, None, :])[:, None]).sum(-1)  # [B,nc,s]
        r0 = max(0, s0 - window)
        r = torch.arange(r0, s1, device=qc.device)
        lr = torch.einsum("bshd,brd->bhsr", q, kr[:, r0:s1]) * scale
        rvis = ((r[None, None, :] <= t[None, :, None]) & (r[None, None, :] > t[None, :, None] - window)
                & (ctx.doc[:, None, r0:s1] == doc_t[:, :, None]) & (doc_t[:, :, None] >= 0)
                & (r[None, None, :] > (last - (window - stride))[:, :, None]))
        cnt = cnt + (torch.sigmoid(aa * lr + bb) * rvis[:, None]).sum(-1)
        out.append(cnt)
    return torch.cat(out, dim=-1).transpose(1, 2)


class NoteCounter(nn.Module):
    """E33h: count heads beside the global read. Own query from the layer input; keys = the notes' keys and the
    layer's raw keys; the summed gates (note_count) are coded as a soft one-hot over 0..count_max plus log(1 + n)
    and added to the read's output through a zero-initialised projection, so at step 0 the model is unchanged."""

    def __init__(self, cfg, d: int, dh: int):
        super().__init__()
        self.nc, self.dh = int(cfg.lm_count_heads), dh
        self.kmax = int(getattr(cfg, "lm_count_max", 10))
        self.window, self.stride = int(cfg.lm_window), int(cfg.lm_stride)
        self.wq = nn.Linear(d, self.nc * dh, bias=False)
        self.qn = nn.RMSNorm(dh)
        # gate σ(a·l + b): with unit-RMS queries and keys l ≈ ±√dh; a = 2, b = −10 keeps unrelated keys near 0
        # (σ(−10) ≈ 5e-5, so ~1,000 visible keys add ≈ 0.05) while a strong match (l ≈ 8) counts ≈ 1
        self.log_a = nn.Parameter(torch.full((self.nc,), math.log(2.0)))
        self.b = nn.Parameter(torch.full((self.nc,), -10.0))
        self.out = nn.Linear(self.nc * (self.kmax + 2), d, bias=False)
        nn.init.zeros_(self.out.weight)
        self.register_buffer("levels", torch.arange(self.kmax + 1, dtype=torch.float32), persistent=False)
        self.last_count = None

    def forward(self, x, k_bar, k_raw, ctx) -> torch.Tensor:
        B, S, _ = x.shape
        qc = self.qn(self.wq(x).view(B, S, self.nc, self.dh))
        n = note_count(qc, k_bar, k_raw, ctx, scale=self.dh ** -0.5, window=self.window, stride=self.stride,
                       a=self.log_a.exp(), b=self.b)  # [B,S,nc]
        self.last_count = n.detach()
        self.last_n = n if self.training else None  # E33k: the count loss reads the summed gates with gradient
        rbf = torch.exp(-2.0 * (n[..., None] - self.levels) ** 2)  # [B,S,nc,K+1], width 0.5
        feats = torch.cat([rbf, torch.log1p(n)[..., None]], dim=-1).reshape(B, S, -1)
        return self.out(feats.to(self.out.weight.dtype))



class TiedFactorizedHead(nn.Module):
    """Output layer that shares the input token table (2026-11-14, for the Tiny-ML leaderboard's 150M cap).

    logits = (h · Pᵀ) · Eᵀ with E the input table [V, e] (`embed.tok`) and P a projection [e, H]: the table is stored
    and counted once, and the head adds H·e parameters instead of H·V (at width 896 and e = 384 with the SmolLM2
    vocabulary: 0.34M instead of 44M). The model's own loss paths call `project` and use `table` ([B,S,e] against
    [V,e]); `weight` is the effective [V, H] matrix E·P for code that multiplies hidden states directly (evaluation,
    cached decoding), so `F.linear(h, lm_head.weight)` gives the same logits everywhere. E is held by reference, not
    registered a second time, so the state dict carries it once (as `embed.tok.weight`)."""

    def __init__(self, tok: nn.Embedding, hidden: int):
        super().__init__()
        self.proj = nn.Linear(hidden, tok.weight.shape[1], bias=False)
        object.__setattr__(self, "_tok", tok)

    @property
    def table(self) -> torch.Tensor:
        return self._tok.weight

    @property
    def weight(self) -> torch.Tensor:
        return self._tok.weight @ self.proj.weight

    def project(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(h)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(self.proj(h), self._tok.weight)


class TinyHashedEmbedding(nn.Module):
    """token table [V,e] + Σ n-gram tables [buckets,e] → MLP up-projection to d → RMSNorm."""

    def __init__(self, cfg: PerceiverARConfig):
        super().__init__()
        e, d = cfg.token_embedding_dim, cfg.hidden_size
        self.orders = cfg.ngram_orders
        self.buckets = cfg.ngram_buckets
        self.tok = nn.Embedding(cfg.vocab_size, e)
        self.ngram = nn.ModuleList([nn.Embedding(cfg.ngram_buckets, e) for _ in self.orders])
        self.up0 = nn.Linear(e, d, bias=False)
        self.up1 = nn.Linear(e, d, bias=False)
        self.up2 = nn.Linear(d, d, bias=False)
        self.norm = nn.RMSNorm(d)

    def forward(self, ids: torch.Tensor, doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.tok(ids)
        for order, table in zip(self.orders, self.ngram):
            x = x + table(hashed_ngram_ids(ids, order, self.buckets, doc_ids))
        h = self.up0(x) + self.up2(F.silu(self.up1(x)))
        return self.norm(h)


# --------------------------------------------------------------------------------------
# Blocks
# --------------------------------------------------------------------------------------


def rope_cos_sin(positions: torch.Tensor, dim: int, theta: float, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """positions [B,S] → cos, sin [B,S,1,dim] (rotate-half convention)."""
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim))
    freqs = positions.to(torch.float32)[..., None] * inv  # [B,S,dim/2]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype)[:, :, None, :], emb.sin().to(dtype)[:, :, None, :]


def rope_cos_sin_mixed(pos_hi: torch.Tensor, pos_lo: torch.Tensor, dim: int, theta: float, dtype):
    """Slot-key RoPE with two positions: the high-frequency half of the rotation pairs at
    `pos_hi`, the low-frequency half at `pos_lo` (the "mixed" slot position: content at the
    QUERY boundary, order at a scaled distance). Same layout as `rope_cos_sin`."""
    half = dim // 2
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=pos_hi.device, dtype=torch.float32) / dim))
    split = half // 2
    f_hi = pos_hi.to(torch.float32)[..., None] * inv[:split]
    f_lo = pos_lo.to(torch.float32)[..., None] * inv[split:]
    freqs = torch.cat([f_hi, f_lo], dim=-1)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype)[:, :, None, :], emb.sin().to(dtype)[:, :, None, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos + rot * sin


class Attention(nn.Module):
    def __init__(self, cfg: PerceiverARConfig, layer_idx: int, pattern: str, window: int):
        super().__init__()
        d, h, g, dh = cfg.hidden_size, cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim
        self.h, self.g, self.dh = h, g, dh
        self.pattern, self.window = pattern, window
        self.layer_idx = layer_idx
        self.backend = cfg.attn_backend
        self.causal = True
        self.sink = bool(getattr(cfg, "swa_sink", False)) and pattern == "swa"
        self.wq = nn.Linear(d, h * dh, bias=False)
        self.wk = nn.Linear(d, g * dh, bias=False)
        self.wv = nn.Linear(d, g * dh, bias=False)
        self.wo = nn.Linear(h * dh, d, bias=False)
        self.q_norm = nn.RMSNorm(dh)
        self.k_norm = nn.RMSNorm(dh)
        self.use_rope = True
        # SSMax-style length-aware query scale on the unbounded read: q *= s * log(n_visible).
        # s is learnable, initialised so the factor is exactly 1 at n = global_scale_ref.
        self.logit_scale = None
        # "log_floor" keeps its learned part relative (s = e^rel / log ref, rel = 0 at start), so a checkpoint
        # trained without it loads at the intended scale (a missing parameter loads as zero)
        self.logit_rel = None
        if pattern == "full" and getattr(cfg, "global_logit_scale", "none") == "log":
            self.logit_scale = nn.Parameter(torch.tensor(1.0 / math.log(cfg.global_scale_ref)))
        elif pattern == "full" and getattr(cfg, "global_logit_scale", "none") == "log_floor":
            self.logit_rel = nn.Parameter(torch.zeros(()))
            self.logit_ref = math.log(cfg.global_scale_ref)
        self.value_embed = None
        if layer_idx in cfg.value_embed_layers:
            self.value_embed = nn.Embedding(cfg.vocab_size, cfg.value_embed_dim)
            self.value_proj = nn.Linear(cfg.value_embed_dim, g * dh, bias=False)
            self.value_lambda = nn.Parameter(torch.tensor(0.5))
        # Exclusive write: E21 block-mean or E30 overlapping Perceiver banks.
        write = str(getattr(cfg, "message_write", "block_mean") or "block_mean")
        if getattr(cfg, "message_enabled", False) and pattern == "full":
            if write == "sw_perceiver":
                self.compressor = SlidingWindowPerceiverCompressor(cfg)
            elif write == "latent_memory":
                self.compressor = None  # E31: slots come from the model-level writer (ctx.slots)
            else:
                self.compressor = KVCompressor(cfg)
        else:
            self.compressor = None
        self.prefix_ae = bool(getattr(cfg, "message_prefix_ae", False))
        self.prefix_ae_stopgrad = bool(getattr(cfg, "message_prefix_ae_stopgrad_answer", True))
        self._last_k_bar = None
        self._last_v_bar = None
        # E33d: one signed slope per query head for the page distance of each note (outside the key).
        # Zero at the start, so the read is exactly the E31c/E33 read until training moves it.
        self.note_age_slope = None
        self.note_age_mode = str(getattr(cfg, "lm_note_age", "none") or "none")
        if (self.note_age_mode != "none" and pattern == "full" and write == "latent_memory"
                and getattr(cfg, "message_enabled", False)):
            self.note_age_slope = nn.Parameter(note_age_init(getattr(cfg, "lm_note_age_init", ""), h),
                                               requires_grad=bool(getattr(cfg, "lm_note_age_learn", True)))
            self.note_age_unit = float(getattr(cfg, "lm_note_age_unit", 0) or cfg.lm_stride)
            # E33e (rank): the same per-head strength, in front of the count of newer matching notes
            self.note_rank_rep = int(cfg.lm_latents) * int(cfg.lm_reader_tokens)
            self.note_rank_margin = float(getattr(cfg, "lm_note_rank_margin", 1.0))
            self.note_rank_sharp = float(getattr(cfg, "lm_note_rank_sharp", 2.0))
            # E33g2: "content" = the match is judged by the heads with strength 0 (the content heads), for every head
            self.note_rank_gate = str(getattr(cfg, "lm_note_rank_gate", "own") or "own")
            # E33i: a per-position switch on the order term (initialised in the model, after post_init)
            self.note_order_gate = (nn.Linear(cfg.hidden_size, 1) if bool(getattr(cfg, "lm_note_order_gate", False))
                                    and self.note_age_mode == "rank" else None)
        # E33p: LSA's released flat read on the global layer (the LSA-native arm; nn/lsa_buckets.py)
        self.lsa = None
        self.lsa_off = False  # eval switch (`PerceiverARLM.open_override("off")`): sinks + window only
        self.open_impl = "table"  # E33t stage C eval switch (`PerceiverARLM.open_impl`): "list" = no [B, S, G] table
        if pattern == "full" and str(getattr(cfg, "par_global_read", "dense") or "dense") == "lsa":
            self.lsa = dict(window=int(cfg.lsa_window), sinks=int(cfg.lsa_sinks), block=int(cfg.lsa_block),
                            per_block=int(cfg.lsa_block) // int(cfg.lsa_bucket), pool=int(cfg.lsa_pool),
                            cap=int(cfg.lsa_bucket_cap), top_k=int(cfg.lsa_top_k), width=int(cfg.lsa_width))
        # E37: the concept memory read on the global layer (nn/concept_memory.py): encoder → reasoner → decoder read
        self.concept = None
        self.concept_reasoner = None
        self.concept_off = False  # eval switch: sinks + window only (no opened tokens, no summaries)
        self.concept_stats = None  # last forward's read statistics when armed (dict), for probes
        if pattern == "full" and str(getattr(cfg, "par_global_read", "dense") or "dense") == "concept":
            self.concept = dict(block=int(cfg.concept_block), per_block=int(cfg.concept_per_block),
                                iters=int(cfg.concept_iters), tau=float(cfg.concept_tau), sinks=int(cfg.concept_sinks),
                                top_k=int(cfg.concept_top_k), width=int(cfg.concept_width),
                                summaries=bool(cfg.concept_summaries), variance=bool(cfg.concept_variance),
                                sum_len=int(getattr(cfg, "concept_sum_len", 0) or 0),
                                # E40 eval switch ("summaries only"): False = nothing is opened, every old concept
                                # is read as its summary (no open table is built, so no zero budget reaches it)
                                open=True)
            if int(getattr(cfg, "concept_reasoner_layers", 0) or 0) > 0:
                from nn.concept_memory import ConceptReasoner

                self.concept_reasoner = ConceptReasoner(
                    cfg.hidden_size, g * dh, dim=int(cfg.concept_reasoner_dim),
                    layers=int(cfg.concept_reasoner_layers), heads=int(cfg.concept_reasoner_heads),
                    loops=int(cfg.concept_reasoner_loops))
        # E41: the concept tree over the concept read (nn/concept_tree.py)
        self.tree = None
        self.tree_reasoner = None
        self._tree_aux = None        # this call's auxiliary losses [3] (next concept coarse, fine; route), or None
        self._tree_plan = None       # this call's plan per token [B, S, H], or None
        self.tree_stats = None       # last forward's read statistics when armed (dict), for probes
        self.tree_writer = None      # wide summaries: Linear(hidden → heads · head_dim) on a node's mean state
        self.tree_oracle = None      # test time only: fn(tree) adding tuned corrections to the summaries (E41 oracle)
        # E41 (2026-12-06): a learned routing key per concept for the scan (nn/concept_router.py ConceptRouter),
        # attached by a script; with `tree_router_train` each call also appends its router_kl dict to _router_out
        self.tree_router = None
        self.tree_router_train = False
        self.tree_router_queries = 64
        self.tree_router_extra = None  # [n] positions always among the router's queries (a planted answer)
        self._router_out = []
        self._tree_step = 0         # training forwards so far (the per-step draw's number; the same on every card)
        self._tree_progress = None   # the trainer's global step / max steps (set each forward), for tree_row_mix_end
        self._tree_cut_rows = None   # tree_gap_weight: [B] bool, the rows this training forward read summaries-only
        self._sparse_seen = {}       # this forward's top-down read outputs, for the layer's checkpoint recomputation
        self.stream = None           # streamed reading (`PerceiverARLM.hidden_states_streamed`): the row's memory
        if self.concept is not None and bool(getattr(cfg, "concept_tree", False)):
            mix = tuple(float(t) for t in str(cfg.tree_row_mix).split(",")) if str(cfg.tree_row_mix) else None
            # "cut" is an evaluation switch (0 = off): nothing below that level is read, no token opened
            self.tree = dict(probes=int(cfg.tree_probes), fan=int(cfg.tree_fan), follow=int(cfg.tree_follow), cut=0,
                             route=str(cfg.tree_route), row_mix=mix, train_follow=int(cfg.tree_train_follow),
                             row_draw=str(getattr(cfg, "tree_row_draw", "row")),
                             sparse=bool(getattr(cfg, "tree_sparse", False)),
                             scan=bool(getattr(cfg, "tree_scan", False)),
                             span=int(getattr(cfg, "tree_span", 0) or 0),
                             rerank=int(getattr(cfg, "tree_rerank", 0) or 0),
                             token_update=bool(cfg.tree_token_update), next_concept=float(cfg.tree_next_concept),
                             route_loss=float(cfg.tree_route_loss), route_queries=int(cfg.tree_route_queries),
                             sum_distill=float(getattr(cfg, "tree_sum_distill", 0.0) or 0.0),
                             closed_read=str(getattr(cfg, "tree_closed_read", "drawn") or "drawn"),
                             row_mix_end=(tuple(float(t) for t in str(cfg.tree_row_mix_end).split(","))
                                          if str(getattr(cfg, "tree_row_mix_end", "") or "") else None))
            # E42: the trained carry (config), the same store as the test-time `set_tree_carry`; `tree_pass` is the
            # memory loop's pass of the current call (set by the model, replayed in a checkpoint recomputation)
            self.tree_pass = 0
            if int(getattr(cfg, "tree_carry", 0) or 0) > 0:
                self.tree.update(carry=int(cfg.tree_carry), carry_mode=str(cfg.tree_carry_mode),
                                 carry_upto=int(cfg.tree_carry_upto))
                self.tree_carry_store = {}
            if bool(getattr(cfg, "tree_wide", False)):
                self.tree_writer = nn.Linear(cfg.hidden_size, self.h * dh, bias=False)
            if int(cfg.tree_reasoner_layers) > 0:
                from nn.concept_tree import TreeReasoner

                self.tree_reasoner = TreeReasoner(
                    cfg.hidden_size, g * dh, dim=int(cfg.tree_reasoner_dim), layers=int(cfg.tree_reasoner_layers),
                    heads=int(cfg.tree_reasoner_heads), loops=int(cfg.tree_reasoner_loops), plan=bool(cfg.tree_plan),
                    next_concept=float(cfg.tree_next_concept) > 0, codes_coarse=int(cfg.tree_codes_coarse),
                    codes_fine=int(cfg.tree_codes_fine), code_dim=int(cfg.tree_code_dim),
                    keys=bool(getattr(cfg, "tree_reasoner_keys", True)),
                    aux_detach=bool(getattr(cfg, "tree_aux_detach", False)),
                    plan_from=str(getattr(cfg, "tree_plan_from", "state")),
                    ahead=int(getattr(cfg, "tree_predict_ahead", 1)))
        # E39: living concepts on the global layer (nn/living_concepts.py): spans + document-wide concepts
        self.living = None
        self.living_off = False      # eval switch: sinks + window only
        self._living_index = None    # this forward's grouping: None = not built yet, False = the row has no memory
        self._living_share = None    # a list while the flex read should report the summaries' share of the weight
        if pattern == "full" and str(getattr(cfg, "par_global_read", "dense") or "dense") == "living":
            from nn.living_concepts import STAT_KEYS

            self.living = dict(stride=int(cfg.living_stride), span_max=int(cfg.living_span_max),
                               span_cap=int(cfg.living_span_cap), span_target=float(cfg.living_span_target),
                               found_target=float(cfg.living_found_target), keep=int(cfg.living_keep),
                               width=int(cfg.living_width), levels=int(cfg.living_levels),
                               search=str(cfg.living_search), score=str(getattr(cfg, "living_score", "match")),
                               servo=bool(cfg.living_servo),
                               step=float(cfg.living_servo_step), sinks=int(cfg.concept_sinks),
                               top_k=int(cfg.concept_top_k), summaries=bool(cfg.concept_summaries),
                               variance=bool(cfg.concept_variance),
                               sum_len=int(getattr(cfg, "concept_sum_len", 0) or 0))
            # the two thresholds: saved with the model, moved only by their controllers in training
            self.register_buffer("living_theta", torch.tensor(float(cfg.living_theta)))
            self.register_buffer("living_lam", torch.tensor(float(cfg.living_lam)))
            self.register_buffer("living_acc", torch.zeros(len(STAT_KEYS)), persistent=False)
        self.flow = None  # E33p instrumentation (nn/flow_stats.FlowRecorder), set on the reading layer when armed
        # E33t: the catalogue read's learned empty slots (keys through k_norm, values from zero) and the index loss's
        # temperature, on the reading layer only
        self.sink_k = self.sink_v = self.index_log_tau = None
        if (pattern == "full" and write == "latent_memory" and getattr(cfg, "message_enabled", False)
                and str(getattr(cfg, "lm_note_read", "gist") or "gist") == "index"):
            n_s = int(getattr(cfg, "lm_sinks", 0) or 0)
            if n_s > 0:
                self.sink_k = nn.Parameter(torch.randn(n_s, dh) * float(getattr(cfg, "init_std", 0.02)))
                self.sink_v = nn.Parameter(torch.zeros(n_s, dh))
            if float(getattr(cfg, "lm_index_loss", 0.0) or 0.0) > 0:
                self.index_log_tau = nn.Parameter(torch.tensor(math.log(10.0)))
        self.index_queries = int(getattr(cfg, "lm_index_queries", 256) or 256)
        self.index_negatives = int(getattr(cfg, "lm_index_negatives", 32) or 0)
        # E33h: count heads (a summing read) on the latent-memory global read
        self.note_counter = None
        if (int(getattr(cfg, "lm_count_heads", 0) or 0) > 0 and pattern == "full" and write == "latent_memory"
                and getattr(cfg, "message_enabled", False)):
            self.note_counter = NoteCounter(cfg, cfg.hidden_size, self.dh)

    def _tree_carry(self) -> Optional[dict]:
        """The top-down read's `carry` (test time, `nn.concept_tree.set_tree_carry`), or None."""
        t = self.tree or {}
        n = int(t.get("carry", 0) or 0)
        store = getattr(self, "tree_carry_store", None)
        if n <= 0 or store is None:
            return None
        return {"keep": n, "store": store, "mode": t.get("carry_mode", "add"), "upto": int(t.get("carry_upto", 2)),
                "pass": int(getattr(self, "tree_pass", 0) or 0)}

    def kv_raw(self, x: torch.Tensor, ids: Optional[torch.Tensor] = None,
               xv: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(k before k_norm, v incl. the value-embedding term) — the pooling inputs of the compressor. `xv`: the
        values' own input (E40 depth mixes: keys from `x`, values from `xv`); default `x`."""
        B, S, _ = x.shape
        k_raw = self.wk(x).view(B, S, self.g, self.dh)
        v = self.wv(x if xv is None else xv).view(B, S, self.g, self.dh)
        if self.value_embed is not None and ids is not None:
            ve = self.value_proj(self.value_embed(ids)).view(B, S, self.g, self.dh)
            v = v + self.value_lambda * ve
        return k_raw, v

    def kv(self, x: torch.Tensor, ids: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        k_raw, v = self.kv_raw(x, ids)
        return self.k_norm(k_raw), v

    def message_slots(self, x, k_raw, v, ctx: MessageCtx, key_valid, cfg_rope_theta: float, *, rope: bool = True):
        """(k̄, v̄) [B,nb,g,dh] for this forward: external slots (receiver-only forward) or the
        compressor over the block input, RoPE'd at each slot's position unless `rope=False`
        (in-place path applies token-position RoPE after scatter)."""
        if ctx.external is not None:
            return ctx.external
        if ctx.slots is not None:
            return ctx.slots
        valid = key_valid
        if ctx.pool_valid is not None:
            pv = ctx.pool_valid.bool()
            valid = pv if valid is None else (valid.bool() & pv)
        if isinstance(self.compressor, SlidingWindowPerceiverCompressor) and ctx.window_valid is not None:
            k_bar, v_bar = self.compressor(x, k_raw, v, self.k_norm, valid, window_valid=ctx.window_valid)
        else:
            k_bar, v_bar = self.compressor(x, k_raw, v, self.k_norm, valid)
        self._last_k_bar = k_bar
        self._last_v_bar = v_bar
        if self.prefix_ae and self.prefix_ae_stopgrad:
            k_bar, v_bar = k_bar.detach(), v_bar.detach()
        if rope and self.use_rope:
            if ctx.slot_pos_lo is not None:
                cos_s, sin_s = rope_cos_sin_mixed(ctx.slot_pos, ctx.slot_pos_lo, self.dh, cfg_rope_theta, k_bar.dtype)
            else:
                cos_s, sin_s = rope_cos_sin(ctx.slot_pos, self.dh, cfg_rope_theta, k_bar.dtype)
            k_bar = apply_rope(k_bar, cos_s, sin_s)
        if rope:
            self._last_slots = (k_bar, v_bar)  # E33 read rounds reuse these (frozen memory)
        return k_bar, v_bar

    def _scale_q(self, q, pos):
        if self.logit_rel is not None:  # E41 log_floor: max(1, s log n), s = e^rel / log ref
            if pos is None:
                raise RuntimeError("global_logit_scale='log_floor' needs per-token positions")
            f = (self.logit_rel.exp() * torch.log((pos + 1).float()) / self.logit_ref).clamp_min(1.0)
            return q * f.to(q.dtype)[:, :, None, None]
        if self.logit_scale is not None:
            if pos is None:
                raise RuntimeError("global_logit_scale='log' needs per-token positions")
            n_vis = (pos + 1).to(q.dtype)
            q = q * (self.logit_scale * torch.log(n_vis))[:, :, None, None]
        return q

    def _extra_exclusive_attends(self, x, out, *, extra, cos, sin, pos, attend_fn, rewrite_kv=None):
        """Re-read exclusive slot K/V with queries updated by the previous hop.

        `attend_fn(q) -> [B,S,h,dh]`. Extra=0 is a no-op (byte-identical first hop).
        Default: K/V stay the snapshot from the first hop — not recomputed, not raw prefix.
        When `rewrite_kv` is set (`message_update_slot_kv`), it is called with the
        post-attend residual `h` before each extra hop and must return a new
        `attend_fn` bound to rewritten exclusive slot K/V. Still not full prefix.
        """
        extra = int(extra or 0)
        if extra <= 0:
            return out
        B, S, _ = x.shape
        h = x
        for _ in range(extra):
            h = h + out
            q = self.q_norm(self.wq(h).view(B, S, self.h, self.dh))
            if self.use_rope:
                q = apply_rope(q, cos, sin)
            q = self._scale_q(q, pos)
            if rewrite_kv is not None:
                attend_fn = rewrite_kv(h)
            o = attend_fn(q)
            out = self.wo(o.reshape(B, S, self.h * self.dh))
        return out

    def forward(self, x, *, ids, cos, sin, key_valid, doc_ids, cu_seqlens, block_masks=None, sink_pos=None, pos=None,
                message: Optional[MessageCtx] = None, rope_theta: float = 500000.0, x_kv: Optional[tuple] = None):
        """`x_kv` = (keys' input, values' input), normed (E40 depth mixes); default: both from `x`."""
        B, S, _ = x.shape
        q = self.q_norm(self.wq(x).view(B, S, self.h, self.dh))
        if x_kv is not None and (message is not None or self.compressor is not None):
            raise NotImplementedError("separate key / value inputs (E40) on a notebook or compressed read")
        k_raw, v = self.kv_raw(x if x_kv is None else x_kv[0], ids, xv=None if x_kv is None else x_kv[1])
        k_un = self.k_norm(k_raw)
        extra = int(getattr(message, "extra_slot_attends", 0) or 0) if message is not None else 0
        update_kv = bool(getattr(message, "update_slot_kv", False)) if message is not None else False
        use_inplace = (
            message is not None
            and self.compressor is not None
            and bool(getattr(message, "inplace", False))
            and message.override in ("real", "swapped")
            and message.external is None
        )
        if use_inplace:
            raw_kv = bool(getattr(message, "inplace_raw_kv", False))
            if raw_kv:
                k_mix, v_mix, replace = mix_inplace_kv(k_un, v, k_un, v, message)
            else:
                k_bar, v_bar = self.message_slots(x, k_raw, v, message, key_valid, rope_theta, rope=False)
                if message.override == "swapped":
                    k_bar, v_bar = k_bar.roll(1, dims=0), v_bar.roll(1, dims=0)
                k_mix, v_mix, replace = mix_inplace_kv(k_un, v, k_bar, v_bar, message)
            k_tok, v_tok = k_un, v  # un-RoPE'd first-hop token K/V (non-slot positions stay these)
            if self.use_rope:
                q = apply_rope(q, cos, sin)
                k_mix = apply_rope(k_mix, cos, sin)
            q = self._scale_q(q, pos)
            o = attend_inplace(
                q, k_mix, v_mix, ctx=message, replace=replace, key_valid=key_valid,
                backend=self.backend, block_masks=block_masks,
            )
            out = self.wo(o.reshape(B, S, self.h * self.dh))

            def _rewrite_inplace(h):
                k_raw2, v2 = self.kv_raw(h, ids)
                k_un2 = self.k_norm(k_raw2)
                if raw_kv:
                    k_bar2, v_bar2 = k_un2, v2
                else:
                    k_bar2, v_bar2 = self.message_slots(
                        h, k_raw2, v2, message, key_valid, rope_theta, rope=False,
                    )
                    if message.override == "swapped":
                        k_bar2, v_bar2 = k_bar2.roll(1, dims=0), v_bar2.roll(1, dims=0)
                k_mix2, v_mix2, _ = mix_inplace_kv(k_tok, v_tok, k_bar2, v_bar2, message)
                if self.use_rope:
                    k_mix2 = apply_rope(k_mix2, cos, sin)
                return lambda qq: attend_inplace(
                    qq, k_mix2, v_mix2, ctx=message, replace=replace, key_valid=key_valid,
                    backend=self.backend, block_masks=block_masks,
                )

            out = self._extra_exclusive_attends(
                x, out, extra=extra, cos=cos, sin=sin, pos=pos,
                attend_fn=lambda qq: attend_inplace(
                    qq, k_mix, v_mix, ctx=message, replace=replace, key_valid=key_valid,
                    backend=self.backend, block_masks=block_masks,
                ),
                rewrite_kv=_rewrite_inplace if update_kv else None,
            )
            if raw_kv:
                out = out + 0.0 * self.compressor.participation().to(out.dtype)
            return out
        k = k_un
        q_un = q
        if self.use_rope:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        q = self._scale_q(q, pos)
        if message is not None and (self.compressor is not None or message.slots is not None):
            k_bar, v_bar = self.message_slots(x, k_raw, v, message, key_valid, rope_theta)
            if message.override == "swapped":
                k_bar, v_bar = k_bar.roll(1, dims=0), v_bar.roll(1, dims=0)
            opened, gist = None, True
            ni = getattr(message, "index", None)
            catalogue = ni is not None and getattr(ni, "read", "gist") == "index"   # E33t
            sink_keys = self.k_norm(self.sink_k).to(k.dtype) if (catalogue and self.sink_k is not None) else None
            if ni is not None:  # E33p: tied note keys, and the raw tokens each query opens
                from nn.exact_read import note_open_table, page_keys, tied_note_keys

                kappa = tied_note_keys(ni.assign, k, ni.page_tok)
                if message.override == "swapped":
                    kappa = kappa.roll(1, dims=0)
                # the writer's own key is unused: a zero term keeps its parameters in the graph (DDP)
                k_bar = kappa.to(k.dtype) + 0.0 * k_bar.sum()
                ev = getattr(message, "open_eval", "on")
                gist = ev != "gist_off" and not catalogue
                if ni.mode != "none" and message.override == "real" and ev != "off":
                    excl = bool(getattr(ni, "new_per_pass", False)) and ev != "reuse"
                    pkey = (page_keys(k, ni.page_tok, ni.pick)
                            if getattr(ni, "levels", 1) == 2 and ni.pick is not None else None)
                    impl = self.open_impl
                    if impl == "list" and (not catalogue or excl or self.training):
                        raise NotImplementedError("the list read is for evaluating catalogue arms without pass "
                                                  "exclusion (E33t stage C)")
                    opened = note_open_table(q, k_bar, ni, doc=message.doc, slot_close=message.slot_close,
                                             slot_doc=message.slot_doc, raw_window=int(message.raw_window or 0),
                                             exclude=message.open_seen if excl else None, page_key=pkey, impl=impl)
                    if excl:  # E33t: a later pass looks somewhere new
                        seen = opened.T < opened.cap
                        message.open_seen = seen if message.open_seen is None else (message.open_seen | seen)
                    if (catalogue and self.training and self.index_log_tau is not None
                            and message.index_losses is not None):
                        from nn.exact_read import index_loss

                        il, st = index_loss(q, k, sink_keys, k_bar, opened, doc=message.doc,
                                            raw_window=int(message.raw_window or 0), n_queries=self.index_queries,
                                            n_neg=self.index_negatives, log_tau=self.index_log_tau,
                                            seen=message.open_seen if excl else None)
                        message.index_losses.append(il)
                        if self.flow is not None:
                            self.flow.index_stats(st, self.index_log_tau)
            if self.flow is not None and message.read_rule == "closed":
                self.flow.reading_open(self, q=q, k=k, v=v, k_bar=k_bar, v_bar=v_bar, ctx=message,
                                       key_valid=key_valid, opened=opened, gist=gist, index=ni,
                                       sink_k=sink_keys if catalogue else None)
            # E31c "reader" slot keys: met by the un-rotated query (exact; see attend_message)
            q_slot = self._scale_q(q_un, pos) if (getattr(message, "slot_nope", False) and self.use_rope) else None
            note_bias = None
            if self.note_age_slope is not None and message.slot_pos is not None and pos is not None:
                if self.note_age_mode == "rank":
                    if message.override not in ("none", "raw"):
                        gh = None
                        if getattr(self, "note_rank_gate", "own") == "content":
                            gh = (self.note_age_slope.detach() == 0).nonzero().flatten().tolist() or None
                        lc = note_rank_logcount(q_slot if q_slot is not None else q, k_bar, message,
                                                scale=self.dh ** -0.5, rep=self.note_rank_rep,
                                                margin=self.note_rank_margin, sharp=self.note_rank_sharp,
                                                gate_heads=gh)
                        if getattr(self, "note_order_gate", None) is not None:
                            # E33i: [B,S,1] → [B,1,S,1]; the gradient reaches the switch through the bias buffer
                            gam = torch.sigmoid(self.note_order_gate(x).float()).transpose(1, 2)[..., None]
                            lc = lc * gam
                        note_bias = (self.note_age_slope, lc, None, self.note_rank_rep, "rank")
                else:
                    note_bias = (self.note_age_slope, pos, message.slot_pos, self.note_age_unit, self.note_age_mode)
            if catalogue:  # E33t: raw window ‖ opened tokens ‖ empty slots; the notes only chose
                o = _attend_catalogue(q, k, v, sink_keys,
                                      self.sink_v.to(v.dtype) if self.sink_v is not None else None,
                                      ctx=message, key_valid=key_valid, backend=self.backend, opened=opened)
            else:
                o = attend_message(q, k, v, k_bar, v_bar, ctx=message, key_valid=key_valid,
                                   backend=self.backend, block_masks=block_masks, q_slot=q_slot, note_bias=note_bias,
                                   opened=opened, gist=gist)
            out = self.wo(o.reshape(B, S, self.h * self.dh))
            if catalogue:  # the writer's note values are not read: keep them in the graph (DDP)
                out = out + 0.0 * v_bar.sum().to(out.dtype)
                if self.index_log_tau is not None:
                    out = out + 0.0 * self.index_log_tau.to(out.dtype)
            if self.note_age_slope is not None and note_bias is None:
                out = out + 0.0 * self.note_age_slope.sum().to(out.dtype)
            if self.note_counter is not None:
                if message.override not in ("none", "raw") and message.slot_close is not None:
                    out = out + self.note_counter(x, k_bar, k_un, message).to(out.dtype)
                else:
                    out = out + 0.0 * sum(p.sum() for p in self.note_counter.parameters()).to(out.dtype)

            def _rewrite_concat(h):
                k_raw2, v2 = self.kv_raw(h, ids)
                k_bar2, v_bar2 = self.message_slots(h, k_raw2, v2, message, key_valid, rope_theta)
                if message.override == "swapped":
                    k_bar2, v_bar2 = k_bar2.roll(1, dims=0), v_bar2.roll(1, dims=0)
                return lambda qq: attend_message(
                    qq, k, v, k_bar2, v_bar2, ctx=message, key_valid=key_valid,
                    backend=self.backend, block_masks=block_masks,
                )

            return self._extra_exclusive_attends(
                x, out, extra=extra, cos=cos, sin=sin, pos=pos,
                attend_fn=lambda qq: attend_message(
                    qq, k, v, k_bar, v_bar, ctx=message, key_valid=key_valid,
                    backend=self.backend, block_masks=block_masks,
                ),
                rewrite_kv=_rewrite_concat if update_kv else None,
            )
        if self.lsa is not None:
            o = self._lsa_read(q, k, v, doc_ids=doc_ids, key_valid=key_valid)
        elif self.concept is not None:  # the reasoner (if any) reads the keys' input, the concepts' own states
            o = self._concept_read(q, k, v, x if x_kv is None else x_kv[0], doc_ids=doc_ids, key_valid=key_valid,
                                   ids=ids)
        elif self.living is not None:
            o = self._living_read(q, k, v, doc_ids=doc_ids, key_valid=key_valid)
        else:
            if self.flow is not None and self.pattern == "full":
                self.flow.reading_dense(self, q=q, k=k, v=v, doc_ids=doc_ids, key_valid=key_valid)
            o = attend(
                q, k, v, pattern=self.pattern, window=self.window, key_valid=key_valid,
                doc_ids=doc_ids, backend=self.backend, causal=self.causal, cu_seqlens=cu_seqlens,
                block_masks=block_masks, sink=self.sink, sink_pos=sink_pos,
            )
        o = self.wo(o.reshape(B, S, self.h * self.dh))
        if self._tree_plan is not None:  # E41: the reasoner's plan for each token's block (zero at initialisation)
            o = o + self._tree_plan.to(o.dtype)
            self._tree_plan = None
        if self.compressor is not None:
            o = o + 0.0 * self.compressor.participation().to(o.dtype)
        if self.note_age_slope is not None:
            o = o + 0.0 * self.note_age_slope.sum().to(o.dtype)
        return o


    def _lsa_read(self, q, k, v, *, doc_ids, key_valid):
        """E33p LSA-native arm: buckets of this call's keys, each query's choice, one softmax (nn/lsa_buckets.py)."""
        from nn.exact_read import doc_starts
        from nn.lsa_buckets import lsa_groups, lsa_open_table

        B, S = q.shape[:2]
        c = self.lsa
        doc = doc_ids.long() if doc_ids is not None else torch.zeros(B, S, dtype=torch.long, device=q.device)
        if key_valid is not None:
            doc = doc.masked_fill(~key_valid.bool(), -1)
        ds = doc_starts(doc)
        pos = torch.arange(S, device=q.device)[None]
        sink = (pos - ds < c["sinks"]) & (doc >= 0)
        opened, groups = None, None
        if not self.lsa_off:
            built = lsa_groups(k, doc, block=c["block"], per_block=c["per_block"], pool=c["pool"], cap=c["cap"],
                               sinks=c["sinks"])
            if built is not None:
                centroids, groups = built
                if self.open_impl == "list" and self.training:
                    raise NotImplementedError("the list read is for evaluation (E33t stage C)")
                opened = lsa_open_table(q, centroids, groups, top_k=c["top_k"], width=c["width"],
                                        raw_window=c["window"], impl=self.open_impl)
        if self.flow is not None:
            self.flow.reading_lsa(self, q=q, k=k, v=v, doc=doc, key_valid=key_valid, opened=opened, sink=sink,
                                  window=c["window"])
        return attend_lsa(q, k, v, doc=doc, key_valid=key_valid, backend=self.backend, opened=opened,
                          window=c["window"], sink=sink, ds=ds, n_sinks=c["sinks"])

    def _tree_read(self, q, k, v, x, *, doc, ds, sink, key_valid, ids):
        """E41: the levels above this call's concepts, the reasoner's corrections, plan and predictions, each
        query's top-down choice under its row's budgets, and one softmax over sinks ‖ block-aligned window ‖ opened
        members ‖ the readable summaries of every level (nn/concept_tree.py)."""
        from nn.concept_memory import attend_concepts, build_concepts
        from nn.concept_tree import (attend_tree, build_tree, fixed_reads, plan_tokens, reads_top_down, route_loss,
                                     row_reads, scan_on, scheduled_mix, token_update, tree_choice,
                                     tree_read_sparse, tree_read_stream)
        from nn.exact_read import _FLEX_MAX_NUMEL

        B, S = q.shape[:2]
        c, t = self.concept, self.tree
        rs = self.tree_reasoner
        self._tree_aux, self._tree_plan = None, None
        sd_on = self.training and float(t.get("sum_distill", 0.0)) > 0 and ids is not None
        aux_on = self.training and ((rs is not None and (t["next_concept"] > 0 or t["route_loss"] > 0)) or sd_on)
        wr = self.tree_writer
        cidx = None
        if not self.concept_off:
            cidx = build_concepts(k, v, x if (rs is not None or wr is not None) else None, doc, sink,
                                  block=c["block"], per_block=c["per_block"], iters=c["iters"], tau=c["tau"])
        if cidx is None:  # rows shorter than three blocks, or the memory switched off: sinks + window
            out = attend_concepts(q, k, v, cidx=None, dv=None, doc=doc, key_valid=key_valid, backend=self.backend,
                                  opened=None, sink=sink, ds=ds, n_sinks=c["sinks"], summaries=False,
                                  variance=c["variance"], block=c["block"])
            if rs is not None:  # every parameter in the graph on every card (DDP)
                pad = 0.0 * sum(p.sum() for p in rs.parameters())
                out = out + pad.to(out.dtype)
                if aux_on:
                    self._tree_aux = torch.zeros(4, device=q.device) + pad.float()
            if wr is not None:
                out = out + (0.0 * wr.weight.sum()).to(out.dtype)
            return out
        tree = build_tree(cidx, probes=t["probes"], fan=t["fan"], iters=c["iters"], tau=c["tau"])
        if wr is not None:  # wide summaries: every head its own slice of a linear read of the node's mean state
            tree.val_h = wr(tree.z.to(wr.weight.dtype)).view(B, tree.n_entries, self.h, self.dh).float() \
                * (tree.n > 0)[..., None, None]
        dv_tok, aux = None, torch.zeros(4, device=q.device)
        if rs is not None:
            dk, dv, plan, nc = rs(tree)
            tree.key = tree.key + dk.to(tree.key.dtype)
            tree.val = tree.val + dv.to(tree.val.dtype)
            if t["token_update"]:
                dv_tok = token_update(tree, dv[:, :tree.n_concepts], S)
            if plan is not None:
                self._tree_plan = plan_tokens(plan, tree, doc)
            if aux_on:
                rl = (route_loss(q, tree, dk, doc, queries=t["route_queries"], variance=c["variance"])
                      if t["route_loss"] > 0 else torch.zeros((), device=q.device) + 0.0 * dk.sum().float())
                aux = torch.cat([nc.float(), rl.float()[None], torch.zeros(1, device=q.device)])  # [4]: sd last
        if self.tree_oracle is not None:  # summaries tuned on one document at test time (scripts/e41_oracle_summaries.py)
            self.tree_oracle(tree)
        if self.tree_router is not None:  # the scan's routing keys (nn/concept_router.py); no gradient to the model
            from nn.concept_router import router_kl
            from nn.concept_tree import member_table

            C1 = tree.n_concepts
            kt = k[:, :, 0].detach()
            with torch.enable_grad() if self.tree_router_train else torch.no_grad():
                rk, rb = self.tree_router(kt, member_table(tree.cidx.groups), tree.key[:, :C1].detach(),
                                          tree.var[:, :C1].detach(), tree.n[:, :C1].detach())
                if self.tree_router_train:
                    r = router_kl(q.detach(), kt, tree, rk, rb, doc, queries=self.tree_router_queries,
                                  extra=self.tree_router_extra, variance=c["variance"])
                    if r is not None:
                        self._router_out.append(r)
            tree.route_key, tree.route_bias = rk.detach(), rb.detach()
        if self.training and t["row_mix"] is not None and ids is not None:
            mix = scheduled_mix(t["row_mix"], t.get("row_mix_end"), self._tree_progress)
            reads = row_reads(ids, tree.levels, mix=mix, follow=t["train_follow"], top_k=c["top_k"],
                              block=c["block"], step=self._tree_step if t.get("row_draw") == "step" else None,
                              top_down=bool(t.get("sparse")), cut_read=t.get("closed_read", "drawn"),
                              test_follow=t["follow"])
        else:
            reads = fixed_reads(B, tree.levels, follow=t["follow"], top_k=c["top_k"], device=q.device,
                                cut=int(t.get("cut", 0)))
        closed = bool(getattr(ids, "_tree_closed", False))
        # "sumonly" (2026-11-30): the summaries-only training passes read as the release tests' summaries-only read
        # does (long_context_use.memory_mode 'sumonly': every level, `tree_follow` nodes, nothing opened). "drawn"
        # (as runs 8-12 and the summary screens): a cut level m drawn per row, and with it the bound (m = 1, the
        # only cut that reads every level, always follows train_follow / 4 nodes), so no row trained that read.
        closed_sumonly = t.get("closed_read", "drawn") == "sumonly"
        open_tok = bool(c.get("open", True))
        if closed:  # the next-token distillation's student pass (_tree_kl_loss): summaries only, no token opened
            if ids is not None and not closed_sumonly:
                reads = row_reads(ids, tree.levels, mix=(0.0, 0.0, 1.0), follow=t["train_follow"], top_k=c["top_k"],
                                  block=c["block"], step=None, top_down=bool(t.get("sparse")))
            elif closed_sumonly:
                reads = fixed_reads(B, tree.levels, follow=t["follow"], top_k=c["top_k"], device=q.device)
                open_tok = False
            else:
                reads = fixed_reads(B, tree.levels, follow=t["follow"], top_k=c["top_k"], device=q.device, cut=1)
            if not closed_sumonly:
                reads.cap = torch.zeros_like(reads.cap)
            sd_on = False
        elif bool(getattr(ids, "_tree_normal", False)):  # tree_gap_weight's no-grad pass: the tests' normal read
            reads = fixed_reads(B, tree.levels, follow=t["follow"], top_k=c["top_k"], device=q.device)
            sd_on = False
        elif self.training and t["row_mix"] is not None and ids is not None:
            self._tree_cut_rows = reads.cap == 0   # tree_gap_weight: the rows this forward reads summaries-only
        if aux_on:
            self._tree_aux = aux
        # the top-down read: a bounded read by a node's own estimate costs the same per query at any row length
        # (training and evaluation; the row's memory does not grow with it either)
        if t.get("sparse") and self.tree_stats is None and reads_top_down(reads, t["route"]):
            # with gradient checkpointing the layer runs twice on the same inputs (the forward, then the
            # recomputation for its backward): the second run takes the first one's output (a third of a long
            # row's far-read time). The key is the call's queries; the store is emptied at every forward.
            key, done = None, None
            if self.training and torch.is_grad_enabled():
                qf = q.detach().float()
                key = (tuple(q.shape), float(qf.abs().sum()), float(qf[:, ::max(S // 257, 1)].sum()), closed)
                done = self._sparse_seen.pop(key, None)
            out = tree_read_sparse(q, k, v, tree=tree, reads=reads, doc=doc, ds=ds, n_sinks=c["sinks"],
                                   key_valid=key_valid, top_k=c["top_k"], width=c["width"],
                                   variance=c["variance"], summaries=c["summaries"],
                                   open_tokens=open_tok, dv_tok=dv_tok,
                                   sum_len=c.get("sum_len", 0), reuse=done, scan=scan_on(t, int(getattr(self, "tree_pass", 0) or 0)),
                                   span=int(t.get("span", 0)), rerank=int(t.get("rerank", 0) or 0),
                                   carry=None if closed else self._tree_carry())
            if key is not None and done is None:
                self._sparse_seen[key] = out.detach()
            if sd_on:  # the summary distillation: the same row read through summaries only, regressing `out`
                if closed_sumonly:  # the release tests' summaries-only read (open_tokens=False below)
                    rd = fixed_reads(B, tree.levels, follow=t["follow"], top_k=c["top_k"], device=q.device)
                else:
                    rd = row_reads(ids, tree.levels, mix=(0.0, 0.0, 1.0), follow=t["train_follow"],
                                   top_k=c["top_k"], block=c["block"], step=None, top_down=True)
                    rd.cap = torch.zeros_like(rd.cap)                                 # no token opened at all
                ks = None if key is None else key + ("sum_distill",)
                done_s = self._sparse_seen.pop(ks, None) if ks is not None else None
                out_s = tree_read_sparse(q, k, v, tree=tree, reads=rd, doc=doc, ds=ds, n_sinks=c["sinks"],
                                         key_valid=key_valid, top_k=c["top_k"], width=c["width"],
                                         variance=c["variance"], summaries=c["summaries"], open_tokens=False,
                                         dv_tok=dv_tok, sum_len=c.get("sum_len", 0), reuse=done_s,
                                         scan=scan_on(t, int(getattr(self, "tree_pass", 0) or 0)),
                                         span=int(t.get("span", 0)) if closed_sumonly else 0,
                                         rerank=int(t.get("rerank", 0) or 0) if closed_sumonly else 0)
                if ks is not None and done_s is None:
                    self._sparse_seen[ks] = out_s.detach()
                far = ((torch.arange(S, device=q.device)[None] - ds) >= 2 * int(c["block"])) & (doc >= 0)  # [B, S]
                tgt = out.detach().float()
                err = ((out_s.float() - tgt) ** 2).sum(-1) / (tgt ** 2).sum(-1).clamp_min(1e-6)            # [B, S, h]
                sd = (err * far[..., None]).sum() / (far.sum() * err.shape[-1]).clamp_min(1)
                aux = torch.cat([aux[:3], sd.float()[None]])
                self._tree_aux = aux
            return out
        # rows too long for the per-query tables (T [B, S, concepts]: 4 GB at 128k), and the `list` switch: the
        # same read chunk by chunk (evaluation only)
        if not torch.is_grad_enabled() and self.tree_stats is None and (
                self.open_impl == "list" or B * S * tree.n_concepts > _FLEX_MAX_NUMEL):
            return tree_read_stream(q, k, v, tree=tree, reads=reads, doc=doc, ds=ds, n_sinks=c["sinks"],
                                    key_valid=key_valid, top_k=c["top_k"], width=c["width"],
                                    variance=c["variance"], route=t["route"], summaries=c["summaries"],
                                    open_tokens=open_tok, dv_tok=dv_tok,
                                    sum_len=c.get("sum_len", 0), scan=scan_on(t, int(getattr(self, "tree_pass", 0) or 0)))
        opened, X = tree_choice(q, tree, doc, reads, top_k=c["top_k"], width=c["width"], variance=c["variance"],
                                route=t["route"], open_tokens=open_tok, scan=scan_on(t, int(getattr(self, "tree_pass", 0) or 0)))
        if self.tree_stats is not None:
            from nn.concept_tree import read_stats

            self.tree_stats = read_stats(tree, X, opened, doc)
        return attend_tree(q, k, v, tree=tree, X=X, opened=opened, doc=doc, sink=sink, ds=ds, n_sinks=c["sinks"],
                           key_valid=key_valid, backend=self.backend, variance=c["variance"],
                           summaries=c["summaries"], dv_tok=dv_tok, sum_len=c.get("sum_len", 0))

    def _tree_read_window(self, q, k, v, doc):
        """E41 streamed reading: this call's tokens are the end of a longer row whose earlier keys and values, one
        pair per loop pass, are in `self.stream`. The call's first `overlap` tokens are in that memory already (they
        are here as the local layers' left context, and their keys here are not exact: the memory's are used). The
        read is the top-down read of the whole row for this call's queries; the memory then holds the row up to this
        call's end. Without a gradient (evaluation), unless `stream["grad"]` (E42c, 2026-12-30: question windows
        trained against a kept memory; the memory's keys and values are constants, this call's queries, keys and
        values carry the gradient)."""
        if self.stream.get("grad"):
            return self._tree_read_window_body(q, k, v, doc)
        with torch.no_grad():
            return self._tree_read_window_body(q, k, v, doc)

    def _tree_read_window_body(self, q, k, v, doc):
        from nn.concept_memory import attend_concepts, build_concepts
        import nn.concept_tree as ct_mod
        from nn.concept_tree import _Clock, build_tree, fixed_reads, reads_top_down, scan_on, tree_read_sparse
        from nn.exact_read import doc_starts

        clk = _Clock() if q.is_cuda else None
        if clk is not None:
            clk("win_join")
        st, c, t = self.stream, self.concept, self.tree
        i = st["pass"]
        st["pass"] += 1
        if st["len"] > 0:
            o = int(st["overlap"])
            k_all = torch.cat([st["mem"][i][0], k[:, o:]], 1)
            v_all = torch.cat([st["mem"][i][1], v[:, o:]], 1)
            doc_all = torch.cat([st["doc"], doc[:, o:]], 1)
        else:
            k_all, v_all, doc_all = k, v, doc
        if i < len(st["mem"]):
            st["mem"][i] = (k_all, v_all)
        else:
            st["mem"].append((k_all, v_all))
        st["doc_new"] = doc_all
        B, S_all = doc_all.shape
        if clk is not None:
            clk("win_doc_starts")
        # the document starts: the memory's are the previous window's (a start depends only on the ids before it),
        # and the passes of a window share them
        ds_prev = st.get("ds")
        if i > 0 and ds_prev is not None and ds_prev.shape[1] == S_all:                 # a later pass of the window
            ds = ds_prev
        else:
            ds = doc_starts(doc_all, prev=None if ds_prev is None or int(st["len"]) <= 0
                            else ds_prev[:, :int(st["len"])])
        st["ds"] = ds
        sink = (torch.arange(S_all, device=q.device)[None] - ds < c["sinks"]) & (doc_all >= 0)
        cidx = None
        n_kept_blocks = 0  # the blocks whose concepts are an earlier window's (their tree containers are kept too)
        if clk is not None:
            clk("win_concepts")
        sliced = int(t.get("stream_slice", 0) or 0)  # set_stream_slice: the same concepts, built a chunk at a time
        reuse = bool(t.get("stream_reuse", True))    # set_stream_reuse: blocks grouped by an earlier window are kept
        if not self.concept_off and (sliced > 0 or reuse):
            from nn.concept_memory import build_concepts_sliced
            # The memory only grows at its end, and a block's grouping depends on its own keys alone: the blocks
            # wholly inside the memory this window started from (`st["len"]`: every later window of this row, or of
            # another continuation of the same kept memory, has the same keys there) keep the labels an earlier
            # window gave them, one int8 a token per pass. Without it every window groups every block of the row
            # again, in every pass: the part of a long read's time that grows with the square of its length.
            known, kept = None, st.setdefault("labels", {}) if reuse else None
            if reuse and kept.get(i) is not None:
                n_keep = min(int(kept[i].shape[1]), int(st["len"]) // int(c["block"]))
                known = kept[i][:, :n_keep] if n_keep > 0 else None
                n_kept_blocks = max(n_keep, 0)
            cidx = build_concepts_sliced(k_all, v_all, doc_all, sink, block=c["block"], per_block=c["per_block"],
                                         iters=c["iters"], tau=c["tau"], chunk=sliced or 256, known=known,
                                         centroid=False, ds=ds)
            if reuse and cidx is not None:
                kept[i] = cidx.labels.to(torch.int8 if int(c["per_block"]) < 128 else torch.int16)
        elif not self.concept_off:
            cidx = build_concepts(k_all, v_all, None, doc_all, sink, block=c["block"], per_block=c["per_block"],
                                  iters=c["iters"], tau=c["tau"])
        if cidx is None:  # shorter than three blocks, or the memory switched off: sinks + window
            if S_all != q.shape[1]:
                raise ValueError("streamed reading with the memory off needs windows that do not overlap")
            return attend_concepts(q, k, v, cidx=None, dv=None, doc=doc, key_valid=None, backend=self.backend,
                                   opened=None, sink=sink, ds=ds, n_sinks=c["sinks"], summaries=False,
                                   variance=c["variance"], block=c["block"])
        if clk is not None:
            clk("win_tree")
        # the tree's containers made only of kept blocks keep their grouping too (`build_tree`'s `known`)
        t_kept = st.setdefault("tree_labels", {}) if reuse and ct_mod.TREE_REUSE else None
        tree = build_tree(cidx, probes=t["probes"], fan=t["fan"], iters=c["iters"], tau=c["tau"],
                          known=t_kept.get(i) if t_kept is not None else None, n_known=n_kept_blocks)
        if t_kept is not None:
            t_kept[i] = [lab.to(torch.int8) for lab in tree._labels]
        reads = fixed_reads(B, tree.levels, follow=t["follow"], top_k=c["top_k"], device=q.device,
                            cut=int(t.get("cut", 0)))
        if clk is not None:
            clk(None)
        if not reads_top_down(reads, t["route"]):
            raise ValueError("streamed reading needs a bounded read by a node's own estimate "
                             "(tree_follow > 0, tree_route descent)")
        return tree_read_sparse(q, k_all, v_all, tree=tree, reads=reads, doc=doc_all, ds=ds, n_sinks=c["sinks"],
                                key_valid=None, top_k=c["top_k"], width=c["width"], variance=c["variance"],
                                summaries=c["summaries"], open_tokens=bool(c.get("open", True)),
                                sum_len=c.get("sum_len", 0), q_offset=S_all - q.shape[1], scan=scan_on(t, i),
                                span=int(t.get("span", 0)), rerank=int(t.get("rerank", 0) or 0),
                                carry=self._tree_carry())

    def _concept_read(self, q, k, v, x, *, doc_ids, key_valid, ids=None):
        """E37: concepts of this call's keys (encoder), the reasoner's value update, each query's exact choice, and
        one softmax over sinks ‖ block-aligned window ‖ opened members ‖ concept summaries (nn/concept_memory.py)."""
        from nn.concept_memory import attend_concepts, build_concepts, concept_open_table, token_update
        from nn.exact_read import doc_starts

        B, S = q.shape[:2]
        c = self.concept
        doc = doc_ids.long() if doc_ids is not None else torch.zeros(B, S, dtype=torch.long, device=q.device)
        if key_valid is not None:
            doc = doc.masked_fill(~key_valid.bool(), -1)
        ds = doc_starts(doc)
        pos = torch.arange(S, device=q.device)[None]
        sink = (pos - ds < c["sinks"]) & (doc >= 0)
        if self.tree is not None and self.stream is not None:  # E41: a window of a longer row
            return self._tree_read_window(q, k, v, doc)
        if self.tree is not None:  # E41
            return self._tree_read(q, k, v, x, doc=doc, ds=ds, sink=sink, key_valid=key_valid, ids=ids)
        cidx, opened, dv, dv_tok = None, None, None, None
        if not self.concept_off:
            cidx = build_concepts(k, v, x if self.concept_reasoner is not None else None, doc, sink,
                                  block=c["block"], per_block=c["per_block"], iters=c["iters"], tau=c["tau"])
            if cidx is not None:
                if self.concept_reasoner is not None:
                    dv = self.concept_reasoner(cidx.z, cidx.block_of, cidx.c_doc)
                    dv_tok = token_update(cidx, dv, S)
                if c.get("open", True):
                    opened = concept_open_table(q, cidx, top_k=c["top_k"], width=c["width"],
                                                variance=c["variance"])
        if self.concept_stats is not None and cidx is not None:
            self.concept_stats = _concept_read_stats(q, cidx, opened, c)
        if self.flow is not None:
            self.flow.reading_concept(self, q=q, k=k, v=v, doc=doc, cidx=cidx, opened=opened, sink=sink)
        return attend_concepts(q, k, v, cidx=cidx, dv=dv, doc=doc, key_valid=key_valid, backend=self.backend,
                               opened=opened, sink=sink, ds=ds, n_sinks=c["sinks"], summaries=c["summaries"],
                               variance=c["variance"], dv_tok=dv_tok, sum_len=c.get("sum_len", 0))


    def _living_read(self, q, k, v, *, doc_ids, key_valid):
        """E39: this forward's spans and concepts (built on the first call, from that call's keys), this pass's
        statistics, each query's choice, and one softmax over sinks ‖ the query's stride and the one before ‖ opened
        tokens ‖ one summary per concept (nn/living_concepts.py). `living_levels 1`: every span its own concept,
        searched flat; with `living_score mass` the span labels go behind the concept read (nn/concept_memory.py),
        unchanged otherwise (the equality test against that read)."""
        from nn.exact_read import _FLEX_MAX_NUMEL, doc_starts
        from nn.living_concepts import (attend_living, build_living, living_numbers, living_open_table,
                                        living_read_stream, living_stats, servo_step)

        B, S = q.shape[:2]
        c = self.living
        doc = doc_ids.long() if doc_ids is not None else torch.zeros(B, S, dtype=torch.long, device=q.device)
        if key_valid is not None:
            doc = doc.masked_fill(~key_valid.bool(), -1)
        ds = doc_starts(doc)
        pos = torch.arange(S, device=q.device)[None]
        sink = (pos - ds < c["sinks"]) & (doc >= 0)
        lidx = None
        if not self.living_off:
            if self._living_index is None:  # the first reading-layer call of this forward: the first loop pass
                built = build_living(k, doc, sink, stride=c["stride"], span_max=c["span_max"],
                                     span_cap=c["span_cap"], theta=self.living_theta, lam=self.living_lam,
                                     levels=c["levels"])
                self._living_index = built if built is not None else False
                # also without a memory: the controllers' counters are summed over the cards in every forward
                self._living_account(built, c, servo_step, living_numbers)
            lidx = self._living_index or None
        if c["levels"] < 2 and c["score"] == "mass":
            from nn.concept_memory import attend_concepts, build_concepts, concept_open_table

            cidx, opened = None, None
            if lidx is not None:
                cidx = build_concepts(k, v, None, doc, sink, block=c["stride"], per_block=c["span_cap"],
                                      labels=lidx.labels)
                opened = concept_open_table(q, cidx, top_k=c["top_k"], width=c["width"], variance=c["variance"])
            return attend_concepts(q, k, v, cidx=cidx, dv=None, doc=doc, key_valid=key_valid, backend=self.backend,
                                   opened=opened, sink=sink, ds=ds, n_sinks=c["sinks"], summaries=c["summaries"],
                                   variance=c["variance"], sum_len=c["sum_len"], block=c["stride"])
        st = living_stats(k, v, lidx) if lidx is not None else None
        # the tables of the flex read: T [B, S, G] must fit one flex buffer; longer rows (and the list switch) read
        # through the streamed path, which is also the sdpa backend's
        stream = self.backend != "flex" or self.open_impl == "list" or (
            lidx is not None and not torch.is_grad_enabled() and B * S * lidx.groups.n_groups > _FLEX_MAX_NUMEL)
        if stream:
            return living_read_stream(q, k, v, lidx=lidx, st=st, doc=doc, ds=ds, n_sinks=c["sinks"],
                                      key_valid=key_valid, top_k=c["top_k"], width=c["width"], keep=c["keep"],
                                      stride=c["stride"], summaries=c["summaries"], variance=c["variance"],
                                      search=c["search"], score=c["score"], sum_len=c["sum_len"])
        opened, n_open = None, None
        if lidx is not None:
            opened, n_open = living_open_table(q, lidx, st, doc, top_k=c["top_k"], width=c["width"], keep=c["keep"],
                                               variance=c["variance"], search=c["search"], score=c["score"])
        share = [] if (self.training and lidx is not None and c["summaries"]) else None
        out = attend_living(q, k, v, lidx=lidx, st=st, opened=opened, n_open=n_open, doc=doc, sink=sink, ds=ds,
                            n_sinks=c["sinks"], key_valid=key_valid, stride=c["stride"], summaries=c["summaries"],
                            variance=c["variance"], sum_len=c["sum_len"], share=share)
        if share:
            with torch.no_grad():
                ok = (doc >= 0) & (pos >= 2 * c["stride"])                               # readers that have a memory
                self.living_acc[12] += (share[0].mean(1) * ok).sum()
                self.living_acc[13] += ok.sum()
        return out

    @torch.no_grad()
    def _living_account(self, lidx, c, servo_step, living_numbers) -> None:
        """Once per forward, after the grouping (`lidx` None: the row has no memory stride): the thresholds'
        controllers (training only; counters summed over the cards in every training forward, so every card holds
        the same thresholds and calls the same collectives) and the running sums of the grouping's own numbers."""
        if self.training and c["servo"]:
            dev = self.living_theta.device
            if lidx is not None:
                cnt = torch.stack([lidx.tokens.float(), lidx.spans.float(),
                                   (lidx.founders if lidx.founders is not None else lidx.spans).float()])
            else:
                cnt = torch.zeros(3, device=dev)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(cnt, op=torch.distributed.ReduceOp.SUM)
            tokens, spans, founders = cnt[0], cnt[1], cnt[2]
            enough = tokens >= 256                                                       # too few members: no move
            new_t = servo_step(self.living_theta, spans / tokens.clamp_min(1.0), 1.0 / c["span_target"], c["step"])
            self.living_theta.copy_(torch.where(enough, new_t, self.living_theta))
            if c["levels"] >= 2:
                new_l = servo_step(self.living_lam, founders / spans.clamp_min(1.0), c["found_target"], c["step"])
                self.living_lam.copy_(torch.where(enough & (spans > 0), new_l, self.living_lam))
        if self.training and lidx is not None:
            nums = living_numbers(lidx)
            self.living_acc[: nums.numel()] += nums
            self.living_acc[14] += 1

    def pop_living_stats(self) -> dict:
        """The grouping's own numbers since the last call (readout R4), as `living/…` scalars; {} when none."""
        from nn.living_concepts import stats_report

        if self.living is None:
            return {}
        out = stats_report(self.living_acc, float(self.living_theta), float(self.living_lam))
        self.living_acc.zero_()
        return out


@torch.no_grad()
def _concept_read_stats(q, cidx, opened, c) -> dict:
    """E37 probe scalars: concept sizes (empty share, largest), and the share of queries whose budget is full."""
    n = cidx.n
    out = {"concept/empty": float((n == 0).float().mean()), "concept/max_members": float(n.amax(-1).mean()),
           "concept/size_std": float(n.std(-1).mean())}
    if opened is not None:
        used = (opened.T.to(torch.int32) < int(opened.cap)).sum(-1).float()           # concepts opened per query
        out["concept/opened_concepts"] = float(used.mean())
    return out


class SwiGLU(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.gate = nn.Linear(d, ff, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: PerceiverARConfig, layer_idx: int, pattern: str, window: int, has_skip: bool = False):
        super().__init__()
        self.attn_norm = nn.RMSNorm(cfg.hidden_size)
        self.attn = Attention(cfg, layer_idx, pattern, window)
        self.mlp_norm = nn.RMSNorm(cfg.hidden_size)
        self.mlp = SwiGLU(cfg.hidden_size, cfg.intermediate_size)
        # x0 re-injection (α=1, β=0 at init → identity) and, only on layers that consume a
        # U-net skip, its weight σ (0 at init). Layers without a skip get no σ so every
        # parameter participates in every forward (DDP unused-parameter check).
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(0.0))
        self.sigma = nn.Parameter(torch.tensor(0.0)) if has_skip else None
        # E33: tied read → update rounds on the exclusive global read. A zero-initialised
        # per-round embedding tells rounds apart; R = 1 is exactly today's block.
        rounds = int(getattr(cfg, "message_read_rounds", 1) or 1)
        self.read_rounds = rounds if (pattern == "full" and getattr(cfg, "message_enabled", False)) else 1
        self.round_emb = nn.Parameter(torch.zeros(self.read_rounds, cfg.hidden_size)) if self.read_rounds > 1 else None
        self._collect_rounds = False
        self._round_outs: list = []
        self.layer_idx = layer_idx
        self.flow = None  # E33p instrumentation (nn/flow_stats.FlowRecorder) while armed

    def mix(self, x, x0, skip):
        """The residual-stream input this block's attention actually sees: x0 re-injection plus
        the U-net skip. Shared by `forward` and by `PerceiverARLM._run_layers(capture_input_of=)`
        so `prefix_kv` reconstructs the global layer's K/V exactly, wherever that layer sits."""
        x = self.alpha * x + self.beta * x0
        if skip is not None:
            if self.sigma is None:
                raise RuntimeError("skip passed to a layer built without a U-net skip weight")
            x = x + self.sigma * skip
        return x

    def forward(self, x, x0, skip, *, ids, cos, sin, key_valid, doc_ids, cu_seqlens, block_masks=None, sink_pos=None, pos=None,
                message=None, rope_theta=500000.0, depth=None):
        if depth is not None:  # E40: a callable giving this run's (g_q, g_k, g_v), or None (no mixes on this run)
            din = depth()
            if din is not None:
                return self._forward_mixed(x, x0, skip, din, ids=ids, cos=cos, sin=sin, key_valid=key_valid,
                                           doc_ids=doc_ids, cu_seqlens=cu_seqlens, block_masks=block_masks,
                                           sink_pos=sink_pos, pos=pos, message=message, rope_theta=rope_theta)
        x = self.mix(x, x0, skip)
        self._round_outs = []
        rounds = self.read_rounds if message is not None else 1
        frozen = message is not None and rounds > 1 and getattr(message, "slots", None) is None
        for r in range(rounds):
            if self.round_emb is not None:
                x = x + self.round_emb[r]
            a = self.attn(self.attn_norm(x), ids=ids, cos=cos, sin=sin, key_valid=key_valid,
                          doc_ids=doc_ids, cu_seqlens=cu_seqlens, block_masks=block_masks, sink_pos=sink_pos,
                          pos=pos, message=message, rope_theta=rope_theta)
            if self.flow is not None:
                self.flow.sublayer(self.layer_idx, "attn", x, a)
            x = x + a
            if torch.is_grad_enabled() or x.shape[1] <= _EVAL_FFN_CHUNK:
                f = self.mlp(self.mlp_norm(x))
            else:  # evaluation at 256k–1M: the feed-forward is per token, so pieces give the same result in less memory
                f = torch.cat([self.mlp(self.mlp_norm(x[:, i:i + _EVAL_FFN_CHUNK]))
                               for i in range(0, x.shape[1], _EVAL_FFN_CHUNK)], dim=1)
            if self.flow is not None:
                self.flow.sublayer(self.layer_idx, "ffn", x, f)
            x = x + f
            if self._collect_rounds and r < rounds - 1:
                self._round_outs.append(x)
            if frozen and r == 0:  # later rounds re-read the memory written in round 1
                message.slots = getattr(self.attn, "_last_slots", None)
        if frozen:
            message.slots = None
        return x


_EVAL_FFN_CHUNK = 1 << 17  # tokens per feed-forward piece without gradient (E33t stage C, 1M-token rows)


def _block_forward_mixed(self, x, x0, skip, din, **kw):
    """E40 (nn/depth_mix.py): attention reads its query from g_q, keys from g_k, values from g_v (each through the
    block's own input mix and norm); the feed-forward reads g_q + attention; the stream continues as
    mix(x) + attention + feed-forward. With g_q = g_k = g_v = x (the mixes at their start) this is `Block.forward`."""
    if self.read_rounds != 1 or self.round_emb is not None:
        raise NotImplementedError("E40 depth mixes with read rounds inside a block")
    xin = self.mix(x, x0, skip)
    gq, gk, gv = din
    xq, xk, xv = self.mix(gq, x0, skip), self.mix(gk, x0, skip), self.mix(gv, x0, skip)
    a = self.attn(self.attn_norm(xq), x_kv=(self.attn_norm(xk), self.attn_norm(xv)), **kw)
    if self.flow is not None:
        self.flow.sublayer(self.layer_idx, "attn", xq, a)
    h = xq + a
    if torch.is_grad_enabled() or h.shape[1] <= _EVAL_FFN_CHUNK:
        f = self.mlp(self.mlp_norm(h))
    else:
        f = torch.cat([self.mlp(self.mlp_norm(h[:, i:i + _EVAL_FFN_CHUNK]))
                       for i in range(0, h.shape[1], _EVAL_FFN_CHUNK)], dim=1)
    if self.flow is not None:
        self.flow.sublayer(self.layer_idx, "ffn", h, f)
    return xin + a + f


Block._forward_mixed = _block_forward_mixed


def _layer_set(spec: str) -> frozenset:
    """'0-3,6-25,38' -> the layer indices it names (empty string: none)."""
    out = set()
    for part in (p.strip() for p in spec.split(",")):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return frozenset(out)


def _call_block(layer, x, x0, skip, **kwargs):
    return layer(x, x0, skip, **kwargs)


def _call_block_aux(layer, x, x0, skip, **kwargs):
    """E41: a reading layer whose read also returns auxiliary losses. They leave the call as a second output, so
    under gradient checkpointing their gradient comes from the recomputation like the stream's."""
    y = layer(x, x0, skip, **kwargs)
    aux = layer.attn._tree_aux
    layer.attn._tree_aux = None
    if aux is None:
        aux = torch.zeros(4, device=y.device, dtype=torch.float32)
    return y, aux.float()


# Per-pass state of the message context that a reading layer reads or replaces. The backward's recomputation
# (gradient checkpointing) runs after the loss has consumed and cleared it (index_losses, open_seen → None) and after
# later loop passes changed it (read_round, open_seen), so without the replay it would skip the index loss and save
# fewer tensors than the original pass (CheckpointError, E33t 64k, Odra 2026-11-11).
_REPLAY_FIELDS = ("index_losses", "open_seen", "read_round", "read_losses", "read_targets")


def _rms_norm_cast_forward(self, x):
    """nn.RMSNorm.forward with the weight cast to the input's dtype (E42, `norm_cast_weight`). Under bf16 autocast a
    float32 weight makes torch fall back from the fused kernel to five elementwise ones (pow, mean, rsqrt, two
    multiplies): on the 0.5B a fifth of a step's GPU time was such elementwise work. The weight is rounded to bf16 for
    the multiply only; its gradient still reaches the float32 parameter."""
    w = self.weight
    return F.rms_norm(x, self.normalized_shape, None if w is None else w.to(x.dtype), self.eps)


def _replay_attrs(fn, obj, fields):
    """Wrap a checkpointed block call: a recomputation first restores `obj`'s `fields` as the forward saw them, then
    puts the current values back (E42: the memory loop's pass index for the trained carry's store)."""
    state = {f: getattr(obj, f, None) for f in fields}
    calls = [0]

    def run(*args):
        calls[0] += 1
        if calls[0] == 1:
            return fn(*args)
        now = {f: getattr(obj, f, None) for f in fields}
        for f, v in state.items():
            setattr(obj, f, v)
        try:
            return fn(*args)
        finally:
            for f, v in now.items():
                setattr(obj, f, v)

    return run


def _replay_stream(fn, att):
    """Wrap a checkpointed reading-layer call of a streamed read (E42c: a window trained against a kept memory): the
    call advances `att.stream` (its pass index, the memory of the pass, the document starts, the kept groupings), so
    a recomputation first puts back the stream as the forward saw it (a copy of each field, so the recomputation
    cannot change it), then the current one."""
    st = att.stream
    seen = {k: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v) for k, v in st.items()}
    calls = [0]

    def run(*args):
        calls[0] += 1
        if calls[0] == 1:
            return fn(*args)
        now = att.stream
        att.stream = {k: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v)
                      for k, v in seen.items()}
        try:
            return fn(*args)
        finally:
            att.stream = now

    return run


def _replay_message_state(fn, ctx):
    """Wrap a checkpointed block call: the first call (the forward) runs as is; a recomputation first restores the
    message state the forward saw, then puts the current one back. The recomputed index loss is appended to the
    forward's own list, which the loss has already read, so it changes no result."""
    state = {f: getattr(ctx, f, None) for f in _REPLAY_FIELDS}
    calls = [0]

    def run(*args):
        calls[0] += 1
        if calls[0] == 1:
            return fn(*args)
        now = {f: getattr(ctx, f, None) for f in _REPLAY_FIELDS}
        for f, v in state.items():
            setattr(ctx, f, v)
        try:
            return fn(*args)
        finally:
            for f, v in now.items():
                setattr(ctx, f, v)

    return run


# --------------------------------------------------------------------------------------
# Chunked soft-capped CE (+ z-loss) — never materialises [B,S,V]
# --------------------------------------------------------------------------------------


@torch.no_grad()
def per_token_ce_chunked(hidden, weight, labels, block_size, softcap) -> torch.Tensor:
    """Per-position CE [B,S] (0 where label == -100) without materialising [B,S,V]."""
    B, S, H = hidden.shape
    out = hidden.new_zeros((B, S), dtype=torch.float32)
    bs = block_size if block_size and block_size > 0 else S
    for s in range(0, S, bs):
        e = min(s + bs, S)
        logits = F.linear(hidden[:, s:e], weight).float()
        if softcap and softcap > 0:
            logits = softcap * torch.tanh(logits / softcap)
        V = logits.shape[-1]
        ce = F.cross_entropy(
            logits.reshape(-1, V), labels[:, s:e].reshape(-1), ignore_index=-100, reduction="none"
        )
        out[:, s:e] = ce.view(B, e - s)
    return out


def _chunk_ce(hidden, weight, labels, softcap, z_coef):
    logits = F.linear(hidden, weight).float()
    if softcap and softcap > 0:
        logits = softcap * torch.tanh(logits / softcap)
    V = logits.shape[-1]
    flat, lab = logits.reshape(-1, V), labels.reshape(-1)
    ce = F.cross_entropy(flat, lab, ignore_index=-100, reduction="sum")
    valid = lab != -100
    if z_coef and z_coef > 0:
        lse = torch.logsumexp(flat, dim=-1)
        z = (lse.square() * valid).sum() * z_coef
    else:
        z = ce.new_zeros(())
    return ce, z, valid.sum()


def _chunk_ce_w(hidden, weight, labels, tok_w, softcap, z_coef):
    """_chunk_ce with each position's CE scaled by tok_w (no gradient through the weights)."""
    logits = F.linear(hidden, weight).float()
    if softcap and softcap > 0:
        logits = softcap * torch.tanh(logits / softcap)
    V = logits.shape[-1]
    flat, lab = logits.reshape(-1, V), labels.reshape(-1)
    ce = (F.cross_entropy(flat, lab, ignore_index=-100, reduction="none") * tok_w.reshape(-1)).sum()
    valid = lab != -100
    if z_coef and z_coef > 0:
        z = (torch.logsumexp(flat, dim=-1).square() * valid).sum() * z_coef
    else:
        z = ce.new_zeros(())
    return ce, z, valid.sum()


def chunked_softcap_ce(hidden, weight, labels, block_size, softcap, z_coef, tok_w=None):
    """Sum-CE, sum-z-loss and count over chunks; chunks are re-computed in backward. `tok_w` [B, S] (E41
    tree_gap_weight): each position's CE scaled by it (the z-loss is not)."""
    B, S, H = hidden.shape
    ce_tot = hidden.new_zeros((), dtype=torch.float32)
    z_tot = hidden.new_zeros((), dtype=torch.float32)
    n_tot = torch.zeros((), dtype=torch.long, device=hidden.device)
    bs = block_size if block_size and block_size > 0 else S
    for s in range(0, S, bs):
        e = min(s + bs, S)
        hb, lb = hidden[:, s:e], labels[:, s:e]
        if tok_w is not None:
            wb = tok_w[:, s:e].detach().float()
            if hidden.requires_grad or weight.requires_grad:
                ce, z, n = torch_checkpoint(_chunk_ce_w, hb, weight, lb, wb, softcap, z_coef, use_reentrant=False)
            else:
                ce, z, n = _chunk_ce_w(hb, weight, lb, wb, softcap, z_coef)
        elif hidden.requires_grad or weight.requires_grad:
            ce, z, n = torch_checkpoint(_chunk_ce, hb, weight, lb, softcap, z_coef, use_reentrant=False)
        else:
            ce, z, n = _chunk_ce(hb, weight, lb, softcap, z_coef)
        ce_tot, z_tot, n_tot = ce_tot + ce, z_tot + z, n_tot + n
    return ce_tot, z_tot, n_tot


def _liger_flce():
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    except Exception:  # pragma: no cover
        return None
    return LigerFusedLinearCrossEntropyLoss


class LoopControl(nn.Module):
    """E33c (2026-10-18): each loop round reads its next relation from the question — a MAC control unit (Hudson &
    Manning 2018, arXiv 1803.03067) on the tied read loop.

    Why: rounds share weights, and on E33q / E33qn the only round-specific input was the per-round embedding (~2 % of the
    state; remapping or zeroing it at exam time changed nothing). Trained on 1–2 teacher hops, the loop learned "after at
    most two teacher reads, read the home": on 3-hop compose it picks bridge 2's home 80–89 % of the time. Here, at every
    position t, round r attends over the last W words (t − W + 1 … t, own document), queried by the previous control and
    the question summary at t:

        s_{r,h,i} = q_{r,h} · k_{h,i} / √dh + b_h(i − P_{r−1,h})     P_{r−1}: the previous round's pointer (t at round 1)
        α = softmax_i(s);   c_r = Σ_i α_i v_i;   P_r = Σ_i α_i i;   u_r = gate ⊙ rmsnorm(W_o c_r)

    - b_h is learned over the key's offset from the previous pointer (linearly interpolated), so "the next relation word
      to the left of the one just read" is one rule at any hop count: a third "teacher of" applies it once more.
    - Words are the input layer's vectors by default, identical at every "teacher of", so c_r cannot count hops either.
    - u_r is added to round r's input and taken out again after the round: the instruction is that round's alone (a sum
      over rounds would grow with the hop count).
    - The gate starts at 0: a warm start from E33q / E33qn is unchanged at step 0.
    Shapes: words, summary [B,S,d] → per round u [B,S,d]; control c [B,S,dc]; pointer (distance left of t) [B,S,H].
    """

    def __init__(self, cfg: PerceiverARConfig):
        super().__init__()
        d, dc, H = cfg.hidden_size, int(cfg.message_loop_control_dim), int(cfg.message_loop_control_heads)
        self.W, self.H, self.dh = int(cfg.message_loop_control_window), H, dc // H
        self.to_k = nn.Linear(d, dc, bias=False)
        self.to_v = nn.Linear(d, dc, bias=False)
        self.q_from_c = nn.Linear(dc, dc, bias=False)
        self.q_from_x = nn.Linear(d, dc, bias=False)
        self.out = nn.Linear(dc, d, bias=False)
        self.c0 = nn.Parameter(torch.randn(dc))  # the control before round 1 (rms-normed before use)
        # b_h(δ) for δ = key − pointer ∈ [−(W−1), W−1], stored at δ + W − 1 (+ one entry for the interpolation's edge)
        self.ptr_bias = nn.Parameter(torch.zeros(H, 2 * self.W))
        self.gate = nn.Parameter(torch.zeros(d))

    def start(self, words: torch.Tensor, summary: torch.Tensor, doc: Optional[torch.Tensor]) -> dict:
        """Once per forward: keys / values of every word (left-padded by W − 1), the window mask, the summary's query
        part, c_0 and the round-1 pointer (at t). doc [B,S] (−1 = padding) or None (one document per row)."""
        B, S, _ = words.shape
        W, H, dh = self.W, self.H, self.dh
        w = F.rms_norm(words, (words.shape[-1],))
        k = F.pad(self.to_k(w).view(B, S, H, dh), (0, 0, 0, 0, W - 1, 0))                    # [B,S+W−1,H,dh]
        v = F.pad(self.to_v(w).view(B, S, H, dh), (0, 0, 0, 0, W - 1, 0))
        if doc is None:
            doc = torch.zeros(B, S, dtype=torch.long, device=words.device)
        dp = F.pad(doc, (W - 1, 0), value=-2)
        ok = torch.stack([dp[:, j:j + S] == doc for j in range(W)], -1)                      # [B,S,W]; slot W−1 = t
        qx = self.q_from_x(F.rms_norm(summary, (summary.shape[-1],))).view(B, S, H, dh)
        return {"k": k, "v": v, "ok": ok, "qx": qx, "c": self.c0.to(qx.dtype).expand(B, S, -1),
                "ptr": torch.zeros(B, S, H, device=words.device)}

    def step(self, st: dict, capture: Optional[dict] = None) -> torch.Tensor:
        """One round: read the window, move the pointer, return u_r [B,S,d] (updates st["c"], st["ptr"])."""
        W, H, dh = self.W, self.H, self.dh
        B, S = st["ok"].shape[:2]
        k, v, c, ptr = st["k"], st["v"], st["c"], st["ptr"]
        q = self.q_from_c(F.rms_norm(c, (c.shape[-1],))).view(B, S, H, dh) + st["qx"]
        s = torch.stack([(q * k[:, j:j + S]).sum(-1) for j in range(W)], -1).float() / math.sqrt(dh)  # [B,S,H,W]
        # slot j holds key t − (W − 1) + j; its offset from the pointer t − ptr is δ = j − (W − 1) + ptr, i.e. table
        # index j + ptr: rows n = ⌊ptr⌋ and n + 1 of the table's length-W windows, mixed by the fraction
        n = ptr.detach().floor().clamp(0, W - 1)
        f = (ptr - n).unsqueeze(-1)
        n = n.long()
        tab = self.ptr_bias.float().unfold(1, W, 1)                                          # [H, W+1, W]
        hh = torch.arange(H, device=ptr.device)
        s = s + tab[hh, n] * (1 - f) + tab[hh, n + 1] * f
        a = torch.softmax(s.masked_fill(~st["ok"][:, :, None, :], float("-inf")), -1)        # [B,S,H,W]
        av = a.to(v.dtype)
        c = sum(av[..., j, None] * v[:, j:j + S] for j in range(W)).reshape(B, S, H * dh)    # [B,S,dc]
        st["c"] = c
        st["ptr"] = (a * torch.arange(W - 1, -1, -1, device=a.device, dtype=a.dtype)).sum(-1)
        if capture is not None and "q_pos" in capture:  # exam probe: where each round's control looks
            qp = capture["q_pos"].to(a.device)
            rows = torch.arange(B, device=a.device)[:, None]
            capture.setdefault("control_attn", []).append(a[rows, qp].detach())          # [B,P,H,W]
            capture.setdefault("control_ptr", []).append(st["ptr"][rows, qp].detach())   # [B,P,H]
        u = F.rms_norm(self.out(c), (self.out.out_features,))
        return self.gate.to(u.dtype) * u


def loop_control_param_count(cfg: PerceiverARConfig) -> int:
    d, dc = cfg.hidden_size, int(cfg.message_loop_control_dim)
    W, H = int(cfg.message_loop_control_window), int(cfg.message_loop_control_heads)
    return 3 * d * dc + dc * dc + dc * d + dc + H * 2 * W + d


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------


class PerceiverARLM(PreTrainedModel):
    config_class = PerceiverARConfig
    base_model_prefix = "perceiver_ar"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Block"]

    def __init__(self, config: PerceiverARConfig):
        super().__init__(config)
        cfg = config
        self.embed = TinyHashedEmbedding(cfg)
        patterns = cfg.layer_patterns()
        n = len(patterns)
        n_skip = n // 2
        # U-net: layers [0, n_skip) push skips; layers [n - n_skip, n) pop them in reverse.
        self.layers = nn.ModuleList(
            [Block(cfg, i, p, w, has_skip=(i >= n - n_skip)) for i, (p, w) in enumerate(patterns)]
        )
        for j, i in enumerate(cfg.stack_indices):
            layer = self.layers[i]
            if cfg.nope_every and ((j + 1) % cfg.nope_every == 0):
                layer.attn.use_rope = False
            if cfg.block_attention_mode == "bidirectional":
                layer.attn.causal = False
        if cfg.global_nope:
            for i in cfg.resolved_global_positions:
                self.layers[i].attn.use_rope = False
        self.final_norm = nn.RMSNorm(cfg.hidden_size)
        if getattr(cfg, "lm_head_tied", False):
            self.lm_head = TiedFactorizedHead(self.embed.tok, cfg.hidden_size)
        else:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.memory_writer = (
            LatentMemoryWriter(cfg)
            if str(getattr(cfg, "message_write", "block_mean") or "block_mean") == "latent_memory"
            else None
        )
        if cfg.write_back_hook:
            g, dh = cfg.num_kv_heads, cfg.head_dim
            self.write_back_proj = nn.Linear(cfg.hidden_size, 2 * g * dh, bias=False)
        # Text multi-hop (2026-10-17): note read-back, training only. From each note's value v̄ (what the reader gets) a
        # linear head names the tokens at the note's expected position −1, 0, +1. On the bridge data the writer kept
        # names and places but dropped common words: the notes on "shiny" in "Every kavi is shiny." did not say which
        # property it was (probe 11 %, guessing 8 %), so deduce could not be answered however well the read aimed.
        self.note_readback = (
            nn.Linear(int(cfg.lm_reader_tokens) * cfg.num_kv_heads * cfg.head_dim, 3 * cfg.vocab_size, bias=False)
            if self.memory_writer is not None and float(getattr(cfg, "lm_readback_aux", 0.0) or 0.0) > 0 else None
        )
        self._readback_inputs = None
        # E40: DeepCrossAttention depth mixes for the query / key / value inputs (nn/depth_mix.py); identity at init
        self.depth_mix = None
        if str(getattr(cfg, "par_depth_mix", "none") or "none") != "none":
            from nn.depth_mix import DepthMix

            self.depth_mix = DepthMix(cfg)
        # E33a: tied loop over [global read + span layers]. Zero-init loop marker → R = 1 is today's stack.
        self.loop_rounds = int(getattr(cfg, "message_loop_rounds", 1) or 1)
        self.loop_emb = nn.Parameter(torch.zeros(self.loop_rounds, cfg.hidden_size)) if self.loop_rounds > 1 else None
        self.loop_gate = (
            nn.Parameter(torch.zeros(()))
            if self.loop_rounds > 1 and getattr(cfg, "message_loop_inject", "none") == "prelude" else None
        )
        self._loop_rounds_override: Optional[int] = None  # eval: run r loops (exit r == the R = r forward)
        # E42: the thinking loop - the upper block [a, b) run T times with tied weights. A pass embedding (zeros) before
        # each pass and the block's input added back from the second pass on through a per-channel gate (zeros), so
        # T = 1 at step 0 is the plain stack. T is drawn per training forward from the forward count (the same on
        # every card); evaluation runs think_loop_eval_rounds, or `_think_rounds_override`.
        self.think_span = cfg.think_span() if hasattr(cfg, "think_span") else None
        tr = int(getattr(cfg, "think_loop_rounds", 1) or 1)
        self.think_emb = (nn.Parameter(torch.zeros(max(tr, 4), cfg.hidden_size))
                          if self.think_span is not None else None)
        self.think_gate = nn.Parameter(torch.zeros(cfg.hidden_size)) if self.think_span is not None else None
        self._think_rounds_override: Optional[int] = None
        self._think_step = 0
        stores = [lay.attn.tree_carry_store for lay in self.layers
                  if getattr(lay.attn, "tree_carry_store", None) is not None]
        self._tree_carry_stores = stores or None  # E42 trained carry (config); set_tree_carry replaces it
        self._think_last = None  # T of the last forward (for logs and tests)
        # E33q: the loop asks its next question with the name it found. Round r's state is read through the shared LM
        # head (final norm → lm_head); the distribution, re-embedded with the shared token table and the input layer's
        # up-projection, joins round r+1's input through a per-channel gate that starts at 0 (step 0 = E33r). The
        # oracle of 17 Oct: E33r composes 58 % at 4k, 81 % with the bridge written into the question.
        if str(getattr(cfg, "message_loop_feedback", "none") or "none") not in ("none", "soft"):
            raise ValueError("message_loop_feedback must be 'none' or 'soft'")
        self.loop_feedback_gate = (
            nn.Parameter(torch.zeros(cfg.hidden_size))
            if self.loop_rounds > 1 and getattr(cfg, "message_loop_feedback", "none") == "soft" else None
        )
        self._name_lens_losses: Optional[list] = None
        # E33c: each round reads its next relation from the question (LoopControl; gate from 0, step 0 = E33qn).
        # `_control_capture` = {"q_pos": [B,P]} records each round's control attention and pointer there (exam probe).
        self.loop_control = (
            LoopControl(cfg)
            if self.loop_rounds > 1 and getattr(cfg, "message_loop_control", "none") == "question" else None
        )
        self._control_capture: Optional[dict] = None
        # Notes-budget exam (latent memory, nothing retrained): `_notes_override` = (k̄, v̄, slot_pos) replaces what the
        # writer would write (another forward's notes: B reads A's notebook over its own text); `_note_keep` [B,nb]
        # hides every other note; `_note_capture` = {"q_pos": [B,P]} records how much each read looks at each note.
        # `_last_notes` holds the notes of the last forward when a capture or override is set. `_notes_external`: the
        # override is any number of notes written before this row (agent B's short question row reads agent A's
        # notebook; `write_notes` makes it), all readable from the row's first token.
        self._notes_override: Optional[tuple] = None
        self._notes_external = False  # True: the override is a whole notebook read from before this row (agent B)
        self._note_keep: Optional[torch.Tensor] = None
        self._note_capture: Optional[dict] = None
        self._last_notes: Optional[tuple] = None
        # E33: whole-name loss. A linear probe showed round 1 names the bridge node only by its first letters
        # while the memory is addressed by the tail of a name; this head asks every loop state, at the decision
        # position, to name its node completely (all `message_loop_name_len` letters), so the next round can query.
        nl = int(getattr(cfg, "message_loop_name_len", 0) or 0)
        self.loop_name_head = (
            nn.Linear(cfg.hidden_size, nl * cfg.vocab_size)
            if self.loop_rounds > 1 and float(getattr(cfg, "message_loop_name_aux", 0.0) or 0.0) > 0 and nl > 0
            else None
        )
        self._collect_name_states = False
        self._loop_core_states = None
        self._read_targets: Optional[torch.Tensor] = None
        self._loop_states: Optional[list] = None
        self._collect_loop_states = False
        self.gradient_checkpointing = False
        self.checkpoint_in_eval = False  # also checkpoint blocks in eval mode (test-time tuning with grads, E41 oracle)
        # E42 (2026-12-21): layers that keep their activations under gradient checkpointing, MC_CKPT_SKIP_LAYERS
        # ("0-3,6-25"): no recomputation for them, about 2.3 GB more a layer at 16 rows of 4,096. Only layers that run
        # once a step: the memory loop's and the thinking loop's layers run several times and always recompute.
        self.ckpt_skip_layers = _layer_set(os.environ.get("MC_CKPT_SKIP_LAYERS", ""))
        if self.ckpt_skip_layers:
            rep = set(range(*self.think_span)) if self.think_span is not None else set()
            if self.loop_rounds > 1:
                gi = cfg.global_layer_index
                rep |= set(range(gi, gi + 1 + int(getattr(cfg, "message_loop_span", 1))))
            if self.ckpt_skip_layers & rep:
                raise ValueError(f"MC_CKPT_SKIP_LAYERS: layers {sorted(self.ckpt_skip_layers & rep)} run several "
                                 "times a step (memory or thinking loop); they keep recomputation")
            logger.info(f"gradient checkpointing skips layers {sorted(self.ckpt_skip_layers)}")
        self._flce = None
        self._tree_aux = []                 # E41: this forward's auxiliary losses of the tree read
        self._tree_acc = torch.zeros(6)     # E41: running sums for the training log (loss, 4 aux, count)
        # default "real"; a no-notebook control (E31c) keeps "none" in its saved config, so evals of
        # its checkpoint never switch on an untrained writer
        self._message_override = str(getattr(config, "message_override", "real") or "real")
        self._open_eval = "on"  # E33p eval switch (`open_override`)
        self.flow_recorder = None  # E33p instrumentation: armed for one forward by training/flow_callback.py
        self._last_message_ctx = None
        self._last_prefix_ae = None
        if cfg.message_prefix_ae:
            self.prefix_ae_head = PrefixAEHead(
                cfg.num_kv_heads, cfg.head_dim, cfg.message_compress_ratio, cfg.vocab_size,
            )
        else:
            self.prefix_ae_head = None
        self.post_init()
        if bool(getattr(cfg, "norm_cast_weight", False)):  # E42 speed (2026-12-19): the fused RMS norm under autocast
            import types

            for mod in self.modules():
                if isinstance(mod, nn.RMSNorm):
                    mod.forward = types.MethodType(_rms_norm_cast_forward, mod)
        # Zero-init the residual-writing projections (muP-like, modded-nanogpt).
        # At seq≥512 the 1/S attention mass is too small to open a dead `wo`; the probe can
        # disable this (see `zero_init_residuals=False`) without changing E18 checkpoints.
        if cfg.zero_init_residuals:
            for layer in self.layers:
                nn.init.zeros_(layer.attn.wo.weight)
                nn.init.zeros_(layer.mlp.down.weight)
            if cfg.write_back_hook:
                nn.init.zeros_(self.write_back_proj.weight)
        for layer in self.layers:
            if layer.attn.compressor is not None and getattr(layer.attn.compressor, "delta", None) is not None:
                nn.init.zeros_(layer.attn.compressor.delta.weight)   # post_init re-inits Linears
            if getattr(layer.attn, "concept_reasoner", None) is not None:
                nn.init.zeros_(layer.attn.concept_reasoner.out.weight)  # E37: the read starts as the summary read
            if getattr(layer.attn, "tree_reasoner", None) is not None:
                layer.attn.tree_reasoner.zero_outputs()                 # E41: the read starts as the concept read
            if getattr(layer.attn, "tree_writer", None) is not None:
                nn.init.zeros_(layer.attn.tree_writer.weight)           # E41: wide summaries start as the averages
        if self.memory_writer is not None:
            nn.init.zeros_(self.memory_writer.to_v_state.weight)   # E31: values start as content
            if getattr(self.memory_writer, "keyread_out", None) is not None:
                nn.init.zeros_(self.memory_writer.keyread_out.weight)  # the address read adds nothing at step 0
        if self.note_readback is not None:
            # a zero head sends no gradient into the notes at step 0, so a warm-started reader keeps its decoding while the
            # head learns (a random head scrambled the values: E33b run 1 at half its run, 17 Oct, compose 60 → 12 %)
            nn.init.zeros_(self.note_readback.weight)
        for layer in self.layers:
            if getattr(layer.attn, "note_counter", None) is not None:  # E33h: the count adds nothing at step 0
                nn.init.zeros_(layer.attn.note_counter.out.weight)
            if getattr(layer.attn, "note_order_gate", None) is not None:  # E33i: switch nearly off (σ(−2) ≈ 0.12)
                nn.init.zeros_(layer.attn.note_order_gate.weight)
                nn.init.constant_(layer.attn.note_order_gate.bias, -2.0)

    # -- HF plumbing ----------------------------------------------------------------
    def _init_weights(self, module):
        std = self.config.init_std
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def get_input_embeddings(self):
        return self.embed.tok

    def set_input_embeddings(self, value):
        self.embed.tok = value

    def get_output_embeddings(self):
        return self.lm_head

    def _head_parts(self):
        """(output matrix, map applied to the final hidden state before it): ([V, H], identity) for the plain head,
        ([V, e] table, the projection) for the tied head, so the loss multiplies [.., e] by [V, e] (no [V, H] matrix)."""
        if isinstance(self.lm_head, TiedFactorizedHead):
            return self.lm_head.table, self.lm_head.project
        return self.lm_head.weight, (lambda x: x)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.gradient_checkpointing = False

    @property
    def global_kv_space(self) -> tuple[int, int]:
        """(kv_heads, head_dim) of the global read layer — the message/prefix format."""
        return self.config.num_kv_heads, self.config.head_dim

    @property
    def full_layer_indices(self) -> list[int]:
        """Layers currently attending with the unbounded `full` pattern (the global read in
        perceiver mode; every layer in dense mode)."""
        return [i for i, l in enumerate(self.layers) if l.attn.pattern == "full"]

    @contextmanager
    def reach_override(self, window: Optional[int]):
        """Eval-time reach ablation (E18 P3 instrument): for the duration of the block every
        `full` layer attends as `swa(window)` instead — the global read(s) in perceiver mode,
        every layer in dense mode. `window=None` is a no-op. Weights, tokens and the local stack
        are untouched, so a paired comparison against the unrestricted model isolates how much
        the loss at position p depends on *direct* access to keys further than `window` back.
        Positions p < window see exactly the same keys and therefore compute exactly the same
        loss — a built-in check for the probe. Yields the list of touched layer indices."""
        if window is None:
            yield []
            return
        if int(window) < 1:
            raise ValueError("reach_override window must be >= 1 or None")
        originals: list[tuple[int, str, int]] = []
        for i in self.full_layer_indices:
            attn = self.layers[i].attn
            originals.append((i, attn.pattern, attn.window))
            attn.pattern, attn.window = "swa", int(window)
        try:
            yield [i for i, _, _ in originals]
        finally:
            for i, pat, win in originals:
                self.layers[i].attn.pattern, self.layers[i].attn.window = pat, win

    @contextmanager
    def message_override(self, mode: Optional[str]):
        """E21 probe control for the message channel: `none` (receivers get no slots — the
        floor; sparse anchors still join if `message_global_anchors` is on — E27
        anchors-only), `swapped` (slots of the neighbouring batch row — a wrong
        message), `raw` (receivers read the uncompressed prefix K/V across the
        boundary — the ceiling), `real` / None (no-op). Local layers stay severed
        in every mode unless `message_keep_local_swa`, so the paired differences
        isolate the channel. Slots-only is `real` with `message_global_anchors=none`.
        """
        if mode in (None, "real"):
            yield
            return
        if mode not in ("none", "swapped", "raw"):
            raise ValueError(f"unknown message_override {mode!r}")
        prev = self._message_override
        self._message_override = mode
        try:
            yield
        finally:
            self._message_override = prev

    @contextmanager
    def open_override(self, mode: Optional[str]):
        """E33p eval switch for the exact read: `off` (no opened tokens: notes as gist + window; the LSA arm reads its
        sinks + window only), `gist_off` (opened tokens + window, the notes masked; the index still scores with κ),
        `on` / None (no-op). Combine with `message_override("none")` for the window only.
        E33t: `reuse` (a loop pass may re-open the notes earlier passes opened: the pass exclusion off)."""
        if mode in (None, "on"):
            yield
            return
        if mode not in ("off", "gist_off", "reuse"):
            raise ValueError(f"unknown open_override {mode!r}")
        prev = self._open_eval
        lsa = [l.attn for l in self.layers if getattr(l.attn, "lsa", None) is not None]
        prev_lsa = [a.lsa_off for a in lsa]
        self._open_eval = mode
        for a in lsa:
            a.lsa_off = mode == "off"
        try:
            yield
        finally:
            self._open_eval = prev
            for a, v in zip(lsa, prev_lsa):
                a.lsa_off = v

    @contextmanager
    def open_impl(self, impl: Optional[str]):
        """E33t stage C eval switch: `list` keeps each query's choice as a list and reads per query chunk
        (nn.exact_read.ChoiceList, `attend_list`): memory linear in the length, for 128k–1M; `table` / None: the
        [B, S, G] table (training, and the reference the list read is tested against)."""
        if impl in (None, "table"):
            yield
            return
        if impl != "list":
            raise ValueError(f"unknown open_impl {impl!r}")
        attns = [l.attn for l in self.layers]
        prev = [getattr(a, "open_impl", "table") for a in attns]
        for a in attns:
            a.open_impl = impl
        try:
            yield
        finally:
            for a, v in zip(attns, prev):
                a.open_impl = v

    def pop_train_stats(self) -> dict:
        """Scalars a read keeps about itself between two training logs (E39: the grouping's own numbers; E41: the
        next-word loss alone and the tree's auxiliary losses); the trainer merges them into its periodic log.
        {} for every other model."""
        out = {}
        acc = getattr(self, "_tree_acc", None)
        if acc is not None and float(acc[5]) > 0:
            n = float(acc[5])
            out.update({"tree/next_word_loss": float(acc[0]) / n, "tree/next_concept_coarse": float(acc[1]) / n,
                        "tree/next_concept_fine": float(acc[2]) / n, "tree/route": float(acc[3]) / n,
                        "tree/sum_distill": float(acc[4]) / n})
            acc.zero_()
        kacc = getattr(self, "_tree_kl_acc", None)
        if kacc is not None and float(kacc[1]) > 0:
            out["tree/kl_distill"] = float(kacc[0]) / float(kacc[1])
            kacc.zero_()
        gacc = getattr(self, "_tree_gap_acc", None)
        if gacc is not None and float(gacc[3]) > 0:  # tree_gap_weight: means over the weighted forwards
            out["tree/gap_mean"] = float(gacc[0]) / float(gacc[3])          # summaries-only loss - normal read's
            out["tree/gap_w_over_1.5"] = float(gacc[1]) / float(gacc[3])    # share of tokens weighted > 1.5 (raw)
            out["tree/gap_w_at_cap"] = float(gacc[2]) / float(gacc[3])      # share of tokens at the cap
            gacc.zero_()
        dacc = getattr(self, "_kd_acc", None)
        if dacc is not None and float(dacc[1]) > 0:  # kd_weight: mean KL to the teacher, mean exit (1 = first pass)
            out["kd/kl"] = float(dacc[0]) / float(dacc[1])
            out["kd/teacher_exit"] = float(dacc[2]) / float(dacc[1])
            dacc.zero_()
        aacc = getattr(self, "_tree_anchor_acc", None)
        if aacc is not None and float(aacc[1]) > 0:  # tree_anchor_kl: mean KL to the frozen start, anchored forwards
            out["tree/anchor_kl"] = float(aacc[0]) / float(aacc[1])
            aacc.zero_()
        for layer in self.layers:
            if getattr(layer.attn, "living", None) is not None:
                out.update(layer.attn.pop_living_stats())
        return out

    def _set_flow(self, rec) -> None:
        for layer in self.layers:
            layer.flow = rec
            layer.attn.flow = rec

    def _note_index(self, out: dict, msg: MessageCtx, S: int):
        """E33p: the per-forward note index (tied keys' assignment, and what opens) after the writer."""
        from nn.exact_read import NoteOpen, doc_starts, note_groups

        cfg = self.config
        geo = self.memory_writer.geometry(S)
        B = msg.doc.shape[0]
        n_w, K, W = geo.n_windows, geo.latents, geo.window
        if out.get("assign") is None:
            raise RuntimeError("lm_note_key='tied' needs the writer's competition assignment")
        A = out["assign"].float().mean(1).reshape(B, n_w, K, W)
        starts = torch.tensor(geo.starts, device=msg.doc.device, dtype=torch.long)
        page_tok = (starts[:, None] + torch.arange(W, device=msg.doc.device)[None]).clamp(max=S - 1)
        mode = str(cfg.lm_open)
        pick = msg.window_valid.bool() if msg.window_valid is not None else torch.ones(B, n_w, W, dtype=torch.bool,
                                                                                         device=A.device)
        labels = None
        if str(getattr(cfg, "lm_filing", "argmax")) == "balanced":  # E33t: balanced filing (κ uses the balanced Â)
            from nn.exact_read import balance_assign, file_capped

            A = balance_assign(A, pick, int(cfg.lm_filing_iters))
            labels = file_capped(A, pick, cap=int(cfg.lm_filing_cap))
        groups = None
        if mode != "none":
            groups = note_groups(A, pick, list(geo.starts), S=S, doc_start=doc_starts(msg.doc),
                                 slot_close=msg.slot_close, slot_doc=msg.slot_doc, mode=mode, labels=labels)
        if labels is not None and self.layers[cfg.global_layer_index].attn.flow is not None:
            self.layers[cfg.global_layer_index].attn.flow.filing(labels, pick, K)
        return NoteOpen(assign=A, page_tok=page_tok, groups=groups, mode=mode, k=int(cfg.lm_open_k),
                        cap=int(cfg.lm_open_cap), per_page=K, read=str(getattr(cfg, "lm_note_read", "gist")),
                        score=str(getattr(cfg, "lm_open_score", "sum_softmax")),
                        levels=int(getattr(cfg, "lm_open_levels", 1) or 1),
                        keep_pages=int(getattr(cfg, "lm_open_pages", 16)),
                        new_per_pass=bool(getattr(cfg, "lm_open_new_per_pass", False)), labels=labels, pick=pick)

    # -- E21 message geometry ---------------------------------------------------------
    @staticmethod
    def _doc_starts(doc: torch.Tensor) -> torch.Tensor:
        starts = torch.ones_like(doc, dtype=torch.bool)
        starts[:, 1:] = doc[:, 1:] != doc[:, :-1]
        return starts

    def _swp_slot_tensors(
        self,
        side: torch.Tensor,
        doc: torch.Tensor,
        pos: torch.Tensor,
        key_valid: Optional[torch.Tensor],
    ):
        """Window banks → slot_doc/side/pos, pool_valid [B,S] and window_valid [B,n_w,W].

        Each window pools only its own earliest side of one document (`window_pick`), computed
        per window. `pool_valid` (the union) is kept for diagnostics; the compressor uses
        `window_valid`, which closes the E30 leak where a straddling window pooled receiver
        tokens that were poolable only in a later, receiver-only window.
        """
        B, S = side.shape
        geo = swp_geometry(self.config, S)
        device = side.device
        n_w, W, K = geo.n_windows, geo.window, geo.bank_size
        tok_c, pick, slot_doc_w, slot_side_w, _has = window_pick(side, doc, key_valid, geo.starts, W)
        slot_doc = slot_doc_w.repeat_interleave(K, dim=1)
        slot_side = slot_side_w.repeat_interleave(K, dim=1)
        starts = torch.tensor(geo.starts, device=device, dtype=torch.long)
        page = max(W // max(K, 1), 1)
        qix = torch.arange(K, device=device)
        off = (qix + 1) * page - 1
        pos_idx = (starts[:, None] + off[None, :]).clamp(0, S - 1).reshape(-1)
        slot_pos = pos.index_select(1, pos_idx)
        pool_valid = torch.zeros(B, S, dtype=torch.bool, device=device)
        if bool(pick.any()):
            b_ix = torch.arange(B, device=device)[:, None, None].expand_as(pick)
            tok_exp = tok_c[None].expand(B, n_w, W)
            pool_valid[b_ix[pick], tok_exp[pick]] = True
        return slot_doc, slot_side, slot_pos, pool_valid, pick

    def _lm_slot_tensors(self, side, doc, pos, key_valid):
        """E31 geometry → slot_doc/side (per reader entry), a placeholder slot_pos (overwritten by
        the writer's expected positions) and slot_close [B, nb]: the row index of the last token
        each window wrote from (E31c closed read: readable by tokens at or after it)."""
        B, S = side.shape
        geo = lm_geometry(self.config, S)
        tok, pick, slot_doc_w, slot_side_w, _has = window_pick(side, doc, key_valid, geo.starts, geo.window)
        rep = geo.latents * geo.reader_tokens
        slot_doc = slot_doc_w.repeat_interleave(rep, dim=1)
        slot_side = slot_side_w.repeat_interleave(rep, dim=1)
        slot_pos = torch.zeros_like(slot_doc)
        last = torch.where(pick, tok[None].expand_as(pick), torch.full_like(pick, -1, dtype=torch.long)).amax(-1)
        slot_close = last.repeat_interleave(rep, dim=1)  # −1 only where the window wrote nothing (slot_doc −1)
        return slot_doc, slot_side, slot_pos, pick, slot_close

    def _message_context(
        self,
        input_ids: torch.Tensor,
        doc_ids: Optional[torch.Tensor],
        key_valid: Optional[torch.Tensor],
        pos: torch.Tensor,
        external: Optional[tuple] = None,
    ) -> Optional[MessageCtx]:
        """Build the boundary geometry, or None when nothing in the batch is a receiver."""
        cfg = self.config
        B, S = input_ids.shape
        dev = input_ids.device
        r = cfg.message_compress_ratio
        self._last_message_ctx = None
        doc = doc_ids.clone() if doc_ids is not None else torch.zeros(B, S, dtype=torch.long, device=dev)
        if key_valid is not None:
            doc = doc.masked_fill(~key_valid.bool(), -1)
        if external is not None:
            k_bar, v_bar, slot_pos = external
            nb = k_bar.shape[1]
            side = torch.ones(B, S, dtype=torch.long, device=dev)
            return MessageCtx(
                side=side, doc=doc, local_doc_ids=doc,
                slot_doc=torch.zeros(B, nb, dtype=torch.long, device=dev),
                slot_side=torch.zeros(B, nb, dtype=torch.long, device=dev),
                slot_pos=slot_pos.to(dev).expand(B, nb) if slot_pos.dim() == 1 else slot_pos.to(dev),
                n_sides=2, override=self._message_override, external=(k_bar, v_bar),
                ratio=r, inplace=cfg.message_slots_inplace,
                inplace_raw_kv=cfg.message_inplace_raw_kv,
                extra_slot_attends=int(getattr(cfg, "message_extra_slot_attends", 0) or 0),
                update_slot_kv=bool(getattr(cfg, "message_update_slot_kv", False)),
                anchor=torch.zeros(B, S, dtype=torch.bool, device=dev),
                anchor_mode="none",
                raw_window=int(getattr(cfg, "message_raw_window", 0) or 0),
            )
        closed = str(getattr(cfg, "lm_read", "exclusive")) == "closed"
        if cfg.message_boundary_token_id >= 0:
            is_b = input_ids == cfg.message_boundary_token_id
        else:
            is_b = torch.zeros_like(input_ids, dtype=torch.bool)
        if not closed and not bool(is_b.any()):
            return None
        starts = self._doc_starts(doc)
        cum = is_b.long().cumsum(dim=1)
        base = torch.cummax(torch.where(starts, cum - is_b.long(), torch.zeros_like(cum)), dim=1).values
        side = cum - base
        K = int(side.max().item()) + 1
        if K > TAG_SIDES:
            raise ValueError(f"{K} sides in one document; the (doc, side) mask tag holds at most {TAG_SIDES}")
        if getattr(cfg, "message_keep_local_swa", False):
            local = doc
        else:
            local = torch.where(doc < 0, doc, doc * K + side)
        window_valid = None
        slot_close = None
        write = str(getattr(cfg, "message_write", "block_mean") or "block_mean")
        if write == "sw_perceiver":
            slot_doc, slot_side, slot_pos, pool_valid, window_valid = self._swp_slot_tensors(
                side, doc, pos, key_valid
            )
            slot_pos_lo = None
            if str(getattr(cfg, "swp_slot_pos", "page")) in ("boundary", "scaled", "mixed"):
                from nn.latent_memory import _boundary_pos, scaled_slot_pos

                bnd = _boundary_pos(side, doc, pos, slot_doc, fallback=slot_pos)
                ref = int(getattr(cfg, "slot_pos_ref", 2048))
                if cfg.swp_slot_pos == "mixed":
                    slot_pos, slot_pos_lo = bnd, scaled_slot_pos(slot_pos, bnd, ref)
                else:
                    slot_pos = bnd if cfg.swp_slot_pos == "boundary" else scaled_slot_pos(slot_pos, bnd, ref)
        elif write == "latent_memory":
            slot_doc, slot_side, slot_pos, window_valid, slot_close = self._lm_slot_tensors(side, doc, pos, key_valid)
            pool_valid = None
        else:
            nb = -(-S // r)
            pad = nb * r - S
            docp = F.pad(doc, (0, pad), value=-1).view(B, nb, r)
            sidep = F.pad(side, (0, pad), value=-1).view(B, nb, r)
            homog = (docp == docp[..., :1]).all(dim=2) & (sidep == sidep[..., :1]).all(dim=2) & (docp[..., 0] >= 0)
            slot_doc = torch.where(homog, docp[..., 0], torch.full_like(docp[..., 0], -1))
            slot_side = torch.where(homog, sidep[..., 0], torch.zeros_like(sidep[..., 0]))
            end_idx = (torch.arange(nb, device=dev) * r + (r - 1)).clamp(max=S - 1)
            slot_pos = pos[:, end_idx]
            pool_valid = None
            if cfg.message_pool_remainder:
                first_doc, first_side = docp[..., 0], sidep[..., 0]
                same = (
                    (docp == first_doc[..., None])
                    & (sidep == first_side[..., None])
                    & (first_doc[..., None] >= 0)
                )
                live = same.any(dim=2)
                slot_doc = torch.where(live, first_doc, torch.full_like(first_doc, -1))
                slot_side = torch.where(live, first_side.clamp(min=0), torch.zeros_like(first_side))
                pool_ok = same & live[..., None]
                pool_valid = pool_ok.reshape(B, nb * r)[:, :S]
                idx = torch.arange(r, device=dev)
                last = (same.to(torch.long) * (idx + 1)).amax(dim=2).clamp(min=1) - 1
                end_abs = (torch.arange(nb, device=dev) * r + last).clamp(max=S - 1)
                slot_pos = pos.gather(1, end_abs)
            stride = int(getattr(cfg, "message_pack_stride", 0) or 0)
            if stride > 0 and not bool(getattr(cfg, "message_pool_remainder", False)):
                # QUERY-aligned leftover: sender tokens in [0, P % stride) do not fill a
                # complete pack ending at QUERY. r=1 identity would keep them; drop them
                # from exclusive slots unless remainder-on (keep as identity slots).
                is_q = torch.zeros(B, S, dtype=torch.bool, device=dev)
                is_q[:, 0] = side[:, 0] >= 1
                is_q[:, 1:] = (side[:, 1:] >= 1) & (side[:, :-1] == 0)
                qpos = is_q.to(torch.long).argmax(dim=1)
                leftover = torch.where(is_q.any(dim=1), qpos % stride, torch.zeros_like(qpos))
                tok = torch.arange(S, device=dev)[None, :]
                drop_tok = (tok < leftover[:, None]) & (side == 0) & (doc >= 0)
                drop_slot = F.pad(drop_tok, (0, pad), value=False).view(B, nb, r).all(dim=2)
                slot_doc = torch.where(drop_slot, torch.full_like(slot_doc, -1), slot_doc)
        anchor_mode = str(getattr(cfg, "message_global_anchors", "none") or "none")
        token_ids = tuple(int(x) for x in (getattr(cfg, "message_anchor_token_ids", ()) or ()))
        window = int(getattr(cfg, "message_anchor_window", MESSAGE_QUERY_NBHD_DEFAULT) or 0)
        key_len = int(getattr(cfg, "message_anchor_key_len", 0) or 0)
        anchor = build_message_anchors(
            input_ids, side, doc, mode=anchor_mode, token_ids=token_ids, window=window,
            key_len=key_len,
        )
        ctx = MessageCtx(side=side, doc=doc, local_doc_ids=local, slot_doc=slot_doc, slot_side=slot_side,
                          slot_pos=slot_pos, n_sides=K, override=self._message_override,
                          slot_pos_lo=slot_pos_lo if write == "sw_perceiver" else None,
                          pool_valid=pool_valid, ratio=r, inplace=cfg.message_slots_inplace,
                          inplace_raw_kv=cfg.message_inplace_raw_kv,
                          extra_slot_attends=int(getattr(cfg, "message_extra_slot_attends", 0) or 0),
                          update_slot_kv=bool(getattr(cfg, "message_update_slot_kv", False)),
                          anchor=anchor, anchor_mode=anchor_mode, window_valid=window_valid,
                          raw_window=int(getattr(cfg, "message_raw_window", 0) or 0),
                          read_rule="closed" if closed else "exclusive", slot_close=slot_close,
                          slot_nope=write == "latent_memory" and str(getattr(cfg, "lm_slot_pos", "read")) == "reader",
                          note_topk=int(getattr(cfg, "lm_read_topk", 0) or 0) if closed else 0,
                          open_eval=self._open_eval)
        self._last_message_ctx = ctx
        return ctx

    # -- helpers ----------------------------------------------------------------------
    @staticmethod
    def _positions(S: int, B: int, doc_ids: Optional[torch.Tensor], device) -> torch.Tensor:
        if doc_ids is None:
            return torch.arange(S, device=device)[None].expand(B, S)
        # position within document: reset at every doc boundary
        starts = torch.ones_like(doc_ids, dtype=torch.bool)
        starts[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
        idx = torch.arange(S, device=device)[None].expand(B, S)
        start_idx = torch.where(starts, idx, torch.zeros_like(idx))
        start_idx = torch.cummax(start_idx, dim=1).values
        return idx - start_idx

    def _pad_inputs(self, input_ids, attention_mask, labels, doc_ids):
        m = self.config.attn_pad_multiple
        S = input_ids.shape[1]
        if m <= 1 or S % m == 0:
            return input_ids, attention_mask, labels, doc_ids, S
        pad = m - (S % m)
        pid = self.config.pad_token_id
        input_ids = F.pad(input_ids, (0, pad), value=pid)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
            attention_mask[:, S:] = 0
        else:
            attention_mask = F.pad(attention_mask, (0, pad), value=0)
        if labels is not None:
            labels = F.pad(labels, (0, pad), value=-100)
        if doc_ids is not None:
            doc_ids = F.pad(doc_ids, (0, pad), value=-1)
        return input_ids, attention_mask, labels, doc_ids, S

    @staticmethod
    def _needs_key_mask(attention_mask: Optional[torch.Tensor], causal: bool) -> bool:
        """Right-padded batches need no key mask under causal attention: a valid query at
        position t only sees keys <= t, and every pad key sits after the last valid query.
        Pad query rows are garbage but their labels are -100. Left/interior padding or
        bidirectional blocks still need the explicit mask."""
        if attention_mask is None or bool(attention_mask.all()):
            return False
        if not causal:
            return True
        m = attention_mask.to(torch.int64)
        right_padded = bool((m.cumprod(dim=1) == m).all())
        return not right_padded

    def compile_regions(self) -> int:
        """E42 (2026-12-19): torch.compile, in place, of the small modules every layer pass repeats - the
        feed-forward (SwiGLU) and the RMS norms - so their elementwise work fuses into a few kernels. The 0.5B on
        H100s spent most of a step in such memory-bound work (142k tokens/s on eight cards, about 7 % of their bf16
        peak). The whole-model compile aborts inside dynamo on these models (CHANGELOG 2026-11-14). State-dict keys
        are unchanged (Module.compile). Training only: evaluation's many row lengths would recompile. Returns the
        number of modules compiled."""
        n = 0
        for mod in self.modules():
            if isinstance(mod, (SwiGLU, nn.RMSNorm)):
                mod.compile()
                n += 1
        return n

    def compile_blocks(self, include_global: bool = False) -> int:
        """E42 (2026-12-20): torch.compile, in place, of each whole local layer (attention with its flex block masks,
        the norms, the feed-forward, the skips), static shapes. One graph per layer instead of the hundreds of small
        kernels an eager layer launches: on an H100 the 0.5B's step was ~60 % elementwise kernels and launch-bound
        (CPU time 2.0 s against 1.3 s of GPU time a step). The reading layer (the tree read, data-dependent picks)
        stays eager unless include_global. State-dict keys are unchanged (Module.compile). Training only. Returns
        the number of layers compiled."""
        n = 0
        for layer in self.layers:
            if layer.attn.pattern == "full" and not include_global:
                continue
            layer.compile(dynamic=False)
            n += 1
        return n

    def _think_rounds(self) -> int:
        """E42: passes of the thinking loop for this forward. Training: think_loop_rounds ("fixed") or a draw from
        U{1..rounds} seeded by the forward count ("uniform": the same on every card, as the tree read's per-step
        draw); evaluation: `_think_rounds_override`, else think_loop_eval_rounds, else think_loop_rounds."""
        cfg = self.config
        R = int(getattr(cfg, "think_loop_rounds", 1) or 1)
        if self._think_rounds_override is not None:
            return max(1, int(self._think_rounds_override))
        if not self.training:
            return max(1, int(getattr(cfg, "think_loop_eval_rounds", 0) or 0) or R)
        if str(getattr(cfg, "think_loop_draw", "fixed")) == "uniform" and R > 1:
            import random

            return random.Random(1_000_003 * int(self._think_step) + 42).randint(1, R)
        return R

    def _run_layers(self, input_ids, attention_mask, doc_ids, cu_seqlens, capture_input_of: Optional[int] = None,
                    message_kv: Optional[tuple] = None, position_offset: int = 0,
                    prefix_embeds: Optional[torch.Tensor] = None, cut_ids: Optional[torch.Tensor] = None,
                    second_pass: bool = False):
        """`second_pass` (E41 _tree_kl_loss's student pass): a second run of the same rows inside one training step.
        It leaves the once-per-forward bookkeeping alone (the tree read's step count and its store of outputs for
        the recomputation, the reasoner's codebook update): the first pass's layers are recomputed in the backward
        after this one ran, and a changed step count redraws their read (2026-11-29: a bounded read of 512
        recomputed as 105 under gradient checkpointing)."""
        cfg = self.config
        B, S = input_ids.shape
        for layer in self.layers:  # E39: the grouping is built by the first reading-layer call of each forward
            if getattr(layer.attn, "living", None) is not None:
                layer.attn._living_index = None
        self._tree_aux = []  # E41: the reading layer's auxiliary losses, one [3] per loop pass
        if self.think_span is not None and self.training and not second_pass:
            self._think_step += 1  # E42: once per forward, the thinking loop's draw (a recomputation does not pass here)
        for layer in self.layers:
            if second_pass:
                break
            if getattr(layer.attn, "tree", None) is not None and self.training:
                layer.attn._tree_step += 1  # once per forward (a checkpoint recomputation does not pass here)
                layer.attn._tree_progress = getattr(self, "_train_progress", None)
                layer.attn._sparse_seen = {}
                layer.attn._tree_cut_rows = None
            if getattr(layer.attn, "tree_reasoner", None) is not None:
                layer.attn._tree_aux, layer.attn._tree_plan = None, None
                layer.attn.tree_reasoner.begin_forward(self.training)
        key_valid = None
        if self._needs_key_mask(attention_mask, cfg.block_attention_mode == "causal"):
            key_valid = attention_mask.bool()
        pos0 = self._positions(S, B, doc_ids, input_ids.device)
        pos = pos0 + int(position_offset) if position_offset else pos0
        msg = None
        local_doc = doc_ids
        cut = cut_ids is not None and bool(cut_ids.any())
        if cut:  # E37c: the local layers stop at every cut; layers with the full pattern keep the document ids
            cfg.check_cuts()
            base = doc_ids if doc_ids is not None else torch.zeros_like(input_ids)
            local_doc = cut_sides(base, cut_ids.to(input_ids.device))
        if cfg.message_enabled:
            msg = self._message_context(input_ids, doc_ids, key_valid, pos, external=message_kv)
            if msg is not None:
                local_doc = msg.local_doc_ids
        x0 = self.embed(input_ids, local_doc)
        if prefix_embeds is not None:  # E35: the message vectors replace the placeholder embeddings
            P = prefix_embeds.shape[1]
            x0 = torch.cat([prefix_embeds.to(x0.dtype), x0[:, P:]], 1)
        if self.memory_writer is not None:
            if msg is not None and msg.external is None:
                if self._notes_override is not None:  # notes-budget exam: another forward's notebook
                    k_o, v_o, sp_o = self._notes_override
                    if self._notes_external:  # agent B: a notebook written elsewhere, all of it before this row
                        nb_o = k_o.shape[1]
                        d0 = msg.doc.clamp(min=0).amax(dim=1, keepdim=True)
                        msg.slot_doc = d0.expand(B, nb_o).contiguous()
                        msg.slot_side = torch.zeros_like(msg.slot_doc)
                        msg.slot_close = torch.zeros_like(msg.slot_doc)  # closed before the row's first token
                    elif k_o.shape[1] != msg.n_slots:
                        raise ValueError(f"notes override has {k_o.shape[1]} notes, this row's geometry {msg.n_slots}")
                    msg.slots, msg.slot_pos = (k_o, v_o), sp_o
                else:
                    out = self.memory_writer(
                        self._writer_input(input_ids, msg.local_doc_ids), msg.side, msg.doc, key_valid, pos,
                        cfg.rope_theta,
                    )
                    msg.slots = (out["k"], out["v"])
                    msg.slot_pos = out["slot_pos"]
                    if self.layers[0].flow is not None and out.get("assign") is not None:
                        geo_f = self.memory_writer.geometry(S)
                        self.layers[0].flow.writer_assign(
                            out["assign"].float().mean(1).reshape(B, geo_f.n_windows, geo_f.latents, geo_f.window),
                            msg.window_valid)
                    if self.note_readback is not None and self.training:
                        self._readback_inputs = (out["v"], out["slot_pos"], msg.slot_doc)
                if self._note_capture is not None or self._notes_override is not None:
                    self._last_notes = (msg.slots[0], msg.slots[1], msg.slot_pos)
                if self._note_capture is not None:  # requests score A's whole notebook, hidden notes included
                    self._note_capture["slot_close_all"] = msg.slot_close
                if self._note_keep is not None:  # a hidden note's window never closes for anyone
                    msg.slot_close = msg.slot_close.masked_fill(~self._note_keep.to(msg.slot_close.device), -1)
                msg.capture = self._note_capture
                if str(getattr(cfg, "lm_note_key", "writer")) == "tied":
                    if self._notes_override is not None:
                        raise NotImplementedError("tied note keys (E33p) need this row's own writer pass")
                    msg.index = self._note_index(out, msg, S)
                    if self.training and float(getattr(cfg, "lm_index_loss", 0.0) or 0.0) > 0:
                        msg.index_losses = []  # E33t: filled by the reading layer, one term per pass
            else:
                x0 = x0 + self.memory_writer.participation().to(x0.dtype)  # DDP: no QUERY in batch
        if (msg is not None and msg.external is None and self.training and self._read_targets is not None
                and self.memory_writer is not None and float(getattr(cfg, "message_loop_read_aux", 0.0) or 0.0) > 0):
            geo = self.memory_writer.geometry(S)
            msg.read_targets = self._read_targets.to(input_ids.device)
            msg.read_round, msg.read_losses = 1, []
            msg.page_starts = torch.tensor(geo.starts, device=input_ids.device, dtype=torch.long)
            msg.page_window, msg.notes_per_page = geo.window, geo.latents * geo.reader_tokens
            msg.read_target = str(getattr(cfg, "message_loop_read_target", "page") or "page")
        cos, sin = rope_cos_sin(pos, cfg.head_dim, cfg.rope_theta, x0.dtype)
        x = x0
        n = len(self.layers)
        n_skip = n // 2
        skips: list[torch.Tensor] = []
        block_masks: Optional[dict] = {} if cfg.attn_backend == "flex" else None
        sink_pos = None
        if cfg.swa_sink and local_doc is not None:
            local_pos = pos0 if local_doc is doc_ids else self._positions(S, B, local_doc, input_ids.device)
            sink_pos = (torch.arange(S, device=input_ids.device)[None].expand(B, S) - local_pos)
        dstate = None
        if self.depth_mix is not None:  # E40: the stream state entering every run, for the depth mixes
            if capture_input_of is not None or self._collect_loop_states or self._collect_name_states:
                raise NotImplementedError("E40 depth mixes: no input capture or loop-exit states")
            from nn.depth_mix import DepthState

            dstate = DepthState(self.depth_mix)

        def run_layer(i, x, skips):
            layer = self.layers[i]
            skip = skips.pop() if (i >= n - n_skip and skips) else None
            depth_kw = {}
            if dstate is not None:
                rt = dstate.start(x)
                if self.depth_mix.schedule[rt] != i:
                    raise RuntimeError(f"E40 depth mixes: run {rt} is layer {i}, the schedule says "
                                       f"{self.depth_mix.schedule[rt]}")
                if self.depth_mix.mixed(rt):
                    # computed inside the block (recomputed under gradient checkpointing, never stored): the states
                    # it reads are the inputs of earlier runs, which the forward keeps anyway
                    states = list(dstate.states)
                    depth_kw["depth"] = partial(self.depth_mix.inputs, states, rt)
            is_global = layer.attn.pattern == "full" and (
                layer.attn.compressor is not None or self.memory_writer is not None
            )
            kwargs = dict(ids=input_ids, cos=cos, sin=sin, key_valid=key_valid,
                          doc_ids=(doc_ids if (is_global or (cut and layer.attn.pattern == "full")) else local_doc),
                          cu_seqlens=cu_seqlens, block_masks=block_masks, sink_pos=sink_pos, pos=pos,
                          message=(msg if is_global else None), rope_theta=cfg.rope_theta, **depth_kw)
            lt = getattr(layer.attn, "tree", None) or {}
            tree_aux = self.training and (
                (getattr(layer.attn, "tree_reasoner", None) is not None
                 and (lt.get("next_concept", 0) > 0 or lt.get("route_loss", 0) > 0))
                or float(lt.get("sum_distill", 0.0) or 0.0) > 0)
            if tree_aux:  # E41: the read's auxiliary losses leave the block as a second output
                fn = partial(_call_block_aux, layer, **kwargs)
                if getattr(layer.attn, "tree_carry_store", None) is not None:
                    fn = _replay_attrs(fn, layer.attn, ("tree_pass",))
                if self.gradient_checkpointing:
                    x, aux = torch_checkpoint(fn, x, x0, skip, use_reentrant=False)
                else:
                    x, aux = fn(x, x0, skip)
                self._tree_aux.append(aux)
            elif self.gradient_checkpointing and i not in self.ckpt_skip_layers and (
                    self.training or (self.checkpoint_in_eval and torch.is_grad_enabled())):
                fn = partial(_call_block, layer, **kwargs)
                if kwargs["message"] is not None:
                    fn = _replay_message_state(fn, kwargs["message"])
                if getattr(layer.attn, "tree_carry_store", None) is not None:
                    fn = _replay_attrs(fn, layer.attn, ("tree_pass",))
                if getattr(layer.attn, "stream", None) is not None:
                    fn = _replay_stream(fn, layer.attn)
                x = torch_checkpoint(fn, x, x0, skip, use_reentrant=False)
            else:
                x = layer(x, x0, skip, **kwargs)
            if self.training and torch.is_grad_enabled():
                _memlog(f"layer {i} done")
            if layer.flow is not None:
                layer.flow.residual(i, x)
            if i < n_skip:
                skips.append(x)
            return x

        think_T = self._think_rounds() if self.think_span is not None else 1
        self._think_last = think_T if self.think_span is not None else None

        def run_tail(x, skips, start):
            """Layers [start, n) with the E42 thinking loop over [a, b) when it is on."""
            span = self.think_span
            if span is None or not (start <= span[0]):
                for i in range(start, n):
                    x = run_layer(i, x, skips)
                return x
            a, b = span
            for i in range(start, a):
                x = run_layer(i, x, skips)
            xin, s0, s = x, list(skips), skips
            for t in range(think_T):
                x = x + self.think_emb[min(t, self.think_emb.shape[0] - 1)].to(x.dtype)
                if t:
                    x = x + self.think_gate.to(x.dtype) * xin
                s = list(s0)
                for i in range(a, b):
                    x = run_layer(i, x, s)
            if think_T == 1 and self.training and torch.is_grad_enabled():
                x = x + 0.0 * self.think_gate.sum().to(x.dtype)  # DDP: the gate is in every step's graph
            for i in range(b, n):
                x = run_layer(i, x, s)
            return x

        self._loop_states = None
        if second_pass and getattr(self, "_tree_carry_stores", None):
            raise NotImplementedError("the tree carry with a second pass in one step (tree_kl_distill): the second "
                                      "pass would empty the first pass's store before its recomputation")
        for store in getattr(self, "_tree_carry_stores", None) or ():  # set_tree_carry: one forward's passes only
            store.clear()
        R = int(self._loop_rounds_override or self.loop_rounds)
        if self.loop_emb is not None and capture_input_of is None:
            # E33a: prelude (once) → core = [global read + span layers] × R (tied) → coda (once).
            gi = cfg.global_layer_index
            core = range(gi, gi + 1 + cfg.message_loop_span)
            for i in range(gi):
                x = run_layer(i, x, skips)
            prelude, skips0 = x, list(skips)
            ctrl, cst = self.loop_control, None
            if ctrl is not None:  # E33c: the words the control reads, and their documents (−1 = padding)
                cdoc = local_doc
                if key_valid is not None:
                    cdoc = (key_valid.long() - 1) if cdoc is None else cdoc.masked_fill(~key_valid, -1)
                words = prelude if cfg.message_loop_control_words == "prelude" else x0
                cst = ctrl.start(words, prelude, cdoc)
            states = []
            for r in range(R):
                if msg is not None:
                    msg.read_round = r + 1
                x = x + self.loop_emb[min(r, self.loop_emb.shape[0] - 1)].to(x.dtype)
                if r and self.loop_gate is not None:
                    x = x + self.loop_gate.to(x.dtype) * prelude
                u = ctrl.step(cst, self._control_capture).to(x.dtype) if cst is not None else None
                if u is not None:
                    x = x + u
                s = list(skips0)
                for i in core:  # E42 trained carry: the pass this call belongs to (replayed under checkpointing)
                    if getattr(self.layers[i].attn, "tree", None) is not None:
                        self.layers[i].attn.tree_pass = r
                if self.layers[gi].flow is not None:
                    self.layers[gi].flow.round = r
                for i in core:
                    x = run_layer(i, x, s)
                if self.layers[gi].flow is not None:
                    self.layers[gi].flow.round = None
                if u is not None:
                    x = x - u  # round r's instruction is its own; the next round gets the next one
                if not (self._collect_name_states or self._collect_loop_states):
                    states = []  # only the last pass is used: 1M-token evals keep one copy, not one per pass
                states.append((x, s))
                if r < R - 1 and (self.loop_feedback_gate is not None or self._name_lens_losses is not None):
                    x = self._loop_lens(x, r, input_ids)
            if self._collect_name_states:
                self._loop_core_states = [xs for xs, _ in states]
            if self._collect_loop_states:  # exits: each earlier loop's state through the answer layer
                exits = []
                for xr, sr in states[:-1]:
                    exits.append(run_tail(xr, list(sr), core.stop))
                self._loop_states = exits
            skips = states[-1][1]
            return run_tail(x, skips, core.stop)
        if self.think_span is not None and capture_input_of is None:
            return run_tail(x, skips, 0)
        if self.think_span is not None and capture_input_of >= self.think_span[0]:
            raise NotImplementedError("E42 thinking loop: no input capture at or above the loop")
        for i, layer in enumerate(self.layers):
            if capture_input_of is not None and i == capture_input_of:
                skip = skips.pop() if (i >= n - n_skip and skips) else None
                return layer.mix(x, x0, skip)
            x = run_layer(i, x, skips)
        return x

    @torch.no_grad()
    def write_notes(self, input_ids: torch.Tensor, chunk_pages: int = 0) -> tuple:
        """Agent A: one document's notes (k̄, v̄, slot_pos) from the writer alone — the notebook the global read would
        see for this row (one unpadded document, [1, S]). The writer reads page text only, so nothing of the main stack
        runs. `chunk_pages` > 0: that many pages per pass (chunks cut at page starts, overlapping by window − stride),
        the same notes as one pass, bounded memory (1M tokens)."""
        if self.memory_writer is None:
            raise RuntimeError("write_notes needs a latent-memory model")
        cfg = self.config
        if str(getattr(cfg, "lm_note_key", "writer")) == "tied":
            raise NotImplementedError("tied note keys (E33p) are the reading layer's own keys: no stand-alone notebook")
        B, S = input_ids.shape
        W, st = int(cfg.lm_window), int(cfg.lm_stride)

        def span(ids, off):
            side = torch.zeros_like(ids)
            pos = torch.arange(ids.shape[1], device=ids.device)[None].expand(B, -1) + off
            msg = self._message_context(ids, None, None, pos)
            out = self.memory_writer(self._writer_input(ids, msg.local_doc_ids), msg.side, msg.doc, None, pos,
                                     cfg.rope_theta)
            return out["k"], out["v"], out["slot_pos"]

        if not chunk_pages or B != 1 or S <= 2 * chunk_pages * st:
            return span(input_ids, 0)
        T, parts, s0 = chunk_pages * st, [], 0
        while True:
            end = min(S, s0 + T + (W - st))
            if S - end < W + st:  # the last chunk absorbs a short tail (keeps the page geometry)
                end = S
            # a full chunk holds exactly `chunk_pages` windows, at the document's own page starts
            parts.append(span(input_ids[:, s0:end], s0))
            if end == S:
                break
            s0 += T
        return tuple(torch.cat([p[i] for p in parts], 1) for i in range(3))

    # -- forward ----------------------------------------------------------------------
    def hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        doc_ids: Optional[torch.Tensor] = None,
        cut_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Final-norm hidden states [B, S, d] without materialising logits. `cut_ids` [B, S] bool: E37c cut row.

        Probes that only need argmax at a few positions (passkey, copy) project
        `hidden_states(...)[:, positions]` with `lm_head.weight` themselves: full logits at
        S=32k are 16 GB in fp32 (S × V), the hidden states are 50 MB.
        """
        input_ids, attention_mask, _, doc_ids, S_orig = self._pad_inputs(
            input_ids, attention_mask, None, doc_ids
        )
        x = self._run_layers(input_ids, attention_mask, doc_ids, None, cut_ids=self._pad_cuts(cut_ids, input_ids))
        return self.final_norm(x)[:, :S_orig]

    @torch.no_grad()
    def hidden_states_streamed(self, input_ids: torch.Tensor, *, window: int = 65536, overlap: int = 8192,
                               keep_last: int = 0, doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """E41: `hidden_states` of a row too long for one forward, read window by window (evaluation).

        One forward keeps every layer's states of the whole row (about 33 GB at 1M tokens for the 150M model). Only
        the reading layer looks further back than a few thousand tokens, and what it needs of the past is its keys
        and values (64 numbers each per token and loop pass). So the row is read in windows of `window` tokens, each
        starting `overlap` tokens before the previous one's end: the local layers see the overlap as left context,
        the reading layer reads the whole row so far through the top-down tree read (the keys and values of earlier
        windows are kept; the concepts and the tree are rebuilt from them at every window).

        The states of the positions past the overlap equal the single forward's as far as the local layers' reach
        is inside the overlap (each local layer looks at most two of its blocks back). Needs a tree read with a
        bound by descent (`tree_follow` > 0, `tree_route` descent), no reasoner and no wide summaries. `window` and
        `overlap` are multiples of the concept block. Returns the states of the last `keep_last` positions [B, n, d]
        (0: of every position)."""
        att = self.layers[self.config.global_layer_index].attn
        if att.tree is None or att.tree_reasoner is not None or att.tree_writer is not None:
            raise NotImplementedError("streamed reading: a tree read without a reasoner or wide summaries")
        blk = int(att.concept["block"])
        if window % blk or overlap % blk or not 0 <= overlap < window:
            raise ValueError(f"window and overlap must be multiples of {blk}, overlap below window")
        B, S = input_ids.shape
        doc = doc_ids if doc_ids is not None else torch.zeros_like(input_ids)
        att.stream = {"overlap": int(overlap), "pass": 0, "mem": [], "doc": None, "len": 0, "doc_new": None}
        outs = []
        try:
            a = 0
            while a < S:
                lo = max(0, a - overlap)
                b = min(S, lo + window)
                h = self.hidden_states(input_ids[:, lo:b], doc_ids=doc[:, lo:b])[:, a - lo:]
                if keep_last:
                    outs = [torch.cat(outs + [h], 1)[:, -keep_last:]]
                else:
                    outs.append(h)
                st = att.stream
                st["doc"], st["len"], st["pass"] = st["doc_new"][:, :b], b, 0
                st["mem"] = [(km[:, :b], vm[:, :b]) for km, vm in st["mem"]]              # without a padded tail
                a = b
        finally:
            att.stream = None
        return torch.cat(outs, 1)

    @staticmethod
    def _pad_cuts(cut_ids: Optional[torch.Tensor], input_ids: torch.Tensor) -> Optional[torch.Tensor]:
        """The cuts of a row after `_pad_inputs` padded it on the right (no cut in the padding)."""
        if cut_ids is None or cut_ids.shape[1] == input_ids.shape[1]:
            return cut_ids
        return F.pad(cut_ids.bool(), (0, input_ids.shape[1] - cut_ids.shape[1]), value=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        doc_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        return_per_token_loss: bool = False,
        return_logits: bool = False,
        message_kv: Optional[tuple] = None,
        position_offset: int = 0,
        prefix_embeds: Optional[torch.Tensor] = None,
        read_targets: Optional[torch.Tensor] = None,
        ce_norm: Optional[torch.Tensor] = None,
        cut_ids: Optional[torch.Tensor] = None,
    ):
        # `cut_ids` [B, S] bool (E37c): True where a new side starts. Given: that row is cut (tests, exams). None in
        # training with `par_cut_gap_max > 0`: cuts are drawn here, per row. None otherwise: no cuts.
        # NOTE: no **kwargs here on purpose. HF Trainer treats any VAR_KEYWORD forward as a
        # model that normalizes its own loss by num_items_in_batch and then skips the division
        # by gradient_accumulation_steps (loss and grad-clip off by accum×). This forward
        # returns a per-microbatch mean; the Trainer must do the accumulation scaling.
        #
        # `ce_norm` (E37 SFT, the trainer's --loss_step_token_mean): divide the next-token CE SUM by this
        # instead of this micro-batch's own target count. PerceiverDenoiseTrainer passes the optimizer
        # step's target count / (accumulation steps x processes), so after the Trainer's division by
        # the accumulation steps and DDP's mean over processes the CE is the step's token mean, as
        # torchtitan computes it. z-loss and every auxiliary term keep their per-micro-batch weighting.
        # None: exactly the per-micro-batch mean (trunk, decay, every earlier run).
        #
        # `message_kv=(k̄, v̄, slot_pos)` + `position_offset=P` is the E21 receiver-only forward:
        # `input_ids` are the tokens from the boundary on, and the prefix is present only as the
        # given slots (what `prefix_kv(..., as_message=True)` returns).
        cfg = self.config
        round_tgt = getattr(self, "_round_targets", None)
        self._round_targets = None
        # text multi-hop (2026-10-17): per-question read targets from the collator, used in training only
        self._read_targets = read_targets if self.training else None
        # E33q: hop-naming losses collected by the loop rounds (training with read targets only)
        self._name_lens_losses = ([] if (self.training and read_targets is not None and labels is not None
                                         and float(getattr(cfg, "message_loop_name_lens", 0.0) or 0.0) > 0
                                         and self.loop_emb is not None) else None)
        # Text (closed read): the exit aux is a training signal only, so eval loss stays the plain
        # next-token CE that every text-checks arm is compared on. Exam mode (exclusive) unchanged.
        self._collect_loop_states = bool(
            labels is not None and self.loop_emb is not None and cfg.message_loop_exit_aux > 0
            and not return_per_token_loss and int(self._loop_rounds_override or self.loop_rounds) > 1
            and (self.training or getattr(cfg, "lm_read", "exclusive") != "closed")
        )
        self._collect_name_states = bool(
            labels is not None and self.loop_name_head is not None and not return_per_token_loss
            and int(self._loop_rounds_override or self.loop_rounds) > 1
        )
        self._loop_core_states = None
        looped = [b for b in self.layers if getattr(b, "read_rounds", 1) > 1]
        for b in looped:
            b._collect_rounds = round_tgt is not None
        if message_kv is not None and not cfg.message_enabled:
            raise RuntimeError("message_kv needs message_boundary_token_id >= 0")
        # E35 receiver: `prefix_embeds` [B, P, d] are read as the first P input positions (Cramming-style message
        # vectors, seen by every layer); they get no target and no output logits.
        P = 0
        if prefix_embeds is not None:
            if cfg.message_enabled:
                raise RuntimeError("prefix_embeds is for a model without the E21 message boundary")
            B0, P = input_ids.shape[0], prefix_embeds.shape[1]
            input_ids = torch.cat([input_ids.new_full((B0, P), cfg.pad_token_id), input_ids], 1)
            if attention_mask is not None:
                attention_mask = torch.cat([attention_mask.new_ones((B0, P)), attention_mask], 1)
            if labels is not None:
                labels = torch.cat([labels.new_full((B0, P), -100), labels], 1)
            if doc_ids is not None:
                doc_ids = torch.cat([doc_ids[:, :1].expand(B0, P), doc_ids], 1)
        if (self.training and float(getattr(cfg, "tree_anchor_kl", 0.0) or 0.0) > 0
                and getattr(self, "_anchor_ref", None) is None):
            self._anchor_ref = (self._make_anchor(),)  # before this forward: no step has moved the weights yet
        if cut_ids is None and self.training and cfg.par_cut_gap_max > 0:
            cut_ids = draw_cuts(input_ids.shape[0], input_ids.shape[1], cfg.par_cut_gap_min, cfg.par_cut_gap_max,
                                cfg.par_cut_prob, input_ids.device)
        if cut_ids is not None and prefix_embeds is not None:
            raise RuntimeError("cut rows (E37c) are not combined with prefix_embeds")
        self._last_cuts = cut_ids
        input_ids, attention_mask, labels, doc_ids, S_orig = self._pad_inputs(
            input_ids, attention_mask, labels, doc_ids
        )
        cut_ids = self._pad_cuts(cut_ids, input_ids)
        rec = self.flow_recorder if (self.flow_recorder is not None and self.flow_recorder.armed) else None
        if rec is not None:  # E33p: one instrumented forward
            rec.begin(input_ids)
            self._set_flow(rec)
        try:
            x = self._run_layers(input_ids, attention_mask, doc_ids, cu_seqlens, cut_ids=cut_ids,
                                 message_kv=message_kv, position_offset=position_offset, prefix_embeds=prefix_embeds)
        finally:
            if rec is not None:
                self._set_flow(None)
                rec.armed = False
        h = self.final_norm(x)

        head_w, head_in = self._head_parts()
        if labels is None or return_logits:
            logits = F.linear(head_in(h[:, P:S_orig]), head_w).float()
            if cfg.logit_softcap:
                logits = cfg.logit_softcap * torch.tanh(logits / cfg.logit_softcap)
            if labels is None:
                return CausalLMOutput(loss=None, logits=logits)

        # next-token targets: position t predicts labels[t+1]
        tgt = labels[:, 1:]
        hid = h[:, :-1]
        if return_per_token_loss:
            per = per_token_ce_chunked(
                head_in(hid), head_w, tgt, cfg.chunked_ce_block_size, cfg.logit_softcap
            )[:, P: S_orig - 1]
            valid = tgt[:, P: S_orig - 1] != -100
            loss = per.sum() / valid.sum().clamp(min=1)
            return CausalLMOutput(loss=loss, logits=None), per, valid

        # Liger's fused loss returns CE + z-loss as one sum with its gradient built in, so the two cannot be scaled
        # apart. With ce_norm (the step's token mean for the CE, the z-loss kept per micro-batch) the chunked path
        # below is used instead, so both paths give ce / ce_norm + z / n (review of 2026-11-14).
        tok_w = None
        if (self.training and float(getattr(cfg, "tree_gap_weight", 0.0) or 0.0) > 0 and prefix_embeds is None
                and message_kv is None):
            tok_w = self._tree_gap_weights(hid, input_ids, attention_mask, doc_ids, cu_seqlens, cut_ids, tgt)
        flce = (self._get_flce() if (cfg.use_liger and hid.is_cuda and ce_norm is None and tok_w is None)
                else None)
        if flce is not None:
            n = (tgt != -100).sum().clamp(min=1)
            hin = head_in(hid)
            loss = flce(head_w, hin.reshape(-1, hin.shape[-1]), tgt.reshape(-1)) / n
        else:
            ce, z, n = chunked_softcap_ce(
                head_in(hid), head_w, tgt, cfg.chunked_ce_block_size, cfg.logit_softcap, cfg.z_loss, tok_w=tok_w
            )
            if ce_norm is None:
                loss = (ce + z) / n.clamp(min=1)
            else:  # the step's token mean for the CE; the z-loss stays this micro-batch's mean
                loss = ce / ce_norm + z / n.clamp(min=1)
        if round_tgt is not None and looped and cfg.message_round_aux > 0:
            outs = looped[0]._round_outs
            aux, k = loss.new_zeros(()), 0
            for r, xr in enumerate(outs[: round_tgt.shape[0]]):
                tr = round_tgt[r]
                if tr.shape[1] < xr.shape[1]:
                    tr = F.pad(tr, (0, xr.shape[1] - tr.shape[1]), value=-100)
                ce_r, _, n_r = chunked_softcap_ce(self.final_norm(xr)[:, :-1], self.lm_head.weight, tr[:, 1:],
                                                  cfg.chunked_ce_block_size, cfg.logit_softcap, 0.0)
                aux, k = aux + ce_r / n_r.clamp(min=1), k + 1
            if k:
                loss = loss + cfg.message_round_aux * aux / k
            looped[0]._round_outs = []
        if self._collect_loop_states and self._loop_states:
            loss = loss + cfg.message_loop_exit_aux * self._loop_exit_loss(self._loop_states, labels, round_tgt)
        self._loop_states = None
        self._collect_loop_states = False
        if self._collect_name_states and self._loop_core_states:
            loss = loss + cfg.message_loop_name_aux * self._loop_name_loss(self._loop_core_states, labels, round_tgt)
        self._loop_core_states = None
        self._collect_name_states = False
        if self._readback_inputs is not None:
            loss = loss + cfg.lm_readback_aux * self._readback_loss(input_ids, attention_mask)
            self._readback_inputs = None
        if float(getattr(cfg, "lm_count_aux", 0.0) or 0.0) > 0 and self.training and read_targets is not None:
            loss = loss + cfg.lm_count_aux * self._count_loss(read_targets)
        if self._name_lens_losses:
            loss = loss + cfg.message_loop_name_lens * torch.cat(self._name_lens_losses).mean()
        self._name_lens_losses = None
        mctx = self._last_message_ctx
        rls = getattr(mctx, "read_losses", None) if mctx is not None else None
        if rls:
            loss = loss + cfg.message_loop_read_aux * torch.cat(rls).mean()
        ils = getattr(mctx, "index_losses", None) if mctx is not None else None
        if ils:  # E33t: the catalogue learns where the read's attention lands
            loss = loss + float(cfg.lm_index_loss) * torch.stack(ils).mean()
        tax = getattr(self, "_tree_aux", None)
        if tax:  # E41: next concept (coarse, fine), route and summary distillation, averaged over the loop passes
            aux = torch.stack(tax).mean(0)
            w_nc, w_rt = float(cfg.tree_next_concept), float(cfg.tree_route_loss)
            w_sd = float(getattr(cfg, "tree_sum_distill", 0.0) or 0.0)
            with torch.no_grad():
                acc = self._tree_acc
                acc[0] += float(loss)
                acc[1:5] += aux.detach().float().cpu()
                acc[5] += 1
            loss = loss + (w_nc * (aux[0] + aux[1]) + w_rt * aux[2] + w_sd * aux[3]).to(loss.dtype)
        self._tree_aux = []
        if mctx is not None:
            mctx.read_losses, mctx.read_targets = None, None
            mctx.index_losses, mctx.open_seen = None, None
        self._read_targets = None
        w_kl = float(getattr(cfg, "tree_kl_distill", 0.0) or 0.0)
        self._tree_kl_pending = None
        if w_kl > 0 and self.training and prefix_embeds is None and message_kv is None:
            if getattr(cfg, "tree_kl_split", False):
                # the student pass waits for the trainer's second backward (tree_kl_pending_loss), so the two
                # passes' activations never coexist; only the teacher's logits at the scored positions are kept
                self._tree_kl_pending = self._tree_kl_teacher(h, input_ids, attention_mask, labels, doc_ids,
                                                              cu_seqlens, cut_ids, S_orig)
            else:
                loss = loss + w_kl * self._tree_kl_loss(h, input_ids, attention_mask, labels, doc_ids, cu_seqlens,
                                                        cut_ids, S_orig).to(loss.dtype)
        w_an = float(getattr(cfg, "tree_anchor_kl", 0.0) or 0.0)
        if w_an > 0 and self.training and prefix_embeds is None and message_kv is None:
            loss = loss + w_an * self._tree_anchor_loss(hid, input_ids, attention_mask, doc_ids, cu_seqlens, cut_ids,
                                                        tgt).to(loss.dtype)
        w_kd = float(getattr(cfg, "kd_weight", 0.0) or 0.0)
        if w_kd > 0 and self.training and prefix_embeds is None and message_kv is None:
            loss = loss + w_kd * self._kd_loss(hid, input_ids, tgt, S_orig).to(loss.dtype)
        loss = self._maybe_add_prefix_ae(loss, input_ids)
        if self.training:
            _memlog("normal forward end")
        return CausalLMOutput(loss=loss, logits=(logits if return_logits else None))

    def _kd_loss(self, hid, input_ids, tgt, S_orig):
        """E42a next-token distillation from a frozen teacher with the student's tokenizer (nn/kd_teacher.py): mean
        over `kd_positions` positions per row (drawn from the row's ids, so the same on a recomputation) of
        KL(teacher || student) at temperature 1, the teacher's exit chosen by `kd_loop_matched`. The teacher reads
        the row's own tokens (no padding); its vocabulary may be shorter than the student's head (the student's
        extra entries then hold no teacher mass) but not longer. Chunks of 256 positions are recomputed in the
        backward pass, so only the teacher's probabilities (bf16) and the student's hidden states are kept."""
        from torch.utils.checkpoint import checkpoint

        from nn.kd_teacher import exit_index, load_kd_teacher, teacher_exits, teacher_passes

        cfg = self.config
        if getattr(self, "_kd_ref", None) is None:  # a tuple keeps the teacher outside the module tree
            self._kd_ref = (load_kd_teacher(cfg.kd_teacher, hid.device, loops=cfg.kd_teacher_loops),)
        teacher = self._kd_ref[0]
        T = S_orig - 1
        n = min(int(cfg.kd_positions), T)
        g = torch.Generator().manual_seed(int(input_ids[:, :64].sum().item()) % (2 ** 31 - 1) + 11)
        pos = torch.randperm(T, generator=g)[:n].sort().values.to(hid.device)
        e = exit_index(teacher_passes(teacher), getattr(self, "_think_last", None), cfg.kd_loop_matched,
                       int(getattr(cfg, "kd_loop_offset", 0) or 0))
        exits = teacher_exits(teacher, input_ids[:, :S_orig], passes=e + 1)   # only as many passes as exit e needs
        head_w, head_in = self._head_parts()
        softcap = cfg.logit_softcap
        t_head = teacher.get_output_embeddings()
        if t_head.weight.shape[0] > head_w.shape[0]:
            raise ValueError(f"the teacher's vocabulary ({t_head.weight.shape[0]}) is longer than the student's "
                             f"head ({head_w.shape[0]})")

        def chunk_kl(h_c, pt_c, m_c):
            ls = F.linear(head_in(h_c), head_w).float()
            if softcap:
                ls = softcap * torch.tanh(ls / softcap)
            lps = F.log_softmax(ls, -1)[..., : pt_c.shape[-1]]
            pt = pt_c.float()
            kl = (pt * (torch.log(pt.clamp_min(1e-30)) - lps)).sum(-1)
            return (kl * m_c).sum()

        total = hid.new_zeros((), dtype=torch.float32)
        for c in pos.split(256):
            with torch.no_grad():
                pt_c = F.softmax(t_head(exits[e][:, c]).float(), -1).to(torch.bfloat16)
            m_c = (tgt[:, c] != -100).float()
            total = total + checkpoint(chunk_kl, hid[:, c], pt_c, m_c, use_reentrant=False)
        out = total / (tgt[:, pos] != -100).sum().clamp_min(1)
        with torch.no_grad():
            acc = getattr(self, "_kd_acc", None)
            if acc is None:
                acc = self._kd_acc = torch.zeros(3)
            acc[0] += float(out)
            acc[1] += 1
            acc[2] += e + 1
        return out

    def _tree_kl_loss(self, h_t, input_ids, attention_mask, labels, doc_ids, cu_seqlens, cut_ids, S_orig):
        """E41 summary distillation by the next-token distribution (2026-11-29, KV-Distill / Cartridges' form): the
        same rows run again with every tree read made summaries-only (cut at a level each row draws, no token
        opened); at `tree_kl_positions` positions per row that have a far past, the student's next-token
        distribution is pulled toward the normal forward's (stop-gradient): 0.6 forward KL + 0.4 reverse KL. The
        second pass's own auxiliary losses are discarded. With the body frozen only the summary writer learns."""
        t = self._tree_kl_teacher(h_t, input_ids, attention_mask, labels, doc_ids, cu_seqlens, cut_ids, S_orig)
        return h_t.sum() * 0.0 if t is None else self._tree_kl_student(*t)

    def _make_anchor(self):
        """tree_anchor_kl's reference: a fresh model of the same config holding this model's current weights,
        frozen, in evaluation mode (so it reads the tests' normal way), kept outside the module tree (no parameters
        of it are trained or saved). Made at the first training forward, i.e. it is the starting checkpoint; a run
        resumed mid-way would anchor to the resumed weights."""
        ref = type(self)(self.config)
        ref.load_state_dict(self.state_dict())
        p = next(self.parameters())
        return ref.to(device=p.device).eval().requires_grad_(False)

    def _tree_anchor_loss(self, hid, input_ids, attention_mask, doc_ids, cu_seqlens, cut_ids, tgt):
        """E41 tree_anchor_kl (2026-12-02; Learning without Forgetting, arXiv 1606.09282; the reference-model KL of
        RLHF): the rows this forward did not read summaries-only keep their next-token distribution near the frozen
        starting model's, read the tests' normal way: KL(reference || model) at `tree_anchor_positions` positions
        per row drawn from the row's ids (the same on a gradient-checkpointing recomputation), mean over them.
        Why: summary training's normal-read cost (screens of 2026-12-01/02) is as large at 1k of context as at
        64k and sits on tokens the far past cannot supply (new bigrams +0.011, recent-window copies +0.015, far
        copies -0.001 nats per token on the three-fifths screen): the shared layers drift toward far-past guesses.
        The anchor holds the normal read's output while the summaries-only rows train the summaries. Returns 0
        (with a graph) when every row was cut."""
        cfg = self.config
        rows = next((b.attn._tree_cut_rows for b in self.layers
                     if getattr(b.attn, "_tree_cut_rows", None) is not None), None)
        keep = (torch.ones(hid.shape[0], dtype=torch.bool, device=hid.device) if rows is None
                else ~rows.to(hid.device))
        if not bool(keep.any()):
            return hid.sum() * 0.0
        T = hid.shape[1]
        n = min(int(getattr(cfg, "tree_anchor_positions", 1024) or 1024), T)
        g = torch.Generator().manual_seed(int(input_ids[:, :64].sum().item()) % (2 ** 31 - 1) + 7)
        pos = torch.randperm(T, generator=g)[:n].sort().values.to(hid.device)
        ref = self._anchor_ref[0]
        ids_r = input_ids.view_as(input_ids)
        ids_r._tree_normal = True
        with torch.no_grad():
            x_r = ref._run_layers(ids_r, attention_mask, doc_ids, cu_seqlens, cut_ids=cut_ids)
            hw_r, hin_r = ref._head_parts()
            lt = F.linear(hin_r(ref.final_norm(x_r)[:, :-1][:, pos]), hw_r).float()
        head_w, head_in = self._head_parts()
        ls = F.linear(head_in(hid[:, pos]), head_w).float()
        if cfg.logit_softcap:
            lt = cfg.logit_softcap * torch.tanh(lt / cfg.logit_softcap)
            ls = cfg.logit_softcap * torch.tanh(ls / cfg.logit_softcap)
        lpt, lps = F.log_softmax(lt, -1), F.log_softmax(ls, -1)
        kl = (lpt.exp() * (lpt - lps)).sum(-1)                                                 # [B, n]
        valid = (tgt[:, pos] != -100) & keep[:, None]
        out = (kl * valid).sum() / valid.sum().clamp_min(1)
        with torch.no_grad():
            acc = getattr(self, "_tree_anchor_acc", None)
            if acc is None:
                acc = self._tree_anchor_acc = torch.zeros(2)
            acc[0] += float(out)
            acc[1] += 1
        return out

    @torch.no_grad()
    def _tree_gap_weights(self, hid, input_ids, attention_mask, doc_ids, cu_seqlens, cut_ids, tgt):
        """E41 tree_gap_weight (2026-12-02; LongCE, arXiv 2410.23771, and the gist study's log p(full)/p(segment)
        weights, arXiv 2412.17483): the rows this forward read summaries-only (the cut rows) weight each target by
        min(exp(gap), cap), gap = the token's summaries-only loss (this forward, detached) minus its loss under the
        tests' normal read (the same rows again, no gradient, through `_run_layers(second_pass=True)`), the cut rows'
        weights scaled to mean 1 over their targets; other rows weigh 1. On run 8 (15 documents of 64k), 5 % of
        the tokens hold 89 % of the net gap (rare names and terms the normal read copies): the plain loss spends
        most of a summaries-only row's signal on tokens the summaries already match. Returns [B, S - 1] or None
        (no cut row in this forward)."""
        cfg = self.config
        rows = next((b.attn._tree_cut_rows for b in self.layers
                     if getattr(b.attn, "_tree_cut_rows", None) is not None), None)
        if rows is None or not bool(rows.any()):
            return None
        head_w, head_in = self._head_parts()
        valid = tgt != -100
        c_s = per_token_ce_chunked(head_in(hid.detach()), head_w, tgt, cfg.chunked_ce_block_size, cfg.logit_softcap)
        ids_t = input_ids.view_as(input_ids)
        ids_t._tree_normal = True
        aux = self._tree_aux
        try:
            x_t = self._run_layers(ids_t, attention_mask, doc_ids, cu_seqlens, cut_ids=cut_ids, second_pass=True)
        finally:
            self._tree_aux = aux
        c_t = per_token_ce_chunked(head_in(self.final_norm(x_t)[:, :-1]), head_w, tgt, cfg.chunked_ce_block_size,
                                   cfg.logit_softcap)
        cap = float(cfg.tree_gap_weight)
        gap = c_s - c_t
        raw = gap.clamp(max=math.log(cap)).exp()
        cut_t = rows[:, None].to(valid.device) & valid                                # [B, S - 1]
        n_cut = cut_t.sum()
        w = torch.where(cut_t, raw, valid.float())
        w = torch.where(cut_t, w * n_cut / (raw * cut_t).sum().clamp_min(1e-6), w)
        acc = getattr(self, "_tree_gap_acc", None)
        if acc is None:
            acc = self._tree_gap_acc = torch.zeros(4)
        k = n_cut.clamp_min(1).float()
        acc[0] += float((gap * cut_t).sum() / k)
        acc[1] += float(((raw > 1.5) & cut_t).sum() / k)
        acc[2] += float(((gap >= math.log(cap)) & cut_t).sum() / k)
        acc[3] += 1
        return w

    def _tree_kl_teacher(self, h_t, input_ids, attention_mask, labels, doc_ids, cu_seqlens, cut_ids, S_orig):
        """The KL's scored positions and the normal forward's logits there (no gradient), with what the student pass
        needs; None when the model has no reading layer or the row no far past."""
        cfg = self.config
        reading = [b for b in self.layers if getattr(b.attn, "tree", None) is not None]
        lo, hi = 2 * int(cfg.concept_block), int(S_orig) - 1
        n = int(getattr(cfg, "tree_kl_positions", 1024) or 1024)
        if not reading or hi - lo <= 0:
            return None
        g = torch.Generator().manual_seed(int(input_ids[:, :64].sum().item()) % (2 ** 31 - 1))
        pos = (torch.randperm(hi - lo, generator=g)[:n].sort().values + lo).to(input_ids.device)
        head_w, head_in = self._head_parts()
        with torch.no_grad():
            lt = F.linear(head_in(h_t[:, pos].detach()), head_w).float()
        return lt, pos, input_ids, attention_mask, labels, doc_ids, cu_seqlens, cut_ids

    def tree_kl_pending_loss(self):
        """tree_kl_split: the student pass of the row the last training forward ran (its weighted KL, to be
        backpropagated on its own), or None. Clears the pending row."""
        t, self._tree_kl_pending = getattr(self, "_tree_kl_pending", None), None
        if t is None:
            return None
        return float(self.config.tree_kl_distill) * self._tree_kl_student(*t)

    def _tree_kl_student(self, lt, pos, input_ids, attention_mask, labels, doc_ids, cu_seqlens, cut_ids):
        cfg = self.config
        # the student pass is marked on its own view of the ids, not on the modules: under gradient checkpointing
        # each layer is recomputed in the backward from the arguments it was called with, so the mark travels with
        # them (a module flag would already be off by then and the recomputation would read as normal)
        ids_s = input_ids.view_as(input_ids)
        ids_s._tree_closed = True
        _memlog("student start")
        try:
            self._tree_aux = []
            x_s = self._run_layers(ids_s, attention_mask, doc_ids, cu_seqlens, cut_ids=cut_ids, second_pass=True)
        finally:
            self._tree_aux = []
        _memlog("student layers done")
        head_w, head_in = self._head_parts()
        ls = F.linear(head_in(self.final_norm(x_s)[:, pos]), head_w).float()
        if cfg.logit_softcap:
            lt = cfg.logit_softcap * torch.tanh(lt / cfg.logit_softcap)
            ls = cfg.logit_softcap * torch.tanh(ls / cfg.logit_softcap)
        lpt, lps = F.log_softmax(lt, -1), F.log_softmax(ls, -1)
        fkl = (lpt.exp() * (lpt - lps)).sum(-1)                                              # KL(teacher ‖ student)
        rkl = (lps.exp() * (lps - lpt)).sum(-1)                                              # KL(student ‖ teacher)
        valid = labels[:, pos + 1] != -100 if labels is not None else torch.ones_like(fkl, dtype=torch.bool)
        kl = ((0.6 * fkl + 0.4 * rkl) * valid).sum() / valid.sum().clamp_min(1)
        with torch.no_grad():
            acc = getattr(self, "_tree_kl_acc", None)
            if acc is None:
                acc = self._tree_kl_acc = torch.zeros(2)
            acc[0] += float(kl)
            acc[1] += 1
        return kl

    def _count_loss(self, read_targets: torch.Tensor) -> torch.Tensor:
        """E33k: at each count question's decision position (a quad with round == COUNT_ROUND marks it) every count
        head's sum n (the last loop round's read) must equal the true number of visits (quads with rounds
        COUNT_ROUND + 1 …): Huber(n − k), mean over heads and questions. 0 if the batch has no count question."""
        from data.text_world import COUNT_ROUND

        att = self.layers[self.config.global_layer_index].attn
        n = getattr(getattr(att, "note_counter", None), "last_n", None)
        rt = read_targets.to(n.device) if n is not None else None
        if n is None or rt is None or not bool((rt[..., 1] == COUNT_ROUND).any()):
            return (n.sum() * 0.0) if n is not None else torch.zeros((), device=read_targets.device)
        bi, ti = (rt[..., 1] == COUNT_ROUND).nonzero(as_tuple=True)
        qp = rt[bi, ti, 0]
        visits = ((rt[..., 1] > COUNT_ROUND) & (rt[..., 1] < 2 * COUNT_ROUND))                 # [B,T]
        same = (rt[bi, :, 0] == qp[:, None]) & visits[bi]                                       # [N,T]
        k = same.sum(-1).float()                                                                # [N]
        got = n[bi, qp]                                                                         # [N,nc]
        return F.smooth_l1_loss(got.float(), k[:, None].expand_as(got))

    def _writer_input(self, ids: torch.Tensor, local_doc: Optional[torch.Tensor]) -> torch.Tensor:
        """What the notebook writer reads: the shared token table [B,S,e], or with lm_writer_input="embed" the decoder's
        whole input layer [B,S,d] (the same encoding the reader's tokens start from)."""
        if getattr(self.config, "lm_writer_input", "table") == "embed":
            return self.embed(ids, local_doc)
        return self.embed.tok(ids)

    def _loop_lens(self, x: torch.Tensor, r: int, input_ids: torch.Tensor) -> torch.Tensor:
        """E33q, after loop round r (0-based, not the last): the round's state through the shared LM head, with the
        decoder weights DETACHED (final norm, LM head, token table, input up-projection), so neither the naming loss nor
        the feedback trains the output head or the encoding the writer reads; only the loop's state and the gate learn.
        - Training with read targets (`message_loop_name_lens` > 0): at each question's decision position the
          distribution must name hop r+1's output word — the tokens of its span (quads with round == r + 1: answer
          position, round, first token, last token), −mean log p; spans longer than 4 tokens (quote's signs, the
          builder's whole-sentence fallback) are skipped. All the word's pieces, not just the first: a name's first piece
          is its capital letter, which a dozen cast members share. Appended to `_name_lens_losses`.
        - `message_loop_feedback="soft"`: softmax(logits / T) @ token table → the input layer's up-projection and norm
          → × the per-channel gate (starts at 0) → added to the state that enters round r + 1. [B,S,d] → [B,S,d]."""
        cfg = self.config
        fn = self.final_norm
        h = F.rms_norm(x, fn.normalized_shape, fn.weight.detach() if fn.weight is not None else None, fn.eps)
        W_out = self.lm_head.weight.detach()
        sc = float(cfg.logit_softcap or 0.0)
        cap = (lambda z: sc * torch.tanh(z / sc)) if sc > 0 else (lambda z: z)
        rt = self._read_targets
        if self._name_lens_losses is not None and rt is not None:
            rt = rt.to(x.device)
            sel = ((rt[..., 1] == r + 1) & (rt[..., 0] >= 0) & (rt[..., 2] >= 0)
                   & (rt[..., 3] - rt[..., 2] + 1 <= 4) & (rt[..., 3] >= rt[..., 2]))
            if bool(sel.any()):
                bi, ti = sel.nonzero(as_tuple=True)
                qp, t0, t1 = rt[bi, ti, 0], rt[bi, ti, 2], rt[bi, ti, 3]
                logp = F.log_softmax(cap(F.linear(h[bi, qp], W_out).float()), -1)                 # [N,V]
                off = torch.arange(4, device=x.device)
                tp = t0[:, None] + off[None]                                                     # [N,4]
                ok = tp <= t1[:, None]
                tok = input_ids[bi[:, None], tp.clamp(max=input_ids.shape[1] - 1)]
                nll = -(logp.gather(1, tok) * ok).sum(-1) / ok.sum(-1).clamp(min=1)
                self._name_lens_losses.append(nll)
        if self.loop_feedback_gate is None:
            return x
        p = torch.softmax(cap(F.linear(h, W_out)).float() / cfg.message_loop_feedback_temp, -1)
        E = self.embed
        e = p.to(E.tok.weight.dtype) @ E.tok.weight.detach()                                      # [B,S,e]
        up = F.linear(e, E.up0.weight.detach()) + F.linear(F.silu(F.linear(e, E.up1.weight.detach())),
                                                             E.up2.weight.detach())
        fb = F.rms_norm(up, E.norm.normalized_shape, E.norm.weight.detach() if E.norm.weight is not None else None,
                        E.norm.eps)
        return x + self.loop_feedback_gate.to(x.dtype) * fb.to(x.dtype)

    def _readback_loss(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Mean CE of naming, from each live note's value, the tokens at its expected position −1, 0, +1."""
        v, sp, sd = self._readback_inputs
        B, C = sp.shape
        V = int(self.config.vocab_size)
        S = input_ids.shape[1]
        p = self.note_readback.weight.shape[0] // V
        logits = self.note_readback(v.reshape(B, C, -1)).view(B, C, p, V)
        off = torch.arange(p, device=sp.device) - (p // 2)
        pos = sp[:, :, None] + off[None, None]                               # [B,C,p]
        ok = (sd[:, :, None] >= 0) & (pos >= 0) & (pos < S)
        pc = pos.clamp(0, S - 1)
        tgt = input_ids.gather(1, pc.reshape(B, -1)).view(B, C, p)
        if attention_mask is not None:
            ok = ok & attention_mask.bool().gather(1, pc.reshape(B, -1)).view(B, C, p)
        if not bool(ok.any()):
            return logits.sum() * 0.0
        return F.cross_entropy(logits[ok].float(), tgt[ok])

    def _loop_exit_loss(self, exits: list, labels: torch.Tensor, round_tgt: Optional[torch.Tensor]) -> torch.Tensor:
        """E33a: Σ over non-final loop exits of the token-mean CE. Exit r's targets are the round targets
        (`set_round_targets`, chain node r+1) or, with `message_loop_exit_targets="answer"` or none given,
        the labels."""
        cfg = self.config
        total = labels.new_zeros((), dtype=torch.float32)
        base = labels
        if getattr(cfg, "message_loop_exit_mask", "all") == "answers":
            # text multi-hop (2026-10-17): exits score only the first answer token of every question (the decision)
            base = torch.full_like(labels, -100)
            rt = self._read_targets
            if rt is not None:
                rt = rt.to(labels.device)
                b, t = ((rt[..., 1] == 0) & (rt[..., 0] >= 0) & (rt[..., 0] + 1 < labels.shape[1])).nonzero(as_tuple=True)
                pos = rt[b, t, 0] + 1
                base[b, pos] = labels[b, pos]
        for r, xr in enumerate(exits):
            tr = base
            if cfg.message_loop_exit_targets == "progress" and round_tgt is not None and r < round_tgt.shape[0]:
                tr = round_tgt[r]
                if tr.shape[1] < labels.shape[1]:
                    tr = F.pad(tr, (0, labels.shape[1] - tr.shape[1]), value=-100)
            ce_r, _, n_r = chunked_softcap_ce(self.final_norm(xr)[:, :-1], self.lm_head.weight, tr[:, 1:],
                                              cfg.chunked_ce_block_size, cfg.logit_softcap, 0.0)
            total = total + ce_r / n_r.clamp(min=1)
        return total

    def _loop_name_loss(self, states: list, labels: torch.Tensor, round_tgt: Optional[torch.Tensor]) -> torch.Tensor:
        """E33: mean over loop rounds of the CE of naming the round's node, all letters at once, from the state at
        the decision position (the position that predicts the first answer letter). Round r names node r+1
        (round targets; the last round names the answer). Shapes: states r × [B, S, d] → logits [B, L, V]."""
        cfg = self.config
        B, S = labels.shape
        L, V = int(cfg.message_loop_name_len), int(cfg.vocab_size)
        m = labels != -100
        has = m.any(-1)
        first = m.float().argmax(-1)
        dec = (first - 1).clamp(min=0)
        idx = first[:, None] + torch.arange(L, device=labels.device)[None]
        inb = idx < S
        idx = idx.clamp(max=S - 1)
        rows = torch.arange(B, device=labels.device)
        n_tg = round_tgt.shape[0] if round_tgt is not None else 0
        total = labels.new_zeros((), dtype=torch.float32)
        for r, xr in enumerate(states):
            tr = labels
            if r < n_tg:
                tr = round_tgt[r]
                if tr.shape[1] < S:
                    tr = F.pad(tr, (0, S - tr.shape[1]), value=-100)
                tr = tr[:, :S]
            h = self.final_norm(xr[rows, dec])
            logits = self.loop_name_head(h).view(B, L, V).float()
            tgt = tr.gather(1, idx)
            valid = has[:, None] & inb & (tgt != -100)
            ce = F.cross_entropy(logits.reshape(-1, V), tgt.clamp(min=0).reshape(-1), reduction="none")
            total = total + (ce * valid.reshape(-1)).sum() / valid.sum().clamp(min=1)
        return total / max(len(states), 1)

    def set_round_targets(self, targets: Optional[torch.Tensor]) -> None:
        """E33: labels per non-final read round [R-1, B, S] for the next forward (then cleared)."""
        self._round_targets = targets

    def _maybe_add_prefix_ae(self, loss: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """Add λ L_AE. Answer-span CE is unchanged; compressor grads come from AE only."""
        cfg = self.config
        self._last_prefix_ae = None
        if not cfg.message_prefix_ae or self.prefix_ae_head is None:
            return loss
        gi = cfg.global_layer_index
        attn = self.layers[gi].attn
        k_bar = getattr(attn, "_last_k_bar", None)
        ctx = self._last_message_ctx
        if k_bar is None or ctx is None:
            return loss + 0.0 * self.prefix_ae_head.proj.weight.sum().to(loss.dtype)
        B, nb, g, dh = k_bar.shape
        r = max(int(ctx.ratio), 1)
        S = input_ids.shape[1]
        pad = nb * r - S
        ids_pad = F.pad(input_ids, (0, pad), value=-100)
        tgt = ids_pad.view(B, nb, r)
        valid = (ctx.slot_doc >= 0) & (ctx.slot_side == 0)
        tgt = tgt.masked_fill(~valid.unsqueeze(-1), -100)
        logits = self.prefix_ae_head(k_bar)
        V = logits.shape[-1]
        n = (tgt != -100).sum().clamp(min=1)
        ae = F.cross_entropy(logits.reshape(-1, V).float(), tgt.reshape(-1), ignore_index=-100, reduction="sum") / n
        pred = logits.argmax(-1)
        tok_ok = tgt != -100
        tok_acc = (pred[tok_ok] == tgt[tok_ok]).float().mean() if bool(tok_ok.any()) else tgt.new_zeros(())
        key_len = int(getattr(cfg, "message_anchor_key_len", 0) or 0)
        token_ids = tuple(int(x) for x in (getattr(cfg, "message_anchor_token_ids", ()) or ()))
        key_acc = tok_acc
        if token_ids:
            key_mask = build_message_anchors(
                input_ids, ctx.side, ctx.doc, mode="key_spans", token_ids=token_ids,
                key_len=key_len,
            )
            key_pad = F.pad(key_mask, (0, pad), value=False).view(B, nb, r)
            key_ok = key_pad & tok_ok
            if bool(key_ok.any()):
                key_acc = (pred[key_ok] == tgt[key_ok]).float().mean()
            else:
                key_acc = tgt.new_zeros(())
        self._last_prefix_ae = {
            "loss": float(ae.detach()),
            "tok_acc": float(tok_acc.detach()) if torch.is_tensor(tok_acc) else float(tok_acc),
            "key_acc": float(key_acc.detach()) if torch.is_tensor(key_acc) else float(key_acc),
            "n": int(n),
        }
        w = float(cfg.message_prefix_ae_weight)
        if w == 0:
            return loss
        return loss + ae * k_bar.new_tensor(w)

    def _get_flce(self):
        if self._flce is None:
            cls = _liger_flce()
            if cls is None:
                self.config.use_liger = False
                return None
            self._flce = cls(
                ignore_index=-100, reduction="sum", softcap=self.config.logit_softcap or None,
                lse_square_scale=self.config.z_loss,
            )
        return self._flce

    # -- family hooks ---------------------------------------------------------------
    @torch.no_grad()
    def prefix_kv(self, input_ids, attention_mask=None, doc_ids=None, as_message: bool = False):
        """K/V of the global read layer for `input_ids` — the one-layer prefix cache and the
        message object for E19/E21. Returns (k, v) each [B,S,g,dh] (RoPE applied to k).

        `as_message=True` (E21) returns the **compressed message** instead: (k̄, v̄, slot_pos) with
        one slot per `message_compress_ratio` tokens. Default is complete blocks only (⌊S/r⌋
        slots — exactly the slots a receiver of the concatenated row would be allowed to read).
        `message_pool_remainder` also keeps the last incomplete block. Feed it to
        `forward(receiver_ids, message_kv=..., position_offset=S)`.
        """
        cfg = self.config
        if str(getattr(cfg, "lm_note_key", "writer")) == "tied" or str(getattr(cfg, "par_global_read", "dense")) == "lsa":
            raise NotImplementedError("prefix_kv is not defined for the E33p reads (tied notes, LSA)")
        if cfg.par_mode == "perceiver" and cfg.global_layers < 1:
            raise RuntimeError("prefix_kv needs a global read layer")
        gi = cfg.global_layer_index
        input_ids, attention_mask, _, doc_ids, S = self._pad_inputs(input_ids, attention_mask, None, doc_ids)
        x_in = self._run_layers(input_ids, attention_mask, doc_ids, None, capture_input_of=gi)
        layer = self.layers[gi]
        h = layer.attn_norm(x_in)
        pos = self._positions(input_ids.shape[1], input_ids.shape[0], doc_ids, input_ids.device)
        if as_message:
            if self.memory_writer is not None:
                raise NotImplementedError("prefix_kv(as_message=True) is not wired for latent_memory (E31)")
            if layer.attn.compressor is None:
                raise RuntimeError("as_message needs message_boundary_token_id >= 0")
            k_raw, v = layer.attn.kv_raw(h, input_ids)
            k_bar, v_bar = layer.attn.compressor(h, k_raw, v, layer.attn.k_norm)
            if str(getattr(cfg, "message_write", "block_mean") or "block_mean") == "sw_perceiver":
                slot_pos = layer.attn.compressor.slot_positions(pos[:, :S])
                k_bar, v_bar = k_bar[:, : slot_pos.shape[1]], v_bar[:, : slot_pos.shape[1]]
            else:
                r = cfg.message_compress_ratio
                n_keep = -(-S // r) if cfg.message_pool_remainder else S // r
                k_bar, v_bar = k_bar[:, :n_keep], v_bar[:, :n_keep]
                end_idx = (torch.arange(n_keep, device=input_ids.device) * r + (r - 1)).clamp(max=max(S - 1, 0))
                slot_pos = pos[:, end_idx]
            if layer.attn.use_rope:
                cos_s, sin_s = rope_cos_sin(slot_pos, cfg.head_dim, cfg.rope_theta, k_bar.dtype)
                k_bar = apply_rope(k_bar, cos_s, sin_s)
            return k_bar, v_bar, slot_pos
        k, v = layer.attn.kv(h, input_ids)
        cos, sin = rope_cos_sin(pos, cfg.head_dim, cfg.rope_theta, k.dtype)
        if layer.attn.use_rope:
            k = apply_rope(k, cos, sin)
        return k[:, :S], v[:, :S]

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=32, temperature=0.0, top_k=0, eos_token_id=None):
        """v1 sampler without KV cache (full recompute per step) — for probes only."""
        self.eval()
        out = input_ids
        for _ in range(max_new_tokens):
            logits = self(out).logits[:, -1]
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    kth = torch.topk(logits, top_k).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                nxt = torch.multinomial(F.softmax(logits, -1), 1)
            out = torch.cat([out, nxt], dim=1)
            if eos_token_id is not None and bool((nxt == eos_token_id).all()):
                break
        return out


# --------------------------------------------------------------------------------------
# Parameter accounting (used by tests and run reports)
# --------------------------------------------------------------------------------------


@dataclass
class ParamBreakdown:
    dense: int
    sparse_tables: int

    @property
    def total(self) -> int:
        return self.dense + self.sparse_tables


def _swp_param_count(cfg: PerceiverARConfig) -> int:
    """Learned query bank + scoring projection (E30). Independent of seq_len."""
    d = cfg.hidden_size
    bank = max(1, int(getattr(cfg, "swp_bank_size", SWP_BANK_DEFAULT) or SWP_BANK_DEFAULT))
    coverage = max(1, int(getattr(cfg, "swp_coverage", SWP_COVERAGE_DEFAULT) or SWP_COVERAGE_DEFAULT))
    n_heads, qdim = swp_resolved_heads(cfg)
    dh_q = qdim // n_heads
    max_w = max(bank * coverage, int(getattr(cfg, "swp_window", 0) or 0), 1)
    return (
        d  # RMSNorm on h
        + bank * n_heads * dh_q  # q
        + d * n_heads * dh_q  # wk
        + dh_q + dh_q  # q_norm, k_norm_q
        + max_w * n_heads  # pos_bias
    )


def analytic_param_count(cfg: PerceiverARConfig) -> ParamBreakdown:
    d, ff, e, V = cfg.hidden_size, cfg.intermediate_size, cfg.token_embedding_dim, cfg.vocab_size
    h, g, dh = cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim
    L = cfg.total_layers
    per_layer = (d * h * dh) + 2 * (d * g * dh) + (h * dh * d) + 3 * d * ff + 2 * d + 2 * dh + 2
    dense = L * per_layer + (L // 2)                # + one σ per skip-consuming layer
    dense += V * e + 2 * e * d + d * d + d          # tok table + up0/up1/up2 + norm
    dense += d + (d * e if getattr(cfg, "lm_head_tied", False) else d * V)   # final norm + head (tied: projection)
    if cfg.write_back_hook:
        dense += d * 2 * g * dh
    if getattr(cfg, "global_logit_scale", "none") in ("log", "log_floor"):
        dense += sum(1 for pat, _ in cfg.layer_patterns() if pat == "full")   # one scalar per full layer
    if getattr(cfg, "message_enabled", False):
        n_full = sum(1 for pat, _ in cfg.layer_patterns() if pat == "full")
        write = str(getattr(cfg, "message_write", "block_mean") or "block_mean")
        if write == "sw_perceiver":
            dense += n_full * _swp_param_count(cfg)
        elif write == "latent_memory":
            with torch.device("meta"):
                dense += sum(p.numel() for p in LatentMemoryWriter(cfg).parameters())
        else:
            dense += n_full * (g * d + d * 2 * g * dh)                             # KVCompressor: u + delta
    if int(getattr(cfg, "message_loop_rounds", 1) or 1) > 1 and getattr(cfg, "message_loop_control", "none") != "none":
        dense += loop_control_param_count(cfg)      # E33c: the loop's question control
    sparse = len(cfg.ngram_orders) * cfg.ngram_buckets * e
    n_ve = sum(1 for i in range(L) if i in cfg.value_embed_layers)
    sparse += n_ve * (V * cfg.value_embed_dim)
    dense += n_ve * (cfg.value_embed_dim * g * dh + 1)
    return ParamBreakdown(dense=dense, sparse_tables=sparse)
