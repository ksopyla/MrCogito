"""Arguments and compatibility validation for concept pretraining."""

from dataclasses import dataclass, field
from typing import Optional

from nn.loss_manager import LossConfig, get_available_losses
from training.concept_pretraining_objectives import (
    DECODER_CAUSAL_AR,
    DECODER_PERCEIVER_POSONLY,
    OBJECTIVE_CAUSAL_LM,
    OBJECTIVE_PREFIX_SUFFIX,
    OBJECTIVE_RECONSTRUCTION,
    OBJECTIVE_RECONSTRUCTION_CONTRASTIVE,
    VALID_DECODER_TYPES,
    VALID_OBJECTIVES,
    resolve_append_eos_token_id,
)


@dataclass
class ModelArguments:
    hidden_size: int = field(default=512)
    token_embedding_dim: int = field(
        default=512,
        metadata={"help": "Token embedding dimension used by the encoder token stream."},
    )
    num_hidden_layers: int = field(default=6)
    concept_num: int = field(default=128)
    intermediate_size: int = field(default=2048)
    decoder_num_layers: int = field(
        default=3,
        metadata={"help": "Number of stacked decoder layers (position-only OR causal AR)."},
    )
    decoder_type: str = field(
        default=DECODER_PERCEIVER_POSONLY,
        metadata={
            "help": f"Decoder family: one of {sorted(VALID_DECODER_TYPES)}. "
            "'causal_ar' = autoregressive concept-conditioned decoder (E01)."
        },
    )
    decoder_pos_type: str = field(
        default="learned",
        metadata={"help": "Decoder position encoding: 'learned' or 'rope' (causal_ar only)."},
    )
    decoder_word_dropout: float = field(
        default=0.0,
        metadata={
            "help": "Fraction of decoder-input tokens replaced by a learned dropout "
            "embedding (posterior-collapse guard for causal_ar)."
        },
    )
    decoder_context_window: Optional[int] = field(
        default=None,
        metadata={
            "help": "E05: restrict causal_ar decoder self-attention to the last K tokens "
            "(sliding-window). None = full causal context (E01/E02/E03). When set, "
            "out-of-window context is only reachable through the concepts."
        },
    )
    decoder_attn_impl: str = field(
        default="sdpa",
        metadata={
            "help": "Decoder self-attn backend. 'sdpa' (default, byte-unchanged) or "
            "'chunked_window' — O(N*K) memory windowed attention for long context. "
            "Only applies when decoder_context_window is set."
        },
    )
    decoder_attn_chunk_size: int = field(
        default=2048,
        metadata={
            "help": "Query chunk size for decoder_attn_impl='chunked_window'. Larger = "
            "fewer kernel launches but higher peak; default 2048."
        },
    )
    chunked_ce_block_size: int = field(
        default=0,
        metadata={
            "help": "F2 long-context: compute lm_head+CE in N-blocks of this size so "
            "the full [B,N,V] logits + fp32 CE upcast are never materialised (the O(N*V) "
            "spike). 0 = off (materialise full logits, legacy). Training-only; ablation/eval "
            "keep the full-logits path."
        },
    )
    hidden_act: str = field(
        default="gelu",
        metadata={
            "help": "FFN activation. 'silu' makes the gated FFN SwiGLU; "
            "'gelu' = GEGLU (legacy)."
        },
    )
    norm_type: str = field(
        default="layernorm",
        metadata={"help": "Normalization: 'layernorm' (legacy) or 'rmsnorm'."},
    )
    concept_position_type: str = field(default="none")
    use_bixt: bool = field(
        default=True,
        metadata={"help": "Use BiXT bidirectional encoder layers."},
    )
    bixt_token_ffn: bool = field(
        default=True,
        metadata={"help": "Enable the cheap token-side FFN inside BiXT layers."},
    )
    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Optional checkpoint used to warm-start encoder weights."},
    )
    torch_compile_dynamic: bool = field(
        default=False,
        metadata={"help": "Apply torch.compile(dynamic=True)."},
    )
    model_compile: str = field(
        default="off",
        metadata={"help": "Compile the whole model: 'off' | 'static' (torch.compile(dynamic=False): fixed row "
                          "shapes, as in the bin-manifest phases) | 'dynamic' (same as --torch_compile_dynamic) | "
                          "'regional' (perceiver_ar, E42: only the feed-forward and norm modules, each in place; the "
                          "whole-model compile aborts in dynamo on these models) | 'blocks' (perceiver_ar, E42: "
                          "each whole local layer compiled in place, the reading layer eager)."},
    )
    lm_head_tied: bool = field(
        default=False,
        metadata={"help": "perceiver_ar: the output layer reuses the input token table through a projection "
                          "(logits = h·Pᵀ·Eᵀ); the table is stored once. For the Tiny-ML leaderboard's 150M cap."},
    )
    concept_compile: bool = field(
        default=False,
        metadata={"help": "E37 concept read: compile the grouping of keys into concepts (same labels, a fixed "
                          "~50 ms less per step at 100M). Sets CONCEPT_COMPILE=1 for nn/concept_memory.py."},
    )
    objective_variant: str = field(
        default=OBJECTIVE_RECONSTRUCTION,
        metadata={"help": "One of: reconstruction, reconstruction+contrastive, prefix_suffix."},
    )
    contrastive_weight: float = field(
        default=0.3,
        metadata={"help": "Weight applied to the contrastive loss when enabled."},
    )
    contrastive_temperature: float = field(
        default=0.05,
        metadata={"help": "Temperature used by the in-batch contrastive loss."},
    )
    anchor_loss: bool = field(
        default=False,
        metadata={
            "help": "Enable the frozen-encoder per-token hidden-state anchor auxiliary (E03)."
        },
    )
    anchor_model_name: str = field(
        default="HuggingFaceTB/SmolLM2-135M",
        metadata={
            "help": "Frozen teacher whose per-token hidden states the concepts must reconstruct. "
            "Must share the model tokenizer (1:1 token alignment)."
        },
    )
    anchor_loss_weight: float = field(
        default=0.5,
        metadata={"help": "Weight lambda on the anchor MSE term added to the AR loss."},
    )
    anchor_standardize: bool = field(
        default=True,
        metadata={"help": "Per-token layer_norm of teacher targets before MSE (stable regression)."},
    )
    anchor_head_layers: int = field(
        default=2,
        metadata={
            "help": "Lean anchor head depth (PerceiverDecoderLayer blocks); keep small."
        },
    )
    backbone_model: Optional[str] = field(
        default=None,
        metadata={
            "help": "E10: HF id of the frozen pretrained decoder to graft concepts onto "
            "(e.g. google/gemma-3-1b-pt). None = the classic concept-encoder families."
        },
    )
    concept_block: int = field(
        default=512,
        metadata={
            "help": "E10: block size = write cadence and local token window. The graft "
            "aligns the backbone's sliding_window to this value (hub Gemma-3-1B "
            "ships 512; E17e uses 256)."
        },
    )
    concept_io_mode: str = field(
        default="global_kv",
        metadata={
            "help": "Backbone concept read/write mechanism: 'global_kv' keeps E10's "
            "single post-block write; 'shared_depth_recurrent' (E16) applies one tied "
            "write after each global concept-reading layer."
        },
    )
    read_concept_norm: bool = field(
        default=False,
        metadata={
            "help": "E10b: RMS-normalize recurrent concepts before the global-layer "
            "concept-read K/V projections."
        },
    )
    read_gate_init: float = field(
        default=0.0,
        metadata={"help": "E10c: raw tanh-gate initialization for every concept read."},
    )
    write_gate_init: float = field(
        default=0.0,
        metadata={"help": "E10c: raw tanh-gate initialization for the recurrent BiXT write."},
    )
    concept_read_mode: str = field(
        default="backbone_qkv",
        metadata={
            "help": "Concept read projections: backbone_qkv (legacy E17b) or dedicated."
        },
    )
    concept_read_placement: str = field(
        default="post_layer",
        metadata={
            "help": "Where the concept mix is added: post_layer (E17c sidecar after FFN) "
            "or attn_residual (E17d mix inside the attention residual before FFN)."
        },
    )
    inference_carry_policy: str = field(
        default="normal",
        metadata={
            "help": "Eval/generate carry policy when carry_policy is omitted: normal "
            "(keep previous-block tokens) or drop_after_first (concepts-only history)."
        },
    )
    tie_concept_writer: bool = field(
        default=True,
        metadata={"help": "Share one concept writer across global depths (legacy behavior)."},
    )
    concept_write_mode: str = field(
        default="additive",
        metadata={"help": "Concept state transition: additive or gated_replace."},
    )
    write_update_gate_init: float = field(
        default=0.25,
        metadata={"help": "Initial sigmoid update probability for gated replacement."},
    )
    memory_carry_dropout: float = field(
        default=0.0,
        metadata={"help": "Per-example probability of dropping prior-block token carry."},
    )
    memory_pressure_tokens: int = field(
        default=0,
        metadata={"help": "Early current-block targets upweighted under carry pressure."},
    )
    memory_pressure_weight: float = field(
        default=1.0,
        metadata={"help": "CE weight for pressured early targets (must be >=1)."},
    )
    lora_r: int = field(default=16, metadata={"help": "E10: LoRA rank on the backbone (0 = off)."})
    lora_alpha: int = field(default=32, metadata={"help": "E10: LoRA alpha."})
    lora_dropout: float = field(default=0.05, metadata={"help": "E10: LoRA dropout."})
    lora_targets: str = field(
        default="q_proj,k_proj,v_proj,o_proj",
        metadata={"help": "E10: comma-separated LoRA target module names."},
    )
    # ---- E18 Perceiver AR v2 family (nn/perceiver_ar_lm.py). Defaults keep every other
    # family byte-identical; only model_family='perceiver_ar' reads the par_* knobs.
    model_family: str = field(
        default="auto",
        metadata={
            "help": "auto (legacy selection via decoder_type/backbone_model) | perceiver_ar "
            "(E18 from-scratch one-global-read LM) | perceiver_concept (E22 encoder → concept array → "
            "latent transformer → segment-confined decoder). Both require objective_variant='causal_lm'."
        },
    )
    # ---- E22 Perceiver Concept LM family (nn/perceiver_concept_lm.py). Only read when
    # model_family='perceiver_concept'. Shared knobs: hidden_size, intermediate_size,
    # token_embedding_dim, num_kv_heads, head_dim, rope_theta, par_ngram_*, par_value_embed_dim,
    # logit_softcap, z_loss, use_liger, attn_backend, attn_pad_multiple, chunked_ce_block_size.
    pcl_enc_layers: int = field(default=6, metadata={"help": "E22: causal sliding-window encoder layers over tokens."})
    pcl_enc_window: int = field(default=512, metadata={"help": "E22: encoder attention window."})
    pcl_concept_ratio: int = field(default=16, metadata={"help": "E22: tokens per concept block (r)."})
    pcl_concept_slots: int = field(default=1, metadata={"help": "E22: learned-query slots per block (c)."})
    pcl_pool_pos_bias: bool = field(default=True, metadata={"help": "E22: learnable within-block positional bias on the pooling logits."})
    pcl_latent_layers: int = field(default=4, metadata={"help": "E22: causal transformer layers over the concept array."})
    pcl_latent_repeats: int = field(default=1, metadata={"help": "E22: weight-tied repeats of the latent stack (K; reasoning-depth knob)."})
    pcl_dec_layers: int = field(default=8, metadata={"help": "E22: decoder layers (segment-confined self-attn + concept cross-attn + SwiGLU)."})
    pcl_dec_segment: int = field(default=1024, metadata={"help": "E22: decoder segment (block mode) or sliding window (swa mode), in tokens."})
    pcl_dec_local: str = field(default="block", metadata={"help": "E22: 'block' = self-attn reset at segment boundaries (structural closure); 'swa' = sliding window."})
    pcl_concept_mode: str = field(default="full", metadata={"help": "E22: 'full' = decoder reads the concept array; 'none' = arm C control (no cross-attention)."})
    pcl_concept_xattn_scope: str = field(default="causal", metadata={"help": "E22/E23: 'causal' = a token reads every slot ending at or before it (incl. its own raw segment); 'exclusive' = only slots ending before its raw window (pure long-range channel)."})
    pcl_xattn_wo_init_std: float = field(default=0.0, metadata={"help": "Init std for the decoder cross-attention output projection. 0.0 = zero-init (E22 as run). >0 breaks the concept path's series cold start; measured 2.5x more information recovered on the symbolic far_copy probe."})
    pcl_pooler_wo_init_std: float = field(default=0.0, metadata={"help": "Init std for the pooler's learned-query output projection. 0.0 = zero-init (E22 as run), which leaves the write an order-free mean at init."})
    pcl_xattn_kv_heads: int = field(default=2, metadata={"help": "E22: kv-heads of the concept cross-attention."})
    pcl_enc_value_embed_layers: str = field(default="0,3", metadata={"help": "E22: encoder layers with a value embedding."})
    pcl_dec_value_embed_layers: str = field(default="0", metadata={"help": "E22: decoder layers with a value embedding."})
    par_mode: str = field(
        default="perceiver",
        metadata={"help": "E18: 'perceiver' (swa pre → 1 global → swa(N) stack) or 'dense' control."},
    )
    par_pre_layers: int = field(default=2, metadata={"help": "E18: sliding-window pre-encoder layers."})
    par_pre_window: int = field(default=1024, metadata={"help": "E18: pre-encoder window."})
    par_global_layers: int = field(default=1, metadata={"help": "E18: full-causal global read layers."})
    par_global_positions: str = field(
        default="",
        metadata={"help": "E18: comma list of absolute layer indices for the global read(s); empty = right after the pre-encoder. Must list par_global_layers entries."},
    )
    par_block: int = field(default=4096, metadata={"help": "E18: N — window of the stack layers."})
    num_attention_heads: Optional[int] = field(
        default=None, metadata={"help": "E18: query heads (default hidden_size // head_dim)."}
    )
    num_kv_heads: int = field(default=2, metadata={"help": "E18: GQA key/value heads."})
    head_dim: int = field(default=128, metadata={"help": "E18: per-head dim."})
    par_ngram_orders: str = field(default="2,3", metadata={"help": "E18: hashed n-gram orders."})
    par_ngram_buckets: int = field(default=131072, metadata={"help": "E18: buckets per n-gram table."})
    par_value_embed_layers: str = field(
        default="0,7,14", metadata={"help": "E18: layer indices receiving value embeddings."}
    )
    par_value_embed_dim: int = field(default=64, metadata={"help": "E18: value-embedding table dim."})
    par_nope_every: int = field(default=4, metadata={"help": "E18: every k-th stack layer has no RoPE (0=off)."})
    par_global_nope: bool = field(default=False, metadata={"help": "E18: global read(s) without RoPE (content-only retrieval, iRoPE-style)."})
    par_global_logit_scale: str = field(default="none", metadata={"help": "E18: 'log' = SSMax-style q *= s*log(n_visible) on the global read(s) (anti-dilution at long context)."})
    par_global_scale_ref: int = field(default=8192, metadata={"help": "E18: n_visible at which the log scale is 1 at init."})
    par_swa_sink: bool = field(default=False, metadata={"help": "E18: windowed layers may also attend to the document's first token (absolute-position signal for position-based retrieval)."})
    rope_theta: float = field(default=500000.0, metadata={"help": "E18: RoPE base."})
    attn_backend: str = field(default="flex", metadata={"help": "E18: sdpa | flex | flash."})
    attn_pad_multiple: int = field(
        default=2048, metadata={"help": "E18: pad S to a multiple (bounds flex recompiles)."}
    )
    logit_softcap: float = field(default=30.0, metadata={"help": "E18: tanh logit soft-cap (0=off)."})
    z_loss: float = field(default=1e-4, metadata={"help": "E18: z-loss coefficient."})
    use_liger: bool = field(default=True, metadata={"help": "E18: Liger fused linear CE when available."})
    block_attention_mode: str = field(
        default="causal", metadata={"help": "E18 hook: causal | bidirectional (E20)."}
    )
    write_back_hook: bool = field(default=False, metadata={"help": "E18 hook: add write_back_proj (E19)."})
    message_boundary_token_id: int = field(
        default=-1,
        metadata={"help": "E21: reserved id that splits sender|receiver (-1 = off, E18-loadable)."},
    )
    message_compress_ratio: int = field(
        default=16, metadata={"help": "E21: prefix tokens per exclusive slot."}
    )
    message_pool_remainder: bool = field(
        default=False, metadata={"help": "E21: pool the incomplete last sender block."}
    )
    message_slots_inplace: bool = field(
        default=False, metadata={"help": "E21: write slots into sender prefix positions (KV_LEN=S)."}
    )
    message_identity_slots: bool = field(
        default=False, metadata={"help": "E21: freeze mean-pool; bypass compressor u/delta."}
    )
    message_global_anchors: str = field(
        default="none",
        metadata={"help": "E21/E27: none | query_nbhd | query_side | type_marks | query_nbhd+type | key_spans."},
    )
    message_anchor_key_len: int = field(
        default=0, metadata={"help": "E27: key-span length for key_spans (0 = 2)."}
    )
    message_prefix_ae: bool = field(
        default=False, metadata={"help": "E26: weak prefix-block AE from exclusive slots."}
    )
    message_prefix_ae_weight: float = field(
        default=0.0, metadata={"help": "E26: λ on L_AE."}
    )
    message_prefix_ae_stopgrad_answer: bool = field(
        default=True, metadata={"help": "E26: compressor sees AE grads only (detach slots on the read)."}
    )
    # E31 latent memory on text (E31c). Defaults = off / the E31 suite values, so E18–E30 runs are unchanged.
    message_write: str = field(
        default="block_mean", metadata={"help": "E21 block_mean | E30 sw_perceiver | E31 latent_memory."}
    )
    message_raw_window: int = field(
        default=0, metadata={"help": "Global read's raw keys are a causal window of this many tokens (0 = full)."}
    )
    message_override: str = field(
        default="real",
        metadata={"help": "Train/eval with the notebook: real | none (E31c no-notebook control: raw window only)."},
    )
    lm_read: str = field(
        default="exclusive",
        metadata={"help": "E31c: exclusive (after QUERY only) | closed (every token reads the windows closed before it)."},
    )
    lm_context: str = field(default="page_bidir", metadata={"help": "E31: page_bidir | bixt."})
    lm_window: int = field(default=256, metadata={"help": "E31: window the notes are written from."})
    lm_stride: int = field(default=192, metadata={"help": "E31: window stride."})
    lm_latents: int = field(default=32, metadata={"help": "E31: latents per window."})
    lm_latent_dim: int = field(default=512, metadata={"help": "E31: latent width."})
    lm_heads: int = field(default=8, metadata={"help": "E31: latent read heads."})
    lm_writer_dim: int = field(default=256, metadata={"help": "E31: page-encoder width."})
    lm_enc_layers: int = field(default=2, metadata={"help": "E31: page-encoder layers (page_bidir)."})
    lm_rounds: int = field(default=2, metadata={"help": "E31: latent read rounds."})
    lm_reader_tokens: int = field(default=1, metadata={"help": "E31: reader entries per latent (champion: 1)."})
    lm_addr: str = field(default="none", metadata={"help": "E31: window_start | none (length-invariant)."})
    lm_slot_pos: str = field(
        default="reader", metadata={"help": "E31: read | boundary | scaled | mixed | reader (E31c text: NoPE slots)."}
    )
    lm_note_age: str = field(
        default="none", metadata={"help": "E33d: page distance on the note read, per-head slope: none | log | linear; "
                                          "E33e: rank (count of newer notes that match as well as the best one)."}
    )
    lm_note_age_unit: int = field(default=0, metadata={"help": "E33d: tokens per distance unit (0 = lm_stride)."})
    lm_note_rank_margin: float = field(default=1.0, metadata={"help": "E33e: match margin below the best note's score."})
    # E35 (model_family='a2a'): agent A = notebook writer + memory + transmitter, agent B = decoder; warm-started
    a2a_sender_init: str = field(default="", metadata={"help": "E35: notebook checkpoint for agent A's writer + token embedding."})
    a2a_receiver_init: str = field(default="", metadata={"help": "E35: decoder checkpoint for agent B."})
    a2a_msg_slots: int = field(default=16, metadata={"help": "E35: message vectors per transmission (K)."})
    a2a_tx_layers: int = field(default=2, metadata={"help": "E35: transmitter blocks."})
    a2a_tx_dim: int = field(default=512, metadata={"help": "E35: transmitter width."})
    a2a_tx_order: str = field(default="rank", metadata={"help": "E35: order among matching memory entries: rank | none."})
    a2a_tx_request: str = field(default="none", metadata={"help": "E35: none (broadcast) | question (B's question steers A's message)."})
    a2a_loss_on: str = field(default="all", metadata={"help": "E35: loss on all receiver tokens | answers only."})
    a2a_freeze_receiver: bool = field(default=False, metadata={"help": "E35: keep agent B frozen (only A learns)."})
    # E36 (model_family='frozen_reader'): a trained span writer read by a frozen pretrained decoder
    fr_reader: str = field(default="HuggingFaceTB/SmolLM2-360M", metadata={"help": "E36: frozen reader (Hub id)."})
    fr_writer_init: str = field(default="HuggingFaceTB/SmolLM2-135M", metadata={"help": "E36: the writer starts from this model's lower layers (same tokenizer as the reader)."})
    fr_writer_layers: int = field(default=3, metadata={"help": "E36: writer layers (SmolLM2-135M: 3 / 8 / 28 = 10.6M / 28.3M / 99.1M)."})
    fr_span: int = field(default=512, metadata={"help": "E36: tokens per memory entry (one vector)."})
    fr_mem_spans: int = field(default=8, metadata={"help": "E36: entries of earlier spans per continuation row."})
    fr_way: str = field(default="input", metadata={"help": "E36: input (one reader input position per entry) | kv (a key and value per reader layer)."})
    fr_recon_frac: float = field(default=0.2, metadata={"help": "E36: share of training steps that rebuild a span from its own entry."})
    fr_entry_positions: str = field(default="span_mid", metadata={"help": "E36: span_mid (entry at its span's middle position) | compact."})
    fr_proj_hidden: int = field(default=2048, metadata={"help": "E36: hidden width of the input-way projector."})
    fr_writer_pool: str = field(default="mean", metadata={"help": "E36: mean | attn (one learned query per head, starts as the mean)."})
    fr_objective: str = field(default="continuation", metadata={"help": "E36: continuation (S1 rows) | distill (S2 teacher matching on memory+target rows with mem_len)."})
    fr_passage_span: int = field(default=0, metadata={"help": "E36 S2: tokens per entry for passage rows (memory shorter than mem_spans*span); 0 = fr_span."})
    fr_init_checkpoint: str = field(default="", metadata={"help": "E36: warm start the writer and adapter from this E36 checkpoint (e.g. the curriculum writer)."})
    fr_curriculum: str = field(default="", metadata={"help": "E36: reconstruction-only phases before the main training, 'tokens:steps,...' e.g. 64:750,128:750,256:750,512:750."})
    lm_note_rank_sharp: float = field(default=2.0, metadata={"help": "E33e: steepness of the match gate."})
    lm_note_age_init: str = field(default="", metadata={"help": "E33g: per-head starting strengths of the note-order "
                                                                 "term, comma-separated (one value = every head)."})
    lm_note_age_learn: bool = field(default=True, metadata={"help": "E33g: False keeps the note-order strengths fixed."})
    lm_read_topk: int = field(default=0, metadata={"help": "E33n: each query and head reads only its k best visible "
                                                           "notes (chosen without gradient) plus the raw window; 0 = all."})
    message_loop_name_lens: float = field(default=0.0, metadata={"help": "E33q: weight of round r naming hop r's "
                                                                         "output word through the LM head (training)."})
    message_loop_feedback: str = field(default="none", metadata={"help": "E33q: none | soft (re-embed round r's "
                                                                          "LM-head distribution into round r+1)."})
    message_loop_feedback_temp: float = field(default=1.0, metadata={"help": "E33q: softmax temperature of the feedback."})
    message_loop_control: str = field(default="none", metadata={"help": "E33c: none | question (each loop round reads "
                                                                         "its next relation from the question; gate from 0)."})
    message_loop_control_window: int = field(default=48, metadata={"help": "E33c: tokens the control reads (up to t)."})
    message_loop_control_dim: int = field(default=128, metadata={"help": "E33c: control state width."})
    message_loop_control_heads: int = field(default=4, metadata={"help": "E33c: control heads (one pointer each)."})
    message_loop_control_words: str = field(default="embed", metadata={"help": "E33c: embed (input layer) | prelude "
                                                                                "(the words the control reads)."})
    lm_note_order_gate: bool = field(default=False, metadata={"help": "E33i: the order term × a learned per-position "
                                                                       "switch σ(w·x + b), w = 0, b = −2 at the start."})
    warm_start_skip: str = field(default="", metadata={"help": "Comma-separated name fragments of checkpoint weights NOT "
                                                                "loaded in a warm start (they keep their fresh init)."})
    train_only_params: str = field(default="", metadata={"help": "Comma-separated parameter-name prefixes that train; "
                                                                  "every other weight is frozen (2026-10-18 stage-W "
                                                                  "writer: memory_writer.). Empty = all train."})
    lm_note_rank_gate: str = field(default="own", metadata={"help": "E33g2: own | content (count matches by the "
                                                                     "strength-0 heads' mean score, for every head)."})
    lm_writer_input: str = field(default="table", metadata={"help": "Notebook writer input: table (shared token "
                                                                     "table) | embed (the decoder's whole input layer)."})
    lm_count_heads: int = field(default=0, metadata={"help": "E33h: count heads (summing read) on the global read; 0 = off."})
    lm_count_aux: float = field(default=0.0, metadata={"help": "E33k: weight of the count heads' sum matching the "
                                                               "true number of visits (count questions)."})
    lm_count_max: int = field(default=10, metadata={"help": "E33h: counts coded as a soft one-hot over 0..max."})
    lm_note_key: str = field(default="writer", metadata={"help": "E33p: writer | tied (a note's key = the writer-"
                                                                  "assignment-weighted mean of the reading layer's keys)."})
    lm_open: str = field(default="none", metadata={"help": "E33p: none | notes | pages — each query opens the raw "
                                                            "tokens of its best notes' members (or best pages)."})
    lm_open_k: int = field(default=0, metadata={"help": "E33p: notes (or pages) each query chooses."})
    lm_open_cap: int = field(default=512, metadata={"help": "E33p: opened raw tokens per query, at most."})
    lm_note_read: str = field(default="gist", metadata={"help": "E33t: gist | index (the notes only choose what opens; "
                                                                "they are not keys of the read)."})
    lm_filing: str = field(default="argmax", metadata={"help": "E33t: argmax | balanced (Sinkhorn-balanced filing, "
                                                               "at most lm_filing_cap tokens per note)."})
    lm_filing_iters: int = field(default=3, metadata={"help": "E33t: Sinkhorn iterations of the balanced filing."})
    lm_filing_cap: int = field(default=16, metadata={"help": "E33t: most tokens filed under one note."})
    lm_open_score: str = field(default="sum_softmax", metadata={"help": "E33t: sum_softmax | max_cos (cosine of query "
                                                                        "and note key, best query head)."})
    lm_open_new_per_pass: bool = field(default=False, metadata={"help": "E33t: a loop pass may not open notes the "
                                                                        "query opened in earlier passes."})
    lm_open_levels: int = field(default=1, metadata={"help": "E33t: 1 | 2 (pages first, then their notes)."})
    lm_open_pages: int = field(default=16, metadata={"help": "E33t: pages kept by the two-level search."})
    lm_sinks: int = field(default=0, metadata={"help": "E33t: learned empty slots in the catalogue read."})
    lm_index_loss: float = field(default=0.0, metadata={"help": "E33t: weight of the index loss."})
    lm_index_queries: int = field(default=256, metadata={"help": "E33t: sampled queries per row and pass."})
    lm_index_negatives: int = field(default=32, metadata={"help": "E33t: sampled unchosen notes per query."})
    par_global_read: str = field(default="dense", metadata={"help": "E33p: dense | lsa (LSA's released flat read on "
                                                                     "the global layer, nn/lsa_buckets.py) | concept "
                                                                     "(E37 concept memory, nn/concept_memory.py) | "
                                                                     "living (E39, nn/living_concepts.py)."})
    lsa_window: int = field(default=512, metadata={"help": "LSA read: raw window."})
    lsa_sinks: int = field(default=4, metadata={"help": "LSA read: first tokens of each document, always read."})
    lsa_block: int = field(default=512, metadata={"help": "LSA read: keys per clustered block."})
    lsa_bucket: int = field(default=8, metadata={"help": "LSA read: average keys per bucket."})
    lsa_pool: int = field(default=4, metadata={"help": "LSA read: neighbouring keys per pool."})
    lsa_bucket_cap: int = field(default=16, metadata={"help": "LSA read: most keys per bucket."})
    lsa_top_k: int = field(default=512, metadata={"help": "LSA read: keys each query takes beyond sinks and window."})
    lsa_width: int = field(default=0, metadata={"help": "LSA read: buckets each query ranks (0 = 2·top_k/bucket)."})
    concept_block: int = field(default=512, metadata={"help": "E37 concept memory: keys per clustered block."})
    concept_per_block: int = field(default=64, metadata={"help": "E37: concepts per block (balanced k-means)."})
    concept_iters: int = field(default=3, metadata={"help": "E37: k-means rounds."})
    concept_tau: float = field(default=0.05, metadata={"help": "E37: assignment temperature."})
    concept_sinks: int = field(default=4, metadata={"help": "E37: first tokens of each document, always read."})
    concept_top_k: int = field(default=512, metadata={"help": "E37: member tokens each query opens exactly."})
    concept_width: int = field(default=0, metadata={"help": "E37: concepts ranked for opening (0 = 2·top_k/size)."})
    concept_summaries: bool = field(default=True, metadata={"help": "E37: unopened concepts as summary entries."})
    concept_variance: bool = field(default=True, metadata={"help": "E37: second-order term in the summary logit."})
    concept_sum_len: int = field(default=0, metadata={
        "help": "E37: length scale of the summaries' weight past this row length (the training length; 0 = off)."})
    concept_reasoner_layers: int = field(default=0, metadata={"help": "E37: concept reasoner layers (0 = none)."})
    concept_reasoner_dim: int = field(default=512, metadata={"help": "E37: concept reasoner width."})
    concept_reasoner_heads: int = field(default=8, metadata={"help": "E37: concept reasoner heads."})
    concept_reasoner_loops: int = field(default=2, metadata={"help": "E37: concept reasoner loops."})
    concept_tree: bool = field(default=False, metadata={
        "help": "E41 (nn/concept_tree.py): levels of summaries above the concept read's concepts and a top-down "
                "read. Needs par_global_read concept. With every node followed it is the concept read."})
    tree_probes: int = field(default=8, metadata={"help": "E41: nodes per container at every level >= 2."})
    tree_fan: int = field(default=8, metadata={"help": "E41: child containers per container (level >= 3)."})
    tree_follow: int = field(default=0, metadata={
        "help": "E41: nodes a query follows per level outside training (0 = all, the flat read)."})
    tree_route: str = field(default="lookahead", metadata={
        "help": "E41: the choice's score: lookahead (a node's summed concept mass) | descent (its own estimate)."})
    tree_row_mix: str = field(default="", metadata={
        "help": "E41: shares of training rows read 'as normal,bounded,cut' (e.g. 0.4,0.2,0.4); empty = all normal."})
    tree_row_mix_end: str = field(default="", metadata={
        "help": "E41 (2026-12-01): the row mix at the last training step; the shares move linearly from "
                "tree_row_mix at the first step (empty = tree_row_mix throughout)."})
    tree_gap_weight: float = field(default=0.0, metadata={
        "help": "E41 (2026-12-02): the summaries-only (cut) rows' next-token loss weighted per token by "
                "min(exp(gap), this cap), gap = the token's summaries-only loss minus the normal read's (a no-grad "
                "second pass); the weights are scaled to mean 1 (0 = off)."})
    tree_anchor_kl: float = field(default=0.0, metadata={
        "help": "E41 (2026-12-02): weight of the next-token KL from a frozen copy of the starting model (read the "
                "tests' normal way) to the rows not read summaries-only, at tree_anchor_positions positions per row "
                "(0 = off)."})
    tree_anchor_positions: int = field(default=1024, metadata={
        "help": "E41: positions per row the tree_anchor_kl KL is taken at."})
    tree_row_draw: str = field(default="row", metadata={
        "help": "E41: the read is drawn per row, or per step (the same on every row and card: steps of cut rows "
                "are then fast on every card)."})
    tree_train_follow: int = field(default=16, metadata={"help": "E41: nodes followed per level in a bounded row."})
    tree_reasoner_layers: int = field(default=0, metadata={"help": "E41: reasoner layers over the tree (0 = none)."})
    tree_reasoner_dim: int = field(default=512, metadata={"help": "E41: reasoner width."})
    tree_reasoner_heads: int = field(default=8, metadata={"help": "E41: reasoner heads."})
    tree_reasoner_loops: int = field(default=2, metadata={"help": "E41: reasoner loops."})
    tree_plan: bool = field(default=False, metadata={
        "help": "E41: the reasoner's plan vector per block, added to the token stream (zero at the start)."})
    tree_reasoner_keys: bool = field(default=True, metadata={
        "help": "E41: the reasoner also corrects the summaries' keys (False: values only)."})
    tree_aux_detach: bool = field(default=False, metadata={
        "help": "E41: the next-concept prediction trains its own layers only (no gradient into the reasoned states)."})
    tree_plan_from: str = field(default="state", metadata={
        "help": "E41: the plan is read from the reasoned state, or from the next-concept predictor's layer (pred)."})
    tree_predict_ahead: int = field(default=1, metadata={
        "help": "E41: the block the next-concept prediction is about (b + this; 2 = the block that reads the plan)."})
    tree_wide: bool = field(default=False, metadata={
        "help": "E41 wide summaries: a learned linear read of a node's mean state gives every query head its own "
                "value slice (64 numbers per summary become heads x 64); zero at the start."})
    tree_scan: bool = field(default=False, metadata={
        "help": "E41: tokens are opened from the best concepts of the whole row (every concept scored, the concept "
                "read's choice); the followed nodes bound the summaries only. Walking down by a node's own estimate "
                "loses single facts on long rows (a node of thousands of tokens averages them away)."})
    tree_rerank: int = field(default=0, metadata={
        "help": "E41 (with tree_scan and tree_sparse): the scan's best n concepts are put in the order of their best "
                "member token's own score for the query, and the best concept_width of those open tokens (0: the "
                "summary's estimate alone decides)."})
    tree_sparse: bool = field(default=False, metadata={
        "help": "E41 top-down read: a query scores only the children of the nodes it followed, so a bounded read "
                "costs the same per query at any row length (rows of 262,144 tokens and beyond). Training rows are "
                "then all bounded (an as-normal row follows 4 x tree_train_follow) and chosen by descent."})
    tree_token_update: bool = field(default=False, metadata={
        "help": "E41: opened tokens carry their concept's value correction."})
    tree_next_concept: float = field(default=0.0, metadata={
        "help": "E41: weight of the next-concept loss (the reasoner predicts the next block's concept codes)."})
    tree_codes_coarse: int = field(default=1024, metadata={"help": "E41: codebook size of the level-2 nodes."})
    tree_codes_fine: int = field(default=4096, metadata={"help": "E41: codebook size of the concepts."})
    tree_code_dim: int = field(default=64, metadata={"help": "E41: width of the codes' fixed random projection."})
    tree_route_loss: float = field(default=0.0, metadata={
        "help": "E41: weight of the route loss (a node's own estimate regresses its concepts' summed estimate)."})
    tree_route_queries: int = field(default=256, metadata={"help": "E41: queries per row the route loss samples."})
    tree_sum_distill: float = field(default=0.0, metadata={
        "help": "E41 summary distillation (2026-11-29, the summary stage): weight of a second, summaries-only read of "
                "every training row (cut at a drawn level, no tokens opened) whose reading-layer output regresses the "
                "normal read's output (stop-gradient; relative squared error at positions with a far past). With the "
                "body frozen it trains only the summary writer, as DeepSeek-V3.2's indexer warm-up trains the cheap "
                "read to imitate the full one. Top-down (tree_sparse) read only."})
    tree_kl_distill: float = field(default=0.0, metadata={
        "help": "E41 summary distillation by the next-token distribution (2026-11-29, KV-Distill / Cartridges): weight "
                "of a second forward of every training row with every tree read summaries-only (cut at a drawn level, "
                "no token opened); at tree_kl_positions positions with a far past its next-token distribution is "
                "pulled toward the normal forward's (stop-gradient; 0.6 forward + 0.4 reverse KL). About doubles the "
                "step's cost."})
    tree_kl_positions: int = field(default=1024, metadata={"help": "E41: positions per row the KL distillation scores."})
    tree_kl_split: bool = field(default=False, metadata={
        "help": "E41 (2026-12-01): the KL student pass runs and backpropagates after the normal pass's backward "
                "(the trainer's second backward), so the two passes' activations never coexist; one GPU only. "
                "Every weight training with both passes at once did not fit 64k rows on a 24 GB card."})
    tree_closed_read: str = field(default="drawn", metadata={
        "help": "E41 (2026-11-30): the read of the summaries-only training reads (tree_row_mix's cut rows, "
                "tree_kl_distill's student, tree_sum_distill's second read). drawn: a cut level drawn per row, with its bound tied to it (the "
                "every-level cut always follows tree_train_follow / 4 nodes); sumonly: the release tests' "
                "summaries-only read (every level, tree_follow nodes, no token opened)."})
    tree_carry: int = field(default=0, metadata={
        "help": "E42: the trained carry - every pass of the looped reading layer also reads the first n tokens each "
                "earlier pass of the same forward opened (gradient through their keys and values; the choice stays "
                "discrete). 0 = off. Pass-indexed store, safe under gradient checkpointing."})
    tree_carry_mode: str = field(default="add", metadata={
        "help": "E42: add (beside the pass's own choice) | replace (passes >= tree_carry_upto read only the first "
                "passes' places)."})
    tree_carry_upto: int = field(default=2, metadata={"help": "E42: with replace, the passes that choose."})
    think_loop_layers: int = field(default=0, metadata={
        "help": "E42: layers of the thinking loop, the upper block run T times with tied weights (0 = off)."})
    think_loop_start: int = field(default=-1, metadata={
        "help": "E42: the thinking loop's first layer (-1: total - think_loop_layers - 2, a two-layer coda)."})
    think_loop_rounds: int = field(default=1, metadata={
        "help": "E42: T at training (fixed) or the largest T (uniform)."})
    think_loop_draw: str = field(default="fixed", metadata={
        "help": "E42: fixed | uniform (T ~ U{1..think_loop_rounds} per training forward, the same on every card)."})
    norm_cast_weight: bool = field(default=False, metadata={
        "help": "E42 speed: RMS norms cast their weight to the input's dtype so the fused kernel runs under bf16 "
                "autocast (a float32 weight falls back to five elementwise kernels)."})
    think_loop_eval_rounds: int = field(default=0, metadata={
        "help": "E42: T at evaluation (0 = think_loop_rounds)."})
    kd_teacher: str = field(default="", metadata={
        "help": "E42a: next-token distillation from this frozen teacher (a Hub id or a folder; it must use the "
                "student's tokenizer, e.g. ByteDance/Ouro-1.4B for SmolLM2's); nn/kd_teacher.py."})
    kd_weight: float = field(default=0.0, metadata={
        "help": "E42a: weight of KL(teacher || student) added to the loss (0 = off)."})
    kd_positions: int = field(default=1024, metadata={"help": "E42a: positions per row the KL is taken at."})
    kd_teacher_loops: int = field(default=0, metadata={
        "help": "E42a: a looped teacher's passes (Ouro's total_ut_steps; 0 = its own)."})
    kd_loop_matched: bool = field(default=False, metadata={
        "help": "E42a: a T-pass student forward is pulled toward the teacher's exit after T passes (the last exit "
                "when T is larger) instead of always the last exit."})
    kd_loop_offset: int = field(default=0, metadata={
        "help": "E42a: with kd_loop_matched, a T-pass forward is pulled toward the exit after T + offset passes."})
    par_depth_mix: str = field(default="none", metadata={
        "help": "E40 (nn/depth_mix.py): none | read (GRN-v3 query/key/value depth mixes on the reading layer's runs) "
                "| dca2 (2-DCA on every layer run). Identity at initialisation, so a warm start is unchanged."})
    living_stride: int = field(default=512, metadata={"help": "E39 living concepts: tokens per stride."})
    living_span_max: int = field(default=16, metadata={"help": "E39: longest span, tokens."})
    living_span_cap: int = field(default=128, metadata={"help": "E39: most spans per stride."})
    living_span_target: float = field(default=8.0, metadata={"help": "E39: mean span length θ is held at."})
    living_found_target: float = field(default=0.125, metadata={"help": "E39: share of spans founding (λ's target)."})
    living_keep: int = field(default=32, metadata={"help": "E39: concepts kept by the first level of the search."})
    living_width: int = field(default=256, metadata={"help": "E39: spans a query opens, at most."})
    living_levels: int = field(default=2, metadata={"help": "E39: 1 = spans only, 2 = spans + document concepts."})
    living_search: str = field(default="two_level", metadata={"help": "E39: two_level | flat (test switch)."})
    living_score: str = field(default="match", metadata={"help": "E39: match | mass (+ log n; test switch)."})
    living_servo: bool = field(default=True, metadata={"help": "E39: θ and λ held by controllers in training."})
    living_theta: float = field(default=0.49, metadata={"help": "E39: starting cut threshold (P1)."})
    living_lam: float = field(default=0.65, metadata={"help": "E39: starting join threshold (P3)."})
    living_servo_step: float = field(default=1e-3, metadata={"help": "E39: a threshold's largest move per forward."})
    par_cut_gap_min: int = field(default=0, metadata={"help": "E37c: shortest gap between training cuts, tokens."})
    par_cut_gap_max: int = field(default=0, metadata={
        "help": "E37c two-agent split training: longest gap between cuts (0 = no cuts). Gaps are log-uniform in "
                "[min, max]; a local layer reads its own side of a cut only, the reading layer the whole document."})
    par_cut_prob: float = field(default=1.0, metadata={"help": "E37c: share of training rows that are cut."})
    message_loop_rounds: int = field(default=1, metadata={"help": "E33a: tied [global read + local] loops (1 = off)."})
    message_loop_exit_aux: float = field(default=0.0, metadata={"help": "E33a: weight of each earlier loop exit."})
    message_loop_exit_targets: str = field(
        default="answer", metadata={"help": "E33a: answer (= next token in text) | progress (exam scaffold)."}
    )
    message_loop_exit_mask: str = field(
        default="all", metadata={"help": "Text multi-hop: loop exits score all labels | answers (first answer tokens)."}
    )
    message_loop_read_aux: float = field(
        default=0.0, metadata={"help": "Text multi-hop: weight of the per-round read target (needs read_targets data)."}
    )
    lm_readback_aux: float = field(
        default=0.0, metadata={"help": "Text multi-hop: weight of the note read-back (each note's value names its tokens)."}
    )
    lm_key_grad: str = field(
        default="full", metadata={"help": "Text multi-hop: full | detach (key-side losses do not move what a latent reads) | address (detach + the key's own read)."}
    )
    message_loop_read_target: str = field(
        default="page", metadata={"help": "Text multi-hop: read target on a page's notes | the span's own notes (note)."}
    )


@dataclass
class LossArguments:
    concept_losses: Optional[str] = field(
        default="none",
        metadata={
            "help": f"Space-separated concept losses or 'none'. "
            f"Available: {get_available_losses()}"
        },
    )
    loss_weight: float = field(
        default=0.02,
        metadata={"help": "Shared fixed weight distributed over enabled concept losses."},
    )
    uniformity_temperature: float = field(default=2.0)
    concept_loss_warmup_steps: int = field(default=0)

    def to_loss_config(self) -> LossConfig:
        if self.concept_losses is None or self.concept_losses.lower() == "none":
            return LossConfig.disabled()

        losses = self.concept_losses.split()
        per_loss_weight = self.loss_weight / len(losses) if losses else 0.0
        loss_weights = {"task": 1.0, **{loss_name: per_loss_weight for loss_name in losses}}
        loss_params = {}

        if "uniformity" in losses or "combined" in losses:
            loss_params["uniformity"] = {"temperature": self.uniformity_temperature}
            loss_params["combined"] = {"temperature": self.uniformity_temperature}

        return LossConfig(
            concept_losses=losses,
            weighting_strategy="fixed",
            loss_weights=loss_weights,
            loss_params=loss_params,
            warmup_steps=self.concept_loss_warmup_steps,
        )


@dataclass
class DataTrainingArguments:
    dataset_name: str = field(default="JeanKaddour/minipile")
    dataset_name_subset: Optional[str] = field(default=None)
    dataset_mix: Optional[str] = field(
        default=None,
        metadata={
            "help": "Name of a registered multi-dataset mix in "
            "data.dataset_preprocess.DATASET_MIXES (e.g. 'long_2k_base_v1'). When set, "
            "overrides dataset_name/dataset_name_subset and interleaves the mix."
        },
    )
    dataset_mix_recipe: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path or id of a JSON mix recipe (data/mix_recipes/*.json). "
            "Preferred over dataset_mix for configurable long-context pretraining."
        },
    )
    dataset_mix_weight_override: Optional[str] = field(
        default=None,
        metadata={
            "help": "Optional JSON object that overrides source weights at runtime, "
            'e.g. \'{"finepdfs_100BT":0.6,"fineweb_edu":0.2,"finemath_3plus":0.2}\'.'
        },
    )
    bin_manifest: Optional[str] = field(
        default=None,
        metadata={
            "help": "E33n: JSON manifest of GPT-2 token shards (.bin, modded-nanogpt format) read by "
            "data/bin_token_dataset.py — fixed rows of max_seq_length with per-token doc_ids ('stream' rows for the "
            "FineWeb-Edu trunk, 'doc' rows for the LongDocs decay). Replaces every other data route when set."
        },
    )
    flow_every: int = field(
        default=0,
        metadata={"help": "E33p instrumentation: every N optimizer steps, log training dynamics (flow/, grad/, upd/, "
                          "read/, select/, writer/, lens/; training/flow_callback.py). 0 = off."},
    )
    snapshot_every: int = field(
        default=0,
        metadata={"help": "E33p: save model weights every N optimizer steps to output_dir/snapshots/step_N "
                          "(for evaluation/flow_probe.py). 0 = off."},
    )
    max_train_hours: float = field(
        default=0.0,
        metadata={
            "help": "Wall-clock budget for this invocation (0 = none). When it runs out the trainer saves a "
            "checkpoint, skips the final save and exits with code 3; rerun with --resume_from_checkpoint to "
            "continue (heat-limited bursts on Polonez, interruptible machines)."
        },
    )
    pretokenized_manifest: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to a manifest JSON written by scripts/pretokenize_mix.py. "
            "If set, loads pre-tokenized sources via load_from_disk (instant, no download). "
            "Overrides dataset_mix/dataset_mix_recipe when present."
        },
    )
    cogito_probe_id: Optional[str] = field(
        default=None,
        metadata={
            "help": "E28/E29/E19: Hub id or family (bits|bind|arith|props). "
            "load_dataset('ksopyla/cogito-probe-*'), then filter seq_len/variant. "
            "Overrides mix/manifest when set. Prefer Hub over local generate."
        },
    )
    cogito_probe_seq_len: int = field(
        default=1024,
        metadata={"help": "CogitoProbe seq_len filter (1024 or 4096 for Wave B; not 32k)."},
    )
    cogito_probe_variant: str = field(
        default="fixed",
        metadata={"help": "CogitoProbe variant filter: fixed | scaled."},
    )
    cogito_probe_task: Optional[str] = field(
        default=None,
        metadata={"help": "Optional CogitoProbe task filter (e.g. hop_friend_place, subexpr)."},
    )
    preserve_precomputed_labels: bool = field(
        default=False,
        metadata={
            "help": "For causal_lm manifests, preserve each row's precomputed sparse labels "
            "instead of mirroring input_ids. Default false reproduces E10."
        },
    )
    loss_span_markers: str = field(
        default="",
        metadata={
            "help": "E18b: 'start_id,end_id' — rows containing start_id get labels only inside "
            "START..END spans (dense-label retrieval rows sharing a manifest with LM shards); "
            "other rows stay plain LM. Exclusive with preserve_precomputed_labels."
        },
    )
    batch_packing_mode: str = field(
        default="none",
        metadata={
            "help": "Training pad-reduction mode: 'none', 'length_group' or 'pack'. "
            "Length grouping preserves rows and only reorders examples inside bounded "
            "shuffled windows. 'pack' concatenates whole documents into max_seq_length "
            "sequences with per-token doc_ids (model masks cross-document attention); "
            "requires a model family whose forward accepts doc_ids (perceiver_ar)."
        },
    )
    length_group_mega_batch_mult: int = field(
        default=20,
        metadata={
            "help": "Sortish window multiplier. Each shuffled window contains this many "
            "(per-device batch × gradient accumulation) examples before sorting by length."
        },
    )
    tokenizer_name: str = field(default="answerdotai/ModernBERT-base")
    max_seq_length: int = field(default=512)
    test_size_percent: float = field(default=0.1)
    max_eval_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": "Optional deterministic cap for training-time evaluation. "
            "Final evaluation should use the full frozen held-out protocol."
        },
    )
    dataset_cache_dir: Optional[str] = field(default=None)
    deletion_rate: float = field(default=0.6)
    train_num_proc: int = field(default=8)
    test_num_proc: int = field(default=4)
    prefix_ratio_min: float = field(default=0.3)
    prefix_ratio_max: float = field(default=0.5)
    min_prefix_content: int = field(default=5)
    min_suffix_content: int = field(default=10)
    split_strategy: str = field(default="sentence_boundary")

    def __post_init__(self) -> None:
        valid_modes = {"none", "length_group", "pack"}
        if self.batch_packing_mode not in valid_modes:
            raise ValueError(
                f"batch_packing_mode must be one of {sorted(valid_modes)}, "
                f"got {self.batch_packing_mode!r}."
            )
        if self.length_group_mega_batch_mult < 1:
            raise ValueError("length_group_mega_batch_mult must be positive.")
        if self.loss_span_markers.strip():
            parts = [x.strip() for x in self.loss_span_markers.split(",") if x.strip()]
            if len(parts) != 2 or not all(x.lstrip("-").isdigit() for x in parts):
                raise ValueError("loss_span_markers must be 'start_id,end_id' (two integers).")
            if int(parts[0]) == int(parts[1]) or min(int(parts[0]), int(parts[1])) < 0:
                raise ValueError("loss_span_markers must be two distinct non-negative ids.")
            if self.preserve_precomputed_labels:
                raise ValueError("loss_span_markers and preserve_precomputed_labels are mutually exclusive.")
        if self.batch_packing_mode in ("length_group", "pack") and not self.pretokenized_manifest:
            raise ValueError(
                f"batch_packing_mode={self.batch_packing_mode!r} requires --pretokenized_manifest "
                "so cached lengths stay aligned with the interleaved dataset."
            )


@dataclass
class OptimizerArguments:
    """Optimizer family and Muon-specific fallback parameters."""

    loss_step_token_mean: bool = field(
        default=False,
        metadata={
            "help": "E37 SFT: the next-token CE is the token mean over the whole optimizer step (CE summed over "
            "the step's target tokens on every process, divided by their count), as torchtitan trains, instead "
            "of the mean of per-micro-batch means. Matters when rows carry uneven numbers of targets (answer-"
            "masked rows). z-loss and auxiliary losses keep their weighting. Needs a forward with ce_norm "
            "(perceiver_ar). Default off: trunk, decay and every earlier run unchanged."
        },
    )
    optimizer: str = field(
        default="adam",
        metadata={
            "help": "Optimizer family: 'adam' (HF adamw_torch_fused) or "
            "'muon' (nn.muon.Muon)."
        },
    )
    concept_memory_lr: Optional[float] = field(
        default=None,
        metadata={
            "help": "E10d: optional AdamW LR for concept_init, write head, read gates, "
            "and read norms. None keeps the existing single-LR optimizer path."
        },
    )
    muon_adamw_lr: float = field(
        default=2e-3,
        metadata={
            "help": "Muon only: AdamW LR for the non-orthogonalized fallback params "
            "(embeddings, lm_head, norms, biases). The matrix LR is --learning_rate."
        },
    )
    muon_momentum: float = field(
        default=0.95,
        metadata={"help": "Muon only: momentum coefficient for the Muon momentum buffer."},
    )
    muon_follow_schedule: bool = field(
        default=False,
        metadata={"help": "Muon only: the AdamW fallback LR follows the LR schedule (warm-up, decay). Default off: "
                          "constant fallback LR, as every Muon run before 2026-11-14."},
    )
    depth_mix_lr: Optional[float] = field(
        default=None,
        metadata={"help": "E40, Muon only: AdamW LR of the depth-mix weights (`depth_mix.*`), constant, no weight "
                          "decay. None: they share the AdamW fallback's rate and decay."},
    )
    tree_reasoner_lr: Optional[float] = field(
        default=None,
        metadata={"help": "E41, Muon only: AdamW LR of the tree reasoner's weights (`tree_reasoner.*`), constant, no "
                          "weight decay (a retrofit, where the body trains at tiny rates). None: they train as the "
                          "body does (Muon on the matrices), the setting of a full stage."},
    )
    muon_decay_1d: bool = field(
        default=True,
        metadata={"help": "Muon only: weight decay on 1-D params (norms, biases). False: no decay there, as HF AdamW."},
    )


def validate_training_configuration(
    model_args: ModelArguments,
    loss_args: LossArguments,
) -> tuple[bool, bool]:
    """Validate objective/family compatibility and return `(is_causal_ar, is_backbone)`."""
    if model_args.objective_variant not in VALID_OBJECTIVES:
        raise ValueError(
            f"Unknown objective_variant: {model_args.objective_variant}. "
            f"Expected one of {sorted(VALID_OBJECTIVES)}."
        )
    if model_args.decoder_type not in VALID_DECODER_TYPES:
        raise ValueError(
            f"Unknown decoder_type: {model_args.decoder_type}. "
            f"Expected one of {sorted(VALID_DECODER_TYPES)}."
        )

    is_causal_ar = model_args.decoder_type == DECODER_CAUSAL_AR
    is_backbone = model_args.backbone_model is not None
    model_family = getattr(model_args, "model_family", "auto")
    if model_family not in {"auto", "perceiver_ar", "perceiver_concept", "a2a", "frozen_reader"}:
        raise ValueError(
            f"Unknown model_family: {model_family!r} (expected 'auto', 'perceiver_ar', 'perceiver_concept', 'a2a' "
            "or 'frozen_reader')."
        )
    if model_family == "a2a" and not (model_args.a2a_sender_init and model_args.a2a_receiver_init):
        raise ValueError("model_family='a2a' needs --a2a_sender_init and --a2a_receiver_init (warm-started agents).")
    if model_family in {"perceiver_ar", "perceiver_concept", "a2a", "frozen_reader"}:
        if model_args.objective_variant != OBJECTIVE_CAUSAL_LM:
            raise ValueError(f"model_family={model_family!r} requires objective_variant='causal_lm'.")
        if is_backbone:
            raise ValueError(f"model_family={model_family!r} is a from-scratch family; do not set backbone_model.")
        if model_args.anchor_loss:
            raise ValueError(f"anchor_loss is not supported by the {model_family} family.")
        if loss_args.concept_losses and loss_args.concept_losses.lower() != "none":
            raise ValueError(f"concept_losses are not wired into the {model_family} family.")
        if model_family == "perceiver_concept":
            if model_args.pcl_dec_local not in {"block", "swa"}:
                raise ValueError("pcl_dec_local must be 'block' or 'swa'.")
            if model_args.pcl_concept_mode not in {"full", "none"}:
                raise ValueError("pcl_concept_mode must be 'full' or 'none'.")
            if model_args.pcl_concept_xattn_scope not in {"causal", "exclusive"}:
                raise ValueError("pcl_concept_xattn_scope must be 'causal' or 'exclusive'.")
            for name in ("pcl_xattn_wo_init_std", "pcl_pooler_wo_init_std"):
                if getattr(model_args, name) < 0.0:
                    raise ValueError(f"{name} must be >= 0.0 (0.0 = zero-init).")
        # The E18 / E22 families are neither the concept-AR nor the backbone family.
        return False, False
    if is_backbone and model_args.objective_variant != OBJECTIVE_CAUSAL_LM:
        raise ValueError(
            "backbone_model (E10) requires objective_variant='causal_lm'; "
            f"got {model_args.objective_variant!r}."
        )
    if model_args.objective_variant == OBJECTIVE_CAUSAL_LM and not is_backbone:
        raise ValueError("objective_variant='causal_lm' requires --backbone_model (E10).")
    if is_backbone and model_args.anchor_loss:
        raise ValueError("anchor_loss is not supported by the backbone-concept family.")
    if is_backbone and loss_args.concept_losses and loss_args.concept_losses.lower() != "none":
        raise ValueError("concept_losses are not wired into the backbone-concept family (E10).")
    if is_backbone and model_args.model_name_or_path:
        raise ValueError(
            "model_name_or_path warm-start is the concept-encoder path; the backbone family "
            "initializes from backbone_model directly."
        )
    if is_causal_ar and model_args.objective_variant == OBJECTIVE_RECONSTRUCTION_CONTRASTIVE:
        raise ValueError(
            "decoder_type='causal_ar' supports objective_variant='reconstruction' or "
            f"'prefix_suffix' (got {model_args.objective_variant!r}). "
            "The contrastive path is perceiver-only."
        )
    if not is_causal_ar and model_args.objective_variant == OBJECTIVE_PREFIX_SUFFIX:
        raise ValueError("objective_variant='prefix_suffix' requires decoder_type='causal_ar'.")
    if model_args.anchor_loss:
        if not is_causal_ar:
            raise ValueError("anchor_loss=True requires decoder_type='causal_ar' (E03).")
        if model_args.objective_variant != OBJECTIVE_RECONSTRUCTION:
            raise ValueError(
                "anchor_loss=True is scoped to objective_variant='reconstruction' (E03 v1); "
                f"got {model_args.objective_variant!r}."
            )
    return is_causal_ar, is_backbone
