"""Model, data, collator, and identity factories for concept pretraining."""

import json
import os
import re
from datetime import datetime

import torch
from transformers import AutoConfig, logging

from data.data_collators import (
    DataCollatorForCausalLM,
    DataCollatorForPrefixGeneration,
    DataCollatorForTSDAE,
)
from data.dataset_preprocess import (
    load_and_preprocess_dataset_mix,
    load_and_preprocess_text_dataset,
    load_cogito_probe,
    load_pretokenized_mix,
)
from nn.backbone_concept_lm import BackboneConceptConfig, BackboneConceptLM
from nn.concept_encoder import ConceptEncoderConfig
from nn.concept_encoder_perceiver import (
    ConceptEncoderForConditionalLM,
    ConceptEncoderForDenoisingPerceiver,
)
from training.concept_pretraining_args import (
    DataTrainingArguments,
    ModelArguments,
)
from training.concept_pretraining_objectives import (
    DECODER_CAUSAL_AR,
    OBJECTIVE_CAUSAL_LM,
    OBJECTIVE_PREFIX_SUFFIX,
    OBJECTIVE_RECONSTRUCTION,
    OBJECTIVE_RECONSTRUCTION_CONTRASTIVE,
)
from training.utils_training import (
    WandbRunIdentity,
    broadcast_object,
    build_perceiver_wandb_identity,
)


logger = logging.get_logger("training.train_concept_pretraining")


def align_special_tokens_for_training(model, tokenizer) -> dict:
    """Align Trainer-facing model configs to canonical scalar tokenizer ids."""
    changes = {}
    for name in ("pad_token_id", "bos_token_id", "eos_token_id"):
        token_id = getattr(tokenizer, name, None)
        if token_id is None:
            continue
        for config_name, config in (
            ("config", getattr(model, "config", None)),
            ("generation_config", getattr(model, "generation_config", None)),
        ):
            if config is None:
                continue
            previous = getattr(config, name, None)
            if previous != token_id:
                changes[f"{config_name}.{name}"] = {"from": previous, "to": token_id}
                setattr(config, name, token_id)
    return changes


def build_perceiver_denoise_config(
    tokenizer,
    model_args: ModelArguments,
    data_args: DataTrainingArguments,
) -> ConceptEncoderConfig:
    objective_name = "denoising_full_reconstruction"
    if model_args.objective_variant == OBJECTIVE_RECONSTRUCTION_CONTRASTIVE:
        objective_name = "denoising_full_reconstruction_contrastive"
    elif model_args.objective_variant == OBJECTIVE_PREFIX_SUFFIX:
        objective_name = "ar_prefix_suffix_generation"
    is_causal_ar = model_args.decoder_type == DECODER_CAUSAL_AR
    checkpoint_family = "concept_ar" if is_causal_ar else "perceiver_denoise"
    canonical_single_eval_mode = "weighted_pool" if is_causal_ar else "via_decoder"
    if is_causal_ar and model_args.objective_variant == OBJECTIVE_RECONSTRUCTION:
        objective_name = "ar_denoising_reconstruction"

    anchor_teacher_hidden = None
    if model_args.anchor_loss:
        teacher_cfg = AutoConfig.from_pretrained(model_args.anchor_model_name)
        anchor_teacher_hidden = teacher_cfg.hidden_size
        if teacher_cfg.vocab_size != len(tokenizer):
            raise ValueError(
                "anchor_loss requires the model tokenizer to match the teacher vocab for "
                f"1:1 token alignment: tokenizer has {len(tokenizer)} tokens but "
                f"{model_args.anchor_model_name} has {teacher_cfg.vocab_size}. "
                f"Use TOKENIZER_NAME={model_args.anchor_model_name} "
                "(or a same-vocab tokenizer)."
            )

    return ConceptEncoderConfig(
        vocab_size=len(tokenizer),
        concept_num=model_args.concept_num,
        hidden_size=model_args.hidden_size,
        token_embedding_dim=model_args.token_embedding_dim,
        num_hidden_layers=model_args.num_hidden_layers,
        num_attention_heads=8,
        intermediate_size=model_args.intermediate_size,
        hidden_act=model_args.hidden_act,
        max_sequence_length=data_args.max_seq_length,
        concept_position_type=model_args.concept_position_type,
        pad_token_id=tokenizer.pad_token_id,
        mask_token_id=tokenizer.mask_token_id,
        cls_token_id=tokenizer.cls_token_id,
        sep_token_id=tokenizer.sep_token_id,
        bos_token_id=getattr(tokenizer, "bos_token_id", None),
        eos_token_id=tokenizer.eos_token_id,
        unk_token_id=tokenizer.unk_token_id,
        tie_word_embeddings=model_args.token_embedding_dim == model_args.hidden_size,
        tokenizer_name=data_args.tokenizer_name,
        use_bixt=model_args.use_bixt,
        bixt_token_ffn=model_args.bixt_token_ffn,
        decoder_posonly=not is_causal_ar,
        decoder_num_layers=model_args.decoder_num_layers,
        decoder_type=model_args.decoder_type,
        decoder_pos_type=model_args.decoder_pos_type,
        decoder_word_dropout=model_args.decoder_word_dropout,
        decoder_context_window=model_args.decoder_context_window,
        decoder_attn_impl=getattr(model_args, "decoder_attn_impl", "sdpa"),
        decoder_attn_chunk_size=getattr(model_args, "decoder_attn_chunk_size", 2048),
        chunked_ce_block_size=getattr(model_args, "chunked_ce_block_size", 0),
        norm_type=model_args.norm_type,
        checkpoint_family=checkpoint_family,
        evaluation_contract_version=1,
        canonical_pair_eval_mode="sentence_pair",
        canonical_single_eval_mode=canonical_single_eval_mode,
        pretraining_objective=objective_name,
        anchor_loss=model_args.anchor_loss,
        anchor_model_name=model_args.anchor_model_name if model_args.anchor_loss else None,
        anchor_loss_weight=model_args.anchor_loss_weight,
        anchor_standardize=model_args.anchor_standardize,
        anchor_head_layers=model_args.anchor_head_layers,
        anchor_teacher_hidden=anchor_teacher_hidden,
    )


def load_pretraining_datasets(
    tokenizer,
    data_args,
    training_args,
    append_eos_token_id,
):
    """Load the selected pretokenized, recipe, registry-mix, or direct-Hub route."""
    with training_args.main_process_first(desc="loading and tokenizing dataset"):
        if getattr(data_args, "cogito_probe_id", None):
            logger.info(
                f"Loading CogitoProbe Hub {data_args.cogito_probe_id} "
                f"seq={data_args.cogito_probe_seq_len} variant={data_args.cogito_probe_variant}"
            )
            train_ds, test_ds = load_cogito_probe(
                data_args.cogito_probe_id,
                seq_len=int(data_args.cogito_probe_seq_len),
                variant=data_args.cogito_probe_variant,
                task=getattr(data_args, "cogito_probe_task", None),
                cache_dir=data_args.dataset_cache_dir,
            )
        elif data_args.pretokenized_manifest:
            if data_args.dataset_mix_weight_override:
                # The sequence-length / packing caches are keyed by the manifest file, so a
                # runtime re-weighting of a pretokenized mix would silently misalign them.
                raise ValueError(
                    "dataset_mix_weight_override is not applied to a pretokenized_manifest; write a "
                    "new manifest JSON with the desired source weights instead (see "
                    "scripts/write_manifest_variant.py)."
                )
            logger.info(
                f"Loading pre-tokenized mix from manifest: "
                f"{data_args.pretokenized_manifest}"
            )
            train_ds, test_ds = load_pretokenized_mix(data_args.pretokenized_manifest)
        else:
            selected_mix = data_args.dataset_mix_recipe or data_args.dataset_mix
            if data_args.dataset_mix_recipe and data_args.dataset_mix:
                logger.warning(
                    "Both dataset_mix_recipe and dataset_mix were provided. "
                    f"Using dataset_mix_recipe='{data_args.dataset_mix_recipe}' and ignoring "
                    f"dataset_mix='{data_args.dataset_mix}'."
                )

            if selected_mix:
                logger.info(f"Loading dataset mix: {selected_mix}")
                if data_args.dataset_mix_weight_override:
                    try:
                        preview_override = json.loads(data_args.dataset_mix_weight_override)
                    except Exception:
                        preview_override = data_args.dataset_mix_weight_override
                    logger.info(f"Applying mix weight override: {preview_override}")
                train_ds, test_ds = load_and_preprocess_dataset_mix(
                    tokenizer,
                    selected_mix,
                    mix_weight_override=data_args.dataset_mix_weight_override,
                    test_size_percent=data_args.test_size_percent,
                    max_seq_length=data_args.max_seq_length,
                    dataset_cache_dir=data_args.dataset_cache_dir,
                    train_num_proc=data_args.train_num_proc,
                    test_num_proc=data_args.test_num_proc,
                    append_eos_token_id=append_eos_token_id,
                    split_seed=training_args.seed,
                    interleave_seed=training_args.seed,
                )
            else:
                logger.info(f"Loading dataset: {data_args.dataset_name}")
                train_ds, test_ds = load_and_preprocess_text_dataset(
                    tokenizer,
                    data_args.dataset_name,
                    data_args.dataset_name_subset,
                    "text",
                    test_size_percent=data_args.test_size_percent,
                    max_seq_length=data_args.max_seq_length,
                    dataset_cache_dir=data_args.dataset_cache_dir,
                    train_num_proc=data_args.train_num_proc,
                    test_num_proc=data_args.test_num_proc,
                    append_eos_token_id=append_eos_token_id,
                    split_seed=training_args.seed,
                )

    if data_args.max_eval_samples and len(test_ds) > data_args.max_eval_samples:
        test_ds = test_ds.shuffle(seed=training_args.seed).select(
            range(data_args.max_eval_samples)
        )
        logger.info(
            f"Capped training-time eval to {len(test_ds):,} deterministic samples "
            "(full held-out size was larger)."
        )

    logger.info(f"Train dataset size: {len(train_ds):,}")
    logger.info(f"Test dataset size: {len(test_ds):,}")
    logger.info("=" * 60)
    return train_ds, test_ds


def build_pretraining_model(
    tokenizer,
    model_args,
    data_args,
    training_args,
    loss_config,
    *,
    is_causal_ar,
    is_backbone,
):
    """Construct the selected model family and preserve warm-start behavior."""
    if getattr(model_args, "model_family", "auto") == "perceiver_ar":
        return _build_perceiver_ar_model(tokenizer, model_args, data_args)
    if getattr(model_args, "model_family", "auto") == "a2a":
        return _build_a2a_model(tokenizer, model_args, data_args)
    if getattr(model_args, "model_family", "auto") == "frozen_reader":
        return _build_frozen_reader_model(tokenizer, model_args, data_args, training_args)
    if getattr(model_args, "model_family", "auto") == "perceiver_concept":
        return _build_perceiver_concept_model(tokenizer, model_args, data_args)
    if getattr(model_args, "model_family", "auto") == "graft":
        return _build_graft_model(tokenizer, model_args, data_args)
    if is_backbone:
        config = BackboneConceptConfig(
            backbone_model=model_args.backbone_model,
            concept_num=model_args.concept_num,
            concept_block=model_args.concept_block,
            concept_io_mode=model_args.concept_io_mode,
            read_concept_norm=model_args.read_concept_norm,
            read_gate_init=model_args.read_gate_init,
            write_gate_init=model_args.write_gate_init,
            concept_read_mode=model_args.concept_read_mode,
            concept_read_placement=model_args.concept_read_placement,
            tie_concept_writer=model_args.tie_concept_writer,
            concept_write_mode=model_args.concept_write_mode,
            write_update_gate_init=model_args.write_update_gate_init,
            inference_carry_policy=model_args.inference_carry_policy,
            memory_carry_dropout=model_args.memory_carry_dropout,
            memory_pressure_tokens=model_args.memory_pressure_tokens,
            memory_pressure_weight=model_args.memory_pressure_weight,
            lora_r=model_args.lora_r,
            lora_alpha=model_args.lora_alpha,
            lora_dropout=model_args.lora_dropout,
            lora_targets=model_args.lora_targets,
            tokenizer_name=data_args.tokenizer_name,
        )
        config.pretraining_objective = "causal_lm_block_recurrent"
        logger.info(
            f"Initializing BackboneConceptLM (backbone={model_args.backbone_model}, "
            f"C={model_args.concept_num}, K={model_args.concept_block}, "
            f"io={model_args.concept_io_mode}, read={model_args.concept_read_mode}, "
            f"placement={model_args.concept_read_placement}, "
            f"write={model_args.concept_write_mode}, tied={model_args.tie_concept_writer}, "
            f"infer_carry={model_args.inference_carry_policy}, "
            f"lora_r={model_args.lora_r})"
        )
        backbone_load_kwargs = {}
        if training_args.bf16:
            backbone_load_kwargs["dtype"] = torch.bfloat16
        model = BackboneConceptLM.from_pretrained_backbone(
            config,
            **backbone_load_kwargs,
        )
        model_class = BackboneConceptLM
    else:
        config = build_perceiver_denoise_config(tokenizer, model_args, data_args)
        model_class = (
            ConceptEncoderForConditionalLM
            if is_causal_ar
            else ConceptEncoderForDenoisingPerceiver
        )
        logger.info(f"Initializing {model_class.__name__}")
        model = model_class(config, loss_config=loss_config)

    if model_args.model_name_or_path and not is_backbone:
        logger.info(f"Warm-starting encoder from {model_args.model_name_or_path}")
        pretrained = model_class.from_pretrained(
            model_args.model_name_or_path,
            config=config,
        )
        model.encoder.load_state_dict(pretrained.encoder.state_dict(), strict=False)
        logger.info(
            "Loaded pretrained encoder weights. Decoder and objective head use "
            "the current config."
        )

    if is_backbone:
        model_type = "backbone_concept"
    elif is_causal_ar:
        model_type = "concept_ar"
        if model_args.objective_variant == OBJECTIVE_PREFIX_SUFFIX:
            model_type += "_prefix"
        if model_args.use_bixt:
            model_type += "_bixt"
    else:
        model_type = "perceiver_denoise"
        if model_args.use_bixt:
            model_type += "_bixt"
        if model_args.objective_variant == OBJECTIVE_RECONSTRUCTION_CONTRASTIVE:
            model_type += "_contrastive"
    return model, config, model_type


def _parse_int_tuple(spec: str) -> tuple[int, ...]:
    spec = (spec or "").strip()
    if not spec:
        return ()
    return tuple(int(x) for x in spec.split(",") if x.strip())


def _build_perceiver_concept_model(tokenizer, model_args, data_args):
    """E22 — from-scratch Perceiver Concept LM (nn/perceiver_concept_lm.py)."""
    from nn.perceiver_concept_lm import (
        PerceiverConceptConfig,
        PerceiverConceptLM,
        analytic_param_count as pcl_param_count,
    )

    config = PerceiverConceptConfig(
        vocab_size=len(tokenizer),
        hidden_size=model_args.hidden_size,
        intermediate_size=model_args.intermediate_size,
        token_embedding_dim=model_args.token_embedding_dim,
        enc_layers=model_args.pcl_enc_layers,
        enc_window=model_args.pcl_enc_window,
        concept_ratio=model_args.pcl_concept_ratio,
        concept_slots=model_args.pcl_concept_slots,
        pool_pos_bias=bool(model_args.pcl_pool_pos_bias),
        latent_layers=model_args.pcl_latent_layers,
        latent_repeats=model_args.pcl_latent_repeats,
        dec_layers=model_args.pcl_dec_layers,
        dec_segment=model_args.pcl_dec_segment,
        dec_local=model_args.pcl_dec_local,
        concept_mode=model_args.pcl_concept_mode,
        concept_xattn_scope=model_args.pcl_concept_xattn_scope,
        xattn_wo_init_std=model_args.pcl_xattn_wo_init_std,
        pooler_wo_init_std=model_args.pcl_pooler_wo_init_std,
        xattn_kv_heads=model_args.pcl_xattn_kv_heads,
        num_attention_heads=model_args.num_attention_heads,
        num_kv_heads=model_args.num_kv_heads,
        head_dim=model_args.head_dim,
        rope_theta=model_args.rope_theta,
        ngram_orders=_parse_int_tuple(model_args.par_ngram_orders),
        ngram_buckets=model_args.par_ngram_buckets,
        enc_value_embed_layers=_parse_int_tuple(model_args.pcl_enc_value_embed_layers),
        dec_value_embed_layers=_parse_int_tuple(model_args.pcl_dec_value_embed_layers),
        value_embed_dim=model_args.par_value_embed_dim,
        logit_softcap=model_args.logit_softcap,
        z_loss=model_args.z_loss,
        chunked_ce_block_size=model_args.chunked_ce_block_size or 2048,
        use_liger=model_args.use_liger,
        attn_backend=model_args.attn_backend,
        attn_pad_multiple=model_args.attn_pad_multiple,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_sequence_length=data_args.max_seq_length,
        tokenizer_name=data_args.tokenizer_name,
    )
    model = PerceiverConceptLM(config)
    if model_args.model_name_or_path:
        import os
        from safetensors.torch import load_file

        weights = os.path.join(model_args.model_name_or_path, "model.safetensors")
        state = load_file(weights)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or missing:
            raise ValueError(
                f"perceiver_concept warm start mismatch from {weights}: missing={missing[:5]} "
                f"unexpected={unexpected[:5]}"
            )
        logger.info(f"Warm-started PerceiverConceptLM weights from {weights}")
    pb = pcl_param_count(config)
    logger.info(
        f"Initializing PerceiverConceptLM: enc={config.enc_layers}×swa{config.enc_window} "
        f"r={config.concept_ratio} c={config.concept_slots} latent={config.latent_layers}×{config.latent_repeats} "
        f"dec={config.dec_layers}×{config.dec_local}{config.dec_segment} concepts={config.concept_mode} "
        f"xattn_scope={config.concept_xattn_scope} d={config.hidden_size} heads={config.num_attention_heads}/{config.num_kv_heads} "
        f"backend={config.attn_backend} | params compute={pb.compute/1e6:.1f}M dense={pb.dense/1e6:.1f}M "
        f"sparse={pb.sparse_tables/1e6:.1f}M total={pb.total/1e6:.1f}M"
    )
    model_type = "perceiver_concept" + ("_noconcept" if config.concept_mode == "none" else "")
    return model, config, model_type


def _latent_memory_kwargs(model_args) -> dict:
    """E31 latent memory + E31c text read + E33a loop config fields. Only passed when
    `message_write='latent_memory'`, so every older Perceiver AR config is built exactly as before."""
    if str(getattr(model_args, "message_write", "block_mean") or "block_mean") != "latent_memory":
        return {}
    keys = ("lm_read", "lm_context", "lm_window", "lm_stride", "lm_latents", "lm_latent_dim", "lm_heads",
            "lm_writer_dim", "lm_enc_layers", "lm_rounds", "lm_reader_tokens", "lm_addr", "lm_slot_pos",
            "lm_note_age", "lm_note_age_unit", "lm_note_rank_margin", "lm_note_rank_sharp", "lm_note_age_init", "lm_note_age_learn", "lm_read_topk", "lm_count_heads", "lm_count_max", "lm_count_aux", "message_loop_rounds", "message_loop_exit_aux", "message_loop_exit_targets",
            "message_loop_exit_mask", "message_loop_read_aux", "message_loop_read_target", "lm_readback_aux",
            "lm_key_grad", "message_loop_name_lens", "message_loop_feedback", "message_loop_feedback_temp",
            "lm_writer_input", "lm_note_rank_gate", "lm_note_order_gate", "message_loop_control",
            "message_loop_control_window", "message_loop_control_dim", "message_loop_control_heads",
            "message_loop_control_words", "lm_note_key", "lm_open", "lm_open_k", "lm_open_cap",
            "lm_note_read", "lm_filing", "lm_filing_iters", "lm_filing_cap", "lm_open_score", "lm_open_new_per_pass",
            "lm_open_levels", "lm_open_pages", "lm_sinks", "lm_index_loss", "lm_index_queries", "lm_index_negatives")
    out = {k: getattr(model_args, k) for k in keys}
    out["message_write"] = "latent_memory"
    return out


def _plain_loop_kwargs(model_args) -> dict:
    """E33p (2026-11-06): the tied loop and the LSA read for models WITHOUT a notebook (the dense ceiling, the
    LSA-native arm). Until then `message_loop_rounds` reached only latent-memory configs, so E33n's dense ceiling was
    built with one round while its notebook arms looped four times. Empty for every config that does not ask for
    a loop or LSA, so older configs are built exactly as before."""
    if str(getattr(model_args, "message_write", "block_mean") or "block_mean") == "latent_memory":
        return {}
    out = {}
    if int(getattr(model_args, "message_loop_rounds", 1) or 1) > 1:
        out["message_loop_rounds"] = int(model_args.message_loop_rounds)
        out["message_loop_exit_aux"] = float(getattr(model_args, "message_loop_exit_aux", 0.0) or 0.0)
    if str(getattr(model_args, "par_global_read", "dense") or "dense") != "dense":
        for k in ("par_global_read", "lsa_window", "lsa_sinks", "lsa_block", "lsa_bucket", "lsa_pool",
                  "lsa_bucket_cap", "lsa_top_k", "lsa_width"):
            out[k] = getattr(model_args, k)
        if str(model_args.par_global_read) == "concept":  # E37
            for k in ("concept_block", "concept_per_block", "concept_iters", "concept_tau", "concept_sinks",
                      "concept_top_k", "concept_width", "concept_summaries", "concept_variance", "concept_sum_len",
                      "concept_reasoner_layers", "concept_reasoner_dim", "concept_reasoner_heads",
                      "concept_reasoner_loops"):
                out[k] = getattr(model_args, k)
            if bool(getattr(model_args, "concept_tree", False)):  # E41: the tree over the concept read
                for k in ("concept_tree", "tree_probes", "tree_fan", "tree_follow", "tree_route", "tree_row_mix",
                          "tree_row_mix_end", "tree_gap_weight", "tree_anchor_kl", "tree_anchor_positions", "tree_row_draw", "tree_reasoner_keys", "tree_aux_detach", "tree_plan_from",
                          "tree_predict_ahead", "tree_wide", "tree_sparse", "tree_scan", "tree_rerank",
                          "tree_train_follow", "tree_reasoner_layers", "tree_reasoner_dim", "tree_reasoner_heads",
                          "tree_reasoner_loops", "tree_plan", "tree_token_update", "tree_next_concept",
                          "tree_codes_coarse", "tree_codes_fine", "tree_code_dim", "tree_route_loss",
                          "tree_route_queries", "tree_sum_distill", "tree_kl_distill", "tree_kl_positions", "tree_kl_split",
                          "tree_closed_read"):
                    out[k] = getattr(model_args, k)
        if str(model_args.par_global_read) == "living":  # E39: its own fields plus the concept read's shared ones
            for k in ("concept_sinks", "concept_top_k", "concept_summaries", "concept_variance", "concept_sum_len",
                      "living_stride", "living_span_max", "living_span_cap", "living_span_target",
                      "living_found_target", "living_keep", "living_width", "living_levels", "living_search",
                      "living_score", "living_servo", "living_theta", "living_lam", "living_servo_step"):
                out[k] = getattr(model_args, k)
    if str(getattr(model_args, "par_depth_mix", "none") or "none") != "none":  # E40
        out["par_depth_mix"] = str(model_args.par_depth_mix)
    if int(getattr(model_args, "par_cut_gap_max", 0) or 0) > 0:  # E37c: cut rows in training
        for k in ("par_cut_gap_min", "par_cut_gap_max", "par_cut_prob"):
            out[k] = getattr(model_args, k)
    return out


def _build_frozen_reader_model(tokenizer, model_args, data_args, training_args):
    """E36 — a trained span writer read by a frozen pretrained decoder (nn/frozen_reader_memory.py)."""
    from nn.frozen_reader_memory import FrozenReaderMemory, FrozenReaderMemoryConfig

    need = 2 + (model_args.fr_mem_spans + 1) * model_args.fr_span
    if data_args.max_seq_length < need:
        raise ValueError(f"E36 rows need max_seq_length >= {need} (BOS + {model_args.fr_mem_spans + 1} spans + EOS)")
    config = FrozenReaderMemoryConfig(
        reader_name=model_args.fr_reader, writer_init=model_args.fr_writer_init,
        writer_layers=model_args.fr_writer_layers, span=model_args.fr_span, mem_spans=model_args.fr_mem_spans,
        way=model_args.fr_way, recon_frac=model_args.fr_recon_frac, entry_positions=model_args.fr_entry_positions,
        proj_hidden=model_args.fr_proj_hidden, writer_pool=model_args.fr_writer_pool,
        curriculum=model_args.fr_curriculum, grad_accum=training_args.gradient_accumulation_steps,
        objective=model_args.fr_objective, passage_span=model_args.fr_passage_span,
    )
    model = FrozenReaderMemory(config)
    if model_args.fr_init_checkpoint:  # warm start writer + adapter (the reader and borrowed embedding are not saved)
        from safetensors.torch import load_file

        sd = load_file(os.path.join(model_args.fr_init_checkpoint, "model.safetensors"))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.startswith(FrozenReaderMemory._SKIP)]
        if bad or unexpected:
            raise ValueError(f"fr_init_checkpoint mismatch: missing {bad[:5]} unexpected {list(unexpected)[:5]}")
        logger.info(f"E36 warm start from {model_args.fr_init_checkpoint} ({len(sd)} tensors)")
    if len(tokenizer) > config.vocab_size:
        raise ValueError(f"tokenizer has {len(tokenizer)} tokens, the reader {config.vocab_size}")
    parts = {k: sum(p.numel() for p in getattr(model, k).parameters() if p.requires_grad) for k in ("writer", "adapter")}
    logger.info(f"Initializing FrozenReaderMemory (E36): reader={config.reader_name} (frozen) "
                f"writer={config.writer_init}[:{config.writer_layers}] trainable "
                + " ".join(f"{k}={v/1e6:.2f}M" for k, v in parts.items())
                + f" | way={config.way} span={config.span} mem_spans={config.mem_spans} "
                f"recon={config.recon_frac} positions={config.entry_positions} pool={config.writer_pool} "
                f"curriculum={config.curriculum or 'none'} objective={config.objective}")
    return model, config, "frozen_reader_memory"


def _build_a2a_model(tokenizer, model_args, data_args):
    """E35 — latent messages between agents (nn/latent_messages.py): agent A's writer and token embedding from a
    notebook checkpoint, agent B from a decoder checkpoint, a fresh transmitter between them."""
    from nn.latent_messages import build_a2a_from_checkpoints

    req = {}
    if model_args.a2a_tx_request != "none" or model_args.a2a_loss_on != "all":  # tokens that open a question / answer
        q_ids = tokenizer.encode("Question", add_special_tokens=False)
        a_ids = tokenizer.encode("Answer", add_special_tokens=False)
        if len(q_ids) != 1 or len(a_ids) != 1:
            raise ValueError(f"request mode needs single-token 'Question' / 'Answer', got {q_ids} / {a_ids}")
        req = dict(question_token_id=q_ids[0], answer_token_id=a_ids[0])
        if model_args.a2a_tx_request != "none":
            req["tx_request"] = model_args.a2a_tx_request
        if model_args.a2a_loss_on != "all":
            req.update(loss_on=model_args.a2a_loss_on, end_token_id=tokenizer.encode(".", add_special_tokens=False)[-1])
    model = build_a2a_from_checkpoints(
        model_args.a2a_sender_init, model_args.a2a_receiver_init,
        msg_slots=model_args.a2a_msg_slots, tx_layers=model_args.a2a_tx_layers, tx_dim=model_args.a2a_tx_dim,
        tx_order=model_args.a2a_tx_order, max_sequence_length=data_args.max_seq_length,
        tokenizer_name=data_args.tokenizer_name, **req,
    )
    if model_args.a2a_freeze_receiver:  # only agent A learns; B keeps its decoder (Cramming-style: a frozen reader)
        for prm in model.receiver.parameters():
            prm.requires_grad_(False)
    if len(tokenizer) != model.receiver.config.vocab_size:
        raise ValueError(f"tokenizer has {len(tokenizer)} tokens, the receiver {model.receiver.config.vocab_size}")
    n = sum(p.numel() for p in model.parameters())
    parts = {k: sum(p.numel() for p in getattr(model, k).parameters()) for k in ("sender_tok", "writer", "transmitter",
                                                                             "receiver")}
    logger.info(f"Initializing A2AModel (E35): {n/1e6:.1f}M params "
                + " ".join(f"{k}={v/1e6:.2f}M" for k, v in parts.items())
                + f" | K={model.config.msg_slots} tx_layers={model.config.tx_layers} order={model.config.tx_order}"
                + f" request={model.config.tx_request} loss_on={model.config.loss_on}"
                + f" frozen_receiver={model_args.a2a_freeze_receiver}")
    return model, model.config, "a2a_latent_messages"


def _graft_reader_kwargs(model_args) -> dict:
    """E42: the E41 read's settings (the concept_* / tree_* flags) as `PerceiverARConfig` keyword arguments."""
    import copy

    shim = copy.copy(model_args)
    shim.message_write = "block_mean"  # _plain_loop_kwargs reads the concept / tree flags of notebook-free configs
    out = {k: v for k, v in _plain_loop_kwargs(shim).items()
           if k == "par_global_read" or k.startswith(("concept_", "tree_"))}
    if out.get("par_global_read") != "concept" or not out.get("concept_tree"):
        raise ValueError(f"graft_read='tree' found no E41 read in the flags (got {sorted(out)})")
    return out


def _build_graft_model(tokenizer, model_args, data_args):
    """E42 — a pretrained Olmicro (nn/olmicro.py), Ai2's weights, attention read dense or the E41 tree."""
    import torch

    from nn.olmicro import build_olmicro_graft

    read = model_args.graft_read
    reader = _graft_reader_kwargs(model_args) if read == "tree" else None
    model = build_olmicro_graft(model_args.graft_base, model_args.graft_revision, read=read, reader=reader,
                                dtype=torch.float32, attn_backend=model_args.attn_backend,
                                log_scale_ref=int(model_args.graft_log_scale_ref), z_loss=float(model_args.z_loss),
                                chunked_ce_block_size=int(model_args.chunked_ce_block_size or 8192))
    if len(tokenizer) > model.config.vocab_size:
        raise ValueError(f"tokenizer has {len(tokenizer)} ids, the base's head {model.config.vocab_size}")
    return model, model.config, "olmicro_graft"


def _build_perceiver_ar_model(tokenizer, model_args, data_args):
    """E18 — from-scratch Perceiver AR v2 (nn/perceiver_ar_lm.py)."""
    from nn.perceiver_ar_lm import PerceiverARConfig, PerceiverARLM, analytic_param_count

    config = PerceiverARConfig(
        vocab_size=len(tokenizer),
        lm_head_tied=bool(getattr(model_args, "lm_head_tied", False)),
        hidden_size=model_args.hidden_size,
        intermediate_size=model_args.intermediate_size,
        token_embedding_dim=model_args.token_embedding_dim,
        par_mode=model_args.par_mode,
        pre_layers=model_args.par_pre_layers,
        pre_window=model_args.par_pre_window,
        global_layers=model_args.par_global_layers,
        global_positions=_parse_int_tuple(getattr(model_args, "par_global_positions", "")) or None,
        stack_layers=model_args.num_hidden_layers,
        block=model_args.par_block,
        num_attention_heads=model_args.num_attention_heads,
        num_kv_heads=model_args.num_kv_heads,
        head_dim=model_args.head_dim,
        rope_theta=model_args.rope_theta,
        nope_every=model_args.par_nope_every,
        global_nope=bool(getattr(model_args, "par_global_nope", False)),
        global_logit_scale=getattr(model_args, "par_global_logit_scale", "none"),
        global_scale_ref=int(getattr(model_args, "par_global_scale_ref", 8192)),
        swa_sink=bool(getattr(model_args, "par_swa_sink", False)),
        ngram_orders=_parse_int_tuple(model_args.par_ngram_orders),
        ngram_buckets=model_args.par_ngram_buckets,
        value_embed_layers=_parse_int_tuple(model_args.par_value_embed_layers),
        value_embed_dim=model_args.par_value_embed_dim,
        logit_softcap=model_args.logit_softcap,
        z_loss=model_args.z_loss,
        chunked_ce_block_size=model_args.chunked_ce_block_size or 2048,
        use_liger=model_args.use_liger,
        attn_backend=model_args.attn_backend,
        attn_pad_multiple=model_args.attn_pad_multiple,
        block_attention_mode=model_args.block_attention_mode,
        write_back_hook=model_args.write_back_hook,
        message_boundary_token_id=int(getattr(model_args, "message_boundary_token_id", -1)),
        message_compress_ratio=int(getattr(model_args, "message_compress_ratio", 16) or 16),
        message_pool_remainder=bool(getattr(model_args, "message_pool_remainder", False)),
        message_slots_inplace=bool(getattr(model_args, "message_slots_inplace", False)),
        message_identity_slots=bool(getattr(model_args, "message_identity_slots", False)),
        message_global_anchors=str(getattr(model_args, "message_global_anchors", "none") or "none"),
        message_anchor_key_len=int(getattr(model_args, "message_anchor_key_len", 0) or 0),
        message_prefix_ae=bool(getattr(model_args, "message_prefix_ae", False)),
        message_prefix_ae_weight=float(getattr(model_args, "message_prefix_ae_weight", 0.0) or 0.0),
        message_prefix_ae_stopgrad_answer=bool(getattr(model_args, "message_prefix_ae_stopgrad_answer", True)),
        message_raw_window=int(getattr(model_args, "message_raw_window", 0) or 0),
        message_override=str(getattr(model_args, "message_override", "real") or "real"),
        **_latent_memory_kwargs(model_args),
        **_plain_loop_kwargs(model_args),
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_sequence_length=data_args.max_seq_length,
        tokenizer_name=data_args.tokenizer_name,
    )
    model = PerceiverARLM(config)
    if model_args.model_name_or_path:
        # Weight-only warm start (E18 stage B from stage A's `final/`): fresh optimizer and
        # schedule, same architecture. HF --resume_from_checkpoint would instead carry the
        # previous run's global_step into the new token budget.
        import os
        from safetensors.torch import load_file

        weights = os.path.join(model_args.model_name_or_path, "model.safetensors")
        state = load_file(weights)
        skip = [t.strip() for t in str(getattr(model_args, "warm_start_skip", "") or "").split(",") if t.strip()]
        if skip:  # weights deliberately left at their fresh init (e.g. E33i resets E33g's order strengths)
            state = {k: v for k, v in state.items() if not any(t in k for t in skip)}
            logger.info(f"Warm start skips {skip}")
        missing, unexpected = model.load_state_dict(state, strict=False)
        # Tolerated fresh parameters: the E19 write-back hook, and value embeddings added to a
        # layer the checkpoint did not have one on (E18b R2 adds one to the global read, which the
        # P2 copy result says the retrieving layer needs). Their init is already ~0.3% of |v|, so
        # the warm start is effectively unchanged at step 0. Anything else is a real mismatch.
        _ALLOWED_FRESH = ("write_back_proj", "value_embed", "value_proj", "value_lambda", "prefix_ae_head",
                          "note_readback",  # note_readback: the text multi-hop read-back head (training only)
                          "note_age_slope",  # E33g: order heads added to a model trained without them (set strengths)
                          "note_counter",  # E33h: count heads added to a warm start (zero output projection)
                          "loop_feedback_gate",  # E33q: the feedback gate starts at 0 (warm start = E33r)
                          "keyread_",  # lm_key_grad=address: the key's own read (zero output projection)
                          "note_order_gate",  # E33i: the order switch starts nearly off
                          "loop_control.",  # E33c: the question control (its gate starts at 0)
                          "depth_mix.",  # E40: the depth mixes start as the identity (b = 1, w = 0)
                          "tree_reasoner.",  # E41: the tree's reasoner writes zero at the start (= concept memory)
                          "tree_writer.",  # E41: wide summaries start as the averages (zero weight)
                          "logit_rel",  # E41 log_floor: the length scale's learned part starts at 0 (s = 1 / log ref)
                          *skip)
        unexplained = [k for k in missing if not any(tag in k for tag in _ALLOWED_FRESH)]
        if unexpected or unexplained:
            raise ValueError(
                f"perceiver_ar warm start mismatch from {weights}: missing={unexplained[:5]} "
                f"unexpected={unexpected[:5]}"
            )
        fresh_ve = sorted({int(m.group(1)) for k in missing if (m := re.match(r"layers\.(\d+)\.attn\.value_", k))})
        if fresh_ve:
            logger.info(
                f"Warm start adds fresh value embeddings on layer(s) {fresh_ve} "
                f"(global read = layer {config.global_layer_index})"
            )
        logger.info(f"Warm-started PerceiverARLM weights from {weights} (missing={missing})")
    pb = analytic_param_count(config)
    logger.info(
        f"Initializing PerceiverARLM ({config.par_mode}): patterns={config.layer_patterns()[:3]}…"
        f"{config.layer_patterns()[-1]} layers={config.total_layers} d={config.hidden_size} "
        f"heads={config.num_attention_heads}/{config.num_kv_heads} block={config.block} "
        f"backend={config.attn_backend} | params dense={pb.dense/1e6:.1f}M "
        f"sparse={pb.sparse_tables/1e6:.1f}M total={pb.total/1e6:.1f}M"
    )
    model_type = "perceiver_ar" + ("_dense" if config.par_mode == "dense" else "")
    return model, config, model_type


def build_training_wandb_identity(
    model_args,
    config,
    *,
    is_backbone,
    experiment_id=None,
):
    """Build the existing W&B identity for backbone and concept-encoder families."""
    if getattr(model_args, "model_family", "auto") == "perceiver_concept":
        resolved_experiment = experiment_id or "E22"
        arm = "noconcept-control" if model_args.pcl_concept_mode == "none" else "concept-arm"
        rep = f"x{model_args.pcl_latent_repeats}" if model_args.pcl_latent_repeats > 1 else ""
        # "x" marks the exclusive cross-attention scope (E23); E22's causal scope keeps the bare id.
        scope = "x" if getattr(model_args, "pcl_concept_xattn_scope", "causal") == "exclusive" else ""
        architecture_id = (
            f"perceiver_concept_H{model_args.hidden_size}"
            f"e{model_args.pcl_enc_layers}r{model_args.pcl_concept_ratio}c{model_args.pcl_concept_slots}"
            f"l{model_args.pcl_latent_layers}{rep}d{model_args.pcl_dec_layers}"
            f"{'s' if model_args.pcl_dec_local == 'block' else 'w'}{model_args.pcl_dec_segment}{scope}"
        )
        return WandbRunIdentity(
            experiment_id=resolved_experiment,
            model_family="perceiver_concept",
            objective_family="causal_lm",
            architecture_id=architecture_id,
            group=f"{resolved_experiment}_{architecture_id}",
            job_type="train_perceiver_concept_causal_lm",
            tags=[
                "train",
                "perceiver_concept",
                "concept-encoder",
                "decoder:autoregressive",
                "task:generation",
                "causal_lm",
                arm,
                f"backend-{model_args.attn_backend}",
                resolved_experiment,
            ],
        )
    if getattr(model_args, "model_family", "auto") == "graft":
        resolved_experiment = experiment_id or "E42"
        base = model_args.graft_base.rstrip("/").split("/")[-1]
        architecture_id = f"graft_{base}_{model_args.graft_read}"
        return WandbRunIdentity(
            experiment_id=resolved_experiment,
            model_family="graft",
            objective_family="causal_lm",
            architecture_id=architecture_id,
            group=f"{resolved_experiment}_{architecture_id}",
            job_type="train_graft_causal_lm",
            tags=["train", "graft", base, f"read-{model_args.graft_read}", "causal_lm", resolved_experiment],
        )
    if getattr(model_args, "model_family", "auto") == "frozen_reader":
        resolved_experiment = experiment_id or "E36"
        reader = model_args.fr_reader.split("/")[-1]
        architecture_id = (f"frozen_reader_{reader}_w{model_args.fr_writer_layers}_s{model_args.fr_span}"
                           f"m{model_args.fr_mem_spans}_{model_args.fr_way}"
                           + ("_attn" if model_args.fr_writer_pool == "attn" else "")
                           + ("_cur" if model_args.fr_curriculum else "")
                           + ("_s2" if model_args.fr_objective == "distill" else "")
                           + (f"p{model_args.fr_passage_span}" if model_args.fr_passage_span else ""))
        return WandbRunIdentity(
            experiment_id=resolved_experiment,
            model_family="frozen_reader",
            objective_family="causal_lm",
            architecture_id=architecture_id,
            group=f"{resolved_experiment}_{architecture_id}",
            job_type="train_frozen_reader_writer",
            tags=["train", "frozen_reader", "memory_writer", "causal_lm", f"way-{model_args.fr_way}",
                  resolved_experiment],
        )
    if getattr(model_args, "model_family", "auto") == "a2a":
        resolved_experiment = experiment_id or "E35"
        architecture_id = (f"a2a_K{model_args.a2a_msg_slots}_tx{model_args.a2a_tx_layers}_{model_args.a2a_tx_order}"
                           + ("_req" if model_args.a2a_tx_request != "none" else "")
                           + ("_ans" if model_args.a2a_loss_on != "all" else "")
                           + ("_frozenB" if model_args.a2a_freeze_receiver else ""))
        return WandbRunIdentity(
            experiment_id=resolved_experiment,
            model_family="a2a",
            objective_family="causal_lm",
            architecture_id=architecture_id,
            group=f"{resolved_experiment}_{architecture_id}",
            job_type="train_a2a_latent_messages",
            tags=["train", "a2a", "latent_messages", "causal_lm", resolved_experiment],
        )
    if getattr(model_args, "model_family", "auto") == "perceiver_ar":
        resolved_experiment = experiment_id or "E18"
        arm = "dense-control" if model_args.par_mode == "dense" else "perceiver-arm"
        gpos = getattr(model_args, "par_global_positions", "") or ""
        gpos_tag = f"@{gpos.replace(',', '-')}" if gpos.strip() else ""
        architecture_id = (
            f"perceiver_ar_{model_args.par_mode}_H{model_args.hidden_size}"
            f"L{model_args.par_pre_layers}g{model_args.par_global_layers}{gpos_tag}s{model_args.num_hidden_layers}"
            f"N{model_args.par_block}"
        )
        return WandbRunIdentity(
            experiment_id=resolved_experiment,
            model_family="perceiver_ar",
            objective_family="causal_lm",
            architecture_id=architecture_id,
            group=f"{resolved_experiment}_{architecture_id}",
            job_type="train_perceiver_ar_causal_lm",
            tags=[
                "train",
                "perceiver_ar",
                "decoder:autoregressive",
                "task:generation",
                "causal_lm",
                arm,
                f"backend-{model_args.attn_backend}",
                resolved_experiment,
            ],
        )
    if is_backbone:
        backbone_short = model_args.backbone_model.split("/")[-1].replace("-", "_")
        architecture_id = (
            f"backbone_concept_{backbone_short}_K{model_args.concept_block}"
        )
        resolved_experiment = experiment_id or "E10"
        arm_tag = "concept-arm" if model_args.concept_num > 0 else "control-arm"
        return WandbRunIdentity(
            experiment_id=resolved_experiment,
            model_family="backbone_concept",
            objective_family="causal_lm",
            architecture_id=architecture_id,
            group=f"{resolved_experiment}_{architecture_id}",
            job_type="train_backbone_causal_lm",
            tags=[
                "train",
                "concept-encoder",
                "decoder:autoregressive",
                "task:generation",
                "backbone_concept",
                model_args.backbone_model,
                f"io-{model_args.concept_io_mode}",
                "causal_lm",
                arm_tag,
                f"lora_r{model_args.lora_r}",
                resolved_experiment,
            ],
        )

    return build_perceiver_wandb_identity(
        decoder_type=model_args.decoder_type,
        objective_variant=model_args.objective_variant,
        hidden_size=model_args.hidden_size,
        num_hidden_layers=model_args.num_hidden_layers,
        concept_num=model_args.concept_num,
        decoder_num_layers=model_args.decoder_num_layers,
        checkpoint_family=config.checkpoint_family,
        pretraining_objective=config.pretraining_objective,
        use_bixt=model_args.use_bixt,
        anchor_loss=model_args.anchor_loss,
        experiment_id=experiment_id,
    )


def build_distributed_run_identifier(
    wandb_identity,
    *,
    is_backbone,
    concept_num,
    timestamp=None,
):
    """Build one run id and broadcast rank 0's value to every DDP process."""
    timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    arm_suffix = ""
    if is_backbone:
        arm_suffix = "_concept" if concept_num > 0 else "_control"
    run_identifier = f"{wandb_identity.architecture_id}{arm_suffix}_{timestamp}"
    return broadcast_object(run_identifier)


def build_pretraining_collators(
    tokenizer,
    model,
    model_args,
    data_args,
    training_args,
):
    """Return stochastic train and deterministic evaluation collators."""
    if getattr(model_args, "model_family", "auto") == "frozen_reader" and model_args.fr_objective == "distill":
        from data.data_collators import DataCollatorForMemoryRows

        collator = DataCollatorForMemoryRows(tokenizer.pad_token_id, span=model_args.fr_span,
                                             max_mem_spans=model_args.fr_mem_spans,
                                             passage_span=model_args.fr_passage_span,
                                             span_mid=model_args.fr_entry_positions == "span_mid")
        return collator, collator
    if model_args.objective_variant == OBJECTIVE_CAUSAL_LM:
        vocab_owner = model.backbone if hasattr(model, "backbone") else model
        markers_spec = (getattr(data_args, "loss_span_markers", "") or "").strip()
        causal_collator_kwargs = {
            "max_length": data_args.max_seq_length,
            "model_vocab_size": vocab_owner.config.vocab_size,
            "preserve_precomputed_labels": data_args.preserve_precomputed_labels,
            "loss_span_markers": tuple(int(x) for x in markers_spec.split(",")) if markers_spec else None,
        }
        data_collator = DataCollatorForCausalLM(tokenizer, **causal_collator_kwargs)
        eval_data_collator = DataCollatorForCausalLM(
            tokenizer,
            **causal_collator_kwargs,
        )
    elif model_args.objective_variant == OBJECTIVE_PREFIX_SUFFIX:
        prefix_collator_kwargs = {
            "max_length": data_args.max_seq_length,
            "prefix_ratio_min": data_args.prefix_ratio_min,
            "prefix_ratio_max": data_args.prefix_ratio_max,
            "min_prefix_content": data_args.min_prefix_content,
            "min_suffix_content": data_args.min_suffix_content,
            "split_strategy": data_args.split_strategy,
        }
        data_collator = DataCollatorForPrefixGeneration(
            tokenizer,
            **prefix_collator_kwargs,
        )
        eval_data_collator = DataCollatorForPrefixGeneration(
            tokenizer,
            seed=training_args.seed,
            **prefix_collator_kwargs,
        )
    else:
        data_collator = DataCollatorForTSDAE(
            tokenizer,
            deletion_rate=data_args.deletion_rate,
            max_length=data_args.max_seq_length,
        )
        eval_data_collator = DataCollatorForTSDAE(
            tokenizer,
            deletion_rate=data_args.deletion_rate,
            max_length=data_args.max_seq_length,
            seed=training_args.seed,
        )
    return data_collator, eval_data_collator
