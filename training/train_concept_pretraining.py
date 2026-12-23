"""Canonical multi-family concept-pretraining entrypoint."""

import os
import sys
from datetime import datetime

import torch
import wandb
from transformers import (
    AutoConfig,
    AutoTokenizer,
    HfArgumentParser,
    TrainingArguments,
    logging,
    set_seed,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset_preprocess import configure_text_tokenizer_for_model_vocab
from data.length_cache import compute_or_load_interleaved_lengths
from data.packed_dataset import PackedDataset, build_or_load_packed_bins, packing_stats
from nn.loss_manager import ConceptLossStepCallback
from training.concept_pretraining_args import (
    DataTrainingArguments,
    LossArguments,
    ModelArguments,
    OptimizerArguments,
    validate_training_configuration,
)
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
from training.concept_pretraining_factories import (
    align_special_tokens_for_training,
    build_distributed_run_identifier,
    build_perceiver_denoise_config,
    build_pretraining_collators,
    build_pretraining_model,
    build_training_wandb_identity,
    load_pretraining_datasets,
)
from training.concept_pretraining_trainer import PerceiverDenoiseTrainer
from training.wallclock_callback import StopAfterHoursCallback
from training.utils_training import (
    init_wandb,
    is_main_process,
    log_data_config,
    log_loss_config,
    log_model_info,
    log_system_info,
    log_training_config,
    resolve_dataset_identifier,
    setup_distributed,
    setup_file_logging,
    setup_run_dirs,
)


logger = logging.get_logger(__name__)


def build_argument_parser() -> HfArgumentParser:
    """Build the canonical CLI parser in its compatibility-sensitive tuple order."""
    return HfArgumentParser(
        (
            ModelArguments,
            LossArguments,
            DataTrainingArguments,
            OptimizerArguments,
            TrainingArguments,
        )
    )



def freeze_all_but(model, prefixes: str) -> None:
    """`--train_only_params a.,b.` (2026-10-18, the stage-W writer of the multi-hop review): only parameters whose
    name starts with one of the prefixes train; the rest are frozen (the optimizer skips them). Empty: no change."""
    keep = [t.strip() for t in str(prefixes or "").split(",") if t.strip()]
    if not keep:
        return
    on = 0
    for name, prm in model.named_parameters():
        train = any(name.startswith(t) for t in keep)
        prm.requires_grad_(train)
        on += prm.numel() if train else 0
    if on == 0:
        raise ValueError(f"--train_only_params {prefixes!r} matches no parameter")
    total = sum(p.numel() for p in model.parameters())
    print(f"train_only_params {keep}: {on:,} of {total:,} parameters train", flush=True)

def main():
    setup_distributed()

    if is_main_process():
        logging.set_verbosity_info()
        setup_file_logging()
    else:
        logging.set_verbosity_error()

    parser = build_argument_parser()
    (
        model_args,
        loss_args,
        data_args,
        optim_args,
        training_args,
    ) = parser.parse_args_into_dataclasses()

    is_causal_ar, is_backbone = validate_training_configuration(
        model_args,
        loss_args,
    )
    if optim_args.concept_memory_lr is not None:
        if optim_args.concept_memory_lr <= 0:
            raise ValueError("concept_memory_lr must be a positive float when set.")
        if not is_backbone:
            raise ValueError("concept_memory_lr requires --backbone_model.")
        if optim_args.optimizer != "adam":
            raise ValueError("concept_memory_lr is only supported with --optimizer adam.")

    set_seed(training_args.seed)
    log_system_info()

    log_data_config(
        data_args,
        extra_fields={
            "Deletion rate": data_args.deletion_rate,
            "Objective": model_args.objective_variant,
            "Prefix ratio min": data_args.prefix_ratio_min,
            "Prefix ratio max": data_args.prefix_ratio_max,
            "Split strategy": data_args.split_strategy,
            "Dataset mix (registry)": data_args.dataset_mix,
            "Dataset mix recipe": data_args.dataset_mix_recipe,
        },
    )

    logger.info(f"Loading tokenizer: {data_args.tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        data_args.tokenizer_name,
        cache_dir=data_args.dataset_cache_dir,
    )

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer has neither pad nor eos token; cannot train.")
        tokenizer.pad_token = tokenizer.eos_token
        logger.info(
            f"Tokenizer had no pad token; set pad_token=eos_token "
            f"({tokenizer.pad_token!r}, pad_id={tokenizer.pad_token_id})."
        )

    if is_backbone:
        backbone_text_config = AutoConfig.from_pretrained(
            model_args.backbone_model,
            cache_dir=data_args.dataset_cache_dir,
        )
        if configure_text_tokenizer_for_model_vocab(
            tokenizer,
            backbone_text_config.vocab_size,
        ):
            logger.warning(
                "Tokenizer exposes ids beyond the text backbone vocabulary "
                f"({len(tokenizer)} > {backbone_text_config.vocab_size}); literal special-token "
                "strings will be split as ordinary text to prevent invalid embedding indices."
            )

    append_eos_token_id = resolve_append_eos_token_id(
        model_args.objective_variant,
        is_causal_ar,
        tokenizer.eos_token_id,
    )
    if getattr(data_args, "bin_manifest", None):
        # E33n: fixed rows straight from GPT-2 token shards (no HF datasets, no packing pass): each item already
        # carries input_ids [S] and doc_ids [S], the PackedDataset contract the causal-LM collator reads
        from data.bin_token_dataset import load_bin_manifest, manifest_has_masks

        train_ds, test_ds, bin_meta = load_bin_manifest(data_args.bin_manifest)
        if int(bin_meta["seq_len"]) != int(data_args.max_seq_length):
            raise ValueError(f"bin_manifest seq_len {bin_meta['seq_len']} != max_seq_length {data_args.max_seq_length}")
        if manifest_has_masks(bin_meta):
            # E37 SFT: the items carry labels (loss mask applied, document starts ignored); the collator keeps them
            # (and still ignores document starts) instead of mirroring input_ids. doc_ids flow on to the model.
            if (getattr(data_args, "loss_span_markers", "") or "").strip():
                raise ValueError("a bin_manifest with loss masks excludes loss_span_markers")
            data_args.preserve_precomputed_labels = True
            if is_main_process():
                logger.info("bin_manifest has loss masks: training on the items' labels "
                            "(preserve_precomputed_labels=True)")
        if is_main_process():
            logger.info("Token-shard rows: train=%s eval=%s seq=%s rule=%s per source %s", f"{len(train_ds):,}",
                        f"{len(test_ds):,}" if test_ds is not None else "none", bin_meta["seq_len"],
                        bin_meta.get("rule", "stream"), train_ds.rows_per_source)
    else:
        train_ds, test_ds = load_pretraining_datasets(
            tokenizer,
            data_args,
            training_args,
            append_eos_token_id,
        )
    train_lengths = None
    if data_args.batch_packing_mode in ("length_group", "pack") and not getattr(data_args, "bin_manifest", None):
        length_cache_num_proc = os.environ.get("LENGTH_CACHE_NUM_PROC")
        with training_args.main_process_first(desc="preparing sequence-length cache"):
            train_lengths = compute_or_load_interleaved_lengths(
                data_args.pretokenized_manifest,
                train_ds=train_ds,
                num_proc=int(length_cache_num_proc) if length_cache_num_proc else None,
            )
        if is_main_process():
            logger.info(
                "Length-grouped training: rows=%s min=%s mean=%.1f max=%s window=%s",
                f"{len(train_lengths):,}",
                int(train_lengths.min()),
                float(train_lengths.mean()),
                int(train_lengths.max()),
                data_args.length_group_mega_batch_mult,
            )

    loss_config = loss_args.to_loss_config()
    log_loss_config(loss_config)

    model, config, model_type_str = build_pretraining_model(
        tokenizer,
        model_args,
        data_args,
        training_args,
        loss_config,
        is_causal_ar=is_causal_ar,
        is_backbone=is_backbone,
    )
    freeze_all_but(model, getattr(model_args, "train_only_params", ""))

    if data_args.batch_packing_mode == "pack" and not getattr(data_args, "bin_manifest", None):
        import inspect

        if "doc_ids" not in inspect.signature(model.forward).parameters:
            raise ValueError(
                "batch_packing_mode='pack' needs a model whose forward accepts doc_ids "
                f"(cross-document masking); {type(model).__name__} does not."
            )
        with training_args.main_process_first(desc="building packed bins"):
            bins = build_or_load_packed_bins(
                data_args.pretokenized_manifest,
                train_lengths,
                capacity=data_args.max_seq_length,
                seed=training_args.seed,
            )
        pack_stats = packing_stats(bins, train_lengths, data_args.max_seq_length)
        train_ds = PackedDataset(
            train_ds,
            bins,
            capacity=data_args.max_seq_length,
            preserve_labels=data_args.preserve_precomputed_labels,
        )
        if is_main_process():
            logger.info(
                "Packed training: rows=%s bins=%s fill=%.3f rows/bin mean=%.1f max=%d "
                "truncated_rows=%d capacity=%d",
                f"{int(pack_stats['num_rows']):,}",
                f"{int(pack_stats['num_bins']):,}",
                pack_stats["fill_ratio"],
                pack_stats["mean_rows_per_bin"],
                int(pack_stats["max_rows_per_bin"]),
                int(pack_stats["truncated_rows"]),
                data_args.max_seq_length,
            )

    log_model_info(
        model,
        config=config,
        model_type=model_type_str,
        model_description="BiXT perceiver denoising pretraining",
    )

    is_perceiver_ar = getattr(model_args, "model_family", "auto") in {"perceiver_ar", "perceiver_concept", "a2a",
                                                                       "frozen_reader"}
    if torch.cuda.is_available() and is_main_process() and not is_backbone and not is_perceiver_ar:
        num_heads = config.num_attention_heads
        head_dim = config.hidden_size // num_heads
        try:
            query = torch.zeros(
                1,
                num_heads,
                config.concept_num,
                head_dim,
                dtype=torch.bfloat16,
                device="cuda",
            )
            key = torch.zeros(
                1,
                num_heads,
                512,
                head_dim,
                dtype=torch.bfloat16,
                device="cuda",
            )
            with torch.backends.cuda.sdp_kernel(
                enable_flash=True,
                enable_math=False,
                enable_mem_efficient=False,
            ):
                torch.nn.functional.scaled_dot_product_attention(query, key, key)
            logger.info(
                f"Flash Attention v2: ACTIVE  "
                f"(heads={num_heads}, head_dim={head_dim}, dtype=bf16)"
            )
        except Exception as flash_attention_error:
            logger.warning(
                "Flash Attention not available — training will use "
                "memory-efficient / math SDPA. "
                f"Reason: {flash_attention_error}"
            )
        finally:
            del query, key

    if getattr(model_args, "concept_compile", False):
        os.environ["CONCEPT_COMPILE"] = "1"
    compile_mode = str(getattr(model_args, "model_compile", "off") or "off").lower()
    if model_args.torch_compile_dynamic and compile_mode == "off":
        compile_mode = "dynamic"
    if compile_mode not in ("off", "static", "dynamic", "regional", "blocks"):
        raise ValueError(f"--model_compile must be off, static, dynamic, regional or blocks, got {compile_mode!r}")
    if compile_mode == "blocks":  # E42 (2026-12-20): each whole local layer compiled in place, the reading layer eager
        if not hasattr(model, "compile_blocks"):
            raise ValueError("--model_compile blocks: this model has no compile_blocks()")
        if torch.cuda.is_available():
            logger.info(f"block torch.compile: {model.compile_blocks()} local layers (the reading layer eager)")
    elif compile_mode == "regional":  # E42 (2026-12-19): only the small repeated pieces (feed-forward, norms)
        if not hasattr(model, "compile_regions"):
            raise ValueError("--model_compile regional: this model has no compile_regions()")
        if torch.cuda.is_available():
            n_reg = model.compile_regions()
            logger.info(f"regional torch.compile: {n_reg} modules (feed-forward, norms, rotary)")
    elif compile_mode != "off" and torch.cuda.is_available():
        backend = getattr(training_args, "torch_compile_backend", None) or "inductor"
        dynamic = compile_mode == "dynamic"
        logger.info(f"torch.compile(dynamic={dynamic}, backend='{backend}')")
        model = torch.compile(
            model,
            dynamic=dynamic,
            fullgraph=False,
            backend=backend,
        )

    env_experiment_id = os.environ.get("WANDB_EXPERIMENT_ID") or os.environ.get(
        "EXPERIMENT_ID"
    )
    wandb_identity = build_training_wandb_identity(
        model_args,
        config,
        is_backbone=is_backbone,
        experiment_id=env_experiment_id,
    )

    run_identifier = build_distributed_run_identifier(
        wandb_identity,
        is_backbone=is_backbone,
        concept_num=model_args.concept_num,
    )
    # RUN_ID_SUFFIX (e.g. the arm): runs of one architecture started in the same second otherwise get the same id —
    # E33n s30 window and e33n trunks (2026-11-05 00:33:23) wrote into one W&B run.
    if os.environ.get("RUN_ID_SUFFIX"):
        run_identifier = f"{run_identifier}_{os.environ['RUN_ID_SUFFIX']}"
    setup_run_dirs(training_args, run_identifier)
    training_args.use_cpu = False

    if training_args.eval_strategy != "steps":
        training_args.eval_steps = None
    if training_args.save_strategy != "steps":
        training_args.save_steps = None

    training_extra_fields = {
        "Deletion rate": data_args.deletion_rate,
        "BiXT encoder": model_args.use_bixt,
        "Decoder layers": model_args.decoder_num_layers,
        "Objective": model_args.objective_variant,
        "Anchor loss": model_args.anchor_loss,
        "W&B group": wandb_identity.group,
        "W&B job_type": wandb_identity.job_type,
        "Prefix ratio min": data_args.prefix_ratio_min,
        "Prefix ratio max": data_args.prefix_ratio_max,
        "Split strategy": data_args.split_strategy,
        "Dataset mix (registry)": data_args.dataset_mix,
        "Dataset mix recipe": data_args.dataset_mix_recipe,
        "Batch packing mode": data_args.batch_packing_mode,
        "Length-group window": data_args.length_group_mega_batch_mult,
        "Optimizer": optim_args.optimizer,
        "Concept memory LR": optim_args.concept_memory_lr,
    }
    if model_args.objective_variant == OBJECTIVE_RECONSTRUCTION_CONTRASTIVE:
        training_extra_fields["Contrastive weight"] = model_args.contrastive_weight

    log_training_config(training_args, extra_fields=training_extra_fields)

    init_wandb(
        training_args,
        model,
        config,
        data_args,
        loss_config,
        wandb_identity.group,
        run_identifier,
        job_type=wandb_identity.job_type,
        model_type=model_type_str,
        wandb_tags=[*wandb_identity.tags, f"optim-{optim_args.optimizer}"],
        extra_config={
            **wandb_identity.to_config(),
            "deletion_rate": data_args.deletion_rate,
            "use_bixt": model_args.use_bixt,
            "bixt_token_ffn": model_args.bixt_token_ffn,
            "decoder_type": model_args.decoder_type,
            "decoder_num_layers": model_args.decoder_num_layers,
            "checkpoint_family": config.checkpoint_family,
            "pretraining_objective": config.pretraining_objective,
            "objective_variant": model_args.objective_variant,
            "anchor_loss": model_args.anchor_loss,
            "anchor_model_name": (
                model_args.anchor_model_name if model_args.anchor_loss else None
            ),
            "anchor_loss_weight": model_args.anchor_loss_weight,
            "anchor_standardize": model_args.anchor_standardize,
            "anchor_head_layers": model_args.anchor_head_layers,
            "contrastive_weight": model_args.contrastive_weight,
            "contrastive_temperature": model_args.contrastive_temperature,
            "prefix_ratio_min": data_args.prefix_ratio_min,
            "prefix_ratio_max": data_args.prefix_ratio_max,
            "min_prefix_content": data_args.min_prefix_content,
            "min_suffix_content": data_args.min_suffix_content,
            "split_strategy": data_args.split_strategy,
            "dataset_mix": data_args.dataset_mix,
            "dataset_mix_recipe": data_args.dataset_mix_recipe,
            "dataset_mix_weight_override": data_args.dataset_mix_weight_override,
            "pretokenized_manifest": data_args.pretokenized_manifest,
            "preserve_precomputed_labels": data_args.preserve_precomputed_labels,
            "batch_packing_mode": data_args.batch_packing_mode,
            "length_group_mega_batch_mult": data_args.length_group_mega_batch_mult,
            "target_tokens": (
                int(os.environ["TARGET_TOKENS"])
                if os.environ.get("TARGET_TOKENS")
                else None
            ),
            "estimated_optimizer_steps": (
                int(os.environ["ESTIMATED_STEPS"])
                if os.environ.get("ESTIMATED_STEPS")
                else None
            ),
            "optimizer": optim_args.optimizer,
            "concept_memory_lr": optim_args.concept_memory_lr,
            "muon_adamw_lr": optim_args.muon_adamw_lr,
            "muon_momentum": optim_args.muon_momentum,
            **(
                {
                    "backbone_model": model_args.backbone_model,
                    "concept_block": model_args.concept_block,
                    "concept_io_mode": model_args.concept_io_mode,
                    "read_concept_norm": model_args.read_concept_norm,
                    "read_gate_init": model_args.read_gate_init,
                    "write_gate_init": model_args.write_gate_init,
                    "concept_read_mode": model_args.concept_read_mode,
                    "concept_read_placement": model_args.concept_read_placement,
                    "tie_concept_writer": model_args.tie_concept_writer,
                    "concept_write_mode": model_args.concept_write_mode,
                    "write_update_gate_init": model_args.write_update_gate_init,
                    "inference_carry_policy": model_args.inference_carry_policy,
                    "memory_carry_dropout": model_args.memory_carry_dropout,
                    "memory_pressure_tokens": model_args.memory_pressure_tokens,
                    "memory_pressure_weight": model_args.memory_pressure_weight,
                    "lora_r": model_args.lora_r,
                    "lora_alpha": model_args.lora_alpha,
                    "lora_dropout": model_args.lora_dropout,
                    "lora_targets": model_args.lora_targets,
                    "global_attention_mode": config.global_attention_mode,
                    "arm": (
                        "concept" if model_args.concept_num > 0 else "control"
                    ),
                }
                if is_backbone
                else {}
            ),
        },
    )

    data_collator, eval_data_collator = build_pretraining_collators(
        tokenizer,
        model,
        model_args,
        data_args,
        training_args,
    )

    callbacks = []
    if loss_config.warmup_steps > 0:
        callbacks.append(ConceptLossStepCallback())
    wallclock = StopAfterHoursCallback(data_args.max_train_hours) if data_args.max_train_hours > 0 else None
    if wallclock is not None:
        callbacks.append(wallclock)
    if os.environ.get("MC_DETAIL_LOG") == "1" and hasattr(model, "layers"):  # E42: per-part norms, the loop, memory
        from training.detail_callback import DetailCallback

        callbacks.append(DetailCallback())
    if int(getattr(data_args, "flow_every", 0) or 0) > 0 or int(getattr(data_args, "snapshot_every", 0) or 0) > 0:
        from training.flow_callback import FlowCallback, SnapshotCallback

        if int(data_args.flow_every or 0) > 0:
            callbacks.append(FlowCallback(int(data_args.flow_every)))
        if int(data_args.snapshot_every or 0) > 0:
            callbacks.append(SnapshotCallback(int(data_args.snapshot_every)))

    if is_backbone:
        special_token_changes = align_special_tokens_for_training(model, tokenizer)
        if special_token_changes and is_main_process():
            logger.info(
                "Aligned backbone training special-token configs to tokenizer ids: "
                f"{special_token_changes}"
            )

    trainer = PerceiverDenoiseTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=data_collator,
        processing_class=tokenizer,
        callbacks=callbacks,
        objective_variant=model_args.objective_variant,
        contrastive_weight=model_args.contrastive_weight,
        contrastive_temperature=model_args.contrastive_temperature,
        compute_concept_ablation=(
            is_causal_ar or (is_backbone and model_args.concept_num > 0)
        ),
        eval_data_collator=eval_data_collator,
        anchor_loss=model_args.anchor_loss,
        anchor_loss_weight=model_args.anchor_loss_weight,
        anchor_standardize=model_args.anchor_standardize,
        anchor_model_name=model_args.anchor_model_name,
        optimizer_choice=optim_args.optimizer,
        concept_memory_lr=optim_args.concept_memory_lr,
        muon_adamw_lr=optim_args.muon_adamw_lr,
        muon_momentum=optim_args.muon_momentum,
        muon_follow_schedule=optim_args.muon_follow_schedule,
        muon_decay_1d=optim_args.muon_decay_1d,
        depth_mix_lr=optim_args.depth_mix_lr,
        tree_reasoner_lr=getattr(optim_args, "tree_reasoner_lr", None),
        batch_packing_mode=data_args.batch_packing_mode,
        train_lengths=train_lengths,
        length_group_mega_batch_mult=data_args.length_group_mega_batch_mult,
        step_token_mean=optim_args.loss_step_token_mean,
    )

    if is_backbone:
        decoder_desc = (
            f"backbone_concept ({model_args.backbone_model}, "
            f"frozen+LoRA r={model_args.lora_r}, C={model_args.concept_num}, "
            f"K={model_args.concept_block}, io={model_args.concept_io_mode}, "
            f"read={model_args.concept_read_mode}/{model_args.concept_read_placement}, "
            f"write={model_args.concept_write_mode}, "
            f"tied_writer={model_args.tie_concept_writer}, "
            f"infer_carry={model_args.inference_carry_policy})"
        )
    else:
        decoder_desc = (
            f"causal_ar (AR, {model_args.decoder_num_layers}L, "
            f"pos={model_args.decoder_pos_type}, "
            f"word_dropout={model_args.decoder_word_dropout})"
            if is_causal_ar
            else f"perceiver_posonly ({model_args.decoder_num_layers}L)"
        )

    if model_args.objective_variant == OBJECTIVE_CAUSAL_LM:
        objective_desc = (
            f"causal_lm (block-recurrent next-token CE, "
            f"block K={model_args.concept_block}, "
            f"concepts={'on' if model_args.concept_num > 0 else 'OFF (control arm)'})"
        )
    elif model_args.objective_variant == OBJECTIVE_PREFIX_SUFFIX:
        objective_desc = (
            f"prefix_suffix (encoder sees prefix "
            f"{data_args.prefix_ratio_min:.2f}-{data_args.prefix_ratio_max:.2f} "
            f"via {data_args.split_strategy}, decoder generates suffix)"
        )
    elif model_args.objective_variant == OBJECTIVE_RECONSTRUCTION_CONTRASTIVE:
        objective_desc = (
            f"reconstruction+contrastive (TSDAE deletion={data_args.deletion_rate}, "
            f"contrastive_weight={model_args.contrastive_weight})"
        )
    else:
        objective_desc = (
            f"reconstruction (TSDAE denoising, deletion={data_args.deletion_rate})"
        )

    logger.info("=" * 60)
    logger.info(f"STARTING TRAINING: {datetime.now()}")
    logger.info(f"  Run id          : {run_identifier}")
    logger.info(f"  W&B group       : {wandb_identity.group}")
    logger.info(f"  W&B job_type    : {wandb_identity.job_type}")
    logger.info(f"  Model type      : {model_type_str}  ({type(model).__name__})")
    logger.info(f"  Pretraining obj : {config.pretraining_objective}")
    logger.info(f"  Objective       : {objective_desc}")
    logger.info(f"  Decoder         : {decoder_desc}")
    if is_backbone:
        logger.info(
            f"  Backbone        : {model_args.backbone_model} "
            f"C{config.concept_num} K{config.concept_block} lora_r={config.lora_r} "
            f"targets={config.lora_targets}"
        )
    else:
        logger.info(
            f"  Encoder         : H{config.hidden_size} L{config.num_hidden_layers} "
            f"C{config.concept_num} token_emb={config.token_embedding_dim} "
            f"act={config.hidden_act} norm={config.norm_type} "
            f"bixt={model_args.use_bixt}"
        )
    effective_dataset = resolve_dataset_identifier(data_args)
    logger.info(
        f"  Data            : {effective_dataset} "
        f"tokenizer={data_args.tokenizer_name} max_seq={data_args.max_seq_length}"
        + (
            f" weight_override={data_args.dataset_mix_weight_override}"
            if data_args.dataset_mix_weight_override
            else ""
        )
    )
    if model_args.objective_variant == OBJECTIVE_CAUSAL_LM:
        logger.info(
            "  Eval collator   : deterministic=True (causal LM; no corruption)"
        )
    else:
        logger.info(
            f"  Eval collator   : seeded={getattr(eval_data_collator, 'seed', None)} "
            "(deterministic held-out corruption)"
        )
    logger.info("=" * 60)
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    if wallclock is not None and wallclock.stopped:
        logger.info(f"Wall-clock budget of {data_args.max_train_hours} h used at step {trainer.state.global_step}/"
                    f"{trainer.state.max_steps}; checkpoint saved, no final model. Resume with "
                    "--resume_from_checkpoint.")
        if wandb.run and is_main_process():
            wandb.finish()
        sys.exit(3)

    final_path = os.path.join(training_args.output_dir, "final")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    logger.info(f"Saved model to: {final_path}")

    if wandb.run and is_main_process():
        wandb.finish()


if __name__ == "__main__":
    main()
