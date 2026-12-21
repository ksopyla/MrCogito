"""Custom Trainer behavior shared by concept-pretraining model families."""

import os
import time
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import AutoModel, Trainer, logging
from transformers.modeling_outputs import MaskedLMOutput

from data.length_grouped_sampler import CachedLengthGroupedSampler
from nn.concept_encoder_perceiver import ConceptEncoderForDenoisingPerceiver
from training.concept_pretraining_objectives import (
    OBJECTIVE_CAUSAL_LM,
    OBJECTIVE_PREFIX_SUFFIX,
    OBJECTIVE_RECONSTRUCTION,
)
from training.rows_progress import RowsProgressMixin
from training.utils_training import is_main_process


logger = logging.get_logger("training.train_concept_pretraining")


class PerceiverDenoiseTrainer(RowsProgressMixin, Trainer):
    def __init__(
        self,
        *args,
        objective_variant: str,
        contrastive_weight: float,
        contrastive_temperature: float,
        compute_concept_ablation: bool = False,
        concept_ablation_batches: int = 5,
        eval_data_collator=None,
        anchor_loss: bool = False,
        anchor_loss_weight: float = 0.5,
        anchor_standardize: bool = True,
        anchor_model_name: Optional[str] = None,
        optimizer_choice: str = "adam",
        concept_memory_lr: Optional[float] = None,
        muon_adamw_lr: float = 2e-3,
        muon_momentum: float = 0.95,
        muon_follow_schedule: bool = False,
        muon_decay_1d: bool = True,
        depth_mix_lr: Optional[float] = None,
        tree_reasoner_lr: Optional[float] = None,
        batch_packing_mode: str = "none",
        train_lengths=None,
        length_group_mega_batch_mult: int = 20,
        step_token_mean: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # E37 SFT (--loss_step_token_mean): the CE as the token mean over the optimizer step (see compute_loss)
        self.step_token_mean = bool(step_token_mean)
        if self.step_token_mean:
            import inspect

            fwd = getattr(self.accelerator.unwrap_model(self.model), "forward", None)
            if objective_variant != OBJECTIVE_CAUSAL_LM or fwd is None or \
                    "ce_norm" not in inspect.signature(fwd).parameters:
                raise ValueError("loss_step_token_mean needs the causal_lm objective and a model forward with "
                                 "ce_norm (perceiver_ar)")
        self.objective_variant = objective_variant
        self.contrastive_weight = contrastive_weight
        self.contrastive_temperature = contrastive_temperature
        self.compute_concept_ablation = compute_concept_ablation
        self.concept_ablation_batches = concept_ablation_batches
        self.eval_data_collator = eval_data_collator
        self.optimizer_choice = optimizer_choice
        self.concept_memory_lr = concept_memory_lr
        self.muon_adamw_lr = muon_adamw_lr
        self.muon_momentum = muon_momentum
        self.muon_follow_schedule = bool(muon_follow_schedule)
        self.muon_decay_1d = bool(muon_decay_1d)
        self.depth_mix_lr = depth_mix_lr
        self.tree_reasoner_lr = tree_reasoner_lr
        self.batch_packing_mode = batch_packing_mode
        self.train_lengths = train_lengths
        self.length_group_mega_batch_mult = length_group_mega_batch_mult
        self._padding_totals = {
            "real_tokens": 0.0,
            "padded_tokens": 0.0,
            "rows": 0.0,
            "batch_max_length": 0.0,
            "batches": 0.0,
        }
        self._padding_window_started: float | None = None
        self._think_acc: dict[int, list] = {}   # E42: thinking-loop passes T -> [loss sum (device), micro-steps]
        self._detail_log = os.environ.get("MC_DETAIL_LOG") == "1"   # E42: the detailed W&B numbers
        self.anchor_loss = anchor_loss
        self.anchor_loss_weight = anchor_loss_weight
        self.anchor_standardize = anchor_standardize
        self.anchor_teacher = None
        if anchor_loss:
            if anchor_model_name is None:
                raise ValueError("anchor_loss=True requires anchor_model_name.")
            logger.info(f"Loading frozen anchor teacher: {anchor_model_name}")
            teacher = AutoModel.from_pretrained(anchor_model_name)
            teacher.eval()
            teacher.requires_grad_(False)
            self.anchor_teacher = teacher.to(self.args.device)

    def _get_train_sampler(self, train_dataset=None):
        dataset = train_dataset if train_dataset is not None else self.train_dataset
        if self.batch_packing_mode in ("none", "pack"):
            # 'pack' already materialised fixed-size bins (data.packed_dataset.PackedDataset);
            # HF's random sampler shuffles bins and Accelerate shards them across ranks.
            return super()._get_train_sampler(train_dataset)
        if self.batch_packing_mode != "length_group":
            raise ValueError(f"Unknown batch_packing_mode={self.batch_packing_mode!r}.")
        if dataset is None or not hasattr(dataset, "__len__"):
            raise ValueError("length_group requires a map-style training dataset.")
        if self.train_lengths is None:
            raise ValueError("length_group requires cached train_lengths.")
        if len(self.train_lengths) != len(dataset):
            raise ValueError(
                f"Cached lengths contain {len(self.train_lengths)} rows but the "
                f"training dataset contains {len(dataset)}."
            )
        if self.args.group_by_length:
            raise ValueError(
                "Do not combine TrainingArguments.group_by_length with "
                "batch_packing_mode='length_group'."
            )
        # Match HF's native behavior: grouping spans one gradient-accumulation
        # window, while Accelerate remains responsible for disjoint DDP sharding.
        grouping_batch_size = (
            self.args.train_batch_size * self.args.gradient_accumulation_steps
        )
        return CachedLengthGroupedSampler(
            self.train_lengths,
            grouping_batch_size,
            seed=self.args.seed,
            mega_batch_mult=self.length_group_mega_batch_mult,
        )

    def _record_padding_metrics(self, attention_mask: torch.Tensor | None) -> None:
        if attention_mask is None or attention_mask.ndim != 2:
            return
        if self._padding_window_started is None:
            self._padding_window_started = time.perf_counter()
        real_tokens = float(attention_mask.detach().sum().item())
        slots = float(attention_mask.numel())
        self._padding_totals["real_tokens"] += real_tokens
        self._padding_totals["padded_tokens"] += slots - real_tokens
        self._padding_totals["rows"] += float(attention_mask.shape[0])
        self._padding_totals["batch_max_length"] += float(attention_mask.shape[1])
        self._padding_totals["batches"] += 1.0

    def _flush_padding_metrics(self) -> dict[str, float]:
        keys = (
            "real_tokens",
            "padded_tokens",
            "rows",
            "batch_max_length",
            "batches",
        )
        # MPS (local smoke on Apple silicon) has no float64; counts fit float32 there.
        acc_dtype = torch.float32 if self.args.device.type == "mps" else torch.float64
        values = torch.tensor(
            [self._padding_totals[key] for key in keys],
            dtype=acc_dtype,
            device=self.args.device,
        )
        elapsed = torch.tensor(
            max(
                time.perf_counter() - (self._padding_window_started or time.perf_counter()),
                1e-9,
            ),
            dtype=acc_dtype,
            device=self.args.device,
        )
        # Always reduce when DDP is up, even if this rank saw zero batches.
        # Returning early on a rank-local empty window would hang the collective.
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(elapsed, op=torch.distributed.ReduceOp.MAX)
        for key in self._padding_totals:
            self._padding_totals[key] = 0.0
        self._padding_window_started = None
        real_tokens, padded_tokens, rows, max_lengths, batches = values.tolist()
        if batches == 0:
            return {}
        total_slots = real_tokens + padded_tokens
        return {
            "data/pad_ratio": padded_tokens / total_slots if total_slots else 0.0,
            "data/real_tokens_per_batch": real_tokens / batches,
            "data/padded_tokens_per_batch": padded_tokens / batches,
            "data/mean_sequence_length": real_tokens / rows,
            "data/mean_batch_max_length": max_lengths / batches,
            "perf/real_tokens_per_second": real_tokens / float(elapsed.item()),
        }

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        # Periodic training logs use ``loss`` on every rank. The final train()
        # summary uses ``train_loss``, also on every rank. Rank-zero-only eval
        # and ablation logs use neither key, so they must not enter a collective.
        if "loss" in logs or "train_loss" in logs:
            logs = {**logs, **self._flush_padding_metrics()}
            for cb in self.callback_handler.callbacks:  # E33p instrumentation (training/flow_callback.py)
                if hasattr(cb, "pop_flow"):
                    logs = {**logs, **cb.pop_flow()}
            # E39: a read's own numbers since the last log (the living grouping, readout R4); local, no collective
            model = self.accelerator.unwrap_model(self.model) if hasattr(self, "accelerator") else self.model
            pop = getattr(model, "pop_train_stats", None)
            if callable(pop):
                logs = {**logs, **pop()}
            if self._think_acc:   # E42: rank-local means (T is drawn the same on every card); the scaled micro loss
                for T, (tot, n) in sorted(self._think_acc.items()):
                    logs[f"think/loss_T{T}"] = float(tot) / max(n, 1) * self.current_gradient_accumulation_steps
                    logs[f"think/share_T{T}"] = n / max(sum(v[1] for v in self._think_acc.values()), 1)
                self._think_acc = {}
            if self._detail_log and "data/mean_sequence_length" in logs:
                # tokens trained (repeats included) from the rows a step of every stretch (training/rows_progress.py)
                logs["tokens_B"] = (self.rows_trained(self.state.global_step)
                                    * logs["data/mean_sequence_length"] / 1e9)
                now = time.perf_counter()   # wall seconds a step since the last log (evaluations included)
                last = getattr(self, "_last_log_at", None)
                if last is not None and self.state.global_step > last[1]:
                    logs["perf/step_seconds"] = (now - last[0]) / (self.state.global_step - last[1])
                self._last_log_at = (now, self.state.global_step)
        super().log(logs, start_time=start_time)

    def _wrap_model(self, model, training=True, dataloader=None):
        """E42 (2026-12-20), multi-node data parallelism over TCP: MC_DDP_BF16=1 sends the gradients in bf16 (half
        the bytes between nodes; the optimizer still steps fp32 gradients) and MC_DDP_BUCKET_MB sets DDP's bucket
        size (fewer, larger messages). Both act on the DDP options the Trainer hands accelerate; unset: unchanged."""
        model = super()._wrap_model(model, training=training, dataloader=dataloader)
        h = getattr(self.accelerator, "ddp_handler", None)
        if h is not None:
            if os.environ.get("MC_DDP_BF16") == "1":
                from accelerate.utils import DDPCommunicationHookType

                h.comm_hook = DDPCommunicationHookType.BF16
            if os.environ.get("MC_DDP_BUCKET_MB"):
                h.bucket_cap_mb = int(os.environ["MC_DDP_BUCKET_MB"])
        return model

    def create_optimizer(self):
        """Build the configured Adam or Muon optimizer."""
        if self.optimizer_choice == "muon":
            if self.concept_memory_lr is not None:
                raise ValueError(
                    "concept_memory_lr is only supported with optimizer='adam'; "
                    "Muon routes parameters by tensor shape rather than E10 parameter role."
                )
            from nn.muon import Muon

            params = self.model.parameters()
            # Fresh parts added to a trained model get their own AdamW group at a constant rate without weight
            # decay; everything else as before. E40: the depth mixes (`depth_mix.`); E41: the tree's reasoner
            # (`tree_reasoner.`) in a retrofit, where the body trains at the released model's tiny final rates.
            own = [(tag, lr) for tag, lr in (("depth_mix.", self.depth_mix_lr),
                                             ("tree_reasoner.", self.tree_reasoner_lr),
                                             ("tree_writer.", self.tree_reasoner_lr)) if lr is not None]
            if own:
                named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
                tags = tuple(t for t, _ in own)
                params = [{"params": [p for n, p in named if not any(t in n for t in tags)]}]
                for tag, lr in own:
                    grp = [p for n, p in named if tag in n]
                    if not grp:
                        if tag in ("tree_reasoner.", "tree_writer."):  # either may be absent (one rate for both)
                            continue
                        raise ValueError(f"a learning rate is set for {tag!r} but the model has no such parameters")
                    params.append({"params": grp, "adamw_lr": float(lr), "weight_decay": 0.0,
                                   "follow_schedule": False, "max_aspect": 0.0})
            self.optimizer = Muon(
                params,
                lr=self.args.learning_rate,
                momentum=self.muon_momentum,
                adamw_lr=self.muon_adamw_lr,
                weight_decay=self.args.weight_decay,
                follow_schedule=self.muon_follow_schedule,
                decay_1d=self.muon_decay_1d,
            )
            return self.optimizer
        if self.concept_memory_lr is not None:
            return self._create_backbone_differential_adamw()
        return super().create_optimizer()

    @staticmethod
    def _backbone_parameter_role(name: str) -> str:
        """Classify backbone-concept trainables for differential AdamW.

        ``write_head.*`` deliberately includes E16's depth-specific gates alongside
        the shared writer, while unknown future trainables still fail closed.
        """
        if name.startswith("module."):
            name = name[len("module.") :]
        if "lora_A" in name or "lora_B" in name:
            return "lora"
        if (
            name == "concept_init"
            or name.startswith("write_head.")
            or name.endswith(".gate")
            or ".read_branch.concept_norm." in name
        ):
            return "concept_memory"
        return "unknown"

    def _create_backbone_differential_adamw(self):
        if self.concept_memory_lr is None or self.concept_memory_lr <= 0:
            raise ValueError("concept_memory_lr must be a positive float when set.")
        family = getattr(self.model.config, "checkpoint_family", None)
        if family != "backbone_concept":
            raise ValueError(
                "concept_memory_lr requires the backbone_concept family; "
                f"got checkpoint_family={family!r}."
            )

        decay_names = set(self.get_decay_parameter_names(self.model))
        buckets = {
            ("lora", True): [],
            ("lora", False): [],
            ("concept_memory", True): [],
            ("concept_memory", False): [],
        }
        unknown = []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            role = self._backbone_parameter_role(name)
            if role == "unknown":
                unknown.append(name)
                continue
            # Preserve the usual no-decay treatment for gains, biases, and scalar gates.
            use_decay = name in decay_names and parameter.ndim >= 2
            buckets[(role, use_decay)].append(parameter)
        if unknown:
            preview = ", ".join(unknown[:8])
            raise ValueError(
                "Differential AdamW found unclassified trainable backbone parameters: "
                f"{preview}"
            )

        grouped_parameters = []
        for (role, use_decay), parameters in buckets.items():
            if not parameters:
                continue
            grouped_parameters.append(
                {
                    "params": parameters,
                    "lr": (
                        self.concept_memory_lr
                        if role == "concept_memory"
                        else self.args.learning_rate
                    ),
                    "weight_decay": self.args.weight_decay if use_decay else 0.0,
                    "group_name": f"{role}_{'decay' if use_decay else 'no_decay'}",
                }
            )

        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(
            self.args, self.model
        )
        self.optimizer = optimizer_cls(grouped_parameters, **optimizer_kwargs)
        logger.info(
            "Differential AdamW: LoRA LR=%g, concept-memory LR=%g, groups=%s",
            self.args.learning_rate,
            self.concept_memory_lr,
            [
                (group["group_name"], len(group["params"]), group["weight_decay"])
                for group in grouped_parameters
            ],
        )
        return self.optimizer

    def _anchor_mse(
        self,
        base_model,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        concept_repr: torch.Tensor,
    ) -> torch.Tensor:
        target_mask = labels != -100
        with torch.no_grad():
            teacher_hidden = self.anchor_teacher(
                input_ids=input_ids,
                attention_mask=target_mask.long(),
            ).last_hidden_state
        return base_model.compute_anchor_loss(
            concept_repr,
            teacher_hidden,
            target_mask,
            standardize=self.anchor_standardize,
        )

    def _anchor_compute_loss(self, base_model, inputs, return_outputs):
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        labels = inputs["labels"]

        task_loss, logits, encoder_outputs = base_model.encode_decode_loss(
            input_ids,
            attention_mask,
            input_ids,
            labels,
            target_attention_mask=attention_mask,
        )
        concept_repr = encoder_outputs.last_hidden_state
        anchor_mse = self._anchor_mse(base_model, input_ids, labels, concept_repr)
        total_loss = task_loss + self.anchor_loss_weight * anchor_mse

        outputs = MaskedLMOutput(
            loss=total_loss,
            logits=logits,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )
        return (total_loss, outputs) if return_outputs else total_loss

    def get_eval_dataloader(self, eval_dataset=None):
        """Use a separate seeded collator for deterministic evaluation."""
        if self.eval_data_collator is None:
            return super().get_eval_dataloader(eval_dataset)
        original_collator = self.data_collator
        self.data_collator = self.eval_data_collator
        try:
            return super().get_eval_dataloader(eval_dataset)
        finally:
            self.data_collator = original_collator

    @torch.no_grad()
    def _concept_ablation_metrics(self) -> dict:
        base_model = self.model.module if hasattr(self.model, "module") else self.model
        if not hasattr(base_model, "concept_ablation_ce"):
            return {}
        window_k = getattr(base_model.config, "decoder_context_window", None)
        dataloader = self.get_eval_dataloader()
        device = self.args.device
        sums: dict = {}
        n = 0
        rank_metrics: dict = {}
        anchor_sum = 0.0
        anchor_n = 0
        for i, batch in enumerate(dataloader):
            if i >= self.concept_ablation_batches:
                break
            labels = batch["labels"].to(device)
            if "prefix_input_ids" in batch:
                prefix_attention_mask = batch.get("prefix_attention_mask")
                if prefix_attention_mask is not None:
                    prefix_attention_mask = prefix_attention_mask.to(device)
                encoder_input_ids = batch["prefix_input_ids"].to(device)
                encoder_attention_mask = prefix_attention_mask
                metrics = base_model.concept_ablation_ce(
                    prefix_input_ids=encoder_input_ids,
                    prefix_attention_mask=prefix_attention_mask,
                    suffix_input_ids=batch["suffix_input_ids"].to(device),
                    labels=labels,
                    window_k=window_k,
                )
            else:
                encoder_input_ids = batch["input_ids"].to(device)
                encoder_attention_mask = batch.get("attention_mask")
                if encoder_attention_mask is not None:
                    encoder_attention_mask = encoder_attention_mask.to(device)
                metrics = base_model.concept_ablation_ce(
                    encoder_input_ids,
                    encoder_attention_mask,
                    labels,
                    window_k=window_k,
                )
            for name, value in metrics.items():
                sums[name] = sums.get(name, 0.0) + value
            if (
                self.anchor_loss
                and self.anchor_teacher is not None
                and "prefix_input_ids" not in batch
            ):
                concepts_eval = base_model.encode_concepts(
                    input_ids=encoder_input_ids,
                    attention_mask=encoder_attention_mask,
                    return_dict=True,
                ).last_hidden_state
                anchor_sum += self._anchor_mse(
                    base_model,
                    encoder_input_ids,
                    labels,
                    concepts_eval,
                ).item()
                anchor_n += 1
            if not rank_metrics:
                rank_metrics = self._concept_effective_rank(
                    base_model,
                    encoder_input_ids,
                    encoder_attention_mask,
                )
            n += 1
        if n == 0:
            return {}
        out = {f"concept_ablation/{name}": value / n for name, value in sums.items()}
        out.update(rank_metrics)
        if hasattr(base_model, "concept_gate_metrics"):
            out.update(base_model.concept_gate_metrics())
        if anchor_n > 0:
            out["anchor/mse_eval"] = anchor_sum / anchor_n
        return out

    @torch.no_grad()
    def _concept_effective_rank(self, base_model, input_ids, attention_mask) -> dict:
        try:
            banks = None
            if (
                hasattr(base_model, "encode_concept_banks")
                and getattr(base_model.config, "concept_io_mode", None)
                == "per_layer_banks"
            ):
                banks = base_model.encode_concept_banks(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).float()
                concepts = banks[:, -1]
            else:
                concepts = base_model.encode_concepts(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=True,
                ).last_hidden_state.float()
            concept_mean = concepts.mean(dim=0)
            singular_values = torch.linalg.svdvals(concept_mean)
            effective_rank = (
                singular_values.sum() / (singular_values.max() + 1e-8)
            ).item()
            max_rank = min(concept_mean.shape)
            metrics = {
                "concept_geometry/effective_rank": effective_rank,
                "concept_geometry/effective_rank_normalized": effective_rank / max_rank,
            }
            from analysis.concept_analysis import compute_within_sample_concept_rank

            within = compute_within_sample_concept_rank(concepts)
            metrics.update(
                {
                    f"concept_geometry/{name}": value
                    for name, value in within.items()
                }
            )
            if banks is not None:
                from analysis.concept_analysis import compute_concept_geometry_metrics

                rankme_by_bank = []
                for bank_index in range(banks.shape[1]):
                    bank = banks[:, bank_index]
                    bank_within = compute_within_sample_concept_rank(bank)
                    bank_geometry = compute_concept_geometry_metrics(bank)
                    prefix = f"concept_geometry/bank_{bank_index}"
                    metrics.update(
                        {
                            f"{prefix}/{name}": value
                            for name, value in bank_within.items()
                        }
                    )
                    metrics[f"{prefix}/mean_concept_similarity"] = bank_geometry[
                        "mean_concept_similarity"
                    ]
                    metrics[f"{prefix}/max_concept_similarity"] = bank_geometry[
                        "max_concept_similarity"
                    ]
                    rankme_by_bank.append(
                        bank_within["within_sample_rankme_mean"]
                    )
                rank_tensor = torch.tensor(rankme_by_bank, dtype=torch.float32)
                metrics["concept_geometry/banks_rankme_min"] = float(
                    rank_tensor.min().item()
                )
                metrics["concept_geometry/banks_rankme_median"] = float(
                    rank_tensor.median().item()
                )
                metrics["concept_geometry/banks_rankme_max"] = float(
                    rank_tensor.max().item()
                )
            return metrics
        except Exception as exc:
            if getattr(base_model.config, "checkpoint_family", None) == "backbone_concept":
                raise RuntimeError(
                    "E10 within-sample RankMe is a registered kill gate and failed to compute."
                ) from exc
            logger.warning(f"Concept geometry probe failed: {exc}")
            return {}

    def evaluate(self, *args, **kwargs):
        metrics = super().evaluate(*args, **kwargs)
        if self.compute_concept_ablation and is_main_process():
            ablation = self._concept_ablation_metrics()
            if ablation:
                metrics.update(ablation)
                self.log(ablation)
        return metrics

    def _contrastive_loss(
        self,
        model: ConceptEncoderForDenoisingPerceiver,
        concept_repr_a: torch.Tensor,
        concept_repr_b: torch.Tensor,
    ) -> torch.Tensor:
        pooled_a = F.normalize(model.pool_concepts(concept_repr_a), dim=-1)
        pooled_b = F.normalize(model.pool_concepts(concept_repr_b), dim=-1)
        similarity = pooled_a @ pooled_b.T / self.contrastive_temperature
        labels = torch.arange(similarity.size(0), device=similarity.device)
        return (
            F.cross_entropy(similarity, labels)
            + F.cross_entropy(similarity.T, labels)
        ) / 2.0

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        """With step_token_mean: the step's next-token target count over all its micro-batches and processes
        (labels[:, 1:] != -100, the targets the model's shift trains). HF counts only for models whose forward
        takes **kwargs, which ours deliberately does not."""
        batch_samples, num_items = super().get_batch_samples(epoch_iterator, num_batches, device)
        if self.step_token_mean and batch_samples and "labels" in batch_samples[0]:
            n = torch.stack([(b["labels"][:, 1:] != -100).sum() for b in batch_samples]).sum().to(device)
            if self.accelerator.num_processes > 1:
                n = self.accelerator.gather(n.reshape(1)).sum()
            num_items = n
        return batch_samples, num_items

    def training_step(self, model, inputs, num_items_in_batch=None):
        """E41 tree_kl_split: after the normal forward's backward, the KL's summaries-only student pass of the same
        row runs and backpropagates on its own (scaled as the Trainer scales the loss), so the two passes'
        activations never coexist. One process only: under DDP the second backward would not be all-reduced."""
        memlog = bool(os.environ.get("E41_MEMLOG")) and torch.cuda.is_available()
        if memlog:
            torch.cuda.reset_peak_memory_stats()
        base = model.module if hasattr(model, "module") else model
        base._train_progress = self.state.global_step / max(int(self.state.max_steps or 0), 1)  # tree_row_mix_end
        loss = super().training_step(model, inputs, num_items_in_batch)
        T = getattr(base, "_think_last", None) if self._detail_log else None
        if T is not None:   # E42: the training loss by the passes the loop ran on this micro-step (same T every card)
            acc = self._think_acc.setdefault(int(T), [torch.zeros((), device=loss.device), 0])
            acc[0] += loss.detach().float()
            acc[1] += 1
        if memlog:
            print(f"[memlog] step {self.state.global_step}: normal pass peak "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, held after its backward "
                  f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
        if getattr(base, "_tree_kl_pending", None) is None:
            return loss
        if self.accelerator.num_processes > 1:
            raise RuntimeError("tree_kl_split runs on one process only (its second backward bypasses DDP)")
        if memlog:
            torch.cuda.reset_peak_memory_stats()
        # the model's forward runs under accelerate's mixed-precision wrapper; this call goes around it, so it takes
        # the same autocast itself (without it the student pass ran in fp32: twice the activations, 2026-12-01)
        with self.compute_loss_context_manager(), self.accelerator.autocast():
            kl = base.tree_kl_pending_loss()
        if memlog:
            print(f"[memlog] student forward peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, held "
                  f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
        kl = kl / self.current_gradient_accumulation_steps
        self.accelerator.backward(kl)
        if memlog:
            print(f"[memlog] student backward peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        return loss + kl.detach()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.step_token_mean and model.training and num_items_in_batch is not None:
            # this micro-batch's CE sum / (step targets per micro-batch per process): the Trainer then divides by
            # the accumulation steps and DDP averages the processes, so the CE is the step's token mean
            per = self.current_gradient_accumulation_steps * self.accelerator.num_processes
            inputs = {**inputs, "ce_norm": num_items_in_batch.clamp(min=1).float() / per}
        del num_items_in_batch
        if model.training:
            self._record_padding_metrics(inputs.get("attention_mask"))
        if not model.training or (
            self.objective_variant
            in {OBJECTIVE_RECONSTRUCTION, OBJECTIVE_PREFIX_SUFFIX, OBJECTIVE_CAUSAL_LM}
            and not self.anchor_loss
        ):
            outputs = model(**inputs)
            return (outputs.loss, outputs) if return_outputs else outputs.loss

        base_model = model.module if hasattr(model, "module") else model
        if self.anchor_loss:
            return self._anchor_compute_loss(base_model, inputs, return_outputs)

        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        labels = inputs["labels"]

        encoder_outputs_a = base_model.encode_concepts(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        concept_repr_a = encoder_outputs_a.last_hidden_state
        decoder_output = base_model.decode_from_concepts(
            concept_repr_a,
            seq_length=input_ids.size(1),
        )
        logits, task_loss = base_model.reconstruction_loss(decoder_output, labels)

        if base_model.loss_manager.is_enabled:
            total_loss = base_model.loss_manager(
                task_loss=task_loss,
                concept_repr=concept_repr_a,
            )
        else:
            total_loss = task_loss

        encoder_outputs_b = base_model.encode_concepts(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        contrastive_loss = self._contrastive_loss(
            base_model,
            concept_repr_a=concept_repr_a,
            concept_repr_b=encoder_outputs_b.last_hidden_state,
        )
        total_loss = total_loss + self.contrastive_weight * contrastive_loss

        outputs = MaskedLMOutput(
            loss=total_loss,
            logits=logits,
            hidden_states=encoder_outputs_a.hidden_states,
            attentions=encoder_outputs_a.attentions,
        )
        return (total_loss, outputs) if return_outputs else total_loss
