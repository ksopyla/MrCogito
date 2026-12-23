"""Data position and rows trained across a change of rows per optimizer step (E42, 2026-12-21).

HF's Trainer resumes by skipping ``global_step x accumulation`` batches on every process, and it takes the per-device
batch from the checkpoint's trainer_state.json over the run's own setting. Both assume every step had the same rows.
E42's trunk ran 128 rows a step on one node and 256 on two (the checkpoint's 16 rows a card overrode the two-node
launch's 8), so each resume skipped to the wrong row and the logged tokens fell short. This mixin:

* keeps the run's own per-device batch (a warning when the checkpoint's differs);
* writes ``mc_progress.json`` into each checkpoint (before HF's own files, so a checkpoint that has its
  trainer_state.json has it too): rows trained so far, repeats included, and the data cursor, the rows of the epoch's
  order already passed;
* on resume skips to that cursor, logs tokens from the rows trained, and sets max_steps to the step at which the
  phase's rows budget (``max_steps x rows a step``, as the launcher computed it) is reached.

``MC_START_CURSOR=ROWS`` (E42 cool-down, 2026-12-23): a new phase (no checkpoint to resume) on the same rows as an
earlier run — the same manifest and trainer seed, so the same epoch order — starts at that run's data cursor and so
reads only rows the earlier run never read; its checkpoints carry the cursor on, so its own resumes need nothing.

A checkpoint without the file takes its numbers from ``MC_PROGRESS_LEGACY="BASE_STEP:ROWS_AT_BASE:ROWS_A_STEP_SINCE
[:CURSOR]"`` (rows at BASE_STEP, then ROWS_A_STEP_SINCE a step; CURSOR, the row to read next, default the rows
trained). Unset, every earlier step had today's rows, HF's own assumption: other runs resume exactly as before.
"""

from __future__ import annotations

import json
import os

from transformers import logging

logger = logging.get_logger("training.train_concept_pretraining")

PROGRESS_NAME = "mc_progress.json"


def legacy_progress(step: int, spec: str) -> tuple[int, int]:
    """(rows trained, cursor) at ``step`` from an MC_PROGRESS_LEGACY spec."""
    parts = [int(p) for p in spec.split(":")]
    if len(parts) not in (3, 4):
        raise ValueError(f"MC_PROGRESS_LEGACY {spec!r}: BASE_STEP:ROWS_AT_BASE:ROWS_A_STEP_SINCE[:CURSOR]")
    base, rows0, per = parts[:3]
    if step < base:
        raise ValueError(f"MC_PROGRESS_LEGACY starts at step {base}; the checkpoint is at step {step}")
    rows = rows0 + (step - base) * per
    return rows, (parts[3] if len(parts) == 4 else rows)


class RowsProgressMixin:
    """Mix in before ``transformers.Trainer``: ``class MyTrainer(RowsProgressMixin, Trainer)``."""

    _prog0: tuple[int, int, int, int] | None = None   # (step, rows trained, cursor, rows a step) at this run's start

    def rows_per_step(self) -> int:
        a = self.args
        return a.per_device_train_batch_size * a.gradient_accumulation_steps * a.world_size

    def rows_trained(self, step: int) -> int:
        """Rows trained through ``step`` (repeats included); HF's step x rows before train() starts."""
        if self._prog0 is None:
            return step * self.rows_per_step()
        s0, r0, _, per = self._prog0
        return r0 + (step - s0) * per

    def data_cursor(self, step: int) -> int:
        if self._prog0 is None:
            return step * self.rows_per_step()
        s0, _, c0, per = self._prog0
        return c0 + (step - s0) * per

    def _checkpoint_progress(self, ck: str) -> tuple[int, int, int]:
        with open(os.path.join(ck, "trainer_state.json")) as f:
            step = int(json.load(f)["global_step"])
        p = os.path.join(ck, PROGRESS_NAME)
        if os.path.isfile(p):
            with open(p) as f:
                d = json.load(f)
            if int(d["global_step"]) != step:
                raise ValueError(f"{p} is for step {d['global_step']}, the checkpoint for {step}")
            return step, int(d["rows_trained"]), int(d["data_cursor_rows"])
        spec = os.environ.get("MC_PROGRESS_LEGACY")
        if spec:
            return (step, *legacy_progress(step, spec))
        r = step * self.rows_per_step()
        return step, r, r

    def train(self, resume_from_checkpoint=None, trial=None, ignore_keys_for_eval=None, **kwargs):
        import transformers.trainer as hf

        ck = resume_from_checkpoint
        if isinstance(ck, bool):
            ck = hf.get_last_checkpoint(self.args.output_dir) if ck else None
        per = self.rows_per_step()
        s0, r0, c0 = self._checkpoint_progress(ck) if ck else (0, 0, 0)
        self._prog0 = (s0, r0, c0, per)
        orig_skip = hf.skip_first_batches
        if ck and (r0, c0) != (s0 * per, s0 * per):   # a history HF's own resume would get wrong
            micro = self.args.per_device_train_batch_size * self.args.world_size   # rows of one batch on every process
            n = len(self.train_dataset)
            accum = self.args.gradient_accumulation_steps
            if c0 % micro:
                raise ValueError(f"data cursor {c0} is not a whole number of {micro}-row batches")
            if c0 >= n or s0 >= (n // micro) // accum:
                raise NotImplementedError(f"resume across an epoch boundary with a changed step (cursor {c0}, "
                                          f"{n} rows, step {s0})")
            k = c0 // micro

            def skip(dataloader, num_batches=0):
                logger.warning(f"resume at step {s0}: skipping {k} batches a process (data cursor {c0} rows, "
                               f"{r0} rows trained) instead of HF's {num_batches}")
                return orig_skip(dataloader, k)

            hf.skip_first_batches = skip
            if self.args.max_steps > 0:   # the launcher's steps = the phase's rows / today's rows a step
                self._set_rows_budget(self.args.max_steps * per, s0, r0, per)
        elif self.args.max_steps > 0 and os.environ.get("MC_ROWS_STOP"):
            self._set_rows_budget(self.args.max_steps * per, s0, r0, per)
        self._start_skip = 0
        start = os.environ.get("MC_START_CURSOR")
        if start and not ck:   # a new phase on another run's rows, from that run's data cursor
            c = int(start)
            micro = self.args.per_device_train_batch_size * self.args.world_size
            n = len(self.train_dataset)
            if c % micro:
                raise ValueError(f"MC_START_CURSOR {c} is not a whole number of {micro}-row batches")
            if self.args.max_steps > 0 and c + self.args.max_steps * per > n:
                raise NotImplementedError(f"MC_START_CURSOR {c} + {self.args.max_steps} steps of {per} rows passes "
                                          f"the epoch's {n} rows")
            self._prog0 = (0, 0, c, per)
            self._start_skip = c // micro
        try:
            return super().train(resume_from_checkpoint=ck, trial=trial, ignore_keys_for_eval=ignore_keys_for_eval,
                                 **kwargs)
        finally:
            hf.skip_first_batches = orig_skip

    def get_train_dataloader(self):
        dl = super().get_train_dataloader()
        k = getattr(self, "_start_skip", 0)
        if k:
            from accelerate import skip_first_batches

            logger.warning(f"new phase from data cursor {self._prog0[2]} rows (MC_START_CURSOR): skipping {k} "
                           f"batches a process")
            dl = skip_first_batches(dl, k)
        return dl

    def _set_rows_budget(self, budget: int, s0: int, r0: int, per: int) -> None:
        """max_steps -> the step at which ``budget`` rows are trained (MC_ROWS_STOP lowers the budget: the phase ends
        early without changing its run name or schedule, e.g. E42's trunk at 80B tokens of a 150B launch)."""
        stop = os.environ.get("MC_ROWS_STOP")
        if stop:
            budget = min(budget, int(stop))
        steps = s0 + max(0, -(-(budget - r0) // per))
        logger.warning(f"max_steps {self.args.max_steps} -> {steps}: {budget} rows budget"
                       f"{' (MC_ROWS_STOP)' if stop else ''}, {r0} trained by step {s0}, {per} rows a step from here")
        self.args.max_steps = steps

    def _inner_training_loop(self, batch_size=None, *args, **kwargs):
        # HF replaces the run's per-device batch with the checkpoint's (trainer.py: state.train_batch_size)
        want = self.args.per_device_train_batch_size * max(1, self.args.n_gpu)
        if batch_size is not None and batch_size != want and not self.args.auto_find_batch_size:
            logger.warning(f"the checkpoint's per-device batch {batch_size} replaced by this run's {want}")
            batch_size = want
        return super()._inner_training_loop(batch_size, *args, **kwargs)

    def _save_checkpoint(self, model, trial):
        if self.args.should_save:
            from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

            step = self.state.global_step
            out = os.path.join(self._get_output_dir(trial=trial), f"{PREFIX_CHECKPOINT_DIR}-{step}")
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, PROGRESS_NAME), "w") as f:
                json.dump({"global_step": step, "rows_trained": self.rows_trained(step),
                           "data_cursor_rows": self.data_cursor(step),
                           "rows_per_step": self.rows_per_step()}, f)
        return super()._save_checkpoint(model, trial)

