"""Scoring a short answer after a very long text (LongBench v2), for our models and for stock Hub models.

The harness scores a multiple-choice question by the likelihood of each answer after the prompt. Its two model
classes build the scores of EVERY position of the prompt ([1, S, V] numbers: 16 GB at 32k tokens for a 128k
vocabulary), although only the last one or two are read. The classes here return the scores of the last `TAIL`
positions only, one text at a time, so the cost of a long text is the model's own forward and nothing else:

- `PerceiverTailLM` (ours): one forward up to `one_forward` tokens (262,144, the length the model card states; from
  `list_from` = 131,072 tokens with the table-free read, as every long evaluation of ours); a longer text is read
  window by window (`hidden_states_streamed`: 65,536-token windows, 8,192 overlap) with the two test-time switches
  the model card documents for texts past 256k: the length scale (the reading layer's queries × log n / log 262,144)
  and the carry (64). Both are undone after the text.
- `HFTailLM` (any Hub causal LM): the model's own forward, with the INPUT of its output layer cut to the last
  positions (a hook on that layer), so whatever the model does around the layer (a final norm, a cap on the scores)
  stays the model's own code. Run without the key-value cache (`use_cache=False`: nothing is generated, and the
  cache of a 32k-token text is memory for nothing). Checked once on a short text against the same forward with the
  layer on every position (`check_tail`), so a model for which the cut changes the scores fails loudly instead of
  scoring wrongly. In bfloat16 the cached and the uncached forward of one model differ by rounding (measured
  2026-12-22 on a GPU: 0.03-0.05 nats on average over the vocabulary, up to 0.4 on single tokens, for
  Qwen3-0.6B-Base and SmolLM2-135M); the check therefore compares uncached with uncached.

How a text longer than the model's window is cut (`keep_end`), for every model alike: the END is kept, i.e. the last
part of the document, then the question, the four choices and "Answer:"; the instruction line and the start of the
document go. This is the harness's own rule with one difference: when the model's tokenizer starts a text with a
start-of-text token, that token stays first (the harness would cut it off with the rest). LongBench v2's own script
instead keeps the first and the last half of the window and drops the middle, so numbers here are not comparable
with its leaderboard for models that have to cut.

The prompt is tokenised once per document (`_encode_pair`); the harness's class tokenises it twice per choice.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parents[1]))

from lm_eval.models.huggingface import HFLM  # noqa: E402

TAIL = 16                 # positions scored at the end of a text; an answer may not be longer
ONE_FORWARD = 262_144     # ours: tokens read in one forward
LIST_FROM = 131_072       # ours: from this length the table-free read
WINDOW, OVERLAP = 65_536, 8_192
SCALE_REF = 262_144       # ours: the length scale is log n / log SCALE_REF past this length
CARRY = 64


def keep_end(ctx: list[int], cont: list[int], max_length: int, keep_first: bool = False) -> tuple[list[int], int]:
    """(`ctx` cut to what a window of `max_length` tokens reads together with `cont`, tokens dropped). The harness
    feeds the last `max_length + 1` tokens of ctx + cont without the very last one; the same here, and with
    `keep_first` the first token (a start-of-text token) stays and one more token of text goes instead."""
    room = max_length + 1 - len(cont)
    if room < 1:
        raise ValueError(f"an answer of {len(cont)} tokens does not fit a window of {max_length}")
    if len(ctx) <= room:
        return ctx, 0
    out = ctx[:1] + ctx[len(ctx) - (room - 1):] if keep_first and room > 1 else ctx[len(ctx) - room:]
    return out, len(ctx) - len(out)


class LongTextScoring:
    """Mixin in front of an `HFLM` subclass: the explicit cut, one tokenisation per document, per-text records.
    `texts` maps `hash(prompt string)` to {"tokens", "read", "cut", "seconds"} for the runner."""

    tail = TAIL

    def start_records(self) -> None:
        self.texts: dict = {}
        self._last_ctx = (None, None)
        self._by_input: dict = {}

    def _encode_pair(self, context: str, continuation: str):
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]
        last = getattr(self, "_last_ctx", (None, None))
        if last[0] is not context and last[0] != context:
            last = self._last_ctx = (context, self.tok_encode(context))
        ctx = last[1]
        # the answer's tokens as the harness finds them (the whole string's tokens past the prompt's), from the
        # prompt's last lines only: tokenisers do not merge across a line break
        cut = context.rfind("\n", 0, max(0, len(context) - 64)) + 1
        end = context[cut:]
        whole = self.tok_encode(end + continuation, add_special_tokens=False)
        cont = whole[len(self.tok_encode(end, add_special_tokens=False)):]
        return ctx, cont

    def _loglikelihood_tokens(self, requests, disable_tqdm: bool = False, override_bs: Optional[int] = None):
        if not hasattr(self, "texts"):
            self.start_records()
        bos = getattr(self.tokenizer, "bos_token_id", None)
        cut_reqs = []
        for key, ctx, cont in requests:
            if len(cont) > self.tail:
                raise ValueError(f"an answer of {len(cont)} tokens; this scorer reads the last {self.tail} positions")
            first = bos is not None and len(ctx) > 0 and ctx[0] == bos
            kept, dropped = keep_end(ctx, cont, int(self.max_length), keep_first=first)
            rec = {"tokens": len(ctx) + len(cont), "read": len(kept) + len(cont), "cut": dropped, "seconds": None}
            if key is not None and key[0] is not None:
                self.texts[hash(key[0])] = rec
            self._by_input[hash(tuple((kept + cont)[:-1]))] = rec      # the tokens the model is called with
            cut_reqs.append((key, kept, cont))
        return super()._loglikelihood_tokens(cut_reqs, disable_tqdm=disable_tqdm, override_bs=override_bs)

    def _note_seconds(self, inps: torch.Tensor, seconds: float) -> None:
        rec = getattr(self, "_by_input", {}).get(hash(tuple(inps[0].tolist())))
        if rec is not None:
            rec["seconds"] = round(seconds, 2)
            if torch.cuda.is_available() and inps.is_cuda:      # the forward's peak GPU memory
                rec["gpu_gb"] = round(torch.cuda.max_memory_allocated(inps.device) / 2 ** 30, 2)


def _sync(device, reset_peak: bool = False) -> None:
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize()
        if reset_peak:
            torch.cuda.reset_peak_memory_stats(device)


class HFTailLM(LongTextScoring, HFLM):
    """A Hub causal LM that returns the scores of the last positions only (see the module docstring)."""

    def check_tail(self, n: int = 48) -> float:
        """Largest difference, on a short text, between the scores with the output layer cut to the last positions
        and the same forward with the layer on every position."""
        g = torch.Generator().manual_seed(0)
        ids = torch.randint(5, min(int(self.model.config.vocab_size), 20000), (1, n), generator=g).to(self.device)
        k = min(self.tail, n)
        full = self._forward(ids, None)[:, -k:].float()
        mine = self._tail_logits(ids).float()
        diff = float("inf") if full.shape != mine.shape else \
            float((F.log_softmax(full, -1) - F.log_softmax(mine, -1)).abs().max())
        if not diff < 0.05:
            raise NotImplementedError(
                f"tail scoring differs from this model's own forward by {diff:.3f} nats: cutting the input of its "
                f"output layer changes the scores; score it with the harness's stock class on short texts only")
        self._tail_checked = True
        return diff

    def _forward(self, inps: torch.Tensor, k: Optional[int]) -> torch.Tensor:
        """The model's own forward without its key-value cache; with `k`, its output layer sees the last k positions
        only."""
        head = self.model.get_output_embeddings()
        if head is None or head is self.model.get_input_embeddings():
            raise NotImplementedError("tail scoring needs an output layer that is a module of its own")
        hook = None
        if k is not None:
            hook = head.register_forward_pre_hook(lambda _m, args: (args[0][:, -k:],) + tuple(args[1:]))
        amp = getattr(self, "mixed_precision_dtype", None)
        try:
            with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=amp, enabled=amp is not None):
                return self.model(input_ids=inps, use_cache=False).logits
        finally:
            if hook is not None:
                hook.remove()

    def _tail_logits(self, inps: torch.Tensor) -> torch.Tensor:
        return self._forward(inps, min(self.tail, inps.shape[1]))

    def _model_call(self, inps: torch.Tensor, attn_mask=None, labels=None) -> torch.Tensor:
        if attn_mask is not None or labels is not None or inps.shape[0] != 1:
            raise ValueError("long-text scoring: one causal text at a time (batch_size=1)")
        if not getattr(self, "_tail_checked", False):
            self.check_tail()
        import time

        _sync(self.device, reset_peak=True)
        t0 = time.time()
        out = self._tail_logits(inps)
        _sync(self.device)
        self._note_seconds(inps, time.time() - t0)
        return out


def perceiver_tail_class():
    """`PerceiverTailLM`, built on first use (it imports the model code)."""
    from evaluation.lm_eval_perceiver_ar import PerceiverARLMEval

    class PerceiverTailLM(LongTextScoring, PerceiverARLMEval):
        """One of our checkpoints, scoring the last positions of a text of any length (see the module docstring)."""

        one_forward, list_from, window, overlap, scale_ref, carry = (ONE_FORWARD, LIST_FROM, WINDOW, OVERLAP,
                                                                     SCALE_REF, CARRY)

        def _states(self, inps: torch.Tensor, k: int) -> torch.Tensor:
            model, S = self.model, inps.shape[1]
            if S <= self.one_forward:
                with model.open_impl("list" if S >= self.list_from else None):
                    return model.hidden_states(inps)[:, -k:]
            from nn.concept_tree import set_tree_carry

            reader = model.layers[model.config.global_layer_index].attn
            w0 = reader.q_norm.weight.detach().clone()
            try:
                reader.q_norm.weight.copy_(w0 * max(1.0, math.log(S) / math.log(self.scale_ref)))
                if self.carry:
                    set_tree_carry(model, self.carry)
                with model.open_impl("list"):
                    return model.hidden_states_streamed(inps, window=self.window, overlap=self.overlap, keep_last=k)
            finally:
                reader.q_norm.weight.copy_(w0)
                if self.carry:
                    set_tree_carry(model, 0)

        def _model_call(self, inps: torch.Tensor, attn_mask=None, labels=None) -> torch.Tensor:
            if attn_mask is not None or labels is not None or inps.shape[0] != 1:
                raise ValueError("long-text scoring: one causal text at a time (batch_size=1)")
            import time

            _sync(self.device, reset_peak=True)
            t0 = time.time()
            k = min(self.tail, inps.shape[1])
            amp = self.device.type == "cuda" and next(self.model.parameters()).dtype == torch.bfloat16
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                h = self._states(inps, k)
                head_w, head_in = self.model._head_parts()
                logits = F.linear(head_in(h), head_w).float()
                cap = self.model.config.logit_softcap
                if cap:
                    logits = cap * torch.tanh(logits / cap)
            _sync(self.device)
            self._note_seconds(inps, time.time() - t0)
            return logits

    return PerceiverTailLM
