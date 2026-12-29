"""🤗 Transformers interface for the Perceiver AR family (`nn/perceiver_ar_lm.py`): loading with
`AutoModelForCausalLM` and 🤗 `generate` over the cached decoder (`nn/incremental.py`), 2026-11-18.

Engineering spec: docs/engineering_specs/hub_from_pretrained_loading.md. `scripts/export_hub_model.py` vendors this
file, with the modules a checkpoint uses, into the flat `modeling_perceiver_ar.py` of a Hub repository, so a reader
loads a release with

    AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16)

and scores text with `labels=` or samples with `generate` (greedy, sampling, beam search, repetition penalty, ...).

Scoring (`labels`, 🤗 convention: the model shifts them, −100 is ignored): the mean next-token cross-entropy of the
trained distribution (tanh soft-capped logits), the per-token loss `load_perceiver_ar_for_eval` gives
(`return_per_token_loss`); the training z-loss is not added. Padding (attention_mask 0) becomes document id −1, as in
the harness: padded keys are never read, positions restart at the first real token, padded targets are ignored.

Generation: `PerceiverARCache` is the `past_key_values` 🤗 generate carries between steps. Its first forward is the
cached decoder's prefill over one fixed-length row (the prompt, then free slots written as eos with document id −1,
`GEN_PAD`-rounded: the harness geometry, `PerceiverARLMEval._model_generate`); every later forward runs only the new
position. The logits are the harness's (`F.linear(h, lm_head.weight)`, soft-capped), so 🤗 greedy writes the tokens
of `IncrementalDecoder.greedy`. When the row is full, or a notebook read reaches its exact horizon
(`IncrementalDecoder.max_new_tokens`), the cache prefills again over the tokens written so far: the state a fresh
prefill of those tokens has. Beam search reorders the cache's rows (`IncrementalDecoder.reorder`). Reads the cached
decoder does not cover (`decode_kind` refuses, and the catalogue / notes reads under beam search) fall back to the
harness's uncached loop: every step reads the whole row again.

Long prompts (2026-12-20): a prompt of `stream_prefill_from` tokens or more (262,144 by default; 0 = never) is prefilled
window by window (`IncrementalDecoder.prefill(stream=(window, overlap))`, the model's streamed reading,
`PerceiverARLM.hidden_states_streamed`): one forward over the whole prompt keeps every layer's states of every position
(out of memory at 1M tokens on a 24 GB card), a window keeps one window's, and the cache keeps the reading layer's keys
and values of the whole prompt and each local layer's last window. Its states are the single forward's as far as the
local layers' reach is inside the overlap (to the streamed read's near-tie tolerance). Set per call
(`generate(..., stream_prefill_from=..., stream_prefill_window=..., stream_prefill_overlap=...)`) or on the model; a
model the streamed reading does not cover (`IncrementalDecoder.stream_refusal`) is prefilled in one forward. Since
2026-12-21 that includes a tree the forward reads densely with a bound by descent (E42's 0.5B trunk: one forward
over 1M tokens keeps its U-net skips of every position, out of memory on a 24 GB card).

A tree model's steps read each query densely below `decode_sparse_from` tokens of context (1,048,576 by default) and
top-down from there on (`IncrementalDecoder.sparse_from`, 2026-12-21: on an RTX 3090 the dense read was the faster one
up to 256k; the top-down read keeps a step's memory bounded). Per call (`generate(..., decode_sparse_from=...)`) or on
the model.

On a CUDA card the steps are replayed from CUDA graphs (`decode_graphs`, on by default, 2026-12-21;
`IncrementalDecoder.graphs`): the step is captured once per state of the decoder (again after each 512-token block end
of a tree model, when its read's plans are rebuilt) and replayed per token, instead of thousands of small kernel
launches from Python; the same numbers as the eager step, bit for bit. Per call
(`generate(..., decode_graphs=False)`) or on the model.

`use_cache=False` (in `generate` or a plain call) is the model's own forward over the given ids (the scoring path).

Read once, ask many (2026-12-29): `cache = model.read(doc_ids)` reads a document once and keeps it; each
`model.ask(cache, question_ids, **generate_kwargs)` goes back to the document's end, writes the question and returns
the answer's ids (a question costs its own tokens and the answer's, not the document's); `model.save_document(cache,
path)` / `model.load_document(path)` keep the read on disk. Past `length_scale_from` tokens (262,144) a tree model's
reading layer reads with its queries scaled by ln N / ln 262,144 (the release card's long-text setting), applied on
every call with that cache and undone after it. evaluation/read_ask_check.py measures it on one GPU.
"""
from __future__ import annotations

import contextlib
import math
from typing import Optional, Union

import torch
import torch.nn.functional as F
from transformers import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

from nn.incremental import IncrementalDecoder
from nn.perceiver_ar_lm import PerceiverARLM, per_token_ce_chunked

GEN_PAD = 256  # row lengths are multiples of this (PerceiverARLMEval.GEN_PAD): flex attention compiles per shape


# 🤗 Transformers 5 calls the generation cache `cache` (generate, prepare_inputs_for_generation, forward, the model's
# outputs); 4.x calls it `past_key_values`. The model takes either and hands it back under the installed version's
# name (2026-12-25: under 5.27 a cache handed to generate was refused, and without one each new token read the whole
# prompt again).
_CACHE_NAME = "cache" if "cache" in getattr(CausalLMOutputWithPast, "__dataclass_fields__", {}) else "past_key_values"


def _round_up(n: int, m: int) -> int:
    return -(-int(n) // m) * m


def _softcap(logits: torch.Tensor, cap) -> torch.Tensor:
    return cap * torch.tanh(logits / cap) if cap else logits


def _mask_to_doc(attention_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """attention_mask [B, S] → document ids (0 = token, −1 = padding); None when nothing is padded (the model's own
    path for a plain row, so scoring is bit-identical to a call without a mask)."""
    if attention_mask is None or bool(attention_mask.bool().all()):
        return None
    return torch.where(attention_mask.bool(), 0, -1).long()


class PerceiverARCache:
    """The decoder state 🤗 `generate` carries in `past_key_values` (one per `generate` call).

    `dec` is the `IncrementalDecoder` after its prefill (None before it, or when `uncached`); `headroom` the free slots
    a prefill leaves after the prompt (`generate`'s max_new_tokens when known); `since` the tokens written since the
    last prefill; `W` the output matrix [V, H] the steps multiply by (computed once)."""

    is_compileable = False
    to_legacy_cache = None  # read by generate's `return_legacy_cache` check

    def __init__(self, headroom: int = GEN_PAD, opts: Optional[dict] = None):
        self.headroom = max(1, int(headroom))
        self.opts = dict(opts or {})  # generate's stream_prefill_* / decode_sparse_from (the model's when absent)
        self.dec: Optional[IncrementalDecoder] = None
        self.uncached = False
        self.row_len = 0  # uncached rows: the fixed row length (grown when the answer passes it)
        self.since = 0
        self.W: Optional[torch.Tensor] = None
        # long sessions (2026-12-22): the decoder's mark at the end of the prefilled prompt (`IncrementalDecoder.mark`;
        # None when the read has none). A later call whose ids begin with that prompt goes back to it instead of
        # reading the prompt again, whatever was written after it.
        self.mark: Optional[dict] = None
        # read once, ask many (2026-12-29): the factor on the reading layer's queries for every forward with this
        # cache (`PerceiverARForCausalLM.read` sets it for a long document; 1.0 = the weights as loaded)
        self.q_scale = 1.0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return 0 if self.dec is None else int(self.dec.t)

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        if self.dec is None:
            return
        try:
            self.dec.reorder(beam_idx)
        except NotImplementedError:  # a notebook read: the rest of this generate call reads the whole row per step
            self.dec, self.uncached = None, True


class PerceiverARForCausalLM(PerceiverARLM, GenerationMixin):
    """`PerceiverARLM` with the 🤗 causal-LM interface: the same modules and state-dict keys, so a `perceiver_ar`
    checkpoint loads as it is; `forward` takes `labels`, `attention_mask`, `past_key_values`, `use_cache` and
    `logits_to_keep`, and `generate` is 🤗's (the repo's own uncached probe sampler is `PerceiverARLM.generate`)."""

    _gen_headroom: Optional[int] = None
    _gen_opts: Optional[dict] = None
    # prompts this long or longer are prefilled window by window (0 = never); the window and its left overlap, in
    # tokens (multiples of the concept block; the overlap covers the local layers' reach)
    stream_prefill_from: int = 262144
    stream_prefill_window: int = 65536
    stream_prefill_overlap: int = 8192
    # a tree model's steps read each query top-down from this context length on, densely below it
    # (`IncrementalDecoder.sparse_from`; 0 = always top-down)
    decode_sparse_from: int = 1 << 20
    # on a CUDA card, each step replayed from CUDA graphs (`IncrementalDecoder.graphs`); False: the eager step
    decode_graphs = True
    # long sessions (2026-12-22). A call with a cache whose row begins with the cached prompt writes only the new
    # tokens: one step each, or, from `feed_window_from` new tokens on, in one forward (the streamed read's next
    # window, `IncrementalDecoder.feed_window`; 0 = never: the states of a window differ from the steps' by the
    # streamed read's tolerance, so it is a switch). `session` False: a cached row that does not continue the cache
    # is read again from its start, as before.
    feed_window_from: int = 0
    session = True
    _GEN_KW = ("stream_prefill_from", "stream_prefill_window", "stream_prefill_overlap", "decode_sparse_from",
               "decode_graphs", "feed_window_from")

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        return False  # the cache is ours: made by prepare_inputs_for_generation / the first forward

    def generate(self, *args, **kwargs):
        """🤗 `GenerationMixin.generate`. Reads `max_new_tokens` only to size the cached row once (no re-prefill)."""
        gc = kwargs.get("generation_config")
        if gc is None and len(args) > 1:
            gc = args[1]
        new = kwargs.get("max_new_tokens", getattr(gc if gc is not None else self.generation_config,
                                                    "max_new_tokens", None))
        self._gen_headroom = int(new) if new else GEN_PAD
        self._gen_opts = {k: (kwargs.pop(k) if k == "decode_graphs" else int(kwargs.pop(k)))
                          for k in self._GEN_KW if kwargs.get(k) is not None}
        for k in self._GEN_KW:
            kwargs.pop(k, None)
        self._gen_first = True  # the call's first forward checks a cache it was handed against the row
        try:
            return GenerationMixin.generate(self, *args, **kwargs)
        finally:
            self._gen_headroom = None
            self._gen_opts = None
            self._gen_first = False

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, use_cache=True,
                                      logits_to_keep=None, inputs_embeds=None, cache=None, **kwargs):
        past_key_values = past_key_values if past_key_values is not None else cache  # 🤗 5: `cache`
        if inputs_embeds is not None:
            raise ValueError("PerceiverARForCausalLM reads token ids; inputs_embeds is not supported")
        if use_cache and not isinstance(past_key_values, PerceiverARCache):
            if past_key_values is not None and int(getattr(past_key_values, "get_seq_length", lambda: 0)() or 0):
                raise ValueError(f"past_key_values must be a PerceiverARCache, got {type(past_key_values).__name__}")
            past_key_values = PerceiverARCache(self._gen_headroom or GEN_PAD, self._gen_opts)
        elif use_cache and self._gen_opts:  # a cache from an earlier call: this call's options apply from here on
            past_key_values.opts.update(self._gen_opts)
        return {"input_ids": input_ids, "attention_mask": attention_mask, _CACHE_NAME: past_key_values,
                "use_cache": use_cache, "logits_to_keep": logits_to_keep}

    # The parameters 🤗 generate may pass are listed by name: no **kwargs, because the 🤗 Trainer treats a forward with
    # **kwargs as one that normalises its own loss over the accumulation steps (PerceiverARLM.forward's note).
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[PerceiverARCache] = None,
        use_cache: Optional[bool] = None,
        logits_to_keep: Union[int, torch.Tensor, None] = 0,
        doc_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,  # ignored: positions restart at each document start
        cache_position: Optional[torch.Tensor] = None,  # ignored: the cache counts the written positions itself
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache: Optional[PerceiverARCache] = None,  # 🤗 5's name for past_key_values
    ) -> CausalLMOutputWithPast:
        past_key_values = past_key_values if past_key_values is not None else cache
        scale = float(getattr(past_key_values, "q_scale", 1.0) or 1.0)
        with self._read_settings(), self._query_scale(scale):
            return self._forward(input_ids, attention_mask, labels, past_key_values, use_cache, logits_to_keep,
                                 doc_ids, inputs_embeds, output_attentions, output_hidden_states)

    def _read_settings(self):
        """The tree read's fast settings (nn/concept_tree.py `FAST_READ`) around a forward when the config's
        `fast_read` is set (`from_pretrained(..., fast_read=True)` or `model.config.fast_read = True`): the read's
        Triton kernels and two threads on a CUDA card, the torch read elsewhere."""
        if not (getattr(self.config, "fast_read", False) and getattr(self.config, "concept_tree", False)):
            return contextlib.nullcontext()
        from nn import concept_tree
        return concept_tree.read_settings(concept_tree.FAST_READ)

    # ------------------------------------------------------------------ read once, ask many (2026-12-29)
    # A tree model's reading layer reads a document longer than this many tokens with its queries multiplied by
    # ln N / ln length_scale_from (the release card's long-text setting: × 1.11 at 1M, × 1.30 at 10M); 0 = never.
    # `read` and `load_document` set it on the cache they return, so the weights stay as loaded.
    length_scale_from: int = 262144

    def length_scale(self, n_tokens: int) -> float:
        """The factor on the reading layer's queries for a document of `n_tokens` (1.0 at or below
        `length_scale_from`, and for models other than the tree)."""
        frm = int(self.length_scale_from)
        if frm <= 0 or int(n_tokens) <= frm or not getattr(self.config, "concept_tree", False):
            return 1.0
        return math.log(int(n_tokens)) / math.log(frm)

    @contextlib.contextmanager
    def _query_scale(self, f: float):
        """The reading layer's query norm multiplied by `f` inside the block (in place, so a step replayed from a CUDA
        graph reads it), its loaded values back after it."""
        if f == 1.0:
            yield
            return
        w = self.layers[self.config.global_layer_index].attn.q_norm.weight
        keep = w.detach().clone()
        with torch.no_grad():
            w.copy_((keep.float() * f).to(keep.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                w.copy_(keep)

    @torch.no_grad()
    def read(self, input_ids: torch.Tensor, room: int = 4096) -> PerceiverARCache:
        """Read a document once and keep it: the cache to hand to `ask` (or to `generate(past_key_values=...)` with the
        document's ids at the start of each row) and to `save_document`. `input_ids` [n] or [B, n], no padding.
        `room`: free slots after the document for a question and its answer (a longer pair grows the row: the kept
        keys and values are copied, the document is not read again). Past `length_scale_from` tokens the reading
        layer's queries are scaled for this document (`length_scale`), in every call with this cache only."""
        if input_ids.dim() == 1:
            input_ids = input_ids[None]
        cache = PerceiverARCache(headroom=max(1, int(room)))
        cache.q_scale = self.length_scale(int(input_ids.shape[1]))
        self(input_ids=input_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        if cache.dec is None or cache.mark is None:
            raise NotImplementedError("this model's read is not kept between calls; use generate on each question")
        return cache

    @torch.no_grad()
    def ask(self, cache: PerceiverARCache, question_ids: torch.Tensor, **generate_kwargs) -> torch.Tensor:
        """One question about a document kept by `read` or `load_document`: the answer's token ids [B, ≤ new tokens].
        The cache goes back to the document's end (earlier questions and answers are dropped), the question is
        written one step per token (`feed_window_from=N`: N or more in one forward), and 🤗 `generate` decodes with
        the given options (greedy by default; `max_new_tokens` 64 unless given)."""
        if cache is None or cache.dec is None or cache.mark is None:
            raise ValueError("ask needs a cache from read or load_document")
        if question_ids.dim() == 1:
            question_ids = question_ids[None]
        doc = cache.dec.buf[:, :int(cache.mark["t"])]
        row = torch.cat([doc, question_ids.to(doc.device).expand(doc.shape[0], -1)], 1)
        generate_kwargs.setdefault("max_new_tokens", 64)
        out = self.generate(input_ids=row, attention_mask=torch.ones_like(row), past_key_values=cache,
                            **generate_kwargs)
        seq = out if torch.is_tensor(out) else out.sequences
        return seq[:, row.shape[1]:]

    def save_document(self, cache: PerceiverARCache, path: str) -> None:
        """The document a cache holds, on disk: its tokens, the reading layer's keys and values (most of the file), the
        local layers' last window and the reading layer's grouping, as tensors and numbers that
        `torch.load(weights_only=True)` reads. Questions and answers written after the document are not kept."""
        if cache is None or cache.dec is None or cache.mark is None:
            raise ValueError("save_document needs a cache from read or load_document")
        cache.dec.rollback(cache.mark)
        cache.since = 0
        cache.dec.save_session(str(path))

    @torch.no_grad()
    def load_document(self, path: str, room: int = 4096) -> PerceiverARCache:
        """A document saved by `save_document` (with this model), ready for `ask`, without reading it again: the
        state `read` left, its indexes rebuilt from the saved keys and grouping."""
        dec = IncrementalDecoder(self)
        dec.sparse_from = int(self.decode_sparse_from)
        dec.graphs = self.decode_graphs
        with self._read_settings():
            dec.load_session(str(path), room=max(1, int(room)))
        cache = PerceiverARCache(headroom=max(1, int(room)))
        cache.dec, cache.since, cache.mark = dec, 0, dec.mark()
        cache.q_scale = self.length_scale(int(dec.t))
        return cache

    def _forward(self, input_ids, attention_mask, labels, past_key_values, use_cache, logits_to_keep, doc_ids,
                 inputs_embeds, output_attentions, output_hidden_states) -> CausalLMOutputWithPast:
        if inputs_embeds is not None or input_ids is None:
            raise ValueError("PerceiverARForCausalLM reads token ids (input_ids); inputs_embeds is not supported")
        if output_attentions or output_hidden_states:
            raise ValueError("output_attentions / output_hidden_states are not returned by this model")
        keep = 0 if logits_to_keep is None else logits_to_keep
        if use_cache is None:
            use_cache = past_key_values is not None
        cfg = self.config
        if use_cache and labels is None:
            if not isinstance(past_key_values, PerceiverARCache):
                if past_key_values is not None and int(past_key_values.get_seq_length() or 0):
                    raise ValueError("past_key_values must be a PerceiverARCache")
                past_key_values = PerceiverARCache()
            h = self._cached_hidden(input_ids, attention_mask, past_key_values, keep)
            if isinstance(keep, int) and keep > 0:
                h = h[:, -keep:]
            elif torch.is_tensor(keep):
                h = h[:, keep]
            if past_key_values.W is None:
                past_key_values.W = self.lm_head.weight.detach()
            logits = _softcap(F.linear(h, past_key_values.W).float(), cfg.logit_softcap)
            return CausalLMOutputWithPast(logits=logits, **{_CACHE_NAME: past_key_values})

        doc = doc_ids if doc_ids is not None else _mask_to_doc(attention_mask)
        h = self.hidden_states(input_ids, doc_ids=doc)
        head_w, head_in = self._head_parts()
        loss = None
        if labels is not None:
            tgt = labels.to(h.device)[:, 1:]
            if attention_mask is not None:  # no padded target, and no target read from a padded position
                m = attention_mask.to(h.device).bool()
                tgt = tgt.masked_fill(~(m[:, 1:] & m[:, :-1]), -100)
            per = per_token_ce_chunked(head_in(h[:, :-1]), head_w, tgt, cfg.chunked_ce_block_size, cfg.logit_softcap)
            loss = per.sum() / (tgt != -100).sum().clamp(min=1)
        if isinstance(keep, int) and keep > 0:
            h = h[:, -keep:]
        elif torch.is_tensor(keep):
            h = h[:, keep]
        logits = _softcap(F.linear(head_in(h), head_w).float(), cfg.logit_softcap)
        return CausalLMOutputWithPast(loss=loss, logits=logits)

    # ------------------------------------------------------------------ cached decoding
    def _eos(self) -> int:
        e = self.config.eos_token_id
        if isinstance(e, (list, tuple)):
            e = e[0] if e else None
        return int(self.config.pad_token_id if e is None else e)

    def _row(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor], S: int):
        """The harness row: ids in [0, L), eos after; document ids 0 (−1 where the mask is 0), −1 after."""
        B, L = input_ids.shape
        buf = input_ids.new_full((B, S), self._eos())
        buf[:, :L] = input_ids
        doc = torch.full((B, S), -1, dtype=torch.long, device=input_ids.device)
        doc[:, :L] = 0 if attention_mask is None else torch.where(attention_mask.to(input_ids.device).bool(), 0, -1)
        return buf, doc

    def _cached_hidden(self, input_ids, attention_mask, cache: PerceiverARCache, keep) -> torch.Tensor:
        """Final-norm hidden states [B, n, d] of the positions this call adds (after a prefill: the prompt's last
        position when `keep` is 1, as in 🤗 generate, else every prompt position)."""
        B, L = input_ids.shape
        if cache.uncached:
            return self._uncached_hidden(input_ids, attention_mask, cache)
        dec = cache.dec
        first, self._gen_first = bool(getattr(self, "_gen_first", False)), False
        if dec is not None and dec.B == B and self.session and (first or L - int(dec.t) != 1):
            # A cache handed to this call (a later `generate` over the same document, or a forward that adds many
            # tokens): how far the row agrees with what the cache holds. Short of the cache's end, the decoder goes
            # back to the end of its prompt when the row still begins with it (the document is not read again);
            # when the row needs more slots than the prefill left, the row grows.
            t, room = int(dec.t), (self._gen_headroom or 1) if first else 1
            same = (input_ids[:, :min(L, t)] == dec.buf[:, :min(L, t)]).all(0)
            agree = min(L, t) if bool(same.all()) else int(same.long().argmin())
            mark = cache.mark
            plain = attention_mask is None or bool(attention_mask.bool().all())
            if mark is not None and plain and (agree < t or L + room > dec.S) and agree >= int(mark["t"]) \
                    and L > int(mark["t"]):
                dec.rollback(mark)
                cache.since = 0
                if dec.grow(L - int(dec.t) + max(room, cache.headroom)):
                    cache.mark = dec.mark()
            elif agree < min(L, t) or L <= agree:
                dec = None  # another row (or nothing new): read it from its start
        n_new = L - (int(dec.t) if dec is not None else 0)
        limit = dec.max_new_tokens() if dec is not None else None
        if (dec is None or n_new <= 0 or L > dec.S or dec.B != B
                or (limit is not None and cache.since + n_new > limit)):
            try:
                dec = IncrementalDecoder(self)
            except NotImplementedError:
                cache.dec, cache.uncached = None, True
                return self._uncached_hidden(input_ids, attention_mask, cache)
            dec.sparse_from = self._opt(cache, "decode_sparse_from")
            dec.graphs = cache.opts.get("decode_graphs", self.decode_graphs)
            buf, doc = self._row(input_ids, attention_mask, _round_up(L + cache.headroom, GEN_PAD))
            all_positions = not (isinstance(keep, int) and keep == 1)
            stream = self._stream_for(L, dec, cache)
            try:
                h = dec.prefill(buf, doc, L, all_positions=all_positions, stream=stream)
            except NotImplementedError:  # this grid does not hold a local window: one forward
                if stream is None:
                    raise
                h = dec.prefill(buf, doc, L, all_positions=all_positions)
            cache.dec, cache.since = dec, 0
            cache.mark = None
            if self.session and dec.kind == "concept" and not dec.X and (attention_mask is None
                                                                         or bool(attention_mask.bool().all())):
                cache.mark = dec.mark()
            return h if all_positions else h[:, None]
        cache.since += n_new
        frm = self._opt(cache, "feed_window_from")
        if frm > 0 and n_new >= frm and isinstance(keep, int) and keep == 1 and dec.stream_refusal() is None:
            try:  # the new tokens in one forward (the last position's state is all this call returns)
                return dec.feed_window(input_ids[:, int(dec.t):L],
                                       overlap=self._opt(cache, "stream_prefill_overlap"))[:, None]
            except NotImplementedError:  # the overlap does not hold a local window: a step per token
                pass
        hs = [dec.step(input_ids[:, j]) for j in range(int(dec.t), L)]
        return torch.stack(hs, 1)

    def _opt(self, cache: PerceiverARCache, name: str) -> int:
        """A generation option: this generate call's, else the model's attribute."""
        return int(cache.opts.get(name, getattr(self, name)))

    def _stream_for(self, L: int, dec: IncrementalDecoder, cache: PerceiverARCache) -> Optional[tuple]:
        """(window, overlap) when a prompt of L tokens is prefilled window by window, else None."""
        frm = self._opt(cache, "stream_prefill_from")
        if frm <= 0 or L < frm or dec.stream_refusal() is not None:
            return None
        return self._opt(cache, "stream_prefill_window"), self._opt(cache, "stream_prefill_overlap")

    @torch.no_grad()
    def _uncached_hidden(self, input_ids, attention_mask, cache: PerceiverARCache) -> torch.Tensor:
        """The harness's uncached step: the whole row again, one fixed length for the answer (grown by `GEN_PAD` when
        the answer passes it); the hidden state of the last position [B, 1, d]."""
        L = input_ids.shape[1]
        if cache.row_len < L:
            cache.row_len = _round_up(L + (cache.headroom if cache.row_len == 0 else GEN_PAD), GEN_PAD)
        buf, doc = self._row(input_ids, attention_mask, cache.row_len)
        return self.hidden_states(buf, doc_ids=doc)[:, L - 1:L]


__all__ = ["GEN_PAD", "PerceiverARCache", "PerceiverARForCausalLM"]
