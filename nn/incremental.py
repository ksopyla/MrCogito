"""Cached greedy decoding for the Perceiver AR family (`nn/perceiver_ar_lm.py`): the row is read once, then each step
runs only the new position through the layers (2026-11-12).

Why. The harness decoding (`evaluation/lm_eval_perceiver_ar.PerceiverARLMEval._model_generate`) re-runs the whole row
for every answer token. E33t stage D measured 5.2 s per forward at 64k for the catalogue model on one L40S and 32
forwards per RULER prompt (180 s a prompt, ~16 h for the 13 tasks at 25 prompts each). Here the row is read once (the
prefill: the model's own forward over the same fixed-length row), while every attention call's keys and values are
kept; a step then costs one position through every layer, reading the cached keys.

Exactness. The row geometry is the uncached decoding's: one row of `Lb` tokens for the whole answer, the slots after
the current position written as eos with document id −1. A position's output depends only on earlier positions
(tests/test_note_open.py::test_no_future_leak, tests/test_lsa_read.py::test_lsa_no_future_leak), so the prefill's keys
of the prompt are the uncached decoding's at every step, and each step writes its own position's keys. What the
reading layer derives from many keys is rebuilt when it could change for the current query:

* LSA's read (E33p): the buckets of a closed 512-key block are visible to later blocks. When the decoding reaches a
  block end and that block holds answer tokens, every pass's buckets are rebuilt from the cache (`lsa_groups`).
* The catalogue read (E33t): the notes only choose what opens, and a note opens only members older than the raw
  window. A page holding answer tokens starts after L0 − lm_window, so it has no member that old while the answer is
  shorter than raw_window − lm_window (256 tokens for E33t n4): the prefill's notes are exact for such answers (with
  the cosine score, which does not depend on the other visible notes), and a longer request is refused up front.
* E37's concept read (2026-11-13): concepts of a closed 512-key block are visible two blocks later, and with the
  reasoner the block before the query's own reads the reasoned update. When the decoding reaches a block end and that
  block holds answer tokens, every pass's concepts and updates are rebuilt from the cache (`build_concepts`).
* E33p's notes read (notes_open, 2026-11-13): the notes are keys of the read (values from the writer, tied keys from
  the reading layer's keys), and a page closes at its last written token. So a page holding the newest position is
  rewritten every step: the writer runs again on that page (it reads page text only, each page on its own) and its
  tied keys are redone per pass. Such a page is visible to the newest position only: when the next token is written,
  the page closes one position later and the previous position no longer reads it, so each step first redoes the
  previous position (two positions per step). Answers stay shorter than raw_window − lm_window, as for the catalogue.

* E41 / E42's tree read, top-down (`tree_sparse`, a bound by descent at every level; 2026-12-20): the query is read by
  the forward's own `tree_read_sparse` at q_offset t, which gathers only what it reads (its sinks, its block and the
  one before, the tokens it opens, the summaries of the nodes it may reach). The tree and its sparse index are rebuilt
  at block ends as above, so a token's read does not grow with the row (with `tree_scan` the choice still scores
  every closed concept, one product each). E42's trained carry (`tree_carry`, and the test-time `set_tree_carry`):
  each memory-loop pass of a position also reads the first `keep` tokens the earlier passes opened for it; the
  carry's store lives for one position, as the forward's lives for one forward.

Memory (2026-12-20). A local (sliding-window) layer keeps its keys and values in a ring of its window (position j in
slot j mod window), so only the reading layer's cache grows with the row. A prompt too long for one forward can be
prefilled window by window (`prefill(stream=(window, overlap))`, the model's streamed reading of a tree model): the
cache then holds the reading layer's keys and values of the whole prompt and each local layer's last window, and the
states are the single forward's as far as the local layers' reach is inside the overlap.

CUDA graphs (2026-12-21, `graphs`, on in the 🤗 model's generate). A step was thousands of small kernels launched from
Python (RTX 3090, 16k: 34 ms a token for the 141.5M tree model, 60 ms for the 0.5B, against 5 and 9 ms of GPU work),
the reading layer's per-token read about half of it, with host syncs. The step body (`_body`) runs either eagerly or
with every position-dependent index on the device (`_Static`: window positions, cache slots and masks from a tensor
t), so it is the same kernels at every position: captured once per state of the decoder (again after each block end,
when the tree read's plans are rebuilt) and replayed per token. The tree read joins the graph at a fixed length (keys to
the end of t's block, later ones masked; the eager read uses that length too) with the choice's host syncs decided per
build (`_choose_static`); other reads run eagerly between graphs. The graph step makes the eager step's numbers bit for
bit (tests/test_incremental_graphs.py).

The reading layer reads through the list read (`attend_list`, `ChoiceList`), which gives the table read's outputs
(tests/test_catalogue_read.py::test_list_read_matches_table, tests/test_lsa_read.py::test_lsa_list_read_matches_table),
or, for the concept and notes reads, one query's row of the table (the same `choose`) and one fp32 softmax.
The tokens equal the uncached decoding's and the logits agree to float rounding (tests/test_incremental_decode.py).

Read once, answer many (2026-11-14). `snapshot()` after a prefill is the cache of that row; `ask(snap, question,
new)` restores it, writes the question's tokens as steps (one position each, like answer tokens) and decodes greedily.
A document is then read once and every question costs only its own tokens and its answer's, with the tokens a fresh
prefill over document + question would write (tests/test_incremental_decode.py::test_read_once_answer_many). For the
catalogue and notes reads the question and the answer together stay under `max_new_tokens()`.
The snapshot is a full copy of the state (about 0.3 GB at 64k for a 100M model, ~1 ms on the GPU). Follow-ups if many
snapshots are ever held at once (review by the cache's author, 2026-11-14): let the snapshot and the live state share
K / V / X up to t0 − 2 and clone only the tails, restoring with copy_ — the tail must start at t0 − 1, because the
notes read redoes position t0 − 1 on its first step and rewrites the pages holding t0 − 1 and t0, whose page tensors
need full copies; and add a test that no two state tensors share storage (`_clone_state` keeps aliasing by object
identity, so a view stored next to its base and written in place would be split; nothing does that today).

Supported; anything else raises NotImplementedError before any work, so callers keep the uncached path: perceiver
par_mode, causal, no message boundary, one global layer, the tied loop over [global read + span layers] with loop
markers (and the prelude gate), sliding-window local layers without sinks; the reading layer is full attention,
LSA's read, E37's concept read (with or without the reasoner and the length scale), E41's tree read (any of its
reads; E42's carry and tree_span on the top-down one), the catalogue read (index notes
on non-overlapping pages, cosine score, no pass exclusion, one level), or E33p's notes read (tied keys, notes or
nothing opened, argmax filing, the writer reading the token table). Not yet: page-level opening, note-age or count
heads, write-back hooks, loop control, loop feedback.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from nn.exact_read import ORD_MOD, ChoiceList, choose, doc_starts, note_open_table, tied_note_keys
from nn.lsa_buckets import lsa_groups, lsa_open_table
from nn.perceiver_ar_lm import PerceiverARLM, apply_rope, attend_list, rope_cos_sin


def _clone_state(x, memo: Optional[dict] = None):
    """A copy of a decoder state: every tensor cloned once (two names of one tensor stay one tensor), containers and
    plain objects rebuilt, modules and functions shared."""
    memo = {} if memo is None else memo
    if id(x) in memo:
        return memo[id(x)]
    if x is None or isinstance(x, (bool, int, float, str, bytes, torch.nn.Module, type)) or callable(x):
        return x
    if torch.is_tensor(x):
        y = x.detach().clone()
    elif isinstance(x, dict):
        y = {}
        memo[id(x)] = y
        for k, v in x.items():
            y[k] = _clone_state(v, memo)
        return y
    elif isinstance(x, list):
        y = []
        memo[id(x)] = y
        y.extend(_clone_state(v, memo) for v in x)
        return y
    elif isinstance(x, tuple):
        vals = [_clone_state(v, memo) for v in x]
        y = type(x)(*vals) if hasattr(x, "_fields") else tuple(vals)
    elif hasattr(x, "__dict__"):
        y = copy.copy(x)
        memo[id(x)] = y
        for k, v in vars(x).items():
            object.__setattr__(y, k, _clone_state(v, memo))
        return y
    else:
        y = copy.deepcopy(x)
    memo[id(x)] = y
    return y


def _refuse(why: str):
    raise NotImplementedError(f"cached decoding: {why}")


def decode_kind(model: PerceiverARLM) -> str:
    """'dense' | 'lsa' | 'catalogue': the reading layer the cached decoding reproduces; NotImplementedError otherwise."""
    cfg, m = model.config, model
    if cfg.par_mode != "perceiver":
        _refuse("par_mode must be 'perceiver'")
    if cfg.block_attention_mode != "causal":
        _refuse("causal blocks only")
    if int(cfg.message_boundary_token_id) >= 0:
        _refuse("rows with a message boundary")
    if int(cfg.global_layers) != 1:
        _refuse("one global layer")
    if m.loop_control is not None or m.loop_feedback_gate is not None:
        _refuse("loop control / loop feedback")
    if m._loop_rounds_override:
        _refuse("a loop-round override")
    if getattr(m, "think_span", None) is not None and m.training:
        _refuse("the thinking loop in training mode (its pass count is drawn per forward)")
    if bool(getattr(cfg, "write_back_hook", False)) or bool(getattr(cfg, "swa_sink", False)):
        _refuse("write-back hook / swa sinks")
    if any(b.read_rounds != 1 for b in m.layers):
        _refuse("read rounds inside a block")
    if m._notes_override is not None or m._note_keep is not None or m._note_capture is not None:
        _refuse("a notes probe is armed")
    gi = cfg.global_layer_index
    for i, b in enumerate(m.layers):
        if b.flow is not None or b.attn.flow is not None:
            _refuse("flow instrumentation is armed")
        if i != gi and b.attn.pattern != "swa":
            _refuse("local layers must be sliding-window")
    att = m.layers[gi].attn
    if att.pattern != "full":
        _refuse("the global layer is not a full read")
    if getattr(att, "living", None) is not None:
        if m.memory_writer is not None or att.compressor is not None:
            _refuse("the living read with a notebook or a compressor")
        if int(att.living["levels"]) < 2 and att.living["score"] == "mass":
            _refuse("the spans-only read scored by mass (the concept read's test switch)")
        return "living"
    if att.concept is not None:
        if m.memory_writer is not None or att.compressor is not None:
            _refuse("the concept read with a notebook or a compressor")
        if att.concept_stats is not None or getattr(att, "tree_stats", None) is not None:
            _refuse("a concept-read probe is armed")
        if getattr(att, "tree_oracle", None) is not None or getattr(att, "tree_router", None) is not None:
            _refuse("a test-time tree hook (oracle summaries / routing keys) is armed")
        if getattr(att, "stream", None) is not None:
            _refuse("the reading layer is in streamed reading")
        return "concept"
    if att.lsa is not None:
        if m.memory_writer is not None:
            _refuse("LSA's read with a notebook writer")
        return "lsa"
    if m.memory_writer is None:
        if att.compressor is not None:
            _refuse("a compressed-message read")
        return "dense"
    if str(getattr(cfg, "lm_read", "exclusive")) != "closed":
        _refuse("latent memory without the closed read")
    if str(getattr(cfg, "lm_note_key", "writer")) != "tied":
        _refuse("E31's writer-keyed notes (only tied note keys: E33p's notes read, E33t's catalogue)")
    if int(getattr(cfg, "message_extra_slot_attends", 0) or 0) or bool(getattr(cfg, "message_update_slot_kv", False)):
        _refuse("extra slot reads")
    if att.note_age_slope is not None or att.note_counter is not None:
        _refuse("note-age / count heads")
    if int(getattr(cfg, "message_raw_window", 0) or 0) <= 0:
        _refuse("notes without a raw window")
    note_read = str(getattr(cfg, "lm_note_read", "gist"))
    if note_read == "gist":  # E33p: the notes are keys of the read (values from the writer) and the index
        if str(cfg.lm_open) not in ("notes", "none") or int(getattr(cfg, "lm_open_levels", 1) or 1) != 1:
            _refuse("the notes read: notes (or nothing) open, one level")
        if bool(getattr(cfg, "lm_open_new_per_pass", False)):
            _refuse("the notes read with pass exclusion")
        if str(getattr(cfg, "lm_filing", "argmax")) != "argmax":
            _refuse("the notes read with balanced filing")
        if str(getattr(cfg, "lm_writer_input", "table")) != "table":
            _refuse("a writer that reads the decoder's input layer (lm_writer_input='embed')")
        if m._open_eval != "on" or m._message_override != "real":
            _refuse(f"eval switches (open {m._open_eval!r}, message {m._message_override!r})")
        return "notes"
    if note_read != "index":
        _refuse(f"lm_note_read {note_read!r}")
    if str(cfg.lm_open) not in ("notes", "none") or int(getattr(cfg, "lm_open_levels", 1) or 1) != 1:
        _refuse("catalogue: notes (or nothing) open, one level")
    if bool(getattr(cfg, "lm_open_new_per_pass", False)) and m._open_eval != "reuse":
        _refuse("catalogue with pass exclusion")
    if int(cfg.lm_window) != int(cfg.lm_stride):
        _refuse("catalogue on overlapping pages")
    if str(getattr(cfg, "lm_open_score", "sum_softmax")) != "max_cos":
        # a softmax over the visible notes would count the pages holding answer tokens, which the prefill's
        # notebook does not have; the cosine score of a note does not depend on the others
        _refuse("catalogue scored by a softmax over the visible notes")
    if m._message_override not in ("real", "none"):
        _refuse(f"message override {m._message_override!r}")
    return "catalogue"


@dataclass
class _Catalogue:
    ni: object                       # nn.exact_read.NoteOpen of the prefill
    slot_close: torch.Tensor
    slot_doc: torch.Tensor
    doc: torch.Tensor                # the message context's doc [B, S], answer positions written as they come
    tag: torch.Tensor                # its (doc, side) tags [B, S] int32
    tag_stride: int
    rw: int
    open: bool
    kappa: list                      # per loop pass: tied note keys [B, C, 1, dh] in the keys' dtype
    members: Optional[torch.Tensor]
    ek: Optional[torch.Tensor]       # learned empty slots [n, g, dh]
    ev: Optional[torch.Tensor]


_GRAPH_SIDE: dict = {}  # CUDA device index → (the side stream graphs are captured on, warmed up on it yet)


class _Static:
    """The device input of a graph step (`IncrementalDecoder._graph_step`): the position t [1] long, written before
    each replay. What the step derives from it (cache slots, window positions and masks, t's document) is made once per
    run of the body (`memo`), inside the graph. `n`: the reading layer's fixed read length (keys 0 … n − 1, those
    after t masked); `inline`: the reading layer is read inside the graph (`_concept_read_static`)."""

    def __init__(self, dev, n: int, inline: bool):
        self.t = torch.zeros(1, dtype=torch.long, device=dev)
        self.n, self.inline = int(n), bool(inline)
        self.memo: dict = {}
        self.kv: dict = {}  # loop pass → the reading layer's keys and values ‖ summaries in fp32 (`_read_buffers`)

    def _get(self, key, make):
        got = self.memo.get(key)
        if got is None:
            got = self.memo[key] = make()
        return got

    def arange(self, k: int) -> torch.Tensor:
        return self._get(("arange", k), lambda: torch.arange(k, device=self.t.device))

    def slot(self, size: int) -> torch.Tensor:
        """[1]: t's slot in a cache of `size` slots (a local layer's ring: t mod its size; a full cache: t)."""
        return self._get(("slot", size), lambda: torch.remainder(self.t, size))

    def emb(self, n_ord: int) -> torch.Tensor:
        """[n_ord]: the positions the input layer reads for t (its n-gram tables read the n_ord − 1 before it)."""
        return self.t if n_ord <= 1 else self._get(("emb", n_ord), lambda: self.t - (n_ord - 1) + self.arange(n_ord))

    def doc_t(self, doc: torch.Tensor) -> torch.Tensor:
        """[B, 1]: t's document id."""
        return self._get("doc_t", lambda: doc.index_select(1, self.t))


class IncrementalDecoder:
    """Prefill once, then one position per step. `greedy` is the drop-in for the uncached harness loop."""

    # A tree read top-down reads a query through the top-down read (`_tree_read`, bounded per token, ~1,400 small
    # operations) once the context reaches this many tokens, and through the dense per-token read below it (masks
    # over every earlier position: fewer operations, a cost that grows with the context). Both are the forward's read.
    # 0: always top-down. The RTX 3090 (141.5M tree model, 2026-12-21): the dense read was the faster one up to 256k.
    sparse_from: int = 1 << 20
    # CUDA graphs (2026-12-21, `_graph_step`): on a CUDA card each step is replayed from graphs captured once per state
    # of the decoder (rebuilt at block ends), instead of thousands of small kernel launches from Python; the same
    # numbers as the eager step, bit for bit. False: the eager step. Rows on the CPU, and positions before every local
    # window is full, always run eagerly. "uncaptured": the graph step's device-indexed body run eagerly, on any device
    # (tests, debugging).
    graphs = True

    def __init__(self, model: PerceiverARLM):
        self.m = model
        self.cfg = model.config
        self.kind = decode_kind(model)
        self.gi = self.cfg.global_layer_index
        self._epoch = 0                     # bumped when the reading layer's derived state is rebuilt (graph keys)
        self._graph_off: Optional[str] = None  # why graphs stopped for this decoder (a failed capture), or None
        # local layers' caches as rings of their window (`_ring_size`). A subclass with its own local read keeps
        # full-length caches: nn/agent_split.SplitDecoder restores only the reading layer's caches between questions
        # and relies on the local layers' prompt keys staying in place
        self.ring_local = type(self)._window_read is IncrementalDecoder._window_read
        # probes (scripts/a2a_split_probe.py): trace(r, t, keys_read [B, n], summaries_read [B, C] or None), called by
        # the concept read with what the query t read on loop pass r; None = off, no effect on the outputs
        self.trace: Optional[Callable] = None

    # ------------------------------------------------------------------ limits
    def max_new_tokens(self) -> Optional[int]:
        """Longest answer the cached state stays exact for (None = any)."""
        if self.kind in ("catalogue", "notes"):  # a page holding answer tokens has no member old enough to open
            return int(self.cfg.message_raw_window) - int(self.cfg.lm_window)
        return None

    # ------------------------------------------------------------------ prefill
    @torch.no_grad()
    def prefill(self, buf: torch.Tensor, doc: torch.Tensor, L0: int, all_positions: bool = False,
                stream: Optional[tuple] = None) -> torch.Tensor:
        """buf [B, Lb]: the prompt in [0, L0), anything after; doc [B, Lb]: document ids, −1 = padding or not yet
        written. Runs the model's forward over the row and keeps every attention call's keys and values. Returns the
        final-norm hidden state at L0 − 1 [B, d] (`all_positions`: of every prompt position [B, L0, d]).

        `stream` (window, overlap): the prompt is read window by window (`_prefill_streamed`, the model's streamed
        reading), so a prompt too long for one forward fits the card."""
        m, cfg = self.m, self.cfg
        self._epoch += 1
        self._gs = None  # graphs of an earlier row (`_graph_step`)
        self.__dict__.pop("_stream_labels", None)
        mult = int(cfg.attn_pad_multiple)
        S0 = buf.shape[1]
        if mult > 1 and S0 % mult:  # the forward's own right padding (`_pad_inputs`), done once here
            pad = mult - S0 % mult
            buf = F.pad(buf, (0, pad), value=int(cfg.pad_token_id))
            doc = F.pad(doc, (0, pad), value=-1)
        self.buf, self.doc = buf.clone(), doc.clone().long()
        self.B, self.S = buf.shape
        self.L0, self.t = int(L0), int(L0)
        calls: list = []
        msgs: dict = {}
        gatt = m.layers[self.gi].attn
        # the reasoner (E37's, or E41's over the tree) reads the layer input
        keep_x = self.kind == "concept" and (gatt.concept_reasoner is not None
                                             or getattr(gatt, "tree_reasoner", None) is not None
                                             or getattr(gatt, "tree_writer", None) is not None)

        def hook(mod, args, kwargs):
            x = args[0]
            xkv = kwargs.get("x_kv")  # E40 depth mixes: the keys' and the values' own inputs
            ring = self._ring_size(mod)
            # a local layer keeps the last `ring` positions of the prompt only (each key is position-wise: computed
            # from those rows alone); the reading layer every position
            sl = slice(max(0, self.L0 - ring), self.L0) if ring else slice(None)
            ids = kwargs.get("ids")
            k_raw, v = mod.kv_raw((x if xkv is None else xkv[0])[:, sl], None if ids is None else ids[:, sl],
                                  xv=None if xkv is None else xkv[1][:, sl])
            k = mod.k_norm(k_raw)
            if mod.use_rope:
                k = apply_rope(k, kwargs["cos"][:, sl], kwargs["sin"][:, sl])
            if ring:
                k, v = self._to_ring(k, ring), self._to_ring(v, ring)
            xr = x if xkv is None else xkv[0]  # the reasoner reads the keys' input (as `_concept_read`)
            calls.append((mod.layer_idx, k, v, xr if (keep_x and mod.layer_idx == self.gi) else None))
            if kwargs.get("message") is not None:
                msgs[mod.layer_idx] = kwargs["message"]

        if stream is not None:
            h, calls = self._prefill_streamed(int(stream[0]), int(stream[1]), all_positions)
        else:
            handles = [b.attn.register_forward_pre_hook(hook, with_kwargs=True) for b in m.layers]
            try:
                h = m.hidden_states(self.buf, doc_ids=self.doc)
            finally:
                for hd in handles:
                    hd.remove()
        self.K: dict = {}
        self.V: dict = {}
        self.X: dict = {}  # the reading layer's input per pass (the concept reasoner's states)
        seen: dict = {}
        for li, k, v, x in calls:
            r = seen.get(li, 0)
            seen[li] = r + 1
            self.K[(li, r)], self.V[(li, r)] = k, v
            if x is not None:
                self.X[(li, r)] = x.clone()
        self.passes = seen.get(self.gi, 1)
        self._ds0 = doc_starts(self.doc)  # document starts of the prompt (answer slots are added per step)
        self._ds_cols: dict = {}
        self._dsf = self._ds0.clone()  # [B, S]: every position's document start, exact up to the last written one
        if self.kind == "lsa":
            self._build_lsa()
        elif self.kind == "concept":
            self._build_concepts(known=self.__dict__.pop("_stream_labels", None) if stream is not None else None)
        elif self.kind == "living":
            self._build_living()
        elif self.kind == "catalogue":
            self._build_catalogue(msgs.get(self.gi))
            if self.cat.open:
                self.cat.ni.groups.doc_start = self.cat.ni.groups.doc_start.clone()
        elif self.kind == "notes":
            self._build_notes(msgs.get(self.gi))
        if stream is not None:
            return h
        return h[:, :self.L0] if all_positions else h[:, self.L0 - 1]

    def stream_refusal(self) -> Optional[str]:
        """Why the prompt cannot be read window by window (`prefill(stream=...)`), or None. The model's streamed
        reading (`PerceiverARLM.hidden_states_streamed`) reads a tree without a reasoner or wide summaries, top-down,
        so the model's read must be bounded by descent at every level (the top-down read and the dense read of such a
        bound are the same read; a tree the forward reads densely, tree_sparse off, streams too, 2026-12-21, without
        the trained carry, which only the top-down forward reads: `_prefill_streamed`); and the windows count
        positions from their own start, so the reading layer must not depend on absolute positions (no RoPE, no
        position-scaled queries), and the local layers keep rings (their keys are rotated again at their absolute
        positions)."""
        att = self.m.layers[self.gi].attn
        tc = getattr(att, "tree", None)
        if self.kind != "concept" or tc is None:
            return "streamed reading is the tree read's"
        if getattr(att, "tree_reasoner", None) is not None or getattr(att, "tree_writer", None) is not None:
            return "streamed reading: a tree read without a reasoner or wide summaries"
        if att.concept_off or att.concept_reasoner is not None:
            return "streamed reading with the memory switched off or E37's reasoner"
        from nn.concept_tree import fixed_reads, reads_top_down

        reads = fixed_reads(1, 2, follow=int(tc["follow"]), top_k=int(att.concept["top_k"]), device="cpu",
                            cut=int(tc.get("cut", 0)))
        if not reads_top_down(reads, tc["route"]):
            return "streamed reading needs a read bounded by descent (tree_follow > 0, tree_route descent)"
        if att.use_rope or att.logit_scale is not None or getattr(att, "logit_rel", None) is not None:
            return "streamed reading: the reading layer depends on absolute positions (RoPE or a position scale)"
        if not self.ring_local:
            return "streamed reading keeps the local layers' last window only (ring caches)"
        return None

    def _prefill_streamed(self, window: int, overlap: int, all_positions: bool) -> tuple:
        """The prompt [0, L0) read window by window, as `PerceiverARLM.hidden_states_streamed` reads a row (the same
        grid; its loop, as `evaluation.streamed_generate.StreamedPrefix`, with hooks on the last window): window k
        reads from max(0, start − overlap), the local layers see the overlap as left context, and the reading layer
        reads the whole prompt so far through the memory of its keys and values (one pair per loop pass). Its states
        are the single forward's as far as the local layers' reach is inside the overlap (to the streamed read's
        near-tie tolerance). Kept for the steps: the reading layer's memory of the whole prompt, and each local layer's
        last window (computed from the last window's layer inputs, rotated at the absolute positions the steps use).
        The free slots after L0 are zeros (never read: a step writes its position before reading it).
        Returns (states, calls): the final-norm states at L0 − 1 [B, d] (`all_positions`: [B, L0, d]) and the calls
        `prefill` stores."""
        why = self.stream_refusal()
        if why is not None:
            _refuse(why)
        m, cfg, L0 = self.m, self.cfg, self.L0
        att = m.layers[self.gi].attn
        blk = int(att.concept["block"])
        if window % blk or overlap % blk or not 0 <= overlap < window:
            raise ValueError(f"window and overlap must be multiples of {blk}, overlap below window")
        grid, a = [], 0
        while a < L0:  # hidden_states_streamed's windows
            lo = max(0, a - overlap)
            b = min(L0, lo + window)
            grid.append((lo, a, b))
            a = b
        lo_last = grid[-1][0]
        rings = {b_.attn.layer_idx: self._ring_size(b_.attn) for b_ in m.layers}
        if any(r and max(0, L0 - r) < lo_last for r in rings.values()):
            _refuse(f"a local window ({max(rings.values())}) longer than the last streamed window's "
                    f"{L0 - lo_last} tokens (raise the overlap)")
        ds0 = doc_starts(self.doc)
        calls: list = []

        def hook(mod, args, kwargs):  # the last window: each local layer's keys and values of its last window
            ring = rings[mod.layer_idx]
            if not ring:
                return
            j0 = max(0, L0 - ring)
            sl = slice(j0 - lo_last, L0 - lo_last)                                       # window coordinates
            x, xkv, ids = args[0], kwargs.get("x_kv"), kwargs.get("ids")
            k_raw, v = mod.kv_raw((x if xkv is None else xkv[0])[:, sl], None if ids is None else ids[:, sl],
                                  xv=None if xkv is None else xkv[1][:, sl])
            k = mod.k_norm(k_raw)
            if mod.use_rope:  # the absolute position in the document, as the single forward and the steps rotate
                pos = torch.arange(j0, L0, device=k.device)[None] - ds0[:, j0:L0]
                cos, sin = rope_cos_sin(pos, cfg.head_dim, cfg.rope_theta, kwargs["cos"].dtype)
                k = apply_rope(k, cos, sin)
            calls.append((mod.layer_idx, self._to_ring(k, ring), self._to_ring(v, ring), None))

        outs, mem = [], None
        # a tree the forward reads densely (tree_sparse off) has no carry in its read; the windows read it top-down,
        # which would apply a configured carry: off while streaming (E42's 0.5B trunk, tree_carry 64)
        no_carry = not att.tree.get("sparse") and getattr(att, "tree_carry_store", None) is not None
        carry_store = att.tree_carry_store if no_carry else None
        if no_carry:
            att.tree_carry_store = None
        att.stream = {"overlap": int(overlap), "pass": 0, "mem": [], "doc": None, "len": 0, "doc_new": None}
        try:
            for lo, a, b in grid:
                last = b == L0
                handles = ([b_.attn.register_forward_pre_hook(hook, with_kwargs=True) for b_ in m.layers]
                           if last else [])
                try:
                    h = m.hidden_states(self.buf[:, lo:b], doc_ids=self.doc[:, lo:b])
                finally:
                    for hd in handles:
                        hd.remove()
                if all_positions:
                    outs.append(h[:, a - lo:b - lo])
                elif last:
                    outs.append(h[:, L0 - 1 - lo])
                st = att.stream
                if last:
                    mem = list(st["mem"])
                    # each pass's grouping of the prompt's closed blocks, as the windows made it (`stream_reuse`)
                    self._stream_labels = (dict(st.get("labels") or {}), int(st["len"]))
                st["doc"], st["len"], st["pass"] = st["doc_new"][:, :b], b, 0
                st["mem"] = [(km[:, :b], vm[:, :b]) for km, vm in st["mem"]]              # without a padded tail
        finally:
            att.stream = None
            if no_carry:
                att.tree_carry_store = carry_store
        for km, vm in mem:  # the reading layer, one pair per loop pass: the prompt's, zeros after it
            K = km.new_zeros((self.B, self.S) + tuple(km.shape[2:]))
            V = vm.new_zeros((self.B, self.S) + tuple(vm.shape[2:]))
            K[:, :L0], V[:, :L0] = km[:, :L0], vm[:, :L0]
            calls.append((self.gi, K, V, None))
        return (torch.cat(outs, 1) if all_positions else outs[0]), calls

    def _row_state(self) -> None:
        """The concept read's per-row tensors, kept as the row is written: every position's document start `_dsf`
        and sink flag `_sink`, and `_ar` = 0 … S − 1. Rebuilt from the prompt's document starts and the written
        positions' when the row or its starts were replaced (a prefill, a reorder, a subclass restoring a row)."""
        if getattr(self, "_row_of", (None, None))[0] is self._ds0 and self._row_of[1] is self.doc:
            return
        self._dsf = self._ds0.clone()
        for j, col in self._ds_cols.items():
            self._dsf[:, j] = col
        self._ar = torch.arange(self.S, device=self.doc.device)
        n_sinks = int(self.m.layers[self.gi].attn.concept["sinks"])
        self._sink = ((self._ar[None] - self._dsf) < n_sinks) & (self.doc >= 0)
        self._row_of = (self._ds0, self.doc)

    def _ring_size(self, att) -> int:
        """Slots of a local layer's key / value cache: its window (a ring, position j in slot j mod size, 2026-12-20),
        so its memory does not grow with the row; 0 for the reading layer (every position kept), and for every layer
        when `ring_local` is off."""
        if not self.ring_local or att.pattern != "swa" or att.layer_idx == self.gi:
            return 0
        return max(1, min(int(att.window), self.S))

    def _to_ring(self, x: torch.Tensor, size: int) -> torch.Tensor:
        """x [B, n, …]: the prompt's last n ≤ size positions (L0 − n … L0 − 1) → the ring [B, size, …], position j in
        slot j mod size (the slots of later positions are written by the steps before they are read)."""
        n = x.shape[1]
        slot = torch.arange(self.L0 - n, self.L0, device=x.device) % size
        return x.new_zeros((x.shape[0], size) + tuple(x.shape[2:])).index_copy_(1, slot, x)

    def _ds_col(self, j: int) -> torch.Tensor:
        """[B] document start of position j (prompt: from the prefill; answer slots: as written)."""
        return self._ds_cols[j] if j in self._ds_cols else self._ds0[:, j]

    def _build_lsa(self) -> None:
        c = self.m.layers[self.gi].attn.lsa
        self.lsa_groups = []
        for r in range(self.passes):
            built = lsa_groups(self.K[(self.gi, r)], self.doc, block=c["block"], per_block=c["per_block"],
                               pool=c["pool"], cap=c["cap"], sinks=c["sinks"])
            if built is None:
                self.lsa_groups.append(None)
                continue
            centroids, gidx = built
            members = ChoiceList(gidx, self.B, 1, cap=c["top_k"], m=1).members()
            self.lsa_groups.append((centroids, gidx, members))

    def _build_concepts(self, closed: Optional[int] = None, known: Optional[tuple] = None) -> None:
        """E37: each pass's concepts of the written row (nn.concept_memory.build_concepts, as `_concept_read`), the
        reasoner's value updates, per concept and spread to the member tokens.

        `closed` (a step at a block end, 2026-12-21): block `closed` holds every position written since the last
        build, and the keys are grouped block by block, so only that block is grouped again (`_regroup`, most of a
        build's time); the statistics, member links, tree and index are rebuilt from the kept labels by the
        forward's own functions (`build_concepts(labels=...)`, `build_tree`).

        `known` ({pass: labels [B, n, block]}, length; 2026-12-22): after a streamed prefill, the grouping its
        windows made of the prompt's blocks (the same keys, so the same labels): the blocks wholly inside `length`
        are not grouped a second time. Without a reasoner (no states to pool) the build is the chunked one
        (`build_concepts_sliced`: the same index, without the whole row's one-hots at once, which at 10M tokens
        are several times a 24 GB card)."""
        from nn.concept_memory import build_concepts, build_concepts_sliced, token_update

        self._epoch += 1  # new plans: a graph that reads them is captured again
        att = self.m.layers[self.gi].attn
        c = att.concept
        doc = self.doc
        self._labels_ok = int(self.t) // int(c["block"])  # blocks wholly written: their grouping does not change
        ds = doc_starts(doc)
        pos = torch.arange(self.S, device=doc.device)[None]
        sink = (pos - ds < int(c["sinks"])) & (doc >= 0)
        prev = getattr(self, "cc", None) if closed is not None else None
        self.cc = []
        self.tt = []  # E41: each pass's tree (with the reasoner's corrections) and its plan per token
        self.ts = []  # E41 top-down read: each pass's sparse plan (`_sparse_plan`) or None
        self.tp = []  # each pass's constants of the dense per-token read (`_dense_plan`, through `_plan`)
        self._tp_src = [None] * self.passes
        tc = getattr(att, "tree", None)
        trs = getattr(att, "tree_reasoner", None)
        for r in range(self.passes):
            self.ts.append(None)
            self.tp.append(None)
            if att.concept_off:
                self.cc.append(None)
                self.tt.append(None)
                continue
            twr = getattr(att, "tree_writer", None)
            x = self.X[(self.gi, r)] if (att.concept_reasoner is not None or trs is not None
                                         or twr is not None) else None
            labels = None
            if prev is not None and r < len(prev) and prev[r] is not None:
                labels = self._regroup(prev[r][0].labels, self.K[(self.gi, r)], doc, sink, c, closed)
            if x is None:
                have = labels
                if have is None and known is not None and known[0].get(r) is not None:
                    n_keep = min(int(known[0][r].shape[1]), int(known[1]) // int(c["block"]),
                                 int(self.t) // int(c["block"]))
                    have = known[0][r][:, :n_keep] if n_keep > 0 else None
                cidx = build_concepts_sliced(self.K[(self.gi, r)], self.V[(self.gi, r)], doc, sink,
                                             block=int(c["block"]), per_block=int(c["per_block"]),
                                             iters=int(c["iters"]), tau=float(c["tau"]), known=have,
                                             centroid=False)
            else:
                cidx = build_concepts(self.K[(self.gi, r)], self.V[(self.gi, r)], x, doc, sink,
                                      block=int(c["block"]), per_block=int(c["per_block"]), iters=int(c["iters"]),
                                      tau=float(c["tau"]), labels=labels)
            if cidx is None:
                self.cc.append(None)
                self.tt.append(None)
                continue
            if tc is not None:  # E41 (as `Attention._tree_read`)
                from nn.concept_tree import build_tree, fixed_reads
                from nn.concept_tree import token_update as tree_token_update

                tree = build_tree(cidx, probes=int(tc["probes"]), fan=int(tc["fan"]), iters=int(c["iters"]),
                                  tau=float(c["tau"]))
                dv_tok = plan = None
                if twr is not None:  # wide summaries (as `Attention._tree_read`)
                    tree.val_h = twr(tree.z.to(twr.weight.dtype)).view(
                        tree.z.shape[0], tree.n_entries, att.h, att.dh).float() * (tree.n > 0)[..., None, None]
                if trs is not None:
                    dk, dv, plan, _ = trs(tree)
                    tree.key = tree.key + dk.to(tree.key.dtype)
                    tree.val = tree.val + dv.to(tree.val.dtype)
                    if tc["token_update"]:
                        dv_tok = tree_token_update(tree, dv[:, :tree.n_concepts], self.S)
                self.cc.append((cidx, None, dv_tok))
                self.tt.append((tree, plan))  # the plan per block; a token's plan is taken when it is read
                reads = fixed_reads(self.B, tree.levels, follow=int(tc["follow"]), top_k=int(c["top_k"]),
                                    device=tree.key.device, cut=int(tc.get("cut", 0)))
                self.ts[r] = self._sparse_plan(att, tree, reads)
                self._tp_src[r] = (cidx, None, tree, reads)
                # every later step reads top-down (`_static_read`, `_concept_read`): the dense read's constants
                # (≈ 1 KB a token over the passes) are made only if a read asks for them (`_plan`)
                if not (self.ts[r] is not None and self.t + 1 >= int(self.sparse_from)):
                    self._plan(r)
                continue
            self.tt.append(None)
            dv = dv_tok = None
            if att.concept_reasoner is not None:
                dv = att.concept_reasoner(cidx.z, cidx.block_of, cidx.c_doc)
                dv_tok = token_update(cidx, dv, self.S)
            self.cc.append((cidx, dv, dv_tok))
            self.tp[r] = self._dense_plan(att, cidx, dv, None, None, r)

    def _plan(self, r: int) -> Optional[dict]:
        """Pass r's constants of the dense per-token read (`tp[r]`), made at the build, or at the first read that
        asks when the build left them out (a row every step of which reads top-down)."""
        if r >= len(self.tp):
            return None
        if self.tp[r] is None and self._tp_src[r] is not None:
            self.tp[r] = self._dense_plan(self.m.layers[self.gi].attn, *self._tp_src[r], r)
        return self.tp[r]

    @staticmethod
    def _regroup(labels: torch.Tensor, K: torch.Tensor, doc: torch.Tensor, sink: torch.Tensor, c: dict,
                 b: int) -> torch.Tensor:
        """The kept labels [B, nb, block] with block b grouped again from its keys, as `build_concepts` groups every
        block (the same unit keys, valid keys and Sinkhorn grouping, for that block's rows)."""
        from nn.concept_memory import concept_labels

        blk = int(c["block"])
        if not 0 <= b < labels.shape[1]:
            return labels  # not a block of the concepts (no query two blocks later in the row)
        labels = labels.clone()
        unit = F.normalize(K[:, b * blk:(b + 1) * blk, 0].float(), dim=-1)                  # [B, block, d]
        valid = ((doc >= 0) & ~sink)[:, b * blk:(b + 1) * blk]
        labels[:, b] = concept_labels(unit, valid, int(c["per_block"]), iters=int(c["iters"]), tau=float(c["tau"]))
        return labels

    def _dense_plan(self, att, cidx, dv, tree, reads, r) -> dict:
        """What the dense per-token read (`_concept_read`) derives from this build and not from the query, made once
        per build instead of per token (the same values): the member codes split into concept and place, and the
        summaries' fixed parts (their biases' log n and variance halves, keys and values in the read's precision)."""
        c = att.concept
        K, V = self.K[(self.gi, r)], self.V[(self.gi, r)]
        gi = cidx.groups
        G = gi.n_groups
        codes = gi.codes[0].long()
        g = torch.div(codes, ORD_MOD, rounding_mode="floor")
        p = {"g": g.clamp(0, G - 1), "ord": codes - g * ORD_MOD, "member": codes >= 0}
        if tree is not None:
            C1 = tree.n_concepts
            flat = reads.flat(int(c["top_k"]))
            hi = C1 if flat else tree.n_entries                                             # flat: level 1 only
            tn = tree.n[:, :hi]
            p.update(reads=reads, flat=flat, hi=hi, frm=tree.frm[:, :hi], doc=tree.doc[:, :hi],
                     pfrm=tree.pfrm[:, :hi], pe=(tree.par[:, :hi] - C1).clamp_min(0),
                     n_bias=torch.where(tn > 0, tn.clamp_min(1.0).log(), torch.zeros_like(tn)).float(),
                     vhalf=(0.5 * tree.var[:, :hi] if c["variance"] else torch.zeros_like(tn)).float(),
                     ks=tree.key[:, :hi].to(K.dtype).float(), vs=tree.val[:, :hi].to(V.dtype).float(),
                     wide=tree.val_h[:, :hi].float() if tree.val_h is not None else None)
        else:
            blk = int(c["block"])
            p.update(n_bias=torch.where(cidx.n > 0, cidx.n.clamp_min(1.0).log(), torch.zeros_like(cidx.n)).float(),
                     vhalf=(0.5 * cidx.var if c["variance"] else torch.zeros_like(cidx.var)).float(),
                     c_from=(cidx.block_of + 2) * blk, ks=cidx.mu_k.to(K.dtype).float(),
                     vs=(cidx.mu_v if dv is None else cidx.mu_v + dv.to(cidx.mu_v.dtype)).to(V.dtype).float())
        return p

    def _sparse_plan(self, att, tree, reads):
        """{"tree", "reads"} when the forward reads this tree top-down (`Attention._tree_read`: `tree_sparse` and a
        bound by a node's own estimate at every level), else None (the dense read). `_tree_read` adds, on its first
        call for this tree, the tree with its keys and values in the queries' precision (`tree_read_sparse` casts them
        per call; here once per tree) and its sparse index (children and roots, once per tree, not per token)."""
        from nn.concept_tree import reads_top_down

        tc = att.tree
        if not (tc.get("sparse") and reads_top_down(reads, tc["route"])):
            return None
        return {"tree": tree, "reads": reads}

    def _build_living(self) -> None:
        """E39: the spans and concepts of the written row from the cached first-pass keys (as `_living_read`'s first
        call of a forward builds them), then each pass's statistics. A stride's tokens join the memory when the
        first token of the stride two later is written (the membership rule), so `step` rebuilds at stride starts."""
        from nn.living_concepts import build_living, living_stats

        att = self.m.layers[self.gi].attn
        c = att.living
        doc = self.doc
        ds = doc_starts(doc)
        pos = torch.arange(self.S, device=doc.device)[None]
        sink = (pos - ds < int(c["sinks"])) & (doc >= 0)
        self.lidx, self.lst = None, [None] * self.passes
        if att.living_off:
            return
        lidx = build_living(self.K[(self.gi, 0)], doc, sink, stride=int(c["stride"]), span_max=int(c["span_max"]),
                            span_cap=int(c["span_cap"]), theta=att.living_theta, lam=att.living_lam,
                            levels=int(c["levels"]))
        if lidx is None:
            return
        self.lidx = lidx
        self.lst = [living_stats(self.K[(self.gi, r)], self.V[(self.gi, r)], lidx) for r in range(self.passes)]

    def _build_notes(self, msg) -> None:
        """E33p's notes read: the prefill's notebook (the writer's note values, the tied keys' assignment, when each
        page closed), copied so the pages holding answer tokens can be rewritten as the answer grows."""
        if msg is None or msg.index is None or msg.slots is None:
            raise RuntimeError("the notes prefill built no notebook")
        ni = msg.index
        geo = self.m.memory_writer.geometry(self.S)
        k0 = self.K[(self.gi, 0)]
        self.nt = SimpleNamespace(
            ni=ni, W=int(geo.window), K=int(geo.latents), starts=list(geo.starts), rw=int(msg.raw_window or 0),
            v_bar=msg.slots[1].clone(), assign=ni.assign.clone(), slot_close=msg.slot_close.clone(),
            slot_doc=msg.slot_doc.clone(), open=ni.mode != "none",
            kappa=[tied_note_keys(ni.assign, self.K[(self.gi, r)], ni.page_tok).to(k0.dtype)
                   for r in range(self.passes)],
            dirty=[],
        )
        if self.nt.open:
            ni.groups.doc_start = ni.groups.doc_start.clone()

    def _rewrite_pages(self, t: int) -> None:
        """The pages holding position t gained a token: their notes again from the writer (it reads page text only,
        each page on its own), as the uncached forward writes them for this row. Their tied keys are redone per pass
        once the pass has written its key at t (`_notes_read`)."""
        m, st = self.m, self.nt
        W, K = st.W, st.K
        wins = [w for w, s in enumerate(st.starts) if s <= t < s + W]
        pos = m._positions(self.S, self.B, self.doc, self.buf.device)
        for w in wins:
            s = st.starts[w]
            ids, doc = self.buf[:, s:s + W], self.doc[:, s:s + W]
            out = m.memory_writer(m._writer_input(ids, doc), torch.zeros_like(doc), doc, None, pos[:, s:s + W],
                                  self.cfg.rope_theta)
            st.assign[:, w] = out["assign"].float().mean(1).reshape(self.B, K, W)
            st.v_bar[:, w * K:(w + 1) * K] = out["v"].to(st.v_bar.dtype)
            st.slot_doc[:, w * K:(w + 1) * K] = out["slot_doc"]
            tok = s + torch.arange(W, device=doc.device)
            last = torch.where(out["window_pick"][:, 0], tok[None], torch.full_like(doc, -1)).amax(-1)
            st.slot_close[:, w * K:(w + 1) * K] = last[:, None]
        # tied keys to redo per pass: pages holding t, and those holding t − 1 (its keys are redone this step)
        st.dirty = [w for w, s in enumerate(st.starts) if s <= t < s + W or s <= t - 1 < s + W]

    def _build_catalogue(self, msg) -> None:
        att = self.m.layers[self.gi].attn
        if msg is None or msg.index is None:
            raise RuntimeError("the catalogue prefill built no note index")
        ni = msg.index
        tag, _ = msg.tags()
        k0 = self.K[(self.gi, 0)]
        open_ = ni.mode != "none" and msg.override == "real" and getattr(msg, "open_eval", "on") != "off"
        ek = ev = None
        if att.sink_k is not None and int(att.sink_k.shape[0]) > 0:
            n, g, dh = int(att.sink_k.shape[0]), att.g, att.dh
            ek = att.k_norm(att.sink_k).to(k0.dtype)[:, None, :].expand(n, g, dh)
            ev = att.sink_v.to(self.V[(self.gi, 0)].dtype)[:, None, :].expand(n, g, att.sink_v.shape[-1])
        self.cat = _Catalogue(
            ni=ni, slot_close=msg.slot_close, slot_doc=msg.slot_doc, doc=msg.doc.clone(), tag=tag.clone(),
            tag_stride=int(msg.tag_stride()), rw=int(msg.raw_window or 0), open=bool(open_),
            kappa=[tied_note_keys(ni.assign, self.K[(self.gi, r)], ni.page_tok).to(k0.dtype)
                   for r in range(self.passes)],
            members=(ChoiceList(ni.groups, self.B, 1, cap=ni.cap, m=1).members() if open_ else None),
            ek=ek, ev=ev,
        )

    # ------------------------------------------------------------------ one step
    @torch.no_grad()
    def step(self, tok: torch.Tensor) -> torch.Tensor:
        """Write `tok` [B] at the next position and return that position's final-norm hidden state [B, d]."""
        m, cfg = self.m, self.cfg
        t = self.t
        if t >= self.S:
            raise RuntimeError("the row is full")
        B = self.B
        # A block holding answer tokens just closed: rebuild what the reading layer derives from the closed blocks,
        # from the tokens written so far (position t is still unwritten; its own block is not read this way)
        if self.kind in ("lsa", "concept") and t > self.L0:
            att = m.layers[self.gi].attn
            blk = int((att.lsa if self.kind == "lsa" else att.concept)["block"])
            if t % blk == 0:
                self._build_lsa() if self.kind == "lsa" else self._build_concepts(closed=t // blk - 1)
        self.buf[:, t] = tok
        self.doc[:, t] = 0  # as the uncached decoding: every written answer slot is document 0
        # where the new position's document starts: its queries count the opened members from there
        # (`choose`, `ChoiceList.opened`); the prefill's indexes saw this slot as padding
        prev = self.doc[:, t - 1] if t else torch.full_like(self.doc[:, 0], -2)
        ds_t = torch.where(prev == self.doc[:, t], self._ds_col(t - 1), torch.full_like(prev, t))
        self._ds_cols[t] = ds_t
        self._dsf[:, t] = ds_t
        if self.kind == "concept" and getattr(self, "_row_of", (None, None))[1] is self.doc:
            n_sinks = int(m.layers[self.gi].attn.concept["sinks"])
            self._sink[:, t] = ((t - ds_t) < n_sinks) & (self.doc[:, t] >= 0)
        if self.kind == "catalogue":
            self.cat.doc[:, t] = 0
            self.cat.tag[:, t] = 0
            if self.cat.open:
                self.cat.ni.groups.doc_start[:, t] = ds_t
        elif self.kind == "lsa":
            for built in self.lsa_groups:
                if built is not None:
                    built[1].doc_start[:, t] = ds_t
        elif self.kind == "concept":
            for built in self.cc:
                if built is not None:
                    built[0].groups.doc_start[:, t] = ds_t
        elif self.kind == "living":
            # a stride starts: the stride two before joins the memory now that this position's document id is
            # written (the uncached forward over this row groups it so); otherwise only the new document start
            if t % int(m.layers[self.gi].attn.living["stride"]) == 0:
                self._build_living()
            elif self.lidx is not None:
                self.lidx.groups.doc_start[:, t] = ds_t
        elif self.kind == "notes":
            if self.nt.open:
                self.nt.ni.groups.doc_start[:, t] = ds_t
            self._rewrite_pages(t)
            if t:
                # The pages holding t − 1 and t closed at t − 1 in the last row, so t − 1 read their notes; with t
                # written they close at t and t − 1 no longer reads them. The uncached forward over this row computes
                # t − 1 that way, and t reads its keys: redo t − 1 first (its output is not used).
                self._position(t - 1)
        h = self._position(t)
        self.t = t + 1
        return h

    def _position(self, t: int) -> torch.Tensor:
        """Run position t (already written) through the layers with the cached keys of the earlier positions, writing
        its own keys and values; its final-norm hidden state [B, d]. With `graphs` on a CUDA card the step is replayed
        from CUDA graphs once every shape in it is fixed (`_graph_step`); otherwise the body runs eagerly."""
        if self.kind == "concept":  # the document starts up to t, kept as the row is written (not rebuilt per token)
            self._row_state()
            self._ds = self._dsf
        else:
            self._ds = doc_starts(self.doc) if self.kind in ("lsa", "living") else None
        self._carry = {}  # E42 trained carry: this position's first opened tokens per memory-loop pass
        self._tq = None   # [t] as a tensor, made once per position
        self._wc = {}     # the local layers' window reads of this position: (window, ring) → (slots, mask)
        if self.graphs:
            h = self._graph_step(t)
            if h is not None:
                return h
        return self._drive(self._body(t, None), t)

    def _drive(self, body, t: int) -> torch.Tensor:
        """Run a step body (`_body`) to its end, doing each read it hands out eagerly; returns its state [B, d]."""
        try:
            req = next(body)
            while True:
                req = body.send(self._read_out(*req, t=t))
        except StopIteration as e:
            return e.value

    def _body(self, t: int, st: Optional[_Static]):
        """Position t through the layers, the loops and the skips of `PerceiverARLM.hidden_states` for one position,
        as a generator that returns the final-norm state [B, d].

        st None: the eager step, every index taken from the Python int t. st (`_Static`): every index taken from the
        device tensor st.t, so the work is the same kernels at every position, which a CUDA graph replays
        (`_graph_step`). The reading layer is then read inside the body when its read has a fixed-shape form
        (st.inline, `_concept_read_static`); otherwise the body yields (i, r, att, q) and receives that read's
        attention output [B, 1, d], which the caller makes eagerly."""
        m, cfg = self.m, self.cfg
        if st is None:
            orders = tuple(int(o) for o in (cfg.ngram_orders or ()))
            lo = max(0, t - (max(orders) if orders else 1) + 1)
            x0 = m.embed(self.buf[:, lo:t + 1], self.doc[:, lo:t + 1])[:, -1:]
            # the position within its document (`PerceiverARLM._positions` over the row up to t), from t's start
            pos = (t - self._ds_col(t))[:, None]
            ids = self.buf[:, t:t + 1]
        else:
            st.memo = {}
            e = st.emb(self._n_ord())
            x0 = m.embed(self.buf.index_select(1, e), self.doc.index_select(1, e))[:, -1:]
            pos = st.t - self._dsf.index_select(1, st.t)                                    # [B, 1]
            ids = self.buf.index_select(1, st.t)
        cos, sin = rope_cos_sin(pos, cfg.head_dim, cfg.rope_theta, x0.dtype)
        n = len(m.layers)
        n_skip = n // 2

        dstate = None
        if m.depth_mix is not None:  # E40: the same depth mixes as the forward, for this one position
            from nn.depth_mix import DepthState

            dstate = DepthState(m.depth_mix)

        def attn(i, r, att, h, h_kv=None):
            if st is None:  # (a subclass's `_attn` may not take h_kv: passed only with depth mixes)
                if h_kv is None:
                    return self._attn(i, r, att, h, ids, cos, sin, pos, t)
                return self._attn(i, r, att, h, ids, cos, sin, pos, t, h_kv=h_kv)
            return (yield from self._attn_static(i, r, att, h, ids, cos, sin, pos, st, h_kv=h_kv))

        def run(i, x, skips, r):
            layer = m.layers[i]
            skip = skips.pop() if (i >= n - n_skip and skips) else None
            din = None
            if dstate is not None:
                din = dstate.inputs(dstate.start(x))
            if din is None:
                x = layer.mix(x, x0, skip)
                x = x + (yield from attn(i, r, layer.attn, layer.attn_norm(x)))
                x = x + layer.mlp(layer.mlp_norm(x))
            else:  # as `Block._forward_mixed`
                xin = layer.mix(x, x0, skip)
                xq, xk, xv = (layer.mix(g, x0, skip) for g in din)
                a = yield from attn(i, r, layer.attn, layer.attn_norm(xq),
                                    (layer.attn_norm(xk), layer.attn_norm(xv)))
                x = xin + a + layer.mlp(layer.mlp_norm(xq + a))
            if i < n_skip:
                skips.append(x)
            return x

        span = getattr(m, "think_span", None)
        think_T = m._think_rounds() if span is not None else 1

        def tail(x, skips, start):
            # E42: the thinking loop over [a, b), pass r of a layer reads its own pass's caches (the prefill's
            # forward called each of those layers think_T times)
            if span is None:
                for i in range(start, n):
                    x = yield from run(i, x, skips, 0)
                return x
            a, b = span
            for i in range(start, a):
                x = yield from run(i, x, skips, 0)
            xin, s0, s = x, list(skips), skips
            for r in range(think_T):
                x = x + m.think_emb[min(r, m.think_emb.shape[0] - 1)].to(x.dtype)
                if r:
                    x = x + m.think_gate.to(x.dtype) * xin
                s = list(s0)
                for i in range(a, b):
                    x = yield from run(i, x, s, r)
            for i in range(b, n):
                x = yield from run(i, x, s, 0)
            return x

        x, skips = x0, []
        if m.loop_emb is not None:
            core = range(self.gi, self.gi + 1 + int(cfg.message_loop_span))
            for i in range(self.gi):
                x = yield from run(i, x, skips, 0)
            prelude, skips0 = x, list(skips)
            s = skips0
            for r in range(int(m.loop_rounds)):
                x = x + m.loop_emb[min(r, m.loop_emb.shape[0] - 1)].to(x.dtype)
                if r and m.loop_gate is not None:
                    x = x + m.loop_gate.to(x.dtype) * prelude
                s = list(skips0)
                for i in core:
                    x = yield from run(i, x, s, r)
            skips = s
            x = yield from tail(x, skips, core.stop)
        else:
            x = yield from tail(x, skips, 0)
        return m.final_norm(x)[:, 0]

    @staticmethod
    def _qkv(att, h, ids, cos, sin, pos, h_kv=None):
        """The query [B, 1, h, dh] and the new key and value [B, 1, g, dh] of one position (as `Attention.forward`)."""
        B = h.shape[0]
        q = att.q_norm(att.wq(h).view(B, 1, att.h, att.dh))
        k_raw, v = att.kv_raw(h if h_kv is None else h_kv[0], ids, xv=None if h_kv is None else h_kv[1])
        k = att.k_norm(k_raw)
        if att.use_rope:  # one rotation for the queries and the key (elementwise: the same numbers as two)
            qk = apply_rope(torch.cat([q, k], 2), cos, sin)
            q, k = qk[:, :, :att.h], qk[:, :, att.h:]
        return att._scale_q(q, pos), k, v

    def _attn(self, i, r, att, h, ids, cos, sin, pos, t, h_kv=None):
        B = h.shape[0]
        q, k, v = self._qkv(att, h, ids, cos, sin, pos, h_kv)
        K, V = self.K[(i, r)], self.V[(i, r)]
        slot = t % K.shape[1]  # a local layer's ring (`_ring_size`): slot t mod its size; a full cache: t
        K[:, slot:slot + 1] = k
        V[:, slot:slot + 1] = v
        if (i, r) in self.X:
            self.X[(i, r)][:, t] = (h if h_kv is None else h_kv[0])[:, 0]
        if att.pattern == "swa":
            o = self._window_read(q, K, V, t, int(att.window))
            return att.wo(o.reshape(B, 1, att.h * att.dh))
        return self._read_out(i, r, att, q, t=t)

    def _attn_static(self, i, r, att, h, ids, cos, sin, pos, st, h_kv=None):
        """`_attn` with the position on the device (a generator, see `_body`): the key and value written at slot
        t mod the cache's size by index, a local layer's window gathered at its full length (`_window_read_static`),
        the reading layer read in place when st.inline, else handed to the caller."""
        B = h.shape[0]
        q, k, v = self._qkv(att, h, ids, cos, sin, pos, h_kv)
        K, V = self.K[(i, r)], self.V[(i, r)]
        slot = st.slot(K.shape[1])
        K.index_copy_(1, slot, k.to(K.dtype))
        V.index_copy_(1, slot, v.to(V.dtype))
        kv = st.kv.get(r) if att.pattern == "full" else None
        if kv is not None:  # the read's fp32 copies: position t's key and value (the numbers just cached)
            kv[0].index_copy_(1, st.t, k.to(K.dtype)[:, :, 0].float())
            kv[1].index_copy_(1, st.t, v.to(V.dtype)[:, :, 0].float())
        if (i, r) in self.X:
            X = self.X[(i, r)]
            X.index_copy_(1, st.t, (h if h_kv is None else h_kv[0]).to(X.dtype))
        if att.pattern == "swa":
            o = self._window_read_static(q, K, V, int(att.window), st)
            return att.wo(o.reshape(B, 1, att.h * att.dh))
        if not st.inline:
            return (yield i, r, att, q)
        return self._read_out(i, r, att, q, st=st)

    def _read_out(self, i, r, att, q, *, t: Optional[int] = None, st: Optional[_Static] = None) -> torch.Tensor:
        """The reading layer's read of the query q [B, 1, h, dh] (position t, loop pass r) through its output projection
        (with E41's plan): the attention output [B, 1, d]. st: the fixed-shape read of a graph step."""
        B = q.shape[0]
        K, V = self.K[(i, r)], self.V[(i, r)]
        if st is not None:
            o = self._concept_read_static(q, K, V, r, att, st)
        elif self.kind == "dense":
            o = self._window_read(q, K, V, t, t + 1)
        elif self.kind == "lsa":
            o = self._lsa_read(q, K, V, r, t, att)
        elif self.kind == "concept":
            o = self._concept_read(q, K, V, r, t, att)
        elif self.kind == "living":
            o = self._living_read(q, K, V, r, t, att)
        elif self.kind == "notes":
            o = self._notes_read(q, K, V, r, t)
        else:
            o = self._catalogue_read(q, K, V, r, t)
        out = att.wo(o.reshape(B, 1, att.h * att.dh))
        if st is None and self.kind == "concept" and getattr(att, "tree", None) is not None:
            tt = self.tt[r] if r < len(self.tt) else None
            if tt is not None and tt[1] is not None:  # E41: the plan of the token's block
                from nn.concept_tree import plan_at

                out = out + plan_at(tt[1], tt[0], t, self.doc[:, t])[:, None].to(out.dtype)
        return out

    def _window_read(self, q, K, V, t, w):
        """Keys [t − w + 1, t] of the query's document (make_mask_pred: causal, window, same document). K / V shorter
        than the row: a local layer's ring (`_ring_size`, at least the window's keys), read in position order."""
        lo = max(0, t - w + 1)
        ring = K.shape[1] if K.shape[1] < self.S else 0
        wc = getattr(self, "_wc", None)  # the slots and the mask are the same for every local layer of a position
        got = wc.get((w, ring)) if wc is not None else None
        if got is None:
            slot = torch.arange(lo, t + 1, device=K.device) % ring if ring else None
            got = (slot, (self.doc[:, lo:t + 1] == self.doc[:, t:t + 1])[:, None, None, :])  # [B, 1, 1, L]
            if wc is not None:
                wc[(w, ring)] = got
        slot, ok = got
        if ring:
            k, v = K.index_select(1, slot), V.index_select(1, slot)
        else:
            k, v = K[:, lo:t + 1], V[:, lo:t + 1]
        return self._sdpa(q, k, v, ok)

    def _window_read_static(self, q, K, V, w, st):
        """`_window_read` at its full length (t ≥ w − 1): positions t − w + 1 … t gathered by index from the ring (or
        the full cache) and masked to the query's document, the same numbers in the same order."""
        ring = K.shape[1] if K.shape[1] < self.S else 0
        got = st.memo.get(("window", w, ring))
        if got is None:
            p = st.t - (w - 1) + st.arange(w)
            got = ((p % ring) if ring else p, (self.doc.index_select(1, p) == st.doc_t(self.doc))[:, None, None, :])
            st.memo[("window", w, ring)] = got
        slot, ok = got
        return self._sdpa(q, K.index_select(1, slot), V.index_select(1, slot), ok)

    @staticmethod
    def _sdpa(q, k, v, ok):
        """One query [B, 1, h, dh] over keys / values [B, L, g, dh] with the mask ok [B, 1, 1, L] → [B, 1, h, dh]."""
        h, g = q.shape[2], k.shape[2]
        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if g != h:
            kt = kt.repeat_interleave(h // g, dim=1)
            vt = vt.repeat_interleave(h // g, dim=1)
        o = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=ok)
        return o.transpose(1, 2)

    def _lsa_read(self, q, K, V, r, t, att):
        c = att.lsa
        opened = None
        built = self.lsa_groups[r]
        if not att.lsa_off and built is not None:
            centroids, gidx, members = built
            opened = lsa_open_table(q, centroids, gidx, top_k=c["top_k"], width=c["width"], raw_window=c["window"],
                                    impl="list", q_offset=t, members=members)
        return attend_list(q, K, V, opened=opened, raw_window=c["window"], tag=self.doc, key_valid=None,
                           ds=self._ds, n_sinks=c["sinks"], valid_query=True, q_offset=t)

    def _concept_read(self, q, K, V, r, t, att):
        """E37 (nn.concept_memory.attend_concepts) for the query t: one softmax over its document's sinks, the
        block-aligned window (its block and the one before), the member tokens of the concepts it opens (largest
        estimated mass first, until top_k tokens) and one summary entry per other visible concept, with the summaries'
        bias log n + |q|² σ² / 2d (+ log ρ, the length scale). With the reasoner, keys before the query's block read
        v + the update, its own block the raw v (attend_concepts' two copies; their masks do not overlap). fp32.

        Masks over every earlier position: the per-token cost grows with the row. A tree read top-down goes to
        `_tree_read` instead (bounded); this path stays for E37's read, the tree's other reads and a probe's trace.
        The keys run to the end of t's block, those after t masked (2026-12-21): the length the graph step's read
        (`_concept_read_static`) has for every position of the block, so the two make the same numbers."""
        from nn.concept_memory import summary_log_scale, summary_logit

        c = att.concept
        sp = self.ts[r] if r < len(self.ts) else None
        if sp is not None and self.cc[r] is not None and self.trace is None and t + 1 >= int(self.sparse_from):
            return self._tree_read(q, K, V, r, t, att, sp)
        if sp is not None and int(att.tree.get("span", 0) or 0) > 0:
            _refuse("a probe's trace with tree_span (the spans are the top-down read's own)")
        blk, cap = int(c["block"]), int(c["top_k"])
        B, _, h, d = q.shape
        n = min(self.S, (t // blk + 1) * blk)  # to the end of t's block (the graph step's fixed length)
        jpos = self._ar[:n]
        doc, doc_t, ds = self.doc[:, :n], self.doc[:, t], self._ds
        own_lo = (t // blk) * blk
        keep = (jpos >= own_lo - blk)[None] | self._sink[:, :n]
        vt = V[:, :n]
        ks, vs, sbias = None, None, None
        wide_h = None  # E41 wide summaries: [B, entries, h, d], a value slice per head
        built, pre = self.cc[r], self._plan(r)
        tree_built = self.tt[r] if (getattr(att, "tree", None) is not None and r < len(self.tt)) else None
        if self._tq is None:
            self._tq = torch.tensor([t], device=q.device)
        if built is not None and tree_built is not None:  # E41: the top-down read of the query t
            from nn.concept_tree import choose_chunk, scan_on

            cidx, _, dv_tok = built
            tree = tree_built[0]
            tc = att.tree
            G, C1 = cidx.groups.n_groups, tree.n_concepts
            ids, off, Xc = choose_chunk(q, doc_t[:, None], self._tq, tree, pre["reads"], top_k=cap,
                                        width=int(c["width"]), variance=bool(c["variance"]),
                                        route=str(tc["route"]), open_tokens=bool(c.get("open", True)),
                                        need_x=not pre["flat"], scan=scan_on(tc, r),
                                        rerank=int(tc.get("rerank", 0) or 0), kt=K[:, :n, 0])
            row = torch.full((B, G), cap, dtype=torch.int32, device=q.device)              # the table's row of t
            if ids is not None:
                row.scatter_(1, ids[:, 0], off[:, 0].to(torch.int32))
                rank = row.gather(1, pre["g"][:, :n]) + pre["ord"][:, :n]                  # place in t's opened list
                hit = pre["member"][:, :n] & (rank < cap) & (jpos <= t - blk)[None]
                if sp is not None:  # the carry is the top-down read's (a probe's trace reads it through here)
                    hit = self._carried(r, att, hit, rank, doc == doc_t[:, None])
                keep = keep | hit
            if dv_tok is not None:
                vt = torch.where((jpos < own_lo)[None, :, None, None], vt + dv_tok[:, :n].to(vt.dtype), vt)
            if c["summaries"]:
                hi = pre["hi"]
                vis = (t >= pre["frm"]) & (pre["doc"] == doc_t[:, None]) & (doc_t >= 0)[:, None]
                gone = row[:, :C1] < cap                                                   # opened
                if Xc is not None:
                    gone = torch.cat([gone, Xc[:, 0]], 1)                                  # followed
                    vis = vis & ((t < pre["pfrm"]) | Xc[:, 0].gather(1, pre["pe"]))
                vis = vis & ~gone
                qn2 = (q.float() ** 2).sum(-1)[:, 0] / d                                    # [B, h]
                sb = pre["n_bias"][:, None, :] + qn2[..., None] * pre["vhalf"][:, None, :]  # [B, h, hi]
                lr = summary_log_scale(ds[:, :n], n, blk, int(c.get("sum_len", 0) or 0))
                if lr is not None:
                    sb = sb + lr[:, t][:, None, None]
                sbias = sb.masked_fill(~vis[:, None, :], float("-inf"))
                ks, vs, wide_h = pre["ks"], pre["vs"], pre["wide"]
        elif built is not None:
            cidx, dv, dv_tok = built
            gi = cidx.groups
            G = gi.n_groups
            row = torch.full((B, G), cap, dtype=torch.int32, device=q.device)              # the table's row of t
            if c.get("open", True):  # E40 eval switch off ("summaries only"): nothing opened, the row stays empty
                score = summary_logit(q, cidx, variance=bool(c["variance"])).amax(2)      # [B, 1, C]
                visible = (gi.g_close[:, None, :] <= t) & torch.isfinite(score)
                ids, off = choose(torch.nan_to_num(score, neginf=-1e30), visible, gi, self._tq, m=int(c["width"]),
                                  cap=cap, raw_window=blk)
                row.scatter_(1, ids[:, 0], off[:, 0].to(torch.int32))
                hit = pre["member"][:, :n] & (row.gather(1, pre["g"][:, :n]) + pre["ord"][:, :n] < cap)
                keep = keep | (hit & (jpos <= t - blk)[None])
            if dv_tok is not None:
                vt = torch.where((jpos < own_lo)[None, :, None, None], vt + dv_tok[:, :n].to(vt.dtype), vt)
            if c["summaries"]:
                C = cidx.n_concepts
                vis = ((t >= pre["c_from"])[None] & (cidx.c_doc == doc_t[:, None])
                       & (doc_t >= 0)[:, None] & ~(row[:, :C] < cap))                       # [B, C]
                qn2 = (q.float() ** 2).sum(-1)[:, 0] / d                                    # [B, h]
                sb = pre["n_bias"][:, None, :] + qn2[..., None] * pre["vhalf"][:, None, :]  # [B, h, C]
                lr = summary_log_scale(ds[:, :n], n, blk, int(c.get("sum_len", 0) or 0))
                if lr is not None:
                    sb = sb + lr[:, t][:, None, None]
                sbias = sb.masked_fill(~vis[:, None, :], float("-inf"))
                ks, vs = pre["ks"], pre["vs"]
        mask = keep & (doc == doc_t[:, None]) & (doc_t >= 0)[:, None] & (jpos <= t)[None]   # [B, n]
        if self.trace is not None:
            self.trace(r, t, mask[:, :t + 1], None if sbias is None else torch.isfinite(sbias).any(1))
        kk, vv = K[:, :n, 0].float(), vt[:, :, 0].float()                                  # one key head
        bias = torch.zeros(B, n, device=q.device).masked_fill(~mask, float("-inf"))[:, None].expand(B, h, n)
        if sbias is not None:  # ks / vs: the summaries' keys and values in the cache's precision, as fp32
            kk = torch.cat([kk, ks], 1)
            vv = torch.cat([vv, vs], 1)
            bias = torch.cat([bias, sbias], -1)
        lg = torch.einsum("bhd,bkd->bhk", q[:, 0].float(), kk) / math.sqrt(d) + bias
        w = torch.softmax(lg, -1)
        o = torch.einsum("bhk,bkd->bhd", w, vv)
        if sbias is not None and wide_h is not None:  # E41 wide summaries: a slice per head
            o = o + torch.einsum("bhc,bchd->bhd", w[..., n:], wide_h)
        return o[:, None].to(q.dtype)

    def _tree_read(self, q, K, V, r, t, att, sp):
        """E41 / E42's top-down read for the query t (`Attention._tree_read` → `tree_read_sparse`, the forward's own
        code, for one query at q_offset t): sinks ‖ its block and the one before ‖ the tokens it opens (and, with the
        trained carry, those the earlier memory-loop passes opened for it first) ‖ the summaries it may read. Only
        those keys and values are gathered, so a token's cost does not grow with the row: the children of the nodes
        it follows, the roots of its block's documents, `top_k` opened tokens, 2 blocks of window. (With `tree_scan`
        the choice scores every closed concept, one product per concept: the read itself stays bounded.)"""
        from nn.concept_tree import scan_on, tree_read_sparse

        from nn.concept_tree import sparse_index

        c, tc = att.concept, att.tree
        if "index" not in sp:
            tree, wd = sp["tree"], q.dtype
            ts = copy.copy(tree)
            ts.key, ts.val = tree.key.to(wd), tree.val.to(wd)
            if tree.val_h is not None:
                ts.val_h = tree.val_h.to(wd)
            sp["ts"], sp["index"] = ts, sparse_index(tree)
        tree, index, reads = sp["ts"], sp["index"], sp["reads"]
        carry = att._tree_carry()  # the forward's carry (config or set_tree_carry), with this position's store
        if carry is not None:
            carry = dict(carry, store=self._carry, **{"pass": r})
        return tree_read_sparse(q, K, V, tree=tree, reads=reads, doc=self.doc, ds=self._ds, n_sinks=c["sinks"],
                                key_valid=None, top_k=c["top_k"], width=c["width"], variance=c["variance"],
                                summaries=c["summaries"], open_tokens=bool(c.get("open", True)),
                                dv_tok=self.cc[r][2], sum_len=c.get("sum_len", 0), q_offset=t, index=index,
                                scan=scan_on(tc, r), span=int(tc.get("span", 0)),
                                rerank=int(tc.get("rerank", 0) or 0), carry=carry)

    def _carried(self, r, att, hit, rank, same):
        """E42's trained carry for the query t on memory-loop pass r (`tree_read_sparse` `carried` with a pass index):
        what the pass reads among the tokens before its window. hit [B, n]: the tokens this pass opens; rank [B, n]
        their places in its opened list (best concepts first, a concept's members oldest first: the order of
        `open_from`'s list); same [B, n]: the query's document. The pass keeps its first `keep` opened tokens
        (`_position` empties the store at every position, as the forward empties it at every forward). "add": it
        reads its own and those of every earlier pass (each position once); "replace": passes below `upto` read their
        own, every later pass only the union of those passes' first `keep` (its own choice still decides which
        concepts leave the summaries). No carry: `hit`."""
        tc = att.tree
        n_keep = int(tc.get("carry", 0) or 0)
        if n_keep <= 0:
            return hit
        self._carry.setdefault(r, hit & same & (rank < n_keep))
        replace = tc.get("carry_mode", "add") == "replace"
        upto = int(tc.get("carry_upto", 2))
        earlier = [m for j, m in sorted(self._carry.items()) if j < (min(r, upto) if replace else r)]
        if not earlier:
            return hit
        cm = earlier[0]
        for m in earlier[1:]:
            cm = cm | m
        if replace:
            return hit if r < upto else cm
        return hit | cm

    # ------------------------------------------------------------------ the graph step
    def _static_read(self, t: int) -> bool:
        """Whether the reading layer's read of position t has a fixed-shape form a CUDA graph can hold
        (`_concept_read_static`): the concept read with the tree (E41 / E42) read densely (below `sparse_from`, or a
        tree the forward does not read top-down), without a plan, a probe's trace or tree_span; or its window-only
        read while no concept has closed. Every other read runs eagerly between the graphs."""
        if self.kind != "concept" or self.trace is not None:
            return False
        att = self.m.layers[self.gi].attn
        for r in range(self.passes):
            if self.cc[r] is None:
                continue
            tt = self.tt[r] if r < len(self.tt) else None
            if tt is None or tt[1] is not None:  # E37's read (no tree), or the tree reasoner's plan
                return False
            if self.ts[r] is not None and (t + 1 >= int(self.sparse_from) or int(att.tree.get("span", 0) or 0) > 0):
                return False                     # the top-down read (eager), or a dense read the decoder refuses
        return True

    def _n_ord(self) -> int:
        orders = tuple(int(o) for o in (self.cfg.ngram_orders or ()))
        return max(orders) if orders else 1

    def _graph_able(self, t: int) -> bool:
        """A position the graph step covers: CUDA rows, the base class's own local and reading-layer reads (a subclass
        that overrides them, as nn/agent_split.SplitDecoder, steps eagerly), no probe, no E40 depth mixes, and every
        local window full at t (fixed window shapes)."""
        if self._graph_off is not None or self.trace is not None:
            return False
        if not self.buf.is_cuda and self.graphs != "uncaptured":
            return False
        if self.m.depth_mix is not None or not self.ring_local:
            return False
        cls = type(self)
        for name in ("_attn", "_attn_static", "_window_read", "_window_read_static", "_read_out", "_body",
                     "_concept_read", "_concept_read_static"):
            if getattr(cls, name) is not getattr(IncrementalDecoder, name):
                return False
        if getattr(self, "_g_from", None) is None:
            wins = [int(b.attn.window) for b in self.m.layers if b.attn.pattern == "swa"]
            self._g_from = max(wins + [self._n_ord(), 1]) - 1
        return t >= self._g_from

    def _graph_ptrs(self, inline: bool) -> tuple:
        """The addresses a captured step reads and writes: a replaced tensor (a new row, a reorder, a restore) means a
        new capture."""
        ts = [self.buf, self.doc, self._dsf] + [self.K[k] for k in self.K] + [self.V[k] for k in self.V] \
            + [self.X[k] for k in self.X]
        if inline:
            ts += [self._sink, self._ar]
        return tuple(x.data_ptr() for x in ts)

    def _graph_step(self, t: int) -> Optional[torch.Tensor]:
        """Position t from CUDA graphs: the step body (`_body` with the position on the device) is captured once per
        state of the decoder and replayed per token, the reading layer's read with it when the read has a fixed-shape
        form (`_static_read`; a new capture after every block end, when the read's plans are rebuilt), else that read
        runs eagerly between the graphs. Returns position t's state [B, d], or None: this position runs eagerly."""
        if not self._graph_able(t):
            return None
        inline = self._static_read(t)
        n = 0
        if inline:
            blk = int(self.m.layers[self.gi].attn.concept["block"])
            n = min(self.S, (t // blk + 1) * blk)  # to the end of t's block, where the plans are rebuilt
        if self.graphs == "uncaptured":  # the graph step's body run eagerly (tests on the CPU, debugging)
            st = _Static(self.buf.device, n, inline)
            st.t.fill_(t)
            if inline:
                st.kv = self._read_buffers(n, self.m.layers[self.gi].attn)
            return self._drive(self._body(t, st), t)
        think = self.m._think_rounds() if getattr(self.m, "think_span", None) is not None else 1
        key = (self.B, self.S, think, inline, n, self._epoch if inline else -1, self._graph_ptrs(inline))
        gs = getattr(self, "_gs", None)
        # the read's fp32 copies follow the cache only through the graph's own steps: a position stepped another way
        # since (graphs switched off and on) means a new capture
        if gs is None or gs.key != key or (gs.st.kv and t != gs.next_t):
            h = self._graph_capture(t, key, inline, n)
            if h is not None or self._gs is None:
                return h
        return self._replay(t)

    def _replay(self, t: int) -> torch.Tensor:
        """Position t from the captured graphs (`_gs`): t written to the graphs' input, each graph replayed in turn,
        the eager reads between them."""
        gs = self._gs
        gs.st.t.fill_(t)
        for j, g in enumerate(gs.graphs):
            g.replay()
            if j < len(gs.reads):
                gs.a.copy_(self._read_out(*gs.reads[j], t=t))
        self._g_steps = getattr(self, "_g_steps", 0) + 1
        gs.next_t = t + 1
        return gs.h.clone()

    def _graph_capture(self, t: int, key: tuple, inline: bool, n: int) -> Optional[torch.Tensor]:
        """Capture the device-indexed body: one CUDA graph per stretch between two eager reads, all in one memory pool,
        on the device's side stream. The first capture on a device is preceded by the body run eagerly there (the
        warm-up a capture needs: lazy initialisations happen outside it), whose state is position t's; later captures
        skip it and position t is replayed (returns None). A capture that fails turns graphs off for this decoder
        (`_graph_off` says why) and position t runs eagerly."""
        self._gs = None
        caps = getattr(self, "_g_caps", 0) + 1
        self._g_caps = caps
        if caps > 4 and caps * 16 > getattr(self, "_g_steps", 0):  # beam search: a new state every step
            self._graph_off = "the decoder's state changed at almost every step (captured again each time)"
            return self._drive(self._body(t, None), t)
        dev = self.buf.device
        att = self.m.layers[self.gi].attn
        if inline:
            for r in range(self.passes):
                if self.cc[r] is not None:
                    self._static_consts(r, att)  # the read budget's checks, before the capture (they sync)
        st = _Static(dev, n, inline)
        st.t.fill_(t)
        if inline:
            st.kv = self._read_buffers(n, att)
        cur = torch.cuda.current_stream(dev)
        slot = dev.index if dev.index is not None else torch.cuda.current_device()
        side, warm = _GRAPH_SIDE.get(slot, (None, False))
        if side is None:
            side = torch.cuda.Stream(device=dev)
            _GRAPH_SIDE[slot] = (side, False)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            h = None if warm else self._drive(self._body(t, st), t)  # the warm-up: position t itself
            a = torch.empty(self.B, 1, self.cfg.hidden_size, dtype=att.wo.weight.dtype, device=dev)  # a read's output
            graphs, reads, out = [], [], None
            pool = torch.cuda.graph_pool_handle()
            body = self._body(t, st)
            self._carry = {}  # the trained carry's store: per position, filled by the reads in the graph
            try:
                while out is None:
                    g = torch.cuda.CUDAGraph()
                    g.capture_begin(pool=pool)
                    try:
                        req = body.send(a) if graphs else next(body)
                    except StopIteration as e:
                        out = e.value
                    except BaseException:
                        try:
                            g.capture_end()
                        except Exception:
                            pass
                        raise
                    g.capture_end()
                    graphs.append(g)
                    if out is None:
                        reads.append(req)
            except Exception as e:  # an operation a graph cannot hold: this decoder steps eagerly from here on
                self._graph_off = f"capture failed: {type(e).__name__}: {e}"
                graphs = None
        cur.wait_stream(side)
        self._carry = {}
        if graphs is None:
            return h if h is not None else self._drive(self._body(t, None), t)
        self._gs = SimpleNamespace(key=key, st=st, graphs=graphs, reads=reads, a=a, h=out, next_t=t + 1)
        _GRAPH_SIDE[slot] = (side, True)
        return h

    def _read_buffers(self, n: int, att) -> dict:
        """Per loop pass, the keys and values the read multiplies by, kept for a graph's block (`_concept_read_static`):
        the reading layer's keys and values 0 … n − 1 in fp32, then the summaries' (as `_concept_read` concatenates
        them per token: at 256k–1M tokens that conversion and copy were most of a step's memory traffic). Each step
        writes position t's (`_attn_static`). Not for the reasoner's token updates (values that change per block)."""
        out = {}
        for r in range(self.passes):
            built = self.cc[r]
            if built is not None and built[2] is not None:
                continue
            K, V = self.K[(self.gi, r)], self.V[(self.gi, r)]
            kk, vv = K[:, :n, 0].float(), V[:, :n, 0].float()
            if built is not None and att.concept["summaries"]:
                pre = self._plan(r)
                kk, vv = torch.cat([kk, pre["ks"]], 1), torch.cat([vv, pre["vs"]], 1)
            else:
                kk, vv = kk.clone(), vv.clone()
            out[r] = (kk, vv)
        return out

    def _sum_scale_at(self, st: _Static, c: dict, blk: int) -> Optional[torch.Tensor]:
        """`summary_log_scale` of the query t alone (the same elementwise numbers): [B] fp32, or None when off."""
        sum_len = int(c.get("sum_len", 0) or 0)
        if sum_len <= 0:
            return None
        n_train = max((sum_len - 1) // blk - 1, 1) * blk
        first = (self._ds.index_select(1, st.t)[:, 0] + blk - 1) // blk          # first block of t's document
        n = ((st.t // blk) - 1 - first).clamp_min(1) * blk
        return torch.where(n > n_train, math.log(n_train) - n.float().log(), torch.zeros_like(n, dtype=torch.float32))

    def _static_consts(self, r: int, att) -> dict:
        """What the graph step's read takes from a build and not from the query, made once per build (a new capture
        follows every build): `choose_chunk`'s checks of the row's read budget (`RowReads`, host syncs) - which rows
        choose by a node's own estimate, each level's follow-all flag and top count, whether some row's token budget is
        below top_k - and, per tree level, the parts of `node_logit` and of the choice that do not depend on the query
        (the same tensors choose_chunk computes per call). Builds the re-rank's member table too (kept on the index).
        Kept on the build's plan of the pass (`tp[r]`)."""
        pre = self._plan(r)
        got = pre.get("static")
        if got is not None:
            return got
        from nn.concept_tree import ALL, member_table

        tree, reads, tc, c = self.tt[r][0], pre["reads"], att.tree, att.concept
        C1, B = tree.n_concepts, self.B
        own = reads.descent
        if own is None:
            own = torch.full((B,), str(tc["route"]) != "lookahead", dtype=torch.bool, device=tree.key.device)

        def logit_parts(lo, hi):  # node_logit's parts that do not depend on the query, for entries lo … hi − 1
            n = tree.n[:, lo:hi]
            return {"key": tree.key[:, lo:hi].float(), "var": tree.var[:, lo:hi],
                    "nb": torch.where(n > 0, n.clamp_min(1.0).log(), torch.full_like(n, -math.inf))}

        levels = {1: logit_parts(0, C1)}
        for lv in range(2, tree.levels + 1):
            lo, hi = tree.span(lv)
            kf = reads.follow[:, lv]
            every = bool((kf == ALL).all())
            kmax = 0 if every else int(min(max(int(kf.max()), 1), hi - lo))
            lvc = logit_parts(lo, hi)
            lvc.update(every=every, kmax=kmax, frm=tree.frm[:, None, lo:hi], doc=tree.doc[:, None, lo:hi],
                       pfrm=tree.pfrm[:, None, lo:hi], pe=(tree.par[:, lo:hi] - C1).clamp_min(0)[:, None])
            if not every:
                lvc.update(pick=(kf.clamp(1, kmax) - 1)[:, None, None],
                           pos=None if bool((kf > 0).all()) else (kf > 0)[:, None, None],
                           all_=(kf == ALL)[:, None, None] if bool((kf == ALL).any()) else None)
            levels[lv] = lvc
        got = {"own": own, "look": bool((~own).any()), "desc": bool(own.any()), "levels": levels,
               "budget": bool((reads.cap < int(c["top_k"])).any()),
               "pe1": (tree.par[:, :C1] - C1).clamp_min(0)[:, None], "pfrm1": tree.pfrm[:, None, :C1],
               "close": tree.cidx.groups.g_close[:, None, :],
               "cap_ok": None if bool((reads.cap > 0).all()) else (reads.cap > 0)[:, None, None]}
        if bool(tc.get("scan")) and int(tc.get("rerank", 0) or 0) > 0:
            member_table(tree.cidx.groups)
        pre["static"] = got
        return got

    @staticmethod
    @torch.no_grad()
    def _choose_static(qc, qd, qp, tree, reads, k: dict, *, top_k: int, width: int, variance: bool,
                       open_tokens: bool, need_x: bool, scan: bool, rerank: int, kt: torch.Tensor):
        """`nn.concept_tree.choose_chunk` without host syncs and with fewer kernels: its checks of `reads` and the
        parts of its scores that do not depend on the query come from `k` (`_static_consts`, once per build), the
        query's own terms are made once per call instead of once per level, and operations that change nothing for
        this build (a mask that is all true, a switch no row takes) are left out. Every score is the same operations on
        the same numbers as choose_chunk's, so the choice is the same (tests/test_incremental_graphs.py holds the two
        to equal outputs). Returns (ids, off, Xc) as choose_chunk."""
        from nn.concept_tree import _lse_to_parents, member_best, member_table

        neg = float("-inf")
        B, ch = qd.shape
        cidx = tree.cidx
        gi = cidx.groups
        C1, L = tree.n_concepts, tree.levels
        own, look, desc, lvs = k["own"], k["look"], k["desc"], k["levels"]
        d = qc.shape[-1]
        qf = qc.float()
        qn = ((qf ** 2).sum(-1, keepdim=True) / (2 * d)) if variance else None

        def logit(p):  # node_logit(qc, tree, lo, hi, variance=variance) from its query-free parts
            lg = torch.einsum("bshd,bcd->bshc", qf, p["key"]) / math.sqrt(d)
            lg = lg + p["nb"][:, None, None]
            if variance:
                lg = lg + qn * p["var"][:, None, None]
            return lg

        sc1 = logit(lvs[1]).amax(2)                                                          # [B, ch, C1]
        par_ok, Xc = None, None
        if need_x:
            up, prev = {}, sc1
            for lv in range(2, L + 1):
                lo, hi = tree.span(lv)
                if look:
                    plo_, phi_ = tree.span(lv - 1)
                    prev = _lse_to_parents(prev, tree.par[:, plo_:phi_], tree.pfrm[:, plo_:phi_], lo, hi - lo)
                    up[lv] = prev
                if desc:
                    mine = logit(lvs[lv]).amax(2)
                    up[lv] = torch.where(own[:, None, None], mine, up[lv]) if look else mine
            Xc = torch.zeros(B, ch, tree.n_entries - C1, dtype=torch.bool, device=qc.device)
            qd_ok = qd[..., None] >= 0
            for lv in range(L, 1, -1):
                lo, hi = tree.span(lv)
                p = lvs[lv]
                avail = (p["frm"] <= qp[None, :, None]) & (p["doc"] == qd[..., None]) & qd_ok
                if lv < L:
                    root = p["pfrm"] > qp[None, :, None]
                    cand = avail & (root | Xc.gather(2, p["pe"].expand(B, ch, hi - lo)))
                else:
                    cand = avail
                if p["every"]:
                    sel = cand
                else:
                    sc = torch.where(cand & torch.isfinite(up[lv]), up[lv], torch.full_like(up[lv], -math.inf))
                    top = sc.topk(p["kmax"], dim=-1).values                              # [B, ch, kmax]
                    thr = top.gather(2, p["pick"].expand(B, ch, 1))
                    sel = cand & (sc >= thr) & torch.isfinite(sc)
                    if p["pos"] is not None:
                        sel = sel & p["pos"]
                    if p["all_"] is not None:
                        sel = torch.where(p["all_"], cand, sel)
                Xc[:, :, lo - C1:hi - C1] = sel
            par_ok = (k["pfrm1"] > qp[None, :, None]) | Xc.gather(2, k["pe1"].expand(B, ch, C1))
        if not open_tokens:
            return None, None, Xc
        visible = (k["close"] <= qp[None, :, None]) & torch.isfinite(sc1)
        if par_ok is not None and not scan:
            visible = visible & par_ok
        if k["cap_ok"] is not None:
            visible = visible & k["cap_ok"]
        score = torch.nan_to_num(sc1, neginf=-1e30)
        if rerank > 0 and scan:
            top = score.masked_fill(~visible, neg).topk(min(max(int(width), int(rerank)), C1), dim=-1)
            best = member_best(qc, kt, member_table(gi), top.indices, top.values > neg, gi.doc_start[:, qp],
                               (qp - cidx.block)[None])
            score = torch.full_like(score, -1e30).scatter_(2, top.indices, torch.nan_to_num(best, neginf=-1e30))
            visible = visible & (score > -1e29)
        ids, off = choose(score, visible, gi, qp, m=width, cap=top_k, raw_window=cidx.block)
        if k["budget"]:  # a row's smaller budget: groups that start past it stay closed
            off = torch.where(off.long() < reads.cap[:, None, None], off, torch.full_like(off, top_k))
        return ids, off, Xc

    def _concept_read_static(self, q, K, V, r, att, st: _Static):
        """`_concept_read` (the dense per-token read with the tree's top-down choice) with every index from st.t and
        the choice's checks of the read budget made once per build (`_choose_static`), so the read is a fixed sequence
        of kernels: the same operations on the same numbers as `_concept_read` (keys to the end of t's block, st.n,
        those after t masked), so the same result. What depends only on the position (its masks over the keys, the
        summaries' length scale) is made once for all loop passes."""
        c = att.concept
        blk, cap = int(c["block"]), int(c["top_k"])
        B, _, h, d = q.shape
        n, t1 = st.n, st.t
        doc = self.doc[:, :n]
        doc_t = st.doc_t(self.doc)[:, 0]                                                    # [B]

        def position():  # the same for every loop pass of this position
            jpos = self._ar[:n]
            own_lo = (t1 // blk) * blk                                                      # [1]
            return {"jpos": jpos, "own_lo": own_lo,
                    "keep": (jpos >= own_lo - blk)[None] | self._sink[:, :n],
                    "old": (jpos <= t1 - blk)[None],
                    "same": doc == doc_t[:, None],
                    "mask": (doc == doc_t[:, None]) & (doc_t >= 0)[:, None] & (jpos <= t1)[None],
                    "tdoc": (doc_t >= 0)[:, None],
                    "lr": self._sum_scale_at(st, c, blk)}

        ps = st._get(("concept_read", n), position)
        jpos, keep, vt = ps["jpos"], ps["keep"], V[:, :n]
        sbias = ks = vs = wide_h = None
        built = self.cc[r]
        if built is not None:  # the tree's read (`_static_read`)
            from nn.concept_tree import scan_on

            cidx, _, dv_tok = built
            pre, tree, tc = self._plan(r), self.tt[r][0], att.tree
            G, C1 = cidx.groups.n_groups, tree.n_concepts
            ids, off, Xc = self._choose_static(
                q, doc_t[:, None], t1, tree, pre["reads"], self._static_consts(r, att), top_k=cap,
                width=int(c["width"]), variance=bool(c["variance"]), open_tokens=bool(c.get("open", True)),
                need_x=not pre["flat"], scan=scan_on(tc, r), rerank=int(tc.get("rerank", 0) or 0),
                kt=K[:, :n, 0])
            row = torch.full((B, G), cap, dtype=torch.int32, device=q.device)              # the table's row of t
            if ids is not None:
                row.scatter_(1, ids[:, 0], off[:, 0].to(torch.int32))
                rank = row.gather(1, pre["g"][:, :n]) + pre["ord"][:, :n]                  # place in t's opened list
                hit = pre["member"][:, :n] & (rank < cap) & ps["old"]
                if self.ts[r] is not None:  # the carry is the top-down read's (as `_concept_read`)
                    hit = self._carried(r, att, hit, rank, ps["same"])
                keep = keep | hit
            if dv_tok is not None:
                vt = torch.where((jpos < ps["own_lo"])[None, :, None, None], vt + dv_tok[:, :n].to(vt.dtype), vt)
            if c["summaries"]:
                vis = (t1 >= pre["frm"]) & (pre["doc"] == doc_t[:, None]) & ps["tdoc"]
                gone = row[:, :C1] < cap                                                   # opened
                if Xc is not None:
                    gone = torch.cat([gone, Xc[:, 0]], 1)                                  # followed
                    vis = vis & ((t1 < pre["pfrm"]) | Xc[:, 0].gather(1, pre["pe"]))
                vis = vis & ~gone
                qn2 = (q.float() ** 2).sum(-1)[:, 0] / d                                    # [B, h]
                sb = pre["n_bias"][:, None, :] + qn2[..., None] * pre["vhalf"][:, None, :]  # [B, h, hi]
                if ps["lr"] is not None:
                    sb = sb + ps["lr"][:, None, None]
                sbias = sb.masked_fill(~vis[:, None, :], float("-inf"))
                ks, vs, wide_h = pre["ks"], pre["vs"], pre["wide"]
        mask = keep & ps["mask"]                                                            # [B, n]
        kv = st.kv.get(r)
        if kv is not None:  # kept for the block, position t written this step: the same numbers as below
            kk, vv = kv
        else:
            kk, vv = K[:, :n, 0].float(), vt[:, :, 0].float()                              # one key head
            if sbias is not None:
                kk = torch.cat([kk, ks], 1)
                vv = torch.cat([vv, vs], 1)
        bias = torch.zeros(B, n, device=q.device).masked_fill(~mask, float("-inf"))[:, None].expand(B, h, n)
        if sbias is not None:
            bias = torch.cat([bias, sbias], -1)
        lg = torch.einsum("bhd,bkd->bhk", q[:, 0].float(), kk) / math.sqrt(d) + bias
        w = torch.softmax(lg, -1)
        o = torch.einsum("bhk,bkd->bhd", w, vv)
        if sbias is not None and wide_h is not None:  # E41 wide summaries: a slice per head
            o = o + torch.einsum("bhc,bchd->bhd", w[..., n:], wide_h)
        return o[:, None].to(q.dtype)

    def _living_read(self, q, K, V, r, t, att):
        """E39 (nn.living_concepts.living_read_stream, the full forward's reference read) for the query t, with the
        grouping of the written row and this pass's statistics. fp32 inside."""
        from nn.living_concepts import living_read_stream

        c = att.living
        lidx = self.lidx
        return living_read_stream(q, K, V, lidx=lidx, st=self.lst[r] if lidx is not None else None, doc=self.doc,
                                  ds=self._ds, n_sinks=int(c["sinks"]), key_valid=None, top_k=int(c["top_k"]),
                                  width=int(c["width"]), keep=int(c["keep"]), stride=int(c["stride"]),
                                  summaries=bool(c["summaries"]), variance=bool(c["variance"]),
                                  search=str(c["search"]), score=str(c["score"]), sum_len=int(c["sum_len"]),
                                  q_offset=t)

    def _notes_read(self, q, K, V, r, t):
        """E33p (`_attend_open` with the closed rule) for the query t: one softmax over its document's raw window, the
        raw tokens of the notes it opens (nn.exact_read.note_open_table: its k best visible notes holding a member
        older than the window, oldest members first, up to cap tokens) and every note of its document whose page
        closed at or before t (keys: the tied keys of this pass, values: the writer's). fp32."""
        st = self.nt
        ni = st.ni
        Kn = st.K
        for w in st.dirty:  # pages holding t − 1 or t: tied keys with this pass's latest keys there
            st.kappa[r][:, w * Kn:(w + 1) * Kn] = tied_note_keys(st.assign[:, w:w + 1], K,
                                                                 ni.page_tok[w:w + 1]).to(st.kappa[r].dtype)
        B, _, h, dh = q.shape
        g = K.shape[2]
        n = t + 1
        jpos = torch.arange(n, device=q.device)
        doc_t = self.doc[:, t]
        same = (self.doc[:, :n] == doc_t[:, None]) & (doc_t >= 0)[:, None]                 # one side per row
        raw = same & ((t - jpos) < st.rw)[None]
        kap = st.kappa[r]                                                                   # [B, C, g, dh]
        vis = ((st.slot_doc >= 0) & (st.slot_close >= 0) & (st.slot_doc == doc_t[:, None]) & (doc_t >= 0)[:, None]
               & (st.slot_close <= t))                                                      # [B, C]
        qf = q[:, 0].float()                                                                # [B, h, dh]
        rep = h // g
        if st.open:
            gi = ni.groups
            G, cap = gi.n_groups, int(ni.cap)
            kb = kap[:, :, 0].float()
            if ni.score == "max_cos":
                s_note = torch.einsum("bhd,bcd->bhc", F.normalize(qf, dim=-1), F.normalize(kb, dim=-1)).amax(1)
            else:
                lg = torch.einsum("bhd,bcd->bhc", qf, kb) * dh ** -0.5
                p = torch.softmax(lg.masked_fill(~vis[:, None], float("-inf")), dim=-1)
                s_note = torch.nan_to_num(p, nan=0.0).sum(1)                                # [B, C]
            cand = vis & (gi.g_minpos <= t - st.rw)
            ids, off = choose(s_note[:, None], cand[:, None], gi, torch.tensor([t], device=q.device), m=int(ni.k),
                              cap=cap, raw_window=st.rw)
            row = torch.full((B, G), cap, dtype=torch.int32, device=q.device)
            row.scatter_(1, ids[:, 0], off[:, 0].to(torch.int32))
            hit = torch.zeros(B, n, dtype=torch.bool, device=q.device)
            for li in range(int(gi.codes.shape[0])):  # overlapping pages: a token is a member once per layer
                c = gi.codes[li, :, :n].long()
                gg = torch.div(c, ORD_MOD, rounding_mode="floor")
                hit |= (c >= 0) & (row.gather(1, gg.clamp(0, G - 1)) + (c - gg * ORD_MOD) < cap)
            raw = raw | (hit & same & ((t - jpos) >= st.rw)[None])
        kk = torch.cat([K[:, :n], kap.to(K.dtype)], 1).float().repeat_interleave(rep, dim=2)  # [B, n + C, h, dh]
        vv = torch.cat([V[:, :n], st.v_bar.to(V.dtype)], 1).float().repeat_interleave(rep, dim=2)
        ok = torch.cat([raw, vis], 1)
        lg = torch.einsum("bhd,bkhd->bhk", qf, kk) * dh ** -0.5
        lg = lg.masked_fill(~ok[:, None], float("-inf"))
        o = torch.einsum("bhk,bkhd->bhd", torch.softmax(lg, -1), vv)
        return o[:, None].to(q.dtype)

    def _catalogue_read(self, q, K, V, r, t):
        st = self.cat
        opened = None
        if st.open:
            opened = note_open_table(q, st.kappa[r], st.ni, doc=st.doc, slot_close=st.slot_close,
                                     slot_doc=st.slot_doc, raw_window=st.rw, impl="list", q_offset=t,
                                     members=st.members)
        return attend_list(q, K, V, opened=opened, raw_window=st.rw, tag=st.tag, key_valid=None, extra_k=st.ek,
                           extra_v=st.ev, q_offset=t)

    # ------------------------------------------------------------------ greedy decoding
    def _decode(self, h: torch.Tensor, new: int, eos: int,
                check: Optional[Callable[[torch.Tensor, int, torch.Tensor], torch.Tensor]] = None) -> int:
        """Greedy steps from the current position (`h`: the hidden state of the position before it). Writes the
        answer into the row and returns the position after its last token."""
        cfg = self.cfg
        W = self.m.lm_head.weight
        out = self.buf
        B = out.shape[0]
        done = torch.zeros(B, dtype=torch.bool, device=out.device)
        t = int(self.t)
        for it in range(int(new)):
            if it:
                h = self.step(out[:, t - 1])
            logits = F.linear(h, W).float()
            if cfg.logit_softcap:
                logits = cfg.logit_softcap * torch.tanh(logits / cfg.logit_softcap)
            nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, eos), nxt)
            out[:, t] = nxt
            t += 1
            done |= nxt == eos
            if check is not None:
                done = check(out, t, done)
            if bool(done.all()):
                break
        return t

    @torch.no_grad()
    def greedy(self, buf: torch.Tensor, doc: torch.Tensor, L0: int, new: int, *, eos: int,
               check: Optional[Callable[[torch.Tensor, int, torch.Tensor], torch.Tensor]] = None) -> torch.Tensor:
        """The uncached harness loop with a cache: buf / doc [B, Lb] as `_model_generate` builds them (prompt in
        [0, L0), eos and document −1 after). `check(buf, t, done)` → done, after each written token (stop strings).
        Returns buf[:, :t] with the answer written, eos after a row's first eos."""
        limit = self.max_new_tokens()
        if limit is not None and new > limit:
            _refuse(f"answers longer than {limit} tokens for this read")
        h = self.prefill(buf, doc, L0)
        t = self._decode(h, new, eos, check)
        return self.buf[:, :t]

    # ------------------------------------------------------------------ beam search
    @torch.no_grad()
    def reorder(self, rows: torch.Tensor) -> None:
        """Keep the batch rows `rows` [B'] (repeats allowed): 🤗 beam search's cache reorder after each step
        (nn/perceiver_ar_hub.py, 2026-11-18). The cached keys and values, the reading layer's inputs, the row and its
        document ids are gathered; what the reading layer derives from many keys (LSA's buckets, the concepts and the
        reasoner's updates) is rebuilt from the gathered cache, as `step` rebuilds it at a block end. The closed blocks
        are the same as before, and the open block is read through its raw window until `step` rebuilds it at its end,
        so the next steps write what a decoding of the gathered rows would. The catalogue and notes reads keep
        notebooks per row that are not rebuilt here: refused."""
        if self.kind in ("catalogue", "notes"):
            _refuse("reordering the rows of a notebook read (catalogue / notes)")
        rows = rows.to(device=self.buf.device, dtype=torch.long)

        def pick(x: torch.Tensor) -> torch.Tensor:
            return x.index_select(0, rows)

        self.buf, self.doc, self._ds0, self._dsf = pick(self.buf), pick(self.doc), pick(self._ds0), pick(self._dsf)
        for store in (self.K, self.V, self.X):
            for key in list(store):
                store[key] = pick(store[key])
        self._ds_cols = {j: pick(col) for j, col in self._ds_cols.items()}
        self.B = int(rows.numel())
        if self.kind == "lsa":
            self._build_lsa()
        elif self.kind == "concept":
            self._build_concepts()
        elif self.kind == "living":
            self._build_living()

    # ------------------------------------------------------------------ read once, answer many
    _SHARED = ("m", "cfg", "kind", "gi")
    _UNSAVED = ("_gs", "_side")  # CUDA graphs of the current state (`_graph_step`): never copied, made again

    def snapshot(self) -> dict:
        """A copy of everything a step changes: the cached keys and values, the row, the reading layer's indexes.
        Taken after `prefill` over a document it is that document's cache; `restore` (or `ask`) starts from it."""
        return _clone_state({k: v for k, v in self.__dict__.items()
                             if k not in self._SHARED and k not in self._UNSAVED})

    def restore(self, snap: dict) -> None:
        """Back to a snapshot (copied again, so the snapshot can be restored any number of times)."""
        for k in [k for k in self.__dict__ if k not in self._SHARED]:
            del self.__dict__[k]
        self.__dict__.update(_clone_state(snap))

    @torch.no_grad()
    def feed(self, tokens: torch.Tensor) -> torch.Tensor:
        """Write `tokens` [B, n] (or [n], the same for every row) at the next positions, one step each, and return
        the final-norm hidden state of the last one [B, d]: the question after a cached document."""
        if tokens.dim() == 1:
            tokens = tokens[None].expand(self.B, -1)
        if tokens.shape[1] == 0:
            raise ValueError("feed needs at least one token")
        tokens = tokens.to(self.buf.device)
        h = None
        for j in range(tokens.shape[1]):
            h = self.step(tokens[:, j])
        return h

    @torch.no_grad()
    def ask(self, snap: dict, question: torch.Tensor, new: int, *, eos: int,
            check: Optional[Callable[[torch.Tensor, int, torch.Tensor], torch.Tensor]] = None,
            window: Optional[int] = None) -> torch.Tensor:
        """One question from a document's cache: restore `snap` (taken after `prefill`; a `mark` is rolled back to
        instead), write the question, decode up to `new` tokens. Returns the answer tokens [B, ≤ new]. The prefilled
        row needs free slots for both: L0 + len(question) + new ≤ its length. `window` (an overlap in tokens): the
        question is written in one forward (`feed_window`) instead of one step per token."""
        n = int(question.shape[-1])
        limit = self.max_new_tokens()
        if limit is not None and n + int(new) > limit:
            _refuse(f"question + answer longer than {limit} tokens for this read")
        self.rollback(snap) if snap.get("_light") else self.restore(snap)
        if self.t + n + int(new) > self.S:
            raise ValueError(f"the row has {self.S - self.t} free slots; the question and answer need {n + int(new)}")
        h = self.feed(question) if window is None else self.feed_window(question, overlap=int(window))
        t0 = int(self.t)
        t = self._decode(h, new, eos, check)
        return self.buf[:, t0:t].clone()

    def _logits(self, h: torch.Tensor) -> torch.Tensor:
        """Next-token logits [B, V] from a final-norm hidden state [B, d], as `_decode` computes them."""
        logits = F.linear(h, self.m.lm_head.weight).float()
        cap = self.cfg.logit_softcap
        return cap * torch.tanh(logits / cap) if cap else logits

    @torch.no_grad()
    def score_continuations(self, h: torch.Tensor, continuations) -> tuple:
        """After one read: the log-probability of each of several continuations of the current position, what an
        evaluation harness's log-likelihood requests ask of one context (multiple choice with long options, several
        candidate answers on one document). `h`: the hidden state of the position before the current one, as
        `prefill`, `feed` or `feed_window` returned it; `continuations`: token rows [n] (the same for every batch
        row) or [B, n], n ≥ 1, of any lengths. Each is written a step per token from a mark (a snapshot where the
        read has no mark) and the row is rolled back, so the decoder is left at the position it was at and the
        document is read once for all of them. A continuation of n tokens costs n − 1 steps: its first token is
        scored from `h`, and its last one is never written. Returns (logp [k, B]: summed natural-log probabilities;
        greedy [k, B]: whether every token was the model's first choice)."""
        conts = []
        for c in continuations:
            c = torch.as_tensor(c, dtype=torch.long, device=self.buf.device)
            c = c[None].expand(self.B, -1) if c.dim() == 1 else c
            if c.dim() != 2 or c.shape[0] != self.B or c.shape[1] == 0:
                raise ValueError("a continuation is [n] or [B, n] token ids, n ≥ 1")
            conts.append(c)
        if not conts:
            raise ValueError("score_continuations needs at least one continuation")
        steps = max(c.shape[1] for c in conts) - 1
        limit = self.max_new_tokens()
        if limit is not None and steps > limit:
            _refuse(f"continuations longer than {limit + 1} tokens for this read")
        if self.t + steps > self.S:
            raise ValueError(f"the row has {self.S - self.t} free slots; the longest continuation needs {steps}")
        light = self.kind == "concept" and not self.X
        here = (self.mark() if light else self.snapshot()) if steps else None
        first = torch.log_softmax(self._logits(h), -1)
        first_top = first.argmax(-1)
        logp, greedy = [], []
        for c in conts:
            lp = first.gather(1, c[:, :1]).squeeze(1)
            gr = first_top == c[:, 0]
            for j in range(1, c.shape[1]):
                nxt = torch.log_softmax(self._logits(self.step(c[:, j - 1])), -1)
                lp = lp + nxt.gather(1, c[:, j:j + 1]).squeeze(1)
                gr = gr & (nxt.argmax(-1) == c[:, j])
            if c.shape[1] > 1:
                self.rollback(here) if light else self.restore(here)
            logp.append(lp)
            greedy.append(gr)
        return torch.stack(logp), torch.stack(greedy)

    # ------------------------------------------------------------------ long sessions (2026-12-22)
    def _rings(self) -> dict:
        """Local layers' ring sizes by layer (0: a cache of every position, as the reading layer's)."""
        return {b.attn.layer_idx: self._ring_size(b.attn) for b in self.m.layers}

    def mark(self) -> dict:
        """A snapshot that does not copy the document: what `rollback` needs to return to this position after
        questions and answers were written behind it. The steps only append to the reading layer's keys and values
        (a position is written before it is read, and the positions after the current one are never read), and a
        block end replaces the indexes instead of changing them; so the mark keeps the local layers' rings (small:
        their windows), the free slots of the row and references to the indexes. `snapshot` doubles the memory of a
        read document (20 GB at 10M tokens); a mark of the same document is a few megabytes. The concept read only,
        without a reasoner; one row state at a time (the mark belongs to this decoder's current row)."""
        if self.kind != "concept" or self.X:
            _refuse("a mark is the concept read's, without a reasoner (use snapshot)")
        rings = self._rings()
        t = int(self.t)
        return {"_light": True, "row": self.K[(self.gi, 0)], "t": t, "L0": int(self.L0),
                "tail": (self.buf[:, t:].clone(), self.doc[:, t:].clone()),
                "rings": {k: (self.K[k].clone(), self.V[k].clone()) for k in self.K if rings.get(k[0], 0)},
                "ds0": self._ds0, "ds_cols": dict(self._ds_cols), "labels_ok": int(self._labels_ok),
                "lists": {n: list(getattr(self, n)) for n in ("cc", "tt", "ts", "tp", "_tp_src")}}

    def rollback(self, mark: dict) -> None:
        """Back to a `mark` of this row (any number of times)."""
        if not mark.get("_light") or mark["row"] is not self.K.get((self.gi, 0)):
            raise ValueError("rollback needs a mark of this decoder's current row")
        t = int(mark["t"])
        self.t, self.L0 = t, int(mark["L0"])
        self.buf[:, t:], self.doc[:, t:] = mark["tail"][0], mark["tail"][1]
        for k, (kk, vv) in mark["rings"].items():
            self.K[k].copy_(kk)
            self.V[k].copy_(vv)
        self._ds0, self._ds_cols = mark["ds0"], dict(mark["ds_cols"])
        for n, v in mark["lists"].items():
            setattr(self, n, list(v))
        self._labels_ok = int(mark["labels_ok"])
        self._row_of = (None, None)  # `_row_state`: the document starts and sinks of the row as it is again
        self._epoch += 1
        self._gs = None

    @torch.no_grad()
    def grow(self, room: int) -> bool:
        """At least `room` free slots after the current position: the row and the reading layer's keys and values
        are copied to longer buffers (one tensor at a time, so the peak is one buffer above the state) and the
        indexes rebuilt from the kept grouping, instead of reading the document again when a session outgrows the
        slots its prefill left. Marks of the shorter row no longer apply. Returns whether the row changed."""
        if self.kind != "concept" or self.X:
            _refuse("growing a row is the concept read's, without a reasoner")
        need = int(self.t) + int(room)
        if need <= self.S:
            return False
        mult = max(256, int(self.cfg.attn_pad_multiple))
        S, old = -(-need // mult) * mult, int(self.S)
        rings_old = self._rings()
        blk = int(self.m.layers[self.gi].attn.concept["block"])
        ok = min(int(self._labels_ok), int(self.t) // blk)
        known = ({r: self.cc[r][0].labels[:, :ok].to(torch.int8 if int(self.cc[r][0].per_block) < 128
                                                     else torch.int16)
                  for r in range(self.passes) if self.cc[r] is not None}, ok * blk)
        self.cc = self.tt = self.ts = self.tp = None  # the old indexes go before the longer buffers come
        self.buf = F.pad(self.buf, (0, S - old), value=int(self.buf[0, -1]) if old > self.t else 0)
        self.doc = F.pad(self.doc, (0, S - old), value=-1)
        self.S = S
        rings = self._rings()
        for store in (self.K, self.V):
            for key in list(store):
                x = store[key]
                size = rings.get(key[0], 0) or S
                if rings_old.get(key[0], 0) and size == x.shape[1]:
                    continue  # a local layer's ring of its whole window: unchanged
                # the reading layer's cache, or the ring of a row shorter than a local window (slot j = j there)
                y = x.new_zeros((x.shape[0], size) + tuple(x.shape[2:]))
                y[:, :x.shape[1]] = x
                store[key] = y
                del x, y
        self._ds0 = doc_starts(self.doc)  # the written slots are document 0: the starts the steps wrote
        self._ds_cols = {}
        self._dsf = self._ds0.clone()
        self._row_of = (None, None)
        self._gs = None
        self._build_concepts(known=known)
        return True

    @torch.no_grad()
    def feed_window(self, tokens: torch.Tensor, *, overlap: int = 8192) -> torch.Tensor:
        """Write `tokens` [B, n] (or [n]) at the next positions in one forward, and return the final-norm hidden
        state of the last one [B, d]: the streamed read's next window (`_prefill_streamed`), started at the current
        position. The local layers see the `overlap` tokens before it as left context, the reading layer reads the
        whole row so far through its kept keys and values, and the new positions' keys join them; afterwards the
        row is as a streamed prefill whose last window began here would leave it (the same numbers when the
        current position is a window start of that read; tests/test_long_session.py), so a 2,000-token question
        after a long document costs one forward instead of 2,000 steps. Against `feed` (a step per token, each
        with every earlier position's exact cache) the states differ as the streamed read differs from a single
        forward: the local layers' reach beyond the overlap. Models the streamed read takes (`stream_refusal`)."""
        why = self.stream_refusal()
        if why is not None:
            _refuse(why)
        if tokens.dim() == 1:
            tokens = tokens[None].expand(self.B, -1)
        n = int(tokens.shape[1])
        if n == 0:
            raise ValueError("feed_window needs at least one token")
        m, cfg, gi = self.m, self.cfg, self.gi
        att = m.layers[gi].attn
        blk = int(att.concept["block"])
        t0, t1 = int(self.t), int(self.t) + n
        if t1 > self.S:
            raise RuntimeError(f"the row has {self.S - t0} free slots, the window needs {n}")
        if self.X:
            _refuse("feed_window with a reasoner's states")
        lo = max(0, t0 - max(0, int(overlap)))
        rings = self._rings()
        if any(r and max(0, t1 - r) < lo for r in rings.values()):
            _refuse(f"a local window ({max(rings.values())}) longer than the {t1 - lo} tokens read (raise the overlap)")
        self.buf[:, t0:t1] = tokens.to(self.buf.device)
        self.doc[:, t0:t1] = 0  # as the steps: every written slot after the prompt is document 0
        ds0 = doc_starts(self.doc)
        calls: list = []

        def hook(mod, args, kwargs):  # each local layer's keys and values of its last window (as `_prefill_streamed`)
            ring = rings[mod.layer_idx]
            if not ring:
                return
            j0 = max(0, t1 - ring)
            sl = slice(j0 - lo, t1 - lo)
            x, xkv, ids = args[0], kwargs.get("x_kv"), kwargs.get("ids")
            k_raw, v = mod.kv_raw((x if xkv is None else xkv[0])[:, sl], None if ids is None else ids[:, sl],
                                  xv=None if xkv is None else xkv[1][:, sl])
            k = mod.k_norm(k_raw)
            if mod.use_rope:
                pos = torch.arange(j0, t1, device=k.device)[None] - ds0[:, j0:t1]
                cos, sin = rope_cos_sin(pos, cfg.head_dim, cfg.rope_theta, kwargs["cos"].dtype)
                k = apply_rope(k, cos, sin)
            calls.append((mod.layer_idx, k, v, j0))

        no_carry = not att.tree.get("sparse") and getattr(att, "tree_carry_store", None) is not None
        carry_store = att.tree_carry_store if no_carry else None
        if no_carry:
            att.tree_carry_store = None
        ok = min(int(self._labels_ok), t0 // blk)
        labels = {}
        if att.tree.get("stream_reuse", True) and ok > 0:
            labels = {r: self.cc[r][0].labels[:, :ok].to(torch.int8 if int(att.concept["per_block"]) < 128
                                                         else torch.int16)
                      for r in range(self.passes) if self.cc[r] is not None and self.cc[r][0].labels.shape[1] >= ok}
        att.stream = {"overlap": t0 - lo, "pass": 0, "doc": self.doc[:, :t0], "len": t0, "doc_new": None,
                      "mem": [(self.K[(gi, r)][:, :t0], self.V[(gi, r)][:, :t0]) for r in range(self.passes)],
                      "labels": labels}
        if t0 == 0:
            att.stream.update(mem=[], doc=None)
        handles = [b_.attn.register_forward_pre_hook(hook, with_kwargs=True) for b_ in m.layers]
        try:
            h = m.hidden_states(self.buf[:, lo:t1], doc_ids=self.doc[:, lo:t1])
            st = att.stream
        finally:
            for hd in handles:
                hd.remove()
            att.stream = None
            if no_carry:
                att.tree_carry_store = carry_store
        if len(st["mem"]) != self.passes:
            raise RuntimeError("feed_window: the reading layer ran a different number of passes than the prefill")
        for r, (km, vm) in enumerate(st["mem"]):
            self.K[(gi, r)][:, t0:t1] = km[:, t0:t1]
            self.V[(gi, r)][:, t0:t1] = vm[:, t0:t1]
        seen: dict = {}
        for li, k, v, j0 in calls:
            r = seen.get(li, 0)
            seen[li] = r + 1
            slot = torch.arange(j0, t1, device=k.device) % rings[li]
            self.K[(li, r)].index_copy_(1, slot, k.to(self.K[(li, r)].dtype))
            self.V[(li, r)].index_copy_(1, slot, v.to(self.V[(li, r)].dtype))
        known = (dict(st.get("labels") or {}), t1)
        self.L0 = self.t = t1  # the row is a prompt up to here: its document starts are the row's own
        self._ds0, self._ds_cols = ds0, {}
        self._dsf = ds0.clone()
        self._row_of = (None, None)
        self._gs = None
        self._build_concepts(known=known)
        return h[:, t1 - 1 - lo]

    def window_states(self, tokens: torch.Tensor, *, overlap: int = 8192, grad: bool = False) -> torch.Tensor:
        """The final-norm states [B, n, d] of `tokens` [B, n] (or [n]) written at the current position in one
        forward, as `feed_window` computes them, without writing them: the row, its keys and values and its indexes
        stay as they were, so every question window of a training step reads the same kept memory (E42c,
        2026-12-30). `grad`: the forward keeps a gradient, the reading layer's window read included
        (`stream["grad"]`); the kept memory is a constant. The model's mode, autocast and gradient checkpointing
        (`checkpoint_in_eval` in eval mode) are the caller's."""
        why = self.stream_refusal()
        if why is not None:
            _refuse(why)
        if tokens.dim() == 1:
            tokens = tokens[None].expand(self.B, -1)
        n = int(tokens.shape[1])
        if n == 0:
            raise ValueError("window_states needs at least one token")
        if self.X:
            _refuse("window_states with a reasoner's states")
        m, gi = self.m, self.gi
        att = m.layers[gi].attn
        blk = int(att.concept["block"])
        t0 = int(self.t)
        lo = max(0, t0 - max(0, int(overlap)))
        rings = self._rings()
        if any(r and max(0, t0 + n - r) < lo for r in rings.values()):
            _refuse(f"a local window ({max(rings.values())}) longer than the {t0 + n - lo} tokens read (raise the "
                    "overlap)")
        tokens = tokens.to(self.buf.device)
        ids = torch.cat([self.buf[:, lo:t0], tokens.to(self.buf.dtype)], 1)
        doc = torch.cat([self.doc[:, lo:t0], torch.zeros_like(tokens, dtype=self.doc.dtype)], 1)  # as the steps
        no_carry = not att.tree.get("sparse") and getattr(att, "tree_carry_store", None) is not None
        carry_store = att.tree_carry_store if no_carry else None
        if no_carry:
            att.tree_carry_store = None
        ok = min(int(self._labels_ok), t0 // blk)
        labels = {}
        if att.tree.get("stream_reuse", True) and ok > 0:
            labels = {r: self.cc[r][0].labels[:, :ok].to(torch.int8 if int(att.concept["per_block"]) < 128
                                                         else torch.int16)
                      for r in range(self.passes) if self.cc[r] is not None and self.cc[r][0].labels.shape[1] >= ok}
        att.stream = {"overlap": t0 - lo, "pass": 0, "doc": self.doc[:, :t0], "len": t0, "doc_new": None,
                      "mem": [(self.K[(gi, r)][:, :t0], self.V[(gi, r)][:, :t0]) for r in range(self.passes)],
                      "labels": labels, "grad": bool(grad)}
        if t0 == 0:
            att.stream.update(mem=[], doc=None)
        try:
            with torch.set_grad_enabled(bool(grad)):
                h = m.hidden_states(ids, doc_ids=doc)
            passes = len(att.stream["mem"])
        finally:
            att.stream = None
            if no_carry:
                att.tree_carry_store = carry_store
        if passes != self.passes:
            raise RuntimeError("window_states: the reading layer ran a different number of passes than the prefill")
        return h[:, t0 - lo:]

    def save_session(self, path: str) -> None:
        """The read row on disk: tensors, numbers and strings only (`torch.load(..., weights_only=True)` reads it).
        Kept: the tokens, the reading layer's keys and values of the written positions (one pair per loop pass:
        most of the file), the local layers' rings, and each pass's grouping of the closed blocks (one int8 a
        token), so `load_session` rebuilds the indexes without grouping the document again. The concept read
        without a reasoner."""
        if self.kind != "concept" or self.X:
            _refuse("a session file is the concept read's, without a reasoner")
        rings, t, gi = self._rings(), int(self.t), self.gi
        ok = int(self._labels_ok)
        state = {"format": 1, "kind": self.kind, "t": t, "S": int(self.S), "B": int(self.B),
                 "passes": int(self.passes), "labels_ok": ok,
                 "hidden": int(self.cfg.hidden_size), "layers": len(self.m.layers),
                 "buf": self.buf[:, :t].cpu(), "doc": self.doc[:, :t].cpu(),
                 "K": {f"{li}.{r}": (x if rings.get(li, 0) else x[:, :t]).cpu() for (li, r), x in self.K.items()},
                 "V": {f"{li}.{r}": (x if rings.get(li, 0) else x[:, :t]).cpu() for (li, r), x in self.V.items()},
                 "labels": {str(r): self.cc[r][0].labels[:, :ok].to(torch.int8).cpu()
                            for r in range(self.passes) if self.cc[r] is not None and ok > 0
                            and int(self.cc[r][0].per_block) < 128}}
        torch.save(state, path)

    @torch.no_grad()
    def load_session(self, path: str, room: int = 4096, device=None) -> None:
        """A row saved by `save_session`, with `room` free slots after it: the state `prefill` over the same tokens
        leaves (the keys and values are the saved ones; the indexes are rebuilt from them and the saved grouping,
        seconds for millions of tokens). The decoder must be of the same model."""
        st = torch.load(path, map_location="cpu", weights_only=True)
        cfg = self.cfg
        if st.get("format") != 1 or st["kind"] != self.kind or st["hidden"] != int(cfg.hidden_size) \
                or st["layers"] != len(self.m.layers):
            raise ValueError("the session file is of another model or format")
        dev = device if device is not None else next(self.m.parameters()).device
        t, B = int(st["t"]), int(st["B"])
        mult = max(1, int(cfg.attn_pad_multiple))
        S = -(-(t + int(room)) // mult) * mult
        self._epoch += 1
        self._gs = None
        self.B, self.S, self.L0, self.t = B, S, t, t
        self.buf = torch.full((B, S), int(cfg.pad_token_id), dtype=st["buf"].dtype, device=dev)
        self.doc = torch.full((B, S), -1, dtype=torch.long, device=dev)
        self.buf[:, :t], self.doc[:, :t] = st["buf"].to(dev), st["doc"].to(dev)
        rings = self._rings()
        self.K, self.V, self.X = {}, {}, {}
        for name, store in (("K", self.K), ("V", self.V)):
            for key, x in st[name].items():
                li, r = (int(z) for z in key.split("."))
                if rings.get(li, 0):
                    if x.shape[1] != rings[li]:
                        raise ValueError("the session's local windows do not fit this row (raise `room`)")
                    store[(li, r)] = x.to(dev)
                else:
                    full = torch.zeros((B, S) + tuple(x.shape[2:]), dtype=x.dtype, device=dev)
                    full[:, :t] = x.to(dev)
                    store[(li, r)] = full
        self.passes = int(st["passes"])
        self._ds0 = doc_starts(self.doc)
        self._ds_cols = {}
        self._dsf = self._ds0.clone()
        self._row_of = (None, None)
        known = ({int(r): x.to(dev) for r, x in st["labels"].items()}, int(st["labels_ok"]) * int(
            self.m.layers[self.gi].attn.concept["block"]))
        self._build_concepts(known=known)


__all__ = ["IncrementalDecoder", "decode_kind"]
