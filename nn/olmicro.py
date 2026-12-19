"""E43 — Ai2's Olmicro in plain PyTorch, with each attention layer's read selectable: dense (the base) or our tree read
(the graft, `nn/concept_tree.py`).

Olmicro (`allenai/olmicro-*-base`, Apache-2.0, Nov 2026): Gated DeltaNet (linear recurrent) layers and gated
full-attention layers at 4:1, no positional encoding anywhere, peri-norm blocks (pre- and post-norm on both
sub-blocks), SwiGLU feed-forward, an embedding scale + norm, an untied head. Parameter names follow Ai2's Hugging Face
checkpoint exactly, so `load_olmicro_weights` is a plain `load_state_dict`. The forward follows Ai2's
`modeling_olmicro.py` (Transformers 5.12) line by line; `scripts/e43_check_olmicro.py` compares the two (pre-flight
P0 of the E43 spec).

Differences from Ai2's code, all deliberate:
- Packed rows: every layer restarts at document starts (`doc_ids`): the recurrent state and the short convolution
  through `cu_seqlens` (CUDA kernel) or one call per document (CPU), the attention read through its document mask.
  Ai2 trained with packed documents and no masking; every test text starts from a fresh state, which is what this
  gives inside a packed row.
- The attention layers' read: `read="dense"` is the base (flex / SDPA, document-causal, scale 1/√d);
  `read="tree"` replaces it by E41's read (`TreeReadCore`): one softmax over the exact local window, sinks, opened
  tokens and the tree's summaries. Each key/value head builds its own tree and makes its own choice (the heads are
  folded into the batch), so the read is today's one-head read per head. The read has no weights: the base's own
  projections, norms, gate and output projection are kept.
- Test time only: queries × max(1, log(p + 1) / log ref) at document position p (`log_scale_ref` > 0), our measured
  length scale, available to both reads so the base and the graft are compared on equal terms past the window.

Gated DeltaNet: `fla` (flash-linear-attention) kernels on CUDA when installed (`chunk_gated_delta_rule`, with
`cu_seqlens` for packed rows), otherwise a PyTorch port of Ai2's reference (Apache-2.0; slow, for tests). On a GPU
machine: `uv pip install flash-linear-attention==0.5.2` into the synced venv (not in uv.lock: relocking with the
laptop's newer uv would change the lock format the servers' uv reads).
"""
from __future__ import annotations

import contextlib
import math
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

try:  # CUDA kernels for the recurrent layers (optional; the PyTorch reference below is exact but slow)
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdr
except Exception:  # pragma: no cover - depends on the environment
    _fla_chunk_gdr = None

# Under gradient checkpointing (training), the feed-forward block runs (and is recomputed in backward) LEAN_SLICE
# tokens at a time and the recurrent layers' gated output norm is recomputed in backward instead of kept: the same
# math for less memory per token (2026-12-19, E43: the 810M's 262,144-token rows on one 96 GB card). 0 = off.
LEAN_SLICE = int(os.environ.get("MC_OLMICRO_LEAN_SLICE", "16384"))
# Under gradient checkpointing, each layer's kept input (the checkpoint boundary, 4 bytes × hidden per token per layer)
# held in host memory instead of on the card: moved back for the layer's recomputation in backward, its gradient goes
# through the host too. The same math; ≈ 60 KB per token less on the 810M (15 GB at 262,144 tokens). Off by default.
OFFLOAD_BOUNDARIES = os.environ.get("MC_OLMICRO_OFFLOAD", "0") == "1"


def _ckpt(fn, *args):
    return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)


# The read of E41's 256k stage (arm `tree_xl_scan_rr_testread40` of scripts/run_e33n.py at size m120t): 512-token
# blocks of 64 concepts, 4 sinks, at most 512 opened tokens from a scan of every closed concept re-ranked 512 by the
# best member, width 128, the tree's levels 8 nodes per container and fan 8, 64 nodes followed at test time, the
# top-down descent read; training rows drawn per step: three fifths bounded, two fifths summaries-only.
E41_READ = dict(par_global_read="concept", concept_tree=True, concept_block=512, concept_per_block=64,
                concept_sinks=4, concept_top_k=512, concept_width=128, concept_sum_len=16384, tree_probes=8,
                tree_fan=8, tree_follow=64, tree_route="descent", tree_row_mix="0.0,0.6,0.4", tree_row_draw="step",
                tree_closed_read="sumonly", tree_scan=True, tree_sparse=True, tree_rerank=512)


class OlmicroGraftConfig(PretrainedConfig):
    """Ai2's Olmicro config fields + the graft's read. `reader` is the E41 read's settings as `PerceiverARConfig`
    keyword arguments (`par_global_read="concept"`, `concept_tree=True`, `concept_*`, `tree_*`); the read's heads,
    head width and one key/value head are filled in by the model."""

    model_type = "olmicro_graft"

    def __init__(self, vocab_size: int = 100352, hidden_size: int = 768, intermediate_size: int = 6144,
                 num_hidden_layers: int = 15, layer_types: Optional[list] = None, num_attention_heads: int = 8,
                 num_key_value_heads: int = 8, head_dim: int = 128, rms_norm_eps: float = 1e-6,
                 embed_scale: Optional[float] = None, embedding_norm_eps: float = 1e-6,
                 linear_num_key_heads: int = 8, linear_num_value_heads: int = 8, linear_key_head_dim: int = 128,
                 linear_value_head_dim: int = 256, linear_conv_kernel_dim: int = 4,
                 linear_allow_neg_eigval: bool = True, use_attention_gate: bool = True, attention_bias: bool = False,
                 tie_word_embeddings: bool = False, read: str = "dense", reader: Optional[dict] = None,
                 attn_backend: str = "flex", log_scale_ref: int = 0, z_loss: float = 0.0,
                 chunked_ce_block_size: int = 8192, graft_base: str = "", graft_revision: str = "main",
                 **kwargs):
        if layer_types is None:
            layer_types = ["full_attention" if i % 5 == 4 else "linear_attention" for i in range(num_hidden_layers)]
        self.vocab_size, self.hidden_size, self.intermediate_size = vocab_size, hidden_size, intermediate_size
        self.num_hidden_layers, self.layer_types = num_hidden_layers, list(layer_types)
        self.num_attention_heads, self.num_key_value_heads, self.head_dim = (num_attention_heads,
                                                                             num_key_value_heads, head_dim)
        self.rms_norm_eps, self.embedding_norm_eps = rms_norm_eps, embedding_norm_eps
        self.embed_scale = float(embed_scale) if embed_scale is not None else math.sqrt(hidden_size)
        self.linear_num_key_heads, self.linear_num_value_heads = linear_num_key_heads, linear_num_value_heads
        self.linear_key_head_dim, self.linear_value_head_dim = linear_key_head_dim, linear_value_head_dim
        self.linear_conv_kernel_dim, self.linear_allow_neg_eigval = linear_conv_kernel_dim, linear_allow_neg_eigval
        self.use_attention_gate, self.attention_bias = use_attention_gate, attention_bias
        if read not in ("dense", "tree"):
            raise ValueError(f"read must be 'dense' or 'tree', got {read!r}")
        self.read, self.reader = read, dict(reader or {})
        self.attn_backend, self.log_scale_ref, self.z_loss = attn_backend, int(log_scale_ref), float(z_loss)
        self.chunked_ce_block_size = int(chunked_ce_block_size)
        self.graft_base, self.graft_revision = graft_base, graft_revision
        # bookkeeping the shared entrypoint logs (as PerceiverARConfig sets it)
        book = dict(checkpoint_family="olmicro_graft", pretraining_objective="causal_lm", concept_num=0,
                    hidden_act="silu", norm_type="rmsnorm", token_embedding_dim=hidden_size,
                    max_sequence_length=kwargs.get("max_sequence_length", 65536))
        for k, v in book.items():
            kwargs.pop(k, None)
            setattr(self, k, v)
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    @classmethod
    def from_olmicro(cls, hf_config: dict, **graft) -> "OlmicroGraftConfig":
        """From Ai2's `config.json` (a dict) plus the graft's own fields."""
        keep = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "layer_types",
                "num_attention_heads", "num_key_value_heads", "head_dim", "rms_norm_eps", "embed_scale",
                "embedding_norm_eps", "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
                "linear_value_head_dim", "linear_conv_kernel_dim", "linear_allow_neg_eigval", "use_attention_gate",
                "attention_bias", "tie_word_embeddings", "eos_token_id", "pad_token_id", "bos_token_id")
        unsupported = {k: hf_config.get(k) for k in ("use_head_qk_norm",) if hf_config.get(k) is False}
        if unsupported:
            raise ValueError(f"Olmicro variant not supported: {unsupported}")
        return cls(**{k: hf_config[k] for k in keep if k in hf_config}, **graft)


class RMSNorm(nn.Module):
    """Ai2's `OlmicroRMSNorm`: computed in fp32, weight × x / rms, back to the input dtype."""

    def __init__(self, n: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * xf).to(dt)


class GatedRMSNorm(nn.Module):
    """The recurrent layers' output norm (fla's `FusedRMSNormGated`, eps 1e-5): rms-normed x × weight × silu(gate)."""

    def __init__(self, n: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * xf * F.silu(gate.float())).to(dt)


class MLP(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, ff, bias=False)
        self.up_proj = nn.Linear(d, ff, bias=False)
        self.down_proj = nn.Linear(ff, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _same_doc_shift(doc: Optional[torch.Tensor], s: int) -> Optional[torch.Tensor]:
    """[B, S] bool: token t and token t − s belong to one document (False for t < s)."""
    if doc is None:
        return None
    m = torch.zeros_like(doc, dtype=torch.bool)
    m[:, s:] = (doc[:, s:] == doc[:, :-s]) & (doc[:, s:] >= 0)
    return m


def short_conv(x: torch.Tensor, weight: torch.Tensor, doc: Optional[torch.Tensor]) -> torch.Tensor:
    """Depthwise causal convolution (kernel K) + silu that restarts at document starts. x [B, S, C], weight [C, 1, K].
    out_t = Σ_j w[:, j] x_{t−(K−1)+j}, a term counted only when x_{t−(K−1)+j} is in t's document (zero padding at a
    document start, exactly a fresh sequence's left padding)."""
    K = weight.shape[-1]
    w = weight[:, 0, :].to(x.dtype)                                        # [C, K]
    out = x * w[:, K - 1]
    for s in range(1, K):
        if s >= x.shape[1]:
            break
        xs = torch.zeros_like(x)
        xs[:, s:] = x[:, :-s]
        m = _same_doc_shift(doc, s)
        if m is not None:
            xs = xs * m[..., None].to(x.dtype)
        out = out + xs * w[:, K - 1 - s]
    return F.silu(out)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def torch_chunk_gdr(q, k, v, g, beta, chunk: int = 64, initial_state=None):
    """Ai2's `torch_chunk_gated_delta_rule` (PyTorch reference of the chunked gated delta rule; qk l2-normed in the
    kernel). q, k [B, S, H, dk], v [B, S, H, dv], g, beta [B, S, H]. Returns ([B, S, H, dv], final state)."""
    dt = q.dtype
    q, k = _l2norm(q.float()), _l2norm(k.float())
    q, k, v, beta, g = [t.transpose(1, 2).contiguous().float() for t in (q, k, v, beta, g)]
    B, H, S, dk = k.shape
    dv = v.shape[-1]
    pad = (chunk - S % chunk) % chunk
    q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
    beta, g = F.pad(beta, (0, pad)), F.pad(g, (0, pad))
    T = S + pad
    q = q * dk ** -0.5
    v_beta, k_beta = v * beta[..., None], k * beta[..., None]
    q, k, v, k_beta, v_beta = (t.reshape(B, H, -1, chunk, t.shape[-1]) for t in (q, k, v, k_beta, v_beta))
    g = g.reshape(B, H, -1, chunk).cumsum(-1)
    mask = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool, device=q.device), diagonal=0)
    decay = ((g[..., :, None] - g[..., None, :]).tril().exp().float()).tril()
    attn = -((k_beta @ k.transpose(-1, -2)) * decay).masked_fill(mask, 0)
    for i in range(1, chunk):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row[..., None] * sub).sum(-2)
    attn = attn + torch.eye(chunk, dtype=attn.dtype, device=attn.device)
    v = attn @ v_beta
    k_cum = attn @ (k_beta * g.exp()[..., None])
    state = (torch.zeros(B, H, dk, dv, dtype=v.dtype, device=v.device) if initial_state is None
             else initial_state.to(v))
    out = torch.zeros_like(v)
    mask = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool, device=q.device), diagonal=1)
    for i in range(T // chunk):
        q_i, k_i, v_i = q[:, :, i], k[:, :, i], v[:, :, i]
        a = (q_i @ k_i.transpose(-1, -2) * decay[:, :, i]).masked_fill_(mask, 0)
        v_new = v_i - k_cum[:, :, i] @ state
        out[:, :, i] = (q_i * g[:, :, i, :, None].exp()) @ state + a @ v_new
        state = state * g[:, :, i, -1, None, None].exp() + (
            k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
    out = out.reshape(B, H, -1, dv)[:, :, :S].transpose(1, 2).contiguous().to(dt)
    return out, state


def _cu_seqlens(doc: torch.Tensor) -> torch.Tensor:
    """[n_docs + 1] int32 starts of the documents of ONE row (doc ids non-decreasing; padding −1 at the end counts as
    its own segment)."""
    d = doc[0]
    change = torch.ones_like(d, dtype=torch.bool)
    change[1:] = d[1:] != d[:-1]
    starts = torch.nonzero(change).flatten()
    return torch.cat([starts, torch.tensor([d.numel()], device=d.device)]).to(torch.int32)


class GatedDeltaNet(nn.Module):
    """Ai2's `OlmicroGatedDeltaNet` (training / full-sequence path; no decode cache)."""

    def __init__(self, cfg: OlmicroGraftConfig):
        super().__init__()
        d = cfg.hidden_size
        self.hk, self.hv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        self.dk, self.dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        kd, vd, K = self.hk * self.dk, self.hv * self.dv, cfg.linear_conv_kernel_dim
        self.neg = bool(cfg.linear_allow_neg_eigval)
        self.q_proj = nn.Linear(d, kd, bias=False)
        self.k_proj = nn.Linear(d, kd, bias=False)
        self.v_proj = nn.Linear(d, vd, bias=False)
        self.a_proj = nn.Linear(d, self.hv, bias=False)
        self.b_proj = nn.Linear(d, self.hv, bias=False)
        self.g_proj = nn.Linear(d, vd, bias=False)
        self.o_proj = nn.Linear(vd, d, bias=False)
        self.q_conv1d = nn.Conv1d(kd, kd, K, groups=kd, padding=K - 1, bias=False)
        self.k_conv1d = nn.Conv1d(kd, kd, K, groups=kd, padding=K - 1, bias=False)
        self.v_conv1d = nn.Conv1d(vd, vd, K, groups=vd, padding=K - 1, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.hv))
        self.dt_bias = nn.Parameter(torch.zeros(self.hv))
        self.o_norm = GatedRMSNorm(self.dv, eps=1e-5)

    def forward(self, x: torch.Tensor, doc: Optional[torch.Tensor] = None, cache: Optional[dict] = None,
                lean: bool = False) -> torch.Tensor:
        """`cache` (streamed reading of one document, window by window): {"conv": [q, k, v] last K−1 inputs or None,
        "state": [B, H, dk, dv] or None}, read and updated in place; the window continues the previous one exactly."""
        B, S, _ = x.shape
        convs = []
        for name, proj, conv in (("q", self.q_proj, self.q_conv1d), ("k", self.k_proj, self.k_conv1d),
                                 ("v", self.v_proj, self.v_conv1d)):
            u = proj(x)
            if cache is not None:
                K1 = conv.weight.shape[-1] - 1
                prev = (cache.get("conv") or {}).get(name)
                full = u if prev is None else torch.cat([prev, u], 1)
                cache.setdefault("conv_new", {})[name] = full[:, -K1:].detach()
                out = short_conv(full, conv.weight, None)[:, full.shape[1] - S:]
            else:
                out = short_conv(u, conv.weight, doc)
            convs.append(out)
        q = convs[0].view(B, S, self.hk, self.dk)
        k = convs[1].view(B, S, self.hk, self.dk)
        v = convs[2].view(B, S, self.hv, self.dv)
        if self.hv > self.hk:
            q = q.repeat_interleave(self.hv // self.hk, dim=2)
            k = k.repeat_interleave(self.hv // self.hk, dim=2)
        beta = self.b_proj(x).sigmoid()
        if self.neg:
            beta = beta * 2.0
        g = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias)
        if cache is not None:
            out, cache["state"] = self._core_stream(q, k, v, g, beta, cache.get("state"))
            cache["conv"] = cache.pop("conv_new")
        else:
            out = self._core(q, k, v, g, beta, doc)
        gate = self.g_proj(x)
        if lean:  # its fp32 intermediates are 4 × 4 bytes per value channel: recomputed in backward, not kept
            out = _ckpt(self.o_norm, out.reshape(-1, self.dv), gate.reshape(-1, self.dv))
        else:
            out = self.o_norm(out.reshape(-1, self.dv), gate.reshape(-1, self.dv))
        return self.o_proj(out.reshape(B, S, -1))

    @staticmethod
    def _core_stream(q, k, v, g, beta, state):
        if _fla_chunk_gdr is not None and q.is_cuda:
            return _fla_chunk_gdr(q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True,
                                  use_qk_l2norm_in_kernel=True)
        return torch_chunk_gdr(q, k, v, g, beta, initial_state=state)

    def _core(self, q, k, v, g, beta, doc):
        B, S = q.shape[:2]
        multi = doc is not None and bool((doc[:, 1:] != doc[:, :-1]).any())
        if _fla_chunk_gdr is not None and q.is_cuda:
            if not multi:
                out, _ = _fla_chunk_gdr(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
                return out
            outs = []
            for b in range(B):  # fla's varlen form takes one row
                cu = _cu_seqlens(doc[b:b + 1])
                o, _ = _fla_chunk_gdr(q[b:b + 1], k[b:b + 1], v[b:b + 1], g=g[b:b + 1], beta=beta[b:b + 1],
                                      use_qk_l2norm_in_kernel=True, cu_seqlens=cu.long())
                outs.append(o)
            return torch.cat(outs, 0)
        if not multi:
            return torch_chunk_gdr(q, k, v, g, beta)[0]
        out = torch.zeros_like(v)
        for b in range(B):
            cu = _cu_seqlens(doc[b:b + 1]).tolist()
            for s0, s1 in zip(cu[:-1], cu[1:]):
                out[b:b + 1, s0:s1] = torch_chunk_gdr(q[b:b + 1, s0:s1], k[b:b + 1, s0:s1], v[b:b + 1, s0:s1],
                                                      g[b:b + 1, s0:s1], beta[b:b + 1, s0:s1])[0]
        return out


def make_tree_reader(cfg: OlmicroGraftConfig):
    """E41's reading machinery (`perceiver_ar_lm.Attention`'s `_concept_read` → `_tree_read`) without its projections:
    an `Attention` built on a one-key/value-head config of the graft's head width, its own projections deleted. It
    reads folded heads: q [B·G, S, H/G, d], k / v [B·G, S, 1, d]."""
    from nn.perceiver_ar_lm import Attention, PerceiverARConfig

    h_g = cfg.num_attention_heads // cfg.num_key_value_heads
    rc = dict(cfg.reader)
    rc.update(hidden_size=h_g * cfg.head_dim, intermediate_size=4 * h_g * cfg.head_dim, num_attention_heads=h_g,
              num_kv_heads=1, head_dim=cfg.head_dim, global_nope=True, attn_backend=cfg.attn_backend,
              vocab_size=cfg.vocab_size, value_embed_layers=(), ngram_orders=())
    rc.setdefault("par_global_read", "concept")
    rc.setdefault("concept_tree", True)
    pc = PerceiverARConfig(**rc)
    att = Attention(pc, layer_idx=0, pattern="full", window=0)
    for name in ("wq", "wk", "wv", "wo", "q_norm", "k_norm"):
        if hasattr(att, name):
            delattr(att, name)
    left = [n for n, _ in att.named_parameters() if not n.startswith(("tree_reasoner.", "tree_writer."))]
    if left:
        raise ValueError(f"the tree reader would bring weights the base does not have: {left}")
    if att.tree is None:
        raise ValueError("reader config does not enable the tree read (par_global_read='concept', concept_tree=True)")
    return att


class GraftAttention(nn.Module):
    """Ai2's `OlmicroAttention` (per-head query/key RMSNorm, no positions, sigmoid output gate), its read dense or
    the tree."""

    def __init__(self, cfg: OlmicroGraftConfig):
        super().__init__()
        d, H, G, D = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.H, self.G, self.D = H, G, D
        bias = bool(cfg.attention_bias)
        self.q_proj = nn.Linear(d, H * D, bias=bias)
        self.k_proj = nn.Linear(d, G * D, bias=bias)
        self.v_proj = nn.Linear(d, G * D, bias=bias)
        self.o_proj = nn.Linear(H * D, d, bias=bias)
        self.q_norm = RMSNorm(D, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(D, cfg.rms_norm_eps)
        self.attn_gate = nn.Linear(d, H * D, bias=False) if cfg.use_attention_gate else None
        self.backend = cfg.attn_backend
        self.log_scale_ref = int(cfg.log_scale_ref)
        self.reader = make_tree_reader(cfg) if cfg.read == "tree" else None

    def _qkv(self, x):
        B, S, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, S, self.H, self.D))
        k = self.k_norm(self.k_proj(x).view(B, S, self.G, self.D))
        v = self.v_proj(x).view(B, S, self.G, self.D)
        return q, k, v

    def _scale(self, q, doc):
        """Test-time length scale: queries × max(1, log(p + 1) / log ref), p the position in the query's document."""
        if self.log_scale_ref <= 0:
            return q
        from nn.exact_read import doc_starts

        B, S = q.shape[:2]
        pos = torch.arange(S, device=q.device)[None].expand(B, S)
        if doc is not None:
            pos = pos - doc_starts(doc.long())
        f = (torch.log(pos.float() + 1.0) / math.log(self.log_scale_ref)).clamp_min(1.0)
        return (q.float() * f[..., None, None]).to(q.dtype)

    def forward(self, x, *, doc_ids=None, key_valid=None, ids=None, block_masks=None, cache=None):
        B, S, _ = x.shape
        q, k, v = self._qkv(x)
        if cache is not None:  # streamed reading of one document: this window starts at cache["len"]
            off = int(cache.get("len", 0))
            q = self._scale_at(q, off)
            if self.reader is None:
                out = self._dense_stream(q, k, v, cache)
            elif off + S <= 2 * int(self.reader.concept["block"]):
                out = self._tree_stream_short(q, k, v, cache)
            else:
                out = self._tree(q, k, v, torch.zeros(B, S, dtype=torch.long, device=x.device), None, None)
            cache["len"] = off + S
            out = out.reshape(B, S, self.H * self.D)
            if self.attn_gate is not None:
                out = out * torch.sigmoid(self.attn_gate(x).float()).to(out.dtype)
            return self.o_proj(out)
        q = self._scale(q, doc_ids)
        if self.reader is None:
            from nn.perceiver_ar_lm import attend

            out = attend(q, k, v, pattern="full", window=0, key_valid=key_valid, doc_ids=doc_ids,
                         backend=self.backend, block_masks=block_masks)
        else:
            out = self._tree(q, k, v, doc_ids, key_valid, ids)
        out = out.reshape(B, S, self.H * self.D)
        if self.attn_gate is not None:
            out = out * torch.sigmoid(self.attn_gate(x).float()).to(out.dtype)
        return self.o_proj(out)

    def _scale_at(self, q, off: int):
        if self.log_scale_ref <= 0:
            return q
        pos = torch.arange(off, off + q.shape[1], device=q.device)
        f = (torch.log(pos.float() + 1.0) / math.log(self.log_scale_ref)).clamp_min(1.0)
        return (q.float() * f[None, :, None, None]).to(q.dtype)

    def _dense_stream(self, q, k, v, cache):
        """This window's queries against every key so far (exact causal attention of one document): SDPA with a
        lower-right causal bias (no mask tensor, no per-shape kernel compile). Query head i reads key/value head
        i // (H/G), so the query heads j, j + H/G, j + 2·H/G, … line up one to one with the key/value heads: one
        call per j, and the keys are never repeated (a 4M-token cache stays 8 GB, not 16)."""
        from torch.nn.attention.bias import causal_lower_right

        if cache.get("k") is not None:
            k = torch.cat([cache["k"], k], 1)
            v = torch.cat([cache["v"], v], 1)
        cache["k"], cache["v"] = k, v
        B, w, H, D = q.shape
        L, G = k.shape[1], k.shape[2]
        r = H // G
        kt, vt = k.transpose(1, 2), v.transpose(1, 2)                      # [B, G, L, D]
        bias = causal_lower_right(w, L)
        out = torch.empty_like(q)
        for j in range(r):  # query heads j, j + r, j + 2r, …: one per key/value head, in key/value order
            qj = q[:, :, j::r].transpose(1, 2)                                 # [B, G, w, D]
            out[:, :, j::r] = F.scaled_dot_product_attention(qj, kt, vt, attn_mask=bias).transpose(1, 2)
        return out

    def _tree_stream_short(self, q, k, v, cache):
        """Streamed tree read while the document holds at most two blocks: E41's read has no concept yet and is
        causal attention over every earlier token (its window is the query's block and the one before). The reader's
        stream memory is kept as `_tree_read_window` keeps it, for the calls after the first concepts close."""
        out = self._dense_stream(q, k, v, cache)
        B, S = q.shape[:2]
        st = self.reader.stream
        kf = cache["k"].permute(0, 2, 1, 3).reshape(B * self.G, -1, 1, self.D)
        vf = cache["v"].permute(0, 2, 1, 3).reshape(B * self.G, -1, 1, self.D)
        st["mem"] = [(kf, vf)]
        st["doc_new"] = torch.zeros(B * self.G, kf.shape[1], dtype=torch.long, device=q.device)
        st["pass"] += 1
        return out

    def _tree(self, q, k, v, doc_ids, key_valid, ids):
        """Each key/value head its own tree and choice: heads folded into the batch, E41's read, unfolded."""
        B, S, H, D = q.shape
        G, hg = self.G, H // self.G
        qf = q.view(B, S, G, hg, D).permute(0, 2, 1, 3, 4).reshape(B * G, S, hg, D)
        kf = k.permute(0, 2, 1, 3).reshape(B * G, S, 1, D)
        vf = v.permute(0, 2, 1, 3).reshape(B * G, S, 1, D)
        rep = (lambda t: None if t is None else t.repeat_interleave(G, 0))
        doc = doc_ids if doc_ids is not None else torch.zeros(B, S, dtype=torch.long, device=q.device)
        out = self.reader._concept_read(qf, kf, vf, None, doc_ids=rep(doc), key_valid=rep(key_valid), ids=rep(ids))
        return out.view(B, G, S, hg, D).permute(0, 2, 1, 3, 4).reshape(B, S, H, D)


class DecoderLayer(nn.Module):
    """Peri-norm block: x + post_norm(mix(pre_norm(x))), then x + post_ff_norm(mlp(ff_norm(x)))."""

    def __init__(self, cfg: OlmicroGraftConfig, kind: str):
        super().__init__()
        d, eps = cfg.hidden_size, cfg.rms_norm_eps
        self.kind = kind
        if kind == "linear_attention":
            self.linear_attn = GatedDeltaNet(cfg)
        else:
            self.self_attn = GraftAttention(cfg)
        self.mlp = MLP(d, cfg.intermediate_size)
        self.input_layernorm = RMSNorm(d, eps)
        self.post_attention_layernorm = RMSNorm(d, eps)
        self.ffn_layernorm = RMSNorm(d, eps)
        self.post_feedforward_layernorm = RMSNorm(d, eps)

    def forward(self, x, *, doc_ids=None, key_valid=None, ids=None, block_masks=None, cache=None, lean=False):
        """`lean` (training under gradient checkpointing, LEAN_SLICE > 0): the feed-forward block slice by slice of
        the row, each slice recomputed in backward, and the recurrent layer's output norm recomputed."""
        lean = lean and LEAN_SLICE > 0
        h = self.input_layernorm(x)
        if self.kind == "linear_attention":
            h = self.linear_attn(h, doc_ids, cache=cache, lean=lean)
        else:
            h = self.self_attn(h, doc_ids=doc_ids, key_valid=key_valid, ids=ids, block_masks=block_masks,
                               cache=cache)
        x = x + self.post_attention_layernorm(h)
        if lean:
            return x + torch.cat([_ckpt(self._ffn, x[:, s0:s0 + LEAN_SLICE])
                                  for s0 in range(0, x.shape[1], LEAN_SLICE)], 1)
        return x + self._ffn(x)

    def _ffn(self, x):
        return self.post_feedforward_layernorm(self.mlp(self.ffn_layernorm(x)))


class OlmicroBody(nn.Module):
    def __init__(self, cfg: OlmicroGraftConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, t) for t in cfg.layer_types)
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.embed_norm = RMSNorm(cfg.hidden_size, cfg.embedding_norm_eps)


class OlmicroGraftLM(PreTrainedModel):
    """Olmicro with a selectable attention read. `forward` follows the shared trainer's contract
    (`PerceiverARLM.forward`'s core arguments and returns): `CausalLMOutput(loss, logits)`, or with
    `return_per_token_loss` the tuple (CausalLMOutput(loss, None), per-token nats [B, S−1], valid [B, S−1])."""

    config_class = OlmicroGraftConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["DecoderLayer"]

    def __init__(self, cfg: OlmicroGraftConfig):
        super().__init__(cfg)
        self.model = OlmicroBody(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.gradient_checkpointing = False
        self._train_progress = None
        self.post_init()

    def _init_weights(self, module):  # fresh weights only matter in tests; real runs load Ai2's
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(0.0, 0.02)
            if getattr(module, "bias", None) is not None:
                module.bias.data.zero_()

    # -- helpers ---------------------------------------------------------------------------------------------------
    def readers(self):
        return [l.self_attn.reader for l in self.model.layers
                if l.kind != "linear_attention" and l.self_attn.reader is not None]

    @contextlib.contextmanager
    def open_impl(self, impl: str):
        """The tree readers' opened-token layout for a block of calls ("list": no [B, S, G] table; evaluation)."""
        rs = self.readers()
        old = [r.open_impl for r in rs]
        for r in rs:
            r.open_impl = impl
        try:
            yield
        finally:
            for r, o in zip(rs, old):
                r.open_impl = o

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.gradient_checkpointing = False

    def hidden_states(self, input_ids, doc_ids=None, key_valid=None):
        cfg = self.config
        if self.training:  # E41's per-forward read state (a checkpoint recomputation does not pass here)
            for r in self.readers():
                r._tree_step += 1
                r._tree_progress = self._train_progress
                r._sparse_seen = {}
                r._tree_cut_rows = None
        x = self.model.embed_tokens(input_ids) * cfg.embed_scale
        x = self.model.embed_norm(x)
        ids = input_ids
        block_masks = {}
        for layer in self.model.layers:
            kw = dict(doc_ids=doc_ids, key_valid=key_valid, ids=ids, block_masks=block_masks)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                if OFFLOAD_BOUNDARIES and x.is_cuda:
                    # `anchor` (a CUDA input) keeps the checkpoint stashing the CUDA random state for the recompute
                    anchor = x.new_zeros(())
                    x = torch.utils.checkpoint.checkpoint(
                        lambda t, a, _l=layer, _kw=kw: _l(t.to(a.device), lean=True, **_kw), x.to("cpu"), anchor,
                        use_reentrant=False)
                else:
                    x = torch.utils.checkpoint.checkpoint(lambda t, _l=layer, _kw=kw: _l(t, lean=True, **_kw), x,
                                                          use_reentrant=False)
            else:
                x = layer(x, **kw)
        return self.model.norm(x)

    # -- streamed reading and cached generation (evaluation) -------------------------------------------------------
    def stream_init(self) -> dict:
        """The state of reading ONE document piece by piece: per layer its cache (recurrent state and convolution
        context, or the attention layer's keys and values), per tree reader E41's stream memory."""
        return {"caches": [{} for _ in self.model.layers],
                "streams": [{"overlap": 0, "pass": 0, "mem": [], "doc": None, "len": 0, "doc_new": None}
                            for _ in self.readers()],
                "len": 0}

    @torch.no_grad()
    def stream_feed(self, state: dict, input_ids: torch.Tensor) -> torch.Tensor:
        """The final states [1, n, d] of the next n tokens of the document in `state` (updated in place). The
        recurrent layers continue their exact state, the dense read attends to every earlier key, the tree read is
        E41's streamed top-down read of the document so far."""
        cfg = self.config
        rs = self.readers()
        for r, st in zip(rs, state["streams"]):
            r.stream = st
        try:
            x = self.model.embed_norm(self.model.embed_tokens(input_ids) * cfg.embed_scale)
            for layer, c in zip(self.model.layers, state["caches"]):
                x = layer(x, cache=c)
            b = state["len"] + input_ids.shape[1]
            for st in state["streams"]:
                st["doc"], st["len"], st["pass"] = st["doc_new"][:, :b], b, 0
            state["len"] = b
        finally:
            for r in rs:
                r.stream = None
        return self.model.norm(x)

    @torch.no_grad()
    def hidden_states_streamed(self, input_ids: torch.Tensor, *, window: int = 65536, overlap: int = 0,
                               keep_last: int = 0, doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """`hidden_states` of ONE long document read window by window (evaluation; the API of
        `PerceiverARLM.hidden_states_streamed`). No overlap is needed (the recurrent layers carry their exact state,
        the attention layers keep every earlier key and value), so the dense read equals one forward; `overlap` is
        accepted for the shared callers and ignored. Returns the states of the last `keep_last` positions [B, n, d]
        (0: of every position)."""
        if doc_ids is not None and bool((doc_ids[:, 1:] != doc_ids[:, :-1]).any()):
            raise NotImplementedError("streamed reading takes one document per row")
        outs = []
        for b in range(input_ids.shape[0]):
            st, row = self.stream_init(), []
            for a in range(0, input_ids.shape[1], window):
                h = self.stream_feed(st, input_ids[b:b + 1, a:a + window])
                row = [torch.cat(row + [h], 1)[:, -keep_last:]] if keep_last else row + [h]
            outs.append(torch.cat(row, 1))
        return torch.cat(outs, 0)

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                 max_length: Optional[int] = None, max_new_tokens: Optional[int] = None, stopping_criteria=None,
                 pad_token_id: Optional[int] = None, eos_token_id=None, prefill_window: int = 65536, **kwargs):
        """Greedy decoding with the streamed state (lm-eval's `hf` model calls this for RULER): each row's prompt is
        read once (left padding removed), then one token at a time. Returns [B, prompt + new] like HF `generate`,
        rows that stopped padded with `pad_token_id`. Sampling arguments are ignored (greedy only)."""
        B, L0 = input_ids.shape
        new = max_new_tokens if max_new_tokens is not None else (max_length or L0 + 64) - L0
        pad = pad_token_id if pad_token_id is not None else (self.config.pad_token_id or 0)
        eos = eos_token_id if eos_token_id is not None else self.config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) - {None}
        mask = attention_mask.bool() if attention_mask is not None else torch.ones_like(input_ids, dtype=torch.bool)
        states, nxt = [], []
        for b in range(B):
            ids = input_ids[b:b + 1][:, mask[b]]
            st = self.stream_init()
            h = None
            for a in range(0, ids.shape[1], prefill_window):
                h = self.stream_feed(st, ids[:, a:a + prefill_window])
            states.append(st)
            nxt.append(int(self.lm_head(h[:, -1]).float().argmax(-1)))
        out = input_ids
        done = torch.zeros(B, dtype=torch.bool, device=input_ids.device)
        for t in range(new):
            tok = torch.tensor(nxt, device=input_ids.device)
            tok = torch.where(done, torch.full_like(tok, pad), tok)
            out = torch.cat([out, tok[:, None]], 1)
            done = done | torch.tensor([int(x) in eos for x in tok.tolist()], device=done.device)
            if stopping_criteria is not None:
                sc = stopping_criteria(out, None)
                if isinstance(sc, torch.Tensor):
                    done = done | sc.to(done.device).bool().view(-1).expand(B) if sc.numel() in (1, B) else done
                elif bool(sc):
                    done[:] = True
            if bool(done.all()) or t == new - 1:
                break
            for b in range(B):
                if not done[b]:
                    h = self.stream_feed(states[b], tok[b:b + 1, None])
                    nxt[b] = int(self.lm_head(h[:, -1]).float().argmax(-1))
        return out

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None, doc_ids: Optional[torch.Tensor] = None,
                cu_seqlens: Optional[torch.Tensor] = None, return_per_token_loss: bool = False,
                return_logits: bool = False, ce_norm: Optional[torch.Tensor] = None):
        """Logits are only materialised when asked for or without labels (a 262k row × 100k vocabulary would not
        fit): with labels the loss is computed in chunks of the sequence, the head applied per chunk."""
        key_valid = attention_mask.bool() if attention_mask is not None and not bool(attention_mask.all()) else None
        if doc_ids is not None:
            doc_ids = doc_ids.long()
            if key_valid is not None:
                doc_ids = doc_ids.masked_fill(~key_valid, -1)
        h = self.hidden_states(input_ids, doc_ids=doc_ids, key_valid=key_valid)
        if labels is None:
            return CausalLMOutput(loss=None, logits=self.lm_head(h).float())
        loss, per = self._chunked_ce(h, labels, need_per=return_per_token_loss, ce_norm=ce_norm)
        if return_per_token_loss:
            return CausalLMOutput(loss=loss, logits=None), per, labels[:, 1:] != -100
        return CausalLMOutput(loss=loss, logits=self.lm_head(h).float() if return_logits else None)

    def _chunked_ce(self, h, labels, need_per: bool, ce_norm=None):
        """Next-token cross-entropy (+ optional z-loss) over sequence chunks, the head applied per chunk. With
        gradients on, each chunk is checkpointed (its logits are recomputed in backward): a plain loop would keep
        every chunk's fp32 log-softmax for backward, 1.6 GB per 4,096 positions × 100,352 entries, 105 GB for a
        262,144-token row. `ce_norm` (the trainer's --loss_step_token_mean): divide the sum by it instead of this
        micro-batch's target count."""
        B, S, _ = h.shape
        hs, tgt = h[:, :-1], labels[:, 1:]
        blk = max(1, int(self.config.chunked_ce_block_size))
        tot = torch.zeros((), device=h.device, dtype=torch.float32)
        n = (tgt != -100).sum().clamp_min(1)
        per = torch.zeros(B, S - 1, device=h.device, dtype=torch.float32) if need_per else None
        zl = float(self.config.z_loss)
        grad = torch.is_grad_enabled() and h.requires_grad
        for s0 in range(0, S - 1, blk):
            x, t = hs[:, s0:s0 + blk], tgt[:, s0:s0 + blk]
            if grad and per is None:
                tot = tot + torch.utils.checkpoint.checkpoint(_ce_chunk_sum, x, self.lm_head.weight, t, zl,
                                                              use_reentrant=False)
                continue
            ce = _ce_chunk(x, self.lm_head.weight, t)
            tot = tot + ce.sum()
            if zl > 0:
                tot = tot + zl * _z_chunk(x, self.lm_head.weight, t)
            if per is not None:
                per[:, s0:s0 + blk] = ce
        return tot / (ce_norm if ce_norm is not None else n), per


def _ce_chunk(x, w, t):
    lg = F.linear(x, w).float()
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t.reshape(-1), ignore_index=-100,
                           reduction="none").view_as(t)


def _z_chunk(x, w, t):
    lg = F.linear(x, w).float()
    return (torch.logsumexp(lg, -1).pow(2) * (t != -100)).sum()


def _ce_chunk_sum(x, w, t, zl: float):
    """One chunk's summed cross-entropy (+ z-loss): the unit `_chunked_ce` checkpoints."""
    lg = F.linear(x, w).float()
    out = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t.reshape(-1), ignore_index=-100, reduction="sum")
    if zl > 0:
        out = out + zl * (torch.logsumexp(lg, -1).pow(2) * (t != -100)).sum()
    return out


def load_olmicro_weights(model: OlmicroGraftLM, repo_or_dir: str, revision: str = "main") -> None:
    """Ai2's safetensors into the model (names match one to one; strict). `repo_or_dir`: a local folder or a Hub id
    (downloaded anonymously)."""
    import os

    from safetensors.torch import load_file

    path = repo_or_dir
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download

        path = snapshot_download(repo_or_dir, revision=revision, token=False,
                                 allow_patterns=["*.json", "*.safetensors", "*.py", "*.txt", "tokenizer*"])
    files = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
    state = {}
    for f in files:
        state.update(load_file(os.path.join(path, f)))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f"Olmicro weights do not match: missing {missing[:8]}…, unexpected {unexpected[:8]}…")


def load_olmicro_tokenizer(repo_or_dir: str, revision: str = "main"):
    """Ai2's `dolma2` tokenizer for Transformers 4.x: its tokenizer_config names Transformers 5's `TokenizersBackend`,
    so it is built from tokenizer.json as a `PreTrainedTokenizerFast` (eos `<|endoftext|>` 100257, pad `<|pad|>`, no
    bos). Saved with `save_pretrained`, it loads with `AutoTokenizer` again."""
    import os

    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    if os.path.isdir(repo_or_dir) and os.path.exists(os.path.join(repo_or_dir, "tokenizer_config.json")):
        try:
            return AutoTokenizer.from_pretrained(repo_or_dir)
        except ValueError:
            pass
    if os.path.isdir(repo_or_dir):
        tj = os.path.join(repo_or_dir, "tokenizer.json")
    else:
        from huggingface_hub import hf_hub_download

        tj = hf_hub_download(repo_or_dir, "tokenizer.json", revision=revision, token=False)
    return PreTrainedTokenizerFast(tokenizer_file=tj, eos_token="<|endoftext|>", pad_token="<|pad|>",
                                   unk_token="<|endoftext|>", model_max_length=1 << 30,
                                   clean_up_tokenization_spaces=False)


def olmicro_config_from_hub(repo_or_dir: str, revision: str = "main", **graft) -> OlmicroGraftConfig:
    import json
    import os

    if os.path.isdir(repo_or_dir):
        hf = json.load(open(os.path.join(repo_or_dir, "config.json")))
    else:
        from huggingface_hub import hf_hub_download

        hf = json.load(open(hf_hub_download(repo_or_dir, "config.json", revision=revision, token=False)))
    return OlmicroGraftConfig.from_olmicro(hf, graft_base=repo_or_dir, graft_revision=revision, **graft)


def build_olmicro_graft(repo_or_dir: str, revision: str = "main", *, read: str = "dense",
                        reader: Optional[dict] = None, dtype: torch.dtype = torch.float32, **graft) -> OlmicroGraftLM:
    """The base (`read="dense"`) or the graft (`read="tree"`, `reader` = the E41 read's settings), Ai2's weights."""
    cfg = olmicro_config_from_hub(repo_or_dir, revision, read=read, reader=reader, **graft)
    model = OlmicroGraftLM(cfg)
    load_olmicro_weights(model, repo_or_dir, revision)
    return model.to(dtype)


def _register_auto() -> None:
    """`AutoConfig` / `AutoModelForCausalLM` know `olmicro_graft` once this module is imported (checkpoint folders
    then load through the stock Auto classes, e.g. lm-eval's `hf` model with `pretrained=<folder>`)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        AutoConfig.register("olmicro_graft", OlmicroGraftConfig)
        AutoModelForCausalLM.register(OlmicroGraftConfig, OlmicroGraftLM)
    except ValueError:  # already registered
        pass


_register_auto()
