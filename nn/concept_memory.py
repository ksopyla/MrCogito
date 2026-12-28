"""E37 — concept memory for the reading layer: encoder → reasoner → decoder read.

Spec: docs/experiments_specs/ahead/E37_concept_memory.md.

The three blocks, inside one causal language model (`PerceiverARLM`, `par_global_read = "concept"`):

1. **Encoder (memory).** The layers below the reading layer turn tokens into states x, keys k and values v. Every
   closed block of `block` keys is grouped into `per_block` **concepts** by content: a balanced soft k-means on the
   unit keys (Sinkhorn-balanced assignment, a few rounds, no gradient), each key filed under its best concept. A
   concept keeps the **links to its member tokens** (their positions, for exact reads) and **sufficient statistics**
   of them: count n, mean key μ_k, mean value μ_v, isotropic key variance σ², mean state z. Statistics add up, so
   concepts of concepts are exact sums (the route to long pages and 10M tokens).
2. **Reasoner.** A small looped transformer over the concept states z (`ConceptReasoner`): a concept attends to the
   concepts of its own and earlier blocks of the same document, so it can connect ideas across the document. Its
   output is added to each concept's value (zero at the start: the read begins as the plain summary read).
3. **Decoder read.** Each query reads one softmax over: its document's first `sinks` tokens; the raw tokens of its
   own block and the block before (a block-aligned window); the member tokens of the concepts with the largest
   estimated attention mass (exact; best query head, best concept first until `top_k` tokens); and **one summary
   entry for every other concept** of older blocks. A summary's logit is the second-order estimate of the
   log-sum-exp of its members' logits (the exponential kernel's moment-generating function):
       log n + q·μ_k/√d + |q|² σ² / (2d),
   and its value is μ_v (+ the reasoner's update). The same estimate picks what to open, so the largest
   contributions are read exactly and the rest coarsely (a fast-multipole split: near field exact, far field by
   moments). Every past token of the document is represented exactly once: inside the window, opened, or inside one
   summary. With pure concepts (identical member keys) the summary read equals full attention.

   **Length scale** (`sum_len`, off by default): past the row length `sum_len` (set it to the training length), the
   summaries' total weight in a query's softmax is multiplied by ρ = N_train / N, N being the keys the query's
   summaries stand for and N_train the same count at the end of a `sum_len` row; up to that length ρ = 1 and nothing
   changes. Without it the estimated far-field mass grows with the document and swamps the read past the training
   length (E37 fade probe, 2026-11-08, e37b: 89 % → 128 % of the window→dense gap at 64k, 128k loss 2.326 → 2.155).

Related work (2026-11-07 scout): SPLA (arXiv 2601.22379) estimates positional blocks' mass from mean and diagonal
covariance and reads unread blocks as residual linear attention; RetroInfer (2505.02922) estimates unread clusters as
centroid score × size, training-free; LSA (2610.42147) clusters keys by Ward merges and picks by cosine, no summaries
in the paper. Here: balanced content clusters, natively trained, a softmax summary per cluster with gradient to the
members, choice by estimated mass, and a reasoner over the clusters.

Shapes at the 100M scale, 16k row: S = 16,384; blocks of 512 → 32 blocks, 64 concepts each, C = 2,048 summaries;
k, v [B, S, 1, 64]; z [B, C, 896].
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from nn.exact_read import (GroupIndex, OpenTable, _split_queries, choose, doc_starts, groups_from_spans,
                           groups_from_spans_sliced)


# ------------------------------------------------------------------------------------------------ encoder
@torch.no_grad()
def farthest_points(keys: torch.Tensor, valid: torch.Tensor, n: int) -> torch.Tensor:
    """n unit keys per block by farthest-point sampling on cosine similarity. keys [N, L, d] unit, valid [N, L] →
    [N, n, d]. Blocks with fewer valid keys than n repeat their last pick."""
    N, L, d = keys.shape
    big = 2.0
    first = valid.float().argmax(1)                                                    # first valid key
    idx = [first]
    # the row numbers on the keys' device: a host tensor among the indices is copied to the card at every pick, and
    # each copy waits for the card (64 waits a call; 2026-12-24)
    rows = torch.arange(N, device=keys.device)
    maxsim = torch.einsum("nld,nd->nl", keys, keys[rows, first]).masked_fill(~valid, big)
    for _ in range(n - 1):
        nxt = maxsim.argmin(1)
        idx.append(nxt)
        maxsim = torch.maximum(maxsim, torch.einsum("nld,nd->nl", keys, keys[rows, nxt]))
    pick = torch.stack(idx, 1)                                                         # [N, n]
    return keys.gather(1, pick[..., None].expand(N, n, d))


@torch.no_grad()
def sinkhorn_labels(keys: torch.Tensor, valid: torch.Tensor, n_concepts: int, *, iters: int = 3,
                    tau: float = 0.05, rounds: int = 4) -> torch.Tensor:
    """Balanced soft k-means on unit keys, per block. keys [N, L, d] fp32 unit rows, valid [N, L] bool →
    labels [N, L] long (the concept of each key, −1 where not valid).

    Centres start at n_concepts keys picked by farthest-point sampling (the first valid key, then each time the key
    least similar to those picked; deterministic and content-based, so interleaved topics separate). Each round:
    logits = keys · centres / tau, a log-domain Sinkhorn plan that gives every key mass 1 and every concept an equal
    share of the block's valid keys, then centres = normalised plan-weighted key sums. Labels = each key's best
    concept under the last plan (roughly balanced: the plan is, its argmax nearly so)."""
    N, L, d = keys.shape
    C = int(n_concepts)
    vf = valid.float()
    cent = farthest_points(keys, valid, C)
    seed = cent
    neg = torch.finfo(torch.float32).min / 4
    n_valid = vf.sum(1, keepdim=True).clamp_min(1.0)                                  # [N, 1]
    log_col = torch.log(n_valid / C)                                                   # each concept's share
    logp = None
    for _ in range(max(1, iters)):
        logits = torch.einsum("nld,ncd->nlc", keys, cent) / tau
        logp = logits.masked_fill(~valid[..., None], neg)
        for _ in range(rounds):
            logp = logp - torch.logsumexp(logp, dim=2, keepdim=True)                  # each key: mass 1
            logp = logp.masked_fill(~valid[..., None], neg)
            logp = logp - torch.logsumexp(logp, dim=1, keepdim=True) + log_col[..., None]  # each concept: L/C
        logp = logp - torch.logsumexp(logp, dim=2, keepdim=True)
        p = logp.exp() * vf[..., None]
        cent = F.normalize(torch.einsum("nlc,nld->ncd", p, keys) + 1e-12 * seed, dim=-1)
    labels = logp.argmax(-1)
    return torch.where(valid, labels, torch.full_like(labels, -1))


_SINKHORN_COMPILED = None


def concept_labels(keys: torch.Tensor, valid: torch.Tensor, n_concepts: int, *, iters: int = 3,
                   tau: float = 0.05) -> torch.Tensor:
    """`sinkhorn_labels`, through torch.compile when CONCEPT_COMPILE=1 and the keys are on CUDA (2026-11-14).

    The grouping is ~400 small kernels per call (63 farthest-point picks, then the Sinkhorn rounds), four calls per
    forward: a fixed ~50 ms per training step at 100M whatever the batch. Compiled it gives the same labels (checked
    on an RTX 3090 for 12, 60 and 126 blocks: 0 labels differ; tests/test_concept_memory_cuda.py) in 4.5 ms instead
    of 12 ms a call; the first call of each shape compiles for ~12 s. Off by default."""
    global _SINKHORN_COMPILED
    if keys.is_cuda and os.environ.get("CONCEPT_COMPILE", "0") == "1":
        if _SINKHORN_COMPILED is None:
            import torch._dynamo.config as dyn_cfg

            dyn_cfg.cache_size_limit = max(int(getattr(dyn_cfg, "cache_size_limit", 8)), 128)
            _SINKHORN_COMPILED = torch.compile(sinkhorn_labels, dynamic=False)
        return _SINKHORN_COMPILED(keys, valid, n_concepts, iters=iters, tau=tau)
    return sinkhorn_labels(keys, valid, n_concepts, iters=iters, tau=tau)


@dataclass
class ConceptIndex:
    """One reading-layer call's concepts. C = n_blocks · per_block, concept c = block · per_block + slot."""

    groups: GroupIndex           # member links (exact reads), nn.exact_read
    centroid: torch.Tensor       # [B, C, d] unit mean key (the choice rule; no gradient)
    n: torch.Tensor              # [B, C] members (0 = empty)
    mu_k: torch.Tensor           # [B, C, d] mean key (with gradient to the members' keys)
    var: torch.Tensor            # [B, C] mean per-dimension key variance of the members
    mu_v: torch.Tensor           # [B, C, d] mean value
    z: Optional[torch.Tensor]    # [B, C, H] mean state of the members (the reasoner's input), or None
    block_of: torch.Tensor       # [C] long, the block of each concept
    c_doc: torch.Tensor          # [B, C] long, the document of the concept's block (−1: mixed, padding or empty)
    labels: torch.Tensor         # [B, n_blocks, block] long, each key's concept within its block (−1: sink / pad)
    block: int
    per_block: int

    @property
    def n_concepts(self) -> int:
        return int(self.n.shape[1])


def build_concepts(k: torch.Tensor, v: torch.Tensor, x: Optional[torch.Tensor], doc: torch.Tensor, sink: torch.Tensor,
                   *, block: int, per_block: int, iters: int = 3, tau: float = 0.05,
                   labels: Optional[torch.Tensor] = None) -> Optional[ConceptIndex]:
    """Concepts of every block some query sees as old (block index ≤ last query's block − 2).

    k, v [B, S, 1, d] (the reading layer's keys after their norm, no position code), x [B, S, H] or None, doc [B, S]
    (−1 = padding), sink [B, S] bool. The grouping carries no gradient; the statistics do (through the members' k, v
    and x). `labels` [B, nb, block] long (E39 spans-only, nn/living_concepts.py): a given grouping instead of the
    k-means, each key's group within its block in 0 … per_block − 1, −1 = not a member; groups may be empty or of
    any size up to 511."""
    B, S = doc.shape
    d = k.shape[-1]
    nb = (S - 1) // block - 1  # blocks with at least one query two blocks later
    if nb <= 0:
        return None
    L = nb * block
    kk = k[:, :L, 0].float()                                                           # [B, L, d]
    vv = v[:, :L, 0].float()
    valid = ((doc >= 0) & ~sink)[:, :L]
    if labels is None:
        unit = F.normalize(kk.detach(), dim=-1).reshape(B * nb, block, d)
        labels = concept_labels(unit, valid.reshape(B * nb, block), per_block, iters=iters, tau=tau)
        labels = labels.view(B, nb, block)
    elif tuple(labels.shape) != (B, nb, block):
        raise ValueError(f"labels must be [B, {nb}, {block}], got {tuple(labels.shape)}")
    onehot = (labels[..., None] == torch.arange(per_block, device=k.device)).float()  # [B, nb, block, K]
    n = onehot.sum(2)                                                                  # [B, nb, K]
    inv = 1.0 / n.clamp_min(1.0)
    kb = kk.reshape(B, nb, block, d)
    mu_k = torch.einsum("bnlk,bnld->bnkd", onehot, kb) * inv[..., None]
    sq = torch.einsum("bnlk,bnl->bnk", onehot, (kb ** 2).sum(-1)) * inv
    var = (sq - (mu_k ** 2).sum(-1)).clamp_min(0.0) / d
    mu_v = torch.einsum("bnlk,bnld->bnkd", onehot, vv.reshape(B, nb, block, d)) * inv[..., None]
    z = None
    if x is not None:
        z = torch.einsum("bnlk,bnlh->bnkh", onehot, x[:, :L].float().reshape(B, nb, block, -1)) * inv[..., None]
        z = z.reshape(B, nb * per_block, -1).to(x.dtype)
    # the document of each block, when the whole block is one document (summaries never mix documents)
    db = doc[:, :L].reshape(B, nb, block)
    one_doc = (db == db[..., :1]).all(-1) & (db[..., 0] >= 0)
    blk_doc = torch.where(one_doc, db[..., 0], torch.full_like(db[..., 0], -1))
    c_doc = blk_doc.repeat_interleave(per_block, dim=1)
    n_flat = n.reshape(B, nb * per_block)
    c_doc = torch.where(n_flat > 0, c_doc, torch.full_like(c_doc, -1))
    block_of = torch.arange(nb, device=k.device).repeat_interleave(per_block)
    ds = doc_starts(doc)
    # member links for the exact reads; a concept may be opened by queries two blocks later (block-aligned window)
    member = labels
    g_close = ((block_of + 2) * block)[None].expand(B, -1).contiguous()
    gi = groups_from_spans(member, [b * block for b in range(nb)], S=S, per_span=per_block, doc_start=ds,
                           g_close=g_close, g_doc=torch.zeros_like(g_close), any_doc=True, sink=sink)
    mu_k = mu_k.reshape(B, nb * per_block, d)
    return ConceptIndex(groups=gi, centroid=F.normalize(mu_k.detach(), dim=-1), n=n_flat,
                        mu_k=mu_k, var=var.reshape(B, nb * per_block), mu_v=mu_v.reshape(B, nb * per_block, d),
                        z=z, block_of=block_of, c_doc=c_doc, labels=labels, block=block, per_block=per_block)


@torch.no_grad()
def build_concepts_sliced(k: torch.Tensor, v: torch.Tensor, doc: torch.Tensor, sink: torch.Tensor, *, block: int,
                          per_block: int, iters: int = 3, tau: float = 0.05, chunk: int = 256,
                          known: Optional[torch.Tensor] = None, centroid: bool = True,
                          ds: Optional[torch.Tensor] = None) -> Optional[ConceptIndex]:
    """`build_concepts` (no x, no given labels) computed `chunk` blocks at a time (2026-12-19, evaluation only).

    `known` [B, n, block] (any integer type; 2026-12-22, long sessions): the grouping of the row's first n blocks,
    kept from an earlier build of the same row when it was shorter (the streamed read's previous window, the cached
    decoder's last block end). A block's grouping depends only on its own keys and on which of them are valid, and
    neither changes when tokens are appended, so those blocks are not grouped again (the grouping is most of a
    build's time); their statistics and member links are computed from the kept labels as for every other block.
    `centroid` False: the unit mean keys are left out (an empty tensor): no read uses them (4 bytes a token and
    dimension, per pass, in a session that keeps every pass's index). `ds`: `doc_starts(doc)`, when the caller has
    it.

    Each block's grouping (farthest-point start, Sinkhorn rounds) and statistics depend only on that block's keys,
    and `groups_from_spans_sliced` gives the same member links, so the result is the whole-row build's, field for
    field (up to kernel-order rounding in the grouping's matmuls; tests/test_sliced_build.py). What changes is the
    peak memory of the streamed read past 4M: the whole-row build holds fp32 copies of every key and value, the unit
    keys, the [B, nb, block, K] one-hots and the grouping's [N, L, K] logits at once (with the group links ≈ 3.8 KB
    a token, ≈ 40 GB at 10M); sliced, those exist for one chunk of blocks."""
    B, S = doc.shape
    d = k.shape[-1]
    nb = (S - 1) // block - 1
    if nb <= 0:
        return None
    L = nb * block
    valid_all = ((doc >= 0) & ~sink)[:, :L]
    labels_l, n_l, muk_l, var_l, muv_l = [], [], [], [], []
    ar = torch.arange(per_block, device=k.device)
    n_known = 0
    if known is not None:
        if known.dim() != 3 or known.shape[0] != B or known.shape[2] != block:
            raise ValueError(f"known labels must be [B, n, {block}], got {tuple(known.shape)}")
        n_known = min(int(known.shape[1]), nb)
    cuts = list(range(0, n_known, chunk)) + list(range(n_known, nb, chunk)) + [nb]   # no chunk straddles n_known
    for b0, b1 in zip(cuts[:-1], cuts[1:]):
        n_c = b1 - b0
        kk = k[:, b0 * block:b1 * block, 0].float()
        vv = v[:, b0 * block:b1 * block, 0].float()
        if b1 <= n_known:
            labels = known[:, b0:b1].long()
        else:
            valid = valid_all[:, b0 * block:b1 * block]
            unit = F.normalize(kk, dim=-1).reshape(B * n_c, block, d)
            labels = concept_labels(unit, valid.reshape(B * n_c, block), per_block, iters=iters,
                                    tau=tau).view(B, n_c, block)
            del unit
        onehot = (labels[..., None] == ar).float()
        n = onehot.sum(2)
        inv = 1.0 / n.clamp_min(1.0)
        kb = kk.reshape(B, n_c, block, d)
        mu_k = torch.einsum("bnlk,bnld->bnkd", onehot, kb) * inv[..., None]
        sq = torch.einsum("bnlk,bnl->bnk", onehot, (kb ** 2).sum(-1)) * inv
        var = (sq - (mu_k ** 2).sum(-1)).clamp_min(0.0) / d
        mu_v = torch.einsum("bnlk,bnld->bnkd", onehot, vv.reshape(B, n_c, block, d)) * inv[..., None]
        labels_l.append(labels)
        n_l.append(n)
        muk_l.append(mu_k)
        var_l.append(var)
        muv_l.append(mu_v)
        del kk, vv, onehot, kb, sq
    labels = torch.cat(labels_l, 1)
    n = torch.cat(n_l, 1)
    mu_k = torch.cat(muk_l, 1)
    var = torch.cat(var_l, 1)
    mu_v = torch.cat(muv_l, 1)
    del labels_l, n_l, muk_l, var_l, muv_l
    db = doc[:, :L].reshape(B, nb, block)
    one_doc = (db == db[..., :1]).all(-1) & (db[..., 0] >= 0)
    blk_doc = torch.where(one_doc, db[..., 0], torch.full_like(db[..., 0], -1))
    c_doc = blk_doc.repeat_interleave(per_block, dim=1)
    n_flat = n.reshape(B, nb * per_block)
    c_doc = torch.where(n_flat > 0, c_doc, torch.full_like(c_doc, -1))
    block_of = torch.arange(nb, device=k.device).repeat_interleave(per_block)
    ds = doc_starts(doc) if ds is None else ds                                           # `ds`: the caller's
    g_close = ((block_of + 2) * block)[None].expand(B, -1).contiguous()
    gi = groups_from_spans_sliced(labels, [b * block for b in range(nb)], S=S, per_span=per_block, doc_start=ds,
                                  g_close=g_close, g_doc=torch.zeros_like(g_close), any_doc=True, sink=sink,
                                  chunk=chunk)
    mu_k = mu_k.reshape(B, nb * per_block, d)
    return ConceptIndex(groups=gi, centroid=F.normalize(mu_k, dim=-1) if centroid else mu_k.new_zeros((B, 0, d)),
                        n=n_flat, mu_k=mu_k,
                        var=var.reshape(B, nb * per_block), mu_v=mu_v.reshape(B, nb * per_block, d), z=None,
                        block_of=block_of, c_doc=c_doc, labels=labels, block=block, per_block=per_block)


def token_update(cidx: ConceptIndex, dv: torch.Tensor, S: int) -> torch.Tensor:
    """The reasoner's concept updates spread to the member tokens: [B, C, d] → [B, S, 1, d], zero for tokens outside
    the concept blocks and for sinks / padding."""
    B, C, d = dv.shape
    nb, blk = cidx.labels.shape[1], cidx.block
    cid = cidx.labels + (torch.arange(nb, device=dv.device) * cidx.per_block)[None, :, None]
    cid = torch.where(cidx.labels >= 0, cid, torch.full_like(cid, C)).reshape(B, nb * blk)
    padded = torch.cat([dv, torch.zeros_like(dv[:, :1])], dim=1)                       # index C = no update
    out = padded.gather(1, cid[..., None].expand(B, nb * blk, d))
    if S > nb * blk:
        out = torch.cat([out, torch.zeros(B, S - nb * blk, d, dtype=out.dtype, device=out.device)], dim=1)
    return out[:, :, None]


def summary_logit(q: torch.Tensor, cidx: ConceptIndex, *, variance: bool = True) -> torch.Tensor:
    """Each concept's estimated log attention mass for each query and head, the logit of its summary entry:
    log n + q·μ_k/√d + |q|² σ² / (2d). q [B, s, h, d] → [B, s, h, C] fp32 (−inf for empty concepts)."""
    d = q.shape[-1]
    qf = q.float()
    lg = torch.einsum("bshd,bcd->bshc", qf, cidx.mu_k.float()) / math.sqrt(d)
    lg = lg + torch.where(cidx.n > 0, cidx.n.clamp_min(1.0).log(), torch.full_like(cidx.n, -math.inf))[:, None, None]
    if variance:
        lg = lg + ((qf ** 2).sum(-1, keepdim=True) / (2 * d)) * cidx.var[:, None, None]
    return lg


@torch.no_grad()
def summary_log_scale(ds: torch.Tensor, S: int, block: int, sum_len: int) -> Optional[torch.Tensor]:
    """log ρ of each query's summaries (the length scale), ρ = min(1, N_train / N): N the keys in the concept blocks
    the query sees (blocks wholly inside its document, two or more blocks before its own), N_train that count at the
    end of a `sum_len` row. ds [B, S] document starts → [B, S] fp32, or None when `sum_len` ≤ 0 (off)."""
    if sum_len <= 0:
        return None
    n_train = max((sum_len - 1) // block - 1, 1) * block
    qi = torch.arange(S, device=ds.device)[None]
    first = (ds + block - 1) // block                                                  # first block of the document
    n = ((qi // block) - 1 - first).clamp_min(1) * block
    return torch.where(n > n_train, math.log(n_train) - n.float().log(), torch.zeros_like(n, dtype=torch.float32))


def set_concept_sum_len(model: nn.Module, sum_len: int) -> int:
    """Eval switch: the length scale of every concept read in `model` (0 = off), and of every E39 living read (the
    same scale on its summaries). Returns the layers changed."""
    n = 0
    for m in model.modules():
        for name in ("concept", "living"):
            c = getattr(m, name, None)
            if isinstance(c, dict) and "summaries" in c:
                c["sum_len"] = int(sum_len)
                n += 1
    return n


@torch.no_grad()
def concept_open_table(q: torch.Tensor, cidx: ConceptIndex, *, top_k: int, width: int, variance: bool = True,
                       chunk: int = 0) -> OpenTable:
    """Each query opens the concepts with the largest estimated attention mass (its summary logit, best query head),
    concepts of blocks two or more before its own, best first, until `top_k` member tokens (nn.exact_read.choose:
    members of the query's document only). The opened concepts leave the summary read. q [B, S, h, d]."""
    B, S, h, d = q.shape
    gi = cidx.groups
    C = cidx.n_concepts
    if chunk <= 0:
        chunk = max(128, min(1024, (1 << 25) // max(B * h * C, 1) // 128 * 128))
    tab = OpenTable(gi, B, S, cap=top_k)
    for s0 in range(0, S, chunk):
        s1 = min(S, s0 + chunk)
        qp = torch.arange(s0, s1, device=q.device)
        score = summary_logit(q[:, s0:s1], cidx, variance=variance).amax(2)              # [B, ch, C]
        visible = (gi.g_close[:, None, :] <= qp[None, :, None]) & torch.isfinite(score)
        ids, off = choose(torch.nan_to_num(score, neginf=-1e30), visible, gi, qp, m=width, cap=top_k,
                          raw_window=cidx.block)
        tab.add(s0, ids, off)
    return tab


# ------------------------------------------------------------------------------------------------ reasoner
class ConceptReasoner(nn.Module):
    """A few tied pre-norm transformer layers over the concept states, run `loops` times with the input added back
    each loop (input injection). A concept attends to concepts of its own and earlier blocks in its document.
    z [B, C, H] → value update [B, C, d] (zero at initialisation)."""

    def __init__(self, hidden: int, d_value: int, *, dim: int, layers: int, heads: int, loops: int):
        super().__init__()
        self.loops = max(1, int(loops))
        self.inp = nn.Linear(hidden, dim, bias=False)
        self.blocks = nn.ModuleList()
        for _ in range(int(layers)):
            self.blocks.append(nn.ModuleDict(dict(
                n1=nn.RMSNorm(dim), qkv=nn.Linear(dim, 3 * dim, bias=False), o=nn.Linear(dim, dim, bias=False),
                n2=nn.RMSNorm(dim), up=nn.Linear(dim, 4 * dim, bias=False), down=nn.Linear(4 * dim, dim, bias=False))))
        self.heads = int(heads)
        self.norm = nn.RMSNorm(dim)
        self.out = nn.Linear(dim, d_value, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, z: torch.Tensor, block_of: torch.Tensor, c_doc: torch.Tensor,
                loops: Optional[int] = None) -> torch.Tensor:
        B, C, _ = z.shape
        u = self.inp(z)
        ok = (c_doc >= 0)
        mask = ((block_of[None, :, None] >= block_of[None, None, :]) & (c_doc[:, :, None] == c_doc[:, None, :])
                & ok[:, :, None] & ok[:, None, :])
        mask = mask | torch.eye(C, dtype=torch.bool, device=z.device)[None]            # no empty rows
        h = torch.zeros_like(u)
        for _ in range(int(loops or self.loops)):
            h = h + u                                                                  # input injection
            for blk in self.blocks:
                a = blk["qkv"](blk["n1"](h)).view(B, C, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
                o = F.scaled_dot_product_attention(a[0], a[1], a[2], attn_mask=mask[:, None])
                h = h + blk["o"](o.transpose(1, 2).reshape(B, C, -1))
                h = h + blk["down"](F.silu(blk["up"](blk["n2"](h))))
        return self.out(self.norm(h))


# ------------------------------------------------------------------------------------------------ decoder read
def _chosen_lookup(opened: Optional[OpenTable]):
    """(b, q, c) → bool, c chosen by q (opened at least partly). None when nothing is opened."""
    if opened is None:
        return None
    parts, qc = _split_queries(opened.T)
    cap = int(opened.cap)
    G = int(opened.T.shape[-1])

    def chosen(b, q, c):
        c = torch.clamp(c, 0, G - 1)
        if len(parts) == 1:
            t = parts[0][b, q, c]
        else:
            t = None
            for ci, P in enumerate(parts):
                vv = P[b, torch.clamp(q - ci * qc, 0, int(P.shape[1]) - 1), c]
                t = vv if t is None else torch.where(q >= ci * qc, vv, t)
        return t.to(torch.int32) < cap

    return chosen


def attend_concepts(q, k, v, *, cidx: Optional[ConceptIndex], dv: Optional[torch.Tensor], doc, key_valid, backend,
                    opened: Optional[OpenTable], sink: torch.Tensor, ds: torch.Tensor, n_sinks: int,
                    summaries: bool = True, variance: bool = True, dv_tok: Optional[torch.Tensor] = None,
                    sum_len: int = 0, block: int = 512):
    """The decoder's read: sinks ‖ block-aligned window ‖ opened members ‖ concept summaries, one softmax.
    q [B,S,h,d], k/v [B,S,1,d], doc [B,S] (−1 = pad), sink [B,S] bool, ds [B,S] document starts. Returns [B,S,h,d].
    `sum_len` > 0: the length scale (module docstring), log ρ added to every summary logit of the query.

    With the reasoner (`dv` [B,C,d] per concept, `dv_tok` [B,S,1,d] the same spread to the member tokens), every
    read from memory carries the reasoned update: summaries get μ_v + dv, and older tokens (previous block, sinks,
    opened members) get v + dv_tok. The query's own block is read from a second, raw copy of its keys and values: a
    token's update draws on its whole block, which is in the future of the queries inside that block.

    KV layout: [raw tokens with the update (S) ‖ raw tokens, own block only (S, with the reasoner) ‖ summaries (C)]."""
    from nn.exact_read import dense_open

    B, S, h, d = q.shape
    g = k.shape[2]
    blk = cidx.block if cidx is not None else int(block)   # `block`: the window's block size when there are no concepts
    use_sum = summaries and cidx is not None
    C = cidx.n_concepts if use_sum else 0
    two = dv_tok is not None
    off_sum = 2 * S if two else S
    v1 = v + dv_tok.to(v.dtype) if two else v
    Ks, Vs = [k], [v1]
    if two:
        Ks.append(k)
        Vs.append(v)
    if use_sum:
        vs = cidx.mu_v if dv is None else cidx.mu_v + dv.to(cidx.mu_v.dtype)
        Ks.append(cidx.mu_k[:, :, None].to(k.dtype))
        Vs.append(vs[:, :, None].to(v.dtype))
        # The bias terms are read by flex's score_mod as captured buffers. They carry no gradient: a captured
        # buffer's gradient is accumulated with atomic adds, and every query and head adds into the same few
        # summary entries (E37 stage 0, 2026-11-07: 4× slower than the LSA arm at 4k, 8.5× at 16k with gradients
        # on them). The summaries' keys and values, which carry the read's gradient, are ordinary K / V entries.
        logn = torch.where(cidx.n > 0, cidx.n.clamp_min(1.0).log(), torch.zeros_like(cidx.n)).detach().contiguous()
        vhalf = ((0.5 * cidx.var) if variance else torch.zeros_like(cidx.var)).detach().contiguous()
        qn2 = ((q.detach().float() ** 2).sum(-1).transpose(1, 2) / d).contiguous()       # [B, h, S]
        c_from = ((cidx.block_of + 2) * blk)[None].expand(B, -1).to(torch.int32).contiguous()
        c_doc = cidx.c_doc.to(torch.int32).contiguous()
    logrho = summary_log_scale(ds, S, blk, sum_len) if use_sum else None                # [B, S] or None
    K, V = (torch.cat(Ks, dim=1), torch.cat(Vs, dim=1)) if len(Ks) > 1 else (k, v1)
    KV = K.shape[1]
    qt, kt, vt = (t.transpose(1, 2) for t in (q, K, V))
    doc32 = doc.to(torch.int32)
    sk = sink.to(torch.int32)
    if backend == "flex":
        return _attend_concepts_flex(q, k, v, K=K, V=V, cidx=cidx, use_sum=use_sum, two=two, doc32=doc32, sk=sk,
                                     ds=ds, n_sinks=n_sinks, key_valid=key_valid, opened=opened, blk=blk, C=C,
                                     logn=logn if use_sum else None, vhalf=vhalf if use_sum else None,
                                     qn2=qn2 if use_sum else None, c_from=c_from if use_sum else None,
                                     c_doc=c_doc if use_sum else None, logrho=logrho)
    # reference path (CPU / MPS tests): the same rule as a dense mask and an additive bias
    if g != h:
        kt = kt.repeat_interleave(h // g, dim=1)
        vt = vt.repeat_interleave(h // g, dim=1)
    qi = torch.arange(S, device=q.device)[:, None]
    j = torch.arange(S, device=q.device)[None, :]
    own_lo = (qi // blk) * blk
    same = (doc[:, :, None] == doc[:, None, :]) & (doc[:, :, None] >= 0)
    keep = (j >= own_lo - blk)[None] | sink[:, None, :]
    if opened is not None:
        keep = keep | dense_open(opened.T, opened.index.codes, cap=opened.cap, raw_window=blk)
    if two:
        keep = keep & (j < own_lo)[None]
    eye = torch.eye(S, dtype=torch.bool, device=q.device)[None]
    mask = (j <= qi)[None] & same & keep
    if key_valid is not None:
        mask = mask & (key_valid.bool()[:, None, :] | eye)
    parts = [mask]
    if two:
        m2 = (j <= qi)[None] & same & (j >= own_lo)[None]
        if key_valid is not None:
            m2 = m2 & (key_valid.bool()[:, None, :] | eye)
        parts.append(m2)
    bias = torch.zeros(B, h, S, KV, device=q.device, dtype=torch.float32)
    if use_sum:
        cf = c_from.long()
        vis = ((qi >= cf[:, None, :]) & (cidx.c_doc[:, None, :] == doc[:, :, None]) & (doc[:, :, None] >= 0))
        if opened is not None:
            vis = vis & ~(opened.T[:, :, :C].to(torch.int32) < int(opened.cap))
        parts.append(vis)
        bias[..., off_sum:] = logn[:, None, None, :] + qn2[..., None] * vhalf[:, None, None, :]
        if logrho is not None:
            bias[..., off_sum:] += logrho[:, None, :, None]
    mask = torch.cat(parts, dim=-1)
    empty = ~mask.any(-1)                                                              # padding queries read nothing
    bias = bias.masked_fill(~(mask | empty[..., None])[:, None], float("-inf"))
    out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=bias.to(qt.dtype))
    return out.masked_fill(empty[:, None, :, None], 0.0).transpose(1, 2)


def _attend_concepts_flex(q, k, v, *, K, V, cidx, use_sum, two, doc32, sk, ds, n_sinks, key_valid, opened, blk, C,
                          logn, vhalf, qn2, c_from, c_doc, logrho=None):
    """Flex path in two calls merged by their log-sum-exp: (1) the raw tokens (window, sinks, opened members, and
    the own-block raw copy with the reasoner), no score_mod — the LSA arm's kernel shape; (2) the concept summaries
    only, with the bias in score_mod. One score_mod over the whole key range made the forward 4.4× slower than the
    LSA arm (E37 stage 0, 2026-11-07): it gathers its buffers for every raw entry too. Exact: the merge is the
    single softmax over both. The length scale (`logrho` [B, S], one value per query) enters at the merge: adding
    log ρ to the summary call's log-sum-exp equals adding it to every summary logit."""
    from torch.nn.attention.flex_attention import AuxRequest

    from nn.perceiver_ar_lm import _chunked_block_mask, _CHUNKED_MASK_PAIRS, _get_flex, compiled_block_mask

    B, S, h, d = q.shape
    g = k.shape[2]
    flex = _get_flex()
    nraw = 2 * S if two else S
    qt = q.transpose(1, 2).contiguous()
    o1, l1 = flex_raw_call(q, k, K[:, :nraw], V[:, :nraw], two=two, doc32=doc32, sk=sk, ds=ds, n_sinks=n_sinks,
                           key_valid=key_valid, opened=opened, blk=blk)
    if not use_sum:
        return o1.transpose(1, 2)
    Ks, Vs = K[:, nraw:], V[:, nraw:]
    chosen = _chosen_lookup(opened)

    def spred(b, hh, qi, c):
        vis = (qi >= c_from[b, c]) & (c_doc[b, c] == doc32[b, qi]) & (doc32[b, qi] >= 0)
        if chosen is not None:
            vis = vis & ~chosen(b, qi, c)
        return vis

    def smod(score, b, hh, qi, c):
        return score + logn[b, c] + qn2[b, hh, qi] * vhalf[b, c]

    if S * C > _CHUNKED_MASK_PAIRS:
        bm2 = _chunked_block_mask(spred, B=B, Q_LEN=S, KV_LEN=C, device=q.device)
    else:
        bm2 = compiled_block_mask(spred, B=B, Q_LEN=S, KV_LEN=C, device=q.device)
    o2, aux2 = flex(qt, Ks.transpose(1, 2).contiguous(), Vs.transpose(1, 2).contiguous(), block_mask=bm2,
                    score_mod=smod, enable_gqa=(g != h), return_aux=AuxRequest(lse=True))
    return merge_calls(o1, l1, o2, aux2.lse, logrho, q.dtype).transpose(1, 2)


def flex_raw_call(q, k, Kr, Vr, *, two: bool, doc32, sk, ds, n_sinks: int, key_valid, opened, blk: int):
    """The raw-token flex call of the concept read (and of E39's living read): sinks ‖ the block-aligned window (the
    query's `blk`-token block and the one before) ‖ the opened members, no score_mod. q [B,S,h,d], k [B,S,g,d] (only
    its head count is read), Kr / Vr [B, S or 2S, g, d] (2S with the reasoner: the second copy holds the query's own
    block), doc32 / sk [B,S] int32 (document ids, sink flags), ds [B,S] document starts. Returns the output
    [B,h,S,d] and its log-sum-exp [B,h,S] (−inf for a query that reads nothing)."""
    from torch.nn.attention.flex_attention import AuxRequest

    from nn.exact_read import open_term
    from nn.perceiver_ar_lm import _band_block_mask, _get_flex

    B, S, h, d = q.shape
    g = k.shape[2]
    flex = _get_flex()
    nraw = 2 * S if two else S
    qt = q.transpose(1, 2).contiguous()
    term = open_term(opened.T, opened.index.codes, cap=opened.cap, raw_window=blk) if opened is not None else None

    def pred(b, hh, qi, j):
        own_lo = (qi // blk) * blk
        jr = torch.clamp(j, max=S - 1)
        same = (doc32[b, jr] == doc32[b, qi]) & (doc32[b, qi] >= 0)
        keep = (jr >= own_lo - blk) | (sk[b, jr] > 0)
        if term is not None:
            keep = keep | term(b, qi, jr)
        if two:
            keep = keep & (jr < own_lo)                                                # own block: second copy
        ok = (jr <= qi) & same & keep & (j < S)
        if key_valid is not None:
            ok = ok & (key_valid[b, jr] | (jr == qi))
        if two:
            j2 = torch.clamp(j - S, 0, S - 1)
            ok2 = ((j >= S) & (j2 <= qi) & (j2 >= own_lo) & (doc32[b, j2] == doc32[b, qi]) & (doc32[b, qi] >= 0))
            if key_valid is not None:
                ok2 = ok2 & (key_valid[b, j2] | (j2 == qi))
            ok = ok | ok2
        return ok

    nqb = -(-S // 128)
    first_q = torch.arange(nqb, device=q.device) * 128
    q_hi = torch.clamp(first_q + 127, max=S - 1)
    extra = [torch.stack([ds[:, first_q] // 128,
                          torch.clamp(ds[:, first_q] + max(n_sinks - 1, 0), max=S - 1) // 128], dim=-1)]
    if opened is not None:
        extra.append(opened.extra_blocks())
    if two:  # the own block in the second copy: KV blocks from S + own-block start to S + the block's last query
        E = (blk + 127) // 128 + 2
        lo = (S + (first_q // blk) * blk) // 128
        hi = (S + q_hi) // 128
        ids2 = lo[:, None] + torch.arange(E, device=q.device)[None]
        extra.append(torch.where(ids2 <= hi[:, None], ids2, torch.full_like(ids2, -1))[None].expand(B, -1, -1))
    bm = _band_block_mask(pred, B=B, Q_LEN=S, KV_LEN=nraw, window=2 * blk, causal=True, device=q.device,
                          extra_blocks=torch.cat(extra, dim=-1))
    o1, aux1 = flex(qt, Kr.transpose(1, 2).contiguous(), Vr.transpose(1, 2).contiguous(), block_mask=bm,
                    enable_gqa=(g != h), return_aux=AuxRequest(lse=True))
    return o1, aux1.lse


def merge_calls(o1, l1, o2, l2, logrho, dtype, return_share: bool = False):
    """The single softmax over two flex calls' keys, from their outputs o [B,h,S,d] and log-sum-exps l [B,h,S]:
    (o1·e^l1 + o2·e^l2) / (e^l1 + e^l2). `logrho` [B,S] (the length scale) is added to the second call's
    log-sum-exp, which equals adding it to every one of its logits. Returns [B,h,S,d] in `dtype`
    (`return_share`: also the second call's share of the weight [B,h,S], 0 where nothing is read)."""
    l1, l2 = l1.float(), l2.float()                                                    # [B, h, S]
    if logrho is not None:
        l2 = l2 + logrho[:, None, :]
    # A padding query (document id −1, e.g. RULER's left padding and the generator's future slots) reads nothing in
    # either call: both lse are −inf, and an unguarded merge gave 0/0 = NaN there, which reached the real tokens
    # through 0 × NaN in the next layers' attention tiles (E37 RULER, 2026-11-08: every answer garbage). It reads
    # zero, as flex gives the other arms' fully masked rows.
    m = torch.maximum(l1, l2)
    w1 = torch.where(torch.isfinite(l1), torch.exp(l1 - m), torch.zeros_like(l1))
    w2 = torch.where(torch.isfinite(l2), torch.exp(l2 - m), torch.zeros_like(l2))
    den = w1 + w2
    out = (o1.float() * w1[..., None] + o2.float() * w2[..., None]) / den.clamp_min(1e-30)[..., None]
    out = torch.where((den > 0)[..., None], out, torch.zeros_like(out)).to(dtype)
    if return_share:
        return out, (w2 / den.clamp_min(1e-30)).detach()
    return out
