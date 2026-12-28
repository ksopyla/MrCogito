"""E41 — the concept tree: several levels of summaries over the concept memory, a top-down read, a reasoner.

Spec: docs/experiments_specs/ahead/E41_tree_concept_model.md · plan: E41_plan.md.

Built on the concept read (nn/concept_memory.py, `par_global_read = "concept"`); selected with
`par_global_read = "tree"`. Three parts:

1. **The tree (writer).** Level 1 is the concept read's concepts (`ConceptIndex`: `per_block` content groups per
   closed `block`-key block, links to member tokens, the statistics n, μ_k, σ², μ_v, mean state z). Level 2 groups a
   block's concepts into `probes` nodes by content (the same balanced k-means, on the concepts' unit mean keys);
   level ℓ + 1 groups the `fan · probes` nodes of `fan` neighbouring level-ℓ containers into `probes` nodes. A
   container of level ℓ ≥ 2 spans `fan^(ℓ−2)` blocks. Statistics add, so a node's n, μ_k, σ², μ_v and z are exact
   sums over its member tokens; no weights. A container that holds more than one document is never built (its
   children stay roots). An entry may be read by queries at positions ≥ `frm` (its container's last block + 2
   blocks, the concept read's rule).

2. **The read.** Per query, top-down: the readable nodes of a level are the roots (their parent cannot be read
   yet) and the children of followed nodes; the best `follow` of them (by estimated attention mass) are followed,
   every other one is read as one summary entry with the concept read's logit log n + q·μ_k/√d + |q|² σ² / (2d).
   At level 1 the concept read's choice opens member tokens up to `top_k`. Every past token of the document is
   represented once: in the window, opened, or inside exactly one summary. With every node followed the read is
   the concept read, exactly (tests T2). Two scores for the choice: `descent` (a node's own estimate) and
   `lookahead` (the log-sum-exp of its concepts' estimates: the flat read's routing; costs the concept read's
   choice, so it is for rows up to about 128k).

3. **The reasoner** (`TreeReasoner`): a small looped transformer over the nodes of level ≥ 2. A node attends to
   nodes of its document that became readable no later than itself. It writes, zero at initialisation: a key and a
   value correction for every node (level-1 concepts through their parent and their own state), a plan vector per
   block (added to the token stream of the blocks that may read it), and the next-concept prediction.

Training signals carried by this module (each off by default):
- **closed-book rows** (`row_reads`): a row's read is drawn from {as normal, bounded tree read, cut at a level};
- **next concept** (`NextConcept`): the reasoner's pooled state after block b predicts the code histograms of block
  b + 1's level-2 nodes and concepts; codes are the nearest entries of a slowly updated codebook over a fixed random
  projection of the node states (BEST-RQ targets with NCM's EMA codebook);
- **route** (`route_loss`): a node's own estimate regresses the log-sum-exp of its concepts' estimates.

Shapes at 150M, 64k row: S = 65,536, 126 closed blocks; level 1: 8,064 concepts; level 2: 1,008; level 3 (4k
containers): 120; level 4 (32k): 8; q [B, S, 14, 64], k / v [B, S, 1, 64], z [B, E, 896].
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import NamedTuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from nn.concept_memory import ConceptIndex, concept_labels, summary_log_scale
from nn.exact_read import OpenTable, choose

BIG = 1 << 30
# For scripts that ask where a read went (None: off; nothing in training or the tests sets it). A dict
# {"q0": first query position watched, "pos": LongTensor [T] of source positions, "log": []}: every call of the
# top-down read appends (the watched queries' positions [n], whether each source position was opened for each of
# them [B, n, T], how many tokens each of them opened [B, n]). With a "mass" list in it, every call also appends
# the watched queries' attention by part (`_watch_mass`). scripts/e41_needle_why.py.
# With "oracle": True (2026-12-06, a ceiling, evaluation only), the scan of the top-down read gives the watched
# queries the concepts whose best member token scores highest for them by its own key (the largest over the heads),
# among every concept they may open, instead of the summaries' estimate: the choice perfect summaries would make.
WATCH: Optional[dict] = None
# How the walk down pools a node's estimates over a query's heads when it picks the nodes it follows (levels 2 and
# up; 2026-12-27, a test-time switch: what is read, the tokens opened and the summaries' logits are unchanged).
# A query follows one set of nodes for all its heads. "max" (as trained): the largest raw estimate over the heads, so
# a head whose estimates run high takes the places of the others. "norm": each head's estimates less its own largest
# among the level's candidates, then the largest over the heads (every head's favourite ranks first). "mass": the log
# of the summed share the heads would give the node among the level's candidates (log Σ_h softmax_h).
ROUTE_HEADS = os.environ.get("TREE_ROUTE_HEADS", "max")


def _pool_heads(lg: torch.Tensor, cand: torch.Tensor, seen: Optional[torch.Tensor] = None) -> torch.Tensor:
    """lg [B, ch, h, N] the nodes' estimates, cand [B, ch, N] the query's candidates → [B, ch, N] the score that
    ranks them for following (`ROUTE_HEADS`). seen [B, ch, h] (heads by mass, `ROUTE_SHARE` "seen"): the mass each
    head gave the nodes the walk set aside above, added to the candidates' in each head's total."""
    if ROUTE_HEADS == "max":
        return lg.amax(2)
    x = lg.masked_fill(~cand[:, :, None, :], -math.inf)
    if ROUTE_HEADS == "norm":  # every head's favourite scores 0: the raw largest breaks the ties (a top-k and a
        m = x.amax(-1, keepdim=True)  # threshold must pick the same nodes)
        return (lg - torch.where(torch.isfinite(m), m, torch.zeros_like(m))).amax(2) + 1e-4 * lg.amax(2)
    if ROUTE_HEADS == "mass":
        z = torch.logsumexp(x, -1, keepdim=True)
        if seen is not None:
            z = torch.logsumexp(torch.cat([z, seen[..., None]], -1), -1, keepdim=True)
        return torch.logsumexp(lg - torch.where(torch.isfinite(z), z, torch.zeros_like(z)), 2)
    raise ValueError(f"ROUTE_HEADS: max | norm | mass, not {ROUTE_HEADS!r}")


# The exact ranking (2026-12-27, a test-time switch of the dense bounded read, `tree_read_sparse`): the walk down
# follows the nodes by the mass their concepts hold for each head (every concept's own estimate, the products the
# scan makes, summed up the tree), pooled over the heads by `ROUTE_HEADS` ("max": the largest; otherwise each head's
# share of its own mass at the level, summed over the heads). What is read, the tokens opened and the summaries'
# logits are unchanged; only which nodes are followed. `EXACT_ELEMS`: concept scores held at once.
ROUTE_EXACT = False
EXACT_ELEMS = 1 << 25
EXACT_WINDOW = 2048  # the walk's scoring table: queries a call at least (`tree_read_sparse`'s `ex_rows`)
# `EXACT_COMPILE` (2026-12-28): on CUDA, each head's concept scores and their sums into the level-2 nodes run as one
# torch.compile'd function (`_concept_sums`): the visibility, the size term, the log-sum-exp and the scatter fuse
# into two passes over the [queries, concepts] table instead of about ten. The same numbers up to float rounding.
# TREE_EXACT_COMPILE=0 keeps the eager path.
EXACT_COMPILE = os.environ.get("TREE_EXACT_COMPILE", "1").strip() not in ("0", "")
# The lookahead ranking (2026-12-27, the same kind of switch): a node is followed by the mass its children's own
# estimates hold (log Σ exp of each child's log n + q·key/√d + |q|² σ²/2d), one level down instead of all the way
# to the concepts; at level 2 the children are the concepts, so it equals the exact ranking there. The read the
# walk down could make without the scan (the children of the nodes it may follow), measured here over every node.
# An int n ≥ 1 looks n levels down (True = 1): a node scored by its descendants n levels below, summed up.
ROUTE_LOOK = False
# Training with these rankings (2026-12-28): the switches are module settings, so a training process sets them from
# its environment before any read — TREE_ROUTE_HEADS (max | norm | mass) and TREE_ROUTE_LOOK (n ≥ 1 levels down) —
# and says so once on stderr. A row trained this way reads as the tests read with the same switches (the walk down,
# `tree_read_sparse`); the scan is the config's own (`tree_scan`).
if os.environ.get("TREE_ROUTE_LOOK", "").strip() not in ("", "0"):
    ROUTE_LOOK = int(os.environ["TREE_ROUTE_LOOK"])
    if ROUTE_LOOK < 1:
        raise ValueError(f"TREE_ROUTE_LOOK: n ≥ 1 levels down, not {ROUTE_LOOK}")
if ROUTE_HEADS not in ("max", "norm", "mass"):
    raise ValueError(f"TREE_ROUTE_HEADS: max | norm | mass, not {ROUTE_HEADS!r}")
# `ROUTE_SHARE` (2026-12-28, test time, with ROUTE_EXACT / ROUTE_LOOK and heads by mass): over what each head's share
# of the mass is taken. "level": every node of the level the query may read (a pass over every concept, as built);
# "cand": the query's candidates at the level only (what a walk that scores only its candidates can know: the
# per-chunk walk for 10M). "seen" (2026-12-28): the candidates and the mass the head gave the nodes the walk set aside
# at the levels above (read as summaries, not followed): with exact masses that is the level's total again (every
# node of the level the query may read lies under a node the walk scored), and it costs no pass over the level.
# TREE_ROUTE_SHARE sets it from the environment.
ROUTE_SHARE = os.environ.get("TREE_ROUTE_SHARE", "level")
if ROUTE_SHARE not in ("level", "cand", "seen"):
    raise ValueError(f"TREE_ROUTE_SHARE: level | cand | seen, not {ROUTE_SHARE!r}")
# `ROUTE_LOCAL` (2026-12-28, test time, TREE_ROUTE_LOCAL=1): the walk's lookahead (`ROUTE_LOOK`) scored at each
# level's candidates only (`local_node_mass`, the union of a chunk's candidates' subtrees) instead of a table over
# every node (`exact_node_mass`): the same choices (with heads by max, or by mass with `ROUTE_SHARE` "cand"), at a
# cost that follows the candidates, not the length (the read past 1M).
ROUTE_LOCAL = os.environ.get("TREE_ROUTE_LOCAL", "").strip() not in ("", "0")
# How `local_node_mass` shares its products: "group" — neighbouring queries share the union of their candidates'
# subtrees (`LOCAL_GROUP`); "anchor" (2026-12-28) — each candidate is scored with its siblings under their parent
# (the anchor), for the queries that hold that parent's children, so a query pays only for its own subtrees (the
# union of neighbours' grows with the length: 104k concepts a query at 1M against 31k of its own).
# TREE_ROUTE_LOCAL=anchor picks it.
LOCAL_MODE = "anchor" if os.environ.get("TREE_ROUTE_LOCAL", "").strip() == "anchor" else "group"
if "TREE_ROUTE_LOOK" in os.environ or "TREE_ROUTE_HEADS" in os.environ or "TREE_ROUTE_SHARE" in os.environ \
        or "TREE_ROUTE_LOCAL" in os.environ:
    print(f"concept_tree: ROUTE_LOOK = {ROUTE_LOOK}, ROUTE_HEADS = {ROUTE_HEADS}, ROUTE_SHARE = {ROUTE_SHARE}"
          f"{f', ROUTE_LOCAL = {LOCAL_MODE}' if ROUTE_LOCAL else ''} (from the environment)", file=sys.stderr)
# The box ranking (2026-12-27, the same kind of switch; Quest's page bound, arXiv 2406.10774, on the tree): a node is
# followed by an upper bound of its best member concept's q·key/√d, Σ_i max(q_i·lo_i, q_i·hi_i)/√d, with lo / hi the
# per-dimension least / largest key among the concepts under it. Two keys a node, no training, a score of the node
# alone (as cheap as its own estimate): a bound on what it holds at most, where the own estimate guesses the mean.
ROUTE_BOX = False
# A width that grows with the length read (2026-12-27, a test-time switch of `tree_read_sparse`): (base, ref) — a
# query at position p follows at most floor(base · max(1, p / ref)) nodes a level, within the read's own bound
# (`tree_follow`, which must be the largest it may reach). None: the read's own bound for every query.
ROUTE_WIDTH: Optional[tuple] = None
# Per-level widths (2026-12-28, a test-time switch of `tree_read_sparse`): {level: n} — at that level every query may
# follow n nodes instead of the read's own bound. The walk's first cut moves up a level each time the text grows 8×
# (at 2M the 64 followed nodes are 64 of ≈ 112 at level 5, whose nodes hold ≈ 4k concepts each, where at 1M every
# level-5 node is followed): this widens chosen levels only. TREE_ROUTE_FOLLOW="5:4096,6:4096" sets it.
ROUTE_FOLLOW: Optional[dict] = None
if os.environ.get("TREE_ROUTE_FOLLOW", "").strip():
    try:
        ROUTE_FOLLOW = {int(a): int(b) for a, b in (p.split(":") for p in os.environ["TREE_ROUTE_FOLLOW"].split(","))}
    except ValueError:
        raise ValueError(f"TREE_ROUTE_FOLLOW: level:n pairs, not {os.environ['TREE_ROUTE_FOLLOW']!r}") from None
    if any(a < 2 or b < 1 for a, b in ROUTE_FOLLOW.items()):
        raise ValueError(f"TREE_ROUTE_FOLLOW: levels ≥ 2 and widths ≥ 1, not {ROUTE_FOLLOW}")
    print(f"concept_tree: ROUTE_FOLLOW = {ROUTE_FOLLOW} (from the environment)", file=sys.stderr)


def _lse_into(x: torch.Tensor, place: torch.Tensor, n_out: int) -> torch.Tensor:
    """x [B, s, M] (−inf = absent), place [B, M] long in [−1, n_out) → [B, s, n_out]: log Σ exp of x over each place."""
    m = x.amax(-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    e = torch.exp(x - m)
    dst = torch.where(place >= 0, place, torch.full_like(place, n_out))[:, None, :].expand_as(e)
    acc = torch.zeros(*x.shape[:-1], n_out + 1, device=x.device, dtype=x.dtype).scatter_add_(2, dst, e)
    return torch.log(acc[..., :n_out]) + m


def _child_places(tree: "TreeIndex") -> dict:
    """{level ≥ 2: [B, n_children] each child's place among its parent's level (−1: no parent)}."""
    off = [int(o) for o in tree.off]
    plc = {}
    for lv in range(2, len(off)):
        lo_c, hi_c = off[lv - 2], off[lv - 1]
        p = tree.par[:, lo_c:hi_c] - off[lv - 1]
        plc[lv] = torch.where(tree.pfrm[:, lo_c:hi_c] < BIG, p, torch.full_like(p, -1))
    return plc


@torch.no_grad()
def box_bounds(tree: "TreeIndex", keys_c: torch.Tensor) -> tuple:
    """keys_c [B, C1, d] the concepts' keys (any scale) → lo, hi [B, E − C1, d]: per node of levels ≥ 2, the least /
    largest of each key dimension over the non-empty concepts under it (0 for a node with none)."""
    off = [int(o) for o in tree.off]
    B, C1, d = keys_c.shape
    full = tree.n[:, :C1, None] > 0
    lo_p = keys_c.float().masked_fill(~full, math.inf)
    hi_p = keys_c.float().masked_fill(~full, -math.inf)
    plc = _child_places(tree)
    los, his = [], []
    for lv in range(2, len(off)):
        n_out = off[lv] - off[lv - 1]
        dst = torch.where(plc[lv] >= 0, plc[lv], torch.full_like(plc[lv], n_out))[:, :, None].expand(-1, -1, d)
        lo_p = torch.full((B, n_out + 1, d), math.inf, device=keys_c.device).scatter_reduce_(
            1, dst, lo_p, "amin")[:, :n_out]
        hi_p = torch.full((B, n_out + 1, d), -math.inf, device=keys_c.device).scatter_reduce_(
            1, dst, hi_p, "amax")[:, :n_out]
        los.append(lo_p)
        his.append(hi_p)
    lo, hi = torch.cat(los, 1), torch.cat(his, 1)
    ok = torch.isfinite(lo) & torch.isfinite(hi)
    return lo.masked_fill(~ok, 0.0), hi.masked_fill(~ok, 0.0)


@torch.no_grad()
def box_node_score(q: torch.Tensor, qp: torch.Tensor, qd: torch.Tensor, tree: "TreeIndex", lo: torch.Tensor,
                   hi: torch.Tensor, pool: str) -> torch.Tensor:
    """`ROUTE_BOX`: q [B, ch, h, d] (fp32), lo / hi [B, E − C1, d] from `box_bounds` of the keys / √d → [B, ch, E − C1]
    each node's bound Σ_i max(q_i lo_i, q_i hi_i), pooled over the heads as `exact_node_mass` pools (−inf where the
    query may not read the node)."""
    B, ch, h, _ = q.shape
    off = [int(o) for o in tree.off]
    Lv, C1, E = len(off) - 1, off[1], off[-1]
    out = torch.full((B, ch, E - C1), -math.inf, device=q.device)
    if Lv < 2:
        return out
    loT, hiT = lo.float().transpose(1, 2).contiguous(), hi.float().transpose(1, 2).contiguous()
    sub = max(1, min(ch, EXACT_ELEMS // max(E - C1, 1)))
    for a0 in range(0, ch, sub):
        a1 = min(ch, a0 + sub)
        qs, qpp, qdd = q[:, a0:a1].float(), qp[a0:a1], qd[:, a0:a1]
        vis = ((tree.frm[:, None, C1:] <= qpp[None, :, None]) & (tree.n[:, None, C1:] > 0)
               & (tree.doc[:, None, C1:] == qdd[..., None]))
        pooled = None
        with torch.autocast(device_type=q.device.type, enabled=False):
            for hh in range(h):
                qh = qs[:, :, hh]
                t = (torch.bmm(qh.clamp_min(0.0), hiT) + torch.bmm(qh.clamp_max(0.0), loT)).masked_fill(~vis, -math.inf)
                if pool == "max":
                    pooled = t if pooled is None else torch.maximum(pooled, t)
                    continue
                sh = []
                for lv in range(2, Lv + 1):
                    u = t[..., off[lv - 1] - C1:off[lv] - C1]
                    z = torch.logsumexp(u, -1, keepdim=True)
                    sh.append(u - torch.where(torch.isfinite(z), z, torch.zeros_like(z)))
                sh = torch.cat(sh, -1)
                pooled = sh if pooled is None else torch.logaddexp(pooled, sh)
        out[:, a0:a1] = pooled
    return out


@torch.no_grad()
def _concept_sums(qh: torch.Tensor, keys1: torch.Tensor, ln1: torch.Tensor, frm1: torch.Tensor, n1: torch.Tensor,
                  doc1: torch.Tensor, qpp: torch.Tensor, qdd: torch.Tensor, place: torch.Tensor,
                  n_out: int) -> torch.Tensor:
    """One head's exact mass of each level-2 node. qh [B, s, d (+1)] the queries, keys1 [B, d (+1), C1] the concepts'
    keys / √d (and variances), ln1 / frm1 / n1 / doc1 [B, C1] the concepts' log sizes, first readers, sizes and
    documents, qpp [s] / qdd [B, s] the queries' positions and documents, place [B, C1] each concept's node among
    level 2 (−1: none) → [B, s, n_out]: log Σ exp of (q·k + log n) over the node's concepts the query may read."""
    vis = (frm1[:, None, :] <= qpp[None, :, None]) & (n1[:, None, :] > 0) & (doc1[:, None, :] == qdd[..., None])
    x = (torch.bmm(qh, keys1) + ln1[:, None, :]).masked_fill(~vis, -math.inf)
    return _lse_into(x, place, n_out)


_COMPILED: dict = {}


def _concept_sums_compiled():
    if "sums" not in _COMPILED:
        _COMPILED["sums"] = torch.compile(_concept_sums, dynamic=True)
    return _COMPILED["sums"]


def _fused_exact(qa: torch.Tensor) -> bool:
    return bool(EXACT_COMPILE) and qa.is_cuda


def exact_node_mass(qa: torch.Tensor, qp: torch.Tensor, qd: torch.Tensor, tree: "TreeIndex", keys1: torch.Tensor,
                    logn: torch.Tensor, pool: str, keys_nodes: Optional[torch.Tensor] = None,
                    depth: int = 1) -> torch.Tensor:
    """For every node of levels ≥ 2: the mass its concepts hold for each query (log Σ exp of their own estimates per
    head), pooled over the heads ("max", or "mass": log Σ_h of each head's share of its own mass at the level; "none":
    each head's own, [B, ch, h, E − C1], for `ROUTE_SHARE` "cand").
    qa [B, ch, h, d (+1)] the queries (|q|²/2d last with the variance term), qp [ch] their positions, qd [B, ch] their
    documents, keys1 [B, d (+1), C1] the concepts' keys / √d (and variances), logn [B, E]
    → [B, ch, E − C1] fp32, −inf where the query may not read the node. With `keys_nodes` [B, d (+1), E − C1] (the
    nodes' own keys / √d and variances, `ROUTE_LOOK`): the mass of its descendants' own estimates `depth` levels down
    instead (the concepts' where that reaches them: the exact mass)."""
    if keys_nodes is not None and int(depth) < 1:
        raise ValueError(f"exact_node_mass: lookahead depth ≥ 1, not {depth}")
    depth = int(depth)
    B, ch, h = qa.shape[:3]
    off = [int(o) for o in tree.off]
    Lv, C1, E = len(off) - 1, off[1], off[-1]
    out = torch.full((B, ch) + ((h,) if pool == "none" else ()) + (E - C1,), -math.inf, device=qa.device)
    if Lv < 2:
        return out
    plc = {}
    for lv in range(2, Lv + 1):  # each child's place in its parent's level
        lo_c, hi_c = off[lv - 2], off[lv - 1]
        p = tree.par[:, lo_c:hi_c] - off[lv - 1]
        plc[lv] = torch.where(tree.pfrm[:, lo_c:hi_c] < BIG, p, torch.full_like(p, -1))
    sub = max(1, min(ch, EXACT_ELEMS // max(C1, 1)))
    fused = _fused_exact(qa)
    top = Lv if keys_nodes is None else min(Lv, depth + 1)  # the levels whose exact mass is used
    ar1 = torch.arange(C1, device=qa.device)
    if fused:
        sums = _concept_sums_compiled()
        c1 = tuple(t[:, :C1] for t in (logn, tree.frm, tree.n, tree.doc))
    for a0 in range(0, ch, sub):
        a1 = min(ch, a0 + sub)
        qs, qpp, qdd = qa[:, a0:a1].float(), qp[a0:a1], qd[:, a0:a1]

        def may(lo, hi):
            return ((tree.frm[:, None, lo:hi] <= qpp[None, :, None]) & (tree.n[:, None, lo:hi] > 0)
                    & (tree.doc[:, None, lo:hi] == qdd[..., None]))

        # the concepts after the last one any query of the slice may read are left out (2026-12-28): they add nothing
        # to any sum. Concepts open block by block in their order, so this drops the slice's future (about half of a
        # training row's)
        hi = max(int(torch.where(tree.frm[:, :C1] <= qpp.max(), ar1, -1).amax()) + 1, 1)
        vis1 = None if fused else may(0, hi)
        vis = [may(off[lv - 1], off[lv]) for lv in range(2, Lv + 1)]
        k1h, p2h = keys1[:, :, :hi], plc[2][:, :hi]
        if fused:
            k1h, p2h, c1h = k1h.contiguous(), p2h.contiguous(), tuple(t[:, :hi].contiguous() for t in c1)
        # every head at once from the level-2 sums up (2026-12-28: a loop over the heads was mostly per-call overhead
        # in training); the levels' tables are [B, s, h, nodes], a row per query and head
        s_ = a1 - a0
        with torch.autocast(device_type=qa.device.type, enabled=False):
            if fused:  # the concepts' scores and their first sums, fused (`EXACT_COMPILE`), a head at a time
                x = torch.stack([sums(qs[:, :, hh].contiguous(), k1h, *c1h, qpp.contiguous(), qdd.contiguous(), p2h,
                                      off[2] - off[1]) for hh in range(h)], 2)
            else:
                x = torch.stack([_lse_into((torch.bmm(qs[:, :, hh], k1h) + logn[:, None, :hi]).masked_fill(
                    ~vis1, -math.inf), p2h, off[2] - off[1]) for hh in range(h)], 2)
            # a node the query may not read yet has no readable parent either: drop it on the way up
            x = x.masked_fill(~vis[0][:, :, None, :], -math.inf)
            lvl = [x]
            for lv in range(3, top + 1):
                n_lv = off[lv] - off[lv - 1]
                x = _lse_into(x.flatten(1, 2), plc[lv], n_lv).view(B, s_, h, n_lv)
                x = x.masked_fill(~vis[lv - 2][:, :, None, :], -math.inf)
                lvl.append(x)
            if keys_nodes is not None:  # `depth` levels down: the descendants' own estimates, summed up
                own = (torch.bmm(qs.flatten(1, 2), keys_nodes) + logn[:, None, C1:]).view(B, s_, h, E - C1)
                look = []
                for i, lv in enumerate(range(2, Lv + 1)):
                    b = lv - depth
                    if b <= 1:  # the concepts themselves: the exact mass
                        look.append(lvl[i])
                        continue
                    t = own[..., off[b - 1] - C1:off[b] - C1].masked_fill(~vis[b - 2][:, :, None, :], -math.inf)
                    for m in range(b + 1, lv + 1):
                        n_m = off[m] - off[m - 1]
                        t = _lse_into(t.flatten(1, 2), plc[m], n_m).view(B, s_, h, n_m)
                        t = t.masked_fill(~vis[m - 2][:, :, None, :], -math.inf)
                    look.append(t)
                lvl = look
            if pool == "none":  # each head's own table [B, s, h, E − C1] (`ROUTE_SHARE` "cand" pools later)
                pooled = torch.cat(lvl, -1)
            elif pool == "max":
                pooled = torch.cat(lvl, -1).amax(2)
            else:
                sh = []
                for t in lvl:
                    z = torch.logsumexp(t, -1, keepdim=True)
                    sh.append(t - torch.where(torch.isfinite(z), z, torch.zeros_like(z)))
                pooled = torch.logsumexp(torch.cat(sh, -1), 2)
        out[:, a0:a1] = pooled
    return out


LOCAL_ELEMS = 1 << 27  # `local_node_mass`: query rows × heads × descendants a product at most
LOCAL_GROUP = 256  # `local_node_mass`: queries that share one union of subtrees (2026-12-28: at 1M a call's 1,000 –
# 2,000 queries share far less than 256 neighbours do, 136k descendants a query against 22k at level 4)


def _kids_of(kids: dict, tree: "TreeIndex", bi: int, ids: torch.Tensor, lv: int) -> tuple:
    """The children (level lv − 1, global ids) of nodes `ids` [n] of level lv in row bi, and each child's index in
    `ids` (packed: a node has 8 children on average and up to 64)."""
    order, start, count = kids[lv - 1]
    pl = ids - tree.span(lv)[0]
    c, st = count[bi, pl], start[bi, pl]
    tot = int(c.sum())
    par = torch.repeat_interleave(torch.arange(ids.shape[0], device=ids.device), c, output_size=tot)
    j = torch.arange(tot, device=ids.device) - (c.cumsum(0) - c)[par]
    return order[bi, st[par] + j], par


def _nested_mass(qa: torch.Tensor, qpp: torch.Tensor, qdd: torch.Tensor, tree: "TreeIndex", bi: int, chain: list,
                 keys_b: torch.Tensor, logn: torch.Tensor, sums) -> list:
    """The mass of each chain node from its bottom-level descendants' own estimates, as `exact_node_mass` sums it:
    the bottom's own estimates (keys_b [d (+1), n_b]: the chain's last nodes' keys) masked where the query may not
    read them, summed into their parents, masked, summed up again … chain [(nodes, index one level up)] from the top
    level down (`_kids_of`); qa [s, h, d (+1)], qpp [s], qdd [s] → one table [s, h, n] per chain level from the
    bottom's parents up to the top."""
    s, h = qa.shape[:2]
    nb, pb = chain[-1]
    n_up = chain[-2][0].shape[0]
    if nb.numel() == 0:
        x = torch.full((s, h, n_up), -math.inf, device=qa.device)
    else:  # every head at once: the heads' rows one after another, each with its query's position and document
        kb = keys_b[None].contiguous()
        ln, fr, nn_, dc = (t[bi, nb][None].contiguous() for t in (logn, tree.frm, tree.n, tree.doc))
        pl = pb[None].contiguous()
        qh = qa.transpose(0, 1).reshape(1, h * s, qa.shape[-1]).contiguous()
        x = sums(qh, kb, ln, fr, nn_, dc, qpp.repeat(h), qdd.repeat(h)[None].contiguous(), pl, n_up)[0]
        x = x.view(h, s, n_up).transpose(0, 1)                                           # [s, h, n_up]
    tabs = []
    for i in range(len(chain) - 2, -1, -1):
        nodes = chain[i][0]
        vis = ((tree.frm[bi, nodes][None] <= qpp[:, None]) & (tree.n[bi, nodes][None] > 0)
               & (tree.doc[bi, nodes][None] == qdd[:, None]))
        x = x.masked_fill(~vis[:, None, :], -math.inf)
        tabs.append(x)
        if i:
            n_up = chain[i - 1][0].shape[0]
            x = _lse_into(x.flatten(0, 1)[None], chain[i][1][None], n_up)[0].view(s, h, n_up)
    return tabs


LOCAL_ROWS = 32  # `local_node_mass` "anchor": queries a unit (one anchor's subtree against them; × the heads)


@torch.no_grad()
def local_dfs(tree: "TreeIndex") -> dict:
    """For `local_node_mass` "anchor" (2026-12-28): every level's entries in the tree's depth-first order, so the
    descendants of any node at any lower level are one range of that level's order (roots of a level after its
    parented entries). rank [B, E]: each entry's place in its level's order; order[m] [B, n_m]: the level's global
    ids in that order; first[m] / cnt[m] [B, E]: where the descendants at level m of each entry of level ≥ m start in
    level m's order and how many (an entry of level m is its own); prank[m] [B, n_{m−1}]: for level m − 1 in its order,
    the rank of each entry's parent at level m (−1: none). Parents as `sparse_index`'s children (frm and pfrm < BIG)."""
    B, dev = tree.n.shape[0], tree.n.device
    L = tree.levels
    E = tree.n_entries
    has = (tree.frm < BIG) & (tree.pfrm < BIG)
    rank = torch.zeros(B, E, dtype=torch.long, device=dev)
    order = {}
    lo, hi = tree.span(L)
    ar = torch.arange(hi - lo, device=dev)
    order[L] = (ar + lo)[None].expand(B, -1).contiguous()
    rank[:, lo:hi] = ar[None]
    for m in range(L - 1, 0, -1):
        lo, hi = tree.span(m)
        plo, phi = tree.span(m + 1)
        ar = torch.arange(hi - lo, device=dev)[None].expand(B, -1)
        key = torch.where(has[:, lo:hi], rank.gather(1, tree.par[:, lo:hi]), (phi - plo) + ar)
        o = key.argsort(dim=1, stable=True)
        order[m] = o + lo
        rank[:, lo:hi] = torch.empty_like(o).scatter_(1, o, ar)
    first, cnt, prank = {}, {}, {}
    for m in range(1, L + 1):
        f = torch.zeros(B, E, dtype=torch.long, device=dev)
        c = torch.zeros(B, E, dtype=torch.long, device=dev)
        lo, hi = tree.span(m)
        f[:, lo:hi] = rank[:, lo:hi]
        c[:, lo:hi] = 1
        for k in range(m + 1, L + 1):
            clo, chi = tree.span(k - 1)
            plo, phi = tree.span(k)
            hk = has[:, clo:chi] & (c[:, clo:chi] > 0)
            dst = torch.where(hk, tree.par[:, clo:chi], torch.full_like(tree.par[:, clo:chi], E))
            fk = torch.full((B, E + 1), BIG, dtype=torch.long, device=dev).scatter_reduce_(
                1, dst, torch.where(hk, f[:, clo:chi], torch.full_like(dst, BIG)), "amin")
            ck = torch.zeros(B, E + 1, dtype=torch.long, device=dev).scatter_add_(
                1, dst, torch.where(hk, c[:, clo:chi], torch.zeros_like(dst)))
            c[:, plo:phi] = ck[:, plo:phi]
            f[:, plo:phi] = torch.where(ck[:, plo:phi] > 0, fk[:, plo:phi], torch.zeros_like(fk[:, plo:phi]))
        first[m], cnt[m] = f, c
        if m >= 2:
            o = order[m - 1]
            prank[m] = torch.where(has.gather(1, o), rank.gather(1, tree.par.gather(1, o)), torch.full_like(o, -1))
    return {"rank": rank, "order": order, "first": first, "cnt": cnt, "prank": prank}


@torch.no_grad()
def _unit_batch(qa_b: torch.Tensor, qp: torch.Tensor, qd_b: torch.Tensor, qc: torch.Tensor, A: torch.Tensor,
                keys_b: torch.Tensor, k_off: int, logn_b: torch.Tensor, frm_b: torch.Tensor, n_b: torch.Tensor,
                doc_b: torch.Tensor, firsts: tuple, cnts: tuple, orders: tuple, pranks: tuple,
                S_l: tuple) -> torch.Tensor:
    """One batch of `_anchor_mass`'s units, from the gathers to the candidates' level (one graph to compile:
    2026-12-28, ≈ 70 small kernels a batch cost more than the product at 1M). qa_b [s, h, d (+1)] fp32, qp [s],
    qd_b [s], qc [U, Rq] the units' queries, A [U] their anchors, keys_b [d (+1), n] the bottom level's keys (entry
    e at column e − k_off), logn_b / frm_b / n_b / doc_b [E] the row's, and per chain level (bottom up) firsts / cnts
    [E], orders [n_m], pranks (from the second level) [n_{m−1}] of `local_dfs`, S_l the batch's padded sizes →
    [U, Rq · h, S_top] each row's sums at the anchor's nodes of the candidates' level."""
    U, Rq = qc.shape
    h = qa_b.shape[1]
    qh = qa_b[qc].reshape(U, Rq * h, qa_b.shape[-1])                                     # rows: query × head
    qpp = qp[qc][:, :, None].expand(U, Rq, h).reshape(U, Rq * h)
    qdd = qd_b[qc][:, :, None].expand(U, Rq, h).reshape(U, Rq * h)
    x = None
    for i in range(len(S_l)):
        ar = torch.arange(S_l[i], device=qc.device)[None]
        val = ar < cnts[i][A][:, None]
        r = (firsts[i][A][:, None] + ar).clamp(max=orders[i].shape[0] - 1)
        e = orders[i][r]
        vis = ((frm_b[e][:, None, :] <= qpp[:, :, None]) & (n_b[e][:, None, :] > 0) & val[:, None, :]
               & (doc_b[e][:, None, :] == qdd[:, :, None]))
        if x is None:
            x = torch.bmm(qh, keys_b[:, e - k_off].permute(1, 0, 2)) + logn_b[e][:, None, :]
        x = x.masked_fill(~vis, -math.inf)
        if i + 1 < len(S_l):
            pr = pranks[i][r]
            pl = torch.where(val & (pr >= 0), pr - firsts[i + 1][A][:, None], torch.full_like(pr, -1))
            x = _lse_into(x, pl, S_l[i + 1])
    return x


def _unit_batch_compiled():
    if "batch" not in _COMPILED:
        _COMPILED["batch"] = torch.compile(_unit_batch, dynamic=True)
    return _COMPILED["batch"]


@torch.no_grad()
def _anchor_mass(qa: torch.Tensor, qp: torch.Tensor, qd: torch.Tensor, tree: "TreeIndex", keys1: torch.Tensor,
                 keys_nodes: torch.Tensor, logn: torch.Tensor, dfs: dict, ids: torch.Tensor, ok: torch.Tensor,
                 lv: int, depth: int) -> torch.Tensor:
    """`local_node_mass` "anchor": each candidate's anchor is its parent (itself if it has none); each (anchor, query)
    pair is scored once, `LOCAL_ROWS` queries an anchor a unit: the anchor's descendants `depth` levels under the
    candidates' level (one range of the depth-first order, `local_dfs`) against the unit's queries and heads, summed
    up level by level as `_nested_mass` sums, and each candidate read from its anchor's table. A query pays for its
    own candidates' subtrees and their siblings'; units of like sizes (classes of 1.5×) share a product, up to
    `LOCAL_ELEMS` entries, one `_unit_batch` each (2026-12-28: a sync or a pass over every pair per product cost more
    than the products)."""
    B, s, h = qa.shape[:3]
    N = ids.shape[-1]
    C1 = int(tree.off[1])
    b = max(lv - int(depth), 1)
    out = torch.full((B, s, h, N), -math.inf, device=qa.device)
    batch = _unit_batch_compiled() if _fused_exact(qa) else _unit_batch
    rank, order, first, cnt, prank = (dfs[k] for k in ("rank", "order", "first", "cnt", "prank"))
    Rq = max(1, int(LOCAL_ROWS))
    dev = qa.device
    lvls = list(range(b, lv + 1))                                                        # the chain, bottom up
    with torch.autocast(device_type=qa.device.type, enabled=False):
        for bi in range(B):
            qi, sj = ok[bi].nonzero(as_tuple=True)
            if qi.numel() == 0:
                continue
            u = ids[bi, qi, sj]
            par = (tree.frm[bi, u] < BIG) & (tree.pfrm[bi, u] < BIG)
            a = torch.where(par, tree.par[bi, u], u)                                      # the anchors
            uk, inv = torch.unique(a * s + qi, return_inverse=True)                       # (anchor, query), sorted
            ua, uq = torch.div(uk, s, rounding_mode="floor"), uk % s
            idx = torch.arange(uk.shape[0], device=dev)
            new_a = torch.ones_like(ua, dtype=torch.bool)
            new_a[1:] = ua[1:] != ua[:-1]
            pos = idx - torch.cummax(torch.where(new_a, idx, torch.zeros_like(idx)), 0).values
            new_u = new_a | (pos % Rq == 0)
            unit = new_u.cumsum(0) - 1
            row = pos % Rq
            u_anc = ua[new_u]                                                             # [n_u]
            n_u = u_anc.shape[0]
            u_q = torch.full((n_u, Rq), -1, dtype=torch.long, device=dev)
            u_q[unit, row] = uq
            # units by size, in classes of 1.5× (one sync for the classes)
            sizes = torch.stack([cnt[m][bi, u_anc] for m in lvls])                       # [levels, n_u]
            so = sizes[0].argsort()
            ss = sizes[:, so]
            cls = torch.floor(torch.log(ss[0].clamp_min(1).double()) / math.log(1.5)).long()
            _, c_n = torch.unique_consecutive(cls, return_counts=True)
            c_end = c_n.cumsum(0)
            c_max = ss[0][c_end - 1]
            c_n, c_max = c_n.tolist(), c_max.tolist()
            bounds, x0 = [], 0
            for n_c, m_c in zip(c_n, c_max):
                per = max(1, int(LOCAL_ELEMS) // max(Rq * h * max(int(m_c), 1), 1))
                bounds += [(y, min(x0 + n_c, y + per)) for y in range(x0, x0 + n_c, per)]
                x0 += n_c
            nbat = len(bounds)
            blen = torch.tensor([y1 - y0 for y0, y1 in bounds], device=dev)
            bat_s = torch.repeat_interleave(torch.arange(nbat, device=dev), blen, output_size=n_u)  # sorted units
            smax = torch.zeros(len(lvls), nbat, dtype=torch.long, device=dev).scatter_reduce_(
                1, bat_s[None].expand(len(lvls), -1), ss, "amax").clamp_min(1)
            srank = torch.empty_like(so).scatter_(0, so, torch.arange(n_u, device=dev))  # unit → its sorted place
            p_unit, p_row = unit[inv], row[inv]
            p_loc = rank[bi, u] - first[lv][bi, a]
            p_bat = bat_s[srank[p_unit]]
            p_ord = p_bat.argsort()
            p_n = torch.bincount(p_bat, minlength=nbat)
            smax, p_n = smax.T.tolist(), p_n.tolist()                                     # the batches' sizes
            p_at = 0
            qa_b = qa[bi].float()
            tabs = (tuple(first[m][bi] for m in lvls), tuple(cnt[m][bi] for m in lvls),
                    tuple(order[m][bi] for m in lvls), tuple(prank[m][bi] for m in lvls[1:]))
            k_src, k_off = (keys1[bi], 0) if b == 1 else (keys_nodes[bi], C1)
            ln_b = logn[bi].float()
            for (x0, x1), S_l, n_p in zip(bounds, smax, p_n):
                U = so[x0:x1]
                nU = x1 - x0
                x = batch(qa_b, qp, qd[bi], u_q[U].clamp_min(0), u_anc[U], k_src, k_off, ln_b, tree.frm[bi],
                          tree.n[bi], tree.doc[bi], *tabs, tuple(S_l))
                sel = p_ord[p_at:p_at + n_p]
                p_at += n_p
                bu = srank[p_unit[sel]] - x0
                out[bi, qi[sel], :, sj[sel]] = x.view(nU, Rq, h, -1)[bu, p_row[sel], :, p_loc[sel]]
    return out


@torch.no_grad()
def local_node_mass(qa: torch.Tensor, qp: torch.Tensor, qd: torch.Tensor, tree: "TreeIndex", keys1: torch.Tensor,
                    keys_nodes: torch.Tensor, logn: torch.Tensor, kids: dict, ids: torch.Tensor, ok: torch.Tensor,
                    lv: int, depth: int, cache: Optional[dict] = None, dfs: Optional[dict] = None) -> torch.Tensor:
    """`exact_node_mass` with `keys_nodes` (pool "none") at the candidates only (`ROUTE_LOCAL`, 2026-12-28): for the
    candidates `ids` [B, s, N] of level lv ≥ 2 (`ok` [B, s, N] the real ones), each head's mass of each: log Σ exp of
    its descendants' own estimates `depth` levels down (the concepts' where that reaches them), each descendant and
    every node between it and the candidate readable by the query → [B, s, h, N] fp32, −inf where none or not ok.
    Each group of `LOCAL_GROUP` neighbouring queries shares one product over the union of their candidates'
    subtrees (neighbours need nearly the same ones: ≈ 26k concepts a query at level 3 and 30k for 2,000 queries at
    512k), so the cost follows the candidates, not the length; a group is sliced past `LOCAL_ELEMS`. With `cache` (a dict kept for one chunk
    of queries, the levels scored top down) the exact tables of the levels under a level summed from the concepts are
    kept and the next level's candidates read from them (its candidates are the children of the nodes followed).
    qa [B, s, h, d (+1)], qp [s], qd [B, s], keys1 [B, d (+1), C1], keys_nodes [B, d (+1), E − C1], logn [B, E], kids
    `sparse_index(tree)["kids"]`. With `LOCAL_MODE` "anchor": `_anchor_mass` (`dfs`: `local_dfs(tree)`, built here
    if not given; no cache)."""
    if LOCAL_MODE == "anchor":
        return _anchor_mass(qa, qp, qd, tree, keys1, keys_nodes, logn, local_dfs(tree) if dfs is None else dfs, ids,
                            ok, lv, depth)
    B, s, h = qa.shape[:3]
    N = ids.shape[-1]
    C1 = int(tree.off[1])
    b_lv = max(lv - int(depth), 1)
    out = torch.full((B, s, h, N), -math.inf, device=qa.device)
    sums = _concept_sums_compiled() if _fused_exact(qa) else _concept_sums
    G = max(1, int(LOCAL_GROUP))
    with torch.autocast(device_type=qa.device.type, enabled=False):
        for bi, g0 in ((bi, g0) for bi in range(B) for g0 in range(0, s, G)):
            g1 = min(s, g0 + G)
            sg = g1 - g0
            sel = ok[bi, g0:g1]
            idg = ids[bi, g0:g1]
            U = torch.unique(idg[sel])                                                   # sorted
            if U.numel() == 0:
                continue
            parts = []                                                                   # (sorted ids, [sg, h, n])
            kept = None if cache is None or b_lv > 1 else cache.setdefault((bi, g0), {})
            if kept is not None and lv in kept:
                cu, ctab = kept[lv]
                pos = torch.searchsorted(cu, U).clamp(max=cu.shape[0] - 1)
                parts.append((cu, ctab))
                U = U[cu[pos] != U]
            if U.numel():
                chain = [(U, None)]
                for m in range(lv, b_lv, -1):
                    chain.append(_kids_of(kids, tree, bi, chain[-1][0], m))
                nb = chain[-1][0]
                keys_b = keys1[bi][:, nb] if b_lv == 1 else keys_nodes[bi][:, nb - C1]
                step = max(1, LOCAL_ELEMS // max(h * nb.shape[0], 1))
                cols = [_nested_mass(qa[bi, a:min(a + step, g1)].float(), qp[a:min(a + step, g1)],
                                     qd[bi, a:min(a + step, g1)], tree, bi, chain, keys_b, logn, sums)
                        for a in range(g0, g1, step)]
                tabs = [torch.cat(t, 0) for t in zip(*cols)] if len(cols) > 1 else cols[0]
                parts.append((U, tabs[-1]))
                if kept is not None:  # the levels under this one, summed from the concepts (added to what is kept)
                    for i, t in enumerate(tabs[:-1]):
                        nodes, key = chain[len(chain) - 2 - i][0], lv - 1 - (len(tabs) - 2 - i)
                        if key in kept:
                            nodes, t = torch.cat([kept[key][0], nodes]), torch.cat([kept[key][1], t], -1)
                        o = nodes.argsort()
                        kept[key] = (nodes[o], t[..., o])
            res = torch.full((sg, h, N), -math.inf, device=qa.device)
            for cu, ctab in parts:
                pos = torch.searchsorted(cu, idg.contiguous()).clamp(max=cu.shape[0] - 1)
                hit = (cu[pos] == idg) & sel
                g = ctab.gather(2, pos[:, None, :].expand(-1, h, -1))
                res = torch.where(hit[:, None, :], g, res)
            out[bi, g0:g1] = res.masked_fill(~sel[:, None, :], -math.inf)
    return out


@torch.no_grad()
def _watch_mass(logits: list, opens_at: list, n_fixed: int, qp: torch.Tensor) -> None:
    """Where the watched queries' attention went in one call of the top-down read: per head, the share on the
    window (part 0), the sinks, the opened tokens, the summaries, and on each watched source position among the
    opened tokens. `opens_at`: (index in `logits`, positions [B, ch, P]) of the opened-token parts; parts before
    `n_fixed` are the window and the sinks, the others summaries. Appends (query positions [n], {part: [B, n, h],
    "tgt": [B, n, h, T]}) to WATCH["mass"]."""
    sel = qp >= WATCH["q0"]
    if not bool(sel.any()):
        return
    w = torch.nan_to_num(torch.softmax(torch.cat([lg[:, sel] for lg in logits], -1).float(), -1), nan=0.0)
    tgt = WATCH["pos"].to(w.device)
    pos_of = dict(opens_at)
    rec = {k: torch.zeros(w.shape[:3]) for k in ("win", "sink", "open", "sum")}
    rec["tgt"] = torch.zeros(*w.shape[:3], tgt.numel())
    a = 0
    ow, op, smax = [], [], None
    for i, lg in enumerate(logits):
        n_ = lg.shape[-1]
        wi = w[..., a:a + n_]
        a += n_
        part = "win" if i == 0 else "sink" if i < n_fixed else "open" if i in pos_of else "sum"
        rec[part] += wi.sum(-1).cpu()
        if part == "open":
            hit = (pos_of[i][:, sel][..., None] == tgt).to(wi.dtype)                     # [B, n, P, T]
            rec["tgt"] += torch.einsum("bnhp,bnpt->bnht", wi, hit).cpu()
            ow.append(wi)
            op.append(pos_of[i][:, sel][:, :, None, :].expand(wi.shape))
        elif part == "sum" and n_:
            m_ = wi.amax(-1)
            smax = m_ if smax is None else torch.maximum(smax, m_)
    if "top" in WATCH and ow:
        # (2026-12-06) per head, the opened tokens with the most attention (positions and shares) and the largest
        # single summary entry's share: which tokens take the attention when a copy goes wrong
        wo, po = torch.cat(ow, -1), torch.cat(op, -1)
        tv = wo.topk(min(8, wo.shape[-1]), dim=-1)
        rec["top_w"] = tv.values.cpu()
        rec["top_pos"] = po.gather(-1, tv.indices).cpu()
        rec["sum_max"] = (smax if smax is not None else torch.zeros(w.shape[:3], device=w.device)).cpu()
    WATCH["mass"].append((qp[sel].cpu(), rec))


@torch.no_grad()
def _watch_walk(tree: "TreeIndex", codes0: torch.Tensor, lv: int, qp: torch.Tensor, ids_all: torch.Tensor,
                cand: torch.Tensor, taken: torch.Tensor, score: torch.Tensor) -> None:
    """(2026-12-28, evaluation only) Where the walk down loses a watched source position. At level `lv` of one call,
    for the watched queries and each watched position: the level's node that holds it (its ancestor through the
    parent links; −1: none, e.g. a token of the query's own window or a sink), whether that node was among the query's
    candidates, whether it was followed, its rank among the candidates by the score the walk chose by (0: the best;
    −1: not a candidate), and how many candidates and followed nodes the query had. Appends (lv, query positions
    [n], ancestor [B, T], candidate [B, n, T], followed [B, n, T], rank [B, n, T], candidates [B, n], followed
    [B, n]) to WATCH["walk"]. scripts/e41_needle_why.py --walk."""
    sel = qp >= WATCH["q0"]
    if not bool(sel.any()):
        return
    dev = ids_all.device
    code = codes0[:, WATCH["pos"].to(dev)].long()                                       # [B, T]
    anc = torch.div(code, 512, rounding_mode="floor").clamp_min(0)                      # level 1: the concept entry
    good = code >= 0
    for l_ in range(1, lv):
        anc = tree.par.gather(1, anc)
        lo_n, hi_n = tree.span(l_ + 1)
        good = good & (anc >= lo_n) & (anc < hi_n)
        anc = torch.where(good, anc, torch.zeros_like(anc))
    anc = torch.where(good, anc, torch.full_like(anc, -1))
    ids, cd, tk = ids_all[:, sel], cand[:, sel], taken[:, sel]                          # [B, n, N]
    sc_ = score[:, sel].float().masked_fill(~cd, -math.inf)
    hit = (ids[:, :, None, :] == anc[:, None, :, None]) & cd[:, :, None, :] & good[:, None, :, None]  # [B, n, T, N]
    is_c = hit.any(-1)
    is_f = (hit & tk[:, :, None, :]).any(-1)
    mine = sc_[:, :, None, :].masked_fill(~hit, -math.inf).amax(-1)                     # [B, n, T]
    rank = (sc_[:, :, None, :] > mine[..., None]).sum(-1)
    rank = torch.where(is_c, rank, torch.full_like(rank, -1))
    WATCH["walk"].append((lv, qp[sel].cpu(), anc.cpu(), is_c.cpu(), is_f.cpu(), rank.cpu(), cd.sum(-1).cpu(),
                          (tk & cd).sum(-1).cpu()))


ALL = -1  # a "follow" budget: every readable node of the level is followed


# ------------------------------------------------------------------------------------------------ the tree
@dataclass
class TreeIndex:
    """Every summary entry of one reading-layer call: level 1 (the concepts) first, then levels 2 … L.
    Entry e of level ℓ is `off[ℓ − 1] + i`; E = off[L]."""

    cidx: ConceptIndex
    off: list            # [L + 1] first entry of each level, then E
    n: torch.Tensor      # [B, E] member tokens (0 = empty)
    key: torch.Tensor    # [B, E, d] mean key (+ the reasoner's correction), with gradient
    var: torch.Tensor    # [B, E] mean per-dimension key variance
    val: torch.Tensor    # [B, E, d] mean value (+ the reasoner's correction)
    z: Optional[torch.Tensor]  # [B, E, H] mean state of the members, or None
    frm: torch.Tensor    # [B, E] long: first query position that may read the entry (BIG = never)
    pfrm: torch.Tensor   # [B, E] long: first position its parent may be read (BIG = none: a root for ever)
    par: torch.Tensor    # [B, E] long: the parent's entry (0 where none)
    doc: torch.Tensor    # [B, E] long: the entry's document (−1 = none: never a summary)
    probes: int
    fan: int
    val_h: Optional[torch.Tensor] = None  # [B, E, h, d] a value per query head, added to `val` (wide summaries)
    route_key: Optional[torch.Tensor] = None   # [B, C1, d] the scan's key per concept (nn/concept_router.py), or None
    route_bias: Optional[torch.Tensor] = None  # [B, C1] the scan's log-mass bias per concept, or None

    @property
    def levels(self) -> int:
        return len(self.off) - 1

    @property
    def n_entries(self) -> int:
        return int(self.off[-1])

    @property
    def n_concepts(self) -> int:
        return int(self.off[1])

    def span(self, level: int) -> tuple:
        return int(self.off[level - 1]), int(self.off[level])


def tree_levels(n_blocks: int, fan: int, max_levels: int = 12) -> int:
    """Levels of a tree over `n_blocks` closed blocks: 2 (concepts, block nodes) + one per complete container size."""
    lv, n = 2, n_blocks // fan
    while n >= 1 and lv < max_levels:
        lv, n = lv + 1, n // fan
    return lv


def build_tree(cidx: ConceptIndex, *, probes: int = 8, fan: int = 8, iters: int = 3, tau: float = 0.05,
               max_levels: int = 12) -> TreeIndex:
    """The levels above `cidx`'s concepts. The grouping carries no gradient; the statistics do."""
    B, C1 = cidx.n.shape
    d = cidx.mu_k.shape[-1]
    K, P, blk = cidx.per_block, int(probes), cidx.block
    nb = C1 // K
    dev = cidx.n.device
    n1 = cidx.n.float()
    mu1, v1 = cidx.mu_k.float(), cidx.mu_v.float()
    var1 = cidx.var.float()
    frm1 = ((cidx.block_of + 2) * blk)[None].expand(B, -1)
    frm1 = torch.where(n1 > 0, frm1, torch.full_like(frm1, BIG))
    ns, keys, vars_, vals, frms, docs = [n1], [mu1], [var1], [v1], [frm1], [cidx.c_doc]
    zs = [cidx.z.float()] if cidx.z is not None else None
    pars, pfrms = [], []                                        # of each level's entries, filled one level later
    # children of the level being built: [B, n_cont, G, …]
    cn, cmu, cv = n1.view(B, nb, K), mu1.view(B, nb, K, d), v1.view(B, nb, K, d)
    csq = (var1 * d + (mu1 ** 2).sum(-1)).view(B, nb, K)        # mean squared key norm of each child's members
    cz = zs[0].view(B, nb, K, -1) if zs is not None else None
    cdoc = cidx.c_doc.view(B, nb, K)
    cont_doc = cdoc.amax(-1)                                    # [B, nb]: the block's document (−1: mixed / empty)
    n_cont, cb, off, base = nb, 1, [0, C1], C1
    while True:
        G = cn.shape[2]
        ok = cont_doc >= 0                                      # the container holds one document
        valid = (cn > 0) & (cdoc >= 0) & ok[..., None]
        unit = F.normalize(cmu.detach(), dim=-1).reshape(B * n_cont, G, d)
        lab = concept_labels(unit, valid.reshape(B * n_cont, G), P, iters=iters, tau=tau).view(B, n_cont, G)
        w = (lab[..., None] == torch.arange(P, device=dev)).float() * cn[..., None]     # [B, n_cont, G, P]
        pn = w.sum(2)                                                                   # [B, n_cont, P]
        inv = 1.0 / pn.clamp_min(1.0)
        pmu = torch.einsum("bcgp,bcgd->bcpd", w, cmu) * inv[..., None]
        psq = torch.einsum("bcgp,bcg->bcp", w, csq) * inv
        pvar = (psq - (pmu ** 2).sum(-1)).clamp_min(0.0) / d
        pv = torch.einsum("bcgp,bcgd->bcpd", w, cv) * inv[..., None]
        pz = torch.einsum("bcgp,bcgh->bcph", w, cz) * inv[..., None] if cz is not None else None
        first = torch.arange(n_cont, device=dev) * cb
        pfrom = ((first + cb + 1) * blk)[None, :, None].expand(B, n_cont, P)
        live = (pn > 0) & ok[..., None]
        pfrom = torch.where(live, pfrom, torch.full_like(pfrom, BIG))
        pdoc = torch.where(live, cont_doc[..., None].expand(B, n_cont, P), torch.full_like(pfrom, -1))
        # the children's parent links
        has = lab >= 0
        pidx = torch.arange(n_cont, device=dev)[None, :, None] * P + lab.clamp_min(0)   # [B, n_cont, G]
        child_pfrm = torch.where(has, pfrom.reshape(B, n_cont * P).gather(1, pidx.reshape(B, -1)).view(B, n_cont, G),
                                 torch.full_like(pidx, BIG))
        n_child = ns[-1].shape[1]
        par = torch.zeros(B, n_child, dtype=torch.long, device=dev)
        pf = torch.full((B, n_child), BIG, dtype=torch.long, device=dev)
        used = n_cont * G                                        # children inside complete containers
        par[:, :used] = torch.where(has, base + pidx, torch.zeros_like(pidx)).reshape(B, used)
        pf[:, :used] = child_pfrm.reshape(B, used)
        pars.append(par)
        pfrms.append(pf)
        ns.append(pn.reshape(B, -1))
        keys.append(pmu.reshape(B, -1, d))
        vars_.append(pvar.reshape(B, -1))
        vals.append(pv.reshape(B, -1, d))
        frms.append(pfrom.reshape(B, -1))
        docs.append(pdoc.reshape(B, -1))
        if zs is not None:
            zs.append(pz.reshape(B, n_cont * P, -1))
        base += n_cont * P
        off.append(base)
        n_next = n_cont // fan
        if n_next < 1 or len(off) - 1 >= max_levels:
            break
        m = n_next * fan                                         # containers that fill complete parents

        def regroup(t, tail=()):
            return t[:, :m].reshape(B, n_next, fan * P, *tail)

        cn, cmu, cv, csq = regroup(pn), regroup(pmu, (d,)), regroup(pv, (d,)), regroup(psq)
        cz = regroup(pz, (pz.shape[-1],)) if pz is not None else None
        cdoc = regroup(pdoc)
        cd = cont_doc[:, :m].view(B, n_next, fan)
        same = (cd == cd[..., :1]).all(-1) & (cd[..., 0] >= 0)
        cont_doc = torch.where(same, cd[..., 0], torch.full_like(cd[..., 0], -1))
        n_cont, cb = n_next, cb * fan
    top = ns[-1].shape[1]                                        # the last level has no parents
    pars.append(torch.zeros(B, top, dtype=torch.long, device=dev))
    pfrms.append(torch.full((B, top), BIG, dtype=torch.long, device=dev))
    return TreeIndex(cidx=cidx, off=off, n=torch.cat(ns, 1), key=torch.cat(keys, 1), var=torch.cat(vars_, 1),
                     val=torch.cat(vals, 1), z=torch.cat(zs, 1) if zs is not None else None,
                     frm=torch.cat(frms, 1), pfrm=torch.cat(pfrms, 1), par=torch.cat(pars, 1),
                     doc=torch.cat(docs, 1), probes=P, fan=int(fan))


def node_logit(q: torch.Tensor, tree: TreeIndex, lo: int, hi: int, *, variance: bool = True) -> torch.Tensor:
    """Entries lo … hi − 1: each one's estimated log attention mass for each query and head,
    log n + q·key/√d + |q|² σ² / (2d). q [B, s, h, d] → [B, s, h, hi − lo] fp32 (−inf for empty entries)."""
    d = q.shape[-1]
    qf = q.float()
    n = tree.n[:, lo:hi]
    lg = torch.einsum("bshd,bcd->bshc", qf, tree.key[:, lo:hi].float()) / math.sqrt(d)
    lg = lg + torch.where(n > 0, n.clamp_min(1.0).log(), torch.full_like(n, -math.inf))[:, None, None]
    if variance:
        lg = lg + ((qf ** 2).sum(-1, keepdim=True) / (2 * d)) * tree.var[:, lo:hi][:, None, None]
    return lg


def _lse_to_parents(score: torch.Tensor, par: torch.Tensor, pfrm: torch.Tensor, lo_p: int, n_p: int) -> torch.Tensor:
    """Log-sum-exp of the children's scores at their parents. score [B, ch, n_c] (−inf = nothing), par / pfrm
    [B, n_c] (the children's parent entry and its first readable position) → [B, ch, n_p] (−inf: no child)."""
    B, ch, _ = score.shape
    fin = torch.isfinite(score) & (pfrm < BIG)[:, None]
    m = torch.where(fin, score, torch.full_like(score, -1e30)).amax(-1, keepdim=True)
    e = torch.where(fin, torch.exp(score - m), torch.zeros_like(score))
    idx = (par - lo_p).clamp(0, n_p - 1)[:, None].expand(B, ch, -1)
    acc = torch.zeros(B, ch, n_p, dtype=score.dtype, device=score.device).scatter_add_(2, idx, e)
    return torch.where(acc > 0, acc.clamp_min(1e-30).log() + m, torch.full_like(acc, -math.inf))


# ------------------------------------------------------------------------------------------------ a row's read
@dataclass
class RowReads:
    """What each row's queries may read. follow [B, L + 1] long, indexed by level (entries 0 and 1 unused): nodes
    followed per query at that level (ALL = every readable one, 0 = none: the level's nodes are read as summaries
    and nothing below them). cap [B] long: tokens a query may open."""

    follow: torch.Tensor
    cap: torch.Tensor
    descent: Optional[torch.Tensor] = None   # [B] bool: rows whose choice scores a node by its own estimate

    def flat(self, top_k: int) -> bool:
        return bool((self.follow[:, 2:] == ALL).all()) and bool((self.cap >= top_k).all())


def fixed_reads(B: int, levels: int, *, follow: int, top_k: int, device, cut: int = 0) -> RowReads:
    """Every row the same read: `follow` nodes per level (≤ 0: all). `cut` m ≥ 1 (an evaluation switch): nothing
    below level m is read and no token is opened (m = 1: every concept a summary, the closed book)."""
    f = torch.full((B, levels + 1), int(follow) if follow > 0 else ALL, dtype=torch.long, device=device)
    cap = torch.full((B,), int(top_k), dtype=torch.long, device=device)
    if cut >= 1:
        f[:, 2:min(int(cut), levels) + 1] = 0
        cap = torch.zeros_like(cap)
    return RowReads(follow=f, cap=cap)


def _row_uniform(ids: torch.Tensor, salt: int, n: int) -> torch.Tensor:
    """One number in [0, 1) per row, a fixed function of the row's first `n` tokens (the same in every loop pass
    and in a gradient-checkpoint recomputation). ids [B, S] → [B] fp64."""
    w = torch.arange(1, min(ids.shape[1], max(int(n), 1)) + 1, device=ids.device, dtype=torch.float64)
    h = (ids[:, :w.numel()].double() * w).sum(-1) + float(salt) * 104729.0
    x = torch.sin(h * 12.9898) * 43758.5453
    return x - torch.floor(x)


def scheduled_mix(start: tuple, end: Optional[tuple], progress: Optional[float]) -> tuple:
    """The training rows' read shares at this point of training (E41, 2026-12-01): `start` at the first step, `end`
    at the last, linear between (progress = the trainer's global step / max steps). No `end`, or no progress known
    (outside the Trainer), gives `start`."""
    if end is None or progress is None:
        return tuple(start)
    p = min(max(float(progress), 0.0), 1.0)
    return tuple(a + p * (b - a) for a, b in zip(start, end))


def row_reads(ids: torch.Tensor, levels: int, *, mix: tuple, follow: int, top_k: int, small: int = 64,
              block: int = 512, step: Optional[int] = None, top_down: bool = False, cut_read: str = "drawn",
              test_follow: int = 0) -> RowReads:
    """The closed-book rows (training): each row draws its read. `mix` = (as normal, bounded, cut) shares.
    As normal: every node followed, `top_k` tokens. Bounded: a budget drawn evenly from `follow` / 4, / 2, × 1, × 4
    nodes per level, `top_k` tokens; half of the bounded rows choose by `descent` (a node's own estimate), half by
    `lookahead`. Cut: a level m ∈ 1 … L drawn evenly; nothing below level m is read (follow 0 at levels ≤ m, every
    node above) and no token is opened, except that half of the m = 1 rows open `small` tokens.

    The draw reads the row's first min(256, 2 · block) tokens only: no query among them has a memory to read
    (its window covers them), so the draw tells no query anything about its own future.

    `step` (an int): the draw is a function of that number alone, the same for every row (and, with the forward's
    count as the number, on every card). With several cards every step waits for the slowest card, and a bounded
    row is 1.3 × a flat row while a cut row is several times faster: drawn per row, most steps hold a slow row
    (run 1: 0.75 × the recall run's speed); drawn per step, cut steps are fast on every card.

    `top_down` (rows of any length, `tree_read_sparse`): no row follows every node. An as-normal row follows
    4 × `follow` per level, a cut row keeps its drawn bound above the cut, and every row chooses by `descent`.

    `cut_read` "sumonly" (2026-11-30): every cut row reads as the release tests' summaries-only read does
    (`fixed_reads(follow=test_follow)` with no token opened: every level, `test_follow` nodes at each). "drawn"
    (the default, runs 1-12) draws m and the bound from the same number, so the one cut that reads every level
    (m = 1) always follows `follow` / 4 nodes, and no row trains the read the tests score."""
    B = ids.shape[0]
    dev = ids.device
    nh = min(256, 2 * int(block))
    if step is not None:
        seed = torch.full((B, 1), float(int(step) % 1000003), dtype=torch.float64, device=dev)
        u, u2, u3 = _row_uniform(seed, 1, 1), _row_uniform(seed, 2, 1), _row_uniform(seed, 3, 1)
    else:
        u, u2, u3 = _row_uniform(ids, 1, nh), _row_uniform(ids, 2, nh), _row_uniform(ids, 3, nh)
    p_norm, p_bound = float(mix[0]), float(mix[1])
    f = torch.full((B, levels + 1), ALL, dtype=torch.long, device=dev)
    cap = torch.full((B,), int(top_k), dtype=torch.long, device=dev)
    bounded = (u >= p_norm) & (u < p_norm + p_bound)
    cut = u >= p_norm + p_bound
    sizes = torch.tensor([max(follow // 4, 1), max(follow // 2, 1), int(follow), 4 * int(follow)], device=dev)
    fb = sizes[(u2 * 4).long().clamp(max=3)]                                              # [B]
    f[:, 2:] = torch.where(bounded[:, None], fb[:, None].expand(B, levels - 1), f[:, 2:])
    if top_down:
        f[:, 2:] = torch.where((bounded | cut)[:, None], fb[:, None], sizes[3].expand(B)[:, None]).expand(B, levels - 1)
    m = (u2 * levels).long().clamp(max=levels - 1) + 1                                   # 1 … L
    lv = torch.arange(levels + 1, device=dev)[None]
    f = torch.where(cut[:, None] & (lv <= m[:, None]) & (lv >= 2), torch.zeros_like(f), f)
    cap = torch.where(cut, torch.where((m == 1) & (u3 < 0.5), torch.full_like(cap, int(small)),
                                       torch.zeros_like(cap)), cap)
    if cut_read == "sumonly":
        tf = int(test_follow) if int(test_follow) > 0 else ALL
        f = torch.where(cut[:, None], torch.full_like(f, tf), f)
        cap = torch.where(cut, torch.zeros_like(cap), cap)
    elif cut_read != "drawn":
        raise ValueError(f"cut_read must be drawn | sumonly, got {cut_read!r}")
    return RowReads(follow=f, cap=cap, descent=torch.ones_like(bounded) if top_down else bounded & (u3 < 0.5))


# ------------------------------------------------------------------------------------------------ the choice
@torch.no_grad()
def tree_choice(q: torch.Tensor, tree: TreeIndex, doc: torch.Tensor, reads: RowReads, *, top_k: int, width: int,
                variance: bool = True, route: str = "lookahead", open_tokens: bool = True, chunk: int = 0,
                scan: bool = False):
    """Each query's top-down choice. q [B, S, h, d], doc [B, S] (−1 = pad).

    Returns (opened, X): the open table of the member tokens (None when nothing may be opened) and X [B, S, E − C1]
    bool, the followed nodes of levels ≥ 2 (None when every row follows everything: the concept read)."""
    B, S, h, d = q.shape
    cidx = tree.cidx
    gi = cidx.groups
    C1, E, L = tree.n_concepts, tree.n_entries, tree.levels
    flat = bool((reads.follow[:, 2:] == ALL).all())
    if chunk <= 0:
        chunk = max(128, min(1024, (1 << 25) // max(B * h * C1, 1) // 128 * 128))
    tab = OpenTable(gi, B, S, cap=top_k) if open_tokens and bool((reads.cap > 0).any()) else None
    X = None if flat else torch.zeros(B, S, E - C1, dtype=torch.bool, device=q.device)
    if tab is None and X is None:
        return None, None
    for s0 in range(0, S, chunk):
        s1 = min(S, s0 + chunk)
        qp = torch.arange(s0, s1, device=q.device)
        ids, off, Xc = choose_chunk(q[:, s0:s1], doc[:, s0:s1], qp, tree, reads, top_k=top_k, width=width,
                                    variance=variance, route=route, open_tokens=tab is not None,
                                    need_x=X is not None, scan=scan)
        if X is not None:
            X[:, s0:s1] = Xc
        if tab is not None:
            tab.add(s0, ids, off)
    return tab, X


@torch.no_grad()
def choose_chunk(qc: torch.Tensor, qd: torch.Tensor, qp: torch.Tensor, tree: TreeIndex, reads: RowReads, *,
                 top_k: int, width: int, variance: bool = True, route: str = "lookahead", open_tokens: bool = True,
                 need_x: bool = True, scan: bool = False, rerank: int = 0, kt: Optional[torch.Tensor] = None):
    """The top-down choice of one chunk of queries (also one query: the cached decoder). qc [B, ch, h, d], qd
    [B, ch] their documents, qp [ch] their positions. Returns (ids, off) of `nn.exact_read.choose` (None, None when
    nothing may be opened) and Xc [B, ch, E − C1] bool, the followed nodes (None unless `need_x`).

    `scan` (2026-11-27): the tokens are opened from the best concepts of the whole row, as the concept read chooses
    them, whatever was followed; the followed nodes then bound the summaries only. A node of thousands of tokens
    averages one fact away, so walking down by a node's own estimate loses single facts on long rows; a concept
    (about 8 tokens) does not."""
    if ROUTE_EXACT or ROUTE_LOOK or ROUTE_BOX or ROUTE_WIDTH is not None:
        raise NotImplementedError("ROUTE_EXACT, ROUTE_LOOK, ROUTE_BOX and ROUTE_WIDTH are switches of "
                                  "tree_read_sparse only (the streamed evaluation's read)")
    B, ch = qd.shape
    cidx = tree.cidx
    gi = cidx.groups
    C1, L = tree.n_concepts, tree.levels
    # rows that choose by a node's own estimate (`descent`); the others by the summed concept mass (`lookahead`)
    own = reads.descent if reads.descent is not None else torch.full((B,), route != "lookahead", dtype=torch.bool,
                                                                     device=qc.device)
    look, desc = bool((~own).any()), bool(own.any())
    sc1 = node_logit(qc, tree, 0, C1, variance=variance).amax(2)                        # [B, ch, C1]
    par_ok, Xc = None, None                                                              # level 1: parent followed
    if need_x:
        up, prev, raw = {}, sc1, {}
        for lv in range(2, L + 1):
            lo, hi = tree.span(lv)
            if look:
                plo_, phi_ = tree.span(lv - 1)
                prev = _lse_to_parents(prev, tree.par[:, plo_:phi_], tree.pfrm[:, plo_:phi_], lo, hi - lo)
                up[lv] = prev
            if desc:
                if ROUTE_HEADS != "max" and not look:  # pooled over the heads below, with the level's candidates
                    raw[lv] = node_logit(qc, tree, lo, hi, variance=variance)
                    continue
                mine = node_logit(qc, tree, lo, hi, variance=variance).amax(2)
                up[lv] = torch.where(own[:, None, None], mine, up[lv]) if look else mine
        Xc = torch.zeros(B, ch, tree.n_entries - C1, dtype=torch.bool, device=qc.device)
        for lv in range(L, 1, -1):
            lo, hi = tree.span(lv)
            avail = ((tree.frm[:, None, lo:hi] <= qp[None, :, None]) & (tree.doc[:, None, lo:hi] == qd[..., None])
                     & (qd[..., None] >= 0))
            root = tree.pfrm[:, None, lo:hi] > qp[None, :, None]
            if lv < L:
                pe = (tree.par[:, lo:hi] - C1).clamp_min(0)[:, None].expand(B, ch, hi - lo)
                cand = avail & (root | Xc.gather(2, pe))
            else:
                cand = avail
            if lv in raw:
                up[lv] = _pool_heads(raw[lv], cand)
            kf = reads.follow[:, lv]                                                     # [B]
            if bool((kf == ALL).all()):
                sel = cand
            else:
                sc = torch.where(cand & torch.isfinite(up[lv]), up[lv], torch.full_like(up[lv], -math.inf))
                kmax = int(min(max(int(kf.max()), 1), hi - lo))
                top = sc.topk(kmax, dim=-1).values                                       # [B, ch, kmax]
                pick = (kf.clamp(1, kmax) - 1)[:, None, None].expand(B, ch, 1)
                thr = top.gather(2, pick)
                sel = cand & (sc >= thr) & torch.isfinite(sc) & (kf > 0)[:, None, None]
                sel = torch.where((kf == ALL)[:, None, None], cand, sel)
            Xc[:, :, lo - C1:hi - C1] = sel
        pe1 = (tree.par[:, :C1] - C1).clamp_min(0)[:, None].expand(B, ch, C1)
        par_ok = (tree.pfrm[:, None, :C1] > qp[None, :, None]) | Xc.gather(2, pe1)
    if not open_tokens:
        return None, None, Xc
    visible = (gi.g_close[:, None, :] <= qp[None, :, None]) & torch.isfinite(sc1)
    if par_ok is not None and not scan:
        visible = visible & par_ok
    visible = visible & (reads.cap > 0)[:, None, None]
    score = torch.nan_to_num(sc1, neginf=-1e30)
    if rerank > 0 and scan:
        # `tree_read_sparse`'s re-rank: the scan's best concepts in the order of their best member token's own score
        if kt is None:
            raise ValueError("the re-rank needs the token keys")
        top = score.masked_fill(~visible, NEG).topk(min(max(int(width), int(rerank)), C1), dim=-1)
        best = member_best(qc, kt, member_table(gi), top.indices, top.values > NEG, gi.doc_start[:, qp],
                           (qp - cidx.block)[None])
        score = torch.full_like(score, -1e30).scatter_(2, top.indices, torch.nan_to_num(best, neginf=-1e30))
        visible = visible & (score > -1e29)
    ids, off = choose(score, visible, gi, qp, m=width, cap=top_k, raw_window=cidx.block)
    if bool((reads.cap < top_k).any()):  # a row's smaller budget: groups that start past it stay closed
        off = torch.where(off.long() < reads.cap[:, None, None], off, torch.full_like(off, top_k))
    return ids, off, Xc


# ------------------------------------------------------------------------------------------------ the read
def _visible(tree: TreeIndex, X: Optional[torch.Tensor], opened: Optional[OpenTable], doc: torch.Tensor,
             q_idx: torch.Tensor) -> torch.Tensor:
    """[B, Q, E] bool: the summary entries each query `q_idx` [Q] reads (the rule, as a dense mask)."""
    B = doc.shape[0]
    C1, E = tree.n_concepts, tree.n_entries
    Q = q_idx.numel()
    qi = q_idx[None, :, None]
    qd = doc[:, q_idx][..., None]
    vis = (qi >= tree.frm[:, None, :]) & (tree.doc[:, None, :] == qd) & (qd >= 0)
    gone = torch.zeros(B, Q, E, dtype=torch.bool, device=doc.device)                    # followed / opened
    if opened is not None:
        gone[:, :, :C1] = opened.T[:, q_idx, :C1].to(torch.int32) < int(opened.cap)
    if X is None:
        gone[:, :, C1:] = True                                                           # every node followed
        return vis & ~gone
    gone[:, :, C1:] = X[:, q_idx]
    pe = (tree.par - C1).clamp_min(0)[:, None, :].expand(B, Q, E)
    par_ok = (qi < tree.pfrm[:, None, :]) | X[:, q_idx].gather(2, pe)
    return vis & par_ok & ~gone


def attend_tree(q, k, v, *, tree: TreeIndex, X: Optional[torch.Tensor], opened: Optional[OpenTable], doc, sink, ds,
                n_sinks: int, key_valid, backend: str, variance: bool = True, summaries: bool = True,
                dv_tok: Optional[torch.Tensor] = None, sum_len: int = 0):
    """One softmax over sinks ‖ block-aligned window ‖ opened members ‖ the readable summary entries of every level.
    q [B,S,h,d], k / v [B,S,1,d] → [B,S,h,d]. With `dv_tok` [B,S,1,d] (the reasoner's update spread to the member
    tokens) older tokens are read with it and the query's own block from a raw copy, as in the concept read."""
    from nn.exact_read import dense_open

    B, S, h, d = q.shape
    g = k.shape[2]
    blk = tree.cidx.block
    C1, E = tree.n_concepts, tree.n_entries
    two = dv_tok is not None
    v1 = v + dv_tok.to(v.dtype) if two else v
    lo_e, hi_e = (0, E) if X is not None else (0, C1)                                   # flat: level 1 only
    n_e = hi_e - lo_e if summaries else 0
    logrho = summary_log_scale(ds, S, blk, sum_len) if n_e else None
    if backend == "flex":
        return _attend_tree_flex(q, k, v, v1, tree=tree, X=X, opened=opened, doc=doc, sink=sink, ds=ds,
                                 n_sinks=n_sinks, key_valid=key_valid, variance=variance, n_e=n_e, two=two,
                                 logrho=logrho)
    # reference path (CPU / MPS tests, short rows): a dense mask and an additive bias
    Ks, Vs = [k, k] if two else [k], [v1, v] if two else [v1]
    if n_e:
        Ks.append(tree.key[:, :hi_e, None].to(k.dtype))
        Vs.append(tree.val[:, :hi_e, None].to(v.dtype))
    K, V = torch.cat(Ks, dim=1), torch.cat(Vs, dim=1)
    KV = K.shape[1]
    qt, kt, vt = (t.transpose(1, 2) for t in (q, K, V))
    if g != h:
        kt = kt.repeat_interleave(h // g, dim=1)
        vt = vt.repeat_interleave(h // g, dim=1)
    if n_e and tree.val_h is not None:  # wide summaries: each head reads its own slice
        vt = torch.cat([vt[:, :, :KV - hi_e], vt[:, :, KV - hi_e:] + tree.val_h[:, :hi_e].transpose(1, 2).to(vt.dtype)],
                       dim=2)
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
    if n_e:
        parts.append(_visible(tree, X, opened, doc, torch.arange(S, device=q.device))[:, :, :hi_e])
        n = tree.n[:, :hi_e]
        logn = torch.where(n > 0, n.clamp_min(1.0).log(), torch.zeros_like(n)).detach()
        vhalf = (0.5 * tree.var[:, :hi_e] if variance else torch.zeros_like(n)).detach()
        qn2 = (q.detach().float() ** 2).sum(-1).transpose(1, 2) / d                      # [B, h, S]
        bias[..., KV - hi_e:] = logn[:, None, None, :] + qn2[..., None] * vhalf[:, None, None, :]
        if logrho is not None:
            bias[..., KV - hi_e:] += logrho[:, None, :, None]
    mask = torch.cat(parts, dim=-1)
    empty = ~mask.any(-1)
    bias = bias.masked_fill(~(mask | empty[..., None])[:, None], float("-inf"))
    out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=bias.to(qt.dtype))
    return out.masked_fill(empty[:, None, :, None], 0.0).transpose(1, 2)


def _attend_tree_flex(q, k, v, v1, *, tree: TreeIndex, X, opened, doc, sink, ds, n_sinks, key_valid, variance, n_e,
                      two, logrho):
    """The flex path: the raw-token call of the concept read, and one call over the summary entries of every level
    with the visibility rule in mask_mod and the bias in score_mod; merged by their log-sum-exp (exact)."""
    from torch.nn.attention.flex_attention import AuxRequest

    from nn.concept_memory import _chosen_lookup, flex_raw_call, merge_calls
    from nn.perceiver_ar_lm import _CHUNKED_MASK_PAIRS, _chunked_block_mask, _get_flex, compiled_block_mask

    B, S, h, d = q.shape
    g = k.shape[2]
    blk = tree.cidx.block
    C1 = tree.n_concepts
    doc32 = doc.to(torch.int32)
    Kr, Vr = (torch.cat([k, k], dim=1), torch.cat([v1, v], dim=1)) if two else (k, v1)
    o1, l1 = flex_raw_call(q, k, Kr, Vr, two=two, doc32=doc32, sk=sink.to(torch.int32), ds=ds, n_sinks=n_sinks,
                           key_valid=key_valid, opened=opened, blk=blk)
    if not n_e:
        return o1.transpose(1, 2)
    Ks = tree.key[:, :n_e, None].to(k.dtype)
    Vs = tree.val[:, :n_e, None].to(v.dtype)
    gs = g                                                                               # key/value heads of the call
    if tree.val_h is not None:  # wide summaries: a value per query head (the keys repeat)
        Vs = Vs + tree.val_h[:, :n_e].to(v.dtype)
        Ks = Ks.expand(B, n_e, h, d)
        gs = h
    n = tree.n[:, :n_e]
    # captured by score_mod / mask_mod: no gradient (see attend_concepts on atomic adds into shared entries)
    logn = torch.where(n > 0, n.clamp_min(1.0).log(), torch.zeros_like(n)).detach().contiguous()
    vhalf = ((0.5 * tree.var[:, :n_e]) if variance else torch.zeros_like(n)).detach().contiguous()
    qn2 = ((q.detach().float() ** 2).sum(-1).transpose(1, 2) / d).contiguous()            # [B, h, S]
    frm = tree.frm[:, :n_e].to(torch.int32).contiguous()
    edoc = tree.doc[:, :n_e].to(torch.int32).contiguous()
    chosen = _chosen_lookup(opened)
    if X is None:  # every node followed: level 1 only, the concept read's rule

        def spred(b, hh, qi, e):
            vis = (qi >= frm[b, e]) & (edoc[b, e] == doc32[b, qi]) & (doc32[b, qi] >= 0)
            if chosen is not None:
                vis = vis & ~chosen(b, qi, e)
            return vis
    else:
        n_up = int(X.shape[-1])
        pfrm = tree.pfrm[:, :n_e].to(torch.int32).contiguous()
        pe = (tree.par[:, :n_e] - C1).clamp(0, n_up - 1).to(torch.int32).contiguous()

        def spred(b, hh, qi, e):
            vis = (qi >= frm[b, e]) & (edoc[b, e] == doc32[b, qi]) & (doc32[b, qi] >= 0)
            par_ok = (qi < pfrm[b, e]) | X[b, qi, pe[b, e]]
            gone = X[b, qi, torch.clamp(e - C1, 0, n_up - 1)] & (e >= C1)
            if chosen is not None:
                gone = gone | (chosen(b, qi, torch.clamp(e, max=C1 - 1)) & (e < C1))
            return vis & par_ok & ~gone

    def smod(score, b, hh, qi, e):
        return score + logn[b, e] + qn2[b, hh, qi] * vhalf[b, e]

    if S * n_e > _CHUNKED_MASK_PAIRS:
        bm = _chunked_block_mask(spred, B=B, Q_LEN=S, KV_LEN=n_e, device=q.device)
    else:
        bm = compiled_block_mask(spred, B=B, Q_LEN=S, KV_LEN=n_e, device=q.device)
    o2, aux2 = _get_flex()(q.transpose(1, 2).contiguous(), Ks.transpose(1, 2).contiguous(),
                           Vs.transpose(1, 2).contiguous(), block_mask=bm, score_mod=smod, enable_gqa=(gs != h),
                           return_aux=AuxRequest(lse=True))
    return merge_calls(o1, l1, o2, aux2.lse, logrho, q.dtype).transpose(1, 2)


NEG = float("-inf")


def _take(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """x [B, S, …] at pos [B, ch, P] → [B, ch, P, …]."""
    B, ch, P = pos.shape
    idx = pos.reshape(B, ch * P)
    if x.dim() == 2:
        return x.gather(1, idx).view(B, ch, P)
    return x.gather(1, idx[..., None].expand(B, ch * P, x.shape[-1])).view(B, ch, P, x.shape[-1])


def tree_read_stream(q, k, v, *, tree: TreeIndex, reads: RowReads, doc, ds, n_sinks: int, key_valid, top_k: int,
                     width: int, variance: bool = True, route: str = "lookahead", summaries: bool = True,
                     open_tokens: bool = True, dv_tok: Optional[torch.Tensor] = None, sum_len: int = 0,
                     q_offset: int = 0, chunk: int = 0, scan: bool = False) -> torch.Tensor:
    """The same read without a [B, S, ·] table (long rows: T is 4 GB at 128k and 260 GB at 1M): per chunk of
    queries of one block, the top-down choice, then one fp32 softmax over the window ‖ the document's sinks outside
    it ‖ the opened tokens (gathered) ‖ the summary entries the chunk may read. Differentiable (the choice carries
    no gradient). q [B, Q, h, d] holds the queries [q_offset, q_offset + Q) of the row that k / v [B, S, 1, d], doc
    and ds [B, S] cover. Returns [B, Q, h, d]."""
    from nn.exact_read import ChoiceList

    B, Q, h, d = q.shape
    S = int(k.shape[1])
    q0 = int(q_offset)
    dev = q.device
    sc = d ** -0.5
    blk = tree.cidx.block
    C1, E = tree.n_concepts, tree.n_entries
    kf, vf = k[:, :, 0], v[:, :, 0]
    vu = vf if dv_tok is None else vf + dv_tok[:, :, 0].to(vf.dtype)                      # older tokens: with the update
    gi = tree.cidx.groups
    flat = reads.flat(top_k)
    hi_e = E if not flat else C1
    logrho = summary_log_scale(ds, S, blk, sum_len) if summaries else None
    members = None
    per_block = C1 // max((tree.span(2)[1] - tree.span(2)[0]) // tree.probes, 1)
    out = []
    s0 = q0
    while s0 < q0 + Q:
        tau = s0 // blk
        n1 = min(C1, max(tau - 1, 0) * per_block)                                        # concepts the block may read
        per = (2 * blk + n_sinks + top_k + n1 + (hi_e - C1)) * h
        cs = chunk or max(8, min(blk, (1 << 25) // max(B * per, 1)))
        s1 = min(q0 + Q, (tau + 1) * blk, s0 + cs)
        ch = s1 - s0
        qp = torch.arange(s0, s1, device=dev)
        qc = q[:, s0 - q0:s1 - q0].float()
        qd = doc[:, s0:s1]
        okq = (qd >= 0)[..., None]
        own_lo = tau * blk
        logits, vals = [], []
        # the window: the query's block and the one before (its own block read raw)
        j0 = max(0, (tau - 1) * blk)
        jw = torch.arange(j0, s1, device=dev)
        ok = (jw[None, :] <= qp[:, None])[None] & (doc[:, j0:s1][:, None, :] == qd[..., None]) & okq
        if key_valid is not None:
            ok = ok & (key_valid.bool()[:, j0:s1][:, None, :] | (jw[None, :] == qp[:, None])[None])
        lw = torch.einsum("bqhd,bkd->bqhk", qc, kf[:, j0:s1].float()) * sc
        logits.append(lw.masked_fill(~ok[:, :, None, :], NEG))
        vw = torch.where((jw < own_lo)[None, :, None], vu[:, j0:s1], vf[:, j0:s1])
        vals.append(("shared", vw.float()))
        # the document's sinks outside the window
        if n_sinks and j0 > 0:
            sp = ds[:, s0:s1][..., None] + torch.arange(n_sinks, device=dev)             # [B, ch, n]
            spc = sp.clamp(max=S - 1)
            ok = (sp < j0) & (_take(doc, spc) == qd[..., None]) & okq
            if key_valid is not None:
                ok = ok & _take(key_valid.bool(), spc)
            ls = torch.einsum("bqhd,bqpd->bqhp", qc, _take(kf, spc).float()) * sc
            logits.append(ls.masked_fill(~ok[:, :, None, :], NEG))
            vals.append(("own", _take(vu, spc).float()))
        if tau >= 2:
            ids, off, Xc = choose_chunk(qc.detach(), qd, qp, tree, reads, top_k=top_k, width=width,
                                        variance=variance, route=route, open_tokens=open_tokens,
                                        need_x=not flat, scan=scan)
            chosen = torch.zeros(B, ch, C1, dtype=torch.bool, device=dev)
            if ids is not None:
                cl = ChoiceList(gi, B, ch, cap=top_k, m=ids.shape[-1], row0=s0, members=members)
                cl.add(s0, ids, off)
                pos, ok = cl.opened(s0, s1, blk)
                members = cl.members()
                # keep the opened places only (at most top_k per query), packed to the front
                P = int(min(top_k, pos.shape[-1]))
                dest = torch.where(ok, ok.long().cumsum(-1) - 1, torch.full_like(pos, P)).clamp(max=P)
                pk = torch.zeros(B, ch, P + 1, dtype=torch.long, device=dev).scatter_(2, dest, pos)[..., :P]
                ok = (torch.arange(P, device=dev) < ok.sum(-1, keepdim=True)) & okq
                if key_valid is not None:
                    ok = ok & _take(key_valid.bool(), pk)
                lo = torch.einsum("bqhd,bqpd->bqhp", qc, _take(kf, pk).float()) * sc
                logits.append(lo.masked_fill(~ok[:, :, None, :], NEG))
                vals.append(("own", _take(vu, pk).float()))
                chosen.scatter_(2, ids, off < top_k)
            if summaries:
                # entries the chunk may read: the concepts of blocks ≤ tau − 2, then every higher level
                sel = torch.cat([torch.arange(n1, device=dev), torch.arange(C1, hi_e, device=dev)])
                frm, edoc = tree.frm[:, sel], tree.doc[:, sel]
                vis = (qp[None, :, None] >= frm[:, None, :]) & (edoc[:, None, :] == qd[..., None]) & okq
                gone = torch.zeros(B, ch, sel.numel(), dtype=torch.bool, device=dev)
                gone[:, :, :n1] = chosen[:, :, :n1]
                if Xc is not None:
                    gone[:, :, n1:] = Xc
                    pe = (tree.par[:, sel] - C1).clamp_min(0)[:, None, :].expand(B, ch, sel.numel())
                    vis = vis & ((qp[None, :, None] < tree.pfrm[:, sel][:, None, :]) | Xc.gather(2, pe))
                vis = vis & ~gone
                n = tree.n[:, sel]
                bias = torch.where(n > 0, n.clamp_min(1.0).log(), torch.zeros_like(n)).detach()[:, None, None, :]
                if variance:
                    bias = bias + ((qc.detach() ** 2).sum(-1, keepdim=True) / (2 * d)) \
                        * tree.var[:, sel].detach()[:, None, None, :]
                if logrho is not None:
                    bias = bias + logrho[:, s0:s1][:, :, None, None]
                lsum = torch.einsum("bqhd,bcd->bqhc", qc, tree.key[:, sel].float()) * sc + bias
                logits.append(lsum.masked_fill(~vis[:, :, None, :], NEG))
                if tree.val_h is not None:
                    vals.append(("heads", tree.val[:, sel, None].float() + tree.val_h[:, sel].float()))
                else:
                    vals.append(("shared", tree.val[:, sel].float()))
        w = torch.nan_to_num(torch.softmax(torch.cat(logits, dim=-1), dim=-1), nan=0.0)
        o, a = 0.0, 0
        for lg, (kind, val) in zip(logits, vals):
            n_ = lg.shape[-1]
            wi = w[..., a:a + n_]
            a += n_
            if kind == "shared":
                o = o + torch.einsum("bqhk,bkd->bqhd", wi, val)
            elif kind == "heads":
                o = o + torch.einsum("bqhk,bkhd->bqhd", wi, val)
            else:
                o = o + torch.einsum("bqhp,bqpd->bqhd", wi, val)
        out.append(o.to(q.dtype))
        s0 = s1
    return torch.cat(out, dim=1)


# ------------------------------------------------------------------------------------------------ the top-down read
def _pick(x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """x [B, E, …] at ids [B, …] → [B, …, …]."""
    B = x.shape[0]
    idx = ids.reshape(B, -1, *([1] * (x.dim() - 2))).expand(-1, -1, *x.shape[2:])
    return x.gather(1, idx).view(*ids.shape, *x.shape[2:])


MEMBER_CAP = 16  # members of a concept the re-rank scores (concepts average 8; under 1 % have more than 16)


def member_table(gi) -> torch.Tensor:
    """[B, G, F] long: each concept's member positions, oldest first (−1 = none); built once per index."""
    mem = getattr(gi, "_member_table", None)
    if mem is None:
        from nn.exact_read import ChoiceList

        mem = ChoiceList(gi, int(gi.codes.shape[1]), 1, cap=1, m=1).members()
        object.__setattr__(gi, "_member_table", mem)
    return mem


@torch.no_grad()
def member_best(q: torch.Tensor, kt: torch.Tensor, mem: torch.Tensor, gids: torch.Tensor, valid: torch.Tensor,
                lo: torch.Tensor, hi: torch.Tensor, key_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The exact score of each of a query's candidate concepts: the best of its member tokens' own scores (q·k, the
    best head) among the members the query may open, positions in [lo, hi]. q [B, ch, h, d], kt [B, S, d] the token
    keys, mem [B, G, F] (`member_table`), gids / valid [B, ch, m], lo / hi [B or 1, ch]. Returns [B, ch, m] fp32
    (−inf: no member to open). A concept's first `MEMBER_CAP` members are scored (the rare larger concept is judged
    by those); the queries go in slices, so the gathered keys stay near 2²⁷ numbers whatever the chunk."""
    B, ch, m = gids.shape
    mem = mem[:, :, :MEMBER_CAP]
    Fm = mem.shape[2]
    bi = torch.arange(B, device=gids.device)[:, None, None]
    step = max(1, (1 << 27) // max(B * m * Fm * q.shape[-1], 1))
    kv = None if key_valid is None else key_valid.bool()
    out = []
    for a in range(0, ch, step):
        z = slice(a, a + step)
        pos = mem[bi, gids[:, z]]                                                        # [B, c, m, F]
        ok = valid[:, z, :, None] & (pos >= lo[:, z, None, None]) & (pos <= hi[:, z, None, None])
        pc = pos.clamp_min(0).flatten(2)                                                 # [B, c, m·F]
        if kv is not None:
            ok = ok & kv[bi, pc].view_as(ok)
        sc = torch.matmul(q[:, z], kt[bi, pc].to(q.dtype).transpose(2, 3))               # [B, c, h, m·F]
        out.append(sc.amax(2).float().view(pos.shape).masked_fill(~ok, NEG).amax(-1))
    return torch.cat(out, dim=1)


@torch.no_grad()
def sparse_index(tree: TreeIndex) -> dict:
    """What the top-down read needs besides the tree. `kids[ℓ]` = (order [B, n_ℓ] long, start [B, n_{ℓ+1}] long,
    count [B, n_{ℓ+1}] long): the entries of level ℓ sorted by parent, and where each node of level ℓ + 1 finds its
    children in that order (a node has 8 children on average and up to 64: packed, not padded). `roots[ℓ]` = (ids
    [B, R] long, ok [B, R] bool): the level's nodes that never get a parent (the top level, a document's last
    containers, the children of a container that holds two documents), or None when the level has none.
    `doc_roots[ℓ]` = (ids [B, R'] long, frm [B, R'] long, off int) or None (2026-12-17): the roots of a document
    (doc ≥ 0, the only ones a query may follow or read as a summary) in entry order, their first readable positions
    (BIG where a row has fewer) and the level's distance from a container's first position to its first readable
    one. In entry order both a root's container start and its first readable position only grow (containers follow
    the row; documents are contiguous), so a block of queries finds its documents' roots as one range of them
    (`_root_blocks`): a row packed with hundreds of short documents has hundreds of times the roots of a row of one
    book, and a query may read only its own document's."""
    B = tree.n.shape[0]
    dev = tree.n.device
    kids, roots, doc_roots = {}, {}, {}
    for lv in range(1, tree.levels + 1):
        lo, hi = tree.span(lv)
        frm, pfrm = tree.frm[:, lo:hi], tree.pfrm[:, lo:hi]
        fr = (frm < BIG) & (pfrm >= BIG)
        R = int(fr.sum(1).max()) if hi > lo else 0
        roots[lv] = doc_roots[lv] = None
        if R:
            idx = fr.to(torch.int8).argsort(dim=1, descending=True, stable=True)[:, :R]
            roots[lv] = (idx + lo, fr.gather(1, idx))
            fd = fr & (tree.doc[:, lo:hi] >= 0)
            Rd = int(fd.sum(1).max())
            if Rd:
                di = fd.to(torch.int8).argsort(dim=1, descending=True, stable=True)[:, :Rd]
                cb = 1 if lv <= 2 else tree.fan ** (lv - 2)                     # blocks a container of the level spans
                doc_roots[lv] = (di + lo, torch.where(fd.gather(1, di), frm.gather(1, di), torch.full_like(di, BIG)),
                                 (cb + 1) * tree.cidx.block)
        if lv == tree.levels:
            break
        plo, phi = tree.span(lv + 1)
        n_par, n_c = phi - plo, hi - lo
        has = (frm < BIG) & (pfrm < BIG)
        key = torch.where(has, tree.par[:, lo:hi] - plo, torch.full_like(frm, n_par))
        order = key.argsort(dim=1, stable=True)
        cnt = torch.zeros(B, n_par + 1, dtype=torch.long, device=dev).scatter_add_(1, key, torch.ones_like(key))
        start = cnt.cumsum(1) - cnt
        kids[lv] = (order + lo, start[:, :n_par], cnt[:, :n_par])
    return {"kids": kids, "roots": roots, "doc_roots": doc_roots}


# The top-down read scores, per block of queries, only the roots of the block's documents (`_root_blocks`). False:
# every query scores every root of the row, as before 2026-12-17 (the reference of tests/test_concept_tree.py).
ROOTS_BY_DOC = True


@torch.no_grad()
def _root_blocks(doc_roots: tuple, doc_start: torch.Tensor, blk: int) -> tuple:
    """Each block of queries' range of one level's roots of a document (`sparse_index` `doc_roots`): the roots whose
    container starts at or after the start of the document at the block's first position (the block's documents
    and none before them), readable by the block's last position. That holds every root any of the block's queries
    may follow or read (its own document's, readable at its position); the read's masks stay as they are. Positions
    only, no sort and no document ids: values below 2²⁴ for rows up to 16M (MPS sorts int64 through fp32).
    doc_start [B, S] (each position's document start) → (ids [B, R'], start [B, T], count [B, T], the largest count
    of each block over the rows: a list of T ints), T = ⌈S / blk⌉."""
    ids, frm, off = doc_roots
    B, S = doc_start.shape
    T = -(-S // blk)
    first = torch.arange(T, device=frm.device) * blk
    last = (first + blk).clamp(max=S) - 1
    start = torch.searchsorted(frm, (doc_start[:, first] + off).contiguous())
    end = torch.searchsorted(frm, last[None].expand(B, T).contiguous(), right=True)
    cnt = (end - start).clamp_min(0)
    return ids, start, cnt, cnt.amax(0).tolist()


def set_tree_carry(model, keep: int, mode: str = "add", upto: int = 2) -> None:
    """Test time (2026-12-08): every tree read of `model` carries the first `keep` tokens each pass of a looped
    reading layer opened to the later passes of the same forward (`tree_read_sparse` `carry`); 0 switches it off.
    `mode` "add": a later pass reads them beside its own choice; "replace" (2026-12-09): the first `upto` passes
    choose, every later pass reads only their places (at 10M the later passes' own choices outcompete the place
    the first passes found). The model empties the store at the start of every forward
    (`PerceiverARLM._tree_carry_stores`). Not saved with the model; the cached decoder refuses it (callers fall back
    to a full forward per token)."""
    if mode not in ("add", "replace") or int(upto) < 1:
        raise ValueError("tree carry: mode add | replace, upto >= 1")
    stores = []
    for mod in model.modules():
        if isinstance(getattr(mod, "tree", None), dict):
            mod.tree["carry"] = int(keep)
            mod.tree["carry_mode"] = mode
            mod.tree["carry_upto"] = int(upto)
            mod.tree_carry_store = {} if keep > 0 else None
            if keep > 0:
                stores.append(mod.tree_carry_store)
    model._tree_carry_stores = stores or None


def set_stream_slice(model, chunk: int) -> int:
    """Evaluation (2026-12-19): the streamed read (`PerceiverARLM.hidden_states_streamed`) builds each window's
    concepts and member links `chunk` blocks at a time (`nn.concept_memory.build_concepts_sliced`): the same index,
    a fraction of the peak memory, so a 10M row fits a 24 GB card. 0 switches it off (the whole-row build). Only
    the streamed read looks at it. Returns the tree reads changed."""
    n = 0
    for mod in model.modules():
        if isinstance(getattr(mod, "tree", None), dict):
            mod.tree["stream_slice"] = max(0, int(chunk))
            n += 1
    return n


# The scan of every closed concept (`tree_read_sparse`'s `scan_concepts`), 2026-12-22: `SCAN_FAST` False is the scan
# as first written (a product and a running maximum per head, a mask per chunk, one top-k over the row), the
# reference of tests/test_scan_fast.py. `SCAN_HEADS`: heads per product in the fast scan (0 = all in one).
# `SCAN_GROUP`: the group size of the two-step top-k (0 = one top-k over the row).
SCAN_FAST = True
SCAN_HEADS = 0
SCAN_GROUP = 64
# `SCAN_PRE` n > 1 (off by default; rows of `SCAN_PRE_FROM` concepts or more): the scan's products are made in half
# precision, which only pick n × the wanted number of candidates per query; the candidates' scores are then computed
# in fp32 as before and decide. A query's choice is the full fp32 scan's unless a concept outside its candidates
# was misjudged by more than the margin checked for it: the fp32 score of its last chosen concept must exceed the
# half-precision score of its last candidate by twice the largest half-precision error seen on its candidates, and
# by `SCAN_PRE_GAMMA` × |q| × the largest concept key norm; a query that fails the check is scanned in fp32.
# `SCAN_STATS` counts the queries scanned this way and those scanned again.
SCAN_PRE = 0
SCAN_PRE_FROM = 1 << 16
SCAN_PRE_GAMMA = 0.01
SCAN_PRE_DTYPE = torch.float16
SCAN_STATS = {"queries": 0, "again": 0}
# The top-down read's chunks of queries (2026-12-22). `tree_read_sparse` reads its queries a chunk at a time, sized so
# a chunk's working memory stays near a number of elements (`per` a query: the candidates' logits, keys and values).
# Every chunk carries a fixed cost of 15-25 ms on the host (the walk down, the gathers and the masks are a few
# thousand small kernels), so small chunks leave the card idle: at the first size, 2^28, a 141.5M model's chunk is
# one 512-token block up to 262k tokens, half a block from there (a fifth level in the tree: every block then
# takes two chunks, +12 s per 65k-token window on a 3090, card utilisation 41-49 %), a seventh of a block at 10M.
# Two things make the chunks larger without changing what is computed (a query's read does not depend on its
# chunk; the results differ by float rounding, as with any other chunk size):
#   * the fast scan's products are sliced by their own budget (`SCAN_ELEMS` elements a product), so a query's row
#     over every concept (2 × the concepts: most of `per` past 1M) no longer counts in the chunk's size;
#   * without a graph on a CUDA card a chunk is `CHUNK_MAX` elements (2^30: three to four blocks of a 141.5M
#     model's queries, about 3 GB of working memory), as long as that is within the share `CHUNK_ROOM` of the
#     memory the card has free when the read starts (at `CHUNK_BYTES` bytes an element: with 0.4 and 4, from
#     10.7 GB free). With less free it shrinks with the free memory, never below `CHUNK_ELEMS`. A fixed size
#     wherever memory allows, so that two runs of one document cut their queries alike (the float rounding of a
#     read depends on its chunks). `CHUNK_ROOM` 0: `CHUNK_ELEMS` whatever is free (the read as first written).
CHUNK_ELEMS = 1 << 28
CHUNK_ROOM = 0.4
CHUNK_MAX = 1 << 30
CHUNK_BYTES = 4
SCAN_ELEMS = 1 << 28


def chunk_elems(dev: torch.device, grad: bool, free: Optional[int] = None) -> int:
    """The elements of working memory one chunk of a top-down read's queries may take (see `CHUNK_ROOM`): `CHUNK_MAX`
    when the card's free memory allows it, less when it does not, `CHUNK_ELEMS` under a gradient, off a CUDA card
    and at least. `free`: the free bytes, for the tests (else read from the card)."""
    if grad or CHUNK_ROOM <= 0 or (dev.type != "cuda" and free is None):
        return CHUNK_ELEMS
    if free is None:
        free = torch.cuda.mem_get_info(dev)[0] + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
    return int(max(CHUNK_ELEMS, min(CHUNK_MAX, CHUNK_ROOM * free / CHUNK_BYTES)))


class _Top(NamedTuple):
    values: torch.Tensor
    indices: torch.Tensor


def _top_grouped(score: torch.Tensor, m: int) -> tuple:
    """`score.topk(m, -1)` for wide rows, in two steps: the largest of each run of `SCAN_GROUP` entries, the best
    `m` runs, then the best `m` entries of those runs (and of the row's last, incomplete run). The row's best m
    entries lie in its best m runs (a run that holds one of them has a maximum no smaller than it, and fewer than
    m runs can have a larger one), so the result is the direct top-k's wherever the scores differ; entries of
    equal score at the cut, and the −inf entries of a row with fewer than m real ones, may come out as other ids
    of the same score. score [B, c, n] fp32 → (values, ids) [B, c, m], best first."""
    n = score.shape[-1]
    g = int(SCAN_GROUP)
    if g <= 1 or n < 8 * g * m:
        top = score.topk(m, dim=-1)
        return top.values, top.indices
    B, c = score.shape[:2]
    ng = n // g
    body = score[..., :ng * g].view(B, c, ng, g)
    runs = body.amax(-1).topk(m, dim=-1).indices                                         # [B, c, m]
    cand = body.gather(2, runs[..., None].expand(B, c, m, g)).flatten(2)                 # [B, c, m · g]
    ids = (runs[..., None] * g + torch.arange(g, device=score.device)).flatten(2)
    if ng * g < n:
        cand = torch.cat([cand, score[..., ng * g:]], -1)
        ids = torch.cat([ids, torch.arange(ng * g, n, device=score.device).expand(B, c, -1)], -1)
    top = cand.topk(m, dim=-1)
    return top.values, ids.gather(2, top.indices)


def scan_on(t: dict, i: int) -> bool:
    """Whether pass `i` of a looped reading layer scans every closed concept: the tree's `scan`, and with
    `scan_passes` n > 0 (off by default, `set_scan_passes`) only on its first n passes."""
    n = int(t.get("scan_passes", 0) or 0)
    return bool(t.get("scan")) and (n <= 0 or int(i) < n)


def set_scan_passes(model, n: int) -> int:
    """Test time (2026-12-22), an option that changes the read: only the first `n` passes of a looped reading layer
    scan every closed concept; the later passes choose by the walk down the tree alone (what a model trained without
    the scan does on every pass). The scan is the part of a long read whose time grows with the number of concepts
    per query. 0: every pass scans (the default). Returns the tree reads changed."""
    k = 0
    for mod in model.modules():
        if isinstance(getattr(mod, "tree", None), dict):
            mod.tree["scan_passes"] = max(0, int(n))
            k += 1
    return k


def set_stream_reuse(model, on: bool = True) -> int:
    """Long sessions (2026-12-22): the streamed read keeps each block's grouping from one window to the next
    (`Attention._tree_read_window`, `build_concepts_sliced`'s `known`) instead of grouping every block of the row
    again in every window and pass. On by default: the same concepts (a block's grouping depends on its own keys
    alone; tests/test_stream_reuse.py); `False` is the earlier whole-row build, the reference. Returns the tree
    reads changed."""
    n = 0
    for mod in model.modules():
        if isinstance(getattr(mod, "tree", None), dict):
            mod.tree["stream_reuse"] = bool(on)
            n += 1
    return n


def reads_top_down(reads: RowReads, route: str) -> bool:
    """A read the top-down path can make: a bound at every level, every row choosing by a node's own estimate."""
    own = bool(reads.descent.all()) if reads.descent is not None else route != "lookahead"
    return own and bool((reads.follow[:, 2:] != ALL).all())


def tree_read_sparse(q, k, v, *, tree: TreeIndex, reads: RowReads, doc, ds, n_sinks: int, key_valid, top_k: int,
                     width: int, variance: bool = True, summaries: bool = True, open_tokens: bool = True,
                     dv_tok: Optional[torch.Tensor] = None, sum_len: int = 0, q_offset: int = 0, chunk: int = 0,
                     index: Optional[dict] = None, reuse: Optional[torch.Tensor] = None,
                     scan: bool = False, span: int = 0, rerank: int = 0,
                     carry: Optional[dict] = None) -> torch.Tensor:
    """The bounded read made top-down, for rows of any length (2026-11-27). The table and streamed reads score every
    concept of the row for every query before they bound what is read, so their cost per query grows with the row
    (the reason no row was longer than 65,536 tokens). Here a query scores, level by level from the top, only the
    nodes it may reach: the children of the nodes it followed one level up, and the level's roots (nodes whose
    parent is not closed yet, or never will be). Its cost is `follow` × children per level whatever the row's length.
    A container that holds two documents is never built, so its children stay roots: a row packed with hundreds of
    short documents has hundreds of times the roots of a row of one book. Each block of queries scores only the roots
    of its own documents (2026-12-17, `_root_blocks`), so the cost does not grow with the documents in a row either.

    The same read as `tree_read_stream` for rows that choose by a node's own estimate (`descent`) with a bound at
    every level (`reads_top_down`): the same followed nodes, opened tokens and readable summaries, one fp32 softmax
    over the window ‖ sinks ‖ opened tokens ‖ summaries. Differentiable. With gradients on, a chunk of queries
    is computed without a graph and recomputed for its own backward (`_SparseChunk`), and what it owes the row's
    tensors (keys, values, node keys and values) is added to one buffer per tensor that reaches them once
    (`_SparseAnchor`): neither the memory nor the time of a training step grows faster than the row.
    q [B, Q, h, d] holds the queries [q_offset, q_offset + Q). Returns [B, Q, h, d].

    `scan`: the tokens are opened from the best concepts of the whole row (`choose_chunk`'s `scan`): every closed
    concept is scored, head by head with a running maximum (one matrix product each: 8 numbers per token of the
    row, no table), and the walk down bounds the summaries only. The cost per query then grows with the row, with
    a small constant.

    `span` n > 0 (experimental, this read only): every opened token brings the n tokens after it (inside the
    query's document and before its window), the best concepts' runs first, each position once, within the same
    cap. A fact is a run of tokens: the released model finds where a planted number starts at 256k (the first
    token right in 6 of 8) and loses the digits after it, because each later digit must win the choice again by a
    weak cue (the digit before it), while the place itself keeps matching the question.

    `rerank` n > 0 (with `scan`): the scan's best n concepts (by the summary's estimate) are put in the order of
    their best member token's own score for the query (`member_best`), and the best `width` of those open tokens.
    A summary stands for about 8 tokens: the one token a query wants can score at the top of the row while its
    summary ranks in the hundreds (planted numbers at 128k-256k, 2026-11-27), and a place found by one pass of the
    reading layer is lost by the next. The cost is n × 8 more keys gathered per query, whatever the row's length.

    `reuse` [B, Q, h, d]: this call's output, computed before from the same inputs (a gradient checkpoint's
    recomputation of the layer): the chunks hand it on instead of computing it again; their backward is unchanged.

    `carry` {"keep": n, "store": dict} (test time only, 2026-12-08; the model's `tree_carry`, `set_tree_carry`): the
    passes of a looped reading layer (`message_loop_rounds`) are separate calls on the same positions, and each
    chooses its tokens from scratch. At 10M the published model opens a planted number on its first passes and its
    later passes' queries move off it (5 of 7 missed digits). With `carry`, every query also reads the first n
    tokens each earlier pass of this forward opened for it (best concepts first), beside the ones this pass opens
    (each position once); `store` holds them per chunk of queries from one pass to the next, and the model empties
    it at the start of every forward. That lifts 512k – 2M and leaves 10M where it was: there the later passes' own
    choices outcompete the carried place (2026-12-09). `"mode": "replace"` with `"upto": p`: the first p passes
    choose, every later pass reads only their places (the union of their first n each) instead of its own."""
    from nn.exact_read import ChoiceList, counts

    if carry is not None and carry.get("pass") is None and torch.is_grad_enabled() and q.requires_grad:
        raise ValueError("tree_carry without a pass index is a test-time read (no gradient through the carried places)")
    B, Q, h, d = q.shape
    S = int(k.shape[1])
    q0 = int(q_offset)
    dev = q.device
    sc = d ** -0.5
    blk = tree.cidx.block
    L, P, fan = tree.levels, tree.probes, tree.fan
    if bool((reads.follow[:, 2:] == ALL).any()):
        raise ValueError("the top-down read needs a bound on the nodes followed at every level")
    kt, vt = k[:, :, 0], v[:, :, 0]
    vu = vt if dv_tok is None else vt + dv_tok[:, :, 0].to(vt.dtype)
    gi = tree.cidx.groups
    ix = index if index is not None else sparse_index(tree)
    loc_dfs: dict = {}                                                                   # `local_dfs`, built once
    logrho = summary_log_scale(ds, S, blk, sum_len) if summaries else None
    wide = tree.val_h is not None
    fol = reads.follow
    if ROUTE_FOLLOW:  # chosen levels wider than the read's own bound (a test-time switch)
        fol = fol.clone()
        for lv_, n_ in ROUTE_FOLLOW.items():
            if 2 <= lv_ <= L:
                fol[:, lv_] = int(n_)
    kmax = [0, 0] + [int(fol[:, lv].max()) for lv in range(2, L + 1)]
    logn = torch.where(tree.n > 0, tree.n.clamp_min(1.0).log(), torch.zeros_like(tree.n)).detach().float()
    var = tree.var.detach().float()
    # dot products and values in the queries' own precision (bf16 under autocast, as the flex kernel); logits and
    # the softmax in fp32
    wd = q.dtype
    # the row's tensors, by slot: the graph's own (`orig`) and their data (`bigs`, what a chunk reads)
    KT, VT, VU, KEY, VAL, VALH = 0, 1, (1 if dv_tok is None else 2), 3, 4, 5
    orig = [kt.to(wd), vt.to(wd), None if dv_tok is None else vu.to(wd), tree.key.to(wd), tree.val.to(wd),
            tree.val_h.to(wd) if wide else None]
    bigs = [None if t is None else t.detach() for t in orig]
    needs = [t is not None and t.requires_grad for t in orig]
    opens = open_tokens and bool((reads.cap > 0).any())
    members = [None]
    rr = int(rerank) if (scan and opens) else 0
    if rr > 0:
        members[0] = member_table(gi)
    # the roots a block of queries scores (2026-12-17): its documents' share of the level's roots (`_root_blocks`),
    # whatever the row's number of documents; every root of the row only where the walk down opens the tokens (level
    # 1 without the scan: a concept of another document may take one of a query's `width` places there, as in the
    # streamed and table reads, so the read must score them all to stay that read)
    rblk = {}
    if ROOTS_BY_DOC and "doc_roots" in ix:
        for lv in range(1, L + 1):
            if ix["roots"][lv] is not None and not (lv == 1 and opens and not scan):
                dr = ix["doc_roots"][lv]
                rblk[lv] = None if dr is None else _root_blocks(dr, gi.doc_start, blk)

    def n_roots(lv: int) -> int:
        if lv in rblk:
            return max(rblk[lv][3]) if rblk[lv] is not None else 0
        return ix["roots"][lv][0].shape[1] if ix["roots"][lv] is not None else 0

    # a query's own candidates: about 8 children per followed node (the chunk size's estimate, with a margin)
    n_own = sum(max(kmax[lv + 1], 1) * 12 + 8 for lv in range(1, L))
    n_sh = sum(n_roots(lv) + (2 * fan + 1) * P for lv in range(1, L + 1))
    per = (2 * blk + n_sh) * h + (n_sinks + top_k + n_own) * (h + 2 * d) + (n_own * h * d if wide else 0)
    C1 = tree.n_concepts
    grad = torch.is_grad_enabled() and (q.requires_grad or any(needs))
    if scan:  # a query's row of the scan; the fast scan slices its products by their own budget (`SCAN_ELEMS`)
        own_slices = SCAN_FAST and WATCH is None and SCAN_ELEMS > 0 and not grad
        per += 4 * min(max(int(width), int(rerank)), C1) if own_slices else 2 * C1
    acc: dict = {}                                                                       # slot → the gradient so far
    scan_keys: list = []                                                                 # the scan's key matrix, once
    ex_keys: list = []                                                                   # the exact ranking's, once

    def exact_keys():
        if not ex_keys:
            k1 = bigs[KEY][:, :C1].detach().float() * sc
            ex_keys.append((torch.cat([k1, var[:, :C1, None]], -1) if variance else k1).transpose(1, 2).contiguous())
        return ex_keys[0]

    bx_keys: list = []                                                                   # the box ranking's, once

    def box_keys():
        if not bx_keys:
            bx_keys.append(box_bounds(tree, bigs[KEY][:, :C1].detach().float() * sc))
        return bx_keys[0]

    nd_keys: list = []                                                                   # the lookahead's, once

    def node_keys():
        if not nd_keys:
            kn = bigs[KEY][:, C1:].detach().float() * sc
            nd_keys.append((torch.cat([kn, var[:, C1:, None]], -1) if variance else kn).transpose(1, 2).contiguous())
        return nd_keys[0]

    ex_win: dict = {}                                                                    # window start → its rows
    loc_qs: dict = {}                                                                    # the local scoring's queries

    def loc_q(s0: int, s1: int) -> torch.Tensor:
        """The chunk's queries as `ex_rows` gives them to the table (fp32, |q|²/2d last with the variance term)."""
        if (s0, s1) not in loc_qs:
            loc_qs.clear()
            qcw = q[:, s0 - q0:s1 - q0].detach()
            qa_ = qcw.to(wd).float()
            if variance:
                qa_ = torch.cat([qa_, (qcw ** 2).sum(-1, keepdim=True) / (2 * d)], -1)
            loc_qs[(s0, s1)] = qa_
        return loc_qs[(s0, s1)]

    def ex_rows(s0: int, s1: int) -> torch.Tensor:
        """Rows s0 … s1 of the walk's scoring table (`exact_node_mass`), computed a window of queries at a time (one
        slice of `EXACT_ELEMS`, at least `EXACT_WINDOW`) and kept for the next chunks and the backward pass's
        recompute, the last two windows (2026-12-28: training's chunks hold 512 queries, and one call a chunk was
        mostly per-call overhead). Each query's row is its own, so the table is the one chunk by chunk."""
        W = max(int(EXACT_WINDOW), EXACT_ELEMS // max(C1, 1))
        parts, a = [], s0
        while a < s1:
            w0 = q0 + (a - q0) // W * W
            w1 = min(q0 + Q, w0 + W)
            if w0 not in ex_win:
                while len(ex_win) >= 2:
                    ex_win.pop(next(iter(ex_win)))
                qcw = q[:, w0 - q0:w1 - q0].detach()
                qa_ = qcw.to(wd).float()
                if variance:
                    qa_ = torch.cat([qa_, (qcw ** 2).sum(-1, keepdim=True) / (2 * d)], -1)
                pool = "max" if ROUTE_HEADS == "max" else ("none" if ROUTE_SHARE in ("cand", "seen") else "mass")
                ex_win[w0] = exact_node_mass(qa_, torch.arange(w0, w1, device=dev), doc[:, w0:w1], tree, exact_keys(),
                                             logn, pool,
                                             keys_nodes=node_keys() if ROUTE_LOOK else None,
                                             depth=int(ROUTE_LOOK) if ROUTE_LOOK else 1)  # [B, w, E − C1]
            b = min(s1, w1)
            parts.append(ex_win[w0][:, a - w0:b - w0])
            a = b
        return parts[0] if len(parts) == 1 else torch.cat(parts, 1)
    # what the fast scan makes from the tree alone (its key matrix and bias row: a pass over every concept) is kept
    # on the tree between calls without a gradient, for as long as the tree holds the same tensors
    scan_sig = (bool(variance), str(q.dtype), id(tree.key), id(tree.route_key), id(tree.var), id(tree.n),
                id(tree.route_bias), id(gi.g_close))
    kept_scan = getattr(tree, "_scan_cache", None)
    if scan and SCAN_FAST and WATCH is None and not grad and kept_scan is not None and kept_scan[0] == scan_sig:
        scan_keys.extend(kept_scan[1:3])

    def accumulate(leaves: list, grads) -> None:
        for (slot, where, _), g in zip(leaves, grads):
            if g is None:
                continue
            a = acc.get(slot)
            if a is None:
                a = acc[slot] = torch.zeros(bigs[slot].shape, dtype=torch.float32, device=dev)
            if isinstance(where, slice):
                a[:, where] += g.float()
            else:
                idx = where.reshape(B, -1)
                gg = g.reshape(B, idx.shape[1], *a.shape[2:]).float()
                a.scatter_add_(1, idx.reshape(B, -1, *([1] * (a.dim() - 2))).expand_as(gg), gg)

    @torch.no_grad()
    def scan_top(qa, qp, m_top):
        """The scan's best `m_top` concepts per query, (scores, ids) [B, ch, m_top] (2026-12-22, `SCAN_FAST`): the
        same scores as the head-by-head scan below, with less work around the products. (1) A concept is readable
        from a fixed position on and the concepts are in the order of the row, so a chunk of queries sees a prefix
        of them: only that prefix is multiplied (half the work of a single forward over a whole row), and only the
        few concepts that some of the chunk's queries see and others do not are masked. (2) What does not depend on
        the query (log n, empty concepts, a row without a cap) is one bias row, made once per call. (3) The heads
        go through one product and one maximum (`SCAN_HEADS` at a time), the queries in slices so the products
        stay the size the head-by-head scan held. (4) The best of several hundred thousand concepts are found
        group by group (`_top_grouped`)."""
        if len(scan_keys) < 2:
            bias = torch.where(tree.n[:, :C1] > 0, logn[:, :C1], torch.full_like(logn[:, :C1], NEG))
            if tree.route_bias is not None:
                bias = bias + tree.route_bias[:, :C1].detach().float()
            if not bool((gi.g_close[:, 1:] >= gi.g_close[:, :-1]).all()) or not bool(
                    (gi.g_close == gi.g_close[:1]).all()):
                raise ValueError("the fast scan needs the concepts in the order they become readable")
            scan_keys.append((bias, gi.g_close[0].contiguous(), torch.arange(C1, device=dev)))
            if not grad:  # a tree read again and again (the cached decoder: once per token and pass) keeps them
                object.__setattr__(tree, "_scan_cache", (scan_sig, scan_keys[0], scan_keys[1]))
        bias, close, ar_c = scan_keys[1]
        no_cap = None if (B == 1 or bool((reads.cap > 0).all())) else ~(reads.cap > 0)   # rows that open nothing
        ch, D = qa.shape[1], qa.shape[-1]
        nv = torch.searchsorted(close, qp, right=True)                                   # [ch] concepts each sees
        n_lo, n_hi = int(nv.min()), min(C1, max(int(nv.max()), m_top))
        keys = scan_keys[0][:, :, :n_hi]
        g = h if SCAN_HEADS <= 0 else min(h, int(SCAN_HEADS))

        def mask(best, nv_):  # what a query may not open: concepts closing after it, rows without a cap
            if n_lo < n_hi:  # the concepts that close inside the chunk's positions (and the padding to m_top)
                best[:, :, n_lo:].masked_fill_(ar_c[None, None, n_lo:n_hi] >= nv_[None, :, None], NEG)
            if no_cap is not None:
                best.masked_fill_(no_cap[:, None, None], NEG)

        def exact(qs, nv_):  # the fp32 scan of a slice of the chunk's queries
            c_ = qs.shape[1]
            best = None
            for h0 in range(0, h, g):
                hs = qs[:, :, h0:h0 + g]
                sh = torch.bmm(hs.reshape(B, c_ * hs.shape[2], D), keys)                 # [B, c · heads, n_hi]
                if hs.shape[2] > 1:
                    sh = sh.view(B, c_, hs.shape[2], n_hi).amax(2)
                best = sh if best is None else torch.maximum(best, sh, out=best)
            best += bias[:, None, :n_hi]
            mask(best, nv_)
            return _top_grouped(best, m_top)

        pre = int(SCAN_PRE)
        pool = pre * m_top
        if pre > 1 and C1 >= int(SCAN_PRE_FROM) and n_hi >= 4 * pool and ch >= 32:  # not a decoder's one query
            if len(scan_keys) < 3:  # the half-precision copies and the norm bound, once per tree
                k16 = scan_keys[0].to(SCAN_PRE_DTYPE).contiguous()
                scan_keys.append((k16, bias.to(SCAN_PRE_DTYPE), scan_keys[0].transpose(1, 2),
                                  float(scan_keys[0].norm(dim=1).max())))
            k16, b16, base, a_max = scan_keys[2]
            # half the bytes per product: twice the queries per slice
            step = (max(1, (2 * SCAN_ELEMS) // max(B * (h + 1) * n_hi, 1)) if SCAN_ELEMS > 0 and not grad
                    else max(1, (4 * ch) // (h + 1)))
            bi = torch.arange(B, device=dev)[:, None, None]
            vals, idxs = [], []
            with torch.autocast(device_type=qa.device.type, enabled=False):
                for a in range(0, ch, step):
                    qs, nv_ = qa[:, a:a + step], nv[a:a + step]
                    c_ = qs.shape[1]
                    sh = torch.bmm(qs.to(SCAN_PRE_DTYPE).reshape(B, c_ * h, D), k16[:, :, :n_hi])
                    sh = sh.view(B, c_, h, n_hi).amax(2)
                    sh += b16[:, None, :n_hi]
                    mask(sh, nv_)
                    av, ai = _top_grouped(sh, pool)                                      # the candidates, by fp16
                    del sh
                    ex = torch.matmul(qs, base[bi, ai].transpose(2, 3)).amax(2)          # their fp32 scores
                    ex = (ex + bias.gather(1, ai.flatten(1)).view_as(ex)).masked_fill(av == NEG, NEG)
                    top = ex.topk(m_top, dim=-1)
                    tv, ti = top.values, ai.gather(2, top.indices)
                    # the check: no concept outside the candidates can be among the best m_top
                    af = av.float()
                    seen = torch.where(af > NEG, (ex - af).abs(), torch.zeros_like(ex)).amax(-1)
                    eps = torch.maximum(2 * seen, SCAN_PRE_GAMMA * a_max * qs.norm(dim=-1).amax(-1)) + 1e-3
                    safe = (af[..., -1] == NEG) | (af[..., -1] + eps < tv[..., -1])
                    bad = (~safe).any(0).nonzero()[:, 0]
                    SCAN_STATS["queries"] += B * c_
                    if bad.numel():
                        SCAN_STATS["again"] += B * int(bad.numel())
                        rv, ri = exact(qs[:, bad], nv_[bad])
                        tv[:, bad], ti[:, bad] = rv, ri
                    vals.append(tv)
                    idxs.append(ti)
            return (vals[0], idxs[0]) if len(vals) == 1 else (torch.cat(vals, 1), torch.cat(idxs, 1))
        if SCAN_ELEMS > 0 and not grad:  # a product of `SCAN_ELEMS` elements, whatever the chunk's size
            step = max(1, SCAN_ELEMS // max(B * (g + 1) * n_hi, 1))
        else:
            step = max(1, (2 * ch) // (g + 1)) if g > 1 else ch
        vals, idxs = [], []
        with torch.autocast(device_type=qa.device.type, enabled=False):
            for a in range(0, ch, step):
                tv, ti = exact(qa[:, a:a + step], nv[a:a + step])
                vals.append(tv)
                idxs.append(ti)
        return (vals[0], idxs[0]) if len(vals) == 1 else (torch.cat(vals, 1), torch.cat(idxs, 1))

    @torch.no_grad()
    def scan_concepts(qw, qq, qp):
        """The best `width` concepts of the whole row for each query, by estimated mass (the largest over the
        heads): ids [B, ch, m] best first, and which of them are real choices."""
        # a concept's score for a head is q·key/√d + |q|² var / 2d + log n: the first two are one product of the
        # query with [key/√d, var] (the row's concepts, built once), the last does not depend on the head
        # In fp32 whatever the model's precision: the choice is among tens of thousands of concepts, and bf16 steps
        # of 0.125-0.25 at these scores would reorder the ones near the cut (the table read scores in fp32 too).
        if not scan_keys:
            # a learned routing key per concept when the call has one (nn/concept_router.py), else the mean key
            rk = tree.route_key if tree.route_key is not None else bigs[KEY]
            k1 = rk[:, :C1].detach().float() * sc
            scan_keys.append(torch.cat([k1, var[:, :C1, None]], -1).transpose(1, 2) if variance
                             else k1.transpose(1, 2))                                    # [B, d (+1), C1]
        qf = qw.float()
        qa = torch.cat([qf, qq], -1) if variance else qf                                 # [B, ch, h, d (+1)]
        m_top = min(max(int(width), rr), C1)
        if SCAN_FAST and WATCH is None:
            top = _Top(*scan_top(qa, qp, m_top))
        else:
            best = None
            with torch.autocast(device_type=qa.device.type, enabled=False):
                for hh in range(h):
                    sh = torch.bmm(qa[:, :, hh], scan_keys[0])                           # [B, ch, C1]
                    best = sh if best is None else torch.maximum(best, sh)
            may = ((gi.g_close[:, None, :] <= qp[None, :, None]) & (tree.n[:, None, :C1] > 0)
                   & (reads.cap > 0)[:, None, None])
            score = best.float() + logn[:, None, :C1]
            if tree.route_bias is not None:
                score = score + tree.route_bias[:, None, :C1].detach().float()
            score = score.masked_fill(~may, NEG)
            top = score.topk(m_top, dim=-1)
        if WATCH is not None and "rank" in WATCH:
            sel = qp >= WATCH["q0"]
            if bool(sel.any()):
                # the watched positions' concepts (layer 0's codes: concept id x 512 + order; negative = none) and
                # how many concepts of the row score above each, for each watched query
                code = gi.codes[0][:, WATCH["pos"].to(dev)]                              # [B, T]
                cid = torch.div(code, 512, rounding_mode="floor").clamp(0, C1 - 1).long()
                ss = score[:, sel]                                                       # [B, n, C1]
                mine = ss.gather(2, cid[:, None, :].expand(B, ss.shape[1], cid.shape[1]))
                rank = (ss[:, :, None, :] > mine[..., None]).sum(-1)
                rank = torch.where((code >= 0)[:, None, :] & torch.isfinite(mine), rank, torch.full_like(rank, -1))
                WATCH["rank"].append((qp[sel].cpu(), rank.cpu()))
        if WATCH is not None and "tok_rank" in WATCH:
            sel = qp >= WATCH["q0"]
            if bool(sel.any()):
                # the watched positions themselves: how many of the tokens the query may open (its document, before
                # its window) score above each by their own key (the best head): the choice an exact read would make
                tgt = WATCH["pos"].to(dev)
                st = torch.einsum("bnhd,bsd->bnhs", qf[:, sel], bigs[KT].float()).amax(2)  # [B, n, S]
                at = torch.arange(S, device=dev)[None, None, :]
                qs = qp[sel]
                st = st.masked_fill(~((at <= (qs - blk)[None, :, None])
                                      & (at >= gi.doc_start[:, qs][..., None])), NEG)
                mine = st[:, :, tgt]                                                     # [B, n, T]
                rk = (st[:, :, None, :] > mine[..., None]).sum(-1)
                rk = torch.where(mine > NEG, rk, torch.full_like(rk, -1))
                WATCH["tok_rank"].append((qs.cpu(), rk.cpu()))
        if rr > 0:
            # the candidates in the order of their best member token's own score; the best `width` are the choice
            gids = top.indices
            best = member_best(qw, bigs[KT], members[0], gids, top.values > NEG, gi.doc_start[:, qp],
                               (qp - blk)[None], key_valid)
            top = best.topk(min(int(width), gids.shape[2]), dim=-1)
            ids, ok = gids.gather(2, top.indices), top.values > NEG
        else:
            ids, ok = top.indices, top.values > NEG
        if WATCH is not None and WATCH.get("oracle"):
            sel = qp >= WATCH["q0"]
            if bool(sel.any()):
                # the ceiling: every concept the watched query may open, scored by its best member token's own
                # score (the largest over the heads; the tokens before the query's window, in its document)
                qs = qp[sel]
                st = torch.einsum("bnhd,bsd->bnhs", qf[:, sel], bigs[KT].float()).amax(2)  # [B, n, S]
                at = torch.arange(S, device=dev)[None, None, :]
                code = gi.codes[0]                                                       # [B, S]
                okt = ((at <= (qs - blk)[None, :, None]) & (at >= gi.doc_start[:, qs][..., None])
                       & (code >= 0)[:, None, :])
                if key_valid is not None:
                    okt = okt & key_valid.bool()[:, None, :]
                st = st.masked_fill(~okt, NEG)
                cid = torch.div(code, 512, rounding_mode="floor").clamp(0, C1 - 1).long()
                cb = torch.full((B, st.shape[1], C1), NEG, device=dev, dtype=st.dtype)
                cb = cb.scatter_reduce(2, cid[:, None, :].expand_as(st), st, "amax")
                cb = cb.masked_fill(~may[:, sel], NEG)
                ot = cb.topk(ids.shape[2], dim=-1)
                ids, ok = ids.clone(), ok.clone()
                ids[:, sel] = ot.indices
                ok[:, sel] = ot.values > NEG
        return ids, ok

    def relog(pk, okp, qp):
        """The recorder sees the set this pass reads (open_from logged this pass's own choice)."""
        if WATCH is not None:
            sel = qp >= WATCH["q0"]
            if bool(sel.any()) and WATCH.get("log"):
                tgt = WATCH["pos"].to(dev)
                hit = ((pk[:, sel][..., None] == tgt) & okp[:, sel][..., None]).any(2)
                WATCH["log"][-1] = (qp[sel].cpu(), hit.cpu(), okp[:, sel].sum(-1).cpu())

    @torch.no_grad()
    def carried(pk, okp, qp, okq, s0, s1):
        """`carry`: this pass's opened tokens [B, ch, P] and the first `keep` tokens every earlier pass of this
        forward opened for the same queries (each position once). "add": read both; "replace": the first `upto`
        passes read their own choice, every later pass reads only the earlier passes' (their first `keep` each).
        With a pass index (`carry["pass"]`, E42 2026-12-19) the store keeps each pass's picks under its index and a
        pass reads only the passes below it: a recomputation (layer checkpoint, `_SparseChunk` backward) sees what
        the forward saw, so the carry trains."""
        if carry is None:
            return pk, okp
        keep, store, key = int(carry["keep"]), carry["store"], (int(s0), int(s1))
        replace = carry.get("mode", "add") == "replace"
        top_p, top_ok = pk[..., :keep], okp[..., :keep]
        if carry.get("pass") is not None:
            r, upto = int(carry["pass"]), int(carry.get("upto", 2))
            ent = store.setdefault(("pass",) + key, {})
            if r not in ent:
                ent[r] = (top_p, top_ok)
            earlier = [ent[j] for j in sorted(ent) if j < (min(r, upto) if replace else r)]
            if not earlier:
                return pk, okp
            cp, cok = earlier[0]
            for p_, o_ in earlier[1:]:
                again = ((p_[..., :, None] == cp[..., None, :]) & cok[..., None, :]).any(-1)  # in an earlier pass
                cp, cok = torch.cat([cp, p_], -1), torch.cat([cok, o_ & ~again], -1)
            if replace:
                if r < upto:
                    return pk, okp
                pk, okp = cp, cok & okq
                relog(pk, okp, qp)
                return pk, okp
            dup = ((cp[..., :, None] == pk[..., None, :]) & okp[..., None, :]).any(-1)   # opened again this pass
            pk, okp = torch.cat([pk, cp], -1), torch.cat([okp, cok & ~dup & okq], -1)
            relog(pk, okp, qp)
            return pk, okp
        prev = store.get(key)
        if prev is None:
            store[key] = (top_p, top_ok, 1)
            return pk, okp
        cp, cok, n = prev
        if replace and n >= int(carry.get("upto", 2)):
            pk, okp = cp, cok & okq
            relog(pk, okp, qp)
            return pk, okp
        again = ((top_p[..., :, None] == cp[..., None, :]) & cok[..., None, :]).any(-1)  # already in the store
        store[key] = (torch.cat([cp, top_p], -1), torch.cat([cok, top_ok & ~again], -1), n + 1)
        if replace:
            return pk, okp
        dup = ((cp[..., :, None] == pk[..., None, :]) & okp[..., None, :]).any(-1)       # opened again this pass
        add = cok & ~dup & okq
        pk, okp = torch.cat([pk, cp], -1), torch.cat([okp, add], -1)
        relog(pk, okp, qp)
        return pk, okp

    @torch.no_grad()
    def open_from(gids, valid, qp, okq, s0, s1):
        """The tokens the chosen concepts open, best first until the row's cap: positions pk [B, ch, P], which of
        them are real okp, and the places used before each concept, off [B, ch, m] (`top_k`: not opened)."""
        ch, mm = gids.shape[1], gids.shape[2]
        lo_ = gi.doc_start[:, qp][..., None].expand(B, ch, mm)
        hi_ = (qp - blk)[None, :, None].expand(B, ch, mm)
        cnt = torch.where(valid, counts(gi, gids, lo_, hi_), torch.zeros_like(gids, dtype=torch.int32))
        off = cnt.cumsum(-1) - cnt
        off = torch.where(valid & (off < top_k), off, torch.full_like(off, top_k))
        off = torch.where(off.long() < reads.cap[:, None, None], off, torch.full_like(off, top_k))
        cl = ChoiceList(gi, B, ch, cap=top_k, m=mm, row0=s0, members=members[0])
        cl.add(s0, gids, off.to(torch.int32))
        pos, okp = cl.opened(s0, s1, blk)
        members[0] = cl.members()
        Pn = int(min(top_k, pos.shape[-1]))
        dest = torch.where(okp, okp.long().cumsum(-1) - 1, torch.full_like(pos, Pn)).clamp(max=Pn)
        pk = torch.zeros(B, ch, Pn + 1, dtype=torch.long, device=dev).scatter_(2, dest, pos)[..., :Pn]
        okp = (torch.arange(Pn, device=dev) < okp.sum(-1, keepdim=True)) & okq
        if key_valid is not None:
            okp = okp & _take(key_valid.bool(), pk)
        if span > 0 and Pn > 0:
            r1 = span + 1
            n2 = Pn * r1
            cand = (pk[..., None] + torch.arange(r1, device=dev)).reshape(B, ch, n2)   # a token, then its run
            ok2 = okp[..., None].expand(B, ch, Pn, r1).reshape(B, ch, n2)
            ok2 = ok2 & (cand <= (qp - blk)[None, :, None])                            # before the query's window
            cc = cand.clamp(max=S - 1)
            ok2 = ok2 & (_take(doc, cc) == doc[:, qp][..., None])
            if key_valid is not None:
                ok2 = ok2 & _take(key_valid.bool(), cc)
            # each position once (the first, best, mention wins), then the cap by that order
            pri = torch.arange(n2, device=dev)
            key = torch.where(ok2, cc * n2 + pri, torch.full_like(cc, S * n2))
            srt = key.sort(dim=-1).values
            ps, pr = torch.div(srt, n2, rounding_mode="floor"), srt % n2
            first = torch.ones_like(ps, dtype=torch.bool)
            first[..., 1:] = ps[..., 1:] != ps[..., :-1]
            good = first & (ps < S)
            top = torch.where(good, pr, torch.full_like(pr, n2)).topk(min(top_k, n2), dim=-1, largest=False)
            pk = ps.gather(2, top.indices).clamp(max=S - 1)
            okp = top.values < n2
        if WATCH is not None:
            sel = qp >= WATCH["q0"]
            if bool(sel.any()):
                tgt = WATCH["pos"].to(dev)
                hit = ((pk[:, sel][..., None] == tgt) & okp[:, sel][..., None]).any(2)
                WATCH["log"].append((qp[sel].cpu(), hit.cpu(), okp[:, sel].sum(-1).cpu()))
        return pk, okp, off

    def one(s0: int, s1: int, qc: torch.Tensor, leaves: Optional[list] = None) -> torch.Tensor:
        def big(slot: int, where) -> torch.Tensor:
            """Rows of one of the row's tensors: a slice of positions, or the rows at `where` [B, …]. When the
            chunk is recomputed for its gradient they are leaves, and their gradient goes back by `accumulate`."""
            t = bigs[slot][:, where] if isinstance(where, slice) else _pick(bigs[slot], where)
            if leaves is not None and needs[slot]:
                t = t.detach().requires_grad_()
                leaves.append((slot, where, t))
            return t

        ch = s1 - s0
        t0 = s0 // blk
        # several whole blocks (each read against its own window and its own last nodes), or part of one block
        multi = t0 >= 2 and s0 % blk == 0 and ch % blk == 0
        nbk, blen = (ch // blk, blk) if multi else (1, ch)
        tb = torch.arange(t0, t0 + nbk, device=dev)                                      # [nbk] the blocks
        qp = torch.arange(s0, s1, device=dev)
        qpb = qp.view(nbk, blen)
        qw = qc.to(wd)
        qc = qc.float()
        qd = doc[:, s0:s1]
        okq = (qd >= 0)[..., None]
        logits, vals = [], []
        # the window: the query's block and the one before (its own block read raw)
        if multi:
            a0_ = (t0 - 1) * blk
            pair = lambda x: torch.cat([x[:, :-1], x[:, 1:]], dim=2)                     # [B, nbk + 1, blk, …] → pairs
            jw = (tb[:, None] - 1) * blk + torch.arange(2 * blk, device=dev)[None]       # [nbk, 2 blk] key positions
            dw = pair(doc[:, a0_:s1].view(B, nbk + 1, blk))
            ok = ((jw[:, None, :] <= qpb[:, :, None])[None] & (dw[:, :, None, :] == qd.view(B, nbk, blk)[..., None])
                  & okq.view(B, nbk, blk, 1))
            if key_valid is not None:
                kvw = pair(key_valid.bool()[:, a0_:s1].view(B, nbk + 1, blk))
                ok = ok & (kvw[:, :, None, :] | (jw[:, None, :] == qpb[:, :, None])[None])
            lw = torch.einsum("bnqhd,bnkd->bnqhk", qw.view(B, nbk, blk, h, d),
                              pair(big(KT, slice(a0_, s1)).view(B, nbk + 1, blk, d))).float() * sc
            logits.append(lw.masked_fill(~ok[:, :, :, None, :], NEG).reshape(B, ch, h, 2 * blk))
            if VU == VT:
                vals.append(("block", pair(big(VT, slice(a0_, s1)).view(B, nbk + 1, blk, d))))
            else:  # the block before: with the update; the query's own block: raw
                vals.append(("block", torch.cat([big(VU, slice(a0_, s1 - blk)).view(B, nbk, blk, d),
                                                 big(VT, slice(a0_ + blk, s1)).view(B, nbk, blk, d)], dim=2)))
        else:
            own_lo = t0 * blk
            j0 = max(0, (t0 - 1) * blk)
            jw = torch.arange(j0, s1, device=dev)
            ok = (jw[None, :] <= qp[:, None])[None] & (doc[:, j0:s1][:, None, :] == qd[..., None]) & okq
            if key_valid is not None:
                ok = ok & (key_valid.bool()[:, j0:s1][:, None, :] | (jw[None, :] == qp[:, None])[None])
            lw = torch.einsum("bqhd,bkd->bqhk", qw, big(KT, slice(j0, s1))).float() * sc
            logits.append(lw.masked_fill(~ok[:, :, None, :], NEG))
            if VU == VT:
                vals.append(("shared", big(VT, slice(j0, s1))))
            else:
                vals.append(("shared", torch.where((jw < own_lo)[None, :, None], big(VU, slice(j0, s1)),
                                                   big(VT, slice(j0, s1)))))
        # the document's sinks outside the window
        j0q = ((qp // blk - 1) * blk).clamp_min(0)                                       # [ch] each window's start
        if n_sinks and t0 + nbk - 2 > 0:
            sp = ds[:, s0:s1][..., None] + torch.arange(n_sinks, device=dev)
            spc = sp.clamp(max=S - 1)
            ok = (sp < j0q[None, :, None]) & (_take(doc, spc) == qd[..., None]) & okq
            if key_valid is not None:
                ok = ok & _take(key_valid.bool(), spc)
            ls = torch.einsum("bqhd,bqpd->bqhp", qw, big(KT, spc)).float() * sc
            logits.append(ls.masked_fill(~ok[:, :, None, :], NEG))
            vals.append(("own", big(VU, spc)))
        if t0 < 2:
            return _mix(logits, vals)
        n_fixed, opens_at = len(logits), []                                              # for the recorder only
        qq = (qc.detach() ** 2).sum(-1, keepdim=True) / (2 * d) if variance else None     # [B, ch, h, 1]
        ex_tab = None
        loc_cache: dict = {}                                                             # `local_node_mass`'s, a chunk
        if ROUTE_BOX:  # the nodes to follow by a bound on their best concept (a test-time switch)
            if ROUTE_EXACT or ROUTE_LOOK:
                raise ValueError("ROUTE_EXACT, ROUTE_LOOK and ROUTE_BOX are three rankings: set one")
            ex_tab = box_node_score(qw.detach().float(), qp, qd, tree, *box_keys(),
                                    "max" if ROUTE_HEADS == "max" else "mass")           # [B, ch, E − C1]
        elif ROUTE_EXACT or ROUTE_LOOK:  # the nodes to follow by the mass their concepts (or children) hold
            if ROUTE_EXACT and ROUTE_LOOK:
                raise ValueError("ROUTE_EXACT and ROUTE_LOOK are two rankings: set one")
            if ROUTE_LOCAL:  # scored at each level's candidates only (`local_node_mass`)
                if not ROUTE_LOOK or not (ROUTE_HEADS == "max"
                                          or (ROUTE_HEADS == "mass" and ROUTE_SHARE in ("cand", "seen"))):
                    raise ValueError("ROUTE_LOCAL: with ROUTE_LOOK, heads by max or by mass with ROUTE_SHARE 'cand' or "
                                     "'seen'")
                ex_tab = "local"
            else:
                ex_tab = ex_rows(s0, s1)                                                 # [B, ch, E − C1]
        rho = logrho[:, s0:s1][:, :, None, None] if logrho is not None else 0.0
        cat = lambda *ts: torch.cat([t for t in ts if t is not None], -1)
        f_ids, f_ok = None, None                                                         # followed one level up
        seen = None                                     # `ROUTE_SHARE` "seen": each head's mass set aside above
        for lv in range(L, 0, -1):
            lo, hi = tree.span(lv)
            # roots: nodes that never get a parent. Each block of queries its documents' (`rblk`), or every query
            # of the row all of them
            rid, nr, r_root, r_cand, r_lg, r_blk = None, 0, None, None, None, lv in rblk
            if r_blk:
                if rblk[lv] is not None:
                    ids_d, st_d, cnt_d, cmax = rblk[lv]
                    nr = max(cmax[t0:t0 + nbk])
                if nr:
                    jr = torch.arange(nr, device=dev)
                    at_r = (st_d[:, tb, None] + jr).clamp(max=ids_d.shape[1] - 1)          # [B, nbk, nr]
                    rid = ids_d.gather(1, at_r.view(B, -1)).view(B, nbk, nr)
                    rok = jr < cnt_d[:, tb, None]
                    r_root = (rok[:, :, None, :] & (_pick(tree.frm, rid)[:, :, None, :] <= qpb[None, :, :, None])
                              ).reshape(B, ch, nr)
                    r_cand = r_root & (_pick(tree.doc, rid)[:, :, None, :] == qd.view(B, nbk, blen)[..., None]
                                       ).reshape(B, ch, nr) & okq
                    r_lg = torch.einsum("bnqhd,bnkd->bnqhk", qw.view(B, nbk, blen, h, d), big(KEY, rid)).float() \
                        * sc + _pick(logn, rid)[:, :, None, None, :]
                    if variance:
                        r_lg = r_lg + qq.view(B, nbk, blen, h, 1) * _pick(var, rid)[:, :, None, None, :]
                    r_lg = r_lg.reshape(B, ch, h, nr)
            elif ix["roots"][lv] is not None:
                rid, rok = ix["roots"][lv]
                nr = rid.shape[1]
                r_root = rok[:, None, :] & (_pick(tree.frm, rid)[:, None, :] <= qp[None, :, None])
                r_cand = r_root & (_pick(tree.doc, rid)[:, None, :] == qd[..., None]) & okq
                r_lg = torch.einsum("bqhd,bnd->bqhn", qw, big(KEY, rid)).float() * sc \
                    + _pick(logn, rid)[:, None, None, :]
                if variance:
                    r_lg = r_lg + qq * _pick(var, rid)[:, None, None, :]
            # roots the queries of a block share: its last nodes, whose parent is not closed yet
            tid, nt, t_cand, t_lg = None, 0, None, None
            if 2 <= lv < L:
                u = torch.div(tb - 1, fan ** (lv - 2), rounding_mode="floor")            # [nbk]
                c0 = ((torch.div(u, fan, rounding_mode="floor") - 1) * fan).clamp_min(0)
                c1 = (u + 1).clamp(max=(hi - lo) // P)
                nt = (2 * fan + 1) * P
                rel = c0[:, None] * P + torch.arange(nt, device=dev)[None]               # [nbk, nt] places in the level
                tv = rel < (c1 * P)[:, None]
                tid = (lo + rel.clamp(max=max(hi - lo - 1, 0)))[None].expand(B, nbk, nt)
                pf = _pick(tree.pfrm, tid)
                t_root = (tv[None, :, None, :] & (_pick(tree.frm, tid)[:, :, None, :] <= qpb[None, :, :, None])
                          & (pf < BIG)[:, :, None, :] & (pf[:, :, None, :] > qpb[None, :, :, None]))
                t_cand = (t_root & (_pick(tree.doc, tid)[:, :, None, :] == qd.view(B, nbk, blen)[..., None])
                          & okq.view(B, nbk, blen, 1)).reshape(B, ch, nt)
                t_lg = torch.einsum("bnqhd,bnkd->bnqhk", qw.view(B, nbk, blen, h, d), big(KEY, tid)).float() * sc \
                    + _pick(logn, tid)[:, :, None, None, :]
                if variance:
                    t_lg = t_lg + qq.view(B, nbk, blen, h, 1) * _pick(var, tid)[:, :, None, None, :]
                t_lg = t_lg.reshape(B, ch, h, nt)
            # each query's own candidates: the children of the nodes it followed one level up
            oid, o_cand, o_lg = None, None, None
            if lv < L and f_ids is not None:
                order, start, count = ix["kids"][lv]
                pl = (f_ids - tree.span(lv + 1)[0]).clamp_min(0)
                c_f = torch.where(f_ok, _pick(count, pl), torch.zeros_like(pl))          # [B, ch, kk] children each
                cum = c_f.cumsum(-1)
                tot = cum[..., -1:]
                W = int(tot.max())
            if lv < L and f_ids is not None and W > 0:
                j = torch.arange(W, device=dev).expand(B, ch, W).contiguous()            # the packed places
                slot = torch.searchsorted(cum, j, right=True).clamp(max=f_ids.shape[-1] - 1)
                at = _pick(start, pl).gather(2, slot) + j - (cum - c_f).gather(2, slot)
                o_cand = j < tot
                oid = torch.where(o_cand, _pick(order, at.clamp(0, order.shape[1] - 1)), torch.zeros_like(j))
                o_lg = torch.einsum("bqhd,bqnd->bqhn", qw, big(KEY, oid)).float() * sc \
                    + _pick(logn, oid)[:, :, None, :]
                if variance:
                    o_lg = o_lg + qq * _pick(var, oid)[:, :, None, :]
            if rid is None and tid is None and oid is None:
                f_ids, f_ok = None, None
                if lv == 1 and scan and opens:  # nothing to summarise, but the scan still opens tokens
                    pk, okp, _ = open_from(*scan_concepts(qw, qq, qp), qp, okq, s0, s1)
                    pk, okp = carried(pk, okp, qp, okq, s0, s1)
                    lo_t = torch.einsum("bqhd,bqpd->bqhp", qw, big(KT, pk)).float() * sc
                    opens_at.append((len(logits), pk))
                    logits.append(lo_t.masked_fill(~okp[:, :, None, :], NEG))
                    vals.append(("own", big(VU, pk)))
                continue
            with torch.no_grad():
                amax = lambda x: None if x is None else x.detach().amax(2)
                cand = cat(r_cand, t_cand, o_cand)
                score = cat(amax(r_lg), amax(t_lg), amax(o_lg))                          # [B, ch, N]
                per_q = lambda x, n_: (x[:, :, None, :].expand(B, nbk, blen, n_).reshape(B, ch, n_)  # [B, nbk, n]
                                       if x.dim() == 3 else x[:, None, :].expand(B, ch, n_))       # or [B, n]
                ids_all = cat(None if rid is None else per_q(rid, nr),
                              None if tid is None else per_q(tid, nt),
                              oid)
                N = cand.shape[-1]
                taken = torch.zeros(B, ch, N, dtype=torch.bool, device=dev)              # followed / opened
                opened = None
                if lv >= 2:
                    km = min(max(kmax[lv], 1), N)
                    lgh = None                                   # each head's own estimates, when the share needs them
                    if isinstance(ex_tab, str):  # at the candidates only (`ROUTE_LOCAL`)
                        lg = local_node_mass(loc_q(s0, s1), qp, qd, tree, exact_keys(), node_keys(), logn, ix["kids"],
                                             ids_all, cand, lv, int(ROUTE_LOOK), cache=loc_cache,
                                             dfs=(loc_dfs.setdefault("t", local_dfs(tree)) if "t" not in loc_dfs
                                                  else loc_dfs["t"]) if LOCAL_MODE == "anchor" else None)
                        lgh = None if ROUTE_HEADS == "max" else lg
                        score = lg.amax(2) if ROUTE_HEADS == "max" else _pool_heads(lg, cand, seen)
                    elif ex_tab is not None:  # by the mass their concepts hold
                        gx = (ids_all - C1).clamp(0, ex_tab.shape[-1] - 1)
                        if ex_tab.dim() == 4:  # each head's share of its candidates' mass (`ROUTE_SHARE` "cand"/"seen")
                            lgh = ex_tab.gather(3, gx[:, :, None, :].expand(-1, -1, h, -1))
                            score = _pool_heads(lgh, cand, seen)
                        else:
                            score = ex_tab.gather(2, gx)
                    elif ROUTE_HEADS != "max":  # the nodes to follow by another pooling over the heads
                        lgh = cat(r_lg, t_lg, o_lg).detach()
                        score = _pool_heads(lgh, cand, seen)
                    top = score.masked_fill(~cand, NEG).topk(km, dim=-1)
                    sel = torch.isfinite(top.values) & (torch.arange(km, device=dev)[None, None, :]
                                                         < fol[:, lv][:, None, None])
                    if ROUTE_WIDTH is not None:  # each query's own bound, growing with its position
                        wq = (ROUTE_WIDTH[0] * torch.clamp(qp.double() / ROUTE_WIDTH[1], min=1.0)).long()
                        sel = sel & (torch.arange(km, device=dev)[None, None, :] < wq[None, :, None])
                    taken.scatter_(2, top.indices, sel)
                    f_ids, f_ok = ids_all.gather(2, top.indices), sel
                    if WATCH is not None and "walk" in WATCH:
                        _watch_walk(tree, gi.codes[0], lv, qp, ids_all, cand, taken, score)
                    if ROUTE_SHARE == "seen" and lgh is not None:  # what this level sets aside joins the total
                        drop = lgh.masked_fill(~(cand & ~taken)[:, :, None, :], -math.inf).logsumexp(-1)
                        seen = drop if seen is None else torch.logsumexp(torch.stack([seen, drop], -1), -1)
                elif opens and scan:
                    # the tokens: the best concepts of the whole row; those among this query's summaries are read
                    # as tokens instead
                    gids, valid = scan_concepts(qw, qq, qp)
                    pk, okp, off = open_from(gids, valid, qp, okq, s0, s1)
                    chosen = torch.zeros(B, ch, C1, dtype=torch.bool, device=dev).scatter_(2, gids, off < top_k)
                    taken = chosen.gather(2, ids_all)
                    opened = carried(pk, okp, qp, okq, s0, s1)
                elif opens:
                    # the tokens: the best concepts a query may open, until the row's cap
                    may = cat(None if rid is None else r_root & (per_q(_pick(gi.g_close, rid), nr) <= qp[None, :, None]),
                              None if oid is None else o_cand & (_pick(gi.g_close, oid) <= qp[None, :, None]))
                    may = may & (reads.cap > 0)[:, None, None]
                    top = score.masked_fill(~may, NEG).topk(min(int(width), N), dim=-1)
                    pk, okp, off = open_from(ids_all.gather(2, top.indices), top.values > NEG, qp, okq, s0, s1)
                    taken.scatter_(2, top.indices, off < top_k)
                    opened = carried(pk, okp, qp, okq, s0, s1)
                vis = cand & ~taken
            if opened is not None:
                pk, okp = opened
                lo_t = torch.einsum("bqhd,bqpd->bqhp", qw, big(KT, pk)).float() * sc
                opens_at.append((len(logits), pk))
                logits.append(lo_t.masked_fill(~okp[:, :, None, :], NEG))
                vals.append(("own", big(VU, pk)))
            if summaries:
                if rid is not None:
                    logits.append((r_lg + rho).masked_fill(~vis[:, :, None, :nr], NEG))
                    if r_blk:
                        vals.append(("blockheads", big(VAL, rid)[:, :, :, None] + big(VALH, rid)) if wide
                                    else ("block", big(VAL, rid)))
                    else:
                        vals.append(("heads", big(VAL, rid)[:, :, None] + big(VALH, rid)) if wide
                                    else ("shared", big(VAL, rid)))
                if tid is not None:
                    logits.append((t_lg + rho).masked_fill(~vis[:, :, None, nr:nr + nt], NEG))
                    vals.append(("blockheads", big(VAL, tid)[:, :, :, None] + big(VALH, tid)) if wide
                                else ("block", big(VAL, tid)))
                if oid is not None:
                    logits.append((o_lg + rho).masked_fill(~vis[:, :, None, nr + nt:], NEG))
                    vals.append(("ownheads", big(VAL, oid)[:, :, :, None] + big(VALH, oid)) if wide
                                else ("own", big(VAL, oid)))
        if WATCH is not None and "mass" in WATCH:
            _watch_mass(logits, opens_at, n_fixed, qp)
        return _mix(logits, vals)

    out = []
    s0 = q0
    run = _ChunkRun(one, accumulate, wd)
    anchor = _SparseAnchor.apply(acc, *orig) if grad else None
    budget = max(8, CHUNK_ELEMS // max(B * per, 1))                                      # queries per chunk
    if not chunk and Q > budget:
        budget = max(8, chunk_elems(dev, grad) // max(B * per, 1))
    while s0 < q0 + Q:
        tau = s0 // blk
        cs = chunk or budget
        nb = min(cs, q0 + Q - s0) // blk
        if tau >= 2 and s0 % blk == 0 and nb >= 1:                                       # whole blocks
            s1 = s0 + nb * blk
        else:
            s1 = min(q0 + Q, (tau + 1) * blk, s0 + cs)
        qc = q[:, s0 - q0:s1 - q0]
        if grad:
            out.append(_SparseChunk.apply(run, s0, s1, qc, anchor,
                                          None if reuse is None else reuse[:, s0 - q0:s1 - q0]))
        else:
            out.append(one(s0, s1, qc).to(wd))
        s0 = s1
    return torch.cat(out, dim=1)


class _ChunkRun:
    """One read's chunk function, the side channel of its gradients, and its output's precision."""

    def __init__(self, fn, accumulate, dtype):
        self.fn, self.accumulate, self.dtype = fn, accumulate, dtype


class _SparseAnchor(torch.autograd.Function):
    """The row's tensors of one top-down read. Its output is an input of every chunk, so its backward runs after
    all of theirs and hands each tensor the gradient the chunks accumulated for it, once."""

    @staticmethod
    def forward(ctx, acc, *tensors):
        ctx.acc = acc
        ctx.dtypes = [None if t is None else t.dtype for t in tensors]
        ref = next(t for t in tensors if t is not None)
        return ref.new_zeros(())

    @staticmethod
    def backward(ctx, _):
        out = []
        for slot, dt in enumerate(ctx.dtypes):
            g = ctx.acc.pop(slot, None)
            out.append(None if g is None or dt is None else g.to(dt))
        return (None, *out)


class _SparseChunk(torch.autograd.Function):
    """One chunk of queries of a top-down read: computed without a graph; for its backward, computed again with one
    (only this chunk's graph is alive at a time), the gradient returned for its queries and accumulated for the
    row's tensors."""

    @staticmethod
    def forward(ctx, run, s0, s1, qc, anchor, done):
        ctx.run, ctx.span = run, (s0, s1)
        ctx.save_for_backward(qc)
        if done is not None:  # computed by the forward pass this call recomputes
            return done.to(run.dtype).clone()
        return run.fn(s0, s1, qc).to(run.dtype)

    @staticmethod
    def backward(ctx, g):
        (qc,) = ctx.saved_tensors
        run, (s0, s1) = ctx.run, ctx.span
        with torch.enable_grad():
            q_ = qc.detach().requires_grad_()
            leaves: list = []
            o = run.fn(s0, s1, q_, leaves).to(run.dtype)
            grads = torch.autograd.grad(o, [q_] + [t for _, _, t in leaves], g, allow_unused=True)
        run.accumulate(leaves, grads[1:])
        return None, None, None, grads[0], g.new_zeros(()), None


def _mix(logits: list, vals: list) -> torch.Tensor:
    """One softmax over the parts' logits [B, ch, h, n_i]; the weighted values. A part's values are shared by the
    chunk ([B, n, d]; `heads`: [B, n, h, d]), by each block of its queries (`block`: [B, nbk, n, d]; `blockheads`:
    [B, nbk, n, h, d]) or each query's own ([B, ch, n, d]; `ownheads`: [B, ch, n, h, d])."""
    w = torch.nan_to_num(torch.softmax(torch.cat(logits, dim=-1), dim=-1), nan=0.0)
    o, a = 0.0, 0
    for lg, (kind, val) in zip(logits, vals):
        n_ = lg.shape[-1]
        wi = w[..., a:a + n_].to(val.dtype)
        a += n_
        if kind == "shared":
            o = o + torch.einsum("bqhk,bkd->bqhd", wi, val)
        elif kind == "heads":
            o = o + torch.einsum("bqhk,bkhd->bqhd", wi, val)
        elif kind == "ownheads":
            o = o + torch.einsum("bqhp,bqphd->bqhd", wi, val)
        elif kind in ("block", "blockheads"):  # val [B, nbk, n, (h,) d]: one set of values per block of queries
            Bq, ch_, h_, _ = wi.shape
            wb = wi.reshape(Bq, val.shape[1], ch_ // val.shape[1], h_, n_)
            ob = torch.einsum("bnqhk,bnkd->bnqhd" if kind == "block" else "bnqhk,bnkhd->bnqhd", wb, val)
            o = o + ob.reshape(Bq, ch_, h_, -1)
        else:
            o = o + torch.einsum("bqhp,bqpd->bqhd", wi, val)
    return o


def token_update(tree: TreeIndex, dv1: torch.Tensor, S: int) -> torch.Tensor:
    """Level-1 value corrections spread to the member tokens (the concept read's rule): [B, C1, d] → [B, S, 1, d]."""
    from nn.concept_memory import token_update as _tu

    return _tu(tree.cidx, dv1, S)


# ------------------------------------------------------------------------------------------------ the reasoner
class TreeReasoner(nn.Module):
    """A small looped transformer over the nodes of level ≥ 2 (ConceptReasoner's block, input injection each loop).
    A node attends to nodes of its document that became readable no later than itself, so what it writes is safe
    for every query that may read it. From the reasoned states, all zero at initialisation:

    - a key and a value correction for every node of level ≥ 2, and for every concept (its own state through a
      small MLP, plus its parent's reasoned state): the summary a query reads is the average plus the correction;
    - a plan vector per block (the pooled state of the block's level-2 nodes), for the token stream;
    - the next-concept prediction: after block b, the code histograms of block b + 1's level-2 nodes and concepts.

    Codes (the targets): the nearest entry of a codebook over a fixed random projection of the node states; the
    codebooks follow the assigned vectors by a moving average, updated once per training forward from the previous
    forward's sums (so a forward and its gradient-checkpoint recomputation see the same codebook), summed over the
    cards. z [B, E, H] → dk, dv [B, E, d], plan [B, nb, H], aux [2] (coarse, fine next-concept cross-entropies)."""

    def __init__(self, hidden: int, d_kv: int, *, dim: int = 512, layers: int = 2, heads: int = 8, loops: int = 2,
                 plan: bool = True, next_concept: bool = True, codes_coarse: int = 1024, codes_fine: int = 4096,
                 code_dim: int = 64, code_decay: float = 0.99, max_levels: int = 16, keys: bool = True,
                 aux_detach: bool = False, plan_from: str = "state", ahead: int = 1):
        super().__init__()
        # keys False: no key corrections (the summaries' keys stay the exact means: the choice and the logits of
        # the concept read); aux_detach: the next-concept prediction reads the reasoned states without gradient
        # into them (it trains its own layers only), so the extra loss cannot move what the read uses
        self.keys, self.aux_detach = bool(keys), bool(aux_detach)
        # plan_from "pred": the plan is read from the predictor's layer (what it expects next), not from the
        # reasoned state; `ahead`: the block the prediction is about (2 = the block whose tokens read this plan)
        self.plan_from, self.ahead = str(plan_from), max(1, int(ahead))
        self.loops, self.heads, self.dim = max(1, int(loops)), int(heads), int(dim)
        self.inp = nn.Linear(hidden, dim, bias=False)
        self.lvl = nn.Embedding(max_levels + 1, dim)
        self.blocks = nn.ModuleList()
        for _ in range(int(layers)):
            self.blocks.append(nn.ModuleDict(dict(
                n1=nn.RMSNorm(dim), qkv=nn.Linear(dim, 3 * dim, bias=False), o=nn.Linear(dim, dim, bias=False),
                n2=nn.RMSNorm(dim), up=nn.Linear(dim, 4 * dim, bias=False), down=nn.Linear(4 * dim, dim, bias=False))))
        self.norm = nn.RMSNorm(dim)
        self.out_k = nn.Linear(dim, d_kv, bias=False)
        self.out_v = nn.Linear(dim, d_kv, bias=False)
        # level 1: the concept's own state and its parent's reasoned state
        self.inp1 = nn.Linear(hidden, dim, bias=False)
        self.n1 = nn.RMSNorm(dim)
        self.up1 = nn.Linear(dim, 2 * dim, bias=False)
        self.down1 = nn.Linear(2 * dim, dim, bias=False)
        self.norm1 = nn.RMSNorm(dim)
        self.out_k1 = nn.Linear(dim, d_kv, bias=False)
        self.out_v1 = nn.Linear(dim, d_kv, bias=False)
        self.plan = nn.Linear(dim, hidden, bias=False) if plan else None
        self.next_concept = bool(next_concept)
        if self.next_concept:
            self.pred = nn.Linear(dim, dim, bias=False)
            self.head_c = nn.Linear(dim, int(codes_coarse), bias=False)
            self.head_f = nn.Linear(dim, int(codes_fine), bias=False)
            g = torch.Generator().manual_seed(4141)
            self.register_buffer("code_proj", torch.randn(hidden, int(code_dim), generator=g) / math.sqrt(hidden))
            for name, K in (("c", int(codes_coarse)), ("f", int(codes_fine))):
                self.register_buffer(f"book_{name}", F.normalize(torch.randn(K, int(code_dim), generator=g), dim=-1))
                self.register_buffer(f"count_{name}", torch.ones(K))
                # the last forward's sums, applied at the start of the next one: per code the assigned vectors and
                # their count, then a spare vector and its count (re-seeds a code nothing is assigned to)
                self.register_buffer(f"pend_{name}", torch.zeros(K, 2 * int(code_dim) + 2), persistent=False)
            self.code_decay = float(code_decay)
        self.zero_outputs()

    def zero_outputs(self) -> None:
        for lin in (self.out_k, self.out_v, self.out_k1, self.out_v1, self.plan):
            if lin is not None:
                nn.init.zeros_(lin.weight)

    # -- codebooks -------------------------------------------------------------------------------------
    @torch.no_grad()
    def begin_forward(self, training: bool) -> None:
        """Apply the previous training forward's codebook sums (summed over the cards: every card calls this in
        every training forward, so they hold the same codebooks)."""
        if not (self.next_concept and training):
            return
        for name in ("c", "f"):
            pend = getattr(self, f"pend_{name}")
            tot = pend.float().clone()
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(tot, op=torch.distributed.ReduceOp.SUM)
            pend.zero_()
            book, count = getattr(self, f"book_{name}"), getattr(self, f"count_{name}")
            cd = book.shape[1]
            vec, cnt, spare, scnt = tot[:, :cd], tot[:, cd], tot[:, cd + 1:2 * cd + 1], tot[:, 2 * cd + 1]
            if float(cnt.sum()) <= 0:
                continue
            a = self.code_decay
            cf = count.float() * a + (1 - a) * cnt
            bf = book.float()
            new = F.normalize(a * bf + (1 - a) * F.normalize(vec, dim=-1), dim=-1)
            bf = torch.where((cnt > 0)[:, None], new, bf)
            dead = (cf < 0.05 * float(cf.mean())) & (scnt > 0)                            # nothing assigned for long
            bf = torch.where(dead[:, None], F.normalize(spare, dim=-1), bf)
            cf = torch.where(dead, cf.mean().expand_as(cf), cf)
            book.copy_(bf.to(book.dtype))
            count.copy_(cf.to(count.dtype))

    @torch.no_grad()
    def codes(self, z: torch.Tensor, valid: torch.Tensor, name: str) -> torch.Tensor:
        """Each node's code. z [B, N, H], valid [B, N] → [B, N] long (−1 where not valid); in training the sums for
        the next codebook update are kept (overwritten by every call: the last one counts)."""
        book = getattr(self, f"book_{name}").float()                                     # fp32 whatever the model's type
        e = F.normalize(z.detach().float() @ self.code_proj.float(), dim=-1)             # [B, N, cd]
        code = (e @ book.t()).argmax(-1)
        if self.training:
            K, cd = book.shape
            ef = e[valid]
            cf = code[valid]
            pend = torch.zeros(K, 2 * cd + 2, device=z.device, dtype=torch.float32)
            pend[:, :cd].index_add_(0, cf, ef)
            pend[:, cd].index_add_(0, cf, torch.ones_like(cf, dtype=torch.float32))
            slot = torch.arange(ef.shape[0], device=z.device) % K                        # a spare vector per code
            pend[:, cd + 1:2 * cd + 1].index_add_(0, slot, ef)
            pend[:, 2 * cd + 1].index_add_(0, slot, torch.ones_like(slot, dtype=torch.float32))
            getattr(self, f"pend_{name}").copy_(pend.to(getattr(self, f"pend_{name}").dtype))
        return torch.where(valid, code, torch.full_like(code, -1))

    # -- forward -----------------------------------------------------------------------------------------
    def forward(self, tree: TreeIndex):
        z = tree.z
        B, E, H = z.shape
        C1, P = tree.n_concepts, tree.probes
        dev = z.device
        zu = z[:, C1:].to(self.inp.weight.dtype)
        N = zu.shape[1]
        level = torch.cat([torch.full((tree.off[lv] - tree.off[lv - 1],), lv, dtype=torch.long, device=dev)
                           for lv in range(2, tree.levels + 1)])
        frm, doc = tree.frm[:, C1:], tree.doc[:, C1:]
        ok = frm < BIG
        u = self.inp(zu) + self.lvl(level.clamp(max=self.lvl.num_embeddings - 1))[None]
        mask = ((frm[:, :, None] >= frm[:, None, :]) & (doc[:, :, None] == doc[:, None, :])
                & ok[:, :, None] & ok[:, None, :])
        mask = mask | torch.eye(N, dtype=torch.bool, device=dev)[None]                   # no empty rows
        h = torch.zeros_like(u)
        for _ in range(self.loops):
            h = h + u                                                                    # input injection
            for blk in self.blocks:
                a = blk["qkv"](blk["n1"](h)).view(B, N, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
                o = F.scaled_dot_product_attention(a[0], a[1], a[2], attn_mask=mask[:, None])
                h = h + blk["o"](o.transpose(1, 2).reshape(B, N, -1))
                h = h + blk["down"](F.silu(blk["up"](blk["n2"](h))))
        hn = self.norm(h) * ok[..., None].to(h.dtype)
        dk_up, dv_up = self.out_k(hn), self.out_v(hn)
        # level 1
        z1 = z[:, :C1].to(self.inp1.weight.dtype)
        has = (tree.pfrm[:, :C1] < BIG)
        pe = (tree.par[:, :C1] - C1).clamp_min(0)[..., None].expand(B, C1, self.dim)
        h1 = self.inp1(z1) + h.gather(1, pe) * has[..., None].to(h.dtype)
        h1 = h1 + self.down1(F.silu(self.up1(self.n1(h1))))
        h1n = self.norm1(h1) * (tree.n[:, :C1] > 0)[..., None].to(h1.dtype)
        dk = torch.cat([self.out_k1(h1n), dk_up], dim=1)
        dv = torch.cat([self.out_v1(h1n), dv_up], dim=1)
        if not self.keys:
            dk = dk * 0.0
        # the blocks' pooled states (their level-2 nodes): the plan and the predictor
        lo2, hi2 = tree.span(2)
        nb = (hi2 - lo2) // P
        ok2 = ok[:, :nb * P].view(B, nb, P)
        pooled = (hn[:, :nb * P].view(B, nb, P, -1) * ok2[..., None].to(hn.dtype)).sum(2)
        pooled = pooled / ok2.sum(-1, keepdim=True).clamp_min(1).to(hn.dtype)
        pr = None
        if self.next_concept:
            pr = F.silu(self.pred(pooled.detach() if self.aux_detach else pooled))
        if self.plan is None:
            plan = None
        else:
            plan = self.plan(pr if (self.plan_from == "pred" and pr is not None) else pooled)
        aux = torch.zeros(2, device=dev, dtype=torch.float32)
        if self.next_concept and self.training:  # the prediction is a training signal only
            code_c = self.codes(zu[:, :nb * P], ok[:, :nb * P], "c").view(B, nb, P)      # level-2 nodes
            code_f = self.codes(z1, tree.n[:, :C1] > 0, "f").view(B, nb, -1)             # concepts
            ah = self.ahead
            bdoc = doc[:, :nb * P].view(B, nb, P).amax(-1)                               # a block's document (−1 none)
            pair = ((bdoc[:, :-ah] >= 0) & (bdoc[:, :-ah] == bdoc[:, ah:])) if nb > ah else None
            if pair is not None and bool(pair.any()):
                losses = []
                for head, code in ((self.head_c, code_c), (self.head_f, code_f)):
                    K = head.out_features
                    tgt = torch.zeros(B, nb, K + 1, device=dev)
                    tgt.scatter_add_(2, torch.where(code >= 0, code, torch.full_like(code, K)),
                                     torch.ones_like(code, dtype=torch.float32))
                    tgt = tgt[:, ah:, :K]                                                # block b + ahead's histogram
                    tgt = tgt / tgt.sum(-1, keepdim=True).clamp_min(1.0)
                    logp = F.log_softmax(head(pr[:, :-ah]).float(), dim=-1)
                    ce = -(tgt * logp).sum(-1)                                           # [B, nb − 1]
                    losses.append((ce * pair).sum() / pair.sum().clamp_min(1))
                aux = torch.stack(losses)
            else:  # every parameter in the graph on every card (DDP)
                aux = aux + 0.0 * (self.head_c.weight.sum() + self.head_f.weight.sum() + pr.sum()).float()
        return dk, dv, plan, aux


@torch.no_grad()
def read_stats(tree: TreeIndex, X: Optional[torch.Tensor], opened: Optional[OpenTable], doc: torch.Tensor,
               queries: int = 64) -> dict:
    """Probe scalars of one read, over a sample of queries: summary entries read per query (all levels, and per
    level), nodes followed, concepts opened, and the share of readable tokens each query's summaries stand for."""
    B, S = doc.shape
    blk = tree.cidx.block
    qi = torch.linspace(min(2 * blk, S - 1), S - 1, int(min(queries, S)), device=doc.device).long()
    vis = _visible(tree, X, opened, doc, qi).float()                                     # [B, Q, E]
    live = (doc[:, qi] >= 0).float()
    den = live.sum().clamp_min(1.0)
    out = {"tree/levels": float(tree.levels), "tree/entries": float((vis.sum(-1) * live).sum() / den),
           "tree/summarised_tokens": float(((vis * tree.n[:, None]).sum(-1) * live).sum() / den)}
    for lv in range(1, tree.levels + 1):
        lo, hi = tree.span(lv)
        out[f"tree/entries_l{lv}"] = float((vis[:, :, lo:hi].sum(-1) * live).sum() / den)
    if X is not None:
        out["tree/followed"] = float((X[:, qi].float().sum(-1) * live).sum() / den)
    if opened is not None:
        used = (opened.T[:, qi].to(torch.int32) < int(opened.cap)).sum(-1).float()
        out["tree/opened_concepts"] = float((used * live).sum() / den)
    return out


def plan_tokens(plan: torch.Tensor, tree: TreeIndex, doc: torch.Tensor, lag: int = 2) -> torch.Tensor:
    """Each token gets the plan written after the newest block it may read (its block − `lag`), when that block is in
    its document. plan [B, nb, H], doc [B, S] → [B, S, H] (zero elsewhere)."""
    B, S = doc.shape
    nb = plan.shape[1]
    blk, P = tree.cidx.block, tree.probes
    lo2, _ = tree.span(2)
    bdoc = tree.doc[:, lo2:lo2 + nb * P].view(B, nb, P).amax(-1)                          # [B, nb]
    tb = torch.arange(S, device=doc.device) // blk - lag                                 # [S]
    idx = tb.clamp(0, nb - 1)[None].expand(B, S)
    ok = (tb >= 0)[None] & (tb < nb)[None] & (bdoc.gather(1, idx) == doc) & (doc >= 0)
    out = plan.gather(1, idx[..., None].expand(B, S, plan.shape[-1]))
    return out * ok[..., None].to(out.dtype)


def plan_at(plan: torch.Tensor, tree: TreeIndex, t: int, doc_t: torch.Tensor, lag: int = 2) -> torch.Tensor:
    """`plan_tokens` for the one position t (the cached decoder): plan [B, nb, H], doc_t [B] → [B, H]."""
    B, nb, H = plan.shape
    b = t // tree.cidx.block - lag
    if b < 0 or b >= nb:
        return torch.zeros(B, H, dtype=plan.dtype, device=plan.device)
    P = tree.probes
    lo2, _ = tree.span(2)
    bdoc = tree.doc[:, lo2 + b * P: lo2 + (b + 1) * P].amax(-1)                           # [B]
    ok = (bdoc == doc_t) & (doc_t >= 0)
    return plan[:, b] * ok[:, None].to(plan.dtype)


def route_loss(q: torch.Tensor, tree: TreeIndex, dk: torch.Tensor, doc: torch.Tensor, *, queries: int = 256,
               variance: bool = True) -> torch.Tensor:
    """Parent predicts children: for a sample of queries, a node's own estimated log-mass (through its key
    correction only) regresses the log-sum-exp of its concepts' estimates. q [B, S, h, d], dk [B, E, d]; `tree.key`
    already holds the corrections."""
    B, S, h, d = q.shape
    C1, E, L = tree.n_concepts, tree.n_entries, tree.levels
    blk = tree.cidx.block
    n_q = int(min(queries, max(S - 2 * blk, 1)))
    qi = torch.linspace(2 * blk, S - 1, n_q, device=q.device).long()                     # readers with a memory
    qs = q[:, qi].detach()                                                               # [B, Q, h, d]
    with torch.no_grad():
        t = node_logit(qs, tree, 0, C1, variance=variance).reshape(B, n_q * h, C1)
        tgt = []
        for lv in range(2, L + 1):
            lo, hi = tree.span(lv)
            plo, phi = tree.span(lv - 1)
            t = _lse_to_parents(t, tree.par[:, plo:phi], tree.pfrm[:, plo:phi], lo, hi - lo)
            tgt.append(t)
        tgt = torch.cat(tgt, dim=-1).view(B, n_q, h, E - C1)
        ok = ((tree.frm[:, None, C1:] <= qi[None, :, None]) & (tree.doc[:, None, C1:] == doc[:, qi][..., None])
              & (doc[:, qi][..., None] >= 0))[:, :, None] & torch.isfinite(tgt)
    key = tree.key[:, C1:].detach().float() - dk[:, C1:].detach().float() + dk[:, C1:].float()
    n = tree.n[:, C1:]
    est = torch.einsum("bqhd,bed->bqhe", qs.float(), key) / math.sqrt(d)
    est = est + torch.where(n > 0, n.clamp_min(1.0).log(), torch.zeros_like(n))[:, None, None]
    if variance:
        est = est + ((qs.float() ** 2).sum(-1, keepdim=True) / (2 * d)) * tree.var[:, None, None, C1:].detach()
    err = F.smooth_l1_loss(est, torch.where(ok, tgt, est.detach()), reduction="none")
    return (err * ok).sum() / ok.sum().clamp_min(1) + 0.0 * dk.sum().float()
