"""The scan of every closed concept as one fused GPU kernel (2026-12-24, inference only, CUDA + Triton).

The scan (nn/concept_tree.py `tree_read_sparse`, `scan_top` → `exact`) scores, for each query of a chunk and each
concept it sees, max over the 14 heads of qa_h · K_n + bias_n, and keeps the best m. Written with torch it is a
product [queries · heads, 65] × [65, concepts] whose output (14 numbers per query and concept) is written to memory,
read back for the maximum over heads, then for the bias and mask, then for the group maxima of the top-k: four
passes over the largest tensor of the read. Here one kernel computes a tile of queries × concepts, keeps the best
head in registers, adds the bias and the mask, and writes only the final score and the maximum of each group of
`group` concepts: one write per query and concept instead of 14 writes and 15 reads.

Precision (`prec`):
  "ieee"   fp32 products on the CUDA cores (the torch scan's precision; sums in another order, so values agree to
           about 1e-7 of their size, not bit for bit)
  "tf32x3" fp32-accurate products from three tensor-core TF32 products (A100 / H100: faster than "ieee")
  "fp16"   tensor-core products of fp16-rounded inputs, fp32 sums: an estimate with a known error bound, for
           `fused_scan_top(..., certify=True)`, which rescores a pool of candidates in fp32 and proves the choice
The 65th coordinate (the |q|² var term) is added as an fp32 rank-one update in every mode.
"""
from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only machines: the module imports, the kernel is unavailable
    triton = None
    tl = None

NEG = float("-inf")
STATS = {"queries": 0, "again": 0}


if triton is not None:
    @triton.jit
    def _scan_kernel(Q, K, BIAS, NV, S, GM, ch, n, ng, width, sq_c, sq_h, sk_d, ss_c, sg_c,
                     H: tl.constexpr, D: tl.constexpr, EXTRA: tl.constexpr, BQ: tl.constexpr, BN: tl.constexpr,
                     G: tl.constexpr, PREC: tl.constexpr, LOWP: tl.constexpr, WRITE_S: tl.constexpr):
        pid_n = tl.program_id(0)
        pid_q = tl.program_id(1)
        rq = pid_q * BQ + tl.arange(0, BQ)
        rn = pid_n * BN + tl.arange(0, BN)
        rd = tl.arange(0, D)
        qm = rq < ch
        nm = rn < n
        k = tl.load(K + rd[:, None] * sk_d + rn[None, :], mask=nm[None, :], other=0.0)          # [D, BN]
        if LOWP:
            k = k.to(tl.float16)
        if EXTRA:
            ke = tl.load(K + D * sk_d + rn, mask=nm, other=0.0)
        best = tl.full((BQ, BN), float("-inf"), tl.float32)
        for hh in range(H):
            q = tl.load(Q + rq[:, None] * sq_c + hh * sq_h + rd[None, :], mask=qm[:, None], other=0.0)
            if LOWP:
                s = tl.dot(q.to(tl.float16), k, out_dtype=tl.float32)
            else:
                s = tl.dot(q, k, input_precision=PREC, out_dtype=tl.float32)
            if EXTRA:
                qe = tl.load(Q + rq * sq_c + hh * sq_h + D, mask=qm, other=0.0)
                s += qe[:, None] * ke[None, :]
            best = tl.maximum(best, s)
        b = tl.load(BIAS + rn, mask=nm, other=float("-inf"))
        nv = tl.load(NV + rq, mask=qm, other=0)
        best = best + b[None, :]
        best = tl.where(rn[None, :] < nv[:, None], best, float("-inf"))
        if WRITE_S:
            tl.store(S + rq[:, None] * ss_c + rn[None, :], best, mask=qm[:, None] & (rn[None, :] < width))
        gm = tl.max(tl.reshape(best, (BQ, BN // G, G)), axis=2)
        rg = pid_n * (BN // G) + tl.arange(0, BN // G)
        tl.store(GM + rq[:, None] * sg_c + rg[None, :], gm, mask=qm[:, None] & (rg[None, :] < ng))

    @triton.jit
    def _scan_rows_kernel(Q, QE, K, KE, BIAS, NV, S, GM, ch, n, ng, width, sk_d, ss_c, sg_c,
                          HP: tl.constexpr, D: tl.constexpr, EXTRA: tl.constexpr, BQ: tl.constexpr,
                          BN: tl.constexpr, G: tl.constexpr, PREC: tl.constexpr, LOWP: tl.constexpr,
                          WRITE_S: tl.constexpr):
        # rows = (query, head) pairs, HP per query (the heads padded with copies of head 0: the maximum is the same):
        # one product [BQ · HP, D] × [D, BN] per tile, then the maximum over each query's HP rows
        pid_n = tl.program_id(0)
        pid_q = tl.program_id(1)
        BM: tl.constexpr = BQ * HP
        rm = pid_q * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rd = tl.arange(0, D)
        mm = rm < ch * HP
        nm = rn < n
        q = tl.load(Q + rm[:, None] * D + rd[None, :], mask=mm[:, None], other=0.0)              # [BM, D]
        k = tl.load(K + rd[:, None] * sk_d + rn[None, :], mask=nm[None, :], other=0.0)          # [D, BN]
        if LOWP:
            s = tl.dot(q, k, out_dtype=tl.float32)
        else:
            s = tl.dot(q, k, input_precision=PREC, out_dtype=tl.float32)
        if EXTRA:
            qe = tl.load(QE + rm, mask=mm, other=0.0)
            ke = tl.load(KE + rn, mask=nm, other=0.0)
            s += qe[:, None] * ke[None, :]
        best = tl.max(tl.reshape(s, (BQ, HP, BN)), axis=1)                                       # [BQ, BN]
        rq = pid_q * BQ + tl.arange(0, BQ)
        qm = rq < ch
        b = tl.load(BIAS + rn, mask=nm, other=float("-inf"))
        nv = tl.load(NV + rq, mask=qm, other=0)
        best = best + b[None, :]
        best = tl.where(rn[None, :] < nv[:, None], best, float("-inf"))
        if WRITE_S:
            tl.store(S + rq[:, None] * ss_c + rn[None, :], best, mask=qm[:, None] & (rn[None, :] < width))
        gm = tl.max(tl.reshape(best, (BQ, BN // G, G)), axis=2)
        rg = pid_n * (BN // G) + tl.arange(0, BN // G)
        tl.store(GM + rq[:, None] * sg_c + rg[None, :], gm, mask=qm[:, None] & (rg[None, :] < ng))


_KEYS16: dict = {}


def _keys_lowp(keys: torch.Tensor, D: int) -> tuple:
    """The fp16 copy of a key matrix's first D rows and its fp32 last row, kept while the same tensor is passed."""
    sig = (keys.data_ptr(), tuple(keys.shape), keys._version)
    hit = _KEYS16.get("sig")
    if hit != sig:
        _KEYS16.clear()
        _KEYS16.update(sig=sig, k16=keys[:D].to(torch.float16).contiguous(),
                       ke=keys[D].contiguous() if keys.shape[0] > D else None)
    return _KEYS16["k16"], _KEYS16["ke"]


def scan_scores_rows(qa: torch.Tensor, keys: torch.Tensor, bias: torch.Tensor, nv: torch.Tensor, group: int = 64,
                     prec: str = "ieee", bq: int = 8, bn: int = 128, warps: int = 8, stages: int = 2,
                     write_scores: bool = True):
    """`scan_scores` with the heads as rows of one product per tile (see `_scan_rows_kernel`)."""
    c, h, De = qa.shape
    n = keys.shape[1]
    D = 64 if De in (64, 65) else De
    extra = De == D + 1
    HP = 1 << max(0, (h - 1).bit_length())
    assert bn % group == 0
    ng = -(-n // group)
    width = ng * group
    q = qa[..., :D]
    if HP > h:
        q = torch.cat([q, q[:, :1].expand(c, HP - h, D)], 1)
    lowp = prec == "fp16"
    q = q.reshape(c * HP, D).to(torch.float16 if lowp else torch.float32).contiguous()
    if extra:
        qe = qa[..., D]
        qe = torch.cat([qe, qe[:, :1].expand(c, HP - h)], 1).reshape(-1).contiguous() if HP > h else \
            qe.reshape(-1).contiguous()
    else:
        qe = q.new_zeros(1, dtype=torch.float32)
    if lowp:
        k, ke = _keys_lowp(keys, D)
    else:
        k, ke = keys[:D], (keys[D] if extra else None)
    k = k if k.is_contiguous() else k.contiguous()
    ke = ke.contiguous() if ke is not None else qe
    S = (torch.empty(c, width, device=qa.device, dtype=torch.float32) if write_scores
         else torch.empty(1, device=qa.device, dtype=torch.float32))
    GM = torch.empty(c, ng, device=qa.device, dtype=torch.float32)
    grid = (triton.cdiv(width, bn), triton.cdiv(c, bq))
    _scan_rows_kernel[grid](q, qe, k, ke, bias.contiguous(), nv.to(torch.int32).contiguous(), S, GM, c, n, ng, width,
                            k.stride(0), S.stride(0) if write_scores else 0, GM.stride(0),
                            HP=HP, D=D, EXTRA=extra, BQ=bq, BN=bn, G=group, PREC="ieee" if lowp else prec,
                            LOWP=lowp, WRITE_S=write_scores, num_warps=warps, num_stages=stages)
    return S, GM


def scan_scores(qa: torch.Tensor, keys: torch.Tensor, bias: torch.Tensor, nv: torch.Tensor, group: int = 64,
                prec: str = "ieee", bq: int = 32, bn: int = 128, warps: int = 4, stages: int = 3,
                write_scores: bool = True):
    """qa [c, h, D (+1)] fp32, keys [D (+1), n] fp32, bias [n] fp32 (−inf: never chosen), nv [c] (a query sees the
    first nv concepts) → scores [c, ng · group] fp32 (−inf past n and where masked) and group maxima [c, ng]."""
    c, h, De = qa.shape
    n = keys.shape[1]
    D = 64 if De in (64, 65) else De
    extra = De == D + 1
    assert D & (D - 1) == 0 and D >= 16, "head dim: a power of two"
    assert bn % group == 0
    ng = -(-n // group)
    width = ng * group
    qa = qa.contiguous()
    keys = keys.contiguous()
    S = (torch.empty(c, width, device=qa.device, dtype=torch.float32) if write_scores
         else torch.empty(1, device=qa.device, dtype=torch.float32))
    GM = torch.empty(c, ng, device=qa.device, dtype=torch.float32)
    lowp = prec == "fp16"
    grid = (triton.cdiv(width, bn), triton.cdiv(c, bq))
    _scan_kernel[grid](qa, keys, bias.contiguous(), nv.to(torch.int32).contiguous(), S, GM, c, n, ng, width,
                       qa.stride(0), qa.stride(1), keys.stride(0), S.stride(0) if write_scores else 0, GM.stride(0),
                       H=h, D=D, EXTRA=extra, BQ=bq, BN=bn, G=group, PREC="ieee" if lowp else prec, LOWP=lowp,
                       WRITE_S=write_scores, num_warps=warps, num_stages=stages)
    return S, GM


def top_from_groups(S: torch.Tensor, GM: torch.Tensor, m: int, group: int) -> tuple:
    """The best m of each row of S from its group maxima (nn/concept_tree.py `_top_grouped`'s two steps): the best
    m groups hold the best m entries. (values, ids) [c, m], best first."""
    c, width = S.shape
    ng = GM.shape[1]
    if ng <= m:
        top = S.topk(m, -1)
        return top.values, top.indices
    runs = GM.topk(m, -1).indices                                                        # [c, m]
    ids = (runs[..., None] * group + torch.arange(group, device=S.device)).flatten(1)     # [c, m · group]
    cand = S.gather(1, ids)
    top = cand.topk(m, -1)
    return top.values, ids.gather(1, top.indices)


def fused_scan_top(qa: torch.Tensor, keys: torch.Tensor, bias: torch.Tensor, nv: torch.Tensor, m: int,
                   group: int = 64, prec: str = "ieee", certify: bool = False, pool: int = 2, gamma: float = 0.0,
                   layout: str = "heads", **kw) -> tuple:
    """The scan's best m concepts for the queries qa [c, h, D (+1)]: (values, ids) [c, m] fp32, best first.

    With prec "ieee" / "tf32x3": the scores in fp32 (to rounding) and the best m of them. With prec "fp16" and
    certify: the fp16 scores choose a pool of `pool` · m candidates per query, which are scored again in fp32; a
    query's choice is proved when its m-th fp32 score exceeds the pool's last fp16 score by more than twice the
    error bound (the largest error |fp32 − fp16| possible for its queries and these keys: rounding of both inputs,
    2⁻¹⁰ of |q_h| · max |K_n| in total, or `gamma` · |q| · max |K| if larger); the queries without a proof are
    scanned again in fp32 (counted in STATS)."""
    fn = scan_scores_rows if layout == "rows" else scan_scores
    if not certify:
        S, GM = fn(qa, keys, bias, nv, group, prec, **kw)
        return top_from_groups(S, GM, m, group)
    P = min(pool * m, keys.shape[1])
    S, GM = fn(qa, keys, bias, nv, group, "fp16", **kw)
    av, ai = top_from_groups(S, GM, P, group)                                            # [c, P] by fp16
    kt = keys.t()                                                                        # [n, D (+1)]
    ex = torch.einsum("chd,cpd->chp", qa, kt[ai]).amax(1)                                # fp32 scores [c, P]
    ex = (ex + bias[ai]).masked_fill(av == NEG, NEG)
    top = ex.topk(m, -1)
    tv, ti = top.values, ai.gather(1, top.indices)
    a_max = float(keys.norm(dim=0).max())
    qn = qa.norm(dim=-1).amax(-1)                                                        # [c]
    eps = max(2.0 ** -10, gamma) * a_max * qn * 1.01 + 1e-6
    last = av[:, -1]
    safe = (last == NEG) | (last + 2 * eps < tv[:, -1])
    bad = (~safe).nonzero()[:, 0]
    STATS["queries"] += qa.shape[0]
    if bad.numel():
        STATS["again"] += int(bad.numel())
        rv, ri = fused_scan_top(qa[bad], keys, bias, nv[bad], m, group, "ieee", layout=layout, **kw)
        tv[bad], ti[bad] = rv, ri
    return tv, ti
