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
    def _scan_kernel(Q, QE, K, KE, BIAS, NV, S, GM, ch, n, ng, width, sq_c, sq_h, sqe_c, sqe_h, sk_d, ss_c, sg_c,
                     H: tl.constexpr, D: tl.constexpr, EXTRA: tl.constexpr, BQ: tl.constexpr, BN: tl.constexpr,
                     G: tl.constexpr, PREC: tl.constexpr, LOWP: tl.constexpr, WRITE_S: tl.constexpr):
        # Q [ch, h, D] and K [D, n] in the product's precision (fp16 for LOWP, made once outside), QE [ch, h] and
        # KE [n] the 65th coordinate in fp32 (EXTRA)
        pid_n = tl.program_id(0)
        pid_q = tl.program_id(1)
        rq = pid_q * BQ + tl.arange(0, BQ)
        rn = pid_n * BN + tl.arange(0, BN)
        rd = tl.arange(0, D)
        qm = rq < ch
        nm = rn < n
        k = tl.load(K + rd[:, None] * sk_d + rn[None, :], mask=nm[None, :], other=0.0)          # [D, BN]
        if EXTRA:
            ke = tl.load(KE + rn, mask=nm, other=0.0)
        best = tl.full((BQ, BN), float("-inf"), tl.float32)
        for hh in range(H):
            q = tl.load(Q + rq[:, None] * sq_c + hh * sq_h + rd[None, :], mask=qm[:, None], other=0.0)
            if LOWP:
                s = tl.dot(q, k, out_dtype=tl.float32)
            else:
                s = tl.dot(q, k, input_precision=PREC, out_dtype=tl.float32)
            if EXTRA:
                qe = tl.load(QE + rq * sqe_c + hh * sqe_h, mask=qm, other=0.0)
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


def _keys_cached(keys: torch.Tensor, D: int) -> dict:
    """What a key matrix gives once, kept while the same tensor is passed (a read passes its row's whole matrix
    and a count of the concepts in use): its fp16 copy of the first D rows, its fp32 last row, its largest column
    norm (for the fp16 error bound)."""
    sig = (keys.data_ptr(), tuple(keys.shape), keys.stride(), keys._version)
    if _KEYS16.get("sig") != sig:
        _KEYS16.clear()
        _KEYS16.update(sig=sig, k16=keys[:D].to(torch.float16).contiguous(),
                       ke=keys[D].contiguous() if keys.shape[0] > D else None,
                       a_max=float(keys.norm(dim=0).max()))
    return _KEYS16


def _keys_lowp(keys: torch.Tensor, D: int) -> tuple:
    c = _keys_cached(keys, D)
    return c["k16"], c["ke"]


def scan_scores_rows(qa: torch.Tensor, keys: torch.Tensor, bias: torch.Tensor, nv: torch.Tensor, group: int = 64,
                     prec: str = "ieee", bq: int = 8, bn: int = 128, warps: int = 8, stages: int = 2,
                     write_scores: bool = True, n: int = 0):
    """`scan_scores` with the heads as rows of one product per tile (see `_scan_rows_kernel`)."""
    c, h, De = qa.shape
    n = int(n) or keys.shape[1]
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


def scan_scores(qa: torch.Tensor, keys: torch.Tensor, bias: torch.Tensor, nv: torch.Tensor, group: int = 16,
                prec: str = "ieee", bq: int = 32, bn: int = 128, warps: int = 4, stages: int = 3,
                write_scores: bool = True, n: int = 0):
    """qa [c, h, D (+1)] fp32, keys [D (+1), n] fp32, bias [n] fp32 (−inf: never chosen), nv [c] (a query sees the
    first nv concepts) → scores [c, ng · group] fp32 (−inf past n and where masked) and group maxima [c, ng]. With
    prec "fp16" the queries and keys go in as fp16 copies (the keys' copy is kept while the same tensor is passed)."""
    c, h, De = qa.shape
    n = int(n) or keys.shape[1]
    D = 64 if De in (64, 65) else De
    extra = De == D + 1
    assert D & (D - 1) == 0 and D >= 16, "head dim: a power of two"
    assert bn % group == 0
    ng = -(-n // group)
    width = ng * group
    lowp = prec == "fp16"
    if lowp:
        q = qa[..., :D].to(torch.float16).contiguous()
        k, ke = _keys_lowp(keys, D)
    else:
        q, k, ke = qa, keys, (keys[D] if extra else None)
    qe = qa[..., D] if extra else qa[..., 0]
    ke = ke if ke is not None else bias
    S = (torch.empty(c, width, device=qa.device, dtype=torch.float32) if write_scores
         else torch.empty(1, device=qa.device, dtype=torch.float32))
    GM = torch.empty(c, ng, device=qa.device, dtype=torch.float32)
    grid = (triton.cdiv(width, bn), triton.cdiv(c, bq))
    _scan_kernel[grid](q, qe, k, ke, bias.contiguous(), nv.to(torch.int32).contiguous(), S, GM, c, n, ng, width,
                       q.stride(0), q.stride(1), qe.stride(0), qe.stride(1), k.stride(0),
                       S.stride(0) if write_scores else 0, GM.stride(0),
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
                   group: int = 16, prec: str = "ieee", certify: bool = False, pool: float = 1.25,
                   gamma: float = 0.0,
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
    n = int(kw.get("n", 0)) or keys.shape[1]
    P = min(max(int(pool * m), m + 1), n)
    S, GM = fn(qa, keys, bias, nv, group, "fp16", **kw)
    av, ai = top_from_groups(S, GM, P, group)                                            # [c, P] by fp16
    kt = keys.t()                                                                        # [n, D (+1)]
    ex = torch.einsum("chd,cpd->chp", qa, kt[ai]).amax(1)                                # fp32 scores [c, P]
    ex = (ex + bias[ai]).masked_fill(av == NEG, NEG)
    top = ex.topk(m, -1)
    tv, ti = top.values, ai.gather(1, top.indices)
    a_max = _keys_cached(keys, 64 if qa.shape[-1] in (64, 65) else qa.shape[-1])["a_max"]  # over every column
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


# ---------------------------------------------------------------------------------------------------------------
# The re-rank (nn/concept_tree.py `member_best`) as one kernel: for each query and each of its candidate concepts,
# the best of the concept's first members' own scores (q·k, the best head) among the members it may open. torch
# gathers every member key of every candidate (a copy), multiplies (14 numbers per query and member written), takes
# the best head, then the best member: here each key is read once into the tile and only one number per query and
# candidate is written. Products in the model's precision as torch makes them (bf16 inputs, fp32 sums, the result
# rounded to bf16, then compared), or fp32 for an fp32 model.

if triton is not None:
    @triton.jit
    def _member_best_kernel(Q, KT, MEM, GIDS, VALID, LO, HI, KV, OUT, m, F,
                            sq_b, sq_c, sq_h, sk_b, sk_s, sm_b, sm_g, sg_b, sg_c, sv_b, sv_c, slo_b, slo_c,
                            shi_b, shi_c, skv_b, so_b, so_c,
                            H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, FP: tl.constexpr,
                            BC: tl.constexpr, HAS_KV: tl.constexpr, BF16: tl.constexpr):
        pc = tl.program_id(0)
        pb = tl.program_id(1)
        bb = tl.program_id(2)
        rh = tl.arange(0, HP)
        rd = tl.arange(0, D)
        hm = rh < H
        q = tl.load(Q + bb * sq_b + pc * sq_c + rh[:, None] * sq_h + rd[None, :], mask=hm[:, None], other=0.0)
        rc = pb * BC + tl.arange(0, BC)
        cm = rc < m
        g = tl.load(GIDS + bb * sg_b + pc * sg_c + rc, mask=cm, other=0)
        okc = tl.load(VALID + bb * sv_b + pc * sv_c + rc, mask=cm, other=0) != 0
        rf = tl.arange(0, FP)
        pos = tl.load(MEM + bb * sm_b + g[:, None] * sm_g + rf[None, :], mask=cm[:, None] & (rf[None, :] < F),
                      other=-1)                                                                  # [BC, FP]
        lo = tl.load(LO + bb * slo_b + pc * slo_c)
        hi = tl.load(HI + bb * shi_b + pc * shi_c)
        ok = okc[:, None] & (pos >= lo) & (pos <= hi)
        pcl = tl.maximum(pos, 0)
        if HAS_KV:
            ok = ok & (tl.load(KV + bb * skv_b + pcl, mask=ok, other=0) != 0)
        pf = tl.reshape(pcl, (BC * FP,))
        k = tl.load(KT + bb * sk_b + pf[:, None] * sk_s + rd[None, :])                           # [BC·FP, D]
        if BF16:
            s = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
            s = s.to(tl.bfloat16).to(tl.float32)
        else:
            s = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32)
        s = tl.where(hm[:, None], s, float("-inf"))
        best = tl.reshape(tl.max(s, axis=0), (BC, FP))
        best = tl.where(ok, best, float("-inf"))
        tl.store(OUT + bb * so_b + pc * so_c + rc, tl.max(best, axis=1), mask=cm)


def member_best_fused(q, kt, mem, gids, valid, lo, hi, key_valid=None, cap: int = 16, bc: int = 16,
                      warps: int = 4) -> torch.Tensor:
    """`member_best` (nn/concept_tree.py) in one kernel: q [B, ch, h, d], kt [B, S, d], mem [B, G, F] (−1 = none),
    gids / valid [B, ch, m], lo / hi [B or 1, ch] → [B, ch, m] fp32 (−inf: no member to open)."""
    B, ch, h, d = q.shape
    m = gids.shape[2]
    mem = mem[:, :, :cap]
    F = mem.shape[2]
    FP = 1 << max(0, (F - 1).bit_length())
    HP = max(16, 1 << max(0, (h - 1).bit_length()))
    bf16 = q.dtype == torch.bfloat16
    kt = kt.to(q.dtype)
    if kt.stride(-1) != 1:
        kt = kt.contiguous()
    q = q if q.stride(-1) == 1 else q.contiguous()
    if mem.stride(-1) != 1:
        mem = mem.contiguous()
    gids = gids.contiguous()
    valid = valid.to(torch.int8).contiguous()
    lo = lo.expand(B, ch) if lo.shape[0] == 1 else lo
    hi = hi.expand(B, ch) if hi.shape[0] == 1 else hi
    kv = key_valid.to(torch.int8).contiguous() if key_valid is not None else valid
    out = torch.empty(B, ch, m, device=q.device, dtype=torch.float32)
    grid = (ch, triton.cdiv(m, bc), B)
    _member_best_kernel[grid](q, kt, mem, gids, valid, lo, hi, kv, out, m, F,
                              q.stride(0), q.stride(1), q.stride(2), kt.stride(0), kt.stride(1),
                              mem.stride(0), mem.stride(1), gids.stride(0), gids.stride(1),
                              valid.stride(0), valid.stride(1), lo.stride(0), lo.stride(1), hi.stride(0), hi.stride(1),
                              kv.stride(0) if key_valid is not None else 0, out.stride(0), out.stride(1),
                              H=h, HP=HP, D=d, FP=FP, BC=bc, HAS_KV=key_valid is not None, BF16=bf16,
                              num_warps=warps)
    return out
