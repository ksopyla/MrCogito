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
import threading

import torch

try:
    import triton
    import triton.language as tl
    try:
        from triton.language.extra import libdevice as _libdevice  # accurate expf, as torch's softmax
        _EXP_ACC = True
    except Exception:  # pragma: no cover
        _libdevice, _EXP_ACC = None, False
except ImportError:  # CPU-only machines: the module imports, the kernel is unavailable
    triton = None
    tl = None

NEG = float("-inf")
STATS = {"queries": 0, "wider": 0, "again": 0}
_STATS_LOCK = threading.Lock()  # the read's chunks may run on several threads (nn/concept_tree.py READ_THREADS)


def _count(name: str, n: int) -> None:
    with _STATS_LOCK:
        STATS[name] = STATS.get(name, 0) + n
RESCORE_KERNEL = True  # the fp16 path's pool rescored in fp32 by one gathering kernel (False: torch einsum)
S16 = True  # the fp16 path stores its scores in fp16 (half the memory traffic; the proof adds their rounding)


if triton is not None:
    @triton.jit
    def _scan_kernel(Q, QE, K, KE, BIAS, NV, S, GM, ch, n, ng, width, nq, sq_c, sq_h, sqe_c, sqe_h, sk_d, ss_c,
                     sg_c, H: tl.constexpr, D: tl.constexpr, EXTRA: tl.constexpr, BQ: tl.constexpr,
                     BN: tl.constexpr, G: tl.constexpr, PREC: tl.constexpr, LOWP: tl.constexpr,
                     WRITE_S: tl.constexpr, S16: tl.constexpr):
        # Q [ch, h, D] and K [D, n] in the product's precision (fp16 for LOWP, made once outside), QE [ch, h] and
        # KE [n] the 65th coordinate in fp32 (EXTRA). One program per (query tile, concept tile), the query tiles
        # of a concept tile next to each other in launch order: a key tile is read from memory once and reused
        # from L2 by every query tile. S16: the scores stored in fp16 (the group maxima are of the stored values,
        # stored in GM's precision: fp16 with S16, half the bytes for the group top-k).
        pid = tl.program_id(0)
        pid_q = pid % nq
        pid_n = pid // nq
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
        if S16:
            best16 = best.to(tl.float16)
            best = best16.to(tl.float32)
            if WRITE_S:
                tl.store(S + rq[:, None] * ss_c + rn[None, :], best16, mask=qm[:, None] & (rn[None, :] < width))
        elif WRITE_S:
            tl.store(S + rq[:, None] * ss_c + rn[None, :], best, mask=qm[:, None] & (rn[None, :] < width))
        gm = tl.max(tl.reshape(best, (BQ, BN // G, G)), axis=2)
        rg = pid_n * (BN // G) + tl.arange(0, BN // G)
        tl.store(GM + rq[:, None] * sg_c + rg[None, :], gm.to(GM.dtype.element_ty), mask=qm[:, None] & (rg[None, :] < ng))


# Per host thread (2026-12-25). The read's chunks run on several threads, each on its own CUDA stream
# (nn/concept_tree.py READ_THREADS): a copy made on one stream and read on another can be read before it is written,
# or freed while the other stream still reads it (a T4 showed it: two rows, whose key matrices took turns in one
# shared entry, chunks of 97 queries on two threads, and the same read twice differed; with one row the fp32 copy of
# the exact fallback scan was made lazily inside a thread). Each thread now makes and reads its own copies on its
# own stream; a read thread's copies go with the thread.
_KEYS_LOCAL = threading.local()


def _keys_cached(keys: torch.Tensor, D: int) -> dict:
    """What a key matrix gives once, kept while the same tensor is passed (a read passes its row's whole matrix
    and a count of the concepts in use, and its matrix is a transposed view): its first D rows as fp16 ("k16") or
    as fp32 laid out by concept ("k32"), its last row in fp32 ("ke"), its largest column norm ("a_max", for the
    fp16 error bound). Each is made the first time it is asked for, by and for the calling thread."""
    sig = (keys.data_ptr(), tuple(keys.shape), keys.stride(), keys._version)
    c = getattr(_KEYS_LOCAL, "c", None)
    if c is None or c.get("sig") != sig or c.get("ref") is None:
        # the tensor itself, held while its copies are: its memory cannot be handed to another tensor of the same
        # shape (a later pass's keys at the same address would otherwise find this pass's copies, 2026-12-24)
        c = _KEYS_LOCAL.c = {"sig": sig, "ref": keys}
    return c


def _key_part(keys: torch.Tensor, D: int, part: str):
    c = _keys_cached(keys, D)
    if part not in c:
        if part == "k16":
            c[part] = keys[:D].to(torch.float16).contiguous()
        elif part == "k32":
            c[part] = keys[:D] if keys.stride(1) == 1 else keys[:D].contiguous()
        elif part == "kt32":
            c[part] = keys.t().contiguous()
        elif part == "ke":
            c[part] = keys[D].contiguous() if keys.shape[0] > D else None
        else:
            c[part] = float(keys.norm(dim=0).max())
    return c[part]


def _keys_lowp(keys: torch.Tensor, D: int) -> tuple:
    return _key_part(keys, D, "k16"), _key_part(keys, D, "ke")


_WARPS: dict = {}


_SMEM: dict = {}


def _smem(dev: torch.device) -> int:
    """The shared memory one program may use on this card, in bytes (64 KB on a T4, about 99 KB on Ampere and Ada,
    227 KB on Hopper; 48 KB where torch does not say)."""
    if dev not in _SMEM:
        p = torch.cuda.get_device_properties(dev)
        _SMEM[dev] = int(getattr(p, "shared_memory_per_block_optin", 0) or 49152)
    return _SMEM[dev]


def _scan_warps(dev: torch.device, lowp: bool) -> int:
    """The fp16 scan's warps per program by card (tile sweep 2026-12-24, 32 × 128 tiles, 3 stages, real keys of a
    1M read and 1.25M concepts): 2 on an L40S (Ada: 6.04 against 7.09 ms at 1.25M concepts, 1.91 against 2.02 at
    131k), 4 on an A10G (Ampere: 18.0 against 18.5 ms) and elsewhere."""
    if not lowp:
        return 4
    if dev not in _WARPS:
        _WARPS[dev] = 2 if torch.cuda.get_device_capability(dev) == (8, 9) else 4
    return _WARPS[dev]


def scan_scores(qa: torch.Tensor, keys: torch.Tensor, bias: torch.Tensor, nv: torch.Tensor, group: int = 16,
                prec: str = "ieee", bq: int = 32, bn: int = 128, warps: int = 0, stages: int = 3,
                write_scores: bool = True, n: int = 0):
    """qa [c, h, D (+1)] fp32, keys [D (+1), n] fp32, bias [n] fp32 (−inf: never chosen), nv [c] (a query sees the
    first nv concepts) → scores [c, ng · group] fp32 (−inf past n and where masked) and group maxima [c, ng]. With
    prec "fp16" the queries and keys go in as fp16 copies (the keys' copy is kept while the same tensor is passed).
    `warps` 0: the card's (`_scan_warps`)."""
    c, h, De = qa.shape
    warps = int(warps) or _scan_warps(qa.device, prec == "fp16")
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
        q = qa if qa.stride(-1) == 1 else qa.contiguous()
        k, ke = _key_part(keys, D, "k32"), _key_part(keys, D, "ke")
    qe = qa[..., D] if extra else qa[..., 0]                                             # fp32, by strides
    ke = ke if ke is not None else bias
    s16 = lowp and S16
    sdt = torch.float16 if s16 else torch.float32
    S = (torch.empty(c, width, device=qa.device, dtype=sdt) if write_scores
         else torch.empty(1, device=qa.device, dtype=sdt))
    GM = torch.empty(c, ng, device=qa.device, dtype=sdt)
    nq = triton.cdiv(c, bq)
    grid = (nq * triton.cdiv(width, bn),)
    _scan_kernel[grid](q, qe, k, ke, bias.contiguous(), nv.to(torch.int32).contiguous(), S, GM, c, n, ng, width,
                       nq, q.stride(0), q.stride(1), qe.stride(0), qe.stride(1), k.stride(0),
                       S.stride(0) if write_scores else 0, GM.stride(0),
                       H=h, D=D, EXTRA=extra, BQ=bq, BN=bn, G=group, PREC="ieee" if lowp else prec, LOWP=lowp,
                       WRITE_S=write_scores, S16=s16, num_warps=warps, num_stages=stages)
    return S, GM


def top_from_groups(S: torch.Tensor, GM: torch.Tensor, m: int, group: int, rows=None) -> tuple:
    """The best m of each row of S from its group maxima (nn/concept_tree.py `_top_grouped`'s two steps): the best
    m groups hold the best m entries. (values, ids) [c, m], best first. `rows`: only these rows of S and GM (S is not
    copied: only the candidates' entries are read)."""
    if rows is not None:
        GM = GM[rows]
    ng = GM.shape[1]
    if ng <= m:
        top = (S if rows is None else S[rows]).topk(m, -1)
        return top.values, top.indices
    runs = GM.topk(m, -1).indices                                                        # [c, m]
    ids = (runs[..., None] * group + torch.arange(group, device=S.device)).flatten(1)     # [c, m · group]
    cand = S.gather(1, ids) if rows is None else S[rows[:, None], ids]
    top = cand.topk(m, -1)
    return top.values, ids.gather(1, top.indices)


if triton is not None:
    @triton.jit
    def _rescore_kernel(Q, KT, BIAS, IDS, AV, OUT, h, P, n_keys, sq_c, sq_h, sk_n, si_c, so_c,
                        HP: tl.constexpr, D: tl.constexpr, EXTRA: tl.constexpr, BP: tl.constexpr):
        # one query, BP of its candidates: their key rows gathered from the concept-major matrix KT [n, D (+1)]
        pc = tl.program_id(0)
        pp = tl.program_id(1)
        rh = tl.arange(0, HP)
        rd = tl.arange(0, D)
        hm = rh < h
        q = tl.load(Q + pc * sq_c + rh[:, None] * sq_h + rd[None, :], mask=hm[:, None], other=0.0)   # [HP, D]
        rp = pp * BP + tl.arange(0, BP)
        pm = rp < P
        ids = tl.load(IDS + pc * si_c + rp, mask=pm, other=0)
        ids = tl.minimum(tl.maximum(ids, 0), n_keys - 1)
        k = tl.load(KT + ids[:, None] * sk_n + rd[None, :], mask=pm[:, None], other=0.0)          # [BP, D]
        s = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32)                 # [HP, BP]
        if EXTRA:
            qe = tl.load(Q + pc * sq_c + rh * sq_h + D, mask=hm, other=0.0)
            ke = tl.load(KT + ids * sk_n + D, mask=pm, other=0.0)
            s += qe[:, None] * ke[None, :]
        s = tl.where(hm[:, None], s, float("-inf"))
        best = tl.max(s, axis=0) + tl.load(BIAS + ids, mask=pm, other=float("-inf"))
        av = tl.load(AV + pc * si_c + rp, mask=pm, other=float("-inf"))
        best = tl.where(av == float("-inf"), float("-inf"), best)
        tl.store(OUT + pc * so_c + rp, best, mask=pm)


def rescore(qa: torch.Tensor, keys: torch.Tensor, bias: torch.Tensor, ai: torch.Tensor, av: torch.Tensor,
            bp: int = 64) -> torch.Tensor:
    """fp32 scores of each query's candidates: max over heads of qa_h · K[:, ai] + bias[ai], −inf where the fp16
    score av was −inf (masked or padding). qa [c, h, D (+1)], keys [D (+1), n] (a transposed view of the read's
    concept-major matrix, or any layout: a concept-major copy is made once), ai / av [c, P] → [c, P]."""
    c, h, De = qa.shape
    D = 64 if De in (64, 65) else De
    kt = keys.t()
    if kt.stride(1) != 1:
        kt = _key_part(keys, D, "kt32")
    q = qa if qa.stride(-1) == 1 else qa.contiguous()
    ai = ai.contiguous()
    av = av.contiguous()
    P = ai.shape[1]
    out = torch.empty(c, P, device=qa.device, dtype=torch.float32)
    HP = max(16, 1 << max(0, (h - 1).bit_length()))
    grid = (c, triton.cdiv(P, bp))
    _rescore_kernel[grid](q, kt, bias.contiguous(), ai, av, out, h, P, kt.shape[0], q.stride(0), q.stride(1),
                          kt.stride(0), ai.stride(0), out.stride(0), HP=HP, D=D, EXTRA=De == D + 1, BP=bp,
                          num_warps=4)
    return out


def _pool_choice(qa, keys, bias, S, GM, m: int, P: int, group: int, eps: torch.Tensor, rows=None) -> tuple:
    """The best m of a pool of P chosen by the fp16 scores S, rescored in fp32: (values, ids, proved) per query
    (of the rows `rows` of S and GM, whose queries qa and bounds eps are)."""
    av, ai = top_from_groups(S, GM, P, group, rows)                                      # [c, P] by fp16
    if RESCORE_KERNEL:
        ex = rescore(qa, keys, bias, ai, av)                                             # fp32 scores [c, P]
    else:
        ac = ai.clamp(max=keys.shape[1] - 1)                                             # padding: masked below
        ex = torch.einsum("chd,cpd->chp", qa, keys.t()[ac]).amax(1)
        ex = (ex + bias[ac]).masked_fill(av == NEG, NEG)
    top = ex.topk(m, -1)
    tv, ti = top.values, ai.gather(1, top.indices)
    last = av[:, -1].float()
    if av.dtype == torch.float16:  # the stored fp16 score is within half a step (2⁻¹¹ relative) of the product's
        eps = eps + (last.abs() + 1.0) * 2.0 ** -11 * 1.01
    return tv, ti, (last == NEG) | (last + 2 * eps < tv[:, -1])


def fused_scan_top(qa: torch.Tensor, keys: torch.Tensor, bias: torch.Tensor, nv: torch.Tensor, m: int,
                   group: int = 16, prec: str = "ieee", certify: bool = False, pool: float = 1.5,
                   gamma: float = 0.0, **kw) -> tuple:
    """The scan's best m concepts for the queries qa [c, h, D (+1)]: (values, ids) [c, m] fp32, best first.

    With prec "ieee" / "tf32x3": the scores in fp32 (to rounding) and the best m of them. With prec "fp16" and
    certify: the fp16 scores choose a pool of `pool` · m candidates per query, which are scored again in fp32; a
    query's choice is proved when its m-th fp32 score exceeds the pool's last fp16 score by more than twice the
    error bound (the largest error |fp32 − fp16| possible for its queries and these keys: rounding of both inputs,
    2⁻¹⁰ of |q_h| · max |K_n| in total, or `gamma` · |q| · max |K| if larger). A query without a proof gets a
    pool of 4 · m from the same fp16 scores (counted in STATS "wider"), and if that fails too, is scanned again in
    fp32 (STATS "again")."""
    if not certify:
        S, GM = scan_scores(qa, keys, bias, nv, group, prec, **kw)
        v, i = top_from_groups(S, GM, m, group)
        return v.float(), i
    n = int(kw.get("n", 0)) or keys.shape[1]
    S, GM = scan_scores(qa, keys, bias, nv, group, "fp16", **kw)
    a_max = _key_part(keys, 64 if qa.shape[-1] in (64, 65) else qa.shape[-1], "a_max")    # over every column
    eps = max(2.0 ** -10, gamma) * a_max * qa.norm(dim=-1).amax(-1) * 1.01 + 1e-6        # [c]
    tv, ti, safe = _pool_choice(qa, keys, bias, S, GM, m, min(max(int(pool * m), m + 1), n), group, eps)
    _count("queries", qa.shape[0])
    bad = (~safe).nonzero()[:, 0]
    if bad.numel() and 4 * m < n and pool < 4:
        _count("wider", int(bad.numel()))
        v2, i2, ok2 = _pool_choice(qa[bad], keys, bias, S, GM, m, 4 * m, group, eps[bad], rows=bad)
        tv[bad], ti[bad] = v2, i2
        bad = bad[~ok2]
    if bad.numel():
        _count("again", int(bad.numel()))
        rv, ri = fused_scan_top(qa[bad], keys, bias, nv[bad], m, group, "ieee", **kw)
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
    # the program's tiles in shared memory, (bc·FP member keys + HP query heads) × d: fp32 with 16 candidates of 16
    # members is 68 KB, past a T4's 64 KB (2026-12-25); fewer candidates a program where the card has less
    while bc > 1 and (bc * FP + HP) * d * q.element_size() > _smem(q.device) - 1024:
        bc //= 2
    grid = (ch, triton.cdiv(m, bc), B)
    _member_best_kernel[grid](q, kt, mem, gids, valid, lo, hi, kv, out, m, F,
                              q.stride(0), q.stride(1), q.stride(2), kt.stride(0), kt.stride(1),
                              mem.stride(0), mem.stride(1), gids.stride(0), gids.stride(1),
                              valid.stride(0), valid.stride(1), lo.stride(0), lo.stride(1), hi.stride(0), hi.stride(1),
                              kv.stride(0) if key_valid is not None else 0, out.stride(0), out.stride(1),
                              H=h, HP=HP, D=d, FP=FP, BC=bc, HAS_KV=key_valid is not None, BF16=bf16,
                              num_warps=warps)
    return out


# ---------------------------------------------------------------------------------------------------------------
# The top-down read's per-query gathers (nn/concept_tree.py `tree_read_sparse`, `GATHER_KERNEL`): the logits of a
# query's own candidates or opened tokens (their key rows gathered, the 14 heads' products, the scale and the
# per-row terms) and the weighted sum of their value rows, each in one kernel, without the gathered copies.

if triton is not None:
    @triton.jit
    def _gather_scores_kernel(Q, T, IDS, ADD, QQ, VAR, OUT, BEST, h, W, n_rows, sc,
                              sq_b, sq_c, sq_h, st_b, st_s, si_b, si_c, sa_b, sv_b, sqq_b, sqq_c,
                              so_b, so_c, so_h, sb_b, sb_c,
                              HP: tl.constexpr, D: tl.constexpr, BW: tl.constexpr, HAS_ADD: tl.constexpr,
                              HAS_VAR: tl.constexpr, BF16: tl.constexpr, HAS_BEST: tl.constexpr):
        pc = tl.program_id(0)
        pw = tl.program_id(1)
        bb = tl.program_id(2)
        rh = tl.arange(0, HP)
        rd = tl.arange(0, D)
        hm = rh < h
        q = tl.load(Q + bb * sq_b + pc * sq_c + rh[:, None] * sq_h + rd[None, :], mask=hm[:, None], other=0.0)
        rw = pw * BW + tl.arange(0, BW)
        wm = rw < W
        ids = tl.load(IDS + bb * si_b + pc * si_c + rw, mask=wm, other=0)
        ids = tl.minimum(tl.maximum(ids, 0), n_rows - 1)
        k = tl.load(T + bb * st_b + ids[:, None] * st_s + rd[None, :], mask=wm[:, None], other=0.0)   # [BW, D]
        if BF16:  # torch's bf16 einsum: fp32 sums, the result rounded to bf16
            s = tl.dot(q, tl.trans(k), out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
        else:
            s = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32)
        s = s * sc
        if HAS_ADD:
            s = s + tl.load(ADD + bb * sa_b + ids, mask=wm, other=0.0)[None, :]
        if HAS_VAR:
            qq = tl.load(QQ + bb * sqq_b + pc * sqq_c + rh, mask=hm, other=0.0)
            s = s + qq[:, None] * tl.load(VAR + bb * sv_b + ids, mask=wm, other=0.0)[None, :]
        tl.store(OUT + bb * so_b + pc * so_c + rh[:, None] * so_h + rw[None, :], s, mask=hm[:, None] & wm[None, :])
        if HAS_BEST:  # the best head of each row (the walk's choice), from the values just stored
            tl.store(BEST + bb * sb_b + pc * sb_c + rw, tl.max(tl.where(hm[:, None], s, float("-inf")), axis=0),
                     mask=wm)

    @triton.jit
    def _gather_wsum_kernel(WT, V, IDS, OUT, h, P, n_rows, sw_b, sw_c, sw_h, sv_b, sv_s, si_b, si_c,
                            so_b, so_c, so_h, HP: tl.constexpr, DV: tl.constexpr, BP: tl.constexpr,
                            BF16: tl.constexpr):
        pc = tl.program_id(0)
        bb = tl.program_id(1)
        rh = tl.arange(0, HP)
        rd = tl.arange(0, DV)
        hm = rh < h
        acc = tl.zeros((HP, DV), tl.float32)
        for p0 in range(0, P, BP):
            rp = p0 + tl.arange(0, BP)
            pm = rp < P
            w = tl.load(WT + bb * sw_b + pc * sw_c + rh[:, None] * sw_h + rp[None, :], mask=hm[:, None] & pm[None, :],
                        other=0.0)
            ids = tl.load(IDS + bb * si_b + pc * si_c + rp, mask=pm, other=0)
            ids = tl.minimum(tl.maximum(ids, 0), n_rows - 1)
            v = tl.load(V + bb * sv_b + ids[:, None] * sv_s + rd[None, :], mask=pm[:, None], other=0.0)  # [BP, DV]
            if BF16:
                acc += tl.dot(w, v, out_dtype=tl.float32)
            else:
                acc += tl.dot(w, v, input_precision="ieee", out_dtype=tl.float32)
        tl.store(OUT + bb * so_b + pc * so_c + rh[:, None] * so_h + rd[None, :], acc.to(OUT.dtype.element_ty),
                 mask=hm[:, None])


def _pow2(x: int, lo: int = 16) -> int:
    return max(lo, 1 << max(0, (int(x) - 1).bit_length()))


def gathered_scores(q: torch.Tensor, table: torch.Tensor, ids: torch.Tensor, sc: float, add=None, qq=None,
                    var=None, bw: int = 64, warps: int = 4, best: bool = False):
    """einsum("bqhd,bqnd->bqhn", q, table[ids]).float() · sc (+ add[ids]) (+ qq · var[ids]) without the gathered
    copy: q [B, ch, h, d] (bf16 or fp32), table [B, E, d], ids [B, ch, W] (clamped to the table), add / var [B, E]
    fp32, qq [B, ch, h] fp32 → [B, ch, h, W] fp32. `best`: also its largest over the heads, [B, ch, W] (the same
    values as `.amax(2)`, without reading the logits again)."""
    B, ch, h, d = q.shape
    W = ids.shape[2]
    table = table.to(q.dtype)
    if table.stride(-1) != 1:
        table = table.contiguous()
    q = q if q.stride(-1) == 1 else q.contiguous()
    ids = ids.contiguous()
    add, var, qq = (None if t is None else (t if t.stride(-1) == 1 else t.contiguous()) for t in (add, var, qq))
    out = torch.empty(B, ch, h, W, device=q.device, dtype=torch.float32)
    top = torch.empty(B, ch, W, device=q.device, dtype=torch.float32) if best else None
    if W == 0 or ch == 0:
        return (out, top) if best else out
    add_ = add if add is not None else out
    var_ = var if var is not None else out
    qq_ = qq if qq is not None else out
    top_ = top if best else out
    grid = (ch, triton.cdiv(W, bw), B)
    _gather_scores_kernel[grid](q, table, ids, add_, qq_, var_, out, top_, h, W, table.shape[1], float(sc),
                                q.stride(0), q.stride(1), q.stride(2), table.stride(0), table.stride(1),
                                ids.stride(0), ids.stride(1), add.stride(0) if add is not None else 0,
                                var.stride(0) if var is not None else 0,
                                qq.stride(0) if qq is not None else 0, qq.stride(1) if qq is not None else 0,
                                out.stride(0), out.stride(1), out.stride(2),
                                top_.stride(0), top_.stride(1),
                                HP=_pow2(h), D=d, BW=bw, HAS_ADD=add is not None, HAS_VAR=var is not None,
                                BF16=q.dtype == torch.bfloat16, HAS_BEST=best, num_warps=warps)
    return (out, top) if best else out


def gathered_wsum(w: torch.Tensor, table: torch.Tensor, ids: torch.Tensor, bp: int = 32) -> torch.Tensor:
    """einsum("bqhp,bqpd->bqhd", w, table[ids]) without the gathered copy: w [B, ch, h, P] (the values' precision),
    table [B, E, dv], ids [B, ch, P] → [B, ch, h, dv] in the values' precision (fp32 sums)."""
    B, ch, h, P = w.shape
    dv = table.shape[-1]
    if table.stride(-1) != 1:
        table = table.contiguous()
    if w.stride(-1) != 1:
        w = w.contiguous()
    ids = ids.contiguous()
    out = torch.empty(B, ch, h, dv, device=w.device, dtype=table.dtype)
    if ch == 0:
        return out
    if P == 0:
        return out.zero_()
    grid = (ch, B)
    _gather_wsum_kernel[grid](w, table, ids, out, h, P, table.shape[1], w.stride(0), w.stride(1), w.stride(2),
                              table.stride(0), table.stride(1), ids.stride(0), ids.stride(1),
                              out.stride(0), out.stride(1), out.stride(2),
                              HP=_pow2(h), DV=dv, BP=bp, BF16=table.dtype == torch.bfloat16, num_warps=4)
    return out


# ---------------------------------------------------------------------------------------------------------------
# The top-down read's softmax over its parts without the joined copy (nn/concept_tree.py `MIX_KERNEL`): per part
# the rows' largest logit and sum of exponentials (`mix_stats`, one pass over the part), combined over the parts in
# torch, then the part's weights (`mix_weights`, a second pass) or, for a query's own rows, the weighted values
# straight from the logits (`gathered_wsum_logits`). A part is (logits [B, ch, h, n] fp32, rho [B, ch] fp32 added
# to every logit or None, keep [B, ch, n] bool or None: False gives −inf). The weights are those of
# `softmax(cat(parts))` with fully masked rows zero (torch's softmax then nan_to_num), up to the order of the sums.

if triton is not None:
    @triton.jit
    def _exp(x, ACC: tl.constexpr):
        if ACC:
            return _libdevice.exp(x)
        else:
            return tl.exp(x)

    @triton.jit
    def _mix_load(X, RHO, KEEP, bb, pc, rh, rn, hm, nm, sx_b, sx_c, sx_h, sx_n, sr_b, sr_c, sk_b, sk_c, sk_n,
                  HAS_RHO: tl.constexpr, HAS_KEEP: tl.constexpr):
        x = tl.load(X + bb * sx_b + pc * sx_c + rh[:, None] * sx_h + rn[None, :] * sx_n,
                    mask=hm[:, None] & nm[None, :], other=float("-inf"))
        if HAS_RHO:
            x = x + tl.load(RHO + bb * sr_b + pc * sr_c)
        if HAS_KEEP:
            kp = tl.load(KEEP + bb * sk_b + pc * sk_c + rn * sk_n, mask=nm, other=0)
            x = tl.where(kp[None, :] != 0, x, float("-inf"))
        return x

    @triton.jit
    def _mix_stats_kernel(X, RHO, KEEP, M, L, h, n, sx_b, sx_c, sx_h, sx_n, sr_b, sr_c, sk_b, sk_c, sk_n, sm_b,
                          sm_c, HP: tl.constexpr, BN: tl.constexpr, HAS_RHO: tl.constexpr, HAS_KEEP: tl.constexpr,
                          ACC: tl.constexpr):
        pc = tl.program_id(0)
        bb = tl.program_id(1)
        rh = tl.arange(0, HP)
        hm = rh < h
        m = tl.full((HP,), float("-inf"), tl.float32)
        l = tl.zeros((HP,), tl.float32)
        for n0 in range(0, n, BN):
            rn = n0 + tl.arange(0, BN)
            x = _mix_load(X, RHO, KEEP, bb, pc, rh, rn, hm, rn < n, sx_b, sx_c, sx_h, sx_n, sr_b, sr_c, sk_b, sk_c,
                          sk_n, HAS_RHO, HAS_KEEP)
            mn = tl.maximum(m, tl.max(x, 1))
            ms = tl.where(mn == float("-inf"), 0.0, mn)
            l = l * _exp(m - ms, ACC) + tl.sum(_exp(x - ms[:, None], ACC), 1)
            m = mn
        tl.store(M + bb * sm_b + pc * sm_c + rh, m, mask=hm)
        tl.store(L + bb * sm_b + pc * sm_c + rh, l, mask=hm)

    @triton.jit
    def _mix_weights_kernel(X, RHO, KEEP, M, L, OUT, h, n, sx_b, sx_c, sx_h, sx_n, sr_b, sr_c, sk_b, sk_c, sk_n,
                            sm_b, sm_c, so_b, so_c, so_h, HP: tl.constexpr, BN: tl.constexpr,
                            HAS_RHO: tl.constexpr, HAS_KEEP: tl.constexpr, ACC: tl.constexpr):
        pc = tl.program_id(0)
        pn = tl.program_id(1)
        bb = tl.program_id(2)
        rh = tl.arange(0, HP)
        hm = rh < h
        rn = pn * BN + tl.arange(0, BN)
        nm = rn < n
        x = _mix_load(X, RHO, KEEP, bb, pc, rh, rn, hm, nm, sx_b, sx_c, sx_h, sx_n, sr_b, sr_c, sk_b, sk_c, sk_n,
                      HAS_RHO, HAS_KEEP)
        m = tl.load(M + bb * sm_b + pc * sm_c + rh, mask=hm, other=0.0)
        l = tl.load(L + bb * sm_b + pc * sm_c + rh, mask=hm, other=1.0)
        ms = tl.where(m == float("-inf"), 0.0, m)
        w = _exp(x - ms[:, None], ACC) / tl.where(l > 0, l, 1.0)[:, None]
        tl.store(OUT + bb * so_b + pc * so_c + rh[:, None] * so_h + rn[None, :], w.to(OUT.dtype.element_ty),
                 mask=hm[:, None] & nm[None, :])

    @triton.jit
    def _wsum_logits_kernel(X, RHO, KEEP, M, L, V, IDS, OUT, h, P, n_rows, sx_b, sx_c, sx_h, sx_n, sr_b, sr_c,
                            sk_b, sk_c, sk_n, sm_b, sm_c, sv_b, sv_s, si_b, si_c, so_b, so_c, so_h,
                            HP: tl.constexpr, DV: tl.constexpr, BP: tl.constexpr, BF16: tl.constexpr,
                            HAS_RHO: tl.constexpr, HAS_KEEP: tl.constexpr, ACC: tl.constexpr):
        pc = tl.program_id(0)
        bb = tl.program_id(1)
        rh = tl.arange(0, HP)
        rd = tl.arange(0, DV)
        hm = rh < h
        m = tl.load(M + bb * sm_b + pc * sm_c + rh, mask=hm, other=0.0)
        l = tl.load(L + bb * sm_b + pc * sm_c + rh, mask=hm, other=1.0)
        ms = tl.where(m == float("-inf"), 0.0, m)
        ld = tl.where(l > 0, l, 1.0)
        acc = tl.zeros((HP, DV), tl.float32)
        for p0 in range(0, P, BP):
            rp = p0 + tl.arange(0, BP)
            pm = rp < P
            x = _mix_load(X, RHO, KEEP, bb, pc, rh, rp, hm, pm, sx_b, sx_c, sx_h, sx_n, sr_b, sr_c, sk_b, sk_c,
                          sk_n, HAS_RHO, HAS_KEEP)
            w = _exp(x - ms[:, None], ACC) / ld[:, None]
            ids = tl.load(IDS + bb * si_b + pc * si_c + rp, mask=pm, other=0)
            ids = tl.minimum(tl.maximum(ids, 0), n_rows - 1)
            v = tl.load(V + bb * sv_b + ids[:, None] * sv_s + rd[None, :], mask=pm[:, None], other=0.0)
            if BF16:
                acc += tl.dot(w.to(tl.bfloat16), v, out_dtype=tl.float32)
            else:
                acc += tl.dot(w, v, input_precision="ieee", out_dtype=tl.float32)
        tl.store(OUT + bb * so_b + pc * so_c + rh[:, None] * so_h + rd[None, :], acc.to(OUT.dtype.element_ty),
                 mask=hm[:, None])


def _mix_args(x, rho, keep):
    """The pointers and strides of a part (x [B, ch, h, n], rho [B, ch] or None, keep [B, ch, n] bool or None)."""
    kp = keep.view(torch.uint8) if keep is not None else x
    rr = rho if rho is not None else x
    return ((x, rr, kp), (x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                          rho.stride(0) if rho is not None else 0, rho.stride(1) if rho is not None else 0,
                          kp.stride(0) if keep is not None else 0, kp.stride(1) if keep is not None else 0,
                          kp.stride(2) if keep is not None else 0))


def mix_stats(x: torch.Tensor, rho=None, keep=None, bn: int = 128, warps: int = 4) -> tuple:
    """A part's rows: (largest logit, sum of exp(logit − largest)) [B, ch, h] fp32 (−inf and 0 when all masked)."""
    B, ch, h, n = x.shape
    M = torch.empty(B, ch, h, device=x.device, dtype=torch.float32)
    L = torch.empty_like(M)
    if ch == 0:
        return M, L
    (xp, rp, kp), st = _mix_args(x, rho, keep)
    _mix_stats_kernel[(ch, B)](xp, rp, kp, M, L, h, n, *st, M.stride(0), M.stride(1), HP=_pow2(h), BN=bn,
                               HAS_RHO=rho is not None, HAS_KEEP=keep is not None, ACC=_EXP_ACC, num_warps=warps)
    return M, L


def mix_weights(x, rho, keep, M, L, dtype, bn: int = 128) -> torch.Tensor:
    """The part's softmax weights exp(logit − M) / L [B, ch, h, n] in `dtype` (0 where masked or L is 0)."""
    B, ch, h, n = x.shape
    out = torch.empty(B, ch, h, n, device=x.device, dtype=dtype)
    if ch == 0 or n == 0:
        return out
    (xp, rp, kp), st = _mix_args(x, rho, keep)
    _mix_weights_kernel[(ch, triton.cdiv(n, bn), B)](xp, rp, kp, M, L, out, h, n, *st, M.stride(0), M.stride(1),
                                                     out.stride(0), out.stride(1), out.stride(2), HP=_pow2(h),
                                                     BN=bn, HAS_RHO=rho is not None, HAS_KEEP=keep is not None,
                                                     ACC=_EXP_ACC, num_warps=4)
    return out


def gathered_wsum_logits(x, rho, keep, M, L, table: torch.Tensor, ids: torch.Tensor, bp: int = 32,
                         warps: int = 4, stages: int = 0) -> torch.Tensor:
    """`gathered_wsum` of the part's softmax weights, made from its logits in the kernel: each weight rounded to
    the values' precision before its product, as `softmax(...).to(dtype)` then the einsum."""
    B, ch, h, P = x.shape
    dv = table.shape[-1]
    if table.stride(-1) != 1:
        table = table.contiguous()
    ids = ids.contiguous()
    out = torch.empty(B, ch, h, dv, device=x.device, dtype=table.dtype)
    if ch == 0:
        return out
    if P == 0:
        return out.zero_()
    (xp, rp, kp), st = _mix_args(x, rho, keep)
    _wsum_logits_kernel[(ch, B)](xp, rp, kp, M, L, table, ids, out, h, P, table.shape[1], *st, M.stride(0),
                                 M.stride(1), table.stride(0), table.stride(1), ids.stride(0), ids.stride(1),
                                 out.stride(0), out.stride(1), out.stride(2), HP=_pow2(h), DV=dv, BP=bp,
                                 BF16=table.dtype == torch.bfloat16, HAS_RHO=rho is not None,
                                 HAS_KEEP=keep is not None, ACC=_EXP_ACC, num_warps=warps,
                                 **({"num_stages": stages} if stages else {}))
    return out


# ---------------------------------------------------------------------------------------------------------------
# The opened tokens of a chunk of queries (nn/concept_tree.py `OPEN_KERNEL`): each chosen concept's first n
# in-document members (ranks r0 … r0 + n − 1 of its member table) written straight to their places off … off + n − 1,
# the offsets being the running sum of the counts before it, instead of laying out every member of every chosen
# concept and compacting the real ones.

if triton is not None:
    @triton.jit
    def _open_tokens_kernel(GIDS, OFF, NN, R0, MEM, PK, mm, Fm, Pn, si_b, si_c, sm_b, sm_g, sp_b, sp_c,
                            BM: tl.constexpr, BF: tl.constexpr):
        pc = tl.program_id(0)
        bb = tl.program_id(1)
        for i0 in range(0, mm, BM):
            ri = i0 + tl.arange(0, BM)
            im = ri < mm
            base = bb * si_b + pc * si_c + ri
            n = tl.load(NN + base, mask=im, other=0)
            off = tl.load(OFF + base, mask=im, other=0)
            g = tl.load(GIDS + base, mask=im, other=0)
            r0 = tl.load(R0 + base, mask=im, other=0)
            for f0 in range(0, Fm, BF):
                rf = f0 + tl.arange(0, BF)
                msk = im[:, None] & (rf[None, :] < n[:, None])
                pos = tl.load(MEM + bb * sm_b + g[:, None] * sm_g + r0[:, None] + rf[None, :], mask=msk, other=0)
                dst = off[:, None] + rf[None, :]
                tl.store(PK + bb * sp_b + pc * sp_c + dst, pos, mask=msk & (dst < Pn))


def open_tokens(gids: torch.Tensor, off: torch.Tensor, n: torch.Tensor, r0: torch.Tensor, mem: torch.Tensor,
                Pn: int, bm: int = 32, bf: int = 16) -> torch.Tensor:
    """gids, off, n, r0 [B, ch, m] (the chosen concepts, best first; the place of each one's first token; how many
    it opens; the rank of its first member in the document), mem [B, G, F] long (each concept's member positions,
    oldest first) → pk [B, ch, Pn] long: pk[off + r] = mem[gid, r0 + r] for r < n, 0 elsewhere."""
    B, ch, m = gids.shape
    pk = torch.zeros(B, ch, Pn, device=gids.device, dtype=torch.long)
    if ch == 0 or m == 0 or Pn == 0:
        return pk
    gids, off, n, r0 = (t.long().contiguous() for t in (gids, off, n, r0))
    mem = mem if mem.stride(-1) == 1 else mem.contiguous()
    _open_tokens_kernel[(ch, B)](gids, off, n, r0, mem, pk, m, mem.shape[2], Pn, gids.stride(0), gids.stride(1),
                                 mem.stride(0), mem.stride(1), pk.stride(0), pk.stride(1), BM=bm, BF=bf,
                                 num_warps=4)
    return pk
