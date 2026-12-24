"""Exact shortcuts to the scan's choice, measured on dumped scan calls (evaluation/scan_dump.py), 2026-12-24.

The scan: for a query q (14 heads, each a vector qa_h of d + 1 = 65 numbers) and a concept n closed before it (a
key column K_n of 65 numbers, a bias b_n), score(q, n) = max_h qa_h · K_n + b_n; the choice is the best m (512)
concepts. Its cost is every query times every concept, which is why a 10M read is quadratic. Every shortcut below
is EXACT: it returns the same m concepts whenever a certificate holds, and says so per query; where the
certificate fails the query falls back to the full scan. What is measured is how often the certificate holds and
how much of the full scan's work remains.

  1. `heads`: a head whose best possible score, |qa_h| · max_n |K_n| + max b, is below the query's m-th score
     cannot choose anything: skipped. (Cauchy-Schwarz.)
  2. `qgroup` (queries share one scan): for a group G of queries, qa_h · K_n <= qbar_h · K_n + R_h |K_n|
     (ball: R_h = max_q |qa_h - qbar_h|) or <= qbar_h · K_n + r_h · |K_n| (box: r_h the per-coordinate half
     range, |K_n| elementwise). One product of qbar with every concept bounds all of G; the best M concepts by that
     bound are scored exactly for each query of G; the query's choice is certified when the (M+1)-th bound is below
     its own m-th exact score. Work: 1/|G| of the products, plus M exact scores per query.
  3. `cblock` (concepts in blocks): for a block of concepts, qa_h · K_n <= qa_h · mu + |qa_h| rho (ball around
     the block's mean). Blocks whose bound is below the query's m-th score are skipped; with the oracle m-th score
     this is the best any such pruning can do, with a lower estimate (the m-th score over the best-bounded blocks
     first) it is what an algorithm gets.
  4. `lowp`: products in fp16 / bf16 pick a pool of P x m candidates, scored again in fp32; certified when the
     fp32 m-th score exceeds the pool's last low-precision score by twice the largest error seen plus a norm
     bound (as nn.concept_tree.SCAN_PRE). Speed comes from tensor cores, 2-30x the fp32 rate depending on the card.
Also: how many concepts lie within 0.01 / 0.1 / 1 of the m-th score (how sharp the cut is), and which heads win.

    uv run python evaluation/scan_algos.py DUMP_DIR --out algos.json [--queries 512]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NEG = float("-inf")


def visible(d: dict) -> torch.Tensor:
    """Concepts each query sees [ch]."""
    n = d["keys"].shape[-1]
    return torch.searchsorted(d["close"][:n].contiguous(), d["qp"], right=True).clamp(max=n)


def full_scores(qa: torch.Tensor, K: torch.Tensor, bias: torch.Tensor, nv: torch.Tensor, heads: bool = False):
    """score [c, n] (and the winning head [c, n] with heads=True) for queries qa [c, h, D], keys K [D, n]."""
    s = torch.einsum("chd,dn->chn", qa, K)
    if heads:
        best, arg = s.max(1)
    else:
        best, arg = s.amax(1), None
    best = best + bias[None, :]
    best = best.masked_fill(torch.arange(K.shape[1], device=K.device)[None, :] >= nv[:, None], NEG)
    return (best, arg) if heads else best


def analyse(d: dict, dev, queries: int, m: int) -> dict:
    qa_all = d["qa"][0].to(dev)                 # [ch, h, D]
    K = d["keys"][0].to(dev)                    # [D, n]
    bias = d["bias"][0].to(dev)
    nv_all = visible(d).to(dev)
    ch, h, D = qa_all.shape
    n = K.shape[1]
    sel = torch.linspace(0, ch - 1, min(queries, ch)).round().long().unique().to(dev)
    out = {"queries_total": ch, "heads": h, "dim": D, "concepts": n, "m": m, "sampled": int(sel.numel())}
    Knorm = K.norm(dim=0)                       # [n]
    bmax = float(bias[torch.isfinite(bias)].max())
    res = {k: [] for k in ("tau", "within_0p01", "within_0p1", "within_1", "head_skip", "top1_gap",
                           "check_ids_equal")}
    head_win = torch.zeros(h, device=dev)
    for a in range(0, sel.numel(), 64):
        idx = sel[a:a + 64]
        qa, nv = qa_all[idx], nv_all[idx]
        s, arg = full_scores(qa, K, bias, nv, heads=True)
        top = s.topk(m, -1)
        tau = top.values[:, -1]
        res["tau"] += tau.tolist()
        for w, key in ((0.01, "within_0p01"), (0.1, "within_0p1"), (1.0, "within_1")):
            res[key] += ((s >= (tau - w)[:, None]) & (s < tau[:, None])).sum(-1).tolist()
        res["top1_gap"] += (top.values[:, 0] - top.values[:, 1]).tolist()
        head_win += torch.bincount(arg.gather(1, top.indices).flatten(), minlength=h).float()
        # 1. heads that cannot reach the m-th score
        ub_h = qa.norm(dim=-1) * float(Knorm.max()) + bmax                     # [c, h]
        res["head_skip"] += (ub_h < tau[:, None]).float().mean(-1).tolist()
        # the dump's own choice, recomputed
        same = [set(top.indices[i].tolist()) == set(d["ids"][0][int(idx[i])].tolist()) for i in range(idx.numel())]
        res["check_ids_equal"] += same
    t = torch.tensor(res["tau"])
    out.update(tau_median=float(t.median()), tau_min=float(t.min()), tau_max=float(t.max()),
               within_0p01_median=float(torch.tensor(res["within_0p01"]).float().median()),
               within_0p1_median=float(torch.tensor(res["within_0p1"]).float().median()),
               within_1_median=float(torch.tensor(res["within_1"]).float().median()),
               top1_gap_median=float(torch.tensor(res["top1_gap"]).median()),
               head_skip_mean=float(torch.tensor(res["head_skip"]).mean()),
               head_wins=[round(float(x), 4) for x in (head_win / head_win.sum()).tolist()],
               recomputed_choice_equal=float(torch.tensor(res["check_ids_equal"]).float().mean()),
               key_norm_max=float(Knorm.max()), key_norm_median=float(Knorm.median()),
               q_norm_median=float(qa_all.norm(dim=-1).median()))

    # 2. query groups (consecutive queries of the chunk), ball and box bounds, several M
    qg = {}
    wrong = 0
    absK = K.abs()
    for G in (8, 32, 128):
        for kind in ("ball", "box"):
            for M in (2 * m, 8 * m):
                ok, n_q = 0, 0
                for g0 in range(0, min(ch, 2048), G):
                    qa = qa_all[g0:g0 + G]
                    nv = nv_all[g0:g0 + G]
                    if qa.shape[0] < 2:
                        continue
                    qbar = qa.mean(0)                                            # [h, D]
                    base = qbar @ K                                              # [h, n]
                    if kind == "ball":
                        R = (qa - qbar).norm(dim=-1).amax(0)                     # [h]
                        ub = base + R[:, None] * Knorm[None, :]
                    else:
                        r = (qa - qbar).abs().amax(0)                            # [h, D]
                        ub = base + r @ absK
                    ub = ub.amax(0) + bias
                    ub = ub.masked_fill(torch.arange(n, device=dev) >= nv.max(), NEG)
                    if M >= n:
                        ok += qa.shape[0]; n_q += qa.shape[0]
                        continue
                    cand = ub.topk(M + 1)
                    nxt = float(cand.values[-1])
                    ci = cand.indices[:-1]
                    s = full_scores(qa, K[:, ci], bias[ci], torch.full_like(nv, M))
                    s = s.masked_fill(ci[None, :] >= nv[:, None], NEG)
                    tg = s.topk(m, -1)
                    tau_g = tg.values[:, -1]
                    cert = tau_g > nxt
                    ok += int(cert.sum()); n_q += qa.shape[0]
                    # the certificate is a proof; check it against the full scan anyway
                    full = full_scores(qa, K, bias, nv).topk(m, -1).indices
                    got = ci[tg.indices]
                    for i in torch.nonzero(cert).flatten().tolist():
                        if set(got[i].tolist()) != set(full[i].tolist()) and \
                                float(tau_g[i]) > float(full_scores(qa[i:i + 1], K, bias, nv[i:i + 1]).topk(m + 1, -1).values[0, -1]):
                            wrong += 1
                qg[f"G{G}_{kind}_M{M // m}m"] = {"certified": round(ok / max(n_q, 1), 4),
                                                  "product_work": round(1 / G + M / max(n, 1), 4)}
    out["qgroup"] = qg
    out["qgroup_certified_but_wrong"] = wrong      # must be 0 (ties at the m-th place excepted)

    # 3. concept blocks: ball bounds per block of B consecutive concepts, the oracle m-th score
    cb = {}
    for Bk in (16, 64, 256):
        nb = n // Bk
        if nb < 4:
            continue
        Kb = K[:, :nb * Bk].view(D, nb, Bk)
        mu = Kb.mean(-1)                                                         # [D, nb]
        rho = (Kb - mu[:, :, None]).norm(dim=0).amax(-1)                         # [nb]
        bb = bias[:nb * Bk].view(nb, Bk)
        bb = torch.where(torch.isfinite(bb), bb, torch.full_like(bb, -1e30)).amax(-1)
        kept, missed = [], 0
        for a in range(0, sel.numel(), 64):
            idx = sel[a:a + 64]
            qa, nv = qa_all[idx], nv_all[idx]
            s = full_scores(qa, K, bias, nv)
            top = s.topk(m, -1)
            tau = top.values[:, -1]
            ub = (torch.einsum("chd,db->chb", qa, mu) + qa.norm(dim=-1)[..., None] * rho[None, None, :]).amax(1) + bb
            keep = ub >= tau[:, None] - 1e-5 * (tau.abs()[:, None] + 1)
            kept += keep.float().mean(-1).tolist()
            blk_of = (top.indices // Bk).clamp(max=nb - 1)
            inside = top.indices < nb * Bk
            missed += int((~keep.gather(1, blk_of) & inside & (top.values > NEG)).sum())   # must be 0
        cb[f"B{Bk}"] = {"blocks_kept_oracle": round(float(torch.tensor(kept).mean()), 4), "bound_missed": missed}
    out["cblock"] = cb

    # 3b. projection bound: keys mostly in a few directions U_r (top r singular vectors of the key matrix);
    # q·k = (U^T q)·(U^T k) + q⊥·k⊥ <= (U^T q)·(U^T k) + |q⊥| |k⊥|: an r-dim product rules concepts out
    pj = {}
    sv = torch.linalg.svdvals(K)
    out["key_energy_top"] = {r: round(float((sv[:r] ** 2).sum() / (sv ** 2).sum()), 4) for r in (4, 8, 16, 32)}
    U = torch.linalg.svd(K, full_matrices=False)[0]                              # [D, D]
    for r in (8, 16, 32):
        Ur = U[:, :r]
        Kr = Ur.T @ K                                                            # [r, n]
        kperp = (K - Ur @ Kr).norm(dim=0)                                        # [n]
        surv, missed = [], 0
        for a in range(0, sel.numel(), 64):
            idx = sel[a:a + 64]
            qa, nv = qa_all[idx], nv_all[idx]
            s = full_scores(qa, K, bias, nv)
            top = s.topk(m, -1)
            tau = top.values[:, -1]
            qr = qa @ Ur                                                         # [c, h, r]
            qperp = (qa - qr @ Ur.T).norm(dim=-1)                                # [c, h]
            ub = (torch.einsum("chr,rn->chn", qr, Kr) + qperp[..., None] * kperp[None, None, :]).amax(1) + bias
            ub = ub.masked_fill(torch.arange(n, device=dev)[None, :] >= nv[:, None], NEG)
            keep = ub >= tau[:, None] - 1e-5 * (tau.abs()[:, None] + 1)   # float order: a hair of room
            surv += (keep.sum(-1).float() / nv.clamp(min=1).float()).tolist()
            missed += int((~keep.gather(1, top.indices) & (top.values > NEG)).sum())   # must be 0
        pj[f"r{r}"] = {"survivors": round(float(torch.tensor(surv).mean()), 4), "bound_missed": missed,
                       "work": round(r / D + float(torch.tensor(surv).mean()), 4)}
    out["proj"] = pj

    # 4. low precision with the certificate
    lp = {}
    for dt in (torch.float16, torch.bfloat16):
        for P in (2, 4):
            ok, n_q, same = 0, 0, 0
            K16 = K.to(dt)
            a_max = float(Knorm.max())
            for a in range(0, sel.numel(), 64):
                idx = sel[a:a + 64]
                qa, nv = qa_all[idx], nv_all[idx]
                exact = full_scores(qa, K, bias, nv)
                ex_top = exact.topk(m, -1)
                lo = torch.einsum("chd,dn->chn", qa.to(dt), K16).float().amax(1) + bias[None, :]
                lo = lo.masked_fill(torch.arange(n, device=dev)[None, :] >= nv[:, None], NEG)
                pool = lo.topk(min(P * m, n), -1)
                ex_pool = exact.gather(1, pool.indices)
                top = ex_pool.topk(m, -1)
                seen = torch.where(pool.values > NEG, (ex_pool - pool.values).abs(), torch.zeros_like(ex_pool)).amax(-1)
                eps = torch.maximum(2 * seen, 0.01 * a_max * qa.norm(dim=-1).amax(-1)) + 1e-3
                safe = (pool.values[:, -1] == NEG) | (pool.values[:, -1] + eps < top.values[:, -1])
                ok += int(safe.sum()); n_q += idx.numel()
                ids = pool.indices.gather(1, top.indices)
                same += sum(set(ids[i].tolist()) == set(ex_top.indices[i].tolist()) for i in range(idx.numel()))
            lp[f"{str(dt).split('.')[-1]}_pool{P}"] = {"certified": round(ok / n_q, 4), "same_choice": round(same / n_q, 4)}
    out["lowp"] = lp

    # 5. int8 products (the first 64 coordinates; the 65th stays fp32) with the worst-case error bound:
    # q̂ = s_q round(q / s_q) per query-head row, k̂ = s_k round(k / s_k) per concept, s = max|·| / 127, so per term
    # |q k − q̂ k̂| <= |q| s_k / 2 + |k̂| s_q / 2 and per pair eps = s_k/2 · |q_h|_1 + s_q/2 · |k̂_n|_1; the
    # certificate uses the query's largest eps over heads and concepts. Optionally a random orthogonal rotation of
    # the 64 coordinates first (q·k is unchanged; it spreads large coordinates, so the scales shrink).
    i8 = {}
    D0 = 64 if D == 65 else D
    for rot in (False, True):
        R = torch.linalg.qr(torch.randn(D0, D0, device=dev, generator=torch.Generator(device=dev).manual_seed(1)))[0] \
            if rot else torch.eye(D0, device=dev)
        Kr = R.T @ K[:D0]
        sk = Kr.abs().amax(0) / 127                                                     # [n]
        Kq = torch.round(Kr / sk.clamp(min=1e-30)) * sk                                  # k̂
        k1 = Kq.abs().sum(0)                                                             # |k̂|_1 [n]
        for P in (4, 8, 16):
            ok, n_q, same = 0, 0, 0
            for a in range(0, sel.numel(), 64):
                idx = sel[a:a + 64]
                qa, nv = qa_all[idx], nv_all[idx]
                exact = full_scores(qa, K, bias, nv)
                ex_top = exact.topk(m, -1)
                qr = qa[..., :D0] @ R                                                    # [c, h, D0]
                sq = qr.abs().amax(-1, keepdim=True) / 127
                qq = torch.round(qr / sq.clamp(min=1e-30)) * sq
                lo = torch.einsum("chd,dn->chn", qq, Kq)
                if D == 65:
                    lo = lo + qa[..., 64:65] * K[64][None, None, :]
                lo = lo.amax(1) + bias[None, :]
                lo = lo.masked_fill(torch.arange(n, device=dev)[None, :] >= nv[:, None], NEG)
                eps = (float(sk.max()) / 2 * qr.abs().sum(-1) + sq[..., 0] / 2 * float(k1.max())).amax(-1)  # [c]
                pool = lo.topk(min(P * m, n), -1)
                ex_pool = exact.gather(1, pool.indices)
                top = ex_pool.topk(m, -1)
                safe = (pool.values[:, -1] == NEG) | (pool.values[:, -1] + 2 * eps + 1e-4 < top.values[:, -1])
                ok += int(safe.sum()); n_q += idx.numel()
                ids = pool.indices.gather(1, top.indices)
                same += sum(set(ids[i].tolist()) == set(ex_top.indices[i].tolist()) for i in range(idx.numel()))
                if P == 4:
                    i8.setdefault(f"eps_median_rot{int(rot)}", []).append(float(eps.median()))
            i8[f"rot{int(rot)}_pool{P}"] = {"certified": round(ok / n_q, 4), "same_choice": round(same / n_q, 4)}
    for k_ in [k_ for k_ in i8 if k_.startswith("eps_median")]:
        i8[k_] = round(sum(i8[k_]) / len(i8[k_]), 4)
    out["int8"] = i8
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump_dir", type=Path)
    ap.add_argument("--out", required=True)
    ap.add_argument("--queries", type=int, default=512, help="queries sampled per call")
    ap.add_argument("--max_calls", type=int, default=8)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = sorted(a.dump_dir.glob("dump_*.pt"))[: a.max_calls]
    rows = []
    for f in files:
        d = torch.load(f, weights_only=True)
        t0 = time.time()
        r = {"file": f.name, **analyse(d, dev, a.queries, int(d["m_top"])), "seconds": None}
        r["seconds"] = round(time.time() - t0, 1)
        print(json.dumps(r), flush=True)
        rows.append(r)
    Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
