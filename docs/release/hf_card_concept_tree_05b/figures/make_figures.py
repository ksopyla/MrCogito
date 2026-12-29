"""Figures for the concept-tree-490m-126.9bt model card, drawn from the result files next to the card.

    python figures/make_figures.py          (from the card's folder)

This model is green (#008a17, the palette's sixth categorical slot; no 150M Meridian21 card uses it).
concept-tree-140m-66.1bt keeps its violet (#6a4fc4) and is drawn dashed: a model of the same line on other data,
not a control. Green and violet pass the dataviz validator on the light surface (normal-vision ΔE 34, colour-blind
ΔE 27, contrast ≥ 3:1); every model from outside our line is grey, told apart by marker, line style and a direct label.

far_read.png   the planted number's digits right against the text's length, 512k to 10M tokens
               (far_read/far_rows.json, written by far_read/summarise.py).
radar.png      this model, Qwen3-0.6B-Base and Qwen3.5-0.8B-Base on six standard benchmarks, each axis as a share of
               the best of the three (rim = best, centre = zero; WikiText, lower is better: best ÷ score).
long_docs.png  bits per byte on the last pages of 55 held-out 64k-token documents against the context given.
data_eff.png   GSM8K and the mean of the seven 0-shot tasks against training tokens (log scale), every model whose
               card states its training tokens.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ER, LC, FR, REF, OUT = (ROOT / "eval_results", ROOT / "long_context", ROOT / "far_read", ROOT / "references",
                        ROOT / "figures")
sys.dont_write_bytecode = True  # no __pycache__ next to the published files
sys.path.insert(0, str(LC))
from summarise_compare import load as load_long, pooled  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
GREEN, VIOLET = "#008a17", "#6a4fc4"
THIS = "concept-tree-490m-126.9bt (this model)"
CT66 = "concept-tree-140m-66.1bt"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def spread(ys: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Label positions for values sorted ascending: at least `gap` apart, inside [lo, hi]."""
    pos = list(ys)
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    if pos and pos[-1] > hi:
        pos[-1] = hi
        for i in range(len(pos) - 2, -1, -1):
            pos[i] = min(pos[i], pos[i + 1] - gap)
    if pos and pos[0] < lo:
        shift = lo - pos[0]
        pos = [p + shift for p in pos]
    return pos


def clean_axes(ax):
    ax.grid(color=GRID, linewidth=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


# ------------------------------------------------------------------------------------------- planted numbers, far read
FAR_STYLE = {  # series of far_read/far_rows.json: (colour, line style, width, marker, chart label)
    "this_model": (GREEN, "-", 2.6, "D", "this model (carry built in)"),
    "ct66_carry": (VIOLET, (0, (5, 2)), 1.8, "D", f"{CT66},\ncarry switched on"),
    "qwen35_08b": (INK2, "-", 1.5, "s", "Qwen3.5-0.8B-Base, its last 262k"),
    "olmicro810_scaled": (INK2, (0, (1, 1.5)), 1.5, "o", "Olmicro-810M, whole text,\nwith a test-time length scale"),
    "qwen3_06b": (MUTED, "-", 1.4, "^", "Qwen3-0.6B-Base, its last 32k"),
}


def far_read() -> None:
    f = FR / "far_rows.json"
    if not f.exists():
        print("skip far_read: no far_rows.json (run far_read/summarise.py)", file=sys.stderr)
        return
    rows = json.load(open(f))
    xmax = max(r["length"] for r in rows)
    fig, ax = plt.subplots(figsize=(10.4, 5.0))
    ends = []
    for s, (col, ls, w, mk, label) in FAR_STYLE.items():
        pts = sorted((r["length"], 100 * r["right"] / r["of"]) for r in rows if r["series"] == s)
        if not pts:
            continue
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        mine = s == "this_model"
        ax.plot(xs, ys, color=col, linestyle=ls, linewidth=w, marker=mk, markersize=8 if mine else 6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=5 if mine else 3)
        ends.append((xs[-1], ys[-1], f"{label}   {ys[-1]:.0f} %", mine, col in (GREEN, VIOLET)))
    order = sorted(range(len(ends)), key=lambda i: ends[i][1])
    pos = spread([ends[i][1] for i in order], 9.0, -2, 104)
    for i, yy in zip(order, pos):
        x, y, txt, mine, ours = ends[i]
        ax.annotate(txt, xy=(x, y), xytext=(xmax * 1.45, yy), va="center", fontsize=8.5,
                    color=INK if ours else INK2, fontweight="bold" if mine else "normal", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=GRID, linewidth=0.8, shrinkB=3, relpos=(0, 0.5)))
    ax.axhline(10, color=MUTED, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
    ax.annotate("guessing a digit: 10 %", xy=(xmax, 10), xytext=(0, -11), textcoords="offset points", ha="right",
                fontsize=7.5, color=MUTED)
    Ls = [L for L in (524288, 1048576, 2097152, 4194304, 10485760) if L <= xmax]
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ls)
    ax.set_xticklabels([f"{L // 1048576}M" if L >= 1048576 else f"{L // 1024}k" for L in Ls])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(430000, xmax * 1.25)
    ax.set_ylim(-3, 104)
    ax.set_ylabel("digits of the planted number right, % ↑")
    ax.set_xlabel("length of the text, tokens (log scale); both concept-tree models trained on rows of at most 256k")
    clean_axes(ax)
    fig.text(0.01, 0.01, "One 7-digit number hidden in held-out books, papers and reports, asked at the end; each digit "
             "given the right ones before it. 8 texts per length (4 at 10M),\nno filler repeated. The concept-tree "
             "models read window by window with the length scale on (a test-time change); this model's carry is in "
             "its config,\nconcept-tree-140m-66.1bt's is a second test-time switch. The Qwen models read their last "
             "window; Olmicro-810M reads the whole text.", fontsize=7.5, color=MUTED)
    fig.subplots_adjust(left=0.08, right=0.66, top=0.96, bottom=0.2)
    fig.savefig(OUT / "far_read.png", dpi=160)
    plt.close(fig)
    print("wrote far_read.png")


# ------------------------------------------------------------------------------------------------------------- radar
NORM = {"arc_challenge", "arc_easy", "hellaswag", "piqa", "sciq"}  # length-normalised accuracy (acc_norm)
RADAR = [dict(name=THIS, short="this model", board="this_model_board", core7="this_model_core7", color=GREEN),
         dict(name="Qwen3-0.6B-Base", short="Qwen3-0.6B", board="ref_qwen3_06b_board", core7="ref_qwen3_06b_core7",
              color=INK2, ls=(0, (5, 2))),
         dict(name="Qwen3.5-0.8B-Base", short="Qwen3.5-0.8B", board="ref_qwen35_08b_board",
              core7="ref_qwen35_08b_core7", color=MUTED, ls=(0, (1, 1.5)))]
AXES = {"Grammar\n(BLiMP)": True, "Science quiz\n(ARC-Easy)": True, "Hard science quiz\n(ARC-Challenge)": True,
        "Science with a passage\n(SciQ)": True, "Sensible continuation\n(HellaSwag)": True,
        "Wikipedia text\n(WikiText-2)": False}  # higher is better?
UNITS = {a: "{:.1f} %" for a in AXES}
UNITS["Wikipedia text\n(WikiText-2)"] = "{:.3f} bits/byte"


def measures(m: dict) -> dict | None:
    fb, fc = ER / f"{m['board']}.json", ER / f"{m['core7']}.json"
    if not (fb.exists() and fc.exists()):
        print(f"skip {m['name']}: missing results", file=sys.stderr)
        return None
    b, c = json.load(open(fb))["tiny_ml_board"], json.load(open(fc))["results"]
    acc = lambda t: 100 * c[t]["acc_norm,none" if t in NORM else "acc,none"]
    return {"Grammar\n(BLiMP)": b["blimp"], "Science quiz\n(ARC-Easy)": acc("arc_easy"),
            "Hard science quiz\n(ARC-Challenge)": acc("arc_challenge"), "Science with a passage\n(SciQ)": acc("sciq"),
            "Sensible continuation\n(HellaSwag)": acc("hellaswag"),
            "Wikipedia text\n(WikiText-2)": math.log2(b["wiki"])}


def radar() -> None:
    vals = [(m, measures(m)) for m in RADAR]
    vals = [(m, v) for m, v in vals if v]
    if len(vals) < 2:
        print("skip radar: missing results", file=sys.stderr)
        return
    axes = list(AXES)
    best = {a: (max if AXES[a] else min)(v[a] for _, v in vals) for a in axes}
    norm = lambda a, x: x / best[a] if AXES[a] else best[a] / x
    ang = np.linspace(0, 2 * np.pi, len(axes), endpoint=False)
    fig = plt.figure(figsize=(8.6, 8.4))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetalim(0, 2 * np.pi)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels([])
    ax.grid(color=GRID, linewidth=0.8)
    ax.spines["polar"].set_color(GRID)
    ax.set_xticks(ang)
    ax.set_xticklabels([])
    for a, t in zip(axes, ang):  # axis name outside the rim, each model's raw value next to it
        disp = np.pi / 2 - t
        c, sn = math.cos(disp), math.sin(disp)
        ha = "center" if abs(c) < 0.2 else ("left" if c > 0 else "right")
        vals_txt = "\n".join(f"{m['short']}  {UNITS[a].format(v[a])}" for m, v in vals)
        kw = dict(xy=(t, 1.04), textcoords="offset points", ha=ha, annotation_clip=False)
        if sn > 0.8:
            ax.annotate(vals_txt, xytext=(0, 4), va="bottom", fontsize=7.5, color=INK2, **kw)
            ax.annotate(a, xytext=(0, 42), va="bottom", fontsize=10, color=INK, fontweight="bold", **kw)
        elif sn < -0.8:
            ax.annotate(a, xytext=(0, -4), va="top", fontsize=10, color=INK, fontweight="bold", **kw)
            ax.annotate(vals_txt, xytext=(0, -34), va="top", fontsize=7.5, color=INK2, **kw)
        else:
            dx = 6 if c > 0 else -6
            ax.annotate(a, xytext=(dx, 2), va="bottom", fontsize=10, color=INK, fontweight="bold", **kw)
            ax.annotate(vals_txt, xytext=(dx, -4), va="top", fontsize=7.5, color=INK2, **kw)
    for m, v in reversed(vals):  # ours drawn last, on top
        r = [norm(a, v[a]) for a in axes]
        ours = m is vals[0][0]
        ax.fill(np.append(ang, ang[0]), r + r[:1], color=m["color"], alpha=0.16 if ours else 0.06, zorder=2)
        ax.plot(np.append(ang, ang[0]), r + r[:1], color=m["color"], linewidth=2.4 if ours else 1.8, zorder=3,
                linestyle=m.get("ls", "-"))
        ax.scatter(ang, r, s=34, color=m["color"], edgecolor=SURFACE, linewidth=2, zorder=4)
    handles = [plt.Line2D([], [], color=m["color"], linewidth=2.4, marker="o", markersize=6, linestyle=m.get("ls", "-"),
                          label=m["name"]) for m, _ in vals]
    fig.legend(handles=handles, loc="upper center", ncol=1, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5, 0.012, "Further out is better on every axis: each score as a share of the best of the three "
             "(rim = best, centre = zero;\nfor WikiText, lower is better, so best ÷ score). Accuracy in %, 0-shot "
             "(ARC, SciQ, HellaSwag length-normalised);\nWikiText in bits per byte. Same harness for all three, bf16.",
             ha="center", fontsize=8, color=MUTED)
    fig.subplots_adjust(top=0.79, bottom=0.2, left=0.22, right=0.78)
    fig.savefig(OUT / "radar.png", dpi=160)
    plt.close(fig)
    print("wrote radar.png")


# ----------------------------------------------------------------------------------------------------- long documents
LONG = [("compare_ours.json", THIS, "", "", GREEN),
        ("compare_concept_tree_66.1bt.json", CT66, "", "", VIOLET),  # the Hub ids already name size and budget
        ("compare_smollm2.json", "SmolLM2-135M", "135M", "≈2T", None),
        ("compare_gemma.json", "Gemma 3 270M", "268M", "6T", None),
        ("compare_granite.json", "Granite 4.0 350M", "352M", "≈15T", None),
        ("compare_lfm25.json", "LFM2.5-350M", "354M", "28T", None),
        ("compare_qwen3_06b.json", "Qwen3-0.6B-Base", "596M", "36T", None),
        ("compare_qwen35_08b.json", "Qwen3.5-0.8B-Base", "752M", "", None)]  # its card states no token count


def long_docs() -> None:
    fig, ax = plt.subplots(figsize=(10.4, 5.1))
    end_labels, all_y = [], []
    for fname, label, params, tok, col in LONG:
        f = LC / fname
        if not f.exists():
            print(f"skip {label}: no {fname}", file=sys.stderr)
            continue
        r, keys, by = load_long(str(f))
        docs = sorted(by)
        nb = np.array([d[1] for d in docs], dtype=float)
        xs, ys = [], []
        for k in keys:  # each budget the model reads whole; the first budget it needs windows for is its limit
            win = all(by[d]["windowed"][k] for d in docs)
            xs.append(min(int(k), int(r["max_len"])) if win else int(k))
            ys.append(pooled(np.array([by[d]["cut"][k] for d in docs]), nb))
            if win:
                break
        hi = col is not None
        all_y += ys
        ax.plot(xs, ys, color=col or MUTED, linewidth=2.6 if hi else 1.4, marker="o", markersize=6 if hi else 4,
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4 if hi else 3,
                linestyle=(0, (5, 2)) if col == VIOLET else "-")
        tag = (f" · {params}" + (f" · {tok} tokens" if tok else "")) if params else ""
        end_labels.append((xs[-1], ys[-1], f"{label}{tag}   {ys[-1]:.3f}", hi))
    end_labels.sort(key=lambda e: e[1])
    pos = spread([e[1] for e in end_labels], 0.0125, -1, 9)
    for (x, y, txt, hi), yy in zip(end_labels, pos):  # direct labels in one column right of the plot
        ax.annotate(txt, xy=(x, y), xytext=(61439 * 1.3, yy), va="center", fontsize=8.5, color=INK if hi else INK2,
                    fontweight="bold" if txt.startswith(THIS) else "normal", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=GRID, linewidth=0.8, shrinkB=3, relpos=(0, 0.5)))
    ax.set_xscale("log", base=2)
    ax.set_xticks([1024, 4096, 16384, 28672, 61439])
    ax.set_xticklabels(["1k", "4k", "16k", "28k", "61k\n(whole span)"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(800, 61439 * 1.05)
    ax.set_ylim(max(all_y) + 0.008, min(all_y) - 0.008)  # inverted: up is better
    ax.set_ylabel("bits per byte on the last pages (lower is better)")
    ax.set_xlabel("context before the last pages, in tokens (log scale)")
    clean_axes(ax)
    fig.text(0.01, 0.01, "Up is better. 55 held-out documents (books, papers, government and parliament text), "
             "the same characters for every model. A line ends at the most\ncontext the model can take; models "
             "that cannot take a budget are scored with sliding windows there. For scale: gzip needs 2.49 bits per "
             "byte on\nthe same pages, xz 1.97, plain text 8.", fontsize=7.5, color=MUTED)
    fig.subplots_adjust(left=0.08, right=0.55, top=0.95, bottom=0.22)
    fig.savefig(OUT / "long_docs.png", dpi=160)
    plt.close(fig)
    print("wrote long_docs.png")


# --------------------------------------------------------------------------------------------- score against tokens
# (name, training tokens as each card states them, parameters, GSM8K source, core-7 source); None = not measured
TOKENS = [(THIS, 126.85e9, "490M"), (CT66, 66.1e9, "142M"), ("SmolLM2-360M", 4e12, "362M"),
          ("Olmicro-450M", 954e9, "454M"), ("Qwen2.5-0.5B", 18e12, "494M"), ("Qwen3-0.6B-Base", 36e12, "596M"),
          ("Olmicro-810M", 1.62e12, "810M"), ("SmolLM3-3B", 11.2e12, "3.1B")]
GSM_KEYS = {THIS: ("tier", "concept-tree-490m-126.9bt"), CT66: ("cmp", "concept-tree-140m-66.1bt"),
            "SmolLM2-360M": ("store", "smollm2-360m"), "Olmicro-450M": ("store", "olmicro-450m"),
            "Qwen2.5-0.5B": ("store", "qwen2.5-0.5b"), "Qwen3-0.6B-Base": ("cmp", "qwen3-0.6b-base"),
            "Olmicro-810M": ("store", "olmicro-810m"), "SmolLM3-3B": ("store", "smollm3-3b")}
CORE7_FILES = {THIS: ER / "this_model_core7.json", CT66: ER / "ct66_core7.json",
               "Olmicro-450M": REF / "core7/olmicro-450m_core7.json", "Qwen2.5-0.5B": REF / "core7/qwen2.5-0.5b_core7.json",
               "Qwen3-0.6B-Base": ER / "ref_qwen3_06b_core7.json", "Olmicro-810M": REF / "core7/olmicro-810m_core7.json",
               "SmolLM3-3B": REF / "core7/smollm3-3b_core7.json", "SmolLM2-360M": REF / "core7/smollm2-360m_core7.json"}
CORE7 = ["arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "sciq", "winogrande"]


def gsm8k_scores() -> dict[str, float]:
    src = {"tier": ER / "tier/store_rows.csv", "store": REF / "store.csv", "cmp": REF / "comparison_tier_rows.csv"}
    rows = {k: list(csv.DictReader(open(f))) for k, f in src.items() if f.exists()}
    out = {}
    for name, (where, key) in GSM_KEYS.items():
        for r in rows.get(where, []):
            if r["model"] == key and r["task"] == "gsm8k" and r["shots"] == "8":
                out[name] = float(r["value"])
    return out


def core7_mean(f: Path) -> float | None:
    if not f.exists():
        return None
    r = json.load(open(f))["results"]
    return float(np.mean([100 * r[t]["acc_norm,none" if t in NORM else "acc,none"] for t in CORE7]))


def data_efficiency() -> None:
    gsm = gsm8k_scores()
    c7 = {n: core7_mean(f) for n, f in CORE7_FILES.items()}
    panels = [("GSM8K, 8-shot, % ↑", gsm, 0, "guessing ≈ 0"),
              ("Mean of 7 standard 0-shot tasks, % ↑", {n: v for n, v in c7.items() if v is not None}, 28.6,
               "guessing 28.6")]
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.6))
    for ax, (title, vals, guess, gtxt) in zip(axs, panels):
        pts = [(n, t, p, vals[n]) for n, t, p in TOKENS if n in vals]
        for n, t, p, v in pts:
            col = GREEN if n == THIS else VIOLET if n == CT66 else MUTED
            ax.scatter([t], [v], s=110 if n == THIS else 60, color=col, edgecolor=SURFACE, linewidth=2,
                       zorder=5 if n == THIS else 4, marker="D" if col != MUTED else "o")
        # direct labels: ours to the right; the rest above or below their point, nudged apart where they crowd
        first = ax is axs[0]
        for n, t, p, v in pts:
            if n == THIS and not first:  # right panel: above the point, clear of Olmicro-450M's label
                off, ha = (0, 13), "center"
            elif n in (THIS, CT66):
                off, ha = (9, -3), "left"
            else:
                dy = {"Olmicro-810M": 9, "Qwen2.5-0.5B": -12, "SmolLM2-360M": 8 if first else -12,
                      "Olmicro-450M": -12}.get(n, 8)
                off, ha = (0, dy), "center"
            ax.annotate(f"{n} · {p}" if n != THIS else f"this model · {p}", xy=(t, v), xytext=off,
                        textcoords="offset points", ha=ha, va="center", fontsize=8,
                        color=INK if n in (THIS, CT66) else INK2, fontweight="bold" if n == THIS else "normal")
        ax.axhline(guess, color=MUTED, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
        ax.annotate(gtxt, xy=(1e14, guess), xytext=(-2, 3), textcoords="offset points", ha="right", fontsize=7.5,
                    color=MUTED)
        ax.set_xscale("log")
        ax.set_xlim(4e10, 1e14)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda x, _: f"{x / 1e12:g}T" if x >= 1e12 else f"{x / 1e9:g}B"))
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("training tokens as each card states them (log scale)")
        lo = min(v for *_, v in pts)
        hi = max(v for *_, v in pts)
        ax.set_ylim(min(guess, lo) - 4, hi + 6)
        clean_axes(ax)
    fig.text(0.01, 0.01, "Up and to the left is more score per token. Same harness for every model (lm-eval 0.4.11, "
             "bf16, our runs). Qwen3.5-0.8B-Base is left out: its card states no token count.\nThe mean uses "
             "length-normalised accuracy for ARC, HellaSwag, PIQA and SciQ. Data and architecture are not separated here.", fontsize=7.5, color=MUTED)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.2, wspace=0.18)
    fig.savefig(OUT / "data_eff.png", dpi=160)
    plt.close(fig)
    print("wrote data_eff.png")


# ------------------------------------------------------------------------------------- how the tree reads (diagram)
LIGHT_GREEN = "#e3f1e5"


def how_it_reads() -> None:
    """A schematic, not data: 32 blocks of the past, 4 summaries above them, one summary of all at the top."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(11.2, 4.9))
    ax.set_xlim(0, 112)
    ax.set_ylim(0, 49)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, lw=1.2, z=2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc=fc, ec=ec, lw=lw,
                                    zorder=z))

    def link(x0, y0, x1, y1, col, lw):
        ax.plot([x0, x1], [y0, y1], color=col, linewidth=lw, zorder=1, solid_capstyle="round")

    n, x0, w, gap, yb, hb = 32, 14.0, 2.2, 0.35, 5.0, 4.2  # the blocks of the past
    bx = [x0 + i * (w + gap) for i in range(n)]
    chosen_chapter, chosen_block = 1, 13
    # level 2: one summary of the whole past; level 1: four summaries of 8 blocks each
    root = (x0 + (bx[-1] + w - x0) / 2, 38.5)
    chap = [((bx[8 * c] + bx[8 * c + 7] + w) / 2, 22.5) for c in range(4)]
    for c, (cx, cy) in enumerate(chap):
        on = c == chosen_chapter
        link(root[0], root[1], cx, cy + 3.2, GREEN if on else GRID, 2.4 if on else 1.0)
        for i in range(8 * c, 8 * c + 8):
            hit = on and i == chosen_block
            link(cx, cy, bx[i] + w / 2, yb + hb, GREEN if hit else GRID, 2.4 if hit else 0.7)
    box(root[0] - 9, root[1], 18, 4.6, LIGHT_GREEN, GREEN, 1.8)
    ax.text(root[0], root[1] + 2.3, "summary of everything", ha="center", va="center", fontsize=8.5, color=INK)
    for c, (cx, cy) in enumerate(chap):
        on = c == chosen_chapter
        box(cx - 5.5, cy, 11, 3.6, LIGHT_GREEN if on else SURFACE, GREEN if on else MUTED, 1.8 if on else 1.0)
        ax.text(cx, cy + 1.8, "followed" if on else "one summary", ha="center", va="center", fontsize=8,
                color=INK if on else INK2, fontweight="bold" if on else "normal")
    for i, x in enumerate(bx):
        hit = i == chosen_block
        local = i == n - 1
        box(x, yb, w, hb, LIGHT_GREEN if (hit or local) else "#f1f0ec", GREEN if (hit or local) else GRID,
            1.6 if (hit or local) else 0.8)
        if hit:  # three earlier words opened word for word
            for k, yy in enumerate((yb + 0.9, yb + 2.1, yb + 3.3)):
                ax.plot([x + 0.5, x + w - 0.5], [yy, yy], color=GREEN if k != 1 else MUTED, linewidth=2.2,
                        solid_capstyle="round", zorder=3)
    # the word being written
    nx = bx[-1] + w + 3.2
    box(nx, yb, 5.6, hb, GREEN, GREEN, 1.6)
    ax.text(nx + 2.8, yb + hb / 2, "next\nword", ha="center", va="center", fontsize=8, color="white",
            fontweight="bold")
    # left-hand level labels
    for y, t in ((root[1] + 2.3, "whole past"), (chap[0][1] + 1.8, "every 4k tokens"),
                 (yb + hb / 2, "512-token blocks")):
        ax.text(x0 - 1.5, y, t, ha="right", va="center", fontsize=8.5, color=INK2)
    # numbered steps, plain words
    steps = [((root[0] + 9.8, root[1] + 2.3), "1  start at the top", "left"),
             (((root[0] + chap[1][0]) / 2 - 1.5, 31.5), "2  follow only the branches that match", "right"),
             ((bx[chosen_block] + w / 2, yb - 1.4), "3  open the best-matching earlier words, word for word", "center"),
             ((chap[3][0] + 6, chap[3][1] + 5.6), "4  every other branch: one summary each", "right"),
             ((bx[-1] + w, yb - 1.4), "5  the last lines in full", "right")]
    for (x, y, *_), (txt, ha) in zip([s[0] for s in steps], [(s[1], s[2]) for s in steps]):
        ax.text(x, y, txt, ha=ha, va="top" if txt[0] in "35" else "center", fontsize=9, color=INK)
    ax.text(0.5, 47.5, "How the model reads a long text: a book with a table of contents", fontsize=11.5, color=INK,
            fontweight="bold", va="top")
    ax.text(0.5, 44.6, "For every new word it opens only the parts that matter, so the cost per word grows slowly with "
            "the text, and every earlier word stays readable.", fontsize=9, color=INK2, va="top")
    ax.text(0.5, 0.2, "Schematic: the real tree has more levels (4k, 32k and 256k tokens), files each 512-token block "
            "into 64 groups of similar words, and opens up to 512 earlier tokens per word. The tree has no weights of "
            "its own.", fontsize=7.5, color=MUTED)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(OUT / "how_it_reads.png", dpi=160)
    plt.close(fig)
    print("wrote how_it_reads.png")


# ------------------------------------------------------------------------------------------- reading time and memory
# (file in references/speed, chart label, this model?) — this model: the released weights, 2026-12-29
SPEED = [("concept_tree_490m_final.jsonl", "this model", True),
         ("olmicro_450m.jsonl", "Olmicro-450M", False), ("gemma3_1b.jsonl", "Gemma 3 1B", False),
         ("olmicro_810m.jsonl", "Olmicro-810M", False), ("qwen35_08b.jsonl", "Qwen3.5-0.8B-Base", False),
         ("qwen25_05b.jsonl", "Qwen2.5-0.5B", False), ("qwen3_06b.jsonl", "Qwen3-0.6B-Base", False),
         ("smollm3_3b.jsonl", "SmolLM3-3B", False)]


def speed_rows() -> dict[str, dict[int, dict]]:
    out = {}
    for fname, label, _ in SPEED:
        f = REF / "speed" / fname
        rows = {}
        for line in open(f):
            r = json.loads(line)
            if "length" in r and "error" not in r:
                rows[int(r["length"])] = {"read_s": r.get("read_s", r.get("prefill_s")),
                                          "gb": r.get("cache_gb_needed", r.get("cache_gb"))}
            elif "error" in r and r.get("max_model_len"):  # did not fit: what the cache would need
                rows[int(r["max_model_len"]) // 1024 * 1024] = {"read_s": None, "gb": r["cache_gb_needed"]}
        out[label] = rows
    return out


def need_at(rows: dict[int, dict], L: int) -> tuple[float, bool]:
    """Cache GB at length L: measured if a row has it, else scaled from the longest measured row (computed)."""
    if L in rows and rows[L]["gb"]:
        return rows[L]["gb"], rows[L]["read_s"] is None
    k = max(x for x, v in rows.items() if v["read_s"])
    return rows[k]["gb"] * L / k, True


def speed() -> None:
    data = speed_rows()
    L, LM = 2097152, 8388608  # read time at 2M (every reference timed there); memory to 8M
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.6), gridspec_kw={"width_ratios": [1.05, 1]})
    # left: time to read a 2M-token text once
    ax = axs[0]
    bars = []
    for _, label, mine in SPEED:
        r = data[label].get(L)
        bars.append((label, r["read_s"] if r else None, mine))
    bars.sort(key=lambda b: (b[1] is None, b[1] or 0))
    ys = list(range(len(bars)))[::-1]
    xmax = max(b[1] for b in bars if b[1])
    for y, (label, t, mine) in zip(ys, bars):
        if t:
            ax.barh(y, t, height=0.62, color=GREEN if mine else "#b9b8b1", zorder=3)
            ax.text(t + xmax * 0.015, y, f"{t:,.0f} s  (≈{max(1, round(t / 60))} min)", va="center", fontsize=8.5, color=INK if mine else INK2,
                    fontweight="bold" if mine else "normal")
        else:
            gb, _ = need_at(data[label], L)
            ax.text(xmax * 0.015, y, f"does not fit on the card: its cache would need {gb:,.0f} GB", va="center",
                    fontsize=8.5, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels([b[0] for b in bars], fontsize=9)
    for tl, b in zip(ax.get_yticklabels(), bars):
        if b[2]:
            tl.set_fontweight("bold")
            tl.set_color(INK)
    ax.set_ylim(-0.6, len(bars) - 0.4)
    ax.set_xlim(0, xmax * 1.32)
    ax.set_title("Time to read a 2M-token text once, seconds ↓", fontsize=10, color=INK, loc="left")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.grid(axis="y", visible=False)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    # right: memory to keep the text, by length; models with one measured length extended to 2M, dashed (computed)
    ax = axs[1]
    ends = {}
    for _, label, mine in SPEED:
        rows = data[label]
        pts = sorted((k, v["gb"]) for k, v in rows.items() if v["gb"] and v["read_s"] and k >= 262144)
        col, lw = (GREEN, 2.6) if mine else ("#b9b8b1", 1.3)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, linewidth=lw, marker="o",
                markersize=7 if mine else 4, markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=5 if mine else 3)
        end, computed = need_at(rows, LM)
        if pts[-1][0] < LM:
            ax.plot([pts[-1][0], LM], [pts[-1][1], end], color=col, linewidth=lw, linestyle=(0, (3, 2)), zorder=2)
        key = round(end)
        ends.setdefault(key, []).append((label, mine, computed, end))
    for gb, t in ((24, "24 GB gaming card"), (48, "48 GB card")):
        ax.axhline(gb, color=MUTED, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
        ax.text(1.4e6, gb * 1.06, t, fontsize=7.5, color=MUTED, ha="center", va="bottom")
    groups = sorted(ends.values(), key=lambda g: g[0][3])
    pos = spread([math.log10(g[0][3]) for g in groups], 0.17, -1, 3.1)
    for g, yy in zip(groups, pos):
        names = ", ".join(x[0] for x in g)
        sep = "  "
        if len(g) > 2:
            names, sep = ", ".join(x[0] for x in g[:2]) + ",\n" + ", ".join(x[0] for x in g[2:]), "\n"
        mine = g[0][1]
        txt = f"{names}{sep}{g[0][3]:,.1f} GB" if mine else f"{names}{sep}{g[0][3]:,.0f} GB" + (" (computed)" if g[0][2] else "")
        ax.annotate(txt, xy=(LM, g[0][3]), xytext=(LM * 1.25, 10 ** yy), va="center", fontsize=8,
                    color=INK if mine else INK2, fontweight="bold" if mine else "normal", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=GRID, linewidth=0.8, shrinkB=2, relpos=(0, 0.5)))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([262144, 524288, 1048576, 2097152, 4194304, 8388608])
    ax.set_xticklabels(["256k", "512k", "1M", "2M", "4M", "8M"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(240000, LM * 1.12)
    ax.set_title("Memory to keep the text, GB ↓ (log scales)", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("length of the text, tokens")
    clean_axes(ax)
    fig.text(0.01, 0.01, "One 48 GB NVIDIA L40S; this model's released weights measured 2026-12-29, the references "
             "2026-12-25 and 12-29. The other models read with positions extended past their training window:\nspeed only, "
             "they do not find facts there. Memory: the cache that holds the text, measured to 8M for this model, "
             "to 4M for Gemma 3 1B and to 2M for the others; dashed = the cache a\nmodel would need, from its own measured cache "
             "per token (at 4M Qwen2.5-0.5B and Qwen3.5-0.8B-Base need 48 GB and did not fit). Raw rows in references/speed/.",
             fontsize=7.5, color=MUTED)
    fig.subplots_adjust(left=0.13, right=0.78, top=0.92, bottom=0.22, wspace=0.32)
    fig.savefig(OUT / "speed.png", dpi=160)
    plt.close(fig)
    print("wrote speed.png")


# ------------------------------------------------------------------------------------- how far back each model reads
# (label, native context, longest context its model card claims with an extension, source) — from each model's
# config.json and model card, 2026-12-29; this model: the longest text it was tested on (far_read/far_rows.json)
REACH = [("SmolLM2-360M", 8192, None, "8k"), ("Qwen3-0.6B-Base", 32768, None, "32k"),
         ("Qwen2.5-0.5B", 32768, None, "32k"), ("Gemma 3 1B", 32768, None, "32k"),
         ("Olmicro-810M", 65536, None, "64k"), ("SmolLM3-3B", 65536, 131072, "64k native, 128k with YaRN"),
         ("Qwen3.5-0.8B-Base", 262144, 1010000, "262k native, 1.01M with an extension")]


def reach() -> None:
    rows = json.load(open(FR / "far_rows.json"))
    mine = [r for r in rows if r["series"] == "this_model"]
    far = max(mine, key=lambda r: r["length"])
    fig, ax = plt.subplots(figsize=(10.4, 4.3))
    items = [(n, a, b, t, False) for n, a, b, t in REACH] + [("this model", far["length"], None, "10M", True)]
    ys = list(range(len(items)))
    for y, (name, native, ext, label, me) in zip(ys, items):
        if ext:
            ax.barh(y, ext, height=0.6, color=SURFACE, edgecolor="#9c9b95", linewidth=1.0, hatch="////", zorder=2)
        ax.barh(y, native, height=0.6, color=GREEN if me else "#b9b8b1", zorder=3)
        end = ext or native
        if me:
            txt = (f"{label} tokens: finds a planted 7-digit number ({far['right']} of {far['of']} "
                   f"digits right), one GPU")
            ax.text(native * 0.985, y, txt, ha="right", va="center", fontsize=9, color="white", fontweight="bold",
                    zorder=4)
        else:
            ax.text(end + 60000, y, label, va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels([i[0] for i in items], fontsize=9.5)
    tl = ax.get_yticklabels()[-1]
    tl.set_fontweight("bold")
    tl.set_color(INK)
    ax.set_xlim(0, far["length"] * 1.01)
    ticks = [0, 2 * 1048576, 4 * 1048576, 6 * 1048576, 8 * 1048576, 10 * 1048576]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0"] + [f"{t // 1048576}M" for t in ticks[1:]])
    ax.set_xlabel("tokens of text (linear scale); 10M tokens ≈ 40 MB of plain text, about 75 novels")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.grid(axis="y", visible=False)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("How much text each model can take: this model and the small open models we compared", fontsize=11, color=INK, loc="left")
    fig.text(0.01, 0.01, "Grey: the context in each model's config; hatched: the longest its model card claims with "
             "a position extension (YaRN). Green: the longest text this model\nwas tested on (4 texts); "
             "it trained on texts of at most 256k tokens. Tokens to text: ≈4 bytes per token on held-out books, a "
             "90,000-word novel ≈0.55 MB.", fontsize=7.5, color=MUTED)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.91, bottom=0.2)
    fig.savefig(OUT / "reach.png", dpi=160)
    plt.close(fig)
    print("wrote reach.png")


if __name__ == "__main__":
    reach()
    how_it_reads()
    speed()
    far_read()
    radar()
    long_docs()
    data_efficiency()
