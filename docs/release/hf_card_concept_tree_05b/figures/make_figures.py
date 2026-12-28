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


if __name__ == "__main__":
    far_read()
    radar()
    long_docs()
    data_efficiency()
