"""Figures for the 48 x 36 in poster, drawn at their printed size so font sizes are true points.

Writes SVG (for the poster) and PNG (for previews) to --out:
    poster_decomposition   where the gain comes from (paired differences, Holm-adjusted p)
    poster_retrieval       Hit@1 by retrieval method (95% CI)
    poster_reach           gold snippet in prompt vs exact match, per condition
    poster_budget          ranking's advantage over random order by budget (O1 sweep)

Example:
    python scripts/poster_figures.py --pred results/large/gen_2048/predictions.jsonl \
        --sweep results/budget_fixed --report results/final/report --out poster/figures
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from analyze import CROSS, RQ_METHODS, label, pairwise_stats  # noqa: E402
from rrc.data import load_jsonl  # noqa: E402

INK, INK2, MUTED = "#0b0b0b", "#3d3c3a", "#7a7975"
GRID, AXIS, SURFACE = "#e1e0d9", "#b9b8ad", "#ffffff"
BLUE, GREY, DARK = "#2a78d6", "#8a8984", "#3a3a3a"
ALPHA = 0.05

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "svg.fonttype": "none",          # keep text as text in the SVG
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2,
})


def style(ax, grid_axis="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(1.5)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1.2, zorder=0)
    ax.set_axisbelow(True)


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.svg")
    fig.savefig(out / f"{name}.png", dpi=110)
    plt.close(fig)
    print("wrote", out / f"{name}.svg")


def load_preds(path: Path) -> pd.DataFrame:
    df = pd.DataFrame(load_jsonl(path)).drop_duplicates(["id", "condition"], keep="last")
    return df[df["split"].isin(CROSS)]


# --------------------------------------------------------------------------- figures

def decomposition(pred: pd.DataFrame, out: Path):
    st = pairwise_stats(pred)
    lookup = {(r.a, r.b): r for r in st.itertuples()}
    groups = [
        ("Which code helps?", GREY, [
            ("Code from other repositories", "vs no retrieval", "other_repo", "none"),
            ("Code from this repository (random order)", "vs other repositories", "random", "other_repo"),
        ]),
        ("Does ranking help?", BLUE, [(f"{label(m)}", "vs random order", m, "random") for m in RQ_METHODS]),
        ("Could perfect ranking add more?", GREY, [
            ("Oracle (gold snippet first)", "vs BM25", "oracle", "bm25"),
            ("Oracle (gold snippet first)", "vs random order", "oracle", "random"),
        ]),
    ]
    items, y = [], 0.0
    for header, color, rows in groups:
        items.append(("header", y, header, None, None))
        y -= 0.85
        for name, vs, a, b in rows:
            items.append(("row", y, (name, vs), lookup[(a, b)], color))
            y -= 1.15
        y -= 0.3

    fig, ax = plt.subplots(figsize=(17.5, 12.0))
    ax.axvline(0, color=DARK, linewidth=2, zorder=1)
    ax.text(0.1, y + 0.45, "no difference", color=MUTED, fontsize=19, va="center", ha="left")
    for kind, yi, text, r, color in items:
        if kind == "header":
            ax.text(-0.012, yi, text, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=27, fontweight="bold", color=INK)
            continue
        sig = r.p_holm < ALPHA
        ax.hlines(yi, 100 * r.lo, 100 * r.hi, color=color, linewidth=5, capstyle="round", zorder=2)
        ax.scatter([100 * r.diff], [yi], s=520, zorder=3, linewidth=4.5,
                   color=color if sig else SURFACE, edgecolor=color)
        name, vs = text
        ax.text(-0.012, yi + 0.17, name, transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=23, color=INK)
        ax.text(-0.012, yi - 0.25, vs, transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=20, color=MUTED)
        ptxt = "p < 0.001" if r.p_holm < 0.001 else f"p = {r.p_holm:.3f}"
        ax.text(1.02, yi + 0.17, f"{100 * r.diff:+.1f}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=27, fontweight="bold" if sig else "normal",
                color=INK if sig else MUTED)
        ax.text(1.02, yi - 0.27, f"[{100 * r.lo:+.1f}, {100 * r.hi:+.1f}]  {ptxt}",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=18,
                color=INK2 if sig else MUTED)
    ax.text(1.02, 0.15, "points\n[95% CI]  Holm p", transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=17, color=MUTED, linespacing=1.3)
    ax.set_xlim(-1.5, 6.5)
    ax.set_ylim(y + 0.05, 0.55)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=20, length=0, pad=8)
    ax.set_xlabel("Change in exact match (percentage points)", fontsize=22, color=INK2, labelpad=12)
    style(ax)
    fig.subplots_adjust(left=0.37, right=0.80, top=0.98, bottom=0.10)
    save(fig, out, "poster_decomposition")


def retrieval(report: Path, out: Path):
    df = pd.read_csv(report / "retrieval_all_cross-file.csv")
    df = df[~df["method"].str.startswith("random(")].sort_values("hit@1")
    ci = df["hit@1 95% CI"].map(lambda s: [float(x) for x in re.findall(r"-?\d+\.?\d*", s)])
    names = {"dense": "Dense (UniXcoder)", "hybrid": "Hybrid (RRF)", "bm25": "BM25",
             "jaccard": "Jaccard", "edit": "Edit similarity", "dense-codebert": "Dense (CodeBERT)",
             "random": "Random order"}
    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    for i, (m, h, (lo, hi)) in enumerate(zip(df["method"], df["hit@1"], ci)):
        c = BLUE if m in RQ_METHODS else GREY
        ax.hlines(i, lo, hi, color=c, linewidth=4.5, capstyle="round", zorder=2)
        ax.scatter([h], [i], s=330, color=c, edgecolor=SURFACE, linewidth=2.5, zorder=3)
        ax.text(hi + 1.2, i, f"{h:.1f}%", va="center", fontsize=21,
                color=INK if m in RQ_METHODS else MUTED,
                fontweight="bold" if m in RQ_METHODS else "normal")
    ax.set_yticks(range(len(df)), [names.get(m, m) for m in df["method"]], fontsize=21)
    for t, m in zip(ax.get_yticklabels(), df["method"]):
        t.set_color(INK if m in RQ_METHODS else MUTED)
    ax.set_xlim(0, 40)
    # split the tested retrievers (top) from the baseline rankers (bottom)
    split = sum(m not in RQ_METHODS for m in df["method"]) - 0.5
    ax.axhline(split, color=AXIS, linewidth=2, linestyle=(0, (5, 4)), zorder=1)
    ax.text(0.6, split + 0.12, "Tested retrievers", ha="left", va="bottom", fontsize=17,
            color=BLUE, fontweight="bold")
    ax.text(0.6, split - 0.12, "Baseline rankers", ha="left", va="top", fontsize=17,
            color=MUTED, fontweight="bold")
    ax.tick_params(axis="x", labelsize=19, length=0, pad=8)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_xlabel("Hit@1: gold snippet ranked first (%)", fontsize=20, color=INK2, labelpad=12)
    style(ax)
    fig.subplots_adjust(left=0.40, right=0.97, top=0.98, bottom=0.15)
    save(fig, out, "poster_retrieval")


def reach(pred: pd.DataFrame, out: Path):
    # exact match over all tasks (as in the report's headline numbers); gold-in-prompt rate over
    # the tasks whose gold label is valid (2 RepoBench tasks point outside their candidate list)
    valid = set(pred.loc[(pred["condition"] == "oracle") & pred["gold"].notna(), "id"])
    g = pd.DataFrame({"em": pred.groupby("condition")["em"].mean() * 100,
                      "gold": pred[pred["id"].isin(valid)].groupby("condition")["gold_in_prompt"].mean() * 100})
    pts = {"none": ("No retrieval", GREY, (14, -30), "left"),
           "other_repo": ("Other repositories", GREY, (14, 18), "left"),
           "random": ("Random order", GREY, (0, -46), "center"),
           "bm25": ("BM25", BLUE, (-14, 24), "right"),
           "hybrid": ("Hybrid", BLUE, (0, 26), "center"),
           "dense": ("Dense", BLUE, (0, -46), "center"),
           "oracle": ("Oracle", DARK, (-14, -40), "right")}
    fig, ax = plt.subplots(figsize=(9.2, 7.6))
    for c, (name, color, off, ha) in pts.items():
        if c not in g.index:
            continue
        x, yv = g.loc[c, "gold"], g.loc[c, "em"]
        ax.scatter([x], [yv], s=380, color=color, edgecolor=SURFACE, linewidth=2.5, zorder=3)
        ax.annotate(f"{name}\n{yv:.1f}%", (x, yv), xytext=off, textcoords="offset points",
                    ha=ha, va="center", fontsize=19, color=INK if color != GREY else INK2,
                    fontweight="bold" if color == BLUE else "normal", linespacing=1.1)
    ax.set_xlim(-6, 108)
    ax.set_ylim(20.5, 30)
    ax.tick_params(labelsize=19, length=0, pad=8)
    ax.set_xlabel("Gold snippet in the prompt (%)", fontsize=20, color=INK2, labelpad=12)
    ax.set_ylabel("Exact match (%)", fontsize=20, color=INK2, labelpad=12)
    style(ax, grid_axis="both")
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(AXIS)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.97, bottom=0.15)
    save(fig, out, "poster_reach")


def budget(sweep: Path, out: Path):
    rows = []
    for d in sorted(sweep.glob("gen_*")):
        p = load_preds(d / "predictions.jsonl")
        em = p.groupby("condition")["em"].mean() * 100
        gold = p[p["condition"] == "random"]["gold_in_prompt"].mean() * 100
        rows.append({"budget": int(p["budget"].iloc[0]), "oracle": em["oracle"] - em["random"],
                     "bm25": em["bm25"] - em["random"], "gold": gold})
    df = pd.DataFrame(rows).sort_values("budget")
    x = list(range(len(df)))
    fig, ax = plt.subplots(figsize=(12.6, 7.4))
    ax.axhline(0, color=DARK, linewidth=2, zorder=1)
    for key, name, color in (("oracle", "Oracle − random", DARK), ("bm25", "BM25 − random", BLUE)):
        ax.plot(x, df[key], color=color, linewidth=5, marker="o", markersize=17, label=name,
                markeredgecolor=SURFACE, markeredgewidth=2.5, zorder=3)
        for xi, v in zip(x, df[key]):
            ax.annotate(f"{v:+.1f}", (xi, v), xytext=(0, 24 if key == "oracle" else -34),
                        textcoords="offset points", ha="center", fontsize=19, color=color,
                        fontweight="bold")
    ax.legend(loc="upper right", fontsize=20, frameon=False, handlelength=1.6)
    ax.set_xticks(x, [f"{b:,} tokens\n(random has gold: {g:.0f}%)"
                      for b, g in zip(df["budget"], df["gold"])], fontsize=18)
    ax.set_xlim(-0.4, x[-1] + 0.4)
    ax.set_ylim(-1.6, 3.4)
    ax.tick_params(axis="y", labelsize=18, length=0)
    ax.tick_params(axis="x", length=0, pad=12)
    ax.set_ylabel("Advantage over random order\n(exact match, points)", fontsize=19, color=INK2,
                  labelpad=12)
    style(ax, grid_axis="y")
    fig.subplots_adjust(left=0.14, right=0.97, top=0.97, bottom=0.21)
    save(fig, out, "poster_budget")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="final run predictions.jsonl")
    ap.add_argument("--sweep", required=True, help="folder with gen_<budget>/predictions.jsonl (O1)")
    ap.add_argument("--report", required=True, help="final report folder (for the retrieval CSV)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pred = load_preds(Path(args.pred))
    decomposition(pred, out)
    retrieval(Path(args.report), out)
    reach(pred, out)
    budget(Path(args.sweep), out)


if __name__ == "__main__":
    main()
