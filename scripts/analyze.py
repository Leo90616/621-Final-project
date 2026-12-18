"""Turn retrieval and generation runs into the tables and figures for the report.

Answers the proposal's three analysis questions:
  Q1  How much do retrieval methods differ in Hit@K / MRR?        (retrieval_table)
  Q2  Does better retrieval translate into higher completion EM?    (generation_table, link_table)
  Q3  How does the context budget trade off against accuracy?       (budget_table; needs >= 2 runs)

Example:
    python scripts/analyze.py --retrieval results/pilot/retrieval \
        --generation results/pilot/gen_1024 results/pilot/gen_2048 --out results/pilot/report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rrc.data import load_jsonl
from rrc.metrics import holm, mcnemar_exact, mean_ci, paired_bootstrap

CROSS = ("cross_file_first", "cross_file_random")

# Chart styling: reference palette (light mode) from the dataviz skill.
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]


# Colour follows the condition, never its rank, so every figure uses the same mapping.
CONDITION_SLOT = {"bm25": 0, "dense": 1, "hybrid": 2, "jaccard": 3, "random": 4, "oracle": 5,
                  "none": 6, "edit": 7, "other_repo": 3}


DISPLAY = {"none": "No retrieval", "random": "Random", "jaccard": "Jaccard", "edit": "Edit similarity",
           "bm25": "BM25", "dense": "Dense (UniXcoder)", "dense-codebert": "Dense (CodeBERT)",
           "hybrid": "Hybrid (RRF)", "oracle": "Oracle",
           "other_repo": "Other repository (control)"}


def label(name: str) -> str:
    return DISPLAY.get(name, name)


def color_of(condition: str) -> str:
    return SERIES[CONDITION_SLOT.get(condition, 7) % len(SERIES)]


def pct(x):
    return round(100 * x, 2)


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ------------------------------------------------------------------- tables

def retrieval_table(per_task: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Hit@1/3/5 and MRR with 95% CIs; McNemar on Hit@1 against `reference` (Holm-adjusted)."""
    wide = per_task.pivot_table(index="id", columns="method", values="hit@1")
    wide_rr = per_task.pivot_table(index="id", columns="method", values="rr")
    rows = []
    for m, g in per_task.groupby("method"):
        h1 = mean_ci(g["hit@1"])
        rr = mean_ci(g["rr"])
        row = {"method": m, "n": len(g), "hit@1": pct(h1["mean"]),
               "hit@1 95% CI": f"[{pct(h1['lo'])}, {pct(h1['hi'])}]",
               "hit@3": pct(g["hit@3"].mean()), "hit@5": pct(g["hit@5"].mean()),
               "mrr": pct(rr["mean"]), "mrr 95% CI": f"[{pct(rr['lo'])}, {pct(rr['hi'])}]"}
        if reference in wide and m != reference:
            pair = wide[[m, reference]].dropna()  # paired tasks only
            pair_rr = wide_rr[[m, reference]].dropna()
            t = mcnemar_exact(pair[m], pair[reference])
            d = paired_bootstrap(pair_rr[m], pair_rr[reference])
            row.update({f"hit@1 wins/losses vs {reference}": f"{t['a_only']}/{t['b_only']}",
                        "p_raw": t["p_value"],
                        f"Δmrr vs {reference}": f"{pct(d['diff']):+.2f} [{pct(d['lo']):+.2f}, {pct(d['hi']):+.2f}]"})
        rows.append(row)
    df = pd.DataFrame(rows)
    if "p_raw" in df:
        mask = df["p_raw"].notna()
        df["p (Holm)"] = ""
        df.loc[mask, "p (Holm)"] = [fmt_p(p) for p in holm(df.loc[mask, "p_raw"].tolist())]
        df = df.drop(columns="p_raw")
    return df.sort_values("hit@1", ascending=False).fillna("")


def generation_table(pred: pd.DataFrame, reference: str = "none") -> pd.DataFrame:
    """EM and ES per condition with 95% CIs; McNemar on EM vs `reference` (Holm-adjusted)."""
    wide = pred.pivot_table(index="id", columns="condition", values="em")
    wide_es = pred.pivot_table(index="id", columns="condition", values="es")
    rows = []
    for c, g in pred.groupby("condition"):
        em = mean_ci(g["em"])
        row = {"condition": c, "n": len(g), "EM": pct(em["mean"]),
               "EM 95% CI": f"[{pct(em['lo'])}, {pct(em['hi'])}]", "ES": round(g["es"].mean(), 2),
               "gold in prompt %": pct(g["gold_in_prompt"].mean()),
               "snippets": round(g["n_included"].mean(), 2),
               "prompt tokens": int(round(g["prompt_tokens"].mean()))}
        if reference in wide and c != reference:
            pair = wide[[c, reference]].dropna()  # tasks run under both conditions
            pair_es = wide_es[[c, reference]].dropna()
            t = mcnemar_exact(pair[c], pair[reference])
            d = paired_bootstrap(pair_es[c], pair_es[reference])
            row.update({f"EM wins/losses vs {reference}": f"{t['a_only']}/{t['b_only']}",
                        "p_raw": t["p_value"],
                        f"ΔES vs {reference}": f"{d['diff']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"})
        rows.append(row)
    df = pd.DataFrame(rows)
    if "p_raw" in df:
        mask = df["p_raw"].notna()
        df["p (Holm)"] = ""
        df.loc[mask, "p (Holm)"] = [fmt_p(p) for p in holm(df.loc[mask, "p_raw"].tolist())]
        df = df.drop(columns="p_raw")
    return df.sort_values("EM", ascending=False).fillna("")


def link_table(pred: pd.DataFrame) -> pd.DataFrame:
    """Q2: EM when the gold snippet made it into the prompt vs when it did not."""
    rows = []
    for c, g in pred[pred["gold"].notna()].groupby("condition"):
        inn, out = g[g["gold_in_prompt"]], g[~g["gold_in_prompt"]]
        rows.append({"condition": c, "n": len(g),
                     "gold@1 %": pct((g["gold_rank"] == 1).mean()) if c != "none" else 0.0,
                     "gold in prompt %": pct(g["gold_in_prompt"].mean()),
                     "EM if gold in": pct(inn["em"].mean()) if len(inn) else None,
                     "EM if gold out": pct(out["em"].mean()) if len(out) else None,
                     "EM": pct(g["em"].mean())})
    return pd.DataFrame(rows).sort_values("EM", ascending=False).astype(object).fillna("")


RQ_METHODS = ("bm25", "dense", "hybrid")
CONTROLS = ("other_repo",)  # conditions that change which code is shown, not how it is ranked


def pairwise_stats(pred: pd.DataFrame) -> pd.DataFrame:
    """RQ: do retrieval methods differ from each other? Paired on the same tasks: EM difference
    with a bootstrap CI and an exact McNemar test. Comparisons come in pre-set families, and
    Holm's correction is applied within each family:
      1. research question: BM25 vs dense vs hybrid
      2. does ranking quality matter: each retriever vs random ranking
      3. headroom: oracle vs each retriever
      4. which code helps (only with the other_repo control): this repository's snippets in
         random order vs other repositories' snippets, and other repositories' vs none
    Numbers are fractions (diff, lo, hi) and raw/adjusted p-values.
    """
    wide = pred.pivot_table(index="id", columns="condition", values="em")
    have = set(wide.columns)
    retrievers = [c for c in wide.columns if c not in ("none", "oracle", "random") + CONTROLS]
    families = {
        "1. sparse vs dense vs hybrid": [(a, b) for i, a in enumerate(RQ_METHODS)
                                         for b in RQ_METHODS[i + 1:] if {a, b} <= have],
        "2. retriever vs random ranking": [(a, "random") for a in retrievers if "random" in have],
        "3. oracle vs retriever": [("oracle", a) for a in retrievers + ["random"]
                                   if {"oracle", a} <= have],
        "4. which code helps": [(a, b) for a, b in (("random", "other_repo"), ("other_repo", "none"))
                                if {a, b} <= have],
    }
    rows = []
    for fam, pairs in families.items():
        fam_rows = []
        for a, b in pairs:
            pair = wide[[a, b]].dropna()
            t = mcnemar_exact(pair[a], pair[b])
            d = paired_bootstrap(pair[a], pair[b])
            fam_rows.append({"family": fam, "a": a, "b": b, "n": len(pair), **d,
                             "a_only": t["a_only"], "b_only": t["b_only"], "p": t["p_value"]})
        for r, padj in zip(fam_rows, holm([r["p"] for r in fam_rows])):
            r["p_holm"] = padj
        rows.extend(fam_rows)
    return pd.DataFrame(rows)


def pairwise_table(pred: pd.DataFrame) -> pd.DataFrame:
    """`pairwise_stats` formatted for the report (percentage points, Holm-adjusted p)."""
    st = pairwise_stats(pred)
    if not len(st):
        return pd.DataFrame()
    return pd.DataFrame({
        "family": st["family"], "comparison": st["a"] + " vs " + st["b"], "n": st["n"],
        "EM diff (pts)": [f"{pct(x):+.2f}" for x in st["diff"]],
        "95% CI": [f"[{pct(lo):+.2f}, {pct(hi):+.2f}]" for lo, hi in zip(st["lo"], st["hi"])],
        "wins/losses": [f"{a}/{b}" for a, b in zip(st["a_only"], st["b_only"])],
        "p (Holm)": [fmt_p(p) for p in st["p_holm"]],
    })


def gold_effect_table(pred: pd.DataFrame) -> pd.DataFrame:
    """Q2, controlling for task difficulty: within the same tasks, how much does EM change when
    the gold snippet is in the prompt vs when only other snippets are, and vs no context?"""
    ret = pred[(pred["condition"] != "none") & pred["gold"].notna()]
    none = pred[pred["condition"] == "none"].set_index("id")["em"]
    rows = []

    g = ret.groupby(["id", "gold_in_prompt"])["em"].mean().unstack()
    if True in g and False in g:
        both = g.dropna()
        d = paired_bootstrap(both[True], both[False])
        rows.append({"comparison": "gold snippet in prompt vs other snippets only",
                     "tasks": len(both), "EM diff (pts)": f"{pct(d['diff']):+.2f}",
                     "95% CI": f"[{pct(d['lo']):+.2f}, {pct(d['hi']):+.2f}]"})
    for flag, label in ((False, "other snippets only vs no context"),
                        (True, "with gold snippet vs no context")):
        m = ret[ret["gold_in_prompt"] == flag].groupby("id")["em"].mean()
        m = m[m.index.isin(none.index)]
        if len(m):
            d = paired_bootstrap(m, none.loc[m.index])
            rows.append({"comparison": label, "tasks": len(m), "EM diff (pts)": f"{pct(d['diff']):+.2f}",
                         "95% CI": f"[{pct(d['lo']):+.2f}, {pct(d['hi']):+.2f}]"})
    return pd.DataFrame(rows)


def budget_table(preds: dict[int, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for b, p in sorted(preds.items()):
        for c, g in p.groupby("condition"):
            rows.append({"budget": b, "condition": c, "EM": pct(g["em"].mean()),
                         "ES": round(g["es"].mean(), 2),
                         "gold in prompt %": pct(g["gold_in_prompt"].mean()),
                         "latency s": round(g["latency_s"].mean(), 3)})
    wide = pd.DataFrame(rows).pivot_table(index="condition", columns="budget",
                                          values=["EM", "gold in prompt %", "latency s"])
    wide.columns = [f"{m} @{b}" for m, b in wide.columns]
    largest_em = [c for c in wide.columns if c.startswith("EM")][-1]
    return wide.sort_values(largest_em, ascending=False)


# ------------------------------------------------------------------- figures

def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)


def dot_whisker(ax, labels, means, los, his, color, xlabel, fmt="{:.1f}"):
    """Point estimate with a 95% CI whisker per row; value printed above each point.
    `color` is one color or one per row."""
    y = np.arange(len(labels))[::-1]
    colors = [color] * len(labels) if isinstance(color, str) else list(color)
    ax.hlines(y, los, his, color=colors, linewidth=2, capstyle="round")
    ax.scatter(means, y, s=64, color=colors, edgecolor=SURFACE, linewidth=2, zorder=3)
    for yi, m in zip(y, means):
        ax.annotate(fmt.format(m), (m, yi), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=8, color=INK2)
    ax.set_yticks(y, labels)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    _style(ax)
    ax.grid(axis="y", visible=False)


def make_figures(out: Path, per_task: pd.DataFrame | None, pred: pd.DataFrame | None,
                 preds_by_budget: dict[int, pd.DataFrame]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "figure.facecolor": SURFACE,
                         "savefig.facecolor": SURFACE})
    figs = []

    if per_task is not None and len(per_task):
        stats = []
        for m, g in per_task.groupby("method"):
            h, r = mean_ci(g["hit@1"]), mean_ci(g["rr"])
            stats.append((m, h, r))
        stats.sort(key=lambda t: t[1]["mean"], reverse=True)
        fig, axes = plt.subplots(1, 2, figsize=(9, 0.45 * len(stats) + 1.4), sharey=True)
        for ax, key, title in ((axes[0], 1, "Hit@1 (%)"), (axes[1], 2, "MRR (×100)")):
            vals = [s[key] for s in stats]
            names = [label(s[0]) + (" (one shuffle)" if s[0] == "random" else "") for s in stats]
            dot_whisker(ax, names, [100 * v["mean"] for v in vals],
                        [100 * v["lo"] for v in vals], [100 * v["hi"] for v in vals],
                        [SERIES[0] if s[0] in RQ_METHODS else MUTED for s in stats], title)
            ax.set_xlim(0, 100)
        fig.suptitle("RepoBench-R: retrieval quality by method (95% bootstrap CI)",
                     color=INK, fontsize=11, x=0.02, ha="left")
        fig.tight_layout()
        p = out / "fig_retrieval.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        figs.append(p)

    if pred is not None and len(pred):
        cross = pred[pred["split"].isin(CROSS)]
        stats = sorted(((c, mean_ci(g["em"])) for c, g in cross.groupby("condition")),
                       key=lambda t: t[1]["mean"], reverse=True)
        fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(stats) + 1.4))
        dot_whisker(ax, [label(c) for c, _ in stats], [100 * s["mean"] for _, s in stats],
                    [100 * s["lo"] for _, s in stats], [100 * s["hi"] for _, s in stats],
                    SERIES[0], "Exact match (%)")
        lo = min(100 * s["lo"] for _, s in stats)
        hi = max(100 * s["hi"] for _, s in stats)
        ax.set_xlim(max(0, 5 * np.floor(lo / 5) - 5), min(100, 5 * np.ceil(hi / 5) + 5))
        ax.set_title("RepoBench-P: next-line exact match, cross-file tasks (95% CI)",
                     color=INK, fontsize=11, loc="left")
        fig.tight_layout()
        p = out / "fig_generation.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        figs.append(p)

        # The research question as one picture: each condition's gain over no retrieval,
        # paired on the same tasks. Methods under study in the accent hue, references in gray.
        if "none" in set(cross["condition"]):
            from matplotlib.lines import Line2D

            wide = cross.pivot_table(index="id", columns="condition", values="em")
            gains = []
            for c in wide.columns:
                if c == "none":
                    continue
                pair = wide[[c, "none"]].dropna()
                gains.append((c, paired_bootstrap(pair[c], pair["none"])))
            gains.sort(key=lambda t: t[1]["diff"], reverse=True)
            colors = [SERIES[0] if c in RQ_METHODS else MUTED for c, _ in gains]
            fig, ax = plt.subplots(figsize=(6.8, 0.5 * len(gains) + 1.9))
            dot_whisker(ax, [label(c) for c, _ in gains], [100 * g["diff"] for _, g in gains],
                        [100 * g["lo"] for _, g in gains], [100 * g["hi"] for _, g in gains],
                        colors, "Change in exact match vs no retrieval (percentage points)",
                        fmt="{:+.1f}")
            ax.axvline(0, color=AXIS, linewidth=1, zorder=1)
            ax.annotate("no retrieval", (0, 1), xycoords=("data", "axes fraction"), xytext=(4, -2),
                        textcoords="offset points", fontsize=8, color=MUTED, va="top")
            hi = max(100 * g["hi"] for _, g in gains)
            ax.set_xlim(min(-1, min(100 * g["lo"] for _, g in gains) - 1), hi + 1.5)
            n = int(len(wide[["none"]].dropna()))
            fig.suptitle(f"Exact-match gain over no retrieval ({n} cross-file tasks, 95% CI)",
                         color=INK, fontsize=11, x=0.01, ha="left")
            ax.legend(handles=[
                Line2D([], [], marker="o", linestyle="", markersize=8, color=SERIES[0],
                       label="methods we compare"),
                Line2D([], [], marker="o", linestyle="", markersize=8, color=MUTED,
                       label="reference conditions")],
                frameon=False, fontsize=8, loc="lower right", labelcolor=INK2)
            between = [(lambda pr: (pr[a] - pr[b]).mean())(wide[[a, b]].dropna())
                       for i, a in enumerate(RQ_METHODS) for b in RQ_METHODS[i + 1:]
                       if {a, b} <= set(wide.columns)]
            note = ("Each condition is compared with no retrieval on the same tasks.\n"
                    f"Gaps between BM25, dense and hybrid: at most {100 * max(abs(x) for x in between):.1f} points."
                    if between else "")
            fig.tight_layout(rect=(0, 0.08 if note else 0, 1, 1))
            if note:
                fig.text(0.01, 0.015, note, fontsize=8, color=MUTED, ha="left", va="bottom")
            p = out / "fig_gain_over_none.png"
            fig.savefig(p, dpi=200)
            plt.close(fig)
            figs.append(p)

        pts = [(c, 100 * g["gold_in_prompt"].mean(), 100 * g["em"].mean())
               for c, g in cross.groupby("condition")]
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.scatter([x for _, x, _ in pts], [y for _, _, y in pts], s=64, color=SERIES[0],
                   edgecolor=SURFACE, linewidth=2, zorder=3)
        labels: dict[tuple, list[str]] = {}
        for c, x, y in pts:
            labels.setdefault((round(x, 1), round(y, 1)), []).append(label(c))
        for (x, y), names in labels.items():
            ax.annotate(", ".join(names), (x, y), xytext=(6, 4), textcoords="offset points",
                        fontsize=8, color=INK2)
        ax.set_xlabel("Gold snippet included in prompt (%)", color=INK2, fontsize=9)
        ax.set_ylabel("Exact match (%)", color=INK2, fontsize=9)
        ax.set_xlim(-3, 103)
        ax.set_title("Does better retrieval reach the model? (cross-file tasks)", color=INK,
                     fontsize=11, loc="left")
        _style(ax)
        fig.tight_layout()
        p = out / "fig_retrieval_to_em.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        figs.append(p)

    if len(preds_by_budget) >= 2:
        figs.append(budget_figure(out / "fig_budget.png", preds_by_budget,
                                  "Context budget vs accuracy (cross-file tasks)"))
    return figs


def budget_figure(path: Path, preds_by_budget: dict[int, pd.DataFrame], title: str) -> Path:
    """Exact match per condition across prompt budgets (cross-file tasks)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    budgets = sorted(preds_by_budget)
    conds = sorted(set.intersection(*(set(p["condition"]) for p in preds_by_budget.values())))
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for c in conds:
        ys = []
        for b in budgets:
            p = preds_by_budget[b]
            ys.append(100 * p.loc[(p["condition"] == c) & p["split"].isin(CROSS), "em"].mean())
        ax.plot(budgets, ys, color=color_of(c), linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, label=label(c), solid_capstyle="round")
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets, [str(b) for b in budgets])
    ax.set_xlabel("Prompt budget (cl100k tokens)", color=INK2, fontsize=9)
    ax.set_ylabel("Exact match (%)", color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    _style(ax)
    leg = ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------- main

def to_md(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=df.index.name is not None, disable_numparse=True)
    except ImportError:  # tabulate not installed
        return "```\n" + df.to_string() + "\n```"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retrieval", default=None, help="run_retrieval.py output dir")
    ap.add_argument("--generation", nargs="*", default=[], help="run_generation.py output dir(s)")
    ap.add_argument("--main-budget", type=int, default=None,
                    help="which generation run the main tables use (default: the largest budget)")
    ap.add_argument("--reference-retriever", default="bm25")
    ap.add_argument("--out", default="results/pilot/report")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Results\n"]

    per_task = None
    if args.retrieval:
        per_task = pd.read_csv(Path(args.retrieval) / "per_task.csv")
        cfg = json.loads((Path(args.retrieval) / "config.json").read_text())
        md.append(f"## Q1. Retrieval quality (RepoBench-R)\n\n{per_task['id'].nunique()} cross-file "
                  f"tasks with >= {cfg['min_candidates']} candidates; query = last "
                  f"{cfg['keep_lines']} lines; encoder = {cfg['encoder']}. "
                  f"p-values: exact McNemar on Hit@1, Holm-adjusted.\n")
        for name, sub in (("all cross-file", per_task),
                          *((s, per_task[per_task["split"] == s]) for s in CROSS)):
            if len(sub):
                t = retrieval_table(sub, args.reference_retriever)
                t.to_csv(out / f"retrieval_{name.replace(' ', '_')}.csv", index=False)
                md.append(f"### {name}\n\n{to_md(t)}\n")
        summ = Path(args.retrieval) / "summary.csv"
        if summ.exists():
            md.append("### By difficulty (easy = 5-9 candidates, hard = 10+)\n\n" + to_md(
                pd.read_csv(summ).query("split == 'all' or difficulty != 'all'")
                [["split", "difficulty", "method", "n", "hit@1", "hit@3", "hit@5", "mrr"]]
                .reset_index(drop=True)) + "\n")

    preds_by_budget: dict[int, pd.DataFrame] = {}
    for d in args.generation:
        p = pd.DataFrame(load_jsonl(Path(d) / "predictions.jsonl"))
        preds_by_budget[int(p["budget"].iloc[0])] = p
    pred = None
    if preds_by_budget:
        b = args.main_budget or max(preds_by_budget)
        pred = preds_by_budget[b]
        cross = pred[pred["split"].isin(CROSS)]
        md.append(f"## Q2. Completion accuracy (RepoBench-P), budget = {b} tokens\n\n"
                  "EM = exact match of the first generated code line with `next_line` (greedy "
                  "decoding, so this is Pass@1 under string match). p-values: exact McNemar on EM "
                  "vs no retrieval, Holm-adjusted.\n")
        for name, sub in (("cross-file tasks", cross),
                          ("in-file tasks (control: retrieval should not help)",
                           pred[pred["split"] == "in_file"])):
            if len(sub):
                t = generation_table(sub)
                t.to_csv(out / f"generation_{name.split()[0]}.csv", index=False)
                md.append(f"### {name}\n\n{to_md(t)}\n")
        if len(cross):
            pw = pairwise_table(cross)
            pw.to_csv(out / "pairwise_retrievers.csv", index=False)
            md.append("### Do retrieval methods differ from each other? (cross-file tasks)\n\n"
                      "Paired on the same tasks; exact McNemar on EM, Holm-adjusted within each "
                      "family of comparisons.\n\n" + to_md(pw) + "\n")
            lt = link_table(cross)
            lt.to_csv(out / "retrieval_to_em.csv", index=False)
            md.append("### Retrieval to generation\n\n" + to_md(lt) + "\n")
            ge = gold_effect_table(cross)
            if len(ge):
                ge.to_csv(out / "gold_effect.csv", index=False)
                md.append("### Is it the gold snippet or any context? (within-task, cross-file)\n\n"
                          "Each task is compared with itself, so task difficulty cancels out.\n\n"
                          + to_md(ge) + "\n")
    if len(preds_by_budget) >= 2:
        bt = budget_table({b: p[p["split"].isin(CROSS)] for b, p in preds_by_budget.items()})
        bt.to_csv(out / "budget.csv")
        md.append("## Q3. Budget vs accuracy (cross-file tasks)\n\n" + to_md(bt.round(2)) + "\n")

    figs = make_figures(out, per_task, pred, preds_by_budget)
    if figs:
        md.append("## Figures\n\n" + "\n".join(f"![{f.stem}]({f.name})" for f in figs) + "\n")
    (out / "report.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"\nwrote {out}/report.md, CSV tables and {len(figs)} figures")


if __name__ == "__main__":
    main()
