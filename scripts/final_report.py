"""Final results: the 1,400-task run with the different-repository control, plus the main run's
budget sweep and in-file control, as one report with tables, figures and data checks.

    python scripts/final_report.py --retrieval results/large/retrieval \\
        --generation results/large/gen_2048 --data data/large --main results/main \\
        --fixed-sweep results/budget_fixed --out results/final/report

`--main` and `--fixed-sweep` are optional; their sections are left out when missing.
Writes report.md, one CSV per table and fig_*.png to --out.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import (AXIS, CROSS, GRID, INK, INK2, MUTED, RQ_METHODS, SERIES, SURFACE, budget_figure, budget_table,
                     dot_whisker, fmt_p, generation_table, gold_effect_table, label, link_table,
                     make_figures, pairwise_stats, pairwise_table, pct, retrieval_table, to_md)
from rrc.data import gold_index, load_jsonl, load_samples
from rrc.metrics import mcnemar_mde, mcnemar_sample_size, paired_bootstrap

ALPHA = 0.05
ORDER = ["none", "other_repo", "random", "jaccard", "edit", "bm25", "dense", "dense-codebert",
         "hybrid", "oracle"]  # reading order: references, controls, methods, upper bound


def load_preds(folder: Path) -> pd.DataFrame:
    return pd.DataFrame(load_jsonl(folder / "predictions.jsonl"))


def preds_by_budget(folder: Path) -> dict[int, pd.DataFrame]:
    out = {}
    for d in sorted(folder.glob("gen_*")):
        if (d / "predictions.jsonl").exists():
            p = load_preds(d)
            out[int(p["budget"].iloc[0])] = p
    return out


def common_conditions(preds: dict[int, pd.DataFrame]) -> dict[int, pd.DataFrame]:
    """Keep cross-file rows of the conditions run at every budget."""
    keep = set.intersection(*(set(p["condition"]) for p in preds.values()))
    return {b: p[p["condition"].isin(keep) & p["split"].isin(CROSS)] for b, p in preds.items()}


def fmt_diff(r) -> str:
    return f"{pct(r['diff']):+.2f} [{pct(r['lo']):+.2f}, {pct(r['hi']):+.2f}]"


def verdict(r) -> str:
    if r["p_holm"] < ALPHA and r["lo"] > 0:
        return f"yes: {label(r['a'])} is higher by {pct(r['diff']):.2f} points"
    if r["p_holm"] < ALPHA and r["hi"] < 0:
        return f"no: {label(r['a'])} is lower by {pct(-r['diff']):.2f} points"
    return "no significant difference"


# ------------------------------------------------------------------ sections

def decision_table(st: pd.DataFrame) -> pd.DataFrame:
    """The reading rules set before the final run (midterm review, slide 5)."""
    questions = [
        ("Does ranking quality matter?", [(m, "random") for m in RQ_METHODS]),
        ("Does this repository's code help, even unranked?", [("random", "other_repo")]),
        ("Does any extra code help (format/length)?", [("other_repo", "none")]),
        ("Do BM25, dense and hybrid differ?", [(a, b) for i, a in enumerate(RQ_METHODS)
                                                for b in RQ_METHODS[i + 1:]]),
        ("How much room is left above each method?", [("oracle", m) for m in RQ_METHODS]),
    ]
    rows = []
    for q, pairs in questions:
        for a, b in pairs:
            hit = st[(st["a"] == a) & (st["b"] == b)]
            if not len(hit):
                continue
            r = hit.iloc[0]
            rows.append({"question": q, "comparison": f"{label(a)} vs {label(b)}",
                         "EM diff, pts [95% CI]": fmt_diff(r), "p (Holm)": fmt_p(r["p_holm"]),
                         "answer": verdict(r)})
    return pd.DataFrame(rows)


def readings(st: pd.DataFrame) -> list[str]:
    """Plain-language conclusions that follow from the decision rules."""
    def get(a, b):
        hit = st[(st["a"] == a) & (st["b"] == b)]
        return hit.iloc[0] if len(hit) else None

    def sig_pos(r):
        return r is not None and r["p_holm"] < ALPHA and r["lo"] > 0

    out = []
    ranked = [m for m in RQ_METHODS if sig_pos(get(m, "random"))]
    ranking_rows = [get(m, "random") for m in RQ_METHODS if get(m, "random") is not None]
    if ranked:
        out.append("**Ranking quality matters:** " + ", ".join(
            f"{label(m)} beats random order by {pct(get(m, 'random')['diff']):.2f} points"
            for m in ranked) + ".")
    elif ranking_rows:
        hi = max(pct(r["hi"]) for r in ranking_rows)
        out.append("**Ranking quality: no significant effect.** No method beats random order of the "
                   f"same snippets; the data rule out gains larger than {hi:.1f} points.")
    rr, on = get("random", "other_repo"), get("other_repo", "none")
    if rr is not None:
        if sig_pos(rr):
            out.append("**This repository's code helps even without ranking:** random snippets from "
                       f"the task's own repository beat other repositories' snippets by "
                       f"{pct(rr['diff']):.2f} points.")
        else:
            out.append("**Same-repository code vs other repositories: no significant difference** "
                       f"({fmt_diff(rr)} points).")
    if on is not None:
        if sig_pos(on):
            tail = (" With the previous row, most of the gain comes from adding code at all, not "
                    "from repository knowledge." if rr is not None and not sig_pos(rr) else "")
            out.append("**Code from other repositories also helps:** "
                       f"+{pct(on['diff']):.2f} points over no retrieval.{tail}")
        else:
            out.append("**Code from other repositories does not help** "
                       f"({fmt_diff(on)} points vs no retrieval), so the gain needs this "
                       "repository's code.")
    rq = [get(a, b) for i, a in enumerate(RQ_METHODS) for b in RQ_METHODS[i + 1:]]
    rq = [r for r in rq if r is not None]
    if rq:
        sig = [r for r in rq if r["p_holm"] < ALPHA]
        if sig:
            out.append("**Methods differ:** " + "; ".join(
                f"{label(r['a'])} vs {label(r['b'])} {fmt_diff(r)}" for r in sig) + ".")
        else:
            bound = max(max(abs(pct(r["lo"])), abs(pct(r["hi"]))) for r in rq)
            out.append("**BM25, dense and hybrid are statistically tied;** the 95% CIs rule out "
                       f"differences larger than {bound:.1f} points between any two of them.")
    return out


def power_table(pred: pd.DataFrame) -> pd.DataFrame:
    """For each RQ comparison: how precise the estimate is and what this sample can detect."""
    wide = pred.pivot_table(index="id", columns="condition", values="em")
    rows = []
    for a, b in [(a, b) for i, a in enumerate(RQ_METHODS) for b in RQ_METHODS[i + 1:]] + \
                [(m, "random") for m in RQ_METHODS]:
        if not {a, b} <= set(wide.columns):
            continue
        pair = wide[[a, b]].dropna()
        n = len(pair)
        disc = float(((pair[a] == 1) ^ (pair[b] == 1)).mean())
        d = paired_bootstrap(pair[a], pair[b])
        need = mcnemar_sample_size(disc, d["diff"])
        mde = mcnemar_mde(disc, n)
        rows.append({
            "comparison": f"{label(a)} vs {label(b)}", "tasks": n, "tasks that disagree %": pct(disc),
            "EM diff, pts [95% CI]": fmt_diff(d),
            "largest difference the CI allows (pts)": round(max(abs(pct(d["lo"])), abs(pct(d["hi"]))), 2),
            "detectable at 80% power (pts)": "∞" if math.isinf(mde) else round(pct(mde), 2),
            "tasks needed for 80% power at this diff": "∞" if math.isinf(need) else f"{need:,.0f}",
        })
    return pd.DataFrame(rows)


def split_table(pred: pd.DataFrame) -> pd.DataFrame:
    t = pred.groupby(["condition", "split"])["em"].mean().unstack() * 100
    t["all"] = pred.groupby("condition")["em"].mean() * 100
    return t.round(2).sort_values("all", ascending=False)


def data_checks(pred: pd.DataFrame, samples: dict, conditions: list[str]) -> list[str]:
    lines = []
    n_tasks = pred["id"].nunique()
    dup = int(pred.duplicated(["id", "condition"]).sum())
    missing = n_tasks * len(conditions) - len(pred.drop_duplicates(["id", "condition"]))
    lines.append(f"- {len(pred):,} rows for {n_tasks:,} tasks × {len(conditions)} conditions; "
                 f"duplicates: {dup}; missing task–condition pairs: {missing}.")
    over = int((pred["prompt_tokens"] > pred["budget"]).sum())
    lines.append(f"- Prompts over the budget: {over}.")
    if "reused_from" in pred:
        lines.append(f"- Rows copied from the main run (identical prompts): "
                     f"{int(pred['reused_from'].notna().sum()):,}.")
    bad = [i for i in pred["id"].unique() if i in samples and samples[i]["split"] != "in_file"
           and gold_index(samples[i]) is None]
    lines.append(f"- Cross-file tasks whose gold label points outside their candidate list "
                 f"(a dataset error; left out of gold-based analyses): {len(bad)}"
                 + (f" ({', '.join(sorted(bad)[:5])}{'…' if len(bad) > 5 else ''})." if bad else "."))
    if {"other_repo", "random"} <= set(pred["condition"]):
        w = pred.pivot_table(index="id", columns="condition", values="crossfile_tokens")
        diff = (w["other_repo"] - w["random"]).dropna()
        same_repo = 0
        ctl = pred[pred["condition"] == "other_repo"]
        for _, r in ctl.iterrows():
            repo = samples.get(r["id"], {}).get("repo_name")
            same_repo += any(samples.get(d, {}).get("repo_name") == repo for d in r.get("donor_ids") or [])
        lines.append(f"- Different-repository control: mean cross-file tokens "
                     f"{w['other_repo'].mean():.0f} vs {w['random'].mean():.0f} for random "
                     f"(median difference {diff.median():+.0f}; within 25 tokens for "
                     f"{100 * (diff.abs() <= 25).mean():.0f}% of tasks); donors from the task's own "
                     f"repository: {same_repo}.")
    return lines


def examples(pred: pd.DataFrame, samples: dict, k: int = 2) -> str:
    wide_em = pred.pivot_table(index="id", columns="condition", values="em")
    by = {(r["id"], r["condition"]): r for _, r in pred.iterrows()}

    def short(t, n=110):
        t = (t or "").strip()
        return t if len(t) <= n else t[: n - 1] + "…"

    def block(tid, conds):
        s = samples[tid]
        g = gold_index(s)
        out = [f"**{tid}** (repository `{s['repo_name']}`; gold snippet defines "
               f"`{s['context'][g]['identifier'] if g is not None else '—'}`)", "",
               f"- true line: `{short(s['next_line'])}`"]
        for c in conds:
            r = by.get((tid, c))
            if r is not None:
                out.append(f"- {label(c)}{' ✓' if r['em'] == 1 else ''}: `{short(r['pred'])}`")
        return "\n".join(out)

    cases = [
        ("BM25 put the right snippet in the prompt and fixed the line",
         lambda r: r.get("bm25") == 1 and r.get("none") == 0, ["none", "bm25"],
         lambda tid: by.get((tid, "bm25"), {}).get("gold_in_prompt", False)),
        ("This repository's code helped without the right snippet; other repositories' code did not",
         lambda r: r.get("random") == 1 and r.get("other_repo") == 0, ["none", "other_repo", "random"],
         lambda tid: not by.get((tid, "random"), {}).get("gold_in_prompt", True)),
        ("Scored wrong even with the right snippet first (exact match is strict: compare the lines)",
         lambda r: r.get("oracle") == 0, ["bm25", "oracle"],
         lambda tid: by.get((tid, "oracle"), {}).get("gold_in_prompt", False)),
    ]
    parts = []
    for title, cond, show, extra in cases:
        ids = [tid for tid, r in wide_em.iterrows() if tid in samples and cond(r.to_dict()) and extra(tid)
               and len(samples[tid]["next_line"].strip()) <= 90]
        ids = sorted(ids, key=lambda t: (len(samples[t]["next_line"]), t))[:k]
        if ids:
            parts.append(f"### {title}\n\n" + "\n\n".join(block(t, show) for t in ids))
    return "\n\n".join(parts)


# ------------------------------------------------------------------ figures

def decomposition_figure(path: Path, pred: pd.DataFrame) -> Path | None:
    """Where the gain over no retrieval comes from: the question ladder as paired differences.

    Rows are grouped by question; each row prints its difference, 95% CI and Holm-adjusted p.
    Filled dots are significant after Holm correction, hollow dots are not. The numbers come from
    `pairwise_stats`, so they match the report's pairwise table exactly.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    st = pairwise_stats(pred)
    if not len(st):
        return None
    lookup = {(r.a, r.b): r for r in st.itertuples()}
    groups = [
        ("Which code helps?", MUTED, [
            ("Code from other repositories", "vs no retrieval", "other_repo", "none"),
            ("Code from this repository (random order)", "vs other repositories", "random", "other_repo"),
        ]),
        ("Does ranking help?", SERIES[0], [
            (f"{label(m)} ranking", "vs random order", m, "random") for m in RQ_METHODS
        ]),
        ("How much could perfect ranking add?", MUTED, [
            ("Oracle (gold snippet first)", "vs BM25", "oracle", "bm25"),
            ("Oracle (gold snippet first)", "vs random order", "oracle", "random"),
        ]),
    ]
    # lay rows out top-down, with a header line above each group
    items, y = [], 0.0
    for header, color, rows in groups:
        rows = [r for r in rows if (r[2], r[3]) in lookup]
        if not rows:
            continue
        items.append(("header", y, header, None, None))
        y -= 0.8
        for name, vs, a, b in rows:
            items.append(("row", y, f"{name}\n{vs}", lookup[(a, b)], color))
            y -= 1.0
        y -= 0.35
    rows_only = [it for it in items if it[0] == "row"]
    if len(rows_only) < 2:
        return None

    fig, ax = plt.subplots(figsize=(9.2, 0.62 * len(rows_only) + 2.3))
    lo = min(100 * it[3].lo for it in rows_only)
    hi = max(100 * it[3].hi for it in rows_only)
    xmin, xmax = min(-1.0, math.floor(lo) - 0.5), math.ceil(hi) + 0.5
    ax.axvline(0, color=AXIS, linewidth=1.2, zorder=1)
    ax.text(0, y + 0.55, " no difference", color=MUTED, fontsize=7.5, va="center", ha="left")
    for kind, yi, text, r, color in items:
        if kind == "header":
            ax.text(-0.01, yi, text, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=9.5, fontweight="bold", color=INK)
            continue
        sig = r.p_holm < ALPHA
        ax.hlines(yi, 100 * r.lo, 100 * r.hi, color=color, linewidth=2.2, capstyle="round", zorder=2)
        ax.scatter([100 * r.diff], [yi], s=70, zorder=3, linewidth=2,
                   color=color if sig else SURFACE, edgecolor=color)
        ax.text(-0.01, yi, text, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=8.5, color=INK2, linespacing=1.25)
        ptxt = "p < 0.001" if r.p_holm < 0.001 else f"p = {fmt_p(r.p_holm)}"
        ax.text(1.02, yi, f"{100 * r.diff:+.1f}  [{100 * r.lo:+.1f}, {100 * r.hi:+.1f}]\n{ptxt}",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.5,
                color=INK if sig else MUTED, fontweight="bold" if sig else "normal", linespacing=1.25)
    ax.text(1.02, 0, "points [95% CI]\nHolm-adjusted p", transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=7.5, color=MUTED, linespacing=1.25)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(y + 0.2, 0.6)
    ax.set_yticks([])
    ax.set_xlabel("Change in exact match (percentage points)", color=INK2, fontsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="x", colors=INK2, labelsize=8.5)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    n = pred["id"].nunique()
    fig.suptitle("The gain comes from this repository's code; ranking adds little",
                 color=INK, fontsize=12, fontweight="bold", x=0.02, ha="left", y=0.985)
    fig.text(0.02, 0.925, f"Paired differences on the same {n:,} cross-file tasks "
             "(exact match, 2,048-token budget)", color=INK2, fontsize=9, ha="left")
    fig.text(0.02, 0.02, "Filled dot: significant after Holm correction (p < 0.05); hollow: not. "
             "Intervals are unadjusted 95% bootstrap CIs, so an interval\nthat excludes zero "
             "can still be non-significant after correcting for the comparisons in its group.",
             fontsize=7.5, color=MUTED, ha="left", va="bottom", linespacing=1.3)
    fig.subplots_adjust(left=0.34, right=0.80, top=0.86, bottom=0.17)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retrieval", required=True, help="run_retrieval.py output for the final sample")
    ap.add_argument("--generation", required=True, help="run_generation.py output for the final run")
    ap.add_argument("--data", required=True, help="data folder of the final sample")
    ap.add_argument("--main", default=None, help="main-run results folder (budget sweep, in-file control)")
    ap.add_argument("--fixed-sweep", default=None, help="folder with gen_<budget> runs at a fixed in-file cap")
    ap.add_argument("--out", default="results/final/report")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = {s["id"]: s for s in load_samples(args.data)}
    gen_dir = Path(args.generation)
    cfg = json.loads((gen_dir / "config.json").read_text())
    pred = load_preds(gen_dir)
    pred = pred.drop_duplicates(["id", "condition"], keep="last")
    cross = pred[pred["split"].isin(CROSS)]
    conditions = sorted(cross["condition"].unique(), key=lambda c: (ORDER.index(c) if c in ORDER else 99, c))
    per_task = pd.read_csv(Path(args.retrieval) / "per_task.csv")
    rcfg = json.loads((Path(args.retrieval) / "config.json").read_text())

    st = pairwise_stats(cross)
    model = cfg["generator"].get("model") or cfg["generator"].get("name")
    md = ["# Final results\n",
          f"Model `{model}` with greedy decoding; prompt budget "
          f"{cfg['budget']} tokens (in-file code ≤ {cfg['infile_max']}); "
          f"{cross['id'].nunique():,} cross-file RepoBench-Python v1.1 tasks; conditions: "
          + ", ".join(label(c) for c in conditions) + ". EM = exact match of the first generated "
          "code line. p-values: exact McNemar, Holm-adjusted within each pre-set family.\n"]

    none_em = pct(cross.loc[cross["condition"] == "none", "em"].mean())
    md.append("## Answers at a glance\n")
    md.append(f"- Without retrieval the model completes **{none_em:.2f}%** of lines exactly.")
    for c in RQ_METHODS + ("oracle",):
        if c in conditions:
            md.append(f"- {label(c)}: {pct(cross.loc[cross['condition'] == c, 'em'].mean()):.2f}%.")
    md += [f"- {r}" for r in readings(st)]
    md.append("")

    dt = decision_table(st)
    if len(dt):
        dt.to_csv(out / "decision_table.csv", index=False)
        md.append("## The research question and the controls\n\nReading rules fixed before this run "
                  "(midterm review): methods > random → ranking quality matters; random > other "
                  "repository → this repository's code helps even unranked; random ≈ other repository "
                  "→ the gain comes from adding code at all.\n\n" + to_md(dt) + "\n")
    pt = power_table(cross)
    if len(pt):
        pt.to_csv(out / "power.csv", index=False)
        md.append("### How precise are these comparisons?\n\n'Detectable at 80% power' is the smallest "
                  "difference a McNemar test on this many tasks finds 4 times out of 5, given how often "
                  "the two conditions disagree (Connor, 1987; before Holm correction).\n\n"
                  + to_md(pt) + "\n")

    # Q1
    md.append(f"## Q1. Retrieval quality (RepoBench-R)\n\n{per_task['id'].nunique():,} cross-file tasks "
              f"with ≥ {rcfg['min_candidates']} candidates; query = last {rcfg['keep_lines']} lines; "
              f"encoder = {rcfg['encoder']}. p-values: exact McNemar on Hit@1 vs BM25, Holm-adjusted.\n")
    for name, sub in (("all cross-file", per_task), *((s, per_task[per_task["split"] == s]) for s in CROSS)):
        if len(sub):
            t = retrieval_table(sub, "bm25")
            t.to_csv(out / f"retrieval_{name.replace(' ', '_')}.csv", index=False)
            md.append(f"### {name}\n\n{to_md(t)}\n")
    summ = Path(args.retrieval) / "summary.csv"
    if summ.exists():
        md.append("### By difficulty (easy = 5–9 candidates, hard = 10+)\n\n" + to_md(
            pd.read_csv(summ).query("split == 'all' or difficulty != 'all'")
            [["split", "difficulty", "method", "n", "hit@1", "hit@3", "hit@5", "mrr"]]
            .reset_index(drop=True)) + "\n")

    # Q2
    gt = generation_table(cross)
    gt.to_csv(out / "generation_cross-file.csv", index=False)
    md.append(f"## Q2. Completion accuracy (RepoBench-P), budget {cfg['budget']}\n\n### All conditions "
              "vs no retrieval\n\n" + to_md(gt) + "\n")
    sp = split_table(cross)
    sp.to_csv(out / "em_by_split.csv")
    md.append("### Exact match by task type (exploratory)\n\n" + to_md(sp) + "\n")
    pw = pairwise_table(cross)
    pw.to_csv(out / "pairwise.csv", index=False)
    md.append("### All pre-set pairwise comparisons\n\n" + to_md(pw) + "\n")
    lt = link_table(cross)
    lt.to_csv(out / "retrieval_to_em.csv", index=False)
    md.append("### Retrieval to generation\n\n" + to_md(lt) + "\n")
    ge = gold_effect_table(cross)
    if len(ge):
        ge.to_csv(out / "gold_effect.csv", index=False)
        md.append("### The right snippet or any snippet? (within-task)\n\nEach task is compared with "
                  "itself across the retrieval conditions, so task difficulty cancels out.\n\n"
                  + to_md(ge) + "\n")

    # Q3 and in-file control from the main run
    main_preds = preds_by_budget(Path(args.main)) if args.main else {}
    sweep = common_conditions(main_preds) if len(main_preds) >= 2 else {}
    if sweep:
        bt = budget_table(sweep)
        bt.to_csv(out / "budget_main.csv")
        n = next(iter(sweep.values()))["id"].nunique()
        md.append(f"## Q3. Budget vs accuracy\n\n### Main run ({n} cross-file tasks; in-file cap = half "
                  "the budget)\n\nThe in-file share grows with the budget here, so these columns mix "
                  "'more retrieved code' with 'more of the current file'.\n\n" + to_md(bt.round(2)) + "\n")
    fixed = common_conditions(preds_by_budget(Path(args.fixed_sweep))) if args.fixed_sweep else {}
    if len(fixed) >= 2:
        bt = budget_table(fixed)
        bt.to_csv(out / "budget_fixed_infile.csv")
        cap =json.loads((sorted(Path(args.fixed_sweep).glob("gen_*"))[0] / "config.json").read_text())["infile_max"]
        md.append(f"### In-file code fixed at ≤ {cap} tokens\n\nOnly the room for retrieved snippets grows "
                  "with the budget, which removes the confound above.\n\n" + to_md(bt.round(2)) + "\n")
    if cfg["budget"] in main_preds:
        inf = main_preds[cfg["budget"]][main_preds[cfg["budget"]]["split"] == "in_file"]
        if len(inf):
            t = generation_table(inf)
            t.to_csv(out / "generation_in-file.csv", index=False)
            md.append(f"## In-file control (main run, {inf['id'].nunique()} tasks)\n\nThe next line "
                      "uses only code from its own file, so retrieval should not help.\n\n" + to_md(t) + "\n")

    md.append("## Data checks\n\n" + "\n".join(data_checks(cross, samples, conditions)) + "\n")
    ex = examples(cross, samples)
    if ex:
        md.append("## Examples\n\nShortest lines that fit each pattern (✓ = exact match).\n\n" + ex + "\n")

    figs = make_figures(out, per_task, cross, sweep)
    dec = decomposition_figure(out / "fig_gain_decomposition.png", cross)
    if dec:
        figs.append(dec)
    if len(fixed) >= 2:
        figs.append(budget_figure(out / "fig_budget_fixed_infile.png", fixed,
                                  "Budget vs accuracy, in-file code fixed (cross-file tasks)"))
    md.append("## Figures\n\n" + "\n".join(f"![{f.stem}]({f.name})" for f in figs) + "\n")
    (out / "report.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"\nwrote {out}/report.md, CSV tables and {len(figs)} figures")


if __name__ == "__main__":
    main()
