"""Check the saved results without a GPU: the closest practical reproduction of the project.

Regenerating the model's completions needs a GPU and hours (see README). Everything around the
model runs on a laptop in about a minute, and this script checks all of it against the files
in data/ and results/:

  1. retrieval   rerun the lexical retrievers (random, jaccard, edit, bm25) and compare every
                 ranking and per-task score; recompute Hit@k / RR of the dense and hybrid
                 rankings from the saved rankings.
  2. prompts     rebuild every prompt of every generation run with the settings in its
                 config.json (--dry-run, no model) and compare its SHA-1 with the prompt_sha
                 saved next to the model's answer.
  3. scoring     re-score every saved model output: the predicted line, exact match, edit
                 similarity, and the reference line against the dataset.
  4. report      rerun final_report.py on the saved results and compare every table and
                 report.md with results/final/report (row order of ties is ignored).

    python scripts/verify_results.py            # writes scratch files to results/verify/

Exits with status 1 if any check fails.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rrc.metrics import edit_similarity, exact_match, first_code_line, hit_at_k, reciprocal_rank  # noqa: E402

PY = sys.executable
SCRATCH = ROOT / "results" / "verify"
LEXICAL = ["random", "jaccard", "edit", "bm25"]
RETRIEVAL_RUNS = ["main", "large"]
GENERATION_RUNS = ["main/gen_1024", "main/gen_2048", "main/gen_4096", "large/gen_2048",
                   "budget_fixed/gen_1024", "budget_fixed/gen_2048", "budget_fixed/gen_4096"]

# what a prompt is made of, as saved with each answer and in dry_run.csv
PROMPT_FIELDS = ["prompt_tokens", "infile_tokens", "crossfile_tokens", "n_included", "gold_in_prompt",
                 "gold_rank", "last_truncated", "budget_binds"]

failures: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    if not ok:
        failures.append(name)


def run(*args) -> None:
    res = subprocess.run([PY, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    if res.returncode:
        print(res.stdout[-3000:], res.stderr[-3000:], sep="\n")
        raise SystemExit(f"command failed: {' '.join(map(str, args))}")


def jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def local(path: str, top: str) -> Path:
    """Map a path recorded in config.json (e.g. /vol/final/results/large/...) into this repo."""
    parts = Path(path).parts
    i = len(parts) - 1 - parts[::-1].index(top)
    return ROOT.joinpath(*parts[i:])


# ------------------------------------------------------------------------- 1. retrieval

def verify_retrieval() -> None:
    print("\n1. Retrieval")
    for run_name in RETRIEVAL_RUNS:
        saved_dir = ROOT / "results" / run_name / "retrieval"
        cfg = json.loads((saved_dir / "config.json").read_text())
        out = SCRATCH / f"retrieval_{run_name}"
        run("scripts/run_retrieval.py", "--data", f"data/{run_name}", "--out", out,
            "--methods", *LEXICAL, "--keep-lines", cfg["keep_lines"],
            "--min-candidates", cfg["min_candidates"], "--random-repeats", cfg["random_repeats"],
            "--seed", cfg["seed"])

        saved = {r["id"]: r for r in jsonl(saved_dir / "rankings.jsonl")}
        new = {r["id"]: r for r in jsonl(out / "rankings.jsonl")}
        same = sum(saved[i]["rankings"][m] == new[i]["rankings"][m]
                   for i in new if i in saved for m in LEXICAL)
        total = len(saved) * len(LEXICAL)
        check(f"{run_name}: lexical rankings", same == total and len(new) == len(saved),
              f"{same}/{total} rankings identical")

        cols = ["id", "method", "hit@1", "hit@3", "hit@5", "rr"]
        old_pt = pd.read_csv(saved_dir / "per_task.csv")
        new_pt = pd.read_csv(out / "per_task.csv")
        a = old_pt[old_pt.method.isin(LEXICAL)][cols].sort_values(["id", "method"]).reset_index(drop=True)
        b = new_pt[cols].sort_values(["id", "method"]).reset_index(drop=True)
        ok = len(a) == len(b) and ((a.drop(columns=["id", "method"]) - b.drop(columns=["id", "method"])).abs()
                                    .to_numpy().max() < 1e-9) and (a[["id", "method"]] == b[["id", "method"]]).all().all()
        check(f"{run_name}: lexical per-task Hit@k/RR", ok, f"{len(b)} rows compared")

        neural = old_pt[~old_pt.method.isin(LEXICAL)]
        bad = 0
        for row in neural.to_dict("records"):
            r = saved[row["id"]]
            ranking, gold = r["rankings"][row["method"]], r["gold"]
            want = [hit_at_k(ranking, gold, 1), hit_at_k(ranking, gold, 3), hit_at_k(ranking, gold, 5),
                    reciprocal_rank(ranking, gold)]
            got = [row["hit@1"], row["hit@3"], row["hit@5"], row["rr"]]
            bad += any(abs(x - y) > 1e-9 for x, y in zip(want, got))
        check(f"{run_name}: dense/hybrid Hit@k/RR from saved rankings", bad == 0,
              f"{len(neural) - bad}/{len(neural)} rows agree")



# ---------------------------------------------------------------- 2. prompts, 3. scoring

def verify_generation() -> None:
    print("\n2. Prompts (rebuilt without the model) and 3. scoring")
    for name in GENERATION_RUNS:
        folder = ROOT / "results" / name
        cfg = json.loads((folder / "config.json").read_text())
        data = local(cfg["data"], "data")
        rankings = local(cfg["rankings"], "results")
        out = SCRATCH / "prompts" / name.replace("/", "_")
        args = ["scripts/run_generation.py", "--data", data, "--rankings", rankings, "--out", out,
                "--budget", cfg["budget"], "--infile-max", cfg["infile_max"], "--order", cfg["order"],
                "--token-counter", cfg.get("token_counter", "tiktoken"),
                "--control-seed", cfg.get("control_seed", 0), "--conditions", *cfg["conditions"],
                "--dry-run"]
        if cfg.get("splits"):
            args += ["--splits", *cfg["splits"]]
        if cfg.get("limit"):
            args += ["--limit", cfg["limit"]]
        if cfg.get("top_k"):
            args += ["--top-k", cfg["top_k"]]
        run(*args)

        preds = pd.DataFrame(jsonl(folder / "predictions.jsonl"))
        dry = pd.read_csv(out / "dry_run.csv")
        # The midterm run (results/main) predates prompt_sha; there the prompt's makeup is compared.
        fields = [c for c in PROMPT_FIELDS + ["prompt_sha"] if c in preds.columns]
        m = preds.merge(dry[["id", "condition"] + fields], on=["id", "condition"],
                        how="left", suffixes=("", "_new"))
        agree = pd.Series(True, index=m.index)
        for c in fields:
            old, new = m[c].astype(str).replace({"None": "nan"}), m[f"{c}_new"].astype(str)
            if c == "gold_rank":
                old, new = pd.to_numeric(m[c]).fillna(-1), pd.to_numeric(m[f"{c}_new"]).fillna(-1)
            agree &= old == new
        same = int(agree.sum())
        what = "identical (SHA-1)" if "prompt_sha" in fields else "with identical token counts and snippets"
        check(f"{name}: prompts", same == len(preds) and len(dry) == len(preds),
              f"{same}/{len(preds)} prompts {what}")

        next_line = {}
        for f in data.glob("*.jsonl"):
            next_line.update({s["id"]: s["next_line"] for s in jsonl(f)})
        bad_pred = bad_gt = bad_em = bad_es = 0
        for r in preds.itertuples(index=False):
            pred = first_code_line(r.raw)
            bad_pred += pred != r.pred
            bad_gt += next_line.get(r.id) != r.gt
            bad_em += exact_match(r.pred, r.gt) != r.em
            bad_es += abs(edit_similarity(r.pred, r.gt) - r.es) > 1e-6
        n = len(preds)
        check(f"{name}: scoring", bad_pred + bad_gt + bad_em + bad_es == 0,
              f"{n} answers; mismatches: pred {bad_pred}, reference {bad_gt}, EM {bad_em}, ES {bad_es}")


# ----------------------------------------------------------------------------- 4. report

def verify_report() -> None:
    print("\n4. Final report")
    out = SCRATCH / "report"
    run("scripts/final_report.py", "--retrieval", "results/large/retrieval",
        "--generation", "results/large/gen_2048", "--data", "data/large", "--main", "results/main",
        "--fixed-sweep", "results/budget_fixed", "--out", out)
    saved = ROOT / "results" / "final" / "report"
    files = sorted(p.name for p in saved.iterdir() if p.suffix in {".csv", ".md"})
    for fname in files:
        new = out / fname
        if not new.exists():
            check(f"report: {fname}", False, "not regenerated")
            continue
        a = sorted(saved.joinpath(fname).read_text().splitlines())
        b = sorted(new.read_text().splitlines())
        diff = len(set(a) ^ set(b))
        check(f"report: {fname}", a == b, "identical" if a == b else f"{diff} lines differ")


def main() -> None:
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True)

    verify_retrieval()
    verify_generation()
    verify_report()

    print()
    if failures:
        print(f"VERIFY FAILED: {len(failures)} check(s): " + ", ".join(failures))
        sys.exit(1)
    print("VERIFY PASSED: every saved ranking, prompt, score and report table was reproduced.")


if __name__ == "__main__":
    main()
