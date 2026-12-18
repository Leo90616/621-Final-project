"""The different-repository control: donors come from other repositories, are reproducible,
and the prompt holds about as much cross-file text as the random condition."""

import json
import random
import subprocess
import sys
from pathlib import Path

import pandas as pd

from fixture_data import make_samples, write_fixture
from rrc.codetok import TokenCounter
from rrc.controls import donor_context
from rrc.prompts import build_prompt

ROOT = Path(__file__).resolve().parent.parent
COUNTER = TokenCounter("approx")


def pool():
    return [s for rows in make_samples(n_per_split=12, seed=3).values() for s in rows]


def test_donors_come_from_other_repositories_and_reach_the_target():
    tasks = pool()
    by_id = {t["id"]: t for t in tasks}
    for t in tasks[:10]:
        snippets, donor_ids = donor_context(t, tasks, COUNTER, min_tokens=120)
        assert donor_ids and all(by_id[d]["repo_name"] != t["repo_name"] for d in donor_ids)
        total = sum(COUNTER.count(f"# Path: {c['path']}\n{c['snippet'].rstrip()}\n\n") for c in snippets)
        assert total >= 120


def test_donor_choice_is_reproducible_and_ignores_file_order():
    tasks = pool()
    shuffled = tasks[:]
    random.Random(1).shuffle(shuffled)
    t = tasks[5]
    a = donor_context(t, tasks, COUNTER, min_tokens=200)
    b = donor_context(t, shuffled, COUNTER, min_tokens=200)
    assert a == b
    c = donor_context(t, tasks, COUNTER, min_tokens=200, seed=1)
    assert c[1] != a[1]  # another seed picks other donors
    assert donor_context(t, tasks, COUNTER, min_tokens=0) == ([], [])


def test_crossfile_cap_is_respected():
    t = pool()[0]
    full = build_prompt(t, list(range(len(t["context"]))), COUNTER, budget=600, infile_max=200)
    capped = build_prompt(t, list(range(len(t["context"]))), COUNTER, budget=600, infile_max=200,
                          max_crossfile_tokens=60)
    assert capped.crossfile_tokens <= 60 < full.crossfile_tokens
    assert capped.n_tokens < full.n_tokens


def test_other_repo_condition_end_to_end(tmp_path):
    data = write_fixture(tmp_path / "data", n_per_split=10, seed=5)
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=ROOT, capture_output=True, text=True)
    r = run("scripts/run_retrieval.py", "--data", str(data), "--out", str(tmp_path / "ret"),
            "--offline-test-encoder", "--methods", "random", "bm25")
    assert r.returncode == 0, r.stderr
    r = run("scripts/run_generation.py", "--data", str(data), "--rankings", str(tmp_path / "ret/rankings.jsonl"),
            "--out", str(tmp_path / "gen"), "--budget", "300", "--infile-max", "150", "--backend", "mock",
            "--token-counter", "approx", "--cache", str(tmp_path / "c.sqlite"),
            "--conditions", "none", "random", "bm25", "other_repo")
    assert r.returncode == 0, r.stdout + r.stderr
    pred = pd.read_json(tmp_path / "gen/predictions.jsonl", lines=True)
    ctl = pred[pred["condition"] == "other_repo"].set_index("id")
    rnd = pred[pred["condition"] == "random"].set_index("id")
    assert len(ctl) == len(rnd) == 30
    assert ctl["gold"].isna().all() and not ctl["gold_in_prompt"].any()
    # never more cross-file text than random, and close to it
    assert (ctl["crossfile_tokens"] <= ctl["matched_crossfile_tokens"]).all()
    assert (ctl["matched_crossfile_tokens"] == rnd.loc[ctl.index, "crossfile_tokens"]).all()
    assert ctl["crossfile_tokens"].sum() >= 0.85 * rnd["crossfile_tokens"].sum()
    samples = {json.loads(l)["id"]: json.loads(l) for f in data.glob("*.jsonl") for l in open(f)}
    for tid, row in ctl.iterrows():
        assert all(samples[d]["repo_name"] != samples[tid]["repo_name"] for d in row["donor_ids"])

    # needs random rankings
    r = run("scripts/run_generation.py", "--data", str(data), "--rankings", str(tmp_path / "ret/rankings.jsonl"),
            "--out", str(tmp_path / "gen2"), "--budget", "300", "--infile-max", "150", "--backend", "mock",
            "--token-counter", "approx", "--cache", str(tmp_path / "c.sqlite"), "--conditions", "other_repo",
            "--dry-run")
    assert r.returncode == 0, r.stderr


def test_final_report_end_to_end(tmp_path):
    """Main run -> larger sample with reuse and the control -> fixed in-file sweep -> final report."""
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=ROOT, capture_output=True, text=True)

    def ok(r):
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    main, large = write_fixture(tmp_path / "main", n_per_split=6, seed=7), write_fixture(tmp_path / "large", n_per_split=12, seed=7)
    (large / "in_file.jsonl").unlink()
    g = ["--backend", "mock", "--token-counter", "approx", "--cache", str(tmp_path / "c.sqlite")]
    ok(run("scripts/run_retrieval.py", "--data", str(main), "--out", str(tmp_path / "rm"), "--offline-test-encoder",
           "--methods", "random", "bm25", "dense", "hybrid"))
    for b in (200, 400):
        ok(run("scripts/run_generation.py", "--data", str(main), "--rankings", str(tmp_path / "rm/rankings.jsonl"),
               "--out", str(tmp_path / f"res_main/gen_{b}"), "--budget", str(b), "--infile-max", str(b // 2), *g,
               "--conditions", "none", "random", "bm25", "dense", "hybrid", "oracle"))
    ok(run("scripts/run_retrieval.py", "--data", str(large), "--out", str(tmp_path / "rl"), "--offline-test-encoder",
           "--methods", "random", "bm25", "dense", "hybrid"))
    conds = ["none", "random", "bm25", "dense", "hybrid", "oracle", "other_repo"]
    out = ok(run("scripts/reuse_predictions.py", "--src", str(tmp_path / "res_main/gen_400"), "--data", str(large),
                 "--rankings", str(tmp_path / "rl/rankings.jsonl"), "--out", str(tmp_path / "gen_final"),
                 "--conditions", *conds, "--budget", "400", "--infile-max", "200"))
    assert "copied" in out
    ok(run("scripts/run_generation.py", "--data", str(large), "--rankings", str(tmp_path / "rl/rankings.jsonl"),
           "--out", str(tmp_path / "gen_final"), "--budget", "400", "--infile-max", "200", *g, "--conditions", *conds))
    for b in (200, 400):
        ok(run("scripts/run_generation.py", "--data", str(main), "--rankings", str(tmp_path / "rm/rankings.jsonl"),
               "--out", str(tmp_path / f"fixed/gen_{b}"), "--budget", str(b), "--infile-max", "100", *g,
               "--conditions", "none", "random", "bm25", "oracle", "--splits", "cross_file_first", "cross_file_random"))
    rep = tmp_path / "report"
    ok(run("scripts/final_report.py", "--retrieval", str(tmp_path / "rl"), "--generation", str(tmp_path / "gen_final"),
           "--data", str(large), "--main", str(tmp_path / "res_main"), "--fixed-sweep", str(tmp_path / "fixed"),
           "--out", str(rep)))
    text = (rep / "report.md").read_text()
    for section in ("Answers at a glance", "The research question and the controls", "How precise",
                    "Q1. Retrieval quality", "Q2. Completion accuracy", "Q3. Budget", "fixed at",
                    "In-file control", "Data checks", "Different-repository control"):
        assert section in text, section
    for f in ("fig_gain_decomposition.png", "fig_gain_over_none.png", "fig_budget.png",
              "fig_budget_fixed_infile.png", "decision_table.csv", "power.csv", "pairwise.csv"):
        assert (rep / f).exists(), f
    pw = pd.read_csv(rep / "pairwise.csv")
    assert {"random vs other_repo", "other_repo vs none"} <= set(pw["comparison"])
    assert not pw["comparison"].str.contains("other_repo vs random").any()  # never treated as a retriever
    assert "missing task–condition pairs: 0" in text
