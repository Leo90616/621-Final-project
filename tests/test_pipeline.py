"""End-to-end: fixture -> retrieval -> generation (mock model) -> analysis, as subprocesses."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from fixture_data import write_fixture

ROOT = Path(__file__).resolve().parent.parent


def run(*args):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_end_to_end(tmp_path):
    data = write_fixture(tmp_path / "data", n_per_split=10, seed=2)
    ret = tmp_path / "retrieval"
    run("scripts/run_retrieval.py", "--data", str(data), "--out", str(ret),
        "--offline-test-encoder", "--random-repeats", "20")
    summary = pd.read_csv(ret / "summary.csv")
    assert {"bm25", "dense", "hybrid", "random(x20)"} <= set(summary["method"])

    gens = []
    for budget in (200, 400):
        g = tmp_path / f"gen_{budget}"
        args = ["scripts/run_generation.py", "--data", str(data), "--rankings",
                str(ret / "rankings.jsonl"), "--out", str(g), "--budget", str(budget),
                "--infile-max", str(budget // 2), "--backend", "mock", "--token-counter", "approx",
                "--cache", str(tmp_path / "cache.sqlite")]
        run(*args)
        n_rows = sum(1 for _ in open(g / "predictions.jsonl"))
        run(*args)  # resume: nothing is generated twice
        assert sum(1 for _ in open(g / "predictions.jsonl")) == n_rows
        gens.append(g)

    pred = pd.read_json(gens[0] / "predictions.jsonl", lines=True)
    cross = pred[pred["split"] != "in_file"]
    # The mock model is right iff the nearest snippet is the gold one, so the oracle
    # condition must be perfect and no-retrieval must score zero.
    assert cross.loc[cross["condition"] == "oracle", "em"].mean() == 1.0
    assert cross.loc[cross["condition"] == "none", "em"].mean() == 0.0
    assert (pred.loc[pred["condition"] == "none", "n_included"] == 0).all()
    assert (pred["prompt_tokens"] <= pred["budget"]).all()

    rep = tmp_path / "report"
    run("scripts/analyze.py", "--retrieval", str(ret), "--generation", *map(str, gens),
        "--out", str(rep))
    for f in ("report.md", "fig_retrieval.png", "fig_generation.png", "fig_retrieval_to_em.png",
              "fig_budget.png", "retrieval_to_em.csv"):
        assert (rep / f).exists(), f
    cfg = json.loads((gens[0] / "config.json").read_text())
    assert cfg["generator"]["name"] == "mock"


def test_batching_does_not_mix_up_rows(tmp_path):
    data = write_fixture(tmp_path / "data", n_per_split=8, seed=4)
    ret = tmp_path / "retrieval"
    run("scripts/run_retrieval.py", "--data", str(data), "--out", str(ret),
        "--offline-test-encoder", "--methods", "random", "bm25", "jaccard")
    preds = {}
    for bs in (1, 3):
        g = tmp_path / f"gen_bs{bs}"
        run("scripts/run_generation.py", "--data", str(data), "--rankings", str(ret / "rankings.jsonl"),
            "--out", str(g), "--budget", "300", "--infile-max", "150", "--backend", "mock",
            "--token-counter", "approx", "--batch-size", str(bs), "--cache", str(g / "c.sqlite"),
            "--conditions", "none", "random", "bm25", "jaccard", "oracle")
        df = pd.read_json(g / "predictions.jsonl", lines=True)
        preds[bs] = df.set_index(["id", "condition"])[["pred", "em", "prompt_tokens"]].sort_index()
    pd.testing.assert_frame_equal(preds[1], preds[3])


def test_reuse_predictions_only_copies_identical_prompts(tmp_path):
    """Main run on a small sample, then a larger sample that shares some task ids. Shared tasks
    with identical content are copied; same ids with different content are regenerated; the
    combined result equals a fresh run on the larger sample."""
    common = ["--budget", "300", "--infile-max", "150", "--backend", "mock", "--token-counter", "approx",
              "--conditions", "none", "random", "bm25", "oracle"]
    small = write_fixture(tmp_path / "small", n_per_split=6, seed=7)
    large = write_fixture(tmp_path / "large", n_per_split=10, seed=7)
    for name, data in (("small", small), ("large", large)):
        run("scripts/run_retrieval.py", "--data", str(data), "--out", str(tmp_path / f"ret_{name}"),
            "--offline-test-encoder", "--methods", "random", "bm25")
    run("scripts/run_generation.py", "--data", str(small), "--rankings", str(tmp_path / "ret_small/rankings.jsonl"),
        "--out", str(tmp_path / "gen_small"), "--cache", str(tmp_path / "c1.sqlite"), *common)

    out = run("scripts/reuse_predictions.py", "--src", str(tmp_path / "gen_small"), "--data", str(large),
              "--rankings", str(tmp_path / "ret_large/rankings.jsonl"), "--out", str(tmp_path / "gen_large"),
              "--conditions", "none", "random", "bm25", "oracle", "--budget", "300", "--infile-max", "150")
    reused = pd.read_json(tmp_path / "gen_large/predictions.jsonl", lines=True)
    # the fixture generator is sequential, so only cross_file_first/0-5 keep identical content
    assert set(reused["id"]) <= {f"cross_file_first/{i}" for i in range(6)}, out
    assert len(reused) == 6 * 4, out
    assert "prompt would differ" in out

    # rerunning the copy is a no-op
    run("scripts/reuse_predictions.py", "--src", str(tmp_path / "gen_small"), "--data", str(large),
        "--rankings", str(tmp_path / "ret_large/rankings.jsonl"), "--out", str(tmp_path / "gen_large"),
        "--conditions", "none", "random", "bm25", "oracle", "--budget", "300", "--infile-max", "150")
    assert len(pd.read_json(tmp_path / "gen_large/predictions.jsonl", lines=True)) == 24

    # finish the large run and compare with a run from scratch
    run("scripts/run_generation.py", "--data", str(large), "--rankings", str(tmp_path / "ret_large/rankings.jsonl"),
        "--out", str(tmp_path / "gen_large"), "--cache", str(tmp_path / "c2.sqlite"), *common)
    run("scripts/run_generation.py", "--data", str(large), "--rankings", str(tmp_path / "ret_large/rankings.jsonl"),
        "--out", str(tmp_path / "gen_fresh"), "--cache", str(tmp_path / "c3.sqlite"), *common)
    cols = ["pred", "em", "prompt_tokens", "gold_in_prompt", "prompt_sha"]
    a = pd.read_json(tmp_path / "gen_large/predictions.jsonl", lines=True).set_index(["id", "condition"])[cols].sort_index()
    b = pd.read_json(tmp_path / "gen_fresh/predictions.jsonl", lines=True).set_index(["id", "condition"])[cols].sort_index()
    pd.testing.assert_frame_equal(a, b)

    # settings must match
    r = subprocess.run([sys.executable, "scripts/reuse_predictions.py", "--src", str(tmp_path / "gen_small"),
                        "--data", str(large), "--rankings", str(tmp_path / "ret_large/rankings.jsonl"),
                        "--out", str(tmp_path / "gen_other"), "--conditions", "none",
                        "--budget", "2048", "--infile-max", "1024"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "differ" in (r.stdout + r.stderr)


def test_report_has_pairwise_families_and_gold_effect(tmp_path):
    data = write_fixture(tmp_path / "data", n_per_split=10, seed=8)
    run("scripts/run_retrieval.py", "--data", str(data), "--out", str(tmp_path / "ret"),
        "--offline-test-encoder", "--methods", "random", "bm25", "dense", "hybrid")
    run("scripts/run_generation.py", "--data", str(data), "--rankings", str(tmp_path / "ret/rankings.jsonl"),
        "--out", str(tmp_path / "gen"), "--budget", "300", "--infile-max", "150", "--backend", "mock",
        "--token-counter", "approx", "--cache", str(tmp_path / "c.sqlite"),
        "--conditions", "none", "random", "bm25", "dense", "hybrid", "oracle")
    run("scripts/analyze.py", "--retrieval", str(tmp_path / "ret"), "--generation", str(tmp_path / "gen"),
        "--out", str(tmp_path / "rep"))
    pw = pd.read_csv(tmp_path / "rep/pairwise_retrievers.csv")
    assert set(pw["family"].str[:2]) == {"1.", "2.", "3."}
    assert {"bm25 vs dense", "bm25 vs hybrid", "dense vs hybrid"} <= set(pw["comparison"])
    ge = pd.read_csv(tmp_path / "rep/gold_effect.csv")
    assert len(ge) >= 2
