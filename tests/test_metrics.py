import numpy as np
import pytest

from rrc.metrics import (edit_similarity, exact_match, first_code_line, hit_at_k, holm,
                         mcnemar_exact, paired_bootstrap, random_expectation, reciprocal_rank)
from rrc.retrievers import RandomRetriever


def test_hit_and_rr():
    r = [3, 0, 2, 1]
    assert hit_at_k(r, 3, 1) == 1.0
    assert hit_at_k(r, 2, 1) == 0.0 and hit_at_k(r, 2, 3) == 1.0
    assert reciprocal_rank(r, 2) == pytest.approx(1 / 3)
    assert reciprocal_rank(r, 9) == 0.0


def test_random_retriever_matches_analytic_expectation():
    n, k, trials = 8, 3, 4000
    rnd = RandomRetriever(seed=1)
    hits = [hit_at_k(rnd.rank("", list(range(n)), key=str(t)), 0, k) for t in range(trials)]
    rrs = [reciprocal_rank(rnd.rank("", list(range(n)), key=str(t)), 0) for t in range(trials)]
    exp_hit, exp_rr = random_expectation(n, k)
    assert np.mean(hits) == pytest.approx(exp_hit, abs=0.03)
    assert np.mean(rrs) == pytest.approx(exp_rr, abs=0.03)


def test_exact_match_ignores_whitespace_only():
    assert exact_match("  x = f(a,  b)", "x = f(a, b)") == 1.0
    assert exact_match("x = f(a,b)", "x = f(a, b)") == 0.0  # tokens differ, as in RepoBench


def test_edit_similarity_range():
    assert edit_similarity("abc", "abc") == 100.0
    assert 0 <= edit_similarity("abc", "xyz") < 50


@pytest.mark.parametrize("text,expected", [
    ("\n    x = 1\n    y = 2", "    x = 1"),
    ("# comment\n  return a", "  return a"),
    ('"""doc\nmore"""\nz = 3', "z = 3"),
    ('"""one line"""\nz = 3', "z = 3"),
    ("", ""),
])
def test_first_code_line(text, expected):
    assert first_code_line(text) == expected


def test_mcnemar_and_holm():
    a = [1] * 30 + [0] * 70
    b = [0] * 30 + [0] * 70
    t = mcnemar_exact(a, b)
    assert (t["a_only"], t["b_only"]) == (30, 0) and t["p_value"] < 1e-6
    assert mcnemar_exact(a, a)["p_value"] == 1.0
    adj = holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])


def test_paired_bootstrap_contains_true_difference():
    rng = np.random.default_rng(0)
    a = rng.random(500)
    b = a - 0.1
    d = paired_bootstrap(a, b)
    assert d["lo"] <= 0.1 <= d["hi"] and d["diff"] == pytest.approx(0.1)


def test_mcnemar_power_matches_hand_calculation():
    from rrc.metrics import mcnemar_mde, mcnemar_sample_size

    # BM25 vs dense in the main run: 18 of 400 tasks disagree, 1.5-point difference
    n = mcnemar_sample_size(18 / 400, 0.015)
    assert 1500 < n < 1650
    # the detectable difference at that n is the difference we put in
    assert abs(mcnemar_mde(18 / 400, round(n)) - 0.015) < 2e-4
    # more tasks -> smaller detectable differences
    assert mcnemar_mde(0.045, 4000) < mcnemar_mde(0.045, 1400) < mcnemar_mde(0.045, 400)
