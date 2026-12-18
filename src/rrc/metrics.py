"""Retrieval metrics, completion metrics and paired significance tests."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

# ------------------------------------------------------------------ retrieval

def hit_at_k(ranking: Sequence[int], gold: int, k: int) -> float:
    """1.0 if the gold candidate is within the top k (RepoBench's accuracy@k), else 0.0."""
    return 1.0 if gold in ranking[:k] else 0.0


def reciprocal_rank(ranking: Sequence[int], gold: int) -> float:
    try:
        return 1.0 / (list(ranking).index(gold) + 1)
    except ValueError:
        return 0.0


def random_expectation(n_candidates: int, k: int) -> tuple[float, float]:
    """Exact expected (Hit@k, RR) for a uniformly random ranking of n candidates."""
    n = n_candidates
    harmonic = sum(1.0 / i for i in range(1, n + 1))
    return min(k, n) / n, harmonic / n


# ----------------------------------------------------------------- completion

def _scan_code_line(text: str) -> str | None:
    """First line that is not blank, a comment or part of a docstring; None if there is none."""
    in_doc = False
    for line in text.lstrip("\n").split("\n"):
        s = line.strip()
        if not s:
            continue
        if not in_doc and (s.startswith('"""') or s.startswith("'''")):
            # a one-line docstring like """foo""" opens and closes on the same line
            if not (len(s) >= 6 and s.endswith(s[:3])):
                in_doc = True
            continue
        if in_doc:
            if s.endswith('"""') or s.endswith("'''"):
                in_doc = False
            continue
        if s.startswith("#"):
            continue
        return line
    return None


def first_code_line(text: str) -> str:
    """First line of generated text that is not blank and not a comment / docstring line
    (falls back to the first line). Mirrors RepoBench's post-processing for Python."""
    line = _scan_code_line(text)
    if line is not None:
        return line
    lines = text.lstrip("\n").split("\n")
    return lines[0] if lines else ""


def has_complete_code_line(text: str) -> bool:
    """True once `text` holds a finished (newline-terminated) code line.

    Used to stop generation early. Decoding is greedy, so tokens generated after this point
    cannot change what `first_code_line` returns: the prediction is identical, only faster.
    """
    body = text.lstrip("\n")
    cut = body.rfind("\n")
    return cut >= 0 and _scan_code_line(body[:cut]) is not None


def exact_match(pred: str, gt: str) -> float:
    """Whitespace-insensitive exact match, as in RepoBench (pred.split() == gt.split())."""
    return 1.0 if pred.split() == gt.split() else 0.0


def edit_similarity(pred: str, gt: str) -> float:
    """Levenshtein-style similarity in [0, 100] (RepoBench's fuzz.ratio)."""
    from rapidfuzz import fuzz
    return float(fuzz.ratio(pred.strip(), gt.strip()))


# ----------------------------------------------------------- significance tests

def mcnemar_exact(a: Sequence[float], b: Sequence[float]) -> dict:
    """Exact McNemar test for paired binary outcomes (e.g. EM or Hit@1 of two methods).

    Returns counts of discordant pairs (a_only, b_only) and the two-sided p-value.
    """
    from scipy.stats import binomtest

    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(~a & b))
    n = a_only + b_only
    p = 1.0 if n == 0 else float(binomtest(min(a_only, b_only), n, 0.5).pvalue)
    return {"a_only": a_only, "b_only": b_only, "p_value": p}


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10_000,
                     seed: int = 0, alpha: float = 0.05) -> dict:
    """Mean difference (a - b) with a percentile bootstrap CI over paired samples."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    n = len(d)
    if n == 0:
        return {"diff": math.nan, "lo": math.nan, "hi": math.nan}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi)}


def mean_ci(x: Sequence[float], n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Mean with a percentile bootstrap CI."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return {"mean": math.nan, "lo": math.nan, "hi": math.nan}
    rng = np.random.default_rng(seed)
    boots = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi)}


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (for several method-vs-baseline comparisons)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


# ------------------------------------------------------------------- power analysis

def mcnemar_sample_size(p_discordant: float, delta: float, alpha: float = 0.05,
                        power: float = 0.8) -> float:
    """Paired tasks needed for a two-sided McNemar test to detect an accuracy difference
    `delta` (as a fraction) when a share `p_discordant` of tasks disagree (Connor, 1987)."""
    from scipy.stats import norm

    delta = abs(delta)
    if delta == 0 or p_discordant <= delta ** 2:
        return math.inf
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    return (za * math.sqrt(p_discordant) + zb * math.sqrt(p_discordant - delta ** 2)) ** 2 / delta ** 2


def mcnemar_mde(p_discordant: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest accuracy difference (fraction) a two-sided McNemar test on `n` paired tasks
    detects with the given power, when a share `p_discordant` of tasks disagree."""
    if n <= 0 or p_discordant <= 0:
        return math.inf
    lo, hi = 1e-6, math.sqrt(p_discordant) - 1e-9
    if mcnemar_sample_size(p_discordant, hi, alpha, power) > n:
        return math.inf
    for _ in range(100):
        mid = (lo + hi) / 2
        if mcnemar_sample_size(p_discordant, mid, alpha, power) > n:
            lo = mid
        else:
            hi = mid
    return hi
