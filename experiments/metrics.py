"""Answer-quality metrics and significance tests used by the final experiments.

ROUGE-L (Lin, 2004): F-measure of the longest common subsequence of words
between an answer and a reference answer.

Paired bootstrap (Koehn, 2004; Efron and Tibshirani, 1993): resample the
questions with replacement 10,000 times; the 95% interval of the mean
difference and the share of resamples in which the difference changes sign
give a confidence interval and a two-sided p-value.

McNemar's exact test (McNemar, 1947): for a yes/no outcome measured on the
same questions under two systems, only the discordant pairs (b: A right and B
wrong, c: the reverse) carry information; under H0 they split 50/50, so the
p-value is a two-sided binomial tail.

Wilson score interval (Wilson, 1927) for proportions.
"""

from __future__ import annotations

import math
import re

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def rouge_l(candidate: str, reference: str) -> float:
    a, b = tokens(candidate), tokens(reference)
    if not a or not b:
        return 0.0
    # LCS by dynamic programming, one row at a time
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def paired_bootstrap(a: list[float], b: list[float], n: int = 10_000, seed: int = 7) -> dict:
    """Mean of (a - b) with a 95% CI and a two-sided p-value."""
    x = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if len(x) == 0:
        return {"n": 0, "mean_diff": None, "ci95": [None, None], "p": None}
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"n": int(len(x)), "mean_diff": round(float(x.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p": round(float(min(1.0, p)), 4)}


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """Exact McNemar test on paired binary outcomes."""
    b_only = sum(x and not y for x, y in zip(a, b))
    c_only = sum(y and not x for x, y in zip(a, b))
    n = b_only + c_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p": 1.0}
    k = min(b_only, c_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return {"a_only": b_only, "b_only": c_only, "p": round(min(1.0, 2 * tail), 4)}


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(centre - half, 4), round(centre + half, 4))


def macro_f1(gold: list[str], pred: list[str], labels: list[str]) -> float:
    f1s = []
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def percentile(values: list[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 1) if values else None
