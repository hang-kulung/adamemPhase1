"""Small dependency-free agreement statistics for judge calibration (usable on Kaggle and locally)."""
from __future__ import annotations

from typing import Optional, Sequence


def agreement(a: Sequence[int], b: Sequence[int]) -> dict[str, Optional[float]]:
    n = len(a)
    if n == 0:
        return {"n": 0, "exact": None, "within_one": None}
    return {"n": n, "exact": sum(x == y for x, y in zip(a, b)) / n,
            "within_one": sum(abs(x - y) <= 1 for x, y in zip(a, b)) / n}


def confusion(a: Sequence[int], b: Sequence[int], k: int = 6) -> list[list[int]]:
    """Rows = first rater (human), columns = second rater (judge)."""
    m = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        m[x][y] += 1
    return m


def weighted_kappa(a: Sequence[int], b: Sequence[int], labels: Sequence[int] = tuple(range(6)),
                   power: int = 2) -> Optional[float]:
    """Cohen's kappa with |i-j|**power disagreement weights (power=2 is quadratic). None if undefined."""
    n, k = len(a), len(labels)
    if n == 0 or k < 2:
        return None
    idx = {v: i for i, v in enumerate(labels)}
    pa, pb = [0.0] * k, [0.0] * k
    obs = 0.0
    for x, y in zip(a, b):
        i, j = idx[x], idx[y]
        pa[i] += 1 / n
        pb[j] += 1 / n
        obs += abs(i - j) ** power / n
    exp = sum(pa[i] * pb[j] * abs(i - j) ** power for i in range(k) for j in range(k))
    return None if exp == 0 else 1 - obs / exp


def _ranks(xs: Sequence[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 2:
        return None
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    if sx == 0 or sy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / (sx * sy)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[Optional[float], Optional[float]]:
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return (max(0.0, c - h), min(1.0, c + h))


def sign_test_p(only_a: int, only_b: int) -> float:
    """Two-sided exact binomial test on the discordant pairs."""
    from math import comb
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n)


def cluster_bootstrap(clusters: dict, b: int = 2000, seed: int = 1337) -> tuple[Optional[float], Optional[float]]:
    """95% percentile CI of the pooled mean, resampling whole clusters (windows) with replacement."""
    import random
    parts = [(sum(v), len(v)) for v in clusters.values() if v]
    if len(parts) < 2:
        return (None, None)
    rng, k, means = random.Random(seed), len(parts), []
    for _ in range(b):
        s = n = 0
        for i in rng.choices(range(k), k=k):
            s += parts[i][0]
            n += parts[i][1]
        means.append(s / n)
    means.sort()
    return (means[int(0.025 * (b - 1))], means[int(0.975 * (b - 1))])


def wilcoxon_p(diffs: Sequence[float]) -> Optional[float]:
    """Two-sided Wilcoxon signed-rank p on paired differences; None if all differences are zero or scipy is absent."""
    d = [x for x in diffs if x != 0]
    if not d:
        return None
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return None
    return float(wilcoxon(d).pvalue)


def auc(pos: Sequence[float], neg: Sequence[float]) -> Optional[float]:
    if not pos or not neg:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))
