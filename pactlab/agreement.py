from __future__ import annotations

import random
from collections import Counter


def raw_agreement(a: list, b: list) -> float | None:
    return sum(x == y for x, y in zip(a, b)) / len(a) if a else None


def cohen_kappa(a: list, b: list, categories: list | None = None, weights: str | None = None) -> float | None:
    n = len(a)
    if n == 0:
        return None
    cats = categories or sorted(set(a) | set(b))
    k = len(cats)
    pos = {c: i for i, c in enumerate(cats)}

    def w(i, j):
        if weights is None:
            return 0.0 if i == j else 1.0
        d = abs(i - j) / (k - 1) if k > 1 else 0.0
        return d if weights == "linear" else d * d

    obs = Counter((pos[x], pos[y]) for x, y in zip(a, b))
    ma, mb = Counter(pos[x] for x in a), Counter(pos[y] for y in b)
    d_obs = sum(w(i, j) * c for (i, j), c in obs.items()) / n
    d_exp = sum(w(i, j) * ma[i] * mb[j] for i in range(k) for j in range(k)) / (n * n)
    if d_exp == 0:
        return None
    return 1.0 - d_obs / d_exp


def confusion(a: list, b: list, categories: list) -> dict:
    c = Counter(zip(a, b))
    return {str(x): {str(y): c[(x, y)] for y in categories} for x in categories}


def cluster_bootstrap_ci(clusters: list[list[tuple]], stat, n_resamples: int = 10_000, alpha: float = 0.05,
                         seed: int = 0):
    if not clusters:
        return [None, None]
    rng = random.Random(seed)
    m = len(clusters)
    vals = []
    for _ in range(n_resamples):
        pairs = [p for _ in range(m) for p in clusters[rng.randrange(m)]]
        v = stat([x for x, _ in pairs], [y for _, y in pairs])
        if v is not None:
            vals.append(v)
    if not vals:
        return [None, None]
    vals.sort()
    return [vals[int((alpha / 2) * len(vals))], vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]]
