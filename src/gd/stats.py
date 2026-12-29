"""AUROC, bootstrap intervals, QWK and cross-validated baselines."""

from __future__ import annotations

from typing import Callable

import numpy as np


def _rank(a: np.ndarray) -> np.ndarray:
    """1-based ranks; ties get the average rank."""
    order = np.argsort(a, kind="mergesort")
    s = a[order]
    ranks = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def auroc(y, x) -> float:
    """P(a random disagreed item scores higher on x than a random agreed one); ties count 1/2."""
    y = np.asarray(y, dtype=bool)
    x = np.asarray(x, dtype=float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rank(x)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bootstrap(stat: Callable[[np.ndarray], float], n: int, *, strata=None,
              n_resamples: int = 2000, alpha: float = 0.05, seed: int = 13) -> tuple[float, float, float]:
    """(point, lo, hi) percentile interval, resampling item indices (within strata if given)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    groups = None
    if strata is not None:
        strata = np.asarray(strata)
        groups = [idx[strata == g] for g in np.unique(strata)]
    point = stat(idx)
    vals = []
    for _ in range(n_resamples):
        s = rng.integers(0, n, n) if groups is None else np.concatenate([rng.choice(g, len(g)) for g in groups])
        v = stat(s)
        if not np.isnan(v):
            vals.append(v)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def auroc_ci(y, x, **kw):
    y, x = np.asarray(y), np.asarray(x, dtype=float)
    return bootstrap(lambda s: auroc(y[s], x[s]), len(y), **kw)


def auroc_diff_ci(y, x1, x2, **kw):
    """AUROC(x1) - AUROC(x2) on the same items, paired resampling."""
    y, x1, x2 = np.asarray(y), np.asarray(x1, dtype=float), np.asarray(x2, dtype=float)
    return bootstrap(lambda s: auroc(y[s], x1[s]) - auroc(y[s], x2[s]), len(y), **kw)


def qwk(a, b, lo: int, hi: int) -> float:
    """Quadratic weighted kappa between two integer score lists on lo..hi."""
    a, b = np.asarray(a, dtype=int) - lo, np.asarray(b, dtype=int) - lo
    k = hi - lo + 1
    obs = np.zeros((k, k))
    np.add.at(obs, (a, b), 1)
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    w = (i - j) ** 2 / (k - 1) ** 2
    exp = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    denom = (w * exp).sum()
    return float(1 - (w * obs).sum() / denom) if denom else float("nan")


def cv_oof_logistic(X, y, strata, folds: int = 5, seed: int = 13) -> np.ndarray:
    """Out-of-fold P(disagree) from a standardised logistic regression, folds
    stratified by stratum x outcome. Used for the baselines and the combined model."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    key = np.array([f"{s}|{t}" for s, t in zip(strata, y)])
    oof = np.full(len(y), np.nan)
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, key):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof
