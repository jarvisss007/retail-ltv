"""Metrics and the pre-registered bootstrap decision rule (PREREG.md)."""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import average_precision_score

SEED = 20261202
N_BOOT = 2000


def pr_auc(y, p) -> float:
    return float(average_precision_score(y, p))


def normalized_gini(actual, pred) -> float:
    """Gini of `pred` ranking `actual`, scaled so the perfect ranking scores 1."""
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)

    def gini(a, p):
        order = np.lexsort((np.arange(len(p)), -p))
        cum = np.cumsum(a[order]) / a.sum()
        return cum.sum() / len(a) - (len(a) + 1) / (2 * len(a))

    return float(gini(actual, pred) / gini(actual, actual))


def bootstrap_diff(metric: Callable, y, pred_a, pred_b, n: int = N_BOOT, seed: int = SEED) -> dict:
    """Customer-level bootstrap of metric(a) - metric(b). Returns point, CI and verdict."""
    y, a, b = map(np.asarray, (y, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        diffs[i] = metric(y[idx], a[idx]) - metric(y[idx], b[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    verdict = "supported" if lo > 0 else ("baseline wins" if hi < 0 else "not supported (tie)")
    return {"diff": metric(y, a) - metric(y, b), "ci_low": lo, "ci_high": hi, "verdict": verdict}
