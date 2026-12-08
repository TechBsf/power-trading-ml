"""Point, probabilistic and statistical-significance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def mae(y, f) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(f))))


def rmse(y, f) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(f)) ** 2)))


def smape(y, f) -> float:
    y, f = np.asarray(y), np.asarray(f)
    den = (np.abs(y) + np.abs(f)) / 2
    ok = den > 1e-6
    return float(np.mean(np.abs(y - f)[ok] / den[ok]) * 100)


def pinball(y, q, alpha: float) -> float:
    d = np.asarray(y) - np.asarray(q)
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def coverage(y, lo, hi) -> float:
    y = np.asarray(y)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))))


def diebold_mariano(y: pd.Series, f1: pd.Series, f2: pd.Series) -> tuple[float, float]:
    """Multivariate DM test of Ziel & Weron (2018) on daily L1 loss differentials.

    H0: forecast 1 is not less accurate than forecast 2. A small p-value means f2 is
    significantly better than f1 (one-sided).
    """
    d = (np.abs(y - f1) - np.abs(y - f2)).groupby(y.index.date).mean().to_numpy()
    n = len(d)
    stat = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    return float(stat), float(1 - stats.norm.cdf(stat))
