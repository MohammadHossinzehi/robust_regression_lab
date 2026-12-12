"""Robust simple (one predictor) regression: Theil Sen and Siegel's repeated median."""

from __future__ import annotations

import numpy as np

from ._core import Fit
from .scale import mad


def _xy(x, y):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.size != y.size:
        raise ValueError("x and y differ in length")
    if np.unique(x).size < 2:
        raise ValueError("need at least two distinct x values")
    return x, y


def pairwise_slopes(x, y) -> np.ndarray:
    """All slopes (yj - yi) / (xj - xi) over pairs with distinct x."""
    x, y = _xy(x, y)
    i, j = np.triu_indices(x.size, 1)
    dx = x[j] - x[i]
    keep = dx != 0
    return (y[j] - y[i])[keep] / dx[keep]


def fit_theil_sen(x, y) -> Fit:
    """Median of pairwise slopes; intercept = median(y - b x). Breakdown about 29.3 percent."""
    x, y = _xy(x, y)
    b = float(np.median(pairwise_slopes(x, y)))
    a = float(np.median(y - b * x))
    r = y - a - b * x
    return Fit("theil_sen", np.array([a, b]), True, scale=mad(r, center=0.0))


def fit_repeated_median(x, y) -> Fit:
    """Siegel's repeated median: slope = med_i med_{j: xj != xi} slope_ij. Breakdown 50 percent."""
    x, y = _xy(x, y)
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.where(dx != 0, dy / dx, np.nan)
    b = float(np.median(np.nanmedian(S, axis=1)))
    a = float(np.median(y - b * x))
    r = y - a - b * x
    return Fit("repeated_median", np.array([a, b]), True, scale=mad(r, center=0.0))
