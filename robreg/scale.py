"""Robust scale estimators: MAD, Rousseeuw and Croux Qn and Sn, and the M scale."""

from __future__ import annotations

import math

import numpy as np

from ._core import norm_ppf

MAD_CONSTANT = 1.0 / norm_ppf(0.75)                       # 1.482602...
QN_CONSTANT = 1.0 / (math.sqrt(2.0) * norm_ppf(5.0 / 8.0))  # 2.219144...
SN_CONSTANT = 1.1926


def mad(x, center=None, normalize: bool = True) -> float:
    """Median absolute deviation, Gaussian consistent when normalize is true."""
    x = np.asarray(x, dtype=float).ravel()
    m = np.median(x) if center is None else center
    v = float(np.median(np.abs(x - m)))
    return v * MAD_CONSTANT if normalize else v


def qn(x) -> float:
    """Qn = d * k-th order statistic of the pairwise distances |xi - xj|, i < j,
    with k = C(h, 2), h = floor(n/2) + 1. Exact O(n^2) evaluation; 50 percent breakdown
    and 82 percent Gaussian efficiency."""
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if n < 2:
        raise ValueError("need at least two observations")
    i, j = np.triu_indices(n, 1)
    d = np.abs(x[i] - x[j])
    h = n // 2 + 1
    k = h * (h - 1) // 2
    return QN_CONSTANT * float(np.partition(d, k - 1)[k - 1])


def sn(x) -> float:
    """Sn = c * lomed_i himed_j |xi - xj|. Exact O(n^2) evaluation; 50 percent breakdown."""
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if n < 2:
        raise ValueError("need at least two observations")
    D = np.abs(x[:, None] - x[None, :])
    inner = np.partition(D, n // 2, axis=1)[:, n // 2]          # high median over j
    lo = (n + 1) // 2 - 1                                       # low median over i
    return SN_CONSTANT * float(np.partition(inner, lo)[lo])


def m_scale(r, loss, b: float, s0=None, tol: float = 1e-12, max_iter: int = 500) -> float:
    """Solve mean(rho(r / s)) = b for s by the monotone fixed point s <- s sqrt(mean rho / b)."""
    r = np.asarray(r, dtype=float).ravel()
    if np.mean(r == 0.0) >= 1.0 - b:      # an exact fit of enough points: scale collapses
        return 0.0
    s = mad(r, center=0.0) if s0 is None else float(s0)
    if s <= 0:
        s = float(np.mean(np.abs(r))) or 1.0
    for _ in range(max_iter):
        s_new = s * math.sqrt(float(np.mean(loss.rho(r / s))) / b)
        if abs(s_new - s) <= tol * s:
            return s_new
        s = s_new
    return s
