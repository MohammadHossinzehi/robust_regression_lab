"""Least squares, least absolute deviations and M estimators fitted by IRLS."""

from __future__ import annotations

import math

import numpy as np

from ._core import Fit, design, gauss_expect, lstsq, wls
from .losses import Huber
from .scale import mad


def irls(X, y, loss, scale, beta0, tol=1e-10, max_iter=500):
    """Iteratively reweighted least squares for sum rho((y - X b) / scale) with fixed scale.
    For losses whose weight psi(u)/u is non increasing in |u| (Huber, bisquare) every step
    is a descent step on the objective."""
    beta = np.asarray(beta0, dtype=float).copy()
    p = X.shape[1]
    w = np.ones(X.shape[0])
    for it in range(1, max_iter + 1):
        w = loss.weight((y - X @ beta) / scale)
        if np.count_nonzero(w > 0) < p:
            break
        beta_new = wls(X, y, w)
        done = np.max(np.abs(beta_new - beta)) <= tol * (1.0 + np.max(np.abs(beta)))
        beta = beta_new
        if done:
            break
    w = loss.weight((y - X @ beta) / scale)
    return beta, w, it


def fit_ols(X, y, fit_intercept=True) -> Fit:
    Xd = design(X, fit_intercept)
    y = np.asarray(y, dtype=float)
    beta = lstsq(Xd, y)
    r = y - Xd @ beta
    n, p = Xd.shape
    s = math.sqrt(float(r @ r) / max(n - p, 1))
    return Fit("ols", beta, fit_intercept, scale=s, weights=np.ones(n), objective=float(r @ r))


def fit_lad(X, y, fit_intercept=True, tol=1e-10, max_iter=2000) -> Fit:
    """L1 regression by IRLS with weights 1 / max(|r|, eps). Breakdown 0 against bad leverage
    points, but resistant to vertical outliers."""
    Xd = design(X, fit_intercept)
    y = np.asarray(y, dtype=float)
    beta = lstsq(Xd, y)
    eps = 1e-9 * (np.median(np.abs(y - np.median(y))) + 1e-300)
    for it in range(1, max_iter + 1):
        r = y - Xd @ beta
        beta_new = wls(Xd, y, 1.0 / np.maximum(np.abs(r), eps))
        done = np.max(np.abs(beta_new - beta)) <= tol * (1.0 + np.max(np.abs(beta)))
        beta = beta_new
        if done:
            break
    r = y - Xd @ beta
    return Fit("lad", beta, fit_intercept, scale=mad(r, center=0.0), n_iter=it,
               objective=float(np.abs(r).sum()))


def fit_m(X, y, loss, scale, beta0=None, fit_intercept=True, tol=1e-10, max_iter=500) -> Fit:
    """Generic M estimator with a fixed, known residual scale."""
    Xd = design(X, fit_intercept)
    y = np.asarray(y, dtype=float)
    if beta0 is None:
        beta0 = fit_lad(X, y, fit_intercept).coef_full
    beta, w, it = irls(Xd, y, loss, float(scale), beta0, tol, max_iter)
    r = y - Xd @ beta
    return Fit(f"m_{loss.name}", beta, fit_intercept, scale=float(scale), weights=w, n_iter=it,
               objective=float(loss.rho(r / scale).sum()))


def fit_huber(X, y, c=1.345, scale="proposal2", fit_intercept=True, tol=1e-10,
              max_iter=1000) -> Fit:
    """Huber regression.

    scale = "mad": scale fixed at the normalised MAD of LAD residuals, then IRLS.
    scale = "proposal2": Huber's Proposal 2, solving jointly for coefficients and the scale s with
        sum psi(r/s)^2 = (n - p) E[psi(Z)^2].
    scale = float: a known scale.
    """
    loss = Huber(c)
    Xd = design(X, fit_intercept)
    y = np.asarray(y, dtype=float)
    n, p = Xd.shape
    start = fit_lad(X, y, fit_intercept)
    if scale == "mad" or isinstance(scale, (int, float)):
        s = start.scale if scale == "mad" else float(scale)
        out = fit_m(X, y, loss, s, start.coef_full, fit_intercept, tol, max_iter)
        out.method = "huber"
        return out
    if scale != "proposal2":
        raise ValueError("scale must be 'mad', 'proposal2' or a number")
    beta_c = gauss_expect(lambda u: loss.psi(u) ** 2, loss.kinks)
    beta, s = start.coef_full, start.scale or 1.0
    for it in range(1, max_iter + 1):
        r = y - Xd @ beta
        s_new = s * math.sqrt(float(np.sum(loss.psi(r / s) ** 2)) / ((n - p) * beta_c))
        beta_new = wls(Xd, y, loss.weight(r / s_new))
        done = (np.max(np.abs(beta_new - beta)) <= tol * (1 + np.max(np.abs(beta)))
                and abs(s_new - s) <= tol * s)
        beta, s = beta_new, s_new
        if done:
            break
    r = y - Xd @ beta
    return Fit("huber", beta, fit_intercept, scale=s, weights=loss.weight(r / s), n_iter=it,
               objective=float(loss.rho(r / s).sum()))
