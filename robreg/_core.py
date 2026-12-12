"""Shared numerics: Gaussian helpers, design matrices, least squares and the Fit result."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / _SQRT2)


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT2PI


def norm_ppf(p: float) -> float:
    """Standard normal quantile by bisection on erfc (accurate to ~1e-15)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie strictly between 0 and 1")
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return 0.5 * (lo + hi)


def _simpson(f, a: float, b: float, n: int = 4000, gaussian: bool = False) -> float:
    if n % 2:
        n += 1
    x = np.linspace(a, b, n + 1)
    xe = x.copy()                       # evaluate endpoints as one sided limits so that a
    xe[0] += (b - a) * 1e-12            # discontinuity at a kink is not double counted
    xe[-1] -= (b - a) * 1e-12
    y = f(xe)
    if gaussian:
        y = y * np.exp(-0.5 * x * x) / _SQRT2PI
    h = (b - a) / n
    return float(h / 3.0 * (y[0] + y[-1] + 4.0 * y[1:-1:2].sum() + 2.0 * y[2:-1:2].sum()))


def gauss_expect(f, breakpoints=(), limit: float = 12.0) -> float:
    """E[f(Z)] for Z ~ N(0, 1), integrating piecewise between kinks of f."""
    pts = sorted({-limit, limit, *[float(b) for b in breakpoints if -limit < b < limit]})
    return sum(_simpson(f, a, b, gaussian=True) for a, b in zip(pts[:-1], pts[1:]))


def design(X, fit_intercept: bool) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if fit_intercept:
        X = np.column_stack([np.ones(X.shape[0]), X])
    if X.shape[1] == 0:
        raise ValueError("design matrix has no columns")
    return X


def lstsq(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    sw = np.sqrt(np.maximum(w, 0.0))
    return lstsq(X * sw[:, None], y * sw)


def elemental_fit(X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> Optional[np.ndarray]:
    """Exact fit through a random p subset; grows the subset if it is singular."""
    n, p = X.shape
    perm = rng.permutation(n)
    k = p
    while k <= n:
        idx = perm[:k]
        if np.linalg.matrix_rank(X[idx]) == p:
            return lstsq(X[idx], y[idx])
        k += 1
    return None


@dataclass
class Fit:
    """Result of a regression fit. coef_full holds the intercept first when fit_intercept is true."""

    method: str
    coef_full: np.ndarray
    fit_intercept: bool
    scale: float = float("nan")
    weights: Optional[np.ndarray] = None
    n_iter: int = 0
    objective: float = float("nan")
    extra: dict = field(default_factory=dict)

    @property
    def intercept(self) -> float:
        return float(self.coef_full[0]) if self.fit_intercept else 0.0

    @property
    def coef(self) -> np.ndarray:
        return self.coef_full[1:] if self.fit_intercept else self.coef_full

    def predict(self, X) -> np.ndarray:
        return design(X, self.fit_intercept) @ self.coef_full

    def residuals(self, X, y) -> np.ndarray:
        return np.asarray(y, dtype=float) - self.predict(X)

    def outliers(self, X, y, cutoff: float = 2.5) -> np.ndarray:
        """Boolean mask of observations whose standardized residual exceeds cutoff."""
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("this fit has no usable residual scale")
        return np.abs(self.residuals(X, y) / self.scale) > cutoff

    def __repr__(self) -> str:
        c = np.array2string(self.coef_full, precision=4, suppress_small=True)
        return f"Fit(method={self.method!r}, coef_full={c}, scale={self.scale:.4g})"
