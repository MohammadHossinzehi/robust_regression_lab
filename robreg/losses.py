"""Loss functions (rho), their derivatives (psi) and IRLS weights, plus tuning constants
derived numerically from Gaussian integrals instead of copied from tables."""

from __future__ import annotations

import numpy as np

from ._core import gauss_expect


class Huber:
    """Convex Huber loss: quadratic inside [-c, c], linear outside."""

    name = "huber"

    def __init__(self, c: float = 1.345):
        if c <= 0:
            raise ValueError("c must be positive")
        self.c = float(c)

    @property
    def kinks(self):
        return (-self.c, self.c)

    def rho(self, u):
        u = np.asarray(u, dtype=float)
        a = np.abs(u)
        return np.where(a <= self.c, 0.5 * u * u, self.c * a - 0.5 * self.c * self.c)

    def psi(self, u):
        return np.clip(np.asarray(u, dtype=float), -self.c, self.c)

    def dpsi(self, u):
        return (np.abs(np.asarray(u, dtype=float)) <= self.c).astype(float)

    def weight(self, u):
        a = np.abs(np.asarray(u, dtype=float))
        return np.where(a <= self.c, 1.0, self.c / np.maximum(a, 1e-300))


class Bisquare:
    """Tukey bisquare, normalised so that rho is bounded with sup rho = 1."""

    name = "bisquare"

    def __init__(self, c: float = 4.685061):
        if c <= 0:
            raise ValueError("c must be positive")
        self.c = float(c)

    @property
    def kinks(self):
        return (-self.c, self.c)

    def rho(self, u):
        t = (np.asarray(u, dtype=float) / self.c) ** 2
        return np.where(t <= 1.0, 1.0 - (1.0 - t) ** 3, 1.0)

    def psi(self, u):
        u = np.asarray(u, dtype=float)
        t = (u / self.c) ** 2
        return np.where(t <= 1.0, 6.0 * u / self.c**2 * (1.0 - t) ** 2, 0.0)

    def dpsi(self, u):
        t = (np.asarray(u, dtype=float) / self.c) ** 2
        return np.where(t <= 1.0, 6.0 / self.c**2 * (1.0 - t) * (1.0 - 5.0 * t), 0.0)

    def weight(self, u):
        t = (np.asarray(u, dtype=float) / self.c) ** 2
        return np.where(t <= 1.0, 6.0 / self.c**2 * (1.0 - t) ** 2, 0.0)


def gaussian_efficiency(loss) -> float:
    """Asymptotic efficiency of the M estimator relative to least squares at the normal model:
    (E psi')^2 / E psi^2."""
    a = gauss_expect(loss.dpsi, loss.kinks)
    b = gauss_expect(lambda u: loss.psi(u) ** 2, loss.kinks)
    return a * a / b


def expected_rho(loss) -> float:
    return gauss_expect(loss.rho, loss.kinks)


def _bisect(f, lo, hi, iters=200):
    flo = f(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


def bisquare_breakdown_c(bp: float = 0.5) -> float:
    """c such that E[rho_c(Z)] = bp, giving an S estimator with breakdown point bp
    (1.547645 for 50 percent)."""
    if not 0 < bp <= 0.5:
        raise ValueError("breakdown point must be in (0, 0.5]")
    return _bisect(lambda c: expected_rho(Bisquare(c)) - bp, 0.05, 30.0)


def bisquare_efficiency_c(eff: float = 0.95) -> float:
    """c giving the requested Gaussian efficiency (4.685061 for 95 percent)."""
    if not 0 < eff < 1:
        raise ValueError("efficiency must be in (0, 1)")
    return _bisect(lambda c: gaussian_efficiency(Bisquare(c)) - eff, 0.5, 30.0)


def huber_efficiency_c(eff: float = 0.95) -> float:
    """c giving the requested Gaussian efficiency (1.345 for 95 percent)."""
    if not 0.64 < eff < 1:
        raise ValueError("efficiency must be in (2/pi, 1)")
    return _bisect(lambda c: gaussian_efficiency(Huber(c)) - eff, 1e-3, 10.0)
