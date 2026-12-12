"""High breakdown regression: LMS, FAST LTS, Fast S, MM and RANSAC."""

from __future__ import annotations

import itertools
import math

import numpy as np

from ._core import Fit, design, lstsq, norm_cdf, norm_pdf, norm_ppf, wls
from .losses import Bisquare, bisquare_breakdown_c, bisquare_efficiency_c
from .mestimators import fit_ols, irls
from .scale import mad, m_scale


# ==== helpers

def _trimmed_consistency(frac: float) -> float:
    """Factor turning mean of the smallest frac share of squared N(0, s^2) residuals into s^2."""
    if frac >= 1.0:
        return 1.0
    q = norm_ppf(0.5 + frac / 2.0)
    return 1.0 / (1.0 - 2.0 * q * norm_pdf(q) / frac)


def _reweighted(Xd, y, beta, scale, cutoff, fit_intercept, method, extra):
    """One step reweighted least squares with hard rejection |r / scale| > cutoff."""
    r = y - Xd @ beta
    w = (np.abs(r) <= cutoff * scale).astype(float) if scale > 0 else (r == 0).astype(float)
    p = Xd.shape[1]
    if w.sum() <= p:
        return Fit(method, beta, fit_intercept, scale=scale, weights=w, extra=extra)
    b = wls(Xd, y, w)
    r = y - Xd @ b
    frac = 2.0 * norm_cdf(cutoff) - 1.0
    s = math.sqrt(float(np.sum(w * r * r)) / (w.sum() - p) * _trimmed_consistency(frac))
    return Fit(method, b, fit_intercept, scale=s, weights=w, extra=extra)


def _starts(n, p, n_starts, rng, exhaustive_limit=None):
    """Yield elemental index sets; exhaustive when C(n, p) is small enough."""
    if exhaustive_limit and math.comb(n, p) <= exhaustive_limit:
        for idx in itertools.combinations(range(n), p):
            yield np.array(idx)
        return
    for _ in range(n_starts):
        yield rng.choice(n, p, replace=False)


def _solve_subset(Xd, y, idx):
    A = Xd[idx]
    if np.linalg.matrix_rank(A) < Xd.shape[1]:
        return None
    return np.linalg.solve(A, y[idx]) if A.shape[0] == A.shape[1] else lstsq(A, y[idx])


# ==== LMS

def shorth(v, h: int):
    """Shortest interval containing h of the values: returns (midpoint, half width)."""
    v = np.sort(np.asarray(v, dtype=float))
    widths = v[h - 1:] - v[: v.size - h + 1]
    i = int(np.argmin(widths))
    return 0.5 * (v[i] + v[i + h - 1]), 0.5 * float(widths[i])


def fit_lms(X, y, fit_intercept=True, n_starts=3000, seed=0, adjust_intercept=True) -> Fit:
    """Least median of squares (Rousseeuw 1984) by elemental resampling. When an intercept is
    fitted, the intercept for each candidate slope is optimised exactly as the midpoint of the
    shortest half of the partial residuals."""
    Xd = design(X, fit_intercept)
    y = np.asarray(y, dtype=float)
    n, p = Xd.shape
    h = n // 2 + (p + 1) // 2
    rng = np.random.default_rng(seed)
    best, best_obj = None, np.inf
    for idx in _starts(n, p, n_starts, rng, exhaustive_limit=n_starts):
        beta = _solve_subset(Xd, y, idx)
        if beta is None:
            continue
        if fit_intercept and adjust_intercept:
            e = y - Xd[:, 1:] @ beta[1:]
            mid, half = shorth(e, h)
            beta = beta.copy()
            beta[0] = mid
            obj = half * half
        else:
            r = y - Xd @ beta
            obj = float(np.partition(r * r, h - 1)[h - 1])
        if obj < best_obj:
            best, best_obj = beta, obj
    s0 = 1.4826 * (1.0 + 5.0 / max(n - p, 1)) * math.sqrt(best_obj)
    return Fit("lms", best, fit_intercept, scale=s0, objective=best_obj, extra={"h": h})


# ==== LTS

def lts_objective(r, h: int) -> float:
    r2 = np.asarray(r, dtype=float) ** 2
    return float(np.sum(np.partition(r2, h - 1)[:h]))


def c_step(Xd, y, beta, h):
    """Concentration step: refit by least squares on the h smallest squared residuals.
    The LTS objective never increases (Rousseeuw and Van Driessen 2006, Theorem 1)."""
    r = y - Xd @ beta
    H = np.argpartition(r * r, h - 1)[:h]
    return lstsq(Xd[H], y[H])


def fit_lts(X, y, h=None, fit_intercept=True, n_starts=500, n_keep=10, initial_csteps=2,
            max_csteps=200, reweight=True, cutoff=2.5, seed=0) -> Fit:
    """FAST LTS. Elemental starts, two C steps each, the n_keep best iterated to convergence.
    Returns the reweighted least squares fit (hard rejection at cutoff) unless reweight is false;
    the raw LTS solution is kept in extra['raw']."""
    Xd = design(X, fit_intercept)
    y = np.asarray(y, dtype=float)
    n, p = Xd.shape
    h = (n + p + 1) // 2 if h is None else int(h)
    if not p <= h <= n:
        raise ValueError("h must satisfy p <= h <= n")
    rng = np.random.default_rng(seed)
    cands = []
    for idx in _starts(n, p, n_starts, rng, exhaustive_limit=n_starts):
        beta = _solve_subset(Xd, y, idx)
        if beta is None:
            continue
        for _ in range(initial_csteps):
            beta = c_step(Xd, y, beta, h)
        cands.append((lts_objective(y - Xd @ beta, h), beta))
    cands.sort(key=lambda t: t[0])
    best_obj, best = np.inf, None
    for obj, beta in cands[:n_keep]:
        for _ in range(max_csteps):
            nb = c_step(Xd, y, beta, h)
            nobj = lts_objective(y - Xd @ nb, h)
            if nobj >= obj * (1 - 1e-14):
                break
            beta, obj = nb, nobj
        if obj < best_obj:
            best_obj, best = obj, beta
    s_raw = math.sqrt(best_obj / h * _trimmed_consistency(h / n))
    raw = Fit("lts_raw", best, fit_intercept, scale=s_raw, objective=best_obj, extra={"h": h})
    if not reweight:
        return raw
    out = _reweighted(Xd, y, best, s_raw, cutoff, fit_intercept, "lts", {"raw": raw, "h": h})
    out.objective = best_obj
    return out


def exact_lts(X, y, h=None, fit_intercept=True) -> Fit:
    """Global LTS optimum by enumerating every h subset. Only for tiny n; used as a test oracle."""
    Xd = design(X, fit_intercept)
    y = np.asarray(y, dtype=float)
    n, p = Xd.shape
    h = (n + p + 1) // 2 if h is None else int(h)
    if math.comb(n, h) > 300_000:
        raise ValueError("too many subsets for exhaustive search")
    best_obj, best = np.inf, None
    for H in itertools.combinations(range(n), h):
        H = list(H)
        if np.linalg.matrix_rank(Xd[H]) < p:
            continue
        b = lstsq(Xd[H], y[H])
        obj = float(np.sum((y[H] - Xd[H] @ b) ** 2))
        if obj < best_obj:
            best_obj, best = obj, b
    return Fit("lts_exact", best, fit_intercept, objective=best_obj, extra={"h": h})


# ==== S and MM

def fit_s(X, y, fit_intercept=True, bp=0.5, n_starts=500, n_refine=2, n_best=5,
          max_iter=500, tol=1e-10, seed=0) -> Fit:
    """Fast S estimator (Salibian Barrera and Yohai 2006) with bisquare rho.
    Minimises the M scale s(beta) solving mean(rho(r / s)) = bp."""
    Xd = design(X, fit_intercept)
    y = np.asarray(y, dtype=float)
    n, p = Xd.shape
    loss = Bisquare(bisquare_breakdown_c(bp))
    b = bp
    rng = np.random.default_rng(seed)

    def refine(beta, s, steps):
        for it in range(steps):
            r = y - Xd @ beta
            if s <= 0:
                return beta, 0.0, it
            s = s * math.sqrt(float(np.mean(loss.rho(r / s))) / b)
            w = loss.weight(r / s)
            if np.count_nonzero(w > 0) < p:
                return beta, s, it
            nb = wls(Xd, y, w)
            done = np.max(np.abs(nb - beta)) <= tol * (1 + np.max(np.abs(beta)))
            beta = nb
            if done:
                return beta, s, it + 1
        return beta, s, steps

    cands = []
    for idx in _starts(n, p, n_starts, rng, exhaustive_limit=n_starts):
        beta = _solve_subset(Xd, y, idx)
        if beta is None:
            continue
        r = y - Xd @ beta
        s = mad(r, center=0.0)
        if s == 0:
            s = m_scale(r, loss, b)
            if s == 0:      # more than half the data fitted exactly: S solution found
                return Fit("s", beta, fit_intercept, scale=0.0, weights=(r == 0).astype(float),
                           objective=0.0)
        beta, s, _ = refine(beta, s, n_refine)
        cands.append((m_scale(y - Xd @ beta, loss, b, s0=s), beta))
    cands.sort(key=lambda t: t[0])
    best = (np.inf, None, 0)
    for s, beta in cands[:n_best]:
        beta, s, it = refine(beta, s, max_iter)
        s = m_scale(y - Xd @ beta, loss, b, s0=s)
        if s < best[0]:
            best = (s, beta, it)
    s, beta, it = best
    r = y - Xd @ beta
    return Fit("s", beta, fit_intercept, scale=s, weights=loss.weight(r / s), n_iter=it,
               objective=s, extra={"c": loss.c, "b": b})


def fit_mm(X, y, fit_intercept=True, eff=0.95, bp=0.5, seed=0, tol=1e-10, max_iter=500,
           **s_kwargs) -> Fit:
    """MM estimator (Yohai 1987): S estimate for a high breakdown start and scale, then an
    efficient bisquare M step with that scale held fixed."""
    S = fit_s(X, y, fit_intercept, bp=bp, seed=seed, **s_kwargs)
    if S.scale == 0:
        S.method = "mm"
        return S
    Xd = design(X, fit_intercept)
    y = np.asarray(y, dtype=float)
    loss = Bisquare(bisquare_efficiency_c(eff))
    beta, w, it = irls(Xd, y, loss, S.scale, S.coef_full, tol, max_iter)
    r = y - Xd @ beta
    return Fit("mm", beta, fit_intercept, scale=S.scale, weights=w, n_iter=it,
               objective=float(loss.rho(r / S.scale).sum()), extra={"s_fit": S, "c": loss.c})


# ==== RANSAC

def fit_ransac(X, y, fit_intercept=True, threshold=None, max_trials=2000, confidence=0.99,
               seed=0) -> Fit:
    """RANSAC (Fischler and Bolles 1981): minimal samples, consensus counting, adaptive trial
    count N = log(1 - confidence) / log(1 - w^p), least squares refit on the consensus set."""
    Xd = design(X, fit_intercept)
    y = np.asarray(y, dtype=float)
    n, p = Xd.shape
    if threshold is None:
        threshold = float(np.median(np.abs(y - np.median(y))))
    rng = np.random.default_rng(seed)
    best_mask, best_key = None, (-1, np.inf)
    needed, t = max_trials, 0
    while t < min(needed, max_trials):
        t += 1
        idx = rng.choice(n, p, replace=False)
        beta = _solve_subset(Xd, y, idx)
        if beta is None:
            continue
        r = np.abs(y - Xd @ beta)
        mask = r <= threshold
        key = (int(mask.sum()), float(np.sum(r[mask] ** 2)))
        if key[0] > best_key[0] or (key[0] == best_key[0] and key[1] < best_key[1]):
            best_key, best_mask = key, mask
            w_in = key[0] / n
            if w_in >= 1.0:
                needed = t
            elif w_in ** p > 0:
                needed = math.ceil(math.log(1 - confidence) / math.log(1 - w_in ** p))
    if best_mask is None or best_mask.sum() < p:
        out = fit_ols(X, y, fit_intercept)
        out.method = "ransac"
        return out
    beta = lstsq(Xd[best_mask], y[best_mask])
    mask = np.abs(y - Xd @ beta) <= threshold
    if mask.sum() >= p:
        beta = lstsq(Xd[mask], y[mask])
    r = y - Xd @ beta
    s = math.sqrt(float(np.sum(r[mask] ** 2)) / max(mask.sum() - p, 1))
    return Fit("ransac", beta, fit_intercept, scale=s, weights=mask.astype(float), n_iter=t,
               extra={"threshold": threshold, "inliers": int(mask.sum())})
