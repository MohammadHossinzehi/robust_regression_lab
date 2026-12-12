import itertools

import numpy as np
import pytest

import robreg as rr
from robreg._core import design


def newton_m(X, y, loss, s, iters=200):
    """Independent oracle: damped Newton on sum rho(r / s)."""
    Xd = design(X, True)
    b = np.linalg.lstsq(Xd, y, rcond=None)[0]
    f = lambda b: loss.rho((y - Xd @ b) / s).sum()
    for _ in range(iters):
        u = (y - Xd @ b) / s
        g = -Xd.T @ loss.psi(u) / s
        H = Xd.T @ (Xd * loss.dpsi(u)[:, None]) / s**2 + 1e-12 * np.eye(Xd.shape[1])
        step = np.linalg.solve(H, -g)
        t = 1.0
        while f(b + t * step) > f(b) + 1e-4 * t * g @ step and t > 1e-12:
            t /= 2
        b = b + t * step
        if np.linalg.norm(g) < 1e-12:
            break
    return b


def test_ols_matches_normal_equations():
    X, y, _, _ = rr.contaminated(80, 3, 0.0, seed=1)
    Xd = design(X, True)
    f = rr.fit_ols(X, y)
    assert np.allclose(f.coef_full, np.linalg.solve(Xd.T @ Xd, Xd.T @ y))


@pytest.mark.parametrize("seed", range(4))
def test_huber_known_scale_matches_newton_and_kkt(seed):
    X, y, _, _ = rr.contaminated(70, 2, 0.2, "vertical", seed=seed)
    loss = rr.Huber(1.345)
    f = rr.fit_huber(X, y, scale=1.3)
    assert np.allclose(f.coef_full, newton_m(X, y, loss, 1.3), atol=1e-7)
    Xd = design(X, True)
    kkt = Xd.T @ loss.psi((y - Xd @ f.coef_full) / 1.3)
    assert np.max(np.abs(kkt)) < 1e-6


def test_huber_with_huge_c_is_ols_and_proposal2_equation_holds():
    X, y, _, _ = rr.contaminated(60, 2, 0.1, "vertical", seed=5)
    assert np.allclose(rr.fit_huber(X, y, c=1e6).coef_full, rr.fit_ols(X, y).coef_full, atol=1e-8)
    f = rr.fit_huber(X, y)
    loss = rr.Huber(1.345)
    r = f.residuals(X, y)
    n, p = 60, 3
    beta_c = rr._core.gauss_expect(lambda u: loss.psi(u) ** 2, loss.kinks)
    assert np.sum(loss.psi(r / f.scale) ** 2) == pytest.approx((n - p) * beta_c, rel=1e-8)


def test_lad_location_is_median_and_line_beats_all_pair_fits():
    y = np.random.default_rng(0).standard_cauchy(41)
    f = rr.fit_lad(np.zeros((41, 0)), y)
    assert f.coef_full[0] == pytest.approx(np.median(y), abs=1e-6)
    rng = np.random.default_rng(1)
    x = rng.normal(size=25)
    y = 1 + 2 * x + rng.standard_cauchy(25)
    f = rr.fit_lad(x, y)
    best = min(np.abs(y - (y[i] + (y[j] - y[i]) / (x[j] - x[i]) * (x - x[i]))).sum()
               for i, j in itertools.combinations(range(25), 2))
    assert f.objective == pytest.approx(best, rel=1e-6)   # L1 optimum is a vertex fit


def brute_ts(x, y):
    s = [(y[j] - y[i]) / (x[j] - x[i]) for i, j in itertools.combinations(range(len(x)), 2)
         if x[i] != x[j]]
    return float(np.median(s))


def brute_rm(x, y):
    meds = []
    for i in range(len(x)):
        s = [(y[j] - y[i]) / (x[j] - x[i]) for j in range(len(x)) if x[j] != x[i]]
        meds.append(np.median(s))
    return float(np.median(meds))


@pytest.mark.parametrize("seed", range(5))
def test_theil_sen_and_repeated_median_match_brute_force_with_ties(seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 8, size=23).astype(float)     # many tied x values
    y = 0.5 * x + rng.standard_cauchy(23)
    assert rr.fit_theil_sen(x, y).coef[0] == pytest.approx(brute_ts(x, y), rel=1e-12)
    assert rr.fit_repeated_median(x, y).coef[0] == pytest.approx(brute_rm(x, y), rel=1e-12)


@pytest.mark.parametrize("fit", [rr.fit_theil_sen, rr.fit_repeated_median])
def test_line_estimators_equivariance_and_robustness(fit):
    rng = np.random.default_rng(9)
    x = rng.normal(size=40)
    y = 3 - 2 * x + 0.3 * rng.normal(size=40)
    a = fit(x, y).coef_full
    assert np.allclose(fit(x, y + 1 + 4 * x).coef_full, a + [1, 4])
    assert np.allclose(fit(x, -3 * y).coef_full, -3 * a)
    y[:10] = 100 + rng.normal(size=10)                 # 25 percent outliers
    assert np.allclose(fit(x, y).coef_full, [3, -2], atol=0.6)


def test_line_requires_distinct_x():
    with pytest.raises(ValueError):
        rr.fit_theil_sen([1, 1, 1], [1, 2, 3])
