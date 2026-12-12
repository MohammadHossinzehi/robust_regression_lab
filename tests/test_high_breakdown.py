import itertools

import numpy as np
import pytest

import robreg as rr
from robreg._core import design


# ==== LTS

@pytest.mark.parametrize("seed", range(6))
def test_fast_lts_reaches_exhaustive_optimum(seed):
    X, y, _, _ = rr.contaminated(13, 1, 0.3, "leverage", seed=seed)
    exact = rr.exact_lts(X, y)
    fast = rr.fit_lts(X, y, reweight=False)
    assert fast.objective == pytest.approx(exact.objective, rel=1e-9)
    assert np.allclose(fast.coef_full, exact.coef_full, atol=1e-7)


def test_c_steps_never_increase_objective():
    X, y, _, _ = rr.contaminated(200, 3, 0.3, "leverage", seed=2)
    Xd = design(X, True)
    h = (200 + 4 + 1) // 2
    rng = np.random.default_rng(0)
    for _ in range(20):
        idx = rng.choice(200, 4, replace=False)
        b = np.linalg.solve(Xd[idx], y[idx])
        prev = rr.lts_objective(y - Xd @ b, h)
        for _ in range(15):
            b = rr.c_step(Xd, y, b, h)
            cur = rr.lts_objective(y - Xd @ b, h)
            assert cur <= prev * (1 + 1e-12)
            prev = cur


# ==== LMS

def test_shorth_matches_brute_force():
    rng = np.random.default_rng(0)
    for n in [5, 10, 31]:
        v = rng.standard_cauchy(n)
        for h in range(1, n + 1):
            s = np.sort(v)
            best = min(s[i + h - 1] - s[i] for i in range(n - h + 1))
            mid, half = rr.shorth(v, h)
            assert half == pytest.approx(best / 2)
            assert np.sum(np.abs(v - mid) <= half * (1 + 1e-12)) >= h


def test_lms_location_is_globally_optimal():
    y = np.random.default_rng(3).standard_cauchy(21)
    f = rr.fit_lms(np.zeros((21, 0)), y)
    h = 21 // 2 + 1
    best = min(np.sort((y - (a + b) / 2) ** 2)[h - 1] for a, b in itertools.combinations(y, 2))
    assert f.objective == pytest.approx(best, rel=1e-12)


def test_lms_beats_every_elemental_candidate_when_exhaustive():
    X, y, _, _ = rr.contaminated(15, 1, 0.3, "leverage", seed=4)
    f = rr.fit_lms(X, y, adjust_intercept=False)
    Xd = design(X, True)
    h = 15 // 2 + 1
    for idx in itertools.combinations(range(15), 2):
        b = np.linalg.solve(Xd[list(idx)], y[list(idx)])
        assert f.objective <= np.sort((y - Xd @ b) ** 2)[h - 1] + 1e-12
    assert rr.fit_lms(X, y).objective <= f.objective + 1e-12   # intercept adjustment helps


# ==== S and MM

@pytest.mark.parametrize("kind,eps", [("vertical", 0.4), ("leverage", 0.3), ("leverage", 0.45),
                                      ("cluster", 0.35)])
def test_s_search_never_worse_than_truth(kind, eps):
    """The Fast S search must find an M scale no larger than the one at the true coefficients;
    when it is strictly smaller the bias is a property of the S objective, not the search."""
    for seed in range(3):
        X, y, beta, _ = rr.contaminated(100, 2, eps, kind, seed=seed)
        S = rr.fit_s(X, y)
        loss = rr.Bisquare(S.extra["c"])
        Xd = design(X, True)
        assert S.scale <= rr.m_scale(y - Xd @ beta, loss, 0.5) * (1 + 1e-9)
        assert np.mean(loss.rho((y - Xd @ S.coef_full) / S.scale)) == pytest.approx(0.5, abs=1e-8)


def test_mm_step_descends_from_s_start():
    X, y, _, _ = rr.contaminated(120, 3, 0.25, "leverage", seed=8)
    mm = rr.fit_mm(X, y)
    S = mm.extra["s_fit"]
    loss = rr.Bisquare(mm.extra["c"])
    obj = lambda b: loss.rho(rr.Fit("x", b, True).residuals(X, y) / S.scale).sum()
    assert obj(mm.coef_full) <= obj(S.coef_full) + 1e-9
    assert mm.scale == S.scale


def test_mm_efficiency_on_clean_data_beats_s():
    rng = np.random.default_rng(0)
    err = {"s": [], "mm": [], "ols": []}
    for r in range(60):
        X, y, beta, _ = rr.contaminated(60, 1, 0.0, seed=100 + r)
        mm = rr.fit_mm(X, y, n_starts=60)
        err["s"].append((mm.extra["s_fit"].coef[0] - 1) ** 2)
        err["mm"].append((mm.coef[0] - 1) ** 2)
        err["ols"].append((rr.fit_ols(X, y).coef[0] - 1) ** 2)
    ols = np.mean(err["ols"])
    assert ols / np.mean(err["mm"]) > 0.8          # near 95 percent efficiency
    assert ols / np.mean(err["s"]) < ols / np.mean(err["mm"])


# ==== shared properties

HB = {
    "lms": lambda X, y: rr.fit_lms(X, y, n_starts=800, seed=1),
    "lts": lambda X, y: rr.fit_lts(X, y, n_starts=200, seed=1),
    "s": lambda X, y: rr.fit_s(X, y, n_starts=200, seed=1),
    "mm": lambda X, y: rr.fit_mm(X, y, n_starts=200, seed=1),
}


@pytest.mark.parametrize("name", list(HB))
def test_regression_scale_and_affine_equivariance(name):
    fit = HB[name]
    X, y, _, _ = rr.contaminated(50, 2, 0.2, "leverage", seed=11)
    base = fit(X, y).coef_full
    v = np.array([0.5, -1.0, 2.0])
    assert np.allclose(fit(X, y + design(X, True) @ v).coef_full, base + v, atol=1e-6)
    assert np.allclose(fit(X, -2.5 * y).coef_full, -2.5 * base, atol=1e-6)
    A = np.array([[2.0, 1.0], [-0.5, 3.0]])
    got = fit(X @ A, y).coef_full
    assert np.allclose(got[0], base[0], atol=1e-6)
    assert np.allclose(got[1:], np.linalg.solve(A, base[1:]), atol=1e-6)


@pytest.mark.parametrize("name", list(HB))
def test_exact_fit_property(name):
    """If more than half the points lie exactly on a plane, a 50 percent breakdown estimator
    returns that plane."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(41, 2))
    y = 1.5 - X[:, 0] + 2 * X[:, 1]
    y[:15] = rng.normal(scale=30, size=15)
    assert np.allclose(fit_out := HB[name](X, y).coef_full, [1.5, -1, 2], atol=1e-8), fit_out


@pytest.mark.parametrize("name", list(HB) + ["ransac"])
def test_recovery_under_heavy_contamination(name):
    fit = HB.get(name, lambda X, y: rr.fit_ransac(X, y, seed=1))
    for kind in ("vertical", "leverage"):
        X, y, beta, bad = rr.contaminated(150, 2, 0.35, kind, seed=21)
        f = fit(X, y)
        assert np.linalg.norm(f.coef_full - beta) < 0.6, (kind, f)
        assert np.linalg.norm(rr.fit_ols(X, y).coef_full - beta) > 1.5


def test_outlier_flags_and_ransac_inliers():
    X, y, beta, bad = rr.contaminated(150, 2, 0.3, "vertical", seed=3)
    f = rr.fit_lts(X, y)
    flags = f.outliers(X, y)
    assert flags[bad].all() and flags[~bad].mean() < 0.05
    r = rr.fit_ransac(X, y, seed=0)
    assert not r.weights[bad].any()
    assert r.extra["inliers"] >= 0.9 * (~bad).sum()


def test_invalid_h():
    X, y, _, _ = rr.contaminated(20, 2, 0.0)
    with pytest.raises(ValueError):
        rr.fit_lts(X, y, h=2)
