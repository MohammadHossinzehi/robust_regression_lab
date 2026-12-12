import itertools

import numpy as np
import pytest

import robreg as rr
from robreg.scale import QN_CONSTANT, SN_CONSTANT


def brute_qn(x):
    n = len(x)
    d = sorted(abs(a - b) for a, b in itertools.combinations(x, 2))
    h = n // 2 + 1
    return QN_CONSTANT * d[h * (h - 1) // 2 - 1]


def brute_sn(x):
    n = len(x)
    inner = []
    for xi in x:
        row = sorted(abs(xi - xj) for xj in x)
        inner.append(row[n // 2])               # high median, n values
    inner.sort()
    return SN_CONSTANT * inner[(n + 1) // 2 - 1]  # low median


@pytest.mark.parametrize("n", [2, 3, 4, 7, 10, 25, 50])
def test_qn_sn_match_definitions(n):
    rng = np.random.default_rng(n)
    for _ in range(5):
        x = rng.standard_t(2, size=n)
        assert rr.qn(x) == pytest.approx(brute_qn(list(x)), rel=1e-12)
        assert rr.sn(x) == pytest.approx(brute_sn(list(x)), rel=1e-12)


def test_gaussian_consistency():
    x = np.random.default_rng(1).normal(scale=3.0, size=3000)
    for est in (rr.mad, rr.qn, rr.sn):
        assert est(x) == pytest.approx(3.0, rel=0.06)


def test_scale_equivariance_and_location_invariance():
    x = np.random.default_rng(2).normal(size=31)
    for est in (rr.mad, rr.qn, rr.sn):
        assert est(-4.0 * x + 7.0) == pytest.approx(4.0 * est(x), rel=1e-12)


def test_fifty_percent_breakdown():
    rng = np.random.default_rng(3)
    x = rng.normal(size=101)
    clean = {f: f(x) for f in (rr.mad, rr.qn, rr.sn)}
    x[:49] = 1e9 * (1 + rng.random(49))
    for f, v in clean.items():
        assert f(x) < 20 * v


def test_m_scale_solves_its_equation():
    rng = np.random.default_rng(4)
    r = rng.standard_cauchy(200)
    loss = rr.Bisquare(1.547645)
    s = rr.m_scale(r, loss, 0.5)
    assert np.mean(loss.rho(r / s)) == pytest.approx(0.5, abs=1e-10)
    # converges from a bad start too, and is scale equivariant
    assert rr.m_scale(r, loss, 0.5, s0=1e4) == pytest.approx(s, rel=1e-8)
    assert rr.m_scale(3 * r, loss, 0.5) == pytest.approx(3 * s, rel=1e-8)


def test_m_scale_exact_fit_collapses():
    r = np.r_[np.zeros(60), np.arange(1, 41.0)]
    assert rr.m_scale(r, rr.Bisquare(1.547645), 0.5) == 0.0
