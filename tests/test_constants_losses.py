import math

import numpy as np
import pytest

import robreg as rr


def test_norm_ppf_roundtrip():
    for p in [1e-10, 0.01, 0.25, 0.5, 0.75, 0.975, 1 - 1e-10]:
        assert rr.norm_cdf(rr.norm_ppf(p)) == pytest.approx(p, rel=1e-12, abs=1e-15)
    assert rr.norm_ppf(0.975) == pytest.approx(1.959963984540054, abs=1e-12)


def test_bisquare_breakdown_constant_matches_literature():
    c = rr.bisquare_breakdown_c(0.5)
    assert c == pytest.approx(1.547645, abs=1e-6)
    assert rr.expected_rho(rr.Bisquare(c)) == pytest.approx(0.5, abs=1e-10)


def test_bisquare_efficiency_constant():
    # The tabulated 4.685061 gives 0.9499998; solving the integral exactly gives 4.685065.
    c = rr.bisquare_efficiency_c(0.95)
    assert c == pytest.approx(4.685061, abs=1e-5)
    assert rr.gaussian_efficiency(rr.Bisquare(c)) == pytest.approx(0.95, abs=1e-9)


def test_huber_efficiency_constant_and_limits():
    assert rr.huber_efficiency_c(0.95) == pytest.approx(1.345, abs=1e-3)
    # c -> 0 approaches the median's efficiency 2/pi, c -> inf approaches least squares
    assert rr.gaussian_efficiency(rr.Huber(1e-3)) == pytest.approx(2 / math.pi, abs=2e-3)
    assert rr.gaussian_efficiency(rr.Huber(8.0)) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("loss", [rr.Huber(1.345), rr.Huber(0.7), rr.Bisquare(4.685), rr.Bisquare(1.5476)])
def test_psi_is_derivative_of_rho_and_weight_is_psi_over_u(loss):
    u = np.linspace(-7, 7, 1401) + 1e-3
    h = 1e-6
    num = (loss.rho(u + h) - loss.rho(u - h)) / (2 * h)
    assert np.allclose(loss.psi(u), num, atol=1e-6)
    away = np.abs(np.abs(u) - loss.c) > 1e-3
    numd = (loss.psi(u + h) - loss.psi(u - h)) / (2 * h)
    assert np.allclose(loss.dpsi(u)[away], numd[away], atol=1e-5)
    assert np.allclose(loss.weight(u) * u, loss.psi(u), atol=1e-12)


def test_bisquare_is_bounded_and_huber_is_convex():
    u = np.linspace(-50, 50, 2001)
    b = rr.Bisquare(2.0)
    assert b.rho(u).max() == pytest.approx(1.0) and b.rho(np.array([0.0]))[0] == 0
    hub = rr.Huber(1.0)
    r = hub.rho(u)
    assert np.all(np.diff(r, 2) >= -1e-12)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        rr.Huber(0)
    with pytest.raises(ValueError):
        rr.bisquare_breakdown_c(0.7)
    with pytest.raises(ValueError):
        rr.norm_ppf(1.0)
