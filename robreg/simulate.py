"""Contaminated regression data and a breakdown experiment."""

from __future__ import annotations

import numpy as np


def contaminated(n=100, p=2, eps=0.2, kind="leverage", seed=0, noise=1.0):
    """Draw y = 2 + X @ ones + N(0, noise^2) and corrupt a share eps of the rows.

    kind = "vertical": outliers only in y (shifted up by 20).
    kind = "leverage": scattered bad leverage points, X moved far out and y pulled the wrong way.
    kind = "cluster": a tight, internally linear cluster of bad leverage points. Such a cluster
        is itself a perfect regression model for its own rows, so at 30 to 45 percent it can
        win the finite sample LTS/S objective: the masking scenario.
    Returns X, y, true coefficients (intercept first) and the boolean outlier mask."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    beta = np.concatenate([[2.0], np.ones(p)])
    y = beta[0] + X @ beta[1:] + noise * rng.normal(size=n)
    m = int(np.floor(eps * n))
    bad = np.zeros(n, dtype=bool)
    bad[rng.choice(n, m, replace=False)] = True
    if kind == "vertical":
        y[bad] += 20.0 + rng.normal(size=m)
    elif kind == "leverage":
        X[bad] = 10.0 + 3.0 * rng.normal(size=(m, p))
        y[bad] = -10.0 + 5.0 * rng.normal(size=m)
    elif kind == "cluster":
        X[bad] = 10.0 + 0.5 * rng.normal(size=(m, p))
        y[bad] = -10.0 + rng.normal(size=m)
    else:
        raise ValueError("kind must be 'vertical', 'leverage' or 'cluster'")
    return X, y, beta, bad


def breakdown_table(fitters: dict, eps_grid=(0.0, 0.1, 0.2, 0.3, 0.4, 0.45), kind="leverage",
                    n=100, p=2, reps=5, seed=0):
    """Mean coefficient error ||beta_hat - beta|| for each fitter and contamination share."""
    table = {name: [] for name in fitters}
    for eps in eps_grid:
        errs = {name: [] for name in fitters}
        for r in range(reps):
            X, y, beta, _ = contaminated(n, p, eps, kind, seed=seed + 1000 * r)
            for name, f in fitters.items():
                errs[name].append(float(np.linalg.norm(f(X, y).coef_full - beta)))
        for name in fitters:
            table[name].append(float(np.mean(errs[name])))
    return list(eps_grid), table
