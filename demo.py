"""Command line demo.

    python demo.py breakdown [vertical|leverage|cluster] breakdown table, coefficient error vs contamination
    python demo.py constants                       tuning constants derived from Gaussian integrals
    python demo.py plot out.svg                    scatter with OLS, Huber, LTS and MM lines as SVG
"""

from __future__ import annotations

import sys

import numpy as np

import robreg as rr

MINUS = "\u2212"

FITTERS = {
    "OLS": lambda X, y: rr.fit_ols(X, y),
    "LAD": lambda X, y: rr.fit_lad(X, y),
    "Huber": lambda X, y: rr.fit_huber(X, y),
    "LMS": lambda X, y: rr.fit_lms(X, y, n_starts=1500),
    "LTS": lambda X, y: rr.fit_lts(X, y),
    "S": lambda X, y: rr.fit_s(X, y),
    "MM": lambda X, y: rr.fit_mm(X, y),
    "RANSAC": lambda X, y: rr.fit_ransac(X, y),
}


def breakdown(kind="leverage"):
    eps, table = rr.breakdown_table(FITTERS, kind=kind)
    print(f"mean ||beta_hat minus beta||, n=100, p=2, {kind} outliers, 5 reps\n")
    print("method   " + "".join(f"{f'eps={e:.2f}':>11}" for e in eps))
    print("=" * (9 + 11 * len(eps)))
    for name, errs in table.items():
        print(f"{name:<9}" + "".join(f"{v:>11.3f}" for v in errs))


def constants():
    print(f"bisquare c, 50% breakdown S : {rr.bisquare_breakdown_c(0.5):.6f}")
    print(f"bisquare c, 95% efficiency  : {rr.bisquare_efficiency_c(0.95):.6f}")
    print(f"bisquare c, 85% efficiency  : {rr.bisquare_efficiency_c(0.85):.6f}")
    print(f"huber c, 95% efficiency     : {rr.huber_efficiency_c(0.95):.6f}")
    print(f"efficiency of S (c=1.5476)  : {rr.gaussian_efficiency(rr.Bisquare(1.547645)):.4f}")


def plot(path):
    rng = np.random.default_rng(7)
    x = rng.uniform(0, 10, 60)
    y = 1.0 + 0.8 * x + rng.normal(0, 0.6, 60)
    x[:18] = rng.uniform(11, 14, 18)
    y[:18] = rng.uniform(0, 2, 18)
    fits = {"OLS": (rr.fit_ols(x, y), "#d62728"), "Huber": (rr.fit_huber(x, y), "#ff7f0e"),
            "LTS": (rr.fit_lts(x, y), "#2ca02c"), "MM": (rr.fit_mm(x, y), "#1f77b4")}
    W, H, pad = 640, 420, 40
    x0, x1, y0, y1 = 0, 15, min(y.min(), 0) - 1, y.max() + 1
    sx = lambda v: pad + (v - x0) / (x1 - x0) * (W - 2 * pad)
    sy = lambda v: H - pad - (v - y0) / (y1 - y0) * (H - 2 * pad)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'font-family="sans-serif" font-size="12">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           f'<rect x="{pad}" y="{pad}" width="{W-2*pad}" height="{H-2*pad}" fill="none" '
           f'stroke="#999"/>',
           f'<clipPath id="plot"><rect x="{pad}" y="{pad}" width="{W-2*pad}" '
           f'height="{H-2*pad}"/></clipPath>']
    flagged = fits["MM"][0].outliers(x, y)
    for xi, yi, bad in zip(x, y, flagged):
        col = "#888" if bad else "#333"
        out.append(f'<circle cx="{sx(xi):.1f}" cy="{sy(yi):.1f}" r="3" fill="{col}" '
                   f'fill-opacity="{0.4 if bad else 0.9}"/>')
    for k, (name, (f, col)) in enumerate(fits.items()):
        a, b = f.intercept, f.coef[0]
        out.append(f'<line x1="{sx(x0):.1f}" y1="{sy(a + b*x0):.1f}" x2="{sx(x1):.1f}" '
                   f'y2="{sy(a + b*x1):.1f}" stroke="{col}" stroke-width="2" clip-path="url(#plot)"/>')
        out.append(f'<text x="{pad+10}" y="{pad+18+16*k}" fill="{col}">{name}: '
                   f'y = {a:.2f} {"+" if b >= 0 else MINUS} {abs(b):.3f} x</text>')
    out.append("</svg>")
    with open(path, "w") as fh:
        fh.write("\n".join(out))
    print(f"wrote {path}")


if __name__ == "__main__":
    args = sys.argv[1:] or ["breakdown"]
    if args[0] == "breakdown":
        breakdown(args[1] if len(args) > 1 else "leverage")
    elif args[0] == "constants":
        constants()
    elif args[0] == "plot":
        plot(args[1] if len(args) > 1 else "robust_lines.svg")
    else:
        print(__doc__)
        sys.exit(2)
