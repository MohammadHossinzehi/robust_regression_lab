# robust_regression_lab

Robust linear regression from first principles in NumPy: Huber M estimation, LAD, Theil Sen, Siegel's repeated median, least median of squares, FAST LTS, Fast S, MM and RANSAC, plus the robust scale estimators (MAD, Qn, Sn, M scale) they are built on. Every tuning constant is derived on demand from Gaussian integrals rather than copied from a table, and every estimator is tested against a brute force oracle or an independent solver.

![OLS and Huber are dragged by a cluster of bad leverage points, LTS and MM are not](robust_lines.svg)

## Why this exists

Least squares has a breakdown point of zero: one bad row with enough leverage can move the fit anywhere. In practice that row is a unit conversion bug, a sensor glitch, or a different population mixed into the data, and it rarely announces itself, because the least squares fit bends towards it and makes its residual look ordinary (masking).

Robust regression fixes this, but the methods are usually treated as black boxes inside R's `robustbase` or scikit learn. This repo implements them in about 900 lines of readable Python so you can see exactly what each one optimises, why some of them survive 45 percent contamination and others fail at a single point, and what you pay in efficiency for that safety.

## What is inside

* `losses.py`: Huber and Tukey bisquare rho, psi, psi' and IRLS weights; Gaussian efficiency and E[rho] by piecewise Simpson integration; solvers for the classic constants (1.345, 1.547645, 4.685)
* `scale.py`: normalised MAD, exact Qn and Sn of Rousseeuw and Croux, and the M scale solving mean(rho(r/s)) = b
* `mestimators.py`: OLS, LAD by IRLS, generic M estimation with fixed scale, Huber regression with MAD scale or Huber's Proposal 2 joint scale
* `lines.py`: Theil Sen and repeated median for one predictor, correct with tied x values
* `high_breakdown.py`: LMS with exact shorth intercept adjustment, FAST LTS with concentration steps and reweighting, an exhaustive LTS oracle, Fast S, MM, RANSAC with adaptive trial count
* `simulate.py`: contaminated data generators (vertical outliers, scattered leverage points, a coherent leverage cluster) and a breakdown experiment

Each fitter returns a `Fit` with `coef_full` (intercept first), `intercept`, `coef`, `scale`, `weights`, `predict`, `residuals` and `outliers(X, y, cutoff)`.

## Quick start

Requires Python 3.9+ and NumPy. Tests use pytest.

```bash
pip install numpy pytest
pytest                                  # 68 tests, about 15 seconds
python demo.py constants                # tuning constants from first principles
python demo.py breakdown leverage       # breakdown table (also: vertical, cluster)
python demo.py plot robust_lines.svg    # the figure above
```

```python
import robreg as rr

X, y, beta, bad = rr.contaminated(n=200, p=3, eps=0.3, kind="leverage", seed=1)

ols = rr.fit_ols(X, y)
mm = rr.fit_mm(X, y)                    # 50 percent breakdown, 95 percent Gaussian efficiency
print(ols.coef_full)                    # pulled far from beta
print(mm.coef_full)                     # close to beta = [2, 1, 1, 1]
print(mm.outliers(X, y).sum(), bad.sum())
```

## What the breakdown experiment shows

Mean coefficient error over 5 replications, n = 100, two predictors, outliers shifted 20 units in y:

```
method      eps=0.00   eps=0.10   eps=0.20   eps=0.30   eps=0.40   eps=0.45
===========================================================================
OLS            0.209      2.126      4.145      6.132      8.014      9.036
LAD            0.305      0.332      0.422      0.674      1.234      5.828
Huber          0.205      0.287      0.687      6.000      8.007      9.035
LMS            0.433      0.433      0.376      0.258      0.298      0.369
LTS            0.243      0.213      0.215      0.249      0.183      0.264
S              0.341      0.267      0.239      0.243      0.192      0.253
MM             0.211      0.191      0.192      0.245      0.183      0.262
RANSAC         0.262      0.243      0.269      0.295      0.190      0.264
```

A few things worth noticing:

* With clean data (first column) MM and Huber match OLS, LMS is twice as noisy and S sits in between. That is the efficiency price list: LMS converges at rate n^(1/3), S with the 50 percent breakdown bisquare has only 29 percent Gaussian efficiency, and MM buys it back to 95 percent with one M step.
* Huber and LAD shrug off moderate vertical outliers but have zero breakdown against leverage points: run `breakdown leverage` and they fail at 10 percent.
* With `breakdown cluster` the outliers form a tight group that is itself a perfect linear model for its own rows. Around 30 to 40 percent even LTS and S switch to the cluster. This is not a search failure: a test checks that the Fast S solution always has an M scale no larger than the scale at the true coefficients, so the objective itself prefers the wrong answer. Breakdown point is a worst case guarantee about unbounded bias, not a promise of small bias near the limit.

## Design notes

* **Constants are computed, not copied.** `bisquare_breakdown_c(0.5)` solves E[rho_c(Z)] = 0.5 and returns 1.547645; `huber_efficiency_c(0.95)` returns 1.345. Solving the efficiency equation exactly for the bisquare gives 4.685065, while the value printed in most packages, 4.685061, actually yields 0.9499998. The integrator evaluates interval endpoints as one sided limits, because otherwise the jump in Huber's psi' at the kink is counted twice and the c to 0 limit comes out at 0.77 instead of 2/pi.
* **FAST LTS** follows Rousseeuw and Van Driessen: elemental starts, two concentration steps each, the ten best iterated to convergence, then reweighting with hard rejection at 2.5 scale units. The raw scale uses the exact truncated normal consistency factor. When C(n, p) is smaller than the number of requested starts, every elemental subset is enumerated instead of sampled.
* **LMS** optimises the intercept exactly for each candidate slope: for fixed slopes the LMS intercept is the midpoint of the shortest interval containing h partial residuals.
* **Fast S** follows Salibian Barrera and Yohai: each start gets two IRLS steps with a one step scale update, the five best by M scale are refined to convergence. **MM** then runs bisquare IRLS at 95 percent efficiency with the S scale fixed; since the bisquare weight is non increasing in |u|, each IRLS step is a descent step.
* **RANSAC** recomputes the number of trials as log(1 minus confidence) / log(1 minus w^p) every time the best inlier share w improves, and breaks ties in consensus size by inlier residual sum of squares.
* Estimators that sample subsets take a `seed`, so results are reproducible and, because the same index sets are drawn, exactly regression, scale and affine equivariant.

## Testing

The test suite leans on oracles rather than snapshot values:

* FAST LTS is compared with an exhaustive search over all h subsets and must hit the global optimum; concentration steps are checked to never increase the objective.
* LMS for location is compared with all pair midpoints; in exhaustive mode LMS must beat every elemental candidate; `shorth` is checked against brute force for every h.
* Huber with known scale is compared with an independent damped Newton solver and must satisfy the KKT equations to 1e−6; Proposal 2's scale equation is checked directly.
* LAD on a line must match the best fit through any pair of points (an L1 optimum sits on a vertex).
* Theil Sen and the repeated median are compared with plain Python loops on data with many tied x values. Qn and Sn are compared with their literal textbook definitions.
* Fast S must find an M scale no larger than the scale at the true coefficients across vertical, scattered and clustered contamination.
* LMS, LTS, S and MM are checked for regression, scale and affine equivariance, and for the exact fit property: if more than half the points lie on a plane, that plane is returned to 1e−8.
* A small Monte Carlo checks that MM is close to OLS efficiency on clean data and strictly more efficient than its own S start.

## References

* P. J. Rousseeuw and A. M. Leroy, Robust Regression and Outlier Detection, Wiley, 1987.
* P. J. Rousseeuw and K. Van Driessen, Computing LTS regression for large data sets, Data Mining and Knowledge Discovery, 2006.
* M. Salibian Barrera and V. J. Yohai, A fast algorithm for S regression estimates, JCGS, 2006.
* V. J. Yohai, High breakdown point and high efficiency robust estimates for regression, Annals of Statistics, 1987.
* P. J. Rousseeuw and C. Croux, Alternatives to the median absolute deviation, JASA, 1993.
* M. A. Fischler and R. C. Bolles, Random sample consensus, CACM, 1981.

## License

MIT
