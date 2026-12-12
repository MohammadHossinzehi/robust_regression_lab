"""robreg: robust regression from first principles in NumPy."""

from ._core import Fit, norm_cdf, norm_pdf, norm_ppf
from .high_breakdown import (c_step, exact_lts, fit_lms, fit_lts, fit_mm, fit_ransac, fit_s,
                             lts_objective, shorth)
from .lines import fit_repeated_median, fit_theil_sen, pairwise_slopes
from .losses import (Bisquare, Huber, bisquare_breakdown_c, bisquare_efficiency_c,
                     expected_rho, gaussian_efficiency, huber_efficiency_c)
from .mestimators import fit_huber, fit_lad, fit_m, fit_ols, irls
from .scale import m_scale, mad, qn, sn
from .simulate import breakdown_table, contaminated

__all__ = [
    "Fit", "Huber", "Bisquare", "fit_ols", "fit_lad", "fit_huber", "fit_m", "irls",
    "fit_theil_sen", "fit_repeated_median", "pairwise_slopes", "fit_lms", "fit_lts",
    "exact_lts", "fit_s", "fit_mm", "fit_ransac", "c_step", "lts_objective", "shorth",
    "mad", "qn", "sn", "m_scale", "gaussian_efficiency", "expected_rho",
    "bisquare_breakdown_c", "bisquare_efficiency_c", "huber_efficiency_c",
    "contaminated", "breakdown_table", "norm_cdf", "norm_pdf", "norm_ppf",
]
__version__ = "1.0.0"
