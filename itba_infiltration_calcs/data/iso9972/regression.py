"""Log-space ordinary least squares for ISO 9972 leakage curves."""

from math import exp, isfinite, log, sqrt

import numpy as np
from scipy.stats import t


def fit_leakage_curve(
    pressures_pa: list[float],
    flows_m3h: list[float],
    *,
    reference_pressure_pa: float = 50.0,
    confidence: float = 0.95,
) -> dict[str, object]:
    """Fit a power law and conditional OLS intervals (§6.2 and Annex C).

    At least two distinct positive measured pressure magnitudes are required.
    Intervals describe the fitted mean curve, conditional on the observations;
    paired instruments are not assumed independent for overall uncertainty.
    Intervals are unavailable with fewer than three distinct pressures, even
    when replicates give positive conventional residual degrees of freedom.

    Args:
        pressures_pa: Positive induced pressure magnitudes in Pa.
        flows_m3h: Positive envelope flows in m³/h, one per pressure.
        reference_pressure_pa: Pressure for the mean-flow interval in Pa.
        confidence: Two-sided confidence level, strictly between zero and one.

    Raises:
        ValueError: If input lengths, values or required pressure diversity fail.
    """
    if len(pressures_pa) != len(flows_m3h) or len(pressures_pa) < 2:
        raise ValueError("At least two pressure-flow pairs are required")
    if (
        not 0 < confidence < 1
        or not isfinite(reference_pressure_pa)
        or reference_pressure_pa <= 0
    ):
        raise ValueError("Invalid confidence or reference pressure")
    p = np.asarray(pressures_pa, dtype=float)
    q = np.asarray(flows_m3h, dtype=float)
    if not (
        np.isfinite(p).all()
        and np.isfinite(q).all()
        and (p > 0).all()
        and (q > 0).all()
    ):
        raise ValueError("Pressure and flow values must be finite and positive")
    if np.unique(p).size < 2:
        raise ValueError("At least two distinct pressures are required")
    x, y = np.log(p), np.log(q)
    mean_x, mean_y = float(x.mean()), float(y.mean())
    sxx = float(np.sum((x - mean_x) ** 2))
    sxy = float(np.sum((x - mean_x) * (y - mean_y)))
    n = sxy / sxx
    intercept = mean_y - n * mean_x
    residuals = y - (intercept + n * x)
    rss = float(residuals @ residuals)
    syy = float(np.sum((y - mean_y) ** 2))
    count = len(p)
    result: dict[str, object] = {
        "n_observations": count,
        "n_distinct_pressures": int(np.unique(p).size),
        "mean_log_pressure": mean_x,
        "mean_log_flow": mean_y,
        "variance_log_pressure": sxx / (count - 1),
        "variance_log_flow": syy / (count - 1),
        "covariance_log_pressure_flow": sxy / (count - 1),
        "n": n,
        "log_c_env": intercept,
        "c_env": exp(intercept),
        "r_squared": 1 - rss / syy if syy > 0 else float("nan"),
        "rss": rss,
        "degrees_of_freedom": count - 2,
        "predicted_flow_m3h": np.exp(intercept + n * x),
        "log_residual": residuals,
        "relative_flow_residual": (q - np.exp(intercept + n * x))
        / np.exp(intercept + n * x),
        "uncertainty_basis": "conditional OLS; paired instruments may be dependent",
    }
    fields = (
        "s_n",
        "s_log_c_env",
        "cov_log_c_n",
        "t_critical",
        "n_ci_low",
        "n_ci_high",
        "c_env_ci_low",
        "c_env_ci_high",
        "log_flow_reference_se",
        "flow_reference_ci_low",
        "flow_reference_ci_high",
    )
    result.update({field: float("nan") for field in fields})
    if count > 2 and np.unique(p).size >= 3:
        variance = rss / (count - 2)
        s_n = sqrt(variance / sxx)
        s_intercept = sqrt(variance * (1 / count + mean_x**2 / sxx))
        cov = -mean_x * variance / sxx
        critical = float(t.ppf((1 + confidence) / 2, count - 2))
        x_ref = log(reference_pressure_pa)
        se = sqrt(variance * (1 / count + (x_ref - mean_x) ** 2 / sxx))
        y_ref = intercept + n * x_ref
        result.update(
            {
                "s_n": s_n,
                "s_log_c_env": s_intercept,
                "cov_log_c_n": cov,
                "t_critical": critical,
                "n_ci_low": n - critical * s_n,
                "n_ci_high": n + critical * s_n,
                "c_env_ci_low": exp(intercept - critical * s_intercept),
                "c_env_ci_high": exp(intercept + critical * s_intercept),
                "log_flow_reference_se": se,
                "flow_reference_ci_low": exp(y_ref - critical * se),
                "flow_reference_ci_high": exp(y_ref + critical * se),
            }
        )
    return result
