"""Covariance-aware propagation helpers for measured inputs."""

import numpy as np

from .metrics import derived_metrics


def propagate_covariance(gradient: list[float], covariance: list[list[float]]) -> float:
    """Return first-order standard uncertainty, sqrt(gᵀΣg) (§8).

    The caller must supply a covariance matrix for the actual inputs; this
    function does not invent instrument uncertainties or independence. It does
    not by itself establish the overall uncertainty of a blower-door test.

    Raises:
        ValueError: If dimensions or values are invalid, or the matrix is not
            symmetric positive semidefinite.
    """
    g = np.asarray(gradient, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    if (
        g.ndim != 1
        or cov.shape != (len(g), len(g))
        or not np.isfinite(g).all()
        or not np.isfinite(cov).all()
    ):
        raise ValueError("Invalid gradient or covariance dimensions/values")
    if not np.allclose(cov, cov.T) or np.linalg.eigvalsh(cov).min(initial=0) < -1e-12:
        raise ValueError("Covariance must be symmetric positive semidefinite")
    return float(np.sqrt(max(float(g @ cov @ g), 0.0)))


def derived_standard_uncertainties(
    c_l: float,
    exponent: float,
    rho_ref: float,
    volume: float,
    envelope_area: float,
    floor_area: float,
    covariance: list[list[float]],
    *,
    reference_pressure: float = 50.0,
    ela_pressure: float = 10.0,
) -> dict[str, float]:
    """Propagate a supplied six-input covariance matrix into derived metrics.

    Input order is ``ln(CL), n, rho_ref, volume, envelope_area, floor_area``.
    Values are standard uncertainties, not confidence intervals. The caller
    must incorporate any pressure, flow, environmental and baseline uncertainty
    into that covariance, including correlations. Missing components mean the
    result is partial rather than an overall test uncertainty (§8 and §6.3).
    Geometry must be finite and positive for this complete six-input form.
    """
    if not all(np.isfinite(v) and v > 0 for v in (volume, envelope_area, floor_area)):
        raise ValueError("All three geometry values must be finite and positive")
    metrics = derived_metrics(
        c_l,
        exponent,
        rho_ref,
        volume=volume,
        envelope_area=envelope_area,
        floor_area=floor_area,
        reference_pressure=reference_pressure,
        ela_pressure=ela_pressure,
    )
    lq, le = float(np.log(reference_pressure)), float(np.log(ela_pressure))
    gradients = {
        "q_pr_m3h": [1, lq, 0, 0, 0, 0],
        "n_pr_h": [1, lq, 0, -1 / volume, 0, 0],
        "q_envelope": [1, lq, 0, 0, -1 / envelope_area, 0],
        "q_floor": [1, lq, 0, 0, 0, -1 / floor_area],
        "ela_pr_m2": [1, le, 1 / (2 * rho_ref), 0, 0, 0],
        "ela_envelope": [1, le, 1 / (2 * rho_ref), 0, -1 / envelope_area, 0],
        "ela_floor": [1, le, 1 / (2 * rho_ref), 0, 0, -1 / floor_area],
    }
    return {
        key: metrics[key] * propagate_covariance(gradient, covariance)
        for key, gradient in gradients.items()
    }
