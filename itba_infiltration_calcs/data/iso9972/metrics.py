"""Standard-condition coefficients and ISO 9972 derived quantities."""

from math import isfinite, sqrt


def standard_coefficient(
    c_env: float,
    exponent: float,
    mode: str,
    rho_int: float,
    rho_ext: float,
    rho_ref: float,
) -> float:
    """Convert Cenv to CL using §6.2 equations (6) and (7)."""
    if not all(
        isfinite(x) and x > 0 for x in (c_env, rho_int, rho_ext, rho_ref)
    ) or not isfinite(exponent):
        raise ValueError(
            "Coefficient and densities must be finite and positive"
        )
    if mode == "depressurization":
        density = rho_ext
    elif mode == "pressurization":
        density = rho_int
    else:
        raise ValueError("Unrecognized pressure mode")
    return float(c_env * (density / rho_ref) ** (1 - exponent))


def leakage_rate(
    coefficient: float, exponent: float, pressure: float
) -> float:
    """Air leakage rate in m³/h (§6.2, equation 8)."""
    return float(coefficient * pressure**exponent)


def effective_leakage_area(
    coefficient: float, exponent: float, density: float, pressure: float
) -> float:
    """Effective leakage area in m² (§6.3.5, equation 12)."""
    return (
        float(coefficient / 3600 * sqrt(density / 2) * pressure ** (exponent - 0.5))
    )


def normalized_leakage(value: float, denominator: float) -> float:
    """Normalize by valid geometry (§6.3, equations 9–11 and 13–14)."""
    return (
        value / denominator
        if isfinite(denominator) and denominator > 0
        else float("nan")
    )


def derived_metrics(
    c_l: float,
    exponent: float,
    rho_ref: float,
    *,
    volume: float = float("nan"),
    envelope_area: float = float("nan"),
    floor_area: float = float("nan"),
    reference_pressure: float = 50.0,
    ela_pressure: float = 10.0,
) -> dict[str, float]:
    """Calculate ISO §6.2–6.3 equations (8)–(14), with ELA in m².

    Missing or invalid geometry leaves the corresponding ratio unavailable.
    Reference pressures are in Pa, areas in m², and volume in m³.
    """
    if not all(
        isfinite(x) and x > 0
        for x in (c_l, rho_ref, reference_pressure, ela_pressure)
    ) or not isfinite(exponent):
        raise ValueError(
            "Coefficient, density and reference pressures must be positive"
        )
    q = leakage_rate(c_l, exponent, reference_pressure)
    ela = effective_leakage_area(c_l, exponent, rho_ref, ela_pressure)

    return {
        "q_pr_m3h": q,
        "q50_m3h": leakage_rate(c_l, exponent, 50),
        "n_pr_h": normalized_leakage(q, volume),
        "n50_h": normalized_leakage(leakage_rate(c_l, exponent, 50), volume),
        "q_envelope": normalized_leakage(q, envelope_area),
        "q_floor": normalized_leakage(q, floor_area),
        "ela_pr_m2": ela,
        "ela10_m2": effective_leakage_area(c_l, exponent, rho_ref, 10),
        "ela_envelope": normalized_leakage(ela, envelope_area),
        "ela_floor": normalized_leakage(ela, floor_area),
    }
