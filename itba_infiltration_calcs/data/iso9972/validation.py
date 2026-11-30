"""Objective pressure sequence checks for ISO 9972 §§5.3.4 and 6.2."""

from math import isfinite

import numpy as np


def pressure_sequence_checks(
    nominal_levels_pa: list[float],
    induced_pressures_pa: list[float],
    initial_baseline_pa: float,
    exponent: float = float("nan"),
    r_squared: float = float("nan"),
) -> dict[str, object]:
    """Return values and checks without suppressing calculable research fits.

    Pressure spacing is reported as an advisory because ISO uses approximate
    language. The initial minimum uses the standard's explicit ±3 Pa allowance.
    Maximum pressures between 25 and 50 Pa require a reported deviation.
    """
    levels = np.unique(np.asarray(nominal_levels_pa, dtype=float))
    levels = levels[np.isfinite(levels) & (levels > 0)]
    pressures = np.asarray(induced_pressures_pa, dtype=float)
    pressures = pressures[np.isfinite(pressures) & (pressures > 0)]
    gaps = np.diff(np.sort(levels))
    minimum = float(np.min(pressures)) if len(pressures) else float("nan")
    maximum = float(np.max(pressures)) if len(pressures) else float("nan")
    target = (
        max(10.0, 5 * abs(initial_baseline_pa))
        if isfinite(initial_baseline_pa)
        else float("nan")
    )
    return {
        "n_nominal_levels": len(levels),
        "min_pressure_pa": minimum,
        "max_pressure_pa": maximum,
        "min_required_pressure_pa": target,
        "min_pressure_deviation_pa": minimum - target,
        "max_nominal_gap_pa": (
            float(np.max(gaps)) if len(gaps) else float("nan")
        ),
        "nominal_gap_range_pa": (
            float(np.ptp(gaps)) if len(gaps) else float("nan")
        ),
        "check_min_fit_levels": "pass" if len(levels) >= 2 else "fail",
        "check_iso_min_levels": "pass" if len(levels) >= 5 else "fail",
        "check_pressure_spacing": (
            "unknown"
            if not len(gaps)
            else "warning" if np.max(gaps) > 10 or np.ptp(gaps) > 0 else "pass"
        ),
        "check_min_pressure": (
            "unknown"
            if not isfinite(minimum) or not isfinite(target)
            else "pass" if abs(minimum - target) <= 3 else "fail"
        ),
        "check_max_pressure": (
            "unknown"
            if not isfinite(maximum)
            else (
                "fail"
                if maximum < 25
                else "warning" if maximum < 50 else "pass"
            )
        ),
        "check_exponent": (
            "unknown"
            if not isfinite(exponent)
            else "pass" if 0.5 <= exponent <= 1 else "fail"
        ),
        "check_r_squared": (
            "unknown"
            if not isfinite(r_squared)
            else "pass" if r_squared >= 0.98 else "fail"
        ),
    }
