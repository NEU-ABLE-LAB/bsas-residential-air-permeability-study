"""Humid-air properties and flow conversions under ISO 9972:2015."""

from math import exp, isfinite, log

CFM_TO_M3H = 1.6990108
REFERENCE_TEMPERATURE_C = 20.0
REFERENCE_PRESSURE_PA = 101300.0


def saturation_vapor_pressure(temperature_c: float) -> float:
    """Return saturation vapour pressure in Pa (Annex B, equation B.3).

    Args:
        temperature_c: Air temperature in degrees Celsius.

    Raises:
        ValueError: If temperature is nonfinite or at/below absolute zero.
    """
    temperature_k = temperature_c + 273.15
    if not isfinite(temperature_k) or temperature_k <= 0:
        raise ValueError("Temperature must be finite and above absolute zero")
    return exp(59.484085 - 6790.4985 / temperature_k - 5.02802 * log(temperature_k))


def air_density(
    temperature_c: float, humidity_percent: float, pressure_pa: float
) -> float:
    """Return humid-air density in kg/m³ (Annex B, equations B.1–B.3).

    Args:
        temperature_c: Air temperature in degrees Celsius.
        humidity_percent: Relative humidity, in the range 0–100 percent.
        pressure_pa: Uncorrected local absolute barometric pressure in Pa.

    Raises:
        ValueError: If an input is invalid or vapour pressure exceeds pressure.
    """
    if not isfinite(humidity_percent) or not 0 <= humidity_percent <= 100:
        raise ValueError("Relative humidity must be between 0 and 100 percent")
    if not isfinite(pressure_pa) or pressure_pa <= 0:
        raise ValueError("Barometric pressure must be finite and positive")
    vapor = humidity_percent / 100 * saturation_vapor_pressure(temperature_c)
    if vapor >= pressure_pa:
        raise ValueError("Vapour pressure must be below barometric pressure")
    return (pressure_pa - 0.37802 * vapor) / (287.055 * (temperature_c + 273.15))


def reference_density() -> float:
    """Return standard density at 20 °C, 101300 Pa and dry air (§6.2)."""
    return air_density(REFERENCE_TEMPERATURE_C, 0.0, REFERENCE_PRESSURE_PA)


def envelope_flow(flow_cfm: float, mode: str, rho_int: float, rho_ext: float) -> float:
    """Convert measured CFM to envelope m³/h (§6.2, equations 2–4).

    The caller must establish that the manufacturer's flow is volumetric at the
    flow measuring device. No manufacturer-specific density correction is added.

    Args:
        flow_cfm: Manufacturer-derived volumetric flow in cubic feet per minute.
        mode: ``pressurization`` or ``depressurization``.
        rho_int: Indoor air density in kg/m³.
        rho_ext: Outdoor air density in kg/m³.
    """
    if not all(isfinite(x) and x > 0 for x in (flow_cfm, rho_int, rho_ext)):
        raise ValueError("Flow and densities must be finite and positive")
    if mode == "depressurization":
        factor = rho_int / rho_ext
    elif mode == "pressurization":
        factor = rho_ext / rho_int
    else:
        raise ValueError("Unrecognized pressure mode")
    return flow_cfm * CFM_TO_M3H * factor
