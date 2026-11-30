"""
Retrotec Model 1000 series fan coefficients and forward calculations.

Coefficients are transcribed from the 
[Retrotec DM32 Flow Calculator](https://retrotec.com/downloads/dm32-flow-calculator/),
Pressures are in Pa and flows are in CFM.
Positive port-A readings use P = abs(PrB) - PrA; negative readings use P = PrB.
The reference requires negative PrA when air flows away from the operator.
"""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class _FanCurve:
    """Retrotec coefficients for one ring; pressures in Pa, flow in CFM."""

    n: float
    k: float
    k1: float
    k2: float
    k3: float
    mf: float

    def flow(self, pressure: float, pr_a: float) -> float:
        """Evaluate the algebraic curve; validity is checked separately."""
        base = pressure - abs(pr_a) * self.k1
        factor = self.k + pressure * self.k3
        if base < 0 or factor < 0:
            raise ValueError(
                "Pressure lies outside the real flow-curve domain"
            )
        result = float(base**self.n * factor)
        if not isfinite(result):
            raise ValueError("Fan curve produced a nonfinite flow")
        return result


_FAN_CURVES = {
    # Ring          N        K         K1      K2      K3       MF
    "Open": _FanCurve(0.5214, 519.618, -0.07, 0.8, -0.115, 8.6),
    "A": _FanCurve(0.5030, 264.996, -0.075, 1.0, 0.0, 12.0),
    "B": _FanCurve(0.5000, 174.880, 0.0, 0.3, 0.0, 10.0),
    "C8": _FanCurve(0.5000, 78.500, -0.02, 0.5, 0.016, 10.0),
    "C6": _FanCurve(0.5050, 61.300, 0.054, 0.5, 0.004, 10.0),
    "C4": _FanCurve(0.5077, 42.000, 0.009, 0.5, 0.0009, 10.0),
    "C2": _FanCurve(0.5200, 22.000, 0.11, 0.5, -0.001, 10.0),
    "C1": _FanCurve(0.5410, 11.924, 0.13, 0.4, -0.0014, 10.0),
    "L4": _FanCurve(0.4800, 4.0995, 0.003, 1.0, 0.0004, 10.0),
    "L2": _FanCurve(0.5020, 2.0678, 0.0, 0.5, 0.0001, 10.0),
    "L1": _FanCurve(0.4925, 1.1614, 0.1, 0.5, 0.0001, 10.0),
}


def fan_flow(pr_a: float, pr_b: float, ring: str) -> float:
    """Evaluate flow with the reference's sign-dependent validity checks."""
    curve = _FAN_CURVES[ring]
    if not isfinite(pr_a) or not isfinite(pr_b):
        raise ValueError("Pressures must be finite")
    if pr_a > 0:
        pressure = abs(pr_b) - pr_a
        valid = pressure > curve.mf and pressure > pr_a * curve.k2
    elif pr_a < 0:
        pressure = pr_b
        valid = pressure >= curve.mf and pressure >= abs(pr_a) * curve.k2
    else:
        raise ValueError("The fan curve is undefined at zero port-A pressure")
    if not valid:
        raise ValueError(f"Pressure fails {ring} ring validity conditions")
    return curve.flow(pressure, pr_a)
