"""
Use Retrotec Model 100 series fan curves and flow equations to iteratively
estimate port-B pressure from the configured fan ring and measured flow.
"""

from math import isclose, isfinite

import pandas as pd
import pandera.pandas as pa
from pandera.typing import DataFrame, Series
from scipy.optimize import root_scalar

from ._labels import is_baseline_label
from ._validation import calculation_error, inherited_field_options
from .fan_curves import _FAN_CURVES, fan_flow
from .flow_outcomes import (
    FLOW_OUTCOME_DTYPE,
    FLOW_OUTCOMES,
    NO_ERROR,
    NOT_APPLICABLE,
)
from .gsheets.data import TestData

_REQUIRED_INPUTS = (
    "fan_range_real",
    "fan_range_dm32",
    "dm32_pr_a",
    "dm32_flow",
)
_RESULT_FIELDS = (
    "dm32_pr_b_est",
    "dm32_flow_est_error",
    "dm32_flow_corrected",
)


class DM32CalculationInputs(TestData):
    """Reject nonfinite recorded inputs at calculation time, not on import.

    See also:
        * [itba_infiltration_calcs.data.gsheets.data.TestData][]
    """

    dm32_pr_a: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        **inherited_field_options(TestData, "dm32_pr_a"),
    )
    dm32_flow: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        **inherited_field_options(TestData, "dm32_flow"),
    )


class _ApplicableDM32Inputs(DM32CalculationInputs):
    """Prerequisites for complete, nonbaseline, unskipped DM32 rows."""

    dm32_pr_a: Series[float] = pa.Field(
        ne=0, gt=-float("inf"), lt=float("inf"),
        **inherited_field_options(DM32CalculationInputs, "dm32_pr_a"),
    )
    dm32_flow: Series[float] = pa.Field(
        gt=0, lt=float("inf"),
        **inherited_field_options(DM32CalculationInputs, "dm32_flow"),
    )


class CorrectedTestData(TestData):
    """
    Extension of `TestData` dataframe with additional columns documenting
    the correction of flow measurements from the incorrectly configured DM32.

    See also:
        * [itba_infiltration_calcs.data.gsheets.data.TestData][]
    """

    dm32_pr_b_est: Series[float] = pa.Field(
        lt=float("inf"),
        nullable=True,
        ge=0,
        title="Estimated DM32 port-B pressure",
        description=(
            "Port-B pressure estimated from the configured fan ring and flow; "
            "a nonnegative magnitude when port A is positive"
        ),
        metadata={"unit": "Pa"},
    )
    dm32_flow_est_error: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="DM32 flow inversion error",
        description="Measured flow minus reconstructed configured-ring flow",
        metadata={"unit": "CFM"},
    )
    dm32_flow_corrected: Series[float] = pa.Field(
        lt=float("inf"),
        nullable=True,
        ge=0,
        title="Corrected DM32 flow",
        description="Real-ring flow evaluated at the estimated port-B pressure",
        metadata={"unit": "CFM"},
    )
    dm32_flow_error_message: Series[pd.CategoricalDtype] = pa.Field(
        dtype_kwargs={"categories": FLOW_OUTCOMES, "ordered": False},
        title="DM32 calculation outcome",
        description="No error or Not applicable (missing inputs or skipped)",
    )
    dm32_flow_error_detail: Series[pd.StringDtype] = pa.Field(
        isin=[None],
        nullable=True,
        title="DM32 calculation error detail",
        description="Compatibility column; always null in validated results",
    )

    @pa.dataframe_check
    @classmethod
    def successful_flow_available(cls, frame: pd.DataFrame) -> pd.Series:
        return (
            frame["dm32_flow_error_message"].ne(NO_ERROR)
            | frame["dm32_flow_corrected"].notna()
        )


def correct_all_dm32_data(
    data_items: list[DataFrame[TestData]],
    *,
    pressure_zero_threshold: float = 0.0,
    flow_zero_threshold: float = 0.0,
) -> list[DataFrame[CorrectedTestData]]:
    """Correct each building's measurements in input order.

    Thresholds are passed to :func:`correct_dm32_data`. Inputs are unchanged.
    """
    for name, threshold in (
        ("pressure_zero_threshold", pressure_zero_threshold),
        ("flow_zero_threshold", flow_zero_threshold),
    ):
        if not isfinite(threshold) or threshold < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    return [
        correct_dm32_data(
            frame,
            pressure_zero_threshold=pressure_zero_threshold,
            flow_zero_threshold=flow_zero_threshold,
        )
        for frame in data_items
    ]


def _estimate_pr_b(pr_a: float, flow: float, ring: str) -> float:
    """Invert the increasing branch, as demonstrated by the reference table."""
    if not isfinite(pr_a) or not isfinite(flow) or flow <= 0 or pr_a == 0:
        raise ValueError(
            "Inversion needs finite nonzero PrA and positive flow"
        )
    curve = _FAN_CURVES[ring]
    base_offset = abs(pr_a) * curve.k1
    lower = max(curve.mf, abs(pr_a) * curve.k2, base_offset)
    if not isfinite(lower):
        raise ValueError("No finite pressure bracket")

    if curve.k3 < 0:
        # dFlow/dP = 0 at this peak; exclude the descending second-root branch.
        upper = (curve.k3 * base_offset - curve.n * curve.k) / (
            (curve.n + 1) * curve.k3
        )
        if upper <= lower:
            raise ValueError("No valid increasing branch for this pressure")
    else:
        upper = max(2 * lower, 1.0)
        while isfinite(upper) and curve.flow(upper, pr_a) < flow:
            upper *= 2
        if not isfinite(upper):
            raise ValueError("Could not bracket a finite pressure solution")

    if curve.flow(lower, pr_a) > flow or curve.flow(upper, pr_a) < flow:
        raise ValueError("No solution on the valid increasing flow branch")

    solution = root_scalar(
        lambda pressure: curve.flow(pressure, pr_a) - flow,
        bracket=(lower, upper),
        method="brentq",
        xtol=1e-9,
        rtol=1e-12,
        maxiter=100,
    )
    if not solution.converged or not isfinite(solution.root):
        raise ValueError("Fan-pressure solver did not converge")
    pressure = float(solution.root)
    pr_b = pressure + pr_a if pr_a > 0 else pressure
    reconstructed = fan_flow(pr_a, pr_b, ring)
    if not isclose(reconstructed, flow, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(
            "Fan-pressure solution failed its flow residual check"
        )
    return pr_b


def correct_dm32_data(
    data: DataFrame[TestData],
    *,
    pressure_zero_threshold: float = 0.0,
    flow_zero_threshold: float = 0.0,
) -> DataFrame[CorrectedTestData]:
    """Append estimated pressure, inversion residual, and real-ring flow.

    Args:
        data: Raw measurements for one building, validated against TestData.
        pressure_zero_threshold: Skip abs(PrA) strictly below this value in Pa.
        flow_zero_threshold: Skip abs(flow) strictly below this value in CFM.

    Missing inputs or explicitly excluded near-zero rows leave results null.
    Their outcome is Not applicable; successful calculations record No error.
    By default positive low-flow readings are retained. Invalid readings or
    failed calculations raise a Pandera schema error; no partial result is
    returned. Thresholds must be finite and nonnegative.

    Inversion uses scipy.optimize.root_scalar with Brent's method on the
    increasing branch. Negative-K3 curves are bounded at their maximum to
    select the lower-pressure root illustrated by the reference. Estimated
    PrB is nonnegative: for positive PrA, flow determines only abs(PrB).

    Returns:
        A new validated frame preserving raw values, dtypes, index, and order.
        Residual is measured flow minus configured-ring reconstructed flow.

    Raises:
        ValueError: For invalid thresholds.
        pandera.errors.SchemaError: If the raw dataframe violates TestData.
    """
    for name, threshold in (
        ("pressure_zero_threshold", pressure_zero_threshold),
        ("flow_zero_threshold", flow_zero_threshold),
    ):
        if not isfinite(threshold) or threshold < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    frame = DM32CalculationInputs.validate(data).copy(deep=True)
    applicable = (
        frame[list(_REQUIRED_INPUTS)].notna().all(axis=1)
        & ~frame["target_pr"].map(is_baseline_label).astype(bool)
        & frame["dm32_pr_a"].abs().ge(pressure_zero_threshold)
        & frame["dm32_flow"].abs().ge(flow_zero_threshold)
    )
    _ApplicableDM32Inputs.validate(frame.loc[applicable])
    results = {field: [float("nan")] * len(frame) for field in _RESULT_FIELDS}
    outcomes = [NOT_APPLICABLE] * len(frame)
    errors: list[str | None] = [None] * len(frame)
    for position, (index, row) in enumerate(frame.iterrows()):
        if not applicable.iloc[position]:
            continue
        pr_a = float(row["dm32_pr_a"])
        flow = float(row["dm32_flow"])
        configured_ring = str(row["fan_range_dm32"])
        real_ring = str(row["fan_range_real"])
        try:
            pr_b = _estimate_pr_b(pr_a, flow, configured_ring)
            reconstructed = fan_flow(pr_a, pr_b, configured_ring)
            corrected = fan_flow(pr_a, pr_b, real_ring)
        except (ValueError, RuntimeError, OverflowError) as exc:
            context = ValueError(
                f"ts={row['ts']}, "
                f"fan_range_dm32={configured_ring}, "
                f"fan_range_real={real_ring}: {exc}"
            )
            raise calculation_error(
                DM32CalculationInputs.to_schema(), frame, position,
                "DM32 correction", context,
            ) from exc
        results["dm32_pr_b_est"][position] = pr_b
        results["dm32_flow_est_error"][position] = flow - reconstructed
        results["dm32_flow_corrected"][position] = corrected
        outcomes[position] = NO_ERROR
    for field, values in results.items():
        frame[field] = pd.array(values, dtype="float64")
    frame["dm32_flow_error_message"] = pd.Categorical(
        outcomes, dtype=FLOW_OUTCOME_DTYPE
    )
    frame["dm32_flow_error_detail"] = pd.array(errors, dtype="string")
    return CorrectedTestData.validate(frame)
