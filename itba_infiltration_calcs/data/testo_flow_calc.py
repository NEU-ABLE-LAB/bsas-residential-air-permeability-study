"""Estimate fan flow from Testo pressures and compare with corrected DM32 flow."""

import pandas as pd
import pandera.pandas as pa
from pandera.typing import DataFrame, Series

from ._labels import is_baseline_label
from ._validation import calculation_error, inherited_field_options
from .fan_correction import CorrectedTestData
from .fan_curves import fan_flow
from .flow_outcomes import (
    FLOW_OUTCOME_DTYPE,
    FLOW_OUTCOMES,
    NO_ERROR,
    NOT_APPLICABLE,
)


class TestoCalculationInputs(CorrectedTestData):
    """Validate recorded Testo pressures before calculating a result.

    See also:
        * [itba_infiltration_calcs.data.fan_correction.CorrectedTestData][]
    """

    testo_pr_a: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        **inherited_field_options(CorrectedTestData, "testo_pr_a"),
    )

    testo_pr_b: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        **inherited_field_options(CorrectedTestData, "testo_pr_b"),
    )

    dm32_pr_a: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        **inherited_field_options(CorrectedTestData, "dm32_pr_a"),
    )


class TestoFlowData(CorrectedTestData):
    """Fan-corrected measurements plus nullable Testo flow and comparison.

    See also:
        * [itba_infiltration_calcs.data.fan_correction.CorrectedTestData][]
    """

    testo_flow_est: Series[float] = pa.Field(
        lt=float("inf"),
        nullable=True,
        ge=0,
        title="Estimated Testo flow",
        description=(
            "Real-ring flow from Testo port B and Testo port A, "
            "falling back to DM32 port A when Testo port A is missing"
        ),
        metadata={"unit": "CFM"},
    )
    dm32_testo_flow_error: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Testo minus corrected DM32 flow",
        description="Estimated Testo flow minus corrected DM32 flow",
        metadata={"unit": "CFM"},
    )
    testo_flow_error_message: Series[pd.CategoricalDtype] = pa.Field(
        dtype_kwargs={"categories": FLOW_OUTCOMES, "ordered": False},
        title="Testo calculation outcome",
        description="No error or Not applicable (missing inputs)",
    )
    testo_flow_error_detail: Series[pd.StringDtype] = pa.Field(
        isin=[None],
        nullable=True,
        title="Testo calculation error detail",
        description="Compatibility column; always null in validated results",
    )

    @pa.dataframe_check
    @classmethod
    def successful_testo_flow_available(cls, frame: pd.DataFrame) -> pd.Series:
        return (
            frame["testo_flow_error_message"].ne(NO_ERROR)
            | frame["testo_flow_est"].notna()
        )


def calculate_all_testo_flows(
    data_items: list[DataFrame[CorrectedTestData]],
) -> list[DataFrame[TestoFlowData]]:
    """Calculate Testo flows for each building in input order."""
    return [calculate_testo_flow(frame) for frame in data_items]


def calculate_testo_flow(
    data: DataFrame[CorrectedTestData],
) -> DataFrame[TestoFlowData]:
    """Append Testo flow and its difference from corrected DM32 flow, in CFM.

    Requires the real fan ring, Testo port B, and at least one port-A reading.
    Testo port A takes precedence whenever present; DM32 port A is the fallback.
    Missing inputs leave the estimate null with a Not applicable outcome.
    Successful estimates record No error. A missing corrected DM32 flow only
    leaves the numeric comparison null, so Testo-only readings can produce flow.
    The shared fan curve enforces finite pressures and its sign-dependent
    validity conditions, without applying the DM32 near-zero cutoffs.

    Returns a new validated frame preserving input columns, dtypes, row order,
    and index (including duplicate labels). The input is never modified.

    Raises:
        pandera.errors.SchemaError: If the input violates CorrectedTestData.

    Invalid readings and failed calculations raise a Pandera schema error.
    No partial result or fallback from an invalid Testo pressure is returned.
    """
    frame = TestoCalculationInputs.validate(data).copy(deep=True)
    estimates = [float("nan")] * len(frame)
    outcomes = [NOT_APPLICABLE] * len(frame)
    errors: list[str | None] = [None] * len(frame)
    for position, (index, row) in enumerate(frame.iterrows()):
        if is_baseline_label(row["target_pr"]):
            continue
        if pd.isna(row["fan_range_real"]) or pd.isna(row["testo_pr_b"]):
            continue
        source = "testo_pr_a" if pd.notna(row["testo_pr_a"]) else "dm32_pr_a"
        if pd.isna(row[source]):
            continue
        ring = str(row["fan_range_real"])
        try:
            estimates[position] = fan_flow(
                float(row[source]), float(row["testo_pr_b"]), ring
            )
            outcomes[position] = NO_ERROR
        except (ValueError, OverflowError) as exc:
            context = ValueError(
                f"ts={row['ts']}, fan_range_real={ring}, "
                f"port_a_source={source}: {exc}"
            )
            raise calculation_error(
                TestoCalculationInputs.to_schema(), frame, position,
                "Testo flow calculation", context,
            ) from exc
    frame["testo_flow_est"] = pd.array(estimates, dtype="float64")
    frame["dm32_testo_flow_error"] = (
        frame["testo_flow_est"] - frame["dm32_flow_corrected"]
    )
    frame["testo_flow_error_message"] = pd.Categorical(
        outcomes, dtype=FLOW_OUTCOME_DTYPE
    )
    frame["testo_flow_error_detail"] = pd.array(errors, dtype="string")
    return TestoFlowData.validate(frame)
