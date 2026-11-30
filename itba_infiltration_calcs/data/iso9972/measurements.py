"""Reshape calculated instrument flows and preserve source identity."""

import re

import pandas as pd
from pandera.typing import DataFrame

from itba_infiltration_calcs.data._labels import (
    is_baseline_label as is_baseline_label,  # noqa: PLC0414 - compatibility export
)
from itba_infiltration_calcs.data.flow_outcomes import FLOW_OUTCOME_DTYPE
from itba_infiltration_calcs.data.testo_flow_calc import TestoFlowData

from .models import InstrumentMeasurement


def prepare_all_iso_measurements(
    spreadsheet_ids: list[str],
    data_items: list[DataFrame[TestoFlowData]],
) -> dict[str, DataFrame[InstrumentMeasurement]]:
    """Reshape existing notebook outputs into frames keyed by building ID.

    Keys use the first four spreadsheet-ID characters, matching metadata.
    Each source row yields one row per observed instrument; invalid results fail
    schema validation.
    """
    if len(spreadsheet_ids) != len(data_items):
        raise ValueError(
            "Provide one measurement dataframe per spreadsheet ID"
        )
    keys = [key[:4] for key in spreadsheet_ids]
    if len({key.casefold() for key in keys}) != len(keys):
        raise ValueError("Building IDs must be unique after shortening")
    return {
        key: instrument_measurements(frame)
        for key, frame in zip(keys, data_items, strict=True)
    }


def instrument_measurements(
    data: DataFrame[TestoFlowData],
) -> DataFrame[InstrumentMeasurement]:
    """Reshape validated flows; retain pressure-only and baseline observations."""
    frame = TestoFlowData.validate(data)
    if frame.empty:
        return InstrumentMeasurement.empty()
    records: list[dict[str, object]] = []
    for position, (_, row) in enumerate(frame.iterrows()):
        dm, testo = row["dm32_pr_a"], row["testo_pr_a"]
        for (
            instrument,
            raw_pressure,
            pressure,
            source,
            flow,
            error,
            detail,
        ) in (
            (
                "dm32",
                dm,
                dm,
                "dm32_pr_a",
                row["dm32_flow_corrected"],
                row["dm32_flow_error_message"],
                row["dm32_flow_error_detail"],
            ),
            (
                "testo",
                testo,
                testo if pd.notna(testo) else dm,
                "testo_pr_a" if pd.notna(testo) else "dm32_pr_a",
                row["testo_flow_est"],
                row["testo_flow_error_message"],
                row["testo_flow_error_detail"],
            ),
        ):
            inputs = (
                (dm, row["dm32_flow"], flow)
                if instrument == "dm32"
                else (testo, row["testo_pr_b"], flow)
            )
            if not any(pd.notna(value) for value in inputs):
                continue
            records.append(
                {
                    "ts": row["ts"],
                    "row_number": position,
                    "instrument": instrument,
                    "target_pr": row["target_pr"],
                    "bldg_config": row["bldg_config"],
                    "fan_range_real": row["fan_range_real"],
                    "pressure_raw_pa": raw_pressure,
                    "fan_pressure_pa": (
                        row["dm32_pr_b_est"]
                        if instrument == "dm32"
                        else row["testo_pr_b"]
                    ),
                    "pressure_measured_pa": pressure,
                    "pressure_source": source,
                    "dm32_flow": row["dm32_flow"],
                    "flow_cfm": flow,
                    "error_message": error,
                    "error_detail": detail,
                }
            )
    if not records:
        return InstrumentMeasurement.empty()
    result = pd.DataFrame.from_records(records)
    for column in ("target_pr", "bldg_config", "error_detail"):
        result[column] = result[column].astype("string")
    result["error_message"] = result["error_message"].astype(
        FLOW_OUTCOME_DTYPE
    )
    result["fan_range_real"] = result["fan_range_real"].astype(
        frame["fan_range_real"].dtype
    )
    for column in (
        "pressure_raw_pa",
        "fan_pressure_pa",
        "pressure_measured_pa",
        "dm32_flow",
        "flow_cfm",
    ):
        result[column] = pd.to_numeric(
            result[column].where(result[column].notna(), float("nan")),
            errors="raise",
        ).astype("float64")
    return InstrumentMeasurement.validate(result)


def validate_instrument_measurements(
    data: DataFrame[InstrumentMeasurement],
) -> DataFrame[InstrumentMeasurement]:
    """Validate source identities and shared context for observed instruments."""
    return InstrumentMeasurement.validate(data)


def nominal_pressure(target: object, measured_pa: float) -> tuple[float, str]:
    """Return nominal magnitude and its source; never round fit pressures.

    A single number immediately followed by Pa, or an entirely numeric label,
    is recognized. Ambiguous labels use the nearest 10 Pa measured magnitude.
    """
    label = "" if pd.isna(target) else str(target).strip()
    values = re.findall(
        r"(?<![\w.])([+-]?\d+(?:\.\d+)?)\s*pa\b", label, flags=re.IGNORECASE
    )
    if len(values) == 1:
        return abs(float(values[0])), "target_pr"
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", label):
        return abs(float(label)), "target_pr"
    return 10 * round(abs(measured_pa) / 10), "measured pressure fallback"
