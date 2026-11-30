"""Helpers for testing ISO analysis with calculated instrument readings."""

from datetime import date

import pandas as pd
import pytest

from itba_infiltration_calcs.data.flow_outcomes import (
    FLOW_OUTCOME_DTYPE,
    NO_ERROR,
    NOT_APPLICABLE,
)
from itba_infiltration_calcs.data.gsheets.data import data_dataframe
from itba_infiltration_calcs.data.gsheets.metadata import metadata_dataframe
from itba_infiltration_calcs.data.iso9972.measurements import (
    instrument_measurements,
)
from itba_infiltration_calcs.data.testo_flow_calc import TestoFlowData


@pytest.fixture
def metadata_frame():
    """Build full typed test metadata while explicitly supplying scenario fields."""

    def make_frame(rows):
        return metadata_dataframe(
            [
                {
                    "spreadsheet_id": row["id"] + "-source",
                    "bldg_name": row["id"],
                    "test_date": date(2026, 1, 1),
                    "test_start_time": None,
                    "test_end_time": None,
                    "notes": {},
                    **row,
                }
                for row in rows
            ]
        )

    return make_frame


@pytest.fixture
def instrument_frame():
    """Create instrument inputs from synthetic per-timestamp test readings."""

    def make_frame(rows):
        rows = list(rows)
        frame = data_dataframe(rows)
        for column in (
            "dm32_pr_b_est",
            "dm32_flow_est_error",
            "dm32_flow_corrected",
            "testo_flow_est",
            "dm32_testo_flow_error",
        ):
            frame[column] = pd.Series(
                [row.get(column, float("nan")) for row in rows],
                dtype="float64",
            )
        for column in ("dm32_flow_error_message", "testo_flow_error_message"):
            flow = (
                "dm32_flow_corrected"
                if column.startswith("dm32")
                else "testo_flow_est"
            )
            frame[column] = pd.Categorical(
                [
                    row.get(column)
                    or (
                        NO_ERROR if pd.notna(row.get(flow)) else NOT_APPLICABLE
                    )
                    for row in rows
                ],
                dtype=FLOW_OUTCOME_DTYPE,
            )
            detail = column.replace("_message", "_detail")
            frame[detail] = pd.array(
                [row.get(detail) for row in rows], dtype="string"
            )
        return instrument_measurements(TestoFlowData.validate(frame))

    return make_frame


@pytest.fixture
def iso_pipeline():
    from itba_infiltration_calcs.data.iso9972.analysis import (
        add_all_fit_diagnostics,
        calculate_all_iso_metrics,
        calculate_iso_building_checks,
        calculate_iso_building_environment,
        check_all_iso_measurements,
        correct_all_iso_measurements,
        fit_all_iso_curves,
    )

    def run(metadata, measurements):
        environment = calculate_iso_building_environment(metadata)
        buildings = calculate_iso_building_checks(environment, measurements)
        checked = check_all_iso_measurements(measurements)
        corrected = correct_all_iso_measurements(checked, buildings)
        fits = calculate_all_iso_metrics(
            fit_all_iso_curves(corrected), buildings
        )
        return buildings, add_all_fit_diagnostics(corrected, fits), fits

    return run
