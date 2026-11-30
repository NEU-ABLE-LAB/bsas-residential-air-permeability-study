"""Categorical outcomes distinguish success, unavailable rows, and failures."""

from datetime import datetime

import pandas as pd
import pytest
from pandera.errors import SchemaError

from itba_infiltration_calcs.data.fan_correction import correct_dm32_data
from itba_infiltration_calcs.data.flow_outcomes import (
    FLOW_OUTCOME_DTYPE,
    NO_ERROR,
    NOT_APPLICABLE,
    flow_failure_mask,
)
from itba_infiltration_calcs.data.gsheets.data import data_dataframe
from itba_infiltration_calcs.data.iso9972.analysis import _exclusion_reason
from itba_infiltration_calcs.data.iso9972.measurements import (
    instrument_measurements,
)
from itba_infiltration_calcs.data.iso9972.models import InstrumentMeasurement
from itba_infiltration_calcs.data.testo_flow_calc import calculate_testo_flow
from itba_infiltration_calcs.display.flow_outcomes import (
    building_outcome_statistics,
    outcome_statistics,
)


def test_outcomes_and_details_survive_reshaping_without_mutation():
    record = {
        "ts": datetime(2026, 11, 17, 10),
        "fan_range_real": "C8",
        "fan_range_dm32": "C8",
        "dm32_pr_a": 25.0,
        "dm32_flow": 1300.0,
        "testo_pr_a": 25.0,
        "testo_pr_b": 300.0,
    }
    raw = data_dataframe(
        [
            record,
            {**record, "fan_range_real": None},
            {**record, "dm32_flow": 1300.0, "testo_pr_b": 300.0},
            {**record, "dm32_flow": 1300.0, "testo_pr_b": 300.0},
            {**record, "dm32_pr_a": 1.0, "testo_pr_a": None},
            {**record, "dm32_pr_a": None},
        ]
    )
    raw.index = ["duplicate"] * len(raw)
    original = raw.copy(deep=True)
    corrected = correct_dm32_data(raw, pressure_zero_threshold=5.0)
    calculated = calculate_testo_flow(corrected)
    reshaped = instrument_measurements(calculated)
    pd.testing.assert_frame_equal(raw, original)
    assert corrected.dm32_flow_error_message.tolist() == [
        NO_ERROR,
        NOT_APPLICABLE,
        NO_ERROR,
        NO_ERROR,
        NOT_APPLICABLE,
        NOT_APPLICABLE,
    ]
    # Testo can succeed even when DM32 was skipped or cannot be calculated.
    assert calculated.testo_flow_error_message.tolist() == [
        NO_ERROR, NOT_APPLICABLE, NO_ERROR, NO_ERROR, NO_ERROR, NO_ERROR,
    ]
    for frame, outcome, detail in [
        (corrected, "dm32_flow_error_message", "dm32_flow_error_detail"),
        (calculated, "testo_flow_error_message", "testo_flow_error_detail"),
        (reshaped, "error_message", "error_detail"),
    ]:
        assert frame[outcome].dtype == FLOW_OUTCOME_DTYPE
        assert frame[outcome].notna().all()
        assert frame[detail].notna().equals(flow_failure_mask(frame[outcome]))
    for instrument, source in [("dm32", "dm32"), ("testo", "testo")]:
        rows = reshaped.loc[reshaped.instrument.eq(instrument)]
        assert (
            rows.error_message.tolist()
            == calculated[f"{source}_flow_error_message"].tolist()
        )
        assert (
            rows.error_detail.tolist()
            == calculated[f"{source}_flow_error_detail"].tolist()
        )
    summary = outcome_statistics(reshaped, "error_message", by_instrument=True)
    assert summary.groupby("Instrument")["Count"].sum().eq(len(raw)).all()
    assert list(summary) == ["Instrument", "Category", "Count"]


def test_rejects_retained_failure_outcomes():
    frame = InstrumentMeasurement.empty()
    frame["error_message"] = frame["error_message"].cat.add_categories(
        ["Calculation failed"]
    )
    with pytest.raises(SchemaError):
        InstrumentMeasurement.validate(frame)


def test_empty_frames_have_shared_categories_and_summary_headers():
    calculated = calculate_testo_flow(correct_dm32_data(data_dataframe([])))
    instrument = instrument_measurements(calculated)
    assert instrument.error_message.dtype == FLOW_OUTCOME_DTYPE
    assert (
        InstrumentMeasurement.empty().error_message.dtype == FLOW_OUTCOME_DTYPE
    )
    summary = outcome_statistics(
        instrument, "error_message", by_instrument=True
    )
    assert summary.empty
    assert list(summary) == ["Instrument", "Category", "Count"]
    combined = building_outcome_statistics(
        {"ABCD": instrument}, "error_message", by_instrument=True
    )
    assert combined.empty
    assert list(combined) == ["Instrument", "Category", "ABCD"]
    assert str(combined.ABCD.dtype) == "int64"


def test_fit_exclusion_does_not_treat_success_or_unavailable_as_failure():
    frame = pd.DataFrame(
        {
            "labelled_zero_candidate": [False] * 2,
            "error_message": pd.Categorical(
                [NO_ERROR, NOT_APPLICABLE],
                dtype=FLOW_OUTCOME_DTYPE,
            ),
            "check_pressure": ["pass"] * 2,
            "check_flow": ["pass", "missing"],
            "pressure_measured_pa": [25.0] * 2,
            "pressure_induced_pa": [25.0] * 2,
            "eligible_for_fit": [True, False],
        }
    )
    reasons = _exclusion_reason(frame)
    assert pd.isna(reasons.iloc[0])
    assert reasons.iloc[1] == "missing or invalid flow"


@pytest.mark.parametrize("outcomes", [[NO_ERROR], [NOT_APPLICABLE]])
def test_single_category_statistics(outcomes):
    frame = pd.DataFrame(
        {"outcome": pd.Categorical(outcomes, dtype=FLOW_OUTCOME_DTYPE)}
    )
    assert outcome_statistics(frame, "outcome").to_dict("records") == [
        {"Category": outcomes[0], "Count": 1}
    ]


def test_building_statistics_align_categories_and_preserve_id_order():
    frames = {
        "EFGH": pd.DataFrame({"outcome": [NOT_APPLICABLE, NOT_APPLICABLE]}),
        "ABCD": pd.DataFrame({"outcome": [NO_ERROR, NO_ERROR]}),
        "EMPTY": pd.DataFrame({"outcome": []}),
    }
    result = building_outcome_statistics(frames, "outcome")
    assert result.to_dict("records") == [
        {"Category": NO_ERROR, "EFGH": 0, "ABCD": 2, "EMPTY": 0},
        {"Category": NOT_APPLICABLE, "EFGH": 2, "ABCD": 0, "EMPTY": 0},
    ]
    assert list(result) == ["Category", "EFGH", "ABCD", "EMPTY"]
    assert result.iloc[:, 1:].dtypes.eq("int64").all()
