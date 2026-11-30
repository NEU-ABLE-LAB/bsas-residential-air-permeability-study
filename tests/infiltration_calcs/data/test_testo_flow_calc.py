"""Check Testo pressure selection, flow comparisons, and dataframe integrity."""

from datetime import datetime

import pandas as pd
import pandera.pandas as pa
import pytest

from itba_infiltration_calcs.data.fan_correction import correct_dm32_data
from itba_infiltration_calcs.data.gsheets.data import data_dataframe
from itba_infiltration_calcs.data.testo_flow_calc import (
    TestoFlowData as FlowModel,
)
from itba_infiltration_calcs.data.testo_flow_calc import calculate_testo_flow

RESULT_FIELDS = ["testo_flow_est", "dm32_testo_flow_error"]


def corrected_frame(**overrides):
    return correct_dm32_data(
        data_dataframe(
            [
                {
                    "ts": datetime(2026, 11, 17, 10),
                    "fan_range_real": "C8",
                    "fan_range_dm32": "C8",
                    "dm32_pr_a": 25.0,
                    "dm32_flow": 1300.0,
                    "testo_pr_a": 25.0,
                    "testo_pr_b": 300.0,
                    **overrides,
                }
            ]
        )
    )


@pytest.mark.parametrize(
    "testo_pr_a,dm32_pr_a,expected",
    [
        (
            25.0,
            -25.0,
            1375.99017257,
        ),  # Prefer Testo, including opposite signs.
        (None, 25.0, 1375.99017257),  # Fall back to DM32.
        (25.0, None, 1375.99017257),  # Testo-only row still yields flow.
        (-25.0, 25.0, 1444.00015409),
    ],
)
def test_pressure_selection_and_error_sign(testo_pr_a, dm32_pr_a, expected):
    frame = corrected_frame(testo_pr_a=testo_pr_a, dm32_pr_a=dm32_pr_a)
    result = calculate_testo_flow(frame).iloc[0]
    assert result.testo_flow_est == pytest.approx(expected, abs=1e-6)
    if dm32_pr_a is None:
        assert pd.isna(result.dm32_testo_flow_error)
    else:
        assert result.dm32_testo_flow_error == pytest.approx(expected - 1300)


@pytest.mark.parametrize(
    "overrides",
    [
        {"fan_range_real": None},
        {"testo_pr_b": None},
        {"testo_pr_a": None, "dm32_pr_a": None},
    ],
)
def test_missing_required_inputs_leave_results_null(overrides):
    result = calculate_testo_flow(corrected_frame(**overrides))
    assert result[RESULT_FIELDS].isna().all().all()


@pytest.mark.parametrize("field", ["fan_range_dm32", "dm32_flow"])
def test_testo_estimate_does_not_require_dm32_correction_inputs(field):
    result = calculate_testo_flow(corrected_frame(**{field: None})).iloc[0]
    assert result.testo_flow_est == pytest.approx(1375.99017257)
    assert pd.isna(result.dm32_testo_flow_error)


def test_error_can_be_negative():
    result = calculate_testo_flow(corrected_frame(dm32_flow=1500)).iloc[0]
    assert result.dm32_testo_flow_error == pytest.approx(1375.99017257 - 1500)


def test_no_dm32_near_zero_threshold_applies_to_testo():
    result = calculate_testo_flow(corrected_frame(testo_pr_a=1)).iloc[0]
    assert result.testo_flow_est > 0


def test_uses_real_ring_with_reference_open_reading():
    frame = corrected_frame(
        fan_range_real="Open", testo_pr_a=-25, testo_pr_b=145
    )
    result = calculate_testo_flow(frame).iloc[0]
    assert result.testo_flow_est == pytest.approx(6779.10865020, abs=1e-6)
    assert result.dm32_testo_flow_error == pytest.approx(
        6779.10865020 - frame.iloc[0].dm32_flow_corrected, abs=1e-6
    )


@pytest.mark.parametrize(
    "overrides,reason",
    [
        ({"testo_pr_a": 0}, "zero port-A"),
        ({"testo_pr_a": float("inf")}, "finite"),
        ({"testo_pr_b": float("inf")}, "finite"),
        ({"testo_pr_b": 30}, "validity"),
        ({"testo_pr_a": -25, "testo_pr_b": -300}, "validity"),
    ],
)
def test_invalid_complete_inputs_raise_context_without_dm32_fallback(
    overrides, reason
):
    frame = corrected_frame(**overrides)
    frame.index = ["reading-42"]
    original = frame.copy(deep=True)
    with pytest.raises(pa.errors.SchemaError) as caught:
        calculate_testo_flow(frame)
    message = str(caught.value)
    if "inf" in repr(overrides):
        assert caught.value.check.name == "less_than"
    else:
        assert reason in message
        for context in [
            "reading-42", "2026-11-17 10:00:00",
            "fan_range_real=C8", "port_a_source=testo_pr_a",
        ]:
            assert context in message
    pd.testing.assert_frame_equal(frame, original)


def test_preserves_all_corrected_columns_dtypes_order_and_duplicate_index():
    frame = pd.concat([corrected_frame(), corrected_frame(testo_pr_a=None)])
    frame.index = pd.Index(["duplicate", "duplicate"], name="reading")
    original = frame.copy(deep=True)
    result = calculate_testo_flow(frame)
    pd.testing.assert_frame_equal(frame, original)
    pd.testing.assert_frame_equal(result[list(frame.columns)], original)
    assert list(result.columns) == [
        *frame.columns,
        *RESULT_FIELDS,
        "testo_flow_error_message",
        "testo_flow_error_detail",
    ]
    assert all(
        str(result[field].dtype) == "float64" for field in RESULT_FIELDS
    )
    FlowModel.validate(result)


def test_empty_frame_has_full_schema():
    frame = correct_dm32_data(data_dataframe([]))
    result = calculate_testo_flow(frame)
    assert result.empty
    assert list(result.columns) == [
        *frame.columns,
        *RESULT_FIELDS,
        "testo_flow_error_message",
        "testo_flow_error_detail",
    ]
    assert all(
        str(result[field].dtype) == "float64" for field in RESULT_FIELDS
    )
    FlowModel.validate(result)


def test_rejects_raw_frame_without_corrections():
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        calculate_testo_flow(data_dataframe([]))
