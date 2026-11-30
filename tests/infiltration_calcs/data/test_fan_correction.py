"""Reconstruct the supplied Retrotec reference and check correction failures."""

from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import pandera.pandas as pa
import pytest

from itba_infiltration_calcs.data import fan_correction as correction
from itba_infiltration_calcs.data import fan_curves
from itba_infiltration_calcs.data.gsheets.data import (
    DATA_SCHEMA,
    FAN_RANGES,
    data_dataframe,
)

# Fixed reference fixtures, independent of the production coefficient table.
# The last column retains unrounded CFM for tight solver-precision assertions.
REFERENCE_ROWS = [
    ("Open", -25, 145, 6779.1, 6779.10865020),
    ("A", 25, 300, 4484.4, 4484.43818068),
    ("B", 25, 300, 2900.1, 2900.05671669),
    ("C8", 25, 300, 1376.0, 1375.99017257),
    ("C6", 25, 300, 1061.6, 1061.61804814),
    ("C4", 25, 300, 731.3, 731.25651346),
    ("C2", 25, 300, 401.0, 400.99881304),
    ("C1", 25, 300, 239.4, 239.36128154),
    ("L4", 25, 300, 62.4, 62.38114559),
    ("L2", 25, 300, 35.1, 35.13914785),
    ("L1", 25, 300, 18.8, 18.81756096),
]
RESULT_FIELDS = ["dm32_pr_b_est", "dm32_flow_est_error", "dm32_flow_corrected"]


def make_frame(**overrides):
    return data_dataframe(
        [
            {
                "ts": datetime(2026, 11, 17, 10),
                "fan_range_real": "Open",
                "fan_range_dm32": "C8",
                "dm32_pr_a": -25.0,
                "dm32_flow": 1375.99017257,
                **overrides,
            }
        ]
    )


@pytest.mark.parametrize("ring,pr_a,pr_b,displayed,unrounded", REFERENCE_ROWS)
def test_reconstructs_every_image_pr_b_with_flow_rounding(
    ring, pr_a, pr_b, displayed, unrounded
):
    """The image rounds CFM to 0.1; do not demand nonexistent precision."""
    assert fan_curves.fan_flow(pr_a, pr_b, ring) == pytest.approx(
        displayed, abs=0.05, rel=0
    )
    lower = correction._estimate_pr_b(pr_a, displayed - 0.05, ring)
    upper = correction._estimate_pr_b(pr_a, displayed + 0.05, ring)
    frame = make_frame(
        fan_range_real=ring,
        fan_range_dm32=ring,
        dm32_pr_a=pr_a,
        dm32_flow=displayed,
    )
    result = correction.correct_dm32_data(frame).iloc[0]
    estimate = result.dm32_pr_b_est

    assert lower <= pr_b <= upper
    assert lower <= estimate <= upper
    # Propagate the image's rounding interval into a ring-specific Pa tolerance.
    assert estimate == pytest.approx(
        pr_b, abs=max(pr_b - lower, upper - pr_b), rel=0
    )
    assert result.dm32_flow_est_error == pytest.approx(0, abs=1e-6)
    assert result.dm32_flow_corrected == pytest.approx(displayed, abs=1e-6)


@pytest.mark.parametrize("ring,pr_a,pr_b,displayed,unrounded", REFERENCE_ROWS)
def test_reconstructs_reference_pr_b_at_solver_precision(
    ring, pr_a, pr_b, displayed, unrounded
):
    assert correction._estimate_pr_b(pr_a, unrounded, ring) == pytest.approx(
        pr_b, abs=1e-6, rel=0
    )


def test_reference_and_coefficients_cover_all_raw_fan_categories():
    assert tuple(row[0] for row in REFERENCE_ROWS) == FAN_RANGES
    assert tuple(fan_curves._FAN_CURVES) == FAN_RANGES


@pytest.mark.parametrize("pr_a", [-25.0, 25.0])
def test_corrects_c8_to_open_in_both_directions(pr_a):
    frame = make_frame(
        dm32_pr_a=pr_a,
        dm32_flow=fan_curves.fan_flow(pr_a, 300, "C8"),
    )
    result = correction.correct_dm32_data(frame).iloc[0]
    assert result.dm32_pr_b_est == pytest.approx(300, abs=1e-8)
    assert result.dm32_flow_est_error == pytest.approx(0, abs=1e-6)
    assert result.dm32_flow_corrected == pytest.approx(
        fan_curves.fan_flow(pr_a, 300, "Open"), abs=1e-6
    )


def test_open_inversion_selects_increasing_branch():
    # A second algebraic root exists above the peak; the reference uses 145 Pa.
    estimate = correction._estimate_pr_b(-25, 6779.1, "Open")
    assert estimate == pytest.approx(145, abs=0.001)
    assert estimate < 1000


@pytest.mark.parametrize(
    "pr_a,pr_b,ring,valid",
    [
        (5, 15, "B", False),  # Positive PrA: P > MF, strictly.
        (5, 15.001, "B", True),
        (-5, 10, "B", True),  # Negative PrA: P >= MF.
        (-5, 9.999, "B", False),
        (100, 150, "C8", False),  # Positive PrA: P > PrA*K2, strictly.
        (100, 150.001, "C8", True),
        (-100, 50, "C8", True),  # Negative PrA: P >= abs(PrA)*K2.
        (-100, 49.999, "C8", False),
        (-25, -300, "C8", False),
        (0, 300, "C8", False),
    ],
)
def test_sign_dependent_manufacturer_validity(pr_a, pr_b, ring, valid):
    if valid:
        assert fan_curves.fan_flow(pr_a, pr_b, ring) > 0
    else:
        with pytest.raises(ValueError):
            fan_curves.fan_flow(pr_a, pr_b, ring)


def test_positive_pr_a_infers_only_port_b_magnitude():
    assert fan_curves.fan_flow(25, -300, "C8") == pytest.approx(
        fan_curves.fan_flow(25, 300, "C8")
    )


def test_inverse_accepts_negative_boundary_but_rejects_positive_boundary():
    flow_at_boundary = fan_curves._FAN_CURVES["B"].flow(10, 5)
    assert correction._estimate_pr_b(-5, flow_at_boundary, "B") == 10
    with pytest.raises(ValueError, match="validity"):
        correction._estimate_pr_b(5, flow_at_boundary, "B")


@pytest.mark.parametrize(
    "field", ["fan_range_real", "fan_range_dm32", "dm32_pr_a", "dm32_flow"]
)
def test_missing_required_input_leaves_all_results_null(field):
    result = correction.correct_dm32_data(make_frame(**{field: None}))
    assert result[RESULT_FIELDS].isna().all().all()


@pytest.mark.parametrize(
    "pr_a,flow",
    [(0, 0), (4.999, 1000), (-4.999, 1000), (-25, 9.999), (-25, -9.999)],
)
def test_near_zero_readings_have_null_results(pr_a, flow):
    result = correction.correct_dm32_data(
        make_frame(dm32_pr_a=pr_a, dm32_flow=flow),
        pressure_zero_threshold=5,
        flow_zero_threshold=10,
    )
    assert result[RESULT_FIELDS].isna().all().all()


@pytest.mark.parametrize("pr_a", [-5.0, 5.0])
def test_pressure_cutoff_is_strict(pr_a):
    result = correction.correct_dm32_data(make_frame(dm32_pr_a=pr_a))
    assert result[RESULT_FIELDS].notna().all().all()


def test_flow_cutoff_is_strict():
    with pytest.raises(pa.errors.SchemaError, match="No solution"):
        correction.correct_dm32_data(make_frame(dm32_flow=10))


def test_custom_thresholds():
    frame = make_frame(dm32_pr_a=2)
    assert (
        correction.correct_dm32_data(frame, pressure_zero_threshold=5)[
            RESULT_FIELDS
        ]
        .isna()
        .all()
        .all()
    )
    result = correction.correct_dm32_data(frame, pressure_zero_threshold=1)
    assert result[RESULT_FIELDS].notna().all().all()
    result = correction.correct_dm32_data(frame, flow_zero_threshold=2000)
    assert result[RESULT_FIELDS].isna().all().all()


@pytest.mark.parametrize("threshold", [-1, float("nan"), float("inf")])
@pytest.mark.parametrize(
    "name", ["pressure_zero_threshold", "flow_zero_threshold"]
)
def test_invalid_thresholds_are_rejected(name, threshold):
    with pytest.raises(ValueError, match=name):
        correction.correct_dm32_data(make_frame(), **{name: threshold})


@pytest.mark.parametrize(
    "overrides,reason",
    [
        ({"dm32_flow": -10}, "positive flow"),
        ({"dm32_flow": 10}, "No solution"),
        ({"dm32_flow": float("inf")}, "finite"),
        ({"dm32_pr_a": float("inf")}, "finite"),
        ({"dm32_flow": 1e9, "fan_range_dm32": "Open"}, "No solution"),
        # Valid C8 inverse at P=30, but A needs P >= abs(PrA) = 50.
        (
            {
                "dm32_pr_a": -50,
                "dm32_flow": 439.74335103,
                "fan_range_real": "A",
            },
            "A ring validity",
        ),
    ],
)
def test_errors_identify_row_timestamp_and_both_rings(overrides, reason):
    frame = make_frame(**overrides)
    frame.index = ["reading-42"]
    original = frame.copy(deep=True)
    with pytest.raises(pa.errors.SchemaError) as caught:
        correction.correct_dm32_data(frame)
    message = str(caught.value)
    if "inf" in repr(overrides):
        assert caught.value.check.name == "less_than"
    elif overrides.get("dm32_flow", 1) < 0:
        assert caught.value.check.name == "greater_than"
    else:
        assert reason in message
        assert "reading-42" in message
        assert "2026-11-17 10:00:00" in message
        assert f"fan_range_dm32={frame.iloc[0].fan_range_dm32}" in message
        assert f"fan_range_real={frame.iloc[0].fan_range_real}" in message
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize(
    "failure", ["exception", "nonconvergence", "residual"]
)
def test_solver_failures_raise_contextual_errors(monkeypatch, failure):
    def failed_solver(*args, **kwargs):
        if failure == "exception":
            raise RuntimeError("solver failed")
        return SimpleNamespace(converged=failure != "nonconvergence", root=100)

    monkeypatch.setattr(correction, "root_scalar", failed_solver)
    with pytest.raises(pa.errors.SchemaError, match="DM32 correction"):
        correction.correct_dm32_data(make_frame())


def test_residual_uses_measured_minus_reconstructed_flow(monkeypatch):
    frame = make_frame()
    exact_estimate = correction._estimate_pr_b(
        -25, frame.iloc[0].dm32_flow, "C8"
    )
    monkeypatch.setattr(
        correction, "_estimate_pr_b", lambda *args: exact_estimate + 0.01
    )
    result = correction.correct_dm32_data(frame).iloc[0]
    expected = frame.iloc[0].dm32_flow - fan_curves.fan_flow(
        -25, exact_estimate + 0.01, "C8"
    )
    assert result.dm32_flow_est_error == pytest.approx(expected)
    assert result.dm32_flow_est_error < 0


def test_preserves_raw_values_dtypes_and_duplicate_index():
    frame = pd.concat([make_frame(), make_frame(dm32_pr_a=25)])
    frame.index = pd.Index(["duplicate", "duplicate"], name="reading")
    original = frame.copy(deep=True)
    result = correction.correct_dm32_data(frame)
    pd.testing.assert_frame_equal(frame, original)
    pd.testing.assert_frame_equal(result[list(DATA_SCHEMA.columns)], original)
    assert list(result.columns) == [
        *DATA_SCHEMA.columns,
        *RESULT_FIELDS,
        "dm32_flow_error_message",
        "dm32_flow_error_detail",
    ]
    assert all(
        str(result[field].dtype) == "float64" for field in RESULT_FIELDS
    )
    correction.CorrectedTestData.validate(result)


def test_empty_frame_has_full_corrected_schema():
    result = correction.correct_dm32_data(data_dataframe([]))
    assert result.empty
    assert list(result.columns) == [
        *DATA_SCHEMA.columns,
        *RESULT_FIELDS,
        "dm32_flow_error_message",
        "dm32_flow_error_detail",
    ]
    assert all(
        str(result[field].dtype) == "float64" for field in RESULT_FIELDS
    )
    correction.CorrectedTestData.validate(result)


def test_rejects_invalid_raw_schema():
    frame = make_frame().assign(unexpected=1)
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        correction.correct_dm32_data(frame)
