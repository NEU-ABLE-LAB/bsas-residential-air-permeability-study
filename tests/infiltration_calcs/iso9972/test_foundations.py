"""Independent numerical checks for ISO calculation foundations."""

from datetime import datetime, timedelta
from math import exp, sqrt

import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaError
from scipy.stats import t

from itba_infiltration_calcs.data.fan_correction import correct_dm32_data
from itba_infiltration_calcs.data.fan_curves import fan_flow
from itba_infiltration_calcs.data.gsheets.data import data_dataframe
from itba_infiltration_calcs.data.iso9972.analysis import (
    calculate_iso_buildings,
)
from itba_infiltration_calcs.data.iso9972.environment import (
    air_density,
    envelope_flow,
    reference_density,
)
from itba_infiltration_calcs.data.iso9972.measurements import (
    instrument_measurements,
    is_baseline_label,
    nominal_pressure,
)
from itba_infiltration_calcs.data.iso9972.metrics import (
    derived_metrics,
    standard_coefficient,
)
from itba_infiltration_calcs.data.iso9972.regression import fit_leakage_curve
from itba_infiltration_calcs.data.iso9972.zero_flow import (
    baseline_offset,
    summarize_zero_flow,
)
from itba_infiltration_calcs.data.testo_flow_calc import calculate_testo_flow


def test_density_and_flow() -> None:
    assert reference_density() == pytest.approx(101300 / (287.055 * 293.15))
    assert air_density(20, 50, 101300) < air_density(20, 0, 101300)
    assert air_density(30, 0, 101300) < air_density(20, 0, 101300)
    assert air_density(20, 0, 90000) < air_density(20, 0, 101300)
    assert envelope_flow(100, "depressurization", 1.2, 1.0) == pytest.approx(
        100 * 1.6990108 * 1.2
    )
    assert envelope_flow(100, "pressurization", 1.2, 1.0) == pytest.approx(
        100 * 1.6990108 / 1.2
    )
    with pytest.raises(ValueError):
        air_density(20, 101, 101300)


def test_baseline() -> None:
    ts = [datetime(2025, 1, 1) + timedelta(seconds=i * 4) for i in range(10)]
    summary = summarize_zero_flow(ts, [5, -5] * 5)
    assert summary["mean_positive_pa"] == 5
    assert summary["mean_negative_pa"] == -5
    assert (
        summary["check_count"]
        == summary["check_duration"]
        == summary["check_sign_means"]
        == "pass"
    )
    assert summarize_zero_flow(ts[:9], [6] * 9)["check_sign_means"] == "fail"
    assert summarize_zero_flow(ts[:9], [0] * 9)["check_count"] == "fail"
    assert summarize_zero_flow(ts[:10], [1] * 10)["check_duration"] == "pass"
    assert (
        summarize_zero_flow([ts[0]] * 10, [1] * 10)["check_duration"] == "fail"
    )
    assert summarize_zero_flow([], [])["check_count"] == "unknown"
    assert np.isnan(summarize_zero_flow(ts, [1] * 10)["mean_negative_pa"])
    assert baseline_offset(2, 4) == (3, "both periods available")
    assert baseline_offset(float("nan"), 4)[0] == 4
    assert baseline_offset(float("nan"), float("nan"))[0] == 0


def test_missing_and_invalid_environment(metadata_frame) -> None:
    metadata = metadata_frame(
        [
            {
                "id": "ABCD",
                "test_start_int_temp": 20.0,
                "test_start_ext_temp": 10.0,
            }
        ]
    )
    result = calculate_iso_buildings(metadata, {})
    assert result.iloc[0]["rho_int"] == pytest.approx(
        101300 / (287.055 * 293.15)
    )
    assert result.iloc[0]["check_humidity"] == "unknown"
    assert (
        "standard pressure assumed"
        in result.iloc[0]["environment_assumptions"]
    )
    metadata["test_start_int_rh"] = 150.0
    with pytest.raises(SchemaError, match="less_than_or_equal_to"):
        calculate_iso_buildings(metadata, {})


def test_combined_observations_and_fallback(
    instrument_frame, iso_pipeline, metadata_frame
) -> None:
    row = {
        "ts": datetime(2025, 1, 1),
        "target_pr": "A 20 Pa depr",
        "bldg_config": None,
        "dm32_pr_a": -21.0,
        "testo_pr_a": 19.0,
        "dm32_flow_corrected": 50.0,
        "testo_flow_est": 60.0,
    }
    _, measurements, _ = iso_pipeline(
        metadata_frame([{"id": "ABCD"}]),
        {"ABCD": instrument_frame([row, {**row, "testo_pr_a": None}])},
    )
    points = measurements["ABCD"]
    assert len(points) == 4
    assert points["mode"].tolist() == [
        "depressurization",
        "pressurization",
        "depressurization",
        "depressurization",
    ]
    assert points.loc[3, "pressure_source"] == "dm32_pr_a"
    assert points.loc[0, "pressure_sign_disagreement"]
    assert nominal_pressure("step 20 Pa to 30 Pa", -26) == (
        30,
        "measured pressure fallback",
    )
    assert is_baseline_label("0.0 Pa")
    assert not is_baseline_label("20.0 Pa")
    assert not is_baseline_label("0 Pa to 20 Pa")


def test_source_calculation_keeps_low_flow_and_independent_testo() -> None:
    low_flow = fan_flow(-1.0, 15.0, "L1")
    data = data_dataframe(
        [
            {
                "ts": datetime(2026, 1, 1),
                "fan_range_real": "L1",
                "fan_range_dm32": "L1",
                "dm32_pr_a": -1.0,
                "dm32_flow": low_flow,
            },
            {
                "ts": datetime(2026, 1, 1, 0, 0, 1),
                "fan_range_real": "L1",
                "fan_range_dm32": "L1",
                "dm32_pr_a": -20.0,
                "dm32_flow": None,
                "testo_pr_a": -20.0,
                "testo_pr_b": 30.0,
            },
        ]
    )
    before = data.copy(deep=True)
    result = instrument_measurements(
        calculate_testo_flow(correct_dm32_data(data))
    )
    pd.testing.assert_frame_equal(data, before)
    dm32 = result[result["instrument"].eq("dm32")].reset_index(drop=True)
    testo = result[result["instrument"].eq("testo")].reset_index(drop=True)
    assert dm32.iloc[0]["flow_cfm"] == pytest.approx(low_flow)
    assert np.isnan(dm32.iloc[1]["flow_cfm"])
    assert testo.iloc[0]["flow_cfm"] == pytest.approx(fan_flow(-20, 30, "L1"))
    assert dm32["error_detail"].isna().all()
    assert testo["error_message"].tolist() == ["No error"]


def test_regression_and_conditional_intervals() -> None:
    p = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y = (
        np.log(8)
        + 0.65 * np.log(p)
        + np.array([0.01, -0.02, 0.01, -0.01, 0.01])
    )
    result = fit_leakage_curve(p.tolist(), np.exp(y).tolist())
    x = np.log(p)
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (intercept + slope * x)
    variance = residual @ residual / 3
    sxx = np.sum((x - x.mean()) ** 2)
    assert result["n"] == pytest.approx(slope)
    assert result["c_env"] == pytest.approx(exp(intercept))
    assert result["s_n"] == pytest.approx(sqrt(variance / sxx))
    assert result["cov_log_c_n"] == pytest.approx(-x.mean() * variance / sxx)
    assert result["n_ci_high"] == pytest.approx(
        slope + t.ppf(0.975, 3) * sqrt(variance / sxx)
    )
    assert np.isnan(fit_leakage_curve([10, 20], [100, 200])["s_n"])
    with pytest.raises(ValueError):
        fit_leakage_curve([10, 10], [100, 200])


def test_derived_quantities() -> None:
    c, n, rho = 10.0, 0.7, 1.2
    assert standard_coefficient(
        c, n, "depressurization", 1.1, 1.3, rho
    ) == pytest.approx(c * (1.3 / rho) ** 0.3)
    results = derived_metrics(
        c, n, rho, volume=100, envelope_area=50, floor_area=25
    )
    q = c * 50**n
    ela = c / 3600 * sqrt(rho / 2) * 10 ** (n - 0.5)
    assert results["q50_m3h"] == pytest.approx(q)
    assert results["n50_h"] == pytest.approx(q / 100)
    assert results["q_envelope"] == pytest.approx(q / 50)
    assert results["q_floor"] == pytest.approx(q / 25)
    assert results["ela10_m2"] == pytest.approx(ela)
    assert results["ela_envelope"] == pytest.approx(ela / 50)
    assert results["ela_floor"] == pytest.approx(ela / 25)
