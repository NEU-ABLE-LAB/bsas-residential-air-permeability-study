"""Offline workflow and evidence-limited status checks."""

from datetime import datetime, timedelta
from math import log, sqrt

import pandas as pd
import pytest

from itba_infiltration_calcs.data.iso9972.analysis import (
    summarize_all_iso_configurations,
)
from itba_infiltration_calcs.data.iso9972.uncertainty import (
    derived_standard_uncertainties,
    propagate_covariance,
)
from itba_infiltration_calcs.data.iso9972.validation import (
    pressure_sequence_checks,
)


def test_offline_workflow_keeps_instruments_and_configuration(
    instrument_frame, iso_pipeline, metadata_frame
) -> None:
    t0 = datetime(2026, 1, 1, 10)
    rows = []
    for i in range(10):
        rows.append(
            {
                "ts": t0 + timedelta(seconds=4 * i),
                "target_pr": "0 Pa baseline before",
                "bldg_config": None,
                "dm32_pr_a": 0.1,
                "testo_pr_a": 0.1,
                "dm32_flow_corrected": float("nan"),
                "testo_flow_est": float("nan"),
            }
        )
    for i, pressure in enumerate([10, 20, 30, 40, 50]):
        flow = 8 * pressure**0.7 / 1.6990108
        rows.append(
            {
                "ts": t0 + timedelta(seconds=50 + 10 * i),
                "target_pr": f"{pressure} Pa",
                "bldg_config": None,
                "dm32_pr_a": pressure + 0.1,
                "testo_pr_a": pressure + 0.1,
                "dm32_flow_corrected": flow,
                "testo_flow_est": flow,
            }
        )
    for i in range(10):
        rows.append(
            {
                "ts": t0 + timedelta(seconds=110 + 4 * i),
                "target_pr": "0 Pa baseline after",
                "bldg_config": None,
                "dm32_pr_a": 0.1,
                "testo_pr_a": 0.1,
                "dm32_flow_corrected": float("nan"),
                "testo_flow_est": float("nan"),
            }
        )
    frame = instrument_frame(rows)
    original = frame.copy(deep=True)
    meta = metadata_frame(
        [
            {
                "id": "ABCD",
                "bldg_vol": 100.0,
                "bldg_env_area": 80.0,
                "bldg_floor_area": 50.0,
                "bldg_height": 4.0,
                "test_start_int_temp": 20.0,
                "test_end_int_temp": 20.0,
                "test_start_ext_temp": 20.0,
                "test_end_ext_temp": 20.0,
                "test_start_int_rh": 0.0,
                "test_end_int_rh": 0.0,
                "test_start_ext_rh": 0.0,
                "test_end_ext_rh": 0.0,
                "test_start_air_pressure": 101300.0,
                "test_end_air_pressure": 101300.0,
                "notes": {"private": "example"},
            }
        ]
    )
    buildings, measurements, fits = iso_pipeline(meta, {"ABCD": frame})
    pd.testing.assert_frame_equal(frame, original)
    assert len(measurements["ABCD"]) == 50
    assert measurements["ABCD"]["used_in_fit"].sum() == 10
    assert set(measurements["ABCD"].instrument) == {"dm32", "testo"}
    assert fits["ABCD"].iloc[0]["n"] == pytest.approx(0.7)
    assert fits["ABCD"].iloc[0]["c_env"] == pytest.approx(8)
    assert summarize_all_iso_configurations(fits)["ABCD"].iloc[0][
        "q50_m3h"
    ] == pytest.approx(8 * 50**0.7)
    assert fits["ABCD"].iloc[0]["iso_status"] == "incomplete evidence"
    assert buildings.loc[("ABCD", pd.NA), "notes"] == {"private": "example"}
    assert set(
        measurements["ABCD"].loc[
            measurements["ABCD"]["used_in_fit"], "baseline_before_sample_count"
        ]
    ) == {10}


def test_plot_without_environment(
    monkeypatch: pytest.MonkeyPatch,
    capsys,
    instrument_frame,
    iso_pipeline,
    metadata_frame,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    from itba_infiltration_calcs.display.iso9972 import plot_iso_results

    meta = metadata_frame(
        [
            {
                "id": "ABCD",
                "bldg_vol": 1.0,
                "bldg_env_area": 1.0,
                "bldg_floor_area": 1.0,
            }
        ]
    )
    data = pd.DataFrame(
        [
            {
                "ts": datetime(2026, 1, 1),
                "target_pr": "20 Pa",
                "bldg_config": None,
                "dm32_pr_a": 20.0,
                "testo_pr_a": None,
                "dm32_flow_corrected": 50.0,
                "testo_flow_est": None,
            }
        ]
    )
    _buildings, measurements, fits = iso_pipeline(
        meta, {"ABCD": instrument_frame(data.to_dict("records"))}
    )
    created = []
    monkeypatch.setattr(plt, "subplots", lambda *a, **k: created.append(True))
    plot_iso_results(measurements, fits)
    assert not created
    assert (
        "building ABCD, configuration (missing): no usable envelope flows"
        in capsys.readouterr().out
    )


def test_fit_without_geometry_retains_calculable_metrics(
    instrument_frame, iso_pipeline, metadata_frame
) -> None:
    metadata = metadata_frame(
        [
            {
                "id": "ABCD",
                "test_start_int_temp": 20.0,
                "test_start_ext_temp": 20.0,
                "notes": {"private": "example"},
            }
        ]
    )
    measurements = pd.DataFrame(
        [
            {
                "ts": datetime(2026, 1, 1, 0, 0, i),
                "target_pr": f"{pressure} Pa",
                "bldg_config": None,
                "dm32_pr_a": pressure,
                "testo_pr_a": None,
                "dm32_flow_corrected": 8 * pressure**0.7 / 1.6990108,
                "testo_flow_est": None,
            }
            for i, pressure in enumerate((20.0, 40.0))
        ]
    )
    buildings, measurements, fits = iso_pipeline(
        metadata, {"ABCD": instrument_frame(measurements.to_dict("records"))}
    )
    assert fits["ABCD"].iloc[0]["q50_m3h"] > 0
    assert pd.isna(fits["ABCD"].iloc[0]["n50_h"])
    assert "test_start_int_temp" in buildings
    assert buildings.loc[("ABCD", pd.NA), "notes"] == {"private": "example"}


def test_unlabelled_near_zero_baseline_is_provisional(
    instrument_frame, iso_pipeline, metadata_frame
) -> None:
    t0 = datetime(2026, 1, 1)
    metadata = metadata_frame(
        [
            {
                "id": "ABCD",
                "bldg_vol": 100.0,
                "bldg_env_area": 80.0,
                "bldg_floor_area": 50.0,
                "test_start_int_temp": 20.0,
                "test_start_ext_temp": 20.0,
            }
        ]
    )
    rows = []
    for base in (0, 100):
        for i in range(10):
            rows.append(
                {
                    "ts": t0 + timedelta(seconds=base + 4 * i),
                    "target_pr": None,
                    "bldg_config": None,
                    "dm32_pr_a": 0.2,
                    "dm32_flow": 0.0,
                    "testo_pr_a": None,
                    "dm32_flow_corrected": float("nan"),
                    "testo_flow_est": float("nan"),
                }
            )
    for i, pressure in enumerate((20.0, 40.0)):
        rows.append(
            {
                "ts": t0 + timedelta(seconds=50 + 10 * i),
                "target_pr": f"{pressure} Pa",
                "bldg_config": None,
                "dm32_pr_a": pressure + 0.2,
                "dm32_flow": 50.0,
                "testo_pr_a": None,
                "dm32_flow_corrected": 50.0,
                "testo_flow_est": float("nan"),
            }
        )
    ordered = pd.DataFrame(rows).sort_values("ts").to_dict("records")
    _, measurements, _fits = iso_pipeline(
        metadata, {"ABCD": instrument_frame(ordered)}
    )
    used = measurements["ABCD"].loc[measurements["ABCD"]["used_in_fit"]]
    assert (
        used["baseline_before_candidate_basis"].eq("near-zero heuristic").all()
    )
    assert used["baseline_before_sample_count"].eq(10).all()
    assert used["baseline_assumption"].str.startswith("provisional").all()
    assert used["pressure_induced_pa"].tolist() == pytest.approx([20.0, 40.0])


def test_sequence_and_covariance() -> None:
    checks = pressure_sequence_checks(
        [10, 20, 30, 40, 50], [10, 20, 30, 40, 50], 2, 0.5, 0.98
    )
    assert (
        checks["check_min_pressure"]
        == checks["check_max_pressure"]
        == checks["check_exponent"]
        == "pass"
    )
    assert (
        pressure_sequence_checks([10, 20], [10, 20], 0)["check_max_pressure"]
        == "fail"
    )
    assert propagate_covariance([2, 1], [[4, 1], [1, 9]]) == pytest.approx(
        sqrt(29)
    )
    with pytest.raises(ValueError):
        propagate_covariance([1, 1], [[1, 2], [2, 1]])


def test_derived_uncertainty_preserves_covariance() -> None:
    covariance = [[0.0] * 6 for _ in range(6)]
    covariance[0][0], covariance[1][1] = 0.01, 0.0004
    covariance[0][1] = covariance[1][0] = -0.001
    covariance[3][3] = 4.0
    uncertainty = derived_standard_uncertainties(
        10, 0.7, 1.2, 100, 50, 25, covariance
    )
    q = 10 * 50**0.7
    variance = 0.01 + log(50) ** 2 * 0.0004 - 2 * log(50) * 0.001
    assert uncertainty["q_pr_m3h"] == pytest.approx(q * sqrt(variance))
    assert uncertainty["n_pr_h"] == pytest.approx(
        q / 100 * sqrt(variance + 4 / 100**2)
    )


def test_mode_results_are_averaged_after_fitting(
    instrument_frame, iso_pipeline, metadata_frame
) -> None:
    meta = metadata_frame(
        [
            {
                "id": "ABCD",
                "bldg_vol": 100.0,
                "bldg_env_area": 80.0,
                "bldg_floor_area": 50.0,
                "test_start_int_temp": 20.0,
                "test_start_ext_temp": 20.0,
            }
        ]
    )
    rows = []
    for mode, coefficient, exponent in [(-1, 8.0, 0.6), (1, 12.0, 0.8)]:
        for pressure in (20.0, 40.0):
            rows.append(
                {
                    "ts": datetime(2026, 1, 1) + timedelta(seconds=len(rows)),
                    "target_pr": f"{pressure} Pa",
                    "bldg_config": None,
                    "dm32_pr_a": mode * pressure,
                    "testo_pr_a": None,
                    "dm32_flow_corrected": coefficient
                    * pressure**exponent
                    / 1.6990108,
                    "testo_flow_est": None,
                }
            )
    _buildings, _measurements, fits = iso_pipeline(
        meta, {"ABCD": instrument_frame(rows)}
    )
    assert len(fits["ABCD"]) == 2
    assert fits["ABCD"]["check_iso_min_levels"].eq("fail").all()
    assert fits["ABCD"]["check_r_squared"].eq("unknown").all()
    assert summarize_all_iso_configurations(fits)["ABCD"].iloc[0][
        "q50_m3h"
    ] == pytest.approx((8 * 50**0.6 + 12 * 50**0.8) / 2)
