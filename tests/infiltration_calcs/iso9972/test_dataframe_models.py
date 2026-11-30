"""Contracts for the three dataframe pipelines and their row identities."""

import inspect
from datetime import UTC, datetime, timedelta
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaError

from itba_infiltration_calcs.data.fan_correction import correct_all_dm32_data
from itba_infiltration_calcs.data.fan_curves import fan_flow
from itba_infiltration_calcs.data.gsheets.data import data_dataframe
from itba_infiltration_calcs.data.gsheets.metadata import (
    TestMetadata as MetadataModel,
)
from itba_infiltration_calcs.data.iso9972 import analysis
from itba_infiltration_calcs.data.iso9972.measurements import (
    prepare_all_iso_measurements,
    validate_instrument_measurements,
)
from itba_infiltration_calcs.data.iso9972.models import (
    BuildingChecks,
    BuildingEnvironment,
    CheckedMeasurements,
    CorrectedMeasurements,
    CurveGroups,
    FitResults,
    FittedMeasurements,
    InstrumentMeasurement,
    LeakageResults,
)
from itba_infiltration_calcs.data.iso9972.zero_flow import summarize_zero_flow
from itba_infiltration_calcs.data.testo_flow_calc import (
    calculate_all_testo_flows,
)


def test_model_inheritance_matches_row_grain():
    for chain in [
        (MetadataModel, BuildingEnvironment, BuildingChecks),
        (
            InstrumentMeasurement,
            CheckedMeasurements,
            CorrectedMeasurements,
            FittedMeasurements,
        ),
        (CurveGroups, FitResults, LeakageResults),
    ]:
        for parent, child in pairwise(chain):
            assert issubclass(child, parent)
            assert set(parent.to_schema().columns) <= set(
                child.to_schema().columns
            )


@pytest.mark.parametrize(
    "case",
    ["no_buildings", "metadata_only", "empty", "missing_flow", "one_level"],
)
def test_empty_and_unavailable_stages_have_declared_schemas(
    case, instrument_frame, iso_pipeline, metadata_frame
):
    meta = (
        metadata_frame([])
        if case == "no_buildings"
        else metadata_frame([{"id": "ABCD"}])
    )
    measurements = {}
    if case in ["empty", "missing_flow", "one_level"]:
        measurements["ABCD"] = (
            InstrumentMeasurement.empty()
            if case == "empty"
            else instrument_frame(
                [
                    {
                        "ts": datetime(2026, 1, 1),
                        "dm32_pr_a": 20.0,
                        "target_pr": "20 Pa",
                        "dm32_flow_corrected": (
                            50.0 if case == "one_level" else np.nan
                        ),
                    }
                ]
            )
        )
    buildings, points, fits = iso_pipeline(meta, measurements)
    BuildingChecks.validate(buildings)
    assert set(buildings.columns) <= set(BuildingChecks.to_schema().columns)
    assert list(points) == list(fits) == list(measurements)
    for key in points:
        FittedMeasurements.validate(points[key])
        LeakageResults.validate(fits[key])
        assert set(points[key].columns) == set(
            FittedMeasurements.to_schema().columns
        )
        assert set(fits[key].columns) == set(
            LeakageResults.to_schema().columns
        )
        assert len(points[key]) == len(measurements[key])
        assert not points[key]["used_in_fit"].any()
    if case == "one_level":
        assert fits["ABCD"].iloc[0].regression_status == "unavailable"
        assert analysis.summarize_all_iso_configurations(fits)["ABCD"].empty


def test_unified_sources_keep_low_flow_and_duplicate_identity(
    monkeypatch,
):
    ts = datetime(2026, 1, 1)
    valid = fan_flow(-20, 30, "L1")
    source = data_dataframe(
        [
            {
                "ts": ts,
                "fan_range_real": "L1",
                "fan_range_dm32": "L1",
                "dm32_pr_a": -20.0,
                "dm32_flow": valid,
                "testo_pr_a": -20.0,
                "testo_pr_b": 30.0,
            },
            {
                "ts": ts,
                "fan_range_real": "L1",
                "fan_range_dm32": "L1",
                "dm32_pr_a": -20.0,
                "dm32_flow": valid,
                "testo_pr_a": -20.0,
                "testo_pr_b": 30.0,
            },
            {
                "ts": ts,
                "fan_range_real": "L1",
                "fan_range_dm32": "L1",
                "dm32_pr_a": -1.0,
                "dm32_flow": fan_flow(-1, 15, "L1"),
            },
            {"ts": ts},
        ]
    )
    source.index = [4, 4, 7, 7]
    before = source.copy(deep=True)
    calculated = calculate_all_testo_flows(
        correct_all_dm32_data([source, data_dataframe([])])
    )
    # Reshaping must not calculate flows a second time.
    monkeypatch.setattr(
        "itba_infiltration_calcs.data.testo_flow_calc.fan_flow",
        lambda *a: pytest.fail("flow recalculated"),
    )
    frames = prepare_all_iso_measurements(
        ["ABCD-source", "EFGH-source"], calculated
    )
    pd.testing.assert_frame_equal(source, before)
    assert list(frames) == ["ABCD", "EFGH"]
    assert frames["EFGH"].empty
    frame = frames["ABCD"]
    assert list(frame.row_number) == [0, 0, 1, 1, 2]
    dm = frame.loc[frame.instrument.eq("dm32")].reset_index(drop=True)
    testo = frame.loc[frame.instrument.eq("testo")].reset_index(drop=True)
    assert dm.error_detail.isna().all()
    assert testo.error_detail.isna().all()
    assert dm.iloc[2].flow_cfm == pytest.approx(fan_flow(-1, 15, "L1"))
    assert testo.iloc[0].flow_cfm == pytest.approx(valid)
    assert "id" not in frame
    with pytest.raises(ValueError, match="unique"):
        prepare_all_iso_measurements(["ABCD1", "ABCD2"], calculated)
    with pytest.raises(ValueError, match="one measurement"):
        prepare_all_iso_measurements(["ABCD"], [])
    assert prepare_all_iso_measurements([], []) == {}


@pytest.mark.parametrize(
    "timestamp", [None, "invalid time", datetime(2026, 1, 1, tzinfo=UTC)]
)
def test_invalid_timestamps_are_rejected(
    timestamp, instrument_frame, metadata_frame
):
    frame = instrument_frame([{"ts": datetime(2026, 1, 1), "dm32_pr_a": 20.0}])
    frame["ts"] = timestamp
    with pytest.raises(SchemaError):
        analysis.calculate_iso_buildings(
            metadata_frame([{"id": "ABCD"}]), {"ABCD": frame}
        )
    with pytest.raises(ValueError, match="valid and timezone-naive"):
        summarize_zero_flow([timestamp], [0.0])


def test_pair_validation_requires_shared_context(instrument_frame):
    frame = instrument_frame(
        [
            {
                "ts": datetime(2026, 1, 1),
                "dm32_pr_a": 20.0,
                "testo_pr_a": 20.0,
            }
        ]
    )
    validate_instrument_measurements(frame.iloc[::-1])
    validate_instrument_measurements(frame.iloc[[0]])
    with pytest.raises((ValueError, SchemaError)):
        validate_instrument_measurements(frame.iloc[[0, 0]])
    frame.loc[frame.instrument.eq("testo"), "bldg_config"] = "different"
    with pytest.raises(SchemaError, match="shared_source_context"):
        validate_instrument_measurements(frame)


def test_pipeline_preserves_order_indexes_and_pools_instruments(
    instrument_frame, iso_pipeline, metadata_frame
):
    rows = [
        {
            "ts": datetime(2026, 1, 1),
            "target_pr": f"{p} Pa",
            "dm32_pr_a": p,
            "testo_pr_a": p,
            "dm32_flow_corrected": 8 * p**0.7 / 1.6990108,
            "testo_flow_est": 8 * p**0.7 / 1.6990108,
        }
        for p in [10.0, 20.0, 30.0, 40.0, 50.0]
    ]
    frame = instrument_frame(rows).iloc[::-1].copy()
    frame.index = [3] * len(frame)
    before = frame.copy(deep=True)
    meta = metadata_frame(
        [
            {
                "id": "ABCD",
                "test_start_int_temp": 20.0,
                "test_start_ext_temp": 20.0,
            }
        ]
    )
    meta_before = meta.copy(deep=True)
    _, measurements, fits = iso_pipeline(meta, {"ABCD": frame})
    pd.testing.assert_frame_equal(frame, before)
    pd.testing.assert_frame_equal(meta, meta_before)
    out = measurements["ABCD"]
    assert list(out.index) == list(frame.index)
    assert list(zip(out.row_number, out.instrument)) == list(
        zip(frame.row_number, frame.instrument)
    )
    assert out.duplicate_timestamp.all() and out.used_in_fit.all()
    assert len(fits["ABCD"]) == 1
    fit = fits["ABCD"].iloc[0]
    assert fit.n_observations == 10 and fit.n_nominal_levels == 5
    assert fit.n == pytest.approx(0.7) and fit.c_env == pytest.approx(8.0)
    assert out.log_residual.abs().max() < 1e-12
    assert "id" not in out and "id" not in fits["ABCD"]


def test_baselines_do_not_cross_configuration_and_use_pressure_source(
    instrument_frame, iso_pipeline, metadata_frame
):
    rows = []
    t0 = datetime(2026, 1, 1)
    for config, offset in [(None, 0.2), ("sealed", 1.2)]:
        start = len(rows) * 10
        for i in range(10):
            rows.append(
                {
                    "ts": t0 + timedelta(seconds=start + 4 * i),
                    "target_pr": "0 Pa before",
                    "bldg_config": config,
                    "dm32_pr_a": offset,
                    "testo_pr_a": offset + 1,
                }
            )
        for i, p in enumerate([20.0, 40.0]):
            rows.append(
                {
                    "ts": t0 + timedelta(seconds=start + 50 + 10 * i),
                    "target_pr": f"{p} Pa",
                    "bldg_config": config,
                    "dm32_pr_a": p + offset,
                    "testo_pr_a": None,
                    "dm32_flow_corrected": p * 10,
                    "testo_flow_est": p * 11,
                }
            )
        for i in range(10):
            rows.append(
                {
                    "ts": t0 + timedelta(seconds=start + 80 + 4 * i),
                    "target_pr": "0 Pa after",
                    "bldg_config": config,
                    "dm32_pr_a": offset,
                    "testo_pr_a": offset + 1,
                }
            )
    _, frames, fits = iso_pipeline(
        metadata_frame(
            [
                {
                    "id": "ABCD",
                    "test_start_int_temp": 20.0,
                    "test_start_ext_temp": 20.0,
                }
            ]
        ),
        {"ABCD": instrument_frame(rows)},
    )
    points = frames["ABCD"]
    used = points.loc[points.used_in_fit]
    assert len(fits["ABCD"]) == 2
    assert used.baseline_before_sample_count.eq(10).all()
    assert used.baseline_after_duration_s.eq(36).all()
    assert used.baseline_before_start_row_number.notna().all()
    assert used.pressure_source.eq("dm32_pr_a").all()
    for config, offset in [(None, 0.2), ("sealed", 1.2)]:
        selected = used.loc[
            (
                used.bldg_config.isna()
                if config is None
                else used.bldg_config.eq(config)
            )
        ]
        assert np.allclose(selected.baseline_offset_pa, offset)
        assert selected.baseline_before_start_ts.nunique() == 1
    assert (
        points.loc[points.labelled_zero_candidate, "used_in_fit"]
        .eq(False)
        .all()
    )


def test_metadata_keys_and_reference_parameters_are_validated(metadata_frame):
    meta = metadata_frame([{"id": "ABCD"}, {"id": "ABCD"}])
    with pytest.raises(SchemaError):
        analysis.calculate_iso_buildings(meta, {})
    with pytest.raises(ValueError, match="Missing metadata"):
        analysis.calculate_iso_buildings(
            metadata_frame([]), {"ABCD": InstrumentMeasurement.empty()}
        )
    for value in [0.0, -1.0, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            analysis.fit_all_iso_curves({}, reference_pressure_pa=value)
        with pytest.raises(ValueError):
            analysis.calculate_all_iso_metrics(
                {}, BuildingChecks.empty(), ela_pressure_pa=value
            )
    for value in [0.0, 1.0, float("nan")]:
        with pytest.raises(ValueError):
            analysis.fit_all_iso_curves({}, confidence=value)
    with pytest.raises(ValueError, match="same building keys"):
        analysis.add_all_fit_diagnostics(
            {"ABCD": CorrectedMeasurements.empty()}, {}
        )


def test_each_derived_column_has_documented_calculation_and_schema():
    for parent, model in [
        (MetadataModel, BuildingChecks),
        (InstrumentMeasurement, CorrectedMeasurements),
        (CorrectedMeasurements, FittedMeasurements),
        (CurveGroups, FitResults),
        (FitResults, LeakageResults),
    ]:
        for name in set(model.to_schema().columns) - set(
            parent.to_schema().columns
        ):
            function = getattr(analysis, "calculate_" + name)
            assert inspect.getdoc(function), name
            assert model.to_schema().columns[name].description, name


def test_incomplete_environment_and_unavailable_fit_reason(
    instrument_frame, iso_pipeline, metadata_frame
):
    data = instrument_frame(
        [
            {
                "ts": datetime(2026, 1, 1),
                "target_pr": "20 Pa",
                "dm32_pr_a": 20.0,
                "dm32_flow_corrected": 100.0,
            }
        ]
    )
    incomplete = analysis.calculate_iso_buildings(
        metadata_frame([{"id": "ABCD", "test_start_int_temp": 20.0}]),
        {"ABCD": data},
    )
    assert incomplete.iloc[0].check_temperature == "unknown"
    _, frames, _ = iso_pipeline(
        metadata_frame(
            [
                {
                    "id": "ABCD",
                    "test_start_int_temp": 20.0,
                    "test_start_ext_temp": 20.0,
                }
            ]
        ),
        {"ABCD": data},
    )
    row = frames["ABCD"].loc[frames["ABCD"].eligible_for_fit].iloc[0]
    assert not row.used_in_fit
    assert pd.isna(row.fit_exclusion_reason)
    assert row.fit_diagnostic_reason == "curve fit unavailable"


def test_recalculating_stages_discards_stale_derived_columns(
    instrument_frame, iso_pipeline, metadata_frame
):
    rows = [
        {
            "ts": datetime(2026, 1, 1),
            "target_pr": f"{p} Pa",
            "dm32_pr_a": p,
            "dm32_flow_corrected": p * 10,
        }
        for p in [20.0, 40.0]
    ]
    buildings, frames, fits = iso_pipeline(
        metadata_frame(
            [
                {
                    "id": "ABCD",
                    "test_start_int_temp": 20.0,
                    "test_start_ext_temp": 20.0,
                }
            ]
        ),
        {"ABCD": instrument_frame(rows)},
    )
    changed = frames["ABCD"].copy()
    changed["flow_cfm"] = float("nan")
    changed.loc[:, "error_message"] = "Not applicable"
    corrected = analysis.calculate_iso_measurements(changed, buildings.iloc[0])
    assert set(corrected.columns) == set(
        CorrectedMeasurements.to_schema().columns
    )
    assert corrected.baseline_offset_pa.isna().all()
    assert corrected.eligible_for_fit.eq(False).all()
    assert frames["ABCD"].used_in_fit.any()
    curves = fits["ABCD"].copy()
    curves["c_env"] = float("nan")
    result = analysis.calculate_iso_metrics(curves, buildings.iloc[0])
    assert result.q50_m3h.isna().all()
