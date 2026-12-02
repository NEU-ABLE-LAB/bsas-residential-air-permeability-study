"""Independent contracts for explicit ISO stages and their presentation."""

import json
from datetime import datetime, timedelta

import pandas as pd
import pytest
from pandera.errors import SchemaError, SchemaErrors

from itba_infiltration_calcs.data.iso9972 import analysis
from itba_infiltration_calcs.data.iso9972.models import (
    BuildingChecks,
    BuildingEnvironment,
    CheckedMeasurements,
    CorrectedMeasurements,
    FittedMeasurements,
    InstrumentMeasurement,
)
from itba_infiltration_calcs.data.iso9972.zero_flow import baseline_period
from itba_infiltration_calcs.display import iso9972
from itba_infiltration_calcs.display.iso_statistics import (
    comparison_statistics,
    stage_statistics,
)


def test_stages_preserve_every_inherited_value(
    metadata_frame, instrument_frame
):
    metadata = metadata_frame(
        [
            {
                "id": "ABCD",
                "test_start_int_temp": 20.0,
                "test_start_ext_temp": 10.0,
                "notes": {"test_start_int_temp": "Estimated"},
            }
        ]
    )
    source = instrument_frame(
        [
            {
                "ts": datetime(2026, 1, 1, 0, 0, i),
                "dm32_pr_a": p,
                "target_pr": f"{p} Pa",
                "dm32_flow_corrected": p * 10,
            }
            for i, p in enumerate([20.0, 40.0])
        ]
    )
    source.index = [4, 4]
    original = source.copy(deep=True)
    metadata_original = metadata.copy(deep=True)
    environment = analysis.calculate_iso_building_environment(metadata)
    buildings = analysis.calculate_iso_building_checks(
        environment, {"ABCD": source}
    )
    checked = analysis.check_iso_measurements(source)
    corrected = analysis.correct_iso_measurements(checked, buildings.iloc[0])
    fits = analysis.fit_iso_curves(corrected)
    leakage = analysis.calculate_iso_metrics(fits, buildings.iloc[0])
    fitted = analysis.add_fit_diagnostics(corrected, fits)
    for parent, child in [
        (metadata, environment),
        (environment, buildings),
        (source, checked),
        (checked, corrected),
        (corrected, fitted),
        (fits, leakage),
    ]:
        pd.testing.assert_frame_equal(parent, child.loc[:, parent.columns])
    pd.testing.assert_frame_equal(source, original)
    pd.testing.assert_frame_equal(metadata, metadata_original)
    pd.testing.assert_frame_equal(
        buildings, analysis.calculate_iso_buildings(metadata, {"ABCD": source})
    )
    pd.testing.assert_frame_equal(
        corrected,
        analysis.calculate_iso_measurements(source, buildings.iloc[0]),
    )
    assert set(checked) == set(CheckedMeasurements.to_schema().columns)
    assert not set(checked) & {"baseline_offset_pa", "eligible_for_fit"}
    assert "dry air assumed" in environment.iloc[0].environment_assumptions
    assert "Estimated" not in environment.iloc[0].environment_assumptions


@pytest.mark.parametrize("empty", [False, True])
def test_building_stages_require_full_metadata(metadata_frame, empty):
    metadata = metadata_frame([] if empty else [{"id": "ABCD"}])
    environment = analysis.calculate_iso_building_environment(metadata)
    checks = analysis.calculate_iso_building_checks(environment, {})
    assert checks.index.equals(metadata.index)
    BuildingEnvironment.validate(environment)
    BuildingChecks.validate(checks)
    BuildingChecks.validate(BuildingChecks.empty())
    with pytest.raises(SchemaError):
        analysis.calculate_iso_building_environment(
            pd.DataFrame([{"id": "ABCD"}])
        )
    invalid = metadata.assign(unrecognized="extra")
    with pytest.raises((SchemaError, SchemaErrors)):
        analysis.calculate_iso_building_environment(invalid)


def test_density_failure_exposes_13be_units_without_overrides(metadata_frame):
    metadata = metadata_frame(
        [
            {
                "id": "13Be",
                "test_start_int_temp": 27.9,
                "test_start_ext_temp": 27.9,
                "test_start_int_rh": 49.5,
                "test_start_ext_rh": 49.5,
                "test_start_air_pressure": 1008.0,
            }
        ]
    )
    original = metadata.copy(deep=True)
    with pytest.raises(SchemaError, match="Vapour pressure"):
        analysis.calculate_iso_building_environment(metadata)
    pd.testing.assert_frame_equal(metadata, original)


def test_single_instruments_count_sources_and_keep_missing_pairs(
    instrument_frame,
    metadata_frame,
):
    time = datetime(2026, 1, 1)
    frame = instrument_frame(
        [
            {"ts": time},
            {"ts": time, "dm32_pr_a": 0.0, "target_pr": "0 Pa"},
            {"ts": time, "testo_pr_a": 20.0},
            {"ts": time, "testo_pr_a": 25.0},
            {"ts": time, "dm32_pr_a": 20.0, "testo_pr_b": 40.0},
        ]
    )
    assert list(zip(frame.row_number, frame.instrument)) == [
        (1, "dm32"),
        (2, "testo"),
        (3, "testo"),
        (4, "dm32"),
        (4, "testo"),
    ]
    checks = analysis.check_iso_measurements(frame)
    assert checks.duplicate_timestamp.all()
    assert checks.testo_minus_dm32_flow_cfm.isna().all()
    assert checks.testo_minus_dm32_pressure_pa.isna().all()
    assert not checks.pressure_sign_disagreement.any()
    building = analysis.calculate_iso_buildings(
        metadata_frame([{"id": "ABCD"}]), {"ABCD": frame}
    ).iloc[0]
    assert building.n_measurements == 4
    assert building.duplicate_timestamp_count == 3
    assert checks.labelled_zero_candidate.iloc[0]


def test_port_b_only_reading_retains_its_evidence(instrument_frame):
    frame = instrument_frame(
        [
            {
                "ts": datetime(2026, 1, 1),
                "testo_pr_b": 32.0,
            }
        ]
    )
    assert frame.instrument.tolist() == ["testo"]
    assert frame.fan_pressure_pa.tolist() == [32.0]
    assert frame.pressure_measured_pa.isna().all()
    assert frame.flow_cfm.isna().all()


def test_removed_empty_rows_do_not_join_separate_baseline_blocks(
    instrument_frame,
):
    time = datetime(2026, 1, 1)
    source = instrument_frame(
        [
            {"ts": time, "target_pr": "0 Pa", "dm32_pr_a": 0.2},
            {"ts": time + timedelta(seconds=4)},
            {
                "ts": time + timedelta(seconds=8),
                "target_pr": "0 Pa",
                "dm32_pr_a": 0.4,
            },
            {
                "ts": time + timedelta(seconds=12),
                "target_pr": "20 Pa",
                "dm32_pr_a": 20.0,
            },
        ]
    )
    baseline = baseline_period(
        source, source.iloc[-1:], "dm32_pr_a", "dm32", "before"
    )
    assert baseline["sample_count"] == 1
    assert baseline["mean_pa"] == 0.4


def test_testo_fallback_uses_dm32_only_baseline(
    instrument_frame, metadata_frame
):
    time = datetime(2026, 1, 1)
    rows = [
        {
            "ts": time + timedelta(seconds=i * 4),
            "target_pr": "0 Pa",
            "dm32_pr_a": 0.2,
            "dm32_flow": 0.0,
        }
        for i in range(10)
    ]
    rows.extend(
        [
            {
                "ts": time + timedelta(seconds=50 + i * 10),
                "target_pr": f"{p} Pa",
                "dm32_pr_a": p + 0.2,
                "testo_pr_b": 30.0,
                "testo_flow_est": p * 10,
            }
            for i, p in enumerate([20.0, 40.0])
        ]
    )
    source = instrument_frame(rows)
    building = analysis.calculate_iso_buildings(
        metadata_frame(
            [
                {
                    "id": "ABCD",
                    "test_start_int_temp": 20.0,
                    "test_start_ext_temp": 20.0,
                }
            ]
        ),
        {"ABCD": source},
    ).iloc[0]
    corrected = analysis.calculate_iso_measurements(source, building)
    used = corrected.loc[corrected.instrument.eq("testo")]
    assert used.baseline_before_sample_count.eq(10).all()
    assert used.baseline_offset_pa.eq(0.2).all()
    assert used.pressure_induced_pa.tolist() == pytest.approx([20.0, 40.0])


def test_statistics_include_missing_and_align_homes():
    frame = pd.DataFrame(
        {
            "instrument": ["dm32", "dm32", "testo"],
            "value": [2.0, 4.0, float("nan")],
            "check": pd.array([True, False, None], dtype="boolean"),
            "reason": pd.array(["pass", "pass", None], dtype="string"),
        }
    )
    numbers, categories = stage_statistics(
        frame, ["value", "check", "reason"], numeric=True
    )
    dm = numbers.loc[numbers.Instrument.eq("dm32")].iloc[0]
    assert dm["Count"] == 2 and dm["Missing"] == 0
    assert dm.Mean == 3 and dm.Std == pytest.approx(2**0.5)
    assert dm["25%"] == 2.5 and dm["75%"] == 3.5
    missing = categories.loc[
        categories.Category.eq("(missing)") & categories.Instrument.eq("testo")
    ]
    assert missing.Count.tolist() == [1, 1]
    assert set(
        categories.loc[categories.Variable.eq("check"), "Category"]
    ) == {"True", "False", "(missing)"}
    numbers, categories = comparison_statistics(
        {"ABCD": frame, "EFGH": frame.iloc[:0]},
        ["value", "check"],
        numeric=True,
    )
    assert list(categories) == [
        "Variable",
        "Instrument",
        "Category",
        "ABCD",
        "EFGH",
    ]
    assert categories.EFGH.eq(0).all()
    assert numbers.loc[numbers.Statistic.eq("Count"), "EFGH"].eq(0).all()
    assert numbers.loc[numbers.Statistic.eq("Mean"), "EFGH"].isna().all()
    for empty_frames in [{}, {"ABCD": frame.iloc[:0]}]:
        n, c = comparison_statistics(empty_frames, ["check"], numeric=False)
        assert n.empty and c.empty


def _close(widget):
    for child in getattr(widget, "children", ()):
        _close(child)
    widget.close()


@pytest.mark.parametrize("checks", [False, True])
@pytest.mark.parametrize("selected_columns", [False, True])
def test_building_views_truncate_text_without_changing_data(
    monkeypatch, metadata_frame, checks, selected_columns
):
    environment = analysis.calculate_iso_building_environment(
        metadata_frame(
            [
                {
                    "id": "ABCD",
                    "bldg_name": "ñ" * 65,
                    "bldg_vol": 123.5,
                    "notes": {"bldg_vol": "Measured " * 20},
                }
            ]
        )
    )
    frame = (
        analysis.calculate_iso_building_checks(
            environment, {"ABCD": InstrumentMeasurement.empty()}
        )
        if checks
        else environment
    )
    before = frame.copy(deep=True)
    notes_before = json.dumps(frame.iloc[0]["notes"], ensure_ascii=False)
    shown = []
    tabs_shown = []
    monkeypatch.setattr(iso9972, "display", tabs_shown.append)
    monkeypatch.setattr(
        iso9972, "show", lambda table, **kwargs: shown.append(table)
    )
    display = (
        iso9972.display_building_checks
        if checks
        else iso9972.display_building_environment
    )
    fields = [
        "bldg_name",
        "bldg_vol",
        "notes",
        "test_date",
    ]
    display(frame, columns=fields if selected_columns else None)

    assert shown == []
    tabs = tabs_shown[0]
    assert tabs.selector.labels == ("ABCD",)
    table = tabs.stack.children[0].df
    if selected_columns:
        assert table.Variable.tolist() == fields
    values = table.set_index("Variable")["Value"]
    _close(tabs)
    assert values["bldg_name"] == "Building ABCD"
    assert values["bldg_vol"] == 123.5
    assert values["test_date"] == frame.iloc[0]["test_date"]
    assert values["notes"] == notes_before[:64] + "..."
    pd.testing.assert_frame_equal(frame, before)
    assert (
        json.dumps(frame.iloc[0]["notes"], ensure_ascii=False) == notes_before
    )


def test_environment_tabs_preserve_configuration_values_and_order(
    monkeypatch, metadata_frame
):
    environment = analysis.calculate_iso_building_environment(
        metadata_frame(
            [
                {
                    "id": key,
                    "bldg_config": config,
                    "geometry_label": config or "default",
                    "geometry_count": count,
                    "bldg_height": height,
                    "test_start_int_temp": 24.0,
                    "test_start_ext_temp": 20.0,
                }
                for key, config, count, height in [
                    ("13Be", "Closet closed", 2, 5.0),
                    ("EFGH", None, 1, 3.0),
                    ("13Be", "Closet open", 2, 10.0),
                ]
            ]
        )
    )
    original = environment.copy(deep=True)
    shown = []
    monkeypatch.setattr(iso9972, "display", shown.append)
    iso9972.display_building_environment(
        environment, columns=["bldg_height", "stack_indicator_km", "rho_int"]
    )
    tabs = shown[0]
    try:
        assert tabs.selector.labels == (
            "13Be (Closet closed)",
            "EFGH",
            "13Be (Closet open)",
        )
        assert len(tabs.stack.children) == 3
        for table, (_, row) in zip(
            tabs.stack.children, environment.iterrows(), strict=True
        ):
            assert list(table.df) == ["Variable", "Value"]
            values = table.df.set_index("Variable").Value
            assert values.bldg_height == row.bldg_height
            assert values.stack_indicator_km == row.stack_indicator_km
            assert values.rho_int == row.rho_int
        pd.testing.assert_frame_equal(environment, original)
    finally:
        _close(tabs)


def test_environment_tabs_support_empty_data_and_validate_before_display(
    monkeypatch,
):
    shown = []
    monkeypatch.setattr(iso9972, "display", shown.append)
    iso9972.display_building_environment(BuildingEnvironment.empty())
    tabs = shown.pop()
    assert tabs.stack.children == tabs.selector.labels == ()
    _close(tabs)
    with pytest.raises(SchemaError):
        iso9972.display_building_environment(pd.DataFrame([{"id": "ABCD"}]))
    assert shown == []


def test_stage_displays_select_inputs_outputs_and_summary_location(
    monkeypatch,
    instrument_frame,
    metadata_frame,
):
    source = instrument_frame(
        [
            {
                "ts": datetime(2026, 1, 1),
                "dm32_pr_a": 20.0,
                "dm32_flow_corrected": 100.0,
            }
        ]
    )
    environment = analysis.calculate_iso_building_environment(
        metadata_frame(
            [
                {
                    "id": "ABCD",
                    "test_start_int_temp": 20.0,
                    "test_start_ext_temp": 20.0,
                }
            ]
        )
    )
    buildings = analysis.calculate_iso_building_checks(
        environment, {"ABCD": source}
    )
    checked = analysis.check_iso_measurements(source)
    corrected = analysis.correct_iso_measurements(checked, buildings.iloc[0])
    fits = analysis.fit_iso_curves(corrected)
    fitted = analysis.add_fit_diagnostics(corrected, fits)
    shown, summaries = [], []
    monkeypatch.setattr(iso9972, "display", shown.append)
    monkeypatch.setattr(
        iso9972, "show", lambda frame, **kwargs: summaries.append(frame)
    )
    iso9972.display_building_environment(environment)
    environment_tabs = shown.pop()
    assert environment_tabs.selector.labels == ("ABCD",)
    assert list(environment_tabs.stack.children[0].df) == ["Variable", "Value"]
    assert summaries == []
    _close(environment_tabs)
    iso9972.display_building_checks(buildings)
    building_view = shown.pop()
    assert (
        "density_int_issue"
        in building_view.stack.children[0].df.Variable.tolist()
    )
    _close(building_view)
    for display_stage, frame, empty_model, outputs in [
        (
            iso9972.display_checked_measurements,
            checked,
            CheckedMeasurements,
            iso9972.ISO_MEASUREMENT_CHECK_DESCRIPTION_COLUMNS,
        ),
        (
            iso9972.display_corrected_measurements,
            corrected,
            CorrectedMeasurements,
            iso9972.ISO_CORRECTION_DESCRIPTION_COLUMNS,
        ),
    ]:
        display_stage({"ABCD": frame, "EMPTY": empty_model.empty()})
        tabs = shown.pop()
        assert shown == [] and summaries == []
        assert tabs.selector.labels == ("ABCD", "EMPTY")
        main, caption, *stats = tabs.stack.children[0].children
        assert set(outputs) <= set(main.df)
        assert "error_detail" not in main.df
        assert stats[-1].df.Instrument.eq("dm32").all()
        assert tabs.stack.children[1].children[0].df.empty
        _close(tabs)
    iso9972.display_fitted_measurements(
        {"ABCD": fitted, "EMPTY": FittedMeasurements.empty()}
    )
    tabs, caption = shown
    assert "all input rows" in caption.data
    assert "relative_flow_residual" in tabs.stack.children[0].df
    assert set(summaries.pop().Variable) == {
        "fit_diagnostic_reason",
        "used_in_fit",
    }
    _close(tabs)
    shown.clear()
    iso9972.display_fit_results({"ABCD": fits})
    tabs = shown.pop()
    assert list(tabs.stack.children[0].df) == iso9972.FIT_DISPLAY_COLUMNS
    assert "regression_status" not in tabs.stack.children[0].df
    _close(tabs)
    iso9972.display_fit_results({"ABCD": fits}, diagnostics=True)
    tabs = shown.pop()
    assert "regression_status" in tabs.stack.children[0].df
    _close(tabs)
    with pytest.raises(SchemaError):
        iso9972.display_checked_measurements(
            {"ABCD": checked, "BAD": InstrumentMeasurement.empty()}
        )
    assert shown == []
