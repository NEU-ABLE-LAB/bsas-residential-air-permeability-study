"""Notebook stages and concise displays consume dataframe dictionaries."""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
from pandera.errors import SchemaError

from itba_infiltration_calcs.data.fan_correction import (
    correct_all_dm32_data,
    correct_dm32_data,
)
from itba_infiltration_calcs.data.gsheets.data import data_dataframe
from itba_infiltration_calcs.data.iso9972.models import (
    BuildingChecks,
    CorrectedMeasurements,
    InstrumentMeasurement,
    LeakageResults,
)
from itba_infiltration_calcs.data.testo_flow_calc import (
    calculate_all_testo_flows,
    calculate_testo_flow,
)
from itba_infiltration_calcs.display import iso9972
from itba_infiltration_calcs.display.df_model import describe_df_model


def raw_frame():
    return data_dataframe(
        [
            {
                "ts": datetime(2026, 1, 1),
                "fan_range_real": "C8",
                "fan_range_dm32": "C8",
                "dm32_pr_a": 25.0,
                "dm32_flow": 1300.0,
                "testo_pr_a": 25.0,
                "testo_pr_b": 300.0,
            }
        ]
    )


def test_source_batch_calculations_preserve_order_and_originals():
    frames = [raw_frame(), data_dataframe([])]
    originals = [f.copy(deep=True) for f in frames]
    corrected = correct_all_dm32_data(frames)
    flows = calculate_all_testo_flows(corrected)
    for raw, correction, flow, original in zip(
        frames, corrected, flows, originals, strict=True
    ):
        pd.testing.assert_frame_equal(raw, original)
        pd.testing.assert_frame_equal(correction, correct_dm32_data(raw))
        pd.testing.assert_frame_equal(flow, calculate_testo_flow(correction))
    assert correct_all_dm32_data([]) == calculate_all_testo_flows([]) == []


def close_tabs(tabs):
    for table in tabs.stack.children:
        for child in getattr(table, "children", ()):
            child.close()
        table.close()
    tabs.close()


def test_default_and_optional_diagnostic_tabs(
    monkeypatch, instrument_frame, iso_pipeline, metadata_frame
):
    source = instrument_frame(
        [
            {
                "ts": datetime(2026, 1, 1),
                "target_pr": "20 Pa",
                "dm32_pr_a": 20.0,
                "dm32_flow_corrected": 100.0,
            }
        ]
    )
    _, frames, fits = iso_pipeline(
        metadata_frame([{"id": "ABCD"}, {"id": "EFGH"}]),
        {"ABCD": source, "EFGH": InstrumentMeasurement.empty()},
    )
    shown = []
    monkeypatch.setattr(iso9972, "display", shown.append)
    summaries = []
    monkeypatch.setattr(
        iso9972, "show", lambda frame, **kwargs: summaries.append(frame)
    )
    before = frames["ABCD"].copy(deep=True)
    iso9972.display_all_iso_measurements(frames)
    tabs, caption = shown
    assert "all input rows" in caption.data
    shown.clear()
    assert tabs.selector.labels == ("ABCD", "EFGH")
    assert len(tabs.stack.children[0].df) == 1
    assert tabs.stack.children[1].df.empty
    assert "baseline_before_mean_pa" not in tabs.stack.children[0].df
    summary = summaries.pop()
    assert summary.groupby("Instrument")["ABCD"].sum().to_dict() == {"dm32": 2}
    assert summary["EFGH"].eq(0).all()
    assert list(summary) == [
        "Variable",
        "Instrument",
        "Category",
        "ABCD",
        "EFGH",
    ]
    close_tabs(tabs)
    iso9972.display_all_iso_measurements(frames, diagnostics=True)
    tabs, caption = shown
    assert "all input rows" in caption.data
    shown.clear()
    assert "baseline_before_mean_pa" in tabs.stack.children[0].df
    close_tabs(tabs)
    iso9972.display_all_iso_measurements(
        frames, columns=["instrument", "baseline_offset_pa"]
    )
    tabs, caption = shown
    assert "all input rows" in caption.data
    shown.clear()
    assert list(tabs.stack.children[0].df) == [
        "instrument",
        "baseline_offset_pa",
    ]
    close_tabs(tabs)
    summaries.clear()
    iso9972.display_all_iso_fits({**fits, "IJKL": fits["ABCD"]})
    table = shown.pop()
    assert summaries == []
    try:
        assert list(table.df) == iso9972.LEAKAGE_DISPLAY_COLUMNS
        assert len(table.df) == sum(
            len(frame) for frame in [*fits.values(), fits["ABCD"]]
        )
        assert table.df["id"].drop_duplicates().tolist() == ["ABCD", "IJKL"]
        for key in ["ABCD", "EFGH", "IJKL"]:
            expected = fits["ABCD"] if key == "IJKL" else fits[key]
            assert (
                table.df.loc[table.df["id"].eq(key), "bldg_config"].tolist()
                == expected["bldg_config"].tolist()
            )
        assert "q50_m3h" in table.df
        assert "c_env" not in table.df
        assert table._dt_args["paging"] is False
    finally:
        table.close()
    pd.testing.assert_frame_equal(frames["ABCD"], before)
    # Full empty building diagnostics must also render without Narwhals.
    iso9972.display_iso_buildings(BuildingChecks.empty(), diagnostics=True)


def test_flow_error_view_rejects_legacy_failures(
    monkeypatch, instrument_frame
):
    frame = instrument_frame(
        [
            {"ts": datetime(2026, 1, 1), "dm32_flow_corrected": 100.0},
        ]
    )
    invalid = frame.copy(deep=True)
    invalid["error_message"] = invalid["error_message"].cat.add_categories(
        ["Calculation failed"]
    )
    invalid.loc[:, "error_message"] = "Calculation failed"
    shown = []
    monkeypatch.setattr(iso9972, "display", shown.append)
    with pytest.raises(SchemaError):
        iso9972.display_all_iso_flow_errors({"ABCD": invalid})
    iso9972.display_all_iso_flow_errors({"ABCD": frame})
    assert shown == []


@pytest.mark.parametrize(
    "model,field,symbol,ref",
    [
        (BuildingChecks, "rho_int", r"$\rho_{int}$", "Annex B"),
        (
            CorrectedMeasurements,
            "pressure_induced_pa",
            r"$\Delta p$",
            "equation 1",
        ),
        (
            CorrectedMeasurements,
            "baseline_offset_pa",
            r"$\Delta p_0$",
            "equation 1",
        ),
        (LeakageResults, "c_l", "$C_L$", "equations 6–7"),
        (LeakageResults, "q_floor", "$q_{Fpr}$", "equation 11"),
    ],
)
def test_descriptions_come_from_schema(model, field, symbol, ref):
    described = describe_df_model(model, [field]).iloc[0]
    assert described.Symbol == symbol
    assert ref in described.Description
    assert described.Units and described.Title


def test_notebook_has_separate_describe_calculate_display_stages():
    notebook = json.loads(
        Path("infiltration_calcs.ipynb").read_text(encoding="utf-8")
    )
    code = [
        "".join(c["source"])
        for c in notebook["cells"]
        if c["cell_type"] == "code"
    ]
    analysis_code = [
        c for c in code if not c.startswith("# Set up Google Colab")
    ]
    imports = [
        i
        for i, c in enumerate(analysis_code)
        if any(
            line.startswith(("import ", "from ")) for line in c.splitlines()
        )
    ]
    assert imports == [1]
    calculations = [
        "instrument_measurements = prepare_all_iso_measurements(spreadsheet_ids, testo_data)",
        "building_environment = calculate_iso_building_environment(metadata)",
        "building_checks = calculate_iso_building_checks(building_environment, instrument_measurements)",
        "checked_measurements = check_all_iso_measurements(instrument_measurements)",
        "corrected_measurements = correct_all_iso_measurements(checked_measurements, building_checks)",
        "fit_results = fit_all_iso_curves(corrected_measurements)",
        "leakage_results = calculate_all_iso_metrics(fit_results, building_checks)",
        "fitted_measurements = add_all_fit_diagnostics(corrected_measurements, fit_results)",
    ]
    indexes = [code.index(c) for c in calculations]
    assert indexes == sorted(indexes)
    for i in indexes:
        assert code[i - 1].startswith("display_descriptions(")
        following = code[i + 1 :]
        export_offset = next(
            j for j, cell in enumerate(following) if "_paths = " in cell
        )
        display_offset = next(
            j
            for j, cell in enumerate(following)
            if cell.startswith("display_")
        )
        assert export_offset < display_offset
        assert "save_dataframe" in following[export_offset]
    curves = code.index(
        "plot_iso_results(corrected_measurements, leakage_results, selector=result_selector, output_dir=output_dir)"
    )
    assert indexes[-2] < curves < indexes[-1]
    assert (
        code[-1]
        == "plot_iso_residuals(fitted_measurements, selector=result_selector, output_dir=output_dir)"
    )
    assert not any(
        "iso_results =" in c or "calculate_all_available_flows" in c
        for c in code
    )


def test_plot_valid_and_unusable_configurations(
    monkeypatch,
    capsys,
    instrument_frame,
    iso_pipeline,
    metadata_frame,
    tmp_path,
):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    rows = [
        {
            "ts": datetime(2026, 1, 1),
            "target_pr": f"{p} Pa",
            "bldg_config": "valid",
            "dm32_pr_a": p,
            "dm32_flow_corrected": p * 10,
        }
        for p in [20.0, 40.0]
    ]
    rows.append(
        {
            "ts": datetime(2026, 1, 1),
            "target_pr": "20 Pa",
            "bldg_config": "missing",
            "dm32_pr_a": 20.0,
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
    shown = []
    tabs_shown = []
    figure_widget = iso9972._figure_widget

    def capture_figure(figure):
        shown.append(figure)
        return figure_widget(figure)

    monkeypatch.setattr(iso9972, "_figure_widget", capture_figure)
    monkeypatch.setattr(iso9972, "display", tabs_shown.append)
    monkeypatch.setattr(
        plt, "show", lambda: pytest.fail("Plots must stay inside tabs")
    )
    corrected = {
        key: CorrectedMeasurements.validate(frame).loc[
            :, list(CorrectedMeasurements.to_schema().columns)
        ]
        for key, frame in frames.items()
    }
    iso9972.plot_iso_results(corrected, fits, output_dir=tmp_path)
    assert len(shown) == 1
    assert len(shown[0].axes) == 1
    assert shown[0].axes[0].get_ylabel() == "Envelope flow (m³/h)"
    assert shown[0].axes[0].lines  # The fitted curve is retained.
    assert len(shown[0].axes[0].collections) >= 1  # Observations are retained.
    assert (
        "configuration missing: no usable envelope flows"
        in capsys.readouterr().out
    )
    tabs = tabs_shown.pop()
    assert tabs.selector.labels == ("ABCD (valid)", "ABCD (missing)")
    assert "No results" in tabs.stack.children[1].value
    assert bytes(tabs.stack.children[0].value).startswith(b"\x89PNG\r\n\x1a\n")
    assert not plt.fignum_exists(shown[0].number)
    close_tabs(tabs)
    shown.clear()
    iso9972.plot_iso_residuals(frames, output_dir=tmp_path)
    assert len(shown) == 1
    assert [ax.get_ylabel() for ax in shown[0].axes] == [
        "Log flow residual",
        "Flow residual (%)",
    ]
    assert all(ax.collections for ax in shown[0].axes)
    tabs = tabs_shown.pop()
    assert tabs.selector.labels == ("ABCD (valid)", "ABCD (missing)")
    assert bytes(tabs.stack.children[0].value).startswith(b"\x89PNG\r\n\x1a\n")
    assert not plt.fignum_exists(shown[0].number)
    close_tabs(tabs)


@pytest.mark.parametrize("plot_kind", ["results", "residuals"])
def test_plot_tabs_preserve_configuration_order_and_saved_images(
    monkeypatch,
    instrument_frame,
    iso_pipeline,
    metadata_frame,
    plot_kind,
    tmp_path,
):
    import base64

    import ipywidgets as widgets

    rows = [
        {
            "ts": datetime(2026, 1, 1, 9, config_index, pressure_index),
            "target_pr": f"{pressure} Pa",
            "bldg_config": config,
            "dm32_pr_a": pressure,
            "dm32_flow_corrected": pressure * 10,
        }
        for config_index, config in enumerate(
            ["Closet open", None, "Closet closed"]
        )
        for pressure_index, pressure in enumerate([20.0, 30.0, 40.0])
    ]
    _, measurements, fits = iso_pipeline(
        metadata_frame(
            [
                {
                    "id": "EFGH",
                    "test_start_int_temp": 20.0,
                    "test_start_ext_temp": 20.0,
                },
                {
                    "id": "ABCD",
                    "test_start_int_temp": 20.0,
                    "test_start_ext_temp": 20.0,
                },
            ]
        ),
        {"EFGH": instrument_frame(rows[:3]), "ABCD": instrument_frame(rows)},
    )
    originals = {
        key: frame.copy(deep=True) for key, frame in measurements.items()
    }
    original_fits = {key: frame.copy(deep=True) for key, frame in fits.items()}
    shown = []
    monkeypatch.setattr(iso9972, "display", shown.append)
    if plot_kind == "results":
        corrected = {
            key: CorrectedMeasurements.validate(
                frame.loc[:, list(CorrectedMeasurements.to_schema().columns)]
            )
            for key, frame in measurements.items()
        }
        iso9972.plot_iso_results(corrected, fits, output_dir=tmp_path)
    else:
        iso9972.plot_iso_residuals(measurements, output_dir=tmp_path)
    tabs = shown[0]
    try:
        assert len(shown) == 1
        assert tabs.selector.labels == (
            "EFGH (Closet open)",
            "ABCD (Closet open)",
            "ABCD",
            "ABCD (Closet closed)",
        )
        assert all(
            isinstance(child, widgets.Image) for child in tabs.stack.children
        )
        state = widgets.Widget.get_manager_state(
            widgets=[tabs, *tabs.stack.children]
        )["state"]
        for image in tabs.stack.children:
            assert image.format == "png"
            assert image.layout.max_width == "100%"
            buffers = state[image.model_id]["buffers"]
            assert any(
                base64.b64decode(buffer["data"]) == bytes(image.value)
                for buffer in buffers
            )
        for key, frame in measurements.items():
            pd.testing.assert_frame_equal(frame, originals[key])
            pd.testing.assert_frame_equal(fits[key], original_fits[key])
    finally:
        close_tabs(tabs)


def test_empty_plot_inputs_display_empty_tabs(monkeypatch, tmp_path):
    shown = []
    monkeypatch.setattr(iso9972, "display", shown.append)
    iso9972.plot_iso_results({}, {}, output_dir=tmp_path)
    iso9972.plot_iso_residuals({}, output_dir=tmp_path)
    for tabs in shown:
        assert tabs.selector.labels == tabs.stack.children == ()
        close_tabs(tabs)
