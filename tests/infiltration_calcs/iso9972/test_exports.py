"""Scientific tables and plot exports are independent of widget rendering."""

from datetime import datetime
from unittest.mock import Mock

import ipywidgets as widgets
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from itba_infiltration_calcs import colab as environment
from itba_infiltration_calcs.display import colab, iso9972
from itba_infiltration_calcs.display.selection import ResultSelector
from itba_infiltration_calcs.export import save_dataframes, save_tables


@pytest.fixture
def results(metadata_frame, instrument_frame, iso_pipeline):
    source = instrument_frame(
        [
            {
                "ts": datetime(2026, 1, 1, 9, j, i),
                "target_pr": f"{pressure} Pa",
                "bldg_config": config,
                "dm32_pr_a": pressure,
                "dm32_flow_corrected": pressure * 10,
            }
            for j, config in enumerate(["Closet/open", "Closet:open"])
            for i, pressure in enumerate([20.0, 30.0, 40.0])
        ]
    )
    metadata = metadata_frame(
        [
            {
                "id": "ABCD",
                "bldg_vol": 100.0,
                "bldg_env_area": 120.0,
                "bldg_floor_area": 50.0,
                "test_start_int_temp": 20.0,
                "test_start_ext_temp": 20.0,
            }
        ]
    )
    _, fitted, fits = iso_pipeline(metadata, {"ABCD": source})
    return fitted, fits


@pytest.mark.parametrize("plot", ["results", "residuals"])
def test_all_configuration_pngs_match_in_local_and_colab(
    monkeypatch, tmp_path, results, plot
):
    measurements, fits = results
    calls, shown = [], []
    original_save, original_widget = (
        iso9972.save_figure,
        iso9972._figure_widget,
    )
    saved_figures = []

    def save(figure, *args, **kwargs):
        saved_figures.append(figure)
        return original_save(figure, *args, **kwargs)

    def widget(figure):
        assert figure in saved_figures
        return original_widget(figure)

    monkeypatch.setattr(iso9972, "save_figure", save)
    monkeypatch.setattr(iso9972, "_figure_widget", widget)
    monkeypatch.setattr(iso9972, "display", shown.append)

    def run(root):
        if plot == "results":
            iso9972.plot_iso_results(measurements, fits, output_dir=root)
        else:
            iso9972.plot_iso_residuals(measurements, output_dir=root)
        return {
            p.relative_to(root): p.read_bytes() for p in root.rglob("*.png")
        }

    local = run(tmp_path / "local")
    assert len(local) == 2
    assert len(saved_figures) == 2
    assert all(not plt.fignum_exists(fig.number) for fig in saved_figures)
    for view in shown:
        view.selector.close()
    monkeypatch.setattr(environment, "in_colab", lambda: True)
    monkeypatch.setattr(colab, "display", calls.append)
    fail = Mock(side_effect=AssertionError("Widget constructed in Colab"))
    monkeypatch.setattr(iso9972, "_figure_widget", fail)
    for name in ("Stack", "Tab", "jsdlink"):
        monkeypatch.setattr(widgets, name, fail)
    remote = run(tmp_path / "colab")
    assert remote == local
    assert len(calls) == 1
    for path in (tmp_path / "colab").rglob("*.png"):
        assert path.as_posix() in calls[0].data
    assert all(not plt.fignum_exists(fig.number) for fig in saved_figures)
    fail.assert_not_called()


def test_prepared_summaries_are_exported_and_reused_without_recalculation(
    monkeypatch, tmp_path, results
):
    measurements, _ = results
    summaries = iso9972.prepare_iso_summaries(measurements, "fitted")
    paths = save_dataframes(measurements, "fitted", output_dir=tmp_path)
    paths += save_tables(summaries, "fitted/summaries", output_dir=tmp_path)
    assert len(pd.read_csv(paths[0])) == len(measurements["ABCD"])
    for name, frame in summaries.items():
        saved = pd.read_csv(
            tmp_path / f"processed/fitted/summaries/{name}.csv"
        )
        pd.testing.assert_frame_equal(saved, frame, check_dtype=False)
    monkeypatch.setattr(
        iso9972,
        "prepare_stage_summaries",
        Mock(side_effect=AssertionError("Recomputed")),
    )
    shown, tables = [], []
    monkeypatch.setattr(iso9972, "display", shown.append)
    monkeypatch.setattr(
        iso9972, "show", lambda table, **kwargs: tables.append(table)
    )
    selector = ResultSelector.from_frames(measurements)
    selector.dropdown.index = 1
    try:
        iso9972.display_fitted_measurements(
            measurements,
            summaries=summaries,
            selector=selector,
            exported_paths=paths,
        )
        assert selector.dropdown.index == 1
        assert tables[0] is summaries["comparison__categories"]
        monkeypatch.setattr(environment, "in_colab", lambda: True)
        notices = []
        monkeypatch.setattr(colab, "display", notices.append)
        iso9972.display_fitted_measurements(
            measurements, summaries=summaries, exported_paths=paths
        )
        assert len(notices) == 1
        assert tables[-1] is tables[0]
    finally:
        selector.close()


def test_plot_export_failure_closes_figures_and_propagates(
    monkeypatch, tmp_path, results
):
    measurements, fits = results
    before = plt.get_fignums()
    monkeypatch.setattr(
        iso9972, "save_figure", Mock(side_effect=OSError("disk full"))
    )
    with pytest.raises(OSError, match="disk full"):
        iso9972.plot_iso_results(measurements, fits, output_dir=tmp_path)
    assert plt.get_fignums() == before


def test_empty_colab_plots_never_construct_selectors(monkeypatch, tmp_path):
    monkeypatch.setattr(environment, "in_colab", lambda: True)
    monkeypatch.setattr(
        iso9972,
        "ResultSelector",
        Mock(side_effect=AssertionError("Selector constructed")),
    )
    notices = []
    monkeypatch.setattr(colab, "display", notices.append)
    iso9972.plot_iso_results({}, {}, output_dir=tmp_path)
    iso9972.plot_iso_residuals({}, output_dir=tmp_path)
    assert len(notices) == 2
    assert all("No exported files" in notice.data for notice in notices)
    assert not list(tmp_path.rglob("*.png"))


def test_configuration_filename_collision_does_not_overwrite(
    monkeypatch, tmp_path, results
):
    measurements, fits = results
    monkeypatch.setattr(iso9972, "result_filename", lambda *args: "same")
    original = iso9972.save_figure
    saved = []

    def save(*args, **kwargs):
        path = original(*args, **kwargs)
        saved.append(path.read_bytes())
        return path

    monkeypatch.setattr(iso9972, "save_figure", save)
    before = plt.get_fignums()
    with pytest.raises(ValueError, match="collide"):
        iso9972.plot_iso_results(measurements, fits, output_dir=tmp_path)
    assert len(saved) == 1
    assert (tmp_path / "figures/pressure_flow/same.png").read_bytes() == saved[0]
    assert plt.get_fignums() == before
