"""Independent CSV exports and Colab rendering guards."""

import inspect
import subprocess
import sys
from datetime import datetime
from types import ModuleType
from unittest.mock import Mock

import ipywidgets as widgets
import pandas as pd
import pytest
from IPython.display import Markdown

from itba_infiltration_calcs import colab as environment
from itba_infiltration_calcs.data.fan_correction import correct_all_dm32_data
from itba_infiltration_calcs.data.gsheets.data import data_dataframe
from itba_infiltration_calcs.data.gsheets.metadata import metadata_dataframe
from itba_infiltration_calcs.data.iso9972 import models
from itba_infiltration_calcs.data.testo_flow_calc import (
    calculate_all_testo_flows,
)
from itba_infiltration_calcs.display import (
    colab,
    fan_correction,
    iso9972,
    testo_flow_calc,
)
from itba_infiltration_calcs.display import data as data_display
from itba_infiltration_calcs.display import metadata as metadata_display
from itba_infiltration_calcs.export import save_dataframe, save_dataframes


def test_colab_detection_uses_sys_modules(monkeypatch):
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    assert environment.in_colab() is False
    monkeypatch.setitem(
        sys.modules, "google.colab", ModuleType("google.colab")
    )
    assert environment.in_colab() is True


def test_decorator_preserves_metadata_and_forwards_arguments(monkeypatch):
    monkeypatch.setattr(environment, "in_colab", lambda: False)
    calls = []

    def render(value: int, label: str, *, suffix: str) -> None:
        """Render one labeled value."""
        calls.append((value, label, suffix))

    wrapped = colab.requires_interactive_widgets(render)
    wrapped(7, "sample", suffix="!")
    assert calls == [(7, "sample", "!")]
    assert wrapped.__name__ == render.__name__
    assert wrapped.__doc__ == render.__doc__
    assert inspect.signature(wrapped) == inspect.signature(render)


def test_notice_lists_only_existing_successful_exports(monkeypatch, tmp_path):
    monkeypatch.setattr(environment, "in_colab", lambda: True)
    rendered = []
    monkeypatch.setattr(colab, "display", rendered.append)
    path = save_dataframe(
        pd.DataFrame({"value": [1]}), "result", output_dir=tmp_path
    )

    @colab.requires_interactive_widgets
    def render(*, exported_paths=()):
        pytest.fail("Rendering must be skipped")

    render(exported_paths=[path, path, tmp_path / "missing.csv"])
    assert len(rendered) == 1
    text = rendered[0].data
    assert text.count(path.as_posix()) == 1
    assert "missing.csv" not in text
    assert "scientific calculations" in text
    assert "Files" in text and "project documentation" in text


def test_notice_summarizes_many_files_and_handles_deleted_exports(
    monkeypatch, tmp_path
):
    rendered = []
    monkeypatch.setattr(colab, "display", rendered.append)
    paths = [
        save_dataframe(
            pd.DataFrame(), f"stage/result_{i}", output_dir=tmp_path
        )
        for i in range(7)
    ]
    colab.display_unsupported_notice(paths)
    assert "7 generated" in rendered[-1].data
    assert "7 files" in rendered[-1].data
    assert "result_0.csv" not in rendered[-1].data
    for path in paths:
        path.unlink()
    colab.display_unsupported_notice(paths)
    assert "Run its CSV export cell first" in rendered[-1].data
    assert "Generated results:" not in rendered[-1].data


def display_cases():
    metadata = metadata_dataframe([])
    raw = data_dataframe([])
    corrected = correct_all_dm32_data([raw])[0]
    testo = calculate_all_testo_flows([corrected])[0]
    return [
        (data_display.display_all_data, (["ABCD"], [raw])),
        (metadata_display.display_bldg_metadata, (metadata,)),
        (metadata_display.display_test_metadata, (metadata,)),
        (fan_correction.display_all_dm32_corrections, (["ABCD"], [corrected])),
        (testo_flow_calc.display_all_testo_flows, (["ABCD"], [testo])),
        (
            iso9972.display_building_environment,
            (models.BuildingEnvironment.empty(),),
        ),
        (iso9972.display_building_checks, (models.BuildingChecks.empty(),)),
        (
            iso9972.display_instrument_measurements,
            ({"ABCD": models.InstrumentMeasurement.empty()},),
        ),
        (
            iso9972.display_checked_measurements,
            ({"ABCD": models.CheckedMeasurements.empty()},),
        ),
        (
            iso9972.display_corrected_measurements,
            ({"ABCD": models.CorrectedMeasurements.empty()},),
        ),
        (iso9972.display_fit_results, ({"ABCD": models.FitResults.empty()},)),
        (
            iso9972.display_leakage_results,
            ({"ABCD": models.LeakageResults.empty()},),
        ),
        (
            iso9972.display_fitted_measurements,
            ({"ABCD": models.FittedMeasurements.empty()},),
        ),
        (iso9972.display_all_iso_configurations, ({"ABCD": pd.DataFrame()},)),
        (iso9972.display_iso_buildings, (models.BuildingChecks.empty(),)),
        (
            iso9972.display_all_iso_measurements,
            ({"ABCD": models.InstrumentMeasurement.empty()},),
        ),
        (iso9972.display_all_iso_fits, ({"ABCD": models.FitResults.empty()},)),
    ]


@pytest.mark.parametrize("display_function,args", display_cases())
def test_colab_table_calls_reference_separate_exports_without_widgets(
    monkeypatch, tmp_path, display_function, args
):
    monkeypatch.setitem(
        sys.modules, "google.colab", ModuleType("google.colab")
    )
    rendered = []
    monkeypatch.setattr(colab, "display", rendered.append)
    fail = Mock(side_effect=AssertionError("Unsupported widget constructed"))
    for module in (
        data_display,
        metadata_display,
        fan_correction,
        testo_flow_calc,
        iso9972,
    ):
        monkeypatch.setattr(module, "ITable", fail)
        if hasattr(module, "show"):
            monkeypatch.setattr(module, "show", Mock())
    for name in ("Stack", "Tab", "jsdlink"):
        monkeypatch.setattr(widgets, name, fail)
    # Export is an independent call, before invoking any presentation function.
    path = save_dataframe(
        pd.DataFrame({"value": [1]}), "stage/results", output_dir=tmp_path
    )
    before = path.read_bytes()
    display_function(*args, exported_paths=[path])
    assert len(rendered) == 1 and isinstance(rendered[0], Markdown)
    assert path.as_posix() in rendered[0].data
    assert path.read_bytes() == before
    assert list(tmp_path.rglob("*.csv")) == [path]
    fail.assert_not_called()


def test_local_display_creates_no_csv_and_preserves_selector(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(environment, "in_colab", lambda: False)
    frame = data_dataframe([{"ts": datetime(2026, 11, 17)}])
    shown = []
    monkeypatch.setattr(data_display, "display", shown.append)
    data_display.display_all_data(["ABCD-private"], [frame])
    try:
        pd.testing.assert_frame_equal(shown[0].stack.children[0].df, frame)
        assert not list(tmp_path.rglob("*.csv"))
    finally:
        shown[0].selector.close()


def test_standalone_itables_displays_remain_available_in_colab(monkeypatch):
    monkeypatch.setattr(environment, "in_colab", lambda: True)
    data_show, metadata_show = Mock(), Mock()
    monkeypatch.setattr(data_display, "show", data_show)
    monkeypatch.setattr(metadata_display, "show", metadata_show)
    data_display.display_data(data_dataframe([{"ts": datetime(2026, 11, 17)}]))
    metadata_display.display_metadata(metadata_dataframe([]))
    data_show.assert_called_once()
    metadata_show.assert_called_once()


def test_imports_and_selector_initialization_do_not_require_stack():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import ipywidgets as w; del w.Stack; "
                "from itba_infiltration_calcs.display import iso9972, metadata, data; "
                "from itba_infiltration_calcs.display.selection import ResultSelector; "
                "s=ResultSelector([('ABCD', 'Open')]); s.close()"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_exports_are_equivalent_with_or_without_colab(monkeypatch, tmp_path):
    frame = data_dataframe(
        [
            {"ts": datetime(2026, 11, 17), "bldg_config": config}
            for config in ("Open", "Closed")
        ]
    )
    local = save_dataframes(
        {"ABCD-private": frame}, "measurements", output_dir=tmp_path / "local"
    )
    monkeypatch.setitem(
        sys.modules, "google.colab", ModuleType("google.colab")
    )
    colab_paths = save_dataframes(
        {"ABCD-private": frame}, "measurements", output_dir=tmp_path / "colab"
    )
    assert local[0].read_bytes() == colab_paths[0].read_bytes()
    assert len(pd.read_csv(local[0])) == 2


def test_colab_plot_validation_still_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(environment, "in_colab", lambda: True)
    with pytest.raises(ValueError, match="same building keys"):
        iso9972.plot_iso_results(
            {}, {"ABCD": models.LeakageResults.empty()}, output_dir=tmp_path
        )
