"""Check correction table columns, filtering, validation, and native tabs."""

from datetime import datetime
from unittest.mock import Mock

import pandas as pd
import pandera.pandas as pa
import pytest

from itba_infiltration_calcs.data.fan_correction import correct_dm32_data
from itba_infiltration_calcs.data.gsheets.data import data_dataframe
from itba_infiltration_calcs.display import (
    fan_correction as correction_display,
)
from itba_infiltration_calcs.display.selection import ResultView

DISPLAY_COLUMNS = [
    "ts",
    "target_pr",
    "bldg_config",
    "fan_range_real",
    "fan_range_dm32",
    "dm32_pr_a",
    "dm32_flow",
    "dm32_pr_b_est",
    "dm32_flow_est_error",
    "dm32_flow_corrected",
    "dm32_flow_error_message",
]


def corrected_frame():
    record = {
        "ts": datetime(2026, 11, 17, 10),
        "fan_range_real": "Open",
        "fan_range_dm32": "C8",
        "dm32_pr_a": -25,
        "dm32_flow": 1376,
    }
    return correct_dm32_data(
        data_dataframe(
            [
                record,
                {**record, "dm32_flow": 0, "dm32_pr_a": 0},
                {**record, "fan_range_real": None},
                {**record, "fan_range_dm32": None},
                {**record, "dm32_pr_a": None},
                {**record, "dm32_flow": None},
            ]
        ),
        pressure_zero_threshold=0.1,
    )


def test_single_table_filters_only_missing_inputs_and_preserves_frame(
    monkeypatch,
):
    frame = corrected_frame()
    original = frame.copy(deep=True)
    show = Mock()
    monkeypatch.setattr(correction_display, "show", show)
    correction_display.display_dm32_correction(frame)
    assert show.call_count == 2
    shown = show.call_args_list[0].args[0]
    assert list(shown.columns) == DISPLAY_COLUMNS
    pd.testing.assert_frame_equal(shown, frame.iloc[:2][DISPLAY_COLUMNS])
    assert shown.iloc[1].dm32_flow == 0
    assert pd.isna(shown.iloc[1].dm32_flow_corrected)
    assert shown["target_pr"].isna().all()
    assert show.call_args_list[0].kwargs == {"maxBytes": 0, "maxColumns": 0}
    summary = show.call_args_list[1].args[0].set_index("Category")
    assert summary.loc["Not applicable", "Count"] == 5
    assert summary["Count"].sum() == len(frame)
    assert list(summary) == ["Count"]
    pd.testing.assert_frame_equal(frame, original)


def test_building_tabs_use_filtered_native_tables(monkeypatch):
    frame = corrected_frame()
    rendered = []
    show = Mock(side_effect=lambda frame, **kwargs: rendered.append(frame))
    monkeypatch.setattr(correction_display, "show", show)
    monkeypatch.setattr(correction_display, "display", rendered.append)
    correction_display.display_all_dm32_corrections(
        ["abcd-first", "xy"], [frame, frame.iloc[:0]]
    )
    tabs = rendered[0]
    assert isinstance(tabs, ResultView)
    assert tabs.selector.labels == ("abcd", "xy")
    assert len(tabs.stack.children) == 2
    for table, expected in zip(
        tabs.stack.children,
        [frame.iloc[:2][DISPLAY_COLUMNS], frame.iloc[:0][DISPLAY_COLUMNS]],
        strict=True,
    ):
        assert isinstance(table, correction_display.ITable)
        pd.testing.assert_frame_equal(table.df, expected)
        bundle, _ = table._repr_mimebundle_()
        assert "application/vnd.jupyter.widget-view+json" in bundle
        table.close()
    summary = rendered[2]
    assert "all input rows" in rendered[1].data
    assert list(summary) == ["Category", "abcd", "xy"]
    assert summary["abcd"].sum() == len(frame)
    assert summary["xy"].eq(0).all()
    assert summary.set_index("Category").loc["Not applicable", "abcd"] == 5
    tabs.close()


def test_empty_tabs(monkeypatch):
    rendered = []
    monkeypatch.setattr(correction_display, "display", rendered.append)
    correction_display.display_all_dm32_corrections([], [])
    tabs = rendered[0]
    assert tabs.stack.children == ()
    assert tabs.selector.labels == ()
    tabs.close()


def test_rejects_length_mismatch_before_rendering(monkeypatch):
    render = Mock()
    monkeypatch.setattr(correction_display, "display", render)
    with pytest.raises(ValueError, match="one corrected dataframe"):
        correction_display.display_all_dm32_corrections(["abcd"], [])
    render.assert_not_called()


def test_validates_all_frames_before_rendering(monkeypatch):
    valid = corrected_frame()
    invalid = valid.assign(dm32_pr_b_est="invalid")
    table = Mock()
    monkeypatch.setattr(correction_display, "ITable", table)
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        correction_display.display_all_dm32_corrections(
            ["abcd", "efgh"], [valid, invalid]
        )
    table.assert_not_called()


@pytest.mark.parametrize("missing_column", ["dm32_pr_b_est", "fan_range_real"])
def test_single_table_validates_before_rendering(monkeypatch, missing_column):
    show = Mock()
    monkeypatch.setattr(correction_display, "show", show)
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        correction_display.display_dm32_correction(
            corrected_frame().drop(columns=missing_column)
        )
    show.assert_not_called()


def test_histogram_combines_non_null_errors_without_mutating_inputs(
    monkeypatch,
    tmp_path,
):
    first = corrected_frame().assign(
        dm32_flow_est_error=[1.5, None, None, None, None, None]
    )
    second = corrected_frame().assign(
        dm32_flow_est_error=[-2.0, None, None, None, None, None]
    )
    originals = [frame.copy(deep=True) for frame in (first, second)]
    fig, ax = correction_display.plt.subplots()
    hist = Mock(wraps=ax.hist)
    monkeypatch.setattr(ax, "hist", hist)
    monkeypatch.setattr(
        correction_display.plt, "subplots", lambda **kwargs: (fig, ax)
    )
    show = Mock()
    monkeypatch.setattr(correction_display.plt, "show", show)

    correction_display.plot_dm32_flow_est_errors(
        [first, second], output_dir=tmp_path
    )

    hist.assert_called_once_with([1.5, -2.0], bins=30)
    show.assert_called_once()
    for frame, original in zip((first, second), originals, strict=True):
        pd.testing.assert_frame_equal(frame, original)
