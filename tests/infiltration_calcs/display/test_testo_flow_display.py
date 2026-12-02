"""Check Testo comparison columns, input filtering, validation, and tabs."""

from datetime import datetime
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest
from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from itba_infiltration_calcs.data.fan_correction import correct_dm32_data
from itba_infiltration_calcs.data.gsheets.data import data_dataframe
from itba_infiltration_calcs.data.testo_flow_calc import calculate_testo_flow
from itba_infiltration_calcs.display import testo_flow_calc as flow_display

DISPLAY_COLUMNS = [
    "ts",
    "target_pr",
    "bldg_config",
    "fan_range_real",
    "dm32_pr_a",
    "testo_pr_a",
    "testo_pr_b",
    "dm32_flow_corrected",
    "testo_flow_est",
    "dm32_testo_flow_error",
    "testo_flow_error_message",
]


def make_frame():
    record = {
        "ts": datetime(2026, 11, 17, 10),
        "fan_range_real": "C8",
        "fan_range_dm32": "C8",
        "dm32_pr_a": 25,
        "dm32_flow": 1300,
        "testo_pr_a": 25,
        "testo_pr_b": 300,
    }
    return calculate_testo_flow(
        correct_dm32_data(
            data_dataframe(
                [
                    record,
                    {**record, "testo_pr_a": None},
                    {**record, "dm32_pr_a": None},
                    {**record, "fan_range_real": None},
                    {**record, "testo_pr_b": None},
                    {**record, "testo_pr_a": None, "dm32_pr_a": None},
                ]
            )
        )
    )


def test_table_shows_both_pressure_sources_and_nullable_dm32_comparison(
    monkeypatch,
):
    frame = make_frame()
    original = frame.copy(deep=True)
    show = Mock()
    monkeypatch.setattr(flow_display, "show", show)
    flow_display.display_testo_flow(frame)
    assert show.call_count == 2
    shown = show.call_args_list[0].args[0]
    pd.testing.assert_frame_equal(shown, frame.iloc[:3][DISPLAY_COLUMNS])
    assert pd.isna(shown.iloc[2].dm32_flow_corrected)
    assert shown.iloc[2].testo_flow_est > 0
    assert show.call_args_list[0].kwargs == {"maxBytes": 0, "maxColumns": 0}
    summary = show.call_args_list[1].args[0].set_index("Category")
    assert summary.loc["Not applicable", "Count"] == 3
    assert summary.loc["No error", "Count"] == 3
    assert list(summary) == ["Count"]
    pd.testing.assert_frame_equal(frame, original)


def test_tabs_preserve_building_order_and_use_filtered_native_tables(
    monkeypatch,
):
    frame = make_frame()
    rendered = []
    monkeypatch.setattr(
        flow_display,
        "show",
        lambda frame, **kwargs: rendered.append(frame),
    )
    monkeypatch.setattr(flow_display, "display", rendered.append)
    flow_display.display_all_testo_flows(["abcd-first", "xy"], [frame, frame])
    tabs = rendered[0]
    assert tabs.selector.labels == ("abcd", "xy")
    assert len(tabs.stack.children) == 2
    for table in tabs.stack.children:
        assert isinstance(table, flow_display.ITable)
        pd.testing.assert_frame_equal(
            table.df, frame.iloc[:3][DISPLAY_COLUMNS]
        )
        table.close()
    summary = rendered[2]
    assert list(summary) == ["Category", "abcd", "xy"]
    assert summary[["abcd", "xy"]].sum().tolist() == [len(frame), len(frame)]
    assert summary.set_index("Category").loc["Not applicable"].tolist() == [
        3,
        3,
    ]
    tabs.close()


def test_tabs_reject_length_mismatch_before_rendering(monkeypatch):
    table = Mock()
    monkeypatch.setattr(flow_display, "ITable", table)
    with pytest.raises(ValueError, match="one Testo dataframe"):
        flow_display.display_all_testo_flows(["abcd"], [])
    table.assert_not_called()


def test_validate_all_frames_before_rendering(monkeypatch):
    frame = make_frame()
    table = Mock()
    monkeypatch.setattr(flow_display, "ITable", table)
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        flow_display.display_all_testo_flows(
            ["abcd", "efgh"], [frame, frame.drop(columns="testo_flow_est")]
        )
    table.assert_not_called()


@pytest.mark.parametrize(
    "missing_column", ["dm32_testo_flow_error", "fan_range_real"]
)
def test_single_table_validates_before_rendering(monkeypatch, missing_column):
    show = Mock()
    monkeypatch.setattr(flow_display, "show", show)
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        flow_display.display_testo_flow(
            make_frame().drop(columns=missing_column)
        )
    show.assert_not_called()


def test_plot_histograms_signed_errors_by_building_and_excludes_invalid_pairs(
    monkeypatch,
    tmp_path,
):
    first = make_frame()
    second = make_frame()
    first["dm32_flow_corrected"] = [100, 100, 0, np.nan, 100, 100]
    first["testo_flow_est"] = [90, 110, 50, 50, np.nan, 100]
    first["testo_pr_a"] = np.nan
    first["dm32_pr_a"] = np.nan
    second["dm32_flow_corrected"] = [200, 0, np.nan, np.nan, np.nan, np.nan]
    second["testo_flow_est"] = [300, 10, np.nan, np.nan, np.nan, np.nan]
    for frame in (first, second):
        for value, outcome in (
            ("dm32_flow_corrected", "dm32_flow_error_message"),
            ("testo_flow_est", "testo_flow_error_message"),
        ):
            frame.loc[frame[value].isna(), outcome] = "Not applicable"
    original = [frame.copy(deep=True) for frame in (first, second)]
    close = plt.close
    hist = Axes.hist
    hist_calls = []

    def capture_hist(ax, values, **kwargs):
        hist_calls.append((values, kwargs))
        return hist(ax, values, **kwargs)

    monkeypatch.setattr(Axes, "hist", capture_hist)
    monkeypatch.setattr(plt, "show", lambda: None)
    monkeypatch.setattr(plt, "close", lambda figure: None)

    flow_display.plot_all_testo_flows(
        ["abcd-source", "efgh-source"], [first, second], output_dir=tmp_path
    )

    fig = plt.gcf()
    ax = fig.axes[0]
    values, options = hist_calls[0]
    assert values[0] == pytest.approx([-10, 10, 0])
    assert values[1] == pytest.approx([50])
    assert options["stacked"] is True
    assert options["label"] == ["abcd", "efgh"]
    assert [text.get_text() for text in ax.get_legend().get_texts()] == [
        "abcd",
        "efgh",
    ]
    assert "%" in ax.get_xlabel()
    assert "measurements" in ax.get_ylabel()
    for frame, before in zip((first, second), original, strict=True):
        pd.testing.assert_frame_equal(frame, before)
    close(fig)


def test_plot_rejects_bad_ids_and_skips_empty_data(
    monkeypatch, capsys, tmp_path
):
    show = Mock()
    monkeypatch.setattr(plt, "show", show)
    frame = make_frame()
    with pytest.raises(ValueError, match="one Testo dataframe"):
        flow_display.plot_all_testo_flows(["abcd"], [])
    with pytest.raises(ValueError, match="unique"):
        flow_display.plot_all_testo_flows(["abcd1", "abcd2"], [frame, frame])
    flow_display.plot_all_testo_flows(["abcd"], [frame.iloc[:0]])
    assert "Warning" in capsys.readouterr().out
    frame["dm32_flow_corrected"] = 0.0
    flow_display.plot_all_testo_flows(["abcd"], [frame])
    assert "Warning" in capsys.readouterr().out
    show.assert_not_called()
