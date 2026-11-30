"""Check notebook rendering of validated measurements and field descriptions."""

import json
from copy import deepcopy
from datetime import datetime
from unittest.mock import Mock

import ipywidgets as widgets
import pandas as pd
import pandera.pandas as pa
import pytest
from IPython.display import Markdown

from itba_infiltration_calcs.data.gsheets.data import (
    DATA_SCHEMA,
    data_dataframe,
)
from itba_infiltration_calcs.data.gsheets.data import (
    TestData as MeasurementData,
)
from itba_infiltration_calcs.display import data as data_display
from itba_infiltration_calcs.display import df_model
from itba_infiltration_calcs.display.selection import ResultView


def test_display_data_renders_native_types_without_modifying_input(
    monkeypatch,
):
    frame = data_dataframe(
        [
            {
                "ts": datetime(2026, 11, 17, 9, 42),
                "target_pr": "baseline",
                "bldg_config": "large opening sealed",
                "fan_range_real": "C8",
            }
        ]
    )
    original = frame.copy(deep=True)
    rendered = []
    monkeypatch.setattr(
        "itables.javascript._html_display_is_supported", lambda: True
    )
    monkeypatch.setattr(
        "IPython.display.display", lambda value: rendered.append(value.data)
    )

    data_display.display_data(frame)

    assert len(rendered) == 1
    html = rendered[0]
    for column in DATA_SCHEMA.columns:
        assert column in html
    assert "baseline" in html
    assert "large opening sealed" in html
    assert "C8" in html
    pd.testing.assert_frame_equal(frame, original)


def test_display_data_rejects_invalid_input_before_rendering(monkeypatch):
    frame = data_dataframe([{"ts": datetime(2026, 11, 17)}])
    frame["ts"] = "not a datetime"
    show = Mock()
    monkeypatch.setattr(data_display, "show", show)

    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        data_display.display_data(frame)

    show.assert_not_called()


def test_display_all_data_uses_native_table_widgets_with_all_rows(
    monkeypatch,
):
    frames = [
        data_dataframe(
            [
                {"ts": datetime(2026, 11, 17), "target_pr": f"reading {index}"}
                for index in range(25)
            ]
        ),
        data_dataframe([{"ts": datetime(2026, 11, 18)}]),
    ]
    rendered = []
    monkeypatch.setattr(data_display, "display", rendered.append)

    data_display.display_all_data(["abcd-building", "xy"], frames)

    assert len(rendered) == 1
    tabs = rendered[0]
    assert isinstance(tabs, ResultView)
    assert tabs.selector.labels == ("abcd", "xy")
    assert len(tabs.stack.children) == 2
    for table, expected in zip(tabs.stack.children, frames, strict=True):
        assert isinstance(table, data_display.ITable)
        assert not isinstance(table, widgets.Output)
        pd.testing.assert_frame_equal(table.df, expected)
        assert len(json.loads(table._dt_args["data_json"])) == len(expected)
        bundle, _ = table._repr_mimebundle_()
        assert "application/vnd.jupyter.widget-view+json" in bundle
        assert "text/html" not in bundle
        table.close()
    tabs.close()


def test_display_all_data_handles_empty_input(monkeypatch):
    rendered = []
    monkeypatch.setattr(data_display, "display", rendered.append)

    data_display.display_all_data([], [])

    assert len(rendered) == 1
    tabs = rendered[0]
    assert isinstance(tabs, ResultView)
    assert tabs.stack.children == ()
    assert tabs.selector.labels == ()
    tabs.close()


def test_display_all_data_rejects_mismatched_lengths(monkeypatch):
    render = Mock()
    monkeypatch.setattr(data_display, "display", render)

    with pytest.raises(ValueError, match="one measurement dataframe"):
        data_display.display_all_data(["sheet-id"], [])

    render.assert_not_called()


def test_display_all_data_validates_every_frame_before_rendering(monkeypatch):
    valid = data_dataframe([{"ts": datetime(2026, 11, 17)}])
    invalid = valid.copy()
    invalid["ts"] = "not a datetime"
    render_table = Mock()
    render_tabs = Mock()
    monkeypatch.setattr(data_display, "ITable", render_table)
    monkeypatch.setattr(data_display, "display", render_tabs)

    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        data_display.display_all_data(["first", "second"], [valid, invalid])

    render_table.assert_not_called()
    render_tabs.assert_not_called()


def test_descriptions_include_all_fields_in_order_and_readable_titles(
    monkeypatch,
):
    rendered = []
    monkeypatch.setattr(df_model, "display", rendered.append)

    df_model.display_df_model(
        MeasurementData, data_display.DISPLAY_TEST_DATA_COLUMNS
    )

    assert len(rendered) == 1
    assert isinstance(rendered[0], Markdown)
    lines = rendered[0].data.splitlines()
    assert lines[0] == "| Title | Variable | Symbol | Units | Description |"
    assert len(lines) == len(DATA_SCHEMA.columns) + 2
    for line, (name, column) in zip(
        lines[2:], DATA_SCHEMA.columns.items(), strict=True
    ):
        assert f"`{name}`" in line
        assert (column.title or column.metadata["sheet_label"]) in line
        assert column.description in line
    assert (
        "| Target (Pa) and direction | `target_pr` |  | Pa | "
        "Sequential lablel, measurement target pressure (Pa), and direction "
        "relative to previous test |"
    ) in lines
    assert (
        "| Building Configuration | `bldg_config` |  |  | "
        "Change in building envelope configuration (e.g. large opening sealed) |"
    ) in lines
    assert (
        "| DM32 Reading Flow (CFM) | `dm32_flow` | $q_r$ | CFM |" in lines[8]
    )
    assert "None" not in rendered[0].data


def test_descriptions_preserve_math_and_escape_markdown(monkeypatch):
    schema = deepcopy(DATA_SCHEMA)
    column = schema.columns["dm32_flow"]
    column.title = "Flow | volume\r\nreading"
    column.description = r"Pressure $\Delta p$" + "\nsecond line"
    column.metadata = {"symbol": r"$\dot V$", "unit": r"$m^3/h$"}
    schema.columns["testo_pr_b"].metadata = None
    schema.columns["testo_pr_b"].description = None
    rendered = []
    monkeypatch.setattr(df_model, "display", rendered.append)
    monkeypatch.setattr(MeasurementData, "to_schema", lambda: schema)

    df_model.display_df_model(
        MeasurementData, data_display.DISPLAY_TEST_DATA_COLUMNS
    )

    markdown = rendered[0].data
    assert r"Flow \| volume<br>reading" in markdown
    assert r"$\dot V$" in markdown
    assert r"$m^3/h$" in markdown
    assert r"Pressure $\Delta p$<br>second line" in markdown
    assert "|  | `testo_pr_b` |  |  |  |" in markdown


def test_descriptions_follow_requested_subset_and_order(monkeypatch):
    rendered = []
    monkeypatch.setattr(df_model, "display", rendered.append)
    df_model.display_df_model(MeasurementData, ["dm32_flow", "ts"])
    rows = rendered[0].data.splitlines()[2:]
    assert len(rows) == 2
    assert "`dm32_flow`" in rows[0] and "`ts`" in rows[1]
