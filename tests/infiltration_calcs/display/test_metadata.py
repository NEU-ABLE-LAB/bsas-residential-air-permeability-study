"""Check field titles, values, and notes in building metadata tabs."""

from datetime import date, time
from unittest.mock import Mock

import pandas as pd
import pandera.pandas as pa
import pytest

from itba_infiltration_calcs.data.gsheets.metadata import metadata_dataframe
from itba_infiltration_calcs.display import metadata as metadata_display


@pytest.fixture(params=["bldg", "test"])
def display_metadata(request):
    if request.param == "bldg":
        return metadata_display.display_bldg_metadata
    return metadata_display.display_test_metadata


def test_tabs_preserve_values_and_match_notes_to_fields(
    monkeypatch, display_metadata
):
    frame = metadata_dataframe(
        [
            {
                "spreadsheet_id": sheet_id,
                "bldg_name": f"House {index}",
                "bldg_vol": 123.456 + index,
                "bldg_floors": 2,
                "test_date": date(2026, 11, 17),
                "test_start_time": time(9, 42),
                "test_end_time": None,
                "notes": {
                    "test_date": f"Date note {index}",
                    "bldg_vol": f'Volume note {index}: ñ, "measured"\nupstairs',
                },
            }
            for index, sheet_id in enumerate(["efgh-second", "abcd-first"])
        ]
    )
    original = frame.copy(deep=True)
    rendered = []
    monkeypatch.setattr(metadata_display, "display", rendered.append)

    display_metadata(frame)

    assert len(rendered) == 1
    tabs = rendered[0]
    assert tabs.selector.labels == ("efgh", "abcd")
    assert len(tabs.stack.children) == 2
    building = display_metadata is metadata_display.display_bldg_metadata
    for index, table in enumerate(tabs.stack.children):
        assert isinstance(table, metadata_display.ITable)
        rows = table.df.set_index("Title")
        assert table.df.columns.tolist() == ["Title", "Value", "Note"]
        assert len(rows) == (8 if building else 15)
        if building:
            assert rows.index[:3].tolist() == [
                "Building name",
                "Configuration",
                "Geometry",
            ]
            assert pd.isna(rows.loc["Configuration", "Value"])
            assert rows.loc["Geometry", "Value"] == "default"
            assert rows.loc["Internal volume", "Value"] == 123.456 + index
            assert rows.loc["Number of floors", "Value"] == 2
            assert pd.isna(rows.loc["Envelope area", "Value"])
            assert rows.loc["Internal volume", "Note"] == (
                frame.iloc[index]["notes"]["bldg_vol"]
            )
            assert rows.loc["Envelope area", "Note"] == ""
        else:
            assert rows.index[:2].tolist() == ["Date", "Start Time"]
            assert rows.loc["Date", "Value"] == date(2026, 11, 17)
            assert rows.loc["Start Time", "Value"] == time(9, 42)
            assert rows.loc["Date", "Note"] == f"Date note {index}"
            assert rows.loc["Start Time", "Note"] == ""
            assert pd.isna(rows.loc["Start Indoor Temp (C)", "Value"])
        bundle, _ = table._repr_mimebundle_()
        assert "application/vnd.jupyter.widget-view+json" in bundle
        table.close()
    tabs.close()
    pd.testing.assert_frame_equal(frame, original)


def test_empty_metadata_displays_empty_tabs(monkeypatch, display_metadata):
    rendered = []
    monkeypatch.setattr(metadata_display, "display", rendered.append)

    display_metadata(metadata_dataframe([]))

    tabs = rendered[0]
    assert tabs.stack.children == ()
    assert tabs.selector.labels == ()
    tabs.close()


def test_configurations_have_separate_tabs_and_shared_test_inputs(monkeypatch):
    metadata = metadata_dataframe(
        [
            {
                "spreadsheet_id": "ABCD-source",
                "bldg_config": config,
                "geometry_label": "House",
                "bldg_vol": 100.0,
                "test_date": date(2026, 1, 1),
                "notes": {
                    "bldg_config": "Recorded scenario",
                    "geometry_label": "Shared dimensions",
                },
            }
            for config in ["Closet closed", "Closet open"]
        ]
    )
    rendered = []
    monkeypatch.setattr(metadata_display, "display", rendered.append)
    metadata_display.display_bldg_metadata(metadata)
    metadata_display.display_test_metadata(metadata)
    building, test = rendered
    try:
        assert building.selector.labels == (
            "ABCD (Closet closed)",
            "ABCD (Closet open)",
        )
        assert test.selector.labels == building.selector.labels
        assert test.stack.children[0] is test.stack.children[1]
        assert len(building.stack.children) == 2
        for config, table in zip(
            ["Closet closed", "Closet open"],
            building.stack.children,
            strict=True,
        ):
            assert table.df.columns.tolist() == ["Title", "Value", "Note"]
            rows = table.df.set_index("Title")
            assert rows.loc["Configuration", "Value"] == config
            assert rows.loc["Geometry", "Value"] == "House"
            assert rows.loc["Configuration", "Note"] == "Recorded scenario"
            assert rows.loc["Geometry", "Note"] == "Shared dimensions"
            assert len(table.df) == 8
        assert len(test.stack.children[0].df) == 15
    finally:
        for tabs in rendered:
            for table in tabs.stack.children:
                table.close()
            tabs.close()


def test_configuration_tab_order_geometry_notes_and_duplicate_inputs(
    monkeypatch,
):
    records = [
        {
            "spreadsheet_id": sheet_id,
            "bldg_config": config,
            "geometry_label": label,
            "geometry_count": count,
            "bldg_vol": volume,
            "test_date": date(2026, 1, 1),
            "notes": {"bldg_vol": f"Volume: {label}"},
        }
        for sheet_id, config, label, count, volume in [
            ("EFGH-source", "Standard", "House", 1, 200.0),
            ("ABCD-source", "Sunroom closed", "Closed", 2, 100.0),
            ("EFGH-source", None, "House", 1, 200.0),
            ("ABCD-source", "Sunroom open", "Opened", 2, 150.0),
        ]
    ]
    metadata = metadata_dataframe([*records, records[1]])
    original = metadata.copy(deep=True)
    rendered = []
    monkeypatch.setattr(metadata_display, "display", rendered.append)
    metadata_display.display_bldg_metadata(metadata)
    tabs = rendered[0]
    try:
        assert tabs.selector.labels == (
            "EFGH (Standard)",
            "ABCD (Sunroom closed)",
            "EFGH",
            "ABCD (Sunroom open)",
        )
        assert len(tabs.stack.children) == 4
        for record, table in zip(records, tabs.stack.children, strict=True):
            volume = table.df.set_index("Title").loc["Internal volume"]
            assert volume.Value == record["bldg_vol"]
            assert volume.Note == record["notes"]["bldg_vol"]
        pd.testing.assert_frame_equal(metadata, original)
    finally:
        for table in tabs.stack.children:
            table.close()
        tabs.close()


def test_invalid_metadata_fails_before_rendering(
    monkeypatch, display_metadata
):
    frame = metadata_dataframe(
        [
            {
                "spreadsheet_id": "abcd-first",
                "bldg_name": "House",
                "test_date": date(2026, 11, 17),
                "test_start_time": None,
                "test_end_time": None,
                "notes": {},
            }
        ]
    )
    frame.loc[("abcd", pd.NA), "notes"] = "invalid notes"
    render_table = Mock()
    render = Mock()
    monkeypatch.setattr(metadata_display, "ITable", render_table)
    monkeypatch.setattr(metadata_display, "display", render)

    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        display_metadata(frame)

    render_table.assert_not_called()
    render.assert_not_called()
