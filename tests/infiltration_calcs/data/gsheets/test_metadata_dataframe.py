import json
from datetime import date, time

import pandas as pd
import pandera as pa
import pytest

from itba_infiltration_calcs.data.gsheets.metadata import (
    METADATA_LABELS,
    METADATA_SCHEMA,
    metadata_dataframe,
    parse_metadata,
    read_metadata,
    read_metadata_dataframe,
)
from itba_infiltration_calcs.display.metadata import display_metadata


def make_record(spreadsheet_id, house, volume, floors):
    rows = []
    numeric_rows = []
    for label, field in METADATA_LABELS.items():
        value = {
            "bldg_name": house,
            "bldg_vol": volume,
            "bldg_floors": floors,
            "test_start_time": "09:42",
        }.get(field, "")
        note = ",volume note" if field == "bldg_vol" else ""
        rows.append(f"{label},{value}{note}")
        numeric_rows.append(f"{label},{value}")
    return parse_metadata(
        "\n".join(rows),
        "\n".join(numeric_rows),
        spreadsheet_id,
        date(2026, 11, 17),
    )


def test_read_metadata_dataframe_and_display(monkeypatch):
    records = {
        "first": make_record("first", "First | house", "123.456", "2"),
        "second": make_record("second", "Second", "", ""),
    }
    monkeypatch.setattr(
        "itba_infiltration_calcs.data.gsheets.metadata._fetch_metadata",
        records.__getitem__,
    )
    rendered = []
    monkeypatch.setattr(
        "itba_infiltration_calcs.display.metadata.show",
        lambda value, **options: rendered.append((value, options)),
    )

    frame = read_metadata_dataframe(iter(["first", "second"]))

    assert list(frame.columns) == list(METADATA_SCHEMA.columns)
    assert list(frame["spreadsheet_id"]) == ["firs", "seco"]
    assert frame.loc[("firs", pd.NA), "bldg_vol"] == 123.456
    assert frame.loc[("firs", pd.NA), "bldg_floors"] == 2
    assert frame.loc[("firs", pd.NA), "test_date"] == date(2026, 11, 17)
    assert frame.loc[("firs", pd.NA), "test_start_time"] == time(9, 42)
    assert pd.isna(frame.loc[("seco", pd.NA), "bldg_vol"])
    assert pd.isna(frame.loc[("seco", pd.NA), "bldg_floors"])
    assert frame.loc[("firs", pd.NA), "notes"]["bldg_vol"] == "volume note"
    display_metadata(frame)
    assert len(rendered) == 1
    pd.testing.assert_frame_equal(rendered[0][0], frame)
    assert rendered[0][1] == {"maxBytes": 0, "maxColumns": 0}


def test_display_metadata_rejects_invalid_data(monkeypatch):
    invalid = make_record("first", "House", "", "")
    invalid.loc[("firs", pd.NA), "test_date"] = "not a date"
    rendered = []
    monkeypatch.setattr(
        "itba_infiltration_calcs.display.metadata.show",
        lambda value, **options: rendered.append(value),
    )
    with pytest.raises(pa.errors.SchemaError):
        display_metadata(invalid)
    assert not rendered


def test_itables_renders_metadata_columns_and_notes(monkeypatch):
    frame = make_record("first", "House", "123.456", "2")
    rendered = []
    monkeypatch.setattr(
        "itables.javascript._html_display_is_supported", lambda: True
    )
    monkeypatch.setattr(
        "IPython.display.display", lambda value: rendered.append(value.data)
    )
    display_metadata(frame)
    assert len(rendered) == 1
    html = rendered[0]
    assert "bldg_vol" in html
    assert "notes" in html
    assert "volume note" in html


def test_empty_frame_and_schema_validation():
    frame = metadata_dataframe([])
    assert frame.empty
    assert list(frame.columns) == list(METADATA_SCHEMA.columns)
    METADATA_SCHEMA.validate(frame)

    invalid = make_record("first", "House", "", "")
    invalid.loc[("firs", pd.NA), "test_date"] = "not a date"
    with pytest.raises(pa.errors.SchemaError):
        METADATA_SCHEMA.validate(invalid)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("test_start_time", "not a time"),
        ("test_end_time", "not a time"),
        ("notes", {"bldg_vol": 1}),
    ],
)
def test_schema_checks_reject_invalid_values(field, value):
    invalid = make_record("first", "House", "", "")
    invalid.at[("firs", pd.NA), field] = value
    with pytest.raises(pa.errors.SchemaError):
        METADATA_SCHEMA.validate(invalid)


@pytest.mark.parametrize("floors", ["2.5", "invalid"])
def test_invalid_floor_count_is_rejected(floors):
    with pytest.raises(ValueError):
        make_record("first", "House", "", floors)


def test_read_failure_is_not_silently_omitted(monkeypatch):
    def fail(_):
        raise ValueError("unavailable")

    monkeypatch.setattr(
        "itba_infiltration_calcs.data.gsheets.metadata._fetch_metadata", fail
    )
    with pytest.raises(ValueError, match="Could not read metadata"):
        read_metadata_dataframe(["first"])


def test_read_metadata_fetches_and_validates_sheet(monkeypatch):
    rows = []
    numeric_rows = []
    for label, field in METADATA_LABELS.items():
        value = {"bldg_name": "House", "bldg_vol": "123.4"}.get(field, "")
        rows.append(f"{label},{value}")
        numeric_value = "123.456" if field == "bldg_vol" else value
        numeric_rows.append(f"{label},{numeric_value}")

    date_payload = (
        "/*O_o*/\ngoogle.visualization.Query.setResponse("
        + json.dumps(
            {
                "status": "ok",
                "table": {
                    "cols": [{"type": "date"}],
                    "rows": [{"c": [{"v": "Date(2026,10,17)"}]}],
                },
            }
        )
        + ");"
    )
    responses = iter(
        [
            "\n".join(rows),
            date_payload,
            "\n".join(numeric_rows),
        ]
    )

    class Response:
        def __init__(self, content):
            self.content = content.encode()
            self.text = content

        def raise_for_status(self):
            pass

    monkeypatch.setattr(
        "itba_infiltration_calcs.data.gsheets.metadata.requests.get",
        lambda *args, **kwargs: Response(next(responses)),
    )
    result = read_metadata("sheet-id")
    assert len(result) == 1
    assert result.loc[("shee", pd.NA), "spreadsheet_id"] == "shee"
    assert result.loc[("shee", pd.NA), "test_date"] == date(2026, 11, 17)
    assert result.loc[("shee", pd.NA), "bldg_vol"] == 123.456
