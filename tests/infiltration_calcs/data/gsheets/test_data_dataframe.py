"""Unit tests for measurement schema, native XLSX parsing, and retrieval."""

import io
from datetime import UTC, date, datetime, time
from unittest.mock import Mock

import pandas as pd
import pandera.pandas as pa
import pytest
import requests
from openpyxl import Workbook
from openpyxl.utils.datetime import MAC_EPOCH

from itba_infiltration_calcs.data.gsheets.data import (
    DATA_LABELS,
    DATA_SCHEMA,
    FAN_RANGES,
    data_dataframe,
    parse_data,
    read_all_data,
    read_data,
)
from itba_infiltration_calcs.data.gsheets.metadata import metadata_dataframe

TEST_DATE = date(2026, 11, 17)
FIELDS = [
    "ts",
    "target_pr",
    "bldg_config",
    "fan_range_real",
    "fan_range_dm32",
    "dm32_pr_a",
    "dm32_flow",
    "testo_pr_a",
    "testo_pr_b",
]
LABELS = [
    "Time",
    "Target Pr (Pa)",
    "Scenario",
    "Real Grill",
    "DM32 Reading Grill setting",
    "DM32 Reading Pr A (red) (Pa)",
    "DM32 Reading Flow (CFM)",
    "Testo Reading Pr A (red) (Pa)",
    "Testo Reading Pr B (yellow) (Pa)",
]


def make_record(**overrides):
    """Return a full native measurement record with optional replacements."""
    return {
        "ts": datetime(2026, 11, 17, 9, 42),
        "target_pr": "baseline",
        "bldg_config": "large opening sealed",
        "fan_range_real": "Open",
        "fan_range_dm32": "C8",
        "dm32_pr_a": -50.123456789,
        "dm32_flow": 1234.567891234,
        "testo_pr_a": -49.5,
        "testo_pr_b": 20.25,
        **overrides,
    }


def make_xlsx(rows=(), headers=None, sheet_name="data", epoch=None):
    """Build a workbook entirely in memory, including numeric date cells."""
    workbook = Workbook()
    if epoch is not None:
        workbook.epoch = epoch
    sheet = workbook.active
    sheet.title = sheet_name
    sheet.append(LABELS if headers is None else headers)
    for row in rows:
        sheet.append(row)
    output = io.BytesIO()
    workbook.save(output)
    workbook.close()
    return output.getvalue()


def test_schema_mapping_dtypes_and_numeric_precision():
    frame = data_dataframe(iter([make_record(target_pr=-50)]))

    assert list(frame.columns) == FIELDS
    assert DATA_LABELS == dict(zip(LABELS, FIELDS, strict=True))
    assert str(frame["ts"].dtype) == "datetime64[ns]"
    for field in (
        "target_pr",
        "bldg_config",
    ):
        assert isinstance(frame[field].dtype, pd.StringDtype)
    for field in ("fan_range_real", "fan_range_dm32"):
        assert isinstance(frame[field].dtype, pd.CategoricalDtype)
        assert frame[field].cat.categories.tolist() == list(FAN_RANGES)
        assert not frame[field].cat.ordered
    for field in ("dm32_pr_a", "dm32_flow", "testo_pr_a", "testo_pr_b"):
        assert str(frame[field].dtype) == "float64"
    assert frame.loc[0, "target_pr"] == "-50"
    assert frame.loc[0, "bldg_config"] == "large opening sealed"
    assert frame.loc[0, "dm32_pr_a"] == -50.123456789
    assert frame.loc[0, "dm32_flow"] == 1234.567891234


@pytest.mark.parametrize("setting", FAN_RANGES)
def test_all_fan_settings_are_accepted(setting):
    frame = data_dataframe(
        [make_record(fan_range_real=setting, fan_range_dm32=setting)]
    )
    assert frame.loc[0, "fan_range_real"] == setting
    assert frame.loc[0, "fan_range_dm32"] == setting


@pytest.mark.parametrize("field", ["fan_range_real", "fan_range_dm32"])
@pytest.mark.parametrize("setting", ["D", "open", " A "])
def test_invalid_fan_settings_do_not_become_nulls(field, setting):
    with pytest.raises(ValueError, match=field):
        data_dataframe([make_record(**{field: setting})])


@pytest.mark.parametrize("value", [None, "", " \n ", pd.NA])
def test_partial_records_and_blank_fields(value):
    record = {field: value for field in FIELDS}
    record["ts"] = datetime(2026, 11, 17)
    frame = data_dataframe([record])
    assert frame.loc[0, FIELDS[1:]].isna().all()
    assert frame.loc[0, "ts"] == pd.Timestamp(TEST_DATE)


def test_missing_optional_keys_and_empty_input():
    partial = data_dataframe([{"ts": datetime(2026, 11, 17)}])
    assert partial.loc[0, FIELDS[1:]].isna().all()
    empty = data_dataframe(iter([]))
    assert empty.empty
    assert list(empty.columns) == FIELDS
    DATA_SCHEMA.validate(empty)
    assert empty.dtypes.equals(partial.dtypes)


@pytest.mark.parametrize(
    "timestamp",
    [
        None,
        pd.NaT,
        "2026-11-17 09:42:00",
        0,
        time(9, 42),
        datetime(2026, 11, 17, tzinfo=UTC),
    ],
)
def test_invalid_timestamps_are_rejected(timestamp):
    with pytest.raises(ValueError, match="Invalid ts"):
        data_dataframe([make_record(ts=timestamp)])


@pytest.mark.parametrize(
    "field", ["dm32_pr_a", "dm32_flow", "testo_pr_a", "testo_pr_b"]
)
def test_invalid_numeric_readings_are_rejected(field):
    with pytest.raises(ValueError):
        data_dataframe([make_record(**{field: "invalid"})])


def test_schema_rejects_wrong_types_and_extra_columns():
    frame = data_dataframe([make_record()])
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        DATA_SCHEMA.validate(frame.assign(unexpected=1))
    frame["fan_range_real"] = pd.Categorical(["D"])
    with pytest.raises(pa.errors.SchemaError):
        DATA_SCHEMA.validate(frame)


@pytest.mark.parametrize("epoch", [None, MAC_EPOCH])
def test_native_times_serials_and_datetimes_use_metadata_date(epoch):
    rows = [
        [time(9, 42, 30, 125000), "baseline"],
        [0, "midnight"],
        [0.5, 50],
        [datetime(1899, 12, 30, 13, 5), "later"],
        [45000.75, "numeric date and time"],
    ]
    frame = parse_data(make_xlsx(rows, epoch=epoch), TEST_DATE)

    assert frame["ts"].tolist() == [
        pd.Timestamp(2026, 11, 17, 9, 42, 30, 125000),
        pd.Timestamp(2026, 11, 17),
        pd.Timestamp(2026, 11, 17, 12),
        pd.Timestamp(2026, 11, 17, 13, 5),
        pd.Timestamp(2026, 11, 17, 18),
    ]
    assert frame["target_pr"].tolist() == [
        "baseline",
        "midnight",
        "50",
        "later",
        "numeric date and time",
    ]


def test_scenario_is_imported_after_target_with_nullable_text():
    payload = make_xlsx(
        [
            [time(9), "1: -50 decreasing", "large opening sealed"],
            [time(9, 1), "2: -40 increasing", None],
            [time(9, 2), "3: -30 increasing", " \n "],
        ]
    )
    frame = parse_data(payload, TEST_DATE)

    assert list(frame.columns[:3]) == ["ts", "target_pr", "bldg_config"]
    assert frame["target_pr"].tolist() == [
        "1: -50 decreasing",
        "2: -40 increasing",
        "3: -30 increasing",
    ]
    assert frame.loc[0, "bldg_config"] == "large opening sealed"
    assert frame.loc[1:, "bldg_config"].isna().all()
    assert "measurement" not in frame.columns


def test_multiline_reordered_headers_extra_columns_and_blank_rows():
    headers = ["ignored"] + [
        label.replace(" ", "\n ") for label in LABELS[::-1]
    ]
    record = make_record(ts=time(9, 42))
    values = [record[field] for field in FIELDS[::-1]]
    payload = make_xlsx(
        [
            ["only ignored content"],
            [None] + [" \n "] * len(FIELDS),
            ["extra"] + values,
            [],
            [None] + values,
        ],
        headers=headers,
    )
    frame = parse_data(payload, TEST_DATE)
    expected = data_dataframe([make_record(), make_record()])
    pd.testing.assert_frame_equal(frame, expected)


def test_header_only_workbook_returns_typed_empty_frame():
    pd.testing.assert_frame_equal(
        parse_data(make_xlsx(), TEST_DATE), data_dataframe([])
    )


@pytest.mark.parametrize(
    "headers",
    [[], LABELS[:-1], [label for label in LABELS if label != "Scenario"]],
)
def test_missing_headers_are_rejected(headers):
    with pytest.raises(ValueError, match="Missing data headers"):
        parse_data(make_xlsx(headers=headers), TEST_DATE)


def test_duplicate_normalized_headers_are_rejected():
    with pytest.raises(ValueError, match="Duplicate data header: Real Grill"):
        parse_data(make_xlsx(headers=LABELS + ["Real\nGrill"]), TEST_DATE)


def test_missing_worksheet_and_malformed_workbook():
    with pytest.raises(ValueError, match="Missing data worksheet"):
        parse_data(make_xlsx(sheet_name="metadata"), TEST_DATE)
    with pytest.raises(ValueError, match="Could not parse data workbook"):
        parse_data(b"not an XLSX file", TEST_DATE)


@pytest.mark.parametrize("value", [None, "9:42:00 AM", "2026-11-17", True])
def test_nonblank_rows_require_native_time(value):
    with pytest.raises(ValueError, match="Invalid Time on data row 2"):
        parse_data(make_xlsx([[value, "baseline"]]), TEST_DATE)


@pytest.mark.parametrize(
    "test_date", [None, "2026-11-17", datetime(2026, 11, 17)]
)
def test_parser_requires_a_date(test_date):
    with pytest.raises(TypeError, match="Could not parse data workbook"):
        parse_data(make_xlsx(), test_date)


@pytest.fixture
def metadata():
    """Provide multiple validated metadata rows with four-character ID indexes."""
    frame = metadata_dataframe(
        [
            {
                "spreadsheet_id": "other-id",
                "bldg_name": "Other building",
                "test_date": date(2026, 11, 18),
                "test_start_time": None,
                "test_end_time": None,
                "notes": {},
            },
            {
                "spreadsheet_id": "sheet-id",
                "bldg_name": "Selected building",
                "test_date": TEST_DATE,
                "test_start_time": None,
                "test_end_time": None,
                "notes": {},
            },
        ]
    )
    return frame


def test_read_data_uses_matching_metadata_date_and_xlsx_export(
    monkeypatch, metadata
):
    payload = make_xlsx([[time(9, 42), "baseline"]])
    response = Mock(content=payload)
    get = Mock(return_value=response)
    original_metadata = metadata.copy(deep=True)
    monkeypatch.setattr(
        "itba_infiltration_calcs.data.gsheets.data.requests.get", get
    )
    frame = read_data("sheet-id", metadata)

    get.assert_called_once_with(
        "https://docs.google.com/spreadsheets/d/sheet-id/export",
        params={"format": "xlsx"},
        timeout=30,
    )
    response.raise_for_status.assert_called_once_with()
    assert frame.loc[0, "ts"] == pd.Timestamp(2026, 11, 17, 9, 42)
    assert list(frame.columns) == FIELDS
    pd.testing.assert_frame_equal(metadata, original_metadata)


def test_read_all_data_keeps_separate_frames_in_requested_order(
    monkeypatch, metadata
):
    get = Mock(
        return_value=Mock(content=make_xlsx([[time(9, 42), "baseline"]]))
    )
    monkeypatch.setattr(
        "itba_infiltration_calcs.data.gsheets.data.requests.get", get
    )
    assert read_all_data([], metadata) == []
    get.assert_not_called()

    frames = read_all_data(
        ["sheet-id", "other-id", "sheet-id"], metadata, source="web"
    )

    assert [frame.loc[0, "ts"] for frame in frames] == [
        pd.Timestamp(2026, 11, 17, 9, 42),
        pd.Timestamp(2026, 11, 18, 9, 42),
        pd.Timestamp(2026, 11, 17, 9, 42),
    ]
    for frame in frames:
        DATA_SCHEMA.validate(frame)
    assert frames[0] is not frames[2]
    assert get.call_count == 3


@pytest.mark.parametrize("matches", [0, 2])
def test_metadata_must_have_exactly_one_matching_row(
    monkeypatch, metadata, matches
):
    if matches == 0:
        metadata = metadata.iloc[:1]
    else:
        metadata = pd.concat([metadata, metadata.iloc[1:]])
    get = Mock()
    monkeypatch.setattr(
        "itba_infiltration_calcs.data.gsheets.data.requests.get", get
    )

    with pytest.raises(ValueError, match=f"found {matches}|Duplicate configuration"):
        read_data("sheet-id", metadata=metadata)

    get.assert_not_called()


def test_empty_metadata_fails_before_requesting_data(monkeypatch):
    get = Mock()
    monkeypatch.setattr(
        "itba_infiltration_calcs.data.gsheets.data.requests.get", get
    )
    with pytest.raises(ValueError, match="shee.*found 0"):
        read_data("sheet-id", metadata_dataframe([]))
    get.assert_not_called()


@pytest.mark.parametrize(
    "stage", ["get", "status", "metadata", "parse", "schema"]
)
def test_read_errors_omit_private_details(monkeypatch, metadata, stage):
    response = Mock(content=make_xlsx())
    get = Mock(return_value=response)
    if stage == "get":
        get.side_effect = requests.Timeout("unavailable")
    elif stage == "status":
        response.raise_for_status.side_effect = requests.HTTPError("forbidden")
    elif stage == "metadata":
        metadata.at[("shee", pd.NA), "test_date"] = "not a date"
    elif stage == "parse":
        response.content = b"invalid workbook"
    else:
        monkeypatch.setattr(
            "itba_infiltration_calcs.data.gsheets.data.parse_data",
            Mock(
                side_effect=pa.errors.SchemaError(DATA_SCHEMA, None, "invalid")
            ),
        )
    monkeypatch.setattr(
        "itba_infiltration_calcs.data.gsheets.data.requests.get", get
    )
    with pytest.raises(
        ValueError,
        match="Could not import data|Could not parse data workbook|Invalid metadata",
    ) as exc:
        read_data("sheet-id", metadata)
    assert exc.value.__cause__ is None
    assert exc.value.__context__ is None
    if stage == "metadata":
        get.assert_not_called()
