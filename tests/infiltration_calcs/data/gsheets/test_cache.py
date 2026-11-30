"""Exercise CSV round trips, source modes, and safe cache replacement."""

import csv
from datetime import date, datetime, time
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pandera.pandas as pa
import pytest
import requests

from itba_infiltration_calcs.data.gsheets import _cache
from itba_infiltration_calcs.data.gsheets import data as data_module
from itba_infiltration_calcs.data.gsheets import metadata as metadata_module
from itba_infiltration_calcs.display.metadata import display_bldg_metadata


def make_metadata(sheet_id="abcd-first", **overrides):
    return metadata_module.metadata_dataframe(
        [
            {
                "spreadsheet_id": sheet_id,
                "bldg_name": 'Casa ñ, "NA"\nsecond line',
                "bldg_vol": 123.45678901234567,
                "bldg_floors": 2,
                "test_date": date(2026, 11, 17),
                "test_start_time": time(9, 42, 15, 123456),
                "test_end_time": None,
                "notes": {"bldg_vol": 'ñ, "volume"\nsecond line'},
                **overrides,
            }
        ]
    )


@pytest.fixture
def metadata_fetch(monkeypatch):
    fetch = Mock(side_effect=lambda sheet_id: make_metadata(sheet_id))
    monkeypatch.setattr(metadata_module, "_fetch_metadata", fetch)
    return fetch


@pytest.fixture
def measurement_fetch(monkeypatch):
    get = Mock(return_value=Mock(content=b"xlsx"))
    monkeypatch.setattr(data_module.requests, "get", get)
    parse = Mock(
        side_effect=lambda _, test_date: data_module.data_dataframe(
            [
                {
                    "ts": pd.Timestamp(
                        datetime.combine(test_date, time(9, 42))
                    )
                    + pd.Timedelta(123456789, unit="ns"),
                    "target_pr": "0001",
                    "bldg_config": "NA",
                    "fan_range_real": "C8",
                    "dm32_pr_a": -0.12345678901234566,
                    "dm32_flow": 1234.5678901234567,
                },
                {"ts": datetime.combine(test_date, time(10))},
            ]
        )
    )
    monkeypatch.setattr(data_module, "parse_data", parse)
    return get, parse


def test_metadata_round_trip_index_and_custom_output(metadata_fetch, tmp_path):
    root = tmp_path / "custom" / "exports"
    original = metadata_module.read_metadata("abcd-first", output_dir=root)
    path = root / "raw" / "metadata.csv"
    assert path.exists()
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[0][:3] == ["id", "spreadsheet_id", "bldg_name"]
    assert rows[0].count("id") == 1
    assert len(rows) == 2
    assert original.index.names == ["id", "bldg_config"]
    assert original.index.get_level_values("id").tolist() == ["abcd"]
    assert original.loc[("abcd", pd.NA), "id"] == "abcd"
    metadata_fetch.reset_mock()
    for source in ("auto", "local"):
        restored = metadata_module.read_metadata(
            "abcd-first", output_dir=root, source=source
        )
        pd.testing.assert_frame_equal(original, restored, check_exact=True)
    metadata_fetch.assert_not_called()


def test_metadata_merge_order_duplicates_and_refresh(metadata_fetch):
    metadata_module.read_metadata("abcd-first")
    metadata_fetch.reset_mock()
    frame = metadata_module.read_metadata_dataframe(
        iter(["efgh-second", "abcd-first", "efgh-second"])
    )
    assert frame.index.get_level_values("id").tolist() == [
        "efgh",
        "abcd",
        "efgh",
    ]
    metadata_fetch.assert_called_once_with("efgh-second")
    refreshed = make_metadata("abcd-first", bldg_name="Updated")
    metadata_fetch.side_effect = lambda _: refreshed
    metadata_module.read_metadata("abcd-first", source="web")
    cached = metadata_module.read_metadata_dataframe(
        ["abcd-first", "efgh-second"], source="local"
    )
    assert cached.loc[("abcd", pd.NA), "bldg_name"] == "Building abcd"
    assert (
        len(
            metadata_module._load_metadata_cache(
                Path("output/raw/metadata.csv")
            )
        )
        == 2
    )


def test_measurement_round_trip_and_refresh(metadata_fetch, measurement_fetch):
    metadata = metadata_module.read_metadata("abcd-first")
    original = data_module.read_data("abcd-first", metadata)
    path = Path("output/raw/abcd.csv")
    assert path.exists()
    assert not Path("output/raw/abcd-first").exists()
    get, parse = measurement_fetch
    get.reset_mock()
    parse.reset_mock()
    for source in ("auto", "local"):
        restored = data_module.read_data("abcd-first", metadata, source=source)
        pd.testing.assert_frame_equal(original, restored, check_exact=True)
    get.assert_not_called()
    parse.assert_not_called()
    data_module.read_data("abcd-first", metadata, source="web")
    get.assert_called_once()


def test_measurement_repeated_ids_return_separate_frames(measurement_fetch):
    frames = data_module.read_all_data(
        ["abcd-first", "abcd-first"], make_metadata()
    )
    assert frames[0] is not frames[1]
    pd.testing.assert_frame_equal(*frames, check_exact=True)
    measurement_fetch[0].assert_called_once()


@pytest.mark.parametrize(
    "reader",
    [
        lambda: metadata_module.read_metadata("abcd-first", source="local"),
        lambda: metadata_module.read_metadata_dataframe(
            ["abcd-first"], source="local"
        ),
        lambda: data_module.read_data(
            "abcd-first", make_metadata(), source="local"
        ),
        lambda: data_module.read_all_data(
            ["abcd-first"], make_metadata(), source="local"
        ),
    ],
)
def test_local_missing_never_requests_web(reader):
    with pytest.raises(ValueError, match="Missing local"):
        reader()
    assert not Path("output").exists()


def test_local_metadata_missing_id_is_reported(metadata_fetch):
    metadata_module.read_metadata("abcd-first")
    metadata_fetch.reset_mock()
    with pytest.raises(ValueError, match="Missing local"):
        metadata_module.read_metadata("efgh-second", source="local")
    metadata_fetch.assert_not_called()


@pytest.mark.parametrize(
    "reader",
    [
        lambda: metadata_module.read_metadata("abcd-first", source="invalid"),
        lambda: metadata_module.read_metadata_dataframe([], source="invalid"),
        lambda: data_module.read_data(
            "abcd-first", make_metadata(), source="invalid"
        ),
        lambda: data_module.read_all_data(
            [], make_metadata(), source="invalid"
        ),
    ],
)
def test_invalid_source_fails_before_io(reader):
    with pytest.raises(_cache.PublicDataError) as caught:
        reader()
    assert caught.value.__context__ is None
    assert caught.value.__cause__ is None
    assert "input_value" not in str(caught.value)
    assert not Path("output").exists()


def test_empty_inputs_keep_schema_and_do_not_create_output():
    frame = metadata_module.read_metadata_dataframe([])
    assert frame.empty
    assert frame.index.names == ["id", "bldg_config"]
    assert frame["id"].dtype == pd.StringDtype()
    assert data_module.read_all_data([], frame) == []
    assert not Path("output").exists()


@pytest.mark.parametrize("source", ["auto", "local", "web"])
@pytest.mark.parametrize("kind", ["metadata", "data"])
def test_corrupt_cache_requires_manual_repair(source, kind, metadata_fetch):
    path = Path("output/raw") / (
        "metadata.csv" if kind == "metadata" else "abcd.csv"
    )
    path.parent.mkdir(parents=True)
    path.write_text("wrong,columns\n1,2\n", encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(ValueError, match=r"Invalid cache.*Repair or remove"):
        if kind == "metadata":
            metadata_module.read_metadata("abcd-first", source=source)
        else:
            data_module.read_data("abcd-first", make_metadata(), source=source)
    assert path.read_bytes() == before
    metadata_fetch.assert_not_called()


@pytest.mark.parametrize("change", ["id", "duplicate", "notes", "columns"])
def test_invalid_metadata_contents_fail(metadata_fetch, change):
    metadata_module.read_metadata("abcd-first")
    path = Path("output/raw/metadata.csv")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    if change == "id":
        rows[1][0] = "xxxx"
    elif change == "duplicate":
        rows.append(rows[1])
    elif change == "notes":
        rows[1][-1] = '{"bldg_vol": 12}'
    else:
        rows[0][-1] = "unexpected"
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)
    with pytest.raises(ValueError, match="Invalid cache"):
        metadata_module.read_metadata("abcd-first", source="web")


def test_metadata_index_and_column_must_match():
    frame = make_metadata()
    frame.index = pd.Index(["xxxx"], name="id")
    with pytest.raises(pa.errors.SchemaError):
        metadata_module.TestMetadata.validate(frame)
    with pytest.raises(ValueError, match="Invalid metadata values"):
        make_metadata(id="xxxx")


@pytest.mark.parametrize("other_id", ["abcd-other", "ABCD-other"])
def test_prefix_collisions_preserve_files(
    metadata_fetch, measurement_fetch, other_id
):
    metadata = metadata_module.read_metadata("abcd-first")
    data_module.read_data("abcd-first", metadata)
    path = Path("output/raw/abcd.csv")
    before = path.read_bytes()
    metadata_fetch.reset_mock()
    measurement_fetch[0].reset_mock()
    with pytest.raises(ValueError, match="ID collision"):
        metadata_module.read_metadata_dataframe(
            ["abcd-first", other_id], source="web"
        )
    with pytest.raises(ValueError, match="ID collision"):
        data_module.read_all_data(["abcd-first", other_id], metadata)
    assert path.read_bytes() == before
    metadata_fetch.assert_not_called()
    measurement_fetch[0].assert_not_called()


@pytest.mark.parametrize("sheet_id", ["../bad", "a/b", "a\\b", "", "."])
def test_unsafe_ids_fail_without_io(sheet_id, metadata_fetch):
    with pytest.raises(_cache.PublicDataError) as caught:
        metadata_module.read_metadata(sheet_id)
    assert caught.value.__context__ is None
    assert caught.value.__cause__ is None
    assert "input_value" not in str(caught.value)
    metadata_fetch.assert_not_called()


def test_date_mismatch_needs_explicit_measurement_refresh(measurement_fetch):
    metadata = make_metadata()
    data_module.read_data("abcd-first", metadata)
    changed = make_metadata(test_date=date(2026, 11, 18))
    measurement_fetch[0].reset_mock()
    for source in ("auto", "local"):
        with pytest.raises(ValueError, match="dates.*source='web'"):
            data_module.read_data("abcd-first", changed, source=source)
    measurement_fetch[0].assert_not_called()
    updated = data_module.read_data("abcd-first", changed, source="web")
    assert updated["ts"].dt.date.eq(date(2026, 11, 18)).all()


def test_empty_measurement_csv_round_trip(monkeypatch, measurement_fetch):
    monkeypatch.setattr(
        data_module, "parse_data", lambda *_: data_module.data_dataframe([])
    )
    original = data_module.read_data("abcd-first", make_metadata())
    restored = data_module.read_data(
        "abcd-first", make_metadata(), source="local"
    )
    pd.testing.assert_frame_equal(original, restored)


def test_failed_metadata_batch_preserves_entire_cache(metadata_fetch):
    metadata_module.read_metadata("abcd-first")
    path = Path("output/raw/metadata.csv")
    before = path.read_bytes()
    metadata_fetch.side_effect = [
        make_metadata("efgh-second"),
        ValueError("bad"),
    ]
    with pytest.raises(ValueError, match="Could not read metadata"):
        metadata_module.read_metadata_dataframe(["efgh-second", "ijkl-third"])
    assert path.read_bytes() == before


def test_failed_measurement_refresh_preserves_cache(measurement_fetch):
    data_module.read_data("abcd-first", make_metadata())
    path = Path("output/raw/abcd.csv")
    before = path.read_bytes()
    measurement_fetch[0].side_effect = requests.Timeout("unavailable")
    with pytest.raises(ValueError, match="Could not import data"):
        data_module.read_data("abcd-first", make_metadata(), source="web")
    assert path.read_bytes() == before


def test_atomic_write_failure_preserves_cache(monkeypatch, metadata_fetch):
    metadata_module.read_metadata("abcd-first")
    path = Path("output/raw/metadata.csv")
    before = path.read_bytes()

    def fail_replace(*_):
        raise PermissionError("file is locked")

    monkeypatch.setattr(_cache.Path, "replace", fail_replace)
    with pytest.raises(ValueError, match="Could not write cache"):
        metadata_module.read_metadata("abcd-first", source="web")
    assert path.read_bytes() == before
    assert not list(path.parent.glob("*.tmp"))


def test_building_display_uses_metadata_id(monkeypatch):
    rendered = []
    monkeypatch.setattr(
        "itba_infiltration_calcs.display.metadata.display",
        rendered.append,
    )
    original = make_metadata()
    before = original.copy(deep=True)
    display_bldg_metadata(original)
    tabs = rendered[0]
    assert tabs.selector.labels == ("abcd",)
    table = tabs.stack.children[0]
    assert table.df.columns.tolist() == ["Title", "Value", "Note"]
    rows = table.df.set_index("Title")
    assert (
        rows.loc["Internal volume", "Value"]
        == original.loc[("abcd", pd.NA), "bldg_vol"]
    )
    assert (
        rows.loc["Internal volume", "Note"]
        == original.loc[("abcd", pd.NA), "notes"]["bldg_vol"]
    )
    pd.testing.assert_frame_equal(original, before)
    table.close()
    tabs.close()
