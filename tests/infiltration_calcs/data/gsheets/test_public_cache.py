"""Check the public persistence boundary, migration, and shipped dataset."""

import io
import json
import traceback
import warnings
from datetime import date, time
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from openpyxl import Workbook

from itba_infiltration_calcs import colab
from itba_infiltration_calcs.data.gsheets import data, metadata, notebook
from itba_infiltration_calcs.data.gsheets._cache import write_csv_atomic
from itba_infiltration_calcs.data.gsheets.sanitize_cache import sanitize_cache

FIELDS = list(data.DATA_SCHEMA.columns)


def make_xlsx(rows):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "data"
    sheet.append([*data.DATA_LABELS, "sensor photo", "note"])
    for row in rows:
        sheet.append(row)
    output = io.BytesIO()
    workbook.save(output)
    workbook.close()
    return output.getvalue()


PRIVATE_ID = "ABCD_example_private_source"
PRIVATE_NAME = "Example private residence"
PRIVATE_PHOTO = "example-private-photo.jpg"


def assert_private_values_absent(value):
    text = str(value)
    for secret in (PRIVATE_ID, PRIVATE_NAME, PRIVATE_PHOTO):
        assert secret not in text


def legacy_cache():
    """Write legacy records without going through the sanitizing constructors."""
    frame = metadata.metadata_dataframe(
        [
            {
                "spreadsheet_id": PRIVATE_ID,
                "bldg_name": PRIVATE_NAME,
                "test_date": date(2026, 1, 1),
                "bldg_vol": 123.45678901234567,
                "notes": {"bldg_vol": 'Reviewed ñ, "note"\nline two'},
            }
        ]
    )
    frame["spreadsheet_id"] = PRIVATE_ID
    frame["bldg_name"] = PRIVATE_NAME
    frame["obsolete_private_column"] = PRIVATE_NAME
    frame["test_date"] = "2026-01-01"
    frame["notes"] = frame["notes"].map(json.dumps)
    write_csv_atomic(Path("output/raw/metadata.csv"), frame)
    records = [
        {
            "ts": "2026-01-01T09:00:00",
            "dm32_pr_a": 0.0,
            "target_pr": "0 Pa baseline",
        },
        {
            "ts": "2026-01-01T09:01:00",
        },
        {
            "ts": "2026-01-01T09:02:00",
            "dm32_pr_a": -20.123456789012345,
            "target_pr": "20 Pa",
            "bldg_config": "Reviewed scenario",
        },
    ]
    write_csv_atomic(
        Path("output/raw/ABCD.csv"), pd.DataFrame(records, columns=FIELDS)
    )


def test_migration_removes_private_fields_and_empty_readings():
    legacy_cache()
    with pytest.raises(ValueError, match="sanitize_cache"):
        metadata.read_metadata(PRIVATE_ID, source="local")
    sanitize_cache()
    ids, info, frames = notebook.load_notebook_data(source="local")
    assert ids == ["ABCD"]
    assert (
        info.loc[("ABCD", "Reviewed scenario"), "bldg_name"] == "Building ABCD"
    )
    assert info.loc[("ABCD", "Reviewed scenario"), "notes"] == {
        "bldg_vol": 'Reviewed ñ, "note"\nline two'
    }
    assert (
        info.loc[("ABCD", "Reviewed scenario"), "bldg_vol"]
        == 123.45678901234567
    )
    assert frames[0]["target_pr"].tolist() == ["0 Pa baseline", "20 Pa"]
    assert frames[0]["dm32_pr_a"].tolist() == [0.0, -20.123456789012345]
    before = {path: path.read_bytes() for path in Path("output/raw").iterdir()}
    assert all(path.suffix == ".csv" for path in before)
    for contents in before.values():
        assert_private_values_absent(contents)
    sanitize_cache()
    assert all(
        path.read_bytes() == contents for path, contents in before.items()
    )


def test_invalid_migration_preserves_all_files():
    legacy_cache()
    path = Path("output/raw/ABCD.csv")
    path.write_text("invalid,columns\n", encoding="utf-8")
    before = {p: p.read_bytes() for p in path.parent.iterdir()}
    with pytest.raises(ValueError):
        sanitize_cache()
    assert all(p.read_bytes() == contents for p, contents in before.items())


@pytest.mark.parametrize(
    "field,value",
    [
        ("dm32_pr_a", 0),
        ("dm32_flow", 0),
        ("testo_pr_a", 0),
        ("testo_pr_b", 0),
        ("target_pr", "0 Pa baseline"),
        ("bldg_config", "Reviewed scenario"),
        ("fan_range_real", "Open"),
        ("fan_range_dm32", "A"),
    ],
)
def test_import_filters_photo_rows_and_keeps_analysis_data(field, value):
    description = [None] * len(FIELDS) + [None, PRIVATE_NAME]
    photograph = description.copy()
    photograph[0] = time(9)
    photograph[-2] = PRIVATE_PHOTO
    whitespace = [" \n "] * (len(FIELDS) + 2)
    retained = photograph.copy()
    retained[FIELDS.index(field)] = value
    frame = data.parse_data(
        make_xlsx([description, photograph, whitespace, retained]),
        date(2026, 1, 1),
    )
    assert len(frame) == 1
    assert frame.loc[0, field] == value
    assert list(frame.columns) == FIELDS
    assert_private_values_absent(frame.to_dict("records"))


def test_retained_row_still_requires_valid_timestamp():
    row = [None] * len(FIELDS) + [PRIVATE_PHOTO, PRIVATE_NAME]
    row[FIELDS.index("dm32_pr_a")] = 0
    with pytest.raises(ValueError, match="Invalid Time"):
        data.parse_data(make_xlsx([row]), date(2026, 1, 1))


def test_import_sanitizes_before_writing_even_temporary_files(monkeypatch):
    frame = metadata.metadata_dataframe(
        [
            {
                "spreadsheet_id": PRIVATE_ID,
                "bldg_name": PRIVATE_NAME,
                "test_date": date(2026, 1, 1),
                "notes": {"bldg_vol": "Public note"},
            }
        ]
    )
    monkeypatch.setattr(metadata, "_fetch_metadata", lambda _: frame)
    captured = []
    original = pd.DataFrame.to_csv

    def capture(frame, *args, **kwargs):
        captured.append(frame.to_dict("records"))
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", capture)
    metadata.read_metadata(PRIVATE_ID)
    row = [None] * len(FIELDS) + [PRIVATE_PHOTO, PRIVATE_NAME]
    row[0] = time(9)
    row[FIELDS.index("dm32_pr_a")] = 0
    monkeypatch.setattr(
        data.requests, "get", Mock(return_value=Mock(content=make_xlsx([row])))
    )
    data.read_data(PRIVATE_ID, frame)
    assert len(captured) == 2
    assert_private_values_absent(captured)


def test_request_warnings_and_exception_chains_are_private(monkeypatch):
    def fail(*args, **kwargs):
        warnings.warn(PRIVATE_ID + PRIVATE_NAME, stacklevel=1)
        raise RuntimeError(PRIVATE_ID + PRIVATE_NAME)

    monkeypatch.setattr(metadata, "_fetch_metadata", fail)
    with (
        warnings.catch_warnings(record=True) as caught,
        pytest.raises(ValueError) as error,
    ):
        metadata.read_metadata(PRIVATE_ID)
    assert caught == []
    assert_private_values_absent(
        "".join(traceback.format_exception(error.value))
    )
    assert error.value.__context__ is None and error.value.__cause__ is None


def test_committed_dataset_is_offline_and_public(monkeypatch):
    monkeypatch.delenv(notebook.SPREADSHEET_IDS_ENV, raising=False)
    root = Path(__file__).resolve().parents[4] / "output"
    ids, info, frames = notebook.load_notebook_data(
        output_dir=root, source="local"
    )
    assert ids
    assert len(frames) == len(ids)
    assert all(len(frame) for frame in frames)
    assert info["spreadsheet_id"].drop_duplicates().tolist() == ids
    assert info["bldg_name"].tolist() == [
        f"Building {key}" for key in info["id"]
    ]
    assert info.loc[("1eUT", "Sunroom closed"), "bldg_vol"] == 315.45
    opened = info.loc[("1eUT", "Sunroom opened")]
    assert opened.geometry_label == "Sunroom opened"
    assert (opened.bldg_vol, opened.bldg_floor_area, opened.bldg_env_area) == (
        317.05,
        119.64,
        172.75,
    )
    assert info.loc[info["id"].eq("13Be"), "geometry_label"].nunique() == 1
    assert all(list(frame.columns) == FIELDS for frame in frames)
    assert all(
        frame.apply(data.has_analysis_data, axis=1).all() for frame in frames
    )
    assert {p.name for p in (root / "raw").iterdir()} == {
        "metadata.csv",
        *(f"{key}.csv" for key in ids),
    }


def test_package_seed_never_overwrites_local_files():
    colab.seed_public_cache("seeded")
    path = next(
        p for p in Path("seeded/raw").glob("*.csv") if p.name != "metadata.csv"
    )
    path.write_text("existing user file", encoding="utf-8")
    colab.seed_public_cache("seeded")
    assert path.read_text(encoding="utf-8") == "existing user file"
    assert Path("seeded/raw/metadata.csv").exists()


def test_package_resources_need_not_be_named_raw(monkeypatch):
    colab.seed_public_cache("bundled")
    Path("bundled/raw").rename("bundled/_public_cache")
    monkeypatch.setattr(colab, "files", lambda _: Path("bundled"))
    colab.seed_public_cache("destination")
    assert Path("destination/raw/metadata.csv").exists()
    assert len(list(Path("destination/raw").glob("*.csv"))) > 1
