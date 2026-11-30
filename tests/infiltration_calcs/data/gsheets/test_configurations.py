"""Configuration names select geometry directly without a mapping table."""

import csv
import io
import json
from datetime import date, datetime
from unittest.mock import Mock

import pandas as pd
import pytest

from itba_infiltration_calcs.data.gsheets import data as data_module
from itba_infiltration_calcs.data.gsheets import metadata as metadata_module
from itba_infiltration_calcs.data.gsheets import notebook
from itba_infiltration_calcs.data.gsheets.data import data_dataframe, read_data
from itba_infiltration_calcs.data.gsheets.metadata import (
    GEOMETRY_FIELDS,
    METADATA_LABELS,
    _load_metadata_cache,
    _save_metadata_cache,
    metadata_dataframe,
    parse_metadata,
    resolve_configuration_metadata,
)


def sheet(
    mappings=(),
    labels=("Sunroom closed", "Sunroom opened"),
):
    rows = [["Building Geometry", labels[0], "", labels[1], ""]]
    for label, field in METADATA_LABELS.items():
        value = "100.123456789" if field in GEOMETRY_FIELDS else ""
        rows.append(
            [
                label,
                value,
                f"{field} closed note",
                "200.987654321" if field in GEOMETRY_FIELDS else "",
                f"{field} opened note",
            ]
        )
        if field == "bldg_floors":
            rows[-1][1] = rows[-1][3] = "2"
    if mappings:
        rows.extend([[""], ["Configuration", "Geometry"], *mappings])
    buffer = io.StringIO()
    csv.writer(buffer).writerows(rows)
    return buffer.getvalue()


def parse(text):
    return parse_metadata(text, text, "ABCD-source", date(2026, 1, 1))


def readings(configs):
    return data_dataframe(
        [
            {
                "ts": datetime(2026, 1, 1, 9, i),
                "bldg_config": config,
                "dm32_flow": 100.0,
            }
            for i, config in enumerate(configs)
        ]
    )


def test_geometry_precision_notes_and_exact_names_without_table():
    frame = parse(sheet())
    closed = frame.loc[("ABCD", "Sunroom closed")]
    opened = frame.loc[("ABCD", "Sunroom opened")]
    assert closed.bldg_vol == 100.123456789
    assert opened.bldg_vol == 200.987654321
    assert opened.geometry_label == "Sunroom opened"
    assert opened.geometry_count == 2
    assert closed.notes["bldg_vol"] == "bldg_vol closed note"
    assert opened.notes["bldg_vol"] == "bldg_vol opened note"
    assert frame.index.names == ["id", "bldg_config"]
    pd.testing.assert_frame_equal(
        resolve_configuration_metadata(
            frame, {"ABCD": readings(["Sunroom closed", "Sunroom opened"])}
        ),
        frame,
    )


@pytest.mark.parametrize(
    "labels,message",
    [
        (("Sunroom opened", "Sunroom opened"), "Duplicate geometry"),
        (("", "Sunroom opened"), "requires a label"),
    ],
)
def test_invalid_geometry_headers(labels, message):
    with pytest.raises(ValueError, match=message):
        parse(sheet(labels=labels))


def test_multiple_geometries_require_all_observed_configurations():
    frame = parse(sheet())
    with pytest.raises(ValueError, match="Closet closed") as caught:
        resolve_configuration_metadata(
            frame, {"ABCD": readings(["Closet closed"])}
        )
    assert (
        "available geometry names: 'Sunroom closed', 'Sunroom opened'"
        in str(caught.value)
    )


@pytest.mark.parametrize("config", ["Sunroom open", "sunroom opened"])
def test_configuration_names_are_exact_and_not_aliased(config):
    frame = parse(sheet())
    with pytest.raises(ValueError, match=config):
        resolve_configuration_metadata(frame, {"ABCD": readings([config])})


def test_legacy_mapping_table_does_not_override_exact_names():
    frame = parse(sheet((("Sunroom open", "Sunroom opened"),)))
    assert frame.bldg_config.tolist() == ["Sunroom closed", "Sunroom opened"]
    with pytest.raises(ValueError, match="Sunroom open"):
        resolve_configuration_metadata(
            frame, {"ABCD": readings(["Sunroom open"])}
        )


def test_names_match_after_surrounding_whitespace_is_trimmed():
    frame = parse(sheet(labels=(" Sunroom closed ", " Sunroom opened ")))
    result = resolve_configuration_metadata(
        frame, {"ABCD": readings([" Sunroom opened "])}
    )
    assert result.bldg_config.tolist() == ["Sunroom closed", "Sunroom opened"]


def test_additional_geometry_without_a_header_is_rejected():
    with pytest.raises(ValueError, match="requires a label"):
        parse(
            sheet().replace(
                "Building Geometry,Sunroom closed,,Sunroom opened,",
                "Building Geometry,,,Sunroom opened,",
            )
        )


def test_single_geometry_expands_for_envelope_only_changes():
    metadata = metadata_dataframe(
        [
            {
                "spreadsheet_id": "ABCD-source",
                "test_date": date(2026, 1, 1),
                "bldg_vol": 100.0,
                "notes": {},
            }
        ]
    )
    frame = resolve_configuration_metadata(
        metadata, {"ABCD": readings(["Closet closed", "Closet open"])}
    )
    assert frame.bldg_config.tolist() == ["Closet closed", "Closet open"]
    assert frame.bldg_vol.eq(100.0).all()
    assert frame.geometry_count.eq(1).all()


def test_baseline_and_pressure_only_diagnostics_need_no_geometry():
    frame = parse(sheet())
    data = data_dataframe(
        [
            {
                "ts": datetime(2026, 1, 1, 9),
                "bldg_config": "Baseline",
                "dm32_pr_a": 0.2,
            },
            {"ts": datetime(2026, 1, 1, 9, 1), "dm32_pr_a": -1.5},
        ]
    )
    pd.testing.assert_frame_equal(
        resolve_configuration_metadata(frame, {"ABCD": data}), frame
    )
    with pytest.raises(ValueError, match="missing"):
        resolve_configuration_metadata(frame, {"ABCD": readings([None])})


def test_cache_round_trip_and_read_data_use_shared_date(tmp_path):
    frame = parse(sheet())
    path = tmp_path / "raw" / "metadata.csv"
    _save_metadata_cache(path, frame)
    pd.testing.assert_frame_equal(
        _load_metadata_cache(path), frame, check_exact=True
    )
    data = readings(["Sunroom closed", "Sunroom opened"])
    saved = data.copy()
    saved["ts"] = saved["ts"].map(lambda value: value.isoformat())
    saved.to_csv(path.with_name("ABCD.csv"), index=False)
    pd.testing.assert_frame_equal(
        read_data("ABCD", frame, source="local", output_dir=tmp_path), data
    )


def test_shared_geometry_cannot_have_conflicting_dimensions():
    records = parse(sheet()).to_dict("records")
    records[1]["geometry_label"] = "Sunroom closed"
    with pytest.raises(ValueError):
        metadata_dataframe(records)


def test_configuration_test_conditions_must_agree():
    records = parse(sheet()).to_dict("records")
    records[1]["test_date"] = date(2026, 1, 2)
    with pytest.raises(ValueError):
        metadata_dataframe(records)


def test_old_cached_aliases_are_rejected_without_repair(tmp_path):
    frame = parse(sheet())
    records = frame.to_dict("records")
    records[1]["bldg_config"] = "Sunroom open"
    alias = metadata_dataframe(records)
    with pytest.raises(
        ValueError, match="does not exactly match geometry name"
    ):
        resolve_configuration_metadata(
            alias, {"ABCD": readings(["Sunroom open"])}
        )
    path = tmp_path / "raw" / "metadata.csv"
    _save_metadata_cache(path, frame)
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    rows[2][rows[0].index("bldg_config")] = "Sunroom open"
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)
    before = path.read_bytes()
    with pytest.raises(
        ValueError, match="does not exactly match geometry name"
    ):
        _load_metadata_cache(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("scenario", ["Sunroom opened", "Sunroom open"])
def test_fresh_import_uses_header_names_without_a_table(
    monkeypatch, tmp_path, scenario
):
    monkeypatch.setenv(
        notebook.SPREADSHEET_IDS_ENV, json.dumps(["ABCD-source"])
    )
    monkeypatch.setattr(
        metadata_module, "_fetch_metadata", lambda _: parse(sheet())
    )
    monkeypatch.setattr(
        data_module.requests, "get", Mock(return_value=Mock(content=b"xlsx"))
    )
    monkeypatch.setattr(
        data_module, "parse_data", lambda *_: readings([scenario])
    )
    if scenario == "Sunroom open":
        with pytest.raises(
            ValueError,
            match="no geometry name matches configuration 'Sunroom open'",
        ):
            notebook.load_notebook_data(output_dir=tmp_path, source="web")
        assert not (tmp_path / "raw" / "ABCD.csv").exists()
    else:
        ids, metadata, measurements = notebook.load_notebook_data(
            output_dir=tmp_path, source="web"
        )
        assert ids == ["ABCD"]
        assert metadata.bldg_config.tolist() == [
            "Sunroom closed",
            "Sunroom opened",
        ]
        assert metadata.bldg_config.equals(
            metadata.geometry_label.rename("bldg_config")
        )
        assert measurements[0].bldg_config.tolist() == ["Sunroom opened"]
        restored = notebook.load_notebook_data(
            output_dir=tmp_path, source="local"
        )
        pd.testing.assert_frame_equal(restored[1], metadata)
