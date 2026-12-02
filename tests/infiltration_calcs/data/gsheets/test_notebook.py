"""Notebook runs must work offline and preserve only public inputs."""

import ast
import json
import re
import traceback
from datetime import date, datetime
from pathlib import Path
from unittest.mock import Mock

import ipywidgets as widgets
import pandas as pd
import pytest

from itba_infiltration_calcs.data.gsheets import data as data_module
from itba_infiltration_calcs.data.gsheets import metadata as metadata_module
from itba_infiltration_calcs.data.gsheets import notebook
from itba_infiltration_calcs.display.metadata import display_bldg_metadata

IDS = ["EFGH_private_source_123456789", "ABCD_private_source_987654321"]
SECRETS = [
    *IDS,
    "Private residence Alpha",
    "private_photo.jpg",
    "private photo text",
]


def assert_no_secrets(value):
    serialized = json.dumps(value, default=str, ensure_ascii=False)
    assert all(secret not in serialized for secret in SECRETS)


@pytest.fixture
def cached_inputs(monkeypatch):
    monkeypatch.delenv(notebook.SPREADSHEET_IDS_ENV, raising=False)
    metadata = metadata_module.metadata_dataframe(
        [
            {
                "spreadsheet_id": sheet_id,
                "bldg_name": SECRETS[2],
                "test_date": date(2026, 1, 1),
                "bldg_vol": 123.5,
                "bldg_config": "Reviewed scenario",
                "notes": {"bldg_vol": "Reviewed volume note"},
            }
            for sheet_id in IDS
        ]
    )
    data = data_module.data_dataframe(
        [
            {
                "ts": datetime(2026, 1, 1, 9),
                "target_pr": "20 Pa",
                "bldg_config": "Reviewed scenario",
                "dm32_pr_a": 20.0,
            }
        ]
    )
    monkeypatch.setattr(
        metadata_module, "_fetch_metadata", lambda _: metadata.iloc[[0]]
    )
    metadata_module._save_metadata_cache(
        Path("output/raw/metadata.csv"), metadata
    )
    for key in metadata["id"]:
        saved = data.copy()
        saved["ts"] = saved["ts"].map(lambda value: value.isoformat())
        data_module.write_csv_atomic(Path(f"output/raw/{key}.csv"), saved)
    return metadata, data


@pytest.mark.parametrize("source", ["auto", "local"])
def test_offline_discovery_and_serialized_displays(
    cached_inputs, monkeypatch, source
):
    expected_metadata, expected_data = cached_inputs
    ids, metadata, data = notebook.load_notebook_data(source=source)
    assert ids == ["EFGH", "ABCD"]
    pd.testing.assert_frame_equal(metadata, expected_metadata)
    for frame in data:
        pd.testing.assert_frame_equal(frame, expected_data, check_exact=True)
    assert_no_secrets(
        [metadata.to_dict("records"), [f.to_dict("records") for f in data]]
    )
    shown = []
    monkeypatch.setattr(
        "itba_infiltration_calcs.display.metadata.display", shown.append
    )
    display_bldg_metadata(metadata)
    tables = list(shown[0].stack.children)
    try:
        assert_no_secrets(
            widgets.Widget.get_manager_state(widgets=[*shown, *tables])
        )
    finally:
        for widget in [*tables, *shown]:
            widget.close()


def test_explicit_selection_preserves_order_and_duplicates(
    cached_inputs, monkeypatch
):
    monkeypatch.setenv(
        notebook.SPREADSHEET_IDS_ENV, json.dumps([IDS[1], IDS[0], IDS[1]])
    )
    ids, metadata, frames = notebook.load_notebook_data(source="local")
    assert ids == ["ABCD", "EFGH", "ABCD"]
    assert metadata.index.get_level_values("id").tolist() == ids
    assert len(frames) == 3 and frames[0] is not frames[2]


@pytest.mark.parametrize(
    "value",
    [
        "",
        "[]",
        '"private value"',
        '{"private": "value"}',
        "[123]",
        '["ABCD"]',
        '["private ID with spaces"]',
        '["abcd_private_first", "ABCD_private_second"]',
        '["EFGH_private_source_123456789",',
    ],
)
def test_invalid_environment_never_echoes_values(monkeypatch, value):
    monkeypatch.setenv(notebook.SPREADSHEET_IDS_ENV, value)
    with pytest.raises(ValueError) as caught:
        notebook.load_notebook_data()
    message = "".join(traceback.format_exception(caught.value))
    assert "Set ITBA_SPREADSHEET_IDS outside the notebook" in message
    assert "private" not in message.lower()
    assert caught.value.__context__ is None


def test_missing_cache_has_safe_instructions(monkeypatch):
    monkeypatch.delenv(notebook.SPREADSHEET_IDS_ENV, raising=False)
    with pytest.raises(ValueError, match="Missing local metadata"):
        notebook.load_notebook_data()


def test_web_requires_private_ids(cached_inputs):
    with pytest.raises(ValueError, match="full spreadsheet IDs"):
        notebook.load_notebook_data(source="web")


def test_reader_failure_does_not_expose_exception_chain(
    cached_inputs, monkeypatch
):
    monkeypatch.setenv(notebook.SPREADSHEET_IDS_ENV, json.dumps(IDS))
    monkeypatch.setattr(
        notebook,
        "read_metadata_dataframe",
        Mock(side_effect=ValueError(IDS[0])),
    )
    with pytest.raises(ValueError) as caught:
        notebook.load_notebook_data()
    assert_no_secrets("".join(traceback.format_exception(caught.value)))
    assert caught.value.__context__ is None


def test_saved_notebook_uses_private_loading_boundary():
    path = Path(__file__).resolve().parents[4] / "infiltration_calcs.ipynb"
    saved = json.loads(path.read_text(encoding="utf-8"))
    code = [
        "".join(cell["source"])
        for cell in saved["cells"]
        if cell["cell_type"] == "code"
    ]
    combined = "\n".join(code)
    assert "spreadsheet_ids, metadata, data = load_notebook_data(" in combined
    assert "read_metadata_dataframe" not in combined
    assert "read_all_data" not in combined
    assert "os.environ" not in combined
    assert "getenv(" not in combined
    for cell in code:
        if cell.startswith("# Automatically reload"):
            continue
        for node in ast.walk(ast.parse(cell)):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not re.fullmatch(r"[A-Za-z0-9_-]{40,}", node.value)
    assert set(saved["metadata"]) <= {"kernelspec", "language_info", "widgets"}
    assert_no_secrets(saved)
