"""Generated results preserve source values without becoming an input cache."""

import json
from datetime import date, time

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from itba_infiltration_calcs.export import (
    result_filename,
    save_dataframe,
    save_dataframes,
    save_figure,
    save_tables,
)


def test_csv_preserves_all_rows_precision_and_structured_values(tmp_path):
    frame = pd.DataFrame(
        {
            "ts": [pd.Timestamp("2026-11-17T09:42:01.123456789")],
            "notes": [{"temperature": "Estimado: °C"}],
            "values": [[1, 2]],
            "date": [date(2026, 11, 17)],
            "time": [time(9, 42, 1, 123456)],
            "text": ["NA" + "x" * 100],
            "missing": [None],
        },
        index=pd.Index([7], name="source_row"),
    )
    original = frame.copy(deep=True)
    path = save_dataframe(frame, "stage/results", output_dir=tmp_path)
    saved = pd.read_csv(path, keep_default_na=False)
    assert path == tmp_path / "processed/stage/results.csv"
    assert saved.source_row.tolist() == [7]
    assert saved.ts[0] == "2026-11-17T09:42:01.123456789"
    assert json.loads(saved.notes[0]) == frame.notes.iloc[0]
    assert json.loads(saved["values"][0]) == [1, 2]
    assert saved.date[0] == "2026-11-17"
    assert saved.time[0] == "09:42:01.123456"
    assert saved.text[0] == frame.text.iloc[0]
    assert saved.missing[0] == ""
    pd.testing.assert_frame_equal(frame, original)


def test_indices_are_meaningful_without_duplicate_columns(tmp_path):
    frame = pd.DataFrame(
        {
            "id": pd.array(["ABCD", "ABCD"], dtype="string"),
            "bldg_config": pd.array(["Open", None], dtype="string"),
            "value": [1, 2],
        }
    ).set_index(["id", "bldg_config"], drop=False)
    path = save_dataframe(frame, "metadata", output_dir=tmp_path)
    assert pd.read_csv(path).columns.tolist() == list(frame.columns)
    frame = pd.DataFrame({"index": [5, 6]}, index=[4, 4])
    saved = pd.read_csv(
        save_dataframe(frame, "duplicate_rows", output_dir=tmp_path)
    )
    assert saved.columns.tolist() == ["index_index", "index"]
    assert saved.index_index.tolist() == [4, 4]
    empty = pd.DataFrame(columns=["value"])
    assert (
        save_dataframe(empty, "empty", output_dir=tmp_path).read_text()
        == "value\n"
    )


def test_public_filenames_do_not_collide_or_repeat_building_tables(tmp_path):
    configs = [
        "Closet/open",
        "Closet:open",
        "closet open",
        None,
        "missing",
        "",
    ]
    names = [
        result_filename("ABCD-private-source", config) for config in configs
    ]
    assert len({name.casefold() for name in names}) == len(configs)
    assert all(
        name.startswith("ABCD__") and "private" not in name for name in names
    )
    assert names == [result_filename("ABCD", config) for config in configs]
    assert all(not any(c in name for c in '/\\:*?"<>|') for name in names)
    frame = pd.DataFrame({"bldg_config": configs})
    paths = save_dataframes(
        {"ABCD-private-source": frame}, "measurements", output_dir=tmp_path
    )
    assert paths == [tmp_path / "processed/measurements/ABCD.csv"]
    assert len(pd.read_csv(paths[0])) == len(configs)


@pytest.mark.parametrize(
    "frames",
    [
        {"ABCD-one": pd.DataFrame(), "ABCD-two": pd.DataFrame()},
        {"ABCD": pd.DataFrame(), "abcd": pd.DataFrame()},
    ],
)
def test_building_collisions_fail_before_writing(tmp_path, frames):
    with pytest.raises(ValueError, match="collide"):
        save_dataframes(frames, "measurements", output_dir=tmp_path)
    assert not (tmp_path / "processed").exists()


def test_table_collisions_and_path_escape_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="collide"):
        save_tables(
            {"a b": pd.DataFrame(), "a?b": pd.DataFrame()},
            "stage",
            output_dir=tmp_path,
        )
    for name in ("../escape", str(tmp_path / "absolute")):
        with pytest.raises(ValueError, match="relative"):
            save_dataframe(pd.DataFrame(), name, output_dir=tmp_path)


def test_regeneration_overwrites_results_retains_stale_and_preserves_raw(
    tmp_path,
):
    raw = tmp_path / "raw/input.csv"
    raw.parent.mkdir()
    raw.write_text("reviewed input")
    frame = pd.DataFrame({"value": [1, 2]})
    first, stale = save_dataframes(
        {"ABCD": frame, "EFGH": frame}, "stage", output_dir=tmp_path
    )
    unrelated = first.parent / "user.txt"
    unrelated.write_text("keep")
    first.write_text("corrupted")
    assert save_dataframes({"ABCD": frame}, "stage", output_dir=tmp_path) == [
        first
    ]
    pd.testing.assert_frame_equal(pd.read_csv(first), frame)
    first.unlink()
    save_dataframes({"ABCD": frame}, "stage", output_dir=tmp_path)
    assert first.is_file() and stale.is_file()
    assert unrelated.read_text() == "keep"
    assert raw.read_text() == "reviewed input"


def test_failed_csv_write_preserves_previous_result(tmp_path, monkeypatch):
    frame = pd.DataFrame({"value": [1]})
    path = save_dataframe(frame, "result", output_dir=tmp_path)
    before = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail)
    with pytest.raises(OSError, match="disk unavailable"):
        save_dataframe(frame, "result", output_dir=tmp_path)
    assert path.read_bytes() == before
    assert not list(path.parent.glob(".export-*"))


def test_figure_writer_uses_supplied_figure_and_keeps_it_open(
    tmp_path, monkeypatch
):
    fig, ax = plt.subplots()
    ax.plot([1, 2], [3, 4], label="Observed")
    ax.set(xlabel="Pressure (Pa)", ylabel="Flow", title="Result")
    ax.legend()
    calls = []
    original = fig.savefig

    def capture(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(fig, "savefig", capture)
    try:
        path = save_figure(fig, "pressure_flow/result", output_dir=tmp_path)
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert calls == [{"format": "png", "dpi": 200, "bbox_inches": "tight"}]
        assert plt.fignum_exists(fig.number)
    finally:
        plt.close(fig)


def test_failed_figure_write_propagates_and_preserves_file(
    tmp_path, monkeypatch
):
    fig, _ = plt.subplots()
    try:
        path = save_figure(fig, "result", output_dir=tmp_path)
        before = path.read_bytes()

        def fail(*args, **kwargs):
            raise OSError("image write failed")

        monkeypatch.setattr(fig, "savefig", fail)
        with pytest.raises(OSError, match="image write failed"):
            save_figure(fig, "result", output_dir=tmp_path)
        assert path.read_bytes() == before
        assert not list(path.parent.glob(".export-*"))
    finally:
        plt.close(fig)
