"""Migrate legacy CSV caches to the public data format."""

import argparse
import csv
import json
from datetime import date, time
from pathlib import Path
from typing import Any

import pandas as pd

from ._cache import (
    PublicDataError,
    raw_directory,
    read_csv_records,
    safe_errors,
    validate_spreadsheet_ids,
    write_csv_atomic,
)
from .data import DATA_SCHEMA, data_dataframe, has_analysis_data
from .metadata import (
    METADATA_SCHEMA,
    _save_metadata_cache,
    metadata_dataframe,
    resolve_configuration_metadata,
)


@safe_errors("Could not migrate cache; original files may require repair")
def sanitize_cache(output_dir: str | Path = "output") -> None:
    """Validate all files, then atomically replace each with sanitized contents.

    Extra legacy metadata columns are discarded. No private backup or temporary
    CSV is created. Repeating migration preserves sanitized CSV contents.
    """
    root = raw_directory(output_dir)
    with (root / "metadata.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        columns = list(reader.fieldnames or [])
        required = set(METADATA_SCHEMA.columns) - {
            "bldg_config",
            "geometry_label",
            "geometry_count",
        }
        if not required.issubset(columns) or len(columns) != len(set(columns)):
            raise PublicDataError("Missing metadata columns in legacy cache")
    records: list[dict[str, Any]] = list(
        read_csv_records(root / "metadata.csv", columns)
    )
    validate_spreadsheet_ids(row["spreadsheet_id"] for row in records)
    for row in records:
        if row["id"] != row["spreadsheet_id"][:4]:
            raise PublicDataError("Legacy cache has mismatched identifiers")
        row["test_date"] = date.fromisoformat(row["test_date"])
        for field in ("test_start_time", "test_end_time"):
            row[field] = time.fromisoformat(row[field]) if row[field] else None
        row["notes"] = json.loads(row["notes"])
        for field in METADATA_SCHEMA.columns:
            if row.get(field) == "":
                row[field] = None
    metadata = metadata_dataframe(records)
    if metadata[["id", "bldg_config"]].duplicated().any():
        raise PublicDataError("Duplicate identifiers in legacy cache")
    frames = {}
    expected = {"metadata.csv", *(f"{key}.csv" for key in metadata["id"])}
    if any(path.name not in expected for path in root.glob("*.csv")):
        raise PublicDataError(
            "Unexpected CSV files; review the cache directory"
        )
    for key in metadata["id"].drop_duplicates():
        path = root / f"{key}.csv"
        rows = []
        for row in read_csv_records(path, list(DATA_SCHEMA.columns)):
            if not has_analysis_data(row):
                continue
            record: dict[str, Any] = dict(row)
            record["ts"] = pd.Timestamp(row["ts"])
            for field in DATA_SCHEMA.columns:
                if record[field] == "":
                    record[field] = None
            rows.append(record)
        frame = data_dataframe(rows)
        test_date = metadata.loc[metadata["id"].eq(key), "test_date"].iloc[0]
        if not frame["ts"].dt.date.eq(test_date).all():
            raise PublicDataError("Measurement dates do not match metadata")
        frames[path] = frame
    metadata = resolve_configuration_metadata(
        metadata, {path.stem: frame for path, frame in frames.items()}
    )
    # Validate every file before the first replacement.
    for path, frame in frames.items():
        frame["ts"] = frame["ts"].map(lambda value: value.isoformat())
        write_csv_atomic(path, frame)
    _save_metadata_cache(root / "metadata.csv", metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    try:
        sanitize_cache(args.output_dir)
    except (ValueError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")
    print("Sanitized CSV cache.")


if __name__ == "__main__":
    main()
