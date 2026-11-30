"""Retrieve and parse metadata from blower-door test spreadsheets."""

import csv
import io
import json
import warnings
from collections.abc import Iterable, Mapping
from datetime import date, datetime, time
from os import PathLike
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.pandas as pa
import requests
from pandera.typing import DataFrame, Series

from .._labels import is_baseline_label
from ._cache import (
    PublicDataError,
    Source,
    cache_error,
    raw_directory,
    read_csv_records,
    safe_errors,
    validate_source,
    validate_spreadsheet_ids,
    write_csv_atomic,
)
from ._utils import parse_sheet_date


class TestMetadata(pa.DataFrameModel):
    """One row per building configuration, with shared test conditions.

    Field metadata stores each source spreadsheet label under ``sheet_label``.
    Fields populated outside the metadata worksheet do not have a sheet label.
    """

    id: Series[pd.StringDtype]
    spreadsheet_id: Series[pd.StringDtype]
    bldg_name: Series[pd.StringDtype] = pa.Field(
        title="Building name", metadata={"sheet_label": "House"}
    )
    bldg_config: Series[pd.StringDtype] = pa.Field(
        nullable=True, title="Building configuration"
    )
    geometry_label: Series[pd.StringDtype] = pa.Field(
        title="Geometry label", str_length={"min_value": 1}
    )
    geometry_count: Series[int] = pa.Field(
        ge=1, description="Number of geometry sets defined in the source sheet"
    )
    bldg_vol: Series[float] = pa.Field(
        title="Internal volume",
        description="Internal volume of the building (ISO 9972-15 §6.1.1)",
        nullable=True,
        metadata={
            "sheet_label": "Volume (m3)",
            "symbol": "$V$",
            "unit": "$m^3$",
        },
    )
    bldg_env_area: Series[float] = pa.Field(
        title="Envelope area",
        description="Envelope area of the building (ISO 9972-15 §6.1.2)",
        nullable=True,
        metadata={
            "sheet_label": "envelope area (m2)",
            "symbol": "$A_E$",
            "unit": "$m^2$",
        },
    )
    bldg_floor_area: Series[float] = pa.Field(
        title="Net floor area",
        description="Net floor area of the building (ISO 9972-15 §6.1.3)",
        nullable=True,
        metadata={
            "sheet_label": "net floor area (m2)",
            "symbol": "$A_F$",
            "unit": "$m^2$",
        },
    )
    bldg_height: Series[float] = pa.Field(
        title="Building height",
        description="Height of building (ISO 9972-15 §5.1.1 NOTE 2)",
        nullable=True,
        metadata={"sheet_label": "total height (m)", "unit": "m"},
    )
    bldg_floors: Series[pd.Int64Dtype] = pa.Field(
        title="Number of floors",
        description="Number of floors in conditioned space",
        nullable=True,
        metadata={"sheet_label": "number of floors"},
    )
    test_date: Series[object] = pa.Field(metadata={"sheet_label": "Date"})
    test_start_time: Series[object] = pa.Field(
        nullable=True, metadata={"sheet_label": "Start Time"}
    )
    test_start_int_temp: Series[float] = pa.Field(
        nullable=True,
        metadata={
            "sheet_label": "Start Indoor Temp (C)",
            "unit": "°C",
            "symbol": r"$\theta$",
        },
    )
    test_start_int_rh: Series[float] = pa.Field(
        nullable=True,
        metadata={
            "sheet_label": "Start Indoor RH (%)",
            "unit": "%",
            "symbol": r"$\phi$",
        },
    )
    test_start_ext_temp: Series[float] = pa.Field(
        nullable=True,
        metadata={
            "sheet_label": "Start Outdoor Temp (C)",
            "unit": "°C",
            "symbol": r"$\theta$",
        },
    )
    test_start_ext_rh: Series[float] = pa.Field(
        nullable=True,
        metadata={
            "sheet_label": "Start Outdoor RH (%)",
            "unit": "%",
            "symbol": r"$\phi$",
        },
    )
    test_start_ext_wind_speed: Series[float] = pa.Field(
        nullable=True, metadata={"sheet_label": "Start Outdoor wind (m/s)"}
    )
    test_start_air_pressure: Series[float] = pa.Field(
        nullable=True,
        metadata={
            "sheet_label": "Start air pressure (Pa)",
            "unit": "Pa",
            "symbol": "$p_{bar}$",
        },
    )
    test_end_time: Series[object] = pa.Field(
        nullable=True, metadata={"sheet_label": "End Time"}
    )
    test_end_int_temp: Series[float] = pa.Field(
        nullable=True,
        metadata={
            "sheet_label": "End Indoor Temp (C)",
            "unit": "°C",
            "symbol": r"$\theta$",
        },
    )
    test_end_int_rh: Series[float] = pa.Field(
        nullable=True,
        metadata={
            "sheet_label": "End Indoor RH (%)",
            "unit": "%",
            "symbol": r"$\phi$",
        },
    )
    test_end_ext_temp: Series[float] = pa.Field(
        nullable=True,
        metadata={
            "sheet_label": "End Outdoor Temp (C)",
            "unit": "°C",
            "symbol": r"$\theta$",
        },
    )
    test_end_ext_rh: Series[float] = pa.Field(
        nullable=True,
        metadata={
            "sheet_label": "End Outdoor RH (%)",
            "unit": "%",
            "symbol": r"$\phi$",
        },
    )
    test_end_ext_wind_speed: Series[float] = pa.Field(
        nullable=True, metadata={"sheet_label": "End Outdoor wind (m/s)"}
    )
    test_end_air_pressure: Series[float] = pa.Field(
        nullable=True,
        metadata={
            "sheet_label": "End air pressure (Pa)",
            "unit": "Pa",
            "symbol": "$p_{bar}$",
        },
    )
    notes: Series[object]

    @pa.dataframe_check
    @classmethod
    def valid_identifiers(cls, frame: DataFrame["TestMetadata"]) -> bool:
        """Require matching ID columns/index and unambiguous prefixes."""
        validate_spreadsheet_ids(frame["spreadsheet_id"])
        return bool(
            frame["id"].equals(frame["spreadsheet_id"])
            and frame["spreadsheet_id"].str.len().eq(4).all()
            and frame["bldg_name"].eq("Building " + frame["id"]).all()
            and frame.index.equals(
                pd.MultiIndex.from_frame(frame[["id", "bldg_config"]])
            )
        )

    @pa.dataframe_check
    @classmethod
    def shared_test_conditions(cls, frame: pd.DataFrame) -> bool:
        """Configurations within a building share test inputs and geometry count."""
        fields = [c for c in frame if c.startswith("test_")]
        shared = bool(
            frame.groupby(frame["id"], sort=False)[[*fields, "geometry_count"]]
            .nunique(dropna=False)
            .le(1)
            .all()
            .all()
        )
        geometry = (
            frame.groupby([frame["id"], frame["geometry_label"]], sort=False)[
                list(GEOMETRY_FIELDS)
            ]
            .nunique(dropna=False)
            .le(1)
            .all()
            .all()
        )
        counts = frame.groupby(frame["id"], sort=False).agg(
            defined=("geometry_label", "nunique"),
            declared=("geometry_count", "first"),
        )
        return (
            shared
            and bool(geometry)
            and bool(counts["defined"].le(counts["declared"]).all())
        )

    @pa.check("test_date", element_wise=True)
    @classmethod
    def valid_date(cls, value: object) -> bool:
        """Check dates remain Python date objects."""
        return isinstance(value, date)

    @pa.check("test_start_time", "test_end_time", element_wise=True)
    @classmethod
    def valid_time(cls, value: object) -> bool:
        """Check non-null time values remain Python time objects."""
        return isinstance(value, time)

    @pa.check("notes", element_wise=True)
    @classmethod
    def valid_notes(cls, value: object) -> bool:
        """Check notes map field names to text."""
        return isinstance(value, dict) and all(
            isinstance(key, str) and isinstance(note, str)
            for key, note in value.items()
        )

    class Config:
        """Require exactly the declared columns."""

        strict = True


METADATA_SCHEMA = TestMetadata.to_schema()
"""Pandera schema for a dataframe with one metadata record per row."""

METADATA_LABELS = {
    column.metadata["sheet_label"]: field
    for field, column in METADATA_SCHEMA.columns.items()
    if column.metadata and "sheet_label" in column.metadata
}
"""Map spreadsheet labels to field names, derived from model field metadata."""

_TEXT_FIELDS = {
    "id",
    "spreadsheet_id",
    "bldg_name",
    "bldg_config",
    "geometry_label",
}
_TIME_FIELDS = {"test_start_time", "test_end_time"}
_FLOAT_FIELDS = (
    set(METADATA_LABELS.values())
    - _TEXT_FIELDS
    - _TIME_FIELDS
    - {
        "test_date",
        "bldg_floors",
    }
)
GEOMETRY_FIELDS = (
    "bldg_vol",
    "bldg_floor_area",
    "bldg_env_area",
    "bldg_height",
    "bldg_floors",
)


def configuration_rows(data: pd.DataFrame) -> pd.DataFrame:
    """Exclude baseline readings and unlabelled pressure-only diagnostics."""
    baseline = data["target_pr"].map(is_baseline_label)
    shared = data["bldg_config"].eq("Baseline").fillna(False)
    flow_fields = [
        c for c in ("dm32_flow", "testo_pr_b", "flow_cfm") if c in data
    ]
    has_flow = data[flow_fields].notna().any(axis=1)
    labelled = data["target_pr"].notna()
    return data.loc[
        ~baseline
        & ~shared
        & (data["bldg_config"].notna() | has_flow | labelled)
    ]


def _validate_geometry_names(metadata: DataFrame[TestMetadata]) -> None:
    """Reject cached aliases when a source defines multiple geometries."""
    invalid = metadata["geometry_count"].gt(1) & ~metadata["bldg_config"].eq(
        metadata["geometry_label"]
    ).fillna(False)
    if invalid.any():
        row = metadata.loc[invalid].iloc[0]
        config = (
            row["bldg_config"] if pd.notna(row["bldg_config"]) else "(missing)"
        )
        raise PublicDataError(
            f"Building {row['id']}: configuration {config!r} does not exactly "
            f"match geometry name {row['geometry_label']!r}; refresh metadata "
            "from Sheets after making the Scenario and geometry header names agree"
        )


def resolve_configuration_metadata(
    metadata: DataFrame[TestMetadata], measurements: Mapping[str, pd.DataFrame]
) -> DataFrame[TestMetadata]:
    """Expand a single geometry, or match configuration names to geometry names."""
    TestMetadata.validate(metadata)
    _validate_geometry_names(metadata)
    records: list[dict[str, Any]] = []
    for key, group in metadata.groupby(metadata["id"], sort=False):
        if group[["id", "bldg_config"]].duplicated().any():
            raise PublicDataError(
                f"Duplicate configuration metadata for {key}"
            )
        data = measurements.get(str(key))
        observed = (
            configuration_rows(data)["bldg_config"].drop_duplicates().tolist()
            if data is not None
            else []
        )
        single = int(group.iloc[0]["geometry_count"]) == 1
        source_rows = group.to_dict("records")
        # A null configuration with one geometry is an unresolved source template.
        rows = (
            []
            if single
            and len(group) == 1
            and group["bldg_config"].isna().all()
            and observed
            else list(source_rows)
        )
        for config in observed:
            matches = group.loc[
                (
                    group["bldg_config"].isna()
                    if pd.isna(config)
                    else group["bldg_config"].eq(config).fillna(False)
                )
            ]
            if not matches.empty and rows:
                continue
            if not single:
                label = "(missing)" if pd.isna(config) else str(config)
                available = ", ".join(
                    repr(name)
                    for name in group["geometry_label"].drop_duplicates()
                )
                raise PublicDataError(
                    f"Building {key}: no geometry name matches configuration "
                    f"{label!r}; available geometry names: {available}. "
                    "Scenario and geometry header names must match exactly"
                )
            rows.append({**source_rows[0], "bldg_config": config})
        records.extend(rows or source_rows)
    return metadata_dataframe(records)


@safe_errors("Invalid metadata values; private details omitted")
def metadata_dataframe(
    metadata_items: Iterable[Mapping[str, Any]],
) -> DataFrame[TestMetadata]:
    """Create a validated dataframe from spreadsheet metadata records.

    Private identifiers and names are replaced; trusted notes are preserved.
    Missing numeric values are pandas nulls. ``id`` is derived from the first four
    characters of ``spreadsheet_id``. The index is ``(id, bldg_config)``;
    both fields remain columns. A null configuration is a single-geometry
    template until measurement scenarios are available to the notebook loader.
    Empty input yields an empty validated frame with the same index and schema.
    """
    frame = pd.DataFrame.from_records(
        list(metadata_items), columns=list(METADATA_SCHEMA.columns)
    )
    frame["spreadsheet_id"] = frame["spreadsheet_id"].astype("string")
    validate_spreadsheet_ids(frame["spreadsheet_id"])
    derived_ids = frame["spreadsheet_id"].str[:4]
    if (frame["id"].notna() & frame["id"].ne(derived_ids)).any():
        raise ValueError("Metadata id must equal spreadsheet_id[:4]")
    frame["id"] = derived_ids
    frame["spreadsheet_id"] = derived_ids
    frame["bldg_name"] = "Building " + derived_ids
    frame["bldg_config"] = (
        frame["bldg_config"].astype("string").str.strip().replace("", pd.NA)
    )
    frame["geometry_label"] = (
        frame["geometry_label"].astype("string").fillna("default").str.strip()
    )
    counts = pd.to_numeric(frame["geometry_count"], errors="raise").fillna(1)
    if not counts.mod(1).eq(0).all():
        raise ValueError("Geometry counts must be integers")
    frame["geometry_count"] = counts
    for field in _FLOAT_FIELDS | {"bldg_floors"}:
        frame[field] = pd.to_numeric(frame[field], errors="raise")
    for field in _TIME_FIELDS | {"test_date", "notes"}:
        frame[field] = frame[field].astype(object)
        frame[field] = frame[field].where(frame[field].notna(), None)
    try:
        frame = frame.astype(
            {
                **{field: "string" for field in _TEXT_FIELDS},
                **{field: "float64" for field in _FLOAT_FIELDS},
                "bldg_floors": "Int64",
                "geometry_count": "int64",
            }
        )
    except TypeError as exc:
        raise ValueError(f"Invalid metadata value: {exc}") from exc
    return TestMetadata.validate(
        frame.set_index(["id", "bldg_config"], drop=False)
    )


@safe_errors("Could not parse metadata; private details omitted")
def parse_metadata(
    csv_text: str,
    numeric_csv_text: str,
    spreadsheet_id: str,
    test_date: date,
) -> DataFrame[TestMetadata]:
    """Parse displayed and full-precision CSV data into validated metadata.

    The displayed CSV provides labels, notes, text values, and fallback values;
    the numeric CSV supplies full-precision numeric values when available.

    Args:
        csv_text: CSV export of the spreadsheet's metadata range.
        numeric_csv_text: CSV export containing underlying numeric values.
        spreadsheet_id: Identifier of the source Google spreadsheet.
        test_date: Parsed date value from the spreadsheet's date cell.

    Returns:
        One configuration row per named geometry when multiple sets exist,
        or a single-geometry template expanded when measurements are loaded.

    Raises:
        ValueError: If required rows are missing, labels are duplicated,
            a time is invalid, or validation fails.
    """
    displayed = list(csv.reader(io.StringIO(csv_text)))
    numeric = list(csv.reader(io.StringIO(numeric_csv_text)))
    values: dict[str, Any] = {}
    notes: dict[str, str] = {}
    labelled_rows = {}
    for row in displayed:
        if not row or row[0].strip() not in METADATA_LABELS:
            continue
        field = METADATA_LABELS[row[0].strip()]
        labelled_rows[field] = row
        if field in values:
            raise ValueError(f"Duplicate metadata label: {row[0]}")
        value = row[1].strip() if len(row) > 1 else ""
        values[field] = None if value in ("", "-") else value
        if len(row) > 2 and row[2].strip():
            notes[field] = row[2].strip()

    required_labels = set(METADATA_LABELS.values())
    missing = required_labels - values.keys()
    if missing:
        raise ValueError(
            f"Missing metadata rows: {', '.join(sorted(missing))}"
        )
    values["bldg_name"] = f"Building {spreadsheet_id[:4]}"

    text_fields = {
        "test_date",
        "bldg_name",
        "test_start_time",
        "test_end_time",
    }
    numeric_values = {}
    numeric_rows = {}
    for row in numeric:
        if row and row[0].strip() in METADATA_LABELS:
            field = METADATA_LABELS[row[0].strip()]
            numeric_rows[field] = row
            if field not in text_fields and len(row) > 1 and row[1].strip():
                if field in numeric_values:
                    raise ValueError(f"Duplicate metadata label: {row[0]}")
                numeric_values[field] = row[1].strip()
    for field, value in values.items():
        if field not in text_fields and value is not None:
            if field in numeric_values:
                values[field] = numeric_values[field]
            else:
                warnings.warn(
                    f"{field}: using displayed value; full precision unavailable",
                    stacklevel=2,
                )

    values["test_date"] = test_date
    for field in ("test_start_time", "test_end_time"):
        if values[field] is not None:
            raw_time = values[field]
            for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M:%S %p"):
                try:
                    values[field] = datetime.strptime(raw_time, fmt).time()
                    break
                except ValueError:
                    continue
            else:
                raise PublicDataError(f"Invalid {field}")
    for field, value in values.items():
        if field not in text_fields and value is not None:
            values[field] = value.replace(",", "")

    headers = [
        row
        for row in displayed
        if row and row[0].strip() == "Building Geometry"
    ]
    if len(headers) > 1:
        raise PublicDataError("Duplicate Building Geometry header")
    header = headers[0] if headers else []
    width = max(
        [
            len(header),
            *[len(labelled_rows[field]) for field in GEOMETRY_FIELDS],
        ]
    )
    columns = [1] + [
        i
        for i in range(3, width, 2)
        if (i < len(header) and header[i].strip())
        or any(
            i < len(labelled_rows[field]) and labelled_rows[field][i].strip()
            for field in GEOMETRY_FIELDS
        )
    ]
    if len(columns) > 1 and any(
        i >= len(header) or not header[i].strip() for i in columns
    ):
        raise PublicDataError(
            "Every geometry set requires a label on the Building Geometry row"
        )
    labels = [
        (header[i].strip() if i < len(header) else "") or "default"
        for i in columns
    ]
    if len(set(labels)) != len(labels):
        raise PublicDataError("Duplicate geometry labels")
    geometries = {}
    for column, label in zip(columns, labels, strict=True):
        geometry: dict[str, Any] = {}
        geometry_notes = {
            k: v for k, v in notes.items() if k not in GEOMETRY_FIELDS
        }
        for field in GEOMETRY_FIELDS:
            row = labelled_rows[field]
            raw = row[column].strip() if column < len(row) else ""
            precise_row = numeric_rows.get(field, [])
            precise = (
                precise_row[column].strip()
                if column < len(precise_row)
                else ""
            )
            if raw in ("", "-"):
                geometry[field] = None
            else:
                geometry[field] = (precise or raw).replace(",", "")
                if not precise and column != 1:
                    warnings.warn(
                        f"{field}: using displayed value", stacklevel=2
                    )
            if column + 1 < len(row) and row[column + 1].strip():
                geometry_notes[field] = row[column + 1].strip()
        geometries[label] = {**geometry, "notes": geometry_notes}

    return metadata_dataframe(
        [
            {
                "spreadsheet_id": spreadsheet_id,
                **values,
                **geometries[label],
                "bldg_config": label if len(geometries) > 1 else None,
                "geometry_label": label,
                "geometry_count": len(geometries),
            }
            for label in labels
        ]
    )


@safe_errors("Could not import metadata; check spreadsheet access and values")
def _fetch_metadata(spreadsheet_id: str) -> DataFrame[TestMetadata]:
    """Retrieve full-precision metadata without reading or writing caches."""
    url = f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}/export"
    try:
        response = requests.get(
            url,
            params={"format": "csv", "range": "metadata!A:ZZZ"},
            timeout=30,
        )
        response.raise_for_status()
        csv_text = response.content.decode("utf-8-sig")
        date_rows = [
            row_number
            for row_number, row in enumerate(
                csv.reader(io.StringIO(csv_text)), start=1
            )
            if row and row[0].strip() == "Date"
        ]
        if len(date_rows) != 1:
            raise ValueError("Expected exactly one Date row in metadata")

        numeric_url = (
            f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}/gviz/tq"
        )
        date_response = requests.get(
            numeric_url,
            params={
                "tqx": "out:json",
                "sheet": "metadata",
                "range": f"B{date_rows[0]}",
                "headers": "0",
            },
            timeout=30,
        )
        date_response.raise_for_status()
        test_date = parse_sheet_date(date_response.content.decode("utf-8-sig"))

        numeric_response = requests.get(
            numeric_url,
            params={"tqx": "out:csv", "sheet": "metadata", "headers": "0"},
            timeout=30,
        )
        numeric_response.raise_for_status()
        return parse_metadata(
            csv_text,
            numeric_response.content.decode("utf-8-sig"),
            spreadsheet_id,
            test_date,
        )
    except PublicDataError:
        raise
    except (
        requests.RequestException,
        ValueError,
        TypeError,
        pa.errors.SchemaError,
        pa.errors.SchemaErrors,
    ):
        raise PublicDataError(
            "Could not import metadata; check source access and values"
        ) from None


def _load_metadata_cache(path: Path) -> DataFrame[TestMetadata]:
    """Load a public cache, rejecting legacy private fields and duplicate IDs."""
    try:
        records: list[dict[str, Any]] = []
        for raw in read_csv_records(path, list(METADATA_SCHEMA.columns)):
            record: dict[str, Any] = dict(raw)
            for field in _TEXT_FIELDS:
                record[field] = raw[field] if raw[field] != "" else None
            # Stored IDs must be present, rather than regenerated on load.
            if not record["id"]:
                raise ValueError("Missing metadata id")
            for field in _FLOAT_FIELDS:
                record[field] = float(raw[field]) if raw[field] else None
            record["bldg_floors"] = (
                int(raw["bldg_floors"]) if raw["bldg_floors"] else None
            )
            record["test_date"] = date.fromisoformat(raw["test_date"])
            for field in _TIME_FIELDS:
                record[field] = (
                    time.fromisoformat(raw[field]) if raw[field] else None
                )
            if (
                record["spreadsheet_id"] != record["id"]
                or record["bldg_name"] != f"Building {record['id']}"
            ):
                raise ValueError("Legacy private cache")
            record["notes"] = json.loads(raw["notes"])
            records.append(record)
        frame = metadata_dataframe(records)
        if frame[["id", "bldg_config"]].duplicated().any():
            raise ValueError("Duplicate configurations in metadata cache")
    except (
        OSError,
        UnicodeError,
        csv.Error,
        ValueError,
        TypeError,
        pa.errors.SchemaError,
        pa.errors.SchemaErrors,
    ) as exc:
        raise cache_error(path, exc) from None
    _validate_geometry_names(frame)
    return frame


def _save_metadata_cache(path: Path, frame: DataFrame[TestMetadata]) -> None:
    serialized = metadata_dataframe(frame.to_dict("records"))
    _validate_geometry_names(serialized)
    serialized["notes"] = serialized["notes"].map(
        lambda value: json.dumps(value, ensure_ascii=False)
    )
    for field in {"test_date"} | _TIME_FIELDS:
        serialized[field] = serialized[field].map(
            lambda value: None if pd.isna(value) else value.isoformat()
        )
    write_csv_atomic(path, serialized)


def read_metadata(
    spreadsheet_id: str,
    *,
    output_dir: str | PathLike[str] = "output",
    source: Source = "auto",
) -> DataFrame[TestMetadata]:
    """Read a building's configuration rows indexed by ``(id, bldg_config)``.

    ``auto`` uses ``<output_dir>/raw/metadata.csv`` when the row is available;
    ``local`` never requests the web, and ``web`` refreshes the row.
    Relative output paths use the current working directory. Corrupt caches
    require manual repair or removal, including before a web refresh.

    Raises:
        ValueError: If the source, IDs, cache, retrieval, or write is invalid.
    """
    return read_metadata_dataframe(
        [spreadsheet_id], output_dir=output_dir, source=source
    )


@safe_errors("Could not read metadata; check cache and source settings")
def read_metadata_dataframe(
    spreadsheet_ids: Iterable[str],
    *,
    output_dir: str | PathLike[str] = "output",
    source: Source = "auto",
) -> DataFrame[TestMetadata]:
    """Read ordered metadata rows and cache them in a combined CSV.

    ``source='auto'`` uses cached rows and fetches missing IDs; ``local`` fails
    for missing rows without HTTP requests; ``web`` refreshes requested rows.
    ``output_dir`` defaults to ``output`` relative to the working directory.
    Successful batches merge into ``raw/metadata.csv``, retaining unrelated
    rows. Requested duplicates are preserved only in the returned dataframe.
    ``id`` and ``bldg_config`` form the index and remain columns. Single-geometry
    templates are expanded when measurements are loaded. Prefix collisions and
    corrupt caches fail in all modes; repair or remove corrupt files manually.

    Raises:
        ValueError: If input, cache, retrieval, validation, or saving fails.
    """
    validate_source(source)
    ids = list(spreadsheet_ids)
    validate_spreadsheet_ids(ids)
    if not ids:
        return metadata_dataframe([])
    path = raw_directory(output_dir) / "metadata.csv"
    cached = (
        _load_metadata_cache(path) if path.exists() else metadata_dataframe([])
    )
    public_ids = [value[:4] for value in ids]
    validate_spreadsheet_ids([*cached["spreadsheet_id"], *public_ids])
    rows = {
        key: group for key, group in cached.groupby(cached["id"], sort=False)
    }
    missing = [
        sheet_id for sheet_id in dict.fromkeys(ids) if sheet_id[:4] not in rows
    ]
    if source == "local" and missing:
        raise PublicDataError(f"Missing local metadata in {path}")
    refresh = list(dict.fromkeys(ids)) if source == "web" else missing
    if any(len(sheet_id) <= 4 for sheet_id in refresh):
        raise PublicDataError(
            "Missing local metadata or full spreadsheet IDs for web access"
        )
    for sheet_id in refresh:
        frame = _fetch_metadata(sheet_id)
        rows[sheet_id[:4]] = metadata_dataframe(frame.to_dict("records"))
    if refresh:
        merged = TestMetadata.validate(pd.concat(list(rows.values())))
        _save_metadata_cache(path, merged)
    return TestMetadata.validate(
        pd.concat([rows[sheet_id[:4]] for sheet_id in ids])
    )
