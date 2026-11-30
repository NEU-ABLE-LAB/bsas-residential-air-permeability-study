"""Retrieve and validate measurement tables from Google Sheets XLSX exports.

Native spreadsheet date/time values supply the time of day; the metadata test
date supplies the calendar date. Displayed timestamp strings are never parsed.
"""

import csv
import io
from collections.abc import Iterable, Mapping
from datetime import date, datetime, time
from numbers import Real
from os import PathLike
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import pandas as pd
import pandera.pandas as pa
import requests
from openpyxl import load_workbook
from openpyxl.utils.datetime import from_excel
from openpyxl.utils.exceptions import InvalidFileException
from pandera.typing import DataFrame, Series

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
from .metadata import (
    TestMetadata,
    _load_metadata_cache,
    resolve_configuration_metadata,
)

FAN_RANGES = ("Open", "A", "B", "C8", "C6", "C4", "C2", "C1", "L4", "L2", "L1")
"""Allowed fan settings, in their categorical storage order."""


class TestData(pa.DataFrameModel):
    """Schema for one building's measurement table, with one reading per row.

    ``ts`` is a required, timezone-naive datetime on the metadata test date.
    ``target_pr`` stores the sequential target label, pressure, and direction as
    text. ``bldg_config`` follows it and records changes to the building envelope.
    Other fields allow nulls. Fan settings are unordered categoricals. Field
    metadata maps each column to its source worksheet label and physical unit.
    """

    ts: Series[datetime] = pa.Field(
        description="Time of the reading on the metadata test date",
        metadata={"sheet_label": "Time"},
    )
    target_pr: Series[pd.StringDtype] = pa.Field(
        title="Target (Pa) and direction",
        nullable=True,
        description=(
            "Sequential lablel, measurement target pressure (Pa), and direction "
            "relative to previous test"
        ),
        metadata={"sheet_label": "Target Pr (Pa)", "unit": "Pa"},
    )
    bldg_config: Series[pd.StringDtype] = pa.Field(
        title="Building Configuration",
        nullable=True,
        description=(
            "Change in building envelope configuration (e.g. large opening sealed)"
        ),
        metadata={"sheet_label": "Scenario"},
    )
    fan_range_real: Series[pd.CategoricalDtype] = pa.Field(
        nullable=True,
        dtype_kwargs={"categories": FAN_RANGES, "ordered": False},
        description="Actual fan grill setting",
        metadata={"sheet_label": "Real Grill"},
    )
    fan_range_dm32: Series[pd.CategoricalDtype] = pa.Field(
        nullable=True,
        dtype_kwargs={"categories": FAN_RANGES, "ordered": False},
        description="Fan grill setting selected on the DM32",
        metadata={"sheet_label": "DM32 Reading Grill setting"},
    )
    dm32_pr_a: Series[float] = pa.Field(
        nullable=True,
        description="DM32 pressure at the red port",
        metadata={
            "sheet_label": "DM32 Reading Pr A (red) (Pa)",
            "unit": "Pa",
            "symbol": r"$\Delta p_m$",
        },
    )
    dm32_flow: Series[float] = pa.Field(
        nullable=True,
        description="DM32 volumetric flow reading",
        metadata={
            "sheet_label": "DM32 Reading Flow (CFM)",
            "unit": "CFM",
            "symbol": "$q_r$",
        },
    )
    testo_pr_a: Series[float] = pa.Field(
        nullable=True,
        description="Testo pressure at the red port",
        metadata={
            "sheet_label": "Testo Reading Pr A (red) (Pa)",
            "unit": "Pa",
            "symbol": r"$\Delta p_m$",
        },
    )
    testo_pr_b: Series[float] = pa.Field(
        nullable=True,
        description="Testo pressure at the yellow port",
        metadata={
            "sheet_label": "Testo Reading Pr B (yellow) (Pa)",
            "unit": "Pa",
        },
    )

    class Config:
        """Require exactly the declared measurement columns."""

        strict = True


DATA_SCHEMA = TestData.to_schema()
"""Pandera schema for a single building's measurement table."""

DATA_LABELS = {
    column.metadata["sheet_label"]: field
    for field, column in DATA_SCHEMA.columns.items()
    if column.metadata and "sheet_label" in column.metadata
}
"""Map worksheet headers to fields, derived from model field metadata."""

_TEXT_FIELDS = ("target_pr", "bldg_config")
_FAN_FIELDS = ("fan_range_real", "fan_range_dm32")
_FLOAT_FIELDS = ("dm32_pr_a", "dm32_flow", "testo_pr_a", "testo_pr_b")


def has_analysis_data(record: Mapping[str, Any]) -> bool:
    """Require a recognized analysis value in addition to a timestamp."""
    return any(
        value is not None
        and not (isinstance(value, str) and not value.strip())
        and not pd.isna(value)
        for field, value in record.items()
        if field in DATA_SCHEMA.columns and field != "ts"
    )


@safe_errors("Invalid measurement values; private details omitted")
def data_dataframe(
    records: Iterable[Mapping[str, Any]],
) -> DataFrame[TestData]:
    """Construct a typed, validated measurement dataframe from records.

    Records use internal field names and native datetime values for ``ts``;
    timestamp strings and timezone-aware datetimes are rejected. Blank strings
    become nulls. Missing values are allowed except in ``ts``. Numeric target
    labels in ``target_pr`` become strings, while pressure and flow readings
    become floats. ``bldg_config`` stores the nullable text from ``Scenario``.

    Empty input returns an empty dataframe with the full schema and dtypes.

    Raises:
        ValueError: If timestamps, fan settings, or numeric readings are invalid.
        pandera.errors.SchemaError: If the resulting frame violates the schema.
    """
    frame = pd.DataFrame.from_records(
        list(records), columns=list(DATA_SCHEMA.columns)
    )
    for field in frame.columns:
        frame[field] = frame[field].map(
            lambda value: (
                None if isinstance(value, str) and not value.strip() else value
            )
        )
    for value in frame["ts"]:
        if (
            not isinstance(value, datetime)
            or pd.isna(value)
            or value.tzinfo is not None
        ):
            raise PublicDataError("Invalid ts: expected a naive datetime")
    frame["ts"] = frame["ts"].astype("datetime64[ns]")
    for field in _FAN_FIELDS:
        invalid = frame[field].notna() & ~frame[field].isin(FAN_RANGES)
        if invalid.any():
            raise PublicDataError(f"Invalid {field}")
        frame[field] = frame[field].astype(
            pd.CategoricalDtype(categories=FAN_RANGES, ordered=False)
        )
    for field in _TEXT_FIELDS:
        frame[field] = frame[field].astype("string")
    frame["bldg_config"] = frame["bldg_config"].str.strip()
    for field in _FLOAT_FIELDS:
        frame[field] = pd.to_numeric(frame[field], errors="raise").astype(
            "float64"
        )
    return TestData.validate(frame)


@safe_errors("Could not parse data workbook; private details omitted")
def parse_data(xlsx_content: bytes, test_date: date) -> DataFrame[TestData]:
    """Parse the ``data`` worksheet of an XLSX export into measurement rows.

    Headers occupy the first row. Whitespace within headers is collapsed so
    multiline labels match their documented names. All schema labels, including
    ``Scenario``, are required; extra columns are not extracted. Rows without
    readings, target labels, configurations, or fan settings are skipped before
    timestamp validation. ``Target Pr (Pa)`` becomes ``target_pr`` and
    ``Scenario`` becomes ``bldg_config``, immediately after ``target_pr``.

    Native Excel times, datetimes, and numeric date serials supply the time of
    day. Numeric serials use the workbook's epoch. Each time is combined with
    ``test_date`` without timezone conversion or inference of midnight rollover.
    String timestamps are rejected, regardless of their displayed format.

    Args:
        xlsx_content: Binary XLSX export of the source spreadsheet.
        test_date: Calendar date from the spreadsheet metadata.

    Returns:
        A validated dataframe with exactly the nine measurement columns.

    Raises:
        ValueError: If the workbook, worksheet, headers, date, or rows are invalid.
        TypeError: If ``test_date`` is not a Python date.
        pandera.errors.SchemaError: If dataframe schema validation fails.
    """
    if not isinstance(test_date, date) or isinstance(test_date, datetime):
        raise TypeError("test_date must be a Python date")
    try:
        workbook = load_workbook(
            io.BytesIO(xlsx_content), read_only=True, data_only=True
        )
        try:
            if "data" not in workbook.sheetnames:
                raise PublicDataError("Missing data worksheet")
            rows = workbook["data"].iter_rows(values_only=True)
            headers = next(rows, ())
            positions = {}
            for index, header in enumerate(headers):
                label = " ".join(str(header).split())
                if label not in DATA_LABELS:
                    continue
                field = DATA_LABELS[label]
                if field in positions:
                    raise PublicDataError(f"Duplicate data header: {label}")
                positions[field] = index
            missing = DATA_SCHEMA.columns.keys() - positions.keys()
            if missing:
                raise PublicDataError(
                    f"Missing data headers: {', '.join(sorted(missing))}"
                )

            records = []
            for row_number, row in enumerate(rows, start=2):
                record = {
                    field: row[index] if index < len(row) else None
                    for field, index in positions.items()
                }
                if not has_analysis_data(record):
                    continue
                value = record["ts"]
                if isinstance(value, Real) and not isinstance(value, bool):
                    value = from_excel(value, epoch=workbook.epoch)
                if isinstance(value, datetime):
                    value = value.time()
                if not isinstance(value, time) or value.tzinfo is not None:
                    raise PublicDataError(
                        f"Invalid Time on data row {row_number}"
                    )
                record["ts"] = datetime.combine(test_date, value)
                records.append(record)
        finally:
            workbook.close()
    except (
        BadZipFile,
        InvalidFileException,
        KeyError,
        OSError,
        OverflowError,
        ParseError,
        TypeError,
        ValueError,
    ) as exc:
        if isinstance(exc, PublicDataError):
            raise
        raise PublicDataError("Could not parse data workbook") from None
    return data_dataframe(records)


def _load_data_cache(path: Path) -> DataFrame[TestData]:
    try:
        records: list[dict[str, Any]] = []
        for raw in read_csv_records(path, list(DATA_SCHEMA.columns)):
            record: dict[str, Any] = dict(raw)
            record["ts"] = pd.Timestamp(raw["ts"])
            for field in _FLOAT_FIELDS:
                record[field] = float(raw[field]) if raw[field] else None
            records.append(record)
        return data_dataframe(records)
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


def _validate_data_metadata(
    spreadsheet_ids: list[str],
    metadata: DataFrame[TestMetadata],
    output_dir: str | PathLike[str],
) -> DataFrame[TestMetadata]:
    metadata = TestMetadata.validate(metadata)
    if metadata[["id", "bldg_config"]].duplicated().any():
        raise PublicDataError("Duplicate configuration metadata")
    cache_path = raw_directory(output_dir) / "metadata.csv"
    cached_ids = (
        list(_load_metadata_cache(cache_path)["spreadsheet_id"])
        if cache_path.exists()
        else []
    )
    validate_spreadsheet_ids(spreadsheet_ids)
    validate_spreadsheet_ids(
        [
            *[value[:4] for value in spreadsheet_ids],
            *metadata["spreadsheet_id"],
            *cached_ids,
        ]
    )
    return metadata


@safe_errors("Could not import data; check source access and cache settings")
def read_data(
    spreadsheet_id: str,
    metadata: DataFrame[TestMetadata],
    *,
    output_dir: str | PathLike[str] = "output",
    source: Source = "auto",
) -> DataFrame[TestData]:
    """Read measurements using a local CSV or a Google Sheets XLSX export.

    The XLSX export preserves native timestamps and numeric precision. The
    metadata table is validated against :class:`TestMetadata`, and the single
    test date shared by rows matching the public ID prefix supplies ``test_date``. Metadata is supplied
    by the caller rather than fetched again.
    Each call returns a separate building's dataframe, without a source-ID column.

    Args:
        spreadsheet_id: Public ID for cache access, or full ID for web access.
        metadata: Configuration rows for one or more spreadsheets. Each building
            must have one shared test date, which anchors every reading.
        output_dir: Output root, defaulting to ``output`` relative to the
            working directory. Measurements are stored at ``raw/<id>.csv``.
        source: ``auto`` uses an existing CSV, fetching it if missing; ``local``
            never requests the web; ``web`` fetches and replaces the CSV.

    Returns:
        A validated measurement dataframe in worksheet row order.

    Raises:
        ValueError: If metadata is invalid, no unique matching date exists, or
            retrieval, parsing, caching, or measurement validation fails.
            Corrupt files require manual repair or removal in every mode.
            Cached dates must match metadata; refresh mismatches with ``web``.
    """
    validate_source(source)
    try:
        metadata = _validate_data_metadata(
            [spreadsheet_id], metadata, output_dir
        )
        test_dates = metadata.loc[
            metadata["spreadsheet_id"] == spreadsheet_id[:4], "test_date"
        ]
        if len(test_dates) == 0 or test_dates.nunique() != 1:
            raise PublicDataError(
                "Expected exactly one metadata test date for spreadsheet "
                f"{spreadsheet_id[:4]}, found {len(test_dates)}"
            )
        test_date: date = test_dates.iloc[0]
        short_id = metadata.loc[
            metadata["spreadsheet_id"] == spreadsheet_id[:4], "id"
        ].iloc[0]
        path = raw_directory(output_dir) / f"{short_id}.csv"
        cached = _load_data_cache(path) if path.exists() else None
        if source != "web" and cached is not None:
            if not cached["ts"].dt.date.eq(test_date).all():
                raise PublicDataError(
                    f"Cached measurement dates in {path} do not match metadata "
                    f"test date {test_date}; refresh with source='web'"
                )
            resolve_configuration_metadata(
                TestMetadata.validate(
                    metadata.loc[metadata["id"].eq(short_id)]
                ),
                {short_id: cached},
            )
            return cached
        if source == "local":
            raise PublicDataError(f"Missing local measurement file: {path}")
        if len(spreadsheet_id) <= 4:
            raise PublicDataError(
                "Full spreadsheet ID required for web access"
            )
        response = requests.get(
            f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}/export",
            params={"format": "xlsx"},
            timeout=30,
        )
        response.raise_for_status()
        frame = parse_data(response.content, test_date)
        frame = data_dataframe(frame.to_dict("records"))
        resolve_configuration_metadata(
            TestMetadata.validate(metadata.loc[metadata["id"].eq(short_id)]),
            {short_id: frame},
        )
        serialized = frame.copy()
        serialized["ts"] = serialized["ts"].map(
            lambda value: value.isoformat()
        )
        write_csv_atomic(path, serialized)
        return frame
    except (
        requests.RequestException,
        TypeError,
        ValueError,
        pa.errors.SchemaError,
        pa.errors.SchemaErrors,
    ) as exc:
        if isinstance(exc, PublicDataError):
            raise
        raise PublicDataError(
            f"Could not import data for spreadsheet {spreadsheet_id[:4]}"
        ) from None


@safe_errors("Could not import data; check source access and cache settings")
def read_all_data(
    spreadsheet_ids: list[str],
    metadata: DataFrame[TestMetadata],
    *,
    output_dir: str | PathLike[str] = "output",
    source: Source = "auto",
) -> list[DataFrame[TestData]]:
    """Read each spreadsheet into a separate validated measurement dataframe.

    Args:
        spreadsheet_ids: Public or full IDs in the desired output order.
        metadata: Configuration metadata with one shared test date for each
            requested spreadsheet ID, used by :func:`read_data`.
        output_dir: Output root; defaults to ``output`` relative to the working
            directory, with one ``raw/<id>.csv`` per spreadsheet.
        source: ``auto`` prefers cached files, ``local`` forbids web requests,
            and ``web`` refreshes each requested spreadsheet.

    Returns:
        One :class:`TestData` dataframe per input ID, preserving input order and
        repeated IDs. An empty list of IDs returns an empty list without requests.

    Raises:
        ValueError: If any spreadsheet cannot be read or validated. Errors from
            :func:`read_data` propagate rather than silently omitting a result.
    """
    validate_source(source)
    if not spreadsheet_ids:
        return []
    _validate_data_metadata(spreadsheet_ids, metadata, output_dir)
    return [
        read_data(
            spreadsheet_id, metadata, output_dir=output_dir, source=source
        )
        for spreadsheet_id in spreadsheet_ids
    ]
