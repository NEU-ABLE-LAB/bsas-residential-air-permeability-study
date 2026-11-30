"""Shared CSV storage and source selection for spreadsheet readers."""

import csv
import warnings
from collections.abc import Callable, Iterable
from functools import wraps
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal, ParamSpec, TypeVar

import pandas as pd
from pydantic import ConfigDict, Field, StringConstraints, TypeAdapter

Source = Literal["auto", "local", "web"]
SpreadsheetId = Annotated[
    str, StringConstraints(strict=True, pattern=r"\A[A-Za-z0-9_-]+\z")
]
_SOURCE_ADAPTER = TypeAdapter(Source, config=ConfigDict(strict=True))
_IDS_ADAPTER = TypeAdapter(
    list[SpreadsheetId], config=ConfigDict(strict=True)
)
PRIVATE_IDS_ADAPTER = TypeAdapter(
    Annotated[
        list[Annotated[SpreadsheetId, Field(min_length=5)]],
        Field(min_length=1),
    ],
    config=ConfigDict(strict=True),
)

P = ParamSpec("P")
T = TypeVar("T")


class PublicDataError(ValueError):
    """A diagnostic containing only public field names and cache paths."""


def safe_errors(message: str) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Discard private exception chains and summarize source warnings."""

    def decorate(function: Callable[P, T]) -> Callable[P, T]:
        @wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
            failure = None
            failure_type: type[Exception] = PublicDataError
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    result = function(*args, **kwargs)
                except Exception as exc:  # noqa: BLE001 - privacy boundary
                    if isinstance(exc, TypeError):
                        failure_type = TypeError
                    failure = (
                        str(exc)
                        if isinstance(exc, PublicDataError)
                        else message
                    )
            if failure is not None:
                # Outside the handler: no private __context__ or __cause__.
                raise failure_type(failure)
            if caught:
                warnings.warn(
                    "Data loading reported warning(s); private details omitted.",
                    stacklevel=2,
                )
            return result

        return wrapped

    return decorate


def validate_source(source: Source) -> None:
    _SOURCE_ADAPTER.validate_python(source)


def raw_directory(output_dir: str | PathLike[str]) -> Path:
    return Path(output_dir) / "raw"


def validate_spreadsheet_ids(spreadsheet_ids: Iterable[str]) -> None:
    """Reject unsafe filenames and ambiguous four-character identifiers."""
    owners: dict[str, str] = {}
    for spreadsheet_id in _IDS_ADAPTER.validate_python(list(spreadsheet_ids)):
        short_id = spreadsheet_id[:4]
        # Keep caches portable to case-insensitive filesystems, including Windows.
        filename_key = short_id.casefold()
        if filename_key in owners and owners[filename_key] != spreadsheet_id:
            raise PublicDataError(
                "ID collision: use distinct four-character IDs"
            )
        owners[filename_key] = spreadsheet_id


def read_csv_records(path: Path, columns: list[str]) -> list[dict[str, str]]:
    """Read exact schema columns without interpreting NA-like text or floats."""
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != columns:
            raise ValueError("CSV columns must match the schema and its order")
        records = []
        for row_number, row in enumerate(reader, start=2):
            if len(row) != len(columns):
                raise ValueError(
                    f"Invalid column count on CSV row {row_number}"
                )
            records.append(dict(zip(columns, row, strict=True)))
    return records


def cache_error(path: Path, exc: Exception) -> ValueError:
    return PublicDataError(
        f"Invalid cache {path}. Run python -m "
        "itba_infiltration_calcs.data.gsheets.sanitize_cache to migrate legacy "
        "files. Repair or remove corrupt files before rebuilding with "
        "source='web'."
    )


def write_csv_atomic(path: Path, frame: pd.DataFrame) -> None:
    """Replace a CSV only after its complete contents have been written."""
    temporary: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            frame.to_csv(stream, index=False)
        temporary.replace(path)
    except (OSError, ValueError):
        raise PublicDataError(f"Could not write cache {path}") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
