"""Portable filenames and lossless tabular/figure serialization."""

import json
import re
from collections.abc import Mapping
from datetime import date, time
from hashlib import sha256
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from matplotlib.figure import Figure


def _component(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_") or "unnamed"
    # Prefix reserved Windows device names, even when followed by an extension.
    if re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", name, re.IGNORECASE):
        name = "_" + name
    return name


def result_filename(building_id: str, configuration: str | None = None) -> str:
    """Return a public building/configuration stem, without an extension.

    Only the first four source-ID characters are used. Configuration identity
    is hashed before sanitization, so punctuation, case, and missing values
    remain distinct on case-insensitive filesystems.
    """
    building = _component(building_id[:4])
    identity = json.dumps(configuration, ensure_ascii=False)
    digest = sha256(identity.encode("utf-8")).hexdigest()[:12]
    label = "missing" if configuration is None else _component(configuration)
    return f"{building}__{label[:48]}__{digest}"


def _destination(
    output_dir: str | PathLike[str], kind: str, filename: str, suffix: str
) -> Path:
    relative = Path(filename)
    if (
        relative.is_absolute()
        or relative.drive
        or any(part in {".", ".."} for part in relative.parts)
    ):
        raise ValueError("Output filenames must be relative result names")
    if not relative.parts:
        raise ValueError("Provide an output filename")
    if relative.suffix == suffix:
        relative = relative.with_suffix("")
    parts = [_component(part) for part in relative.parts]
    return Path(output_dir) / kind / Path(*parts[:-1], parts[-1] + suffix)


def _serialized(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(frame).copy(deep=True)
    # Preserve index levels only when their values are not already columns.
    default_index = (
        isinstance(frame.index, pd.RangeIndex)
        and frame.index.equals(pd.RangeIndex(len(frame)))
        and frame.index.name is None
    )
    if not default_index:
        used = set(result.columns)
        for position, name in reversed(list(enumerate(frame.index.names))):
            values = frame.index.get_level_values(position)
            if name in result and pd.Series(values).astype(object).equals(
                result[name].reset_index(drop=True).astype(object)
            ):
                continue
            label = str(name) if name is not None else "index"
            while label in used:
                label += "_index"
            used.add(label)
            result.insert(0, label, values)

    def serialize(value: object) -> object:
        if isinstance(value, (dict, list, tuple)):
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, (pd.Timestamp, date, time)):
            return value.isoformat()
        return value

    return result.map(serialize)


def save_dataframe(
    frame: pd.DataFrame,
    filename: str,
    *,
    output_dir: str | PathLike[str] = "output",
) -> Path:
    """Save all rows and columns under ``processed/``, preserving inputs.

    Structured cells use JSON, dates/times use ISO strings, and missing values
    use empty CSV fields. Meaningful indices become explicitly named columns.
    Export errors propagate; an existing file survives an unsuccessful write.
    """
    path = _destination(output_dir, "processed", filename, ".csv")
    serialized = _serialized(frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=".export-",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            serialized.to_csv(stream, index=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def save_tables(
    tables: Mapping[str, pd.DataFrame],
    stage: str,
    *,
    output_dir: str | PathLike[str] = "output",
) -> list[Path]:
    """Save named summary tables, rejecting filename collisions before writing."""
    names = [str(Path(stage) / name) for name in tables]
    paths = [
        _destination(output_dir, "processed", name, ".csv") for name in names
    ]
    if len({str(path).casefold() for path in paths}) != len(paths):
        raise ValueError("Output table names collide after sanitization")
    return [
        save_dataframe(frame, name, output_dir=output_dir)
        for name, frame in zip(names, tables.values(), strict=True)
    ]


def save_dataframes(
    frames: Mapping[str, pd.DataFrame],
    stage: str,
    *,
    output_dir: str | PathLike[str] = "output",
) -> list[Path]:
    """Export each building's complete result once, using public IDs only."""
    names = [_component(key[:4]) for key in frames]
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Building IDs collide after shortening")
    return save_tables(
        dict(zip(names, frames.values(), strict=True)),
        stage,
        output_dir=output_dir,
    )


def save_figure(
    figure: Figure,
    filename: str,
    *,
    output_dir: str | PathLike[str] = "output",
) -> Path:
    """Save the supplied figure as a 200-DPI PNG without closing it."""
    path = _destination(output_dir, "figures", filename, ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=".export-", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
        figure.savefig(temporary, format="png", dpi=200, bbox_inches="tight")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path
