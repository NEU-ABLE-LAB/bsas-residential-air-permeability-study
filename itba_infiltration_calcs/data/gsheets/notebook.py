"""Load public CSV inputs, optionally refreshing privately configured sheets."""

import json
import os
from os import PathLike

import pandas as pd
from pandera.typing import DataFrame

from ._cache import (
    PRIVATE_IDS_ADAPTER,
    PublicDataError,
    Source,
    raw_directory,
    safe_errors,
    validate_source,
    validate_spreadsheet_ids,
)
from .data import TestData, read_all_data
from .metadata import (
    TestMetadata,
    _load_metadata_cache,
    _save_metadata_cache,
    read_metadata_dataframe,
    resolve_configuration_metadata,
)

SPREADSHEET_IDS_ENV = "ITBA_SPREADSHEET_IDS"


def _environment_ids() -> list[str]:
    """Validate configuration without including its contents in failures."""
    try:
        ids = PRIVATE_IDS_ADAPTER.validate_python(
            json.loads(os.environ[SPREADSHEET_IDS_ENV])
        )
        validate_spreadsheet_ids(ids)
        return ids
    except (KeyError, TypeError, ValueError):
        pass
    raise PublicDataError(
        f"Set {SPREADSHEET_IDS_ENV} outside the notebook to a nonempty JSON "
        "array of full spreadsheet IDs with distinct four-character prefixes."
    )


@safe_errors("Could not load notebook data; check cache and source settings")
def load_notebook_data(
    *,
    output_dir: str | PathLike[str] = "output",
    source: Source = "auto",
) -> tuple[list[str], DataFrame[TestMetadata], list[DataFrame[TestData]]]:
    """Load sanitized inputs in source order without requiring private IDs.

    When ITBA_SPREADSHEET_IDS is absent, discover all public IDs from cached
    metadata. Explicit private configuration selects sheets and enables web
    imports. Local mode never contacts Google Sheets; web mode requires full
    IDs. Notes, target labels, and scenarios are trusted public source text.
    """
    validate_source(source)
    if SPREADSHEET_IDS_ENV in os.environ:
        ids = _environment_ids()
    else:
        path = raw_directory(output_dir) / "metadata.csv"
        if not path.exists():
            raise PublicDataError(
                "Missing local metadata; obtain the public CSV cache or "
                "configure full spreadsheet IDs outside the notebook"
            )
        ids = _load_metadata_cache(path)["id"].drop_duplicates().tolist()
    metadata = read_metadata_dataframe(
        ids, output_dir=output_dir, source=source
    )
    unique_metadata = TestMetadata.validate(
        metadata.drop_duplicates(subset=["id", "bldg_config"])
    )
    data = read_all_data(
        ids, unique_metadata, output_dir=output_dir, source=source
    )
    metadata = resolve_configuration_metadata(
        unique_metadata,
        dict(zip([value[:4] for value in ids], data, strict=True)),
    )
    if source != "local":
        path = raw_directory(output_dir) / "metadata.csv"
        cached = _load_metadata_cache(path)
        unrelated = cached.loc[~cached["id"].isin(metadata["id"])]
        _save_metadata_cache(
            path, TestMetadata.validate(pd.concat([unrelated, metadata]))
        )
    metadata = (
        TestMetadata.validate(
            pd.concat(
                [metadata.loc[metadata["id"].eq(value[:4])] for value in ids]
            )
        )
        if ids
        else metadata
    )
    return [value[:4] for value in ids], metadata, data
