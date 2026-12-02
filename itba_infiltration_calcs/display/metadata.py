"""Display blower-door test metadata."""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from IPython.display import display
from itables import show
from itables.widget import ITable
from pandera.typing import DataFrame

from itba_infiltration_calcs.data.gsheets.metadata import (
    TestMetadata,
)

from .colab import requires_interactive_widgets
from .selection import ResultKey, ResultSelector, result_key

DISPLAY_BUILDING_METADATA_COLUMNS = [
    name
    for name in TestMetadata.to_schema().columns
    if name.startswith("bldg_") or name == "geometry_label"
]
DISPLAY_TEST_METADATA_COLUMNS = [
    name
    for name in TestMetadata.to_schema().columns
    if name.startswith("test_")
]


def display_metadata(metadata_items: DataFrame[TestMetadata]) -> None:
    """Display all metadata rows in an interactive table.

    Args:
        metadata_items: Validated metadata rows to render, in display order.
    """
    show(TestMetadata.validate(metadata_items), maxBytes=0, maxColumns=0)


@requires_interactive_widgets
def display_bldg_metadata(
    metadata_items: DataFrame[TestMetadata],
    *,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
) -> None:
    """Select building fields using a building/configuration dropdown.

    Choices use titles such as ``13Be (Closet closed)``, or just the building ID
    when the configuration is missing. Distinct configurations retain their
    first appearance order, including buildings with only one configuration.
    Configuration and Geometry appear once as rows alongside building fields,
    using the same Title, Value, and Note columns.
    Field titles come from the schema and notes from each row's ``notes``
    mapping; absent notes are blank. The input is validated and is not modified.
    CSV export is separate; ``exported_paths`` identifies saved results in the
    Colab notice. This function writes no files.
    """
    _display_metadata_tabs(metadata_items, "bldg_", selector=selector)


@requires_interactive_widgets
def display_test_metadata(
    metadata_items: DataFrame[TestMetadata],
    *,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
) -> None:
    """Select shared test fields as Title, Value, and Note rows.

    Every configuration choice for a building shows that building's same
    test conditions. Field titles, notes, and validation follow
    :func:`display_bldg_metadata`, selecting only ``test_`` fields.
    """
    _display_metadata_tabs(metadata_items, "test_", selector=selector)


def _display_metadata_tabs(
    metadata_items: DataFrame[TestMetadata],
    prefix: str,
    *,
    selector: ResultSelector | None = None,
) -> None:
    metadata = TestMetadata.validate(metadata_items)
    schema = TestMetadata.to_schema().columns
    fields = [
        name
        for name in metadata.columns
        if name.startswith(prefix)
        or (prefix == "bldg_" and name == "geometry_label")
    ]
    titles = [
        {"bldg_config": "Configuration", "geometry_label": "Geometry"}.get(
            name
        )
        or schema[name].title
        or (schema[name].metadata or {}).get("sheet_label")
        or name.replace("_", " ").title()
        for name in fields
    ]
    tables = []
    keys: list[ResultKey | str] = []
    subset = ["id", "bldg_config"] if prefix == "bldg_" else ["id"]
    for _, row in metadata.drop_duplicates(subset=subset).iterrows():
        key = str(row["id"])
        keys.append(
            result_key(key, row["bldg_config"]) if prefix == "bldg_" else key
        )
        frame = pd.DataFrame(
            {
                "Title": titles,
                "Value": [row[name] for name in fields],
                "Note": [row["notes"].get(name, "") for name in fields],
            }
        )
        tables.append(
            ITable(
                frame,
                showIndex=False,
                columnDefs=[{"targets": "_all", "className": "dt-left"}],
                paging=False,
                order=[],
                maxBytes=0,
                maxColumns=0,
            )
        )
    selection = selector or ResultSelector.from_metadata(metadata)
    display(selection.view(dict(zip(keys, tables, strict=True))))  # type: ignore[no-untyped-call]
