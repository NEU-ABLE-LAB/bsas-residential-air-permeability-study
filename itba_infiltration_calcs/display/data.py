"""Display blower-door measurements and their field descriptions."""

from collections.abc import Sequence
from pathlib import Path

from IPython.display import display
from itables import show
from itables.widget import ITable
from pandera.typing import DataFrame

from itba_infiltration_calcs.data.gsheets.data import TestData

from .colab import requires_interactive_widgets
from .selection import ResultSelector

DISPLAY_TEST_DATA_COLUMNS = list(TestData.to_schema().columns)


def display_data(data_items: DataFrame[TestData]) -> None:
    """Display all measurement rows in an interactive table.

    Args:
        data_items: Measurement rows for one building, in display order.

    The dataframe is validated against :class:`TestData` before rendering.
    All columns are shown without a table-size limit, matching the metadata
    display. The input dataframe is not modified.
    The target label ``target_pr`` is followed by the building configuration
    ``bldg_config`` in the standard measurement schema.

    Raises:
        pandera.errors.SchemaError: If the measurements violate the schema.
        pandera.errors.SchemaErrors: If validation reports multiple errors.
    """
    show(TestData.validate(data_items), maxBytes=0, maxColumns=0)


@requires_interactive_widgets
def display_all_data(
    spreadsheet_ids: list[str],
    data_items: list[DataFrame[TestData]],
    *,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
) -> None:
    """Select each building's complete measurement dataframe with a dropdown.

    Args:
        spreadsheet_ids: Spreadsheet IDs in the same order as ``data_items``.
        data_items: Measurement dataframes returned by :func:`read_all_data`.

    Pass a shared ``selector`` to synchronize this result with other outputs.
    CSV export is a separate call. Pass its returned ``exported_paths`` to
    identify saved results in the Colab notice; this function writes no files.
    Each dataframe is rendered as a native :class:`itables.widget.ITable` child
    of a Stack, with all columns and no table-size limit. This uses the
    widget renderer rather than HTML scripts captured in an output widget. All
    frames are validated before rendering, and input order is preserved. Empty
    lists display a disabled dropdown and empty Stack. The frontend must support
    ipywidgets and AnyWidget (included by the ``itables[widget]`` dependency).

    Raises:
        ValueError: If the numbers of spreadsheet IDs and dataframes differ.
        pandera.errors.SchemaError: If a dataframe violates the measurement schema.
        pandera.errors.SchemaErrors: If validation reports multiple errors.
    """
    if len(spreadsheet_ids) != len(data_items):
        raise ValueError(
            "Provide one measurement dataframe per spreadsheet ID"
        )
    frames = [TestData.validate(frame) for frame in data_items]
    tables = [ITable(frame, maxBytes=0, maxColumns=0) for frame in frames]
    building_ids = [key[:4] for key in spreadsheet_ids]
    selection = selector or ResultSelector.from_frames(
        dict(zip(building_ids, frames, strict=True))
    )
    display(selection.view(dict(zip(building_ids, tables, strict=True))))  # type: ignore[no-untyped-call]
