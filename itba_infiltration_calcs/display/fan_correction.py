"""Display DM32 fan correction results for complete measurement rows."""

from __future__ import annotations

import ipywidgets as widgets
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
from itables import show
from itables.widget import ITable
from pandera.typing import DataFrame

from itba_infiltration_calcs.data.fan_correction import CorrectedTestData

from .flow_outcomes import (
    SUMMARY_CAPTION,
    building_outcome_statistics,
    outcome_statistics,
)
from .selection import ResultSelector

DM32_DESCRIPTION_COLUMNS = [
    "dm32_pr_b_est",
    "dm32_flow_est_error",
    "dm32_flow_corrected",
    "dm32_flow_error_message",
    "dm32_flow_error_detail",
]

_INPUT_COLUMNS = ["fan_range_real", "fan_range_dm32", "dm32_pr_a", "dm32_flow"]
_DISPLAY_COLUMNS = [
    "ts",
    "target_pr",
    "bldg_config",
    *_INPUT_COLUMNS,
    "dm32_pr_b_est",
    "dm32_flow_est_error",
    "dm32_flow_corrected",
    "dm32_flow_error_message",
]


def _show_row(data: DataFrame[CorrectedTestData]) -> pd.Series[bool]:
    """Select rows with all inputs needed for the DM32 correction."""
    return data[_INPUT_COLUMNS].notna().all(axis=1)


def display_dm32_correction(data: DataFrame[CorrectedTestData]) -> None:
    """Show context, raw DM32 inputs, and correction results in one table.

    Only rows with both ring settings, port-A pressure, and measured flow are
    included. Near-zero rows remain visible with null results. Target labels
    and building configurations may be null. Inputs are validated and preserved.
    """
    frame = CorrectedTestData.validate(data)
    show(
        frame.loc[_show_row(frame), _DISPLAY_COLUMNS], maxBytes=0, maxColumns=0
    )
    display(widgets.HTML(value=f"<p>{SUMMARY_CAPTION}</p>"))  # type: ignore[no-untyped-call]
    show(
        outcome_statistics(frame, "dm32_flow_error_message"),
        maxBytes=0,
        maxColumns=0,
        showIndex=False,
        order=[],
    )


def display_all_dm32_corrections(
    spreadsheet_ids: list[str],
    data_items: list[DataFrame[CorrectedTestData]],
    *,
    selector: ResultSelector | None = None,
) -> None:
    """Select one correction table per building using a shared dropdown.

    IDs and frames must have matching lengths. Configuration choices reuse the
    building's complete correction table, matching display_all_data.
    All frames are validated before rendering; empty lists show an empty Stack.
    Tables use the same complete-input filter as display_dm32_correction.

    Raises:
        ValueError: If the numbers of IDs and frames differ.
        pandera.errors.SchemaError: If a frame violates CorrectedTestData.
    """
    if len(spreadsheet_ids) != len(data_items):
        raise ValueError("Provide one corrected dataframe per spreadsheet ID")
    frames = [CorrectedTestData.validate(frame) for frame in data_items]
    building_ids = [spreadsheet_id[:4] for spreadsheet_id in spreadsheet_ids]
    if len(set(building_ids)) != len(building_ids):
        raise ValueError("Building IDs must be unique after shortening")
    tables = [
        ITable(
            frame.loc[_show_row(frame), _DISPLAY_COLUMNS],
            maxBytes=0,
            maxColumns=0,
        )
        for frame in frames
    ]
    selection = selector or ResultSelector.from_frames(
        dict(zip(building_ids, frames, strict=True))
    )
    display(selection.view(dict(zip(building_ids, tables, strict=True))))  # type: ignore[no-untyped-call]
    display(widgets.HTML(value=f"<p>{SUMMARY_CAPTION}</p>"))  # type: ignore[no-untyped-call]
    show(
        building_outcome_statistics(
            dict(zip(building_ids, frames, strict=True)),
            "dm32_flow_error_message",
        ),
        maxBytes=0,
        maxColumns=0,
        showIndex=False,
        order=[],
    )


def plot_dm32_flow_est_errors(
    data_items: list[DataFrame[CorrectedTestData]],
) -> None:
    """Plot non-null DM32 flow inversion errors across all buildings."""
    flow_est_errors = [
        value
        for frame in data_items
        for value in frame["dm32_flow_est_error"].dropna()
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(flow_est_errors, bins=30)
    ax.set_title("DM32 flow inversion error")
    ax.set_xlabel("Measured minus reconstructed flow (CFM)")
    ax.set_ylabel("Number of measurements")
    fig.tight_layout()
    plt.show()
    plt.close(fig)
