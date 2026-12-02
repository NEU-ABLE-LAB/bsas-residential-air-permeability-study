"""Display Testo flow estimates alongside corrected DM32 measurements."""

from __future__ import annotations

from collections.abc import Sequence
from os import PathLike
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display
from itables import show
from itables.widget import ITable
from pandera.typing import DataFrame

from itba_infiltration_calcs.data.testo_flow_calc import TestoFlowData
from itba_infiltration_calcs.export import save_figure

from .colab import requires_interactive_widgets
from .flow_outcomes import (
    SUMMARY_CAPTION,
    building_outcome_statistics,
    outcome_statistics,
)
from .selection import ResultSelector

_DISPLAY_COLUMNS = [
    "ts",
    "target_pr",
    "bldg_config",
    "fan_range_real",
    "dm32_pr_a",
    "testo_pr_a",
    "testo_pr_b",
    "dm32_flow_corrected",
    "testo_flow_est",
    "dm32_testo_flow_error",
    "testo_flow_error_message",
]
TESTO_DESCRIPTION_COLUMNS = [
    "testo_flow_est",
    "dm32_testo_flow_error",
    "testo_flow_error_message",
    "testo_flow_error_detail",
]


def _show_row(data: DataFrame[TestoFlowData]) -> pd.Series[bool]:
    """Select rows with the inputs needed for the Testo flow estimate."""
    return (
        data["fan_range_real"].notna()
        & data["testo_pr_b"].notna()
        & (data["testo_pr_a"].notna() | data["dm32_pr_a"].notna())
    )


def display_testo_flow(data: DataFrame[TestoFlowData]) -> None:
    """Show context, pressures, both flow estimates, and their difference.

    Include rows with a real ring, Testo port B, and either port-A reading.
    Corrected DM32 flow, target labels, and building configuration may be null.
    Validate the input before rendering and preserve its contents.
    """
    frame = TestoFlowData.validate(data)
    show(
        frame.loc[_show_row(frame), _DISPLAY_COLUMNS], maxBytes=0, maxColumns=0
    )
    display(HTML(data=f"<p>{SUMMARY_CAPTION}</p>"))  # type: ignore[no-untyped-call]
    show(
        outcome_statistics(frame, "testo_flow_error_message"),
        maxBytes=0,
        maxColumns=0,
        showIndex=False,
        order=[],
    )


def display_all_testo_flows(
    spreadsheet_ids: list[str],
    data_items: list[DataFrame[TestoFlowData]],
    *,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
    summary: pd.DataFrame | None = None,
) -> None:
    """Select building-level Testo comparisons, preserving input order.

    Require one frame per spreadsheet ID and validate all frames before
    rendering. Configuration choices reuse their building's complete table.
    Empty lists show an empty Stack. Tables use display_testo_flow's filter.
    """
    if len(spreadsheet_ids) != len(data_items):
        raise ValueError("Provide one Testo dataframe per spreadsheet ID")
    frames = [TestoFlowData.validate(frame) for frame in data_items]
    building_ids = [spreadsheet_id[:4] for spreadsheet_id in spreadsheet_ids]
    if len(set(building_ids)) != len(building_ids):
        raise ValueError("Building IDs must be unique after shortening")
    _display_tables(
        building_ids, frames, selector=selector, exported_paths=exported_paths
    )
    display(HTML(data=f"<p>{SUMMARY_CAPTION}</p>"))  # type: ignore[no-untyped-call]
    show(
        summary
        if summary is not None
        else building_outcome_statistics(
            dict(zip(building_ids, frames, strict=True)),
            "testo_flow_error_message",
        ),
        maxBytes=0,
        maxColumns=0,
        showIndex=False,
        order=[],
    )


def plot_all_testo_flows(
    spreadsheet_ids: list[str],
    data_items: list[DataFrame[TestoFlowData]],
    *,
    output_dir: str | PathLike[str] = "output",
) -> None:
    """Plot signed percent errors in Testo flow relative to corrected DM32.

    The error is 100 * (Testo - DM32) / DM32. Finite flow pairs with a
    nonzero DM32 reference are grouped by building in a stacked histogram.
    Save ``figures/testo_flow_errors.png`` under ``output_dir`` before display,
    including in Colab. No figure is generated when no valid pairs exist.

    Raises:
        ValueError: If IDs and frames differ in length or shortened IDs repeat.
    """
    if len(spreadsheet_ids) != len(data_items):
        raise ValueError("Provide one Testo dataframe per spreadsheet ID")
    building_ids = [identifier[:4] for identifier in spreadsheet_ids]
    if len(set(building_ids)) != len(building_ids):
        raise ValueError("Building IDs must be unique after shortening")
    frames = [TestoFlowData.validate(frame) for frame in data_items]
    errors = []
    for building_id, frame in zip(building_ids, frames, strict=True):
        dm32 = frame["dm32_flow_corrected"]
        testo = frame["testo_flow_est"]
        valid = np.isfinite(dm32) & np.isfinite(testo) & (dm32 != 0)
        percent_errors = 100 * ((testo[valid] - dm32[valid]) / dm32[valid])
        percent_errors = percent_errors[np.isfinite(percent_errors)]
        if not percent_errors.empty:
            errors.append((building_id, percent_errors))
    if not errors:
        print("Warning: no paired flows with a nonzero DM32 reference.")
        return

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.hist(
        [values.to_numpy() for _, values in errors],
        bins=10,
        stacked=True,
        label=[building_id for building_id, _ in errors],
    )
    ax.set(
        xlabel="Testo flow error relative to DM32 (%)",
        ylabel="Number of measurements",
    )
    ax.legend(title="Building")
    fig.tight_layout()
    try:
        save_figure(fig, "testo_flow_errors", output_dir=output_dir)
        plt.show()
    finally:
        plt.close(fig)


@requires_interactive_widgets
def _display_tables(
    building_ids: list[str],
    frames: list[DataFrame[TestoFlowData]],
    *,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
) -> None:
    """Render only the selector; standalone summaries also work in Colab."""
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
