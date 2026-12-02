"""Stage-specific ISO tables, statistics, and infiltration plots."""

import json
from collections.abc import Mapping, Sequence
from io import BytesIO
from math import isfinite
from os import PathLike
from pathlib import Path

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pandera.pandas as pa
from IPython.display import HTML, display
from itables import show
from itables.widget import ITable
from matplotlib.figure import Figure
from pandera.typing import DataFrame

from itba_infiltration_calcs.data.flow_outcomes import flow_failure_mask
from itba_infiltration_calcs.data.gsheets.metadata import TestMetadata
from itba_infiltration_calcs.data.iso9972.models import (
    BuildingChecks,
    BuildingEnvironment,
    CheckedMeasurements,
    CorrectedMeasurements,
    FitResults,
    FittedMeasurements,
    InstrumentMeasurement,
    LeakageResults,
)
from itba_infiltration_calcs.export import result_filename, save_figure

from .colab import requires_interactive_widgets
from .flow_outcomes import SUMMARY_CAPTION, building_outcome_statistics
from .iso_statistics import prepare_stage_summaries
from .selection import ResultKey, ResultSelector, result_key


def _added(
    model: type[pa.DataFrameModel], parent: type[pa.DataFrameModel]
) -> list[str]:
    return [
        c
        for c in model.to_schema().columns
        if c not in parent.to_schema().columns
    ]


ISO_ENVIRONMENT_DESCRIPTION_COLUMNS = _added(BuildingEnvironment, TestMetadata)
ISO_BUILDING_CHECK_DESCRIPTION_COLUMNS = _added(
    BuildingChecks, BuildingEnvironment
)
ISO_BUILDING_DESCRIPTION_COLUMNS = [
    *ISO_ENVIRONMENT_DESCRIPTION_COLUMNS,
    *ISO_BUILDING_CHECK_DESCRIPTION_COLUMNS,
]
ISO_MEASUREMENT_DESCRIPTION_COLUMNS = list(
    InstrumentMeasurement.to_schema().columns
)
ISO_MEASUREMENT_CHECK_DESCRIPTION_COLUMNS = _added(
    CheckedMeasurements, InstrumentMeasurement
)
ISO_CORRECTION_DESCRIPTION_COLUMNS = _added(
    CorrectedMeasurements, CheckedMeasurements
)
ISO_FIT_DESCRIPTION_COLUMNS = list(FitResults.to_schema().columns)
ISO_LEAKAGE_DESCRIPTION_COLUMNS = _added(LeakageResults, FitResults)
ISO_FITTED_MEASUREMENT_DESCRIPTION_COLUMNS = _added(
    FittedMeasurements, CorrectedMeasurements
)

MEASUREMENT_CONTEXT_COLUMNS = ["row_number", "ts", "instrument", "bldg_config"]
MEASUREMENT_DISPLAY_COLUMNS = list(InstrumentMeasurement.to_schema().columns)
CHECK_INPUT_COLUMNS = [
    *MEASUREMENT_CONTEXT_COLUMNS,
    "target_pr",
    "pressure_measured_pa",
    "pressure_raw_pa",
    "flow_cfm",
    "dm32_flow",
    "fan_range_real",
]
CORRECTION_INPUT_COLUMNS = [
    *MEASUREMENT_CONTEXT_COLUMNS,
    "target_pr",
    "pressure_raw_pa",
    "pressure_measured_pa",
    "pressure_source",
    "dm32_flow",
    "flow_cfm",
    "error_message",
    "check_pressure",
    "check_flow",
    "labelled_zero_candidate",
    "mode",
    "nominal_pressure_pa",
    "flow_measured_m3h",
]
CORRECTION_DISPLAY_COLUMNS = [
    *CORRECTION_INPUT_COLUMNS,
    *ISO_CORRECTION_DESCRIPTION_COLUMNS,
]
FITTED_INPUT_COLUMNS = [
    *MEASUREMENT_CONTEXT_COLUMNS,
    "mode",
    "pressure_abs_pa",
    "flow_envelope_m3h",
    "eligible_for_fit",
    "log_flow",
    "fit_exclusion_reason",
]


def _symbols(
    model: type[pa.DataFrameModel], columns: Sequence[str]
) -> list[str]:
    schema = model.to_schema().columns
    return [c for c in columns if (schema[c].metadata or {}).get("symbol")]


FIT_DISPLAY_COLUMNS = [
    "bldg_config",
    "mode",
    *_symbols(FitResults, ISO_FIT_DESCRIPTION_COLUMNS),
]
LEAKAGE_DISPLAY_COLUMNS = [
    "id",
    "bldg_config",
    "mode",
    "reference_pressure_pa",
    "ela_pressure_pa",
    *_symbols(LeakageResults, ISO_LEAKAGE_DESCRIPTION_COLUMNS),
]


def _table(frame: pd.DataFrame) -> ITable:
    return ITable(pd.DataFrame(frame), maxBytes=0, maxColumns=0, order=[])


def _select_results(
    children: list[widgets.Widget],
    keys: Sequence[ResultKey | str],
    selector: ResultSelector | None = None,
) -> None:
    selection = selector or ResultSelector(
        key if isinstance(key, tuple) else (key, None) for key in keys
    )
    display(selection.view(dict(zip(keys, children, strict=True))))  # type: ignore[no-untyped-call]


def _display_building_tabs(
    frames: Mapping[str, pd.DataFrame],
    columns: Sequence[str] | None = None,
    *,
    outcome_frames: Mapping[str, pd.DataFrame] | None = None,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
) -> None:
    _render_building_tabs(
        frames, columns, selector=selector, exported_paths=exported_paths
    )
    if outcome_frames is not None:
        display(HTML(data=f"<p>{SUMMARY_CAPTION}</p>"))  # type: ignore[no-untyped-call]
        show(
            building_outcome_statistics(
                outcome_frames,
                "error_message",
                by_instrument=True,
            ),
            maxBytes=0,
            maxColumns=0,
            showIndex=False,
            order=[],
        )


def _display_buildings(
    frame: pd.DataFrame,
    model: type[pa.DataFrameModel],
    columns: Sequence[str] | None,
    *,
    selector: ResultSelector | None = None,
) -> None:
    validated = model.validate(frame)
    selected = (
        list(columns)
        if columns is not None
        else [c for c in validated if c != "id"]
    )
    view = pd.DataFrame(validated.loc[:, selected]).map(
        lambda value: (
            json.dumps(value, ensure_ascii=False)
            if isinstance(value, dict)
            else value
        )
    )
    view = view.map(
        lambda value: (
            value[:64] + "..."
            if isinstance(value, str) and len(value) > 64
            else value
        )
    )
    tables = []
    keys = []
    for position, (_, row) in enumerate(validated.iterrows()):
        keys.append(result_key(row["id"], row["bldg_config"]))
        values = view.iloc[[position]].T
        values.columns = pd.Index(["Value"])
        tables.append(_table(values.rename_axis("Variable").reset_index()))
    _select_results(tables, keys, selector)


@requires_interactive_widgets
def display_building_environment(
    frame: DataFrame[BuildingEnvironment],
    *,
    columns: Sequence[str] | None = None,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
) -> None:
    """Select metadata and environmental calculations by configuration.

    Choices use ``13Be (Closet closed)``, or the building ID when the
    configuration is missing, preserving input order. Each selection contains
    Variable and Value columns; ``columns`` optionally selects the variables.
    Text beyond 64 characters is replaced with ``...`` in the display only.
    """
    _display_buildings(frame, BuildingEnvironment, columns, selector=selector)


@requires_interactive_widgets
def display_building_checks(
    frame: DataFrame[BuildingChecks],
    *,
    columns: Sequence[str] | None = None,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
) -> None:
    """Select environmental inputs and checks as Variable/Value rows.

    Text beyond 64 characters is replaced with ``...`` in the display only.
    """
    _display_buildings(frame, BuildingChecks, columns, selector=selector)


def _display_stage(
    frames: Mapping[str, pd.DataFrame],
    model: type[pa.DataFrameModel],
    default_columns: Sequence[str],
    *,
    columns: Sequence[str] | None,
    diagnostics: bool,
    summary_columns: Sequence[str] = (),
    numeric: bool = False,
    selector: ResultSelector | None = None,
    summaries: Mapping[str, pd.DataFrame] | None = None,
    exported_paths: Sequence[Path] = (),
) -> None:
    for frame in frames.values():
        model.validate(frame)
    selected = (
        columns
        if columns is not None
        else (None if diagnostics else default_columns)
    )
    if summaries is None:
        summaries = prepare_stage_summaries(
            frames, summary_columns, numeric=numeric
        )
    _render_stage_tables(
        frames,
        selected,
        summary_columns,
        numeric,
        summaries,
        selector=selector,
        exported_paths=exported_paths,
    )
    if 0 < len(summary_columns) <= 2:
        display(HTML(data=f"<p>{SUMMARY_CAPTION}</p>"))  # type: ignore[no-untyped-call]
        for summary in summaries.values():
            if not summary.empty or "Category" in summary:
                show(
                    summary,
                    maxBytes=0,
                    maxColumns=0,
                    showIndex=False,
                    order=[],
                )


def display_instrument_measurements(
    frames: Mapping[str, pd.DataFrame],
    *,
    columns: Sequence[str] | None = None,
    diagnostics: bool = False,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
    summaries: Mapping[str, pd.DataFrame] | None = None,
) -> None:
    """Show observed instruments, including pressure-only readings and failures."""
    _display_stage(
        frames,
        InstrumentMeasurement,
        MEASUREMENT_DISPLAY_COLUMNS,
        columns=columns,
        diagnostics=diagnostics,
        selector=selector,
        exported_paths=exported_paths,
        summaries=summaries,
    )


def display_checked_measurements(
    frames: Mapping[str, pd.DataFrame],
    *,
    columns: Sequence[str] | None = None,
    diagnostics: bool = False,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
    summaries: Mapping[str, pd.DataFrame] | None = None,
) -> None:
    """Show check inputs, added values, numeric summaries, and category counts."""
    _display_stage(
        frames,
        CheckedMeasurements,
        [*CHECK_INPUT_COLUMNS, *ISO_MEASUREMENT_CHECK_DESCRIPTION_COLUMNS],
        columns=columns,
        diagnostics=diagnostics,
        selector=selector,
        exported_paths=exported_paths,
        summaries=summaries,
        summary_columns=ISO_MEASUREMENT_CHECK_DESCRIPTION_COLUMNS,
        numeric=True,
    )


def _categorical_columns(
    model: type[pa.DataFrameModel], columns: Sequence[str]
) -> list[str]:
    schema = model.to_schema().columns
    return [
        c
        for c in columns
        if str(schema[c].dtype).startswith(("str", "bool", "category"))
    ]


def display_corrected_measurements(
    frames: Mapping[str, pd.DataFrame],
    *,
    columns: Sequence[str] | None = None,
    diagnostics: bool = False,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
    summaries: Mapping[str, pd.DataFrame] | None = None,
) -> None:
    """Show correction inputs and outputs with counts of new categorical values."""
    _display_stage(
        frames,
        CorrectedMeasurements,
        CORRECTION_DISPLAY_COLUMNS,
        columns=columns,
        diagnostics=diagnostics,
        selector=selector,
        exported_paths=exported_paths,
        summaries=summaries,
        summary_columns=_categorical_columns(
            CorrectedMeasurements, ISO_CORRECTION_DESCRIPTION_COLUMNS
        ),
    )


def display_fit_results(
    frames: Mapping[str, pd.DataFrame],
    *,
    columns: Sequence[str] | None = None,
    diagnostics: bool = False,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
    summaries: Mapping[str, pd.DataFrame] | None = None,
) -> None:
    """Show pooled pressure curves using fields with existing ISO symbols."""
    _display_stage(
        frames,
        FitResults,
        FIT_DISPLAY_COLUMNS,
        columns=columns,
        diagnostics=diagnostics,
        selector=selector,
        exported_paths=exported_paths,
        summaries=summaries,
    )


@requires_interactive_widgets
def display_leakage_results(
    frames: Mapping[str, pd.DataFrame],
    *,
    columns: Sequence[str] | None = None,
    diagnostics: bool = False,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
) -> None:
    """Show all buildings and configurations in one unpaginated table.

    Building IDs are retained for comparison. ``selector`` is accepted for
    compatibility with notebook calls but does not filter this table.
    """
    homes = [
        LeakageResults.validate(frame).assign(id=key)
        for key, frame in frames.items()
    ]
    combined = (
        pd.concat(homes, ignore_index=True)
        if homes
        else LeakageResults.empty().assign(id=pd.Series(dtype="str"))
    )
    selected = (
        ["id", *[column for column in columns if column != "id"]]
        if columns is not None
        else (
            ["id", *[column for column in combined if column != "id"]]
            if diagnostics
            else LEAKAGE_DISPLAY_COLUMNS
        )
    )
    display(  # type: ignore[no-untyped-call]
        ITable(
            combined.loc[:, selected],
            maxBytes=0,
            maxColumns=0,
            order=[],
            paging=False,
        )
    )


def display_fitted_measurements(
    frames: Mapping[str, pd.DataFrame],
    *,
    columns: Sequence[str] | None = None,
    diagnostics: bool = False,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
    summaries: Mapping[str, pd.DataFrame] | None = None,
) -> None:
    """Show predictions and residuals, and compare final diagnostic categories."""
    _display_stage(
        frames,
        FittedMeasurements,
        [*FITTED_INPUT_COLUMNS, *ISO_FITTED_MEASUREMENT_DESCRIPTION_COLUMNS],
        columns=columns,
        diagnostics=diagnostics,
        selector=selector,
        exported_paths=exported_paths,
        summaries=summaries,
        summary_columns=_categorical_columns(
            FittedMeasurements, ISO_FITTED_MEASUREMENT_DESCRIPTION_COLUMNS
        ),
    )


def display_iso_buildings(
    frame: DataFrame[BuildingChecks],
    *,
    columns: Sequence[str] | None = None,
    diagnostics: bool = False,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
) -> None:
    """Compatibility wrapper for the selected building-check display."""
    display_building_checks(
        frame,
        columns=columns,
        selector=selector,
        exported_paths=exported_paths,
    )


def display_all_iso_measurements(
    frames: Mapping[str, pd.DataFrame],
    *,
    columns: Sequence[str] | None = None,
    diagnostics: bool = False,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
    summaries: Mapping[str, pd.DataFrame] | None = None,
) -> None:
    """Compatibility display; new callers should select an explicit stage."""
    stage = (
        display_fitted_measurements
        if frames and all("used_in_fit" in f for f in frames.values())
        else (
            display_corrected_measurements
            if frames and all("eligible_for_fit" in f for f in frames.values())
            else (
                display_checked_measurements
                if frames and all("check_flow" in f for f in frames.values())
                else display_instrument_measurements
            )
        )
    )
    stage(
        frames,
        columns=columns,
        diagnostics=diagnostics,
        selector=selector,
        exported_paths=exported_paths,
        summaries=summaries,
    )


def display_all_iso_fits(
    frames: Mapping[str, pd.DataFrame],
    *,
    columns: Sequence[str] | None = None,
    diagnostics: bool = False,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
) -> None:
    """Compatibility display; new callers should select fit or leakage results."""
    stage = (
        display_leakage_results
        if frames and all("c_l" in f for f in frames.values())
        else display_fit_results
    )
    stage(
        frames,
        columns=columns,
        diagnostics=diagnostics,
        selector=selector,
        exported_paths=exported_paths,
    )


def display_all_iso_configurations(
    frames: Mapping[str, pd.DataFrame],
    *,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
) -> None:
    """Show the optional direction-averaged summary view."""
    _display_building_tabs(
        frames, selector=selector, exported_paths=exported_paths
    )


def display_all_iso_flow_errors(
    frames: Mapping[str, pd.DataFrame],
    *,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
) -> None:
    """Select failed source readings, preserving all configuration choices."""
    for frame in frames.values():
        InstrumentMeasurement.validate(frame)
    errors = {
        key: frame.loc[flow_failure_mask(frame["error_message"])]
        for key, frame in frames.items()
    }
    if any(not frame.empty for frame in errors.values()):
        _display_building_tabs(
            errors,
            MEASUREMENT_DISPLAY_COLUMNS,
            outcome_frames=frames,
            selector=selector,
            exported_paths=exported_paths,
        )


def _figure_widget(figure: Figure) -> widgets.Image:
    """Embed a static plot in widget state and release its Matplotlib figure."""
    try:
        with BytesIO() as buffer:
            figure.savefig(buffer, format="png", bbox_inches="tight")
            return widgets.Image(
                value=buffer.getvalue(),
                format="png",
                layout=widgets.Layout(max_width="100%", height="auto"),
            )
    finally:
        plt.close(figure)


def plot_iso_results(
    measurements: Mapping[str, DataFrame[CorrectedMeasurements]],
    fits: Mapping[str, DataFrame[LeakageResults]],
    *,
    selector: ResultSelector | None = None,
    output_dir: str | PathLike[str] = "output",
) -> None:
    """Select pressure-flow observations, pooled curves, and conditional OLS bands.

    Choices use ``13Be (Closet closed)``; missing configuration labels use the
    building ID alone. Unavailable plots retain their warnings and show an
    explanatory panel without changing the shared selection.
    Intervals describe fitted mean curves, not overall measurement uncertainty.
    Save every available configuration under ``output_dir/figures/pressure_flow``
    before interactive rendering or a Colab notice. Figures are always closed.
    """
    if measurements.keys() != fits.keys():
        raise ValueError(
            "Measurements and fits must have the same building keys"
        )
    frames = [
        CorrectedMeasurements.validate(frame).assign(id=key)
        for key, frame in measurements.items()
    ]
    for frame in fits.values():
        LeakageResults.validate(frame)
    points = (
        pd.concat(frames, ignore_index=True)
        if frames
        else CorrectedMeasurements.empty()
    )
    if points.empty:
        _display_figures([], [], selector, exported_paths=[])
        return
    figures: list[Figure] = []
    paths: list[Path] = []
    keys: list[ResultKey | str] = []
    try:
        markers = {"dm32": "o", "testo": "^"}
        colors = {
            "pressurization": "tab:blue",
            "depressurization": "tab:orange",
        }
        for (building_id, config), group in points.groupby(
            ["id", "bldg_config"], dropna=False, sort=False
        ):
            usable = group.dropna(
                subset=["pressure_abs_pa", "flow_envelope_m3h"]
            )
            usable = usable.loc[
                np.isfinite(usable["pressure_abs_pa"])
                & (usable["pressure_abs_pa"] > 0)
                & np.isfinite(usable["flow_envelope_m3h"])
                & (usable["flow_envelope_m3h"] > 0)
            ]
            if usable.empty:
                label = config if pd.notna(config) else "(missing)"
                print(
                    f"Warning: building {building_id}, configuration {label}: no usable envelope flows."
                )
                continue
            fig, flow_ax = plt.subplots(figsize=(9, 6))
            figures.append(fig)
            for (mode, instrument), sensor in usable.groupby(
                ["mode", "instrument"], sort=False
            ):
                valid = sensor.dropna(
                    subset=["pressure_abs_pa", "flow_envelope_m3h"]
                )
                color, marker = colors[mode], markers[instrument]
                if valid.empty:
                    continue
                flow_ax.scatter(
                    valid["pressure_abs_pa"],
                    valid["flow_envelope_m3h"],
                    color=color,
                    marker=marker,
                    alpha=0.7,
                    label=f"{mode} {instrument}",
                )
            building_fits = fits[building_id]
            building_fits = building_fits.loc[
                (
                    building_fits["bldg_config"].isna()
                    if pd.isna(config)
                    else building_fits["bldg_config"].eq(config)
                )
            ]
            for _, fit in building_fits.iterrows():
                if not (pd.notna(fit["c_env"]) and pd.notna(fit["n"])):
                    continue
                data = usable.loc[usable["mode"].eq(fit["mode"])]
                if data.empty:
                    continue
                x = np.geomspace(
                    data["pressure_abs_pa"].min(),
                    data["pressure_abs_pa"].max(),
                    100,
                )
                y = float(fit["c_env"]) * x ** float(fit["n"])
                color = colors[fit["mode"]]
                flow_ax.plot(
                    x,
                    y,
                    color=color,
                    label=f"{fit['mode']}: Cenv={fit['c_env']:.3g}, n={fit['n']:.3g}, CL={fit['c_l']:.3g}, r²={fit['r_squared']:.3g}; {fit['iso_status']}",
                )
                if all(
                    pd.notna(fit.get(k)) and isfinite(float(fit[k]))
                    for k in (
                        "s_log_c_env",
                        "s_n",
                        "cov_log_c_n",
                        "t_critical",
                    )
                ):
                    lx = np.log(x)
                    variance = (
                        float(fit["s_log_c_env"]) ** 2
                        + lx**2 * float(fit["s_n"]) ** 2
                        + 2 * lx * float(fit["cov_log_c_n"])
                    )
                    half = float(fit["t_critical"]) * np.sqrt(
                        np.maximum(variance, 0)
                    )
                    flow_ax.fill_between(
                        x,
                        y * np.exp(-half),
                        y * np.exp(half),
                        color=color,
                        alpha=0.15,
                    )
            flow_ax.set(
                xscale="log",
                yscale="log",
                xlabel="Induced pressure magnitude (Pa)",
                ylabel="Envelope flow (m³/h)",
            )
            handles, labels = flow_ax.get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="lower center",
                ncols=2,
                fontsize="x-small",
            )
            fig.suptitle(
                f"Building {building_id}; configuration {config if pd.notna(config) else '(missing)'}"
            )
            fig.tight_layout(rect=(0, 0.2, 1, 0.95))
            paths.append(
                _save_configuration_figure(
                    fig,
                    "pressure_flow/"
                    + result_filename(
                        str(building_id),
                        None if pd.isna(config) else str(config),
                    ),
                    output_dir=output_dir,
                    previous_paths=paths,
                )
            )
            keys.append(result_key(building_id, config))
        _display_figures(
            figures, keys, selector, exported_paths=paths, frames=measurements
        )
    finally:
        for figure in figures:
            plt.close(figure)


def plot_iso_residuals(
    measurements: Mapping[str, DataFrame[FittedMeasurements]],
    *,
    selector: ResultSelector | None = None,
    output_dir: str | PathLike[str] = "output",
) -> None:
    """Select paired log/relative residual plots by building and configuration.

    Choices match the metadata, preserving source order. Configurations without
    usable residuals show an unavailable panel. Images are embedded in widget
    state so saved notebook reports retain every configuration's plot.
    PNGs are also saved under ``output_dir/figures/residuals`` in both local
    and Colab sessions, independently of the selector's current selection.
    """
    for frame in measurements.values():
        FittedMeasurements.validate(frame)
    figures: list[Figure] = []
    paths: list[Path] = []
    keys: list[ResultKey | str] = []
    try:
        markers = {"dm32": "o", "testo": "^"}
        colors = {
            "pressurization": "tab:blue",
            "depressurization": "tab:orange",
        }
        for building_id, frame in measurements.items():
            for config, group in frame.groupby(
                "bldg_config", dropna=False, sort=False
            ):
                valid = group.loc[
                    np.isfinite(group["pressure_abs_pa"])
                    & (group["pressure_abs_pa"] > 0)
                    & np.isfinite(group["log_residual"])
                    & np.isfinite(group["relative_flow_residual"])
                ]
                if valid.empty:
                    continue
                fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
                figures.append(fig)
                for (mode, instrument), sensor in valid.groupby(
                    ["mode", "instrument"], sort=False
                ):
                    for ax, column, scale in (
                        (axes[0], "log_residual", 1),
                        (axes[1], "relative_flow_residual", 100),
                    ):
                        ax.scatter(
                            sensor["pressure_abs_pa"],
                            sensor[column] * scale,
                            color=colors[mode],
                            marker=markers[instrument],
                            alpha=0.7,
                            label=f"{mode} {instrument}",
                        )
                for ax, label in zip(
                    axes,
                    ("Log flow residual", "Flow residual (%)"),
                    strict=True,
                ):
                    ax.set(
                        xscale="log",
                        xlabel="Induced pressure magnitude (Pa)",
                        ylabel=label,
                    )
                    ax.axhline(0, color="black", linewidth=0.6)
                handles, labels = axes[0].get_legend_handles_labels()
                fig.legend(
                    handles,
                    labels,
                    loc="lower center",
                    ncols=2,
                    fontsize="x-small",
                )
                fig.suptitle(
                    f"Building {building_id}; configuration {config if pd.notna(config) else '(missing)'}"
                )
                fig.tight_layout(rect=(0, 0.15, 1, 0.95))
                paths.append(
                    _save_configuration_figure(
                        fig,
                        "residuals/"
                        + result_filename(
                            str(building_id),
                            None if pd.isna(config) else str(config),
                        ),
                        output_dir=output_dir,
                        previous_paths=paths,
                    )
                )
                keys.append(result_key(building_id, config))
        _display_figures(
            figures, keys, selector, exported_paths=paths, frames=measurements
        )
    finally:
        for figure in figures:
            plt.close(figure)


def prepare_iso_summaries(
    frames: Mapping[str, pd.DataFrame],
    stage: str,
) -> dict[str, pd.DataFrame]:
    """Prepare checked, corrected, or fitted summaries for export and rendering."""
    if stage == "checked":
        columns = ISO_MEASUREMENT_CHECK_DESCRIPTION_COLUMNS
    elif stage == "corrected":
        columns = _categorical_columns(
            CorrectedMeasurements, ISO_CORRECTION_DESCRIPTION_COLUMNS
        )
    elif stage == "fitted":
        columns = _categorical_columns(
            FittedMeasurements, ISO_FITTED_MEASUREMENT_DESCRIPTION_COLUMNS
        )
    else:
        raise ValueError("Expected checked, corrected, or fitted stage")
    return prepare_stage_summaries(frames, columns, numeric=stage == "checked")


@requires_interactive_widgets
def _display_figures(
    figures: Sequence[Figure],
    keys: Sequence[ResultKey | str],
    selector: ResultSelector | None = None,
    *,
    exported_paths: Sequence[Path] = (),
    frames: Mapping[str, pd.DataFrame] | None = None,
) -> None:
    selection = selector
    if selection is None and frames is not None:
        selection = ResultSelector.from_frames(frames)
    _select_results(
        [_figure_widget(figure) for figure in figures], keys, selection
    )


@requires_interactive_widgets
def _render_stage_tables(
    frames: Mapping[str, pd.DataFrame],
    selected: Sequence[str] | None,
    summary_columns: Sequence[str],
    numeric: bool,
    summaries: Mapping[str, pd.DataFrame],
    *,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
) -> None:
    """Construct stage widgets only where their frontend is supported."""
    children: list[widgets.Widget] = []
    for key, frame in frames.items():
        table = _table(
            frame.loc[:, list(selected)] if selected is not None else frame
        )
        contents: list[widgets.Widget] = [table]
        if len(summary_columns) > 2:
            contents.append(widgets.HTML(value=f"<p>{SUMMARY_CAPTION}</p>"))
            if numeric:
                contents.append(_table(summaries[f"{key[:4]}__numeric"]))
            contents.append(_table(summaries[f"{key[:4]}__categories"]))
        children.append(widgets.VBox(contents) if len(contents) > 1 else table)
    _select_results(
        children, list(frames), selector or ResultSelector.from_frames(frames)
    )


@requires_interactive_widgets
def _render_building_tabs(
    frames: Mapping[str, pd.DataFrame],
    columns: Sequence[str] | None = None,
    *,
    selector: ResultSelector | None = None,
    exported_paths: Sequence[Path] = (),
) -> None:
    """Render selectors independently of compatible outcome summaries."""
    _select_results(
        [
            _table(
                frame.loc[:, list(columns)] if columns is not None else frame
            )
            for frame in frames.values()
        ],
        list(frames),
        selector or ResultSelector.from_frames(frames),
    )


def _save_configuration_figure(
    figure: Figure,
    filename: str,
    *,
    output_dir: str | PathLike[str],
    previous_paths: Sequence[Path],
) -> Path:
    name = Path(filename).name.casefold() + ".png"
    if any(path.name.casefold() == name for path in previous_paths):
        raise ValueError("Configuration figure filenames collide")
    return save_figure(figure, filename, output_dir=output_dir)
