"""Per-instrument statistics for the columns added by an ISO stage."""

from collections.abc import Mapping, Sequence

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

NUMERIC_COLUMNS = [
    "Variable",
    "Instrument",
    "Count",
    "Missing",
    "Mean",
    "Std",
    "Min",
    "25%",
    "50%",
    "75%",
    "Max",
]
CATEGORY_COLUMNS = ["Variable", "Instrument", "Category", "Count"]


def stage_statistics(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    numeric: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize every retained observation, treating booleans as categories.

    Counts include missing categories. Numeric statistics use pandas' sample
    standard deviation and quartiles; empty inputs retain table headers.
    """
    numbers, categories = [], []
    for column in columns:
        values = frame[column]
        quantitative = is_numeric_dtype(values) and not is_bool_dtype(values)
        if quantitative and not numeric:
            continue
        if not quantitative and pd.api.types.is_datetime64_any_dtype(values):
            continue
        for instrument, group in frame.groupby("instrument", sort=False):
            series = group[column]
            context = {"Variable": column, "Instrument": instrument}
            if quantitative:
                described = series.describe()
                numbers.append(
                    {
                        **context,
                        "Count": int(series.count()),
                        "Missing": int(series.isna().sum()),
                        **{
                            label: described[key]
                            for label, key in (
                                ("Mean", "mean"),
                                ("Std", "std"),
                                ("Min", "min"),
                                ("25%", "25%"),
                                ("50%", "50%"),
                                ("75%", "75%"),
                                ("Max", "max"),
                            )
                        },
                    }
                )
            else:
                counts = series.value_counts(dropna=True, sort=False)
                for category, count in counts.items():
                    if count:
                        categories.append(
                            {
                                **context,
                                "Category": str(category),
                                "Count": int(count),
                            }
                        )
                categories.append(
                    {
                        **context,
                        "Category": "(missing)",
                        "Count": int(series.isna().sum()),
                    }
                )
    return (
        pd.DataFrame(numbers, columns=NUMERIC_COLUMNS),
        pd.DataFrame(categories, columns=CATEGORY_COLUMNS).astype(
            {"Count": "int64"}
        ),
    )


def comparison_statistics(
    frames: Mapping[str, pd.DataFrame],
    columns: Sequence[str],
    *,
    numeric: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align stage statistics with one column per home, preserving home order."""
    number_frames, category_frames = {}, {}
    for key, frame in frames.items():
        numbers, categories = stage_statistics(frame, columns, numeric=numeric)
        number_frames[key] = numbers.melt(
            id_vars=["Variable", "Instrument"],
            var_name="Statistic",
            value_name="Value",
        ).set_index(["Variable", "Instrument", "Statistic"])["Value"]
        category_frames[key] = categories.set_index(
            ["Variable", "Instrument", "Category"]
        )["Count"]
    numeric_keys = ["Variable", "Instrument", "Statistic"]
    category_keys = ["Variable", "Instrument", "Category"]
    numbers = (
        pd.DataFrame(number_frames).rename_axis(numeric_keys).reset_index()
        if number_frames
        else pd.DataFrame(columns=numeric_keys)
    )
    categories = (
        pd.DataFrame(category_frames)
        .fillna(0)
        .astype("int64")
        .rename_axis(category_keys)
        .reset_index()
        if category_frames
        else pd.DataFrame(columns=category_keys)
    )
    for key in frames:
        if not numbers.empty:
            counts = numbers["Statistic"].isin(["Count", "Missing"])
            numbers.loc[counts, key] = numbers.loc[counts, key].fillna(0)
    return numbers, categories


def prepare_stage_summaries(
    frames: Mapping[str, pd.DataFrame],
    columns: Sequence[str],
    *,
    numeric: bool,
) -> dict[str, pd.DataFrame]:
    """Prepare exactly the summaries rendered by a stage, for export and reuse.

    Stages with more than two added fields show per-building tables; smaller
    stages compare buildings in standalone tables. Keys are public file stems.
    """
    tables: dict[str, pd.DataFrame] = {}
    if len(columns) > 2:
        for key, frame in frames.items():
            numbers, categories = stage_statistics(
                frame, columns, numeric=numeric
            )
            if numeric:
                tables[f"{key[:4]}__numeric"] = numbers
            tables[f"{key[:4]}__categories"] = categories
    elif columns:
        numbers, categories = comparison_statistics(
            frames, columns, numeric=numeric
        )
        if not numbers.empty:
            tables["comparison__numeric"] = numbers
        tables["comparison__categories"] = categories
    return tables
