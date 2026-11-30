"""Outcome counts shared by flow displays."""

from collections.abc import Mapping

import pandas as pd

from itba_infiltration_calcs.data.flow_outcomes import FLOW_OUTCOME_DTYPE

SUMMARY_CAPTION = (
    "The following statistics summarize all input rows, including rows hidden "
    "by display filters:"
)


def outcome_statistics(
    frame: pd.DataFrame, column: str, *, by_instrument: bool = False
) -> pd.DataFrame:
    """Count observed outcomes in category order, including unavailable rows."""
    groups = (
        frame.groupby("instrument", sort=False)
        if by_instrument
        else [(None, frame)]
    )
    records = []
    for instrument, group in groups:
        counts = group[column].value_counts(sort=False)
        for category in FLOW_OUTCOME_DTYPE.categories:
            count = int(counts.get(category, 0))
            if count:
                record = {
                    "Category": category,
                    "Count": count,
                }
                if by_instrument:
                    record["Instrument"] = instrument
                records.append(record)
    columns = ["Category", "Count"]
    if by_instrument:
        columns.insert(0, "Instrument")
    return pd.DataFrame.from_records(records, columns=columns)


def building_outcome_statistics(
    frames: Mapping[str, pd.DataFrame],
    column: str,
    *,
    by_instrument: bool = False,
) -> pd.DataFrame:
    """Combine observed category counts with one integer column per building."""
    keys = ["Instrument", "Category"] if by_instrument else ["Category"]
    counts = {
        key: outcome_statistics(
            frame, column, by_instrument=by_instrument
        ).set_index(keys)["Count"]
        for key, frame in frames.items()
    }
    instruments = (
        list(
            dict.fromkeys(
                instrument
                for frame in frames.values()
                for instrument in frame["instrument"]
            )
        )
        if by_instrument
        else [None]
    )
    records = []
    for instrument in instruments:
        for category in FLOW_OUTCOME_DTYPE.categories:
            index = (instrument, category) if by_instrument else category
            values = {
                key: int(series.get(index, 0))
                for key, series in counts.items()
            }
            if any(values.values()):
                record = {"Category": category, **values}
                if by_instrument:
                    record["Instrument"] = instrument
                records.append(record)
    result = pd.DataFrame.from_records(records, columns=[*keys, *frames])
    for key in frames:
        result[key] = result[key].astype("int64")
    return result
